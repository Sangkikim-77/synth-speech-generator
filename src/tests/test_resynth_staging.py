"""scripts.resynth_staging + slurm/resynth_staging.sbatch — 원본 불변·경로 가드·통과 판정(KPI)과 plan→synth→asr→measure→report 종단(GPU·DB 없이 가짜 합성기·가짜 받아쓰기·가짜 DB).

KPI 매핑(설계 §4-7 · 사용자 요건):
  원본 불변      — test_guard_*, test_publish_new_*, test_db_*, test_full_flow_originals_untouched, test_report_audit_detects_changed_original
  경로 가드      — test_guard_*, test_run_dir_for_format, test_plan_*(경로 검사)
  통과 판정      — test_verdict_*, test_judge_text_*, test_build_ledger_row_*
  운영과 같은 소리 — test_postprocess_parity_with_synth_worker_result
  샤딩·이어받기  — test_shard_*, test_jsonl_log_*, test_full_flow_*
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import yaml

from lib import repo
from lib.lifecycle import GracefulStop
from lib.tts.base import SpeakerRef, SynthOutput, SynthRequest
from lib.tts.fake import FakeTTSAdapter
from scripts import resynth_staging as rs
from tests.conftest import PROJECT, config_dict, make_text
from workflows import synth_worker as sw

SBATCH = PROJECT / "slurm" / "resynth_staging.sbatch"
SRC = PROJECT / "src"


# ---------------------------------------------------------------- 공용 도구


def sha_tree(root: Path, skip: str | None = None) -> dict[str, str]:
    """root 아래 모든 파일의 {상대경로: sha256} (skip 폴더 이름은 건너뛴다)."""
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and (skip is None or skip not in p.relative_to(root).parts):
            out[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def write_flac(path: Path, sec: float = 1.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(sec * 24000)) / 24000
    sf.write(path, (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), 24000, format="FLAC")
    return path


class FakeCur:
    """SELECT 만 받는 가짜 커서 — utterances·speakers 표를 흉내."""

    def __init__(self, db: FakeDb) -> None:
        self.db = db
        self.last: tuple[str, list] = ("", [])

    def execute(self, sql: str, args=None):
        rs.check_select_only(sql)
        self.db.sqls.append(sql)
        self.last = (sql, list(args or []))

    def fetchall(self):
        sql, args = self.last
        if "FROM utterances" in sql:
            return [self.db.utts[i] for i in args if i in self.db.utts]
        if "FROM speakers" in sql:
            return [{"speaker_id": s, "ref_text": "참조 문장입니다."} for s in args if s in self.db.speakers]
        raise AssertionError(sql)

    def close(self):
        pass


class FakeDb:
    def __init__(self, utts, speakers) -> None:
        self.utts, self.speakers, self.sqls, self.closed = utts, set(speakers), [], False

    def call_with_retry(self, fn):
        return fn(FakeCur(self))

    def close(self):
        self.closed = True


class World:
    """tmp 저장소: audio/ 원본 · candidates.tsv · 가짜 DB · config(가짜 TTS)."""

    def __init__(self, tmp_path: Path, n_spk: int = 6, per: int = 3, dead: tuple[int, ...] = ()) -> None:
        self.tmp = tmp_path
        self.root = tmp_path / "store"
        self.root.mkdir()
        self.rows: list[dict] = []
        self.utts: dict[int, dict] = {}
        uid = 1000
        for s in range(n_spk):
            for j in range(per):
                uid += 1
                spk = f"spk{s:03d}"
                p = write_flac(self.root / "audio" / spk / "50" / f"{uid}.flac", 1.0 + 0.1 * j)
                txt = make_text(14 + j)
                self.rows.append({"utt_id": str(uid), "speaker_id": spk, "text_id": f"t{uid}", "종류": "bad_cer", "cer": "0.7", "asr_text": "엉뚱",
                                  "현재_파일경로": str(p), "제외사유": "notation" if j == 2 else "", "모양": "notation_suspect" if j == 2 else "part_missing",
                                  "file_exists": "Y"})
                self.utts[uid] = {"utt_id": uid, "status": "failed" if uid in dead else "synthesized", "text": txt, "pron": None,
                                  "n_syllables": 14 + j, "est_sec": (14 + j) / 6.0}
        self.cand = tmp_path / "candidates.tsv"
        cols = list(self.rows[0])
        self.cand.write_text("\t".join(cols) + "\n" + "\n".join("\t".join(r[c] for c in cols) for r in self.rows) + "\n", encoding="utf-8")
        self.excl = tmp_path / "exclude.txt"
        self.excl.write_text("# 누출 화자\nspk005  # 제외\n", encoding="utf-8")
        d = config_dict()
        d["infra"] = {"infra_id": "t", "storage_root": str(self.root)}
        d["tts"]["adapter"] = "lib.tts.fake.FakeTTSAdapter"
        d["tts"]["backend_options"] = {"fake": {"rate": 6.0, "kind": "server", "concurrency": 4}}
        self.cfg_path = tmp_path / "config.yaml"
        self.cfg_path.write_text(yaml.safe_dump(d, allow_unicode=True, sort_keys=False), encoding="utf-8")
        self.db = FakeDb(self.utts, {r["speaker_id"] for r in self.rows})
        self.env = tmp_path / "ro.env"
        self.env.write_text("DB_RO_HOST=h\n", encoding="utf-8")
        self.date, self.tag = "20261209", "t1"
        self.run_dir = self.root / "_resynth_staging" / self.date / self.tag

    def patch(self, monkeypatch) -> None:
        monkeypatch.setattr(rs, "read_ro_env", lambda p: {})
        monkeypatch.setattr(rs, "make_ro_db", lambda env: self.db)
        monkeypatch.setattr(repo, "get_speaker", lambda db, s: SpeakerRef(s, None, "참조 문장입니다."))
        monkeypatch.setattr(repo, "load_speaker_audio", lambda db, ref: ref)

    def plan(self, *extra: str) -> int:
        return rs.main(["plan", "--root", str(self.root), "--candidates", str(self.cand), "--date", self.date, "--run-tag", self.tag,
                        "--env-file", str(self.env), "--exclude-speakers", str(self.excl), *extra])

    def stage(self, cmd: str, *extra: str, shard: str = "0/1") -> int:
        return rs.main([cmd, "--root", str(self.root), "--run-dir", str(self.run_dir), "--shard", shard, *extra]) if cmd != "report" else \
            rs.main([cmd, "--root", str(self.root), "--run-dir", str(self.run_dir), *extra])

    def synth(self, *extra: str, shard: str = "0/1") -> int:
        return self.stage("synth", "--config", str(self.cfg_path), "--env-file", str(self.env), *extra, shard=shard)

    def asr(self, script: dict, *extra: str, shard: str = "0/1") -> int:
        sp = self.tmp / "asr_script.json"
        sp.write_text(json.dumps(script, ensure_ascii=False), encoding="utf-8")
        return self.stage("asr", "--asr-adapter", "lib.qc_asr.FakeAsrAdapter", "--asr-option", f"script={sp}", *extra, shard=shard)

    def read(self, name: str) -> list[dict]:
        p = self.run_dir / name
        return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


@pytest.fixture
def world(tmp_path, monkeypatch):
    w = World(tmp_path)
    w.patch(monkeypatch)
    return w


# ---------------------------------------------------------------- 경로 가드 (KPI: 원본 경로 쓰기 불가)


def test_guard_accepts_staging_and_rejects_everything_else(tmp_path):
    root = tmp_path / "store"
    (root / "audio" / "s" / "1").mkdir(parents=True)
    (root / "_failed_audio").mkdir()
    st = root / "_resynth_staging"
    (st / "20261209" / "t").mkdir(parents=True)
    ok = rs.guard_path(root, st / "20261209" / "t" / "spk" / "1.a1.flac")
    assert ok == st / "20261209" / "t" / "spk" / "1.a1.flac"
    bads = [root / "audio" / "s" / "1" / "1.flac", root / "_failed_audio" / "x.flac", root / "x.flac", st,
            st / "20261209" / ".." / ".." / "audio" / "s" / "1" / "1.flac", st / ".." / "audio" / "a.flac", tmp_path / "elsewhere" / "a.flac",
            root / "_resynth_staging_evil" / "a.flac"]
    for b in bads:
        with pytest.raises(rs.PathGuardError):
            rs.guard_path(root, b)


def test_guard_rejects_symlinks(tmp_path):
    root = tmp_path / "store"
    (root / "audio" / "s").mkdir(parents=True)
    st = root / "_resynth_staging"
    (st / "d").mkdir(parents=True)
    os.symlink(root / "audio" / "s", st / "d" / "link")            # staging 안의 링크 → 원본 폴더
    with pytest.raises(rs.PathGuardError, match="심볼릭"):
        rs.guard_path(root, st / "d" / "link" / "1.flac")
    root2 = tmp_path / "store2"
    (root2 / "audio").mkdir(parents=True)
    os.symlink(root2 / "audio", root2 / "_resynth_staging")        # staging 폴더 자체가 원본으로 가는 링크
    with pytest.raises(rs.PathGuardError):
        rs.guard_path(root2, root2 / "_resynth_staging" / "d" / "1.flac")


def test_guard_rejects_path_resolving_into_protected_dir(tmp_path):
    root = tmp_path / "store"
    decoy = root / "_resynth_staging" / "decoy"
    decoy.mkdir(parents=True)
    os.symlink(decoy, root / "audio")                                   # 원본 폴더가 staging 안쪽을 가리키는 배치 — staging 안 경로가 곧 원본 폴더다
    with pytest.raises(rs.PathGuardError, match="보호 폴더"):
        rs.guard_path(root, decoy / "x.flac")
    rs.guard_path(root, root / "_resynth_staging" / "other" / "x.flac")  # 대조군: 다른 staging 하위는 통과


def test_run_dir_for_format(tmp_path):
    assert rs.run_dir_for(tmp_path, "20261209", "t_1-a").name == "t_1-a"
    for date, tag in (("2026-12-09", "t"), ("20261209", "../x"), ("20261209", ""), ("20261209", "a/b")):
        with pytest.raises(rs.ConfigErr):
            rs.run_dir_for(tmp_path, date, tag)


def test_orig_path_ok(tmp_path):
    assert rs.orig_path_ok(tmp_path, str(tmp_path / "audio" / "s" / "1" / "1.flac"))
    assert not rs.orig_path_ok(tmp_path, str(tmp_path / "audio" / ".." / "x.flac"))
    assert not rs.orig_path_ok(tmp_path, str(tmp_path / "_failed_audio" / "s" / "1.flac"))
    assert not rs.orig_path_ok(tmp_path, str(tmp_path / "audio"))


# ---------------------------------------------------------------- 덮어쓰기 거부 (KPI: 원본 불변)


def test_publish_new_never_overwrites(tmp_path):
    final = tmp_path / "a.flac"
    t1 = tmp_path / ".tmp-1"
    t1.write_bytes(b"first")
    assert rs.publish_new(t1, final) is True and final.read_bytes() == b"first" and not t1.exists()
    t2 = tmp_path / ".tmp-2"
    t2.write_bytes(b"second")
    assert rs.publish_new(t2, final) is False
    assert final.read_bytes() == b"first" and not t2.exists()        # 기존 바이트 그대로 · tmp 정리


def test_publish_new_fallback_excl_when_link_unsupported(tmp_path, monkeypatch):
    def nolink(*_a, **_k):
        raise OSError(errno.EPERM, "no hardlink")

    monkeypatch.setattr(os, "link", nolink)
    final = tmp_path / "a.flac"
    t1 = tmp_path / ".tmp-1"
    t1.write_bytes(b"first")
    assert rs.publish_new(t1, final) is True and final.read_bytes() == b"first"
    t2 = tmp_path / ".tmp-2"
    t2.write_bytes(b"second")
    assert rs.publish_new(t2, final) is False and final.read_bytes() == b"first"


def test_publish_new_other_oserror_propagates(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "link", lambda *a, **k: (_ for _ in ()).throw(OSError(errno.EIO, "io")))
    t = tmp_path / ".t"
    t.write_bytes(b"x")
    with pytest.raises(OSError):
        rs.publish_new(t, tmp_path / "f")
    assert not t.exists()


def test_write_new_text_refuses_existing(tmp_path):
    root = tmp_path / "store"
    d = root / "_resynth_staging" / "d" / "t"
    d.mkdir(parents=True)
    rs.write_new_text(root, d / "plan.jsonl", "A")
    with pytest.raises(rs.ConfigErr):
        rs.write_new_text(root, d / "plan.jsonl", "B")
    assert (d / "plan.jsonl").read_text() == "A"
    with pytest.raises(rs.PathGuardError):
        rs.write_new_text(root, root / "audio" / "x", "C")


# ---------------------------------------------------------------- DB 읽기 전용 (KPI: DB 쓰기 없음)


@pytest.mark.parametrize("sql", ["INSERT INTO utterances VALUES (1)", "UPDATE utterances SET status='x'", "DELETE FROM utterances", "REPLACE INTO t VALUES(1)",
                                 "SELECT 1; DROP TABLE x", "SELECT * FROM t FOR UPDATE", "SELECT * FROM t LOCK IN SHARE MODE", "SELECT 1 INTO OUTFILE '/x'",
                                 "SELECT GET_LOCK('a',1)", "  /* c */ UPDATE x", "SET SESSION transaction_read_only=0", "CALL p()", "TRUNCATE t"])
def test_db_non_select_rejected(sql):
    with pytest.raises(rs.DbWriteAttempt):
        rs.check_select_only(sql)


@pytest.mark.parametrize("sql", ["SELECT utt_id FROM utterances WHERE utt_id IN (%s,%s)", "select 1", "SELECT @@transaction_read_only AS ro;", "SHOW TABLES"])
def test_db_select_allowed(sql):
    rs.check_select_only(sql)


def test_select_only_cursor_and_connection_wrap():
    calls = []

    class Cur:
        def execute(self, sql, args=None):
            calls.append(sql)
            return 1

        def fetchone(self):
            return {"a": 1}

        def close(self):
            calls.append("close")

    class Conn:
        def cursor(self):
            return Cur()

        def commit(self):
            calls.append("commit")

    g = rs.GuardedConnection(Conn())
    cur = g.cursor()
    cur.execute("SELECT 1")
    assert cur.fetchone() == {"a": 1}
    with pytest.raises(rs.DbWriteAttempt):
        cur.execute("DELETE FROM t")
    with pytest.raises(rs.DbWriteAttempt):
        cur.executemany("INSERT INTO t VALUES (%s)", [(1,)])
    g.commit()
    with g.cursor() as c2:
        c2.execute("SELECT 2")
    assert calls == ["SELECT 1", "commit", "SELECT 2", "close"]        # 막힌 문장은 진짜 커서에 닿지 않았다


def _fake_pymysql(monkeypatch, ro_value: int):
    import pymysql

    seen = {}

    class Cur:
        def __init__(self):
            self.sql = ""

        def execute(self, sql, args=None):
            self.sql = sql

        def fetchone(self):
            return {"ro": ro_value}

        def close(self):
            pass

    class Conn:
        def begin(self): pass
        def commit(self): pass
        def rollback(self): pass
        def ping(self, reconnect=False): pass
        def close(self): pass
        def cursor(self): return Cur()

    def connect(**kw):
        seen.update(kw)
        return Conn()

    monkeypatch.setattr(pymysql, "connect", connect)
    return seen


ENV5 = {"DB_RO_HOST": "h", "DB_RO_PORT": "3306", "DB_RO_USER": "u", "DB_RO_PASSWORD": "pw-secret", "DB_RO_NAME": "n"}


def test_make_ro_db_sets_read_only_session_and_checks(monkeypatch):
    seen = _fake_pymysql(monkeypatch, 1)
    db = rs.make_ro_db(ENV5)
    assert "transaction_read_only=1" in seen["init_command"] and seen["user"] == "u"
    with pytest.raises(rs.DbWriteAttempt):
        db.call_with_retry(lambda cur: cur.execute("UPDATE x SET a=1"))
    db.close()
    _fake_pymysql(monkeypatch, 0)
    with pytest.raises(rs.DbNotReadOnly):
        rs.make_ro_db(ENV5)


def test_make_ro_db_missing_key_names_only(monkeypatch):
    _fake_pymysql(monkeypatch, 1)
    bad = {k: v for k, v in ENV5.items() if k != "DB_RO_USER"}
    with pytest.raises(rs.ConfigErr) as e:
        rs.make_ro_db(bad)
    assert "DB_RO_USER" in str(e.value) and "pw-secret" not in str(e.value)


def test_read_ro_env_reads_only_ro_keys_and_never_echoes(tmp_path):
    p = tmp_path / "e"
    p.write_text("DB_PASSWORD=write-secret\nDB_QC_PASSWORD=qc-secret\n" + "\n".join(f"{k}={v}" for k, v in ENV5.items()) + "\nDB_ROOT_PASSWORD=root\n")
    got = rs.read_ro_env(p)
    assert set(got) == set(ENV5) and "write-secret" not in json.dumps(got)
    p2 = tmp_path / "e2"
    p2.write_text("DB_PASSWORD=write-secret\nDB_RO_HOST=h\n")
    with pytest.raises(rs.ConfigErr) as e:
        rs.read_ro_env(p2)
    assert "write-secret" not in str(e.value) and "DB_RO_PASSWORD" in str(e.value)
    with pytest.raises(rs.ConfigErr):
        rs.read_ro_env(tmp_path / "none")


def test_db_prefix_is_hardcoded_ro():
    assert rs.DB_PREFIX == "DB_RO_" and "transaction_read_only=1" in rs.RO_INIT_SQL
    assert "--db-prefix" not in rs.build_parser().format_help()


# ---------------------------------------------------------------- seed (운영과 다른 이름공간)


def test_staging_seed_deterministic_distinct_and_not_batch_namespace():
    from lib.seeds import sub_batch_seed

    s = rs.staging_seed(20260930, 123, 1)
    assert s == rs.staging_seed(20260930, 123, 1) and s != rs.staging_seed(20260930, 123, 2) and s != rs.staging_seed(20260930, 124, 1)
    assert 0 <= s < 2**63
    ops = {sub_batch_seed(20260930, b, i) for b in range(0, 400) for i in range(0, 40)}
    assert s not in ops and all(rs.staging_seed(20260930, u, 1) not in ops for u in range(1, 300))
    assert sub_batch_seed(20260930, 123, 1) != s                       # (batch, sub)=(utt, attempt) 로 불러도 다르다


# ---------------------------------------------------------------- 샤드


def test_parse_shard():
    assert rs.parse_shard("0/1") == (0, 1) and rs.parse_shard("2/3") == (2, 3)
    for bad in ("3/3", "1", "a/b", "-1/2", "0/0", "1/0", ""):
        with pytest.raises(rs.ConfigErr):
            rs.parse_shard(bad)


@pytest.mark.parametrize("n", [1, 2, 3, 7, 16])
def test_shards_cover_plan_exactly_once_and_keep_speakers_together(n):
    rows = [{"speaker_id": f"spk{s:04d}", "orig_utt_id": s * 10 + j} for s in range(200) for j in range(3)]
    parts = [rs.shard_rows(rows, i, n) for i in range(n)]
    ids = [r["orig_utt_id"] for p in parts for r in p]
    assert sorted(ids) == sorted(r["orig_utt_id"] for r in rows) and len(ids) == len(set(ids))
    for p in parts:
        assert all(rs.shard_of(r["speaker_id"], n) == parts.index(p) for r in p)
    if n > 1:
        assert all(len(p) > 0 for p in parts)
    assert rs.shard_of("spk0001", n) == rs.shard_of("spk0001", n)


def test_shard_suffix():
    assert rs.shard_suffix(0, 1) == "" and rs.shard_suffix(2, 4) == ".s2of4"


# ---------------------------------------------------------------- 장부 (추가 전용 · 이어받기)


def test_jsonl_log_append_only_dedup_and_truncated_tail(tmp_path):
    p = tmp_path / "l.jsonl"
    lg = rs.JsonlLog(p, rs.key_synth)
    assert lg.append_new({"orig_utt_id": 1, "attempt": 1, "v": "a"}) and not lg.append_new({"orig_utt_id": 1, "attempt": 1, "v": "b"})
    lg.append_new({"orig_utt_id": 1, "attempt": 2})
    with open(p, "ab") as f:
        f.write(b'{"orig_utt_id": 2, "att')                           # 끊긴 마지막 줄
    lg2 = rs.JsonlLog(p, rs.key_synth)
    assert [(r["orig_utt_id"], r["attempt"]) for r in lg2.rows] == [(1, 1), (1, 2)] and lg2.corrupt == 1
    assert lg2.append_new({"orig_utt_id": 2, "attempt": 1})
    lg3 = rs.JsonlLog(p, rs.key_synth)
    assert [(r["orig_utt_id"], r["attempt"]) for r in lg3.rows] == [(1, 1), (1, 2), (2, 1)]
    assert lg3.rows[0]["v"] == "a"                                    # 첫 줄이 그대로(중복 키가 덮어쓰지 않았다)
    assert p.read_text().count("\n") == 4                             # 한 줄 한 레코드 + 끊긴 줄(줄바꿈으로 닫힘)


# ---------------------------------------------------------------- 판정 (KPI: 통과 판정)


@pytest.mark.parametrize("status,cer,kinds,want", [
    ("synth_ok", 0.0, [], (True, True)),
    ("synth_ok", 0.2, [], (True, True)),                  # 경계: 0.2 는 엄격 통과
    ("synth_ok", 0.2000001, [], (True, False)),           # 바로 위는 통과이나 엄격 아님
    ("synth_ok", 0.3, [], (True, False)),
    ("synth_ok", 0.49, [], (True, False)),
    ("synth_ok", 0.0, ["empty"], (False, False)),
    ("synth_ok", 0.1, ["tail"], (False, False)),
    ("synth_ok", 0.6, ["bad_cer"], (False, False)),
    ("synth_rejected", None, None, (False, False)),
    ("synth_error", None, None, (False, False)),
    ("exists", None, None, (False, False)),
    ("asr_error", None, None, (False, False)),
    ("synth_ok", None, None, (False, False)),
])
def test_verdict_table(status, cer, kinds, want):
    assert rs.verdict(status, cer, kinds) == want


PLAN = {"orig_utt_id": 7, "speaker_id": "spk001", "text_id": "t", "kind": "bad_cer", "orig_cer": 0.7, "orig_asr_text": "x", "shape": "part_missing",
        "exclude_reasons": "", "notation": False, "orig_path": "/p", "orig_bytes_before": 100, "text": "안녕하세요 반갑습니다", "pron": None}


def _synth(status="synth_ok", **kw):
    return {"orig_utt_id": 7, "attempt": 1, "status": status, "seed": 5, "new_path": "/n.flac", "new_sha256": "ab", "new_duration_sec": 2.0, **kw}


def test_build_ledger_row_fields_and_pass_logic():
    calls = []

    def judge(row, hyp, n_tok):
        calls.append(hyp)
        return {"cer": 0.1 if hyp == "new" else 0.9, "fired_kinds": [] if hyp == "new" else ["bad_cer"], "leak_flag": 0}

    r = rs.build_ledger_row(PLAN, _synth(), {"text": "new", "n_tok": 3, "err": None, "asr_identity": {"n": 1}},
                            {"text": "old", "n_tok": 3, "err": None}, judge, 100)
    assert r["pass"] and r["pass_strict"] and r["new_cer"] == 0.1 and r["fired_kinds"] == []
    assert r["orig_recheck_cer"] == 0.9 and r["orig_recheck_fired_kinds"] == ["bad_cer"] and calls == ["new", "old"]
    for k in ("orig_utt_id", "new_path", "new_duration_sec", "new_sha256", "orig_bytes_before", "orig_bytes_after", "shape", "exclude_reasons", "notation",
              "seed", "attempt", "th_version"):
        assert k in r
    assert (r["orig_bytes_before"], r["orig_bytes_after"], r["th_version"]) == (100, 100, 2)
    bad = rs.build_ledger_row(PLAN, _synth(), {"text": "zzz", "n_tok": 3, "err": None}, None, judge, 100)
    assert not bad["pass"] and not bad["pass_strict"] and bad["orig_recheck_cer"] is None


def test_build_ledger_row_non_ok_statuses_never_pass():
    judge = lambda *a: pytest.fail("판정을 부르면 안 된다")  # noqa: E731
    for st in ("synth_rejected", "synth_error", "exists"):
        r = rs.build_ledger_row(PLAN, _synth(st, reason="why"), None, None, judge, 100)
        assert r["status"] == st and not r["pass"] and r["new_cer"] is None and r["reason"] == "why"
    e = rs.build_ledger_row(PLAN, _synth(), {"text": "", "err": "FileNotFoundError", "n_tok": None}, None, judge, 100)
    assert e["status"] == rs.ASR_ERROR and not e["pass"]
    e2 = rs.build_ledger_row(PLAN, _synth(), None, None, judge, 100)
    assert e2["status"] == rs.ASR_ERROR


def test_judge_text_uses_runner_classify_row(monkeypatch):
    spy = {}
    import scripts.qc_cycle_runner as runner

    orig = runner.classify_row

    def classify(m, text, asr, rules):
        spy["called"] = (text, asr, rules)
        return orig(m, text, asr, rules)

    monkeypatch.setattr(runner, "classify_row", classify)
    j = rs.judge_text(PLAN, "안녕하세요 반갑습니다", 6, "", rs.LEAK_PAD_REFS)
    assert spy["called"][0] == PLAN["text"] and spy["called"][2] == runner.Rules()
    assert j["cer"] == 0.0 and j["fired_kinds"] == []
    assert rs.verdict("synth_ok", j["cer"], j["fired_kinds"]) == (True, True)


def test_judge_text_detects_runner_kinds():
    ok = rs.judge_text(PLAN, "안녕하세요 반갑습니다", 6, "", rs.LEAK_PAD_REFS)
    assert ok["fired_kinds"] == []
    empty = rs.judge_text(PLAN, "", 1, "", rs.LEAK_PAD_REFS)
    assert "empty" in empty["fired_kinds"]
    part = rs.judge_text({**PLAN, "text": "안녕하세요 오늘은 날씨가 정말 좋습니다 그래서 산책을 갑니다"}, "안녕하세요", 4, "", rs.LEAK_PAD_REFS)
    assert part["fired_kinds"] and part["cer"] >= 0.5 and "bad_cer" in part["fired_kinds"]
    digits = rs.judge_text({**PLAN, "text": "총 123명이 2024년에 참석했습니다 정말 많이"}, "전혀 다른 이야기를 하고 있습니다", 8, "", rs.LEAK_PAD_REFS)
    assert digits["cer"] >= 0.5 and "bad_cer" not in digits["fired_kinds"]      # 숫자·영문 문장은 bad_cer 아님(러너와 같은 규칙)


# ---------------------------------------------------------------- 운영 후처리와 같은가 (KPI: 운영과 같은 소리)


def _parity_worker(tmp_path, app_cfg, fake_opts=None):
    cfg = replace(app_cfg, infra=replace(app_cfg.infra, storage_root=str(tmp_path / "ps")))
    tts = sw.resolve_tts_cfg(replace(cfg.tts, backend_options={"fake": {"rate": 6.0, **(fake_opts or {})}}))
    ad = FakeTTSAdapter(tts)
    ad.load()
    return cfg, tts, ad, sw.SynthWorker(cfg, None, ad, None, GracefulStop(), 0, tts)


BATCH = SimpleNamespace(speaker_id="spk001", batch_id=1, token="tok")


def _compare(tmp_path, app_cfg, fake_opts, text, est_sec, out_override=None, utt_id=5):
    cfg, tts, ad, w = _parity_worker(tmp_path, app_cfg, fake_opts)
    from lib.scoring import token_cap

    u = repo.UttRow(utt_id, 1, text, 10, est_sec, None)
    cap = token_cap(est_sec, tts.token_cap_stretch, tts.token_cap_min_sec, tts.codec_frame_rate_hz)
    req = SynthRequest(utt_id, text, cap)
    out = out_override if out_override is not None else ad.synthesize({"speaker_id": "s"}, [req], 11)[0]
    want = w._result(BATCH, u, req, out, 11, 0)
    got = rs.postprocess_output(out, est_sec, cap, cfg, tts)
    return want, got, w


def test_postprocess_parity_with_synth_worker_result(tmp_path, app_cfg):
    cases = [
        ("정상", {}, make_text(30), 5.0),
        ("앞 무음 줄이기", {"lead_silence_utt_ids": [5], "lead_silence_sec": 1.6}, make_text(30), 5.0),
        ("앞 무음 기준 이하", {"lead_silence_utt_ids": [5], "lead_silence_sec": 0.3}, make_text(30), 5.0),
        ("상한 도달·폭주", {"token_limit_utt_ids": [5]}, make_text(30), 5.0),
        ("잘림(추정 길이 대비 짧음)", {}, make_text(6), 20.0),
        ("엔진 실패", {"fail_utt_ids": [5]}, make_text(30), 5.0),
    ]
    seen = set()
    for i, (name, opts, text, est) in enumerate(cases):
        want, got, w = _compare(tmp_path / f"c{i}", app_cfg, opts, text, est)
        assert (got["status"] == rs.SYNTH_OK) == want.ok, name
        if want.ok:
            assert got["duration_sec"] == want.duration_sec and got["hit_token_limit"] == want.hit_token_limit, name
        else:
            assert got["reason"] == want.error, name
        assert got["lead_trimmed"] == (w.lead_trimmed == 1), name
        assert got["n_tokens"] == want.n_tokens
        seen.add((got["status"], got["lead_trimmed"]))
    assert (rs.SYNTH_OK, True) in seen and (rs.SYNTH_OK, False) in seen
    assert any(s == rs.SYNTH_REJECTED for s, _ in seen) and any(s == rs.SYNTH_ERROR for s, _ in seen)   # 거부·오류 경로가 실제로 시험됐다


def test_postprocess_parity_injected_outputs(tmp_path, app_cfg):
    good = np.sin(2 * np.pi * 220 * np.arange(48000) / 24000).astype(np.float32) * 0.1
    cases = {"빈 오디오": SynthOutput(5, np.zeros(0, np.float32), 24000, 3, None), "표본율": SynthOutput(5, good, 16000, 3, None),
             "무음": SynthOutput(5, np.zeros(48000, np.float32), 24000, 3, None), "None": SynthOutput(5, None, 24000, 3, None),
             "엔진 오류": SynthOutput(5, None, 0, None, "http 500")}
    for i, (name, out) in enumerate(cases.items()):
        want, got, _ = _compare(tmp_path / f"i{i}", app_cfg, {}, make_text(30), 5.0, out_override=out)
        assert want.ok is False and got["status"] != rs.SYNTH_OK and got["reason"] == want.error, name


# ---------------------------------------------------------------- plan


def test_select_targets_excludes_leak_speakers_and_flags_notation(tmp_path):
    w = World(tmp_path)
    cands = rs.read_candidates(w.cand)
    t, c = rs.select_targets(cands, w.root, {"spk005"}, None, None, 1)
    assert len(t) == 15 and c["excluded_speaker"] == 3 and all(x["speaker_id"] != "spk005" for x in t)
    assert sum(1 for x in t if x["notation"]) == 5                    # notation 건도 포함 — 모양 표시로 구분만
    assert {x["shape"] for x in t} == {"part_missing", "notation_suspect"}
    assert [x["speaker_id"] for x in t] == sorted(x["speaker_id"] for x in t)


def test_select_targets_limit_is_seeded_and_stable(tmp_path):
    w = World(tmp_path, n_spk=20, per=5)
    cands = rs.read_candidates(w.cand)
    a, _ = rs.select_targets(cands, w.root, set(), None, 30, 7)
    b, _ = rs.select_targets(list(reversed(cands)), w.root, set(), None, 30, 7)
    c, _ = rs.select_targets(cands, w.root, set(), None, 30, 8)
    assert len(a) == 30 and [x["orig_utt_id"] for x in a] == [x["orig_utt_id"] for x in b] and {x["orig_utt_id"] for x in a} != {x["orig_utt_id"] for x in c}


def test_select_targets_cap_ids_and_bad_paths(tmp_path):
    w = World(tmp_path)
    cands = rs.read_candidates(w.cand)
    with pytest.raises(rs.ConfigErr, match="상한"):
        rs.select_targets(cands, w.root, set(), None, None, 1, max_targets=5)
    t, c = rs.select_targets(cands, w.root, set(), {"1001", "1002", "9999"}, None, 1)
    assert [x["orig_utt_id"] for x in t] == [1001, 1002] and c["not_in_ids_file"] == len(cands) - 2
    bad = [dict(cands[0], 현재_파일경로="/etc/passwd"), dict(cands[1], speaker_id="../x"), dict(cands[2]), dict(cands[2])]
    t2, c2 = rs.select_targets(bad, w.root, set(), None, None, 1)
    assert len(t2) == 1 and c2["bad_orig"] == 2 and c2["dup_utt_id"] == 1


def test_plan_dry_run_writes_nothing(world, capsys):
    before = sha_tree(world.tmp)
    assert world.plan() == 0
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["dry_run"] is True and out["selected"] == 15 and out["excluded_speaker"] == 3
    assert sha_tree(world.tmp) == before and not (world.root / "_resynth_staging").exists()
    assert world.db.sqls == []                                          # dry-run 은 DB 도 안 읽는다


def test_plan_confirm_writes_snapshot_and_refuses_rerun(world, capsys):
    assert world.plan("--confirm") == 0
    rows = world.read("plan.jsonl")
    assert len(rows) == 15 and {"text", "pron", "est_sec", "ref_text", "orig_bytes_before", "notation", "shape", "exclude_reasons"} <= set(rows[0])
    assert all(r["orig_bytes_before"] == os.stat(r["orig_path"]).st_size for r in rows)
    meta = json.loads((world.run_dir / "plan_meta.json").read_text())
    assert meta["exclude_speakers_sha256"] == hashlib.sha256(world.excl.read_bytes()).hexdigest() and meta["exclude_speakers_n"] == 1
    assert all("SELECT" in s.upper() for s in world.db.sqls) and world.db.closed
    before = (world.run_dir / "plan.jsonl").read_bytes()
    n_sql = len(world.db.sqls)
    assert world.plan("--confirm") == 2
    assert (world.run_dir / "plan.jsonl").read_bytes() == before
    assert len(world.db.sqls) == n_sql                                  # 거부는 DB 를 읽기 전에 한다


def test_plan_drops_dead_utterances(tmp_path, monkeypatch):
    w = World(tmp_path, dead=(1001, 1002))
    w.patch(monkeypatch)
    assert w.plan("--confirm") == 0
    ids = {r["orig_utt_id"] for r in w.read("plan.jsonl")}
    assert 1001 not in ids and 1002 not in ids and len(ids) == 13
    assert json.loads((w.run_dir / "plan_meta.json").read_text())["counts"]["not_alive"] == 2


def test_plan_confirm_requires_nonempty_exclude_list_and_has_no_bypass(world, tmp_path):
    base = ["plan", "--root", str(world.root), "--candidates", str(world.cand), "--date", world.date, "--run-tag", "x", "--env-file", str(world.env), "--confirm"]
    plan_x = world.root / "_resynth_staging" / world.date / "x" / "plan.jsonl"
    empty, comments = tmp_path / "empty.txt", tmp_path / "comments.txt"
    empty.write_text("", encoding="utf-8")
    comments.write_text("# 비어 있음\n\n   # 주석만\n", encoding="utf-8")
    n_sql = len(world.db.sqls)
    for extra in ([], ["--exclude-speakers", str(empty)], ["--exclude-speakers", str(comments)]):   # 없음 · 빈 파일 · 주석만 → 전부 종료 2
        assert rs.main([*base, *extra]) == 2
        assert not plan_x.exists() and len(world.db.sqls) == n_sql      # 아무것도 쓰지 않고 DB 도 읽지 않았다
    with pytest.raises(SystemExit) as e:                                # 우회 옵션은 삭제됐다
        rs.main([*base, "--allow-no-exclude"])
    assert e.value.code == 2 and "--allow-no-exclude" not in rs.build_parser().format_help()
    one = tmp_path / "one.txt"
    one.write_text("# 주석\nspk005\n", encoding="utf-8")                 # 주석을 뺀 1줄이면 된다
    assert rs.main([*base, "--exclude-speakers", str(one)]) == 0 and plan_x.exists()
    assert len(plan_x.read_text().splitlines()) == 15


def test_plan_dry_run_warns_but_allows_empty_exclude(world, capsys):
    assert rs.main(["plan", "--root", str(world.root), "--candidates", str(world.cand), "--run-tag", "w"]) == 0
    cap = capsys.readouterr()
    assert "경고" in cap.err and json.loads(cap.out.strip().splitlines()[-1])["dry_run"] is True


def test_plan_pilot_limit(world):
    assert world.plan("--limit", "4", "--confirm") == 0
    assert len(world.read("plan.jsonl")) == 4


def test_plan_rejects_bad_args(world):
    assert world.plan("--limit", "0") == 2
    assert rs.main(["plan", "--root", str(world.root), "--candidates", str(world.cand), "--date", "bad", "--run-tag", "t"]) == 2
    assert rs.main(["plan", "--root", str(world.root), "--candidates", str(world.cand), "--run-tag", "t", "--exclude-speakers", "/nonexistent"]) == 2
    assert rs.main(["plan", "--root", str(world.root), "--candidates", str(world.cand), "--run-tag", "t", "--confirm", "--exclude-speakers", str(world.excl)]) == 2


# ---------------------------------------------------------------- 종단: plan → synth → asr → measure → report


def ok_script(w: World, ids=None) -> dict:
    """새 소리 `<id>.a1` 은 문장 그대로(통과), 원본 `<id>.orig` 는 엉뚱한 글."""
    s = {}
    for r in w.read("plan.jsonl"):
        if ids is not None and r["orig_utt_id"] not in ids:
            continue
        s[f"{r['orig_utt_id']}.a1"] = r["text"]
        s[f"{r['orig_utt_id']}.orig"] = "엉뚱"
    return s


def test_full_flow_originals_untouched(world, capsys):
    orig_before = sha_tree(world.root / "audio")
    orig_before_tree = sha_tree(world.root, skip="_resynth_staging")
    mt = {str(p): p.stat().st_mtime_ns for p in (world.root / "audio").rglob("*.flac")}
    assert world.plan("--confirm") == 0
    assert world.synth("--confirm") == 0
    synth_rows = world.read("synth.jsonl")
    assert len(synth_rows) == 15 and {r["status"] for r in synth_rows} == {rs.SYNTH_OK}
    for r in synth_rows:
        p = Path(r["new_path"])
        assert p.is_file() and str(p).startswith(str(world.run_dir)) and p.name == f"{r['orig_utt_id']}.a1.flac" and p.parent.name == r["speaker_id"]
        assert hashlib.sha256(p.read_bytes()).hexdigest() == r["new_sha256"] and p.stat().st_size == r["new_bytes"]
        info = sf.info(p)
        assert abs(info.duration - r["new_duration_sec"]) < 1e-3 and info.samplerate == 24000 == r["new_sample_rate"]
        assert r["seed"] == rs.staging_seed(20260930, r["orig_utt_id"], 1) or r["seed"] > 0
    assert world.asr(ok_script(world), "--confirm") == 0
    assert world.stage("measure", "--confirm") == 0
    led = world.read("ledger.jsonl")
    assert len(led) == 15 and all(r["pass"] and r["pass_strict"] and r["new_cer"] < 0.05 for r in led)
    assert all(r["orig_bytes_before"] == r["orig_bytes_after"] for r in led)
    assert all(r["orig_recheck_cer"] is not None and r["orig_recheck_cer"] > 0.5 and "bad_cer" in r["orig_recheck_fired_kinds"] for r in led)  # 대조군
    assert world.stage("report", "--confirm") == 0
    tsv = (world.run_dir / "ledger.tsv").read_text(encoding="utf-8").splitlines()
    assert tsv[0].split("\t") == list(rs.TSV_COLUMNS) and len(tsv) == 16
    summ = json.loads((world.run_dir / "summary.json").read_text())
    assert summ["orig_unchanged"] is True and summ["ids"] == {"n": 15, "pass": 15, "pass_strict": 15} and summ["ids_unmeasured"] == 0
    assert summ["by_group"]["notation"]["True"]["n"] == 5 and summ["orig_recheck"]["orig_also_passes"] == 0
    assert sha_tree(world.root / "audio") == orig_before                # 원본 바이트 그대로
    assert {str(p): p.stat().st_mtime_ns for p in (world.root / "audio").rglob("*.flac")} == mt
    assert sorted(p.name for p in (world.root / "audio").rglob("*") if p.is_file() and p.suffix != ".flac") == []
    assert sorted(x.name for x in world.root.iterdir()) == ["_resynth_staging", "audio"]   # staging·audio 밖에 새로 생긴 것이 없다
    assert sha_tree(world.root, skip="_resynth_staging") == orig_before_tree   # 저장소 루트 전체(staging 제외)가 전후 같다
    assert not list(world.run_dir.rglob(".tmp-*"))
    assert all(s.lstrip().upper().startswith("SELECT") for s in world.db.sqls)


class WriteSpy:
    """저장소 루트 아래에서 일어나는 쓰기(열기 w/a/x/+ · os.open 쓰기 플래그 · link · replace · mkdir)를 기록한다 — 임시 파일도 잡는다."""

    def __init__(self, root: Path, monkeypatch) -> None:
        import builtins
        import io

        self.root, self.paths = str(root), []
        real_open, real_osopen, real_link, real_replace, real_mkdir = builtins.open, os.open, os.link, os.replace, os.mkdir

        def rec(p) -> None:
            try:
                q = os.path.abspath(os.fspath(p))
            except TypeError:
                return
            if q == self.root or q.startswith(self.root + os.sep):
                self.paths.append(q)

        def spy_open(file, mode="r", *a, **k):
            if isinstance(file, str | bytes | os.PathLike) and any(c in mode for c in "wax+"):
                rec(file)
            return real_open(file, mode, *a, **k)

        def spy_osopen(path, flags, *a, **k):
            if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND):
                rec(path)
            return real_osopen(path, flags, *a, **k)

        def spy_link(src, dst, *a, **k):
            rec(dst)
            return real_link(src, dst, *a, **k)

        def spy_replace(src, dst, *a, **k):
            rec(dst)
            return real_replace(src, dst, *a, **k)

        def spy_mkdir(path, *a, **k):
            rec(path)
            return real_mkdir(path, *a, **k)

        monkeypatch.setattr(builtins, "open", spy_open)
        monkeypatch.setattr(io, "open", spy_open)
        monkeypatch.setattr(os, "open", spy_osopen)
        monkeypatch.setattr(os, "link", spy_link)
        monkeypatch.setattr(os, "replace", spy_replace)
        monkeypatch.setattr(os, "mkdir", spy_mkdir)


def test_every_write_stays_inside_staging_including_temp_files(world, monkeypatch):
    spy = WriteSpy(world.root, monkeypatch)
    assert world.plan("--confirm") == 0 and world.synth("--confirm") == 0
    assert world.asr(ok_script(world), "--confirm") == 0 and world.stage("measure", "--confirm") == 0 and world.stage("report", "--confirm") == 0
    st = str(world.root / "_resynth_staging") + os.sep
    assert spy.paths, "쓰기 가로채기가 아무것도 못 봤다(시험 자체가 무력)"
    assert any(p.endswith(".flac") for p in spy.paths) and any(os.path.basename(p).startswith(".tmp-") for p in spy.paths)   # 임시 파일 쓰기를 실제로 봤다
    outside = sorted({p for p in spy.paths if not p.startswith(st) and p != st.rstrip(os.sep)})   # staging 폴더 자신(mkdir)만 예외
    assert outside == [], outside                                        # staging 밖(원본 audio/ · 저장소 루트 바로 아래 임시 파일 포함) 쓰기 0
    assert not any(os.sep + "audio" + os.sep in p for p in spy.paths)


def test_write_spy_would_see_a_tmp_file_outside_staging(world, monkeypatch):
    """대조군: 감시자가 staging 밖 임시 파일을 실제로 잡는지(감시자가 무력하면 위 시험이 의미 없다)."""
    spy = WriteSpy(world.root, monkeypatch)
    (world.root / ".tmp-leak").write_bytes(b"x")
    assert any(p.endswith(".tmp-leak") for p in spy.paths)


def test_full_flow_resume_does_not_resynth_or_duplicate(world, monkeypatch, capsys):
    assert world.plan("--confirm") == 0 and world.synth("--confirm", "--max-utts", "6") == 0
    assert len(world.read("synth.jsonl")) == 6
    first = sha_tree(world.run_dir)
    assert world.synth("--confirm") == 0
    rows = world.read("synth.jsonl")
    assert len(rows) == 15 and len({r["orig_utt_id"] for r in rows}) == 15
    after = sha_tree(world.run_dir)
    for k, v in first.items():
        if k not in ("synth.jsonl",):
            assert after[k] == v                                        # 이미 한 건의 파일은 그대로
    capsys.readouterr()
    assert world.synth("--confirm") == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["pending"] == 0
    assert len(world.read("synth.jsonl")) == 15


def test_synth_dry_run_is_default_and_never_calls_tts(world, monkeypatch, capsys):
    assert world.plan("--confirm") == 0
    before = sha_tree(world.run_dir)
    monkeypatch.setattr(rs, "make_ro_db", lambda env: pytest.fail("dry-run 이 DB 에 접속했다"))
    assert world.synth() == 0
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["dry_run"] is True and out["pending"] == 15
    assert sha_tree(world.run_dir) == before
    assert world.asr({}) == 0 and world.stage("measure") == 0 and world.stage("report") == 0
    assert sha_tree(world.run_dir) == before


def test_synth_adopts_orphan_file_and_never_overwrites_it(world):
    assert world.plan("--confirm") == 0
    rows = world.read("plan.jsonl")
    victim = rows[0]
    orphan = world.run_dir / victim["speaker_id"] / f"{victim['orig_utt_id']}.a1.flac"
    write_flac(orphan, 0.8)                                             # 링크 직후 중단된 파일(장부 줄 없음)
    sha0 = hashlib.sha256(orphan.read_bytes()).hexdigest()
    assert world.synth("--confirm") == 0
    got = next(r for r in world.read("synth.jsonl") if r["orig_utt_id"] == victim["orig_utt_id"])
    assert got["status"] == rs.SYNTH_OK and got["adopted"] is True and got["new_sha256"] == sha0 and abs(got["new_duration_sec"] - 0.8) < 1e-3
    assert hashlib.sha256(orphan.read_bytes()).hexdigest() == sha0
    assert world.asr(ok_script(world), "--confirm") == 0                # 입양한 파일도 받아쓰기로 이어진다
    assert any(r["key"] == f"{victim['orig_utt_id']}.a1" for r in world.read("asr.jsonl"))


def test_synth_unreadable_existing_file_is_exists_not_overwritten(world):
    assert world.plan("--confirm") == 0
    v = world.read("plan.jsonl")[0]
    junk = world.run_dir / v["speaker_id"] / f"{v['orig_utt_id']}.a1.flac"
    junk.parent.mkdir(parents=True)
    junk.write_bytes(b"not a flac")
    assert world.synth("--confirm") == 0
    got = next(r for r in world.read("synth.jsonl") if r["orig_utt_id"] == v["orig_utt_id"])
    assert got["status"] == rs.EXISTS and junk.read_bytes() == b"not a flac"


def test_synth_records_rejections_and_errors_without_files(world, monkeypatch):
    world.utts[1002]["est_sec"] = 100.0                                 # 추정 길이가 너무 길어 합성음이 「잘림」으로 거부된다
    assert world.plan("--confirm") == 0
    plan = world.read("plan.jsonl")
    bad_err, bad_rej = plan[0]["orig_utt_id"], 1002
    assert bad_err != bad_rej and any(r["orig_utt_id"] == bad_rej for r in plan)
    d = config_dict()
    d["infra"] = {"infra_id": "t", "storage_root": str(world.root)}
    d["tts"]["adapter"] = "lib.tts.fake.FakeTTSAdapter"
    d["tts"]["backend_options"] = {"fake": {"rate": 6.0, "kind": "server", "concurrency": 4, "fail_utt_ids": [bad_err]}}
    world.cfg_path.write_text(yaml.safe_dump(d, allow_unicode=True, sort_keys=False), encoding="utf-8")
    assert world.synth("--confirm") == 0
    by = {r["orig_utt_id"]: r for r in world.read("synth.jsonl")}
    assert by[bad_err]["status"] == rs.SYNTH_ERROR and by[bad_rej]["status"] == rs.SYNTH_REJECTED and "truncated audio" in by[bad_rej]["reason"]
    assert not list(world.run_dir.rglob(f"{bad_err}.a1.flac")) and not list(world.run_dir.rglob(f"{bad_rej}.a1.flac"))
    assert world.asr(ok_script(world), "--confirm") == 0 and world.stage("measure", "--confirm") == 0
    led = {r["orig_utt_id"]: r for r in world.read("ledger.jsonl")}
    assert len(led) == 15 and not led[bad_err]["pass"] and not led[bad_rej]["pass"] and sum(r["pass"] for r in led.values()) == 13
    assert world.synth("--confirm", "--attempt", "2") == 0            # 시도 2 는 실패한 두 건만(같은 합성기라 또 실패) — 시도 1 은 건드리지 않는다
    a2 = [r for r in world.read("synth.jsonl") if r["attempt"] == 2]
    assert {r["orig_utt_id"] for r in a2} == {bad_err, bad_rej} and len(world.read("synth.jsonl")) == 17
    assert all(r["seed"] != by[r["orig_utt_id"]]["seed"] for r in a2)


def test_attempt2_targets_only_failed_ids_after_measure(world, capsys):
    assert world.plan("--confirm") == 0 and world.synth("--confirm") == 0
    bad = world.read("plan.jsonl")[3]["orig_utt_id"]
    script = ok_script(world)
    script[f"{bad}.a1"] = "전혀 다른 엉뚱한 이야기를 길게 합니다"            # 재검사에서 걸리는 소리
    assert world.asr(script, "--confirm") == 0
    capsys.readouterr()
    assert world.synth("--attempt", "2") == 0                           # 재검사(measure) 전에는 시도 1 의 불통과를 아직 모른다
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["pending"] == 0
    assert world.stage("measure", "--confirm") == 0
    led = {r["orig_utt_id"]: r for r in world.read("ledger.jsonl")}
    assert not led[bad]["pass"] and sum(r["pass"] for r in led.values()) == 14
    capsys.readouterr()
    assert world.synth("--attempt", "2") == 0
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["pending"] == 1 and out["attempt"] == 2
    assert world.synth("--attempt", "2", "--confirm") == 0
    a2 = [r for r in world.read("synth.jsonl") if r["attempt"] == 2]
    assert [r["orig_utt_id"] for r in a2] == [bad] and Path(a2[0]["new_path"]).name == f"{bad}.a2.flac" and (world.run_dir / world.read("plan.jsonl")[3]["speaker_id"] / f"{bad}.a1.flac").exists()


def test_targets_file_allows_later_attempts_with_new_seed(world, capsys):
    """--targets-file: plan 중 그 id 만, 시도 3.. 도 허용(시드는 시도 번호로 달라진다). 파일 없이 시도 3 은 거부."""
    assert world.plan("--confirm") == 0 and world.synth("--confirm") == 0
    plan = world.read("plan.jsonl")
    pick = [plan[1]["orig_utt_id"], plan[4]["orig_utt_id"]]
    tf = world.run_dir / "targets.a3.txt"
    tf.write_text("# 후속 재시도\n" + "\n".join(str(i) for i in pick) + "\n", encoding="utf-8")
    assert world.synth("--attempt", "3") == rs.EXIT_CONFIG              # 대상 파일 없이는 시도 3 불가(기존 상한 유지)
    capsys.readouterr()
    assert world.synth("--attempt", "3", "--targets-file", str(tf)) == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["pending"] == 2
    assert world.synth("--attempt", "3", "--targets-file", str(tf), "--confirm") == 0
    a3 = [r for r in world.read("synth.jsonl") if r["attempt"] == 3]
    a1 = {r["orig_utt_id"]: r for r in world.read("synth.jsonl") if r["attempt"] == 1}
    assert sorted(r["orig_utt_id"] for r in a3) == sorted(pick) and all(Path(r["new_path"]).name.endswith(".a3.flac") for r in a3)
    assert all(r["seed"] != a1[r["orig_utt_id"]]["seed"] for r in a3)
    assert world.synth("--attempt", "10", "--targets-file", str(tf)) == rs.EXIT_CONFIG
    empty = world.run_dir / "empty.txt"
    empty.write_text("# 없음\n", encoding="utf-8")
    assert world.synth("--attempt", "3", "--targets-file", str(empty)) == rs.EXIT_CONFIG


def test_synth_aborts_after_consecutive_errors(world):
    assert world.plan("--confirm") == 0
    d = config_dict()
    d["infra"] = {"infra_id": "t", "storage_root": str(world.root)}
    d["tts"]["adapter"] = "lib.tts.fake.FakeTTSAdapter"
    ids = [r["orig_utt_id"] for r in world.read("plan.jsonl")]
    d["tts"]["backend_options"] = {"fake": {"rate": 6.0, "kind": "server", "concurrency": 2, "fail_utt_ids": ids}}
    world.cfg_path.write_text(yaml.safe_dump(d, allow_unicode=True, sort_keys=False), encoding="utf-8")
    assert world.synth("--confirm", "--max-consecutive-errors", "3") == rs.EXIT_AUDIT
    assert 3 <= len(world.read("synth.jsonl")) < 15


def test_shards_run_independently_with_separate_ledgers(tmp_path, monkeypatch):
    world = World(tmp_path, n_spk=13)
    world.patch(monkeypatch)
    assert world.plan("--confirm") == 0
    plan = world.read("plan.jsonl")
    assert len(plan) == 36 and all(len([r for r in plan if rs.shard_of(r["speaker_id"], 3) == i]) > 0 for i in range(3))
    for i in range(3):
        assert world.synth("--confirm", shard=f"{i}/3") == 0
        assert world.asr(ok_script(world), "--confirm", shard=f"{i}/3") == 0
        assert world.stage("measure", "--confirm", shard=f"{i}/3") == 0
    names = sorted(p.name for p in world.run_dir.glob("*.jsonl"))
    assert names == sorted(["plan.jsonl", *[f"{k}.s{i}of3.jsonl" for k in ("synth", "asr", "ledger") for i in range(3)]])
    seen = []
    for i in range(3):
        rows = world.read(f"synth.s{i}of3.jsonl")
        assert all(rs.shard_of(r["speaker_id"], 3) == i for r in rows)
        seen += [r["orig_utt_id"] for r in rows]
    assert sorted(seen) == sorted(r["orig_utt_id"] for r in plan)       # 합치면 전체 · 겹침 없음
    assert world.stage("report", "--confirm") == 0
    summ = json.loads((world.run_dir / "summary.json").read_text())
    assert summ["ids"]["n"] == 36 and summ["duplicate_keys"] == 0 and len(summ["ledger_files"]) == 3
    assert len((world.run_dir / "ledger.tsv").read_text().splitlines()) == 37


def test_asr_has_no_pymysql_dependency(world, monkeypatch):
    assert world.plan("--confirm") == 0 and world.synth("--confirm") == 0
    for m in [m for m in sys.modules if m == "pymysql" or m.startswith("pymysql.")]:
        monkeypatch.delitem(sys.modules, m)
    for blocked in ("pymysql", "yaml", "pyloudnorm", "requests"):      # bench 이미지에 없는 것(DB·설정·측정 모듈) — import 하면 ImportError
        monkeypatch.setitem(sys.modules, blocked, None)
    assert world.asr(ok_script(world), "--confirm") == 0
    assert len(world.read("asr.jsonl")) == 30                           # 새 소리 15 + 원본 대조군 15


def test_module_imports_without_pymysql():
    code = "import sys; sys.modules['pymysql']=None; import scripts.resynth_staging as m; print('ok', m.DB_PREFIX)"
    r = subprocess.run([sys.executable, "-c", code], cwd=SRC, env={**os.environ, "PYTHONPATH": str(SRC)}, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and "ok DB_RO_" in r.stdout, r.stderr


def test_asr_reads_originals_only_and_rejects_foreign_paths(world):
    assert world.plan("--confirm") == 0 and world.synth("--confirm") == 0
    plan_path = world.run_dir / "plan.jsonl"
    rows = [json.loads(x) for x in plan_path.read_text().splitlines()]
    rows[0]["orig_path"] = "/etc/hostname"                              # 변조된 plan — 읽기 범위 밖
    plan_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    assert world.asr(ok_script(world), "--confirm") == 0
    bad = next(r for r in world.read("asr.jsonl") if r["key"] == f"{rows[0]['orig_utt_id']}.orig")
    assert bad["err"] == "path outside allowed read scope"


def test_asr_is_resumable(world):
    assert world.plan("--confirm") == 0 and world.synth("--confirm") == 0
    s = ok_script(world)
    assert world.asr(s, "--confirm", "--chunk-size", "4") == 0
    n = len(world.read("asr.jsonl"))
    assert n == 30
    assert world.asr(s, "--confirm") == 0 and len(world.read("asr.jsonl")) == n


def test_measure_waits_for_asr_and_is_idempotent(world):
    assert world.plan("--confirm") == 0 and world.synth("--confirm") == 0
    assert world.stage("measure", "--confirm") == 0
    assert world.read("ledger.jsonl") == []                             # 받아쓰기 전에는 판정하지 않는다
    assert world.asr(ok_script(world), "--confirm") == 0
    assert world.stage("measure", "--confirm") == 0 and len(world.read("ledger.jsonl")) == 15
    assert world.stage("measure", "--confirm") == 0 and len(world.read("ledger.jsonl")) == 15


def test_report_refuses_overwrite_without_refresh(world):
    assert world.plan("--confirm") == 0 and world.synth("--confirm") == 0
    assert world.asr(ok_script(world), "--confirm") == 0 and world.stage("measure", "--confirm") == 0
    assert world.stage("report", "--confirm") == 0
    tsv = (world.run_dir / "ledger.tsv").read_bytes()
    assert world.stage("report", "--confirm") == 2 and (world.run_dir / "ledger.tsv").read_bytes() == tsv
    assert world.stage("report", "--confirm", "--refresh") == 0


def test_report_audit_detects_changed_original(world, capsys):
    assert world.plan("--confirm") == 0 and world.synth("--confirm") == 0
    assert world.asr(ok_script(world), "--confirm") == 0 and world.stage("measure", "--confirm") == 0
    victim = Path(world.read("plan.jsonl")[0]["orig_path"])
    with open(victim, "ab") as f:                                       # 원본이 (누군가에 의해) 바뀐 상황을 흉내
        f.write(b"\0")
    capsys.readouterr()
    assert world.stage("report", "--confirm") == rs.EXIT_AUDIT
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["orig_unchanged"] is False and out["orig_changed_n"] >= 1
    assert json.loads((world.run_dir / "summary.json").read_text())["orig_unchanged"] is False


def test_audit_originals_ledger_after_mismatch(tmp_path):
    f = tmp_path / "a.flac"
    f.write_bytes(b"12345")
    plan = [{"orig_utt_id": 1, "orig_path": str(f), "orig_bytes_before": 5}]
    assert rs.audit_originals(plan, [{"orig_utt_id": 1, "orig_bytes_after": 5}]) == []
    assert rs.audit_originals(plan, [{"orig_utt_id": 1, "orig_bytes_after": 6}])
    f.unlink()
    assert rs.audit_originals(plan, [])[0]["now"] is None


def test_stage_without_plan_is_config_error(world):
    assert world.synth() == 2 and world.stage("measure") == 2 and world.stage("report") == 2


def test_stage_rejects_run_dir_outside_staging(world):
    for cmd in ("synth", "asr", "measure", "report"):
        assert rs.main([cmd, "--root", str(world.root), "--run-dir", str(world.root / "audio" / "spk000")]) == rs.EXIT_PATH
    assert rs.main(["report", "--root", str(world.root), "--run-dir", str(world.tmp)]) == rs.EXIT_PATH


def test_ledger_tsv_escapes_and_columns():
    row = {"orig_utt_id": 3, "attempt": 1, "pass": True, "pass_strict": False, "status": "synth_ok", "speaker_id": "s", "new_path": "/a\tb\nc", "new_cer": 0.25,
           "fired_kinds": ["tail", "empty"], "notation": True, "orig_bytes_before": 9, "orig_bytes_after": 9}
    lines = rs.ledger_tsv([row, {**row, "orig_utt_id": 2}]).splitlines()
    assert lines[0].split("\t")[:6] == ["id", "새_경로", "새_길이_초", "재검사_CER", "통과여부", "엄격통과"]
    cells = lines[2].split("\t")
    assert len(cells) == len(rs.TSV_COLUMNS) and cells[1] == "/a b c" and cells[4:6] == ["Y", "N"] and cells[8] == "tail,empty" and cells[-2:] == ["9", "9"]
    assert lines[1].split("\t")[0] == "2"                                # id 순 정렬


def test_summarize_by_groups_and_attempts():
    plan = [{"orig_utt_id": i, "speaker_id": "s", "shape": "x" if i < 3 else "y", "kind": "bad_cer", "notation": i == 4} for i in range(1, 6)]
    led = [{"orig_utt_id": 1, "attempt": 1, "status": "synth_ok", "pass": True, "pass_strict": True},
           {"orig_utt_id": 2, "attempt": 1, "status": "synth_ok", "pass": False, "pass_strict": False},
           {"orig_utt_id": 2, "attempt": 2, "status": "synth_ok", "pass": True, "pass_strict": False},
           {"orig_utt_id": 4, "attempt": 1, "status": "synth_rejected", "pass": False, "pass_strict": False}]
    s = rs.summarize(plan, led)
    assert s["ids"] == {"n": 3, "pass": 2, "pass_strict": 1} and s["ids_unmeasured"] == 2 and s["by_attempt"] == {"1": 3, "2": 1}
    assert s["by_group"]["shape"]["x"] == {"n": 2, "pass": 2, "pass_strict": 1} and s["by_group"]["notation"]["True"]["pass"] == 0


def test_main_exit_codes(monkeypatch, tmp_path):
    from lib.errors import DBUnavailable

    ns = SimpleNamespace(fn=lambda a: (_ for _ in ()).throw(DBUnavailable("x")))
    monkeypatch.setattr(rs.build_parser(), "parse_args", lambda *_: ns, raising=False)
    monkeypatch.setattr(rs, "build_parser", lambda: SimpleNamespace(parse_args=lambda argv: ns))
    assert rs.main([]) == rs.EXIT_DB
    monkeypatch.setattr(ns, "fn", lambda a: (_ for _ in ()).throw(rs.DbNotReadOnly("x")))
    assert rs.main([]) == rs.EXIT_DB
    monkeypatch.setattr(ns, "fn", lambda a: (_ for _ in ()).throw(OSError("disk")))
    assert rs.main([]) == rs.EXIT_CONFIG
    monkeypatch.setattr(ns, "fn", lambda a: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError):
        rs.main([])


# ---------------------------------------------------------------- sbatch 정적 · 조기 거부


def sbatch_lines() -> list[str]:
    return SBATCH.read_text(encoding="utf-8").splitlines()


def code_lines() -> list[str]:
    return [x for x in sbatch_lines() if not x.lstrip().startswith("#") or x.startswith("#SBATCH")]


def test_sbatch_syntax_and_header():
    assert subprocess.run(["bash", "-n", str(SBATCH)], capture_output=True).returncode == 0
    text = SBATCH.read_text(encoding="utf-8")
    assert "#SBATCH --nodelist=" not in text and "#SBATCH --gres=gpu:1" in text
    assert "--time" not in text
    assert "SBATCH --time" not in text


def test_sbatch_no_resubmit_and_no_secrets_in_docker_args():
    code = "\n".join(code_lines())
    assert not [x for x in code_lines() if "sbatch " in x and not x.startswith("#SBATCH")]
    assert "DB_QC_" not in code and "DB_PASSWORD" not in code and "ROOT_PASSWORD" not in code
    assert "-e DB_" not in code and "--env-file \"$IDENT" not in code
    assert "DB_RO_(HOST|PORT|USER|PASSWORD|NAME)" in code and "chmod 400" in code and "/secrets/ro.env:ro" in code


def test_sbatch_storage_root_ro_and_staging_only_rw():
    text = SBATCH.read_text(encoding="utf-8")
    mounts = [x for x in code_lines() if '"$SYNTH:' in x or '"$STAGING:' in x]
    assert any('-v "$SYNTH:$SYNTH:ro"' in x for x in mounts)
    for x in mounts:
        if '"$SYNTH:' in x:
            assert ':ro"' in x, x                                       # 저장소 루트 마운트는 전부 읽기 전용
    assert '-v "$STAGING:$STAGING"' in text and '"$STAGING:$STAGING:' not in text   # staging 은 쓰기 가능으로(접미사 없음) — 이 마운트 하나뿐
    assert text.index('-v "$SYNTH:$SYNTH:ro"') < text.index('-v "$STAGING:$STAGING"')   # 부모 읽기 전용 다음에 자식 쓰기
    assert not [x for x in code_lines() if '"$PROJECT:' in x and ':ro' not in x]
    assert 'mkdir -p "$STAGING" "$RUN_DIR"' in text and text.index('mkdir -p "$STAGING"') < text.index("$(mounts)")   # 마운트를 쓰는 첫 docker run 보다 먼저


ALLOWED_DIRECTIVES = {"job-name", "partition", "gres", "cpus-per-task", "mem", "signal", "output"}


def test_sbatch_directives_are_whitelisted_no_requeue_no_time():
    """#SBATCH 지시어는 허용 목록뿐이다 — --requeue·--time·--array·--dependency·--begin 같은 것이 끼어들면(자동 재제출·시간 상한·다른 노드) 실패한다."""
    dirs = [x for x in sbatch_lines() if x.startswith("#SBATCH")]
    keys = [x.split()[1].split("=")[0].lstrip("-") for x in dirs]
    assert sorted(keys) == sorted(ALLOWED_DIRECTIVES), keys
    text = SBATCH.read_text(encoding="utf-8")
    for bad in ("--requeue", "scontrol", "scancel", "--open-mode=append", "--dependency", "--array", "--begin"):
        assert bad not in text, bad
    assert not [x for x in code_lines() if "sbatch" in x and not x.startswith("#SBATCH")]


def test_sbatch_mounts_src_and_config_only_never_project_or_env():
    """RS-01: 프로젝트 폴더 전체·.env 를 컨테이너에 넘기지 않는다(쓰기 계정·root·웹훅 키가 보이지 않는다)."""
    code = "\n".join(code_lines())
    assert '-v "$PROJECT/src:/app/src:ro"' in code and '-v "$PROJECT/$CONFIG:/app/$CONFIG:ro"' in code
    vs = [part for x in code_lines() for part in x.split(" -v ")[1:]]
    allowed_src = {"$PROJECT/src", "$PROJECT/$CONFIG", "$SYNTH", "$STAGING", "$HF_CACHE", "$REF_ROOT", "$CA"}   # 마운트 원본 허용 목록(전부 이름이 정해진 것)
    for v in vs:
        src = v.split()[0].strip('"').split(":")[0]
        assert src in allowed_src or src in ("$IDENT/passwd", "$IDENT/group", "$IDENT/ro.env"), v    # $PROJECT 통째·.env 는 목록에 없다
        assert "ENV_SRC" not in v and "$PROJECT/." not in v and src != "$PROJECT", v
    assert '"$PROJECT:/app' not in code and "$PROJECT:/app" not in code
    assert not [x for x in code_lines() if "-v" in x and "$IDENT" not in x and "$PROJECT:" in x]
    assert "_py()" in code and "--network none" in code.split("_py()")[1].split("}")[0] and '"$PROJECT/src:/app/src:ro"' in code.split("_py()")[1].split("}")[0]   # lib_gpu 의 _py(프로젝트 통째 마운트)를 덮어썼다
    assert "-e DB_" not in code and "ro.env:/secrets/ro.env:ro" in code


def test_sbatch_probe_failure_paths_exit_nonzero_and_clean_up():
    """RS-02: 마운트 시험(probe)은 GPU·서버·비밀보다 앞서고, 실패 경로마다 종료한다."""
    text = SBATCH.read_text(encoding="utf-8")
    assert text.index("probe_mounts; prc=$?") < text.index("start_servers || exit") and text.index("probe_mounts; prc=$?") < text.index("gpu_resolve ||")
    assert text.index("probe_mounts; prc=$?") < text.index("DB_RO_(HOST|PORT|USER|PASSWORD|NAME)=")
    body = text.split("probe_mounts() {")[1].split("\n}\n")[0]
    fails = [x for x in body.splitlines() if "PROBE FAIL" in x]
    assert len(fails) == 4 and all("exit 1" in x for x in fails), fails          # 실패 분기마다 exit 가 붙어 있다
    assert "rm -f '$SYNTH/.resynth_ro_probe'" in body and "Read-only file system" in body
    after = text.split("probe_mounts; prc=$?")[1].split("# ---- 비밀")[0]
    assert after.count("exit 2") == 2 and "rm -f \"$SYNTH/.resynth_ro_probe\"" in after and '[ "$prc" -eq 0 ] ||' in after
    assert "|| echo 'PROBE FAIL" not in text                                   # 「실패해도 echo 만 하고 계속」 형태 금지


FAKE_DOCKER = """#!{py}
import json, os, subprocess, sys
a = sys.argv[1:]
with open(os.environ["FAKE_LOG"], "a", encoding="utf-8") as f:
    f.write(json.dumps(a, ensure_ascii=False) + "\\n")
if a[:1] == ["run"] and "sh" in a and "-c" in a:
    sys.exit(subprocess.run(["sh", "-c", a[a.index("-c") + 1]]).returncode)    # probe: 호스트 sh 로 그대로 실행(가짜 touch 가 앞선 PATH)
sys.exit(0)
"""
FAKE_TOUCH = """#!/bin/sh
case "$1" in
  *.resynth_ro_probe) case "$FAKE_RO" in 1) echo "touch: cannot touch '$1': Read-only file system" >&2; exit 1 ;; perm) echo "touch: cannot touch '$1': Permission denied" >&2; exit 1 ;; esac ;;
  *.write_probe) [ "$FAKE_STAGING_FAIL" = 1 ] && { echo "touch: cannot touch '$1': No such file" >&2; exit 1; } ;;
esac
exec /usr/bin/touch "$@"
"""


def _fake_box(tmp_path, **env):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "docker").write_text(FAKE_DOCKER.format(py=sys.executable), encoding="utf-8")
    (bindir / "touch").write_text(FAKE_TOUCH, encoding="utf-8")
    for f in bindir.iterdir():
        f.chmod(0o755)
    synth = tmp_path / "store"
    run_dir = synth / "_resynth_staging" / "20261209" / "t"
    run_dir.mkdir(parents=True)
    (run_dir / "plan.jsonl").write_text("")
    log = tmp_path / "docker.log"
    log.write_text("")
    tmpdir = tmp_path / "tmp"
    tmpdir.mkdir()
    e = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", "PROJECT": str(PROJECT), "SYNTH": str(synth), "RUN_DIR": str(run_dir), "SLURM_JOB_ID": "9",
         "FAKE_LOG": str(log), "ENV_SRC": str(tmp_path / "no.env"), "TMPDIR": str(tmpdir), **env}
    return e, synth, run_dir, log


def _docker_calls(log: Path) -> list[list[str]]:
    return [json.loads(x) for x in log.read_text().splitlines() if x.strip()]


def test_sbatch_dry_run_mounts_with_fake_docker_never_expose_project_or_env(tmp_path):
    e, synth, run_dir, log = _fake_box(tmp_path)
    r = subprocess.run(["bash", str(SBATCH)], env=e, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, (r.stdout, r.stderr)
    runs = [c for c in _docker_calls(log) if c[:1] == ["run"]]
    assert len(runs) == 3                                                # synth·asr·measure dry-run
    allowed = {f"{PROJECT}/src:/app/src:ro", f"{PROJECT}/config.yaml:/app/config.yaml:ro", f"{synth}:{synth}:ro", f"{synth}/_resynth_staging:{synth}/_resynth_staging"}
    for c in runs:
        mounts = [c[i + 1] for i, a in enumerate(c) if a == "-v"]
        assert set(mounts) == allowed, mounts
        assert all(".env" not in m and not m.startswith(f"{PROJECT}:") for m in mounts) and "--network" in c and c[c.index("--network") + 1] == "none"


@pytest.mark.parametrize("env,expect", [({"FAKE_RO": "0"}, "PROBE FAIL: 저장소 루트에 쓰기가 됐다"), ({"FAKE_RO": "perm"}, "확인 불가"),
                                        ({"FAKE_RO": "1", "FAKE_STAGING_FAIL": "1"}, "staging 에 쓸 수 없다")])
def test_sbatch_probe_failure_exits_2_before_gpu_and_leaves_no_probe_file(tmp_path, env, expect):
    e, synth, run_dir, log = _fake_box(tmp_path, CONFIRM="1", **env)
    r = subprocess.run(["bash", str(SBATCH)], env=e, capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and expect in r.stdout and "합성을 시작하지 않는다" in r.stdout, (r.stdout, r.stderr)
    assert not (synth / ".resynth_ro_probe").exists() and not (run_dir / ".write_probe").exists()   # 시험 파일이 운영 루트에 남지 않는다
    assert "GPU" not in r.stdout and not [c for c in _docker_calls(log) if "-d" in c[:3]]            # GPU·서버 단계에 닿지 않았다
    assert list(synth.iterdir()) == [synth / "_resynth_staging"]


def test_sbatch_probe_ok_continues_to_next_stage(tmp_path):
    e, synth, run_dir, log = _fake_box(tmp_path, CONFIRM="1", FAKE_RO="1")
    r = subprocess.run(["bash", str(SBATCH)], env=e, capture_output=True, text=True, timeout=60)
    assert "PROBE OK: 저장소 루트 쓰기 거부" in r.stdout and "PROBE OK: staging 쓰기 가능" in r.stdout
    assert r.returncode == 3 and "DB_RO_" in r.stdout                    # 대조군: 시험을 통과하면 다음 단계(비밀 검사 — 키 없음 → 3)로 간다
    assert not (synth / ".resynth_ro_probe").exists() and not (run_dir / ".write_probe").exists()


def test_sbatch_one_gpu_one_server_and_dry_run_default():
    text = SBATCH.read_text(encoding="utf-8")
    assert "SSG_SERVERS_PER_GPU=1" in text and 'CONFIRM="${CONFIRM:-0}"' in text and '[ "$CONFIRM" != 1 ]' in text
    assert text.index('[ "$CONFIRM" != 1 ]') < text.index("gpu_resolve")   # dry-run 은 GPU·서버 이전에 끝난다
    assert "container:synth-sglang-$JOB-1" in text and "--confirm" in text
    assert text.count("--gpus") == 1                                      # asr 컨테이너만 GPU 를 직접 잡는다(합성은 서버 컨테이너가)


def _run_sbatch(tmp_path, mk_plan: bool, **env: str):
    synth = tmp_path / "store"
    run_dir = synth / "_resynth_staging" / "20261209" / "t"
    run_dir.mkdir(parents=True)
    if mk_plan:
        (run_dir / "plan.jsonl").write_text("")
    e = {**os.environ, "PROJECT": str(PROJECT), "SYNTH": str(synth), "RUN_DIR": str(run_dir), "SLURM_JOB_ID": "9"}
    e.update(env)
    return subprocess.run(["bash", str(SBATCH)], env=e, capture_output=True, text=True, timeout=60), synth


@pytest.mark.parametrize("env,msg", [({"RUN_DIR": ""}, "RUN_DIR"), ({"RUN_DIR": "/tmp/elsewhere"}, "하위"), ({"SHARD": "bad"}, "SHARD"),
                                     ({"SHARD": "3/3"}, "SHARD"), ({"SHARD": "0/0"}, "SHARD"), ({"ATTEMPT": "3"}, "ATTEMPT"), ({"MAX_UTTS": "x"}, "MAX_UTTS")])
def test_sbatch_early_refusals_exit_2(tmp_path, env, msg):
    r, synth = _run_sbatch(tmp_path, True, **env)
    assert r.returncode == 2 and msg in r.stdout, (r.stdout, r.stderr)
    assert not (synth / "audio").exists()


def test_sbatch_missing_plan_exit_2(tmp_path):
    r, _ = _run_sbatch(tmp_path, False)
    assert r.returncode == 2 and "plan.jsonl" in r.stdout


def test_sbatch_early_refusal_creates_nothing(tmp_path):
    synth = tmp_path / "store"
    synth.mkdir()
    r = subprocess.run(["bash", str(SBATCH)], env={**os.environ, "PROJECT": str(PROJECT), "SYNTH": str(synth), "RUN_DIR": str(synth / "_resynth_staging" / "d" / "t")},
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and "plan.jsonl" in r.stdout and list(synth.iterdir()) == []




MULTI = "첫째 문장입니다. 둘째 문장이에요? 셋째 문장입니다."
MULTI_PERIODS = "첫째 문장입니다, 둘째 문장이에요? 셋째 문장입니다."          # 마침표 → 쉼표 · ? 는 그대로 · 끝 마침표 유지
MULTI_QE = "첫째 문장입니다, 둘째 문장이에요, 셋째 문장입니다."              # 문장 중간 ? 도 쉼표 · 끝 마침표 유지


def _capture_tts_text(monkeypatch) -> dict[int, str]:
    """FakeTTSAdapter 가 받은 요청 문장을 utt_id → text 로 모은다(합성은 원래대로)."""
    seen: dict[int, str] = {}
    orig = FakeTTSAdapter.synthesize

    def spy(self, prompt, reqs, seed):
        for r in reqs:
            seen[r.utt_id] = r.text
        return orig(self, prompt, reqs, seed)

    monkeypatch.setattr(FakeTTSAdapter, "synthesize", spy)
    return seen


def _set_cfg_mode(world, mode: str) -> None:
    d = yaml.safe_load(world.cfg_path.read_text(encoding="utf-8"))
    d["planner"]["pron_punct"] = mode
    world.cfg_path.write_text(yaml.safe_dump(d, allow_unicode=True, sort_keys=False), encoding="utf-8")


def _ids_file(world, *ids: int) -> Path:
    p = world.tmp / "targets.txt"
    p.write_text("\n".join(str(i) for i in ids) + "\n", encoding="utf-8")
    return p


@pytest.mark.parametrize("mode,want", [("off", MULTI), ("periods", MULTI_PERIODS), ("periods_qe", MULTI_QE)])
def test_synth_applies_pron_punct_mode_to_tts_input_and_records_it(world, monkeypatch, mode, want):
    world.utts[1001]["pron"] = MULTI
    seen = _capture_tts_text(monkeypatch)
    assert world.plan("--confirm") == 0
    assert world.synth("--confirm", "--pron-punct", mode) == 0
    assert seen[1001] == want
    assert seen[1002] == world.utts[1002]["text"]                          # pron 없는 발화는 text 그대로(운영과 같다)
    by = {r["orig_utt_id"]: r for r in world.read("synth.jsonl")}
    assert by[1001]["pron_punct"] == mode and by[1001]["pron_changed"] is (want != MULTI)
    assert by[1002]["pron_punct"] == mode and by[1002]["pron_changed"] is False
    assert next(r for r in world.read("plan.jsonl") if r["orig_utt_id"] == 1001)["pron"] == MULTI   # plan 은 DB 원문 그대로


def test_synth_default_mode_is_config_planner_pron_punct(world, monkeypatch):
    world.utts[1001]["pron"] = MULTI
    seen = _capture_tts_text(monkeypatch)
    _set_cfg_mode(world, "periods_qe")
    assert world.plan("--confirm") == 0 and world.synth("--confirm", "--max-utts", "3") == 0
    assert seen[1001] == MULTI_QE
    assert {r["pron_punct"] for r in world.read("synth.jsonl")} == {"periods_qe"}
    seen.clear()
    _set_cfg_mode(world, "periods")
    assert world.synth("--confirm", "--attempt", "2", "--targets-file", str(_ids_file(world, 1001))) == 0
    assert seen[1001] == MULTI_PERIODS


def test_synth_cli_option_overrides_config_and_off_leaves_text_unchanged(world, monkeypatch):
    world.utts[1001]["pron"] = MULTI
    seen = _capture_tts_text(monkeypatch)
    _set_cfg_mode(world, "periods_qe")
    assert world.plan("--confirm") == 0 and world.synth("--confirm", "--pron-punct", "off", "--max-utts", "3") == 0
    assert seen[1001] == MULTI
    assert {r["pron_punct"] for r in world.read("synth.jsonl")} == {"off"}


def test_synth_rejects_unknown_pron_punct_mode(world, capsys):
    with pytest.raises(SystemExit) as e:
        world.synth("--pron-punct", "nope")
    assert e.value.code == 2 and "invalid choice" in capsys.readouterr().err


def test_synth_runtime_mode_resolution_and_validation():
    cfg = SimpleNamespace(planner=SimpleNamespace(pron_punct="nope"))
    with pytest.raises(rs.ConfigErr, match="pron_punct"):
        rs.SynthRuntime(cfg, None, None, None, "h")
    assert rs.SynthRuntime(cfg, None, None, None, "h", "off").pron_punct == "off"     # 명시 인자가 config 보다 앞선다
    cfg_ok = SimpleNamespace(planner=SimpleNamespace(pron_punct="periods"))
    assert rs.SynthRuntime(cfg_ok, None, None, None, "h").pron_punct == "periods"      # 인자 없으면 config 값


def test_ledger_and_summary_show_pron_punct(world):
    world.utts[1001]["pron"] = MULTI
    assert world.plan("--confirm") == 0 and world.synth("--confirm", "--pron-punct", "periods") == 0
    assert world.asr(ok_script(world), "--confirm") == 0 and world.stage("measure", "--confirm") == 0
    led = world.read("ledger.jsonl")
    assert len(led) == 15 and {r["pron_punct"] for r in led} == {"periods"}
    assert next(r for r in led if r["orig_utt_id"] == 1001)["pron_changed"] is True
    assert world.stage("report", "--confirm") == 0
    assert json.loads((world.run_dir / "summary.json").read_text(encoding="utf-8"))["by_pron_punct"] == {"periods": 15}


def test_adopted_file_does_not_claim_a_mode(world):
    assert world.plan("--confirm") == 0
    v = world.read("plan.jsonl")[0]
    write_flac(world.run_dir / v["speaker_id"] / f"{v['orig_utt_id']}.a1.flac", 0.8)   # 이번 모드로 만든 소리가 아님
    assert world.synth("--confirm", "--pron-punct", "periods") == 0
    by = {r["orig_utt_id"]: r for r in world.read("synth.jsonl")}
    assert by[v["orig_utt_id"]]["adopted"] is True and by[v["orig_utt_id"]]["pron_punct"] is None
    assert any(r["pron_punct"] == "periods" for r in by.values())


def test_build_ledger_row_carries_pron_punct_fields():
    r = rs.build_ledger_row(PLAN, _synth(pron_punct="periods_qe", pron_changed=True), None, None, lambda *a: {}, 100)
    assert r["pron_punct"] == "periods_qe" and r["pron_changed"] is True
    r2 = rs.build_ledger_row(PLAN, _synth(), None, None, lambda *a: {}, 100)         # 옛 장부(필드 없음)도 깨지지 않는다
    assert r2["pron_punct"] is None and r2["pron_changed"] is None
