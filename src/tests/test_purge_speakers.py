"""화자 지정 합성음 정리(scripts.purge_speakers) — 일회성 MySQL + 가짜 백엔드. 작업자·planner 가 **살아 있는** 채로 단계 A~F 를 돈다.

시나리오(`build`): 화자 t1·t2(대상)·n1·n2(비대상) · 작업자 W1 이 t1·t2·n1 을, W2 가 n2 를, W3 이 t1 만 합성(같은 시각 — W1 시간 행은 대상·비대상이 섞이고
W3 시간 행은 대상뿐) · t1 첫 배치 발화 하나는 실패 + 그 소리 보관 파일(_failed_audio) · t2 실패 발화 하나 → 재시도 요청 → 재시도 배치(pending, queued 연결) ·
t2 배치 하나는 통째 실패(failed) · pending: t1·n1 각 1 · t1 소진 표시 · 텍스트 샤드 1개(planner tick 시험용) · 작업자 행은 heartbeat 가 살아 있다.
비대상 보호를 시험하려고 비대상에도 같은 종류의 행을 둔다(판정 PS-05 — 정리가 WHERE 를 넓혀도 잡히게): n1 실패 발화 + 보관 파일 + 재시도 배치(pending, queued 연결) ·
n1 소진 표시 · W3 의 **다른 시**(2시간 전) 시간 행 = n2 배치(원장과 맞게) · W2.current_batch_id = n1 pending(대상이 아닌 배치), W3.current_batch_id = t1 배치(대상 — 비워져야 한다).
실제 규모 E2E(4,242명 등록)는 `test_purge_speakers_e2e.py`(opt-in `RUN_PURGE_E2E=1`).
"""

from __future__ import annotations

import itertools
import json
import os
import sys
import threading
import time
import uuid
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pymysql
import pytest
import soundfile as sf

from lib import bins as bins_mod
from lib import failures, repo
from lib.db import Db
from lib.lifecycle import GracefulStop
from lib.text import JsonlShardSource
from lib.tts.base import SpeakerRef
from lib.tts.fake import FakeTTSAdapter
from scripts import purge_speakers as ps
from scripts import purge_trial as pt
from scripts import register_speakers
from tests.conftest import make_text
from tests.dbkit import mk_config_dict, write_config, write_ref_audio, write_texts
from workflows import planner as pl
from workflows import synth_worker as sw

INFRA = "test-infra"
T1, T2, N1, N2 = "t1", "t2", "n1", "n2"
TARGETS = (T1, T2)
W1, W2, W3 = (f"{INFRA}/n/g0/p1/w{i}" for i in (1, 2, 3))
SNAP_TABLES = ("speakers", "text_shards", "batches", "utterances", "workers", "agg_worker_hourly", "agg_speaker_bin", "agg_daily",
               "planner_stats", "planner_reuse", "speaker_keys", "speaker_text_used", "utt_failures", "id_alloc", "gen_configs")
VOLATILE = {"updated_at", "last_heartbeat", "refreshed_at"}


def rows(db: Db, sql: str, args: tuple = ()) -> list[dict]:
    """조회."""
    return list(db.call_with_retry(lambda cur: (cur.execute(sql, args or None), cur.fetchall())[1]))


def run(db: Db, sql: str, args: tuple = ()) -> int:
    """쓰기(시나리오 조작)."""
    return db.call_with_retry(lambda cur: (cur.execute(sql, args or None), cur.rowcount)[1])


def one(db: Db, sql: str, args: tuple = ()) -> Any:
    """첫 행 첫 열."""
    r = rows(db, sql, args)
    return next(iter(r[0].values())) if r else None


def snapshot_db(db: Db, exclude: tuple[str, ...] = ()) -> dict[str, list[str]]:
    """전 표의 전 행(문자열화·정렬, 자동 갱신 시각 열 제외) — 「아무것도 안 바뀌었다」 비교용."""
    out = {}
    for t in SNAP_TABLES:
        if t in exclude:
            continue
        out[t] = sorted(repr(sorted((k, v) for k, v in r.items() if k not in VOLATILE)) for r in rows(db, f"SELECT * FROM {t}"))
    return out


def snapshot_fs(root: Path) -> list[tuple[str, int]]:
    """저장소 아래 모든 경로 + 크기(링크는 따라가지 않음)."""
    out = []
    for dp, dns, fns in os.walk(root, followlinks=False):
        for n in dns + fns:
            p = Path(dp) / n
            out.append((str(p.relative_to(root)), -1 if p.is_dir() and not p.is_symlink() else p.lstat().st_size))
    return sorted(out)


def full_mismatches(db: Db) -> list[str]:
    """전체 키 원장 대조(purge_trial 의 전수 대조 — 시험에서만)."""
    return db.call_with_retry(lambda cur: pt.ledger_mismatches(cur, INFRA))


@dataclass
class Sc:
    """시나리오 핸들."""

    db: Db
    root: Path
    tmp: Path
    cfg_path: Path
    cfg: Any
    ids: dict[str, int]
    spk_file: Path
    texts: Path
    journal: Path


def mk_worker(cfg: Any, db: Db, wid: str, fail_utt_ids: tuple[int, ...] = ()) -> sw.SynthWorker:
    """in-process 작업자(가짜 TTS). fail_utt_ids 의 발화는 합성 실패."""
    tts = sw.resolve_tts_cfg(replace(cfg.tts, backend_options={"fake": {"rate": 6.0, "fail_utt_ids": list(fail_utt_ids)}}))
    adapter = FakeTTSAdapter(tts)
    adapter.load()
    info = repo.WorkerInfo(wid, INFRA, "synth", "n", gpu_index="0", proc_index=1, tts_model=tts.tts_model, config_version=cfg.config_version)
    repo.upsert_worker(db, info)
    gid = repo.get_or_create_gen_config(db, tts.tts_model, cfg.config_version, sw.gen_params(cfg, tts, adapter, None))
    return sw.SynthWorker(cfg, db, adapter, info, GracefulStop(), gid, tts)


_seq = itertools.count()


def add(db: Db, cfg: Any, spk: str, n: int, tag: str, syl: tuple[int, ...] = (6, 18, 45)) -> int:
    """화자 spk 의 pending 배치(구간이 섞인 발화 n 개 — 1 s·3 s·7.5 s)."""
    its = []
    for j in range(n):
        k = syl[j % len(syl)] + (j // len(syl))
        est = k / 6
        its.append(repo.PlannedUtt(f"{tag}-{next(_seq)}", make_text(k), "news", k, est, bins_mod.bin_of(est, cfg.planner.length_bins)))
    return repo.insert_planned_batch(db, repo.BatchPlan(INFRA, spk, its[0].bin_id, tuple(its)), cfg.config_version)


def put_flac(path: Path) -> Path:
    """폴더까지 만들어 짧은 FLAC 을 쓴다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    return write_ref_audio(path)


def db_hour(db: Db, delta_h: int = 0) -> datetime:
    """DB 시각의 지금 시(정시) + delta_h."""
    return datetime.strptime(str(one(db, "SELECT DATE_FORMAT(NOW(), '%Y-%m-%d %H:00:00')")), "%Y-%m-%d %H:%M:%S") + timedelta(hours=delta_h)


def fake_commit(db: Db, bid: int, worker: str, done_at: datetime, hour: datetime, busy: float = 1.0) -> None:
    """pending 배치를 `repo.commit_synth` 와 같은 원장·집계 갱신으로 확정한다(파일 없이 · 발화 길이 1.25 s). synth_done_at 과 시간 행의 시를 **따로** 줄 수 있다 —
    작업자 확정이 정각 경계에서 두 NOW() 사이에 걸친 상황(판정 PS-04)을 그대로 만든다. done_at 과 hour 가 같은 시면 정상 확정과 같다."""
    b = rows(db, "SELECT speaker_id, CAST(est_audio_sec AS DOUBLE) AS est, first_utt_id AS f, last_utt_id AS l FROM batches WHERE batch_id=%s", (bid,))[0]
    us = rows(db, "SELECT utt_id, bin_id, CAST(est_sec AS DOUBLE) AS e, n_syllables FROM utterances WHERE utt_id BETWEEN %s AND %s ORDER BY utt_id",
              (b["f"], b["l"]))
    dur = repo.f32(1.25)
    audio = float(sum(dur for _ in us))

    def tx(cur: Any) -> None:
        cur.execute("UPDATE utterances SET status='synthesized', duration_sec=%s, synth_at=%s WHERE utt_id BETWEEN %s AND %s", (dur, done_at, b["f"], b["l"]))
        cur.execute("UPDATE batches SET status='synthesized', synth_done_at=%s, worker_id=%s, audio_sec=%s, file_bytes=0, n_ok=%s, n_failed=0,"
                    " cheap_pass_sec=0, claim_token=NULL WHERE batch_id=%s", (done_at, worker, audio, len(us), bid))
        cur.execute("INSERT INTO agg_worker_hourly (hour, worker_id, infra_id, role, batches, utt_ok, utt_fail, audio_sec, busy_sec, file_bytes)"
                    " VALUES (%s, %s, %s, 'synth', 1, %s, 0, %s, %s, 0) ON DUPLICATE KEY UPDATE batches=batches+1, utt_ok=utt_ok+VALUES(utt_ok),"
                    " audio_sec=audio_sec+VALUES(audio_sec), busy_sec=busy_sec+VALUES(busy_sec)", (hour, worker, INFRA, len(us), audio, busy))
        per: dict[int, list] = {}
        for bn, e in repo.split_est(float(b["est"]), [(int(u["bin_id"]), float(u["e"])) for u in us]).items():
            per.setdefault(bn, [0.0, 0.0, 0, 0])[0] = e
        for u in us:
            p = per.setdefault(int(u["bin_id"]), [0.0, 0.0, 0, 0])
            p[1] += dur
            p[2] += 1
            p[3] += int(u["n_syllables"])
        for bn, (e, sec, n, syl) in per.items():
            cur.execute("UPDATE agg_speaker_bin SET planned_sec=planned_sec-%s, synth_sec=synth_sec+%s, synth_utts=synth_utts+%s,"
                        " synth_syllables=synth_syllables+%s WHERE speaker_id=%s AND bin_id=%s", (e, sec, n, syl, b["speaker_id"], bn))

    db.call_with_retry(tx)


def first_utt(db: Db, bid: int) -> int:
    """배치 첫 발화 id."""
    return int(one(db, "SELECT first_utt_id FROM batches WHERE batch_id=%s", (bid,)))


def write_ids(path: Path, ids: tuple[str, ...]) -> Path:
    """화자 목록 파일(주석·빈 줄 포함)."""
    path.write_text("# 대상\n" + "\n".join(f"{s}   # 주석" if i == 0 else s for i, s in enumerate(ids)) + "\n\n", encoding="utf-8")
    return path


def build(tmp_path: Path, db: Db) -> Sc:
    """위 모듈 docstring 의 시나리오."""
    root = tmp_path / "store"
    root.mkdir()
    d = mk_config_dict(root, INFRA)
    d["infra"]["audio_subdir"] = "audio"
    path, cfg = write_config(tmp_path / "config.yaml", d)
    for s in (T1, T2, N1, N2):
        repo.register_speaker(db, INFRA, SpeakerRef(s, str(write_ref_audio(tmp_path / f"{s}.flac")), "참조 문장입니다."), cfg.planner.length_bins)
    ids: dict[str, int] = {}
    ids["t1a"] = add(db, cfg, T1, 4, "t1a")
    ids["t1b"] = add(db, cfg, T1, 3, "t1b")
    ids["n1a"] = add(db, cfg, N1, 4, "n1a")
    ids["t2a"] = add(db, cfg, T2, 3, "t2a")
    fail_t1, fail_t2, fail_n1 = first_utt(db, ids["t1a"]), first_utt(db, ids["t2a"]), first_utt(db, ids["n1a"])
    assert mk_worker(cfg, db, W1, (fail_t1, fail_t2, fail_n1)).run(once=True) == 0
    ids["n2a"] = add(db, cfg, N2, 3, "n2a")
    assert mk_worker(cfg, db, W2).run(once=True) == 0
    ids["t1c"] = add(db, cfg, T1, 2, "t1c")
    assert mk_worker(cfg, db, W3).run(once=True) == 0
    # 실패한 소리 보관(작업자가 거부한 소리를 옮겨 둔 상태를 그대로 만든다)
    rel = f"_failed_audio/{T1}/{ids['t1a']}/{fail_t1}.flac"
    put_flac(root / rel)
    run(db, "UPDATE utt_failures SET audio_path=%s WHERE utt_id=%s", (rel, fail_t1))
    rel_n = f"_failed_audio/{N1}/{ids['n1a']}/{fail_n1}.flac"                # 비대상 보관 파일(지우면 안 된다)
    put_flac(root / rel_n)
    run(db, "UPDATE utt_failures SET audio_path=%s WHERE utt_id=%s", (rel_n, fail_n1))
    ids["w3old"] = add(db, cfg, N2, 2, "w3old")                             # W3 의 다른 시(2시간 전) 시간 행 — 원장과 맞게
    old = db_hour(db, -2)
    fake_commit(db, ids["w3old"], W3, old + timedelta(minutes=10), old)
    # t2: 통째 실패한 배치(fail_batch — planned 역연산 포함)
    ids["t2f"] = add(db, cfg, T2, 2, "t2f")
    w = mk_worker(cfg, db, W1)
    cb = repo.claim_batch(db, INFRA, "pending", "synth_running", w.info)
    assert cb is not None and cb.batch_id == ids["t2f"] and repo.fail_batch(db, cb, "prompt: test")
    # t2: 실패 발화 재시도 → 재시도 배치(pending) + 원래 행 queued
    failures.request_retry(db, [fail_t2], requested_by="test")
    u = rows(db, "SELECT text_id, text, type, n_syllables, CAST(est_sec AS DOUBLE) AS e, bin_id FROM utterances WHERE utt_id=%s", (fail_t2,))[0]
    it = repo.PlannedUtt(u["text_id"], u["text"], u["type"], int(u["n_syllables"]), float(u["e"]), int(u["bin_id"]))
    ids["t2r"] = repo.insert_retry_batch(db, repo.BatchPlan(INFRA, T2, it.bin_id, (it,)), [fail_t2], cfg.config_version)
    failures.request_retry(db, [fail_n1], requested_by="test")             # 비대상 재시도 사슬(queued) — B·D 가 건드리면 안 된다
    u = rows(db, "SELECT text_id, text, type, n_syllables, CAST(est_sec AS DOUBLE) AS e, bin_id FROM utterances WHERE utt_id=%s", (fail_n1,))[0]
    it = repo.PlannedUtt(u["text_id"], u["text"], u["type"], int(u["n_syllables"]), float(u["e"]), int(u["bin_id"]))
    ids["n1r"] = repo.insert_retry_batch(db, repo.BatchPlan(INFRA, N1, it.bin_id, (it,)), [fail_n1], cfg.config_version)
    ids["t1p"] = add(db, cfg, T1, 3, "t1p")
    ids["n1p"] = add(db, cfg, N1, 3, "n1p")
    run(db, "UPDATE speaker_keys SET exh_lines=12345 WHERE speaker_id=%s", (T1,))
    run(db, "UPDATE speaker_keys SET exh_lines=777 WHERE speaker_id=%s", (N1,))
    texts = write_texts(tmp_path / "texts.jsonl", 400)
    repo.register_text_shard(db, INFRA, str(texts), 400)
    repo.refresh_agg_daily(db, INFRA)
    run(db, "UPDATE workers SET state='idle', last_heartbeat=NOW()")    # 살아 있다 — purge_trial 이면 거부할 상태
    run(db, "UPDATE workers SET current_batch_id=%s WHERE worker_id=%s", (ids["n1p"], W2))
    run(db, "UPDATE workers SET current_batch_id=%s WHERE worker_id=%s", (ids["t1c"], W3))
    ids["fail_t1"], ids["fail_t2"], ids["fail_n1"] = fail_t1, fail_t2, fail_n1
    return Sc(db, root, tmp_path, path, cfg, ids, write_ids(tmp_path / "ids.txt", TARGETS), texts, tmp_path / "journal.jsonl")


@pytest.fixture
def sc(tmp_path, mdb):
    """시나리오 + 환경변수(SSGT_)."""
    return build(tmp_path, mdb)


@pytest.fixture(autouse=True)
def _no_points():
    """주입 지점은 시험마다 비운다."""
    ps.POINTS.clear()
    yield
    ps.POINTS.clear()


def cli(sc: Sc, phase: str, *extra: str, ids: Path | None = None) -> int:
    """실제 CLI 진입점."""
    return ps.main([phase, "--config", str(sc.cfg_path), "--env-file", str(sc.tmp / "none.env"), "--speaker-file", str(ids or sc.spk_file),
                    "--journal", str(sc.journal), "--settle-sec", "0", "--poll-sec", "0.1", *extra])


def target_rows(db: Db) -> dict[str, int]:
    """대상 화자에 남은 행(표별)."""
    return db.call_with_retry(lambda cur: ps.residual(cur, TARGETS))


def target_files(sc: Sc) -> list[str]:
    """대상 화자 폴더의 파일."""
    return ps.leftover_files(sc.cfg, TARGETS)


def non_target(db: Db, touched: set[tuple[datetime, str]] = frozenset()) -> list:
    """비대상 화자의 모든 행(배치·발화·집계·실패·읽은 기록·소진 표시) + 대상과 무관한 작업자 행(W2)·시간 행(touched 밖 전부) — 정리 전후 같아야 한다."""
    q = [("batches", "SELECT * FROM batches WHERE speaker_id IN ('n1','n2') ORDER BY batch_id"),
         ("utterances", "SELECT * FROM utterances WHERE speaker_id IN ('n1','n2') ORDER BY utt_id"),
         ("agg", "SELECT * FROM agg_speaker_bin WHERE speaker_id IN ('n1','n2') ORDER BY speaker_id, bin_id"),
         ("fail", "SELECT * FROM utt_failures WHERE speaker_id IN ('n1','n2') ORDER BY utt_id"),
         ("used", "SELECT t.* FROM speaker_text_used t JOIN speaker_keys k USING (speaker_no) WHERE k.speaker_id IN ('n1','n2')"
                  " ORDER BY t.speaker_no, t.text_key"),
         ("spk", "SELECT speaker_id, ref_audio_sha256, active, meta FROM speakers ORDER BY speaker_id"),
         ("keys", "SELECT * FROM speaker_keys WHERE speaker_id IN ('n1','n2') ORDER BY speaker_no"),
         ("workers_other", "SELECT * FROM workers WHERE worker_id=%s"),
         ("text", "SELECT * FROM text_shards"), ("stats", "SELECT * FROM planner_stats"), ("reuse", "SELECT * FROM planner_reuse")]
    out = []
    for name, sql in q:
        args = (W2,) if "%s" in sql else ()
        out.append((name, [{k: v for k, v in r.items() if k not in VOLATILE and not (name == "spk" and k == "active")} for r in rows(db, sql, args)]))
    out.append(("hourly_untouched", [{k: v for k, v in r.items() if k not in VOLATILE} for r in rows(db, "SELECT * FROM agg_worker_hourly ORDER BY hour, worker_id")
                                     if (r["hour"], r["worker_id"]) not in touched]))
    return out


def deactivate_and_cancel(sc: Sc) -> None:
    """A → B."""
    assert cli(sc, "deactivate", "--confirm") == 0
    assert cli(sc, "cancel", "--confirm") == 0


# ---------------------------------------------------------------- 시나리오 · 순수 함수


def test_scenario_is_consistent(sc):
    """정리 전: 집계 == 원장(전수), 대상 화자에 배치·발화·실패·읽은 기록·파일이 있다, 작업자는 살아 있다."""
    assert full_mismatches(sc.db) == []
    r = target_rows(sc.db)
    assert r["batches"] == 7 and r["utt_failures"] == 2 and r["speaker_text_used"] > 0 and r["active"] == 2
    assert len(target_files(sc)) == 3 + 3 + 2 + 2 + 1                       # t1a 3 ok + t1b 3 + t1c 2 + t2a 2 + 보관 1
    assert one(sc.db, "SELECT COUNT(*) AS n FROM workers WHERE last_heartbeat >= NOW() - INTERVAL 60 SECOND") == 3
    st = {r["batch_id"]: r["status"] for r in rows(sc.db, "SELECT batch_id, status FROM batches")}
    assert st[sc.ids["t2f"]] == "failed" and st[sc.ids["t2r"]] == "pending" and st[sc.ids["t1p"]] == "pending"
    assert one(sc.db, "SELECT retry_state FROM utt_failures WHERE utt_id=%s", (sc.ids["fail_t2"],)) == "queued"


def test_read_speaker_file(tmp_path):
    """주석·빈 줄 무시, 형식 위반·중복·빈 목록·없는 파일은 ConfigError."""
    p = tmp_path / "a.txt"
    p.write_text("# x\n a1 # c\n\nb-2\n", encoding="utf-8")
    assert ps.read_speaker_file(p) == ["a1", "b-2"]
    for body in ("a1\na1\n", "a/b\n", "# only\n\n", "x" * 65 + "\n"):
        p.write_text(body, encoding="utf-8")
        with pytest.raises(ps.ConfigError):
            ps.read_speaker_file(p)
    with pytest.raises(ps.ConfigError):
        ps.read_speaker_file(tmp_path / "none.txt")


def test_cli_config_errors(sc, tmp_path):
    """설정 오류는 exit 2 — 목록 파일 형식·activate 에 --refs 없음·없는 refs·잘못된 숫자."""
    bad = tmp_path / "bad.txt"
    bad.write_text("t1\nt1\n", encoding="utf-8")
    assert cli(sc, "delete", ids=bad) == 2
    assert cli(sc, "activate", "--confirm") == 2
    assert cli(sc, "check", "--refs", str(tmp_path / "nope.jsonl")) == 2
    assert cli(sc, "cancel", "--group-size", "0") == 2


def test_unknown_or_foreign_speakers_refused(sc, tmp_path, capsys):
    """DB 에 없는 id·다른 인프라 화자가 섞이면 모든 단계 거부(exit 4) — 아무것도 안 바뀐다."""
    run(sc.db, "INSERT INTO speakers (speaker_id, infra_id, ref_audio_blob, ref_audio_sha256) VALUES ('x9', 'other-infra', 'b', REPEAT('0', 64))")
    db0 = snapshot_db(sc.db)
    for ids in (("t1", "ghost"), ("t1", "x9")):
        f = write_ids(tmp_path / f"{ids[1]}.txt", ids)
        for phase in ("deactivate", "cancel", "delete", "run"):
            assert cli(sc, phase, "--confirm", ids=f) == 4
    assert "DB 에 없는 화자" in capsys.readouterr().out and snapshot_db(sc.db) == db0
    assert cli(sc, "check", ids=write_ids(tmp_path / "g.txt", ("ghost",))) == 4


# ---------------------------------------------------------------- dry-run


def test_dry_run_changes_nothing_and_reports_scale(sc, capsys):
    """모든 단계의 dry-run: DB 전 표·저장소 전 경로 그대로. 규모(표별 행·파일·용량·시간·집계·살아 있는 배치)를 출력한다."""
    db0, fs0 = snapshot_db(sc.db), snapshot_fs(sc.root)
    assert cli(sc, "run") == 0
    out = capsys.readouterr().out
    assert "DRY-RUN" in out and "배치 7개" in out and "지울 것 11개" in out and "실패한 소리 보관 1" in out and "--confirm" in out
    assert "(참고 — 지금 상태에서 delete 를 하면) active=1 인 대상 2명" in out
    for phase in ("deactivate", "cancel", "wait", "delete", "activate"):
        cli(sc, phase, *(["--refs", str(sc.texts)] if phase == "activate" else []))
    assert cli(sc, "delete", "--json") == 4                                  # 활성이라 거부(dry-run 도 거부 사유를 종료 코드로)
    j = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert j["batches"] == 7 and j["pending"] == 2 and j["utt_failures"] == 2 and j["files"] == {"ok": 11} and j["active"] == 2
    assert j["agg_after"]["synth_utts"] == j["agg_before"]["synth_utts"] - 10 and j["synth_hours"] > 0
    assert any("active=1" in b for b in j["blockers"])
    assert snapshot_db(sc.db) == db0 and snapshot_fs(sc.root) == fs0
    assert not sc.journal.exists()                                           # dry-run 은 기록하지 않는다


def test_plan_runs_in_read_only_session(sc, monkeypatch):
    """계획은 읽기 전용 세션에서만 돈다 — 계획 코드가 쓰기를 시도해도 MySQL 이 막는다(1792)."""
    def evil(cur, *a, **k):
        cur.execute("DELETE FROM speakers")

    monkeypatch.setattr(ps, "build_plan", evil)
    with pytest.raises(pymysql.err.OperationalError) as e:
        ps.run_plan(sc.db.creds, INFRA, list(TARGETS), str(sc.root), 5, audio_subdir="audio")
    assert e.value.args[0] == 1792 and one(sc.db, "SELECT COUNT(*) FROM speakers") == 4


def test_dry_run_live_batches_listed(sc, capsys):
    """점유 중 배치는 목록으로 나온다(작업자·heartbeat)."""
    cb = claim_specific(sc, sc.ids["t1p"])
    capsys.readouterr()
    cli(sc, "wait", "--json")
    j = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert [x["batch_id"] for x in j["live"]] == [cb.batch_id] and j["live"][0]["worker_id"] == W1 and j["live"][0]["hb_age"] is not None


# ---------------------------------------------------------------- A (비활성) — planner 가 정말로 멈추는가


def test_deactivate_stops_planner_for_targets_only(sc):
    """A 뒤 planner tick 은 대상 화자에게 배치를 만들지 않고 비대상에게는 만든다(코드 경로 그대로 — speaker_bin_state 의 active=1). 멱등."""
    before = {r["batch_id"] for r in rows(sc.db, "SELECT batch_id FROM batches")}
    assert cli(sc, "deactivate", "--confirm") == 0
    assert one(sc.db, "SELECT COUNT(*) FROM speakers WHERE active=0") == 2
    p = pl.Planner(sc.cfg, sc.db, JsonlShardSource())
    rep = p.tick()
    new = rows(sc.db, "SELECT speaker_id FROM batches WHERE batch_id NOT IN (" + ",".join(str(b) for b in before) + ")")
    assert rep.created > 0 and {r["speaker_id"] for r in new} <= {N1, N2} and new
    assert cli(sc, "deactivate", "--confirm") == 0                            # 멱등
    rec = [json.loads(x) for x in sc.journal.read_text(encoding="utf-8").splitlines()]
    assert [r["result"]["deactivated"] for r in rec] == [2, 0] and rec[0]["phase"] == "deactivate" and rec[0]["exit"] == 0


def test_retry_request_of_inactive_speaker_is_refused_by_planner(sc):
    """비활성 화자의 재시도 요청은 planner 가 「비활성」으로 닫는다(새 배치를 만들지 않는다) — A 의 근거."""
    fail_t1 = sc.ids["fail_t1"]
    run(sc.db, "UPDATE utt_failures SET audio_path=NULL WHERE utt_id=%s", (fail_t1,))
    assert failures.request_retry(sc.db, [fail_t1], requested_by="t")["updated"] == 1
    assert cli(sc, "deactivate", "--confirm") == 0
    n0 = one(sc.db, "SELECT COUNT(*) FROM batches WHERE speaker_id=%s", (T1,))
    pl.Planner(sc.cfg, sc.db, JsonlShardSource()).tick()
    r = rows(sc.db, "SELECT retry_state, error FROM utt_failures WHERE utt_id=%s", (fail_t1,))[0]
    assert r["retry_state"] == "failed_again" and "비활성" in r["error"]
    assert one(sc.db, "SELECT COUNT(*) FROM batches WHERE speaker_id=%s", (T1,)) == n0


# ---------------------------------------------------------------- B (pending 취소)


def test_cancel_refused_while_active(sc, capsys):
    """active=1 이면 B 거부 — 아무것도 안 바뀐다."""
    db0 = snapshot_db(sc.db)
    assert cli(sc, "cancel", "--confirm") == 4
    assert "deactivate 를 먼저" in capsys.readouterr().out and snapshot_db(sc.db) == db0


def test_cancel_removes_only_unclaimed_target_pending(sc):
    """B: 대상의 pending(일반·재시도)만 지운다 — 점유된 대상 배치·비대상 pending 은 그대로, 재시도 연결은 닫힌다, 집계 == 원장."""
    assert cli(sc, "deactivate", "--confirm") == 0
    claim_specific(sc, sc.ids["t1p"])
    n1p = rows(sc.db, "SELECT * FROM batches WHERE batch_id=%s", (sc.ids["n1p"],))
    nt0 = non_target(sc.db)
    assert one(sc.db, "SELECT retry_state FROM utt_failures WHERE utt_id=%s", (sc.ids["fail_n1"],)) == "queued"
    assert cli(sc, "cancel", "--confirm") == 0
    assert non_target(sc.db) == nt0                                           # 비대상 재시도 사슬(queued)·소진 표시·작업자·시간 행 그대로
    assert one(sc.db, "SELECT COUNT(*) FROM batches WHERE batch_id=%s AND status='pending'", (sc.ids["n1r"],)) == 1
    left = {r["batch_id"]: r["status"] for r in rows(sc.db, "SELECT batch_id, status FROM batches WHERE speaker_id IN ('t1','t2')")}
    assert sc.ids["t2r"] not in left and left[sc.ids["t1p"]] == "synth_running"
    assert rows(sc.db, "SELECT * FROM batches WHERE batch_id=%s", (sc.ids["n1p"],)) == n1p
    assert one(sc.db, "SELECT COUNT(*) FROM utterances WHERE batch_id=%s", (sc.ids["t2r"],)) == 0
    f = rows(sc.db, "SELECT retry_state, retry_utt_id, error FROM utt_failures WHERE utt_id=%s", (sc.ids["fail_t2"],))[0]
    assert f["retry_state"] == "failed_again" and f["retry_utt_id"] is None and f["error"].startswith(failures.REFUSE_PREFIX + ps.CANCEL_REASON)
    assert full_mismatches(sc.db) == []
    assert cli(sc, "cancel", "--confirm") == 0                               # 멱등(남은 pending 없음)
    assert full_mismatches(sc.db) == []


def test_cancel_skips_rows_locked_by_a_claim(sc):
    """다른 트랜잭션(작업자의 점유 중)이 잠근 pending 은 건너뛴다(SKIP LOCKED — 기다리지 않는다). 풀린 뒤 다시 하면 지운다."""
    assert cli(sc, "deactivate", "--confirm") == 0
    conn = pymysql.connect(host=sc.db.creds.host, port=sc.db.creds.port, user=sc.db.creds.user, password=sc.db.creds.password,
                           database=sc.db.creds.database, autocommit=False)
    try:
        with conn.cursor() as c:
            c.execute("SELECT batch_id FROM batches WHERE batch_id=%s FOR UPDATE", (sc.ids["t1p"],))
        t0 = time.monotonic()
        assert cli(sc, "cancel", "--confirm", "--lock-wait-sec", "30") == 0
        assert time.monotonic() - t0 < 10
        left = {r["batch_id"] for r in rows(sc.db, "SELECT batch_id FROM batches WHERE status='pending' AND speaker_id IN ('t1','t2')")}
        assert left == {sc.ids["t1p"]}
    finally:
        conn.rollback()
        conn.close()
    assert cli(sc, "cancel", "--confirm") == 0
    assert one(sc.db, "SELECT COUNT(*) FROM batches WHERE status='pending' AND speaker_id IN ('t1','t2')") == 0
    assert full_mismatches(sc.db) == []


def test_cancel_lock_wait_timeout_refuses_and_rolls_back(sc, capsys):
    """대상 agg_speaker_bin 행을 남이 오래 잡고 있으면 잠금 대기 초과 → 재시도 뒤 exit 4, DB 는 그대로."""
    assert cli(sc, "deactivate", "--confirm") == 0
    db0 = snapshot_db(sc.db)
    conn = pymysql.connect(host=sc.db.creds.host, port=sc.db.creds.port, user=sc.db.creds.user, password=sc.db.creds.password,
                           database=sc.db.creds.database, autocommit=False)
    try:
        with conn.cursor() as c:
            c.execute("SELECT * FROM agg_speaker_bin WHERE speaker_id='t1' AND bin_id=1 FOR UPDATE")
        t0 = time.monotonic()
        assert cli(sc, "cancel", "--confirm", "--lock-wait-sec", "1", "--tx-retries", "1") == 4
        assert time.monotonic() - t0 < 15                                    # 잠금 대기 1 s × 2 회 + 뒤로 물림 — 기본 50 s 가 걸리면 넘는다
    finally:
        conn.rollback()
        conn.close()
    assert "잠금 대기 초과" in capsys.readouterr().out and snapshot_db(sc.db) == db0


# ---------------------------------------------------------------- C (대기)


def claim_specific(sc: Sc, bid: int, wid: str = W1) -> repo.ClaimedBatch:
    """그 pending 배치를 작업자 wid 가 막 점유한 상태로(claim_batch 와 같은 열) — ClaimedBatch 를 돌려준다(그대로 process_batch 가능)."""
    mk_worker(sc.cfg, sc.db, wid)
    token = uuid.uuid4().hex
    assert run(sc.db, "UPDATE batches SET status='synth_running', claim_token=%s, worker_id=%s, node='n', gpu_index='0', claimed_at=NOW(),"
                      " heartbeat_at=NOW() WHERE batch_id=%s AND status='pending'", (token, wid, bid)) == 1
    r = rows(sc.db, "SELECT speaker_id, bin_id, n_utts, first_utt_id, last_utt_id, CAST(est_audio_sec AS DOUBLE) AS e, attempt FROM batches"
                    " WHERE batch_id=%s", (bid,))[0]
    return repo.ClaimedBatch(bid, INFRA, r["speaker_id"], int(r["bin_id"]), int(r["n_utts"]), int(r["first_utt_id"]), int(r["last_utt_id"]),
                             float(r["e"]), token, int(r["attempt"]))


def _claim_target(sc: Sc) -> repo.ClaimedBatch:
    """대상 pending(t1p)을 작업자 W1 이 점유한 상태로."""
    return claim_specific(sc, sc.ids["t1p"])


def test_wait_times_out_with_live_batch_then_finishes(sc, capsys):
    """C: 점유 배치가 있으면 --wait-sec 뒤 exit 4(아무것도 안 지움), 작업자가 확정하면 exit 0. --confirm 이면 그 사이 pending 도 취소."""
    assert cli(sc, "deactivate", "--confirm") == 0
    cb = _claim_target(sc)
    assert cli(sc, "wait", "--confirm", "--wait-sec", "0.5") == 4
    assert one(sc.db, "SELECT COUNT(*) FROM batches WHERE batch_id=%s", (sc.ids["t2r"],)) == 0     # 매 회 B
    assert "timeout" in capsys.readouterr().out
    w = mk_worker(sc.cfg, sc.db, W1)
    assert w.process_batch(cb) == sw.COMMITTED
    assert cli(sc, "wait", "--confirm", "--wait-sec", "5") == 0
    assert full_mismatches(sc.db) == []


def test_wait_cancels_requeued_batch(sc):
    """회수로 pending 에 돌아온 대상 배치는 C(--confirm)가 지운다 — 작업자가 다시 집기 전에."""
    assert cli(sc, "deactivate", "--confirm") == 0
    cb = _claim_target(sc)
    calls = {"n": 0}

    def fake_sleep(sec: float) -> None:
        calls["n"] += 1
        run(sc.db, "UPDATE batches SET status='pending', claim_token=NULL WHERE batch_id=%s", (cb.batch_id,))   # 회수 흉내

    db = ps.make_rw_db(sc.db.creds, 5, 10)
    try:
        code, res = ps.do_wait(sc.db.creds, db, sc.cfg, TARGETS, 30, 0.01, 1, 2, sleep=fake_sleep)
    finally:
        db.close()
    assert code == 0 and calls["n"] == 1 and res["cancelled"]["cancelled_batches"] >= 1
    assert one(sc.db, "SELECT COUNT(*) FROM batches WHERE batch_id=%s", (cb.batch_id,)) == 0
    assert full_mismatches(sc.db) == []


# ---------------------------------------------------------------- D (삭제) — 거부


def _refused_unchanged(sc: Sc, *extra: str) -> str:
    db0, fs0 = snapshot_db(sc.db), snapshot_fs(sc.root)
    assert cli(sc, "delete", "--confirm", *extra) == 4
    assert snapshot_db(sc.db) == db0 and snapshot_fs(sc.root) == fs0
    return ""


def test_delete_refused_while_active(sc, capsys):
    """대상이 active=1 인 채 삭제 단계 → 거부."""
    _refused_unchanged(sc)
    assert "active=1 인 대상 2명" in capsys.readouterr().out


def test_delete_refused_with_live_batch(sc, capsys):
    """⑥ 점유 배치가 남은 채 삭제 단계 → 거부(목록 표시), 끝난 뒤에는 된다."""
    assert cli(sc, "deactivate", "--confirm") == 0
    cb = _claim_target(sc)
    capsys.readouterr()
    _refused_unchanged(sc)
    assert "점유 중인 배치 1개" in capsys.readouterr().out
    assert mk_worker(sc.cfg, sc.db, W1).process_batch(cb) == sw.COMMITTED
    deactivate_and_cancel(sc)
    assert cli(sc, "delete", "--confirm") == 0


@pytest.mark.parametrize("case", ["mixed", "premismatch", "premismatch_syl", "premismatch_planned", "hourly_premismatch", "hourly_fail", "hourly_fb",
                                  "hourly_sec", "dangling", "dangling_rev", "qc", "unsupported", "no_done_at", "orphan_utt", "live_qc"])
def test_delete_refusals(sc, case, capsys):
    """거부 조건마다: exit 4, DB·파일 무변경. (섞인 배치 · 집계가 이미 어긋남 · 대상 아닌 실패 행이 지울 발화를 가리킴 · QC 열 · QC 상태 · 시간 키 없음 · 배치 밖 발화)"""
    deactivate_and_cancel(sc)
    t1a = sc.ids["t1a"]
    if case == "mixed":                                                     # 실패 발화(합성 원장에 안 잡힘)라 다른 거부 사유가 같이 걸리지 않는다
        run(sc.db, "UPDATE utterances SET speaker_id='n1' WHERE utt_id=%s", (sc.ids["fail_t1"],))
    elif case == "premismatch":
        run(sc.db, "UPDATE agg_speaker_bin SET synth_utts=synth_utts+1 WHERE speaker_id='t1' AND bin_id=1")
    elif case == "premismatch_syl":
        run(sc.db, "UPDATE agg_speaker_bin SET synth_syllables=synth_syllables+1 WHERE speaker_id='t1' AND bin_id=1")
    elif case == "premismatch_planned":
        run(sc.db, "UPDATE agg_speaker_bin SET planned_sec=planned_sec+3 WHERE speaker_id='t2' AND bin_id=0")
    elif case == "hourly_premismatch":
        run(sc.db, "UPDATE agg_worker_hourly SET utt_ok=utt_ok+1 WHERE worker_id=%s AND hour=%s", (W1, db_hour(sc.db)))
    elif case == "hourly_fail":
        run(sc.db, "UPDATE agg_worker_hourly SET utt_fail=utt_fail+1 WHERE worker_id=%s AND hour=%s", (W1, db_hour(sc.db)))
    elif case == "hourly_fb":
        run(sc.db, "UPDATE agg_worker_hourly SET file_bytes=file_bytes+1 WHERE worker_id=%s AND hour=%s", (W1, db_hour(sc.db)))
    elif case == "hourly_sec":
        run(sc.db, "UPDATE agg_worker_hourly SET audio_sec=audio_sec+0.5 WHERE worker_id=%s AND hour=%s", (W3, db_hour(sc.db)))
    elif case == "dangling_rev":                                             # 대상 실패 행 → 비대상 발화(PS-03)
        run(sc.db, "UPDATE utt_failures SET retry_utt_id=%s WHERE utt_id=%s", (first_utt(sc.db, sc.ids["n1a"]) + 1, sc.ids["fail_t1"]))
    elif case == "live_qc":                                                  # qc_running 도 점유다(K12)
        run(sc.db, "UPDATE batches SET status='qc_running' WHERE batch_id=%s", (sc.ids["t1b"],))
    elif case == "dangling":                                                 # 비대상 실패 행(n1, queued) → 대상 발화
        run(sc.db, "UPDATE utt_failures SET retry_utt_id=%s WHERE utt_id=%s", (first_utt(sc.db, t1a) + 2, sc.ids["fail_n1"]))
    elif case == "qc":
        run(sc.db, "UPDATE agg_speaker_bin SET pass_sec=1 WHERE speaker_id='t2' AND bin_id=0")
    elif case == "unsupported":
        run(sc.db, "UPDATE batches SET status='qc_done' WHERE batch_id=%s", (sc.ids["t1b"],))
    elif case == "no_done_at":
        run(sc.db, "UPDATE batches SET synth_done_at=NULL WHERE batch_id=%s", (sc.ids["t1b"],))
    elif case == "orphan_utt":
        run(sc.db, "UPDATE utterances SET batch_id=999999 WHERE utt_id=%s", (first_utt(sc.db, t1a) + 1,))
    capsys.readouterr()
    _refused_unchanged(sc)
    out = capsys.readouterr().out
    hr = "정리 전부터 시간 집계가 원장과 어긋난 키"
    want = {"mixed": "대상이 아닌 화자의 발화", "premismatch": "정리 전부터 집계가 원장과 어긋난 키", "premismatch_syl": "synth_syllables",
            "premismatch_planned": "planned_sec", "hourly_premismatch": hr, "hourly_fail": "utt_fail", "hourly_fb": "file_bytes", "hourly_sec": "audio_sec",
            "dangling": "대상이 아닌 화자의 실패 행", "dangling_rev": "대상 실패 행 1건이 대상이 아닌 화자의 발화", "qc": "qc_sec·pass_sec",
            "unsupported": "QC 단계(qc_done)", "no_done_at": "synth_done_at/worker_id 가 없다", "orphan_utt": "원장 불일치", "live_qc": "점유 중인 배치"}[case]
    assert "거부 사유" in out and want in out, out


@pytest.mark.parametrize("kind", ["symlink_file", "symlink_dir", "outside", "not_regular", "bad_form"])
def test_delete_refuses_dangerous_paths(sc, kind):
    """DB 에 적힌 경로가 위험하면(링크·밖·일반 파일 아님·형식 위반) 하나도 지우지 않는다."""
    deactivate_and_cancel(sc)
    rel = rows(sc.db, "SELECT filepath FROM utterances WHERE batch_id=%s AND filepath IS NOT NULL LIMIT 1", (sc.ids["t1b"],))[0]["filepath"]
    p = sc.root / rel
    outside = sc.tmp / "outside.flac"
    outside.write_bytes(b"OUT")
    if kind == "symlink_file":
        p.unlink()
        p.symlink_to(outside)
    elif kind == "symlink_dir":
        real = sc.tmp / "realdir"
        os.rename(p.parent, real)
        p.parent.symlink_to(real)
    elif kind == "outside":
        run(sc.db, "UPDATE utterances SET filepath='../outside.flac' WHERE filepath=%s", (rel,))
    elif kind == "not_regular":
        p.unlink()
        p.mkdir()
    elif kind == "bad_form":
        run(sc.db, "UPDATE utterances SET filepath='audio/t1/x/y.wav' WHERE filepath=%s", (rel,))
    _refused_unchanged(sc)
    assert outside.read_bytes() == b"OUT"


# ---------------------------------------------------------------- D (삭제) — 정상·멱등·재개


def test_delete_removes_targets_and_keeps_everything_else_exact(sc, capsys):
    """② A·B·D: 대상 화자 행 0·파일 0, 구간 행은 남아 0, 비대상 행(소진 표시·재시도 사슬·작업자 W2·다른 시간 행 포함)·집계 무변경, 시간·일별 집계 = 원장,
    화자·번호·텍스트 장부 유지, 비대상 보관 파일 유지, 대상 배치를 가리키던 작업자 행만 비워진다."""
    touched = set(ps.run_plan(sc.db.creds, INFRA, list(TARGETS), str(sc.root), 5, False, audio_subdir="audio").hourly)
    assert touched == {(db_hour(sc.db), W1), (db_hour(sc.db), W3)}
    nt0 = non_target(sc.db, touched)
    w3old = rows(sc.db, "SELECT * FROM agg_worker_hourly WHERE worker_id=%s AND hour=%s", (W3, db_hour(sc.db, -2)))
    spk0 = rows(sc.db, "SELECT speaker_id, ref_audio_sha256, MD5(ref_audio_blob) AS m FROM speakers ORDER BY speaker_id")
    keys0 = rows(sc.db, "SELECT speaker_id, speaker_no FROM speaker_keys ORDER BY speaker_no")
    w1_0 = rows(sc.db, "SELECT * FROM agg_worker_hourly WHERE worker_id=%s", (W1,))[0]
    n1a_sec = float(one(sc.db, "SELECT CAST(audio_sec AS DOUBLE) FROM batches WHERE batch_id=%s", (sc.ids["n1a"],)))
    gone_sec = float(one(sc.db, "SELECT SUM(CAST(audio_sec AS DOUBLE)) FROM batches WHERE worker_id=%s AND status='synthesized' AND speaker_id IN ('t1','t2')", (W1,)))
    deactivate_and_cancel(sc)
    capsys.readouterr()
    assert cli(sc, "delete", "--confirm") == 0
    out = capsys.readouterr().out
    assert "CONFIRM" in out and '"deleted": 11' in out
    r = target_rows(sc.db)
    assert {k: v for k, v in r.items() if k != "active"} == {k: 0 for k in r if k != "active"} and r["active"] == 0
    assert target_files(sc) == []
    assert not (sc.root / "audio" / T1).exists() and not (sc.root / "_failed_audio" / T1).exists()
    assert (sc.root / "_failed_audio").is_dir() and (sc.root / "audio").is_dir()
    assert one(sc.db, "SELECT COUNT(*) FROM agg_speaker_bin WHERE speaker_id IN ('t1','t2')") == 2 * len(sc.cfg.planner.length_bins)
    assert non_target(sc.db, touched) == nt0
    assert one(sc.db, "SELECT current_batch_id FROM workers WHERE worker_id=%s", (W3,)) is None                    # 대상 배치를 가리키던 행만
    assert one(sc.db, "SELECT current_batch_id FROM workers WHERE worker_id=%s", (W2,)) == sc.ids["n1p"]
    assert (sc.root / f"_failed_audio/{N1}/{sc.ids['n1a']}/{sc.ids['fail_n1']}.flac").is_file()
    assert rows(sc.db, "SELECT speaker_id, ref_audio_sha256, MD5(ref_audio_blob) AS m FROM speakers ORDER BY speaker_id") == spk0
    assert rows(sc.db, "SELECT speaker_id, speaker_no FROM speaker_keys ORDER BY speaker_no") == keys0
    assert full_mismatches(sc.db) == []
    # 시간 행: W1(섞임) → n1a 만 남고 busy 는 비례 배분, W3(대상뿐) → 행 삭제, W2(비대상) → 그대로
    w1 = rows(sc.db, "SELECT * FROM agg_worker_hourly WHERE worker_id=%s", (W1,))[0]
    assert w1["batches"] == 1 and w1["audio_sec"] == pytest.approx(n1a_sec)
    assert w1["busy_sec"] == pytest.approx(w1_0["busy_sec"] * n1a_sec / (n1a_sec + gone_sec))
    assert rows(sc.db, "SELECT * FROM agg_worker_hourly WHERE worker_id=%s", (W3,)) == w3old and w3old    # W3: 대상뿐인 시만 지우고 다른 시는 그대로
    daily = {str(r["day"]): r for r in rows(sc.db, "SELECT * FROM agg_daily")}
    exp = rows(sc.db, "SELECT DATE(hour) AS d, SUM(audio_sec) AS s, SUM(utt_ok) AS ok, SUM(batches) AS b, SUM(file_bytes) AS fb,"
                      " SUM(busy_sec) AS busy FROM agg_worker_hourly GROUP BY DATE(hour)")
    assert set(daily) == {str(e["d"]) for e in exp}
    for e in exp:
        dr = daily[str(e["d"])]
        assert dr["synth_sec"] == pytest.approx(float(e["s"])) and dr["batches"] == int(e["b"])
        assert dr["busy_sec"] == pytest.approx(float(e["busy"])) and dr["file_bytes"] == int(e["fb"]) and dr["synth_utts"] == int(e["ok"])
    # 비대상 파일은 그대로
    files = {p.relative_to(sc.root).as_posix() for p in sc.root.rglob("*.flac")}
    db_paths = {r["filepath"] for r in rows(sc.db, "SELECT filepath FROM utterances WHERE filepath IS NOT NULL")}
    db_paths |= {r["audio_path"] for r in rows(sc.db, "SELECT audio_path FROM utt_failures WHERE audio_path IS NOT NULL")}
    assert files == db_paths and files
    rec = [json.loads(x) for x in sc.journal.read_text(encoding="utf-8").splitlines()]
    assert [x["phase"] for x in rec] == ["deactivate", "cancel", "delete"] and rec[-1]["result"]["delete"]["db"]["utterances"] > 0


def test_delete_is_idempotent(sc):
    """두 번째 실행은 대상 0 — 아무것도 바뀌지 않는다."""
    deactivate_and_cancel(sc)
    assert cli(sc, "delete", "--confirm") == 0
    db1, fs1 = snapshot_db(sc.db), snapshot_fs(sc.root)
    assert cli(sc, "delete", "--confirm") == 0
    assert snapshot_db(sc.db) == db1 and snapshot_fs(sc.root) == fs1


def test_delete_resumes_after_crash_between_files_and_db(sc):
    """첫 묶음의 파일을 지운 뒤 DB 전에 죽어도 같은 명령이 이어서 끝낸다(없는 파일은 「이미 없음」)."""
    deactivate_and_cancel(sc)

    def boom() -> None:
        raise SystemExit("죽음")

    ps.POINTS["after_files"] = boom
    with pytest.raises(SystemExit):
        cli(sc, "delete", "--confirm")
    assert one(sc.db, "SELECT COUNT(*) FROM utterances WHERE speaker_id='t1'") > 0       # DB 는 그대로, 파일은 없다
    assert not [f for f in target_files(sc) if f.startswith(("audio/t1/", "_failed_audio/t1/"))]
    ps.POINTS.clear()
    assert cli(sc, "delete", "--confirm") == 0
    assert all(v == 0 for v in target_rows(sc.db).values()) and target_files(sc) == [] and full_mismatches(sc.db) == []


def test_delete_replan_path_deletes_new_file(sc):
    """다시 계획: 잠금 뒤 파일 목록이 계획 밖이면 PlanChanged → 다음 시도에서 새 경로를 지운다(집계를 건드리지 않는 경로 바꿈)."""
    deactivate_and_cancel(sc)
    f = sc.ids["fail_t1"]
    new = f"audio/t1/{sc.ids['t1a']}/{f}.flac"                               # 실패 발화가 채택돼 정식 위치로 옮겨진 결과(그 발화 자신의 표준 경로)
    done = {"n": 0}

    def move() -> None:
        if done["n"]:
            return
        done["n"] += 1
        put_flac(sc.root / new)
        run(sc.db, "UPDATE utterances SET filepath=%s WHERE utt_id=%s", (new, f))

    ps.POINTS["after_files"] = move
    assert cli(sc, "delete", "--confirm") == 0
    assert done["n"] == 1 and not (sc.root / new).exists() and target_files(sc) == [] and full_mismatches(sc.db) == []


def test_delete_guard_rolls_back(sc, monkeypatch):
    """재계산이 틀리면(주입) 커밋 전 대조가 잡아 롤백 — exit 5, DB 는 그 묶음 전 상태(파일은 이미 지웠으니 다시 실행으로 이어간다)."""
    deactivate_and_cancel(sc)
    real = ps.recompute_sb

    def wrong(cur, infra, keys):
        real(cur, infra, keys)
        cur.execute("UPDATE agg_speaker_bin SET synth_utts=synth_utts+1 WHERE speaker_id=%s", (keys[0][0],))

    monkeypatch.setattr(ps, "recompute_sb", wrong)
    n0 = one(sc.db, "SELECT COUNT(*) FROM utterances WHERE speaker_id='t1'")
    assert cli(sc, "delete", "--confirm") == 5
    assert one(sc.db, "SELECT COUNT(*) FROM utterances WHERE speaker_id='t1'") == n0
    monkeypatch.setattr(ps, "recompute_sb", real)
    assert cli(sc, "delete", "--confirm") == 0 and full_mismatches(sc.db) == []


def test_delete_lock_timeout_refuses(sc):
    """D 의 잠금 대기 초과(남이 대상 배치를 쥐고 안 놓음) → 재시도 뒤 exit 4, 그 묶음 DB 롤백."""
    deactivate_and_cancel(sc)
    conn = pymysql.connect(host=sc.db.creds.host, port=sc.db.creds.port, user=sc.db.creds.user, password=sc.db.creds.password,
                           database=sc.db.creds.database, autocommit=False)
    try:
        with conn.cursor() as c:
            c.execute("SELECT * FROM batches WHERE batch_id=%s FOR UPDATE", (sc.ids["t1b"],))
        t0 = time.monotonic()
        assert cli(sc, "delete", "--confirm", "--lock-wait-sec", "1", "--tx-retries", "1") == 4
        assert time.monotonic() - t0 < 15
        assert one(sc.db, "SELECT COUNT(*) FROM batches WHERE speaker_id='t1'") > 0
    finally:
        conn.rollback()
        conn.close()
    assert cli(sc, "delete", "--confirm") == 0 and full_mismatches(sc.db) == []


def test_run_composite(sc):
    """run = A → B → C → D 한 명령."""
    assert cli(sc, "run", "--confirm", "--wait-sec", "5") == 0
    assert all(v == 0 for v in target_rows(sc.db).values()) and target_files(sc) == [] and full_mismatches(sc.db) == []


def test_run_stops_at_wait_timeout(sc):
    """run 에서 C 가 시간 초과면 D 를 하지 않는다(exit 4) — 합성된 대상 배치는 그대로, B(매 회)는 했다."""
    _claim_target(sc)
    assert cli(sc, "run", "--confirm", "--wait-sec", "0.3") == 4
    assert one(sc.db, "SELECT COUNT(*) FROM batches WHERE batch_id=%s", (sc.ids["t1b"],)) == 1
    assert one(sc.db, "SELECT COUNT(*) FROM batches WHERE batch_id=%s", (sc.ids["t2r"],)) == 0
    assert full_mismatches(sc.db) == []


# ---------------------------------------------------------------- E · F · check — 교체 등록과 재개


def write_new_refs(sc: Sc) -> Path:
    """대상 화자의 새(다른 바이트) 참조 음성 refs.jsonl(상대경로 audio — 등록 규칙 그대로)."""
    d = sc.tmp / "newrefs"
    (d / "refs").mkdir(parents=True)
    lines = []
    for s in TARGETS:
        write_ref_audio(d / "refs" / f"{s}.flac", sec=1.5)
        lines.append(json.dumps({"ref_speaker_id": s, "audio": f"refs/{s}.flac", "ref_text": "새 참조 문장입니다.", "ref_normalized": True},
                                ensure_ascii=False))
    p = d / "refs_new.jsonl"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def register(sc: Sc, refs: Path, *extra: str) -> tuple[int, dict]:
    """register_speakers CLI(교체 등록 E)."""
    import contextlib
    import io

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = register_speakers.main(["--config", str(sc.cfg_path), "--env-file", str(sc.tmp / "none.env"), "--file", str(refs), *extra])
    return code, json.loads(buf.getvalue().strip().splitlines()[-1])


def test_replace_flow_end_to_end(sc):
    """④ E 전에는 in_use, D 뒤 --replace 는 replaced(BLOB sha 새 값) → check(--refs) 통과 → F → planner 가 대상에게 다시 배치 → 작업자(재시작 없이)가 새 참조로 합성."""
    refs = write_new_refs(sc)
    code, out = register(sc, refs, "--replace")
    assert code == 1 and out["in_use"] == 2                                  # 합성된 배치가 있다 — 교체 거부(대조군)
    worker = mk_worker(sc.cfg, sc.db, W1)                                     # 같은 작업자 인스턴스를 교체 뒤에도 쓴다(재시작 없음)
    old_sha = {r["speaker_id"]: r["ref_audio_sha256"] for r in rows(sc.db, "SELECT speaker_id, ref_audio_sha256 FROM speakers")}
    worker.prompts.get(SpeakerRef(T1, None, "x", None, None, old_sha[T1]), lambda r: "old-prompt")
    deactivate_and_cancel(sc)
    assert cli(sc, "delete", "--confirm") == 0
    assert cli(sc, "check") == 0                                             # 교체 전 확인: 남은 행 0 · 비활성
    assert cli(sc, "check", "--refs", str(refs)) == 4                         # sha 는 아직 옛것
    assert cli(sc, "activate", "--confirm", "--refs", str(refs)) == 4         # 교체 전 활성화 거부
    code, out = register(sc, refs, "--replace")
    assert code == 0 and out["replaced"] == 2
    new_sha = {r["speaker_id"]: r["ref_audio_sha256"] for r in rows(sc.db, "SELECT speaker_id, ref_audio_sha256 FROM speakers")}
    for s in TARGETS:
        assert new_sha[s] != old_sha[s] and new_sha[s] == ps.file_sha256(refs.parent / "refs" / f"{s}.flac")
    for s in (N1, N2):
        assert new_sha[s] == old_sha[s]
    assert one(sc.db, "SELECT COUNT(*) FROM speakers WHERE active=0") == 2      # 교체는 active 를 건드리지 않는다
    assert cli(sc, "check", "--refs", str(refs)) == 0
    assert cli(sc, "activate", "--confirm", "--refs", str(refs)) == 0
    assert one(sc.db, "SELECT COUNT(*) FROM speakers WHERE active=1") == 4
    bid = add(sc.db, sc.cfg, T1, 2, "after")                                 # 교체 뒤 t1 배치
    builds0 = worker.prompts.builds
    assert worker.process_batch(claim_specific(sc, bid)) == sw.COMMITTED
    keys = list(worker.prompts._d)
    assert any(k[3] == T1 and k[4] == old_sha[T1] for k in keys) and any(k[3] == T1 and k[4] == new_sha[T1] for k in keys)
    assert worker.prompts.builds == builds0 + 1                              # sha 가 바뀌어 새 키로 다시 만들었다(작업자 재시작 불필요)
    p = pl.Planner(sc.cfg, sc.db, JsonlShardSource())
    p.tick()
    got = {r["speaker_id"] for r in rows(sc.db, "SELECT DISTINCT speaker_id FROM batches WHERE status='pending'")}
    assert set(TARGETS) <= got                                                # 구간 행이 남아 planner 가 다시 본다
    assert full_mismatches(sc.db) == []


def test_activate_refuses_with_remaining_batches_or_missing_bins(sc):
    """F: 배치가 남았거나 구간 행이 없으면 거부."""
    refs = write_new_refs(sc)
    deactivate_and_cancel(sc)
    assert cli(sc, "delete", "--confirm") == 0
    assert register(sc, refs, "--replace")[0] == 0
    run(sc.db, "DELETE FROM agg_speaker_bin WHERE speaker_id='t2' AND bin_id=4")
    assert cli(sc, "activate", "--confirm", "--refs", str(refs)) == 4
    run(sc.db, "INSERT INTO agg_speaker_bin (speaker_id, bin_id, infra_id) VALUES ('t2', 4, %s)", (INFRA,))
    add(sc.db, sc.cfg, T1, 2, "no-used")                                      # 배치만 남고 읽은 기록은 없는 상태 — 배치 조건만으로 거부해야 한다
    run(sc.db, "DELETE t FROM speaker_text_used t JOIN speaker_keys k USING (speaker_no) WHERE k.speaker_id='t1'")
    assert cli(sc, "activate", "--confirm", "--refs", str(refs)) == 4
    assert cli(sc, "cancel", "--confirm") == 0
    bid = add(sc.db, sc.cfg, T1, 2, "late")                                   # 비활성 뒤 늦게 생긴 배치(지난 tick)
    assert cli(sc, "activate", "--confirm", "--refs", str(refs)) == 4
    assert cli(sc, "check") == 4
    assert cli(sc, "cancel", "--confirm") == 0 and one(sc.db, "SELECT COUNT(*) FROM batches WHERE batch_id=%s", (bid,)) == 0
    assert cli(sc, "activate", "--confirm", "--refs", str(refs)) == 4         # B 만 하고 멈춘 상태 — 읽은 기록이 남아 거부(PS-09)
    assert one(sc.db, "SELECT COUNT(*) FROM speakers WHERE active=1") == 2
    assert cli(sc, "delete", "--confirm") == 0                                # 읽은 기록 정리
    assert cli(sc, "activate", "--confirm", "--refs", str(refs)) == 0
    assert cli(sc, "activate", "--refs", str(refs)) == 0                      # dry-run 미리보기


def test_expected_refs_problems(sc, tmp_path):
    """refs 에 대상이 없거나 줄이 깨졌으면 문제 목록."""
    p = tmp_path / "r.jsonl"
    p.write_text('{not json\n{"ref_speaker_id": "t1", "audio": "nope.flac", "ref_text": "x"}\n', encoding="utf-8")
    sha, probs = ps.expected_refs(str(p), sc.cfg, TARGETS)
    assert sha == {} and len(probs) == 3


# ---------------------------------------------------------------- 경합 — 작업자가 같은 집계 행에 계속 확정하는 동안 D


def _secs_to_next_hour(db: Db) -> float:
    return float(one(db, "SELECT 3600 - (MINUTE(NOW()) * 60 + SECOND(NOW()))"))


def _waits(db: Db) -> int:
    return int(one(db, "SELECT COUNT(*) FROM performance_schema.data_lock_waits"))


def contention_run(sc: Sc, n_pending: int = 120, pause: float = 0.6) -> dict[str, Any]:
    """대상 t1·t2 를 W1 이 지금 시각에 합성해 둔 상태에서, 별도 쓰레드가 비대상 n1 배치를 **같은 작업자 W1** 로(같은 시간 행) 계속 확정하고
    또 한 쓰레드가 planner 의 agg_daily 롤업을 계속 돌리는 동안 D 를 실행한다. 주입 지점에서 잠시 멈춰 그 창에 확정이 끼어들게 한다."""
    deactivate_and_cancel(sc)
    for i in range(n_pending):
        add(sc.db, sc.cfg, N1, 2, f"c{i}", syl=(6, 6))
    stop = threading.Event()
    stats: dict[str, Any] = {"commits": 0, "daily": 0, "waits_seen": 0, "errors": []}

    def writer() -> None:
        w = mk_worker(sc.cfg, sc.db, W1)
        try:
            while not stop.is_set():
                n = len(w.outcomes)
                w.run(max_batches=1, once=True)
                if len(w.outcomes) == n:                                     # 남은 pending 없음
                    time.sleep(0.01)
                elif w.outcomes[-1] == sw.COMMITTED:
                    stats["commits"] += 1
        except Exception as e:  # noqa: BLE001
            stats["errors"].append(repr(e))

    def daily() -> None:
        while not stop.is_set():
            try:
                repo.refresh_agg_daily(sc.db, INFRA)
                stats["daily"] += 1
            except Exception as e:  # noqa: BLE001
                stats["errors"].append(repr(e))
            time.sleep(0.02)

    def pause_and_watch() -> None:
        t_end = time.monotonic() + pause
        while time.monotonic() < t_end:
            stats["waits_seen"] = max(stats["waits_seen"], _waits(sc.db))
            time.sleep(0.05)

    ps.POINTS["before_hourly_lock"] = lambda: time.sleep(pause)            # 잠그기 전 창 — 확정이 끼어든다(RR 이면 스냅샷이 그 몫을 놓친다)
    ps.POINTS["after_hourly_ledger"] = pause_and_watch                     # 잠근 뒤 창 — 확정이 우리 잠금에서 기다린다(잠그지 않으면 덮어써 잃는다)
    th = [threading.Thread(target=writer), threading.Thread(target=daily)]
    for t in th:
        t.start()
    time.sleep(0.2)
    c0 = stats["commits"]
    code = cli(sc, "delete", "--confirm", "--group-size", "2", "--lock-wait-sec", "30")
    c1 = stats["commits"]
    time.sleep(0.3)
    stop.set()
    for t in th:
        t.join(timeout=60)
    repo.refresh_agg_daily(sc.db, INFRA)
    return {"code": code, "during": c1 - c0, **stats}


@pytest.fixture
def sc_hour(tmp_path, mdb):
    """정각 직전이면 다음 시각까지 기다린 뒤 시나리오(대상 합성과 경합 확정이 같은 시간 행에 들어가게)."""
    left = _secs_to_next_hour(mdb)
    if left < 20:
        time.sleep(left + 1)
    return build(tmp_path, mdb)


def test_contention_concurrent_commits_keep_ledger_exact(sc_hour):
    """③ 비대상 확정이 같은 (시, 작업자) 행·같은 날 행에 계속 들어오는 동안 D 를 해도 최종 집계 == 원장(전수), 대상 0, 잠금 경합이 실제로 일어났다."""
    sc = sc_hour
    r = contention_run(sc)
    assert r["code"] == 0 and not r["errors"], r
    assert r["during"] > 0 and r["waits_seen"] > 0, r                          # 경합: D 동안 확정이 들어왔고 우리 잠금에서 기다린 확정이 있었다
    assert full_mismatches(sc.db) == []
    assert all(v == 0 for v in target_rows(sc.db).values()) and target_files(sc) == []
    w1 = rows(sc.db, "SELECT * FROM agg_worker_hourly WHERE worker_id=%s", (W1,))
    led = rows(sc.db, "SELECT COUNT(*) AS n, SUM(n_ok) AS ok FROM batches WHERE worker_id=%s AND status='synthesized'", (W1,))[0]
    assert sum(int(x["batches"]) for x in w1) == int(led["n"]) and sum(int(x["utt_ok"]) for x in w1) == int(led["ok"])
    d = rows(sc.db, "SELECT SUM(batches) AS b FROM agg_daily")[0]["b"]
    assert int(d) == int(one(sc.db, "SELECT COUNT(*) FROM batches WHERE status='synthesized'"))


# ---------------------------------------------------------------- ⑤ 중간 실패(삭제 도중 계정 잠금) → 재개


def test_account_locked_mid_delete_then_resume(sc, monkeypatch):
    """두 번째 묶음의 파일을 지운 뒤 도구 계정을 잠그고 연결을 끊는다 → exit 3(DB 불가). 잠금을 풀고 같은 명령 → 완료, 집계 == 원장."""
    deactivate_and_cancel(sc)
    user, pw = f"pu{os.getpid() % 100000}", "pw-test-only"
    db_name = sc.db.creds.database
    run(sc.db, f"CREATE USER IF NOT EXISTS '{user}'@'%' IDENTIFIED BY '{pw}'")
    run(sc.db, f"GRANT ALL ON `{db_name}`.* TO '{user}'@'%'")
    monkeypatch.setenv("SSGT_USER", user)
    monkeypatch.setenv("SSGT_PASSWORD", pw)
    seen = {"n": 0}

    def lock_account() -> None:
        seen["n"] += 1
        if seen["n"] != 2:
            return
        run(sc.db, f"ALTER USER '{user}'@'%' ACCOUNT LOCK")
        for r in rows(sc.db, "SELECT id FROM information_schema.processlist WHERE user=%s", (user,)):
            run(sc.db, f"KILL {int(r['id'])}")

    ps.POINTS["after_files"] = lock_account
    try:
        assert cli(sc, "delete", "--confirm") == 3
        assert one(sc.db, "SELECT COUNT(*) FROM utterances WHERE speaker_id='t1'") == 0        # 첫 묶음(t1)은 끝났다
        assert one(sc.db, "SELECT COUNT(*) FROM utterances WHERE speaker_id='t2'") > 0         # 둘째(t2)는 DB 가 그대로 — 파일만 지워짐
        assert not [f for f in target_files(sc) if f.startswith("audio/t2/")]
        ps.POINTS.clear()
        run(sc.db, f"ALTER USER '{user}'@'%' ACCOUNT UNLOCK")
        assert cli(sc, "delete", "--confirm") == 0
        assert all(v == 0 for v in target_rows(sc.db).values()) and target_files(sc) == [] and full_mismatches(sc.db) == []
    finally:
        run(sc.db, f"DROP USER IF EXISTS '{user}'@'%'")


def test_run_tx_retries_lock_errors_then_gives_up():
    """run_tx: 1205·1213 은 다시 하고(성공하면 값), retries 를 넘으면 LockTimeout. 다른 오류는 그대로."""
    calls = {"n": 0}

    class FakeDb:
        retry_max_sec = 5

        def tx(self):
            import contextlib

            @contextlib.contextmanager
            def cm():
                yield None
            return cm()

    def flaky(_cur):
        calls["n"] += 1
        if calls["n"] < 3:
            raise pymysql.err.OperationalError(1213, "deadlock")
        return "ok"

    assert ps.run_tx(FakeDb(), flaky, retries=3, backoff_sec=0) == "ok" and calls["n"] == 3
    with pytest.raises(ps.LockTimeout):
        ps.run_tx(FakeDb(), lambda c: (_ for _ in ()).throw(pymysql.err.OperationalError(1205, "x")), retries=1, backoff_sec=0)
    with pytest.raises(pymysql.err.OperationalError):
        ps.run_tx(FakeDb(), lambda c: (_ for _ in ()).throw(pymysql.err.OperationalError(1054, "x")), retries=1, backoff_sec=0)
    with pytest.raises(ps.DBUnavailable):
        FakeDb.retry_max_sec = 0
        ps.run_tx(FakeDb(), lambda c: (_ for _ in ()).throw(pymysql.err.OperationalError(2003, "x")), retries=1, backoff_sec=0)


def test_failed_archive_audio_is_real_flac(sc):
    """시나리오 점검: 보관 파일·합성 파일이 실제 FLAC 이다(지우는 대상이 진짜 파일)."""
    rel = rows(sc.db, "SELECT audio_path FROM utt_failures WHERE audio_path IS NOT NULL")[0]["audio_path"]
    assert sf.info(str(sc.root / rel)).samplerate == 24000


# ---------------------------------------------------------------- 잠금 뒤 재확인(트랜잭션 안 — 계획 단계가 먼저 거르는 조건도 잠근 뒤 다시 본다)


def _gp(sc: Sc, spk: tuple[str, ...] = (T1,)) -> ps.Plan:
    return ps.run_plan(sc.db.creds, INFRA, list(spk), str(sc.root), 5, True, audio_subdir="audio")


def _apply(sc: Sc, fn) -> Any:
    rw = ps.make_rw_db(sc.db.creds, 2, 10)
    try:
        return ps.run_tx(rw, fn, 0)
    finally:
        rw.close()


@pytest.mark.parametrize("change,exc", [("active", ps.Refused), ("new_batch", ps.PlanChanged), ("new_failure", ps.PlanChanged),
                                        ("new_file", ps.Refused), ("foreign_file", ps.Refused), ("canon_new_file", ps.PlanChanged),
                                        ("sb_corrupt", ps.Refused), ("sb_corrupt_fb", ps.Refused), ("hourly_corrupt", ps.Refused),
                                        ("hourly_corrupt_sec", ps.Refused),
                                        ("used_added", ps.PlanChanged), ("utt_removed", ps.PlanChanged), ("sig_changed", ps.PlanChanged)])
def test_apply_delete_rechecks_under_lock(sc, change, exc):
    """계획 뒤 상태가 바뀌면 잠근 뒤 재확인이 잡아 롤백한다(무변경) — 비활성 · 새 배치 · 새 실패 행 · 계획 밖 파일 · 집계가 이미 어긋남 · 시간 집계 · 읽은 기록 · 발화 수."""
    deactivate_and_cancel(sc)
    gp = _gp(sc)
    assert not ps.blockers_for(gp, "delete") and not gp.empty
    b = sc.ids["t1b"]
    if change == "active":
        run(sc.db, "UPDATE speakers SET active=1 WHERE speaker_id='t1'")
    elif change == "new_batch":
        add(sc.db, sc.cfg, T1, 2, "late")
    elif change == "new_failure":
        run(sc.db, "INSERT INTO utt_failures (utt_id, infra_id, batch_id, speaker_id, text_id, error, error_kind, est_sec, n_syllables, failed_at)"
                   " VALUES (%s, %s, %s, 't1', 'x', 'e', 'other', 1, 6, NOW())", (first_utt(sc.db, b), INFRA, b))
    elif change == "new_file":                                               # 형식은 맞지만 그 발화의 경로가 아니다 → 거부(PS-01)
        u = first_utt(sc.db, b)
        run(sc.db, "UPDATE utterances SET filepath=%s WHERE utt_id=%s", (f"audio/t1/{b}/{u}9.flac", u))
    elif change == "foreign_file":                                           # 비대상 화자의 실제 파일 경로
        u = first_utt(sc.db, b)
        fp = rows(sc.db, "SELECT filepath FROM utterances WHERE speaker_id='n1' AND filepath IS NOT NULL LIMIT 1")[0]["filepath"]
        run(sc.db, "UPDATE utterances SET filepath=%s WHERE utt_id=%s", (fp, u))
    elif change == "canon_new_file":                                         # 그 발화 자신의 표준 경로인데 계획 밖(채택 처리가 소리를 옮김) → 다시 계획
        f = sc.ids["fail_t1"]
        run(sc.db, "UPDATE utterances SET filepath=%s WHERE utt_id=%s", (f"audio/t1/{sc.ids['t1a']}/{f}.flac", f))
    elif change == "sb_corrupt":
        run(sc.db, "UPDATE agg_speaker_bin SET synth_utts=synth_utts+1 WHERE speaker_id='t1' AND bin_id=1")
    elif change == "sb_corrupt_fb":
        run(sc.db, "UPDATE agg_speaker_bin SET file_bytes=file_bytes+1 WHERE speaker_id='t1' AND bin_id=1")
    elif change == "hourly_corrupt":
        run(sc.db, "UPDATE agg_worker_hourly SET utt_ok=utt_ok+1 WHERE worker_id=%s AND hour=%s", (W1, db_hour(sc.db)))
    elif change == "hourly_corrupt_sec":
        run(sc.db, "UPDATE agg_worker_hourly SET audio_sec=audio_sec+0.5 WHERE worker_id=%s AND hour=%s", (W1, db_hour(sc.db)))
    elif change == "used_added":
        no = one(sc.db, "SELECT speaker_no FROM speaker_keys WHERE speaker_id='t1'")
        run(sc.db, "INSERT INTO speaker_text_used (speaker_no, text_key) VALUES (%s, 42)", (no,))
    elif change == "utt_removed":
        gp.n_utts += 1                                                        # 계획이 센 발화 수와 삭제 행 수가 다르다
    elif change == "sig_changed":                                             # 상태·발화 수·범위는 그대로, n_failed 만 바뀜(배치 서명 재확인만 잡는다)
        run(sc.db, "UPDATE batches SET n_failed=n_failed+1 WHERE batch_id=%s", (b,))
    db0 = snapshot_db(sc.db)
    with pytest.raises(exc):
        _apply(sc, lambda cur: ps.apply_delete(cur, gp))
    assert snapshot_db(sc.db) == db0


def test_apply_delete_refuses_live_batch_under_lock(sc):
    """계획이 점유 배치를 담고 있어도(거부 사유를 건너뛴 호출) 잠근 뒤 다시 보고 거부한다."""
    assert cli(sc, "deactivate", "--confirm") == 0
    _claim_target(sc)
    gp = _gp(sc)
    assert gp.live and "live" not in gp.problems
    db0 = snapshot_db(sc.db)
    with pytest.raises(ps.Refused, match="점유"):
        _apply(sc, lambda cur: ps.apply_delete(cur, gp))
    assert snapshot_db(sc.db) == db0


@pytest.mark.parametrize("change", ["active", "mixed", "not_planned", "sb_corrupt"])
def test_apply_cancel_refusals_under_lock(sc, change):
    """B 의 트랜잭션 안 거부: 활성 · 대상 아닌 화자 발화가 섞임 · planned 가 아닌 발화 · 집계가 이미 어긋남 — 무변경."""
    if change != "active":
        assert cli(sc, "deactivate", "--confirm") == 0
    u = first_utt(sc.db, sc.ids["t1p"])
    if change == "mixed":
        run(sc.db, "UPDATE utterances SET speaker_id='n1' WHERE utt_id=%s", (u,))
    elif change == "not_planned":
        run(sc.db, "UPDATE utterances SET status='failed' WHERE utt_id=%s", (u,))
    elif change == "sb_corrupt":
        run(sc.db, "UPDATE agg_speaker_bin SET planned_sec=planned_sec+5 WHERE speaker_id='t1' AND bin_id=0")
    db0 = snapshot_db(sc.db)
    with pytest.raises(ps.Refused):
        _apply(sc, lambda cur: ps.apply_cancel(cur, INFRA, [T1]))
    assert snapshot_db(sc.db) == db0


def test_cancel_recomputes_planned_exactly(sc):
    """B 뒤 대상 화자 planned_sec = 남은 pending·synth_running 의 구간별 추정(재계산) — 점유 중인 배치의 몫은 남는다."""
    assert cli(sc, "deactivate", "--confirm") == 0
    cb = claim_specific(sc, sc.ids["t1p"])
    assert cli(sc, "cancel", "--confirm") == 0
    pl_t1 = float(one(sc.db, "SELECT SUM(planned_sec) FROM agg_speaker_bin WHERE speaker_id='t1'"))
    assert pl_t1 == pytest.approx(cb.est_audio_sec, rel=1e-6) and pl_t1 > 0
    assert float(one(sc.db, "SELECT SUM(planned_sec) FROM agg_speaker_bin WHERE speaker_id='t2'")) == 0.0


# ---------------------------------------------------------------- PS-01 경로 규칙 — 그 행 자신의 표준 경로만 지운다


def test_path_problems_rules():
    """지금 위치·옛 위치·보관 경로는 그 행의 (화자, 배치, 발화)와 정확히 같을 때만 통과 — 다른 화자·다른 배치·다른 발화·형식 위반 화자·중복은 거부."""
    assert ps.path_problems([(5, "t1", 2, "audio/t1/2/5.flac"), (6, "t1", 2, "t1/2/6.flac")], [(5, "t1", 2, "_failed_audio/t1/2/5.flac")], "audio") == []
    bad = ps.path_problems([(5, "t1", 2, "audio/n1/2/5.flac"), (6, "t1", 2, "audio/t1/2/5.flac"), (7, "t1", 3, "audio/t1/2/7.flac"),
                            (8, "bad id", 2, "audio/x/2/8.flac")], [(5, "t1", 2, "_failed_audio/n1/2/5.flac")], "audio")
    assert sum("표준 경로가 아니다" in b for b in bad) == 4 and sum("보관 경로가 아니다" in b for b in bad) == 1
    assert any("두 행 이상" in b for b in ps.path_problems([(5, "t1", 2, "audio/t1/2/5.flac")], [(9, "t1", 2, "audio/t1/2/5.flac")], "audio"))
    assert ps.path_problems([(5, "t1", 2, "audio/t1/2/5.flac")], [], "") != []        # audio_subdir 가 없으면 옛 위치(접두 없음)만
    assert ps.path_problems([(5, "t1", 2, None)], [(5, "t1", 2, None)], "audio") == []


def test_g1_target_row_pointing_at_non_target_file_is_refused(sc, capsys):
    """(g1) 대상 발화 filepath 에 비대상 화자의 실제 파일 경로 — dry-run 에서 거부 사유가 보이고 --confirm 도 아무것도 안 지운다(비대상 파일 무사)."""
    deactivate_and_cancel(sc)
    n_fp = rows(sc.db, "SELECT filepath FROM utterances WHERE speaker_id='n1' AND filepath IS NOT NULL LIMIT 1")[0]["filepath"]
    run(sc.db, "UPDATE utterances SET filepath=%s WHERE utt_id=%s", (n_fp, first_utt(sc.db, sc.ids["t1b"])))
    db0, fs0 = snapshot_db(sc.db), snapshot_fs(sc.root)
    capsys.readouterr()
    assert cli(sc, "delete") == 4
    assert "표준 경로가 아니다" in capsys.readouterr().out
    assert cli(sc, "delete", "--confirm") == 4 and cli(sc, "run", "--confirm") == 4
    assert snapshot_db(sc.db) == db0 and snapshot_fs(sc.root) == fs0 and (sc.root / n_fp).is_file()


def test_g1b_target_failure_pointing_at_non_target_archive_is_refused(sc, capsys):
    """(g1b) 대상 실패 행 audio_path 에 비대상 보관 파일 — 거부, 비대상 보관 파일과 그 폴더 무사."""
    deactivate_and_cancel(sc)
    rel_n = f"_failed_audio/{N1}/{sc.ids['n1a']}/{sc.ids['fail_n1']}.flac"
    run(sc.db, "UPDATE utt_failures SET audio_path=%s WHERE utt_id=%s", (rel_n, sc.ids["fail_t1"]))
    db0, fs0 = snapshot_db(sc.db), snapshot_fs(sc.root)
    capsys.readouterr()
    assert cli(sc, "delete") == 4
    assert "보관 경로가 아니다" in capsys.readouterr().out
    assert cli(sc, "delete", "--confirm") == 4
    assert snapshot_db(sc.db) == db0 and snapshot_fs(sc.root) == fs0 and (sc.root / rel_n).is_file()


# ---------------------------------------------------------------- PS-02 B 는 비대상 실패 행을 바꾸지 않는다


def test_h1_cancel_refuses_non_target_retry_link(sc, capsys):
    """(h1) 비대상 queued 실패 행이 대상 pending 발화를 가리키면 B 는 계획 단계·트랜잭션 안 모두 거부 — 비대상 행 무변경."""
    assert cli(sc, "deactivate", "--confirm") == 0
    run(sc.db, "UPDATE utt_failures SET retry_utt_id=%s WHERE utt_id=%s", (first_utt(sc.db, sc.ids["t1p"]), sc.ids["fail_n1"]))
    db0 = snapshot_db(sc.db)
    capsys.readouterr()
    assert cli(sc, "cancel") == 4
    assert "대상이 아닌 화자의 실패 행" in capsys.readouterr().out
    assert cli(sc, "cancel", "--confirm") == 4 and cli(sc, "wait", "--confirm", "--wait-sec", "1") == 4      # C 도 매 회 B 라 같은 거부
    assert snapshot_db(sc.db) == db0
    with pytest.raises(ps.Refused, match="대상이 아닌 화자의 실패 행"):        # 계획을 건너뛴 호출도 트랜잭션 안에서 같은 규칙
        _apply(sc, lambda cur: ps.apply_cancel(cur, INFRA, [T1]))
    assert snapshot_db(sc.db) == db0


# ---------------------------------------------------------------- 잠금 — 남이 같은 대상 행을 바꾸려는 경합(K05·K06·K07)


def _watch(db: Db, sec: float) -> int:
    """sec 동안 다른 세션의 잠금 대기 수 최대값(우리 잠금에서 기다린 트랜잭션이 있었는가)."""
    t_end, w = time.monotonic() + sec, 0
    while time.monotonic() < t_end:
        w = max(w, _waits(db))
        time.sleep(0.05)
    return w


def test_cancel_holds_target_bins_against_a_concurrent_commit(sc):
    """B 가 대상 구간 행을 잠근 채 원장을 다시 셀 때 같은 화자의 점유 배치 확정이 들어오면, 확정은 기다렸다가 증분한다 — 최종 집계 == 원장(전수)."""
    assert cli(sc, "deactivate", "--confirm") == 0
    cb = claim_specific(sc, sc.ids["t1p"])
    late = add(sc.db, sc.cfg, T1, 2, "late")                                  # t1 의 미점유 pending — B 가 t1 구간 행을 잠그게
    st: dict[str, Any] = {}

    def during() -> None:
        if st:
            return
        st["t"] = threading.Thread(target=lambda: st.__setitem__("out", mk_worker(sc.cfg, sc.db, W1).process_batch(cb)))
        st["t"].start()
        st["waits"] = _watch(sc.db, 1.0)

    ps.POINTS["sb_after_ledger"] = during
    assert cli(sc, "cancel", "--confirm") == 0
    st["t"].join(30)
    assert st["out"] == sw.COMMITTED and st["waits"] > 0, st
    assert one(sc.db, "SELECT COUNT(*) FROM batches WHERE batch_id=%s", (late,)) == 0
    assert full_mismatches(sc.db) == []


def test_delete_holds_target_bins_against_a_late_planner_batch(sc):
    """D 가 대상 구간 행을 잠근 사이 지난 tick 의 늦은 배치 삽입(같은 대상 화자)이 오면 삽입은 기다렸다가 증분한다 — 집계 == 원장, 남은 배치는 check 가 잡는다."""
    deactivate_and_cancel(sc)
    st: dict[str, Any] = {}

    def during() -> None:
        if st:
            return
        st["t"] = threading.Thread(target=lambda: st.__setitem__("bid", add(sc.db, sc.cfg, T1, 2, "stale")))
        st["t"].start()
        st["waits"] = _watch(sc.db, 1.0)

    ps.POINTS["sb_after_ledger"] = during
    assert cli(sc, "delete", "--confirm") == 0
    st["t"].join(30)
    assert "bid" in st and st["waits"] > 0, st
    assert full_mismatches(sc.db) == []
    assert cli(sc, "check") == 4                                              # 늦은 배치가 남았다 → 다시
    assert cli(sc, "cancel", "--confirm") == 0 and cli(sc, "delete", "--confirm") == 0 and cli(sc, "check") == 0


def test_delete_locks_target_batches_against_claims(sc):
    """D 트랜잭션은 대상 배치를 잠근다 — 그 사이 작업자의 점유(SKIP LOCKED)는 대상 pending 을 집지 못한다."""
    deactivate_and_cancel(sc)
    late = add(sc.db, sc.cfg, T1, 2, "late")                                  # 비활성 뒤 생긴 대상 pending(지난 tick)
    seen: dict[str, Any] = {}

    def probe() -> None:
        if seen:
            return
        c = pymysql.connect(host=sc.db.creds.host, port=sc.db.creds.port, user=sc.db.creds.user, password=sc.db.creds.password,
                            database=sc.db.creds.database, autocommit=False)
        try:
            with c.cursor() as cur:
                cur.execute("SELECT batch_id FROM batches WHERE batch_id=%s AND status='pending' FOR UPDATE SKIP LOCKED", (late,))
                seen["got"] = list(cur.fetchall())
        finally:
            c.rollback()
            c.close()

    ps.POINTS["after_batch_lock"] = probe
    assert cli(sc, "delete", "--confirm") == 0
    assert seen["got"] == [] and one(sc.db, "SELECT COUNT(*) FROM batches WHERE batch_id=%s", (late,)) == 0


def test_repair_holds_hourly_rows_against_a_concurrent_commit(sc):
    """repair 가 시간 행을 잠근 채 다시 셀 때 같은 (시, 작업자)로 확정이 들어와도 그 몫을 잃지 않는다."""
    deactivate_and_cancel(sc)
    H = db_hour(sc.db)
    split = add(sc.db, sc.cfg, N1, 2, "split")
    fake_commit(sc.db, split, W1, H + timedelta(minutes=59, seconds=59), H + timedelta(hours=1))
    other = add(sc.db, sc.cfg, N2, 2, "other")
    st: dict[str, Any] = {}

    def during() -> None:
        if st:
            return
        st["t"] = threading.Thread(target=lambda: st.__setitem__("ok", fake_commit(sc.db, other, W1, H + timedelta(minutes=30), H) or True))
        st["t"].start()
        st["waits"] = _watch(sc.db, 1.0)

    ps.POINTS["repair_after_ledger"] = during
    assert cli(sc, "repair", "--confirm") == 0
    st["t"].join(30)
    assert st.get("ok") and st["waits"] > 0, st
    assert full_mismatches(sc.db) == []


# ---------------------------------------------------------------- 순서 · check


def test_group_refusal_is_checked_before_its_files(sc):
    """(K13) 묶음 계획에서 새로 생긴 거부 사유는 그 묶음 파일을 지우기 전에 걸린다 — 첫 묶음(t1)을 지운 뒤 t2 가 활성이 되면 t2 파일은 그대로."""
    deactivate_and_cancel(sc)
    t2_files = [f for f in target_files(sc) if f.startswith(("audio/t2/", "_failed_audio/t2/"))]
    ps.POINTS["after_files"] = lambda: run(sc.db, "UPDATE speakers SET active=1 WHERE speaker_id='t2'")
    assert cli(sc, "delete", "--confirm") == 4
    assert t2_files and all((sc.root / f).is_file() for f in t2_files)
    assert one(sc.db, "SELECT COUNT(*) FROM utterances WHERE speaker_id='t1'") == 0 and one(sc.db, "SELECT COUNT(*) FROM utterances WHERE speaker_id='t2'") > 0


def test_check_counts_active(sc):
    """(K14) check 는 활성 대상을 남은 것으로 센다(exit 4)."""
    deactivate_and_cancel(sc)
    assert cli(sc, "delete", "--confirm") == 0 and cli(sc, "check") == 0
    run(sc.db, "UPDATE speakers SET active=1 WHERE speaker_id='t2'")
    assert cli(sc, "check") == 4


def test_wait_counts_qc_running_as_live(sc):
    """(K12) qc_running 도 점유 — C 는 기다리다 시간 초과."""
    assert cli(sc, "deactivate", "--confirm") == 0
    run(sc.db, "UPDATE batches SET status='qc_running' WHERE batch_id=%s", (sc.ids["t1b"],))
    assert cli(sc, "wait", "--wait-sec", "0.3") == 0                          # dry-run(바꾸지 않음)
    assert cli(sc, "wait", "--confirm", "--wait-sec", "0.3") == 4


# ---------------------------------------------------------------- PS-04 정각 경계 갈림 → repair → D 재개


def test_repair_fixes_preexisting_split_then_delete(sc, capsys):
    """이미 갈린 키(비대상 확정 하나가 원장 H · 집계 H+1): D 는 파일 삭제 전에 거부 → repair dry-run 무변경 → repair --confirm 은 그 두 시간 행·일별 행만 바꾼다
    (busy_sec 은 지운 행에서 옮김) → 멱등 → D 완료."""
    deactivate_and_cancel(sc)
    H, H1 = db_hour(sc.db), db_hour(sc.db, 1)
    split = add(sc.db, sc.cfg, N1, 2, "split")
    fake_commit(sc.db, split, W1, H + timedelta(minutes=59, seconds=59), H1, busy=2.5)
    db0, fs0 = snapshot_db(sc.db), snapshot_fs(sc.root)
    capsys.readouterr()
    assert cli(sc, "delete", "--confirm") == 4
    out = capsys.readouterr().out
    assert "정리 전부터 시간 집계가 원장과 어긋난 키" in out and "repair" in out
    assert snapshot_db(sc.db) == db0 and snapshot_fs(sc.root) == fs0
    assert cli(sc, "repair", "--json") == 0
    prev = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert {(x["hour"], x["worker_id"]) for x in prev["hourly_bad"]} == {(str(H), W1), (str(H1), W1)}
    assert snapshot_db(sc.db) == db0
    other0 = snapshot_db(sc.db, exclude=("agg_worker_hourly", "agg_daily"))
    hr0 = {(r["hour"], r["worker_id"]): r for r in rows(sc.db, "SELECT * FROM agg_worker_hourly")}
    capsys.readouterr()
    assert cli(sc, "repair", "--confirm") == 0
    res = json.loads(capsys.readouterr().out.strip().splitlines()[-1])["result"]
    assert res["hourly_fixed"] == 2 and res["busy_moved"] == pytest.approx(2.5) and res["busy_lost"] == 0
    assert snapshot_db(sc.db, exclude=("agg_worker_hourly", "agg_daily")) == other0          # 비대상 데이터는 그 집계 키 재계산뿐
    hr1 = {(r["hour"], r["worker_id"]): r for r in rows(sc.db, "SELECT * FROM agg_worker_hourly")}
    assert {k for k in set(hr0) | set(hr1) if hr0.get(k) != hr1.get(k)} == {(H, W1), (H1, W1)}
    assert (H1, W1) not in hr1 and hr1[(H, W1)]["busy_sec"] == pytest.approx(hr0[(H, W1)]["busy_sec"] + 2.5)
    assert full_mismatches(sc.db) == []
    assert sc.db.call_with_retry(lambda cur: ps.daily_mismatch_days(cur, INFRA, sorted({H.date(), H1.date()}))) == []
    rec = json.loads(sc.journal.read_text(encoding="utf-8").splitlines()[-1])
    assert rec["phase"] == "repair" and rec["exit"] == 0 and {c["action"] for c in rec["result"]["changes"]} == {"update", "delete"}
    capsys.readouterr()
    assert cli(sc, "repair", "--confirm") == 0                                # 멱등
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["result"]["hourly_fixed"] == 0
    assert cli(sc, "delete", "--confirm") == 0
    assert all(v == 0 for v in target_rows(sc.db).values()) and target_files(sc) == [] and full_mismatches(sc.db) == []


def test_split_during_delete_is_rolled_back_then_repair_and_resume(sc, capsys):
    """D 가 (H, W1) 를 잠근 사이 비대상 확정이 정각 경계에서 갈려 커밋 → 커밋 직전 대조가 exit 5(롤백) → 같은 명령은 그 키 때문에 exit 4 → repair → D 재개 완료."""
    deactivate_and_cancel(sc)
    H = db_hour(sc.db)
    split = add(sc.db, sc.cfg, N1, 2, "split")
    done = {"n": 0}

    def split_now() -> None:
        if done["n"]:
            return
        done["n"] = 1
        fake_commit(sc.db, split, W1, H + timedelta(minutes=59, seconds=59), H + timedelta(hours=1))

    ps.POINTS["after_hourly_ledger"] = split_now
    capsys.readouterr()
    assert cli(sc, "delete", "--confirm") == 5
    assert "repair" in capsys.readouterr().out
    assert one(sc.db, "SELECT COUNT(*) FROM utterances WHERE speaker_id='t1'") > 0              # 롤백(그 묶음 파일은 이미 지움)
    ps.POINTS.clear()
    assert cli(sc, "delete", "--confirm") == 4
    assert cli(sc, "repair", "--confirm") == 0
    assert cli(sc, "delete", "--confirm") == 0
    assert all(v == 0 for v in target_rows(sc.db).values()) and target_files(sc) == [] and full_mismatches(sc.db) == []


def test_repair_refuses_unknown_speakers(sc, tmp_path):
    """repair 도 목록의 화자가 DB 에 없으면 거부."""
    assert cli(sc, "repair", ids=write_ids(tmp_path / "g.txt", ("ghost",))) == 4
    assert cli(sc, "repair", "--confirm", ids=write_ids(tmp_path / "g2.txt", ("ghost",))) == 4


def test_repair_guard_rolls_back(sc, monkeypatch):
    """repair 가 원장을 잘못 읽으면(주입 — apply_repair 의 첫 읽기만 batches +1) 커밋 전 대조가 잡아 롤백 — exit 5, 시간·일별 행 무변경."""
    deactivate_and_cancel(sc)
    H = db_hour(sc.db)
    split = add(sc.db, sc.cfg, N1, 2, "split")
    fake_commit(sc.db, split, W1, H + timedelta(minutes=59, seconds=59), H + timedelta(hours=1))
    real = ps.hourly_ledger
    n = {"calls": 0}

    def wrong(cur, infra, keys):
        out = real(cur, infra, keys)
        if sys._getframe(1).f_code.co_name != "apply_repair":
            return out
        n["calls"] += 1
        if n["calls"] == 1:
            for v in out.values():
                if v["batches"]:
                    v["batches"] += 1
        return out

    monkeypatch.setattr(ps, "hourly_ledger", wrong)
    db0 = snapshot_db(sc.db)
    assert cli(sc, "repair", "--confirm") == 5
    assert snapshot_db(sc.db) == db0
    monkeypatch.setattr(ps, "hourly_ledger", real)
    assert cli(sc, "repair", "--confirm") == 0 and full_mismatches(sc.db) == []


# ---------------------------------------------------------------- drop — 재등록하지 않는 화자의 화자 행까지


def rows_except(db: Db, spk: tuple[str, ...]) -> dict[str, list[str]]:
    """전 표의 전 행(갱신 시각 열 제외) 중 speaker_id 가 spk 인 행만 뺀 것."""
    out = {}
    for t in SNAP_TABLES:
        out[t] = sorted(repr(sorted((k, v) for k, v in r.items() if k not in VOLATILE)) for r in rows(db, f"SELECT * FROM {t}")
                        if r.get("speaker_id") not in spk)
    return out


def purged(sc: Sc) -> None:
    """A·B·D 끝(대상 합성 기록 0)."""
    deactivate_and_cancel(sc)
    assert cli(sc, "delete", "--confirm") == 0


def test_drop_reference_map_is_complete(mdb):
    """speakers 를 화자 id(또는 번호)로 가리키는 표 = drop 이 보는 표 전부, 외래 키 제약 0 — 스키마에 새 표가 생기면 여기서 깨진다(drop 목록을 고칠 것)."""
    got = {r["t"] for r in rows(mdb, "SELECT DISTINCT TABLE_NAME AS t FROM information_schema.COLUMNS WHERE TABLE_SCHEMA=DATABASE()"
                                     " AND COLUMN_NAME IN ('speaker_id', 'speaker_no')")}
    assert got == set(ps.DROP_REFUSE_TABLES) | set(ps.DROP_DELETE_TABLES) | set(ps.DROP_KEEP_TABLES)
    assert one(mdb, "SELECT COUNT(*) FROM information_schema.REFERENTIAL_CONSTRAINTS WHERE CONSTRAINT_SCHEMA=DATABASE()") == 0


def test_drop_removes_only_target_speaker_rows(sc, capsys):
    """D 뒤 drop: dry-run 무변경(BLOB 용량·sha256 출력) → --confirm 은 대상의 speakers·agg_speaker_bin·speaker_keys 행만 지운다(다른 모든 행 무변경) → journal 에 sha256 → 멱등."""
    purged(sc)
    run(sc.db, "UPDATE speakers SET active=0 WHERE speaker_id='n2'")          # 비대상인데 비활성 — 지우면 안 된다(WHERE 가 넓어지면 잡힌다)
    sha0 = {r["speaker_id"]: (r["ref_audio_sha256"], int(r["n"])) for r in rows(sc.db, "SELECT speaker_id, ref_audio_sha256, LENGTH(ref_audio_blob) AS n FROM speakers")}
    db0, rest0 = snapshot_db(sc.db), rows_except(sc.db, TARGETS)
    capsys.readouterr()
    assert cli(sc, "drop", "--json") == 0
    j = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert {x["speaker_id"]: (x["ref_audio_sha256"], x["blob_bytes"]) for x in j["present"]} == {s: sha0[s] for s in TARGETS} and j["blockers"] == []
    assert snapshot_db(sc.db) == db0 and not sc.journal.read_text(encoding="utf-8").count('"drop"')
    assert cli(sc, "drop") == 0 and "되돌릴 수 없다" in capsys.readouterr().out
    assert cli(sc, "drop", "--confirm") == 0
    for t in ("speakers", "agg_speaker_bin", "speaker_keys"):
        assert one(sc.db, f"SELECT COUNT(*) FROM {t} WHERE speaker_id IN ('t1','t2')") == 0, t
    assert rows_except(sc.db, TARGETS) == rest0                                # 비대상 행·다른 모든 표 무변경
    rec = json.loads(sc.journal.read_text(encoding="utf-8").splitlines()[-1])
    assert rec["phase"] == "drop" and rec["exit"] == 0 and {x["speaker_id"]: x["ref_audio_sha256"] for x in rec["result"]["dropped"]} == {s: sha0[s][0] for s in TARGETS}
    db1 = snapshot_db(sc.db)
    capsys.readouterr()
    assert cli(sc, "drop", "--confirm") == 0                                  # 멱등 — 「이미 없음」
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["absent"] == list(TARGETS) and snapshot_db(sc.db) == db1
    assert full_mismatches(sc.db) == []


def test_drop_some_absent(sc, tmp_path):
    """목록에 이미 없는 화자가 섞여도 있는 화자만 지운다."""
    purged(sc)
    assert cli(sc, "drop", "--confirm", ids=write_ids(tmp_path / "x.txt", ("ghost", T1))) == 0
    assert one(sc.db, "SELECT COUNT(*) FROM speakers WHERE speaker_id IN ('t1','t2')") == 1


@pytest.mark.parametrize("case", ["active", "batches", "live", "used_only", "failure_only", "exhausted", "agg_nonzero", "other_infra"])
def test_drop_refusals(sc, case, capsys):
    """drop 거부(exit 4, 무변경): 활성 · 합성 기록(배치·점유 배치·읽은 기록·실패 행·소진 표시) · 0 이 아닌 구간 행 · 다른 인프라."""
    if case in ("batches", "live"):
        assert cli(sc, "deactivate", "--confirm") == 0
        if case == "live":
            assert cli(sc, "cancel", "--confirm") == 0
            run(sc.db, "DELETE FROM batches WHERE speaker_id IN ('t1','t2') AND status<>'pending'")   # 다른 배치는 치운 듯 — 점유 하나만
            claim_specific(sc, add(sc.db, sc.cfg, T1, 2, "live"))
    else:
        purged(sc)
    if case == "active":
        run(sc.db, "UPDATE speakers SET active=1 WHERE speaker_id='t1'")
    elif case == "used_only":
        no = one(sc.db, "SELECT speaker_no FROM speaker_keys WHERE speaker_id='t1'")
        run(sc.db, "INSERT INTO speaker_text_used (speaker_no, text_key) VALUES (%s, 7)", (no,))
    elif case == "failure_only":
        run(sc.db, "INSERT INTO utt_failures (utt_id, infra_id, batch_id, speaker_id, text_id, error, error_kind, est_sec, n_syllables, failed_at)"
                   " VALUES (99999, %s, 1, 't2', 'x', 'e', 'other', 1, 6, NOW())", (INFRA,))
    elif case == "exhausted":
        run(sc.db, "UPDATE speaker_keys SET exh_lines=5 WHERE speaker_id='t2'")
    elif case == "agg_nonzero":
        run(sc.db, "UPDATE agg_speaker_bin SET planned_sec=1 WHERE speaker_id='t1' AND bin_id=2")
    elif case == "other_infra":
        run(sc.db, "UPDATE speakers SET infra_id='other-infra' WHERE speaker_id='t2'")
    db0 = snapshot_db(sc.db)
    capsys.readouterr()
    assert cli(sc, "drop") == 4 and "거부 사유" in capsys.readouterr().out
    assert cli(sc, "drop", "--confirm") == 4
    assert snapshot_db(sc.db) == db0


def test_apply_drop_rechecks_under_lock(sc):
    """계획 뒤 활성이 되거나 기록이 생기면 트랜잭션 안 재확인이 거부(롤백·무변경)."""
    purged(sc)
    assert sc.db.call_with_retry(lambda cur: ps.drop_facts(cur, INFRA, list(TARGETS)))["problems"] == []
    run(sc.db, "UPDATE speakers SET active=1 WHERE speaker_id='t2'")
    db0 = snapshot_db(sc.db)
    with pytest.raises(ps.Refused, match="active=1"):
        _apply(sc, lambda cur: ps.apply_drop(cur, INFRA, list(TARGETS)))
    assert snapshot_db(sc.db) == db0
    run(sc.db, "UPDATE speakers SET active=0 WHERE speaker_id='t2'")
    add(sc.db, sc.cfg, T2, 2, "late")
    with pytest.raises(ps.Refused, match="합성 기록"):
        _apply(sc, lambda cur: ps.apply_drop(cur, INFRA, list(TARGETS)))


def test_drop_holds_speaker_rows_against_concurrent_activation(sc):
    """drop 이 화자 행을 잠근 채 지우는 사이 다른 세션의 활성화(F 등)는 기다린다 — drop 은 그대로 끝나고, 늦은 UPDATE 는 지워진 행에 0 행."""
    purged(sc)
    st: dict[str, Any] = {}

    def during() -> None:
        if st:
            return
        st["t"] = threading.Thread(target=lambda: st.__setitem__("n", run(sc.db, "UPDATE speakers SET active=1 WHERE speaker_id='t1'")))
        st["t"].start()
        st["waits"] = _watch(sc.db, 1.0)

    ps.POINTS["drop_after_check"] = during
    assert cli(sc, "drop", "--confirm") == 0
    st["t"].join(30)
    assert st["waits"] > 0 and st["n"] == 0 and one(sc.db, "SELECT COUNT(*) FROM speakers WHERE speaker_id IN ('t1','t2')") == 0
