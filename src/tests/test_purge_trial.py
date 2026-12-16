"""시운전 정리 도구(scripts.purge_trial) — 일회성 MySQL + 가짜 백엔드로 합성한 시운전·일반 데이터를 섞어 놓고 정리한다.

시나리오가 둘이다 — `build`(옛 planner 꼴: 배치마다 구간 하나)와 `build_new`(새 planner 꼴: 구간이 섞인 배치 + 샤드 커서·planner_stats,
이 파일 끝 「새 planner」 절).

시나리오(`build`): 화자 s1~s3(참조 음성 BLOB 포함) · 시운전 텍스트(type trial_news/trial_interview)와 일반 텍스트(type news) ·
옛 위치(저장소 바로 아래)에 합성한 시운전 배치 2개 + 새 위치(audio/)에 합성한 시운전 1·일반 2개 · 미합성(pending) 시운전 1·일반 1 ·
실패(failed) 시운전 1 · 샤드 등록 2행 · 지우면 안 되는 모조 파일(texts·refs·_control).
"""

from __future__ import annotations

import itertools
import json
import os
import shutil
import subprocess
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pymysql
import pytest

from lib import db as db_mod
from lib import repo
from lib.db import Db
from lib.lifecycle import GracefulStop
from lib.tts.base import SpeakerRef
from lib.tts.fake import FakeTTSAdapter
from scripts import e2e_smoke, purge_trial
from tests.conftest import make_text
from tests.dbkit import mk_config_dict, write_config, write_ref_audio
from workflows import synth_worker as sw

INFRA = "test-infra"
PROJECT = Path(__file__).resolve().parents[2]
TABLES = ("speakers", "text_shards", "gen_configs", "batches", "utterances", "workers", "agg_worker_hourly",
          "agg_speaker_bin", "agg_daily", "id_alloc", "planner_stats", "planner_reuse", "speaker_keys", "speaker_text_used")


def rows(db: Db, sql: str, args: tuple = ()) -> list[dict]:
    """조회."""
    return db.call_with_retry(lambda cur: (cur.execute(sql, args or None), cur.fetchall())[1])


def run(db: Db, sql: str, args: tuple = ()) -> None:
    """쓰기(시나리오 조작)."""
    db.call_with_retry(lambda cur: cur.execute(sql, args or None))


def snapshot_db(db: Db) -> dict[str, list[str]]:
    """전 표의 전 행(문자열화·정렬) — 「아무것도 안 바뀌었다」 비교용."""
    return {t: sorted(repr(sorted(r.items(), key=lambda kv: kv[0])) for r in rows(db, f"SELECT * FROM {t}")) for t in TABLES}


def snapshot_fs(root: Path) -> list[tuple[str, int]]:
    """저장소 아래 모든 경로(폴더 포함, 심볼릭 링크는 따라가지 않음) + 파일 크기."""
    out = []
    for dp, dns, fns in os.walk(root, followlinks=False):
        for n in dns + fns:
            p = Path(dp) / n
            out.append((str(p.relative_to(root)), -1 if p.is_dir() and not p.is_symlink() else p.lstat().st_size))
    return sorted(out)


@dataclass
class Sc:
    """시나리오 핸들."""

    db: Db
    root: Path
    tmp: Path
    cfg_path: Path
    cfg: Any
    ids: dict[str, int]
    outside: Path


def mk_worker(cfg: Any, db: Db, wid: str, fail_utt_ids: Sequence[int] = ()) -> sw.SynthWorker:
    """in-process 작업자(가짜 TTS, 지정한 worker_id). fail_utt_ids 의 발화는 합성이 실패한다(배치는 합성 완료)."""
    tts = sw.resolve_tts_cfg(replace(cfg.tts, backend_options={"fake": {"rate": 6.0, "fail_utt_ids": list(fail_utt_ids)}}))
    adapter = FakeTTSAdapter(tts)
    adapter.load()
    info = repo.WorkerInfo(wid, INFRA, "synth", "n", gpu_index="0", proc_index=1, tts_model=tts.tts_model,
                           config_version=cfg.config_version)
    repo.upsert_worker(db, info)
    gid = repo.get_or_create_gen_config(db, tts.tts_model, cfg.config_version, sw.gen_params(cfg, tts, adapter, None))
    return sw.SynthWorker(cfg, db, adapter, info, GracefulStop(), gid, tts)


def build(tmp_path: Path, db: Db) -> Sc:
    """위 모듈 docstring 의 시나리오를 만든다. 작업자는 전부 stopped 로 둔다(정지 후 정리하는 운영 순서)."""
    root = tmp_path / "store"
    root.mkdir()
    _p, cfg_old = write_config(tmp_path / "old.yaml", mk_config_dict(root, INFRA))        # audio_subdir "" = 옛 위치
    d = mk_config_dict(root, INFRA)
    d["infra"]["audio_subdir"] = "audio"
    path, cfg = write_config(tmp_path / "config.yaml", d)
    for s in ("s1", "s2", "s3"):
        repo.register_speaker(db, INFRA, SpeakerRef(s, str(write_ref_audio(tmp_path / f"{s}.flac")), "참조 문장입니다."),
                              cfg.planner.length_bins)
    seq = itertools.count()
    ids: dict[str, int] = {}

    def add(name: str, spk: str, typ: str | None, n: int = 6) -> None:
        items = tuple(repo.PlannedUtt(f"{name}-{next(seq)}", make_text(18 + j % 3), typ, 18 + j % 3, (18 + j % 3) / 6)
                      for j in range(n))
        ids[name] = repo.insert_planned_batch(db, repo.BatchPlan(INFRA, spk, 1, items), cfg.config_version)

    add("t1", "s1", "trial_news")
    add("t2", "s2", "trial_interview")
    assert mk_worker(cfg_old, db, f"{INFRA}/n/g0/p1/old").run(once=True) == 0          # 옛 위치에 합성
    add("n1", "s1", "news")
    add("t3", "s1", "trial_news")
    add("n2", "s2", "news")
    assert mk_worker(cfg, db, f"{INFRA}/n/g0/p1/new").run(once=True) == 0              # audio/ 아래에 합성
    add("t4", "s3", "trial_news")                                                       # pending
    add("n3", "s3", "news")                                                             # pending
    add("t5", "s3", "trial_interview")                                                  # failed
    add("n4", "s3", "not_trial", 2)                                                     # 접두가 중간에만 들어 있는 type — 지우면 안 된다(pending)
    est = rows(db, "SELECT CAST(est_audio_sec AS DOUBLE) AS e FROM batches WHERE batch_id=%s", (ids["t5"],))[0]["e"]
    run(db, "UPDATE batches SET status='failed' WHERE batch_id=%s", (ids["t5"],))
    run(db, "UPDATE agg_speaker_bin SET planned_sec=planned_sec-%s WHERE speaker_id='s3' AND bin_id=1", (est,))
    repo.register_text_shard(db, INFRA, str(root / "texts" / "trial_000.jsonl"), 100)
    repo.register_text_shard(db, INFRA, str(root / "texts" / "news_000.jsonl"), 100)
    for rel in ("texts/trial_000.jsonl", "texts/news_000.jsonl", "refs/ref.txt", "_control/stop/1", "_slurm_logs/a.log"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("keep", encoding="utf-8")
    run(db, "UPDATE workers SET state='stopped', stop_reason='done'")
    repo.refresh_agg_daily(db, INFRA)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "x.flac").write_bytes(b"OUTSIDE")
    return Sc(db, root, tmp_path, path, cfg, ids, outside)


@pytest.fixture
def sc(tmp_path, mdb):
    """시나리오 + 환경변수(SSGT_) — mdb 가 내보낸다."""
    return build(tmp_path, mdb)


def cli(sc: Sc, *extra: str) -> int:
    """실제 CLI 진입점."""
    return purge_trial.main(["--config", str(sc.cfg_path), "--env-file", str(sc.tmp / "none.env"), *extra])


def mismatches(db: Db, **kw: Any) -> list[str]:
    """purge_trial.ledger_mismatches 를 한 트랜잭션으로."""
    return db.call_with_retry(lambda cur: purge_trial.ledger_mismatches(cur, INFRA, **kw))


def trial_file_rels(db: Db) -> list[str]:
    """DB 에 기록된 시운전 파일 경로."""
    return [r["filepath"] for r in rows(db, "SELECT filepath FROM utterances WHERE type LIKE 'trial%' AND filepath IS NOT NULL")]


def only_normal(db: Db) -> list[dict]:
    """일반 텍스트(type news)의 발화·배치 행 전부 — 정리 전후 같아야 한다(text 포함)."""
    u = rows(db, "SELECT * FROM utterances WHERE type='news' ORDER BY utt_id")
    b = rows(db, "SELECT * FROM batches WHERE batch_id IN (SELECT DISTINCT batch_id FROM utterances WHERE type='news')"
                 " ORDER BY batch_id")
    return [dict(x) for x in u] + [dict(x) for x in b]


def untouched(sc: Sc, db0: dict, fs0: list) -> None:
    """DB·파일이 하나도 안 바뀌었다."""
    assert snapshot_db(sc.db) == db0 and snapshot_fs(sc.root) == fs0


# ---------------------------------------------------------------- 시나리오 점검


def test_scenario_is_consistent_before_purge(sc):
    """정리 전에는 집계 == 원장, 시운전 파일은 옛 위치 12 + 새 위치 6."""
    rels = trial_file_rels(sc.db)
    legacy = [r for r in rels if r.count("/") == 2]
    assert len(legacy) == 12 and len([r for r in rels if r.startswith("audio/")]) == 6 and len(rels) == 18
    assert mismatches(sc.db) == []
    inv = e2e_smoke.check_invariants(sc.db, sc.root, sc.cfg, partial=True)
    assert all(v[0] for v in inv.values()), inv


# ---------------------------------------------------------------- dry-run


def test_dry_run_changes_nothing_and_reports_scale(sc, capsys):
    """기본 dry-run: DB 전 표·저장소 전 경로가 그대로이고, 규모(표별 행 수·파일·용량·집계 변화)를 출력한다."""
    db0, fs0 = snapshot_db(sc.db), snapshot_fs(sc.root)
    assert cli(sc) == 0
    out = capsys.readouterr().out
    untouched(sc, db0, fs0)
    assert "DRY-RUN" in out and "배치 5개" in out and "발화 30개" in out
    assert "지울 것 18개" in out and "옛 위치(저장소 바로 아래) 12" in out and "하위 폴더 6" in out
    assert "text_shards 1" in out and "speakers 3명" in out and "--confirm" in out
    assert cli(sc, "--json") == 0
    j = json.loads(capsys.readouterr().out)
    assert j["batches"] == 5 and j["utterances"] == 30 and j["files"] == {"ok": 18} and j["blockers"] == []
    assert j["agg_after"]["synth_utts"] == 12 and j["agg_before"]["synth_utts"] == 30
    assert j["shards"] == [str(sc.root / "texts" / "trial_000.jsonl")]
    untouched(sc, db0, fs0)


def test_dry_run_session_is_read_only(sc):
    """dry-run 이 쓰는 연결은 세션이 읽기 전용이다 — 코드가 아니라 MySQL 이 쓰기를 거부한다(오류 1792)."""
    ro = purge_trial.make_readonly_db(sc.db.creds)
    try:
        for sql in ("DELETE FROM speakers", "UPDATE agg_speaker_bin SET synth_sec=0", "DELETE FROM utterances"):
            with pytest.raises(pymysql.err.OperationalError) as e:
                ro.call_with_retry(lambda cur, q=sql: cur.execute(q))
            assert e.value.args[0] == 1792, e.value
        n = ro.call_with_retry(lambda cur: (cur.execute("SELECT COUNT(*) AS n FROM speakers"), cur.fetchone())[1])["n"]
        assert n == 3                                                                    # 대조군: 읽기는 된다
    finally:
        ro.close()
    assert len(rows(sc.db, "SELECT 1 FROM speakers")) == 3


def test_plan_phase_runs_in_read_only_session(sc, monkeypatch):
    """dry-run 과 confirm 의 계획 단계는 run_plan 이 연 읽기 전용 세션에서만 돈다 — 계획 코드가 쓰기를 시도해도 MySQL 이 막는다."""
    def evil(cur, *a, **k):
        cur.execute("DELETE FROM speakers")

    monkeypatch.setattr(purge_trial, "build_plan", evil)
    with pytest.raises(pymysql.err.OperationalError) as e:
        purge_trial.run_plan(sc.db.creds, INFRA, "trial", str(sc.root), 180, 5)
    assert e.value.args[0] == 1792 and len(rows(sc.db, "SELECT 1 FROM speakers")) == 3


# ---------------------------------------------------------------- confirm


def test_confirm_removes_only_trial_and_keeps_aggregates_exact(sc, capsys):
    """시운전만 지워지고 일반분·화자·참조 음성·샤드 원본·모조 파일은 무손상, 집계 == 남은 원장, 파일 집합 == DB."""
    spk_sql = "SELECT speaker_id, ref_audio_sha256, MD5(ref_audio_blob) AS m FROM speakers ORDER BY speaker_id"
    spk0 = rows(sc.db, spk_sql)
    normal0 = only_normal(sc.db)
    normal_files = {r["filepath"] for r in rows(sc.db, "SELECT filepath FROM utterances WHERE type='news' AND filepath IS NOT NULL")}
    assert len(rows(sc.db, "SELECT * FROM agg_worker_hourly")) == 2     # 옛 작업자(시운전만) · 새 작업자(시운전+일반 혼재)
    assert cli(sc, "--confirm") == 0
    out = capsys.readouterr().out
    assert "CONFIRM" in out and '"deleted": 18' in out
    # 시운전이 DB 에 하나도 없다
    assert rows(sc.db, "SELECT COUNT(*) AS n FROM utterances WHERE type LIKE 'trial%'")[0]["n"] == 0
    ids = ",".join(str(sc.ids[k]) for k in ("t1", "t2", "t3", "t4", "t5"))
    assert rows(sc.db, f"SELECT COUNT(*) AS n FROM batches WHERE batch_id IN ({ids})")[0]["n"] == 0
    assert [r["uri"].rsplit("/", 1)[1] for r in rows(sc.db, "SELECT uri FROM text_shards")] == ["news_000.jsonl"]
    # 일반분 무손상 · 화자 유지(참조 음성 바이트까지)
    assert only_normal(sc.db) == normal0
    assert rows(sc.db, spk_sql) == spk0
    assert rows(sc.db, "SELECT COUNT(*) AS n FROM agg_speaker_bin")[0]["n"] == 15       # 화자 3 × 구간 5 행은 그대로
    # 집계 == 남은 원장 (전체 대조) + e2e_smoke 불변식 재사용
    assert mismatches(sc.db) == []
    inv = e2e_smoke.check_invariants(sc.db, sc.root, sc.cfg, partial=True)
    assert all(v[0] for v in inv.values()), inv
    s1 = rows(sc.db, "SELECT synth_utts, planned_sec FROM agg_speaker_bin WHERE speaker_id='s1' AND bin_id=1")[0]
    assert s1["synth_utts"] == 6 and s1["planned_sec"] == 0                              # n1 만 남음
    s3 = rows(sc.db, "SELECT synth_utts, planned_sec FROM agg_speaker_bin WHERE speaker_id='s3' AND bin_id=1")[0]
    pend = rows(sc.db, "SELECT SUM(CAST(est_audio_sec AS DOUBLE)) AS e FROM batches WHERE status='pending'")[0]["e"]
    assert s3["synth_utts"] == 0 and s3["planned_sec"] == pytest.approx(pend)            # 일반 pending(n3)의 예정분만
    # 시간별: 시운전뿐이던 옛 작업자 행은 삭제, 혼재 행은 일반분만 남는다
    wk = {r["worker_id"]: r for r in rows(sc.db, "SELECT * FROM agg_worker_hourly")}
    new = f"{INFRA}/n/g0/p1/new"
    assert list(wk) == [new] and wk[new]["batches"] == 2 and wk[new]["utt_ok"] == 12
    # 일별: hourly 롤업과 일치
    daily = {str(r["day"]): r for r in rows(sc.db, "SELECT * FROM agg_daily")}
    exp = rows(sc.db, "SELECT DATE(hour) AS d, SUM(audio_sec) AS s, SUM(utt_ok) AS ok, SUM(batches) AS b, SUM(file_bytes) AS fb"
                      " FROM agg_worker_hourly GROUP BY DATE(hour)")
    assert {str(e["d"]) for e in exp} == set(daily)
    for e in exp:
        r = daily[str(e["d"])]
        assert r["synth_sec"] == pytest.approx(float(e["s"])) and r["synth_utts"] == int(e["ok"])
        assert r["batches"] == int(e["b"]) and r["file_bytes"] == int(e["fb"])
    # 파일: 시운전 18개만 사라지고 일반 12개·모조 파일·바깥 파일은 그대로, 빈 폴더 정리, 저장소·audio 폴더 자체는 유지
    assert {p.relative_to(sc.root).as_posix() for p in sc.root.rglob("*.flac")} == normal_files and len(normal_files) == 12
    for rel in ("texts/trial_000.jsonl", "texts/news_000.jsonl", "refs/ref.txt", "_control/stop/1", "_slurm_logs/a.log"):
        assert (sc.root / rel).read_text(encoding="utf-8") == "keep"
    assert (sc.outside / "x.flac").read_bytes() == b"OUTSIDE" and (sc.root / "audio").is_dir()
    assert not (sc.root / "s1").exists() and not (sc.root / "s2").exists()               # 옛 위치 화자 폴더는 비어서 사라짐
    assert not [p for p in sc.root.rglob("*") if p.is_dir() and not any(p.iterdir())]    # 빈 폴더가 하나도 안 남음


def test_idempotent_second_run_is_noop(sc, capsys):
    """두 번 돌려도 안전: 두 번째는 대상 0 → 아무것도 바뀌지 않는다."""
    assert cli(sc, "--confirm") == 0
    db1, fs1 = snapshot_db(sc.db), snapshot_fs(sc.root)
    capsys.readouterr()
    assert cli(sc, "--confirm") == 0
    assert "지울 대상이 없다" in capsys.readouterr().out
    untouched(sc, db1, fs1)


def test_resumes_after_crash_between_files_and_db(sc):
    """파일을 지운 뒤 DB 삭제 전에 죽은 상태(파일은 없고 행은 있다)에서 다시 실행하면 이어서 끝낸다."""
    for rel in trial_file_rels(sc.db)[:7]:
        (sc.root / rel).unlink()
    assert cli(sc, "--confirm") == 0
    assert rows(sc.db, "SELECT COUNT(*) AS n FROM utterances WHERE type LIKE 'trial%'")[0]["n"] == 0
    assert mismatches(sc.db) == []
    assert len(list(sc.root.rglob("*.flac"))) == 12


def test_other_prefix_leaves_remaining_trial_types(sc):
    """--prefix trial_news 는 trial_news 만 — trial_interview 는 그대로이고 집계는 여전히 원장과 일치. 샤드 파일명이 안 맞으면 샤드도 그대로."""
    assert cli(sc, "--confirm", "--prefix", "trial_news") == 0
    left = {r["type"]: r["n"] for r in rows(sc.db, "SELECT type, COUNT(*) AS n FROM utterances GROUP BY type")}
    assert left == {"news": 18, "not_trial": 2, "trial_interview": 12}
    assert rows(sc.db, "SELECT COUNT(*) AS n FROM text_shards")[0]["n"] == 2
    assert mismatches(sc.db) == []
    assert cli(sc, "--confirm", "--prefix", "trial") == 0                                   # 이어서 나머지
    assert {r["type"] for r in rows(sc.db, "SELECT DISTINCT type FROM utterances")} == {"news", "not_trial"}
    assert mismatches(sc.db) == []


def test_prefix_validation_and_no_match(sc, capsys):
    """빈·위험 접두는 거부(exit 2), 아무것도 안 맞으면 no-op."""
    for bad in ("", "a/b", "트라이얼", "x" * 40):
        assert cli(sc, "--confirm", "--prefix", bad) == 2
    db0 = snapshot_db(sc.db)
    assert cli(sc, "--confirm", "--prefix", "nomatch") == 0
    assert "지울 대상이 없다" in capsys.readouterr().out and snapshot_db(sc.db) == db0
    with pytest.raises(ValueError):
        purge_trial.build_plan(None, INFRA, "", str(sc.root), 180)


# ---------------------------------------------------------------- 거부


def test_refuses_live_worker_then_allows_when_dead_or_stopped(sc):
    """살아 있는 작업자(state≠stopped & heartbeat 최근)가 있으면 거부(exit 4). heartbeat 가 끊겼으면 통과(대조군)."""
    run(sc.db, "UPDATE workers SET state='working', last_heartbeat=NOW() WHERE worker_id LIKE '%new'")
    db0, fs0 = snapshot_db(sc.db), snapshot_fs(sc.root)
    assert cli(sc, "--confirm") == 4
    untouched(sc, db0, fs0)
    assert cli(sc) == 4                                                                      # dry-run 도 같은 사유로 4
    run(sc.db, "UPDATE workers SET last_heartbeat=NOW() - INTERVAL 1000 SECOND WHERE worker_id LIKE '%new'")   # 끊김 = 죽은 것
    assert cli(sc, "--confirm") == 0


def test_refuses_live_planner_and_planner_lock(sc):
    """planner 행이 살아 있으면 거부, planner advisory lock 을 다른 세션이 잡고 있어도 거부. 풀리면 통과."""
    run(sc.db, "INSERT INTO workers (worker_id, infra_id, role, node, state, last_heartbeat) VALUES"
               " ('test-infra/h/planner', 'test-infra', 'planner', 'h', 'working', NOW())")
    db0, fs0 = snapshot_db(sc.db), snapshot_fs(sc.root)
    assert cli(sc, "--confirm") == 4
    untouched(sc, db0, fs0)
    run(sc.db, "UPDATE workers SET state='stopped' WHERE role='planner'")
    holder = Db(sc.db.creds, 1, 5)
    try:
        assert holder.advisory_lock(f"synth_planner:{INFRA}")
        db0, fs0 = snapshot_db(sc.db), snapshot_fs(sc.root)
        assert cli(sc, "--confirm") == 4
        assert cli(sc) == 4                                     # dry-run 도 잠금을 본다(읽기: IS_FREE_LOCK)
        untouched(sc, db0, fs0)
    finally:
        holder.close()
    assert cli(sc, "--confirm") == 0


@pytest.mark.parametrize("status", ["synth_running", "qc_running", "qc_done"])
def test_refuses_running_or_qc_batches(sc, status):
    """running/claimed(synth_running·qc_running) 배치가 있거나 QC 단계 배치가 대상이면 거부한다."""
    run(sc.db, "UPDATE batches SET status=%s WHERE batch_id=%s", (status, sc.ids["t4"]))
    db0, fs0 = snapshot_db(sc.db), snapshot_fs(sc.root)
    assert cli(sc, "--confirm") == 4
    untouched(sc, db0, fs0)


def test_refuses_running_batch_of_normal_text(sc):
    """대상이 아닌(일반 텍스트) 배치라도 synth_running 이 있으면 작업자가 돌고 있다는 뜻 — 정리하지 않는다."""
    run(sc.db, "UPDATE batches SET status='synth_running' WHERE batch_id=%s", (sc.ids["n3"],))
    db0, fs0 = snapshot_db(sc.db), snapshot_fs(sc.root)
    assert cli(sc, "--confirm") == 4
    untouched(sc, db0, fs0)


def test_refuses_mixed_batch(sc, capsys):
    """시운전·일반 텍스트가 한 배치에 섞여 있으면 거부 — 배치째 지우면 일반 텍스트가 사라진다."""
    items = (repo.PlannedUtt("mix-a", make_text(18), "trial_news", 18, 3.0), repo.PlannedUtt("mix-b", make_text(18), "news", 18, 3.0))
    repo.insert_planned_batch(sc.db, repo.BatchPlan(INFRA, "s3", 1, items), sc.cfg.config_version)
    db0, fs0 = snapshot_db(sc.db), snapshot_fs(sc.root)
    assert cli(sc, "--confirm") == 4
    assert "섞임" in capsys.readouterr().out
    untouched(sc, db0, fs0)


def _tamper_path(sc: Sc, how: str) -> None:
    """시운전 파일 하나의 기록/실물을 위험하게 만든다."""
    rel = trial_file_rels(sc.db)[0]
    if how == "dotdot":
        run(sc.db, "UPDATE utterances SET filepath='../outside/x.flac' WHERE filepath=%s", (rel,))
    elif how == "absolute":
        run(sc.db, "UPDATE utterances SET filepath=%s WHERE filepath=%s", (str(sc.outside / "x.flac"), rel))
    elif how == "inner_dotdot":
        run(sc.db, "UPDATE utterances SET filepath='audio/../s1/1/1.flac' WHERE filepath=%s", (rel,))
    elif how == "file_symlink":
        p = sc.root / rel
        p.unlink()
        p.symlink_to(sc.outside / "x.flac")
    elif how == "dir_symlink":
        d = (sc.root / rel).parent
        for f in d.iterdir():
            f.unlink()
        d.rmdir()
        d.symlink_to(sc.outside, target_is_directory=True)
        (sc.outside / Path(rel).name).write_bytes(b"OUTSIDE")
    elif how == "directory":
        p = sc.root / rel
        p.unlink()
        p.mkdir()
    else:
        raise AssertionError(how)


@pytest.mark.parametrize("how", ["dotdot", "absolute", "inner_dotdot", "file_symlink", "dir_symlink", "directory"])
def test_refuses_paths_outside_storage_symlinks_and_non_files(sc, how, capsys):
    """storage_root 밖·심볼릭 링크(파일/폴더)·일반 파일이 아닌 것이 하나라도 있으면 아무것도 지우지 않고 거부한다. 바깥 파일은 무사."""
    _tamper_path(sc, how)
    db0, fs0 = snapshot_db(sc.db), snapshot_fs(sc.root)
    outside0 = sorted((p.name, p.read_bytes()) for p in sc.outside.iterdir())
    assert cli(sc, "--confirm") == 4
    assert "위험 경로 거부" in capsys.readouterr().out
    untouched(sc, db0, fs0)
    assert sorted((p.name, p.read_bytes()) for p in sc.outside.iterdir()) == outside0


def test_refuses_before_deleting_files_when_ledger_already_drifted(sc, capsys):
    """집계가 정리 전부터 원장과 어긋나 있으면 파일을 지우기 **전에** 거부한다(exit 4 · DB·파일 무변경). 어긋남을 고치면 끝난다.
    (구 거동: 파일을 다 지운 뒤 커밋 전 대조에서 걸려 exit 5 — 되돌릴 수 없는 반쪽 상태였다.)"""
    run(sc.db, "UPDATE agg_speaker_bin SET synth_sec=synth_sec+5 WHERE speaker_id='s1' AND bin_id=1")
    db0, fs0 = snapshot_db(sc.db), snapshot_fs(sc.root)
    assert cli(sc, "--confirm") == 4
    assert "원장과 어긋난" in capsys.readouterr().out
    untouched(sc, db0, fs0)
    assert cli(sc) == 4                                                                      # dry-run 도 같은 사유
    run(sc.db, "UPDATE agg_speaker_bin SET synth_sec=synth_sec-5 WHERE speaker_id='s1' AND bin_id=1")
    assert cli(sc, "--confirm") == 0
    assert mismatches(sc.db) == [] and rows(sc.db, "SELECT COUNT(*) AS n FROM utterances WHERE type LIKE 'trial%'")[0]["n"] == 0


def test_drift_after_plan_is_caught_by_pre_commit_guard(sc, monkeypatch):
    """계획 뒤(파일 삭제 이후)에 집계 재계산이 빠지거나 틀리면 커밋 전 대조가 ROLLBACK 한다 — 가드가 살아 있다는 시험."""
    plan = purge_trial.run_plan(sc.db.creds, INFRA, "trial", str(sc.root), 180, 10)
    monkeypatch.setattr(purge_trial, "_recompute_speaker_bins", lambda *a, **k: None)
    db0 = snapshot_db(sc.db)
    with pytest.raises(purge_trial.PurgeAbort, match="원장 대조 실패"):
        sc.db.call_with_retry(lambda cur: purge_trial.apply_plan(cur, plan))
    assert snapshot_db(sc.db) == db0


@pytest.mark.parametrize("new_status", ["synth_running", "failed"])
def test_aborts_when_batch_changes_after_plan(sc, new_status):
    """계획 이후 대상 배치 상태가 바뀌면 트랜잭션이 중단되고 아무 행도 안 바뀐다. synth_running 은 실행 중 검사에도 걸리고,
    failed 는 「계획과 동일한가」 재확인만 잡는다."""
    plan = purge_trial.run_plan(sc.db.creds, INFRA, "trial", str(sc.root), 180, 10)
    assert plan.blockers == [] and len(plan.ranges) == 5
    run(sc.db, "UPDATE batches SET status=%s WHERE batch_id=%s", (new_status, sc.ids["t4"]))
    db0 = snapshot_db(sc.db)
    with pytest.raises(purge_trial.PurgeAbort):
        sc.db.call_with_retry(lambda cur: purge_trial.apply_plan(cur, plan))
    assert snapshot_db(sc.db) == db0


# ---------------------------------------------------------------- 파일 단위 규칙


def test_delete_files_only_recorded_paths_and_empty_dirs(tmp_path):
    """DB 에 적힌 파일만 지운다(같은 폴더의 다른 파일·.tmp- 잔재는 남김). 비게 된 배치·화자 폴더만 rmdir, 저장소·하위 폴더는 유지."""
    root = tmp_path / "r"
    (root / "audio" / "spkA" / "1").mkdir(parents=True)
    (root / "audio" / "spkA" / "2").mkdir()
    (root / "audio" / "spkB" / "3").mkdir(parents=True)
    (root / "spkC" / "4").mkdir(parents=True)
    rels = ("audio/spkA/1/10.flac", "audio/spkA/1/11.flac", "audio/spkA/2/20.flac", "audio/spkB/3/30.flac", "spkC/4/40.flac")
    for rel in rels:
        (root / rel).write_bytes(b"x" * 10)
    (root / "audio/spkB/3/.tmp-abc").mkdir()
    (root / "audio/spkA/1/unrecorded.flac").write_bytes(b"keep")
    plan = purge_trial.Plan(INFRA, "t", str(root))
    plan.files = [purge_trial.inspect_file(os.path.realpath(root), r) for r in (*rels, "spkC/4/41.flac")]
    assert [f.status for f in plan.files] == ["ok"] * 5 + ["missing"]
    res = purge_trial.delete_files(plan)
    assert res["deleted"] == 5 and res["already_gone"] == 1 and res["errors"] == 0 and res["bytes"] == 50
    assert (root / "audio/spkA/1/unrecorded.flac").read_bytes() == b"keep"                  # 기록 밖 파일은 건드리지 않음 → 폴더도 남음
    assert (root / "audio/spkB/3/.tmp-abc").is_dir()                                          # 비어 있지 않은 폴더는 남음
    assert not (root / "audio/spkA/2").exists() and not (root / "spkC").exists()             # 빈 폴더만 정리
    assert root.is_dir() and (root / "audio").is_dir()


@pytest.mark.parametrize("rel,ok", [
    ("spk000001/12/345.flac", True), ("audio/spk000001/12/345.flac", True), ("a_b-c/1/2.flac", True),
    ("../x/1/2.flac", False), ("/abs/1/2.flac", False), ("audio/audio/spk/1/2.flac", False), ("spk/1/2.wav", False),
    ("spk/1/2.flac/", False), ("spk/x/2.flac", False), ("spk\\1/2.flac", False), ("", False), ("spk/1/2.flac\n", False),
])
def test_file_path_whitelist(rel, ok):
    """허용 경로 형식 — 저장소 규칙(storage.utt_relpath)이 만드는 형태만."""
    assert bool(purge_trial.FILE_RE.match(rel)) is ok


# ---------------------------------------------------------------- PT-01 회귀: 소수 정밀도 · 비는 키 · 남는 값이 작은 키


def plan_batches(sc: Sc, spk: str, tag: str, typ: str, n_batches: int, n_utts: int) -> None:
    """화자 spk 에 (typ, n_utts 개) pending 배치 n_batches 개. 길이 = 음절/6(가짜 백엔드 rate 6)이라 6자리로 안 떨어진다."""
    for b in range(n_batches):
        syl = [18 + (j + b) % 4 for j in range(n_utts)]
        items = tuple(repo.PlannedUtt(f"{tag}-{b}-{j}", make_text(n), typ, n, n / 6) for j, n in enumerate(syl))
        repo.insert_planned_batch(sc.db, repo.BatchPlan(INFRA, spk, 1, items), sc.cfg.config_version)


def synth_all(sc: Sc, wid: str) -> None:
    """pending 을 전부 worker wid 로 합성하고 작업자를 stopped 로 둔다(정지 후 정리하는 운영 순서)."""
    assert mk_worker(sc.cfg, sc.db, wid).run(once=True) == 0
    run(sc.db, "UPDATE workers SET state='stopped', stop_reason='done'")


@pytest.fixture
def scf(sc):
    """sc + 실제 길이 분포 시나리오(키당 발화 ≥ 25).

    s4 : 시운전만 6배치×30  → 정리 뒤 (s4, 1) 키가 통째로 빈다 · 작업자 fa 의 시간 행도 시운전뿐이라 행째 삭제
    s5 : 시운전 6×30 + 일반 1×3 → 정리 뒤 남는 값이 작다(≈ 10 s)
    s6 : 시운전 2×25 + 일반 2×25 → 정리 뒤 남는 값이 크다. 작업자 fb 의 시간 행에 시운전·일반이 섞인다
    """
    for s in ("s4", "s5", "s6"):
        repo.register_speaker(sc.db, INFRA, SpeakerRef(s, str(write_ref_audio(sc.tmp / f"{s}.flac")), "참조 문장입니다."),
                              sc.cfg.planner.length_bins)
    synth_all(sc, f"{INFRA}/n/g0/p1/fz")                       # build 가 남긴 pending(시운전·일반) 은 이 작업자가 — fa 는 시운전만 갖게
    plan_batches(sc, "s4", "fa", "trial_news", 6, 30)
    synth_all(sc, f"{INFRA}/n/g0/p1/fa")
    plan_batches(sc, "s5", "f5t", "trial_news", 6, 30)
    plan_batches(sc, "s5", "f5n", "news", 1, 3)
    plan_batches(sc, "s6", "f6t", "trial_interview", 2, 25)
    plan_batches(sc, "s6", "f6n", "news", 2, 25)
    synth_all(sc, f"{INFRA}/n/g0/p1/fb")
    repo.refresh_agg_daily(sc.db, INFRA)
    return sc


def ledger_sum(db: Db, spk: str) -> dict:
    """원장(utterances·batches)에서 직접 구한 화자 spk 구간 1 의 합 — purge_trial 코드를 거치지 않는 독립 SQL."""
    u = rows(db, "SELECT COALESCE(SUM(duration_sec),0) AS s, COUNT(*) AS n FROM utterances"
                 " WHERE speaker_id=%s AND bin_id=1 AND status='synthesized'", (spk,))[0]
    b = rows(db, "SELECT COALESCE(SUM(CASE WHEN status='synthesized' THEN cheap_pass_sec END),0) AS c FROM batches"
                 " WHERE speaker_id=%s AND bin_id=1", (spk,))[0]
    return {"synth_sec": float(u["s"]), "synth_utts": int(u["n"]), "cheap": float(b["c"])}


def test_float_scenario_is_not_six_digit_representable(scf):
    """시나리오 점검: 저장된 길이가 6자리 유효숫자로 떨어지지 않는다(PT-01 의 전제) · 키당 발화 25개 이상."""
    ds = [float(r["d"]) for r in rows(scf.db, "SELECT CAST(duration_sec AS DOUBLE) AS d FROM utterances WHERE speaker_id='s4'")]
    assert len(ds) == 180 and sum(1 for d in ds if float(f"{d:.6g}") != d) > 100
    assert mismatches(scf.db) == []


def test_confirm_with_real_length_distribution_matches_ledger_exactly(scf, capsys):
    """키당 발화 수십 개·6자리로 안 떨어지는 길이에서도 --confirm 이 끝나고(exit 0) 집계 == 원장(독립 SQL)이다.
    (a) s4: 통째로 빈 키는 정확히 0 (b) s5: 남는 값이 작은 키 (c) s6: 남는 값이 큰 키."""
    assert cli(scf, "--json") == 0
    prev = json.loads(capsys.readouterr().out)
    assert min(prev["agg_after"].values()) >= 0.0                                     # PT2-02: 미리보기에 음수 잔차가 없다
    assert cli(scf, "--confirm") == 0, capsys.readouterr().out
    capsys.readouterr()
    assert rows(scf.db, "SELECT COUNT(*) AS n FROM utterances WHERE type LIKE 'trial%'")[0]["n"] == 0
    for spk in ("s4", "s5", "s6", "s1", "s2", "s3"):
        a = rows(scf.db, "SELECT synth_sec, synth_utts, cheap_pass_unqc_sec FROM agg_speaker_bin WHERE speaker_id=%s AND bin_id=1", (spk,))[0]
        led = ledger_sum(scf.db, spk)
        assert float(a["synth_sec"]) == pytest.approx(led["synth_sec"], rel=1e-12, abs=0) and a["synth_utts"] == led["synth_utts"], spk
        assert float(a["cheap_pass_unqc_sec"]) == pytest.approx(led["cheap"], rel=1e-12, abs=0), spk
    s4 = rows(scf.db, "SELECT planned_sec, synth_sec, synth_utts, synth_syllables, file_bytes, cheap_pass_unqc_sec"
                      " FROM agg_speaker_bin WHERE speaker_id='s4'")
    assert all(float(v) == 0.0 for r in s4 for v in r.values())                       # 비는 키 = 정확히 0 (−1.6e-5 같은 잔여 없음)
    s5 = float(rows(scf.db, "SELECT synth_sec FROM agg_speaker_bin WHERE speaker_id='s5' AND bin_id=1")[0]["synth_sec"])
    s6 = float(rows(scf.db, "SELECT synth_sec FROM agg_speaker_bin WHERE speaker_id='s6' AND bin_id=1")[0]["synth_sec"])
    assert 0 < s5 < 20 and s6 > 100                                                   # 작은 키 · 큰 키가 둘 다 실재
    assert mismatches(scf.db) == []                                                   # 전체 키 대조(허용범위 TOL)
    assert sum(float(r["synth_sec"]) for r in rows(scf.db, "SELECT synth_sec FROM agg_speaker_bin")) == pytest.approx(
        prev["agg_after"]["synth_sec"], rel=1e-9)                                     # dry-run 미리보기 == 실제 결과
    inv = e2e_smoke.check_invariants(scf.db, scf.root, scf.cfg, partial=True)
    assert all(v[0] for v in inv.values()), inv


def test_hourly_rows_recomputed_from_ledger_and_general_busy_is_kept(scf):
    """시간 행: 시운전뿐이던 행은 삭제, 섞인 행은 남은 일반 배치의 원장 합으로 다시 계산한다.
    busy_sec(원장에 없는 값)은 지운 몫만큼만 비례해 줄고 일반분이 0 으로 눌리지 않는다(PT-04 — 구 코드는 1초 미만 배치에서 0 으로 눌렀다)."""
    hr = "SELECT hour, busy_sec FROM agg_worker_hourly WHERE worker_id LIKE '%/fb'"
    run(scf.db, "UPDATE agg_worker_hourly SET busy_sec=7.0 WHERE worker_id LIKE '%/fb'")
    part = rows(scf.db, "SELECT SUM(CASE WHEN batch_id IN (SELECT DISTINCT batch_id FROM utterances WHERE type LIKE 'trial%%')"
                        " THEN audio_sec ELSE 0 END) AS gone, SUM(audio_sec) AS al FROM batches WHERE worker_id LIKE '%%/fb'"
                        " AND status='synthesized'")[0]
    gone, total = float(part["gone"]), float(part["al"])
    assert 0 < gone < total                                                            # 시운전·일반이 섞인 시간 행
    hour = rows(scf.db, hr)[0]["hour"]
    assert cli(scf, "--confirm") == 0
    wk = {r["worker_id"].rsplit("/", 1)[1]: r for r in rows(scf.db, "SELECT * FROM agg_worker_hourly")}
    assert "fa" not in wk and "old" not in wk                                          # 시운전만 있던 행 삭제
    row = wk["fb"]
    led = rows(scf.db, "SELECT COUNT(*) AS n, SUM(n_ok) AS ok, SUM(file_bytes) AS fb, SUM(audio_sec) AS s FROM batches"
                       " WHERE worker_id LIKE '%/fb' AND status='synthesized'")[0]
    assert row["batches"] == led["n"] == 3 and row["utt_ok"] == led["ok"] and row["file_bytes"] == led["fb"]
    assert float(row["audio_sec"]) == pytest.approx(float(led["s"]), rel=1e-12) and row["hour"] == hour
    assert float(row["busy_sec"]) == pytest.approx(7.0 * (total - gone) / total, rel=1e-9)     # 비례 배분: 0 도 7.0 도 아니다
    assert 0 < float(row["busy_sec"]) < 7.0


def test_rerun_finishes_after_file_delete_then_db_failure(scf, monkeypatch, capsys):
    """파일을 다 지운 뒤 DB 단계가 실패(exit 5, 롤백)해도, 원인이 사라진 다음 재실행이 이어서 끝낸다(재개)."""
    real = purge_trial._recompute_speaker_bins
    monkeypatch.setattr(purge_trial, "_recompute_speaker_bins", lambda *a, **k: None)     # 집계 재계산이 빠져 커밋 전 대조가 걸린다
    db0 = snapshot_db(scf.db)
    assert cli(scf, "--confirm") == 5
    assert "원장 대조 실패" in capsys.readouterr().out
    assert snapshot_db(scf.db) == db0                                                  # DB 롤백
    assert not [r for r in trial_file_rels(scf.db) if (scf.root / r).exists()]         # 시운전 파일은 이미 없음
    monkeypatch.setattr(purge_trial, "_recompute_speaker_bins", real)
    assert cli(scf, "--confirm") == 0
    assert rows(scf.db, "SELECT COUNT(*) AS n FROM utterances WHERE type LIKE 'trial%'")[0]["n"] == 0
    assert mismatches(scf.db) == []
    assert cli(scf, "--confirm") == 0 and "지울 대상이 없다" in capsys.readouterr().out


# ---------------------------------------------------------------- PT-03: 「건드리지 않는다」는 약속을 못박는 테스트 (뮤턴트 A2·A3·A11·A17·A18)


LOOKALIKE_TYPES = ("Trial_x", "TRIAL", "xtrial", "pretrial_news", "tria", " trial")
LOOKALIKE_SHARDS = ("pretrial_000.jsonl", "Trial_cap.jsonl", "xtrial_001.jsonl")


def test_only_exact_lowercase_prefix_is_deleted_for_types_and_shards(sc, capsys):
    """type 은 「소문자 trial 로 시작」만, 샤드는 「파일명이 trial 로 시작」만 지운다. 대소문자만 다른 것(Trial_x·TRIAL)·중간/뒤에 낀 것
    (xtrial·pretrial_news·' trial')·앞부분만 같은 것(tria)·그런 이름의 샤드(pretrial_000·Trial_cap·xtrial_001)는 남는다.
    (A2: 접두 대소문자 무시 / A3: 샤드 접두 → 부분 문자열)"""
    for i, t in enumerate(LOOKALIKE_TYPES):
        items = tuple(repo.PlannedUtt(f"look{i}-{j}", make_text(18), t, 18, 3.0) for j in range(2))
        repo.insert_planned_batch(sc.db, repo.BatchPlan(INFRA, "s3", 1, items), sc.cfg.config_version)
    for name in LOOKALIKE_SHARDS:
        repo.register_text_shard(sc.db, INFRA, str(sc.root / "texts" / name), 10)
    assert cli(sc, "--json") == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["batches"] == 5 and not set(LOOKALIKE_TYPES) & set(plan["types"])                  # dry-run 이 이미 대상에서 뺀다
    assert [u.rsplit("/", 1)[1] for u in plan["shards"]] == ["trial_000.jsonl"]
    before = {r["type"]: r["n"] for r in rows(sc.db, "SELECT type, COUNT(*) AS n FROM utterances GROUP BY type")}
    assert cli(sc, "--confirm") == 0
    after = {r["type"]: r["n"] for r in rows(sc.db, "SELECT type, COUNT(*) AS n FROM utterances GROUP BY type")}
    assert all(after[t] == before[t] == 2 for t in LOOKALIKE_TYPES) and after["not_trial"] == 2
    assert not [t for t in after if t.startswith("trial")]
    left = sorted(r["uri"].rsplit("/", 1)[1] for r in rows(sc.db, "SELECT uri FROM text_shards"))
    assert left == sorted(["news_000.jsonl", *LOOKALIKE_SHARDS])
    assert mismatches(sc.db) == []


def test_delete_files_keeps_storage_root_and_audio_dir_even_when_emptied(tmp_path):
    """모든 파일이 지워져 audio/ 와 저장소가 비어도 그 둘은 rmdir 하지 않는다 — 화자·배치 폴더만 사라진다. (A11: rmdir 이 audio/ 까지 올라감)"""
    root = tmp_path / "r"
    (root / "audio" / "spkA" / "1").mkdir(parents=True)
    (root / "spkC" / "4").mkdir(parents=True)
    rels = ("audio/spkA/1/10.flac", "spkC/4/40.flac")
    for rel in rels:
        (root / rel).write_bytes(b"x")
    plan = purge_trial.Plan(INFRA, "t", str(root))
    plan.files = [purge_trial.inspect_file(os.path.realpath(root), r) for r in rels]
    assert purge_trial.delete_files(plan)["deleted"] == 2
    assert root.is_dir() and (root / "audio").is_dir()                                            # 비어도 유지
    assert not (root / "audio/spkA").exists() and not (root / "spkC").exists()                    # 화자·배치 폴더는 정리


@pytest.mark.parametrize("how", ["file_to_symlink", "dir_to_symlink"])
def test_delete_files_rechecks_each_path_right_before_unlinking(tmp_path, how):
    """계획 뒤에 파일/폴더가 바깥을 가리키는 심볼릭 링크로 바뀌면 삭제 직전 재검사가 막는다(errors>0). 바깥 파일은 무사.
    (A17: 삭제 직전 재검사 생략 — 폴더 링크일 때 링크를 따라가 바깥 파일을 지운다)"""
    root, outside = tmp_path / "r", tmp_path / "out"
    (root / "audio" / "spkA" / "1").mkdir(parents=True)
    outside.mkdir()
    (outside / "10.flac").write_bytes(b"OUTSIDE")
    (root / "audio/spkA/1/10.flac").write_bytes(b"x")
    plan = purge_trial.Plan(INFRA, "t", str(root))
    plan.files = [purge_trial.inspect_file(os.path.realpath(root), "audio/spkA/1/10.flac")]
    assert plan.files[0].status == "ok"                                                           # 계획 시점에는 정상
    if how == "file_to_symlink":
        (root / "audio/spkA/1/10.flac").unlink()
        (root / "audio/spkA/1/10.flac").symlink_to(outside / "10.flac")
    else:
        (root / "audio/spkA/1/10.flac").unlink()
        (root / "audio/spkA/1").rmdir()
        (root / "audio/spkA/1").symlink_to(outside, target_is_directory=True)
    res = purge_trial.delete_files(plan)
    assert res["errors"] == 1 and res["deleted"] == 0
    assert (outside / "10.flac").read_bytes() == b"OUTSIDE"
    assert (root / "audio/spkA/1").is_symlink() or (root / "audio/spkA/1/10.flac").is_symlink()   # 링크 자체도 건드리지 않음


def test_confirm_rechecks_blockers_after_planning_and_before_deleting_files(sc):
    """계획 뒤에 작업자가 살아나면 confirm() 이 파일을 지우기 **전에** 거부한다(exit 4, 파일·DB 무변경).
    (A18: confirm 시점 blockers 재검사 제거 — apply_plan 의 재검사만 남으면 파일이 이미 지워진 뒤 5 로 실패한다)"""
    plan = purge_trial.run_plan(sc.db.creds, INFRA, "trial", str(sc.root), 180, 10)
    assert plan.blockers == []
    run(sc.db, "UPDATE workers SET state='working', last_heartbeat=NOW() WHERE worker_id LIKE '%new'")
    db0, fs0 = snapshot_db(sc.db), snapshot_fs(sc.root)
    code, res = purge_trial.confirm(sc.db.creds, plan, 10)
    assert code == purge_trial.EXIT_REFUSED and res == {} and plan.blockers
    untouched(sc, db0, fs0)
    run(sc.db, "UPDATE workers SET state='stopped'")                                                # 대조군: 사유를 풀면 같은 plan 으로 통과
    code, res = purge_trial.confirm(sc.db.creds, plan, 10)
    assert code == purge_trial.EXIT_OK and res["files"]["deleted"] == 18


# ---------------------------------------------------------------- PT-02: make purge-trial 의 CONFIRM


def _make_n(*args: str) -> subprocess.CompletedProcess:
    """`make -n purge-trial …` (실행하지 않고 펼친 명령만)."""
    return subprocess.run(["make", "-n", "-C", str(PROJECT), "purge-trial", *args], capture_output=True, text=True)


def test_makefile_confirm_semantics_text():
    """도구 없이도 도는 확인: Makefile 이 CONFIRM 을 「값이 있으면 참」으로 읽지 않는다($(if $(CONFIRM)…) 금지, $(filter 1,…) 만)."""
    body = (PROJECT / "Makefile").read_text(encoding="utf-8").split("\npurge-trial:", 1)[1].split("\ndb-dump:", 1)[0]
    assert "$(if $(CONFIRM),--confirm" not in body and "$(if $(CONFIRM),,:ro)" not in body
    assert "$(filter 1,$(CONFIRM))" in body and "$(error" in body


@pytest.mark.skipif(shutil.which("make") is None, reason="개발 컨테이너에는 make 가 없다(호스트에서 실행)")
@pytest.mark.parametrize("args,destructive,error", [
    ([], False, False), (["CONFIRM="], False, False), (["CONFIRM=1"], True, False),
    (["CONFIRM=0"], False, True), (["CONFIRM=yes"], False, True), (["CONFIRM=true"], False, True),
])
def test_make_purge_trial_deletes_only_with_confirm_1(args, destructive, error):
    """CONFIRM 없음/빈 값 → dry-run(:ro, --confirm 없음) · CONFIRM=1 → 삭제 · 그 밖의 값(0·yes·true) → 거부(docker 명령이 아예 안 나온다)."""
    r = _make_n(*args)
    if error:
        assert r.returncode != 0 and "CONFIRM 은 1 만 허용" in r.stderr and "docker run" not in r.stdout
        return
    assert r.returncode == 0
    assert ("--confirm" in r.stdout) is destructive
    assert (":ro" in r.stdout) is (not destructive)


# ---------------------------------------------------------------- PT2-01: 사전 대조의 정밀도 (생존 뮤턴트 N4·N11·N12·A16)


SB_DRIFTS = [          # (설명, 화자, 어긋나게 만드는 SET 식) — 건드릴 키(s1·s3 의 구간 1)에서 한 열만 어긋나게
    ("synth_utts", "s1", "synth_utts=synth_utts+1"),
    ("synth_syllables", "s1", "synth_syllables=synth_syllables+1"),
    ("file_bytes", "s1", "file_bytes=file_bytes+1"),
    ("cheap_pass", "s1", "cheap_pass_unqc_sec=cheap_pass_unqc_sec+5"),
    ("planned_sec", "s3", "planned_sec=planned_sec+5"),
    ("synth_sec_relative_1e-4", "s1", "synth_sec=synth_sec*1.0001"),    # 허용오차(1e-6)보다 크고 1e-2 보다 작은 어긋남
]
HR_DRIFTS = [          # 건드릴 시간 행(시운전만 있던 옛 작업자 행)에서 한 열만
    ("batches", "batches=batches+1"), ("utt_ok", "utt_ok=utt_ok+1"), ("utt_fail", "utt_fail=utt_fail+1"),
    ("file_bytes", "file_bytes=file_bytes+1"), ("audio_sec", "audio_sec=audio_sec+5"),
]


@pytest.mark.parametrize("name,spk,expr", SB_DRIFTS, ids=[d[0] for d in SB_DRIFTS])
def test_pre_check_catches_every_drifted_speaker_bin_column(sc, capsys, name, spk, expr):
    """정리 전부터 집계가 원장과 어긋난 열이 하나라도 있으면 열마다 파일을 지우기 전에 거부한다(exit 4 · 무변경) —
    재계산이 덮어쓰는 뒤에는 이 사전 대조가 「이미 있던 어긋남」을 잡는 유일한 장치다. (뮤턴트 N11 정수 열 비교 제거 · A16 허용오차 1e-2)"""
    run(sc.db, f"UPDATE agg_speaker_bin SET {expr} WHERE speaker_id=%s AND bin_id=1", (spk,))
    db0, fs0 = snapshot_db(sc.db), snapshot_fs(sc.root)
    assert cli(sc, "--confirm") == 4, name
    assert "원장과 어긋난" in capsys.readouterr().out
    untouched(sc, db0, fs0)


@pytest.mark.parametrize("name,expr", HR_DRIFTS, ids=[d[0] for d in HR_DRIFTS])
def test_pre_check_catches_every_drifted_hourly_column(sc, capsys, name, expr):
    """시간 행(건드릴 (시, 작업자))의 열이 정리 전부터 어긋나 있어도 거부한다(exit 4 · 무변경).
    (뮤턴트 N4 사전 대조가 시간 행을 안 봄 · N12 audio_sec 비교 제거)"""
    run(sc.db, f"UPDATE agg_worker_hourly SET {expr} WHERE worker_id LIKE '%/old'")
    db0, fs0 = snapshot_db(sc.db), snapshot_fs(sc.root)
    assert cli(sc, "--confirm") == 4, name
    assert "원장과 어긋난" in capsys.readouterr().out
    untouched(sc, db0, fs0)


# ---------------------------------------------------------------- PT2-02: dry-run 미리보기


def test_preview_after_aggregate_is_never_negative():
    """미리보기 = 집계 합 − 키별 차감량(FLOAT 반올림 잔차가 남는다 — 생산 규모 dry-run 에서 cheap_pass 가 -5.2e-05 로 나왔다).
    집계는 음수가 될 수 없으므로 음수 잔차는 0 으로 표시한다. 정상 값은 그대로."""
    plan = purge_trial.Plan(INFRA, "t", "/x")
    plan.agg_before = {"synth_sec": 100.0, "cheap_pass_unqc_sec": 1.0, "synth_utts": 10, "file_bytes": 5}
    plan.sb = {("a", 1): {"synth_sec": 40.0, "cheap_pass_unqc_sec": 1.00005, "synth_utts": 4, "file_bytes": 0}}
    after = plan.agg_after()
    assert after["cheap_pass_unqc_sec"] == 0.0 and min(after.values()) >= 0.0
    assert after["synth_sec"] == 60.0 and after["synth_utts"] == 6 and after["file_bytes"] == 5


# ---------------------------------------------------------------- 새 planner(R14 철회) 앞의 정리
#
# 새 planner 는 한 배치에 길이 구간이 섞인 텍스트를 담는다. 집계 귀속은 정본 repo.split_est·repo.commit_synth 를 따른다:
#   planned_sec · synth_sec · synth_utts · synth_syllables = 발화의 bin_id 별 / file_bytes · cheap_pass_unqc_sec = batches.bin_id(첫 발화의 구간)
# 그리고 배치·샤드 커서와 한 몸으로 planner_stats(cursor_baseline · texts_assigned · texts_invalid)가 움직인다.

ZERO_SB = {"planned_sec": 0.0, "synth_sec": 0.0, "synth_utts": 0, "synth_syllables": 0, "file_bytes": 0, "cheap_pass_unqc_sec": 0.0}


@dataclass
class ScN(Sc):
    """새 planner 꼴 시나리오 핸들 — shards: 샤드 이름 → shard_id, cursor: 샤드 이름 → 지금까지 소비한 줄."""

    shards: dict[str, int] = field(default_factory=dict)
    cursor: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    flat: bool = False      # True 면 모든 발화의 구간 표시를 1 로 눌러 배치마다 구간이 하나(집계 귀속과 무관하게 통계만 보려는 변형)


def planner_batch(sc: ScN, tag: str, spk: str, shard: str, typ: str, spec: Sequence[tuple[int, int]], invalid: int = 0) -> int:
    """새 planner 가 하는 일: 화자 1명 + 받은 순서대로 담은 텍스트(spec = (음절, 구간 표시) 목록 — 구간이 섞인다),
    배치 구간 = 첫 발화의 구간, 샤드 커서 전진과 무효 줄 수를 같은 트랜잭션에(BatchPlan.advances·invalid_n)."""
    items = tuple(repo.PlannedUtt(f"{tag}-{j}", make_text(syl), typ, syl, syl / 6, 1 if sc.flat else b)
                  for j, (syl, b) in enumerate(spec))
    sc.cursor[shard] += len(items) + invalid
    plan = repo.BatchPlan(INFRA, spk, items[0].bin_id, items, advances=((sc.shards[shard], sc.cursor[shard]),), invalid_n=invalid)
    sc.ids[tag] = repo.insert_planned_batch(sc.db, plan, sc.cfg.config_version)
    return sc.ids[tag]


def utt_ids(db: Db, *text_ids: str) -> list[int]:
    """text_id → utt_id."""
    return [int(rows(db, "SELECT utt_id FROM utterances WHERE text_id=%s", (t,))[0]["utt_id"]) for t in text_ids]


def build_new(tmp_path: Path, db: Db, flat: bool = False) -> ScN:
    """새 planner 꼴 시나리오 — 시운전(trial_news)·일반(news) 텍스트가 같은 화자·같은 구간 키를 나눠 쓴다. 구간 5 = 범위 밖 표시.

    합성 완료: tA(s1 시운전 4발화 구간 1·2·1·3, 발화 1개 합성 실패 · 작업자 w0 — 시운전만 있는 시간 행)
               tB(s2 시운전 구간 1·5, 무효 줄 1) · nA(s1 일반 구간 2·1·2, 발화 1개 합성 실패) · nB(s1 일반 구간 1) — 작업자 w1 (시운전·일반이 섞인 시간 행)
    합성 실패(failed): tD(s2 시운전 구간 1·2)   미합성(pending): tC(s3 시운전 구간 1·2) · nC(s3 일반 구간 2·3 — 배치 구간 2, 발화는 구간 2·3)
    샤드 커서: trial_000 = tA 4 + tB 3(무효 1 포함) + tD 2 + tC 2 = 11 · news_000 = nA 3 + nB 1 + nC 2 = 6
    """
    root = tmp_path / "store"
    root.mkdir()
    d = mk_config_dict(root, INFRA)
    d["infra"]["audio_subdir"] = "audio"
    path, cfg = write_config(tmp_path / "config.yaml", d)
    for s in ("s1", "s2", "s3"):
        repo.register_speaker(db, INFRA, SpeakerRef(s, str(write_ref_audio(tmp_path / f"{s}.flac")), "참조 문장입니다."),
                              cfg.planner.length_bins)
    for name in ("trial_000", "news_000"):
        repo.register_text_shard(db, INFRA, str(root / "texts" / f"{name}.jsonl"), 1000)
    shards = {r["uri"].rsplit("/", 1)[1].removesuffix(".jsonl"): int(r["shard_id"])
              for r in rows(db, "SELECT shard_id, uri FROM text_shards")}
    outside = tmp_path / "outside"
    outside.mkdir()
    sc = ScN(db, root, tmp_path, path, cfg, {}, outside, shards=shards, flat=flat)
    planner_batch(sc, "tA", "s1", "trial_000", "trial_news", [(18, 1), (45, 2), (18, 1), (75, 3)])
    assert mk_worker(cfg, db, f"{INFRA}/n/g0/p1/w0", utt_ids(db, "tA-1")).run(once=True) == 0
    planner_batch(sc, "tB", "s2", "trial_000", "trial_news", [(18, 1), (105, 5)], invalid=1)
    planner_batch(sc, "nA", "s1", "news_000", "news", [(45, 2), (18, 1), (45, 2)])
    planner_batch(sc, "nB", "s1", "news_000", "news", [(18, 1)])
    assert mk_worker(cfg, db, f"{INFRA}/n/g0/p1/w1", utt_ids(db, "nA-0")).run(once=True) == 0
    planner_batch(sc, "tD", "s2", "trial_000", "trial_news", [(18, 1), (45, 2)])
    info = repo.WorkerInfo("x", INFRA, "synth", "n", gpu_index="0", proc_index=1, tts_model="t", config_version=cfg.config_version)
    claimed = repo.claim_batch(db, INFRA, "pending", "synth_running", info)
    assert claimed is not None and claimed.batch_id == sc.ids["tD"] and repo.fail_batch(db, claimed, "test")
    planner_batch(sc, "tC", "s3", "trial_000", "trial_news", [(18, 1), (45, 2)])
    planner_batch(sc, "nC", "s3", "news_000", "news", [(45, 2), (75, 3)])
    run(db, "UPDATE workers SET state='stopped', stop_reason='done'")
    repo.refresh_agg_daily(db, INFRA)
    return sc


@pytest.fixture
def scn(tmp_path, mdb):
    """새 planner 꼴 시나리오 + 환경변수(SSGT_) — mdb 가 내보낸다."""
    return build_new(tmp_path, mdb)


@pytest.fixture(params=[False, True], ids=["mixed_bins", "flat_bins"])
def scn_any(request, tmp_path, mdb):
    """scn 과 같되 구간이 섞인 것·배치마다 하나인 것 두 가지 — 통계(planner_stats)는 구간과 무관하게 맞아야 한다."""
    return build_new(tmp_path, mdb, flat=request.param)


def indep_ledger(db: Db) -> dict[tuple[str, int], dict]:
    """원장(utterances·batches)에서 직접 구한 (화자, 구간)별 6열 — purge_trial 코드와 repo 를 거치지 않는 독립 계산.
    귀속 규칙: planned·synth_* 는 발화의 구간 · file_bytes·cheap 는 batches.bin_id."""
    led: dict[tuple[str, int], dict] = defaultdict(lambda: dict(ZERO_SB))
    batch = {int(b["batch_id"]): b for b in rows(
        db, "SELECT batch_id, speaker_id, bin_id, status, file_bytes, CAST(cheap_pass_sec AS DOUBLE) AS cheap FROM batches")}
    for u in rows(db, "SELECT batch_id, speaker_id, bin_id, status, CAST(duration_sec AS DOUBLE) AS d, CAST(est_sec AS DOUBLE) AS e,"
                      " n_syllables FROM utterances"):
        k = (u["speaker_id"], int(u["bin_id"]))
        if u["status"] == "synthesized":
            led[k]["synth_sec"] += u["d"]
            led[k]["synth_utts"] += 1
            led[k]["synth_syllables"] += int(u["n_syllables"])
        if batch[int(u["batch_id"])]["status"] in ("pending", "synth_running"):
            led[k]["planned_sec"] += u["e"]
    for b in batch.values():
        if b["status"] == "synthesized":
            led[(b["speaker_id"], int(b["bin_id"]))]["file_bytes"] += int(b["file_bytes"] or 0)
            led[(b["speaker_id"], int(b["bin_id"]))]["cheap_pass_unqc_sec"] += float(b["cheap"] or 0.0)
    return led


def agg_diff(db: Db) -> list[str]:
    """agg_speaker_bin 의 모든 행 ↔ 독립 원장 — 어긋난 (키, 열) 설명(비면 일치). 실수는 상대 1e-6(집계 DOUBLE ↔ 원장 FLOAT)."""
    led = indep_ledger(db)
    agg = {(r["speaker_id"], int(r["bin_id"])): r for r in rows(db, "SELECT * FROM agg_speaker_bin")}
    bad = []
    for k in sorted(set(agg) | set(led)):
        for col in ZERO_SB:
            av = float(agg[k][col]) if k in agg else 0.0
            lv = float(led[k][col]) if k in led else 0.0
            if abs(av - lv) > 1e-6 * max(1.0, abs(av), abs(lv)):
                bad.append(f"{k} {col}: 집계 {av} ≠ 원장 {lv}")
    return bad


def text_gap(db: Db) -> list[int]:
    """모니터의 「버림」 = SUM(cursor_line) − cursor_baseline − texts_assigned − texts_invalid − texts_dup_skipped (infra 당 1행; 통계 행이 없으면 [])."""
    return [int(r["gap"]) for r in rows(
        db, "SELECT (SELECT COALESCE(SUM(cursor_line),0) FROM text_shards WHERE infra_id=s.infra_id) - s.cursor_baseline"
            " - s.texts_assigned - s.texts_invalid"
            " - COALESCE((SELECT texts_dup_skipped FROM planner_reuse WHERE infra_id=s.infra_id), 0) AS gap FROM planner_stats s")]


def test_new_planner_scenario_is_consistent_before_purge(scn):
    """시나리오 점검: 구간이 섞인 배치·합성된 배치 안의 실패 발화·범위 밖 표시가 실재하고, 정리 전에는 집계 == 독립 원장,
    텍스트 장부 버림 0, 그리고 purge_trial 의 원장 대조(ledger_mismatches)가 혼합 배치를 이해해 어긋남 0 이다."""
    mixed = rows(scn.db, "SELECT COUNT(*) AS n FROM (SELECT batch_id FROM utterances GROUP BY batch_id"
                         " HAVING COUNT(DISTINCT bin_id) > 1) t")[0]["n"]
    assert mixed == 6                                                                         # tA tB nA tC nC tD (nB 만 단일 구간)
    assert rows(scn.db, "SELECT COUNT(*) AS n FROM utterances u JOIN batches b USING (batch_id) WHERE u.status='failed'"
                        " AND b.status='synthesized'")[0]["n"] == 2                           # 합성 완료 배치 안의 실패 발화
    assert rows(scn.db, "SELECT COUNT(*) AS n FROM utterances WHERE bin_id=5")[0]["n"] == 1   # 범위 밖 표시
    assert rows(scn.db, "SELECT bin_id FROM batches WHERE batch_id=%s", (scn.ids["nC"],))[0]["bin_id"] == 2   # 배치 구간(2) ≠ 발화 구간(2·3)
    assert agg_diff(scn.db) == [] and text_gap(scn.db) == [0]
    assert mismatches(scn.db) == []                                                           # 수정 전: 혼합 pending 배치의 planned 를 못 맞춘다
    inv = e2e_smoke.check_invariants(scn.db, scn.root, scn.cfg, partial=True)
    assert all(v[0] for v in inv.values()), inv


def test_dry_run_accepts_mixed_bin_batches_and_changes_nothing(scn, capsys):
    """구간이 섞인 배치가 있어도 dry-run 은 거부하지 않고(exit 0 · 거부 사유 0) 아무것도 바꾸지 않는다.
    (수정 전: 배치 하나를 (화자, batches.bin_id) 한 키로 다뤄 사전 대조가 어긋나 exit 4)"""
    db0, fs0 = snapshot_db(scn.db), snapshot_fs(scn.root)
    assert cli(scn, "--json") == 0
    j = json.loads(capsys.readouterr().out)
    assert j["blockers"] == [] and j["batches"] == 4 and j["utterances"] == 10
    assert j["files"] == {"ok": 5}                                                            # 합성된 시운전 발화: tA 3(1개 실패) + tB 2
    untouched(scn, db0, fs0)


def test_confirm_mixed_bin_batches_recomputes_every_touched_bin_key(scn, capsys):
    """--confirm 뒤 agg_speaker_bin 의 **모든** 행이 독립 원장과 같다 — 시운전 배치가 건드린 키는 배치 구간(batches.bin_id)만이 아니라
    발화 구간 전부다. 일반분(같은 키를 나눠 쓴 nA·nB·nC)은 무손상, 합성된 배치 안의 실패 발화는 합성 수에 안 센다.
    (수정 전: exit 4 — 안 막혀도 배치 구간 밖 키가 낡은 채 남는다)"""
    normal0 = only_normal(scn.db)
    assert cli(scn, "--confirm") == 0, capsys.readouterr().out
    capsys.readouterr()
    assert rows(scn.db, "SELECT COUNT(*) AS n FROM utterances WHERE type LIKE 'trial%'")[0]["n"] == 0
    assert only_normal(scn.db) == normal0
    assert agg_diff(scn.db) == [] and mismatches(scn.db) == []
    agg = {(r["speaker_id"], int(r["bin_id"])): r for r in rows(scn.db, "SELECT * FROM agg_speaker_bin")}
    assert [agg[("s1", b)]["synth_utts"] for b in (1, 2, 3)] == [2, 1, 0]                     # nA-1·nB-0 / nA-2(nA-0 은 실패) / tA 는 사라짐
    assert [float(agg[("s3", b)]["planned_sec"]) for b in (1, 2, 3)] == pytest.approx([0.0, 7.5, 12.5])   # nC 의 예정분이 발화 구간별로
    assert all(float(v) == 0.0 for r in agg.values() if r["speaker_id"] == "s2"
               for v in (r["planned_sec"], r["synth_sec"], r["synth_utts"], r["file_bytes"], r["cheap_pass_unqc_sec"]))   # 범위 밖(5) 키 포함
    wk = {r["worker_id"].rsplit("/", 1)[1]: r for r in rows(scn.db, "SELECT * FROM agg_worker_hourly")}
    assert list(wk) == ["w1"] and wk["w1"]["batches"] == 2 and wk["w1"]["utt_ok"] == 3 and wk["w1"]["utt_fail"] == 1   # nA·nB 만
    assert {p.relative_to(scn.root).as_posix() for p in scn.root.rglob("*.flac")} == {
        r["filepath"] for r in rows(scn.db, "SELECT filepath FROM utterances WHERE filepath IS NOT NULL")}
    assert cli(scn, "--confirm") == 0 and "지울 대상이 없다" in capsys.readouterr().out         # 멱등


def test_planner_stats_are_rebased_in_the_same_transaction(scn_any, capsys):
    scn = scn_any
    """시운전 배치·샤드 행을 지우면 planner_stats 가 지워진 데이터를 가리킨다 — 같은 트랜잭션에서 남은 샤드 기준으로 다시 맞춘다:
    cursor_baseline = 남은 샤드 커서 합 · texts_assigned = texts_invalid = 0. 그래서 모니터의 「버림」(SUM(cursor_line) − baseline − assigned − invalid)이 0 으로 남는다.
    dry-run 은 그 변화(전·후)를 미리 보여 준다. (수정 전: 통계가 그대로라 버림이 어긋난다)"""
    before = rows(scn.db, "SELECT * FROM planner_stats")[0]
    assert text_gap(scn.db) == [0] and int(before["texts_assigned"]) == 16 and int(before["texts_invalid"]) == 1
    assert scn.cursor["news_000"] == 6 and scn.cursor["trial_000"] == 11
    assert cli(scn, "--json") == 0
    ps = json.loads(capsys.readouterr().out)["planner_stats"]
    assert ps["before"]["texts_assigned"] == 16 and ps["before"]["discarded"] == 0
    assert ps["after"] == {"cursor_baseline": 6, "texts_assigned": 0, "texts_invalid": 0, "texts_dup_skipped": 0}
    assert rows(scn.db, "SELECT * FROM planner_stats")[0] == before                           # dry-run 은 안 바꾼다
    assert cli(scn, "--confirm") == 0, capsys.readouterr().out
    after = rows(scn.db, "SELECT * FROM planner_stats")
    assert len(after) == 1
    assert (int(after[0]["cursor_baseline"]), int(after[0]["texts_assigned"]), int(after[0]["texts_invalid"])) == (6, 0, 0)
    assert text_gap(scn.db) == [0]
    assert rows(scn.db, "SELECT COUNT(*) AS n FROM text_shards")[0]["n"] == 1
    capsys.readouterr()
    snap = rows(scn.db, "SELECT * FROM planner_stats")
    assert cli(scn, "--confirm") == 0 and rows(scn.db, "SELECT * FROM planner_stats") == snap   # 두 번째 실행은 통계도 안 건드린다


def test_purge_tolerates_missing_planner_stats_row(scn_any):
    scn = scn_any
    """통계 행이 아직 없는 인프라(새 planner 가 한 번도 안 돈 곳)에서도 정리가 되고, 통계 행을 새로 만들지도 않는다."""
    run(scn.db, "DELETE FROM planner_stats")
    assert cli(scn, "--confirm") == 0
    assert rows(scn.db, "SELECT COUNT(*) AS n FROM planner_stats")[0]["n"] == 0
    assert rows(scn.db, "SELECT COUNT(*) AS n FROM utterances WHERE type LIKE 'trial%'")[0]["n"] == 0 and agg_diff(scn.db) == []


def test_purge_tolerates_missing_planner_stats_table(scn_any, capsys):
    scn = scn_any
    """planner_stats 표 자체가 없는 DB(스키마 v2, make db-schema 전)에서도 dry-run·confirm 모두 정상이다. (표 이름을 잠시 바꿔 시험한다)"""
    run(scn.db, "RENAME TABLE planner_stats TO planner_stats_hold")
    try:
        assert cli(scn) == 0
        capsys.readouterr()
        assert cli(scn, "--confirm") == 0
        assert rows(scn.db, "SELECT COUNT(*) AS n FROM utterances WHERE type LIKE 'trial%'")[0]["n"] == 0 and agg_diff(scn.db) == []
    finally:
        run(scn.db, "RENAME TABLE planner_stats_hold TO planner_stats")


def test_purge_removes_the_read_records_of_deleted_utterances(scn_any, capsys):
    """R17: 지운 발화의 (화자, text_id) 읽은 기록(speaker_text_used)도 같은 트랜잭션에서 지운다 — 남기면 그 화자는 지운 문장을 영영 다시 받지 못한다.
    남은 발화의 기록은 그대로(발화 ↔ 기록 한 행씩), 소진 표시는 해제, 건너뜀 통계는 0 으로. dry-run 은 아무것도 안 바꾸고 지울 행 수를 미리 보여 준다."""
    scn = scn_any
    n_trial = rows(scn.db, "SELECT COUNT(*) AS n FROM utterances WHERE type LIKE 'trial%'")[0]["n"]
    n_all = rows(scn.db, "SELECT COUNT(*) AS n FROM utterances")[0]["n"]
    assert 0 < n_trial < n_all and rows(scn.db, "SELECT COUNT(*) AS n FROM speaker_text_used")[0]["n"] == n_all
    run(scn.db, "UPDATE speaker_keys SET exh_lines=123")
    run(scn.db, "UPDATE planner_reuse SET texts_dup_skipped=5")        # 건너뜀 장부는 정리 뒤 0 으로 다시 맞춰진다(planner_stats 와 같이)
    victim = rows(scn.db, "SELECT speaker_id, text_id FROM utterances WHERE type LIKE 'trial%' ORDER BY utt_id LIMIT 1")[0]
    snap = snapshot_db(scn.db)
    assert cli(scn, "--json") == 0
    out = json.loads(capsys.readouterr().out)
    assert out["speaker_text_used_rows"] == n_trial and snapshot_db(scn.db) == snap     # 미리보기만 — 아무것도 안 바뀐다
    assert cli(scn, "--confirm") == 0, capsys.readouterr().out
    assert rows(scn.db, "SELECT COUNT(*) AS n FROM speaker_text_used")[0]["n"] == n_all - n_trial
    left = rows(scn.db, "SELECT COUNT(*) AS n FROM utterances u JOIN speaker_keys k ON k.speaker_id=u.speaker_id"
                        " JOIN speaker_text_used t ON t.speaker_no=k.speaker_no AND t.text_key=" + db_mod.TEXT_KEY_SQL.format(col="u.text_id"))[0]["n"]
    assert left == n_all - n_trial                                                      # 남은 발화마다 기록이 정확히 한 행
    assert rows(scn.db, "SELECT COUNT(*) AS n FROM speaker_keys WHERE exh_lines IS NOT NULL")[0]["n"] == 0
    assert rows(scn.db, "SELECT texts_dup_skipped AS d FROM planner_reuse")[0]["d"] == 0 and text_gap(scn.db) == [0]
    item = repo.PlannedUtt(victim["text_id"], make_text(18), "news", 18, 3.0, 1)       # 지운 문장을 같은 화자가 다시 받을 수 있다(기록이 남았다면 DuplicateSpeakerText)
    repo.insert_planned_batch(scn.db, repo.BatchPlan(INFRA, victim["speaker_id"], 1, (item,)), scn.cfg.config_version)
    capsys.readouterr()
    assert cli(scn, "--confirm") == 0 and rows(scn.db, "SELECT COUNT(*) AS n FROM speaker_text_used")[0]["n"] == n_all - n_trial + 1   # 멱등: 두 번째 실행은 대상 0


def test_retry_utterance_shares_its_key_so_plan_count_equals_delete_count_across_chunks(scn, monkeypatch, capsys):
    'test purge trial'
    failed = rows(scn.db, "SELECT utt_id, speaker_id, text_id FROM utt_failures ORDER BY utt_id LIMIT 1")[0]
    run(scn.db, "UPDATE utt_failures SET retry_state='requested' WHERE utt_id=%s", (failed["utt_id"],))
    item = repo.PlannedUtt(failed["text_id"], make_text(18), "trial_news", 18, 3.0, 1)
    repo.insert_retry_batch(scn.db, repo.BatchPlan(INFRA, failed["speaker_id"], 1, (item,)), [int(failed["utt_id"])], scn.cfg.config_version)
    assert rows(scn.db, "SELECT COUNT(*) AS n FROM utterances WHERE speaker_id=%s AND text_id=%s", (failed["speaker_id"], failed["text_id"]))[0]["n"] == 2   # 같은 키 둘
    n_trial = rows(scn.db, "SELECT COUNT(*) AS n FROM utterances WHERE type LIKE 'trial%'")[0]["n"]
    n_used = rows(scn.db, "SELECT COUNT(*) AS n FROM speaker_text_used")[0]["n"]
    real = purge_trial.chunks
    monkeypatch.setattr(purge_trial, "chunks", lambda seq, n=1: real(seq, 1))
    plan = purge_trial.run_plan(scn.db.creds, INFRA, "trial", str(scn.root), 180, 10)
    keys = plan.used_keys[failed["speaker_id"]]
    assert len(keys) == len(set(keys)) + 1 and plan.used_rows == n_trial - 1          # 키 목록에는 중복이 남아 있고(원본), 세는 쪽이 중복 제거한다
    assert cli(scn, "--confirm") == 0, capsys.readouterr().out
    assert rows(scn.db, "SELECT COUNT(*) AS n FROM speaker_text_used")[0]["n"] == n_used - (n_trial - 1)      # 실제 삭제 수 == 계획 수 (abort 아님)
    assert rows(scn.db, "SELECT COUNT(*) AS n FROM utterances WHERE type LIKE 'trial%'")[0]["n"] == 0 and agg_diff(scn.db) == []


def test_purge_tolerates_missing_read_record_table(scn_any, capsys):
    """speaker_text_used 표가 없는 DB(스키마 v3 이하)에서도 dry-run·confirm 이 정상이다 — 읽은 기록 단계는 건너뛴다."""
    scn = scn_any
    run(scn.db, "RENAME TABLE speaker_text_used TO speaker_text_used_hold")
    try:
        assert cli(scn, "--json") == 0
        assert json.loads(capsys.readouterr().out)["speaker_text_used_rows"] is None
        assert cli(scn, "--confirm") == 0
        assert rows(scn.db, "SELECT COUNT(*) AS n FROM utterances WHERE type LIKE 'trial%'")[0]["n"] == 0 and agg_diff(scn.db) == []
    finally:
        run(scn.db, "RENAME TABLE speaker_text_used_hold TO speaker_text_used")


def test_purge_aborts_if_read_records_change_after_plan(scn_any):
    """계획 뒤 읽은 기록의 행 수가 달라지면(다른 쓰기가 끼어듦) 삭제 행 수가 계획과 달라 PurgeAbort — 롤백으로 아무것도 안 바뀐다."""
    scn = scn_any
    plan = purge_trial.run_plan(scn.db.creds, INFRA, "trial", str(scn.root), 180, 10)
    victim = rows(scn.db, "SELECT k.speaker_no, u.text_id FROM utterances u JOIN speaker_keys k ON k.speaker_id=u.speaker_id"
                          " WHERE u.type LIKE 'trial%' LIMIT 1")[0]
    run(scn.db, "DELETE FROM speaker_text_used WHERE speaker_no=%s AND text_key=" + db_mod.TEXT_KEY_SQL.format(col="%s"),
        (victim["speaker_no"], victim["text_id"]))
    db0 = snapshot_db(scn.db)
    with pytest.raises(purge_trial.PurgeAbort, match="speaker_text_used"):
        scn.db.call_with_retry(lambda cur: purge_trial.apply_plan(cur, plan))
    assert snapshot_db(scn.db) == db0


def test_stats_rebase_is_rolled_back_with_the_rest(scn_any, monkeypatch):
    scn = scn_any
    """통계 재설정은 같은 트랜잭션이다 — 뒤 단계(원장 대조)가 실패해 ROLLBACK 되면 통계도 원래대로다."""
    plan = purge_trial.run_plan(scn.db.creds, INFRA, "trial", str(scn.root), 180, 10)
    monkeypatch.setattr(purge_trial, "_recompute_speaker_bins", lambda *a, **k: None)
    db0, st0 = snapshot_db(scn.db), rows(scn.db, "SELECT * FROM planner_stats")
    with pytest.raises(purge_trial.PurgeAbort, match="원장 대조 실패"):
        scn.db.call_with_retry(lambda cur: purge_trial.apply_plan(cur, plan))
    assert snapshot_db(scn.db) == db0 and rows(scn.db, "SELECT * FROM planner_stats") == st0


def test_text_ledger_gap_stays_zero_after_purge(scn_any):
    """모니터 「버림」 계산의 핵심만: 정리 뒤에도 SUM(cursor_line) − baseline − assigned − invalid == 0.
    (수정 전: 지워진 샤드 커서(11)·배치(16 발화)·무효(1)가 통계에 남아 −11 — 지워진 데이터를 가리킨다)"""
    assert text_gap(scn_any.db) == [0]
    assert cli(scn_any, "--confirm") == 0
    assert text_gap(scn_any.db) == [0]


def test_aborts_when_planner_stats_row_vanishes_after_plan(scn):
    """계획 뒤에 통계 행이 사라지면(누가 지웠다) 트랜잭션을 중단한다 — 통계가 없는 채로 조용히 지나가지 않는다. 무변경."""
    plan = purge_trial.run_plan(scn.db.creds, INFRA, "trial", str(scn.root), 180, 10)
    assert plan.stats is not None
    run(scn.db, "DELETE FROM planner_stats")
    db0 = snapshot_db(scn.db)
    with pytest.raises(purge_trial.PurgeAbort, match="planner_stats"):
        scn.db.call_with_retry(lambda cur: purge_trial.apply_plan(cur, plan))
    assert snapshot_db(scn.db) == db0


class _FakeCur:
    """execute 에서 지정한 예외를 던지거나, 지정한 행을 돌려주는 커서."""

    def __init__(self, exc: Exception | None = None, row: dict | None = None):
        self.exc, self.row = exc, row

    def execute(self, sql: str, args: Any = None) -> None:
        if self.exc is not None:
            raise self.exc

    def fetchone(self) -> dict | None:
        return self.row


def test_read_planner_stats_hides_only_a_missing_table():
    """「표 없음」(1146 — 스키마 v2)만 통계 없음(None)으로 본다. 권한 없음(1142)처럼 다른 오류는 숨기지 않는다 — 숨기면 통계를 못 읽은 채 정리해
    통계가 지워진 데이터를 가리키게 된다."""
    err = pymysql.err.ProgrammingError
    assert purge_trial.read_planner_stats(_FakeCur(exc=err(1146, "no such table")), INFRA) is None
    assert purge_trial.read_planner_stats(_FakeCur(row=None), INFRA) is None
    assert purge_trial.read_planner_stats(_FakeCur(row={"cursor_baseline": 3, "texts_assigned": 2, "texts_invalid": 1}), INFRA) == {
        "cursor_baseline": 3, "texts_assigned": 2, "texts_invalid": 1}
    with pytest.raises(pymysql.err.ProgrammingError):
        purge_trial.read_planner_stats(_FakeCur(exc=err(1142, "SELECT command denied")), INFRA)
