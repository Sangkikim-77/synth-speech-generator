'화자 지정 합성음 정리'

from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from lib import failures, repo
from lib.db import Db
from lib.text import JsonlShardSource
from lib.tts.base import SpeakerRef
from scripts import purge_speakers as ps
from scripts import purge_trial as pt
from scripts import register_speakers
from tests.conftest import PROJECT
from tests.dbkit import export_env, mk_config_dict, write_config, write_texts
from tests.test_purge_speakers import (
    _secs_to_next_hour,
    _waits,
    add,
    claim_specific,
    first_utt,
    mk_worker,
    one,
    put_flac,
    rows,
    run,
    snapshot_fs,
)
from workflows import planner as pl
from workflows import synth_worker as sw

INFRA = "test-infra"
SR = PROJECT / "output" / "speaker_refs"
CRAWL = SR / "example" / "refs.jsonl"
NIA = SR / "2026-10-13-nia-1" / "refs.jsonl"
PKG = SR / "2026-10-14-nia-loud-1"
SUBSET = PKG / "subsets" / "lufs_lt_neg38.txt"
NEW_REFS = PKG / "refs_register_197.jsonl"
W1, W2 = f"{INFRA}/n/g0/p1/e2e1", f"{INFRA}/n/g0/p1/e2e2"
TABLES = ("speakers", "text_shards", "gen_configs", "batches", "utterances", "workers", "agg_worker_hourly", "agg_speaker_bin", "agg_daily",
          "planner_stats", "planner_reuse", "speaker_keys", "speaker_text_used", "utt_failures", "id_alloc", "schema_meta")

pytestmark = [pytest.mark.skipif(os.environ.get("RUN_PURGE_E2E") != "1",
                                 reason="실제 규모 E2E 는 opt-in(RUN_PURGE_E2E=1) — 커밋 게이트 시간 밖. 근거: 독립 검증 판정서의 E2E"),
              pytest.mark.skipif(not all(p.is_file() for p in (CRAWL, NIA, SUBSET, NEW_REFS)),
                                 reason="운영 등록 입력(output/speaker_refs/…)이 없다 — 이 작업 트리에서만 돈다")]


class _Sc:
    """claim_specific 가 쓰는 최소 핸들."""

    def __init__(self, db: Db, cfg: Any) -> None:
        self.db, self.cfg = db, cfg


def checksums(db: Db) -> dict[str, Any]:
    """전 표 CHECKSUM(행 내용 전부 — BLOB 포함)."""
    return {r["Table"].split(".")[-1]: r["Checksum"] for r in rows(db, "CHECKSUM TABLE " + ", ".join(TABLES))}


def register(cfg_path: Path, tmp: Path, refs: Path, *extra: str) -> tuple[int, dict]:
    """register_speakers CLI(운영 등록과 같은 진입점)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = register_speakers.main(["--config", str(cfg_path), "--env-file", str(tmp / "none.env"), "--file", str(refs), *extra])
    return code, json.loads(buf.getvalue().strip().splitlines()[-1])


def cli(cfg_path: Path, tmp: Path, phase: str, *extra: str) -> int:
    """purge_speakers CLI — 운영 대상 목록 파일 그대로."""
    return ps.main([phase, "--config", str(cfg_path), "--env-file", str(tmp / "none.env"), "--speaker-file", str(SUBSET),
                    "--journal", str(tmp / "journal.jsonl"), "--settle-sec", "0", "--poll-sec", "0.2", *extra])


def marks(n: int) -> str:
    return ",".join(["%s"] * n)


def stable_dump(db: Db, spk: list[str], batch_ids: set[int]) -> list:
    """그 화자들의 확정된 배치(batch_ids)와 그 발화·실패 행 — D 와 경합 쓰레드 어느 쪽도 바꾸면 안 되는 행."""
    b = [r for r in rows(db, f"SELECT * FROM batches WHERE speaker_id IN ({marks(len(spk))}) ORDER BY batch_id", tuple(spk)) if r["batch_id"] in batch_ids]
    u = [r for r in rows(db, f"SELECT * FROM utterances WHERE speaker_id IN ({marks(len(spk))}) ORDER BY utt_id", tuple(spk)) if r["batch_id"] in batch_ids]
    f = rows(db, f"SELECT * FROM utt_failures WHERE speaker_id IN ({marks(len(spk))}) ORDER BY utt_id", tuple(spk))
    return [b, u, f]


def test_e2e_full_scale_protocol(tmp_path, fresh_db, monkeypatch, capsys):
    db = fresh_db
    timing: dict[str, float] = {}
    root = tmp_path / "store"
    root.mkdir()
    d = mk_config_dict(root, INFRA, planner__pending_buffer_batches=300)
    d["infra"]["audio_subdir"] = "audio"
    cfg_path, cfg = write_config(tmp_path / "config.yaml", d)
    # ---- 등록: 운영과 같은 입력·같은 CLI
    t0 = time.monotonic()
    c1, o1 = register(cfg_path, tmp_path, CRAWL)
    c2, o2 = register(cfg_path, tmp_path, NIA)
    timing["register_4242_sec"] = time.monotonic() - t0
    assert (c1, o1["inserted"], c2, o2["inserted"]) == (0, 2218, 0, 2024), (o1, o2)
    assert one(db, "SELECT COUNT(*) FROM speakers") == 4242 and one(db, "SELECT COUNT(*) FROM agg_speaker_bin") == 4242 * 5
    targets = ps.read_speaker_file(SUBSET)
    tset = set(targets)
    assert len(targets) == 197 and tset <= {r["speaker_id"] for r in rows(db, "SELECT speaker_id FROM speakers WHERE speaker_id LIKE 'nia%%'")}
    nia_ids = [json.loads(x)["ref_speaker_id"] for x in NIA.read_text(encoding="utf-8").splitlines()]
    crawl_ids = [json.loads(x)["ref_speaker_id"] for x in CRAWL.read_text(encoding="utf-8").splitlines()]
    busy_t = targets[:6]                                                     # 합성음이 있는 대상(목록 앞 6명 — D 의 앞 묶음들)
    busy_n = crawl_ids[:3] + [s for s in nia_ids if s not in tset][:3]       # 합성음이 있는 비대상(crawl 3 · NIA 3)
    if _secs_to_next_hour(db) < 150:                                         # 대상 합성 ~ 재개 D(hour_window_sec)가 같은 시간 행에 들어가게(정각을 넘으면 경합 키가 갈린다)
        time.sleep(_secs_to_next_hour(db) + 1)
    # ---- 합성: 대상·비대상을 같은 작업자 W1 이 같은 시각에, 비대상 일부는 W2 도
    t_window = time.monotonic()
    ids: dict[str, list[int]] = {s: [add(db, cfg, s, 12, f"{s}-{j}") for j in range(8)] for s in busy_t + busy_n}
    fail = [first_utt(db, ids[s][0]) for s in busy_t[:3] + busy_n[:2]]
    t0 = time.monotonic()
    assert mk_worker(cfg, db, W1, tuple(fail)).run(once=True) == 0
    timing["synth_sec"] = time.monotonic() - t0
    for s in busy_n[3:]:
        add(db, cfg, s, 6, f"{s}-w2")
    assert mk_worker(cfg, db, W2).run(once=True) == 0
    rel = f"_failed_audio/{busy_t[0]}/{ids[busy_t[0]][0]}/{fail[0]}.flac"     # 실패한 소리 보관 파일
    put_flac(root / rel)
    run(db, "UPDATE utt_failures SET audio_path=%s WHERE utt_id=%s", (rel, fail[0]))
    failures.request_retry(db, [fail[1]], requested_by="e2e")              # 대상의 재시도 배치(pending, queued 연결)
    u = rows(db, "SELECT speaker_id, text_id, text, type, n_syllables, CAST(est_sec AS DOUBLE) AS e, bin_id FROM utterances WHERE utt_id=%s", (fail[1],))[0]
    it = repo.PlannedUtt(u["text_id"], u["text"], u["type"], int(u["n_syllables"]), float(u["e"]), int(u["bin_id"]))
    retry_bid = repo.insert_retry_batch(db, repo.BatchPlan(INFRA, u["speaker_id"], it.bin_id, (it,)), [fail[1]], cfg.config_version)
    p_ids = {s: add(db, cfg, s, 6, f"{s}-p") for s in busy_t + busy_n}      # pending
    texts = write_texts(tmp_path / "texts.jsonl", 2000)
    repo.register_text_shard(db, INFRA, str(texts), 2000)
    repo.refresh_agg_daily(db, INFRA)
    run(db, "UPDATE workers SET state='idle', last_heartbeat=NOW()")        # 작업자는 살아 있다
    assert db.call_with_retry(lambda cur: pt.ledger_mismatches(cur, INFRA)) == []
    live_bid = p_ids[busy_t[1]]
    live = claim_specific(_Sc(db, cfg), live_bid, W1)                           # 대상 배치 하나가 점유 중(작업자가 막 집음)
    n_target_utts = one(db, f"SELECT COUNT(*) FROM utterances WHERE speaker_id IN ({marks(6)})", tuple(busy_t))
    n_target_files = len(ps.leftover_files(cfg, targets))
    done_n = {r["batch_id"] for r in rows(db, f"SELECT batch_id FROM batches WHERE status<>'pending' AND speaker_id IN ({marks(6)})", tuple(busy_n))}
    nt0 = stable_dump(db, busy_n, done_n)
    spk0 = {r["speaker_id"]: (r["ref_audio_sha256"], r["m"]) for r in rows(db, "SELECT speaker_id, ref_audio_sha256, MD5(ref_audio_blob) AS m FROM speakers")}

    # ---- A · B
    assert cli(cfg_path, tmp_path, "deactivate", "--confirm") == 0
    assert one(db, "SELECT COUNT(*) FROM speakers WHERE active=0") == 197
    assert cli(cfg_path, tmp_path, "cancel", "--confirm") == 0
    assert one(db, f"SELECT COUNT(*) FROM batches WHERE status='pending' AND speaker_id IN ({marks(197)})", tuple(targets)) == 0
    assert one(db, "SELECT COUNT(*) FROM batches WHERE batch_id=%s", (retry_bid,)) == 0
    assert one(db, "SELECT retry_state FROM utt_failures WHERE utt_id=%s", (fail[1],)) == "failed_again"
    assert one(db, "SELECT status FROM batches WHERE batch_id=%s", (live_bid,)) == "synth_running"
    # ---- ⑥ 점유 배치가 남은 채 D → 거부, 무변경
    cs0, fs0 = checksums(db), snapshot_fs(root)
    capsys.readouterr()
    assert cli(cfg_path, tmp_path, "delete", "--confirm") == 4
    assert "점유 중인 배치 1개" in capsys.readouterr().out
    assert checksums(db) == cs0 and snapshot_fs(root) == fs0
    # ---- ① dry-run 은 아무것도 안 바꾼다(모든 단계)
    for phase in ("run", "deactivate", "cancel", "wait", "delete", "check"):
        cli(cfg_path, tmp_path, phase)
    capsys.readouterr()
    assert cli(cfg_path, tmp_path, "delete", "--json") == 4
    j = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert j["speakers"] == 197 and j["active"] == 0 and len(j["live"]) == 1 and j["files"]["ok"] == n_target_files and j["synth_hours"] > 0
    assert checksums(db) == cs0 and snapshot_fs(root) == fs0
    # ---- ④ 대조군: 합성음이 있는 대상은 교체 거부(in_use) — 무변경
    six = tmp_path / "six.jsonl"
    six.write_text("".join(x + "\n" for x in NEW_REFS.read_text(encoding="utf-8").splitlines() if json.loads(x)["ref_speaker_id"] in set(busy_t)),
                   encoding="utf-8")
    c, o = register(cfg_path, tmp_path, six, "--replace", "--path-prefix-map", f"/app={PROJECT}")
    assert c == 1 and o["in_use"] == 6, o
    assert checksums(db) == cs0
    # ---- C: 점유 배치는 작업자 쓰레드가 1.5 s 뒤 확정한다 — 그때까지 기다린다
    fin: dict[str, Any] = {}

    def finish_live() -> None:
        time.sleep(1.5)
        fin["outcome"] = mk_worker(cfg, db, W1).process_batch(live)

    th = threading.Thread(target=finish_live)
    th.start()
    t0 = time.monotonic()
    assert cli(cfg_path, tmp_path, "wait", "--confirm", "--wait-sec", "60") == 0
    timing["wait_sec"] = time.monotonic() - t0
    th.join()
    assert fin["outcome"] == sw.COMMITTED and timing["wait_sec"] >= 1.0
    # ---- ⑤ D 도중 계정 잠금 → exit 3 → 재개
    user, pw = f"pe{os.getpid() % 100000}", "pw-e2e-only"
    run(db, f"CREATE USER IF NOT EXISTS '{user}'@'%' IDENTIFIED BY '{pw}'")
    run(db, f"GRANT ALL ON `{db.creds.database}`.* TO '{user}'@'%'")
    monkeypatch.setenv("SSGT_USER", user)
    monkeypatch.setenv("SSGT_PASSWORD", pw)
    seen = {"n": 0}

    def lock_account() -> None:
        seen["n"] += 1
        if seen["n"] == 2:
            run(db, f"ALTER USER '{user}'@'%' ACCOUNT LOCK")
            for r in rows(db, "SELECT id FROM information_schema.processlist WHERE user=%s", (user,)):
                run(db, f"KILL {int(r['id'])}")

    st: dict[str, Any] = {"commits": 0, "waits": 0, "errors": []}
    ps.POINTS["after_files"] = lock_account
    try:
        assert cli(cfg_path, tmp_path, "delete", "--confirm") == 3
        assert [s for s in busy_t if one(db, "SELECT COUNT(*) FROM utterances WHERE speaker_id=%s", (s,)) == 0] == busy_t[:1]
        assert one(db, "SELECT COUNT(*) FROM utterances WHERE speaker_id=%s", (busy_t[1],)) > 0          # 둘째 묶음: DB 는 그대로
        assert not [f for f in ps.leftover_files(cfg, [busy_t[1]]) if f.startswith("audio/")]            # 파일은 지워졌다
        ps.POINTS.clear()
        run(db, f"ALTER USER '{user}'@'%' ACCOUNT UNLOCK")
        # ---- ③ 재개한 D: 비대상 확정(같은 작업자 W1 — 같은 시간 행)·일별 롤업이 계속 들어오는 중
        for i in range(150):
            add(db, cfg, busy_n[i % 3], 2, f"c{i}", syl=(6, 6))
        stop = threading.Event()

        def writer() -> None:
            w = mk_worker(cfg, db, W1)
            try:
                while not stop.is_set():
                    n = len(w.outcomes)
                    w.run(max_batches=1, once=True)
                    if len(w.outcomes) == n:
                        time.sleep(0.01)
                    elif w.outcomes[-1] == sw.COMMITTED:
                        st["commits"] += 1
            except Exception as e:  # noqa: BLE001
                st["errors"].append(repr(e))

        def daily() -> None:
            while not stop.is_set():
                try:
                    repo.refresh_agg_daily(db, INFRA)
                except Exception as e:  # noqa: BLE001
                    st["errors"].append(repr(e))
                time.sleep(0.02)

        def watch() -> None:
            t_end = time.monotonic() + 0.5
            while time.monotonic() < t_end:
                st["waits"] = max(st["waits"], _waits(db))
                time.sleep(0.05)

        ps.POINTS["before_hourly_lock"] = lambda: time.sleep(0.4)
        ps.POINTS["after_hourly_ledger"] = watch
        ths = [threading.Thread(target=writer), threading.Thread(target=daily)]
        for t in ths:
            t.start()
        time.sleep(0.2)
        c0 = st["commits"]
        t0 = time.monotonic()
        assert cli(cfg_path, tmp_path, "delete", "--confirm", "--lock-wait-sec", "30") == 0
        timing["delete_resume_sec"] = time.monotonic() - t0
        timing["hour_window_sec"] = time.monotonic() - t_window          # 같은 시간 행이어야 하는 구간(합성 ~ 재개 D 끝)
        st["during"] = st["commits"] - c0
        time.sleep(0.3)
        stop.set()
        for t in ths:
            t.join(timeout=120)
    finally:
        ps.POINTS.clear()
        run(db, f"DROP USER IF EXISTS '{user}'@'%'")
        export_env(db.creds, monkeypatch)                                    # 이하 root(시험 DB 관리자)로
    assert not st["errors"] and st["during"] > 0 and st["waits"] > 0, st
    # ---- ② 결과: 대상 0 · 비대상 확정분 무변경 · 참조 음성 무변경 · 집계 = 원장(전수)
    res = db.call_with_retry(lambda cur: ps.residual(cur, targets))
    assert res == {"active": 0, "batches": 0, "utterances": 0, "utt_failures": 0, "speaker_text_used": 0, "speaker_keys_exhausted": 0,
                   "agg_speaker_bin_nonzero": 0}, res
    assert ps.leftover_files(cfg, targets) == []
    assert db.call_with_retry(lambda cur: pt.ledger_mismatches(cur, INFRA)) == []
    assert one(db, f"SELECT COUNT(*) FROM agg_speaker_bin WHERE speaker_id IN ({marks(197)})", tuple(targets)) == 197 * 5
    assert stable_dump(db, busy_n, done_n) == nt0
    spk1 = {r["speaker_id"]: (r["ref_audio_sha256"], r["m"]) for r in rows(db, "SELECT speaker_id, ref_audio_sha256, MD5(ref_audio_blob) AS m FROM speakers")}
    assert spk1 == spk0                                                      # 참조 음성은 D 가 건드리지 않는다
    # ---- ④ E: 교체 등록(운영 파일 그대로) → BLOB sha256 = 보정 FLAC
    gain = {r["ref_speaker_id"]: r for r in csv.DictReader((PKG / "gain_table.csv").open(encoding="utf-8"))}
    assert cli(cfg_path, tmp_path, "check") == 0
    assert cli(cfg_path, tmp_path, "check", "--refs", str(NEW_REFS)) == 4    # 교체 전 — sha 다름
    assert cli(cfg_path, tmp_path, "activate", "--confirm", "--refs", str(NEW_REFS)) == 4
    t0 = time.monotonic()
    c, o = register(cfg_path, tmp_path, NEW_REFS, "--replace")
    timing["replace_197_sec"] = time.monotonic() - t0
    assert c == 0 and o["replaced"] == 197 and o["via"] == {"audio_rel": 197}, o
    got = {r["speaker_id"]: r for r in rows(db, f"SELECT speaker_id, ref_audio_sha256, active, meta, ref_audio_path FROM speakers WHERE speaker_id IN ({marks(197)})",
                                            tuple(targets))}
    for s in targets:
        assert got[s]["ref_audio_sha256"] == gain[s]["out_sha256"] != spk0[s][0] and got[s]["active"] == 0, s
        m = json.loads(got[s]["meta"])
        assert m["ref_normalized"] is True and m["ref_original_sha256"] == spk0[s][0] and m["scores"]["lufs"] == m["ref_lufs_after"], s
        assert got[s]["ref_audio_path"].endswith(f"2026-10-14-nia-loud-1/refs/{s}.flac"), s
    assert {s: v for s, v in {r["speaker_id"]: r["ref_audio_sha256"] for r in rows(db, "SELECT speaker_id, ref_audio_sha256 FROM speakers")}.items()
            if s not in tset} == {s: v[0] for s, v in spk0.items() if s not in tset}
    assert cli(cfg_path, tmp_path, "check", "--refs", str(NEW_REFS)) == 0
    worker = mk_worker(cfg, db, W1)                                         # 교체 전에 만든 작업자 — 옛 참조 프롬프트를 캐시에 들고 있다
    worker.prompts.get(SpeakerRef(busy_t[0], None, "x", None, None, spk0[busy_t[0]][0]), lambda r: "old")
    assert cli(cfg_path, tmp_path, "activate", "--confirm", "--refs", str(NEW_REFS)) == 0
    assert one(db, "SELECT COUNT(*) FROM speakers WHERE active=0") == 0
    rep = pl.Planner(cfg, db, JsonlShardSource()).tick()
    tgt_new = one(db, f"SELECT COUNT(DISTINCT speaker_id) FROM batches WHERE status='pending' AND speaker_id IN ({marks(197)})", tuple(targets))
    assert rep.created > 0 and tgt_new > 0, (rep, tgt_new)
    bid = add(db, cfg, busy_t[0], 3, "after-replace")
    assert worker.process_batch(claim_specific(_Sc(db, cfg), bid, W1)) == sw.COMMITTED
    assert any(k[3] == busy_t[0] and k[4] == gain[busy_t[0]]["out_sha256"] for k in worker.prompts._d)   # 새 sha 키로 프롬프트를 새로 만듦
    assert db.call_with_retry(lambda cur: pt.ledger_mismatches(cur, INFRA)) == []
    print("E2E timing:", json.dumps({k: round(v, 2) for k, v in timing.items()}), "target utts:", n_target_utts, "target files:", n_target_files,
          "contention:", {k: st[k] for k in ("during", "waits")})
