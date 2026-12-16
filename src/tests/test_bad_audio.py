"""Audio rejection rules and worker integration."""


from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pymysql
import pytest

from lib import failures, repo
from lib.config import AudioRejectCfg, parse_config
from lib.errors import ConfigError
from lib.scoring import no_voiced_frame, reject_reason
from lib.tts.base import SynthOutput
from scripts import e2e_smoke, mark_bad_audio, purge_trial, retry_failed
from tests.conftest import PROJECT, config_text
from tests.dbkit import mk_config_dict, reset, write_config
from tests.test_synth_worker import INFRA, make_worker, setup
from tests.test_synth_worker import rows as _rows
from workflows import planner as pl
from workflows import synth_worker as sw

SR = 24000
RJ = AudioRejectCfg()
TABLES = ("batches", "utterances", "utt_failures", "agg_speaker_bin", "agg_worker_hourly", "agg_daily", "speaker_text_used", "planner_stats", "workers")


def rows(db, sql, args=()):
    """조회(list)."""
    return list(_rows(db, sql, args))


def run(db, sql, args=()):
    """쓰기(시나리오 조작)."""
    db.call_with_retry(lambda cur: cur.execute(sql, args or None))


# ---------------------------------------------------------------- 판정 함수 (순수)

NORMAL = {"duration_sec": 3.0, "est_sec": 3.0, "peak_dbfs": -6.0, "lead_sil_ms": 100, "trail_sil_ms": 100, "hit_limit": False}


def judge(**over):
    """NORMAL 을 바꿔 판정한 분류(None = 통과)."""
    v = {**NORMAL, **over}
    err = reject_reason(v["duration_sec"], v["est_sec"], v["peak_dbfs"], v["lead_sil_ms"], v["trail_sil_ms"], v["hit_limit"], RJ)
    return None if err is None else failures.classify_error(err)


@pytest.mark.parametrize("over,kind", [
    ({}, None),
    ({"peak_dbfs": -35.0}, None),                                                  # R1 경계: 「미만」만 무음
    ({"peak_dbfs": -35.01}, "silent_audio"),
    ({"peak_dbfs": -120.0, "lead_sil_ms": 3000, "trail_sil_ms": 3000}, "silent_audio"),   # 유성 없음(measure 의 전부 무음 모양)
    ({"lead_sil_ms": 2999}, "silent_audio"),                                       # 저장값 반올림 1 ms 여유
    ({"lead_sil_ms": 2998}, None),
    ({"duration_sec": 0.5, "est_sec": 0.5, "lead_sil_ms": 10, "trail_sil_ms": 10}, None),   # R2 경계: 길이 0.5 s 는 통과
    ({"duration_sec": 0.4999, "est_sec": 0.4999, "lead_sil_ms": 10, "trail_sil_ms": 10}, "truncated_audio"),
    ({"duration_sec": 1.5, "est_sec": 3.0}, None),                                 # 비율 정확히 0.5 는 통과
    ({"duration_sec": 1.4999, "est_sec": 3.0}, "truncated_audio"),
    ({"est_sec": 0.0}, None),                                                       # 추정 길이가 없으면 비율 판정 안 함
    ({"hit_limit": True, "trail_sil_ms": 1500}, None),                             # R3 경계: 끝 무음 「초과」만
    ({"hit_limit": True, "trail_sil_ms": 1501}, "runaway_tail"),
    ({"hit_limit": False, "trail_sil_ms": 9000}, None),                            # 상한에 안 닿았으면 끝 무음이 길어도 R3 아님
    ({"hit_limit": None, "trail_sil_ms": 9000}, None),
    ({"duration_sec": 0.08, "est_sec": 3.0, "peak_dbfs": -120.0, "lead_sil_ms": 80, "trail_sil_ms": 80}, "silent_audio"),   # 무음+짧음 → R1 우선
    ({"duration_sec": 1.0, "est_sec": 3.0, "hit_limit": True, "trail_sil_ms": 2000}, "truncated_audio"),                  # 잘림+폭주 → R2 우선
])
def test_reject_rules_boundaries(over, kind):
    """R1~R3 경계값(정상 발화는 통과) · 여럿 걸리면 R1 → R2 → R3. 걸린 문자열은 새 error_kind 로 분류된다."""
    assert judge(**over) == kind


def test_reject_reason_missing_values_and_messages():
    """값이 없으면 그 값을 쓰는 판정은 하지 않는다(근거 없음 — 통과). 문자열은 측정값을 담는다(실패 탭에서 이유가 보이게)."""
    assert reject_reason(None, None, None, None, None, None, RJ) is None
    assert reject_reason(None, 3.0, None, None, 2000, True, RJ).startswith("runaway tail: token cap hit, trail silence 2000ms > 1500ms")
    assert reject_reason(2.0, 3.0, -120.0, 2000, 2000, False, RJ) == "silent audio: no voiced frame (duration 2.00s, peak -120.0 dBFS)"
    assert reject_reason(2.0, 3.0, None, 2000, 2000, False, RJ) == "silent audio: no voiced frame (duration 2.00s, peak ? dBFS)"
    assert reject_reason(3.0, 3.0, -40.0, 100, 100, False, RJ) == "silent audio: peak -40.0 dBFS < -35.0"
    assert reject_reason(0.3, 3.0, -6.0, 10, 10, False, RJ) == "truncated audio: duration 0.30s < 0.50s"
    assert reject_reason(1.0, 3.0, -6.0, 10, 10, False, RJ) == "truncated audio: duration 1.00s / est 3.00s = 0.33 < 0.50"
    assert no_voiced_frame(0.08, 80) and not no_voiced_frame(0.08, 70)


def test_thresholds_come_from_config():
    """임계값은 config 값이다 — 바꾸면 판정이 바뀐다(코드 상수가 아니다)."""
    loose = AudioRejectCfg(silent_peak_dbfs=-50.0, min_duration_sec=0.1, min_est_ratio=0.2, runaway_trail_ms=5000)
    assert reject_reason(3.0, 3.0, -40.0, 100, 100, False, loose) is None
    assert reject_reason(0.3, 0.3, -6.0, 10, 10, False, loose) is None
    assert reject_reason(1.0, 3.0, -6.0, 10, 10, False, loose) is None
    assert reject_reason(3.0, 3.0, -6.0, 100, 2000, True, loose) is None


@pytest.mark.parametrize("err,kind", [
    ("silent audio: peak -40.0 dBFS < -35.0", "silent_audio"), ("silent audio: no voiced frame (duration 2.00s, peak ? dBFS)", "silent_audio"),
    ("truncated audio: duration 0.30s < 0.50s", "truncated_audio"), ("Truncated Audio: x", "truncated_audio"),
    ("runaway tail: token cap hit, trail silence 2000ms > 1500ms", "runaway_tail"),
    ("silent audio: http 500 timeout", "silent_audio"),          # 거부 머리가 먼저 — 뒤 문구가 다른 규칙에 걸리지 않는다
    ("empty audio", "empty_audio"), ("fake failure", "other"),   # 기존 분류는 그대로
])
def test_classify_new_kinds(err, kind):
    """새 분류 3종(모니터 필터 값) — 기존 7종의 이름·의미는 바뀌지 않고 뒤에 붙는다."""
    assert failures.classify_error(err) == kind
    assert failures.ERROR_KINDS[:7] == ("empty_audio", "sample_rate", "timeout", "oom", "server_error", "decode", "other")
    assert failures.BAD_AUDIO_KINDS == ("silent_audio", "truncated_audio", "runaway_tail") == failures.ERROR_KINDS[7:]


def _with_reject(**kv):
    def mut(d):
        d["synth_worker"]["audio_reject"].update(kv)
    return mut


@pytest.mark.parametrize("kv", [
    {"silent_peak_dbfs": 0.0}, {"silent_peak_dbfs": 3.0}, {"silent_peak_dbfs": float("nan")}, {"min_duration_sec": -0.1},
    {"min_est_ratio": 1.0}, {"min_est_ratio": -0.01}, {"runaway_trail_ms": -1}, {"runaway_trail_ms": 1500.5}, {"max_repeats": 0},
    {"max_repeats": "3"}, {"no_such_key": 1},
])
def test_audio_reject_config_validated_on_load(kv):
    """로드할 때 검증한다 — 범위 밖·타입 위반·모르는 키는 ConfigError(조용히 무시하지 않는다)."""
    with pytest.raises(ConfigError):
        parse_config(config_text(_with_reject(**kv)))


def test_audio_reject_config_values_and_defaults():
    """저장소 config 의 값 = 지시 임계값. 절이 없으면 같은 기본값. 0 은 허용(그 규칙을 값으로 끈다)."""
    cfg = parse_config(config_text())
    assert cfg.synth_worker.audio_reject == AudioRejectCfg(-35.0, 0.5, 0.5, 1500, 3)
    assert parse_config(config_text(lambda d: d["synth_worker"].pop("audio_reject"))).synth_worker.audio_reject == AudioRejectCfg()
    ok = parse_config(config_text(_with_reject(min_duration_sec=0, min_est_ratio=0.0, runaway_trail_ms=0, max_repeats=1)))
    assert ok.synth_worker.audio_reject.min_est_ratio == 0.0 and ok.synth_worker.audio_reject.max_repeats == 1


def test_bad_audio_streak():
    """반복 실패 수 = utt_id 를 끝으로 거꾸로 연속된 거부 판정 실패 수(다른 분류가 끼면 끊긴다, 뒤 행은 안 본다)."""
    s, t, r = failures.KIND_SILENT, failures.KIND_TRUNCATED, failures.KIND_RUNAWAY
    assert failures.bad_audio_streak([(1, s), (5, t), (9, r)], 9) == (3, r)
    assert failures.bad_audio_streak([(9, r), (1, s), (5, t)], 9) == (3, r)
    assert failures.bad_audio_streak([(1, s), (5, "timeout"), (9, s)], 9) == (1, s)
    assert failures.bad_audio_streak([(1, s), (5, s), (9, "other")], 9) == (0, "other")
    assert failures.bad_audio_streak([(1, s), (5, s), (9, s)], 5) == (2, s)
    assert failures.bad_audio_streak([], 3) == (0, None)


# ---------------------------------------------------------------- 작업자 판정 (통합)


def tone(sec: float, amp: float = 0.1) -> np.ndarray:
    """220 Hz 사인파."""
    t = np.arange(int(round(sec * SR))) / SR
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def zeros(sec: float) -> np.ndarray:
    """무음."""
    return np.zeros(int(round(sec * SR)), np.float32)


SHAPES = {
    "silent": lambda r: SynthOutput(r.utt_id, zeros(2.0), SR, None, None),                          # 유성 없음
    "one_frame": lambda r: SynthOutput(r.utt_id, zeros(0.08), SR, None, None),                      # 1프레임(0.08 s) 무음
    "quiet": lambda r: SynthOutput(r.utt_id, tone(3.0, 0.01), SR, None, None),                      # 피크 −40 dBFS
    "short": lambda r: SynthOutput(r.utt_id, tone(0.3), SR, None, None),                            # 0.3 s
    "trunc": lambda r: SynthOutput(r.utt_id, tone(1.0), SR, None, None),                            # 추정 3.33 s 의 0.3
    "runaway": lambda r: SynthOutput(r.utt_id, np.concatenate([tone(1.5), zeros(2.0)]), SR, r.token_cap, None),   # 상한 도달 + 끝 무음 2 s
    "edge_ratio": lambda r: SynthOutput(r.utt_id, tone(1.5), SR, None, None),                       # 추정 3.0 s 의 정확히 0.5 — 통과
    "edge_quiet": lambda r: SynthOutput(r.utt_id, tone(3.0, 0.02), SR, None, None),                 # 피크 −34 dBFS — 통과
    "edge_trail": lambda r: SynthOutput(r.utt_id, np.concatenate([tone(1.5), zeros(1.5)]), SR, r.token_cap, None),   # 끝 무음 정확히 1500 ms — 통과
}
# 배치 1(utt 1~12, 추정 길이 = (18 + seq%3)/6 → seq%3==0 이면 3.0 s): 나쁜 6 + 경계 통과 3 + 보통 3
BATCH1 = {1: "edge_ratio", 2: "silent", 3: "one_frame", 4: "quiet", 5: "short", 6: "trunc", 7: "runaway", 8: "edge_quiet", 9: "edge_trail"}
BAD1 = {2: "silent_audio", 3: "silent_audio", 4: "silent_audio", 5: "truncated_audio", 6: "truncated_audio", 7: "runaway_tail"}


def shaped_worker(cfg, db, shapes: dict, **fake):
    """shapes {utt_id: 모양} 의 발화만 지정한 소리로 돌려주는 가짜 작업자(나머지는 FakeTTS 그대로)."""
    w = make_worker(cfg, db, **fake)
    real = w.adapter.synthesize

    def synth(prompt, reqs, seed):
        outs = real(prompt, reqs, seed)
        by = {r.utt_id: r for r in reqs}
        return [SHAPES[shapes[o.utt_id]](by[o.utt_id]) if o.utt_id in shapes else o for o in outs]

    w.adapter.synthesize = synth
    return w


def stored_files(root: Path) -> set[str]:
    """저장소의 **합성** 최종 FLAC(상대 경로) — 거부된 소리 보관 폴더(`_failed_audio/`, v6)는 합성 파일 집합이 아니라 뺀다(그쪽은 test_failed_audio_archive 가 본다)."""
    return {p.relative_to(root).as_posix() for p in root.rglob("*.flac") if p.relative_to(root).parts[0] != "_failed_audio"}


def ledger_ok(db) -> list[str]:
    """전 키 원장 대조(purge_trial.ledger_mismatches — 독립 구현). 비면 일치."""
    return db.call_with_retry(lambda cur: purge_trial.ledger_mismatches(cur, INFRA))


def test_worker_rejects_bad_audio_as_failures(tmp_path, mdb):
    """작업자: 무음·1프레임·작은 소리·짧은 소리·잘림·상한 폭주 → 실패(파일 없음, 같은 확정 트랜잭션에서 utt_failures). 경계 통과 3종·보통은 합성.
    배치 합계·집계가 원장과 맞고, 실패 행 불변식(⑪)이 성립한다."""
    _, cfg, root = setup(tmp_path, mdb, n_batches=1, n_utts=12)
    assert shaped_worker(cfg, mdb, BATCH1).run(once=True) == 0
    u = {r["utt_id"]: r for r in rows(mdb, "SELECT utt_id, status, error, filepath, duration_sec, peak_dbfs, hit_token_limit FROM utterances")}
    assert {k for k, v in u.items() if v["status"] == "failed"} == set(BAD1)
    for uid, kind in BAD1.items():
        assert failures.classify_error(u[uid]["error"]) == kind
        assert u[uid]["filepath"] is None and u[uid]["duration_sec"] is None and u[uid]["peak_dbfs"] is None   # 실패 행 모양(측정값은 에러 문자열에)
    assert u[7]["hit_token_limit"] == 1 and u[2]["hit_token_limit"] == 0
    fr = {r["utt_id"]: r for r in rows(mdb, "SELECT * FROM utt_failures")}
    assert {k: r["error_kind"] for k, r in fr.items()} == BAD1 and all(r["retry_state"] == "none" for r in fr.values())
    assert stored_files(root) == {u[k]["filepath"] for k in u if k not in BAD1}
    b = rows(mdb, "SELECT n_ok, n_failed, file_bytes FROM batches")[0]
    assert (b["n_ok"], b["n_failed"]) == (6, 6) and b["file_bytes"] == sum((root / p).stat().st_size for p in stored_files(root))
    assert ledger_ok(mdb) == []
    inv = e2e_smoke.check_failure_invariants(mdb, expect_failed=6, expect_retried=0)
    assert all(v[0] for v in inv.values()), inv


def test_worker_uses_configured_thresholds(tmp_path, mdb):
    """작업자는 config 의 임계값으로 판정한다 — 피크 임계를 −45 dBFS 로 낮추면 −40 dBFS 소리(quiet)는 합성되고, 끝 무음 임계를 2500 ms 로 올리면 상한 폭주(2 s)도 합성된다."""
    over = {"synth_worker__audio_reject": {**vars(RJ), "silent_peak_dbfs": -45.0, "runaway_trail_ms": 2500}}
    _, cfg, _root = setup(tmp_path, mdb, n_batches=1, n_utts=12, **over)
    assert shaped_worker(cfg, mdb, {4: "quiet", 7: "runaway", 2: "silent"}).run(once=True) == 0
    st = {r["utt_id"]: r["status"] for r in rows(mdb, "SELECT utt_id, status FROM utterances WHERE utt_id IN (2, 4, 7)")}
    assert st == {2: "failed", 4: "synthesized", 7: "synthesized"}


def test_worker_rejection_rolls_back_with_commit(tmp_path, mdb, monkeypatch):
    """거부 판정 실패 행도 확정 트랜잭션 안이다 — 확정이 깨지면 실패 행도 남지 않는다(다른 실패와 같은 경로)."""
    _, cfg, _root = setup(tmp_path, mdb, n_batches=1, n_utts=12)
    w = shaped_worker(cfg, mdb, {2: "silent"})

    def boom(cur, *a, **k):
        raise RuntimeError("확정 도중 사고")

    monkeypatch.setattr(failures, "sync_retry_results", boom)
    with pytest.raises(RuntimeError):
        w.run(max_batches=1)
    assert rows(mdb, "SELECT COUNT(*) AS n FROM utt_failures")[0]["n"] == 0
    assert rows(mdb, "SELECT status FROM batches")[0]["status"] == "synth_running"


# ---------------------------------------------------------------- 반복 실패 닫기 (planner)


def request(path, *ids):
    """CLI 재시도 요청(모니터 버튼과 같은 UPDATE)."""
    return retry_failed.main(["--config", str(path), "--env-file", "none", "--utt-id", *[str(i) for i in ids]])


def planner_of(cfg, db):
    """DB 에 쓰는 planner."""
    return pl.Planner(cfg, db, pl.resolve_text_reader("lib.text.JsonlShardSource"))


def retry_once(path, cfg, db, uid: int, bad: dict) -> int:
    """uid 를 요청 → planner tick → (만들어졌으면) 재시도 발화를 bad 모양으로 합성. 새 재시도 utt_id(없으면 0)."""
    assert request(path, uid) == 0
    rep = planner_of(cfg, db).tick()
    new = rows(db, "SELECT retry_utt_id FROM utt_failures WHERE utt_id=%s", (uid,))[0]["retry_utt_id"]
    if rep.retry_batches == 0:
        return 0
    assert shaped_worker(cfg, db, {new: bad[uid]}).run(once=True) == 0
    bad[new] = bad[uid]
    return int(new)


def test_repeated_bad_audio_is_closed_not_retried(tmp_path, mdb):
    """같은 (화자, text_id) 가 무음으로 원래 1 + 재시도 2 = 3번 연속 실패하면 planner 는 배치를 만들지 않고
    「재시도 불가: 반복 실패(silent_audio)」 + failed_again 으로 닫는다. 닫힌 행은 다시 요청되지 않는다(REQUESTABLE_SQL)."""
    path, cfg, _root = setup(tmp_path, mdb, n_batches=1, n_utts=4)
    assert shaped_worker(cfg, mdb, {2: "silent"}).run(once=True) == 0
    bad = {2: "silent"}
    r1 = retry_once(path, cfg, mdb, 2, bad)
    r2 = retry_once(path, cfg, mdb, r1, bad)
    assert r1 and r2 and rows(mdb, "SELECT retry_state FROM utt_failures WHERE utt_id IN (%s, %s)", (2, r1)) == [{"retry_state": "failed_again"}] * 2
    n_batches = rows(mdb, "SELECT COUNT(*) AS n FROM batches")[0]["n"]
    assert request(path, r2) == 0
    rep = planner_of(cfg, mdb).tick()
    assert (rep.retry_requested, rep.retry_batches, rep.retry_refused) == (1, 0, 1)
    f = rows(mdb, "SELECT retry_state, error, error_kind, retry_utt_id FROM utt_failures WHERE utt_id=%s", (r2,))[0]
    assert f["retry_state"] == "failed_again" and f["retry_utt_id"] is None and f["error_kind"] == "silent_audio"
    assert f["error"].startswith(failures.REFUSE_PREFIX + "반복 실패(silent_audio)" + failures.ORIGIN_SEP + "silent audio:")
    assert rows(mdb, "SELECT COUNT(*) AS n FROM batches")[0]["n"] == n_batches
    assert failures.request_retry(mdb, utt_ids=[r2], requested_by="x")["matched"] == 0


def test_repeat_count_needs_consecutive_bad_audio_and_uses_config(tmp_path, mdb):
    """max_repeats=2 로: [기타 실패, 무음] 은 연속 1 이라 재시도한다 · [기타, 무음, 무음] 은 연속 2 라 닫는다(다른 분류가 끼면 끊긴다)."""
    over = {"synth_worker__audio_reject": {**vars(RJ), "max_repeats": 2}}
    path, cfg, _root = setup(tmp_path, mdb, n_batches=1, n_utts=4, **over)
    assert cfg.synth_worker.audio_reject.max_repeats == 2
    assert make_worker(cfg, mdb, fail_utt_ids=[2]).run(once=True) == 0          # 「fake failure」 = other
    bad = {2: "trunc"}
    r1 = retry_once(path, cfg, mdb, 2, bad)
    assert r1 and rows(mdb, "SELECT error_kind FROM utt_failures WHERE utt_id=%s", (r1,))[0]["error_kind"] == "truncated_audio"
    r2 = retry_once(path, cfg, mdb, r1, bad)
    assert r2                                                                     # [other, truncated] → 연속 1 < 2 → 재시도했다
    assert retry_once(path, cfg, mdb, r2, bad) == 0                               # [other, truncated, truncated] → 연속 2 → 닫음
    assert rows(mdb, "SELECT error FROM utt_failures WHERE utt_id=%s", (r2,))[0]["error"].startswith(failures.REFUSE_PREFIX + "반복 실패(truncated_audio)")


# ---------------------------------------------------------------- mark_bad_audio (기존분)

# 배치 1·3 = 화자 s1, 배치 2 = s2 (setup 이 번갈아 배정). utt 1~12 · 13~24 · 25~36.
OLD_SHAPES = {**BATCH1, 14: "trunc", 15: "quiet", 26: "one_frame", 30: "runaway"}
OLD_BAD = {**BAD1, 14: "truncated_audio", 15: "silent_audio", 26: "silent_audio", 30: "runaway_tail"}


def old_scenario(tmp_path, db, monkeypatch, n_batches=3, **over):
    """판정이 없던 옛 작업자가 나쁜 소리까지 synthesized 로 확정한 상태. (cfg_path, cfg, root)."""
    path, cfg, root = setup(tmp_path, db, n_batches=n_batches, n_utts=12, **over)
    with monkeypatch.context() as m:
        m.setattr(sw, "reject_reason", lambda *a, **k: None)
        w = shaped_worker(cfg, db, OLD_SHAPES)
        assert w.run(max_batches=n_batches) == 0
    run(db, "UPDATE workers SET state='stopped'")
    repo.refresh_agg_daily(db, INFRA)
    assert rows(db, "SELECT COUNT(*) AS n FROM utterances WHERE status='synthesized'")[0]["n"] == 12 * n_batches
    return path, cfg, root


def cli(path, *extra):
    """scripts.mark_bad_audio 진입점."""
    return mark_bad_audio.main(["--config", str(path), "--env-file", "none", *extra])


def snapshot(db) -> dict[str, list[str]]:
    """관련 표의 전 행(문자열·정렬) — 「아무것도 안 바뀌었다」 비교용."""
    return {t: sorted(repr(sorted(r.items())) for r in rows(db, f"SELECT * FROM {t}")) for t in TABLES}


def fs(root: Path) -> list[tuple[str, int]]:
    """저장소의 모든 파일·크기."""
    return sorted((p.relative_to(root).as_posix(), p.stat().st_size) for p in root.rglob("*") if p.is_file())


def test_mark_dry_run_changes_nothing_and_reports(tmp_path, mdb, monkeypatch, capsys):
    """dry-run(기본): 읽기 전용 — DB·파일 무변화. 규칙별 건수·화자 상위·지울 파일 수와 용량·집계 변화를 출력한다."""
    path, cfg, root = old_scenario(tmp_path, mdb, monkeypatch)
    db0, fs0 = snapshot(mdb), fs(root)
    assert cli(path) == 0
    out = capsys.readouterr().out
    assert "DRY-RUN" in out and "대상 10건 (배치 3개 · 화자 2명)" in out and "--confirm" in out
    assert "R1 무음(유성 없음) 3 · R1 무음(피크) 2 · R2 잘림(길이) 1 · R2 잘림(비율) 2 · R3 상한 폭주 2" in out
    assert "runaway_tail 2 · silent_audio 5 · truncated_audio 3" in out and "화자 상위: s1 8, s2 2" in out
    assert snapshot(mdb) == db0 and fs(root) == fs0
    assert cli(path, "--json") == 0
    s = json.loads(capsys.readouterr().out)
    sizes = {r["utt_id"]: r["file_bytes"] for r in rows(mdb, "SELECT utt_id, file_bytes FROM utterances")}
    assert s["targets"] == 10 and s["by_kind"] == {"runaway_tail": 2, "silent_audio": 5, "truncated_audio": 3}
    assert s["files"]["delete"] == 10 and s["files"]["bytes"] == sum(sizes[u] for u in OLD_BAD)
    assert s["agg_speaker_bin"]["synth_utts"] == 10 and s["skipped"] == {} and s["unjudged"] == 0 and s["mode"].startswith("DRY")
    assert snapshot(mdb) == db0


def reference_state(db, root: Path) -> dict:
    """비교용 상태: 배치 합계(first_utt_id 기준) · 화자 구간 집계 · 시간 집계 합 · 발화 상태/에러 · 실패 행 분류 · 파일 집합."""
    return {
        "batches": {r["first_utt_id"]: (r["status"], r["n_ok"], r["n_failed"], r["audio_sec"], r["file_bytes"], r["cheap_pass_sec"])
                    for r in rows(db, "SELECT first_utt_id, status, n_ok, n_failed, CAST(audio_sec AS DOUBLE) AS audio_sec, file_bytes,"
                                      " CAST(cheap_pass_sec AS DOUBLE) AS cheap_pass_sec FROM batches")},
        "sb": {(r["speaker_id"], r["bin_id"]): (round(r["synth_sec"], 6), r["synth_utts"], r["synth_syllables"], r["file_bytes"],
                                                 round(r["cheap_pass_unqc_sec"], 6), round(r["planned_sec"], 6))
               for r in rows(db, "SELECT * FROM agg_speaker_bin")},
        "hourly": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in rows(
            db, "SELECT SUM(batches) AS b, SUM(utt_ok) AS ok, SUM(utt_fail) AS fail, SUM(audio_sec) AS sec, SUM(file_bytes) AS fb"
                " FROM agg_worker_hourly")[0].items()},
        "utts": {r["utt_id"]: (r["status"], r["error"]) for r in rows(db, "SELECT utt_id, status, error FROM utterances")},
        "fails": {r["utt_id"]: (r["error_kind"], r["error"]) for r in rows(db, "SELECT utt_id, error_kind, error FROM utt_failures")},
        "files": sorted(int(Path(p).stem) for p in stored_files(root)),   # 경로에는 batch_id 가 들어 있어(두 시나리오가 다르다) 발화 번호로 비교
    }


def test_mark_confirm_equals_worker_rejecting_from_the_start(tmp_path, mdb, monkeypatch):
    """--confirm 결과 = 새 작업자가 처음부터 그 발화를 거부했을 때와 같은 상태(배치 합계·집계·발화·실패 행·파일) — 「정확히 되돌린다」.
    실패 행은 requested(requested_by=mark_bad_audio), 파일은 지워지고, 원장 대조(전 키) 0, agg_daily 는 시간 집계와 같다, speaker_text_used 는 그대로."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    path, cfg, root = old_scenario(tmp_path / "a", mdb, monkeypatch)
    used0 = rows(mdb, "SELECT COUNT(*) AS n FROM speaker_text_used")[0]["n"]
    assert cli(path, "--confirm", "--chunk-speakers", "1") == 0
    got = reference_state(mdb, root)
    fr = rows(mdb, "SELECT f.utt_id, f.retry_state, f.requested_by, f.requested_at, f.node, f.gpu, f.worker_id, f.failed_at, u.synth_at,"
                   " u.filepath, u.file_bytes, u.duration_sec, u.sample_rate, u.peak_dbfs FROM utt_failures f JOIN utterances u ON u.utt_id=f.utt_id"
                   " ORDER BY f.utt_id")
    assert [r["utt_id"] for r in fr] == sorted(OLD_BAD)
    assert all(r["retry_state"] == "requested" and r["requested_by"] == "mark_bad_audio" and r["requested_at"] and r["node"] == "n"
               and r["gpu"] == "0" and r["worker_id"] == f"{INFRA}/n/g0/p1/test" and r["failed_at"] == r["synth_at"] for r in fr)
    assert all(r["filepath"] is None and r["file_bytes"] is None and r["duration_sec"] is None and r["sample_rate"] is None for r in fr)
    assert all(r["peak_dbfs"] is not None for r in fr)                            # 판정 근거 측정값은 남긴다
    assert rows(mdb, "SELECT COUNT(*) AS n FROM speaker_text_used")[0]["n"] == used0
    assert ledger_ok(mdb) == []
    daily = rows(mdb, "SELECT SUM(synth_utts) AS ok, SUM(synth_fail) AS fail FROM agg_daily")[0]
    assert (int(daily["ok"]), int(daily["fail"])) == (got["hourly"]["ok"], got["hourly"]["fail"])
    inv = e2e_smoke.check_failure_invariants(mdb, expect_failed=10)
    assert inv["11_every_failure_recorded"][0], inv
    # 같은 입력을 새 작업자(판정 있음)가 처음부터 합성 — batch_id 도 같게(가짜 TTS 의 seed 가 batch_id 에 달려 있어 파일 크기가 같아야 비교된다)
    first_batch = rows(mdb, "SELECT MIN(batch_id) AS b FROM batches")[0]["b"]
    reset(mdb)
    run(mdb, f"ALTER TABLE batches AUTO_INCREMENT = {int(first_batch)}")
    _p, cfg2, root2 = setup(tmp_path / "b", mdb, n_batches=3, n_utts=12)
    assert shaped_worker(cfg2, mdb, OLD_SHAPES).run(max_batches=3) == 0
    want = reference_state(mdb, root2)
    assert got == want


def test_mark_is_idempotent(tmp_path, mdb, monkeypatch, capsys):
    """두 번째 실행: 대상 0 → 아무것도 바꾸지 않는다(exit 0)."""
    path, cfg, root = old_scenario(tmp_path, mdb, monkeypatch)
    assert cli(path, "--confirm") == 0
    db1, fs1 = snapshot(mdb), fs(root)
    capsys.readouterr()
    assert cli(path, "--confirm") == 0
    assert "대상 0건" in capsys.readouterr().out
    assert snapshot(mdb) == db1 and fs(root) == fs1


def test_mark_db_failure_after_file_delete_then_rerun_finishes(tmp_path, mdb, monkeypatch):
    """chunk 의 파일을 지운 뒤 DB 트랜잭션이 깨지면 그 chunk 는 롤백되고 멈춘다(exit 5 — 다음 chunk 파일은 그대로).
    다시 실행하면 DB 가 여전히 synthesized 라 같은 대상이 잡히고 지운 파일은 「이미 없음」으로 넘어가 끝난다 — 원장 0."""
    path, cfg, root = old_scenario(tmp_path, mdb, monkeypatch)
    db0 = snapshot(mdb)
    s1_files = {rows(mdb, "SELECT filepath FROM utterances WHERE utt_id=%s", (u,))[0]["filepath"] for u in OLD_BAD if u not in (14, 15)}
    s2_files = {rows(mdb, "SELECT filepath FROM utterances WHERE utt_id=%s", (u,))[0]["filepath"] for u in (14, 15)}
    with monkeypatch.context() as m:
        def boom(cur, infra, days=None):
            raise RuntimeError("적용 도중 사고")
        m.setattr(repo, "refresh_agg_daily_cur", boom)
        assert cli(path, "--confirm", "--chunk-speakers", "1") == 5
    assert snapshot(mdb) == db0                                                   # 롤백
    left = stored_files(root)
    assert not (s1_files & left) and s2_files <= left                            # 첫 chunk(s1) 파일만 지워졌다
    plan = mark_bad_audio.run_plan(mdb.creds, INFRA, str(root), RJ, cfg.thresholds.provisional, 10)
    assert len(plan.targets) == 10 and Counter(fe.status for fe in plan.files.values()) == Counter({"missing": 8, "ok": 2})
    code, res = mark_bad_audio.confirm(mdb.creds, plan, 10, chunk_speakers=1)
    assert code == 0 and res["files"]["already_gone"] == 8 and res["files"]["deleted"] == 2 and res["ledger_mismatches"] == []
    assert rows(mdb, "SELECT COUNT(*) AS n FROM utterances WHERE status='failed'")[0]["n"] == 10 and ledger_ok(mdb) == []


def test_mark_leaves_in_progress_batches_alone_and_commutes_with_live_commits(tmp_path, mdb, monkeypatch):
    """생산 중: 계획 뒤에 같은 화자의 다른 배치가 확정돼도(집계 행이 바뀌어도) 차감은 그 위에 정확히 얹힌다.
    synth_running·pending 배치와 그 발화는 건드리지 않고, 그 배치는 나중에 정상 확정된다 — 끝에 원장 0."""
    path, cfg, root = old_scenario(tmp_path, mdb, monkeypatch)
    for k in range(2):
        items = tuple(repo.PlannedUtt(f"x{k}_{j}", "가나다라마바사아자차카타파하가나다라.", None, 18, 3.0) for j in range(4))
        repo.insert_planned_batch(mdb, repo.BatchPlan(INFRA, "s1", 1, items), cfg.config_version)
    w = make_worker(cfg, mdb)
    running = repo.claim_batch(mdb, INFRA, "pending", "synth_running", w.info)   # 점유한 작업자가 나중에 확정한다(생산과 같다)
    keep = rows(mdb, "SELECT * FROM batches WHERE batch_id=%s", (running.batch_id,))
    keep_u = rows(mdb, "SELECT * FROM utterances WHERE batch_id=%s ORDER BY utt_id", (running.batch_id,))
    plan = mark_bad_audio.run_plan(mdb.creds, INFRA, str(root), RJ, cfg.thresholds.provisional, 10)
    assert len(plan.targets) == 10 and running.batch_id not in plan.fixes
    assert make_worker(cfg, mdb).run(max_batches=1) == 0                          # 계획 뒤 같은 화자(s1) 배치 확정 — 집계 행이 움직인다
    code, res = mark_bad_audio.confirm(mdb.creds, plan, 10, chunk_speakers=10)
    assert code == 0 and res["ledger_mismatches"] == []
    assert rows(mdb, "SELECT * FROM batches WHERE batch_id=%s", (running.batch_id,)) == keep
    assert rows(mdb, "SELECT * FROM utterances WHERE batch_id=%s ORDER BY utt_id", (running.batch_id,)) == keep_u
    assert w.process_batch(running) == sw.COMMITTED                               # 진행 중이던 배치는 그대로 확정된다
    assert ledger_ok(mdb) == []


def test_mark_closes_retry_link_when_the_target_was_a_retry_result(tmp_path, mdb, monkeypatch):
    """대상이 다른 실패의 재시도 결과(원래 행 done)였으면 원래 행 → failed_again, 새 행 requested. planner 는 새 행으로 재시도 배치를 만든다."""
    path, cfg, root = setup(tmp_path, mdb, n_batches=1, n_utts=4)
    assert make_worker(cfg, mdb, fail_utt_ids=[2]).run(once=True) == 0
    assert request(path, 2) == 0 and planner_of(cfg, mdb).tick().retry_batches == 1
    new = rows(mdb, "SELECT retry_utt_id FROM utt_failures WHERE utt_id=2")[0]["retry_utt_id"]
    with monkeypatch.context() as m:
        m.setattr(sw, "reject_reason", lambda *a, **k: None)
        assert shaped_worker(cfg, mdb, {new: "silent"}).run(once=True) == 0
    assert rows(mdb, "SELECT retry_state FROM utt_failures WHERE utt_id=2")[0]["retry_state"] == "done"
    run(mdb, "UPDATE workers SET state='stopped'")
    assert cli(path, "--confirm") == 0
    fr = {r["utt_id"]: r for r in rows(mdb, "SELECT * FROM utt_failures")}
    assert (fr[2]["retry_state"], fr[2]["retry_utt_id"]) == ("failed_again", new)
    assert (fr[new]["retry_state"], fr[new]["error_kind"]) == ("requested", "silent_audio")
    rep = planner_of(cfg, mdb).tick()
    assert (rep.retry_requested, rep.retry_batches, rep.retry_refused) == (1, 1, 0)
    assert make_worker(cfg, mdb).run(once=True) == 0
    assert rows(mdb, "SELECT retry_state FROM utt_failures WHERE utt_id=%s", (new,))[0]["retry_state"] == "done"
    inv = e2e_smoke.check_failure_invariants(mdb)
    assert all(v[0] for v in inv.values()), inv
    assert ledger_ok(mdb) == []


def test_mark_skips_with_reasons_and_counts_unjudged(tmp_path, mdb, monkeypatch, capsys):
    """건너뜀은 사유별로 센다(조용히 빼지 않는다): 이미 실패 행 · 배치 합계 불일치 · 사전 원장 대조 불일치. 측정값이 빈 발화는 판정 불가로 센다.
    건너뛴 발화의 파일은 지우지 않는다."""
    path, cfg, root = old_scenario(tmp_path, mdb, monkeypatch)
    run(mdb, "INSERT INTO utt_failures (utt_id, infra_id, batch_id, speaker_id, text_id, error, error_kind, est_sec, n_syllables, failed_at)"
             " SELECT utt_id, infra_id, batch_id, speaker_id, text_id, 'x', 'other', est_sec, n_syllables, NOW() FROM utterances WHERE utt_id=30")
    run(mdb, "UPDATE batches SET cheap_pass_sec=cheap_pass_sec+1 WHERE first_utt_id=13")       # s2 배치 합계를 어긋나게
    run(mdb, "UPDATE agg_speaker_bin SET synth_utts=synth_utts+1 WHERE speaker_id='s1' AND bin_id=1")   # s1 집계를 원장과 어긋나게
    run(mdb, "UPDATE utterances SET peak_dbfs=NULL WHERE utt_id=11")
    fs0 = fs(root)
    assert cli(path, "--json") == 0
    s = json.loads(capsys.readouterr().out)
    assert s["targets"] == 0 and s["unjudged"] == 1
    assert s["skipped"] == {"이미 실패 행(utt_failures)이 있음": 1, "배치 cheap_pass_sec ≠ 저장 측정값으로 다시 낸 싼 점수 합": 2,
                            "사전 원장 대조: 건드릴 집계 키가 이미 원장과 어긋남": 7}
    assert s["skip_examples"]["이미 실패 행(utt_failures)이 있음"] == [30]
    assert cli(path, "--confirm") == 0 and fs(root) == fs0
    assert rows(mdb, "SELECT COUNT(*) AS n FROM utterances WHERE status='failed'")[0]["n"] == 0


@pytest.mark.parametrize("tamper,reason", [
    ("UPDATE batches SET n_ok=n_ok-1 WHERE first_utt_id=13", "배치 발화 수가 n_ok·n_failed 와 안 맞음"),
    ("UPDATE batches SET audio_sec=audio_sec+1 WHERE first_utt_id=13", "배치 audio_sec ≠ 성공 발화 길이 합"),
    ("UPDATE batches SET file_bytes=file_bytes+1 WHERE first_utt_id=13", "배치 file_bytes ≠ 성공 발화 파일 크기 합"),
    ("UPDATE batches SET threshold_version=9 WHERE first_utt_id=13", "싼 점수 판정 판(threshold_version 9 ≠ config 1)"),
    ("UPDATE utterances SET clip_ratio=NULL WHERE utt_id=13", "성공 발화의 측정값이 비어 싼 점수를 다시 낼 수 없음"),
    ("UPDATE batches SET status='qc_done' WHERE first_utt_id=13", "배치 상태 qc_done"),
    ("UPDATE batches SET synth_done_at=NULL WHERE first_utt_id=13", "배치 확정 시각·작업자 없음(시간 집계 키를 알 수 없다)"),
    ("UPDATE agg_worker_hourly SET utt_fail=utt_fail+1", "사전 원장 대조: 건드릴 집계 키가 이미 원장과 어긋남"),
])
def test_mark_batch_consistency_guards(tmp_path, mdb, monkeypatch, tamper, reason):
    """역연산을 정확히 할 수 없는 배치(합계 ≠ 발화 합 · 싼 점수 판 불일치 · 상태 · 확정 기록 없음 · 시간 집계 어긋남)는 건너뛴다."""
    path, cfg, root = old_scenario(tmp_path, mdb, monkeypatch, n_batches=2)
    run(mdb, tamper)
    plan = mark_bad_audio.run_plan(mdb.creds, INFRA, str(root), RJ, cfg.thresholds.provisional, 10)
    assert plan.skipped[reason] >= 2 and not plan.blockers


def test_mark_refuses_dangerous_paths_and_concurrent_run(tmp_path, mdb, monkeypatch, capsys):
    """위험 경로(심볼릭 링크)가 하나라도 있으면 아무것도 하지 않는다(exit 4). 다른 실행이 잠금을 잡고 있으면 거부(exit 4)."""
    path, cfg, root = old_scenario(tmp_path, mdb, monkeypatch, n_batches=1)
    rel = rows(mdb, "SELECT filepath FROM utterances WHERE utt_id=2")[0]["filepath"]
    outside = tmp_path / "outside.flac"
    outside.write_bytes(b"KEEP")
    (root / rel).unlink()
    (root / rel).symlink_to(outside)
    db0, fs0 = snapshot(mdb), fs(root)
    assert cli(path, "--confirm") == 4
    assert "위험 경로 거부" in capsys.readouterr().out and snapshot(mdb) == db0 and fs(root) == fs0 and outside.read_bytes() == b"KEEP"
    (root / rel).unlink()
    plan = mark_bad_audio.run_plan(mdb.creds, INFRA, str(root), RJ, cfg.thresholds.provisional, 10)
    con = pymysql.connect(host=mdb.creds.host, port=mdb.creds.port, user=mdb.creds.user, password=mdb.creds.password, database=mdb.creds.database)
    try:
        con.cursor().execute("SELECT GET_LOCK(%s, 0)", (f"mark_bad_audio:{INFRA}",))
        code, _ = mark_bad_audio.confirm(mdb.creds, plan, 10)
        assert code == 4 and "다른 mark_bad_audio 가 실행 중" in plan.blockers[-1]
    finally:
        con.close()
    assert snapshot(mdb) == db0


def test_mark_rechecks_between_plan_and_apply(tmp_path, mdb, monkeypatch):
    """계획 뒤에 바뀐 것은 적용 직전에 다시 본다: 경로가 링크로 바뀌면 지우지 않고 멈춘다(exit 5, 바깥 파일 무사) ·
    대상 배치 합계가 바뀌면 그 chunk 를 롤백한다(exit 5) · 사후 원장 대조가 어긋나면 exit 5."""
    path, cfg, root = old_scenario(tmp_path, mdb, monkeypatch, n_batches=1)
    th = cfg.thresholds.provisional
    plan = mark_bad_audio.run_plan(mdb.creds, INFRA, str(root), RJ, th, 10)
    rel = rows(mdb, "SELECT filepath FROM utterances WHERE utt_id=3")[0]["filepath"]
    outside = tmp_path / "outside.flac"
    outside.write_bytes(b"KEEP")
    (root / rel).unlink()
    (root / rel).symlink_to(outside)
    db0 = snapshot(mdb)
    code, res = mark_bad_audio.confirm(mdb.creds, plan, 10)
    assert code == 5 and res["files"]["errors"] == 1 and outside.read_bytes() == b"KEEP" and snapshot(mdb) == db0
    (root / rel).unlink()
    plan = mark_bad_audio.run_plan(mdb.creds, INFRA, str(root), RJ, th, 10)
    run(mdb, "UPDATE batches SET n_failed=n_failed+0, audio_sec=audio_sec+0.5")
    db1 = snapshot(mdb)
    code, res = mark_bad_audio.confirm(mdb.creds, plan, 10)
    assert code == 5 and "계획 이후 배치가 바뀜" in res["aborted"] and snapshot(mdb) == db1
    run(mdb, "UPDATE batches SET audio_sec=audio_sec-0.5")
    plan = mark_bad_audio.run_plan(mdb.creds, INFRA, str(root), RJ, th, 10)
    run(mdb, "UPDATE utterances SET status='failed' WHERE utt_id=5")                          # 계획 뒤 대상 발화 상태가 바뀜
    db2 = snapshot(mdb)
    code, res = mark_bad_audio.confirm(mdb.creds, plan, 10)
    assert code == 5 and "계획 이후 발화 상태가 바뀜" in res["aborted"] and snapshot(mdb) == db2
    run(mdb, "UPDATE utterances SET status='synthesized' WHERE utt_id=5")
    run(mdb, "UPDATE agg_speaker_bin SET synth_utts=2 WHERE speaker_id='s1' AND bin_id=1")      # 계획 뒤 집계가 대상 수보다 작아짐 → 차감하면 음수
    db3 = snapshot(mdb)
    code, res = mark_bad_audio.confirm(mdb.creds, plan, 10)
    assert code == 5 and "음수" in res["aborted"] and snapshot(mdb) == db3
    run(mdb, "UPDATE agg_speaker_bin SET synth_utts=12 WHERE speaker_id='s1' AND bin_id=1")
    run(mdb, "UPDATE agg_worker_hourly SET utt_ok=1")                                          # 시간 집계도 같다
    db4 = snapshot(mdb)
    code, res = mark_bad_audio.confirm(mdb.creds, plan, 10)
    assert code == 5 and "agg_worker_hourly" in res["aborted"] and "음수" in res["aborted"] and snapshot(mdb) == db4
    run(mdb, "UPDATE agg_worker_hourly SET utt_ok=12")
    plan = mark_bad_audio.run_plan(mdb.creds, INFRA, str(root), RJ, th, 10)
    monkeypatch.setattr(mark_bad_audio, "ledger_mismatches", lambda *a, **k: ["가짜 불일치"])
    code, res = mark_bad_audio.confirm(mdb.creds, plan, 10)
    assert code == 5 and res["ledger_mismatches"] == ["가짜 불일치"]


def test_mark_closes_stale_queued_link(tmp_path, mdb, monkeypatch):
    """대상을 재시도 발화로 가리키는 원래 행이 (확정 동기화를 놓쳐) queued 로 남아 있어도 failed_again 으로 닫는다."""
    path, cfg, root = old_scenario(tmp_path, mdb, monkeypatch, n_batches=1)
    run(mdb, "INSERT INTO utt_failures (utt_id, infra_id, batch_id, speaker_id, text_id, error, error_kind, est_sec, n_syllables, failed_at,"
             " retry_state, retry_utt_id) VALUES (900, %s, 1, 's1', 'tx', 'old', 'other', 1, 1, NOW(), 'queued', 2)", (INFRA,))
    plan = mark_bad_audio.run_plan(mdb.creds, INFRA, str(root), RJ, cfg.thresholds.provisional, 10)
    assert plan.retry_links == {2: [900]}
    assert mark_bad_audio.confirm(mdb.creds, plan, 10)[0] == 0
    assert rows(mdb, "SELECT retry_state, retry_utt_id FROM utt_failures WHERE utt_id=900") == [{"retry_state": "failed_again", "retry_utt_id": 2}]


def test_mark_file_delete_error_stops_before_db(tmp_path, mdb, monkeypatch):
    """파일 삭제가 실패하면 그 chunk 의 DB 는 바꾸지 않고 멈춘다(exit 5)."""
    path, cfg, root = old_scenario(tmp_path, mdb, monkeypatch, n_batches=1)
    db0 = snapshot(mdb)
    real = os.unlink

    def deny(p, *a, **k):
        if str(p).endswith("/2.flac"):
            raise PermissionError("권한 없음")
        return real(p, *a, **k)

    monkeypatch.setattr(mark_bad_audio.os, "unlink", deny)
    assert cli(path, "--confirm") == 5
    assert snapshot(mdb) == db0


def test_mark_limit_cuts_at_batch_boundary(tmp_path, mdb, monkeypatch, capsys):
    """--limit N: 배치 단위로 잘라 대상 N건 안팎만(배치의 새 합계는 그 배치 대상 전부를 전제로 한다). 나머지는 다음 실행."""
    path, cfg, root = old_scenario(tmp_path, mdb, monkeypatch)
    assert cli(path, "--confirm", "--limit", "1") == 0
    assert "--limit 로 이번에 미룬 대상 4건" in capsys.readouterr().out
    assert rows(mdb, "SELECT COUNT(*) AS n FROM utterances WHERE status='failed'")[0]["n"] == 6        # 배치 1 의 6건 전부
    assert ledger_ok(mdb) == [] and cli(path, "--confirm") == 0
    assert rows(mdb, "SELECT COUNT(*) AS n FROM utterances WHERE status='failed'")[0]["n"] == 10 and ledger_ok(mdb) == []


def test_mark_cli_errors(tmp_path, mdb):
    """설정 오류(exit 2): config 없음 · 잘못된 --chunk-speakers."""
    assert cli(tmp_path / "none.yaml") == 2
    root = tmp_path / "store"
    root.mkdir()
    path, _cfg = write_config(tmp_path / "c.yaml", mk_config_dict(root, INFRA))
    assert cli(path, "--chunk-speakers", "0") == 2 and cli(path, "--limit", "0") == 2


def test_mark_entrypoint_subprocess_dry_run(tmp_path, mdb, monkeypatch):
    """실제 진입점(`python -m scripts.mark_bad_audio`)을 서브프로세스로 — dry-run JSON, DB 무변화."""
    path, cfg, root = old_scenario(tmp_path, mdb, monkeypatch, n_batches=1)
    db0 = snapshot(mdb)
    out = subprocess.run([sys.executable, "-m", "scripts.mark_bad_audio", "--config", str(path), "--env-file", "none", "--json"],
                         cwd=PROJECT / "src", capture_output=True, text=True, timeout=120, env={**os.environ, "PYTHONPATH": str(PROJECT / "src")})
    assert out.returncode == 0, out.stderr
    s = json.loads(out.stdout)
    assert s["targets"] == 6 and s["by_kind"] == {"runaway_tail": 1, "silent_audio": 3, "truncated_audio": 2}
    assert snapshot(mdb) == db0


def test_retry_peers_carry_error_kind(tmp_path, mdb):
    """repo.retry_peers 는 (utt_id, retry_state, error_kind) — 반복 실패 판정 입력."""
    _, cfg, _root = setup(tmp_path, mdb, n_batches=1, n_utts=4)
    assert shaped_worker(cfg, mdb, {2: "short"}).run(once=True) == 0
    key = rows(mdb, "SELECT speaker_id, text_id FROM utterances WHERE utt_id=2")[0]
    assert repo.retry_peers(mdb, [(key["speaker_id"], key["text_id"])]) == {(key["speaker_id"], key["text_id"]): [(2, "none", "truncated_audio")]}
    assert repo.retry_peers(mdb, []) == {}


def test_config_version_bumped():
    """config 내용을 바꿨으니 config_version 을 올렸다(발화마다 기록 — R10)."""
    cfg = parse_config(config_text())
    assert cfg.config_version == "2026-11-03.1"
