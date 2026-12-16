'실패한 소리 채택 (`scripts.accept_failed_audio`)'

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pytest
import soundfile as sf

from lib import failures, repo, storage
from lib import monitor_failures as mf
from lib import monitor_queries as mq
from lib.audio import write_flac
from lib.db import Db
from scripts import accept_failed_audio as acc
from scripts import e2e_smoke, mark_bad_audio
from tests.conftest import PROJECT, make_text
from tests.dbkit import reset
from tests.test_bad_audio import (
    fs,
    ledger_ok,
    planner_of,
    reference_state,
    request,
    shaped_worker,
    snapshot,
    stored_files,
    tone,
)
from tests.test_synth_worker import INFRA, make_worker, setup
from tests.test_synth_worker import rows as _rows
from workflows import synth_worker as sw

# 배치 1(s1, utt 1~12) · 배치 2(s2, utt 13~24). 배치 적립 구간 1, 발화 구간은 1·2 번갈아(짝수 seq → 1, 홀수 → 2) — 구간이 섞인 배치.
# 거부: 2 무음(유성 없음) · 4 작은 소리(피크 −40 dBFS — 다시 재면 싼 점수 합격) · 6 잘림 · 7 끝 폭주(상한 도달) · 14 잘림 / 10 = 가짜 실패(other — 소리 없음)
SHAPES = {2: "silent", 4: "quiet", 6: "trunc", 7: "runaway", 14: "trunc"}
KINDS = {2: "silent_audio", 4: "silent_audio", 6: "truncated_audio", 7: "runaway_tail", 14: "truncated_audio", 10: "other"}
BAD = sorted(SHAPES)
REASON = "들어 보니 문장 끝까지 정상 — 짧게 읽은 것"


def rows(db, sql, args=()):
    """조회(list)."""
    return list(_rows(db, sql, args))


def run(db, sql, args=()):
    """쓰기(시나리오 조작)."""
    db.call_with_retry(lambda cur: cur.execute(sql, args or None))


@pytest.fixture(autouse=True)
def log_path(tmp_path, monkeypatch):
    """판단 기록은 시험 폴더에(저장소 output/ 를 건드리지 않는다)."""
    p = tmp_path / "out" / "accept_failed_audio.log"
    monkeypatch.setattr(acc, "LOG_PATH", p)
    return p


def scenario(tmp_path, db, monkeypatch=None, reject=True, n_batches=2, **over):
    """거부 판정이 있는(reject=False 면 끈) 작업자가 SHAPES 소리를 확정한 상태. (cfg_path, cfg, storage_root).
    planner 자동 재시도는 끈다(시험이 요청 시점을 정한다 — 켜 두면 tick 마다 뒤 잘림 행이 requested 가 된다)."""
    path, cfg, root = setup(tmp_path, db, n_batches=0, planner__auto_retry={"kinds": []}, **over)
    k = 0
    for i in range(n_batches):
        items = tuple(repo.PlannedUtt(f"t{k + j}", make_text(18 + j % 3), None, 18 + j % 3, (18 + j % 3) / 6, bin_id=1 + j % 2) for j in range(12))
        k += 12
        repo.insert_planned_batch(db, repo.BatchPlan(INFRA, ("s1", "s2")[i % 2], 1, items), cfg.config_version)
    if reject:
        assert shaped_worker(cfg, db, SHAPES, fail_utt_ids=[10]).run(max_batches=n_batches) == 0
    else:
        with monkeypatch.context() as m:
            m.setattr(sw, "reject_reason", lambda *a, **kw: None)
            assert shaped_worker(cfg, db, SHAPES, fail_utt_ids=[10]).run(max_batches=n_batches) == 0
    run(db, "UPDATE workers SET state='stopped'")
    repo.refresh_agg_daily(db, INFRA)
    return path, cfg, root


def cli(path, *ids, extra=(), reason=REASON, confirm=True, who="tester"):
    """scripts.accept_failed_audio 진입점."""
    args = ["--config", str(path), "--env-file", "none", "--utt-id", *[str(i) for i in ids], "--requested-by", who, *extra]
    if confirm:
        args.append("--confirm")
    if reason is not None:
        args += ["--reason", reason]
    return acc.main(args)


def archive(root: Path, db, uid: int) -> Path:
    """그 발화의 보관 소리 경로(절대)."""
    u = rows(db, "SELECT speaker_id, batch_id FROM utterances WHERE utt_id=%s", (uid,))[0]
    return root / storage.failed_relpath(u["speaker_id"], u["batch_id"], uid)


def final(root: Path, cfg, db, uid: int) -> Path:
    """그 발화의 정식 위치(절대)."""
    u = rows(db, "SELECT speaker_id, batch_id FROM utterances WHERE utt_id=%s", (uid,))[0]
    return root / storage.utt_relpath(u["speaker_id"], u["batch_id"], uid, cfg.infra.audio_subdir)


def sha(p: Path) -> str:
    """파일 내용 sha256."""
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dupes(db) -> list:
    """성공 발화의 (화자, text_id) 중복(R17) — 비어야 한다."""
    return rows(db, "SELECT speaker_id, text_id, COUNT(*) AS n FROM utterances WHERE status='synthesized' GROUP BY speaker_id, text_id HAVING COUNT(*) > 1")


def plan_of(db, cfg, ids):
    """읽기 전용 계획."""
    return acc.run_plan(db.creds, cfg, ids)


# ---------------------------------------------------------------- 채택 성공


@pytest.mark.parametrize("sub", ["", "audio"], ids=["no_subdir", "audio_subdir"])
def test_accept_moves_file_fills_success_columns_and_aggregates(tmp_path, mdb, log_path, sub):
    """--confirm: 보관 소리 → 정식 위치(같은 내용) · 발화 열 = 다시 잰 값(성공 행 모양) · 실패 행 = 채택 표시 · 배치·집계 = 성공으로 올림 · 원장 대조 0 · 판단 기록 한 줄씩."""
    path, cfg, root = scenario(tmp_path, mdb, **({"infra__audio_subdir": sub} if sub else {}))
    assert cfg.infra.audio_subdir == sub
    fr0 = {r["utt_id"]: r for r in rows(mdb, "SELECT * FROM utt_failures")}
    assert {u: r["error_kind"] for u, r in fr0.items()} == KINDS and all(r["retry_state"] == "none" for r in fr0.values())
    before = {u: sha(archive(root, mdb, u)) for u in (6, 7)}
    used0 = rows(mdb, "SELECT COUNT(*) AS n FROM speaker_text_used")[0]["n"]
    b0 = rows(mdb, "SELECT n_ok, n_failed, file_bytes FROM batches ORDER BY batch_id")[0]
    assert cli(path, 6, 7) == 0
    for u in (6, 7):
        assert not archive(root, mdb, u).exists() and sha(final(root, cfg, mdb, u)) == before[u]
    got = {r["utt_id"]: r for r in rows(mdb, "SELECT *, CAST(duration_sec AS DOUBLE) AS dur FROM utterances WHERE utt_id IN (6, 7)")}
    for u, frames in ((6, 24000), (7, 24000 * 3 + 12000)):
        r = got[u]
        assert r["status"] == "synthesized" and r["error"] is None and r["sample_rate"] == 24000
        assert r["filepath"] == storage.utt_relpath(r["speaker_id"], r["batch_id"], u, cfg.infra.audio_subdir)
        assert r["file_bytes"] == final(root, cfg, mdb, u).stat().st_size and abs(r["dur"] - frames / 24000) < 1e-6
        assert all(r[c] is not None for c in ("syl_per_sec", "lead_sil_ms", "trail_sil_ms", "mid_sil_ratio", "max_mid_sil_ms", "peak_dbfs", "clip_ratio",
                                              "hit_token_limit", "seed", "token_cap", "gen_config_id", "tts_model", "config_version", "synth_at"))
    assert got[7]["hit_token_limit"] == 1 and got[6]["hit_token_limit"] == 0 and abs(got[7]["trail_sil_ms"] - 2000) <= 10
    fr = {r["utt_id"]: r for r in rows(mdb, "SELECT * FROM utt_failures WHERE utt_id IN (6, 7)")}
    for u in (6, 7):
        assert (fr[u]["retry_state"], fr[u]["retry_utt_id"], fr[u]["audio_path"], fr[u]["requested_by"]) == ("done", u, None, "tester")
        assert fr[u]["error"] == failures.ACCEPT_PREFIX + REASON + failures.ORIGIN_SEP + fr0[u]["error"] and fr[u]["error_kind"] == KINDS[u]
        assert fr[u]["requested_at"] is not None and failures.is_accepted(fr[u]["error"], fr[u]["retry_state"])
    b = rows(mdb, "SELECT n_ok, n_failed, file_bytes FROM batches ORDER BY batch_id")[0]
    assert (b["n_ok"], b["n_failed"]) == (b0["n_ok"] + 2, b0["n_failed"] - 2)
    assert b["file_bytes"] == b0["file_bytes"] + sum(final(root, cfg, mdb, u).stat().st_size for u in (6, 7))
    assert ledger_ok(mdb) == [] and dupes(mdb) == []
    hourly = rows(mdb, "SELECT SUM(utt_ok) AS ok, SUM(utt_fail) AS fail, SUM(audio_sec) AS sec FROM agg_worker_hourly")[0]
    daily = rows(mdb, "SELECT SUM(synth_utts) AS ok, SUM(synth_fail) AS fail, SUM(synth_sec) AS sec FROM agg_daily")[0]
    assert (int(daily["ok"]), int(daily["fail"])) == (int(hourly["ok"]), int(hourly["fail"])) and abs(daily["sec"] - hourly["sec"]) < 1e-6
    assert rows(mdb, "SELECT COUNT(*) AS n FROM speaker_text_used")[0]["n"] == used0
    assert stored_files(root) == {r["filepath"] for r in rows(mdb, "SELECT filepath FROM utterances WHERE status='synthesized'")}
    inv = e2e_smoke.check_failure_invariants(mdb, expect_failed=4, expect_retried=0)
    assert all(v[0] for v in inv.values()) and inv["11_every_failure_recorded"][1]["accepted"] == 2, inv
    lines = [json.loads(x) for x in log_path.read_text(encoding="utf-8").splitlines()]
    assert [x["utt_id"] for x in lines] == [6, 7]
    for x in lines:
        assert x["reason"] == REASON and x["requested_by"] == "tester" and x["error"] == fr0[x["utt_id"]]["error"] and x["error_kind"] == KINDS[x["utt_id"]]
        assert {"duration_sec", "est_sec", "ratio", "trail_sil_ms", "hit_token_limit", "peak_dbfs"} <= set(x["judged"]) and x["recovered"] is False
        assert x["at"].endswith("+09:00") and x["retry_state_before"] == "none"
    assert lines[0]["judged"]["ratio"] == pytest.approx(1.0 / (20 / 6), abs=1e-3) and lines[0]["rule_now"].startswith("truncated audio")
    assert lines[1]["judged"]["hit_token_limit"] is True and lines[1]["rule_now"].startswith("runaway tail")


def test_accept_equals_worker_accepting_from_the_start(tmp_path, mdb, monkeypatch):
    """채택 결과 = 거부 판정이 없던 작업자가 처음부터 그 소리를 성공으로 확정했을 때와 같은 상태(배치 합계·화자 구간 집계·시간 집계·발화 상태·파일 집합·발화 열).
    구간이 섞인 배치(발화 구간 ≠ 배치 적립 구간)와 싼 점수 합격 소리(4)를 포함한다 — 「정확히 되돌려 올린다」."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    path, cfg, root = scenario(tmp_path / "a", mdb)
    first_batch = rows(mdb, "SELECT MIN(batch_id) AS b FROM batches")[0]["b"]
    assert cli(path, *BAD) == 0
    assert ledger_ok(mdb) == []
    got = reference_state(mdb, root)
    cols = ("filepath", "file_bytes", "sample_rate", "hit_token_limit", "lead_sil_ms", "trail_sil_ms", "max_mid_sil_ms", "status", "error")
    sel = ("SELECT utt_id, filepath, file_bytes, sample_rate, hit_token_limit, lead_sil_ms, trail_sil_ms, max_mid_sil_ms, status, error,"
           " CAST(duration_sec AS DOUBLE) AS dur, CAST(syl_per_sec AS DOUBLE) AS sps, CAST(mid_sil_ratio AS DOUBLE) AS mid, CAST(clip_ratio AS DOUBLE) AS clip,"
           " CAST(peak_dbfs AS DOUBLE) AS peak, CAST(lufs AS DOUBLE) AS lufs FROM utterances WHERE utt_id IN (2, 4, 6, 7, 14) ORDER BY utt_id")
    ua = rows(mdb, sel)
    files_a = {u: sha(final(root, cfg, mdb, u)) for u in BAD}
    reset(mdb)
    run(mdb, f"ALTER TABLE batches AUTO_INCREMENT = {int(first_batch)}")
    _p, cfg2, root2 = scenario(tmp_path / "b", mdb, monkeypatch, reject=False)
    want = reference_state(mdb, root2)
    del got["fails"], want["fails"]                         # 실패 행은 다르다(채택 표시가 남는 것이 설계)
    assert got == want
    ub = rows(mdb, sel)
    for a, b in zip(ua, ub, strict=True):
        assert {c: a[c] for c in cols} == {c: b[c] for c in cols}
        for c in ("dur", "sps", "mid", "clip"):
            assert a[c] == pytest.approx(b[c], abs=1e-6)
        assert a["peak"] == pytest.approx(b["peak"], abs=0.05) and (a["lufs"] is None) == (b["lufs"] is None)   # 16비트 양자화 차이만
    assert {u: sha(final(root2, cfg2, mdb, u)) for u in BAD} == files_a


# ---------------------------------------------------------------- dry-run · 멱등


def test_dry_run_changes_nothing_and_shows_details(tmp_path, mdb, capsys, log_path):
    """dry-run(기본): 읽기 전용 — DB·파일·판단 기록 무변화. 대상마다 원래 에러·다시 잰 값·옮길 위치, 건너뜀 사유, 집계 변화를 보인다."""
    path, cfg, root = scenario(tmp_path, mdb)
    db0, fs0 = snapshot(mdb), fs(root)
    assert cli(path, 6, 7, 1, confirm=False, reason=None) == 0
    out = capsys.readouterr().out
    assert "DRY-RUN" in out and "대상 2건: runaway_tail 1 · truncated_audio 1" in out and "--confirm --reason" in out
    assert "utt 6 · 화자 s1" in out and "원래: truncated audio: duration 1.00s / est 3.33s" in out and "다시 잰 값: 길이 1.0 s" in out
    assert "건너뜀 1건" in out and "발화 상태 synthesized(실패가 아님): 1건 (예: utt [1])" in out
    assert "agg_worker_hourly 1행(utt_ok +k · utt_fail −k)" in out and "합성 발화 +2" in out
    assert cli(path, 6, 7, extra=("--json",), confirm=False, reason=None) == 0
    s = json.loads(capsys.readouterr().out)
    assert s["targets"] == 2 and s["mode"].startswith("DRY") and s["by_kind"] == {"runaway_tail": 1, "truncated_audio": 1}
    assert [(i["utt_id"], i["file_at"]) for i in s["items"]] == [(6, "archive"), (7, "archive")]
    sizes = sum(archive(root, mdb, u).stat().st_size for u in (6, 7))
    assert s["agg_speaker_bin"]["synth_utts"] == 2 and s["agg_speaker_bin"]["file_bytes"] == sizes and s["agg_speaker_bin"]["keys"] == 2
    assert s["agg_speaker_bin"]["synth_sec"] == pytest.approx(1.0 + 3.5) and s["batches"] == 1 and s["blockers"] == []
    assert snapshot(mdb) == db0 and fs(root) == fs0 and not log_path.exists()


def test_second_run_is_a_no_op(tmp_path, mdb, capsys, log_path):
    """멱등: 채택된 발화는 두 번째 실행에서 「이미 채택됨」 — 대상 0, 아무것도 바뀌지 않는다(exit 0)."""
    path, cfg, root = scenario(tmp_path, mdb)
    assert cli(path, 6) == 0
    db1, fs1 = snapshot(mdb), fs(root)
    n1 = len(log_path.read_text(encoding="utf-8").splitlines())
    capsys.readouterr()
    assert cli(path, 6) == 0
    out = capsys.readouterr().out
    assert "대상 0건" in out and "이미 채택됨: 1건" in out
    assert snapshot(mdb) == db1 and fs(root) == fs1 and len(log_path.read_text(encoding="utf-8").splitlines()) == n1


# ---------------------------------------------------------------- 조건 위반 → 건너뜀


def test_ineligible_rows_are_skipped_with_reasons(tmp_path, mdb):
    """조건에 안 맞는 utt_id 는 사유별로 건너뛴다: 성공 발화 · 다른 분류(소리 없음) · 재시도 요청 중 · 재시도 발화 있음 · audio_path NULL · 파일 없음 ·
    정식 위치에 이미 파일 · 없는 발화 · 같은 문장의 다른 열린 행 · 배치 합계 불일치 · 읽을 수 없는 소리. 그 사이 재시도로 생긴 실패 행(사슬 끝)은 채택할 수 있다."""
    path, cfg, root = scenario(tmp_path, mdb)
    assert request(path, 7) == 0 and planner_of(cfg, mdb).tick().retry_batches == 1
    new7 = rows(mdb, "SELECT retry_utt_id FROM utt_failures WHERE utt_id=7")[0]["retry_utt_id"]
    assert new7 and shaped_worker(cfg, mdb, {new7: "runaway"}).run(once=True) == 0          # 7 의 재시도도 끝 폭주 → 7 failed_again(이어진 행 있음), new7 none
    run(mdb, "UPDATE workers SET state='stopped'")
    assert request(path, 6) == 0                                              # 6: requested(배치는 아직)
    run(mdb, "UPDATE utt_failures SET audio_path=NULL WHERE utt_id=14")
    archive(root, mdb, 2).unlink()
    dst = final(root, cfg, mdb, 4)
    shutil.copy(archive(root, mdb, 4), dst)
    # 같은 문장의 다른 열린 행: 10(가짜 실패) 의 키를 new7 과 같게 하고 requested 로
    k = rows(mdb, "SELECT speaker_id, text_id FROM utterances WHERE utt_id=%s", (new7,))[0]
    plan = plan_of(mdb, cfg, [1, 2, 4, 6, 7, 10, 14, 999999, new7])
    assert plan.skip_of == {1: "발화 상태 synthesized(실패가 아님)", 2: "보관 소리 파일 없음", 4: "정식 위치에 이미 파일이 있음(덮어쓰지 않는다)",
                            6: "재시도 상태 requested(요청·진행 중이거나 끝남)", 7: "재시도 발화가 이미 있음(retry_utt_id)",
                            10: "분류 other(거부 판정 3종이 아님 — 소리가 없다)", 14: "보관 소리 없음(audio_path NULL)",
                            999999: "발화 없음(또는 다른 인프라)"}
    assert [t.utt_id for t in plan.targets] == [new7] and plan.blockers == [] and plan.restore == []
    assert plan.orphans == []                                                 # 4 는 보관 소리도 있어 「이미 파일이 있음」으로만 알린다
    run(mdb, "UPDATE utt_failures SET speaker_id=%s, text_id=%s, retry_state='requested' WHERE utt_id=10", (k["speaker_id"], k["text_id"]))
    assert plan_of(mdb, cfg, [new7]).skip_of == {new7: "같은 문장의 다른 재시도가 열려 있거나 성공함((화자, text_id) 중복 0)"}
    run(mdb, "UPDATE utt_failures SET retry_state='none', retry_utt_id=1 WHERE utt_id=10")      # 같은 문장의 다른 행이 성공한 발화(1)를 가리킨다(상태와 무관)
    assert plan_of(mdb, cfg, [new7]).skip_of == {new7: "같은 문장의 다른 재시도가 열려 있거나 성공함((화자, text_id) 중복 0)"}
    run(mdb, "UPDATE utt_failures SET retry_utt_id=NULL WHERE utt_id=10")
    assert plan_of(mdb, cfg, [new7]).skip_of == {}
    b = rows(mdb, "SELECT batch_id FROM utterances WHERE utt_id=%s", (new7,))[0]["batch_id"]
    run(mdb, "UPDATE batches SET file_bytes=file_bytes+1 WHERE batch_id=%s", (b,))
    assert plan_of(mdb, cfg, [new7]).skip_of == {new7: "배치 file_bytes ≠ 성공 발화 파일 크기 합"}
    run(mdb, "UPDATE batches SET file_bytes=file_bytes-1 WHERE batch_id=%s", (b,))
    av = archive(root, mdb, new7)
    write_flac(av, np.concatenate([tone(1.0), np.zeros(33 * 24000, np.float32)]), 24000)        # 끝 무음 33 s > SMALLINT 32767 ms
    assert plan_of(mdb, cfg, [new7]).skip_of == {new7: "측정값이 열 범위를 넘음(무음이 너무 길다)"}
    with av.open("wb") as fh:
        sf.write(fh, tone(1.0)[:16000], 16000, format="FLAC", subtype="PCM_16")
    assert plan_of(mdb, cfg, [new7]).skip_of == {new7: "샘플레이트 16000 ≠ 24000"}
    av.write_bytes(b"not a flac")
    assert plan_of(mdb, cfg, [new7]).skip_of[new7].startswith("소리 파일을 읽을 수 없음")


def test_audio_path_of_another_utterance_refuses(tmp_path, mdb, capsys):
    """실패 행의 audio_path 가 그 발화의 보관 경로가 아니면(다른 발화의 소리를 가리킨다) 아무것도 하지 않고 exit 4 — 남의 소리를 옮기지 않는다."""
    path, cfg, root = scenario(tmp_path, mdb)
    other = rows(mdb, "SELECT audio_path FROM utt_failures WHERE utt_id=7")[0]["audio_path"]
    run(mdb, "UPDATE utt_failures SET audio_path=%s WHERE utt_id=6", (other,))
    db0, fs0 = snapshot(mdb), fs(root)
    assert cli(path, 6) == acc.EXIT_REFUSED
    assert "그 발화의 보관 경로" in capsys.readouterr().out
    assert snapshot(mdb) == db0 and fs(root) == fs0


def test_file_changed_after_plan_aborts_and_puts_it_back(tmp_path, mdb, log_path):
    """계획 뒤 보관 소리가 바뀌면(크기가 다르다) 옮긴 뒤 알아채고 롤백 · 파일을 보관 위치로 되돌리고 멈춘다(exit 5) — 잰 값과 다른 소리를 확정하지 않는다."""
    path, cfg, root = scenario(tmp_path, mdb)
    plan = plan_of(mdb, cfg, [6, 7])
    db0 = snapshot(mdb)
    write_flac(archive(root, mdb, 6), tone(2.0), 24000)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as lf:
        code, res = acc.confirm(mdb.creds, plan, cfg.thresholds.provisional, 10, REASON, "tester", lf)
    assert code == acc.EXIT_FAILED and "파일 크기가 계획 때와 다름" in res["aborted"] and "되돌렸다" in res["aborted"] and res["accepted"] == []
    assert archive(root, mdb, 6).exists() and not final(root, cfg, mdb, 6).exists() and snapshot(mdb) == db0


def test_chain_tail_can_be_accepted_and_monitor_hides_whole_chain(tmp_path, mdb):
    """재시도로 생긴 실패 행(사슬 끝)을 채택: 원래 행 failed_again(이어진 행 있음)·채택 행 done 둘 다 숨김, 「재시도 성공」 이력은 문장당 한 줄(채택 행). (화자, text_id) 성공 중복 0."""
    path, cfg, root = scenario(tmp_path, mdb)
    assert request(path, 7) == 0 and planner_of(cfg, mdb).tick().retry_batches == 1
    new7 = rows(mdb, "SELECT retry_utt_id FROM utt_failures WHERE utt_id=7")[0]["retry_utt_id"]
    assert shaped_worker(cfg, mdb, {new7: "runaway"}).run(once=True) == 0
    run(mdb, "UPDATE workers SET state='stopped'")
    assert cli(path, new7) == 0 and ledger_ok(mdb) == [] and dupes(mdb) == []
    light = rows(mdb, "SELECT utt_id, retry_state, retry_utt_id, error_kind, failed_at, LEFT(error, 7) AS err_head FROM utt_failures ORDER BY utt_id")
    info = mf.classify_failures(light)
    assert info[7]["view_state"] == "hidden" and not info[7]["succeeded"]
    assert info[new7]["view_state"] == "hidden" and info[new7]["succeeded"] and not info[new7]["retryable"] and info[new7]["attempt"] == 2
    assert sum(1 for v in info.values() if v["succeeded"]) == 1
    inv = e2e_smoke.check_failure_invariants(mdb)
    assert all(v[0] for v in inv.values()), inv


# ---------------------------------------------------------------- 파일 이동 뒤 실패 · 되돌림


def test_db_failure_after_move_then_rerun_recovers(tmp_path, mdb, monkeypatch, capsys, log_path):
    """파일을 옮긴 뒤 DB 가 실패하면 그 트랜잭션은 롤백되고 exit 5. 파일은 정식 위치에 남고 DB 는 그대로(원장 0).
    다시 실행하면 「이미 정식 위치」로 인식해 이어서 끝난다 — 결과는 한 번에 끝낸 것과 같다(판단 기록 recovered=true)."""
    path, cfg, root = scenario(tmp_path, mdb)
    db0 = snapshot(mdb)
    h0 = sha(archive(root, mdb, 6))

    def boom(cur, *a, **k):
        raise RuntimeError("확정 도중 사고")

    with monkeypatch.context() as m:
        m.setattr(acc.repo, "refresh_agg_daily_cur", boom)
        assert cli(path, 6) == acc.EXIT_FAILED
    assert "다시 실행하면 이어서 끝난다" in capsys.readouterr().out
    assert snapshot(mdb) == db0 and ledger_ok(mdb) == []
    assert not archive(root, mdb, 6).exists() and sha(final(root, cfg, mdb, 6)) == h0
    assert cli(path, 6, extra=("--json",), confirm=False, reason=None) == 0
    s = json.loads(capsys.readouterr().out)
    assert [(i["utt_id"], i["file_at"]) for i in s["items"]] == [(6, "final")]
    assert cli(path, 6) == 0
    assert rows(mdb, "SELECT status FROM utterances WHERE utt_id=6")[0]["status"] == "synthesized"
    assert rows(mdb, "SELECT retry_state FROM utt_failures WHERE utt_id=6")[0]["retry_state"] == "done"
    assert ledger_ok(mdb) == [] and sha(final(root, cfg, mdb, 6)) == h0
    lines = [json.loads(x) for x in log_path.read_text(encoding="utf-8").splitlines()]
    assert [(x["utt_id"], x["recovered"]) for x in lines] == [(6, True)]


def test_rerun_restores_file_when_row_is_no_longer_acceptable(tmp_path, mdb, monkeypatch, capsys):
    """옮긴 뒤 DB 가 실패했고 그 사이 재시도가 요청됐다(planner 자동 요청 등) → 다시 실행하면 채택하지 않고 정식 위치의 파일을 보관 위치로 되돌린다.
    실패 행이 보관 경로를 안 가리키면(되돌릴 곳이 없다) 건드리지 않고 「고아 파일」로 알린다."""
    path, cfg, root = scenario(tmp_path, mdb)
    h0 = sha(archive(root, mdb, 6))

    def boom(cur, *a, **k):
        raise RuntimeError("확정 도중 사고")

    with monkeypatch.context() as m:
        m.setattr(acc.repo, "refresh_agg_daily_cur", boom)
        assert cli(path, 6, 14) == acc.EXIT_FAILED                          # 6 에서 멈춘다 — 14 는 손대지 않았다
    assert final(root, cfg, mdb, 6).exists() and archive(root, mdb, 14).exists() and not final(root, cfg, mdb, 14).exists()
    assert request(path, 6) == 0
    db0 = snapshot(mdb)
    capsys.readouterr()
    assert cli(path, 6, confirm=False, reason=None) == 0
    out = capsys.readouterr().out
    assert "되돌림 1건" in out and "재시도 상태 requested" in out
    assert cli(path, 6) == 0
    assert sha(archive(root, mdb, 6)) == h0 and not final(root, cfg, mdb, 6).exists() and snapshot(mdb) == db0
    # 되돌릴 곳이 없는 경우(실패 행 audio_path NULL) → 고아 파일로 알리기만
    shutil.copy(archive(root, mdb, 6), final(root, cfg, mdb, 6))
    run(mdb, "UPDATE utt_failures SET audio_path=NULL WHERE utt_id=6")
    plan = plan_of(mdb, cfg, [6])
    assert plan.restore == [] and plan.orphans == [6]
    capsys.readouterr()
    assert cli(path, 6, confirm=False, reason=None) == 0 and "고아 파일 1건" in capsys.readouterr().out


def test_abort_after_move_puts_file_back_and_stops(tmp_path, mdb, monkeypatch, capsys):
    """잠근 뒤·옮긴 뒤에 적용 결과가 맞지 않으면(집계 행이 없다) 그 발화는 롤백되고 파일은 보관 위치로 되돌아가며 거기서 멈춘다(exit 5)."""
    path, cfg, root = scenario(tmp_path, mdb)
    db0, h0 = snapshot(mdb), sha(archive(root, mdb, 6))
    real = acc.repo.refresh_agg_daily_cur

    def drop_bin_then_refresh(cur, infra, days):
        cur.execute("DELETE FROM agg_speaker_bin WHERE speaker_id='s1' AND bin_id=1")   # 같은 트랜잭션 — 롤백되면 돌아온다
        real(cur, infra, days)

    monkeypatch.setattr(acc.repo, "refresh_agg_daily_cur", drop_bin_then_refresh)
    assert cli(path, 6, 7) == acc.EXIT_FAILED
    out = capsys.readouterr().out
    assert "agg_speaker_bin (s1, 1) 행이 없다" in out and "되돌렸다" in out
    assert snapshot(mdb) == db0 and sha(archive(root, mdb, 6)) == h0 and not final(root, cfg, mdb, 6).exists()
    assert archive(root, mdb, 7).exists()                                    # 7 은 시작하지 않았다


def test_state_change_after_plan_skips_that_row_and_continues(tmp_path, mdb, log_path):
    """계획 뒤 실행 전에 재시도가 요청되면(planner 자동 요청·사람) 잠근 상태로 다시 본 조건에서 걸러 그 발화만 건너뛰고 나머지는 처리한다. 파일은 보관 위치 그대로."""
    path, cfg, root = scenario(tmp_path, mdb)
    plan = plan_of(mdb, cfg, [6, 14])
    assert [t.utt_id for t in plan.targets] == [6, 14]
    assert failures.auto_request(mdb, INFRA, ["truncated_audio"], 0, 1) == 1       # utt_id 순 한 건 — 6
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as lf:
        code, res = acc.confirm(mdb.creds, plan, cfg.thresholds.provisional, 10, REASON, "tester", lf)
    assert code == 0 and res["accepted"] == [14] and list(res["changed"]) == [6]
    assert res["changed"][6].startswith("계획 이후 상태가 바뀜: 재시도 상태 requested")
    assert archive(root, mdb, 6).exists() and not final(root, cfg, mdb, 6).exists()
    assert rows(mdb, "SELECT retry_state FROM utt_failures WHERE utt_id=6")[0]["retry_state"] == "requested"
    assert ledger_ok(mdb) == [] and res["ledger_mismatches"] == []
    # 반대 순서: 채택된 행은 자동 요청·사람 요청 조건(REQUESTABLE_SQL)에 걸리지 않는다
    assert failures.auto_request(mdb, INFRA, ["truncated_audio"], 0, 10) == 0
    assert failures.request_retry(mdb, utt_ids=[14], requested_by="x")["matched"] == 0


def test_runs_while_other_batches_of_the_speaker_commit(tmp_path, mdb):
    """생산 중: 계획 뒤에 같은 화자의 다른 배치가 확정돼도(집계 행이 움직여도) 채택은 그 위에 정확히 얹힌다 — 끝에 원장 0."""
    path, cfg, root = scenario(tmp_path, mdb)
    items = tuple(repo.PlannedUtt(f"x{j}", make_text(18), None, 18, 3.0) for j in range(4))
    repo.insert_planned_batch(mdb, repo.BatchPlan(INFRA, "s1", 1, items), cfg.config_version)
    plan = plan_of(mdb, cfg, [6, 7])
    assert make_worker(cfg, mdb).run(max_batches=1) == 0
    lf = (tmp_path / "x.log").open("a", encoding="utf-8")
    code, res = acc.confirm(mdb.creds, plan, cfg.thresholds.provisional, 10, REASON, "tester", lf)
    lf.close()
    assert code == 0 and res["accepted"] == [6, 7] and res["ledger_mismatches"] == [] and ledger_ok(mdb) == []


# ---------------------------------------------------------------- 인자·거부


@pytest.mark.parametrize("reason", [None, "", "   ", "두 줄\n사유", "a" * 201, "사유" + failures.ORIGIN_SEP + "가짜"])
def test_reason_required_and_one_line(tmp_path, mdb, reason):
    """--confirm 에는 사유 한 줄이 필요하다 — 없음·빈칸·여러 줄·200자 초과·구분자(` | 원래: `) 포함은 exit 2, 아무것도 바뀌지 않는다."""
    path, cfg, root = scenario(tmp_path, mdb)
    db0, fs0 = snapshot(mdb), fs(root)
    assert cli(path, 6, reason=reason) == acc.EXIT_CONFIG
    assert snapshot(mdb) == db0 and fs(root) == fs0
    assert acc.check_reason("  한 줄 사유  ") == "한 줄 사유" and acc.check_reason("a" * 200) == "a" * 200


def test_utt_id_cap_and_shape(tmp_path, mdb):
    """utt_id 는 필수(범위 없는 전체 모드 없음) · 한 번에 MAX_UTTS 개까지(넘으면 exit 2 — dry-run 도) · 양수만. 중복은 하나로 센다."""
    path, cfg, root = scenario(tmp_path, mdb)
    db0 = snapshot(mdb)
    assert acc.MAX_UTTS == 200
    assert cli(path, *range(1, 202)) == acc.EXIT_CONFIG
    assert cli(path, *range(1, 202), confirm=False, reason=None) == acc.EXIT_CONFIG
    assert cli(path, 0, 6) == acc.EXIT_CONFIG and cli(path, -6) == acc.EXIT_CONFIG
    with pytest.raises(SystemExit) as e:
        acc.main(["--config", str(path), "--env-file", "none", "--confirm", "--reason", REASON])
    assert e.value.code == 2
    assert snapshot(mdb) == db0
    assert cli(path, *([6] * 150), *range(1, 60)) == 0                      # 중복 제거 뒤 60개 — 상한 안
    assert rows(mdb, "SELECT status FROM utterances WHERE utt_id=6")[0]["status"] == "synthesized"


def test_config_error_exit_2(tmp_path, mdb):
    """설정 파일이 없으면 exit 2."""
    assert acc.main(["--config", str(tmp_path / "none.yaml"), "--env-file", "none", "--utt-id", "6"]) == acc.EXIT_CONFIG


def test_dangerous_path_refuses_everything(tmp_path, mdb, capsys):
    """보관 경로 구성요소가 심볼릭 링크면(링크 너머는 storage_root 밖) 아무것도 하지 않고 exit 4 — 다른 utt_id 도 처리하지 않는다."""
    path, cfg, root = scenario(tmp_path, mdb)
    out_dir = tmp_path / "outside"
    shutil.move(str(root / "_failed_audio" / "s2"), str(out_dir))
    (root / "_failed_audio" / "s2").symlink_to(out_dir)
    db0, fs0 = snapshot(mdb), fs(root)
    assert cli(path, 6, 14) == acc.EXIT_REFUSED
    assert "심볼릭 링크" in capsys.readouterr().out
    assert snapshot(mdb) == db0 and fs(root) == fs0 and sorted(p.name for p in out_dir.rglob("*.flac")) == ["14.flac"]


def test_pre_ledger_mismatch_refuses(tmp_path, mdb, capsys):
    """처리 전 원장 대조: 건드릴 집계 키가 이미 원장과 어긋나 있으면 아무것도 하지 않고 exit 4."""
    path, cfg, root = scenario(tmp_path, mdb)
    run(mdb, "UPDATE agg_speaker_bin SET synth_sec=synth_sec+5 WHERE speaker_id='s1' AND bin_id=2")
    db0, fs0 = snapshot(mdb), fs(root)
    assert cli(path, 6) == acc.EXIT_REFUSED
    assert "사전 원장 대조" in capsys.readouterr().out
    assert snapshot(mdb) == db0 and fs(root) == fs0


def test_post_ledger_mismatch_exit_5(tmp_path, mdb, monkeypatch):
    """처리 뒤 원장 대조(새 읽기 전용 스냅샷)가 0 이 아니면 exit 5 — 대조는 건드린 키를 실제로 읽는다(처리와 대조 사이에 어긋난 시간 집계를 잡는다)."""
    path, cfg, root = scenario(tmp_path, mdb)
    real = acc.post_check

    def corrupt_then_check(creds, plan, retry):
        run(mdb, "UPDATE agg_worker_hourly SET utt_ok=utt_ok+1")
        return real(creds, plan, retry)

    monkeypatch.setattr(acc, "post_check", corrupt_then_check)
    assert cli(path, 6) == acc.EXIT_FAILED


def test_other_run_in_progress_refuses(tmp_path, mdb, capsys):
    """동시에 두 번 돌지 않는다 — advisory lock accept_failed_audio:<infra> 를 다른 세션이 쥐고 있으면 exit 4, 무변화."""
    path, cfg, root = scenario(tmp_path, mdb)
    other = Db(mdb.creds, 1, 5)
    try:
        assert other.advisory_lock(f"accept_failed_audio:{INFRA}")
        db0, fs0 = snapshot(mdb), fs(root)
        assert cli(path, 6) == acc.EXIT_REFUSED
        assert "다른 accept_failed_audio 가 실행 중" in capsys.readouterr().out
        assert snapshot(mdb) == db0 and fs(root) == fs0
    finally:
        other.close()


def test_log_file_unwritable_refuses_before_any_change(tmp_path, mdb, monkeypatch, capsys):
    """판단 기록 파일을 열 수 없으면 아무것도 바꾸기 전에 exit 4(기록 없는 채택을 만들지 않는다)."""
    path, cfg, root = scenario(tmp_path, mdb)
    d = tmp_path / "logdir"
    d.mkdir()
    monkeypatch.setattr(acc, "LOG_PATH", d)                                   # 폴더 — 추가 모드로 열 수 없다
    db0, fs0 = snapshot(mdb), fs(root)
    assert cli(path, 6) == acc.EXIT_REFUSED
    assert "판단 기록 파일에 쓸 수 없다" in capsys.readouterr().out
    assert snapshot(mdb) == db0 and fs(root) == fs0


def test_log_write_failure_is_reported(tmp_path, mdb):
    """처리 중 판단 기록 쓰기가 실패하면 채택은 커밋된 채로 exit 5 + log_errors 로 알린다(조용히 넘어가지 않는다)."""
    path, cfg, root = scenario(tmp_path, mdb)
    plan = plan_of(mdb, cfg, [6])

    class Broken:
        def write(self, s):
            raise OSError("디스크 가득")

        def flush(self):
            pass

        def fileno(self):
            return 0

    code, res = acc.confirm(mdb.creds, plan, cfg.thresholds.provisional, 10, REASON, "tester", Broken())
    assert code == acc.EXIT_FAILED and res["log_errors"] == 1 and res["accepted"] == [6]


# ---------------------------------------------------------------- 다른 도구·화면과의 관계


def test_mark_bad_audio_does_not_refail_accepted_audio(tmp_path, mdb, monkeypatch, capsys):
    """채택된 소리의 측정값은 같은 거부 규칙에 다시 걸리지만(잘림 비율 0.3) mark_bad_audio 는 채택 행이 있는 발화를 대상에서 뺀다(전용 사유).
    대조군: 판정 없이 synthesized 로 들어간 다른 나쁜 소리는 그대로 대상이다."""
    path, cfg, root = scenario(tmp_path, mdb)
    assert cli(path, 6) == 0
    r = rows(mdb, "SELECT CAST(duration_sec AS DOUBLE) AS d, CAST(est_sec AS DOUBLE) AS e FROM utterances WHERE utt_id=6")[0]
    assert r["d"] / r["e"] < cfg.synth_worker.audio_reject.min_est_ratio                 # 같은 규칙에 걸리는 값이다
    items = tuple(repo.PlannedUtt(f"y{j}", make_text(20), None, 20, 20 / 6) for j in range(4))
    repo.insert_planned_batch(mdb, repo.BatchPlan(INFRA, "s1", 1, items), cfg.config_version)
    nb = rows(mdb, "SELECT first_utt_id FROM batches ORDER BY batch_id DESC LIMIT 1")[0]["first_utt_id"]
    with monkeypatch.context() as m:                                                     # 판정 없는 옛 작업자가 잘린 소리를 synthesized 로
        m.setattr(sw, "reject_reason", lambda *a, **k: None)
        assert shaped_worker(cfg, mdb, {nb: "trunc", nb + 1: "trunc"}).run(once=True) == 0
    run(mdb, "UPDATE workers SET state='stopped'")
    # 대조군 2: 채택 표시가 없는 done 실패 행(정상 흐름에는 없는 모양)이 있는 성공 발화는 기존 사유 「이미 실패 행」 — 전용 사유는 채택 행에만
    run(mdb, "INSERT INTO utt_failures (utt_id, infra_id, batch_id, speaker_id, text_id, error, error_kind, est_sec, n_syllables, failed_at, retry_state)"
             " SELECT utt_id, infra_id, batch_id, speaker_id, text_id, 'truncated audio: x', 'truncated_audio', est_sec, n_syllables, NOW(), 'done'"
             " FROM utterances WHERE utt_id=%s", (nb + 1,))
    capsys.readouterr()
    assert mark_bad_audio.main(["--config", str(path), "--env-file", "none", "--json"]) == 0
    s = json.loads(capsys.readouterr().out)
    assert s["targets"] == 1 and s["skipped"] == {mark_bad_audio.ACCEPTED_SKIP: 1, "이미 실패 행(utt_failures)이 있음": 1}
    assert s["skip_examples"][mark_bad_audio.ACCEPTED_SKIP] == [6]
    assert mark_bad_audio.main(["--config", str(path), "--env-file", "none", "--confirm"]) == 0
    st = {r["utt_id"]: r["status"] for r in rows(mdb, "SELECT utt_id, status FROM utterances WHERE utt_id IN (6, %s)", (nb,))}
    assert st == {6: "synthesized", nb: "failed"}
    assert failures.is_accepted(rows(mdb, "SELECT error FROM utt_failures WHERE utt_id=6")[0]["error"], "done")
    assert ledger_ok(mdb) == []


def test_monitor_hides_accepted_and_plays_it_as_success(tmp_path, mdb):
    """모니터(읽기 전용 쿼리 그대로): 채택 행은 처리할 실패 목록·건수에서 빠지고, 「재시도 성공」 이력에 성공 소리(정식 위치)로 보이며 「실패한 소리」 주소는 없다.
    채택 안 한 거부 실패는 그대로 「재시도 필요」 + 실패한 소리 주소."""
    path, cfg, root = scenario(tmp_path, mdb)
    assert cli(path, 6, 14) == 0
    m = mq.MonitorDb("t", mq.make_readonly_db(mdb.creds, 2, 5.0), (INFRA,), str(root))
    try:
        d = mf.failures_facts(m)
        ids = {int(r["utt_id"]) for r in d["rows"]}
        assert ids == {2, 4, 7, 10} and d["total_all"] == 4
        assert mf.open_failure_facts(m)["open_fail"] == 4
        h = mf.failures_facts(m, view_state="succeeded")
        assert {int(r["utt_id"]) for r in h["rows"]} == {6, 14}
        items = {int(i["utt_id"]): i for i in mf.failure_items(m, "t", h["rows"] + d["rows"], h["cols"], quote)}
        fp6 = rows(mdb, "SELECT filepath FROM utterances WHERE utt_id=6")[0]["filepath"]
        assert items[6]["retry"]["audio_url"] == mq.audio_url("t", str(root), fp6, quote) and items[6]["fail_audio_url"] is None
        assert items[6]["succeeded"] and items[6]["view_state"] == "hidden" and not items[6]["retryable"]
        assert items[6]["error"].startswith(failures.ACCEPT_PREFIX) and items[6]["refuse_reason"] is None
        assert items[2]["view_state"] == "need" and items[2]["fail_audio_url"].endswith("/2.flac")
        assert (root / fp6).is_file()
    finally:
        m.db.close()


def test_invariant_11_counts_only_real_accepted_rows(tmp_path, mdb):
    """e2e ⑪: 채택 표시가 있어도 retry_utt_id 가 자기가 아니면 「실패 발화 없는 행」(extra)이다 — 채택 판정을 느슨하게 하지 않는다."""
    path, cfg, root = scenario(tmp_path, mdb)
    assert cli(path, 6) == 0
    assert e2e_smoke.check_failure_invariants(mdb)["11_every_failure_recorded"][0]
    run(mdb, "UPDATE utt_failures SET retry_utt_id=NULL WHERE utt_id=6")
    inv = e2e_smoke.check_failure_invariants(mdb)
    assert not inv["11_every_failure_recorded"][0] and inv["11_every_failure_recorded"][1]["extra"] == [6]


def test_is_accepted_and_prefix():
    """채택 판정 = done + error 머리 「채택: 」. 모니터가 import 하는 이름의 값은 그대로다."""
    assert failures.ACCEPT_PREFIX == "채택: "
    assert failures.is_accepted("채택: 사유 | 원래: truncated audio: x", "done")
    assert not failures.is_accepted("채택: 사유", "none") and not failures.is_accepted("truncated audio: x", "done") and not failures.is_accepted(None, "done")
    assert (failures.REFUSE_PREFIX, failures.ORIGIN_SEP, failures.REFUSED_LIKE) == ("재시도 불가: ", " | 원래: ", "재시도 불가: %")
    assert failures.BAD_AUDIO_KINDS == ("silent_audio", "truncated_audio", "runaway_tail") and len(failures.ERROR_KINDS) == 10
    assert not failures.ACCEPT_PREFIX.startswith(failures.REFUSE_PREFIX) and not failures.ACCEPT_PREFIX.startswith(failures.REOPEN_PREFIX)


def test_move_helpers_refuse_overwrite_and_links(tmp_path):
    """파일 도우미: 정식 위치에 이미 있으면 옮기지 않는다(덮어쓰기 금지) · 둘 다 없으면 거부 · 되돌림은 보관 자리가 비었을 때만."""
    root = tmp_path / "store"
    a = root / "_failed_audio/s1/7/9.flac"
    f = root / "audio/s1/7/9.flac"
    a.parent.mkdir(parents=True)
    a.write_bytes(b"A")
    assert acc.move_to_final(str(root), "_failed_audio/s1/7/9.flac", "audio/s1/7/9.flac") is True and f.read_bytes() == b"A" and not a.exists()
    assert acc.move_to_final(str(root), "_failed_audio/s1/7/9.flac", "audio/s1/7/9.flac") is False                     # 이미 정식 위치
    a.write_bytes(b"B")
    with pytest.raises(acc.StorageError, match="옮길 수 없는 상태"):
        acc.move_to_final(str(root), "_failed_audio/s1/7/9.flac", "audio/s1/7/9.flac")
    assert f.read_bytes() == b"A" and a.read_bytes() == b"B"
    assert acc.move_back(str(root), "_failed_audio/s1/7/9.flac", "audio/s1/7/9.flac") is False                         # 보관 자리에 있다
    a.unlink()
    assert acc.move_back(str(root), "_failed_audio/s1/7/9.flac", "audio/s1/7/9.flac") is True and a.read_bytes() == b"A" and not f.exists()
    a.unlink()
    with pytest.raises(acc.StorageError, match="옮길 수 없는 상태"):
        acc.move_to_final(str(root), "_failed_audio/s1/7/9.flac", "audio/s1/7/9.flac")
    out = tmp_path / "outside"
    out.mkdir()
    (root / "audio/s1/8").symlink_to(out, target_is_directory=True)
    (root / "_failed_audio/s1/8").mkdir()
    (root / "_failed_audio/s1/8/9.flac").write_bytes(b"C")
    with pytest.raises(acc.StorageError, match="정식 위치 거부"):
        acc.move_to_final(str(root), "_failed_audio/s1/8/9.flac", "audio/s1/8/9.flac")
    assert list(out.iterdir()) == []
    assert os.path.exists(root / "_failed_audio/s1/8/9.flac")


def test_refused_row_can_be_accepted_keeping_only_the_original_error(tmp_path, mdb):
    """「재시도 불가」로 닫힌 행(failed_again · retry_utt_id 없음)도 채택할 수 있다 — error 는 「채택: <사유> | 원래: <원래 에러>」로, 닫힌 사유는 버리고 마지막 구분자 뒤 원래 에러만 남긴다."""
    path, cfg, root = scenario(tmp_path, mdb)
    orig = rows(mdb, "SELECT error FROM utt_failures WHERE utt_id=6")[0]["error"]
    assert request(path, 6) == 0
    assert mdb.call_with_retry(lambda cur: failures.refuse_retry(cur, "utt_id=%s", (6,), "반복 실패(truncated_audio)")) == 1
    f = rows(mdb, "SELECT retry_state, retry_utt_id, error FROM utt_failures WHERE utt_id=6")[0]
    assert (f["retry_state"], f["retry_utt_id"]) == ("failed_again", None) and f["error"].startswith(failures.REFUSE_PREFIX)
    assert cli(path, 6) == 0
    f = rows(mdb, "SELECT retry_state, retry_utt_id, error FROM utt_failures WHERE utt_id=6")[0]
    assert (f["retry_state"], f["retry_utt_id"]) == ("done", 6) and f["error"] == failures.ACCEPT_PREFIX + REASON + failures.ORIGIN_SEP + orig
    light = rows(mdb, "SELECT utt_id, retry_state, retry_utt_id, error_kind, failed_at, LEFT(error, 7) AS err_head FROM utt_failures")
    assert mf.classify_failures(light)[6]["view_state"] == "hidden" and ledger_ok(mdb) == []


def test_commit_then_lost_connection_counts_as_accepted(tmp_path, mdb, monkeypatch, log_path):
    """커밋 결과를 모르는 재시도: 앞선 시도가 커밋했으면 다음 시도는 「이미 채택됨」을 보고 아무것도 바꾸지 않되, 이 실행의 채택으로 세고 판단 기록을 남긴다."""
    path, cfg, root = scenario(tmp_path, mdb)
    plan = plan_of(mdb, cfg, [6])
    real = acc.apply_one
    seen: list[int] = []

    def committed_elsewhere_first(cur, plan_, t, th, reason, who):
        if not seen:
            seen.append(t.utt_id)
            other = Db(mdb.creds, 1, 5)
            try:
                assert other.call_with_retry(lambda c: real(c, plan_, t, th, reason, who))["already"] is False
            finally:
                other.close()
        return real(cur, plan_, t, th, reason, who)

    monkeypatch.setattr(acc, "apply_one", committed_elsewhere_first)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as lf:
        code, res = acc.confirm(mdb.creds, plan, cfg.thresholds.provisional, 10, REASON, "tester", lf)
    assert code == 0 and res["accepted"] == [6] and res["already"] == [6] and ledger_ok(mdb) == []
    assert [json.loads(x)["utt_id"] for x in log_path.read_text(encoding="utf-8").splitlines()] == [6]
    assert rows(mdb, "SELECT n_ok FROM batches ORDER BY batch_id")[0]["n_ok"] == 8                 # 한 번만 올렸다(7 + 1)


def test_entrypoint_subprocess_dry_run(tmp_path, mdb):
    """실제 진입점(`python -m scripts.accept_failed_audio`)을 서브프로세스로 — dry-run JSON(DB 무변화) · 사유 없는 --confirm 은 exit 2. 실제 채택은 판단 기록이 저장소 output/ 에 남으므로 서브프로세스로 돌리지 않는다(진입점 함수 main 으로 시험)."""
    path, cfg, root = scenario(tmp_path, mdb)
    db0 = snapshot(mdb)
    env = {**os.environ, "PYTHONPATH": str(PROJECT / "src")}
    base = [sys.executable, "-m", "scripts.accept_failed_audio", "--config", str(path), "--env-file", "none", "--utt-id", "7"]
    out = subprocess.run([*base, "--json"], cwd=PROJECT / "src", capture_output=True, text=True, timeout=120, env=env)
    assert out.returncode == 0, out.stderr
    s = json.loads(out.stdout)
    assert s["targets"] == 1 and s["items"][0]["error_kind"] == "runaway_tail" and s["mode"].startswith("DRY") and snapshot(mdb) == db0
    out = subprocess.run([*base, "--confirm"], cwd=PROJECT / "src", capture_output=True, text=True, timeout=120, env=env)   # 사유 없음 → exit 2
    assert out.returncode == 2 and snapshot(mdb) == db0
