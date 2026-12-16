'반복 실패로 닫힌 뒤 잘림 행을 한 번 다시 열기'

from __future__ import annotations

import json
import os
import subprocess
import sys

import pymysql
import pytest

from lib import failures
from lib.errors import DBUnavailable
from lib.monitor_failures import classify_failures
from lib.text import periods_to_commas
from scripts import e2e_smoke, reopen_closed_retries
from tests.conftest import PROJECT
from tests.dbkit import mk_config_dict, write_config
from tests.test_bad_audio import ledger_ok, planner_of, shaped_worker, snapshot, stored_files
from tests.test_planner import assert_reuse_consistent, dup_pairs
from tests.test_retry_pron_commas import record_requests, retry_of, rows, run, set_pron, utt
from tests.test_synth_worker import INFRA, make_worker, setup
from workflows import planner as pl

ORCH = "orchestrator:재시작후-쉼표치환확인"     # 생산 75건을 닫히게 한 요청자 표시


def chain(db, uid):
    """그 실패 행과 같은 (화자, text_id) 의 실패 행 [(utt_id, error_kind)] — utt_id 순."""
    k = rows(db, "SELECT speaker_id, text_id FROM utt_failures WHERE utt_id=%s", (uid,))[0]
    return [(int(r["utt_id"]), r["error_kind"]) for r in rows(
        db, "SELECT utt_id, error_kind FROM utt_failures WHERE speaker_id=%s AND text_id=%s ORDER BY utt_id", (k["speaker_id"], k["text_id"]))]


def frow(db, uid):
    """utt_failures 한 행."""
    return rows(db, "SELECT * FROM utt_failures WHERE utt_id=%s", (uid,))[0]


def views(db):
    """모니터 실패 탭의 분류(`monitor_failures.classify_failures` — 모니터와 같은 가벼운 열) {utt_id: (view_state, retryable)}."""
    light = rows(db, f"SELECT utt_id, retry_state, retry_utt_id, LEFT(error, {len(failures.REFUSE_PREFIX)}) AS err_head FROM utt_failures")
    return {u: (v["view_state"], v["retryable"]) for u, v in classify_failures(light).items()}


def closed_chains(tmp_path, db, monkeypatch, shapes: dict[int, str], old: set[int], closer: dict[int, str] | None = None):
    """shapes {utt_id: 모양} 의 발화를 원래 1 + 재시도 2 번 그 모양으로 실패시킨 뒤 세 번째 요청을 planner 가 반복 실패로 닫게 한다(생산 75건의 모양).

    old 에 든 사슬은 **쉼표 치환 전 planner** 처럼 pron 을 그대로 재시도한다(생산 75건의 이력 — pron 치환을 한 번도 받지 않았다). 그 밖의 뒤 잘림 사슬은
    지금 planner 그대로(첫 재시도부터 쉼표). pron 은 utt 6 만 NULL(옛 데이터). closer {utt_id: 닫는 요청의 requested_by}(기본 ORCH).
    반환 (cfg_path, cfg, root, {원래 utt: 닫힌 utt}, {utt: pron}).
    """
    path, cfg, root = setup(tmp_path, db, n_batches=1, n_utts=8)
    pron = set_pron(db, [u for u in shapes if u != 6])
    real = pl.retry_pron
    old_prons = {pron[u] for u in old if u in pron}
    assert shaped_worker(cfg, db, shapes).run(once=True) == 0
    cur = {u: u for u in shapes}
    with monkeypatch.context() as m:
        m.setattr(pl, "retry_pron", lambda kind, p, *a: p if p in old_prons else real(kind, p, *a))
        for _ in range(2):
            assert failures.request_retry(db, utt_ids=list(cur.values()), requested_by="시험")["updated"] == len(cur)
            assert planner_of(cfg, db).tick().retry_utts == len(cur)
            cur = {u: int(retry_of(db, c)) for u, c in cur.items()}
            assert shaped_worker(cfg, db, {cur[u]: s for u, s in shapes.items()}).run(once=True) == 0
    for u, c in cur.items():
        assert failures.request_retry(db, utt_ids=[c], requested_by=(closer or {}).get(u, ORCH))["updated"] == 1
    rep = planner_of(cfg, db).tick()
    assert (rep.retry_requested, rep.retry_batches, rep.retry_refused) == (len(cur), 0, len(cur))
    return path, cfg, root, cur, pron


def cli(path, *extra):
    """scripts.reopen_closed_retries 진입점(인프로세스)."""
    return reopen_closed_retries.main(["--config", str(path), "--env-file", "none", *extra])


def last_json(capsys):
    """CLI 가 낸 마지막 JSON 한 줄."""
    return json.loads(capsys.readouterr().out.strip().splitlines()[-1])


# ---------------------------------------------------------------- 생산 모양 재현 · 연속 실패 수


def test_closed_rows_reproduce_production_shape_and_streak(tmp_path, mdb, monkeypatch):
    """옛 planner 로 3번 잘린 사슬의 세 번째 요청 = 생산 75건과 같은 모양: failed_again · retry_utt_id NULL · 「재시도 불가: 반복 실패(truncated_audio) | 원래: truncated audio:」
    · 사슬 길이 3 · 그 행을 끝으로 연속 실패 3(= max_repeats) · 발화의 pron 은 치환 전 그대로 · 보관 소리 경로 있음 · 요청 가능 조건(REQUESTABLE_SQL)에서 빠진다."""
    _path, cfg, root, closed, pron = closed_chains(tmp_path, mdb, monkeypatch, {2: "trunc"}, old={2})
    c = closed[2]
    f = frow(mdb, c)
    assert (f["retry_state"], f["retry_utt_id"], f["error_kind"], f["requested_by"]) == ("failed_again", None, "truncated_audio", ORCH)
    assert f["error"].startswith(failures.REFUSE_PREFIX + "반복 실패(truncated_audio)" + failures.ORIGIN_SEP + "truncated audio:")
    assert len(chain(mdb, c)) == 3 and chain(mdb, c)[-1][0] == c
    assert failures.bad_audio_streak(chain(mdb, c), c) == (3, "truncated_audio") and cfg.synth_worker.audio_reject.max_repeats == 3
    assert utt(mdb, c)["pron"] == pron[2] != periods_to_commas(pron[2])
    assert f["audio_path"] and (root / f["audio_path"]).is_file()
    assert failures.request_retry(mdb, utt_ids=[c], requested_by="x")["matched"] == 0
    assert views(mdb)[c] == ("refused", False)


# ---------------------------------------------------------------- 열기 → planner → 작업자


def test_reopen_dry_run_then_confirm_resynthesizes_once_with_commas(tmp_path, mdb, monkeypatch, capsys):
    """닫힌 5건(옛 잘림 · 무음 · 새 잘림(이미 쉼표로 실패) · 끝 폭주 · 옛 잘림 pron NULL) 중 **옛 잘림 1건만** 연다.
    dry-run(기본)은 아무것도 안 바꾸고 세기만 · --confirm 은 그 1건을 requested + 「재열기: 」(사유·원래 에러 그대로)로 · 다시 돌려도 0건(멱등).
    planner 는 연속 실패가 아직 3 인데도 반복 실패로 닫지 않고 배치를 만들며 pron 은 쉼표로 바뀐다(text·키·음절·길이 그대로) → 작업자가 그 pron 을 TTS 에 보내 합성 → 원래 행 done
    (보관 소리 정리). (화자, text_id) 중복 0 · 읽은 기록 불변 · 집계·원장 대조 0 · 불변식 전부."""
    shapes = {2: "trunc", 3: "silent", 4: "trunc", 5: "runaway", 6: "trunc"}
    path, cfg, root, closed, pron = closed_chains(tmp_path, mdb, monkeypatch, shapes, old={2, 6})
    c2 = closed[2]
    assert utt(mdb, closed[4])["pron"] == periods_to_commas(pron[4])                # 새 planner 사슬은 이미 쉼표로 실패했다
    run(mdb, "UPDATE utt_failures SET requested_at='2000-01-01 00:00:00' WHERE utt_id=%s", (c2,))   # 열 때 요청 시각을 새로 쓰는지 보이게
    before = {u: frow(mdb, u) for u in closed.values()}
    db0 = snapshot(mdb)

    assert cli(path) == 0                                                          # 기본 = dry-run
    out = last_json(capsys)
    assert out["dry_run"] is True and out["requested_by"].startswith("reopen:")
    assert (out["matched"], out["reopenable"], out["updated"], out["skipped_no_change"], out["skipped_reopened"]) == (5, 1, 0, 2, 0)
    assert out["skipped_kind"] == {"silent_audio": 1, "runaway_tail": 1} and out["utt_ids"] == [c2]
    assert snapshot(mdb) == db0

    assert cli(path, "--confirm", "--requested-by", "재열기시험") == 0
    out = last_json(capsys)
    assert (out["dry_run"], out["reopenable"], out["updated"], out["utt_ids"]) == (False, 1, 1, [c2])
    f = frow(mdb, c2)
    assert (f["retry_state"], f["requested_by"], f["retry_utt_id"], f["error_kind"], f["audio_path"]) == \
        ("requested", "재열기시험", None, "truncated_audio", before[c2]["audio_path"])
    assert f["error"] == failures.REOPEN_PREFIX + before[c2]["error"][len(failures.REFUSE_PREFIX):]
    assert f["error"].startswith(failures.REOPEN_PREFIX + "반복 실패(truncated_audio)" + failures.ORIGIN_SEP + "truncated audio:")
    assert f["requested_at"] > before[c2]["requested_at"]                          # 요청 시각 = 연 시각(planner 는 요청 시각 순으로 읽는다)
    assert {u: frow(mdb, u) for u in closed.values() if u != c2} == {u: r for u, r in before.items() if u != c2}   # 나머지는 그대로
    assert views(mdb)[c2] == ("running", False)                                   # 모니터: 재시도 중 · 버튼 없음
    assert failures.request_retry(mdb, utt_ids=[c2], requested_by="x")["matched"] == 0

    db1 = snapshot(mdb)
    assert cli(path, "--confirm") == 0                                             # 다시 돌려도(멱등) 0건
    out = last_json(capsys)
    assert (out["matched"], out["reopenable"], out["updated"]) == (4, 0, 0)
    assert snapshot(mdb) == db1

    assert failures.bad_audio_streak(chain(mdb, c2), c2)[0] >= cfg.synth_worker.audio_reject.max_repeats   # 판정을 건너뛰어서 지나간다
    used0 = rows(mdb, "SELECT COUNT(*) AS n FROM speaker_text_used")[0]["n"]
    rep = planner_of(cfg, mdb).tick()
    assert (rep.retry_requested, rep.retry_batches, rep.retry_utts, rep.retry_refused, rep.retry_pron_commas) == (1, 1, 1, 0, 1)
    d2 = int(retry_of(mdb, c2))
    assert frow(mdb, c2)["retry_state"] == "queued"
    o, n = utt(mdb, c2), utt(mdb, d2)
    assert o["pron"] == pron[2] and n["pron"] == periods_to_commas(pron[2]) != pron[2]
    assert (n["speaker_id"], n["text_id"], n["text"], n["type"], n["n_syllables"], n["est"], n["bin_id"], n["source_id"]) == \
        (o["speaker_id"], o["text_id"], o["text"], o["type"], o["n_syllables"], o["est"], o["bin_id"], o["source_id"])
    assert rows(mdb, "SELECT COUNT(*) AS n FROM speaker_text_used")[0]["n"] == used0

    w = make_worker(cfg, mdb)
    sent = record_requests(w)
    assert w.run(once=True) == 0
    assert sent[d2][0] == periods_to_commas(pron[2])                              # TTS 에 간 문장 = 쉼표로 바꾼 pron
    assert utt(mdb, d2)["status"] == "synthesized"
    f = frow(mdb, c2)
    assert (f["retry_state"], f["audio_path"]) == ("done", None) and f["error"].startswith(failures.REOPEN_PREFIX)
    assert not (root / before[c2]["audio_path"]).exists()                          # 재시도 성공 → 보관 소리 정리
    assert views(mdb)[c2] == ("hidden", False)
    assert {views(mdb)[u] for u in closed.values() if u != c2} == {("refused", False)}
    assert dup_pairs(mdb) == []
    assert_reuse_consistent(mdb)
    assert ledger_ok(mdb) == []
    inv = e2e_smoke.check_invariants(mdb, root, cfg, partial=True, expect_failed=15, expect_retried=1)
    assert all(v[0] for k, v in inv.items() if k != "3_files_equal_db"), inv           # ③ 은 보관 폴더(닫힌 14건의 실패 소리)까지 세므로 아래에서 합성 파일만 대조
    assert stored_files(root) == {r["filepath"] for r in rows(mdb, "SELECT filepath FROM utterances WHERE status='synthesized'")}


def test_reopened_retry_truncated_again_is_closed_and_never_reopened(tmp_path, mdb, monkeypatch, capsys):
    """연 행의 재시도도 잘리면: 원래 행은 보통처럼 failed_again(이어진 행 있음, 「재열기」 표시는 남는다) · 새 실패 행(none)은 다음 요청에서 연속 4 로 다시 반복 실패로 닫힌다.
    그 사슬은 다시 열리지 않는다 — (1) 새 행의 pron 은 이미 쉼표라 치환해도 같다 (2) pron 판정을 우회해도(마침표로 되돌려도) 같은 사슬의 「재열기: 」 행이 막는다(사슬당 1회)."""
    path, cfg, _root, closed, pron = closed_chains(tmp_path, mdb, monkeypatch, {2: "trunc"}, old={2})
    c2 = closed[2]
    assert cli(path, "--confirm") == 0 and last_json(capsys)["updated"] == 1
    assert planner_of(cfg, mdb).tick().retry_batches == 1
    d2 = int(retry_of(mdb, c2))
    assert shaped_worker(cfg, mdb, {d2: "trunc"}).run(once=True) == 0
    fc, fd = frow(mdb, c2), frow(mdb, d2)
    assert (fc["retry_state"], fc["retry_utt_id"]) == ("failed_again", d2) and fc["error"].startswith(failures.REOPEN_PREFIX)
    assert (fd["retry_state"], fd["error_kind"], fd["retry_utt_id"]) == ("none", "truncated_audio", None) and fd["error"].startswith("truncated audio:")
    assert views(mdb)[c2] == ("hidden", False) and views(mdb)[d2] == ("failed", True)
    assert failures.bad_audio_streak(chain(mdb, d2), d2) == (4, "truncated_audio")

    n_batches = rows(mdb, "SELECT COUNT(*) AS n FROM batches")[0]["n"]
    assert failures.request_retry(mdb, utt_ids=[d2], requested_by="시험")["updated"] == 1
    rep = planner_of(cfg, mdb).tick()
    assert (rep.retry_batches, rep.retry_refused) == (0, 1)
    fd = frow(mdb, d2)
    assert fd["retry_state"] == "failed_again" and fd["error"].startswith(failures.REFUSE_PREFIX + "반복 실패(truncated_audio)" + failures.ORIGIN_SEP)
    assert views(mdb)[d2] == ("refused", False)

    assert cli(path, "--confirm") == 0
    out = last_json(capsys)
    assert (out["matched"], out["reopenable"], out["updated"], out["skipped_no_change"], out["skipped_reopened"]) == (1, 0, 0, 1, 0)
    run(mdb, "UPDATE utterances SET pron=%s WHERE utt_id=%s", (pron[2], d2))         # pron 판정을 우회(마침표로 되돌림) — 사슬 표시가 따로 막는다
    assert cli(path, "--confirm") == 0
    out = last_json(capsys)
    assert (out["matched"], out["reopenable"], out["updated"], out["skipped_no_change"], out["skipped_reopened"]) == (1, 0, 0, 0, 1)
    assert frow(mdb, d2)["retry_state"] == "failed_again"
    assert planner_of(cfg, mdb).tick().retry_requested == 0
    assert rows(mdb, "SELECT COUNT(*) AS n FROM batches")[0]["n"] == n_batches
    assert dup_pairs(mdb) == []
    assert ledger_ok(mdb) == []


def test_old_planner_recloses_reopened_row_and_rerun_after_upgrade_reopens(tmp_path, mdb, monkeypatch, capsys):
    """순서를 틀려(도구를 먼저, planner 재시작을 나중에) 옛 planner 가 연 행을 읽으면 다시 반복 실패로 닫는다 — 에러는 처음 닫혔을 때와 똑같다(원래 에러 보존).
    새 planner 로 바꾼 뒤 도구를 다시 돌리면 그 행을 연다(표시가 지워졌으므로) → 재시도 배치가 만들어진다. 잘못된 순서도 되돌릴 수 있다."""
    path, cfg, _root, closed, _pron = closed_chains(tmp_path, mdb, monkeypatch, {2: "trunc"}, old={2})
    c2 = closed[2]
    first = frow(mdb, c2)["error"]
    assert cli(path, "--confirm") == 0 and last_json(capsys)["updated"] == 1
    with monkeypatch.context() as m:
        m.setattr(pl, "REOPEN_PREFIX", "옛 planner 는 모르는 표시: ")              # 옛 planner = 「재열기」를 모른다
        rep = planner_of(cfg, mdb).tick()
    assert (rep.retry_batches, rep.retry_refused) == (0, 1)
    assert (frow(mdb, c2)["retry_state"], frow(mdb, c2)["error"]) == ("failed_again", first)
    assert cli(path, "--confirm") == 0 and last_json(capsys)["updated"] == 1
    rep = planner_of(cfg, mdb).tick()
    assert (rep.retry_batches, rep.retry_refused, rep.retry_pron_commas) == (1, 0, 1)
    assert frow(mdb, c2)["retry_state"] == "queued"


def test_reopened_row_still_gets_the_other_refusals(tmp_path, mdb, monkeypatch, capsys):
    """planner 가 「재열기」 행에서 건너뛰는 것은 반복 실패 판정 하나뿐 — 화자가 비활성이면 그 사유로 닫고(원래 에러는 뒤에 그대로), 그 행은 반복 실패 닫힘이 아니라 다시 열 대상이 아니다."""
    path, cfg, _root, closed, _pron = closed_chains(tmp_path, mdb, monkeypatch, {2: "trunc"}, old={2})
    c2 = closed[2]
    assert cli(path, "--confirm") == 0 and last_json(capsys)["updated"] == 1
    run(mdb, "UPDATE speakers SET active=0 WHERE speaker_id='s1'")
    rep = planner_of(cfg, mdb).tick()
    assert (rep.retry_batches, rep.retry_refused) == (0, 1)
    f = frow(mdb, c2)
    assert f["retry_state"] == "failed_again"
    assert f["error"].startswith(failures.REFUSE_PREFIX + "화자 s1 비활성" + failures.ORIGIN_SEP + "truncated audio:")
    assert failures.reopen_closed(mdb, dry_run=False)["matched"] == 0


def test_scope_filters_and_like_escape(tmp_path, mdb, monkeypatch):
    """--requester-prefix 는 닫히기 전 요청자의 **앞부분 그대로**(LIKE 특수문자 `%`·`_`·`!` 는 글자 그대로) · --utt-id 는 그 행들 안에서만 · 둘 다 주면 둘 다 만족.
    dry_run 은 바꾸지 않는다."""
    _path, _cfg, _root, closed, _pron = closed_chains(tmp_path, mdb, monkeypatch, {2: "trunc", 3: "trunc"}, old={2, 3},
                                                      closer={2: ORCH, 3: "cli:누군가"})
    c2, c3 = closed[2], closed[3]

    def ids(**kw):
        r = failures.reopen_closed(mdb, **kw)
        assert r["updated"] == 0
        return r["utt_ids"]

    assert ids() == sorted([c2, c3])
    assert ids(requester_prefix="orchestrator:재시작후") == [c2]
    assert ids(requester_prefix="cli:") == [c3]
    assert ids(utt_ids=[c3]) == [c3]
    assert ids(utt_ids=[c2], requester_prefix="cli:") == []
    for raw in ("%", "orchestrator_재시작후", "!", "orchestrator:재시작후%-"):
        assert ids(requester_prefix=raw) == [], raw
    run(mdb, "UPDATE utt_failures SET requested_by=%s WHERE utt_id=%s", ("a%b_c!d", c3))
    assert ids(requester_prefix="a%b_c!") == [c3] and ids(requester_prefix="a%b_c!d") == [c3] and ids(requester_prefix="aXb") == []
    r = failures.reopen_closed(mdb, utt_ids=[c2], requested_by="x" * 100, dry_run=False)
    assert r["updated"] == 1 and frow(mdb, c2)["requested_by"] == "x" * 64              # 요청자 열 VARCHAR(64) 에 맞춰 자른다
    assert frow(mdb, c3)["retry_state"] == "failed_again"


def test_reopen_ignores_rows_that_are_not_repeat_closures(tmp_path, mdb, monkeypatch):
    """반복 실패 닫힘이 아닌 행은 고르지 않는다: 다른 사유의 재시도 불가 · 이어진 행이 있는 failed_again · none(재시도 필요) · 「재시도 불가: 반복 실패」가 머리가 아닌 에러."""
    _path, _cfg, _root, closed, _pron = closed_chains(tmp_path, mdb, monkeypatch, {2: "trunc"}, old={2})
    c2 = closed[2]
    prev = [u for u, _k in chain(mdb, c2) if u != c2]
    assert {frow(mdb, u)["retry_state"] for u in prev} == {"failed_again"}               # 앞 두 행 — 이어진 행 있음
    assert failures.reopen_closed(mdb)["utt_ids"] == [c2]
    err = frow(mdb, c2)["error"]
    for bad in ("재시도 불가: 화자 s1 비활성 | 원래: truncated audio: x", "truncated audio: 반복 실패(truncated_audio)", "x" + err):
        run(mdb, "UPDATE utt_failures SET error=%s WHERE utt_id=%s", (bad, c2))
        assert failures.reopen_closed(mdb)["matched"] == 0, bad
    run(mdb, "UPDATE utt_failures SET error=%s, retry_state='none' WHERE utt_id=%s", (err, c2))
    assert failures.reopen_closed(mdb)["matched"] == 0
    run(mdb, "UPDATE utt_failures SET retry_state='failed_again', retry_utt_id=%s WHERE utt_id=%s", (prev[0], c2))
    assert failures.reopen_closed(mdb)["matched"] == 0


def test_row_changed_between_select_and_update_is_not_reopened(tmp_path, mdb, monkeypatch):
    """고른 뒤(같은 트랜잭션의 SELECT 와 UPDATE 사이) 다른 연결이 그 행을 바꾸면 열지 않는다 — UPDATE 가 고르는 조건(failed_again · retry_utt_id NULL ·
    「재시도 불가: 반복 실패(」)을 다시 건다. reopenable 1 · updated 0 이고 다른 쪽이 쓴 값(requested_by)은 덮지 않는다."""
    _path, _cfg, _root, closed, _pron = closed_chains(tmp_path, mdb, monkeypatch, {2: "trunc"}, old={2})
    c2 = closed[2]
    real = failures.retry_pron

    def racing(kind, p):
        mdb.call_with_retry(lambda cur: cur.execute("UPDATE utt_failures SET retry_state='requested', requested_by='다른 쪽' WHERE utt_id=%s", (c2,)))
        return real(kind, p)

    monkeypatch.setattr(failures, "retry_pron", racing)
    r = failures.reopen_closed(mdb, requested_by="이쪽", dry_run=False)
    assert (r["reopenable"], r["updated"]) == (1, 0)
    f = frow(mdb, c2)
    assert (f["retry_state"], f["requested_by"]) == ("requested", "다른 쪽") and f["error"].startswith(failures.REFUSE_PREFIX)


# ---------------------------------------------------------------- CLI


def test_cli_errors_and_missing_table(tmp_path, fresh_db):
    """설정 오류 exit 2 · 이행 전 DB(utt_failures 없음) exit 4."""
    assert cli(tmp_path / "none.yaml") == reopen_closed_retries.EXIT_CONFIG == 2
    root = tmp_path / "store"
    root.mkdir()
    path, _cfg = write_config(tmp_path / "c.yaml", mk_config_dict(root, INFRA))
    fresh_db.call_with_retry(lambda cur: cur.execute("DROP TABLE utt_failures"))
    assert cli(path) == reopen_closed_retries.EXIT_SCHEMA == 4
    with pytest.raises(SystemExit):
        cli(path, "--utt-id")


def test_cli_db_unavailable_exit_3_and_other_sql_errors_raise(tmp_path, monkeypatch):
    """DB 불가(재시도 소진) exit 3 · 표 없음(1146) 이 아닌 SQL 오류는 숨기지 않고 올린다."""
    root = tmp_path / "store"
    root.mkdir()
    path, _cfg = write_config(tmp_path / "c.yaml", mk_config_dict(root, INFRA))
    monkeypatch.setenv("SSGT_HOST", "127.0.0.1")
    monkeypatch.setenv("SSGT_PORT", "1")
    monkeypatch.setenv("SSGT_USER", "u")
    monkeypatch.setenv("SSGT_PASSWORD", "p")
    monkeypatch.setenv("SSGT_NAME", "d")

    def unavailable(*a, **k):
        raise DBUnavailable("시험")

    monkeypatch.setattr(reopen_closed_retries, "reopen_closed", unavailable)
    assert cli(path) == reopen_closed_retries.EXIT_DB == 3

    def bad_sql(*a, **k):
        raise pymysql.err.ProgrammingError(1064, "syntax")

    monkeypatch.setattr(reopen_closed_retries, "reopen_closed", bad_sql)
    with pytest.raises(pymysql.err.ProgrammingError):
        cli(path)


def test_entrypoint_subprocess_dry_run_then_confirm(tmp_path, mdb, monkeypatch):
    """실제 진입점(`python -m scripts.reopen_closed_retries`)을 서브프로세스로 — dry-run 은 DB 무변화, --confirm 은 1건을 연다."""
    path, _cfg, _root, closed, _pron = closed_chains(tmp_path, mdb, monkeypatch, {2: "trunc"}, old={2})
    env = {**os.environ, "PYTHONPATH": str(PROJECT / "src")}

    def call(*extra):
        p = subprocess.run([sys.executable, "-m", "scripts.reopen_closed_retries", "--config", str(path), "--env-file", "none", *extra],
                           cwd=PROJECT / "src", capture_output=True, text=True, timeout=120, env=env)
        assert p.returncode == 0, p.stderr
        return json.loads(p.stdout.strip().splitlines()[-1])

    db0 = snapshot(mdb)
    out = call()
    assert (out["dry_run"], out["reopenable"], out["updated"], out["utt_ids"]) == (True, 1, 0, [closed[2]])
    assert snapshot(mdb) == db0
    out = call("--confirm", "--requester-prefix", "orchestrator:재시작후")
    assert (out["dry_run"], out["updated"]) == (False, 1) and frow(mdb, closed[2])["retry_state"] == "requested"
