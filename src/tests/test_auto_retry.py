'뒤 잘림 자동 재시도'

from __future__ import annotations

import threading
import time

import pytest

from lib import config as config_mod
from lib import failures
from lib.config import AutoRetryCfg, parse_config
from lib.errors import ConfigError
from lib.text import periods_to_commas
from scripts import e2e_smoke
from tests.conftest import config_text
from tests.dbkit import mk_config_dict, write_config
from tests.test_bad_audio import RJ, ledger_ok, old_scenario, planner_of, shaped_worker, snapshot, stored_files
from tests.test_bad_audio import cli as mark_cli
from tests.test_planner import assert_reuse_consistent, dup_pairs
from tests.test_reopen_closed import chain, frow, views
from tests.test_retry_pron_commas import retry_of, rows, run, set_pron, utt
from tests.test_synth_worker import INFRA, make_worker, setup
from workflows import planner as pl

AUTO = "auto:truncated_audio"      # 자동 요청자 표시(지시 문면 그대로 — 상수가 바뀌면 시험이 알린다)


def auto_over(**kv) -> dict:
    """setup(**over) 용 — planner.auto_retry 절을 이 값으로(나머지는 저장소 기본)."""
    return {"planner__auto_retry": {"kinds": ["truncated_audio"], "delay_sec": 0, "max_per_tick": 200, **kv}}


def cfg_with(tmp_path, name: str, **over):
    """같은 인프라·저장소의 다른 config(planner 설정만 바꿔 같은 DB 에 tick 을 돌릴 때)."""
    return write_config(tmp_path / f"{name}.yaml", mk_config_dict(tmp_path / "store", INFRA, **over))[1]


def _planner_with(**kv):
    def mut(d):
        if kv.get("drop"):
            d["planner"].pop("auto_retry")
        else:
            d["planner"]["auto_retry"] = kv["value"]
    return mut


# ---------------------------------------------------------------- 설정


def test_auto_retry_config_values_and_defaults():
    """저장소 config = 켜짐(뒤 잘림만 · 지연 0 · tick 당 200). 절이 없으면 같은 기본값(켜짐) — 옛 config 를 새 planner 가 읽으면 뒤 잘림 자동 재시도가 켜진다.
    kinds [] = 끔. 반복 실패 닫기가 걸리는 다른 분류(무음·끝 폭주)도 허용한다(기본은 아님). 경계값 허용. tick 당 상한 = planner 의 RETRY_PER_TICK."""
    cfg = parse_config(config_text())
    assert cfg.planner.auto_retry == AutoRetryCfg(("truncated_audio",), 60, 200)
    assert parse_config(config_text(_planner_with(drop=True))).planner.auto_retry == AutoRetryCfg() == AutoRetryCfg(("truncated_audio",), 0, 200)
    assert parse_config(config_text(_planner_with(value={"kinds": []}))).planner.auto_retry == AutoRetryCfg((), 0, 200)
    both = parse_config(config_text(_planner_with(value={"kinds": ["silent_audio", "runaway_tail", "truncated_audio"]})))
    assert both.planner.auto_retry.kinds == ("silent_audio", "runaway_tail", "truncated_audio")
    edge = parse_config(config_text(_planner_with(value={"kinds": ["truncated_audio"], "delay_sec": 604800, "max_per_tick": 1})))
    assert (edge.planner.auto_retry.delay_sec, edge.planner.auto_retry.max_per_tick) == (604800, 1)
    assert config_mod.AUTO_RETRY_MAX_PER_TICK == pl.RETRY_PER_TICK == 200
    assert set(failures.BAD_AUDIO_KINDS) < set(failures.ERROR_KINDS) and failures.AUTO_REQUESTER + "truncated_audio" == AUTO


@pytest.mark.parametrize("value", [
    {"kinds": ["timeout"]}, {"kinds": ["empty_audio"]}, {"kinds": ["server_error"]}, {"kinds": ["other"]}, {"kinds": ["모르는_분류"]},
    {"kinds": ["truncated_audio", "truncated_audio"]}, {"kinds": "truncated_audio"}, {"kinds": None}, {"kinds": [1]},
    {"delay_sec": -1}, {"delay_sec": 604801}, {"delay_sec": 1.5}, {"delay_sec": "0"},
    {"max_per_tick": 0}, {"max_per_tick": 201}, {"max_per_tick": -1}, {"max_per_tick": True},
    {"enabled": True}, "on", ["truncated_audio"],
])
def test_auto_retry_config_validated_on_load(value):
    """로드할 때 검증한다 — 반복 실패 닫기가 없는 분류(시간 초과·빈 소리·서버 오류·기타 — 같은 문장을 끝없이 다시 합성할 수 있다)·모르는 분류·중복·
    목록이 아닌 kinds · 범위 밖 delay_sec(0~604800 정수) · 범위 밖 max_per_tick(1~200) · 모르는 키 · 매핑이 아닌 절은 ConfigError."""
    with pytest.raises(ConfigError):
        parse_config(config_text(_planner_with(value=value)))


def test_auto_request_without_kinds_or_limit_does_not_touch_db():
    """kinds 가 비었거나 limit ≤ 0 이면 DB 에 묻지 않고 0(db=None 으로도 돈다)."""
    assert failures.auto_request(None, INFRA, (), 0, 200) == 0
    assert failures.auto_request(None, INFRA, ("truncated_audio",), 0, 0) == 0


# ---------------------------------------------------------------- 같은 tick 에 요청 → 재시도 → 작업자


# 배치 1(utt 1~8): 2 잘림(비율) · 3 무음 · 4 끝 폭주 · 5 잘림(짧음) · 6 기타 실패(fake failure)
SHAPES = {2: "trunc", 3: "silent", 4: "runaway", 5: "short"}
KINDS = {2: "truncated_audio", 3: "silent_audio", 4: "runaway_tail", 5: "truncated_audio", 6: "other"}


def test_truncated_failures_are_requested_and_retried_in_the_same_tick(tmp_path, mdb):
    """뒤 잘림 실패(none)는 다음 tick 하나 안에서 `requested`(요청자 auto:truncated_audio · 요청 시각 기록) → 재시도 배치(queued)가 된다 — 쉼표 pron, text·키·음절 그대로.
    무음·끝 폭주·기타 실패는 요청하지 않는다(none · 요청자 없음 · 모니터 「재시도 필요」 need). 모니터: 자동 요청 행은 「재시도 중」(버튼 없음).
    작업자가 합성하면 원래 행 done · 실패 소리는 지운다(현재 방식 그대로 — 사람 결정). 다음 tick 은 0건. R17 중복 0 · 읽은 기록 불변 · 원장 · 불변식."""
    path, cfg, root = setup(tmp_path, mdb, n_batches=1, n_utts=8, **auto_over())
    assert cfg.planner.auto_retry.kinds == ("truncated_audio",)
    pron = set_pron(mdb, [2, 3, 4, 5, 6])
    assert shaped_worker(cfg, mdb, SHAPES, fail_utt_ids=[6]).run(once=True) == 0
    assert {r["utt_id"]: r["error_kind"] for r in rows(mdb, "SELECT utt_id, error_kind FROM utt_failures")} == KINDS
    archived = {u: frow(mdb, u)["audio_path"] for u in (2, 5)}
    assert all(archived.values()) and all((root / p).is_file() for p in archived.values())
    assert {u: views(mdb)[u] for u in KINDS} == {u: ("need", True) for u in KINDS}
    before = {u: utt(mdb, u) for u in KINDS}
    used0 = rows(mdb, "SELECT COUNT(*) AS n FROM speaker_text_used")[0]["n"]

    rep = planner_of(cfg, mdb).tick()
    assert (rep.auto_retry_requested, rep.retry_requested, rep.retry_batches, rep.retry_utts, rep.retry_refused, rep.retry_pron_commas) == (2, 2, 1, 2, 0, 2)
    for u in (2, 5):
        f = frow(mdb, u)
        assert (f["retry_state"], f["requested_by"]) == ("queued", AUTO) and f["requested_at"] is not None and f["retry_utt_id"]
        o, n = utt(mdb, u), utt(mdb, retry_of(mdb, u))
        assert o == before[u] and n["pron"] == periods_to_commas(pron[u]) != pron[u]
        assert (n["speaker_id"], n["text_id"], n["text"], n["type"], n["n_syllables"], n["est"], n["bin_id"], n["source_id"]) == \
            (o["speaker_id"], o["text_id"], o["text"], o["type"], o["n_syllables"], o["est"], o["bin_id"], o["source_id"])
        assert views(mdb)[u] == ("running", False)
    for u in (3, 4, 6):
        f = frow(mdb, u)
        assert (f["retry_state"], f["requested_by"], f["requested_at"], f["retry_utt_id"]) == ("none", None, None, None)
        assert views(mdb)[u] == ("need", True)
    assert rows(mdb, "SELECT COUNT(*) AS n FROM speaker_text_used")[0]["n"] == used0

    assert make_worker(cfg, mdb).run(once=True) == 0
    for u in (2, 5):
        assert utt(mdb, retry_of(mdb, u))["status"] == "synthesized"
        assert (frow(mdb, u)["retry_state"], frow(mdb, u)["audio_path"]) == ("done", None)
        assert not (root / archived[u]).exists()                                   # 재시도 성공 → 실패 소리 정리(바꾸지 않은 현재 방식)
    assert all((root / frow(mdb, u)["audio_path"]).is_file() for u in (3, 4))      # 요청 안 한 무음·끝 폭주 소리는 남는다(들을 수 있다)
    rep = planner_of(cfg, mdb).tick()
    assert (rep.auto_retry_requested, rep.retry_requested, rep.retry_batches) == (0, 0, 0)
    assert dup_pairs(mdb) == []
    assert_reuse_consistent(mdb)
    assert ledger_ok(mdb) == []
    inv = e2e_smoke.check_invariants(mdb, root, cfg, partial=True, expect_failed=5, expect_retried=2)
    assert all(v[0] for k, v in inv.items() if k not in ("3_files_equal_db", "12_retry_loop_closed")), inv   # ③ 은 보관 폴더(무음·끝 폭주 소리)까지 센다
    assert stored_files(root) == {r["filepath"] for r in rows(mdb, "SELECT filepath FROM utterances WHERE status='synthesized'")}
    assert inv["12_retry_loop_closed"][0], inv["12_retry_loop_closed"]


def test_delay_sec_waits_after_failed_at(tmp_path, mdb):
    """delay_sec=60: 실패 확정 뒤 60 s 가 안 지난 행은 요청하지 않는다(소리를 들을 시간) — 59 s 전 실패는 그대로 · 61 s 전 실패는 그 tick 에 요청·재시도."""
    _path, cfg, _root = setup(tmp_path, mdb, n_batches=1, n_utts=4, **auto_over(delay_sec=60))
    assert shaped_worker(cfg, mdb, {2: "trunc"}).run(once=True) == 0
    rep = planner_of(cfg, mdb).tick()
    assert (rep.auto_retry_requested, rep.retry_requested) == (0, 0) and frow(mdb, 2)["retry_state"] == "none"
    run(mdb, "UPDATE utt_failures SET failed_at=NOW() - INTERVAL 59 SECOND WHERE utt_id=2")
    assert planner_of(cfg, mdb).tick().auto_retry_requested == 0 and frow(mdb, 2)["retry_state"] == "none"
    run(mdb, "UPDATE utt_failures SET failed_at=NOW() - INTERVAL 61 SECOND WHERE utt_id=2")
    rep = planner_of(cfg, mdb).tick()
    assert (rep.auto_retry_requested, rep.retry_utts) == (1, 1)
    assert (frow(mdb, 2)["retry_state"], frow(mdb, 2)["requested_by"]) == ("queued", AUTO)


def test_only_configured_kinds_are_requested(tmp_path, mdb):
    """기본(뒤 잘림만)에서 다른 분류는 하나도 요청하지 않는다 — 같은 행의 분류를 ERROR_KINDS 의 다른 값으로 바꿔 가며 tick. kinds 에 무음을 넣으면 무음도 요청한다."""
    _path, cfg, _root = setup(tmp_path, mdb, n_batches=1, n_utts=4)
    assert shaped_worker(cfg, mdb, {2: "trunc"}).run(once=True) == 0
    for kind in failures.ERROR_KINDS:
        if kind == "truncated_audio":
            continue
        run(mdb, "UPDATE utt_failures SET error_kind=%s WHERE utt_id=2", (kind,))
        assert planner_of(cfg, mdb).tick().auto_retry_requested == 0, kind
        assert frow(mdb, 2)["retry_state"] == "none", kind
    run(mdb, "UPDATE utt_failures SET error_kind='silent_audio' WHERE utt_id=2")
    cfg2 = cfg_with(tmp_path, "silent", **auto_over(kinds=["silent_audio", "truncated_audio"]))
    rep = planner_of(cfg2, mdb).tick()
    assert (rep.auto_retry_requested, rep.retry_utts) == (1, 1)
    assert (frow(mdb, 2)["retry_state"], frow(mdb, 2)["requested_by"]) == ("queued", "auto:silent_audio")


def test_closed_reopened_linked_requested_and_other_infra_rows_are_not_requested(tmp_path, mdb):
    """뒤 잘림 실패 6건을 여러 상태로 두고 tick 한 번: 요청하는 것은 이어진 행 없는 failed_again(요청 가능 조건 그대로) **하나뿐**.
    「재시도 불가」 닫힘 · 「재열기: 」 행(none 이어도 — 사람이 한 번 연 사슬) · retry_utt_id 가 있는 행 · 다른 인프라 행은 요청하지 않고,
    이미 사람이 요청한 행은 요청자를 덮지 않고 한 번만 처리한다."""
    _path, cfg, _root = setup(tmp_path, mdb, n_batches=1, n_utts=8, **auto_over())
    assert shaped_worker(cfg, mdb, {u: "trunc" for u in range(2, 8)}).run(once=True) == 0
    err = frow(mdb, 2)["error"]
    run(mdb, "UPDATE utt_failures SET retry_state='failed_again', error=%s WHERE utt_id=2",
        (failures.REFUSE_PREFIX + "반복 실패(truncated_audio)" + failures.ORIGIN_SEP + err,))
    run(mdb, "UPDATE utt_failures SET error=%s WHERE utt_id=3", (failures.REOPEN_PREFIX + "반복 실패(truncated_audio)" + failures.ORIGIN_SEP + err,))
    run(mdb, "UPDATE utt_failures SET retry_utt_id=7 WHERE utt_id=4")
    run(mdb, "UPDATE utt_failures SET retry_state='failed_again' WHERE utt_id=5")
    assert failures.request_retry(mdb, utt_ids=[6], requested_by="사람")["updated"] == 1
    run(mdb, "UPDATE utt_failures SET infra_id='other-infra' WHERE utt_id=7")
    before = {u: frow(mdb, u) for u in (2, 3, 4, 7)}
    rep = planner_of(cfg, mdb).tick()
    assert (rep.auto_retry_requested, rep.retry_requested, rep.retry_utts, rep.retry_refused) == (1, 2, 2, 0)
    assert (frow(mdb, 5)["retry_state"], frow(mdb, 5)["requested_by"]) == ("queued", AUTO)
    assert (frow(mdb, 6)["retry_state"], frow(mdb, 6)["requested_by"]) == ("queued", "사람")
    assert {u: frow(mdb, u) for u in (2, 3, 4, 7)} == before
    assert len({retry_of(mdb, 5), retry_of(mdb, 6)}) == 2
    assert planner_of(cfg, mdb).tick().auto_retry_requested == 0


@pytest.mark.parametrize("max_repeats", [3, 2])
def test_auto_chain_stops_at_max_repeats(tmp_path, mdb, max_repeats):
    """같은 문장이 매번 잘려도 자동 요청 사슬은 반복 실패 상한에서 닫힌다: 실패 1·…·max_repeats−1 번째는 자동 요청 → 재시도,
    max_repeats 번째 실패도 자동 요청되지만 planner 가 「재시도 불가: 반복 실패(truncated_audio)」로 닫고 그 뒤로는 tick 을 더 돌려도 요청·배치 0.
    사슬의 실패 행 수 = max_repeats(넘지 않는다) · 모든 행의 요청자 = auto · 닫힌 행은 모니터 「재시도 불가」. 쉼표 치환을 이미 받은 사슬이라 다시 열기 도구도 고르지 않는다."""
    _path, cfg, _root = setup(tmp_path, mdb, n_batches=1, n_utts=4, **auto_over(), synth_worker__audio_reject={**vars(RJ), "max_repeats": max_repeats})
    set_pron(mdb, [2])
    assert shaped_worker(cfg, mdb, {2: "trunc"}).run(once=True) == 0
    cur, reps = 2, []
    for _ in range(max_repeats + 3):
        rep = planner_of(cfg, mdb).tick()
        reps.append((rep.auto_retry_requested, rep.retry_batches, rep.retry_refused))
        if rep.retry_batches:
            cur = int(retry_of(mdb, cur))
            assert shaped_worker(cfg, mdb, {cur: "trunc"}).run(once=True) == 0
    assert reps == [(1, 1, 0)] * (max_repeats - 1) + [(1, 0, 1)] + [(0, 0, 0)] * 3
    ch = chain(mdb, cur)
    assert len(ch) == max_repeats and ch[-1][0] == cur and {k for _u, k in ch} == {"truncated_audio"}
    assert {frow(mdb, u)["requested_by"] for u, _k in ch} == {AUTO}
    f = frow(mdb, cur)
    assert (f["retry_state"], f["retry_utt_id"]) == ("failed_again", None)
    assert f["error"].startswith(failures.REFUSE_PREFIX + "반복 실패(truncated_audio)" + failures.ORIGIN_SEP + "truncated audio:")
    assert views(mdb)[cur] == ("refused", False)
    assert failures.reopen_closed(mdb)["reopenable"] == 0


# ---------------------------------------------------------------- 경합 · 다른 요청자


def test_human_and_auto_request_same_row_only_once(tmp_path, mdb):
    """사람 요청과 자동 요청이 같은 행에 겹쳐도 한 번만 requested 가 된다(조건이 곧 UPDATE 의 WHERE).
    (1) 사람이 먼저: 요청자는 사람 그대로 · 자동 0 · 재시도 1 (2) 자동이 먼저: 사람 요청은 0행(matched 0)
    (3) 동시: 사람의 UPDATE 가 그 행을 잠근 채 커밋 전 → 자동 UPDATE 가 그 행 잠금을 기다린다(LOCK WAIT 확인) → 사람 커밋 뒤 자동은 그 행을 건너뛰고
    다른 잘림 행만 올린다. 그 행의 재시도 발화는 하나, 요청자는 사람."""
    _path, cfg, _root = setup(tmp_path, mdb, n_batches=1, n_utts=8)
    assert shaped_worker(cfg, mdb, {u: "trunc" for u in (2, 3, 4, 5)}).run(once=True) == 0
    run(mdb, "UPDATE utt_failures SET failed_at=NOW() - INTERVAL 1 HOUR")
    cfg_wait = cfg_with(tmp_path, "wait", **auto_over(delay_sec=7200))           # 실패 뒤 2 h 가 지나야 자동 요청하는 planner — (1)·(2) 에서 자동 요청 시점을 고른다

    assert failures.request_retry(mdb, utt_ids=[2], requested_by="사람")["updated"] == 1          # (1)
    run(mdb, "UPDATE utt_failures SET failed_at=NOW() - INTERVAL 3 HOUR WHERE utt_id=2")         # 자동 요청 대상 시각이 됐어도 사람이 먼저 바꾼 행이다
    rep = planner_of(cfg_wait, mdb).tick()
    assert (rep.auto_retry_requested, rep.retry_requested, rep.retry_utts) == (0, 1, 1)
    assert (frow(mdb, 2)["retry_state"], frow(mdb, 2)["requested_by"]) == ("queued", "사람")
    run(mdb, "UPDATE utt_failures SET failed_at=NOW() - INTERVAL 3 HOUR WHERE utt_id=3")
    rep = planner_of(cfg_wait, mdb).tick()                                                       # (2) 3 만 자동(지연 2 h 지남)
    assert (rep.auto_retry_requested, rep.retry_requested, rep.retry_utts) == (1, 1, 1)
    assert (frow(mdb, 2)["requested_by"], frow(mdb, 3)["requested_by"]) == ("사람", AUTO)
    r = failures.request_retry(mdb, utt_ids=[3], requested_by="사람2")
    assert (r["matched"], r["updated"]) == (0, 0) and frow(mdb, 3)["requested_by"] == AUTO

    held, release = threading.Event(), threading.Event()                                         # (3) utt 4 를 사람이, 5 는 아무도
    human_sql = ("UPDATE utt_failures SET retry_state='requested', requested_at=NOW(), requested_by=%s WHERE utt_id=%s AND "
                 + failures.REQUESTABLE_SQL)

    def human(cur):
        cur.execute(human_sql, ("사람3", 4, failures.REFUSED_LIKE))
        assert cur.rowcount == 1
        held.set()
        release.wait(60)

    th = threading.Thread(target=lambda: mdb.call_with_retry(human))
    th.start()
    assert held.wait(10)
    out: dict = {}
    tp = threading.Thread(target=lambda: out.setdefault("rep", planner_of(cfg, mdb).tick()))
    try:
        tp.start()
        waited = False
        for _ in range(100):
            if rows(mdb, "SELECT COUNT(*) AS n FROM information_schema.innodb_trx WHERE trx_state='LOCK WAIT'")[0]["n"]:
                waited = True
                break
            time.sleep(0.1)
        assert waited, "자동 UPDATE 가 사람이 잠근 행을 기다리지 않았다 — 경합이 재현되지 않았다"
    finally:
        release.set()
        th.join(30)
    tp.join(60)
    rep = out["rep"]
    assert (rep.auto_retry_requested, rep.retry_requested, rep.retry_utts, rep.retry_refused) == (1, 2, 2, 0)
    assert (frow(mdb, 4)["retry_state"], frow(mdb, 4)["requested_by"]) == ("queued", "사람3")
    assert (frow(mdb, 5)["retry_state"], frow(mdb, 5)["requested_by"]) == ("queued", AUTO)
    assert rows(mdb, "SELECT COUNT(*) AS n FROM utterances u JOIN utt_failures f ON f.retry_utt_id=u.utt_id WHERE f.utt_id=4")[0]["n"] == 1
    assert dup_pairs(mdb) == []


def test_mark_bad_audio_requested_rows_are_processed_once(tmp_path, mdb, monkeypatch):
    """`mark_bad_audio` 가 `requested`(요청자 mark_bad_audio)로 만든 기존분은 자동 요청이 건드리지 않고(이미 requested) planner 가 한 번만 처리한다 —
    요청자 그대로 · 행마다 재시도 발화 하나 · 자동 0. 작업자가 합성한 뒤에는 더 요청할 것이 없다."""
    path, cfg, _root = old_scenario(tmp_path, mdb, monkeypatch, n_batches=2)
    assert mark_cli(path, "--confirm") == 0
    marked = {int(r["utt_id"]): r["error_kind"] for r in rows(mdb, "SELECT utt_id, error_kind FROM utt_failures WHERE retry_state='requested'")}
    assert "truncated_audio" in marked.values() and {r["requested_by"] for r in rows(mdb, "SELECT requested_by FROM utt_failures")} == {"mark_bad_audio"}
    rep = planner_of(cfg, mdb).tick()
    assert (rep.auto_retry_requested, rep.retry_requested, rep.retry_utts, rep.retry_refused) == (0, len(marked), len(marked), 0)
    assert {r["requested_by"] for r in rows(mdb, "SELECT requested_by FROM utt_failures")} == {"mark_bad_audio"}
    for u in marked:
        assert rows(mdb, "SELECT COUNT(*) AS n FROM utterances u JOIN utt_failures f ON f.retry_utt_id=u.utt_id WHERE f.utt_id=%s", (u,))[0]["n"] == 1
    assert make_worker(cfg, mdb).run(once=True) == 0
    rep = planner_of(cfg, mdb).tick()
    assert (rep.auto_retry_requested, rep.retry_requested) == (0, 0)
    assert dup_pairs(mdb) == []
    assert ledger_ok(mdb) == []


# ---------------------------------------------------------------- 끔 · 옛 config · dry-run · tick 당 상한


def test_kinds_empty_is_the_old_behaviour(tmp_path, mdb, monkeypatch):
    """kinds: [] 이면 이전 동작 — 뒤 잘림 실패도 none 으로 남고(사람이 눌러야 재시도) 자동 요청 함수는 부르지도 않는다. 사람이 요청하면 보통처럼 재시도된다."""
    _path, cfg, _root = setup(tmp_path, mdb, n_batches=1, n_utts=4, **auto_over(kinds=[]))
    assert shaped_worker(cfg, mdb, {2: "trunc"}).run(once=True) == 0

    def boom(*a, **k):
        raise AssertionError("kinds 가 비었는데 자동 요청을 불렀다")

    monkeypatch.setattr(failures, "auto_request", boom)
    rep = planner_of(cfg, mdb).tick()
    assert (rep.auto_retry_requested, rep.retry_requested, rep.retry_batches) == (0, 0, 0)
    assert (frow(mdb, 2)["retry_state"], frow(mdb, 2)["requested_by"]) == ("none", None) and views(mdb)[2] == ("need", True)
    assert failures.request_retry(mdb, utt_ids=[2], requested_by="사람")["updated"] == 1
    rep = planner_of(cfg, mdb).tick()
    assert (rep.retry_requested, rep.retry_utts, rep.retry_pron_commas) == (1, 1, 0)   # pron 없음(옛 데이터 꼴) — 치환 0
    assert frow(mdb, 2)["requested_by"] == "사람"


def test_config_without_auto_retry_section_turns_it_on(tmp_path, mdb):
    """auto_retry 절이 없는 옛 config 를 새 planner 가 읽으면 기본값(켜짐 — 뒤 잘림만, 지연 0)으로 돈다."""
    _path, _cfg, root = setup(tmp_path, mdb, n_batches=1, n_utts=4)
    d = mk_config_dict(root, INFRA)
    d["planner"].pop("auto_retry")
    _p, cfg = write_config(tmp_path / "old.yaml", d)
    assert cfg.planner.auto_retry == AutoRetryCfg()
    assert shaped_worker(cfg, mdb, {2: "trunc"}).run(once=True) == 0
    rep = planner_of(cfg, mdb).tick()
    assert (rep.auto_retry_requested, rep.retry_utts) == (1, 1) and frow(mdb, 2)["requested_by"] == AUTO


def test_dry_run_counts_without_writing(tmp_path, mdb):
    """planner --dry-run: 올릴 행 수만 센다(auto_retry_requested) — DB 는 그대로(none · 요청자 없음 · 배치 수 불변)."""
    _path, cfg, _root = setup(tmp_path, mdb, n_batches=1, n_utts=6, **auto_over())
    assert shaped_worker(cfg, mdb, {2: "trunc", 3: "trunc", 4: "silent"}).run(once=True) == 0
    db0 = snapshot(mdb)
    p = pl.Planner(cfg, mdb, pl.resolve_text_reader("lib.text.JsonlShardSource"), dry_run=True)
    rep = p.tick()
    assert (rep.auto_retry_requested, rep.retry_requested, rep.retry_batches) == (2, 0, 0)
    assert snapshot(mdb) == db0


def test_max_per_tick_takes_oldest_first_and_rest_next_tick(tmp_path, mdb):
    """max_per_tick=2: 잘림 3건 중 utt_id 가 작은 2건을 이번 tick 에, 나머지 1건은 다음 tick 에."""
    _path, cfg, _root = setup(tmp_path, mdb, n_batches=1, n_utts=8, **auto_over(max_per_tick=2))
    assert shaped_worker(cfg, mdb, {7: "trunc", 3: "trunc", 5: "trunc"}).run(once=True) == 0
    rep = planner_of(cfg, mdb).tick()
    assert (rep.auto_retry_requested, rep.retry_utts) == (2, 2)
    assert {u: frow(mdb, u)["retry_state"] for u in (3, 5, 7)} == {3: "queued", 5: "queued", 7: "none"}
    rep = planner_of(cfg, mdb).tick()
    assert (rep.auto_retry_requested, rep.retry_utts) == (1, 1) and frow(mdb, 7)["retry_state"] == "queued"
