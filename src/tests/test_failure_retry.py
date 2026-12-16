"""실패 탭 + 재시도 (스키마 v5 `utt_failures`) — KPI-FR-01~11. 가짜 TTS + 일회성 MySQL, 진입점(CLI main·서브프로세스) 포함.

계약: README.md · 계획서: README.md
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import uuid
from dataclasses import replace
from pathlib import Path

import pymysql
import pytest

from lib import db as dbmod
from lib import failures, repo
from lib.db import Db, apply_schema
from lib.errors import RetryStateChanged
from lib.tts.base import SpeakerRef
from scripts import apply_schema as apply_cli
from scripts import e2e_smoke, purge_trial, retry_failed
from tests.conftest import PROJECT, make_text
from tests.dbkit import SCHEMA, mk_config_dict, write_config, write_ref_audio, write_texts
from tests.test_planner import assert_reuse_consistent, db_setup, dup_pairs, text_ledger, unaccounted
from tests.test_synth_worker import INFRA, assert_consistent, make_worker, setup, spawn, wait_for
from tests.test_synth_worker import rows as _rows
from workflows import planner as pl
from workflows import synth_worker as sw


def rows(db, sql, args=()):
    """조회(list — 비교하기 쉽게)."""
    return list(_rows(db, sql, args))


def new_planner(cfg, db):
    """DB 에 쓰는 planner(JSONL reader)."""
    return pl.Planner(cfg, db, pl.resolve_text_reader("lib.text.JsonlShardSource"))


def fails(db, where="1=1", args=()):
    """utt_failures 행(utt_id 순)."""
    return rows(db, f"SELECT * FROM utt_failures WHERE {where} ORDER BY utt_id", args)


def reopen(db, *utt_ids):
    """운영자가 재시도 불가로 닫힌 행을 손으로 되돌린 것을 흉내낸다(요청 조건 v1.1 — 불가 행은 CLI·모니터로는 다시 못 요청한다): none·retry_utt_id NULL·원래 에러 복원."""
    marks = ",".join(["%s"] * len(utt_ids))
    db.call_with_retry(lambda cur: cur.execute(
        f"UPDATE utt_failures SET retry_state='none', retry_utt_id=NULL, error=SUBSTRING_INDEX(error, %s, -1) WHERE utt_id IN ({marks})",
        (failures.ORIGIN_SEP, *utt_ids)))


def request(path, *extra):
    """CLI(scripts.retry_failed)로 재시도 요청 — 모니터 버튼과 같은 UPDATE. (exit code)"""
    return retry_failed.main(["--config", str(path), "--env-file", "none", *extra])


def first_batch_failed(tmp_path, mdb, fail=(3, 7), n_utts=12, **over):
    """화자 s1·s2 의 배치를 만들고 fail 발화가 실패하도록 한 번 돌린다. (path, cfg, root)."""
    path, cfg, root = setup(tmp_path, mdb, n_batches=1, n_utts=n_utts, **over)
    assert make_worker(cfg, mdb, fail_utt_ids=list(fail)).run(once=True) == 0
    return path, cfg, root


# ---------------------------------------------------------------- 분류 (KPI-FR-01)


@pytest.mark.parametrize("err,kind", [
    ("empty audio", "empty_audio"), ("빈 오디오", "empty_audio"), ("empty response", "empty_audio"),
    ("sample_rate 16000 != 24000", "sample_rate"),
    ("http: HTTPConnectionPool(host='x'): Read timed out. (read timeout=300)", "timeout"), ("tts: request timeout", "timeout"),
    ("oom: CUDA out of memory", "oom"), ("oom", "oom"),
    ("http 500: Internal Server Error", "server_error"), ("http: Connection refused", "server_error"),
    ("tts: boom", "server_error"), ("missing output", "server_error"),
    ("decode: bad header", "decode"), ("다채널 응답 (10, 2)", "decode"),
    ("fake failure", "other"), ("", "other"), (None, "other"),
])
def test_classify_error(err, kind):
    """KPI-FR-01: 어댑터·작업자가 내는 에러 문자열이 분류(필터용)로 떨어진다. timeout 은 http 접두보다 먼저 본다. 모르는 것은 other."""
    assert failures.classify_error(err) == kind
    assert kind in failures.ERROR_KINDS


# ---------------------------------------------------------------- 작업자: 실패 기록 (KPI-FR-01)


def test_worker_records_each_failure_in_the_same_transaction(tmp_path, mdb):
    """KPI-FR-01: 실패 N건 → utt_failures N행(필수 열 채움 · 분류 · 노드/GPU/작업자), 성공 발화는 행이 없다, retry_state='none'."""
    _, cfg, _root = first_batch_failed(tmp_path, mdb, fail=(3, 7))
    fr = fails(mdb)
    assert [r["utt_id"] for r in fr] == [3, 7]
    u = {r["utt_id"]: r for r in rows(mdb, "SELECT utt_id, batch_id, speaker_id, text_id, error, CAST(est_sec AS DOUBLE) AS est,"
                                           " n_syllables, token_cap FROM utterances WHERE status='failed'")}
    for r in fr:
        t = u[r["utt_id"]]
        assert (r["batch_id"], r["speaker_id"], r["text_id"], r["error"], r["n_syllables"], r["token_cap"]) == \
            (t["batch_id"], t["speaker_id"], t["text_id"], "fake failure", t["n_syllables"], t["token_cap"])
        assert r["est_sec"] == pytest.approx(t["est"], rel=1e-5) and r["error_kind"] == "other" and r["infra_id"] == INFRA
        assert (r["node"], r["gpu"], r["worker_id"]) == ("n", "0", f"{INFRA}/n/g0/p1/test")
        assert r["failed_at"] is not None and r["retry_state"] == "none" and r["retry_utt_id"] is None
        assert r["requested_at"] is None and r["requested_by"] is None
    assert rows(mdb, "SELECT COUNT(*) AS n FROM utt_failures")[0]["n"] == rows(mdb, "SELECT n_failed FROM batches")[0]["n_failed"] == 2
    inv = e2e_smoke.check_failure_invariants(mdb, expect_failed=2, expect_retried=0)
    assert all(v[0] for v in inv.values()), inv


def test_failure_rows_roll_back_with_the_commit(tmp_path, mdb, monkeypatch):
    """KPI-FR-01(원자성): 확정이 중간에 깨지면 utt_failures 행도 남지 않는다 — 성공·실패가 같은 트랜잭션이다."""
    _, cfg, root = setup(tmp_path, mdb, n_batches=1)
    w = make_worker(cfg, mdb, fail_utt_ids=[5])

    def boom(cur, *a, **k):
        raise RuntimeError("확정 도중 사고")

    monkeypatch.setattr(failures, "sync_retry_results", boom)   # record_failures 뒤, 배치 UPDATE 앞
    with pytest.raises(RuntimeError):
        w.run(max_batches=1)
    assert fails(mdb) == []
    assert rows(mdb, "SELECT COUNT(*) AS n FROM utterances WHERE status='failed'")[0]["n"] == 0
    assert rows(mdb, "SELECT status FROM batches")[0]["status"] == "synth_running"


def test_recording_is_idempotent_with_backfill(tmp_path, mdb):
    """이행 채우기와 작업자가 같은 행을 넣어도 충돌하지 않는다(ON DUPLICATE KEY — 먼저 들어간 행을 건드리지 않는다)."""
    first_batch_failed(tmp_path, mdb, fail=(3,))
    before = fails(mdb)
    mdb.call_with_retry(lambda cur: failures.record_failures(cur, [(3, "다른 에러")], "x", "9", "w"))
    assert fails(mdb) == before
    out = dbmod.backfill_failures(mdb)
    assert out["failed_found"] == 1 and out["utt_failures_rows"] == 1 and fails(mdb) == before


def test_worker_classifies_real_failure_shapes(tmp_path, mdb):
    """KPI-FR-01: 실제 실패 모양(빈 오디오·샘플레이트 불일치·디코딩)이 작업자를 거쳐 utt_failures.error_kind 로 분류돼 들어간다(가짜 백엔드의 「fake failure」 만으로는 other 하나뿐이라 분류를 못 본다)."""
    import numpy as np

    from lib.tts.base import SynthOutput
    _, cfg, _root = setup(tmp_path, mdb, n_batches=1)
    w = make_worker(cfg, mdb)
    real = w.adapter.synthesize

    def shaped(prompt, reqs, seed):
        outs = real(prompt, reqs, seed)
        bad = {2: SynthOutput(2, None, 24000, None, None),                                  # 빈 오디오 → "empty audio"
               4: SynthOutput(4, np.zeros(2400, np.float32), 16000, None, None),            # 24 kHz 아님 → "sample_rate 16000 != 24000"
               6: SynthOutput(6, None, 0, None, "decode: bad header")}
        return [bad.get(o.utt_id, o) for o in outs]

    w.adapter.synthesize = shaped
    assert w.run(once=True) == 0
    assert {r["utt_id"]: (r["error_kind"], r["error"]) for r in fails(mdb)} == {
        2: ("empty_audio", "empty audio"), 4: ("sample_rate", "sample_rate 16000 != 24000"), 6: ("decode", "decode: bad header")}


def test_timestamps_are_kst_and_infra_id_is_filled(tmp_path, mdb):
    """모니터와 같은 시각 기준: 앱 DB 세션은 time_zone='+09:00'(lib.db.INIT_SQL)이라 failed_at·requested_at 은 NOW() = KST 다(서버 기본 UTC 와 9 시간 차).
    모니터가 UPDATE 에 `AND infra_id IN (…)` 을 붙이므로 infra_id 도 채워져 있어야 한다."""
    path, cfg, _ = first_batch_failed(tmp_path, mdb, fail=(3,))
    assert request(path, "--utt-id", "3") == 0
    r = fails(mdb)[0]
    sess = rows(mdb, "SELECT @@session.time_zone AS tz, NOW() AS kst, UTC_TIMESTAMP() AS utc")[0]
    assert sess["tz"] == "+09:00" and r["infra_id"] == INFRA
    for col in ("failed_at", "requested_at"):
        assert abs((sess["kst"] - r[col]).total_seconds()) < 120, col                   # 같은 세션 기준(KST) 과 몇 초 차
        assert abs((r[col] - sess["utc"]).total_seconds() - 9 * 3600) < 120, col        # UTC 기준 값이 아니다(+9 h)


# ---------------------------------------------------------------- 재시도 한 바퀴 (KPI-FR-02·03)


def test_retry_round_trip_via_entrypoints(tmp_path, mdb):
    """KPI-FR-02: 실패 주입 → 요청(CLI) → planner 재배치 → 작업자 성공 → done. 재시도 발화는 같은 화자·text_id·문장·구간, 원래 발화는 failed 그대로."""
    path, cfg, root = first_batch_failed(tmp_path, mdb, fail=(3, 7))
    assert request(path, "--utt-id", "3", "7", "--requested-by", "시험자") == 0
    fr = fails(mdb)
    assert [(r["retry_state"], r["requested_by"]) for r in fr] == [("requested", "시험자")] * 2 and all(r["requested_at"] for r in fr)
    rep = new_planner(cfg, mdb).tick()
    assert (rep.retry_requested, rep.retry_batches, rep.retry_utts, rep.retry_refused) == (2, 1, 2, 0)
    fr = fails(mdb)
    assert [r["retry_state"] for r in fr] == ["queued", "queued"] and all(r["retry_utt_id"] and r["retry_utt_id"] > 12 for r in fr)
    assert rows(mdb, "SELECT COUNT(*) AS n FROM batches WHERE status='pending'")[0]["n"] == 1
    assert make_worker(cfg, mdb).run(once=True) == 0
    fr = fails(mdb)
    assert [r["retry_state"] for r in fr] == ["done", "done"]
    orig = {r["utt_id"]: r for r in rows(mdb, "SELECT * FROM utterances WHERE utt_id IN (3, 7)")}
    for r in fr:
        new = rows(mdb, "SELECT * FROM utterances WHERE utt_id=%s", (r["retry_utt_id"],))[0]
        o = orig[r["utt_id"]]
        assert new["status"] == "synthesized" and new["filepath"] and (root / new["filepath"]).is_file()
        assert (new["speaker_id"], new["text_id"], new["text"], new["n_syllables"], new["type"], new["bin_id"]) == \
            (o["speaker_id"], o["text_id"], o["text"], o["n_syllables"], o["type"], o["bin_id"])
        assert new["est_sec"] == o["est_sec"] and o["status"] == "failed" and o["filepath"] is None   # 원래 행은 이력으로 남는다
    inv = e2e_smoke.check_invariants(mdb, root, cfg, partial=True, expect_failed=2, expect_retried=2)
    assert all(v[0] for v in inv.values()), inv
    assert rows(mdb, "SELECT status FROM batches GROUP BY status") == [{"status": "synthesized"}]   # 재시도 배치도 정상 배치와 같이 닫힘


def test_retry_inherits_pron_and_source_id(tmp_path, mdb):
    """v5 열(발음열 연결): 재시도 발화는 원래 발화의 pron·source_id 를 그대로 물려받는다 — text 만 복사하면 재시도분이 pron NULL 로 text 를 읽는 조용한 오류가 난다. 원래 NULL 이면 NULL."""
    path, cfg, _ = first_batch_failed(tmp_path, mdb, fail=(3, 7))
    mdb.call_with_retry(lambda cur: cur.execute("UPDATE utterances SET pron='가나다-발음열', source_id='src-A' WHERE utt_id=3"))   # 7 은 NULL 그대로
    assert request(path, "--utt-id", "3", "7") == 0
    new_planner(cfg, mdb).tick()
    fr = {r["utt_id"]: r["retry_utt_id"] for r in fails(mdb)}
    got = {u: rows(mdb, "SELECT pron, source_id, text FROM utterances WHERE utt_id=%s", (n,))[0] for u, n in fr.items()}
    assert (got[3]["pron"], got[3]["source_id"]) == ("가나다-발음열", "src-A")
    assert (got[7]["pron"], got[7]["source_id"]) == (None, None)
    assert got[3]["text"] == rows(mdb, "SELECT text FROM utterances WHERE utt_id=3")[0]["text"]


def test_exhausted_speaker_can_still_be_retried(tmp_path, mdb):
    """소진된 화자(받은 텍스트를 다 읽음)도 재시도할 수 있다 — 재시도는 새 텍스트가 필요 없다. 소진은 정상 배정만 멈춘다."""
    path, cfg, _ = first_batch_failed(tmp_path, mdb, fail=(3,))
    repo.register_text_shard(mdb, INFRA, str(write_texts(tmp_path / "t.jsonl", 12)), 12)
    mdb.call_with_retry(lambda cur: cur.execute("INSERT INTO speaker_keys (speaker_id, exh_lines) VALUES ('s1', 12) ON DUPLICATE KEY UPDATE exh_lines=12"))
    assert rows(mdb, "SELECT COUNT(*) AS n FROM speaker_keys WHERE exh_lines=12")[0]["n"] == 1   # s1 은 소진 표시
    assert request(path, "--utt-id", "3") == 0
    assert new_planner(cfg, mdb).tick().retry_utts == 1


def test_retry_failing_again_gets_its_own_row_and_that_row_can_be_requested(tmp_path, mdb):
    """KPI-FR-03: 재시도 발화가 또 실패하면 원래 행 failed_again(retry_utt_id 유지 — 요청 불가) + 새 발화에 새 실패 행(none). 다시 하려면 새 행을 요청하고, 이번엔 성공하면 새 행이 done."""
    path, cfg, root = first_batch_failed(tmp_path, mdb, fail=(3,))
    assert request(path, "--utt-id", "3") == 0
    new_planner(cfg, mdb).tick()
    y = fails(mdb, "utt_id=3")[0]["retry_utt_id"]
    assert make_worker(cfg, mdb, fail_utt_ids=[y]).run(once=True) == 0           # 재시도 발화도 실패시킨다
    x, ry = fails(mdb, "utt_id=3")[0], fails(mdb, "utt_id=%s", (y,))[0]
    assert x["retry_state"] == "failed_again" and x["retry_utt_id"] == y
    assert ry["retry_state"] == "none" and (ry["speaker_id"], ry["text_id"]) == (x["speaker_id"], x["text_id"]) and ry["batch_id"] != x["batch_id"]
    inv = e2e_smoke.check_failure_invariants(mdb, expect_failed=2, expect_retried=0)
    assert all(v[0] for v in inv.values()), inv
    assert request(path, "--utt-id", "3") == 0                                  # 이미 재시도 발화(y)가 있는 failed_again 은 거부(v1.1) — 다시 하려면 y 의 실패 행
    assert fails(mdb, "utt_id=3")[0]["retry_state"] == "failed_again"
    assert request(path, "--utt-id", str(y)) == 0                               # 새 행(none) → requested
    assert fails(mdb, "utt_id=%s", (y,))[0]["retry_state"] == "requested"
    new_planner(cfg, mdb).tick()
    z = fails(mdb, "utt_id=%s", (y,))[0]["retry_utt_id"]
    assert z not in (None, y)
    assert make_worker(cfg, mdb).run(once=True) == 0
    assert fails(mdb, "utt_id=%s", (y,))[0]["retry_state"] == "done"
    assert (rows(mdb, "SELECT status FROM utterances WHERE utt_id=%s", (z,))[0]["status"]) == "synthesized"
    assert dup_pairs(mdb) == []                                                 # 실패 발화 둘 + 합성 성공 하나 — 실패가 아닌 발화는 쌍당 하나


def test_request_only_touches_requestable_states(tmp_path, mdb):
    """계약 §3-1: none·failed_again 만 요청된다. requested·queued·done 은 건드리지 않는다. --error-kind 와 --utt-id 는 같은 UPDATE 이고 dry-run 은 세기만 한다."""
    path, cfg, _ = first_batch_failed(tmp_path, mdb, fail=(3, 7))
    mdb.call_with_retry(lambda cur: cur.execute("UPDATE utt_failures SET retry_state='done' WHERE utt_id=7"))
    assert request(path, "--error-kind", "other", "--dry-run") == 0
    assert [r["retry_state"] for r in fails(mdb)] == ["none", "done"]            # dry-run 은 안 바꾼다
    assert request(path, "--error-kind", "other") == 0
    assert [r["retry_state"] for r in fails(mdb)] == ["requested", "done"]       # done 은 그대로
    t = fails(mdb, "utt_id=3")[0]["requested_at"]
    assert request(path, "--utt-id", "3", "7", "--requested-by", "다른이") == 0   # 이미 requested/done — 둘 다 못 바꾼다
    assert [(r["retry_state"], r["requested_by"] == "다른이") for r in fails(mdb)] == [("requested", False), ("done", False)]
    assert fails(mdb, "utt_id=3")[0]["requested_at"] == t
    with pytest.raises(SystemExit):                                              # 둘 다 주거나 하나도 안 주면 인자 오류
        request(path)
    with pytest.raises(ValueError):
        failures.request_retry(mdb, [3], ["other"])


def test_request_cli_reports_missing_table_as_exit_4(tmp_path, fresh_db):
    """이행 전 DB(v4 — utt_failures 없음)에서는 exit 4 로 안내한다."""
    path, _ = db_setup(tmp_path, fresh_db)
    fresh_db.call_with_retry(lambda cur: cur.execute("DROP TABLE utt_failures"))
    assert request(path, "--utt-id", "1") == retry_failed.EXIT_SCHEMA == 4


def test_request_cli_json_output(tmp_path, mdb, capsys):
    """CLI 는 JSON 한 줄"""

    path, _cfg, _ = first_batch_failed(tmp_path, mdb, fail=(3, 7))
    assert request(path, "--utt-id", "3", "7", "999") == 0
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["matched"] == out["updated"] == 2 and out["utt_ids"] == [3, 7] and out["requested_by"].startswith("cli:")


# ---------------------------------------------------------------- planner: 재시도 불가·묶음 (KPI-FR-04)


def test_retry_refusals_close_as_failed_again_with_reason(tmp_path, mdb):
    """KPI-FR-04: 화자 비활성·원본 발화 없음·문장 비었음 → failed_again + 「재시도 불가: <사유> | 원래: <원래 에러>」, 배치는 만들지 않는다. 사유가 거듭 덧붙지 않는다."""
    path, cfg, _ = first_batch_failed(tmp_path, mdb, fail=(1, 2, 3, 4))
    mdb.call_with_retry(lambda cur: (cur.execute("UPDATE speakers SET active=0 WHERE speaker_id='s1'"),
                                     cur.execute("DELETE FROM utterances WHERE utt_id=2"),
                                     cur.execute("UPDATE utterances SET text='  ' WHERE utt_id=3")))
    # 4건 모두 화자 s1 의 발화라 첫 라운드의 사유는 전부 「비활성」 — 사유별로는 아래에서 화자를 되살린 뒤 본다
    assert request(path, "--utt-id", "1", "2", "3", "4") == 0
    rep = new_planner(cfg, mdb).tick()
    assert (rep.retry_requested, rep.retry_refused, rep.retry_batches) == (4, 4, 0)
    for r in fails(mdb):
        assert r["retry_state"] == "failed_again" and r["retry_utt_id"] is None
        assert r["error"].startswith(failures.REFUSE_PREFIX + "화자 s1 비활성") and r["error"].endswith(failures.ORIGIN_SEP + "fake failure")
    assert rows(mdb, "SELECT COUNT(*) AS n FROM batches WHERE status='pending'")[0]["n"] == 0
    # 사유별: 화자를 되살리고 다시 요청 → 이번에는 원본 없음·문장 빔·(정상)
    mdb.call_with_retry(lambda cur: cur.execute("UPDATE speakers SET active=1 WHERE speaker_id='s1'"))
    assert request(path, "--utt-id", "1", "2", "3", "4") == 0                    # 불가로 닫힌 행은 다시 요청되지 않는다(v1.1)
    assert [r["retry_state"] for r in fails(mdb)] == ["failed_again"] * 4
    reopen(mdb, 1, 2, 3, 4)
    assert request(path, "--utt-id", "1", "2", "3", "4") == 0
    rep = new_planner(cfg, mdb).tick()
    assert (rep.retry_requested, rep.retry_refused, rep.retry_utts) == (4, 2, 2)
    by = {r["utt_id"]: r for r in fails(mdb)}
    assert by[2]["error"] == failures.REFUSE_PREFIX + "원본 발화 없음(정리됨)" + failures.ORIGIN_SEP + "fake failure"      # 거듭 덧붙지 않고 사유만 바뀐다
    assert by[3]["error"] == failures.REFUSE_PREFIX + "문장이 비었다" + failures.ORIGIN_SEP + "fake failure"
    assert by[1]["retry_state"] == by[4]["retry_state"] == "queued"
    mdb.call_with_retry(lambda cur: cur.execute("DELETE FROM speakers WHERE speaker_id='s1'"))      # 화자 정보 없음
    mdb.call_with_retry(lambda cur: cur.execute("UPDATE utt_failures SET retry_state='requested' WHERE utt_id=2"))
    new_planner(cfg, mdb).tick()
    assert fails(mdb, "utt_id=2")[0]["error"].startswith(failures.REFUSE_PREFIX + "화자 s1 정보 없음")


def test_same_sentence_is_never_retried_twice(tmp_path, mdb):
    """KPI-FR-04: 같은 (화자, text_id) 의 다른 실패 행이 이미 합성(done)됐거나 재시도 진행 중(queued)이거나 같은 tick 에서 먼저 요청됐으면 거절한다 — 합성된 문장이 둘이 되지 않는다."""
    path, cfg, _ = first_batch_failed(tmp_path, mdb, fail=(3,))
    assert request(path, "--utt-id", "3") == 0
    new_planner(cfg, mdb).tick()
    y = fails(mdb, "utt_id=3")[0]["retry_utt_id"]
    assert make_worker(cfg, mdb, fail_utt_ids=[y]).run(once=True) == 0            # X(3)=failed_again, Y=none
    # (a) X 와 Y 를 한꺼번에 요청 — 먼저 요청된(utt_id 순) X 가 이기고 Y 는 겹침으로 거절
    assert request(path, "--utt-id", "3") == 0                                     # X 는 이미 재시도 발화(y)가 있어 CLI 로는 거부(v1.1) — 같은 tick 겹침은 직접 requested 로 만들어 본다
    assert fails(mdb, "utt_id=3")[0]["retry_state"] == "failed_again"
    mdb.call_with_retry(lambda cur: cur.execute("UPDATE utt_failures SET retry_state='requested', requested_at=NOW() WHERE utt_id IN (3, %s)", (y,)))
    rep = new_planner(cfg, mdb).tick()
    assert (rep.retry_utts, rep.retry_refused) == (1, 1)
    assert fails(mdb, "utt_id=%s", (y,))[0]["error"].startswith(failures.REFUSE_PREFIX + "같은 문장의 다른 재시도 요청과 겹침")
    z = fails(mdb, "utt_id=3")[0]["retry_utt_id"]
    # (b) 진행 중(X queued)인 문장의 다른 행을 요청 — 거절
    reopen(mdb, y)
    assert request(path, "--utt-id", str(y)) == 0
    new_planner(cfg, mdb).tick()
    assert "재시도가 진행 중" in fails(mdb, "utt_id=%s", (y,))[0]["error"]
    # (c) 합성에 성공한 뒤(X done)에는 같은 문장의 남은 행도 거절
    assert make_worker(cfg, mdb).run(once=True) == 0
    assert fails(mdb, "utt_id=3")[0]["retry_state"] == "done"
    reopen(mdb, y)
    assert request(path, "--utt-id", str(y)) == 0
    new_planner(cfg, mdb).tick()
    assert "같은 문장이 이미 합성됨(utt 3 의 재시도)" in fails(mdb, "utt_id=%s", (y,))[0]["error"]
    ok = rows(mdb, "SELECT COUNT(*) AS n FROM utterances WHERE speaker_id=%s AND text_id=%s AND status='synthesized'",
              (fails(mdb, "utt_id=3")[0]["speaker_id"], fails(mdb, "utt_id=3")[0]["text_id"]))[0]["n"]
    assert ok == 1 and z is not None


def test_retry_batches_group_by_speaker_and_type(tmp_path, mdb):
    """재시도 배치는 (화자, type) 별로 묶인다(시운전·일반 텍스트가 한 배치에 섞이면 purge_trial 이 거부한다). 배치의 모든 발화는 한 화자·한 type."""
    root = tmp_path / "store"
    root.mkdir()
    path, cfg = write_config(tmp_path / "config.yaml", mk_config_dict(root, INFRA))
    for s in ("s1", "s2"):
        repo.register_speaker(mdb, INFRA, SpeakerRef(s, str(write_ref_audio(tmp_path / f"{s}.flac")), "참조."), cfg.planner.length_bins)
    for spk, off in (("s1", 0), ("s2", 100)):
        items = tuple(repo.PlannedUtt(f"t{off + j}", make_text(18), "trial" if j % 2 else "news", 18, 3.0) for j in range(6))
        repo.insert_planned_batch(mdb, repo.BatchPlan(INFRA, spk, 1, items), cfg.config_version)
    assert make_worker(cfg, mdb, fail_utt_ids=list(range(1, 13))).run(once=True) == 0
    assert request(path, "--error-kind", "other") == 0
    rep = new_planner(cfg, mdb).tick()
    assert (rep.retry_utts, rep.retry_batches) == (12, 4)                         # 2 화자 × 2 type
    for r in rows(mdb, "SELECT COUNT(DISTINCT speaker_id) AS s, COUNT(DISTINCT type) AS t, COUNT(*) AS n FROM utterances"
                       " WHERE utt_id > 12 GROUP BY batch_id"):
        assert (r["s"], r["t"], r["n"]) == (1, 1, 3)


def test_retry_batches_split_by_target_audio_sec(tmp_path, mdb):
    """한 (화자, type) 의 요청이 많으면 batch_target_audio_sec 에 닿을 때마다 배치를 나눈다(배치 하나가 끝없이 커지지 않는다)."""
    path, cfg, _ = first_batch_failed(tmp_path, mdb, fail=tuple(range(1, 13)), n_utts=12)   # 12 건 × est 3 s
    cfg = replace(cfg, planner=replace(cfg.planner, batch_target_audio_sec=9))
    assert request(path, "--error-kind", "other") == 0
    rep = new_planner(cfg, mdb).tick()
    assert rep.retry_utts == 12 and rep.retry_batches == 4
    assert sorted(r["n_utts"] for r in rows(mdb, "SELECT n_utts FROM batches WHERE first_utt_id > 12")) == [3, 3, 3, 3]


def test_retry_per_tick_limit_leaves_rest_for_next_tick(tmp_path, mdb, monkeypatch):
    """한 tick 에 RETRY_PER_TICK 건까지만 — 나머지는 requested 로 남아 다음 tick 에 처리된다."""
    path, cfg, _ = first_batch_failed(tmp_path, mdb, fail=tuple(range(1, 7)), n_utts=6)
    monkeypatch.setattr(pl, "RETRY_PER_TICK", 4)
    assert request(path, "--error-kind", "other") == 0
    p = new_planner(cfg, mdb)
    assert p.tick().retry_utts == 4
    assert [r["retry_state"] for r in fails(mdb)].count("requested") == 2
    assert p.tick().retry_utts == 2
    assert {r["retry_state"] for r in fails(mdb)} == {"queued"}


def test_dry_run_planner_plans_retries_without_writing(tmp_path, mdb):
    """planner --dry-run 은 재시도 계획을 미리 보여 주되(dry_plans) 아무것도 쓰지 않는다 — requested 그대로, 배치 0."""
    path, cfg, _ = first_batch_failed(tmp_path, mdb, fail=(3,))
    assert request(path, "--utt-id", "3") == 0
    p = pl.Planner(cfg, mdb, pl.resolve_text_reader("lib.text.JsonlShardSource"), dry_run=True)
    rep = p.tick()
    assert rep.retry_utts == 1 and [pl_.items[0].text_id for pl_ in p.dry_plans][:1] == [fails(mdb)[0]["text_id"]]
    assert fails(mdb)[0]["retry_state"] == "requested" and rows(mdb, "SELECT COUNT(*) AS n FROM batches")[0]["n"] == 1


# ---------------------------------------------------------------- 장부·중복 불변식 (KPI-FR-05)


def test_retry_keeps_text_ledger_and_duplicate_invariant(tmp_path, mdb):
    """KPI-FR-05: planner 로 만든 배치에 실패를 섞고 재시도해도 텍스트 장부(버림 0)·읽은 기록·텍스트 커서가 그대로다 — 재시도는 텍스트를 소비하지 않고 (화자, text_id) 키를 이어받는다.
    실패가 아닌 발화 기준 (화자, text_id) 중복 0, 읽은 기록 = 서로 다른 쌍 수."""
    path, cfg = db_setup(tmp_path, mdb, n_spk=3, n_lines=200)
    p = new_planner(cfg, mdb)
    p.tick()
    ids = [r["utt_id"] for r in rows(mdb, "SELECT utt_id FROM utterances ORDER BY utt_id")]
    fail = ids[2::11][:6]
    assert len(fail) == 6
    assert make_worker(cfg, mdb, fail_utt_ids=fail).run(once=True) == 0
    assert [r["utt_id"] for r in fails(mdb)] == fail
    _cur0, _tot, st0 = text_ledger(mdb)
    used0 = rows(mdb, "SELECT COUNT(*) AS n FROM speaker_text_used")[0]["n"]
    assert unaccounted(mdb) == 0
    assert request(path, "--error-kind", "other") == 0
    rep = p.tick()
    assert rep.retry_utts == 6 and rep.retry_refused == 0
    _cur1, _tot, st1 = text_ledger(mdb)
    assert unaccounted(mdb) == 0
    # 재시도 배치는 텍스트를 소비하지 않는다: 그 tick 이 정상 배정을 더 했더라도(부족분 때문에) 늘어난 배정·읽은 기록은 새 텍스트 줄 수뿐이고 재시도 6건은 거기 없다
    new_utts = rows(mdb, "SELECT COUNT(*) AS n FROM utterances WHERE utt_id > %s", (ids[-1],))[0]["n"]
    used1 = rows(mdb, "SELECT COUNT(*) AS n FROM speaker_text_used")[0]["n"]
    assert st1["a"] - st0["a"] == new_utts - 6 and used1 - used0 == new_utts - 6
    assert make_worker(cfg, mdb).run(once=True) == 0
    assert {r["retry_state"] for r in fails(mdb)} == {"done"}
    assert unaccounted(mdb) == 0 and dup_pairs(mdb) == []
    assert_reuse_consistent(mdb)


def test_retry_planned_time_counts_in_the_same_tick_deficit(tmp_path, mdb):
    """재시도 배치의 예정 시간이 **같은 tick 의 부족분 계산에 먼저** 반영된다 — 실패로 모자란 시간을 재시도가 채우므로 정상 배정이 같은 시간을 또 채우지 않는다.
    (순서를 뒤집으면 정상 배정이 그만큼 더 만들어져 합성량이 목표를 넘는다.)"""
    path, cfg = db_setup(tmp_path, mdb, n_spk=1, n_lines=200)
    p = new_planner(cfg, mdb)
    p.tick()
    ids = [r["utt_id"] for r in rows(mdb, "SELECT utt_id FROM utterances ORDER BY utt_id")]
    fail = ids[1::3]
    assert len(fail) >= 6
    assert make_worker(cfg, mdb, fail_utt_ids=fail).run(once=True) == 0              # 실패 → 합성 시간이 그만큼 모자라다
    assert request(path, "--error-kind", "other") == 0
    rep = p.tick()
    assert rep.retry_utts == len(fail) and rep.created == 0                                   # 부족분은 재시도 예정 시간이 이미 채웠다 — 정상 배정 0
    quota = cfg.planner.target_hours_per_speaker * 3600
    credit = rows(mdb, "SELECT SUM(synth_sec + planned_sec) AS c FROM agg_speaker_bin")[0]["c"]
    assert quota <= credit < quota + cfg.planner.batch_target_audio_sec


def test_retry_batch_adds_planned_sec_and_closes_it(tmp_path, mdb):
    """재시도 배치도 정상 배치처럼 agg_speaker_bin.planned_sec 를 올리고(같은 tick 의 부족분 계산에 반영) 확정에서 내린다 — 합성 성공분은 synth_sec 로 간다."""
    path, cfg, root = first_batch_failed(tmp_path, mdb, fail=(3, 7))
    s0 = rows(mdb, "SELECT SUM(synth_sec) AS s FROM agg_speaker_bin")[0]["s"]
    assert request(path, "--utt-id", "3", "7") == 0
    new_planner(cfg, mdb).tick()
    est = rows(mdb, "SELECT SUM(est_sec) AS e FROM utterances WHERE utt_id IN (3, 7)")[0]["e"]
    assert rows(mdb, "SELECT SUM(planned_sec) AS p FROM agg_speaker_bin")[0]["p"] == pytest.approx(est, rel=1e-5)
    assert make_worker(cfg, mdb).run(once=True) == 0
    assert rows(mdb, "SELECT SUM(planned_sec) AS p FROM agg_speaker_bin")[0]["p"] == pytest.approx(0, abs=1e-6)
    assert rows(mdb, "SELECT SUM(synth_sec) AS s FROM agg_speaker_bin")[0]["s"] > s0
    inv = e2e_smoke.check_invariants(mdb, root, cfg, partial=True)
    assert all(v[0] for v in inv.values()), inv


# ---------------------------------------------------------------- 원자성·중단 (KPI-FR-06)


def test_retry_batch_insert_is_atomic(tmp_path, mdb, monkeypatch):
    """KPI-FR-06: 재시도 배치 삽입이 도중에 깨지면 배치·발화·planned_sec·queued 가 전부 롤백되고 행은 requested 로 남아 다음 tick 에 정상 처리된다."""
    path, cfg, _ = first_batch_failed(tmp_path, mdb, fail=(3, 7))
    assert request(path, "--utt-id", "3", "7") == 0
    snap = rows(mdb, "SELECT (SELECT COUNT(*) FROM batches) AS b, (SELECT COUNT(*) FROM utterances) AS u, (SELECT next_id FROM id_alloc) AS i,"
                     " (SELECT SUM(planned_sec) FROM agg_speaker_bin) AS p")[0]
    real = repo._insert_batch_rows

    def broken(cur, *a, **k):
        real(cur, *a, **k)
        raise RuntimeError("삽입 도중 사고")

    monkeypatch.setattr(repo, "_insert_batch_rows", broken)
    with pytest.raises(RuntimeError):
        new_planner(cfg, mdb).tick()
    assert rows(mdb, "SELECT (SELECT COUNT(*) FROM batches) AS b, (SELECT COUNT(*) FROM utterances) AS u, (SELECT next_id FROM id_alloc) AS i,"
                     " (SELECT SUM(planned_sec) FROM agg_speaker_bin) AS p")[0] == snap
    assert {r["retry_state"] for r in fails(mdb)} == {"requested"} and all(r["retry_utt_id"] is None for r in fails(mdb))
    monkeypatch.setattr(repo, "_insert_batch_rows", real)   # undo() 는 fixture 의 환경변수까지 되돌리므로 이것만 복원한다
    assert new_planner(cfg, mdb).tick().retry_utts == 2
    assert {r["retry_state"] for r in fails(mdb)} == {"queued"}


def test_retry_batch_refuses_when_state_changed_underneath(tmp_path, mdb):
    """원래 행이 그 사이 requested 가 아니게 되면(다른 경로가 닫음) RetryStateChanged — 삽입 전체 롤백."""
    _, cfg, _ = first_batch_failed(tmp_path, mdb, fail=(3, 7))
    mdb.call_with_retry(lambda cur: cur.execute("UPDATE utt_failures SET retry_state='requested' WHERE utt_id=3"))   # 7 은 none
    items = tuple(repo.PlannedUtt(r["text_id"], "가나다라.", None, 4, 0.7, 1) for r in fails(mdb))
    with pytest.raises(RetryStateChanged):
        repo.insert_retry_batch(mdb, repo.BatchPlan(INFRA, "s1", 1, items), [3, 7], cfg.config_version)
    assert rows(mdb, "SELECT COUNT(*) AS n FROM batches")[0]["n"] == 1
    with pytest.raises(ValueError):
        repo.insert_retry_batch(mdb, repo.BatchPlan(INFRA, "s1", 1, items), [3], cfg.config_version)          # 수 불일치
    with pytest.raises(ValueError):
        repo.insert_retry_batch(mdb, repo.BatchPlan(INFRA, "s1", 1, items, advances=((1, 2),)), [3, 7], cfg.config_version)   # 커서를 건드리는 계획 금지


def test_retry_survives_worker_sigkill_without_duplicates(tmp_path, mdb):
    """KPI-FR-06: 재시도 배치를 합성하던 작업자가 SIGKILL 로 죽어도 회수 → 재합성으로 끝까지 닫힌다 — 장부 어긋남 0, 같은 문장이 둘 합성되지 않는다."""
    after = 2
    path, cfg, root = setup(tmp_path, mdb, n_batches=1, n_utts=16, planner__reclaim_after_sec=after,
                            tts__backend_options={"fake": {"rate": 6.0, "delay_sec_per_utt": 0.15}})
    fail = list(range(1, 9))
    assert make_worker(cfg, mdb, fail_utt_ids=fail).run(once=True) == 0
    assert request(path, "--error-kind", "other") == 0
    new_planner(cfg, mdb).tick()
    assert {r["retry_state"] for r in fails(mdb)} == {"queued"}
    p = spawn(path)
    try:
        assert wait_for(mdb, "SELECT COUNT(*) AS n FROM batches WHERE status='synth_running'")
        time.sleep(0.3)
        p.kill()
        p.wait(timeout=10)
    finally:
        if p.poll() is None:
            p.kill()
    assert {r["retry_state"] for r in fails(mdb)} == {"queued"}                 # 확정 전이라 그대로 — 일부만 done 이 되는 어긋남 없음
    t0 = time.monotonic()
    rep = repo.ReclaimReport()
    while not rep.requeued and time.monotonic() - t0 < after + cfg.planner.tick_sec + 3:
        rep = repo.reclaim_stale(mdb, INFRA, after, cfg.planner.max_attempts)
        time.sleep(0.2)
    assert len(rep.requeued) == 1
    p2 = spawn(path, "--once")
    assert p2.wait(timeout=90) == 0
    assert {r["retry_state"] for r in fails(mdb)} == {"done"} and len(fails(mdb)) == 8
    assert dup_pairs(mdb) == []
    inv = e2e_smoke.check_invariants(mdb, root, cfg, partial=True, expect_failed=8, expect_retried=8)
    assert all(v[0] for v in inv.values()), inv
    from lib.storage import janitor
    assert len(janitor(root, set(), 0, dry_run=False)) <= 1
    assert_consistent(mdb, root)


def test_failed_retry_batch_closes_queued_rows(tmp_path, mdb):
    """재시도 배치가 통째로 실패하면(fail_batch · 회수 소진) 원래 행은 failed_again + 사유(retry_utt_id 유지)로 닫히고, 그 재시도 발화들은 보통 실패처럼
    새 utt_failures 행(none · utterances failed)을 갖는다 — 「또 실패」 와 같은 모양이라 다시 요청할 수 있다(RN-06)."""
    path, cfg, _ = first_batch_failed(tmp_path, mdb, fail=(3, 7))
    assert request(path, "--utt-id", "3", "7") == 0
    new_planner(cfg, mdb).tick()
    b = repo.claim_batch(mdb, INFRA, "pending", "synth_running", repo.WorkerInfo("w", INFRA, "synth", "n"))
    assert repo.fail_batch(mdb, b, "speaker s1 없음")
    orig = {r["utt_id"]: r for r in fails(mdb, "utt_id IN (3, 7)")}
    for r in orig.values():
        assert r["retry_state"] == "failed_again" and r["error"].startswith(failures.REFUSE_PREFIX + "재시도 배치 실패(speaker s1 없음)")
        assert r["error"].endswith(failures.ORIGIN_SEP + "fake failure") and r["retry_utt_id"] is not None
    assert request(path, "--utt-id", "3", "7") == 0 and [r["retry_state"] for r in fails(mdb, "utt_id IN (3, 7)")] == ["failed_again"] * 2
    new_ids = sorted(r["retry_utt_id"] for r in orig.values())
    nf = fails(mdb, f"utt_id IN ({new_ids[0]}, {new_ids[1]})")
    assert [r["utt_id"] for r in nf] == new_ids and all(r["retry_state"] == "none" and r["retry_utt_id"] is None for r in nf)
    for r in nf:
        assert r["error"] == "speaker s1 없음" and r["error_kind"] == "other" and r["batch_id"] == b.batch_id and r["worker_id"] == "w"
        assert (rows(mdb, "SELECT status, error FROM utterances WHERE utt_id=%s", (r["utt_id"],))[0]["status"]) == "failed"
    inv = e2e_smoke.check_failure_invariants(mdb)
    assert all(v[0] for v in inv.values()), inv
    # 새 행은 다시 요청된다 — 회수 소진 경로로 한 번 더
    assert request(path, "--utt-id", str(new_ids[0])) == 0 and fails(mdb, f"utt_id={new_ids[0]}")[0]["retry_state"] == "requested"
    new_planner(cfg, mdb).tick()
    b2 = repo.claim_batch(mdb, INFRA, "pending", "synth_running", repo.WorkerInfo("w", INFRA, "synth", "n"))
    mdb.call_with_retry(lambda cur: cur.execute("UPDATE batches SET heartbeat_at=NOW() - INTERVAL 1 HOUR, attempt=%s WHERE batch_id=%s",
                                                (cfg.planner.max_attempts, b2.batch_id)))
    assert repo.reclaim_stale(mdb, INFRA, 60, cfg.planner.max_attempts).failed == [b2.batch_id]
    f0 = fails(mdb, f"utt_id={new_ids[0]}")[0]
    assert f0["retry_state"] == "failed_again" and "reclaim: max attempts" in f0["error"] and f0["retry_utt_id"] is not None
    again = fails(mdb, "utt_id=%s", (f0["retry_utt_id"],))[0]
    assert again["retry_state"] == "none" and again["error"] == "reclaim: max attempts"
    inv = e2e_smoke.check_failure_invariants(mdb)
    assert all(v[0] for v in inv.values()), inv


# ---------------------------------------------------------------- 이행 v4 → v5 (KPI-FR-07)


def to_v4(db):
    """v4 판 DB 흉내: utt_failures 표 없음 · v5 열 없음 · schema_version 4. (실패 발화·배치 행은 그대로 — 옛 작업자가 남긴 것)"""
    db.call_with_retry(lambda cur: (cur.execute("DROP TABLE utt_failures"),
                                    cur.execute("ALTER TABLE utterances DROP COLUMN pron, DROP COLUMN source_id"),
                                    cur.execute("ALTER TABLE text_shards DROP COLUMN source_id"),
                                    cur.execute("UPDATE schema_meta SET v='4' WHERE k='schema_version'")))


def cols(db, table):
    """표의 열 이름 목록(순서대로)."""
    return [r["c"] for r in rows(db, "SELECT COLUMN_NAME AS c FROM information_schema.COLUMNS WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME=%s"
                                      " ORDER BY ORDINAL_POSITION", (table,))]


def test_migration_v4_to_v5_backfills_existing_failures(tmp_path, fresh_db):
    """KPI-FR-07: v4 → v5 — utt_failures 생성 + 기존 failed 발화 채우기(분류·노드·작업자·failed_at) + pron/source_id 열(INSTANT) + 버전 5. dry-run 은 안 바꾼다. 멱등.
    채운 행은 작업자가 쓴 행과 같은 모양이다(같은 분류기)."""
    db = fresh_db
    _, cfg, _root = first_batch_failed(tmp_path, db, fail=(3, 7))
    db.call_with_retry(lambda cur: cur.execute("UPDATE utterances SET error='empty audio' WHERE utt_id=7"))   # 다른 분류의 옛 실패
    db.call_with_retry(lambda cur: cur.execute("UPDATE utt_failures SET error='empty audio', error_kind='empty_audio' WHERE utt_id=7"))
    want = fails(db)
    batches_row = rows(db, "SELECT node, gpu_index, worker_id FROM batches")[0]
    utt_cols = cols(db, "utterances")
    to_v4(db)
    assert "pron" not in cols(db, "utterances")
    pending = dbmod.migrate_schema(db, dry_run=True)
    assert {"utt_failures", "utterances.pron", "utterances.source_id", "text_shards.source_id", "schema_version:8"} <= set(pending)
    assert rows(db, "SELECT v FROM schema_meta")[0]["v"] == "4" and "pron" not in cols(db, "utterances")   # dry-run: 안 바꾼다
    n = apply_schema(db, SCHEMA)
    assert n > 0 and rows(db, "SELECT v FROM schema_meta")[0]["v"] == "8"
    assert dbmod.migrate_schema(db, dry_run=True) == []
    got = fails(db)
    assert [(r["utt_id"], r["batch_id"], r["speaker_id"], r["text_id"], r["error"], r["error_kind"], r["est_sec"], r["n_syllables"], r["token_cap"],
             r["retry_state"]) for r in got] == [(r["utt_id"], r["batch_id"], r["speaker_id"], r["text_id"], r["error"], r["error_kind"], r["est_sec"],
                                                  r["n_syllables"], r["token_cap"], "none") for r in want]
    assert all((r["node"], r["gpu"], r["worker_id"]) == (batches_row["node"], batches_row["gpu_index"], batches_row["worker_id"]) for r in got)
    assert all(r["failed_at"] is not None and r["infra_id"] == INFRA for r in got) and [r["error_kind"] for r in got] == ["other", "empty_audio"]
    assert cols(db, "utterances") == utt_cols and cols(db, "text_shards")[-1] == "source_id"       # 새 DB 의 열 순서와 같다(끝에 추가)
    assert apply_schema(db, SCHEMA) > 0 and fails(db) == got                                      # 멱등
    led = dbmod.failure_ledger(db)
    assert led["failed_utterances"] == led["utt_failures_rows"] == 2 and led["missing"] == 0 and led["by_error_kind"] == {"other": 1, "empty_audio": 1}


def test_migration_v3_to_v5_runs_both_backfills(tmp_path, fresh_db):
    """v3 에서 올라오면 v4 채우기(읽은 기록)와 v5 채우기(실패 행)를 둘 다 한다."""
    db = fresh_db
    first_batch_failed(tmp_path, db, fail=(3,))
    to_v4(db)
    db.call_with_retry(lambda cur: (cur.execute("DELETE FROM speaker_text_used"), cur.execute("DELETE FROM speaker_keys"),
                                    cur.execute("UPDATE schema_meta SET v='3' WHERE k='schema_version'")))
    apply_schema(db, SCHEMA)
    assert rows(db, "SELECT v FROM schema_meta")[0]["v"] == "8"
    assert rows(db, "SELECT COUNT(*) AS n FROM speaker_text_used")[0]["n"] == 12 and len(fails(db)) == 1


def test_v4_to_v5_does_not_rescan_read_records(tmp_path, fresh_db, monkeypatch):
    """v4 → v5 는 읽은 기록(speaker_text_used) 채우기를 다시 하지 않는다(5억 행 규모의 비싼 재훑기 방지)."""
    db = fresh_db
    first_batch_failed(tmp_path, db, fail=(3,))
    to_v4(db)
    called = []
    monkeypatch.setattr(dbmod, "backfill_reuse", lambda *a, **k: called.append(1))
    apply_schema(db, SCHEMA)
    assert called == [] and len(fails(db)) == 1


def test_apply_schema_cli_guard_ledger_and_reconcile(tmp_path, fresh_db, capsys):
    """KPI-FR-07: planner 잠금을 쥐고 있으면 이행을 거부(exit 5, 아무것도 안 바꿈) · 정지 후에는 이행하고 대조표를 낸다 · 옛 작업자가 이행 중에 남긴 실패는 --reconcile 이 메운다(멱등)."""
    db = fresh_db
    path, cfg, _root = setup(tmp_path, db, n_batches=1)
    creds = db.creds
    assert make_worker(cfg, db, fail_utt_ids=[3]).run(once=True) == 0
    to_v4(db)
    holder = Db(creds, 1, 5)
    try:
        assert holder.advisory_lock(f"synth_planner:{INFRA}")
        assert apply_cli.main(["--config", str(path), "--env-file", "none"]) == apply_cli.EXIT_PLANNER_ACTIVE == 5
        assert rows(db, "SELECT v FROM schema_meta")[0]["v"] == "4" and "utt_failures" not in {r["TABLE_NAME"] for r in rows(
            db, "SELECT TABLE_NAME FROM information_schema.TABLES WHERE TABLE_SCHEMA=DATABASE()")}
        assert apply_cli.main(["--config", str(path), "--env-file", "none", "--dry-run"]) == 0       # dry-run 은 잠금과 무관
    finally:
        holder.close()
    capsys.readouterr()
    assert apply_cli.main(["--config", str(path), "--env-file", "none"]) == 0
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["pending_after"] == [] and "utt_failures" in out["migrated"]
    assert out["failure_ledger"]["failed_utterances"] == out["failure_ledger"]["utt_failures_rows"] == 1 and out["failure_ledger"]["missing"] == 0
    # 이행 뒤 옛 작업자가 확정한 실패(utt_failures 를 모른다)를 흉내: 행을 지운다
    db.call_with_retry(lambda cur: cur.execute("DELETE FROM utt_failures"))
    assert dbmod.failure_ledger(db)["missing"] == 1
    assert apply_cli.main(["--config", str(path), "--env-file", "none", "--reconcile"]) == 0
    rec = json.loads(capsys.readouterr().out.strip().splitlines()[-1])["reconcile"]
    assert rec["ledger"]["missing"] == 0 and rec["ledger"]["utt_failures_rows"] == 1
    assert apply_cli.main(["--config", str(path), "--env-file", "none"]) == 0                        # 이미 최신이면 잠금과 무관하게 통과(바꿀 것 없음)


def test_reconcile_closes_queued_rows_finished_by_an_old_worker(tmp_path, mdb):
    """옛 작업자(sync_retry_results 를 모름)가 재시도 발화를 확정해 queued 로 남은 행을 reconcile 이 done/failed_again 으로 닫는다."""
    path, cfg, _ = first_batch_failed(tmp_path, mdb, fail=(3, 7))
    assert request(path, "--utt-id", "3", "7") == 0
    new_planner(cfg, mdb).tick()
    y7 = fails(mdb, "utt_id=7")[0]["retry_utt_id"]
    assert make_worker(cfg, mdb, fail_utt_ids=[y7]).run(once=True) == 0
    mdb.call_with_retry(lambda cur: cur.execute("UPDATE utt_failures SET retry_state='queued' WHERE retry_utt_id IS NOT NULL"))   # 옛 작업자는 닫지 않았다
    out = dbmod.reconcile_failures(mdb)
    assert out["queued_closed"] == 2
    assert {r["utt_id"]: r["retry_state"] for r in fails(mdb, "utt_id IN (3, 7)")} == {3: "done", 7: "failed_again"}
    assert dbmod.reconcile_failures(mdb)["queued_closed"] == 0


def test_worker_and_planner_refuse_unmigrated_schema(tmp_path, fresh_db):
    """KPI-FR-07: schema_version<5 DB 에서 작업자는 시작하지 않고(exit 2, 재제출 금지) planner 는 exit 4 — 실패 확정이 매번 깨지는 것을 막는다."""
    path, cfg, _root = setup(tmp_path, fresh_db, n_batches=1)
    to_v4(fresh_db)
    assert sw.main(["--config", str(path), "--env-file", "none", "--once"]) == sw.EXIT_CONFIG == 2
    assert rows(fresh_db, "SELECT status FROM batches") == [{"status": "pending"}]
    assert pl.main(["--config", str(path), "--once", "--env-file", "none"]) == pl.EXIT_SCHEMA == 4
    apply_schema(fresh_db, SCHEMA)
    assert sw.main(["--config", str(path), "--env-file", "none", "--once"]) == 0
    assert rows(fresh_db, "SELECT status FROM batches") == [{"status": "synthesized"}]


def test_v5_columns_are_added_with_algorithm_instant(tmp_path, fresh_db, monkeypatch):
    """5억 행 파티션 표(utterances)에는 ALGORITHM=INSTANT 를 명시한 ALTER 가 나간다 — 복사가 필요하면 조용히 수억 행을 다시 쓰지 않고 오류로 멈추게(실행된 SQL 로 확인)."""
    to_v4(fresh_db)
    seen = []
    orig = Db.call_with_retry

    def spy(self, fn):
        def wrapped(cur):
            class Spy:
                def __getattr__(self, n):
                    return getattr(cur, n)

                def execute(self, q, *a):
                    seen.append(q)
                    return cur.execute(q, *a)
            return fn(Spy())
        return orig(self, wrapped)

    monkeypatch.setattr(Db, "call_with_retry", spy)
    assert {"utterances.pron", "utterances.source_id", "text_shards.source_id"} <= set(dbmod.migrate_schema(fresh_db))
    monkeypatch.setattr(Db, "call_with_retry", orig)
    alters = [q for q in seen if q.startswith("ALTER TABLE")]
    assert len(alters) == 2 and all(q.endswith("ALGORITHM=INSTANT") for q in alters), alters
    assert any("ALTER TABLE utterances ADD COLUMN pron TEXT NULL, ADD COLUMN source_id VARCHAR(64) NULL" in q for q in alters)


def test_v5_columns_are_additive_for_old_code(tmp_path, mdb):
    """pron/source_id 는 NULL 허용 추가 열이라 옛 코드(열 목록을 명시한 INSERT/SELECT)는 그대로 돈다 — 작업자 한 바퀴가 값을 건드리지 않는다. 이행은 ALGORITHM=INSTANT."""
    first_batch_failed(tmp_path, mdb, fail=(3,))
    r = rows(mdb, "SELECT COUNT(*) AS n, SUM(pron IS NULL) AS p, SUM(source_id IS NULL) AS s FROM utterances")[0]
    assert r["n"] == 12 and r["p"] == 12 and r["s"] == 12
    assert dict(dbmod.V5_COLUMNS)["utterances"] == (("pron", "TEXT NULL"), ("source_id", "VARCHAR(64) NULL"))
    src = Path(dbmod.__file__).read_text(encoding="utf-8")
    assert "ALGORITHM=INSTANT" in src      # 5억 행 파티션 표 — 복사가 필요하면 조용히 다시 쓰지 않고 오류로 멈추게 명시한다


# ---------------------------------------------------------------- 계정 권한 SQL (KPI-FR-08)


def test_monitor_retry_account_grants_are_column_scoped(mdb):
    """KPI-FR-08: schema/grants_synth_mon_retry.sql 의 계정(synth_mon_retry)은 utt_failures 를 읽고 세 열(retry_state·requested_at·requested_by)만 바꿀 수 있다.
    다른 열 UPDATE·INSERT·DELETE·다른 표 SELECT 는 거부된다. 계약 §3-1 UPDATE 가 이 계정으로 그대로 돈다."""
    creds = mdb.creds
    root = Db(replace(creds, database="mysql"), 1, 5)
    pw = "pw" + uuid.uuid4().hex[:12]
    sql = (PROJECT / "schema" / "grants_synth_mon_retry.sql").read_text(encoding="utf-8")
    stmts = dbmod.split_sql(sql.replace("<DB_NAME>", creds.database).replace("<PASSWORD>", pw))
    assert len(stmts) == 3 and stmts[0].startswith("CREATE USER") and sum(s_.startswith("GRANT") for s_ in stmts) == 2
    mdb.call_with_retry(lambda cur: cur.execute(
        "INSERT INTO utt_failures (utt_id, infra_id, batch_id, speaker_id, text_id, error, error_kind, est_sec, n_syllables, failed_at)"
        " VALUES (1, 'i', 1, 's', 't', 'e', 'other', 1, 1, NOW())"))
    acct = None
    try:
        for st in stmts:
            root.call_with_retry(lambda cur, st=st: cur.execute(st))
        acct = Db(replace(creds, user="synth_mon_retry", password=pw), 1, 5)
        assert rows(acct, "SELECT utt_id FROM utt_failures") == [{"utt_id": 1}]
        acct.call_with_retry(lambda cur: cur.execute(
            "UPDATE utt_failures SET retry_state='requested', requested_at=NOW(), requested_by=%s"
            " WHERE utt_id IN (1) AND retry_state IN ('none','failed_again')", ("x",)))
        assert rows(mdb, "SELECT retry_state, requested_by FROM utt_failures")[0] == {"retry_state": "requested", "requested_by": "x"}
        for bad in ("UPDATE utt_failures SET error='x' WHERE utt_id=1", "UPDATE utt_failures SET retry_utt_id=9 WHERE utt_id=1",
                    "UPDATE utt_failures SET retry_state='done', error_kind='x' WHERE utt_id=1", "DELETE FROM utt_failures WHERE utt_id=1",
                    "INSERT INTO utt_failures (utt_id, infra_id, batch_id, speaker_id, text_id, error_kind, est_sec, n_syllables, failed_at)"
                    " VALUES (2, 'i', 1, 's', 't', 'o', 1, 1, NOW())", "SELECT utt_id FROM utterances", "UPDATE batches SET attempt=9",
                    "SELECT * FROM speakers"):
            with pytest.raises(pymysql.MySQLError) as ei:
                acct.call_with_retry(lambda cur, b=bad: cur.execute(b))
            assert ei.value.args[0] in (1142, 1143, 1044, 1045), (bad, ei.value)
        assert rows(mdb, "SELECT error, retry_utt_id FROM utt_failures")[0] == {"error": "e", "retry_utt_id": None}   # 거부된 쓰기는 아무것도 안 바꿨다
    finally:
        if acct is not None:
            acct.close()
        root.call_with_retry(lambda cur: cur.execute("DROP USER IF EXISTS 'synth_mon_retry'@'%'"))
        root.close()


# ---------------------------------------------------------------- 정리 도구 (KPI-FR-09)


def test_purge_trial_removes_failure_rows_with_their_utterances(tmp_path, mdb):
    """KPI-FR-09: 시운전 정리가 지우는 발화의 utt_failures(실패 행·재시도로 이어진 행)도 같은 트랜잭션에서 함께 지운다. 일반 텍스트의 실패 행은 남는다. dry-run 은 건수만."""
    root = tmp_path / "store"
    root.mkdir()
    path, cfg = write_config(tmp_path / "config.yaml", mk_config_dict(root, INFRA))
    for s in ("s1", "s2"):
        repo.register_speaker(mdb, INFRA, SpeakerRef(s, str(write_ref_audio(tmp_path / f"{s}.flac")), "참조."), cfg.planner.length_bins)
    for spk, typ, off in (("s1", "trial_news", 0), ("s2", "news", 100)):
        items = tuple(repo.PlannedUtt(f"t{off + j}", make_text(18), typ, 18, 3.0) for j in range(6))
        repo.insert_planned_batch(mdb, repo.BatchPlan(INFRA, spk, 1, items), cfg.config_version)
    assert make_worker(cfg, mdb, fail_utt_ids=[2, 4, 8, 10]).run(once=True) == 0
    mdb.call_with_retry(lambda cur: cur.execute("UPDATE workers SET state='stopped'"))
    assert request(path, "--utt-id", "2", "4") == 0
    new_planner(cfg, mdb).tick()                                      # 시운전 2건의 재시도 배치(시운전 type 승계)
    assert make_worker(cfg, mdb, fail_utt_ids=[]).run(once=True) == 0
    mdb.call_with_retry(lambda cur: cur.execute("UPDATE workers SET state='stopped'"))
    assert {r["utt_id"]: r["retry_state"] for r in fails(mdb)} == {2: "done", 4: "done", 8: "none", 10: "none"}
    plan = purge_trial.run_plan(mdb.creds, INFRA, "trial", str(root), 180.0, 5.0)
    assert plan.blockers == [] and plan.failure_rows == 2             # 시운전 발화 6 + 재시도 2 중 실패한 것 = utt 2, 4
    assert purge_trial.to_dict(plan)["utt_failures_rows"] == 2 and "실패 행(utt_failures) 2행" in purge_trial.render(plan, "DRY-RUN")
    assert len(fails(mdb)) == 4                                       # dry-run 은 안 지운다
    code, res = purge_trial.confirm(mdb.creds, plan, 5.0)
    assert code == 0 and res["db"]["utt_failures"] == 2, res
    assert [r["utt_id"] for r in fails(mdb)] == [8, 10]               # 일반 텍스트(news)의 실패 행은 남는다
    assert rows(mdb, "SELECT COUNT(*) AS n FROM utterances WHERE type='trial_news'")[0]["n"] == 0
    assert purge_trial.run_plan(mdb.creds, INFRA, "trial", str(root), 180.0, 5.0).empty


def test_purge_trial_refuses_dangling_retry_link(tmp_path, mdb):
    """지우지 않는 실패 행이 지울 발화를 재시도 발화로 가리키면 거부한다(존재하지 않는 발화를 가리키게 되므로)."""
    root = tmp_path / "store"
    root.mkdir()
    path, cfg = write_config(tmp_path / "config.yaml", mk_config_dict(root, INFRA))
    repo.register_speaker(mdb, INFRA, SpeakerRef("s1", str(write_ref_audio(tmp_path / "s1.flac")), "참조."), cfg.planner.length_bins)
    for typ, off in (("trial_x", 0), ("news", 100)):
        items = tuple(repo.PlannedUtt(f"t{off + j}", make_text(18), typ, 18, 3.0) for j in range(3))
        repo.insert_planned_batch(mdb, repo.BatchPlan(INFRA, "s1", 1, items), cfg.config_version)
    assert make_worker(cfg, mdb, fail_utt_ids=[4]).run(once=True) == 0                  # news 의 실패 행 utt 4
    mdb.call_with_retry(lambda cur: (cur.execute("UPDATE utt_failures SET retry_state='queued', retry_utt_id=1 WHERE utt_id=4"),
                                     cur.execute("UPDATE workers SET state='stopped'")))   # 사람이 만든 비정상 연결: news 실패 → 시운전 발화
    plan = purge_trial.run_plan(mdb.creds, INFRA, "trial", str(root), 180.0, 5.0)
    assert any("재시도 발화로 가리킨다" in b for b in plan.blockers)


def test_failure_invariants_flag_violations(tmp_path, mdb):
    """e2e 불변식 ⑪⑫ 의 음성 대조: 일부러 틀린 DB 에서는 위반이 잡힌다(통과만 보면 「무조건 통과」 와 구분이 안 된다)."""
    path, cfg, _ = first_batch_failed(tmp_path, mdb, fail=(3, 7))
    ok = e2e_smoke.check_failure_invariants(mdb, expect_failed=2, expect_retried=0)
    assert ok["11_every_failure_recorded"][0] and ok["12_retry_loop_closed"][0]
    mdb.call_with_retry(lambda cur: cur.execute("DELETE FROM utt_failures WHERE utt_id=7"))                      # 행 누락
    assert not e2e_smoke.check_failure_invariants(mdb)["11_every_failure_recorded"][0]
    mdb.call_with_retry(lambda cur: cur.execute("UPDATE utt_failures SET retry_state='queued' WHERE utt_id=3"))   # 닫히지 않은 상태
    assert not e2e_smoke.check_failure_invariants(mdb)["12_retry_loop_closed"][0]
    mdb.call_with_retry(lambda cur: cur.execute("UPDATE utt_failures SET retry_state='done', retry_utt_id=1 WHERE utt_id=3"))   # done 인데 합성 성공 발화가 아님(연결 오류)
    assert not e2e_smoke.check_failure_invariants(mdb)["12_retry_loop_closed"][0]
    mdb.call_with_retry(lambda cur: cur.execute("UPDATE utt_failures SET retry_state='none', retry_utt_id=NULL WHERE utt_id=3"))
    assert not e2e_smoke.check_failure_invariants(mdb, expect_failed=2)["11_every_failure_recorded"][0]            # 건수 기대 불일치(표 1행뿐)


# ---------------------------------------------------------------- 가짜 백엔드로 실패를 섞은 한 바퀴 (진입점 — KPI-FR-10)


def test_entrypoints_end_to_end_with_mixed_failures(tmp_path, mdb):
    """KPI-FR-10: 진입점(planner main · 작업자 main · retry_failed main) 만으로 한 바퀴 — 실패 N건 섞기 → 표 N행 → 재시도 → done / failed_again(재시도 발화도 실패) → 불변식.
    planner·작업자는 CLI main 으로 돈다(가짜 백엔드의 실패 주입은 config)."""
    path, cfg = db_setup(tmp_path, mdb, n_spk=2, n_lines=60, tts__backend_options={"fake": {"rate": 6.0, "fail_utt_ids": [4, 9, 13, 21]}})
    assert pl.main(["--config", str(path), "--once", "--env-file", "none"]) == 0
    assert sw.main(["--config", str(path), "--env-file", "none", "--once"]) == 0
    assert [r["utt_id"] for r in fails(mdb)] == [4, 9, 13, 21]
    assert request(path, "--utt-id", "4", "9", "13", "21") == 0
    assert pl.main(["--config", str(path), "--once", "--env-file", "none"]) == 0
    ids = [r["retry_utt_id"] for r in fails(mdb)]
    assert all(ids) and len(set(ids)) == 4
    # 두 번째 라운드는 재시도 발화 하나를 또 실패시킨다(config 를 바꿔 다시 기동)
    path2, _ = write_config(tmp_path / "config2.yaml", mk_config_dict(
        tmp_path / "store", INFRA, tts__backend_options={"fake": {"rate": 6.0, "fail_utt_ids": [ids[0]]}}))
    assert sw.main(["--config", str(path2), "--env-file", "none", "--once"]) == 0
    st = {r["utt_id"]: r["retry_state"] for r in fails(mdb, "utt_id IN (4, 9, 13, 21)")}
    assert st == {4: "failed_again", 9: "done", 13: "done", 21: "done"}
    assert len(fails(mdb)) == 5 and fails(mdb, "utt_id=%s", (ids[0],))[0]["retry_state"] == "none"
    assert unaccounted(mdb) == 0 and dup_pairs(mdb) == []
    assert_reuse_consistent(mdb)
    inv = e2e_smoke.check_failure_invariants(mdb, expect_failed=5, expect_retried=3)
    assert all(v[0] for v in inv.values()), inv


def test_e2e_smoke_runs_the_failure_round(tmp_path, mdb):
    """e2e_smoke 진입점이 실패 주입 → utt_failures → 재시도 요청 → planner 재배치 → 작업자 성공 → done 까지 한 바퀴 돌고 ⑪⑫ 를 포함한 전 불변식이 통과한다(exit 0)."""
    env = {**os.environ, "PYTHONPATH": str(PROJECT / "src")}
    p = subprocess.run([sys.executable, "-m", "scripts.e2e_smoke", "--out", str(tmp_path / "smoke")], env=env, cwd=str(PROJECT),
                       capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stdout + p.stderr
    rep = json.loads(next(Path(tmp_path / "smoke").glob("*/report.json")).read_text(encoding="utf-8"))
    assert rep["ok"] and rep["invariants"]["11_every_failure_recorded"]["ok"] and rep["invariants"]["12_retry_loop_closed"]["ok"]
    assert rep["steps"]["failures_recorded"]["result"] == len(e2e_smoke.INJECT_FAIL_IDS)
    assert rep["steps"]["retry_queued"]["result"] == len(e2e_smoke.INJECT_FAIL_IDS)
    assert rep["invariants"]["12_retry_loop_closed"]["detail"]["done"] == len(e2e_smoke.INJECT_FAIL_IDS)


# ---------------------------------------------------------------- 요청 조건 좁히기 (계약 §3-1 v1.1) · 재시도 배치 우선 점유


def test_request_refuses_refused_rows_and_rows_with_retry_utt(tmp_path, mdb):
    """MR5-01: 재시도 불가로 닫힌 행·retry_utt_id 가 있는 행은 요청 거부(0행). error NULL 행은 요청 가능. LIKE 특수문자(%·_)는 문자 그대로."""
    path, cfg, _ = first_batch_failed(tmp_path, mdb, fail=(3, 7))
    q = lambda sql, a=(): mdb.call_with_retry(lambda cur: cur.execute(sql, a))   # noqa: E731
    q("UPDATE utt_failures SET retry_state='failed_again', error=CONCAT(%s, '사유', %s, error) WHERE utt_id=3", (failures.REFUSE_PREFIX, failures.ORIGIN_SEP))
    q("UPDATE utt_failures SET retry_state='failed_again', retry_utt_id=999 WHERE utt_id=7")
    assert request(path, "--utt-id", "3", "7") == 0
    assert [r["retry_state"] for r in fails(mdb)] == ["failed_again", "failed_again"]
    assert request(path, "--utt-id", "3", "7", "--dry-run") == 0
    q("UPDATE utt_failures SET error=NULL, retry_utt_id=NULL WHERE utt_id=7")             # NULL 에러 = 불가 사유 없음
    assert request(path, "--utt-id", "7") == 0
    assert [r["retry_state"] for r in fails(mdb)] == ["failed_again", "requested"]
    q("UPDATE utt_failures SET retry_state='failed_again', error='재시도 불가X: 아님' WHERE utt_id=7")  # 접두가 정확히 같아야 거부
    assert request(path, "--utt-id", "7") == 0 and fails(mdb, "utt_id=7")[0]["retry_state"] == "requested"
    # 직접 호출도 같은 조건: matched 에 세지 않는다
    res = failures.request_retry(mdb, [3], None, "t", dry_run=True)
    assert res["matched"] == 0


def pending_with_retry(tmp_path, mdb, n_batches=4, fail=(3,)):
    """첫 배치만 돌려 fail 발화를 실패시키고(나머지 n_batches-1 개는 pending 으로 남긴다) 그 실패를 요청해 planner 로 재시도 배치를 만든다.
    반환 (path, cfg, [재시도 배치 id], [먼저 있던 pending 배치 id])."""
    path, cfg, _ = setup(tmp_path, mdb, n_batches=n_batches, n_utts=12)
    assert make_worker(cfg, mdb, fail_utt_ids=list(fail)).run(max_batches=len(fail)) == 0
    old = [r["batch_id"] for r in rows(mdb, "SELECT batch_id FROM batches WHERE status='pending' ORDER BY batch_id")]
    assert len(old) >= 2
    assert request(path, "--utt-id", *[str(u) for u in fail]) == 0
    new_planner(cfg, mdb).tick()
    pend = [r["batch_id"] for r in rows(mdb, "SELECT batch_id FROM batches WHERE status='pending' ORDER BY batch_id")]
    retry = [b for b in pend if b not in old]
    assert retry and min(retry) > max(old)                                          # 재시도 배치는 FIFO 로는 맨 뒤다
    return path, cfg, retry, old


def test_retry_batch_claimed_before_older_pending(tmp_path, mdb):
    """재시도 배치(queued 연결)가 먼저 있던 pending 배치 2개 이상보다 먼저 점유된다 — 조건문 없이. 그다음은 FIFO. 다른 infra 의 재시도 배치는 이 infra 가 집지 않는다."""
    _, cfg, retry, old = pending_with_retry(tmp_path, mdb)
    w = repo.WorkerInfo("w", INFRA, "synth", "n")
    def mk_other(cur):
        """다른 infra 의 queued 재시도 배치(+연결 실패 행) 하나. batch_id 는 이 infra 의 재시도 배치보다 **뒤**지만 조건(infra)이 없으면 후보가 된다."""
        cur.execute("INSERT INTO batches (infra_id, speaker_id, bin_id, n_utts, est_audio_sec, first_utt_id, last_utt_id, config_version)"
                    " VALUES ('other', 's9', 1, 1, 1, 900001, 900001, 'c')")
        ob = cur.lastrowid
        cur.execute("INSERT INTO utterances (utt_id, batch_id, seq, infra_id, speaker_id, bin_id, text_id, text, type, n_syllables, est_sec)"
                    " VALUES (900001, %s, 0, 'other', 's9', 1, 't9', 'x', 'news', 3, 1)", (ob,))
        cur.execute("INSERT INTO utt_failures (utt_id, infra_id, batch_id, speaker_id, text_id, error, error_kind, est_sec, n_syllables, failed_at,"
                    " retry_state, retry_utt_id) VALUES (900000, 'other', 1, 's9', 't9', 'e', 'other', 1, 3, NOW(), 'queued', 900001)")
        return ob
    other_b = mdb.call_with_retry(mk_other)
    first = repo.claim_batch(mdb, INFRA, "pending", "synth_running", w)
    assert first.batch_id == retry[0] and first.batch_id not in old and other_b != first.batch_id
    got = [repo.claim_batch(mdb, INFRA, "pending", "synth_running", w).batch_id for _ in range(len(retry) - 1 + len(old))]
    assert got[: len(retry) - 1] == retry[1:] and got[len(retry) - 1:] == old                # 남은 재시도 배치가 먼저, 그다음 FIFO
    assert repo.claim_batch(mdb, INFRA, "pending", "synth_running", w) is None            # other 의 배치는 집지 않는다
    assert repo.claim_batch(mdb, "other", "pending", "synth_running", w).batch_id == other_b


def test_retry_claim_skips_locked_and_locks_one_row(tmp_path, mdb):
    """재시도 배치 점유는 SKIP LOCKED 다 — 다른 작업자가 그 배치를 잠그고 있어도 기다리지 않고(몇 초 안에) 다음 배치를 받는다. 동시 8개 점유는 중복이 없고 재시도 배치가 FIFO 보다 먼저 전부 집힌다."""
    import threading
    _, cfg, retry, old = pending_with_retry(tmp_path, mdb, n_batches=24, fail=(3, 15, 27, 39, 51, 63, 75, 87))
    held, release = threading.Event(), threading.Event()

    def hold(cur):
        cur.execute("SELECT batch_id FROM batches WHERE batch_id=%s FOR UPDATE", (retry[0],))
        held.set()
        release.wait(60)

    t = threading.Thread(target=lambda: mdb.call_with_retry(hold))
    t.start()
    assert held.wait(10)
    try:
        t0 = time.monotonic()
        b = repo.claim_batch(mdb, INFRA, "pending", "synth_running", repo.WorkerInfo("w0", INFRA, "synth", "n"))
        assert time.monotonic() - t0 < 5 and b.batch_id != retry[0]
        assert (b.batch_id in retry[1:]) if len(retry) > 1 else (b.batch_id == old[0])      # 잠긴 것을 건너뛰고 다음 재시도 배치, 없으면 FIFO
    finally:
        release.set()
        t.join()
    repo.release_batch(mdb, b.batch_id, b.token)
    # 점유 트랜잭션이 쥔 batches PRIMARY 레코드 잠금은 **1개**다(RN-03 — 후보 전부를 잠그지 않는다). 같은 트랜잭션 안에서 data_locks 로 센다.
    locked: list[int] = []

    class Spy:
        """claim_batch 의 트랜잭션이 끝나기 전에 그 연결의 batches 레코드 잠금 수를 센다."""

        def call_with_retry(self, fn):
            def wrapped(cur):
                r = fn(cur)
                cur.execute("SELECT COUNT(DISTINCT lock_data) AS n FROM performance_schema.data_locks WHERE object_name='batches' AND index_name='PRIMARY'"
                            " AND lock_type='RECORD' AND lock_mode LIKE 'X%%' AND lock_data NOT LIKE '%%supremum%%' AND engine_transaction_id ="
                            " (SELECT trx_id FROM information_schema.innodb_trx WHERE trx_mysql_thread_id=CONNECTION_ID())")
                locked.append(int(cur.fetchone()["n"]))
                return r
            return mdb.call_with_retry(wrapped)

    b = repo.claim_batch(Spy(), INFRA, "pending", "synth_running", repo.WorkerInfo("w0", INFRA, "synth", "n"))
    assert b.batch_id == retry[0] and locked == [1]
    repo.release_batch(mdb, b.batch_id, b.token)
    assert len(old) > 8                                                                    # FIFO 만으로 8번 집으면 재시도 배치에 닿지 못하는 크기
    got: list[int] = []
    lock = threading.Lock()
    barrier = threading.Barrier(8)

    def worker(i):
        d = Db(mdb.creds, 1, 5.0) if hasattr(mdb, "creds") else mdb
        barrier.wait()
        c = repo.claim_batch(d, INFRA, "pending", "synth_running", repo.WorkerInfo(f"w{i}", INFRA, "synth", "n"))
        with lock:
            got.append(c.batch_id)

    ths = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    [x.start() for x in ths]
    [x.join(30) for x in ths]
    assert len(retry) >= 2 and len(got) == 8 and len(set(got)) == 8
    assert set(retry) <= set(got) and len(set(got) - set(retry)) == 8 - len(retry)         # 재시도 배치는 FIFO(기존 pending ≥9개)보다 먼저 전부 집혔다 — FIFO 만으로는 참이 될 수 없다


def test_requestable_like_escape_with_no_backslash_escapes(mdb):
    """RN-04: LIKE 는 `ESCAPE '!'` — NO_BACKSLASH_ESCAPES 세션에서도 오류 없이 돌고, 접두에 %·_ 가 있어도 문자 그대로 비교한다(와일드카드로 새지 않는다)."""
    prefix = "재시도_불가: "                       # 가상 접두 — `_` 는 LIKE 와일드카드
    pat = failures.like_escape(prefix) + "%"
    assert failures.like_escape("a!b%c_d") == "a!!b!%c!_d" and "ESCAPE '!'" in failures.REQUESTABLE_SQL

    def probe(cur):
        out = {}
        for mode in ("", ",NO_BACKSLASH_ESCAPES"):
            cur.execute("SET SESSION sql_mode=CONCAT(@@GLOBAL.sql_mode, %s)", (mode,))
            try:
                cur.execute("SELECT (%s NOT LIKE %s ESCAPE '!') AS a, (%s NOT LIKE %s ESCAPE '!') AS b", (prefix + "x", pat, "재시도X불가: x", pat))
                r = cur.fetchone()
                out[mode] = (int(r["a"]), int(r["b"]))
                cur.execute("SELECT utt_id FROM utt_failures WHERE " + failures.REQUESTABLE_SQL, (failures.REFUSED_LIKE,))   # 실제 조건도 이 모드에서 문법 오류 없음
            finally:
                cur.execute("SET SESSION sql_mode=@@GLOBAL.sql_mode")
        return out

    assert mdb.call_with_retry(probe) == {"": (0, 1), ",NO_BACKSLASH_ESCAPES": (0, 1)}      # 접두와 같으면 거부(0), `_` 자리에 다른 글자가 있으면 통과(1)
