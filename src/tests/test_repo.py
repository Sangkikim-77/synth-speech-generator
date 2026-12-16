"""repo SQL 정본 통합 테스트 (LLD §4) — KPI-DB-01~05·09~13. 일회성 MySQL 필요."""

from __future__ import annotations

import itertools
import threading
import time
from datetime import date, timedelta

import pytest

from lib import repo
from lib.audio import AudioMetrics
from lib.config import LengthBin
from lib.errors import LeaseLost
from lib.tts.base import SpeakerRef

BINS = (LengthBin(0, 0.0, 2.0), LengthBin(1, 2.0, 5.0))
W1 = repo.WorkerInfo("inf/n1/g0/p1/j1", "inf", "synth", "n1", gpu_index="0", proc_index=1)
W2 = repo.WorkerInfo("inf/n1/g1/p1/j1", "inf", "synth", "n1", gpu_index="1", proc_index=1)


def q1(db, sql, args=()):
    """단일 행 조회."""
    return db.call_with_retry(lambda cur: (cur.execute(sql, args), cur.fetchone())[1])


def qall(db, sql, args=()):
    """여러 행 조회."""
    return db.call_with_retry(lambda cur: (cur.execute(sql, args), cur.fetchall())[1])


_UID = itertools.count()


def plan(speaker="s1", bin_id=0, n=3, est=1.0, infra="inf", tid=None):
    """BatchPlan. tid 를 안 주면 호출마다 새 text_id 접두를 쓴다 — 같은 화자에게 같은 text_id 를 두 번 주면 DB 가 거부한다(R17)."""
    tid = f"t{next(_UID)}_" if tid is None else tid
    return repo.BatchPlan(infra, speaker, bin_id,
                          tuple(repo.PlannedUtt(f"{tid}{i}", "가나다라마바.", None, 6, est) for i in range(n)))


def fake_audio(name: str) -> repo.SpeakerAudio:
    """DB 계층 시험용 가짜 참조 음성 바이트(디코딩하지 않는다)."""
    return repo.make_speaker_audio(f"FAKE-FLAC-{name}".encode() * 50)


def register(db, *speakers, infra="inf"):
    """화자 등록(agg_speaker_bin 0 행 포함)."""
    for s in speakers:
        assert repo.register_speaker(db, infra, SpeakerRef(s, f"/ref/{s}.flac", "참조."), BINS,
                                     audio=fake_audio(s)) == "inserted"


def results_for(db, batch, ok_mask=None, dur=1.5):
    """가짜 합성 결과(ok_mask 로 실패 주입)."""
    items = repo.load_batch_items(db, batch)
    out = []
    for i, u in enumerate(items):
        ok = True if ok_mask is None else ok_mask[i]
        m = AudioMetrics(dur, 100, 100, 0.0, 0, -23.0, -6.0, 0.0) if ok else None
        out.append(repo.UttResult(u.utt_id, ok, f"{batch.speaker_id}/{batch.batch_id}/{u.utt_id}.flac" if ok else None,
                                  1000 if ok else None, dur if ok else None, 24000 if ok else None, 7, 0, 40, None,
                                  False if ok else None, m, u.n_syllables, None if ok else "x", 4.0 if ok else None,
                                  ok))
    return out


def meta(worker=W1):
    """CommitMeta."""
    return repo.CommitMeta(worker.worker_id, 1, "model-x", "v1", 1, 2.0)


def age_heartbeat(db, batch_id, sec=3600):
    """heartbeat 를 과거로."""
    db.call_with_retry(lambda cur: cur.execute(
        "UPDATE batches SET heartbeat_at = NOW() - INTERVAL %s SECOND WHERE batch_id=%s", (sec, batch_id)))


# ---------------------------------------------------------------- 점유


def test_claim_records_node_gpu(mdb):
    """KPI-DB-13: 점유 시 node·gpu_index·worker_id·claim_token 기록."""
    register(mdb, "s1")
    bid = repo.insert_planned_batch(mdb, plan(), "v1")
    b = repo.claim_batch(mdb, "inf", "pending", "synth_running", W1)
    assert b is not None and b.batch_id == bid and len(b.token) == 32
    r = q1(mdb, "SELECT status, node, gpu_index, worker_id, claim_token FROM batches WHERE batch_id=%s", (bid,))
    assert (r["status"], r["node"], r["gpu_index"], r["worker_id"], r["claim_token"]) == \
        ("synth_running", "n1", "0", W1.worker_id, b.token)
    assert repo.claim_batch(mdb, "inf", "pending", "synth_running", W2) is None
    assert repo.claim_batch(mdb, "other", "pending", "synth_running", W2) is None


def test_concurrent_claim_no_duplicates(mdb):
    """KPI-DB-01: 64 동시 claimer × 10,000 배치 — 중복 0, 누락 0."""
    n_batches, n_threads = 10_000, 64
    rows = [("inf", "s1", 0, 1, 1.0, i, i, "v") for i in range(1, n_batches + 1)]
    for k in range(0, n_batches, 1000):
        mdb.call_with_retry(lambda cur, chunk=rows[k:k + 1000]: cur.executemany(
            "INSERT INTO batches (infra_id, speaker_id, bin_id, n_utts, est_audio_sec, first_utt_id, last_utt_id,"
            " config_version) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)", chunk))
    got: list[list[int]] = [[] for _ in range(n_threads)]
    errors: list[BaseException] = []

    def claimer(i):
        w = repo.WorkerInfo(f"w{i}", "inf", "synth", "n", gpu_index=str(i % 8))
        try:
            while True:
                b = repo.claim_batch(mdb, "inf", "pending", "synth_running", w)
                if b is None:
                    return
                got[i].append(b.batch_id)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    ts = [threading.Thread(target=claimer, args=(i,)) for i in range(n_threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert errors == []
    flat = [b for g in got for b in g]
    assert len(flat) == n_batches and len(set(flat)) == n_batches
    assert q1(mdb, "SELECT COUNT(*) AS n FROM batches WHERE status='pending'")["n"] == 0
    assert sum(1 for g in got if g) > 1  # 실제로 경합했다


# ---------------------------------------------------------------- lease·확정


def test_stale_owner_commit_rejected(mdb):
    """KPI-DB-02: 회수된 뒤 옛 소유자 확정은 LeaseLost, finalize(rename) 호출 0."""
    register(mdb, "s1")
    repo.insert_planned_batch(mdb, plan(), "v1")
    b = repo.claim_batch(mdb, "inf", "pending", "synth_running", W1)
    age_heartbeat(mdb, b.batch_id)
    rep = repo.reclaim_stale(mdb, "inf", 60, 3)
    assert rep.requeued == [b.batch_id]
    assert repo.touch_progress(mdb, b.batch_id, b.token) is False
    calls = []
    with pytest.raises(LeaseLost):
        repo.commit_synth(mdb, b, results_for(mdb, b), lambda: calls.append(1) or 0, meta())
    assert calls == []
    # 새 소유자는 정상 확정
    b2 = repo.claim_batch(mdb, "inf", "pending", "synth_running", W2)
    assert b2.batch_id == b.batch_id and b2.attempt == 1
    repo.commit_synth(mdb, b2, results_for(mdb, b2), lambda: 3000, meta(W2))
    assert q1(mdb, "SELECT status FROM batches WHERE batch_id=%s", (b.batch_id,))["status"] == "synthesized"


def test_reclaim_skips_committing_batch(mdb):
    """KPI-DB-03: 확정 트랜잭션이 행 잠금을 쥔 동안 회수 0 (1,000회 주입)."""
    register(mdb, "s1")
    repo.insert_planned_batch(mdb, plan(), "v1")
    b = repo.claim_batch(mdb, "inf", "pending", "synth_running", W1)
    age_heartbeat(mdb, b.batch_id)
    holder = mdb._connect_fn()
    try:
        for _ in range(1000):
            holder.begin()
            with holder.cursor() as cur:
                cur.execute("SELECT status FROM batches WHERE batch_id=%s FOR UPDATE", (b.batch_id,))
            rep = repo.reclaim_stale(mdb, "inf", 60, 3)
            assert rep.requeued == [] and rep.failed == []
            holder.rollback()
    finally:
        holder.close()
    # 잠금이 풀리면 회수된다(검사가 공허하지 않음)
    assert repo.reclaim_stale(mdb, "inf", 60, 3).requeued == [b.batch_id]


def test_reclaim_transitions(mdb):
    """KPI-DB-04: 회수 전이표 — attempt 증가, max 도달 → failed + planned_sec 역연산, qc 전이, 신선한 배치 보존."""
    register(mdb, "s1")
    ids = [repo.insert_planned_batch(mdb, plan(est=2.0), "v1") for _ in range(5)]
    for bid, (st, att, qatt) in zip(ids, [("synth_running", 0, 0), ("synth_running", 2, 0), ("qc_running", 0, 0),
                                          ("qc_running", 0, 2), ("synth_running", 0, 0)], strict=True):
        mdb.call_with_retry(lambda cur, bid=bid, st=st, att=att, qatt=qatt: cur.execute(
            "UPDATE batches SET status=%s, attempt=%s, qc_attempt=%s, claim_token='tok', heartbeat_at=NOW()"
            " WHERE batch_id=%s", (st, att, qatt, bid)))
    for bid in ids[:4]:
        age_heartbeat(mdb, bid)
    planned0 = q1(mdb, "SELECT planned_sec FROM agg_speaker_bin WHERE speaker_id='s1' AND bin_id=0")["planned_sec"]
    mdb.call_with_retry(lambda cur: cur.execute(
        "INSERT INTO workers (worker_id, infra_id, role, node, state, last_heartbeat) VALUES"
        " ('dead', 'inf', 'synth', 'n', 'working', NOW() - INTERVAL 1 HOUR),"
        " ('live', 'inf', 'synth', 'n', 'working', NOW())"))
    rep = repo.reclaim_stale(mdb, "inf", 60, 3, dead_after_sec=180)
    assert rep.requeued == [ids[0]] and rep.failed == [ids[1]]
    assert rep.qc_requeued == [ids[2]] and rep.qc_failed == [ids[3]] and rep.workers_lost == 1
    rows = {r["batch_id"]: r for r in qall(mdb, "SELECT batch_id, status, attempt, qc_attempt, claim_token, error"
                                                " FROM batches")}
    assert (rows[ids[0]]["status"], rows[ids[0]]["attempt"], rows[ids[0]]["claim_token"]) == ("pending", 1, None)
    assert (rows[ids[1]]["status"], rows[ids[1]]["attempt"]) == ("failed", 3)
    assert rows[ids[1]]["error"] == "reclaim: max attempts"
    assert (rows[ids[2]]["status"], rows[ids[2]]["qc_attempt"]) == ("synthesized", 1)
    assert (rows[ids[3]]["status"], rows[ids[3]]["qc_attempt"]) == ("qc_failed", 3)
    assert rows[ids[4]]["status"] == "synth_running"
    planned1 = q1(mdb, "SELECT planned_sec FROM agg_speaker_bin WHERE speaker_id='s1' AND bin_id=0")["planned_sec"]
    assert planned0 - planned1 == pytest.approx(6.0)
    assert q1(mdb, "SELECT stop_reason FROM workers WHERE worker_id='dead'")["stop_reason"] == "lost"
    assert q1(mdb, "SELECT state FROM workers WHERE worker_id='live'")["state"] == "working"


def test_release_and_fail_batch(mdb):
    """release 는 attempt 유지·토큰 검사, fail_batch 는 failed + planned_sec 역연산."""
    register(mdb, "s1")
    repo.insert_planned_batch(mdb, plan(est=2.0), "v1")
    b = repo.claim_batch(mdb, "inf", "pending", "synth_running", W1)
    assert repo.release_batch(mdb, b.batch_id, "wrong-token") is False
    assert repo.release_batch(mdb, b.batch_id, b.token) is True
    r = q1(mdb, "SELECT status, attempt, claim_token FROM batches WHERE batch_id=%s", (b.batch_id,))
    assert (r["status"], r["attempt"], r["claim_token"]) == ("pending", 0, None)
    b = repo.claim_batch(mdb, "inf", "pending", "synth_running", W1)
    assert repo.fail_batch(mdb, b, "prompt: boom") is True
    assert repo.fail_batch(mdb, b, "again") is False
    assert q1(mdb, "SELECT status FROM batches WHERE batch_id=%s", (b.batch_id,))["status"] == "failed"
    assert q1(mdb, "SELECT planned_sec FROM agg_speaker_bin WHERE speaker_id='s1' AND bin_id=0")[
        "planned_sec"] == pytest.approx(0.0)


def test_aggregates_match_sums(mdb):
    """KPI-DB-05: 확정 후 agg_speaker_bin·agg_worker_hourly == SUM(utterances) (상대오차 ≤ 1e-6)."""
    register(mdb, "s1", "s2")
    for s in ("s1", "s2"):
        for b_ in (0, 1):
            repo.insert_planned_batch(mdb, plan(speaker=s, bin_id=b_, n=4, est=1.2), "v1")
    masks = [None, [True, False, True, True], [False] * 4, None]
    i = 0
    while (b := repo.claim_batch(mdb, "inf", "pending", "synth_running", W1)) is not None:
        repo.commit_synth(mdb, b, results_for(mdb, b, masks[i % 4], dur=1.3 + 0.1 * i), lambda: 1000, meta())
        i += 1
    assert i == 4
    sums = {(r["speaker_id"], r["bin_id"]): r for r in qall(
        mdb, "SELECT speaker_id, bin_id, SUM(duration_sec) AS sec, COUNT(*) AS n, SUM(n_syllables) AS syl"
             " FROM utterances WHERE status='synthesized' GROUP BY speaker_id, bin_id")}
    for a in qall(mdb, "SELECT * FROM agg_speaker_bin"):
        s = sums.get((a["speaker_id"], a["bin_id"]))
        exp_sec = float(s["sec"]) if s else 0.0
        assert a["synth_sec"] == pytest.approx(exp_sec, rel=1e-6, abs=1e-6)
        assert a["synth_utts"] == (s["n"] if s else 0)
        assert a["synth_syllables"] == (int(s["syl"]) if s else 0)
        assert a["planned_sec"] == pytest.approx(0.0, abs=1e-6)
    total = q1(mdb, "SELECT SUM(duration_sec) AS s, COUNT(*) AS n FROM utterances WHERE status='synthesized'")
    hourly = q1(mdb, "SELECT SUM(audio_sec) AS s, SUM(utt_ok) AS n, SUM(utt_fail) AS f, SUM(batches) AS b"
                     " FROM agg_worker_hourly")
    assert hourly["s"] == pytest.approx(float(total["s"]), rel=1e-6)
    assert int(hourly["n"]) == total["n"] and int(hourly["f"]) == 5 and int(hourly["b"]) == 4
    # 실패 발화는 status=failed + error, 재현성 메타는 기록
    f = q1(mdb, "SELECT COUNT(*) AS n FROM utterances WHERE status='failed' AND error IS NOT NULL AND seed IS NOT NULL")
    assert f["n"] == 5


def mixed_plan(speaker="s1", bins=(0, 1, 1, 2), est=(1.1, 2.3, 2.7, 6.9), tid="m", advances=(), invalid_n=0):
    """구간이 섞인 BatchPlan(batches.bin_id = 첫 발화의 구간)."""
    items = tuple(repo.PlannedUtt(f"{tid}{i}", "가나다라마바.", None, 6, e, b) for i, (b, e) in enumerate(zip(bins, est, strict=True)))
    return repo.BatchPlan("inf", speaker, bins[0], items, advances, invalid_n)


def agg_by_bin(db, speaker="s1"):
    """{구간: agg_speaker_bin 행}."""
    return {r["bin_id"]: r for r in qall(db, "SELECT * FROM agg_speaker_bin WHERE speaker_id=%s", (speaker,))}


def test_mixed_bin_batch_aggregates_follow_each_utterance_bin(mdb):
    """R14 철회: 한 배치가 구간을 섞어도 planned·synth_* 집계는 발화의 구간별로 오르내리고(표시 정확), 배치 단위 값(file_bytes·cheap)은
    배치 적립 구간(batches.bin_id)에 한 번만 올라간다. 합계는 구간 분할과 무관하게 보존된다."""
    register(mdb, "s1")
    bid = repo.insert_planned_batch(mdb, mixed_plan(), "v1")
    assert q1(mdb, "SELECT bin_id, n_utts FROM batches WHERE batch_id=%s", (bid,)) == {"bin_id": 0, "n_utts": 4}
    a = agg_by_bin(mdb)
    assert (a[0]["planned_sec"], a[1]["planned_sec"], a[2]["planned_sec"]) == pytest.approx((1.1, 5.0, 6.9), rel=1e-6)
    assert sum(r["planned_sec"] for r in a.values()) == pytest.approx(q1(mdb, "SELECT est_audio_sec AS e FROM batches")["e"], rel=1e-6)
    b = repo.claim_batch(mdb, "inf", "pending", "synth_running", W1)
    repo.commit_synth(mdb, b, results_for(mdb, b, [True, True, False, True], dur=1.5), lambda: 4000, meta())
    a = agg_by_bin(mdb)
    assert all(r["planned_sec"] == pytest.approx(0.0, abs=1e-6) for r in a.values())          # 가산·차감이 구간별로 정확히 상쇄
    assert (a[0]["synth_sec"], a[1]["synth_sec"], a[2]["synth_sec"]) == (1.5, 1.5, 1.5)        # 구간 1 의 실패 한 발화는 시간에 안 들어간다
    assert (a[0]["synth_utts"], a[1]["synth_utts"], a[2]["synth_utts"]) == (1, 1, 1)
    assert (a[0]["file_bytes"], a[1]["file_bytes"], a[2]["file_bytes"]) == (4000, 0, 0)         # 배치 단위 값은 적립 구간에 한 번
    assert (a[0]["cheap_pass_unqc_sec"], a[1]["cheap_pass_unqc_sec"], a[2]["cheap_pass_unqc_sec"]) == (4.5, 0.0, 0.0)
    batch_audio = q1(mdb, "SELECT audio_sec FROM batches WHERE batch_id=%s", (bid,))["audio_sec"]
    assert sum(r["synth_sec"] for r in a.values()) == pytest.approx(batch_audio, rel=1e-6)


def test_mixed_bin_batch_planned_returns_to_zero_on_fail_and_reclaim(mdb):
    """섞인 구간 배치가 fail_batch 로 실패하거나 회수 한도에서 실패해도 구간별 planned_sec 이 정확히 0 으로 돌아온다(누수 없음)."""
    register(mdb, "s1")
    repo.insert_planned_batch(mdb, mixed_plan(tid="f"), "v1")
    repo.insert_planned_batch(mdb, mixed_plan(tid="r", bins=(3, 0, 0, 4), est=(12.2, 0.9, 1.7, 17.1)), "v1")
    f = repo.claim_batch(mdb, "inf", "pending", "synth_running", W1)
    assert repo.fail_batch(mdb, f, "boom") is True
    r = repo.claim_batch(mdb, "inf", "pending", "synth_running", W1)
    mdb.call_with_retry(lambda cur: cur.execute("UPDATE batches SET attempt=2, heartbeat_at=NOW() - INTERVAL 1 HOUR WHERE batch_id=%s",
                                                (r.batch_id,)))
    assert repo.reclaim_stale(mdb, "inf", 60, 3).failed == [r.batch_id]
    assert all(row["planned_sec"] == pytest.approx(0.0, abs=1e-6) for row in agg_by_bin(mdb).values())


def test_insert_with_cursor_advance_is_atomic_and_counts_invalid(mdb):
    """배치 INSERT 와 텍스트 커서 전진·통계가 한 트랜잭션: 성공하면 함께 반영(GREATEST 로 되돌아가지 않음), 실패하면 함께 없다."""
    register(mdb, "s1")
    repo.register_text_shard(mdb, "inf", "/x.jsonl", 100)
    shard = qall(mdb, "SELECT shard_id FROM text_shards")[0]["shard_id"]
    repo.insert_planned_batch(mdb, mixed_plan(advances=((shard, 10),), invalid_n=6), "v1")
    sh = q1(mdb, "SELECT cursor_line, status FROM text_shards")
    st = q1(mdb, "SELECT cursor_baseline AS b, texts_assigned AS a, texts_invalid AS i FROM planner_stats")
    assert (sh["cursor_line"], sh["status"]) == (10, "open") and (st["b"], st["a"], st["i"]) == (0, 4, 6)
    repo.insert_planned_batch(mdb, mixed_plan(tid="n", advances=((shard, 5),)), "v1")             # 뒤로는 가지 않는다
    assert q1(mdb, "SELECT cursor_line FROM text_shards")["cursor_line"] == 10
    repo.commit_text_cursor(mdb, "inf", [(shard, 100)], 3)                                         # 배치 없이 끝까지(남은 줄이 전부 무효)
    assert q1(mdb, "SELECT cursor_line, status FROM text_shards") == {"cursor_line": 100, "status": "open"}   # 다 읽어도 닫지 않는다 — 다음 바퀴(R17)
    repo.commit_text_cursor(mdb, "inf", [(shard, 130)], 0, dup_skipped=30)                         # 바퀴를 넘는 절대 위치도 받는다
    assert q1(mdb, "SELECT cursor_line FROM text_shards")["cursor_line"] == 130
    assert q1(mdb, "SELECT texts_dup_skipped AS d FROM planner_reuse")["d"] == 30
    assert q1(mdb, "SELECT texts_assigned AS a, texts_invalid AS i FROM planner_stats") == {"a": 8, "i": 9}
    n_before = q1(mdb, "SELECT COUNT(*) AS n FROM batches")["n"]
    bad = mixed_plan(tid="z", advances=((shard, 100),))
    bad = repo.BatchPlan(bad.infra_id, bad.speaker_id, bad.bin_id, (*bad.items[:-1], repo.PlannedUtt("dup", None, None, 6, 1.0, 0)),
                         bad.advances, 0)                                                          # text=None → NOT NULL 위반으로 실패
    with pytest.raises(Exception):  # noqa: B017, PT011 - pymysql 오류 종류는 서버 설정에 따라 다르다
        repo.insert_planned_batch(mdb, bad, "v1")
    assert q1(mdb, "SELECT COUNT(*) AS n FROM batches")["n"] == n_before
    assert q1(mdb, "SELECT texts_assigned AS a FROM planner_stats")["a"] == 8                      # 통계도 롤백


def test_id_alloc_contiguous_concurrent(mdb):
    """KPI-DB-09: 동시 planner 시도 포함 1만 배치 — utt_id 범위 겹침 0·틈 0."""
    n_threads, per = 8, 1250
    errors = []

    def ins(t):
        try:
            for i in range(per):
                repo.insert_planned_batch(mdb, plan(speaker=f"s{t}", n=1 + (i % 3), tid=f"{t}_{i}_"), "v")
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    ts = [threading.Thread(target=ins, args=(t,)) for t in range(n_threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert errors == []
    rows = qall(mdb, "SELECT first_utt_id AS f, last_utt_id AS l, n_utts AS n FROM batches ORDER BY first_utt_id")
    assert len(rows) == n_threads * per
    expect = 1
    for r in rows:
        assert r["f"] == expect and r["l"] - r["f"] + 1 == r["n"]
        expect = r["l"] + 1
    assert q1(mdb, "SELECT next_id FROM id_alloc WHERE name='utt_id'")["next_id"] == expect
    assert q1(mdb, "SELECT COUNT(*) AS n FROM utterances")["n"] == expect - 1


# ---------------------------------------------------------------- 파티션·롤업


def test_ensure_partitions(fresh_db):
    """KPI-DB-10: 경계 도달 전 증설, pmax 비었을 때만, 멱등."""
    db = fresh_db
    assert repo.ensure_partitions(db) == []
    db.call_with_retry(lambda cur: cur.execute("UPDATE id_alloc SET next_id=90000000 WHERE name='utt_id'"))
    assert repo.ensure_partitions(db) == ["p003"]
    assert repo.ensure_partitions(db) == []
    parts = [r["n"] for r in qall(db, "SELECT PARTITION_NAME AS n FROM information_schema.PARTITIONS WHERE"
                                      " TABLE_SCHEMA=DATABASE() AND TABLE_NAME='utterances'"
                                      " ORDER BY PARTITION_ORDINAL_POSITION")]
    assert parts == ["p000", "p001", "p002", "p003", "pmax"]
    # pmax 에 행이 있으면 증설하지 않는다(메타데이터 작업만 허용)
    db.call_with_retry(lambda cur: cur.execute(
        "INSERT INTO utterances (utt_id, batch_id, seq, infra_id, speaker_id, bin_id, text_id, text, n_syllables,"
        " est_sec) VALUES (500000000, 1, 0, 'inf', 's', 0, 't', '가', 1, 0.2)"))
    db.call_with_retry(lambda cur: cur.execute("UPDATE id_alloc SET next_id=150000000 WHERE name='utt_id'"))
    assert repo.ensure_partitions(db) == []


def test_batch_range_pruning(mdb):
    """KPI-DB-11: 배치 발화 조회 EXPLAIN partitions ≤ 2."""
    register(mdb, "s1")
    repo.insert_planned_batch(mdb, plan(n=10), "v1")
    b = repo.claim_batch(mdb, "inf", "pending", "synth_running", W1)
    r = q1(mdb, "EXPLAIN SELECT utt_id, seq, text FROM utterances WHERE utt_id BETWEEN %s AND %s",
           (b.first_utt_id, b.last_utt_id))
    assert len(r["partitions"].split(",")) <= 2
    r = q1(mdb, "EXPLAIN SELECT utt_id FROM utterances WHERE utt_id BETWEEN 39999999 AND 40000001")
    assert r["partitions"] == "p000,p001"


def test_refresh_agg_daily_idempotent(mdb):
    """KPI-DB-12: agg_daily == hourly 합(1e-6), 2회 실행 멱등."""
    today = q1(mdb, "SELECT CURDATE() AS d")["d"]
    rows = [(f"{today} 01:00:00", "w1", "synth", 2, 10, 1, 100.5, 120.0, 5000),
            (f"{today} 02:00:00", "w1", "synth", 1, 5, 0, 50.25, 60.0, 2500),
            (f"{today} 02:00:00", "w2", "qc", 1, 5, 0, 40.0, 30.0, 0),
            (f"{today - timedelta(days=1)} 23:00:00", "w1", "synth", 1, 3, 2, 30.0, 40.0, 1000)]
    mdb.call_with_retry(lambda cur: cur.executemany(
        "INSERT INTO agg_worker_hourly (hour, worker_id, infra_id, role, batches, utt_ok, utt_fail, audio_sec,"
        " busy_sec, file_bytes) VALUES (%s, %s, 'inf', %s, %s, %s, %s, %s, %s, %s)", rows))
    for _ in range(2):
        repo.refresh_agg_daily(mdb, "inf")
        d = {r["day"]: r for r in qall(mdb, "SELECT * FROM agg_daily WHERE infra_id='inf'")}
        assert len(d) == 2
        assert d[today]["synth_sec"] == pytest.approx(150.75, abs=1e-6)
        assert d[today]["qc_sec"] == pytest.approx(40.0, abs=1e-6)
        assert (d[today]["synth_utts"], d[today]["synth_fail"], d[today]["batches"]) == (15, 1, 3)
        assert d[today - timedelta(days=1)]["synth_sec"] == pytest.approx(30.0)
    repo.refresh_agg_daily(mdb, "inf", days=[date(2000, 1, 1)])  # 빈 날짜도 오류 없음


# ---------------------------------------------------------------- 등록·기타


def test_register_speaker_and_shard(mdb):
    """화자 전속(다른 인프라 거부)·agg 0 행, 샤드 중복 등록 건너뜀, gen_config UPSERT."""
    ref = SpeakerRef("s9", "/r.flac", "참조.")
    assert repo.register_speaker(mdb, "inf", ref, BINS, 3.0, fake_audio("s9")) == "inserted"
    assert repo.register_speaker(mdb, "inf", ref, BINS, audio=fake_audio("s9")) == "exists"
    assert repo.register_speaker(mdb, "inf2", ref, BINS, audio=fake_audio("s9")) == "conflict"
    assert q1(mdb, "SELECT COUNT(*) AS n FROM agg_speaker_bin WHERE speaker_id='s9'")["n"] == 2
    st = repo.speaker_bin_state(mdb, "inf")
    assert [(s.speaker_id, s.row.bin_id) for s in st] == [("s9", 0), ("s9", 1)]
    mdb.call_with_retry(lambda cur: cur.execute("UPDATE speakers SET active=0 WHERE speaker_id='s9'"))
    assert repo.speaker_bin_state(mdb, "inf") == []
    assert repo.register_text_shard(mdb, "inf", "/x/a.jsonl", 10) == "inserted"
    assert repo.register_text_shard(mdb, "inf2", "/x/a.jsonl", 10) == "exists"
    sh = repo.open_shards(mdb, "inf")
    assert len(sh) == 1 and sh[0].n_lines == 10
    assert repo.advance_shard_cursor(mdb, sh[0].shard_id, 0, 5, False) is True
    assert repo.advance_shard_cursor(mdb, sh[0].shard_id, 0, 5, False) is False
    assert repo.advance_shard_cursor(mdb, sh[0].shard_id, 5, 10, True) is True
    assert repo.open_shards(mdb, "inf") == []
    g1 = repo.get_or_create_gen_config(mdb, "m", "v1", {"a": 1, "b": 2})
    g2 = repo.get_or_create_gen_config(mdb, "m", "v1", {"b": 2, "a": 1})
    g3 = repo.get_or_create_gen_config(mdb, "m", "v1", {"a": 2})
    assert g1 == g2 != g3
    assert repo.get_speaker(mdb, "s9").ref_text == "참조." and repo.get_speaker(mdb, "nope") is None


def test_worker_rows(mdb):
    """upsert_worker 재기동 초기화·heartbeat·state."""
    repo.upsert_worker(mdb, W1)
    repo.worker_state(mdb, W1.worker_id, "working", 5, progress=True)
    r = q1(mdb, "SELECT state, current_batch_id, last_progress_at FROM workers WHERE worker_id=%s", (W1.worker_id,))
    assert r["state"] == "working" and r["current_batch_id"] == 5 and r["last_progress_at"] is not None
    time.sleep(0.01)
    repo.worker_heartbeat(mdb, W1.worker_id)
    repo.upsert_worker(mdb, W1)
    r = q1(mdb, "SELECT state, current_batch_id FROM workers WHERE worker_id=%s", (W1.worker_id,))
    assert (r["state"], r["current_batch_id"]) == ("starting", None)
    assert repo.count_pending(mdb, "inf") == 0
