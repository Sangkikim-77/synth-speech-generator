"""qc_repo(qc_* 표의 SQL 정본) — 멱등 적재·상태 전이·롤업 의심 규칙의 경계."""

from __future__ import annotations

import pytest

from lib import qc_repo
from lib.qc_metrics import THRESHOLDS


def run_row(db, **kw):
    """qc_runs 한 행."""
    args = {"eval_version": "e1", "kind": "weekly", "arm": "base", "design": {"seed": 1}, "n_planned": 3}
    args.update(kw)
    return qc_repo.create_run(db, **args)


def q(db, sql, args=()):
    """조회."""
    return db.call_with_retry(lambda cur: (cur.execute(sql, args or None), list(cur.fetchall()))[1])


def sample(utt, spk="sA", **kw):
    """측정 행."""
    return {"utt_id": utt, "speaker_id": spk, "stratum": 0, "weight": 1.0, "cer": 0.0, "bad_flag": 0, "leak_flag": 0, "tail_flag": 0, "repeat_flag": 0,
            "collapse_flag": 0, "empty_flag": 0, "leak_chance": 0.0, **kw}


def test_create_get_status_and_counts(mdb):
    """run 생성(planned) → get_run(design 은 dict) → 상태 전이(started_at 은 처음 한 번 · finished_at 은 done/failed) → 카운트 갱신. 잘못된 arm·status 는 ValueError."""
    rid = run_row(mdb)
    r = qc_repo.get_run(mdb, rid)
    assert r["status"] == "planned" and r["design"] == {"seed": 1} and r["started_at"] is None and r["n_planned"] == 3
    qc_repo.set_run_status(mdb, rid, "running", design_patch={"adapter": {"name": "x"}})
    r = qc_repo.get_run(mdb, rid)
    assert r["status"] == "running" and r["started_at"] is not None and r["finished_at"] is None and r["design"] == {"seed": 1, "adapter": {"name": "x"}}
    first = r["started_at"]
    qc_repo.set_run_status(mdb, rid, "running")
    assert qc_repo.get_run(mdb, rid)["started_at"] == first
    qc_repo.insert_samples(mdb, rid, "base", [sample(1), sample(2, read_error="boom", cer=None)])
    assert qc_repo.refresh_run_counts(mdb, rid) == {"n_measured": 2, "n_error": 1}
    qc_repo.set_run_status(mdb, rid, "failed", error="E")
    r = qc_repo.get_run(mdb, rid)
    assert r["status"] == "failed" and r["error"] == "E" and r["finished_at"] is not None and r["n_error"] == 1
    assert qc_repo.get_run(mdb, 99999) is None
    with pytest.raises(ValueError):
        run_row(mdb, arm="nope")
    with pytest.raises(ValueError):
        qc_repo.set_run_status(mdb, rid, "weird")
    with pytest.raises(ValueError):
        qc_repo.insert_samples(mdb, rid, "base", [sample(3)], th_version=99)
    assert qc_repo.insert_samples(mdb, rid, "base", []) == 0


def test_insert_samples_is_idempotent_upsert(mdb):
    """같은 (run, utt) 를 다시 넣으면 행이 늘지 않고 측정값만 갱신된다 · measured_in_run·measured_utts(오류 행 제외, 판별)."""
    a, b = run_row(mdb), run_row(mdb, eval_version="e2")
    qc_repo.insert_samples(mdb, a, "base", [sample(1, cer=0.5), sample(2, read_error="x", cer=None)])
    qc_repo.insert_samples(mdb, a, "base", [sample(1, cer=0.1)])
    assert q(mdb, "SELECT COUNT(*) AS n FROM qc_samples WHERE run_id=%s", (a,))[0]["n"] == 2 and q(mdb, "SELECT cer FROM qc_samples WHERE utt_id=1")[0]["cer"] == pytest.approx(0.1)
    assert qc_repo.measured_in_run(mdb, a) == {1, 2} and qc_repo.measured_in_run(mdb, b) == set()
    qc_repo.insert_samples(mdb, b, "base", [sample(7)])
    assert qc_repo.measured_utts(mdb, "e1", "sA") == {1} and qc_repo.measured_utts(mdb, "e2", "sA") == {7} and qc_repo.measured_utts(mdb, "e1", "other") == set()
    last = qc_repo.last_measured_by_speaker(mdb, "e1")
    assert set(last) == {"sA"} and qc_repo.last_measured_by_speaker(mdb, "zzz") == {}


@pytest.mark.parametrize("n_leak,chance,n,n_bad,leak_s,bad_s", [
    (3, 0.9, 10, 1, 1, 0),      # 누출 3 > 3×0.9=2.7 → 의심
    (3, 1.0, 10, 1, 0, 0),      # 3 > 3.0 아니다(초과여야 한다)
    (2, 0.0, 10, 1, 0, 0),      # 누출 < 3
    (0, 0.0, 10, 2, 0, 1),      # 불량 2/10 = 0.20 → 의심(이상)
    (0, 0.0, 10, 1, 0, 0),
    (0, 0.0, 9, 9, 0, 0),       # n < 10 이면 불량 화자 판단을 안 한다
])
def test_roll_suspect_boundaries(mdb, n_leak, chance, n, n_bad, leak_s, bad_s):
    """롤업 의심 규칙의 경계(임계는 THRESHOLDS v1): 누출 ≥ 3 이고 > 3×우연 기대치 합 · 불량률 ≥ 0.20 이고 n ≥ 10."""
    rid = run_row(mdb)
    rows = []
    for i in range(n):
        rows.append(sample(i + 1, bad_flag=int(i < n_bad), leak_flag=int(i < n_leak), leak_chance=chance / max(1, n_leak) if i < n_leak else 0.0,
                           cer=0.5 if i < n_bad else 0.0))
    qc_repo.insert_samples(mdb, rid, "base", rows)
    assert qc_repo.build_roll(mdb, rid) == 1
    r = q(mdb, "SELECT * FROM qc_speaker_roll WHERE run_id=%s", (rid,))[0]
    assert r["suspect_leak"] == leak_s and r["suspect_bad"] == bad_s and r["n"] == n and r["n_bad"] == n_bad
    assert qc_repo.suspect_speakers(mdb, rid) == (["sA"] if leak_s or bad_s else [])
    th = THRESHOLDS[1]
    assert (th["suspect_leak_min"], th["suspect_leak_ratio"], th["suspect_bad_rate"], th["suspect_bad_min"]) == (3, 3.0, 0.20, 10)


@pytest.mark.parametrize("chances,suspect", [
    ((0.5, 0.5, 0.0), 0),       # 합 1.0 → 3 배 = 정확히 3 — 누출 3 은 「초과」가 아니다(경계 포함이면 의심이 되는 뮤턴트를 잡는다 — 이진 정확한 값만 쓴다)
    ((0.5, 0.25, 0.0), 1),      # 합 0.75 → 3 배 2.25 < 3 → 의심
    ((0.5, 0.5, 0.25), 0),      # 합 1.25 → 3.75 ≥ 3
    ((0.25, 0.25, 0.25), 1),    # 합 0.75
    ((0.0, 0.0, 0.0), 1),
])
def test_roll_suspect_leak_three_times_is_strict(mdb, chances, suspect):
    """suspect_leak 은 누출 수 > 3 × Σ우연 기대치"""

    rid = run_row(mdb)
    qc_repo.insert_samples(mdb, rid, "base", [sample(i + 1, leak_flag=1, leak_chance=c) for i, c in enumerate(chances)] + [sample(10 + i) for i in range(7)])
    qc_repo.build_roll(mdb, rid)
    r = q(mdb, "SELECT n_leak, leak_chance_exp, suspect_leak FROM qc_speaker_roll WHERE run_id=%s", (rid,))[0]
    assert r["n_leak"] == 3 and r["leak_chance_exp"] == sum(chances) and r["suspect_leak"] == suspect


def test_measured_utts_arms_argument(mdb):
    """measured_utts 의 arms: 지정한 암 기록만 · 빈 목록은 빈 집합 · None 은 모든 암(QE1-01)."""
    a, b = run_row(mdb), run_row(mdb, arm="risk")
    qc_repo.insert_samples(mdb, a, "base", [sample(1), sample(2)])
    qc_repo.insert_samples(mdb, b, "risk", [sample(2), sample(3)])
    assert qc_repo.measured_utts(mdb, "e1", "sA") == {1, 2, 3} and qc_repo.measured_utts(mdb, "e1", "sA", ("base",)) == {1, 2}
    assert qc_repo.measured_utts(mdb, "e1", "sA", ("risk",)) == {2, 3} and qc_repo.measured_utts(mdb, "e1", "sA", qc_repo.BASE_ARMS) == {1, 2}
    assert qc_repo.measured_utts(mdb, "e1", "sA", ()) == set()


def test_roll_cer_mean_is_capped_and_errors_counted(mdb):
    """cer_mean 은 발화별 min(1, cer) 평균(1 초과 CER 이 평균을 부풀리지 않는다) · 읽기 실패 행은 n 이 아니라 n_error · 가중치 합은 성공 행만."""
    rid = run_row(mdb)
    qc_repo.insert_samples(mdb, rid, "base", [sample(1, cer=3.0, weight=2.0), sample(2, cer=0.0, weight=2.0), sample(3, read_error="x", cer=None, weight=9.0)])
    qc_repo.build_roll(mdb, rid)
    r = q(mdb, "SELECT * FROM qc_speaker_roll")[0]
    assert r["cer_mean"] == pytest.approx(0.5) and r["n"] == 2 and r["n_error"] == 1 and r["weight_sum"] == 4.0 and r["spk_sim_mean"] is None


def test_table_counts_and_chunked(mdb):
    """table_counts: qc_* 행 수 · chunked: 나누기."""
    assert qc_repo.table_counts(mdb) == {"qc_runs": 0, "qc_samples": 0, "qc_speaker_roll": 0}
    assert list(qc_repo.chunked([1, 2, 3, 4, 5], 2)) == [[1, 2], [3, 4], [5]]
