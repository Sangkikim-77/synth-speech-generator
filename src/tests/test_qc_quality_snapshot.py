"""품질 스냅샷 스크립트(`scripts.qc_quality_snapshot`) — DB 없는 순수 로직 + 가짜 DB 계층.

고정하는 성질: 구간(cer_bin)·분위수·평균 · 이상 = CER>0.2 ∪ 끝 잘림 ∪ 반복 ∪ 붕괴 ∪ 빈 소리(**누출 제외**) · 등급 경계(`>=`·n<100 보류) · 누출 화자 ·
재검사 보정(전수검사 행을 빼고 발화당 최신 1행을 더한다 — 「직접 최신 행으로 센 값」과 같다) · 읽기 전용 SQL 만 · 플레이스홀더 수 = 인자 수 ·
체크포인트 이어 받기·지문 · 일부 라운드 실패 시 complete=false · 어제 대비 · stage0 기준 재계산 · 상수가 `lib.qc_metrics`·`lib.qc_judge` 와 같은 값.
"""

from __future__ import annotations

import json
import re

import pytest

from lib import qc_judge, qc_metrics
from scripts import qc_quality_snapshot as qs
from scripts.qc_quality_snapshot import Acc, Params, SnapshotError

P = Params()


def row(utt=1, spk="a", run=1, cer=0.0, ev="w3gpu-2", at="2026-11-25 10:00:00", tv=2, **flags):
    """측정 행(플래그 6개 기본 0)."""
    r = {"utt_id": utt, "speaker_id": spk, "run_id": run, "measured_at": at, "read_error": None, "threshold_version": tv, "cer": cer, "eval_version": ev, "alive": True,
         **{c: 0 for c in qs.FLAG_COLS}}
    r.update(flags)
    return r


def acc_of(rows):
    """측정 행들 → 화자별 합(직접 센 값)."""
    out: dict[str, Acc] = {}
    for r in rows:
        out.setdefault(r["speaker_id"], Acc()).add_group(qs.group_of_row(r))
    return out


def snap(acc):
    """비교용 — 합들의 JSON(0 인 구간 제외 · 실수는 반올림: 더하고 뺀 합의 부동소수 잔여 무시)."""
    out = {}
    for s, a in sorted(acc.items()):
        d = a.to_json()
        out[s] = {k: (round(v, 9) if isinstance(v, float) else v) for k, v in d.items()}
    return out


# ---------------------------------------------------------------- 구간 · 분위수 · 평균


def test_cer_bin_boundaries():
    """0 은 따로(-1) · NULL 은 None · 0.001 폭 · 5 이상은 한 구간."""
    assert qs.cer_bin(None) is None and qs.cer_bin(0) == -1 and qs.cer_bin(0.0) == -1
    assert qs.cer_bin(0.0004) == 0 and qs.cer_bin(0.001) == 1 and qs.cer_bin(0.2) == 200 and qs.cer_bin(1.0) == 1000
    assert qs.cer_bin(5.0) == 5000 and qs.cer_bin(50.0) == 5000
    assert qs.bin_value(-1) == 0.0 and qs.bin_value(200) == 0.2


def test_hist_quantile_nearest_rank():
    """순위 ⌈q·N⌉ 번째가 든 구간의 대표값. 0 이 절반 넘으면 중앙값은 정확히 0."""
    h = {-1: 60, 50: 30, 400: 10}          # 100 건
    assert qs.hist_quantile(h, 0.5) == 0.0
    assert qs.hist_quantile(h, 0.6) == 0.0 and qs.hist_quantile(h, 0.61) == 0.05
    assert qs.hist_quantile(h, 0.9) == 0.05 and qs.hist_quantile(h, 0.91) == 0.4 and qs.hist_quantile(h, 1.0) == 0.4
    assert qs.hist_quantile({}, 0.5) is None


def test_cer_stats_exact_mean_and_clip():
    """평균은 합에서 정확히(원값 · min(1,cer)). cer 없는 행은 평균에서 빠진다."""
    a = Acc()
    for c in (0.0, 0.5, 3.0, None):
        a.add_group(qs.group_of_row(row(cer=c)))
    s = qs.cer_stats(a)
    assert a.n == 4 and s["cer_n"] == 3
    assert s["cer_mean"] == pytest.approx(3.5 / 3) and s["cer_mean_clip"] == pytest.approx(1.5 / 3)
    assert s["cer_median"] == 0.5 and s["cer_p99"] == 3.0
    assert qs.cer_stats(Acc())["cer_median"] is None


# ---------------------------------------------------------------- 행 → 묶음 · 합


def test_group_of_row_anomaly_excludes_leak_and_counts_null_as_incomplete():
    """이상 = bad ∪ tail ∪ repeat ∪ collapse ∪ empty(누출 제외). 플래그 NULL 은 꺼짐 + incomplete."""
    g = qs.group_of_row(row(leak_flag=1))
    assert g["leak"] == 1 and g["anom"] == 0
    for col, key in (("tail_flag", "tail"), ("repeat_flag", "repeat"), ("collapse_flag", "collapse"), ("empty_flag", "empty"), ("bad_flag", "bad")):
        g = qs.group_of_row(row(**{col: 1}))
        assert g["anom"] == 1 and g[key] == 1
    g = qs.group_of_row(row(tail_flag=1, repeat_flag=1, bad_flag=1))
    assert g["anom"] == 1 and g["tail"] == g["repeat"] == g["bad"] == 1       # 겹쳐도 이상은 한 건
    g = qs.group_of_row(row(tail_flag=None))
    assert g["incomplete"] == 1 and g["anom"] == 0
    assert qs.group_of_row(row())["incomplete"] == 0


def test_group_of_row_threshold_and_eps():
    """임계판 1·2 합, 그 밖은 other 로 센다. CER>0.2 는 EPS 를 더해 비교(FLOAT 0.2000000029 는 0.2 로 본다)."""
    assert qs.group_of_row(row(tv=1))["tv1"] == 1 and qs.group_of_row(row(tv=2))["tv2"] == 1
    g = qs.group_of_row(row(tv=3))
    assert g["tv1"] == g["tv2"] == 0
    assert qs.group_of_row(row(cer=0.2000000029))["bad_eps"] == 0 and qs.group_of_row(row(cer=0.2001))["bad_eps"] == 1
    assert qs.group_of_row(row(cer=None))["cer_n"] == 0 and qs.group_of_row(row(cer=None))["b"] is None


def test_acc_add_subtract_merge_json_roundtrip():
    """더한 뒤 빼면 원래 값 · merge = 합 · JSON 왕복 · 음수 검출."""
    a = Acc()
    g1, g2 = qs.group_of_row(row(cer=0.0, leak_flag=1)), qs.group_of_row(row(cer=0.5, tail_flag=1))
    a.add_group(g1)
    a.add_group(g2)
    a.add_group(g2, -1)
    assert a.n == 1 and a.leak == 1 and a.tail == 0 and a.hist == {-1: 1, 500: 0}
    b = Acc.from_json(json.loads(json.dumps(a.to_json())))
    assert b.n == 1 and b.hist == {-1: 1} and b.negatives() == []
    c = Acc()
    c.merge(a)
    c.merge(b)
    assert c.n == 2 and c.leak == 2 and c.hist[-1] == 2
    a.add_group(g2, -1)
    assert "tail" in a.negatives() and "hist[500]" in a.negatives()


# ---------------------------------------------------------------- 등급 · 누출


@pytest.mark.parametrize("n,anom,want", [(99, 99, "hold"), (100, 0, "good"), (100, 0.99, "good"), (1000, 9, "good"), (1000, 10, "caution"), (1000, 29, "caution"), (1000, 30, "bad"),
                                          (100, 100, "bad"), (0, 0, "hold")])
def test_grade_boundaries_inclusive(n, anom, want):
    """n<100 보류 · 이상 비율 1 % 이상 주의 · 3 % 이상 불량 — 경계값은 위 등급."""
    assert qs.grade_of(Acc(n=n, anom=int(anom)), P) == want


def test_grade_uses_params():
    """경계는 인자로 바뀐다."""
    p = Params(min_n=10, caution_rate=0.1, bad_rate=0.5)
    assert qs.grade_of(Acc(n=10, anom=1), p) == "caution" and qs.grade_of(Acc(n=10, anom=5), p) == "bad" and qs.grade_of(Acc(n=9, anom=9), p) == "hold"


def test_params_validate():
    """경계 순서·범위."""
    for bad in (Params(min_n=0), Params(caution_rate=0.05, bad_rate=0.01), Params(caution_rate=0), Params(leak_rate=0), Params(hist_edges=(0.1, 0.2)),
                Params(hist_edges=(0, 0.1, 0.1)), Params(hist_edges=(0,))):
        with pytest.raises(SnapshotError):
            bad.validate()
    P.validate()


def test_leak_speaker_and_stage0_class():
    """누출 화자 = n≥min_n 이고 누출률≥1 %. stage0 분류는 min_n 1000 · 1 % · 0.15 %."""
    assert qs.is_leak_speaker(Acc(n=100, leak=1), P) and not qs.is_leak_speaker(Acc(n=100, leak=0), P) and not qs.is_leak_speaker(Acc(n=99, leak=99), P)
    assert qs.stage0_leak_class(Acc(n=999, leak=500)) == "LOW_N"
    assert qs.stage0_leak_class(Acc(n=10000, leak=100)) == "SUSPECT_REF" and qs.stage0_leak_class(Acc(n=10000, leak=15)) == "WATCH" and qs.stage0_leak_class(Acc(n=10000, leak=14)) == "OK"


def test_nearest_rank_and_rate_histogram():
    """분위수·구간 분포(경계값은 위 구간, 마지막은 열린 구간)."""
    v = [0.0, 0.0, 0.01, 0.02, 0.5]
    assert qs.nearest_rank(v, 0.5) == 0.01 and qs.nearest_rank(v, 1.0) == 0.5 and qs.nearest_rank([], 0.5) is None
    h = qs.rate_histogram(v, (0.0, 0.01, 0.03))
    assert [(x["lo"], x["hi"], x["speakers"]) for x in h] == [(0.0, 0.01, 2), (0.01, 0.03, 2), (0.03, None, 1)]
    assert sum(x["speakers"] for x in h) == len(v)


# ---------------------------------------------------------------- 재검사 보정


def test_pick_latest_by_time_then_run_and_skips_read_error():
    """(measured_at, run_id) 최대 · 읽기 오류 행은 제외 · 유효 행이 없으면 None."""
    a = row(run=5, at="2026-11-25 09:00:00")
    b = row(run=3, at="2026-11-25 10:00:00")
    c = row(run=9, at="2026-11-25 11:00:00") | {"read_error": "x"}
    assert qs.pick_latest([a, b, c]) is b
    d = row(run=7, at="2026-11-25 10:00:00")
    assert qs.pick_latest([b, d]) is d
    assert qs.pick_latest([c]) is None and qs.pick_latest([]) is None


def test_override_equals_direct_latest_count():
    """핵심 성질 — 전수검사 합에 보정을 적용한 값 = 발화당 최신 1행으로 직접 센 값. 재검사로 고쳐진 발화·재검사에서 또 걸린 발화·재검사만 있는 발화·재검사 안 한 발화."""
    base1 = row(utt=1, run=1, cer=0.6, bad_flag=1, tail_flag=1)                                              # 재검사로 고쳐짐
    re1 = row(utt=1, run=100, cer=0.0, ev="w3gpu-retest", at="2026-11-25 12:00:00")
    base2 = row(utt=2, run=1, cer=0.3, bad_flag=1)                                                          # 재검사에서도 걸림(다른 CER)
    re2 = row(utt=2, run=101, cer=0.4, bad_flag=1, ev="w3gpu-retest", at="2026-11-25 12:00:00")
    only = row(utt=3, run=102, cer=0.9, bad_flag=1, ev="w3gpu-retest", at="2026-11-25 12:00:00", spk="b")    # 전수검사에 없는 발화
    plain = row(utt=4, run=2, cer=0.1)                                                                      # 재검사 안 함
    base_rows = [base1, base2, plain]
    acc = acc_of(base_rows)
    st = qs.apply_retest_override(acc, [base1, re1, base2, re2, only])
    assert st == {"utts": 3, "overridden_by_retest": 3, "retest_only": 1, "base_duplicate": 0, "not_alive": 0, "no_valid_row": 0}
    want = acc_of([re1, re2, only, plain])
    got = {s: a for s, a in acc.items() if a.n}
    assert snap(got) == snap({s: a for s, a in want.items() if a.n})
    assert all(a.negatives() == [] for a in acc.values())


def test_override_edge_cases():
    """재검사가 전수검사보다 앞선 시각이면 전수검사 행이 최신(변화 없음) · 살아 있지 않은 발화는 건드리지 않음 · 읽기 오류뿐이면 무시 · 전수검사 중복 행은 모두 뺀다."""
    base = row(utt=1, run=1, cer=0.5, bad_flag=1, at="2026-11-25 12:00:00")
    old_re = row(utt=1, run=50, cer=0.0, ev="w3gpu-retest", at="2026-11-25 08:00:00")
    acc = acc_of([base])
    st = qs.apply_retest_override(acc, [base, old_re])
    assert acc["a"].n == 1 and acc["a"].bad == 1 and st["overridden_by_retest"] == 0
    dead = [r | {"alive": False} for r in (row(utt=2, cer=0.5), row(utt=2, run=60, ev="w3gpu-retest"))]
    acc2: dict[str, Acc] = {}
    assert qs.apply_retest_override(acc2, dead)["not_alive"] == 1 and acc2 == {}
    err = row(utt=3, run=70, ev="w3gpu-retest") | {"read_error": "boom"}
    assert qs.apply_retest_override({}, [err])["no_valid_row"] == 1
    d1, d2, r3 = row(utt=4, run=1, cer=0.5, bad_flag=1), row(utt=4, run=2, cer=0.5, bad_flag=1), row(utt=4, run=80, cer=0.0, ev="w3gpu-retest", at="2026-11-26 00:00:00")
    acc3 = acc_of([d1, d2])
    st3 = qs.apply_retest_override(acc3, [d1, d2, r3])
    assert st3["base_duplicate"] == 1 and acc3["a"].n == 1 and acc3["a"].bad == 0


# ---------------------------------------------------------------- SQL


def test_all_sql_read_only_and_placeholders():
    """생성 SQL 은 모두 SELECT, 플레이스홀더 수 = 인자 수, 이상 SQL 에 누출 열이 없고, 힌트·MAX_EXECUTION_TIME 이 붙는다."""
    g = qs.group_sql("FORCE INDEX (PRIMARY)", 5000, True)
    assert g.count("%s") == 2 and "MAX_EXECUTION_TIME(5000)" in g and "FORCE INDEX (PRIMARY)" in g and "JOIN utterances u" in g and "read_error IS NULL" in g
    anom = re.search(r"SUM\((q\.tail_flag = 1[^)]*)\) anom", g)
    assert anom and "leak_flag" not in anom.group(1)
    assert "JOIN utterances" not in qs.group_sql("", 1000, False) and "FORCE INDEX" not in qs.group_sql("", 1000, False)
    for sql, n in ((qs.runs_sql(), 2), (qs.skipped_runs_sql(), 2), (qs.retest_ids_sql(), 1), (qs.candidate_rows_sql(3), 3), (qs.alive_ids_sql(3), 3), (qs.dup_rows_sql(3), 3),
                   (qs.run_utt_sample_sql(10), 1), (qs.qc_fail_sql(), 1)):
        assert sql.count("%s") == n and sql.lstrip().upper().startswith("SELECT")
    for f in (qs.candidate_rows_sql, qs.alive_ids_sql, qs.dup_rows_sql):
        with pytest.raises(ValueError):
            f(0)


def test_fetch_rejects_write_sql():
    """쓰는 문장은 DB 에 닿기 전에 거부."""
    class Never:
        def call_with_retry(self, fn):
            raise AssertionError("닿으면 안 된다")

    for sql in ("DELETE FROM qc_samples", "UPDATE qc_runs SET status='x'", "INSERT INTO qc_runs VALUES (1)", "DROP TABLE qc_samples"):
        with pytest.raises(Exception, match="읽기 전용"):
            qs._fetch(Never(), sql)


def test_constants_match_sources():
    """상수가 정본과 같다 — 임계판 키 · bad_cer 0.2 · 재검사 이름 · 이상 열 = UNION_FLAGS 에서 누출만 뺀 것 · 소진 접두."""
    assert tuple(qs.TV_KEYS) == tuple(sorted(qc_metrics.THRESHOLDS))
    assert all(v["bad_cer"] == qs.CER_BAD for v in qc_metrics.THRESHOLDS.values())
    assert qs.EVAL_RETEST == qc_judge.RETEST_EVAL_VERSION == "w3gpu-retest" and qs.EVAL_BASE == "w3gpu-2" and qs.CER_EPS == qc_judge.CER_EPS
    assert set(qs.ANOMALY_COLS) == {c for _, c in qc_judge.UNION_FLAGS} - {"leak_flag"} and len(qs.ANOMALY_COLS) == 5
    assert qs.REFUSED_LIKE.startswith("재시도 불가") and qs.REFUSED_LIKE.endswith("%")


# ---------------------------------------------------------------- 가짜 DB


class FakeCursor:
    """SQL 의 머리말로 준비된 결과를 낸다."""

    def __init__(self, db):
        self.db, self.res = db, []

    def execute(self, sql, args=None):
        self.db.sqls.append((sql, args))
        assert sql.lstrip().upper().startswith("SELECT"), sql
        n_ph = sql.count("%s")
        assert n_ph == len(args or ()), (n_ph, args)
        d = self.db
        if "GROUP BY q.speaker_id, b" in sql:
            rid = args[-1]
            if rid in d.fail_runs:
                raise RuntimeError("timeout")
            self.res = list(d.groups.get(rid, []))
        elif "status <> 'done'" in sql:
            self.res = d.skipped
        elif "FROM qc_runs WHERE status = 'done'" in sql:
            self.res = d.runs
        elif "FROM speakers" in sql:
            self.res = [{"speaker_id": s} for s in d.speakers]
        elif "FROM utt_failures" in sql:
            self.res = d.qcfail
        elif "DISTINCT q.utt_id" in sql:
            self.res = [{"utt_id": u} for u in d.retest_ids]
        elif "FROM utterances WHERE" in sql:
            self.res = [{"utt_id": u} for u in args if u in d.alive]
        elif "CAST(q.cer" in sql:
            self.res = [r for r in d.rows if r["utt_id"] in set(args)]
        elif "SELECT q.utt_id, q.run_id FROM" in sql:
            self.res = [{"utt_id": r["utt_id"], "run_id": r["run_id"]} for r in d.rows if r["utt_id"] in set(args)]
        elif "ORDER BY utt_id LIMIT" in sql:
            self.res = [{"utt_id": r["utt_id"]} for r in d.rows if r["run_id"] == args[0]]
        else:
            raise AssertionError(f"모르는 SQL: {sql[:60]}")

    def fetchall(self):
        return self.res


class FakeDb:
    """Db 의 call_with_retry 만 흉내."""

    def __init__(self, runs, groups, *, speakers=("a", "b", "z"), rows=(), retest_ids=(), alive=(), qcfail=(), skipped=(), fail_runs=()):
        self.runs = runs
        self.groups, self.speakers, self.rows, self.retest_ids, self.alive = groups, list(speakers), list(rows), list(retest_ids), set(alive)
        self.qcfail, self.skipped, self.fail_runs = list(qcfail), list(skipped), set(fail_runs)
        self.sqls: list = []

    def call_with_retry(self, fn):
        return fn(FakeCursor(self))

    def close(self):
        pass


def grp(spk, b, n, **kw):
    """SQL 묶음 행 하나(기본 0)."""
    g = {"speaker_id": spk, "b": b, "n": n, **{k: 0 for k in qs.GROUP_FIELDS if k != "n"}, "cer_sum": 0.0, "cer_sum_clip": 0.0}
    g.update(kw)
    return g


def world(**kw):
    """전수검사 2 라운드 + 재검사 1 라운드. 화자 a(n=200: 이상 2 → 1 %), b(n=200: 이상 8 → 4 %), z(n=50 → 보류)."""
    runs = [{"run_id": 1, "eval_version": "w3gpu-2", "n_measured": 0}, {"run_id": 2, "eval_version": "w3gpu-2", "n_measured": 0}, {"run_id": 9, "eval_version": "w3gpu-retest", "n_measured": 0}]
    groups = {1: [grp("a", -1, 100, cer_n=100, anom=0, tv2=100), grp("a", 300, 1, cer_n=1, cer_sum=0.3, cer_sum_clip=0.3, bad=1, bad_eps=1, anom=1, tv2=1, leak=2),
                  grp("b", -1, 96, cer_n=96, tv2=96), grp("b", 500, 4, cer_n=4, cer_sum=2.0, cer_sum_clip=2.0, bad=4, bad_eps=4, anom=4, tv2=4)],
              2: [grp("a", -1, 98, cer_n=98, tv2=98), grp("a", 50, 1, cer_n=1, cer_sum=0.05, cer_sum_clip=0.05, tail=1, anom=1, tv2=1),
                  grp("b", -1, 96, cer_n=96, tv2=96), grp("b", 800, 4, cer_n=4, cer_sum=3.2, cer_sum_clip=3.2, collapse=4, bad=4, bad_eps=4, anom=4, tv2=4),
                  grp("z", -1, 50, cer_n=50, tv2=50)]}
    return FakeDb(runs, groups, **kw)


# ---------------------------------------------------------------- 수집 · 체크포인트


def test_collect_base_resumes_from_checkpoint_and_fingerprint(tmp_path):
    """같은 지문이면 두 번째는 쿼리 0 · 합은 같다. 지문(alive)이 다르면 처음부터. 대상에 없는 라운드가 체크포인트에 있으면 처음부터."""
    db = world()
    acc1, failed, queried = qs.collect_base(db, db.runs[:2], tmp_path, P, "", 1000, True, 0, 1)
    assert failed == [] and queried == [1, 2] and acc1["a"].n == 200 and acc1["b"].n == 200 and acc1["z"].n == 50
    n_q = len(db.sqls)
    acc2, _, queried2 = qs.collect_base(db, db.runs[:2], tmp_path, P, "", 1000, True, 0, 1)
    assert queried2 == [] and len(db.sqls) == n_q and snap(acc2) == snap(acc1)
    _, _, q3 = qs.collect_base(db, db.runs[:2], tmp_path, P, "", 1000, False, 0, 1)
    assert q3 == [1, 2]
    _, _, q4 = qs.collect_base(db, db.runs[1:2], tmp_path, P, "", 1000, False, 0, 1)    # 체크포인트(1·2)에 대상 밖 라운드 1 이 있다
    assert q4 == [2]


def test_collect_base_failed_run_recorded_and_others_continue(tmp_path):
    """한 라운드가 실패해도 나머지는 센다 · 실패는 기록 · 다시 실행하면 실패분만 이어 받는다."""
    db = world(fail_runs=(1,))
    acc, failed, queried = qs.collect_base(db, db.runs[:2], tmp_path, P, "", 1000, True, 0, 0)
    assert failed == [{"run_id": 1, "error": "RuntimeError"}] and queried == [2] and acc["a"].n == 99
    db.fail_runs.clear()
    acc2, failed2, queried2 = qs.collect_base(db, db.runs[:2], tmp_path, P, "", 1000, True, 0, 0)
    assert failed2 == [] and queried2 == [1] and acc2["a"].n == 200 and acc2["b"].n == 200


def test_collect_base_db_unavailable_saves_checkpoint(tmp_path):
    """DB 불가는 전파하되 그때까지의 합은 체크포인트로 남긴다."""
    from lib.errors import DBUnavailable

    db = world()
    orig = db.call_with_retry
    state = {"n": 0}

    def flaky(fn):
        if any("GROUP BY" in s for s, _ in db.sqls) and state["n"] == 0:
            state["n"] = 1
            raise DBUnavailable("down")
        return orig(fn)

    db.call_with_retry = flaky
    with pytest.raises(DBUnavailable):
        qs.collect_base(db, db.runs[:2], tmp_path, P, "", 1000, True, 0, 0)
    done, acc = qs.load_checkpoint(tmp_path / "checkpoint.json", P.fingerprint(True, ""))
    assert done == {1} and acc["a"].n == 101
    assert qs.load_checkpoint(tmp_path / "nope.json", {}) == (set(), {})
    (tmp_path / "bad.json").write_text("{깨짐", encoding="utf-8")
    assert qs.load_checkpoint(tmp_path / "bad.json", {}) == (set(), {})


def test_collect_retest_override_via_fake_db():
    """재검사 발화의 모든 행을 모아(대상 라운드만) 살아 있는지 붙여 보정한다 — 대상 아닌 라운드(audit)의 행은 무시."""
    b1, r1 = row(utt=1, run=1, cer=0.6, bad_flag=1), row(utt=1, run=9, cer=0.0, ev="x", at="2026-11-25 12:00:00")
    audit = row(utt=1, run=500, cer=0.9, bad_flag=1, at="2026-11-26 00:00:00")           # run 500 은 대상 라운드 표에 없다
    db = FakeDb([], {}, rows=[b1, r1, audit], retest_ids=[1], alive=[1])
    acc = acc_of([b1])
    st = qs.collect_retest_override(db, acc, {1: "w3gpu-2", 9: "w3gpu-retest"}, chunk=1)
    assert st["utts"] == 1 and st["overridden_by_retest"] == 1 and st["retest_utts"] == 1
    assert acc["a"].n == 1 and acc["a"].bad == 0 and acc["a"].hist == {-1: 1, 600: 0}


def test_check_base_duplicates_and_sample_runs():
    """전수검사 라운드에 2행 이상인 발화를 세고, 표본 라운드는 처음·가운데·마지막."""
    rows = [row(utt=1, run=1), row(utt=1, run=2), row(utt=2, run=1), row(utt=2, run=9, ev="w3gpu-retest")]
    db = FakeDb([], {}, rows=rows)
    out = qs.check_base_duplicates(db, [1, 2], [1], limit=10, chunk=1)
    assert out["sampled_utts"] == 2 and out["duplicate_utts"] == 1      # utt 1 만(utt 2 의 두 번째 행은 재검사 라운드)
    assert qs.sample_run_ids([1, 2, 3, 4, 5]) == [1, 3, 5] and qs.sample_run_ids([7]) == [7] and qs.sample_run_ids([]) == []


# ---------------------------------------------------------------- stage0 · 어제 대비


def write_stage0(d):
    """가짜 stage0 폴더: 화자 a(n=1000 · 누출 20 · bad_cer 10), 화자 b(n=1000, 이상 40). 이상 목록에는 누출뿐인 행도 있다."""
    d.mkdir(parents=True)
    spk = ["speaker_id\tn\tleak\ttail\trepeat\tcollapse\tempty\tbad_cer", "a\t1000\t20\t0\t0\t0\t0\t10", "b\t1000\t0\t30\t0\t0\t0\t10"]
    (d / "speaker_candidates.tsv").write_text("\n".join(spk) + "\n", encoding="utf-8")
    utt = ["run_id\tutt_id\tspeaker_id\tkinds"] + [f"1\t{i}\ta\tbad_cer" for i in range(10)] + [f"1\t{100 + i}\ta\tleak" for i in range(20)] + [f"1\t{200 + i}\tb\ttail,bad_cer" for i in range(40)]
    (d / "utterance_candidates.tsv").write_text("\n".join(utt) + "\n", encoding="utf-8")
    (d / "summary.json").write_text(json.dumps({"runs": {"n": 2}, "measured": 2000, "speaker_class_counts": {"SUSPECT_REF": 1}, "params": {"min_n": 1000}}), encoding="utf-8")


def test_load_stage0_recomputes_same_definition(tmp_path):
    """이상 = 누출뿐인 행 제외 · 등급·누출 화자는 같은 경계로 다시 계산 · 파일 없으면 None."""
    write_stage0(tmp_path / "s0")
    b = qs.load_stage0(tmp_path / "s0", P)
    assert b["overall"]["measured"] == 2000 and b["overall"]["anomaly"] == 50 and b["overall"]["leak"] == 20 and b["overall"]["leak_speakers"] == 1
    assert b["speakers"]["a"]["grade"] == "caution" and b["speakers"]["b"]["grade"] == "bad"          # a: 10/1000 = 1 % · b: 40/1000 = 4 %
    assert b["overall"]["grade_counts"] == {"good": 0, "caution": 1, "bad": 1, "hold": 0} and b["info"]["speaker_class_counts"] == {"SUSPECT_REF": 1}
    assert qs.load_stage0(tmp_path / "none", P) is None
    (tmp_path / "s0" / "summary.json").write_text("{깨짐", encoding="utf-8")
    assert qs.load_stage0(tmp_path / "s0", P)["info"] == {}


def test_find_previous_change_and_comparable(tmp_path):
    """이전 스냅샷 = 이름이 앞서고 complete=true 인 가장 늦은 폴더(불완전·깨진 것 건너뜀) · 변화 · 기준 다르면 사유."""
    root = tmp_path / "q"
    for name, complete in (("2026-11-23", True), ("2026-11-24", False), ("2026-11-26", True)):
        (root / name).mkdir(parents=True)
        (root / name / "summary.json").write_text(json.dumps({"complete": complete, "daily": {"bad_speakers": 3}}), encoding="utf-8")
    (root / "2026-11-22").mkdir()
    (root / "2026-11-22" / "summary.json").write_text("{깨짐", encoding="utf-8")
    cur = root / "2026-11-25"
    assert qs.find_previous(cur).name == "2026-11-23"
    assert qs.find_previous(root / "2026-11-20") is None and qs.find_previous(tmp_path / "없음" / "x") is None
    assert qs.find_previous(cur, root / "2026-11-26").name == "2026-11-26" and qs.find_previous(cur, root / "없음") is None
    ch = qs.change_block({"bad_speakers": 5, "overall_anomaly_rate": 0.02, "x": None}, {"bad_speakers": 3, "overall_anomaly_rate": None})
    assert ch["bad_speakers"] == {"prev": 3, "now": 5, "change": 2} and ch["overall_anomaly_rate"]["change"] is None and ch["x"]["change"] is None
    assert qs.comparable_reasons({"bounds": {"a": 1}, "definition_version": 1}, {"bounds": {"a": 2}, "definition_version": 1}) == ["bounds 다름"]
    assert qs.comparable_reasons({"bounds": 1}, {"bounds": 1}) == []


# ---------------------------------------------------------------- 조립 · 전체 흐름


def test_run_snapshot_end_to_end(tmp_path):
    """전체: 합 · 등급 · stage0 비교 · 어제 대비 · 파일 3개 · 세지 않은 라운드 기록(재검사 보정은 아래 일관 세계 시험이 맡는다)."""
    db = world(qcfail=[{"speaker_id": "b", "requested": 5, "failed_again": 2, "exhausted": 1}], skipped=[{"eval_version": "w3gpu-2", "status": "running", "runs": 6}])
    write_stage0(tmp_path / "s0")
    prev = tmp_path / "q" / "2026-11-24"
    prev.mkdir(parents=True)
    (prev / "summary.json").write_text(json.dumps({"complete": True, "snapshot_date": "2026-11-24", "bounds": {"caution_rate": 0.01, "bad_rate": 0.03, "min_n": 100, "leak_rate": 0.01}, "definition_version": 1,
                                                   "daily": {"bad_speakers": 3, "caution_speakers": 0, "overall_anomaly_rate": 0.05, "leak_speakers": 1, "unfixed_speakers": 2}}), encoding="utf-8")
    out = tmp_path / "q" / "2026-11-25"
    code, s = qs.run_snapshot(db, out, P, hint="", max_ms=1000, alive=True, sleep_sec=0, checkpoint_every=1, run_filter=None, max_runs=None,
                              stage0_dir=tmp_path / "s0", prev_dir=None, today="2026-11-25")
    assert code == 0 and s["complete"] is True and s["runs"]["base_done"] == 2 and s["runs"]["retest_done"] == 1 and s["runs"]["not_counted"][0]["runs"] == 6
    o = s["overall"]
    assert s["retest_override"]["retest_utts"] == 0 and s["negative_after_correction"] == []
    assert o["measured"] == 450 and o["kinds"]["leak"] == 2
    spk = {r.split("\t")[0]: r.split("\t") for r in (out / "speakers.tsv").read_text(encoding="utf-8").splitlines()[1:]}
    assert spk["z"][2] == "hold" and spk["a"][2] == "caution" and spk["b"][2] == "bad"
    assert (out / "summary.json").is_file() and (out / "report.txt").is_file()
    assert s["previous_snapshot"]["date"] == "2026-11-24" and s["previous_snapshot"]["comparable_issues"] == []
    assert s["daily_change"]["bad_speakers"]["prev"] == 3 and "vs_stage0" in s


def test_snapshot_consistent_world_is_complete_and_numbers_right(tmp_path):
    """음수 없는 일관 세계(전수검사 묶음에 재검사 발화가 들어 있다) — complete=true · 5개 숫자 · 소진·고치지 못한 화자 · 누출 화자 · 분포."""
    base5 = row(utt=5, spk="b", run=2, cer=0.8, collapse_flag=1, bad_flag=1)
    re5 = row(utt=5, spk="b", run=9, cer=0.0, ev="w3gpu-retest", at="2026-11-25 12:00:00")
    db = world(rows=[base5, re5], retest_ids=[5], alive=[5],
               qcfail=[{"speaker_id": "b", "requested": 5, "failed_again": 2, "exhausted": 1}, {"speaker_id": "a", "requested": 1, "failed_again": 0, "exhausted": 0}])
    # run 2 의 b 묶음 중 (b, 800, 4 collapse) 에 utt 5 가 들어 있다 — 보정으로 b 의 이상 8 → 7, 구간 800 의 4 → 3, 구간 -1 의 96 → 97
    code, s = qs.run_snapshot(db, tmp_path / "o", P, hint="", max_ms=1000, alive=True, sleep_sec=0, checkpoint_every=0, run_filter=None, max_runs=None, stage0_dir=None, prev_dir=None, today="d")
    assert code == 0 and s["complete"] is True and s["negative_after_correction"] == []
    assert [a[-1] for sql, a in db.sqls if "GROUP BY q.speaker_id, b" in sql] == [1, 2]       # 재검사 라운드(9)는 SQL 합에 넣지 않는다 — 보정이 더한다(두 번 세지 않게)
    d = s["daily"]
    assert d["bad_speakers"] == 1 and d["caution_speakers"] == 1 and d["leak_speakers"] == 1 and d["unfixed_speakers"] == 1       # b: 7/200 = 3.5 % bad · failed_again 2
    assert d["overall_anomaly_rate"] == pytest.approx((2 + 7) / 450)
    assert s["unfixed"]["qc_failed_again_total"] == 2 and s["unfixed"]["qc_exhausted_total"] == 1 and s["unfixed"]["caution_or_bad_total"] == 2 and "vs_stage0" not in s
    assert s["speaker_anomaly_rate"]["judged_speakers"] == 2 and s["speaker_anomaly_rate"]["grade_counts"] == {"good": 0, "caution": 1, "bad": 1, "hold": 1}
    assert sum(h["speakers"] for h in s["speaker_anomaly_rate"]["histogram"]) == 2 and "previous_snapshot" not in s
    assert s["overall"]["threshold_versions"]["1"] == 0 and s["overall"]["cer_gt_0_2"] == 1 + 4 + 4 - 1 and s["overall"]["cer_flag_vs_eps_mismatch"] == 0


def test_snapshot_partial_when_run_fails_and_smoke_flags(tmp_path):
    """실패한 라운드가 있으면 exit 4 · complete=false. 스모크(--run-id)도 complete=false 이고 재검사 보정은 건너뛴다. 대상 라운드가 없으면 SnapshotError."""
    db = world(fail_runs=(1,))
    code, s = qs.run_snapshot(db, tmp_path / "a", P, hint="", max_ms=1000, alive=True, sleep_sec=0, checkpoint_every=0, run_filter=None, max_runs=None,
                              stage0_dir=None, prev_dir=None, today="d")
    assert code == 4 and s["complete"] is False and s["runs"]["failed"][0]["run_id"] == 1
    db2 = world()
    code2, s2 = qs.run_snapshot(db2, tmp_path / "b", P, hint="", max_ms=1000, alive=True, sleep_sec=0, checkpoint_every=0, run_filter=[2], max_runs=None,
                                stage0_dir=None, prev_dir=None, today="d")
    assert code2 == 4 and s2["smoke"] is True and "skipped" in s2["retest_override"] and s2["overall"]["measured"] == 249
    with pytest.raises(SnapshotError):
        qs.run_snapshot(world(), tmp_path / "c", P, hint="", max_ms=1000, alive=True, sleep_sec=0, checkpoint_every=0, run_filter=[999], max_runs=None, stage0_dir=None, prev_dir=None, today="d")
    code3, s3 = qs.run_snapshot(world(), tmp_path / "d", P, hint="", max_ms=1000, alive=False, sleep_sec=0, checkpoint_every=0, run_filter=None, max_runs=1, stage0_dir=None, prev_dir=None, today="d")
    assert code3 == 4 and s3["alive_filter"] is False


def test_assemble_zero_measured_speaker_and_report_render():
    """측정이 없는 화자는 n=0 · hold · 비율 None 으로 표에 남는다. 보고 글이 만들어진다."""
    acc = {"a": Acc(n=200, anom=2)}
    rows, s = qs.assemble(acc, ["a", "nobody"], {}, P, None, {"snapshot_date": "d", "complete": True, "runs": {"base_done": 1, "retest_done": 0}})
    by = {r["speaker_id"]: r for r in rows}
    assert by["nobody"]["n"] == 0 and by["nobody"]["grade"] == "hold" and by["nobody"]["anomaly_rate"] is None and by["a"]["grade"] == "caution"
    txt = qs.speakers_tsv(rows, False)
    assert txt.splitlines()[0].startswith("speaker_id\tn\tgrade") and txt.splitlines()[1].startswith("a\t200\tcaution\t2\t0.010000")
    s["daily_change"], s["previous_snapshot"] = qs.change_block(s["daily"], {"bad_speakers": 0}), {"date": "x"}
    rep = qs.render_report(s)
    assert "매일 보는 5개" in rep and "어제(x) 대비" in rep and "CER 없음" in rep
    assert qs.pct(None) == "-" and qs.pct(0.0123, 1) == "1.2%"


# ---------------------------------------------------------------- CLI


def test_main_config_errors_and_run(tmp_path, monkeypatch, capsys):
    """인자 오류는 exit 2. 정상 경로는 가짜 DB 로 파일을 쓰고 exit 0. DB 불가는 exit 3."""
    from lib.errors import DBUnavailable

    monkeypatch.setattr(qs, "load_config", lambda *a, **k: type("C", (), {"db": type("D", (), {"retry_max_sec": 1})()})())
    monkeypatch.setattr(qs, "load_db_creds", lambda *a, **k: None)
    assert qs.main(["--config", "c", "--caution-rate", "0.5", "--bad-rate", "0.1"]) == 2
    assert qs.main(["--config", "c", "--hist-edges", "x,y"]) == 2
    assert qs.main(["--config", "c", "--max-runs", "0"]) == 2
    db = world(rows=[], retest_ids=[])
    monkeypatch.setattr("scripts.purge_trial.make_readonly_db", lambda creds, sec: db)
    out = tmp_path / "o"
    assert qs.main(["--config", "c", "--out-dir", str(out), "--stage0-dir", "", "--sleep-sec", "0", "--date", "2026-11-25"]) == 0
    assert (out / "summary.json").is_file() and "품질 스냅샷 2026-11-25" in capsys.readouterr().out

    def boom(fn):
        raise DBUnavailable("down")

    db2 = world()
    db2.call_with_retry = boom
    monkeypatch.setattr("scripts.purge_trial.make_readonly_db", lambda creds, sec: db2)
    assert qs.main(["--config", "c", "--out-dir", str(tmp_path / "p"), "--stage0-dir", ""]) == 3
    db3 = world(fail_runs=())
    db3.runs = []
    monkeypatch.setattr("scripts.purge_trial.make_readonly_db", lambda creds, sec: db3)
    assert qs.main(["--config", "c", "--out-dir", str(tmp_path / "q"), "--stage0-dir", ""]) == 2


def test_parse_edges():
    """쉼표 목록 → 튜플."""
    assert qs.parse_edges("0, 0.01,0.03") == (0.0, 0.01, 0.03)
    with pytest.raises(SnapshotError):
        qs.parse_edges("a")
