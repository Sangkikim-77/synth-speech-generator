"""품질 순환 단계 0 후보 목록 스크립트(`scripts.qc_cycle_stage0`) — DB 없는 순수 로직 + 가짜 DB 계층.

고정하는 성질(설계 quality_cycle_design.md §6·§8 · KPI-CY-01 입력): 화자 분류 경계(θ_spk · watch · min_n · `>=`) · 누출은 SUSPECT_REF 화자에서 화자 단위로 흡수 ·
끝 잘림·반복·붕괴·빈 소리·큰 CER 는 항상 발화 단위 · purge·제외·비활성 화자는 표시만(candidate=0) · run 별 합 = 전체 합 · 이어 받기 지문 ·
**읽기 전용 SQL 만**(쓰기 문장 거부 · 모든 생성 SQL 이 SELECT/EXPLAIN/SHOW) · 인덱스 힌트·MAX_EXECUTION_TIME · 플레이스홀더 수 = 인자 수 · 원자 쓰기 · 시크릿 비출력.
"""

from __future__ import annotations

import json
import re

import pytest

from scripts import qc_cycle_stage0 as s0
from scripts.qc_cycle_stage0 import Params, SpeakerAgg, Stage0Error

P = Params()


def agg(n=10000, leak=0, **kw) -> SpeakerAgg:
    """화자 합 한 줄."""
    return SpeakerAgg(n=n, leak=leak, **kw)


# ---------------------------------------------------------------- 목록 파싱


def test_parse_name_list_comments_blank_dups_and_whitespace():
    """`#` 줄·줄 끝 주석·빈 줄 무시, 중복 제거(순서 유지), 이름 안 공백은 거부 — purge 목록 파일(`# 누출 …` 머리 주석)이 그대로 읽힌다."""
    text = "# 머리 주석\nnia000490\n\n  spk001083  # 뒤 주석\nnia000490\nspk002148\n"
    assert s0.parse_name_list(text) == ["nia000490", "spk001083", "spk002148"]
    assert s0.parse_name_list("# 전부 주석\n") == []
    with pytest.raises(Stage0Error):
        s0.parse_name_list("a b\n")


def test_read_list_file(tmp_path):
    """파일 → 집합. 없는 파일·빈 목록은 Stage0Error. 경로가 None 이면 빈 집합."""
    f = tmp_path / "l.txt"
    f.write_text("# x\na\nb\n", encoding="utf-8")
    assert s0.read_list_file(str(f)) == {"a", "b"} and s0.read_list_file(None) == set()
    (tmp_path / "e.txt").write_text("# 없음\n", encoding="utf-8")
    for bad in (str(tmp_path / "e.txt"), str(tmp_path / "nope.txt")):
        with pytest.raises(Stage0Error):
            s0.read_list_file(bad)


# ---------------------------------------------------------------- 화자 분류


@pytest.mark.parametrize("leak,want", [(0, "OK"), (14, "OK"), (15, "WATCH"), (99, "WATCH"), (100, "SUSPECT_REF"), (5000, "SUSPECT_REF")])
def test_classify_speaker_boundaries_are_inclusive(leak, want):
    """n=10000: 누출률 0.15 %(15) 이상 WATCH, 1 %(100) 이상 SUSPECT_REF — 경계값은 위쪽 분류(`>=`)."""
    assert s0.classify_speaker(agg(leak=leak), P) == want


def test_classify_speaker_low_n_is_not_judged_even_with_high_rate():
    """측정 수 < min_n 이면 누출률이 높아도 LOW_N(판정 보류). min_n 경계(=)는 판정한다."""
    assert s0.classify_speaker(agg(n=999, leak=500), P) == "LOW_N"
    assert s0.classify_speaker(agg(n=1000, leak=10), P) == "SUSPECT_REF"
    assert s0.classify_speaker(agg(n=0), P) == "LOW_N" and s0.leak_rate(agg(n=0), False) == 0.0


def test_parameters_change_the_classification_and_are_validated():
    """θ·watch 를 파라미터로 바꾸면 같은 화자의 분류가 바뀐다. 잘못된 값은 거부(watch > θ · 범위 밖)."""
    a = agg(leak=50)                                   # 0.5 %
    assert s0.classify_speaker(a, P) == "WATCH" and s0.classify_speaker(a, Params(theta_spk=0.005)) == "SUSPECT_REF"
    assert s0.classify_speaker(a, Params(watch_rate=0.01)) == "OK"
    for bad in (Params(theta_spk=0.001, watch_rate=0.01), Params(theta_spk=2.0), Params(watch_rate=0.0), Params(min_n=0), Params(cer_bad=1.5), Params(chance_mult=0)):
        with pytest.raises(Stage0Error):
            bad.validate()
    P.validate()


def test_qwen_union_is_used_only_when_asked():
    """Qwen 합집합(uleak)은 use_qwen=True 일 때만 쓴다 — 꺼져 있으면 Whisper 누출만 센다."""
    a = agg(leak=5, uleak=300, qleak=297, qn=10000)
    assert s0.classify_speaker(a, P, use_qwen=False) == "OK" and s0.classify_speaker(a, P, use_qwen=True) == "SUSPECT_REF"
    row = s0.speaker_row("s", a, P, "active", True)
    assert (row["leak"], row["leak_whisper"], row["leak_qwen"], row["qwen_n"]) == (300, 5, 297, 10000)
    row = s0.speaker_row("s", a, P, "active", False)
    assert (row["leak"], row["leak_qwen"], row["qwen_n"]) == (5, "", "")


def test_chance_ratio_flag_and_cause_not_measured():
    """우연 기대 대비 배수: 누출 ≥ 3 이고 배수 ≥ chance_mult 면 flag=1. 기대치 0 이면 배수 비움. §6-2 직접 판정은 항상 not_measured."""
    hi = s0.speaker_row("s", agg(leak=100, leak_chance=10.0), P, "active", False)
    assert hi["chance_ratio"] == "10.00" and hi["chance_ratio_flag"] == 1 and hi["cause_check"] == "not_measured"
    low = s0.speaker_row("s", agg(leak=100, leak_chance=50.0), P, "active", False)
    assert low["chance_ratio_flag"] == 0
    few = s0.speaker_row("s", agg(leak=2, leak_chance=0.1), P, "active", False)
    assert few["chance_ratio_flag"] == 0                                    # 누출 수 < 3
    zero = s0.speaker_row("s", agg(leak=100, leak_chance=0.0), P, "active", False)
    assert zero["chance_ratio"] == "" and zero["chance_ratio_flag"] == 0


def test_status_priority_and_candidate_only_for_active():
    """상태 우선순위 purged > excluded > inactive > active. SUSPECT_REF·WATCH 라도 active 가 아니면 candidate·watch = 0(표시만)."""
    pu, ex, ina = {"a", "b"}, {"b", "c"}, {"c", "d"}
    assert [s0.speaker_status(x, pu, ex, ina) for x in "abcde"] == ["purged", "purged", "excluded", "inactive", "active"]
    bad = agg(leak=2000)
    for st, want in (("active", 1), ("purged", 0), ("excluded", 0), ("inactive", 0)):
        r = s0.speaker_row("s", bad, P, st, False)
        assert r["class"] == "SUSPECT_REF" and r["candidate"] == want
    w = s0.speaker_row("s", agg(leak=50), P, "purged", False)
    assert w["class"] == "WATCH" and w["watch"] == 0 and s0.speaker_row("s", agg(leak=50), P, "active", False)["watch"] == 1


# ---------------------------------------------------------------- 발화 분류


def test_utt_kinds_order_and_cer_threshold_is_strict_greater():
    """종류는 KIND_ORDER 순. cer 는 `> cer_bad`(같으면 아님 · NULL 이면 아님). Qwen 누출도 leak."""
    r = {"leak_flag": 1, "tail_flag": 1, "repeat_flag": 0, "collapse_flag": 1, "empty_flag": 0, "cer": 0.5}
    assert s0.utt_kinds_of(r, 0.2) == ["leak", "tail", "collapse", "bad_cer"]
    assert s0.utt_kinds_of({"cer": 0.2}, 0.2) == [] and s0.utt_kinds_of({"cer": 0.2001}, 0.2) == ["bad_cer"]
    assert s0.utt_kinds_of({"cer": None, "leak_flag": 0, "qwen_leak_flag": 1}, 0.2) == ["leak"]
    assert s0.utt_kinds_of({"cer": 0.3}, 0.5) == []

    import struct

    f32_02 = struct.unpack("f", struct.pack("f", 0.2))[0]
    assert f32_02 > 0.2 and s0.utt_kinds_of({"cer": f32_02}, 0.2) == []
    assert s0.utt_kinds_of({"cer": struct.unpack("f", struct.pack("f", 0.2051))[0]}, 0.2) == ["bad_cer"]
    assert P.cer_sql == pytest.approx(0.2 + s0.CER_EPS) and "cer_sql" not in s0.speaker_sql("", 1, False)


def test_leak_is_absorbed_by_suspect_ref_speaker_but_probabilistic_failures_stay():
    """누출만 걸린 발화: SUSPECT_REF 화자면 speaker_absorbed, 아니면 utt. 확률 실패(tail 등)는 화자 분류와 무관하게 utt — 누출과 함께 걸리면 utt_kinds 에서 leak 만 빠진다."""
    assert s0.classify_utt(["leak"], "SUSPECT_REF") == ("speaker_absorbed", [])
    for c in ("WATCH", "OK", "LOW_N"):
        assert s0.classify_utt(["leak"], c) == ("utt", ["leak"])
    assert s0.classify_utt(["leak", "tail", "bad_cer"], "SUSPECT_REF") == ("utt", ["tail", "bad_cer"])
    for k in s0.UTT_KINDS:
        assert s0.classify_utt([k], "SUSPECT_REF") == ("utt", [k])


def test_utterance_row_none_when_nothing_flagged_and_candidate_rules():
    """걸린 게 없으면 None. candidate = unit=utt 이고 화자 상태가 active 일 때만(purged 화자의 이상 발화는 표시만)."""
    assert s0.utterance_row(1, {"utt_id": 5, "speaker_id": "s", "cer": 0.0}, P, "OK", "active") is None
    r = {"utt_id": 5, "speaker_id": "s", "cer": 0.4, "tail_flag": 1}
    row = s0.utterance_row(7, r, P, "OK", "active")
    assert (row["run_id"], row["utt_id"], row["kinds"], row["unit"], row["cer"], row["candidate"]) == (7, 5, "tail,bad_cer", "utt", "0.4000", 1)
    assert s0.utterance_row(7, r, P, "OK", "purged")["candidate"] == 0
    leak = {"utt_id": 6, "speaker_id": "s", "cer": None, "leak_flag": 1}
    row = s0.utterance_row(7, leak, P, "SUSPECT_REF", "active")
    assert row["unit"] == "speaker_absorbed" and row["candidate"] == 0 and row["cer"] == ""


# ---------------------------------------------------------------- 합산 · 출력


def run_data(run_id, speakers, utts, **kw):
    """per_run 원자료 한 개."""
    return {"run_id": run_id, "speakers": speakers, "utts": utts, "sec_speakers": 1.5, "sec_utts": 0.5, **kw}


def test_merge_is_sum_over_runs_and_missing_columns_count_as_zero():
    """run 별 화자 행의 합 = 전체 합(Decimal 이 float 로 저장돼도 정수로 더한다). 없는 열은 0."""
    r1 = [{"speaker_id": "a", "n": 100.0, "leak": 3.0, "bad_cer": None, "leak_chance": 0.5}, {"speaker_id": "b", "n": 50, "leak": 0}]
    r2 = [{"speaker_id": "a", "n": 200, "leak": 1, "tail": 2, "leak_chance": 0.25}]
    m = s0.merge_speaker_rows([r1, r2])
    assert (m["a"].n, m["a"].leak, m["a"].tail, m["a"].bad_cer, m["a"].leak_chance) == (300, 4, 2, 0, 0.75) and m["b"].n == 50


def test_build_outputs_end_to_end_pure():
    """합성 원자료 3 run → 화자표(누출률 큰 순)·발화표·요약. purge 화자는 표시만, 제외 화자도, SUSPECT_REF 화자의 누출 발화는 흡수, 요약 건수는 표에서 다시 센 값."""
    n = 4000
    runs = [
        run_data(1, [{"speaker_id": "bad", "n": n, "leak": 80, "leak_chance": 1.0}, {"speaker_id": "purged1", "n": n, "leak": 400}, {"speaker_id": "watch", "n": n, "leak": 10},
                     {"speaker_id": "ok", "n": n, "leak": 0}, {"speaker_id": "tiny", "n": 10, "leak": 9}],
                 [{"utt_id": 1, "speaker_id": "bad", "leak_flag": 1, "cer": 0.0}, {"utt_id": 2, "speaker_id": "ok", "tail_flag": 1, "cer": 0.1},
                  {"utt_id": 3, "speaker_id": "purged1", "leak_flag": 1, "cer": 0.0}]),
        run_data(2, [{"speaker_id": "bad", "n": n, "leak": 80, "leak_chance": 1.0}, {"speaker_id": "watch", "n": n, "leak": 10}, {"speaker_id": "excl", "n": n, "leak": 200}],
                 [{"utt_id": 4, "speaker_id": "watch", "leak_flag": 1, "cer": 0.0}, {"utt_id": 5, "speaker_id": "bad", "collapse_flag": 1, "leak_flag": 1, "cer": 1.4},
                  {"utt_id": 6, "speaker_id": "ok", "cer": 0.9}]),
    ]
    spk, utt, summ = s0.build_outputs(runs, P, purged={"purged1"}, excluded={"excl"}, inactive={"inact"}, use_qwen=False)
    by = {r["speaker_id"]: r for r in spk}
    assert [float(r["leak_rate"]) for r in spk] == sorted((float(r["leak_rate"]) for r in spk), reverse=True) and spk[0]["speaker_id"] == "tiny"    # 누출률 큰 순
    assert (by["bad"]["class"], by["bad"]["candidate"], by["bad"]["n"], by["bad"]["leak"]) == ("SUSPECT_REF", 1, 2 * n, 160)
    assert (by["purged1"]["class"], by["purged1"]["status"], by["purged1"]["candidate"]) == ("SUSPECT_REF", "purged", 0)
    assert (by["excl"]["status"], by["excl"]["candidate"]) == ("excluded", 0)
    assert (by["watch"]["class"], by["watch"]["watch"]) == ("WATCH", 1) and by["ok"]["class"] == "OK" and by["tiny"]["class"] == "LOW_N"
    u = {r["utt_id"]: r for r in utt}
    assert u[1]["unit"] == "speaker_absorbed" and u[2]["unit"] == "utt" and u[3]["candidate"] == 0 and u[3]["speaker_status"] == "purged"
    assert u[4]["unit"] == "utt" and u[4]["kinds"] == "leak"                       # WATCH 화자의 누출은 발화 단위
    assert u[5]["utt_kinds"] == "collapse,bad_cer" and u[5]["unit"] == "utt"         # 누출은 흡수, 확률 실패는 남는다
    assert u[6]["kinds"] == "bad_cer"
    assert summ["speakers"] == 6 and summ["speaker_candidates"] == 1 and summ["speaker_watch"] == 1
    assert summ["purged_listed"] == 1 and summ["purged_seen_in_data"] == 1 and summ["excluded_seen_in_data"] == 1
    assert summ["utterance_rows"] == 6 and summ["utterance_by_unit"] == {"speaker_absorbed": 2, "utt": 4}
    assert summ["runs"] == {"n": 2, "first": 1, "last": 2} and summ["measured"] == sum(int(r["n"]) for r in spk)
    assert summ["speaker_class_by_status"]["SUSPECT_REF/purged"] == 1 and summ["cause_check"].startswith("not_measured")


def test_summarize_handles_empty():
    """빈 입력에서도 요약이 나온다(나눗셈 0 없음)."""
    spk, utt, summ = s0.build_outputs([], P, set(), set(), set(), False)
    assert spk == [] and utt == [] and summ["suspect_leak_share"] is None and summ["runs"]["first"] is None


def test_to_tsv_header_and_rows_roundtrip():
    """TSV: 머리줄 + 행(없는 열은 빈 칸)."""
    t = s0.to_tsv(("a", "b"), [{"a": 1, "b": "x"}, {"a": 2}])
    assert t == "a\tb\n1\tx\n2\t\n"


# ---------------------------------------------------------------- SQL · 읽기 전용 · 인덱스 힌트


@pytest.mark.parametrize("bad", ["INSERT INTO t VALUES (1)", "UPDATE qc_samples SET x=1", "DELETE FROM t", "ALTER TABLE qc_samples ADD c INT", "  drop table t", "SET SESSION x=1", "CALL p()"])
def test_assert_read_only_sql_rejects_writes(bad):
    """SELECT·EXPLAIN·SHOW 가 아닌 문장은 코드에서도 거부한다(DB 계정이 읽기 전용이어도 이중 방어)."""
    with pytest.raises(Stage0Error):
        s0.assert_read_only_sql(bad)


def test_fetch_refuses_write_before_touching_the_db():
    """`_fetch` 는 쓰기 문장이면 DB 에 닿기 전에 거부한다."""

    class Boom:
        def call_with_retry(self, fn):
            raise AssertionError("DB 에 닿으면 안 된다")

    with pytest.raises(Stage0Error):
        s0._fetch(Boom(), "DELETE FROM qc_samples")


@pytest.mark.parametrize("qwen", [False, True])
def test_generated_sql_is_read_only_parameterised_and_hinted(qwen):
    """생성 SQL: 모두 SELECT · 플레이스홀더 수 = 인자 수(2) · MAX_EXECUTION_TIME 힌트 · run 단위(WHERE q.run_id=%s) · 인덱스 힌트가 별칭 바로 뒤 · read_error IS NULL · Qwen 열은 켰을 때만 ·
    alive(기본)는 utterances.status='synthesized' 조인."""
    for hint in s0.INDEX_HINTS.values():
        for sql in (s0.speaker_sql(hint, 600000, qwen), s0.utt_sql(hint, 600000, qwen)):
            assert sql.lstrip().upper().startswith("SELECT /*+ MAX_EXECUTION_TIME(600000) */")
            assert sql.count("%s") == 2 and "q.run_id=%s" in sql and "q.read_error IS NULL" in sql and ("qwen_leak_flag" in sql) is qwen
            assert f"FROM qc_samples q{' ' + hint if hint else ''} JOIN utterances u ON u.utt_id = q.utt_id AND u.status = 'synthesized' WHERE" in sql
    assert "GROUP BY q.speaker_id" in s0.speaker_sql("", 1, qwen) and "GROUP BY" not in s0.utt_sql("", 1, qwen)

    assert all(f"`{a}`" in s0.speaker_sql("", 1, qwen) for a in ("tail", "repeat", "collapse", "empty"))
    assert "FROM qc_samples q FORCE INDEX (idx_speaker_run) JOIN" in s0.speaker_sql(s0.INDEX_HINTS["speaker_run"], 1, qwen)


@pytest.mark.parametrize("qwen", [False, True])
def test_alive_filter_is_in_every_aggregate_except_the_raw_reference_query(qwen):
    'test qc cycle stage0'
    for sql in (s0.speaker_sql("", 1, qwen), s0.utt_sql("", 1, qwen)):
        assert "u.status = 'synthesized'" in sql
    for sql in (s0.speaker_sql("", 1, qwen, alive=False), s0.utt_sql("", 1, qwen, alive=False), s0.raw_sql("", 1)):
        assert "JOIN" not in sql and "utterances" not in sql
    raw = s0.raw_sql("FORCE INDEX (PRIMARY)", 5000)
    assert raw.count("%s") == 1 and "n_all" in raw and "leak_all" in raw and "FROM qc_samples q FORCE INDEX (PRIMARY) WHERE" in raw and "MAX_EXECUTION_TIME(5000)" in raw


# ---------------------------------------------------------------- 가짜 DB 계층


class FakeCursor:
    """SQL 머리로 답하는 가짜 커서(쓰기 문장은 실패로 기록)."""

    def __init__(self, owner):
        self.o, self.rows = owner, []

    def execute(self, sql, args=None):
        self.o.sqls.append((sql, args))
        s = " ".join(sql.split())
        if s.startswith("SHOW COLUMNS"):
            self.rows = [{"Field": c} for c in self.o.qwen_cols]
        elif s.startswith("SELECT run_id, n_measured FROM qc_runs"):
            self.rows = [{"run_id": r, "n_measured": 10} for r in self.o.runs]
        elif s.startswith("SELECT speaker_id FROM speakers"):
            self.rows = [{"speaker_id": x} for x in self.o.inactive]
        elif s.startswith("EXPLAIN"):
            self.rows = [{"table": "qc_samples", "type": "ref", "key": "PRIMARY", "rows": 100, "filtered": 100.0, "Extra": None}]
        elif "n_all" in s and "GROUP BY q.speaker_id" in s:      # 낡은 행까지 센 참고 합(raw_sql)
            rid = args[0]
            if rid in self.o.fail_runs:
                raise RuntimeError("timeout 3024")
            self.rows = self.o.raw_rows[rid] if self.o.raw_rows is not None else [
                {"speaker_id": r["speaker_id"], "n_all": r["n"], "leak_all": r.get("leak", 0)} for r in self.o.speaker_rows.get(rid, [])]
        elif "GROUP BY q.speaker_id" in s:
            rid = args[1]
            if rid in self.o.fail_runs:
                raise RuntimeError("timeout 3024")
            self.rows = self.o.speaker_rows.get(rid, [])
        elif s.startswith("SELECT /*+") and "q.utt_id" in s:
            self.rows = self.o.utt_rows.get(args[0], [])
        else:
            raise AssertionError(f"예상 밖 SQL: {s[:60]}")

    def fetchall(self):
        return self.rows


class FakeDb:
    """Db 의 call_with_retry 만 흉내."""

    def __init__(self, runs, speaker_rows, utt_rows, qwen_cols=(), inactive=(), fail_runs=(), raw_rows=None):
        self.runs, self.speaker_rows, self.utt_rows, self.qwen_cols, self.inactive, self.fail_runs = list(runs), speaker_rows, utt_rows, list(qwen_cols), list(inactive), set(fail_runs)
        self.raw_rows = raw_rows      # run → 낡은 행 포함 화자 합([{speaker_id, n_all, leak_all}]). None 이면 살아 있는 합과 같다(낡은 행 없음)
        self.sqls: list = []

    def call_with_retry(self, fn):
        return fn(FakeCursor(self))

    def close(self):
        pass


def fake_world(**kw):
    """run 1·2 두 개."""
    n = 5000
    spk = {1: [{"speaker_id": "bad", "n": n, "leak": 100, "tail": 1, "repeat": 0, "collapse": 0, "empty": 0, "bad_cer": 3, "leak_chance": 1.0}, {"speaker_id": "ok", "n": n, "leak": 0}],
           2: [{"speaker_id": "bad", "n": n, "leak": 100, "leak_chance": 1.0}, {"speaker_id": "inact", "n": n, "leak": 500}]}
    utt = {1: [{"utt_id": 11, "speaker_id": "bad", "cer": 0.0, "leak_flag": 1}], 2: [{"utt_id": 21, "speaker_id": "ok", "cer": 0.6, "leak_flag": 0, "tail_flag": 1}]}
    return FakeDb([1, 2], spk, utt, inactive=["inact"], **kw)


def n_speaker_queries(db) -> int:
    """화자 합 쿼리(alive 판) 실행 횟수 — 캐시 시험용."""
    return sum(1 for sql, _ in db.sqls if "bad_cer" in sql)


def test_run_all_writes_tables_summary_and_resumes_from_cache(tmp_path):
    """run 단위로 모아 TSV·요약을 쓴다. per_run 캐시가 있으면 두 번째 실행은 쿼리를 다시 하지 않는다(이어 받기). 모든 SQL 이 읽기 전용이고 힌트가 반영된다."""
    out = tmp_path / "o"
    db = fake_world()
    code, summ = s0.run_all(db, out, P, "ev", "base", "none", 600000, "auto", None, None, {"x"}, set())
    assert code == 0 and summ["runs_planned"] == 2 and summ["runs_failed"] == [] and summ["inactive_in_db"] == 1
    assert summ["threshold_versions"] == {"unknown": 2}                                      # 가짜 DB 는 임계판 열이 없다
    assert (out / "per_run" / "1.json").is_file() and (out / "per_run" / "2.json").is_file() and not list(out.rglob("*.tmp"))
    spk_t = (out / "speaker_candidates.tsv").read_text(encoding="utf-8").splitlines()
    assert spk_t[0].split("\t")[0] == "speaker_id" and len(spk_t) == 1 + 3
    row = {ln.split("\t")[0]: ln.split("\t") for ln in spk_t[1:]}
    cols = spk_t[0].split("\t")
    assert row["bad"][cols.index("candidate")] == "1" and row["bad"][cols.index("n")] == "10000"
    assert row["inact"][cols.index("status")] == "inactive" and row["inact"][cols.index("candidate")] == "0"
    utt_t = (out / "utterance_candidates.tsv").read_text(encoding="utf-8").splitlines()
    assert len(utt_t) == 1 + 2 and json.loads((out / "summary.json").read_text(encoding="utf-8"))["speaker_candidates"] == 1
    assert all(re.match(r"^\s*(SELECT|SHOW)", sql, re.I) for sql, _ in db.sqls)
    assert not any("FORCE INDEX" in sql for sql, _ in db.sqls)
    n_before = len(db.sqls)
    code, _ = s0.run_all(db, out, P, "ev", "base", "none", 600000, "auto", None, None, set(), set())
    assert code == 0 and n_speaker_queries(db) == 2 and not any("n_all" in sql for sql, _ in db.sqls[n_before:])   # 캐시 사용 — 새 화자·raw 쿼리 없음


def test_run_all_failed_run_is_recorded_and_exit_4_then_resume(tmp_path):
    """한 run 이 실패(시간 초과 등)하면 나머지는 기록하고 exit 4 + runs_failed. 고친 뒤 다시 실행하면 실패분만 이어 받는다."""
    out = tmp_path / "o"
    db = fake_world(fail_runs=[2])
    code, summ = s0.run_all(db, out, P, "ev", "base", "primary", 600000, "off", None, None, set(), set())
    assert code == s0.EXIT_PARTIAL and summ["runs_failed"] == [{"run_id": 2, "error": "RuntimeError"}] and summ["runs"]["n"] == 1
    assert (out / "per_run" / "1.json").is_file() and not (out / "per_run" / "2.json").exists()
    assert any("FORCE INDEX (PRIMARY)" in sql for sql, _ in db.sqls)
    db.fail_runs.clear()
    n_q = len(db.sqls)
    code, summ = s0.run_all(db, out, P, "ev", "base", "primary", 600000, "off", None, None, set(), set())
    assert code == 0 and summ["runs"]["n"] == 2
    assert sum(1 for sql, _ in db.sqls[n_q:] if "bad_cer" in sql) == 1                        # 실패했던 run 2 만 다시


def test_cache_fingerprint_mismatch_recollects_and_corrupt_file_is_ignored(tmp_path):
    """원자료에 영향 주는 값(cer_bad·Qwen·힌트)이 바뀌면 캐시를 쓰지 않는다. 깨진 파일은 None."""
    f = tmp_path / "1.json"
    d = {"run_id": 1, "params": s0.run_fingerprint(P, "auto", False), "speakers": [], "utts": []}
    f.write_text(json.dumps(d), encoding="utf-8")
    assert s0.load_cached_run(f, s0.run_fingerprint(P, "auto", False)) == d
    assert s0.load_cached_run(f, s0.run_fingerprint(Params(cer_bad=0.1), "auto", False)) is None
    assert s0.load_cached_run(f, s0.run_fingerprint(P, "auto", True)) is None and s0.load_cached_run(f, s0.run_fingerprint(P, "primary", False)) is None
    assert s0.load_cached_run(f, s0.run_fingerprint(P, "auto", False, alive=False)) is None            # alive 여부도 지문
    f.write_text("{깨짐", encoding="utf-8")
    assert s0.load_cached_run(f, s0.run_fingerprint(P, "auto", False)) is None and s0.load_cached_run(tmp_path / "none.json", {}) is None


def test_run_filters_max_runs_and_errors(tmp_path):
    """--run-id · --max-runs 로 좁힌다. 대상 run 없음 · `--qwen on` 인데 열이 없음은 Stage0Error."""
    db = fake_world()
    code, summ = s0.run_all(db, tmp_path / "a", P, "ev", "base", "auto", 1000, "auto", [2], None, set(), set())
    assert summ["runs"] == {"n": 1, "first": 2, "last": 2}
    code, summ = s0.run_all(db, tmp_path / "b", P, "ev", "base", "auto", 1000, "auto", None, 1, set(), set())
    assert summ["runs"] == {"n": 1, "first": 1, "last": 1}
    with pytest.raises(Stage0Error):
        s0.run_all(db, tmp_path / "c", P, "ev", "base", "auto", 1000, "auto", [99], None, set(), set())
    with pytest.raises(Stage0Error):
        s0.run_all(db, tmp_path / "d", P, "ev", "base", "auto", 1000, "on", None, None, set(), set())
    db2 = FakeDb([1], {1: [{"speaker_id": "z", "n": 5000, "leak": 0, "uleak": 80, "qn": 5000, "qleak": 80, "tv_min": 1, "tv_max": 2}]}, {1: []}, qwen_cols=s0.QWEN_COLS)
    code, summ = s0.run_all(db2, tmp_path / "e", P, "ev", "base", "auto", 1000, "auto", None, None, set(), set())
    assert summ["params"]["qwen_union"] is True and summ["speaker_candidates"] == 1
    assert summ["threshold_versions"] == {"1,2": 1}                                          # 저장된 플래그의 임계판(판 1·2 가 섞인 run)
    assert any("qwen_leak_flag" in sql for sql, _ in db2.sqls)


def test_alive_filter_drops_stale_rows_and_reports_the_difference(tmp_path):
    'test qc cycle stage0'
    raw = {1: [{"speaker_id": "ghost", "n_all": 25000, "leak_all": 18000}, {"speaker_id": "bad", "n_all": 5000, "leak_all": 100}, {"speaker_id": "ok", "n_all": 5000, "leak_all": 0}],
           2: [{"speaker_id": "bad", "n_all": 5000, "leak_all": 100}, {"speaker_id": "inact", "n_all": 5000, "leak_all": 500}]}
    spk = {1: [{"speaker_id": "ghost", "n": 5000, "leak": 0}, {"speaker_id": "bad", "n": 5000, "leak": 100}, {"speaker_id": "ok", "n": 5000, "leak": 0}],
           2: [{"speaker_id": "bad", "n": 5000, "leak": 100}, {"speaker_id": "inact", "n": 5000, "leak": 500}]}
    db = FakeDb([1, 2], spk, {1: [], 2: []}, raw_rows=raw)
    code, summ = s0.run_all(db, tmp_path / "o", P, "ev", "base", "auto", 1000, "off", None, None, set(), set())
    assert code == 0 and summ["alive_filter"] is True
    import csv as _csv
    rows = {r["speaker_id"]: r for r in _csv.DictReader(open(tmp_path / "o" / "speaker_candidates.tsv", encoding="utf-8"), delimiter="\t")}
    g = rows["ghost"]
    assert (g["class"], g["class_all"], g["candidate"], g["n"], g["n_all"], g["dead_rows"], g["leak"], g["leak_all"]) == ("OK", "SUSPECT_REF", "0", "5000", "25000", "20000", "0", "18000")
    assert g["leak_rate_all"] == "0.720000" and rows["bad"]["dead_rows"] == "0" and rows["bad"]["class"] == rows["bad"]["class_all"] == "SUSPECT_REF"
    assert summ["measured"] == 25000 and summ["measured_all"] == 45000 and summ["dead_rows_total"] == 20000 and summ["speakers_with_dead_rows"] == 1
    assert summ["class_changed_by_alive"] == 1 and summ["class_changed_top"][0]["speaker_id"] == "ghost" and summ["class_changed_top"][0]["class_all"] == "SUSPECT_REF"
    assert summ["speaker_class_all_counts"]["SUSPECT_REF"] == 3 and summ["speaker_class_counts"]["SUSPECT_REF"] == 2     # ghost 가 빠진다(bad·inact 만)
    assert summ["speaker_candidates"] == 2                                                                              # bad · inact(이 시험은 DB 비활성을 안 줬다) — ghost 는 아니다


def test_alive_off_counts_everything_and_leaves_reference_columns_blank(tmp_path):
    """--alive off: 조인 없는 쿼리만(raw 쿼리 없음), 참고 열은 빈 칸, 요약에 alive 전용 키 없음. 지문이 달라 alive on 캐시를 재사용하지 않는다."""
    db = fake_world()
    code, summ = s0.run_all(db, tmp_path / "o", P, "ev", "base", "auto", 1000, "off", None, None, set(), set(), alive=False)
    assert code == 0 and summ["alive_filter"] is False and "measured_all" not in summ and "class_changed_by_alive" not in summ
    assert not any("JOIN" in sql or "n_all" in sql for sql, _ in db.sqls)
    first = (tmp_path / "o" / "speaker_candidates.tsv").read_text(encoding="utf-8").splitlines()
    cols = first[0].split("\t")
    vals = first[1].split("\t")
    assert all(vals[cols.index(c)] == "" for c in ("n_all", "leak_all", "dead_rows", "leak_rate_all", "class_all"))
    code, summ = s0.run_all(db, tmp_path / "o", P, "ev", "base", "auto", 1000, "off", None, None, set(), set(), alive=True)      # 같은 폴더 — 지문이 달라 다시 모은다
    assert code == 0 and any("JOIN" in sql for sql, _ in db.sqls) and summ["alive_filter"] is True


def test_explain_covers_all_queries_with_three_hints_without_executing():
    """EXPLAIN 모드: 세 쿼리(화자 합·이상 발화 목록·낡은 행 포함 합) × 힌트 3종 = 9 계획. 실행(SELECT)은 하지 않고 EXPLAIN 만 보낸다."""
    db = fake_world()
    out = s0.explain_run(db, 1, P, 1000, False)
    assert sorted(out) == sorted(f"{q}/{h}" for q in ("speaker_sum", "utt_list", "raw_sum") for h in ("auto", "primary", "speaker_run"))
    assert all(sql.lstrip().startswith("EXPLAIN") for sql, _ in db.sqls) and out["speaker_sum/auto"][0]["key"] == "PRIMARY"


def test_write_atomic_replaces_and_leaves_no_tmp(tmp_path):
    """원자 쓰기: 기존 내용을 통째로 바꾸고 임시 파일을 남기지 않는다."""
    f = tmp_path / "d" / "x.txt"
    s0.write_atomic(f, "1")
    s0.write_atomic(f, "22")
    assert f.read_text() == "22" and [p.name for p in f.parent.iterdir()] == ["x.txt"]


# ---------------------------------------------------------------- CLI


def _cfg(tmp_path):
    """시험용 config 경로(저장소 config.yaml)."""
    from tests.conftest import REPO_CONFIG

    return str(REPO_CONFIG)


def test_cli_config_errors_exit_2_and_do_not_leak_secrets(tmp_path, monkeypatch, caplog):
    """접속 키 누락(폴백 없음)·잘못된 파라미터·없는 목록 파일 → exit 2. 로그에 접속 값이 없다."""
    for k in ("HOST", "PORT", "USER", "PASSWORD", "NAME"):
        monkeypatch.delenv(f"DB_RO_{k}", raising=False)
    base = ["--config", _cfg(tmp_path), "--env-file", "none", "--eval-version", "ev"]
    assert s0.main(base) == 2
    for k, v in (("HOST", "h.example"), ("PORT", "3307"), ("USER", "ro_user"), ("PASSWORD", "s3cret-pw"), ("NAME", "db")):
        monkeypatch.setenv(f"DB_RO_{k}", v)
    assert s0.main([*base, "--theta-spk", "0.0001"]) == 2                       # watch(0.0015) > θ
    assert s0.main([*base, "--max-runs", "0"]) == 2
    assert s0.main([*base, "--purged-file", str(tmp_path / "없음.txt")]) == 2
    assert "s3cret-pw" not in caplog.text and "ro_user" not in caplog.text


def test_cli_main_with_fake_db_writes_outputs_and_prints_summary(tmp_path, monkeypatch, capsys):
    """진입점: 가짜 읽기 전용 DB 로 끝까지 — 출력 폴더에 표 3종, stdout 은 요약 JSON(접속 값 없음), exit 0 · 일부 실패면 4 · EXPLAIN 모드는 JSON 만."""
    for k, v in (("HOST", "h.example"), ("PORT", "3307"), ("USER", "ro_user"), ("PASSWORD", "s3cret-pw"), ("NAME", "db")):
        monkeypatch.setenv(f"DB_RO_{k}", v)
    from scripts import purge_trial

    holder = {}
    monkeypatch.setattr(purge_trial, "make_readonly_db", lambda creds, retry=30.0: holder.setdefault("db", fake_world()))
    pf = tmp_path / "purged.txt"
    pf.write_text("# 주석\nbad\n", encoding="utf-8")
    out = tmp_path / "out"
    argv = ["--config", _cfg(tmp_path), "--env-file", "none", "--eval-version", "ev", "--out-dir", str(out), "--purged-file", str(pf), "--force-index", "speaker_run"]
    assert s0.main(argv) == 0
    text = capsys.readouterr().out
    assert "s3cret-pw" not in text and "ro_user" not in text and json.loads(text)["purged_seen_in_data"] == 1
    assert sorted(p.name for p in out.iterdir()) == ["per_run", "speaker_candidates.tsv", "summary.json", "utterance_candidates.tsv"]
    assert any("FORCE INDEX (idx_speaker_run)" in sql for sql, _ in holder["db"].sqls)
    holder.clear()
    monkeypatch.setattr(purge_trial, "make_readonly_db", lambda creds, retry=30.0: holder.setdefault("db", fake_world(fail_runs=[1])))
    assert s0.main([*argv[:-4], "--out-dir", str(tmp_path / "o2")]) == 4
    capsys.readouterr()
    assert s0.main(["--config", _cfg(tmp_path), "--env-file", "none", "--eval-version", "ev", "--explain", "1"]) == 0
    assert "speaker_sum/primary" in json.loads(capsys.readouterr().out)
