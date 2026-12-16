'품질 순환 판정 규칙(`lib.qc_judge`, 품질 순환 설계 v1.3 §5 S6 · §8-1 · §10 KPI-CY-01'

from __future__ import annotations

import pymysql
import pytest

from lib import qc_judge as J
from lib.qc_metrics import make_all_refs, syl
from scripts import qc_retest
from scripts import qc_retry_loop as L
from scripts.purge_trial import make_readonly_db
from tests.test_bad_audio import run

# ---------------------------------------------------------------- 글자·종류 규칙 (순수)

SAMPLES = ["가나다", "가나다.", "가 나, 다!", "", None, "제3조", "Hello 가나", "ｈｅｌｌｏ", "１２", "あいう", "가나あ", "漢字", "ㄱㄴ", "흠", "  ", "가1", "...", "Ab", "가-나"]


@pytest.mark.parametrize("text", SAMPLES)
def test_letter_helpers_match_cycle_runner(text):
    """hangul_only·letters·has_alnum 은 순환 러너(qc_cycle_runner)와 같은 정의다 — 두 곳의 규칙이 갈리면 이 시험이 먼저 깨진다.
    (러너는 다른 작업이 아직 쓰는 중이라 import 를 시험 안에 둔다 — 러너가 바뀌어도 이 파일의 다른 시험은 모인다.)"""
    from scripts import qc_cycle_runner as CR

    assert J.hangul_only(text) == CR.hangul_only(text)
    assert J.letters(text) == CR.letters(text)
    assert J.has_alnum(text) == CR.has_alnum(text)


CASES = [  # (empty_flag, cer, text, asr_text)
    (1, 1.0, "가나다라마바사", "흠"), (1, 1.0, "가나다라마바사", "흠흠흠"), (1, 1.0, "가나다라마바사", "あいうえお"), (1, 1.0, "가나다라 3개", "흠"),
    (1, 1.0, "가나다라마바사", None), (1, 1.0, None, "흠"), (0, 0.6, "가나다라마바사", "가나"), (0, 0.5, "가나다라마바사", "가"), (0, 0.4999, "가나다라마바사", "가"),
    (0, 0.35, "가나다라마바사", "가"), (0, 0.9, "Hello 가나", "가"), (0, 0.9, None, None), (0, 0.2, "가나", "가나"), (1, 0.05, "가나다", "가나"), (0, None, "가나", None),
]


@pytest.mark.parametrize("ef,cer,text,asr", CASES)
def test_rule_reasons_match_cycle_runner_classify(ef, cer, text, asr):
    """같은 측정값·문장·글이면 순환 러너 classify_row 와 같은 종류를 고른다(empty·bad_cer). 사유 키도 러너의 「건수만」 키와 같은 이름(cer_border 는 러너만 — 이 모듈은 SQL 로 센다)."""
    from scripts import qc_cycle_runner as CR

    m = {"empty_flag": ef, "cer": cer}
    sel, excl = CR.classify_row(m, text, asr, CR.Rules(kinds=("empty", "bad_cer")))
    mine = [k for k, w in (("empty", J.empty_reason(ef, text, asr)), ("bad_cer", J.bad_cer_reason(cer, text))) if w is None]
    assert mine == sel
    if not sel and excl and excl != "cer_border":
        assert excl in {J.empty_reason(ef, text, asr), J.bad_cer_reason(cer, text)}


def test_rule_reason_boundaries():
    """경계: CER 0.5 는 고른다 · 0.4999 는 아니다 · 받아쓰기 2자는 빈 소리 · 3자는 아니다 · 전각 숫자도 숫자다 · 글이 없으면 고르지 않는다."""
    assert J.bad_cer_reason(0.5, "가나") is None and J.bad_cer_reason(0.4999, "가나") == "cer_below" and J.bad_cer_reason(None, "가나") == "cer_below"
    assert J.bad_cer_reason(0.9, "１２가") == "cer_alnum" and J.bad_cer_reason(0.9, None) == "cer_no_text"
    assert J.empty_reason(1, "가나다", "가나") is None and J.empty_reason(1, "가나다", "가 나 다") == "empty_long_asr"
    assert J.empty_reason(0, "가나다", "") == "empty_off" and J.empty_reason(1, "가나다", None) == "empty_no_text" and J.empty_reason(1, "가ab", "") == "empty_not_hangul"
    assert J.CER_BAD_MIN == 0.5 and J.EMPTY_MAX_CHARS == 2 and J.RETEST_EVAL_VERSION == qc_retest.EVAL_VERSION_DEFAULT


# ---------------------------------------------------------------- 재검사 합집합 판정 (순수)

CLEAN = {f"{k}_flag": 0 for k in ("leak", "tail", "repeat", "collapse", "empty", "bad")}


def row(uid: int, run_id: int = 1, **kw) -> dict:
    return {"utt_id": uid, "run_id": run_id, "read_error": None, **CLEAN, **kw}


@pytest.mark.parametrize("kind,col", J.UNION_FLAGS)
def test_each_union_item_alone_fails(kind, col):
    """합집합의 여섯 항목(누출·끝 잘림·반복·붕괴·빈 소리·CER>0.2=bad_flag) 각각이 혼자서 실패를 만든다 — 하나라도 빠지면 이 시험이 잡는다."""
    v = J.judge_retest_pass([7], [row(7, **{col: 1})])[7]
    assert (v.status, v.kinds, v.run_ids) == (J.FAIL, (kind,), (1,))


def test_union_judgement_rows_read_errors_and_missing():
    """여러 행은 OR(어느 행이든 켜지면 실패 · 켜진 것의 합집합 순서대로) · 읽기 오류 행은 쓰지 않는다(그것뿐이면 read_error) · 행이 없으면 unmeasured ·
    플래그가 빈(None) 행만 있으면 통과로 치지 않는다(incomplete) · 대상 밖 발화의 행은 무시 · 집계."""
    rows_ = [row(1), row(2, 3, tail_flag=1), row(2, 4, leak_flag=1), row(3, read_error="읽기 실패", tail_flag=None),
             row(4, read_error="x"), row(4, 2), row(5, bad_flag=None), row(6, bad_flag=None, repeat_flag=1), row(99, tail_flag=1)]
    got = J.judge_retest_pass([1, 2, 3, 4, 5, 6, 8], rows_)
    assert set(got) == {1, 2, 3, 4, 5, 6, 8}
    assert got[1].status == J.PASS and got[1].kinds == ()
    assert (got[2].status, got[2].kinds, got[2].run_ids) == (J.FAIL, ("leak", "tail"), (3, 4))
    assert got[3].status == J.READ_ERROR and got[4].status == J.PASS and got[5].status == J.INCOMPLETE
    assert (got[6].status, got[6].kinds) == (J.FAIL, ("repeat",)) and got[8].status == J.UNMEASURED
    assert J.tally(got) == {"n": 7, "pass": 2, "fail": 2, "incomplete": 1, "read_error": 1, "unmeasured": 1, "fail_kinds": {"leak": 1, "tail": 1, "repeat": 1}}


def test_accepts_judge_row_measurements():
    """qc_retry_loop.judge_row 의 측정값(임계판 2 로 다시 잰 m — 열 이름이 같다)에 utt_id 만 더해 넘길 수 있다: 끝 잘림·반복·붕괴가 없는 누출 발화는 세 종류 기준이면 통과지만 합집합으로는 실패."""
    ref_texts = {"s1": "참조 문장입니다", **{f"z{i}": f"다른 화자 {i} 끝말 가나다{chr(0xAC00 + i * 37)}" for i in range(21)}}
    ref_syl, all_refs = {s: syl(t) for s, t in ref_texts.items()}, make_all_refs(ref_texts)
    text = "오늘은 날씨가 정말 좋아서 산책을 했습니다"
    base = {"run_id": 5, "utt_id": 70, "speaker_id": "s1", "threshold_version": 1, "read_error": None, "u_utt": 70, "text": text, "pron": None, "n_tok": 40,
            "asr_text": "문장입니다 " + text, "repeat_unit": ""}
    first = L.judge_row({**base, **CLEAN, "leak_flag": 0}, 2, ref_syl, all_refs)   # 저장 플래그는 자기 검사용 — 다시 잰 값을 본다
    m = first["m"]
    assert m["leak_flag"] == 1 and not (m["tail_flag"] or m["repeat_flag"] or m["collapse_flag"])
    v = J.judge_retest_pass([70], [{**m, "utt_id": 70, "run_id": 5}])[70]
    assert v.status == J.FAIL and v.kinds[0] == "leak" and not {"tail", "repeat", "collapse"} & set(v.kinds)


# ---------------------------------------------------------------- SQL 조각 (일회성 MySQL)


def _run(db, ev: str) -> int:
    def go(cur):
        cur.execute("INSERT INTO qc_runs (eval_version, kind, arm, status) VALUES (%s, 'confirm', 'confirm', 'done')", (ev,))
        return int(cur.lastrowid)
    return db.call_with_retry(go)


def _sample(db, rid: int, uid: int, read_error: str | None = None, **flags) -> None:
    v = {**CLEAN, **flags}
    run(db, "INSERT INTO qc_samples (run_id, utt_id, speaker_id, arm, threshold_version, cer, bad_flag, leak_flag, tail_flag, repeat_flag, collapse_flag, empty_flag, read_error)"
            " VALUES (%s, %s, 's1', 'confirm', 1, %s, %s, %s, %s, %s, %s, %s, %s)",
        (rid, uid, None if read_error else 0.1, *[None if read_error else v[f"{k}_flag"] for k in ("bad", "leak", "tail", "repeat", "collapse", "empty")], read_error))


def test_sql_reads_only_retest_rounds_by_default_and_runs_read_only(mdb, schema_db):
    """retest_verdicts: 기본은 재검사 eval_version(w3gpu-retest) 라운드의 행만 — 다른 판(w3gpu-2)의 이상은 기본 판정에 안 들어가고 None 을 주면 들어간다.
    정확히 CER 0.2 문제: bad_flag 를 쓰므로 FLOAT 비교에 흔들리지 않는다. SQL 은 SELECT 뿐 · 읽기 전용 세션에서 돈다 · 빈 목록은 조회 없이 빈 결과."""
    r1, r2 = _run(mdb, J.RETEST_EVAL_VERSION), _run(mdb, "w3gpu-2")
    _sample(mdb, r1, 10)
    _sample(mdb, r1, 11, empty_flag=1)
    _sample(mdb, r1, 12, read_error="읽기 실패")
    _sample(mdb, r2, 10, leak_flag=1)
    run(mdb, "UPDATE qc_samples SET cer=0.2 WHERE utt_id=10")                     # FLOAT 0.2 → 0.2000000029 — bad_flag(0)이 기준이다
    ro = make_readonly_db(schema_db[1], 10)
    try:
        got = ro.call_with_retry(lambda cur: J.retest_verdicts(cur, [10, 11, 12, 13]))
        assert {u: v.status for u, v in got.items()} == {10: J.PASS, 11: J.FAIL, 12: J.READ_ERROR, 13: J.UNMEASURED}
        assert got[11].kinds == ("empty",) and got[10].run_ids == (r1,)
        allv = ro.call_with_retry(lambda cur: J.retest_verdicts(cur, [10], None))
        assert allv[10].status == J.FAIL and allv[10].kinds == ("leak",) and allv[10].run_ids == (r1, r2)
        rows_ = ro.call_with_retry(lambda cur: J.fetch_retest_rows(cur, [11, 10], chunk=1))
        assert [(r["utt_id"], r["eval_version"]) for r in rows_] == [(10, J.RETEST_EVAL_VERSION), (11, J.RETEST_EVAL_VERSION)]
        assert ro.call_with_retry(lambda cur: J.retest_verdicts(cur, [])) == {}
        with pytest.raises(pymysql.err.MySQLError):
            ro.call_with_retry(lambda cur: cur.execute("DELETE FROM qc_samples"))
    finally:
        ro.close()
    for n_evs in (0, 2):
        sql = J.retest_rows_sql(3, n_evs)
        assert sql.startswith("SELECT") and sql.count("%s") == 3 + n_evs and not any(w in sql.upper() for w in ("INSERT", "UPDATE ", "DELETE"))
    with pytest.raises(ValueError):
        J.retest_rows_sql(0)
