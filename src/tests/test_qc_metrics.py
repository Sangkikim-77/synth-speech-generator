"""품질 평가 지표(lib/qc_metrics.py) — 순수 함수. KPI-QE-01(누출)·02(끝 잘림)·04(반복·붕괴)·06(CER) · 승격 선례(10-27 metrics.py 자기 검사)와 같은 값."""

from __future__ import annotations

import pytest

from lib import qc_metrics as M

TARGET = "내일 아침에 회의가 있습니다"
REFS = M.make_all_refs({f"s{i:02d}": f"참조 {i} 번째 끝말 {'가나다라마바사아자차카타파하'[i % 14]}입니다 저녁 먹었어" for i in range(30)})
REF_OF_S05 = M.syl("오늘은 날씨가 정말 좋습니다 감사합니다")   # 누출 시험 화자의 ref_text 한글 음절열


def m(hyp: str, text: str = TARGET, pron: str | None = None, n_tok: int | None = 20, ref: str = REF_OF_S05, utt_id: int = 1, spk: str = "s05") -> dict:
    """측정(공통 인자)."""
    return M.measure(utt_id=utt_id, speaker_id=spk, text=text, pron=pron, hyp=hyp, n_tok=n_tok, ref_syl=ref, all_refs=REFS)


# ---------------------------------------------------------------- 정규화·CER (선례 metrics.py 자기 검사와 같은 값)


@pytest.mark.parametrize("n,want", [(24, "이십사"), (10, "십"), (2003, "이천삼"), (1986, "천구백팔십육"), (10000, "만"), (65, "육십오"), (110000, "십일만"),
                                    (100000000, "일억"), (0, "영"), (1001, "천일")])
def test_sino(n, want):
    """한자어 숫자 읽기(선례 metrics.py 의 자기 검사 10건)."""
    assert M.sino(n) == want


def test_conv_and_keep_c():
    """B 정규화(숫자·%·영문)와 C 정규화."""
    assert M.conv("10%") == "십퍼센트" and M.conv("GPX") == "지피엑스" and M.conv("3.5배") == "삼점오배" and M.read_num("010") == "공일공"
    assert M.keep_c("1,000원 COVID-19!") == "1000원covid19"


def test_cer_main_is_min_of_abc():
    """KPI-QE-06: 주 지표 cer = min(A, B, C) — 선례 정의(summary.json 평균 0.0127). A 는 숫자 표기 차이를 센다. 제안서의 min(B,C)와 다른 정의라는 점이 이 시험의 목적이다."""
    r = M.compare("지난달 이십사일 접종", "지난달 24일 접종", "지난달 24일 접종")
    assert r["cer"] == 0 and r["cer_A"] > 0 and r["cer_B"] == 0 and r["cer_C"] == 0
    assert r["cer"] == min(r["cer_A"], r["cer_B"], r["cer_C"])
    # A 가 가장 작은 경우(영문 단어를 글자 이름으로 읽으면 손해) — min 에 A 가 들어 있어야 한다. min(B,C) 라면 cer 가 더 크다.
    x = M.compare(None, "쿠버네티스 Kubernetes 배포", "쿠버네티스 Kubernetes 배포")
    assert x["cer"] == 0
    y = M.compare(None, "안녕하세요 쿠버네티스", "안녕하세요 쿠버네티스 Kubernetes")
    assert y["cer_A"] == 0 and y["cer_B"] > 0 and y["cer_C"] > 0 and y["cer"] == 0 and y["use"] == "A"   # min(B,C) 정의라면 0 이 아니다


def test_pron_target_vs_text():
    """pron 이 있으면 A·B 는 pron(TTS 입력)에, C 는 text(원문)에 대고 잰다 — 숫자를 읽은 받아쓰기가 B 로 0 이 된다."""
    r = M.compare("이십사일 접종", "24일 접종", "이십사일 접종")
    assert r["cer_A"] == 0 and r["cer_B"] == 0 and r["cer_C"] > 0 and r["cer"] == 0 and r["use"] == "B"


def test_empty_hyp():
    """빈 받아쓰기: empty_flag=1, CER 1.0, 불량."""
    x = m("")
    assert x["empty_flag"] == 1 and x["cer"] == 1.0 and x["bad_flag"] == 1 and x["len_ratio"] == 0.0
    assert x["collapse_flag"] == 0     # CER 정확히 1.0 은 붕괴가 아니다(> 1 만) — 빈 받아쓰기는 붕괴가 아니라 빈 소리
    assert m(TARGET)["empty_flag"] == 0   # 대조군


def test_exact_has_no_flags():
    """정답 그대로면 모든 플래그가 0 · CER 0 (대조군)."""
    x = m(TARGET)
    assert x["cer"] == 0 and all(x[k] == 0 for k in ("bad_flag", "leak_flag", "tail_flag", "repeat_flag", "collapse_flag", "empty_flag"))
    assert x["lead_extra_syl"] == 0 and x["tail_missing_syl"] == 0 and x["repeat_unit"] == "" and x["leak_chance"] == 0.0


def test_bad_threshold_boundary():
    """불량 = CER > 0.2 (정확히 0.2 는 아니다)."""
    t = "가나다라마바사아자차"          # 10 음절
    two = m("가나다라마바사아", text=t)   # 2/10 = 0.2
    three = m("가나다라마바사", text=t)  # 3/10 = 0.3
    assert two["cer"] == 0.2 and two["bad_flag"] == 0
    assert three["cer"] == 0.3 and three["bad_flag"] == 1


# ---------------------------------------------------------------- 누출 (KPI-QE-01)


def test_leak_detects_ref_tail():
    """참조 ref_text 의 끝말이 합성음 맨 앞에 붙으면 누출(leak_sim ≥ 0.75). 대조군: 관련 없는 앞 군더더기는 앞에 붙었어도 누출이 아니다."""
    leaked = m("감사합니다 " + TARGET)
    assert leaked["lead_extra_syl"] == 5 and leaked["leak_sim"] == 1.0 and leaked["leak_flag"] == 1
    other = m("저녁먹었어 " + TARGET)
    assert other["lead_extra_syl"] == 5 and other["leak_sim"] < 0.75 and other["leak_flag"] == 0
    assert m(TARGET)["leak_flag"] == 0


def test_leak_threshold_is_075_inclusive():
    """임계 0.75 이상(경계 포함): 자모 유사도 정확히 0.75 → 누출, 0.7 → 아니다. 임계를 바꾸는 뮤턴트를 죽이는 경계 시험."""
    at = m("사랑합니다 " + TARGET)       # tail_match = 0.75
    below = m("감사하다 " + TARGET)      # 0.7
    assert at["leak_sim"] == 0.75 and at["leak_flag"] == 1
    assert below["leak_sim"] == 0.7 and below["leak_flag"] == 0
    assert M.THRESHOLDS[1]["leak_sim"] == 0.75


def test_leak_threshold_comes_from_version(monkeypatch):
    """플래그는 THRESHOLDS[threshold_version] 에서 온다 — 임계를 올리면 같은 소리가 누출이 아니게 된다(코드에 박힌 숫자가 아니다)."""
    monkeypatch.setitem(M.THRESHOLDS, 1, {**M.THRESHOLDS[1], "leak_sim": 0.99})
    assert m("사랑합니다 " + TARGET)["leak_flag"] == 0
    assert m("감사합니다 " + TARGET)["leak_flag"] == 1


def test_leak_chance_baseline():
    """우연 기대치: 같은 입력이면 같은 값(utt_id 가 seed) · 0~1 · 자기 화자는 비교에서 빠진다 · 화자 21명 미만이면 거부."""
    a = M.leak_chance("감사합니다", 7, "s05", REFS)
    assert a == M.leak_chance("감사합니다", 7, "s05", REFS) and 0.0 <= a <= 1.0
    # 모든 다른 화자 ref 끝이 같은 말이면 우연 기대치가 1 (자기 화자는 제외되므로 20명 전부 일치)
    same = M.make_all_refs({f"s{i:02d}": "꼭 감사합니다" for i in range(30)})
    assert M.leak_chance("감사합니다", 3, "s01", same) == 1.0
    assert M.leak_chance("가나다라마", 3, "s01", same) < 1.0
    with pytest.raises(ValueError, match="21명"):
        M.make_all_refs({f"s{i}": "가" for i in range(20)})
    assert [s for s, _ in REFS] == sorted(s for s, _ in REFS)


def test_leak_chance_matches_independent_computation():
    """우연 기대치 = (utt_id seed 로 21명을 뽑아 자기를 빼고 앞 20명) 중 유사도 ≥ 0.75 인 비율 — 독립 재구현과 값이 같다(21·20·0.75 를 바꾸는 변형을 잡는다)."""
    import random

    refs = M.make_all_refs({f"s{i:02d}": ("꼭 감사합니다" if i % 3 == 0 else f"전혀 다른 말 {i} 번 입니다") for i in range(40)})
    lead = M.syl("감사합니다")
    for uid in (1, 2, 3, 77, 12345):
        rng = random.Random(uid)
        oth = [r for s, r in rng.sample(list(refs), 21) if s != "s05"][:20]
        want = sum(M.tail_match(lead, o) >= 0.75 for o in oth) / len(oth)
        assert M.leak_chance(lead, uid, "s05", refs) == want
        assert len(oth) in (20, 19)          # 자기 화자가 뽑혔으면 19(앞 20 이 아니라 남은 것) — 분모는 실제 비교 수
    vals = {M.leak_chance(lead, u, "s05", refs) for u in range(1, 60)}
    assert len(vals) > 3


def test_leak_chance_recorded_only_for_lead():
    """앞 군더더기가 없으면 우연 기대치·유사도는 0 (계산하지 않는다)."""
    x = m(TARGET)
    assert x["leak_chance"] == 0.0 and x["leak_sim"] == 0.0


# ---------------------------------------------------------------- 끝 잘림 (KPI-QE-02)


def test_tail_missing_syllables():
    """뒤 30 % 가 잘린 소리: 끝 빠짐 음절 ≥ 3 이고 길이비 < 0.7 → tail_flag. 정상은 0."""
    t = "내일 아침에 회의가 있고 오후에는 출장을 떠납니다"           # 21 음절
    cut = "내일 아침에 회의가 있고 오후에는"                         # 앞 14 음절 = 0.67
    x = m(cut, text=t)
    assert x["tail_missing_syl"] >= 3 and x["len_ratio"] < 0.7 and x["tail_flag"] == 1
    ok = m(t, text=t)
    assert ok["tail_missing_syl"] == 0 and ok["tail_flag"] == 0


def test_tail_flag_needs_both_conditions():
    """tail_flag 는 (길이비 < 0.7) 이고 (빠짐 ≥ 3). 한쪽만이면 아니다 — 긴 문장에서 3음절만 빠지면 길이비 ≥ 0.7, 짧은 문장에서 2음절 빠짐은 3 미만."""
    long_t = "내일 아침에 회의가 있고 오후에는 출장을 떠나고 모레는 쉬는 날입니다"   # 30 음절
    miss3 = m("내일 아침에 회의가 있고 오후에는 출장을 떠나고 모레는 쉬는 날", text=long_t)
    assert miss3["tail_missing_syl"] == 3 and miss3["len_ratio"] >= 0.7 and miss3["tail_flag"] == 0
    short_t = "회의가 시작됨"                                          # 6 음절
    miss2 = m("회의가 시", text=short_t)                                 # 4 음절 = 길이비 0.67 < 0.7 이지만 빠짐은 2
    assert miss2["tail_missing_syl"] == 2 and miss2["len_ratio"] < 0.7 and miss2["tail_flag"] == 0


def test_tail_missing_is_nonnegative_and_net():
    """끝 빠짐 = max(0, 목표-전용 − hyp-전용). hyp 에 뒤가 덧붙으면 음수가 아니라 0."""
    x = m(TARGET + " 감사합니다 여러분")
    assert x["tail_missing_syl"] == 0 and x["tail_flag"] == 0


# ---------------------------------------------------------------- 반복·붕괴 (KPI-QE-04)


def test_repeat_unit_detection():
    """1~4음절 단위가 5번 이상 연속 되풀이되고 목표에는 없으면 반복 — 그 단위를 돌려준다."""
    assert M.rep_unit("내일 아침에 아아아아아아", TARGET) == "아"
    assert M.rep_unit("내일 아침에 하나둘 하나둘 하나둘 하나둘 하나둘 회의가", TARGET) == "하나둘"
    assert M.rep_unit("내일 아침에 아아아아 회의가", TARGET) == ""      # 4번은 아니다(5번 이상)
    assert M.rep_unit(TARGET, TARGET) == ""


def test_repeat_in_target_is_not_repeat():
    """목표 문장에 그 되풀이가 이미 있으면(예: 「와와와와와」) 반복이 아니다 — 목표에 없는 되풀이만."""
    t = "와와와와와 대단하다"
    assert M.rep_unit("와와와와와 대단하다", t) == ""
    assert M.rep_unit("와와와와와와와와와와 대단하다", t) == "와"      # 목표보다 길게 되풀이하면 반복
    assert m("와와와와와 대단하다", text=t)["repeat_flag"] == 0


def test_repeat_collapse_flags():
    """붕괴 = 토큰 ≥ 250 · CER > 1 · 반복. 각각 독립으로 건다 — 정상은 0."""
    assert m(TARGET, n_tok=250)["collapse_flag"] == 1
    assert m(TARGET, n_tok=249)["collapse_flag"] == 0
    long_hyp = TARGET + " " + "가나다라마바사아자차 " * 3
    big = m(long_hyp)
    assert big["cer"] > 1 and big["collapse_flag"] == 1
    rep = m(TARGET + " 아아아아아아아")
    assert rep["repeat_flag"] == 1 and rep["collapse_flag"] == 1 and rep["repeat_unit"] == "아"
    assert m(TARGET, n_tok=None)["collapse_flag"] == 0


# ---------------------------------------------------------------- 신뢰구간


def test_wilson_known_values():
    """KPI: 알려진 이항 값 — 0/1,400 → 상한 0.27 % (제안서 §2-3), 0/n 하한은 0, n=0 은 (0, 0), 5/100 → (0.0215, 0.1118)."""
    lo, hi = M.wilson(0, 1400)
    assert lo == 0.0 and hi == 0.0027
    assert M.wilson(0, 0) == (0.0, 0.0)
    assert M.wilson(5, 100) == (0.0215, 0.1118)
    lo2, hi2 = M.wilson(10, 10)
    assert hi2 == 1.0 and lo2 < 1.0


def test_measure_output_keys_match_columns():
    """measure 가 내는 키는 qc_samples 열 이름과 맞는다(lead_syl 만 보조)."""
    from lib.qc_repo import MEASURE_COLS

    keys = set(m(TARGET))
    assert keys - {"lead_syl"} <= set(MEASURE_COLS) | {"cer", "cer_a", "cer_b", "cer_c"}
    assert {"cer", "cer_a", "cer_b", "cer_c", "len_ratio", "lead_extra_syl", "leak_sim", "leak_chance", "tail_missing_syl", "n_tok", "repeat_unit",
            "bad_flag", "leak_flag", "tail_flag", "repeat_flag", "collapse_flag", "empty_flag"} <= keys


def test_no_verdict_names_in_flags():
    """D1: 판정(합격/불합격) 이름의 키가 없다 — 측정·측정 플래그뿐."""
    bad_words = ("pass", "verdict", "reject", "accept", "is_ok")
    assert [k for k in m(TARGET) if any(w in k for w in bad_words)] == []
