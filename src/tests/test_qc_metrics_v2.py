from lib import qc_metrics as M

REFS = M.make_all_refs({str(i): f"예시 문장 {i}" for i in range(22)})

def m(hyp: str, text: str, pron: str | None = None, n_tok: int | None = 20, v: int = 2) -> dict:
    """짧은 합성 사례 측정(누출 없음)."""
    return M.measure(utt_id=1, speaker_id="x", text=text, pron=pron, hyp=hyp, n_tok=n_tok, ref_syl="", all_refs=REFS, th_version=v)

def test_repeat_v2_min_count_boundary():
    """1~4 토큰 단위가 5번(repeat_min) 이상 잇달아야 반복 — 4번은 아니다. 한글 음절·영문 단어·숫자 덩어리 모두 토큰."""
    t = "내일 아침에 회의가 있습니다"
    assert m(t + " 아아아아아", t)["repeat_unit"] == "아" and m(t + " 아아아아", t)["repeat_flag"] == 0
    assert m(t + " docker docker docker docker docker", t)["repeat_unit"] == "docker"
    assert m(t + " docker docker docker docker", t)["repeat_flag"] == 0
    assert m(t + " 2020년 2020년 2020년 2020년 2020년", t)["repeat_unit"] == "2020년"
    assert m(t + " 2020년 2021년 2022년 2023년 2024년", t)["repeat_flag"] == 0       # 숫자가 다르면 같은 단위가 아니다(v1 은 「년」 반복)
    assert m(t + " 2020년 2021년 2022년 2023년 2024년", t, v=1)["repeat_unit"] == "년"
    assert m(t + " 하나 둘 하나 둘 하나 둘 하나 둘 하나 둘", t)["repeat_unit"] == "하나둘"   # 3 토큰 단위(하·나·둘)
    assert m(t + " 가나다라마 가나다라마 가나다라마 가나다라마 가나다라마", t)["repeat_flag"] == 0   # 5 토큰 단위는 1~4 밖(v1 의 1~4음절과 같은 한계)


def test_repeat_v2_excess_ratio_boundary():
    """목표에 같은 단위가 k_t 번 잇달아 있으면 받아쓰기 k_h ≥ 2·k_t 일 때만 반복: 목표 5 → 9 는 아니고 10 은 반복 · 목표 3 → 5 는 아니다(v1 은 반복) · 목표 1 → 5 는 반복."""
    t = "와와와와와 대단하다"
    assert m("와" * 9 + " 대단하다", t)["repeat_flag"] == 0
    assert m("와" * 10 + " 대단하다", t)["repeat_unit"] == "와"
    assert m("와" * 5 + " 대단하다", t)["repeat_flag"] == 0 and m("와" * 5 + " 대단하다", t, v=1)["repeat_flag"] == 0
    t3 = "하하하 웃었다"
    assert m("하하하하하 웃었다", t3)["repeat_flag"] == 0 and m("하하하하하 웃었다", t3, v=1)["repeat_flag"] == 1
    assert m("하" * 6 + " 웃었다", t3)["repeat_unit"] == "하"
    t1 = "제조 공정을 설명합니다"
    assert m("제조 제조 제조 제조 제조 공정을 설명합니다", t1)["repeat_unit"] == "제조"


def test_repeat_v2_counts_target_in_any_spelling():
    """목표 횟수는 TTS 입력(pron)·원문 text 의 토큰열과 둘의 발음 정규화(숫자·영문 → 한글 읽기)에서 센다 — 받아쓰기가 원문처럼 숫자·영문으로 적어도, 발음처럼 한글로 적어도 같은 단위다.
    회전(「오우」 ↔ 「우오」)도 같은 단위로 센다."""
    assert m("1 1 1 1 1 번", "1 1 1 1 1 번", pron="일 일 일 일 일 번")["repeat_flag"] == 0        # 받아쓰기 = 원문 표기
    assert m("일 일 일 일 일 번", "1 1 1 1 1 번", pron="일 일 일 일 일 번")["repeat_flag"] == 0      # 받아쓰기 = 발음
    assert m("A A A A A 배터리", "에이 에이 에이 에이 에이 배터리")["repeat_flag"] == 0             # 영문 글자 ↔ 한글 읽기(B 정규화)
    assert m("A A A A A A A A A A 배터리", "에이 에이 에이 에이 에이 배터리")["repeat_unit"] == "a"   # 10 ≥ 2·5
    assert m("우오우오우오우오우오 소리", "오우오우오우오우오우 소리")["repeat_flag"] == 0               # 회전한 단위
    assert m("우오" * 9 + " 소리", "오우오우오우오우오우 소리")["repeat_flag"] == 0     # 회전으로 센 목표 5번 → 9 < 10(회전 없이 세면 4번 → 9 ≥ 8 로 반복이 된다)
    assert m("우오" * 10 + " 소리", "오우오우오우오우오우 소리")["repeat_unit"] == "우오"
    assert m("ㅋㅋㅋㅋㅋ", "ㅋㅋㅋㅋㅋ", pron="크크크크크")["repeat_flag"] == 0                        # pron 만 보면 놓친다 — 원문 text 도 본다


def test_repeat_v2_unit_fits_column():
    """반복 단위는 qc_samples.repeat_unit VARCHAR(16) 에 들어가게 16 자로 자른다(넘치면 strict 모드 INSERT 가 묶음째 실패해 라운드가 failed)."""
    long_word = "abcdefghijklmnopqrstu"
    r = m(" ".join([long_word] * 5), "짧은 문장")
    assert r["repeat_flag"] == 1 and r["repeat_unit"] == long_word[:16] and len(r["repeat_unit"]) == M.REPEAT_UNIT_MAX_CHARS == 16


def test_tokens_and_helpers():
    """토큰: 숫자 덩어리(안 쉼표 제거)·영문 단어(소문자)·그 밖의 글자 하나, 공백·문장부호 제거. 연속 횟수는 회전 포함 최대."""
    assert M.tokens("제420조, 1,000원 Docker-SGM!") == ["제", "420", "조", "1000", "원", "docker", "sgm"]
    assert M.tokens(None) == [] and M.tokens("ㅋㅋ 漢字") == ["ㅋ", "ㅋ", "漢", "字"]
    assert M._max_run("abababx", "ab") == 3 and M._max_run("babab", "ab") == 2 and M._max_run("xyz", "ab") == 0
    assert M._rep_re(5).pattern == M.RE_REP.pattern
    assert M.rep_unit_v2("가가가가가", "나", "나", {**M.THRESHOLDS[2], "repeat_min": 6}) == ""     # 횟수는 임계에서 온다
    assert M.rep_unit_v2("가가가가가가", "나", "나", {**M.THRESHOLDS[2], "repeat_min": 6}) == "가"


# ---------------------------------------------------------------- 붕괴·빈 소리(v2) 경계


def test_collapse_v2_token_cap_needs_cer_boundary():
    """붕괴의 토큰 상한 조건은 CER ≥ 0.3 일 때만: 상한(250) + CER 0.3 → 붕괴 · 0.2 → 아니다 · 249 + CER 0.5 → 아니다. CER > 1 은 토큰과 무관하게 붕괴."""
    t = "가나다라마바사아자차"           # 10 음절
    at = m("가나다라마바사", t, n_tok=250)    # CER 0.3
    below = m("가나다라마바사아", t, n_tok=256)   # 0.2
    assert at["cer"] == 0.3 and at["collapse_flag"] == 1
    assert below["cer"] == 0.2 and below["collapse_flag"] == 0 and m("가나다라마바사아", t, n_tok=256, v=1)["collapse_flag"] == 1
    assert m("가나다라마", t, n_tok=249)["collapse_flag"] == 0
    assert m(t + " 하마카타파거너더러머버서", t, n_tok=40)["collapse_flag"] == 1    # CER > 1


def test_empty_v2_boundary():
    """빈 소리 보강: 받아쓰기 글자(C — 한글·숫자·영문) ≤ 2 이고 길이비 < 0.1. 3 글자·길이비 0.1 은 아니다. 짧은 목표의 짧은 정답은 빈 소리가 아니다."""
    t21 = "가나다라마바사아자차카타파하거너더러머버서"     # 21 음절
    assert m("흠", t21)["empty_flag"] == 1 and m("흠", t21, v=1)["empty_flag"] == 0
    assert m("음 네", t21)["empty_flag"] == 1                      # 2 글자 / 21 = 0.095
    assert m("음 네 아", t21)["empty_flag"] == 0                   # 3 글자
    t42 = t21 * 2
    assert m("ok", t42)["empty_flag"] == 1 and m("12", t42)["empty_flag"] == 1   # 영문·숫자 2 글자(길이비는 발음 음절: 오케이 3/42 · 십이 2/42)
    assert m("ok", t21)["empty_flag"] == 0                         # 오케이 3/21 = 0.14 — 길이비가 낮지 않다
    t10 = "가나다라마바사아자차"
    assert m("흠", t10)["empty_flag"] == 0                         # 1 / 10 = 0.1 — 미만이 아니다
    assert m("네", "네")["empty_flag"] == 0 and m("", "네")["empty_flag"] == 1
    assert m("흠", "…!?")["empty_flag"] == 0                       # 목표에 읽을 글자가 없으면 길이비가 없다(보강 규칙을 쓰지 않는다)


