"""DPM 텍스트 정제 — 정규화·괄호 삭제·문단/문장 분리·제목 삭제·문장 제외 규칙(순수 함수, pyarrow 불필요)."""

from __future__ import annotations

import pytest

from lib.text_clean import config as C
from lib.text_clean.config import CleanConfig
from lib.text_clean.filters import check_sentence, has_repeat, mt_score
from lib.text_clean.segment import (
    DOUBT_SENT,
    MASK_SENT,
    is_terminated,
    normalize,
    prepare_doc,
    split_doc,
    split_paragraph,
    strip_brackets,
)

CFG = CleanConfig()


def sents(text: str) -> list[str]:
    """문서 → 문장 후보(제외 단위 제외) 목록."""
    return [s for par in split_doc(prepare_doc(text), CFG) for rule, s in par if rule is None]


def dropped(text: str) -> list[tuple[str, str]]:
    """문서 → (규칙, 조각) 목록(분리 단계에서 제외된 것)."""
    return [(r, s) for par in split_doc(prepare_doc(text), CFG) for r, s in par if r is not None]


# ------------------------------------------------------------------ 정규화
@pytest.mark.parametrize("raw,expected", [
    ("“안녕”하세요", '"안녕"하세요'),                 # 곡선 따옴표 → 직선
    ("‘가’ 와 ‘나’", "'가' 와 '나'"),
    ("ＡＢＣ　１２３", "ABC 123"),                   # NFKC: 전각 → 반각
    ("연구ㆍ개발", "연구·개발"),                      # 한글 가운뎃점 통일
    ("글쎄...", "글쎄."),                            # 말줄임표 접기
    ("정말?!?!", "정말?"),                           # 연속 ?! 접기
    ("좋아요~~", "좋아요"),                           # 문장 끝 장식 물결만 삭제
    ("정말 좋아요~~.", "정말 좋아요."),
    ("10~20명", "10~20명"),                         # 범위 물결은 보존(원칙 A)
    ("30일~90일", "30일~90일"),
    ("오전 7시~10시", "오전 7시~10시"),
    ("2 ~ 10일", "2 ~ 10일"),
    ("월~금", "월~금"),
    ("안녕~ 반가워", "안녕~ 반가워"),                  # 문장 중간 물결도 지우지 않는다(뜻이 달라질 수 있어 TN 이 제외)
    ("40∼60대", "40~60대"),                         # U+223C 를 물결로 통일(지우지는 않음)
    ("예치금⋅가상자산", "예치금·가상자산"),
    ("a\r\nb\rc", "a\nb\nc"),
    ("a&nbsp;b &amp; c", "a b & c"),
    ("① 첫째 ② 둘째", " 첫째  둘째"),                 # 동그라미 숫자는 숫자로 바뀌어 TN 을 오염시키기 전에 지운다
    ("가​나", "가나"),
])
def test_normalize(raw, expected):
    """규칙 1: 줄바꿈·특수 문자 정리."""
    assert normalize(raw) == expected


# ------------------------------------------------------------------ 괄호 삭제 (원칙 A: 지워도 문장이 성립하는 꼴만)
@pytest.mark.parametrize("raw,expected", [
    ("삼성전자(005930)는", "삼성전자는"),                      # 앞 낱말에 붙은 주석 — 지워도 문장 성립
    ("A [편집] B", "A  B"),                                  # 앞뒤가 공백인 보충
    ("가 {나} 다", "가  다"),
    ("【속보】 오늘", " 오늘"),                                  # 맨 앞 머리표
    ("[서울=뉴시스] 영국", " 영국"),                            # 기사 머리표(= 허용: 한글만, 숫자 없음)
    ("(주)삼성", "삼성"),                                      # 법인 표지
    ("인공지능(AI)은", "인공지능은"),                           # 한글 낱말 뒤 영문 약어 병기
    ("사용자(들)이", "사용자이"),
    ("바깥(안쪽(더 안쪽) 중간) 끝", "바깥 끝"),                 # 중첩 — 안쪽부터 모두 허용 꼴
    ("혼합 (a [b] c) 끝", "혼합  끝"),
    ("괄호 없음", "괄호 없음"),
])
def test_strip_brackets_allowed_forms(raw, expected):
    """규칙 1·원칙 A: 지워도 문장이 성립하는 괄호는 내용째 지운다(공백 정리는 이후 단계)."""
    assert strip_brackets(raw) == expected


@pytest.mark.parametrize("raw", [
    "분석해 (X)과 뇌피로",              # 괄호 속이 명사 — 지우면 조사만 남음(판정 표본 #27)
    "그는 (김철수)를 만났다",            # 앞 공백 + 뒤 바로 한글
    "그는 (김철수)씨를 만났다",          # 같은 꼴, 뒤가 조사가 아닌 낱말(앞공백+뒤한글 규칙만이 잡는다)
    "시간 복잡도는 O(n) 입니다",         # 영문자 뒤 함수꼴(#233)
    "함수 f(x) 를 구한다",
    "기간 (2019~2021) 동안",            # 괄호 속 범위
    "비율 (50%) 입니다",                # 괄호 속 퍼센트
    "식 (a=b) 이며",                    # 괄호 속 수식(한글 없음)
    "(수식) 이며 직각도 없고",          # 문장 머리 괄호 뒤가 어미
    "10(20) 개",                       # 숫자 바로 뒤 괄호
    "가(나]다",                         # 짝이 안 맞음
    "열린(괄호만",                      # 짝 없는 여는 괄호
    "닫힌)괄호만",                      # 짝 없는 닫는 괄호
])
def test_strip_brackets_doubtful_forms_are_marked_not_deleted(raw):
    """원칙 A: 지우면 문장이 성립하는지 확신할 수 없는 괄호는 지우지 않고 DOUBT 표지를 남긴다 → 그 문장은 bracket_doubtful 로 제외."""
    assert DOUBT_SENT in strip_brackets(raw)
    units = [(r, x) for par in split_doc(prepare_doc(raw + "."), CFG) for r, x in par]
    assert all((r or check_sentence(x, CFG)) in (C.R_BRACKET, C.R_TITLE, C.R_NOEND, C.R_SHORT, C.R_MARKUP) or DOUBT_SENT in x for r, x in units)


def test_strip_brackets_span_limit():
    """괄호 안이 span 을 넘으면 짝 없는 괄호로 보고 DOUBT 표지, 안이면 지운다."""
    long = "가" * 50
    assert DOUBT_SENT in strip_brackets(f"({long})", max_span=10)
    assert strip_brackets(f"({long})", max_span=100) == ""


def test_doubtful_bracket_sentence_is_excluded_with_its_own_rule():
    """문장째 제외되고 통계 키는 bracket_doubtful 이다(괄호를 지워 읽는 내용이 바뀐 문장을 만들지 않는다)."""
    units = [(r, x) for par in split_doc(prepare_doc("분석해 (X)과 뇌피로를 비교했습니다."), CFG) for r, x in par]
    assert len(units) == 1 and check_sentence(units[0][1], CFG) == C.R_BRACKET


# ------------------------------------------------------------------ 문단·줄·제목·문장
def test_wrapped_lines_are_joined_within_paragraph():
    """규칙 2: 한 문단 안 줄 끊김은 이어 붙인다."""
    t = "이 문장은 길어서 중간에 줄이 바뀌어도 한 문장으로 이어져서\n다시 읽히는 문장입니다."
    assert sents(t) == ["이 문장은 길어서 중간에 줄이 바뀌어도 한 문장으로 이어져서 다시 읽히는 문장입니다."]


def test_blank_line_is_paragraph_boundary():
    """문단은 빈 줄 경계 — 끝맺음 없는 줄도 다음 문단과 이어 붙이지 않는다."""
    t = "첫 문단은 끝맺음 없이 이어지는 길이가 충분히 긴 문장 조각이지만 문단이 끝나서\n\n둘째 문단은 새로 시작하는 문장입니다."
    pars = split_doc(prepare_doc(t), CFG)
    assert len(pars) == 2
    assert pars[1][0] == (None, "둘째 문단은 새로 시작하는 문장입니다.")


def test_each_line_ending_in_da_is_a_sentence_boundary():
    """줄이 다·요로 끝나면 문장 끝으로 보아 다음 줄과 잇지 않는다(마침표 없는 줄 단위 문장)."""
    t = "오늘은 날씨가 정말 좋았다\n내일도 날씨가 좋을 것이다"
    assert sents(t) == ["오늘은 날씨가 정말 좋았다", "내일도 날씨가 좋을 것이다"]


def test_section_titles_are_removed():
    """규칙 1: 끝맺음 없는 짧은 독립 줄·마크다운 #·번호 제목은 지운다."""
    t = "# 개요\n\n1. 배경\n\n이 보고서는 시험을 위한 것입니다.\n\n### 결론\n\n끝."
    assert sents(t) == ["이 보고서는 시험을 위한 것입니다.", "끝."]
    rules = [r for r, _ in dropped(t)]
    assert rules == [C.R_TITLE, C.R_TITLE, C.R_TITLE]


def test_short_wrapped_first_line_is_kept_when_it_follows_unterminated_text():
    """끝맺음 없는 줄 뒤에 오는 짧은 줄은 제목이 아니라 이어지는 문장의 일부다(문장 훼손 방지)."""
    t = "이 문장은 일부러 길게 써서 첫 줄이 끝맺음 없이 다음 줄로 이어지도록 만든 시험용 문장이며\n짧은 꼬리 부분입니다."
    assert len(sents(t)) == 1 and "짧은 꼬리 부분입니다." in sents(t)[0]


def test_title_boundary_is_inclusive_at_max_chars():
    """제목 길이 상한은 경계 포함: 정확히 title_max_chars 글자면 제목, 한 글자 넘으면 문장 조각."""
    at = "가" * CFG.title_max_chars
    assert split_paragraph(at, CFG)[0][0] == C.R_TITLE
    over = "가" * (CFG.title_max_chars + 1)
    assert split_paragraph(over, CFG)[0][0] is None


def test_title_max_chars_is_a_constant():
    """제목 길이 상한은 상수 — 크게 하면 긴 독립 줄도 제목이 된다."""
    line = "이것은 마흔 글자를 넘기는 끝맺음 없는 독립된 한 줄입니다만 문장은 아닌 것 같은 문구"
    assert split_paragraph(line, CFG)[0][0] is None or len(line) > CFG.title_max_chars
    big = CFG.replace(title_max_chars=200)
    assert split_paragraph(line, big)[0][0] == C.R_TITLE


QA_HEAD_CASES = [
    ("Q1: 이 시스템의 목표는 무엇인가요?", ["이 시스템의 목표는 무엇인가요?"]),
    ("A4: 정부는 추진하겠다고 밝혔습니다.", ["정부는 추진하겠다고 밝혔습니다."]),
    ("Q1.자동차 시트패드는 무엇입니까?", ["자동차 시트패드는 무엇입니까?"]),
    ("Q. 질문입니다.", ["질문입니다."]),
    ("A. 답입니다.", ["답입니다."]),
    ("Q10: 열 번째 질문입니다.", ["열 번째 질문입니다."]),
    ("Q : 공백이 낀 머리표입니다.", ["공백이 낀 머리표입니다."]),
    ("Q1: 첫 질문입니까? Q2: 둘째 질문입니까? A1: 첫 답입니다.", ["첫 질문입니까?", "둘째 질문입니까?", "첫 답입니다."]),
    ("Q1: 첫 질문입니까?\nA1: 첫 답입니다.", ["첫 질문입니까?", "첫 답입니다."]),
    # 대조군 — 머리표가 아닌 Q·A 는 그대로
    ("당신은 2개의 A4 용지를 인쇄합니다.", ["당신은 2개의 A4 용지를 인쇄합니다."]),
    ("2024년 Q4: EU 규제 대응을 합니다.", ["2024년 Q4: EU 규제 대응을 합니다."]),
    ("Q1과 Q2의 판매량은 다르다.", ["Q1과 Q2의 판매량은 다르다."]),
    ("A.I.는 인공지능이다.", ["A.I.는 인공지능이다."]),
    ("A4 용지를 샀다.", ["A4 용지를 샀다."]),
    ("변이체 A4: 두 위치의 소수성 잔기를 바꾼다.", ["변이체 A4: 두 위치의 소수성 잔기를 바꾼다."]),
    # v1.8 DTC7-02·03·05 — 선택지 머리표 A~E 는 모두 지운다 · 대화 머리표 P: 는 그대로(Q 만) · 앞의 대시·글머리표는 지나서 판정한다
    ("A: 가 선택지입니다. B: 나 선택지입니다. C: 다 선택지입니다. D: 라 선택지입니다. E: 마 선택지입니다.",
     ["가 선택지입니다.", "나 선택지입니다.", "다 선택지입니다.", "라 선택지입니다.", "마 선택지입니다."]),
    ("B1: 내용입니다.", ["내용입니다."]), ("E. 한글 선택지입니다.", ["한글 선택지입니다."]),
    ("F: 여섯째 선택지입니다.", ["F: 여섯째 선택지입니다."]), ("P: 비가 온다. Q: 땅이 젖는다.", ["P: 비가 온다.", "땅이 젖는다."]),
    ("Z: 대문자 아무 글자나 지우지 않는다.", ["Z: 대문자 아무 글자나 지우지 않는다."]),
    ("A123: 숫자 세 자리는 머리표가 아니다.", ["A123: 숫자 세 자리는 머리표가 아니다."]), ("B123: 세 자리도 아니다.", ["B123: 세 자리도 아니다."]),
    ("질문입니다? – A: 답입니다.", ["질문입니다?", "답입니다."]), ("1. 질문입니다? - A: 답입니다.", ["질문입니다?", "답입니다."]),
    ("• Q1: 불릿 질문입니다?", ["불릿 질문입니다?"]), ("질문입니다? • B: 불릿 답입니다.", ["질문입니다?", "불릿 답입니다."]),
    ("Query: 검색어를 넣는다.", ["Query: 검색어를 넣는다."]),
    ("q1: 소문자는 머리표가 아니다.", ["q1: 소문자는 머리표가 아니다."]),
    ("a: 소문자 a 도 머리표가 아니다.", ["a: 소문자 a 도 머리표가 아니다."]),
    ("Answer: 결과가 나온다.", ["Answer: 결과가 나온다."]),
]


def test_a_bare_qa_marker_line_is_dropped_silently_not_counted_as_a_title():
    """v1.7 결정 2: 머리표만 있는 줄(「Q1:」)은 목록 기호처럼 조용히 사라진다 — 제목 제외(R_TITLE)로 계상하지 않는다."""
    assert dropped("Q1:\n본문 문장입니다.") == []
    assert sents("Q1:\n본문 문장입니다.") == ["본문 문장입니다."]


@pytest.mark.parametrize("raw,expected", QA_HEAD_CASES, ids=[c[0] for c in QA_HEAD_CASES])
def test_qa_head_markers_are_removed_only_at_the_start_of_a_line_or_sentence(raw, expected):
    """v1.7 결정 2: 줄·문장 맨 앞의 문답 머리표(Q1: · A4: · Q. · A.)는 지운다(「큐원」「에이포」로 읽히지 않게). 문장 중간 Q4·A4 와 콜론·점이 없는 Q1과 는 그대로."""
    assert sents(raw) == expected


@pytest.mark.parametrize("raw,expected", [
    ("1. 첫째 항목입니다.", ["첫째 항목입니다."]),
    ("(1) 괄호 번호 항목입니다.", ["괄호 번호 항목입니다."]),
    ("가) 한글 번호 항목입니다.", ["한글 번호 항목입니다."]),
    ("A) 보기 기호 항목입니다.", ["보기 기호 항목입니다."]),
    ("- 대시 목록 항목입니다.", ["대시 목록 항목입니다."]),
    ("• 점 목록 항목입니다.", ["점 목록 항목입니다."]),
    ("> 인용 줄입니다.", ["인용 줄입니다."]),
    ("**굵은 글씨**로 쓴 문장입니다.", ["굵은 글씨로 쓴 문장입니다."]),
])
def test_list_markers_removed_and_sentence_kept(raw, expected):
    """규칙 3: 목록/보기 기호 앞머리는 지우고 남은 문장은 유지."""
    assert sents(raw) == expected


def test_brackets_deleted_inside_sentences_and_leading_bylines():
    """규칙 1: 문장 속 괄호와 맨 앞 [기자·매체] 표시는 내용째 사라지고 나머지 문장이 남는다."""
    assert sents("삼성전자(005930)는 오늘 상승했습니다.") == ["삼성전자는 오늘 상승했습니다."]
    assert sents("[서울=뉴시스] 영국 위원회가 출범했다.") == ["영국 위원회가 출범했다."]


def test_markdown_table_and_code_are_markup():
    """규칙 3: 표·코드 블록·수평선은 markup 으로 제외."""
    t = "| a | b |\n|---|---|\n\n```python\nprint(1)\n\nx = 2\n```\n\n---\n\n정상 문장입니다."
    assert sents(t) == ["정상 문장입니다."]
    assert {r for r, _ in dropped(t)} == {C.R_MARKUP}


@pytest.mark.parametrize("raw,expected", [
    ("첫째 문장입니다. 둘째 문장입니다.", ["첫째 문장입니다.", "둘째 문장입니다."]),
    ("정말요? 그렇습니다! 알겠어요.", ["정말요?", "그렇습니다!", "알겠어요."]),
    ("금리는 3.5퍼센트입니다. 다음 문장입니다.", ["금리는 3.5퍼센트입니다.", "다음 문장입니다."]),   # 소수점은 안 가른다
    ("2021. 10. 6. 에 작성한 글입니다.", ["2021. 10. 6. 에 작성한 글입니다."]),                  # 날짜 점
    ("Dr. Kim 은 의사입니다. 다음.", ["Dr. Kim 은 의사입니다.", "다음."]),                       # 약어
    ('그는 "가자. 지금." 이라고 말했다. 다음 문장이다.', ['그는 "가자. 지금." 이라고 말했다.', "다음 문장이다."]),   # 따옴표 안 보호
    ("처음 문장입니다 그 다음 문장입니다 마지막 문장입니다", ["처음 문장입니다", "그 다음 문장입니다", "마지막 문장입니다"]),  # 습니다 뒤 공백
])
def test_sentence_split(raw, expected):
    """규칙 2: 문장 분리(. ? ! 및 종결어미, 소수점·날짜·약어·따옴표 안 보호)."""
    assert sents(raw) == expected


# ------------------------------------------------------------------ 문장 제외 규칙 (양성 + 대조군)
GOOD = "오늘은 날씨가 정말 좋아서 공원에 다녀왔습니다."


def test_good_sentence_passes():
    """대조군: 정상 문장은 어떤 규칙에도 안 걸린다."""
    assert check_sentence(GOOD, CFG) is None


@pytest.mark.parametrize("s,rule", [
    (f"김{MASK_SENT}수 씨가 말했습니다.", C.R_MASK),
    ("자세한 내용은 https://example.com/a 를 보세요.", C.R_URL),
    ("문의는 test@example.com 으로 하세요.", C.R_URL),
    ("전화는 010-1234-5678 번입니다.", C.R_URL),
    ("계좌는 110-123-456789 입니다.", C.R_URL),
    ("고객센터 1588-1234 로 연락하세요.", C.R_URL),
    ("주문번호는 123456789012 입니다.", C.R_URL),
    ("naver.com 에서 검색했습니다.", C.R_URL),
    ("그는 그렇게 주장했다.1 그리고 다음 문장이 이어졌다.", C.R_MARKUP),     # 각주 번호
    ("코드는 `x = 1` 로 씁니다.", C.R_MARKUP),
    ("식은 a^2 + b^2 입니다.", C.R_MARKUP),
    ("<div> 태그를 씁니다.", C.R_MARKUP),
    ("표는 | a | b | 입니다.", C.R_MARKUP),
    ("Copyright 2020 All rights reserved.", C.R_FOOTER),
    ("조회수 1234 댓글 5", C.R_FOOTER),
    ("무단 전재 및 재배포 금지", C.R_FOOTER),
    ("아아아아아아아 좋아요.", C.R_REPEAT),
    ("정말 정말 정말 정말 좋아요.", C.R_REPEAT),
    ("오늘은 날씨가 좋다 中文 입니다.", C.R_CHARS),     # 한자
    ("오늘은 날씨가 좋아요 😀 정말.", C.R_CHARS),               # 이모지
    ("오늘은 ★ 날씨가 좋아요.", C.R_CHARS),                    # 기타 기호
    ("This is an English sentence with 한국어 한 조각.", C.R_LOWKO),
    ("오늘은 날씨가 정말 좋아서 공원에 다녀왔", C.R_NOEND),       # 끝맺음 없음
    ("다음과 같습니다:", C.R_NOEND),
    ("네.", C.R_SHORT),
])
def test_sentence_rules(s, rule):
    """규칙 3: 문장 단위 제외 규칙마다 입력 → 기대 규칙."""
    assert check_sentence(s, CFG) == rule


@pytest.mark.parametrize("raw", ["홍**동 씨가 다녀갔습니다.", "OOO 씨가 다녀갔습니다.", "○○○ 씨가 다녀갔습니다.", "XXX 씨가 다녀갔습니다.",
                                 "[이름] 님이 다녀갔습니다.", "<PER> 님이 다녀갔습니다.", "***님이 다녀갔습니다.", "OO대학교에 다닙니다.", "[직책] 님이 다녀갔습니다.",
                                 "김*수 씨가 다녀갔습니다."])
def test_mask_forms_in_real_data_are_excluded(raw):
    """규칙 3: 실데이터에서 확인한 비식별 가림 표시(별표·○·OOO·XXX·[이름]·<PER>)는 괄호 삭제에 지워지지 않고 mask 로 제외된다."""
    out = [(r, s) for par in split_doc(prepare_doc(raw), CFG) for r, s in par]
    assert len(out) == 1
    rule, s = out[0]
    assert (rule or check_sentence(s, CFG)) == C.R_MASK


def test_oop_oom_are_not_mask():
    """OO·OOO 가림 표시와 달리 OOP·OOM 같은 영어 약어는 mask 로 오탐하지 않는다(실데이터 OOP/OOM/OOPS 수백 건)."""
    out = [(r, s) for par in split_doc(prepare_doc("OOP 는 객체지향 프로그래밍을 뜻합니다."), CFG) for r, s in par]
    assert out == [(None, "OOP 는 객체지향 프로그래밍을 뜻합니다.")]


def test_single_star_footnote_is_not_mask():
    """한 글자 별표(각주 표시)는 mask 가 아니라 markup 으로 센다."""
    out = [(r, s) for par in split_doc(prepare_doc("*참고 사항입니다."), CFG) for r, s in par]
    assert check_sentence(out[0][1], CFG) == C.R_MARKUP


@pytest.mark.parametrize("s", [
    "재고 조회를 원하시면 말씀해 주세요.",                         # 판정 DTC-07: 보통 문장 속 낱말은 꼬리말이 아니다
    "한국의 소득세법에서는 저작권료 등 기타소득을 따로 정한다.",
    "자세한 사항은 첨부 파일을 확인해 주시기 바랍니다.",
    "구독 서비스는 월 단위로 결제됩니다.",
    "이 도구는 인쇄 기능을 지원합니다.",
])
def test_ordinary_sentences_with_footer_words_are_kept(s):
    """web_footer 는 꼬리말 낱말이 든 **짧은 줄**에만 건다(긴 보통 문장은 남긴다)."""
    assert check_sentence(s, CFG) is None


def test_long_line_with_footer_word_is_not_footer():
    """꼬리말 낱말은 짧은 줄에서만 의미가 있다 — 30자를 넘는 줄은 낱말이 들어 있어도 web_footer 가 아니다(다른 규칙이 본다)."""
    s = "저작권료 등 기타소득과 관련한 세법상 규정을 아래와 같이 자세히 정리해 둔 내용"
    assert len(s) > 30 and check_sentence(s, CFG) != C.R_FOOTER


@pytest.mark.parametrize("s", ["저작권 문의", "첨부 파일 다운로드", "이전글 다음글", "댓글 쓰기", "© 2020 뉴스 무단 전재 금지"])
def test_short_footer_lines_are_still_excluded(s):
    """대조군: 짧은 꼬리말 줄은 그대로 제외한다."""
    assert check_sentence(s, CFG) == C.R_FOOTER


def test_hangul_ratio_is_a_constant():
    """한국어 비율 기준은 상수."""
    s = "Samsung Galaxy 폰을 샀습니다."
    assert check_sentence(s, CFG) == C.R_LOWKO
    assert check_sentence(s, CFG.replace(min_hangul_ratio=0.2)) is None


def test_long_digit_threshold_is_a_constant():
    """긴 숫자열 기준은 상수. 쉼표 숫자·소수는 안 걸린다."""
    assert check_sentence("값은 1234567 입니다.", CFG) is None
    assert check_sentence("값은 1234567 입니다.", CFG.replace(long_digit_run=7)) == C.R_URL
    assert check_sentence("값은 1,234,567,890 입니다.", CFG) is None
    assert check_sentence("값은 3.14159265 입니다.", CFG) is None


def test_date_is_not_phone():
    """날짜(2021-10-06)는 계좌·전화로 오탐하지 않는다."""
    assert check_sentence("2021-10-06 에 작성한 글입니다.", CFG) is None


def test_hotline_year_range_is_not_hotline():
    """연도 범위(1933-1937)는 고객센터 번호 형식과 헷갈리지 않는다."""
    assert check_sentence("1933-1937년에 있었던 일입니다.", CFG) is None


def test_has_repeat_variants():
    """같은 글자·같은 단어 연속·낮은 단어 다양성."""
    assert has_repeat("하하하하하하 웃었다.", CFG)
    assert has_repeat("가 나 나 나 다", CFG)
    assert not has_repeat("정상적인 문장입니다.", CFG)
    assert has_repeat("a b a b a b a b a b a b", CFG)


def test_is_terminated():
    """끝맺음 판정."""
    assert is_terminated("갑니다.")
    assert is_terminated('그가 "간다."')
    assert is_terminated("먹었다")
    assert not is_terminated("개요")
    assert not is_terminated("중요")          # 명사 중요/필요 는 끝맺음이 아니다
    assert not is_terminated("")


def test_mt_score_flags_translationese_and_not_plain_korean():
    """규칙 4(1차 지표): 번역투 지표는 번역투에 점수를 주고 평이한 문장에는 주지 않는다."""
    plain = "오늘은 날씨가 좋아서 산책을 했습니다."
    mt = "그것은 그들에 의해 만들어졌고 에 대해서 보여지는 것이다."
    assert mt_score(plain)[0] == 0
    sc, hits = mt_score(mt)
    assert sc >= CFG.mt_flag_threshold and "pronoun" in hits and "passive_double" in hits


# ------------------------------------------------------------------ 2R 결정 6 · 조사로 시작하는 조각
@pytest.mark.parametrize("s", [
    "을 그대로 히스토그램에 옮겨 보면 분포가 보입니다.",       # 판정 DTC2-06 #434: 앞의 코드 블록 줄이 빠진 조각
    "를 통해 보다 포용적인 사회를 만들 수 있습니다.",
    "의 결과가 아래와 같이 나타났습니다.",
    "에 따르면 올해 수출이 늘었다고 합니다.",
    "에서는 이를 기준으로 판단합니다.",
    "으로 알려져 있습니다.",
    "로 설정해 두었습니다.",
    "까지 확인해 보았습니다.",
    "\"를 입력하면 결과가 나옵니다.",                       # 여는 따옴표는 건너뛰고 본다
])
def test_sentence_starting_with_a_josa_is_excluded(s):
    """앞 내용(코드·표·수식 줄)이 빠져 목적어가 없는 조각은 제외한다(josa_start)."""
    assert check_sentence(s, CFG) == C.R_JOSA


@pytest.mark.parametrize("s", [
    "이 방법은 효과가 좋습니다.",            # 지시어 「이」는 조사가 아니다
    "그 사실을 알았습니다.",
    "가장 중요한 것은 시간입니다.",
    "의료 데이터는 안전하게 보관합니다.",     # 「의료」: 「의」 뒤에 공백이 오지 않는다
    "에너지가 필요합니다.",                    # 「에너지」
    "로봇이 움직이기 시작했습니다.",           # 「로봇」
    "만 18세 이상만 신청할 수 있습니다.",       # 「만」은 넣지 않았다(만 나이)
    "도로가 막혀서 늦었습니다.",
    "보다 나은 미래를 위해 노력합니다.",      # 「보다」는 문장 첫머리의 부사(more)일 수 있어 넣지 않았다
])
def test_ordinary_sentences_starting_with_similar_syllables_are_kept(s):
    """대조군: 조사처럼 보이는 글자로 시작해도 낱말(의료·에너지·로봇)·지시어(이·그)면 남긴다."""
    assert check_sentence(s, CFG) is None


def test_bracket_right_after_a_digit_is_doubtful():
    """숫자 바로 뒤 괄호는 지우면 수와 낱말이 붙어 뜻이 달라질 수 있어 문장째 제외한다(`5(명)` → `5`)."""
    assert DOUBT_SENT in strip_brackets("값은 5(단위)로 정한다.")
    assert DOUBT_SENT not in strip_brackets("삼성전자(005930)는 상장사다.")   # 대조군: 낱말 뒤 숫자 괄호는 지운다
