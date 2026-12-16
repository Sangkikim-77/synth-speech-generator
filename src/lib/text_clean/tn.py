"""TN — 적힌 글(text) → 읽는 말(pron, 한글·공백·기본 문장부호만). 규칙·사전 기반, 순수 함수 (규칙 6).

읽는 법이 여럿인 표기(분수 2/3 · 범위 10-20 · 버전 v2.1 · 수식 · 영숫자 혼합 FS2020 · 슬래시 …)는 조각이 아니라 **문장째 제외**(`tn_ambiguous`),
사전에 없는 영어 단어가 든 문장도 문장째 제외(`tn_unknown_english`)하고 그 단어를 `unk` 로 돌려준다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .config import R_TN_AMBIG, R_TN_BAD, R_TN_UNK
from .numbers import read_number
from .translit import Translit

# ---- 단위 계열 -------------------------------------------------------------------------
# 고유어 수(한·두·세)를 쓰는 세는 단위 / 한자어 수를 쓰는 세는 단위. 긴 것이 먼저 맞도록 정렬해 쓴다.
NATIVE_COUNTERS = (
    "개", "명", "마리", "살", "시간", "시", "잔", "병", "권", "곳", "가지", "채", "켤레", "송이", "그루",
    "척", "통", "알", "줄", "벌", "사람", "달", "군데", "칸", "개비", "조각", "봉지", "접시", "그릇", "방울", "차례", "배",
    "대",

    "건",
)
SINO_COUNTERS = (
    "년도", "년간", "년", "월", "일간", "일", "분기", "분", "초", "원", "점", "호선", "호", "층", "회", "세대", "세기", "세", "개월",
    "주년", "주일", "주", "학년", "학기", "교시", "번지", "기", "위", "등", "인", "차", "부", "편", "항", "도", "단", "급", "절", "관", "목",
    "퍼센트", "달러", "유로", "엔", "위안", "센트", "포인트", "평", "동", "박", "팀", "조", "만", "억", "천", "백",

    "개국", "개년", "개소", "개사", "개교", "개항", "개점", "개팀", "장", "쪽", "페이지", "년대", "년생", "년차",
)
# 「번」은 순번(3번 출구)인지 횟수(세 번)인지 정할 수 없다 → 숫자에 붙으면 문장째 제외. 「번째」도 같다(2R 결정 4 — `1번째`가 「한 번째」로 읽혔다.
# 첫·두·세 같은 관용 읽기를 구현하지 않고 숫자가 붙은 「번째」는 전부 제외한다).
AMBIGUOUS_COUNTERS = ("번째", "번")
# 한자어 수 뒤에 띄어 읽는 단위(십일 절 · 사십육 쪽 · 오 페이지)와 「개」로 시작하는 한자어 단위(이십 개국 · 십사 개월).
# 「장」은 여기 없다(2R 결정 3 — 장·절의 순번과 종이·사진을 세는 매수가 갈려 「제N장」만 한자어 순번으로 읽고 나머지는 제외한다).
SPACED_SINO = ("절", "쪽", "페이지")
_ALL_COUNTERS = sorted([(c, "native") for c in NATIVE_COUNTERS] + [(c, "sino") for c in SINO_COUNTERS] + [(c, "ambig") for c in AMBIGUOUS_COUNTERS],
                       key=lambda x: -len(x[0]))
_COUNTER_BY_LEN: dict[int, dict[str, str]] = {}
for _c, _k in _ALL_COUNTERS:
    _COUNTER_BY_LEN.setdefault(len(_c), {})[_c] = _k
_MAX_COUNTER = max(_COUNTER_BY_LEN)
_JOSA_START = set("이가은는을를의에도만로과와")
# 숫자(+세는 단위) 바로 뒤에 한글이 이어질 때 그 한글이 이 앞머리 중 하나가 아니면 「모르는 단위」(3번차 · 5개체 · 3차원 · 5.18민주화)로 보고 문장째 제외한다.
_TAIL_PREFIXES = ("은", "는", "이", "가", "을", "를", "의", "에", "도", "만", "과", "와", "로", "으로", "부터", "까지", "보다", "처럼", "마다", "씩", "째",
                  "간", "쯤", "여", "경", "전", "후", "내", "중", "안", "밖", "동안", "뒤", "앞", "당", "용", "짜리", "하", "한", "인", "였", "입", "나", "요", "죠",
                  "든", "랑", "뿐", "조차", "마저", "차", "생", "께", "때", "정도", "가량", "라", "초", "말", "대", "급", "분", "별", "형")
# 변환(수·약어·영단어·통화)이 끝난 자리 바로 뒤에 붙은 조사는 읽은 말의 마지막 음절 받침에 맞춘다(「오메가 3를」→「오메가 삼을」·「LDL를」→「엘디엘을」·「$350을」→「삼백오십 달러를」).
# 대상은 받침으로 갈리는 짝뿐이고(을/를 은/는 이/가 과/와 으로/로 이나/나 이랑/랑 — 「아/야」는 제외), 조사 토큰 바로 뒤가 한글이면 낱말의 앞머리(이번·가능·은행·나이)라 건드리지 않는다.
# 한글이 이어져도 되는 것은 겹조사 몇 개뿐이다(은요 · 와의 · 로는 · 로서 …). 이/가·을/를·이나/나·이랑/랑 은 겹조사가 없다(이도·가는·이는 같은 낱말과 부딪친다).
_JOSA_PAIR = {"은": ("은", "는"), "는": ("은", "는"), "을": ("을", "를"), "를": ("을", "를"), "이": ("이", "가"), "가": ("이", "가"),
              "과": ("과", "와"), "와": ("과", "와"), "으로": ("으로", "로"), "로": ("으로", "로"), "이나": ("이나", "나"), "나": ("이나", "나"),
              "이랑": ("이랑", "랑"), "랑": ("이랑", "랑")}
_JOSA_TOKEN = re.compile(r"으로|이나|이랑|은|는|을|를|이|가|과|와|로|나|랑")
_JOSA_CHAIN = {"은": "요", "는": "요", "과": "의|도", "와": "의|도", "으로": "서|써|는|도|만|부터|까지|의", "로": "서|써|는|도|만|부터|까지|의"}
_JOSA_NEXT = {t: re.compile(r"(?:" + _JOSA_CHAIN[t] + r")?(?![가-힣])" if t in _JOSA_CHAIN else r"(?![가-힣])") for t in _JOSA_PAIR}


def _josa_fix(reading: str, s: str, end: int) -> tuple[str, int] | None:
    """변환으로 읽은 말(reading) 바로 뒤 s[end:] 가 조사면 받침에 맞는 꼴과 소비 끝 위치를 돌려준다(조사가 아니거나 이미 맞으면 None)."""
    prev = reading.rstrip()
    if not prev or not ("가" <= prev[-1] <= "힣"):
        return None
    m = _JOSA_TOKEN.match(s, end)
    if m is None or _JOSA_NEXT[m.group(0)].match(s, m.end()) is None:
        return None
    tok = m.group(0)
    code = (ord(prev[-1]) - 0xAC00) % 28    # 종성 코드: 0 = 받침 없음, 8 = ㄹ
    with_final, without = _JOSA_PAIR[tok]
    want = with_final if code != 0 and not (with_final == "으로" and code == 8) else without
    return None if want == tok else (want, m.end())


def _closers(s: str, end: int) -> int:
    """s[end:] 앞머리에 붙은 닫는 따옴표·괄호의 개수(「'아이오닉 6'가」의 「'」)."""
    n = 0
    while end + n < len(s) and s[end + n] in "\"')]}":
        n += 1
    return n


def _bare_ga(reading: str, s: str, end: int) -> bool:
    """맨 숫자를 읽은 말이 받침으로 끝나고 바로 뒤에 「가」가 오는가(v1.8 DTC7-01 — 3가 크롬·13가 백신 = 價, 종로 3가 = 街, 아이오닉 6가 = 조사).
    조사라면 「이」여야 하는 꼴이라 고칠 수도 남길 수도 없다 → 문장 제외. 받침 없는 수(2가·5가)는 조사로 읽어도 소리가 같아 대상이 아니다."""
    r = reading.rstrip()
    return bool(r) and "가" <= r[-1] <= "힣" and (ord(r[-1]) - 0xAC00) % 28 != 0 and s.startswith("가", end + _closers(s, end)) and _JOSA_NEXT["가"].match(s, end + _closers(s, end) + 1) is not None


_MULT_COUNTERS = ("만", "억", "조", "천", "백")   # 큰 수 단위: 뒤에 오는 낱말(원·명·달러)은 따로 읽히므로 꼬리 검사를 하지 않는다


_VOWEL = frozenset("aeiouy")


def _unit_like(tok: str) -> bool:
    """숫자 뒤 영문 토큰이 단위처럼 생겼나: 5자 이하이고 모음이 없거나(pc·kb·bp) 안쪽에 대문자가 낀(mM·eV·kV·TeV·mmHg) 것.

    단위표에 없는 이런 토큰을 알파벳 이름으로 읽으면 틀린 말이 된다(pc→피씨, mM→엠엠). 대문자 약어(BTC·GPU)와 사전 낱말은 해당 없음.
    """
    return len(tok) <= 5 and (not (_VOWEL & set(tok.lower())) or bool(re.search(r"[a-z][A-Z]", tok)))


def _tail_ok(t: str) -> bool:
    """수·단위 뒤 나머지 t 가 한글로 시작하면 조사·어미·접미사 앞머리여야 한다(한글이 아니면 항상 통과)."""
    return not t or not ("가" <= t[0] <= "힣") or t.startswith(_TAIL_PREFIXES)


_BIG_MULT = set("천백십만억조")

_ARTICLE_LETTERS = ("a", "I")   # 숫자 뒤 띄어 쓴 한 글자 중 영어 낱말(관사·대명사)이기도 한 것 — 단위로 보지 않는다
_WORDLIKE_UNITS = frozenset({"min", "cal", "inch"})   # 영어 낱말이기도 한 단위는 숫자 없이 쓰면 낱말(사전)로 읽는다

UNITS = {
    "kg": "킬로그램", "g": "그램", "mg": "밀리그램", "t": "톤", "km": "킬로미터", "m": "미터", "cm": "센티미터", "mm": "밀리미터",
    "nm": "나노미터", "km2": "제곱킬로미터", "m2": "제곱미터", "cm2": "제곱센티미터", "m3": "세제곱미터", "l": "리터", "L": "리터",
    "ml": "밀리리터", "mL": "밀리리터", "KB": "킬로바이트", "MB": "메가바이트", "GB": "기가바이트", "TB": "테라바이트", "PB": "페타바이트",
    "kbps": "킬로비피에스", "Mbps": "메가비피에스", "Gbps": "기가비피에스", "Hz": "헤르츠", "kHz": "킬로헤르츠", "MHz": "메가헤르츠",
    "GHz": "기가헤르츠", "W": "와트", "kW": "킬로와트", "MW": "메가와트", "kWh": "킬로와트시", "V": "볼트", "mA": "밀리암페어",
    "ppm": "피피엠", "fps": "에프피에스", "dB": "데시벨", "px": "픽셀", "dpi": "디피아이", "rpm": "알피엠", "kcal": "킬로칼로리",
    "cal": "칼로리", "bpm": "비피엠", "ft": "피트", "lb": "파운드", "oz": "온스", "inch": "인치", "min": "분", "ms": "밀리초", "mV": "밀리볼트", "kV": "킬로볼트", "mM": "밀리몰", "eV": "전자볼트",
}
SPECIAL_MIXED = {
    "5G": "오지", "4G": "포지", "3G": "쓰리지", "2G": "투지", "6G": "식스지", "3D": "쓰리디", "2D": "투디", "4D": "포디", "4K": "포케이",
    "8K": "에잇케이", "2K": "투케이", "3M": "쓰리엠", "MP3": "엠피쓰리", "MP4": "엠피포", "H2O": "에이치투오", "B2B": "비투비",
    "B2C": "비투씨", "C2C": "씨투씨", "O2O": "오투오", "A4": "에이포", "G7": "지세븐", "G20": "지이십", "G2": "지투", "Q1": "큐원",
    "Q2": "큐투", "Q3": "큐쓰리", "Q4": "큐포", "COVID-19": "코로나십구", "COVID19": "코로나십구", "Covid-19": "코로나십구",
    "GPT-4": "지피티포", "GPT-3": "지피티쓰리", "GPT4": "지피티포", "GPT3": "지피티쓰리", "IPv4": "아이피브이포", "IPv6": "아이피브이식스",
    "Web3": "웹쓰리", "Web2": "웹투", "Wi-Fi": "와이파이",
}
_TEMP = {"°C": "도", "°F": "화씨"}

_SCAN = re.compile(
    r"(?P<date4>(?<![\d.])(?:19|20)\d{2}\.\s?(?:0?[1-9]|1[0-2])\.\s?(?:0?[1-9]|[12]\d|3[01])\.?(?!\d))"
    r"|(?P<datesep>(?<![\d.\-/])(?:19|20)\d{2}[\-/](?:0?[1-9]|1[0-2])[\-/](?:0?[1-9]|[12]\d|3[01])(?!\d))"
    r"|(?P<time>(?<![\d:.])(?:[01]?\d|2[0-3]):[0-5]\d(?::[0-5]\d)?(?![\d:]))"
    r"|(?P<cur>[$₩€£])(?=\d)"
    r"|(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"|(?P<word>[A-Za-z]+(?:['\-][A-Za-z]+)*)"
    r"|(?P<sym>[^\sA-Za-z0-9가-힣])"
)
_NUM = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")
_LETTERS = re.compile(r"[A-Za-z]+")
_MIXED = re.compile(r"[A-Za-z]+(?:-?\d+[A-Za-z0-9]*)")
_CURRENCY = {"$": "달러", "₩": "원", "€": "유로", "£": "파운드"}
_PRIME = re.compile(r"(?<![A-Za-z'])[A-Za-z]'(?![A-Za-z])")   # Z' · X' (프라임) — 아포스트로피를 버리고 읽으면 뜻이 달라진다
_APOS_YEAR = re.compile(r"(?<![\w'])'\d{2}(?![\d'가-힣])")   # BEP '51 · '20 시즌 — 줄임 연도라 「오십일」로 읽을 수 없다
_QUOTED_PUNCT = re.compile(r"[\"'][.,?!:;~\-&+*/]+[\"']")
_DOTTED_LETTERS = re.compile(r"(?-i:(?<![A-Za-z])[A-Z]\.\s+[a-z]{2,})|[A-Za-z]{2}\.[A-Za-z]|(?<![A-Za-z])[A-Za-z]\.[A-Za-z]|(?<![A-Za-z])(?:Mr|Mrs|Ms|Dr|St|Prof|Jr|Sr|vs|etc|No|Fig|Inc|Ltd|Co)\.", re.I)
_MONTH_DAY = re.compile(r"(?:1[0-2]|[1-9])\.(?:[12]\d|3[01])")   # 월.일 꼴 소수(6.25 · 10.26 · 3.14 도 걸린다 — 뒤가 세는 말이 아니면 제외)
# 전화·긴급 번호(4R DTC4-03): 112·119 같은 3자리 서비스 번호(뒤에 수량 낱말이 없을 때)와 1300~1699 대표번호(콜센터·상담·국번·전화 맥락)는 수로 읽지 않는다
_SERVICE_NUM = re.compile(r"(?<![\d.,$₩])(?:112|119|182|114|117|118|122|129|131|132)(?![\d.,%])(?!\s?(?:명|건|개|원|회|번째|위|년|월|일|시|분|초|세|층|호|차|대|곳|마리|권|만|억|조|천|백|배|퍼센트|도|점))")
# 띄어 쓴 천 단위(2 500 m2 · 9 870.00 L · 1 234 111 100.877원): 자리를 따로 읽으면 값이 바뀌어 들린다 → 1~3자리 수 + 공백 + 정확히 3자리 수가 있는 문장은 제외(v1.9 DTC8-04)
_SPACED_THOUSANDS = re.compile(r"(?<![\d.,])\d{1,3} \d{3}(?![\d])")
_PHONE_CTX = re.compile(
    r"(?:콜센터|상담|전화|국번|센터|문의|대표번호)[^.?!]{0,10}(?<![\d.,])1[3-6]\d\d(?![\d.,%])|(?<![\d.,])1[3-6]\d\d(?![\d.,%])[^.?!]{0,10}(?:콜센터|상담|전화|국번|센터|문의)"
    r"|(?<![\d.,])\d{3,4}\s?(?:으로|로)\s?(?:전화|연락|문의|신고)")
# 시각(N:M)은 맥락이 확실할 때만 읽는다(4R DTC4-08): 오전·오후·새벽·밤… 바로 뒤, 날짜 바로 뒤, 시:분:초, AM/PM — 그 밖의 N:M(성경 3:16 · 비율 1:25)은 제외
_TIME_BEFORE = re.compile(r"(?:오전|오후|밤|새벽|저녁|아침|낮|정오|AM|PM|am|pm)\s?$")
_DATE_BEFORE = re.compile(r"\d{4}[-./]\s?\d{1,2}[-./]\s?\d{1,2}\.?\s*[-~,]?\s*$")
_TIME_AFTER = re.compile(r"\s?(?:AM|PM|am|pm)\b")


def _time_ok(s: str, m: re.Match) -> bool:
    """N:M 이 시각이라고 확신할 맥락인가."""
    if m.group(0).count(":") == 2:
        return True
    return bool(_TIME_BEFORE.search(s[max(0, m.start() - 6):m.start()]) or _DATE_BEFORE.search(s[:m.start()]) or _TIME_AFTER.match(s[m.end():]))
_PRON_OK = re.compile(r"[가-힣 .,?!]+")
_SPACES = re.compile(r"\s+")
_SP_PUNCT = re.compile(r"\s+([.,?!])")
_REP_PUNCT = re.compile(r"([.,?!])(?:\s*[.,])+")
_LEAD_JUNK = re.compile(r"^[\s.,?!]+")


@dataclass(frozen=True)
class TnResult:
    """TN 결과. pron 이 None 이면 제외(reason: tn_ambiguous / tn_unknown_english / pron_invalid)."""

    pron: str | None
    reason: str | None = None
    unk: tuple[str, ...] = ()


class _Ambiguous(Exception):
    """읽는 법이 하나로 정해지지 않는 표기."""


def _match_counter(s: str, j: int) -> tuple[str, str] | None:
    """s[j:] 앞머리의 세는 단위(긴 것 우선) → (단위, 계열)."""
    for ln in range(min(_MAX_COUNTER, len(s) - j), 0, -1):
        k = _COUNTER_BY_LEN.get(ln, {}).get(s[j:j + ln])
        if k:
            return s[j:j + ln], k
    return None


def _num_read(tok: str, kind: str) -> str:
    r = read_number(tok, kind)
    if r is None:
        raise _Ambiguous("너무 큰 수")
    return r


def _quantity(s: str, i: int, tok: str, prev_char: str) -> tuple[str, int, str]:
    """숫자 토큰(tok, s[:i] 에서 끝남) 뒤의 단위를 보고 (읽기, 소비 끝 위치, 수 계열)을 정한다.

    소비 끝 위치까지는 이 함수가 읽었고, 그 뒤의 한글(세는 단위·조사)은 호출자가 원문 그대로 이어 붙인다.
    수 계열은 `sino`/`native`/`bare`(세는 단위·영문 단위가 없는 맨 숫자) — 범위 「10~20명」의 첫 수를 둘째 수와 같은 계열로 읽고,
    한글에 바로 붙은 맨 숫자(윈도우10)를 애매로 거르는 데 쓴다.
    """
    nxt = s[i:i + 1]
    ip = tok.replace(",", "").split(".")[0]
    n = int(ip)
    is_int = "." not in tok and "," not in tok
    # 나쁜 이웃: 숫자-숫자 하이픈·슬래시·콜론(범위·분수·비율·전화), 점 다음 숫자(버전)
    if nxt in ("-", "/", ":", "?", "·") and s[i + 1:i + 2].isdigit():
        raise _Ambiguous("범위·분수·비율·사건 날짜(5·18)")
    if re.match(r"\s*·\s*\d|\s+\.\s*\d|\.\s+\d", s[i:]):
        raise _Ambiguous("공백이 낀 가운뎃점·마침표 숫자(6 · 25 · 8. 27 — 사건 날짜 꼴)")
    if nxt == "-" and s[i + 1:i + 2] not in ("", " "):
        raise _Ambiguous("하이픈 범위·조합")
    if re.match(r"\s*[~∼]", s[i:i + 4]):
        raise _Ambiguous("물결 범위(1~2시간 · 30일~90일)")
    if nxt == "." and s[i + 1:i + 2].isdigit():
        raise _Ambiguous("버전")
    if not is_int and _MONTH_DAY.fullmatch(tok):
        # 「월.일」 꼴(6.25 · 5.18 · 4.19 · 10.26 · 12.12)은 뒤에 세는 말·단위·퍼센트가 아니면(조사·공백·낱말·일) 사건 날짜라 소수로 읽지 않는다(4R DTC4-02)
        jj0 = i + 1 if nxt == " " else i
        c0 = _match_counter(s, i)   # 바로 붙은 세는 말만 인정(띄어 쓴 「10.26 대책」·「10.26 등을」의 대·등은 낱말 앞머리)
        real_counter = c0 is not None and c0[0] != "일" and (c0[0] in _MULT_COUNTERS or _tail_ok(s[i + len(c0[0]):]))
        spaced_unit = jj0 != i and (s[jj0:].startswith("퍼센트") or _LETTERS.match(s, jj0))
        if s[i:i + 1] not in ("%", "°") and not (real_counter or spaced_unit or (jj0 == i and _LETTERS.match(s, i))):
            raise _Ambiguous("사건 날짜 꼴(6.25를 · 5.18 이후 · 6.25전쟁 · 11.15일 · 10.26 대책)")
    # 퍼센트
    j = i + 1 if nxt == " " and s[i + 1:i + 2] == "%" else i
    if s[j:j + 1] == "%":
        if s[j + 1:j + 2] in ("p", "P"):
            raise _Ambiguous("%p")
        return _num_read(tok, "sino") + " 퍼센트", j + 1, "sino"
    # 온도 °C
    if s[i:i + 2] in _TEMP:
        return _num_read(tok, "sino") + " " + _TEMP[s[i:i + 2]], i + 2, "sino"
    if s[i:i + 1] == "°":
        return _num_read(tok, "sino") + " 도", i + 1, "sino"
    # 영문 단위·혼합 표기(5G, 10GB, 3D …). 공백 뒤에서는 두 글자 이상 단위만(「3 m」 오탐 방지)
    jj = i + 1 if nxt == " " else i
    lm = _LETTERS.match(s, jj) if jj < len(s) else None
    # 띄어 쓴 한 글자(6.0 g의 가속도 · 9 V스쿨 · 23 V. · Top 30 l)는 단위인지 중력·로마 숫자·구분자인지 문맥 없이 정할 수 없다 → 문장째 제외한다. 영어 낱말 a·I 만 뺀다(v1.9 DTC8-01).
    # 붙여 쓴 꼴(35g · 12V)은 아래 단위표 그대로.
    if lm and (jj == i or len(lm.group(0)) >= 2 or lm.group(0) not in _ARTICLE_LETTERS):
        L = lm.group(0)
        if jj != i and len(L) == 1 and L not in _ARTICLE_LETTERS:
            raise _Ambiguous("숫자 + 띄어 쓴 한 글자(6.0 g · 9 V스쿨 · 23 V. · 250 K — 단위인지 알 수 없다)")
        end = lm.end()
        d = s[end:end + 1]
        if d in ("2", "3") and (L + d) in UNITS and not s[end + 1:end + 2].isdigit():
            return _num_read(tok, "sino") + " " + UNITS[L + d], end + 1, "sino"
        if d.isdigit():
            raise _Ambiguous("영숫자 혼합")
        if jj == i and is_int and (tok + L) in SPECIAL_MIXED:
            return SPECIAL_MIXED[tok + L], end, "sino"
        if L in UNITS:
            if jj == i and tok == "1" and L == "inch":
                raise _Ambiguous("1inch — 암호화폐 브랜드일 수 있어 「일 인치」로 단정할 수 없다")
            return _num_read(tok, "sino") + " " + UNITS[L], end, "sino"
        if jj == i:
            raise _Ambiguous("영숫자 혼합")
        if jj != i and (L == "x" or _unit_like(L)):
            raise _Ambiguous("모르는 영문 단위(3.5 pc · 10 mM · 5.4 eV · 19 x 165)")
        # 그 밖의 공백 뒤 영어 단어는 숫자와 무관한 단어 → 숫자만 읽고 단어는 호출자가 처리
    # 한글 세는 단위
    j = i + 1 if nxt == " " else i
    c = _match_counter(s, j)
    if c is not None:
        if c[1] == "ambig":
            raise _Ambiguous("번(순번·횟수)")
        if c[0] not in _MULT_COUNTERS and not _tail_ok(s[j + len(c[0]):]):
            if j == i:
                raise _Ambiguous("모르는 단위(3번차 · 5개체)")
            c = None  # 공백 뒤에서는 단위가 아니라 다음 낱말일 수 있다(「3 시장」) → 숫자만 읽는다
    if c is None:
        if j == i and not _tail_ok(s[i:]):
            raise _Ambiguous("모르는 단위(숫자에 붙은 낱말)")
        # 짧은 수 + 띄어 쓴 낱말(레이어 1 블록체인 · 시즌 2 방영 · 4.19 혁명 · 8.15 광복절): 판·번호·사건 날짜라 한자어로 읽을지 정할 수 없다
        if j != i and s[j:j + 2] == "개체":
            raise _Ambiguous("수 + 개체(오류 번호 1000 개체 · 5 개체 — 개수인지 번호인지 알 수 없다)")
        if "," not in tok and len(ip) <= 3 and j != i and not _tail_ok(s[j:]):
            raise _Ambiguous("수 + 띄어 쓴 낱말(판·번호·사건 날짜 꼴)")
        return _num_read(tok, "sino"), i, "bare"
    cname, kind = c
    if cname == "장" and prev_char != "제":
        raise _Ambiguous("장(순번·종이를 세는 매수 — 「제N장」만 한자어 순번으로 읽는다)")
    if not is_int and cname in ("장", "절", "쪽", "호", "조", "항"):
        raise _Ambiguous("소수 + 장·절(3.1절)")
    after = s[j + len(cname):j + len(cname) + 1]
    if prev_char == "제" or not is_int or n > 99 or n < 1:
        kind = "sino"
    if cname == "대":
        # 나이대(30대)는 한자어, 차량 등 개수(3대의 · 차 3대.)는 고유어 — 어느 쪽인지 가를 근거가 없으면(3대 이상 · 4대 강) 제외한다.
        # 한 자리 수 + 대 + 숫자(3대 1의 경쟁률 · 1 대 1로 · 6대 3으로)는 점수·비율이라 고유어로 읽을 수 없다(2R 결정 2) → 제외.
        if (not is_int or n < 10) and re.match(r"\s*\d", s[j + len(cname):]):
            raise _Ambiguous("N대 M(점수·비율 — 3.28대 1 처럼 소수도)")
        if is_int and n >= 10 and n % 10 == 0:
            kind = "sino"
        elif n < 10 and after and after in _JOSA_START:
            kind = "native"
        elif n < 10 and not ("가" <= s[j + len(cname):].lstrip()[:1] <= "힣"):
            kind = "native"
        else:
            raise _Ambiguous("대(나이대·개수·기업 수 구분 불가)")
    if cname == "월" and is_int and 1 <= n <= 12:
        mon = {6: "유", 10: "시"}.get(n)
        if mon:
            return mon, j, "sino"   # 「월」 글자는 그대로 이어짐 → 유월 / 시월
    reading = _num_read(tok, kind)
    spaced = kind == "native" or cname in SPACED_SINO or cname.startswith("개")
    return reading + (" " if spaced else ""), j, kind


def _date_reading(m: re.Match) -> str:
    nums = re.findall(r"\d+", m.group(0))
    y, mo, d = int(nums[0]), int(nums[1]), int(nums[2])
    mon = {6: "유", 10: "시"}.get(mo) or read_number(str(mo))
    return f"{read_number(str(y))}년 {mon}월 {read_number(str(d))}일"


def _time_reading(m: re.Match) -> str:
    parts = [int(x) for x in m.group(0).split(":")]
    out = []
    h = parts[0]
    out.append(("영" if h == 0 else read_number(str(h), "native")) + " 시")
    if parts[1]:
        out.append(read_number(str(parts[1])) + " 분")
    if len(parts) == 3 and parts[2]:
        out.append(read_number(str(parts[2])) + " 초")
    return " ".join(out)


def to_pron(text: str, tr: Translit) -> TnResult:
    """문장 하나를 읽는 말로 바꾼다. 결과 pron 은 한글·공백·`. , ? !` 만."""
    if _QUOTED_PUNCT.search(text) or _DOTTED_LETTERS.search(text) or _PRIME.search(text) or _APOS_YEAR.search(text) or _SERVICE_NUM.search(text) or _PHONE_CTX.search(text) or _SPACED_THOUSANDS.search(text):
        return TnResult(None, R_TN_AMBIG)   # "."로 구분 · U.S. — 기호를 글자로 읽을지 정할 수 없다
    pieces: list[str] = []
    unk: list[str] = []
    ambiguous = False
    last = 0
    skip_until = 0
    conv_end, conv_read = -1, ""   # 마지막 변환(수·약어·영단어·통화)이 끝난 위치와 그 읽은 말 — 바로 뒤 조사를 받침에 맞추는 데 쓴다
    s = text
    for m in _SCAN.finditer(s):
        if m.start() < skip_until:
            continue
        gap = s[last:m.start()]
        if gap:
            pieces.append(gap)
        kind = m.lastgroup
        tok = m.group(0)
        end = m.end()
        try:
            if kind == "date4" or kind == "datesep":
                pieces.append(_date_reading(m))
            elif kind == "time":
                if not _time_ok(s, m):
                    raise _Ambiguous("N:M 시각이 확실하지 않음(성경 3:16 · 비율 1:25)")
                pieces.append(_time_reading(m))
            elif kind == "cur":
                nm = _NUM.match(s, end)
                assert nm is not None
                after = nm.end()
                if s[after:after + 1] in ("·", "-", "~", "/", ":") or (s[after:after + 1] == "." and s[after + 1:after + 2].isdigit()):
                    raise _Ambiguous("통화 금액 뒤 기호(£18·99)")
                mult = ""
                k = after
                while k < len(s) and s[k] in _BIG_MULT:
                    mult += s[k]
                    k += 1
                zero_frac = re.fullmatch(r"(\d[\d,]*)\.00", nm.group(0))   # 통화 금액 끝자리 .00(센트 자리)만 정수로 읽는다($15.00 → 십오 달러). $1.000(천 단위 점)·$15.0·통화가 아닌 7.0mg 은 소수 그대로 읽는다
                pieces.append(_num_read(zero_frac.group(1) if zero_frac else nm.group(0), "sino") + mult + " " + _CURRENCY[tok])
                end = k
            elif kind == "num":
                if tok.startswith("0") and len(tok) > 1 and not tok.startswith("0."):
                    raise _Ambiguous("앞에 0이 붙은 수")
                prev = s[m.start() - 1:m.start()]
                # 숫자 바로 앞이 영문자(F-16, A4 …)면 영숫자 혼합
                if prev.isalpha() and prev.isascii():
                    raise _Ambiguous("영숫자 혼합")
                q, end2, k1 = _quantity(s, end, tok, prev)
                # 영문 낱말 + 띄어 쓴 짧은 정수(Run 2 · Type 2 · Galaxy 23)는 판·모델 번호라 한자어로 읽을지 영어로 읽을지 정할 수 없다
                if k1 == "bare" and prev == " " and re.search(r"[A-Za-z]\s$", s[:m.start()]) and tok.isdigit() and len(tok) <= 3:
                    raise _Ambiguous("영문 낱말 + 번호(Run 2)")
                # 한글에 바로 붙은 맨 숫자(윈도우10 · 시즌2 · 버전3)는 제품·판 번호라 읽는 법이 여럿이다
                if k1 == "bare" and "가" <= prev <= "힣" and s[max(0, m.start() - 3):m.start()] != "코로나":
                    raise _Ambiguous("한글에 붙은 숫자")
                pieces.append(q)
                end = end2
                if k1 == "bare" and _bare_ga(q, s, end2):
                    raise _Ambiguous("맨 숫자 + 가(3가 크롬·종로 3가 = 價·街인지 조사인지 알 수 없다)")
            elif kind == "word":
                before = s[:m.start()]
                if tok in UNITS and re.search(r"(?<![가-힣])[일이삼사오육칠팔구십백천만억조]+$", before):
                    # 수 십km · 천t — 한글 수사에 붙은 단위도 단위표로 읽는다(알파벳 이름 「케이엠」으로 읽지 않는다)
                    pieces.append(" " + UNITS[tok])
                    fx = _josa_fix(pieces[-1], s, end)
                    if fx:
                        pieces.append(fx[0])
                        end = fx[1]
                    skip_until = last = end
                    continue
                if re.search(r"\d[천백만억조]+$", before):
                    # 1120만t · 5억kg — 큰 수 단위 바로 뒤 영문은 단위여야 한다(알파벳 이름으로 읽으면 「티」가 된다)
                    if tok not in UNITS:
                        raise _Ambiguous("큰 수 뒤 모르는 영문 단위")
                    pieces.append(" " + UNITS[tok])
                    fx = _josa_fix(pieces[-1], s, end)
                    if fx:
                        pieces.append(fx[0])
                        end = fx[1]
                    skip_until = last = end
                    continue
                if tok in ("x", "X") and re.match(r"\s*\d", s[m.end():]):
                    raise _Ambiguous("곱셈 x(27mm x 21mm)")
                if len(tok) >= 2 and tok in UNITS and tok not in _WORDLIKE_UNITS:
                    # 숫자 없이 쓴 단위(몇 km · kg당 · 수백ml · kWh당)는 단위표로 읽을지 알파벳으로 읽을지 정할 수 없어 제외한다(3R 비차단 DTC3-05)
                    raise _Ambiguous("숫자 없는 영문 단위(몇 km · kg당)")
                if re.search(r"(?:^|-)[IVX]{2,}(?:-|$)", tok):
                    raise _Ambiguous("로마 숫자(표 II · 제III장 · IV · DSM-III · type-II · II-VI)")
                # 영문자 바로 뒤 숫자(FS2020, COVID-19)는 혼합 표기 — 사전 등재분만 읽는다
                if end < len(s) and (s[end].isdigit() or (s[end] == "-" and s[end + 1:end + 2].isdigit())):
                    mm = _MIXED.match(s, m.start())
                    whole = mm.group(0) if mm else tok
                    if whole in SPECIAL_MIXED:
                        pieces.append(SPECIAL_MIXED[whole])
                        end = m.start() + len(whole)
                    else:
                        raise _Ambiguous("영숫자 혼합")
                elif tok in SPECIAL_MIXED:
                    pieces.append(SPECIAL_MIXED[tok])
                else:
                    r = tr.read(tok)
                    if r is None:
                        unk.append(tok.lower())
                        r = ""
                    pieces.append(r)
            else:  # sym
                pieces.append(_sym(s, m.start(), tok))
        except _Ambiguous:
            ambiguous = True
            pieces.append("")
        if kind != "sym" or tok in ("+", "&"):
            conv_end, conv_read = end, pieces[-1]   # 「+」「&」는 플러스·앤으로 읽은 변환이다(C++과 → 씨플러스플러스와 · R&는 → 알앤은)
        elif tok in ("\"", "'") and m.start() == conv_end:
            conv_end = end   # 변환 바로 뒤 따옴표(MOU'을 · 2021'를)는 읽지 않고 지나가며, 그 뒤 조사도 변환에 맞춘다
        else:
            conv_end = -1
        fx = _josa_fix(conv_read, s, end) if end == conv_end else None
        if fx:
            pieces.append(fx[0])
            end = conv_end = fx[1]
            conv_read = ""
        skip_until = end
        last = end
    pieces.append(s[last:])
    if ambiguous:
        return TnResult(None, R_TN_AMBIG)
    if unk:
        return TnResult(None, R_TN_UNK, tuple(unk))
    pron = "".join(pieces)
    pron = _SPACES.sub(" ", pron)
    pron = _SP_PUNCT.sub(r"\1", pron)
    pron = _REP_PUNCT.sub(r"\1", pron)
    pron = _LEAD_JUNK.sub("", pron).strip()
    if not pron or not _PRON_OK.fullmatch(pron) or not re.search(r"[가-힣]", pron):
        return TnResult(None, R_TN_BAD)
    return TnResult(pron)


def _sym(s: str, pos: int, ch: str) -> str:
    """숫자·영문자가 아닌 기호 한 글자의 읽기. 읽는 법이 정해지지 않으면 _Ambiguous."""
    if ch in ".,?!":
        return ch
    if ch in "\"'":
        return ""
    if ch in ":;":
        return ","
    if ch == "·":
        return " "
    if ch == "&":
        return "앤"
    if ch == "+":
        a, b = s[:pos].rstrip()[-1:], s[pos + 1:].lstrip()[:1]
        if s[pos - 1:pos] == " " and a.isdigit() and b.isdigit():
            raise _Ambiguous("오차 표기(45 +4 -3%)")
        return "플러스"
    if ch == "-":
        prev = s[pos - 1:pos]
        nxt = s[pos + 1:pos + 2]
        a, b = s[:pos].rstrip()[-1:], s[pos + 1:].lstrip()[:1]
        if a.isdigit() and b.isdigit():
            # 공백이 앞·뒤·양쪽 어디에 끼어도(10- 20 · 10 -15 · 10 - 20) 앞 숫자와 뒤 숫자 사이 하이픈은 범위인지 빼기인지 알 수 없다
            raise _Ambiguous("숫자 사이 하이픈 범위(10- 20 · 10 -15 · 10 - 20)")
        if nxt.isdigit() and (prev == "" or prev == " ") and pos + 1 < len(s):
            if s[:pos].rstrip().endswith("영하"):
                raise _Ambiguous("영하 -5도 — 「영하」와 「마이너스」가 겹친다")
            return "마이너스 "
        if prev == " " and nxt == " ":
            return ","
        if prev and nxt and prev not in " " and nxt not in " ":
            raise _Ambiguous("글자 사이 하이픈(서울-부산 · n-m)")
        return ""
    raise _Ambiguous(ch)
