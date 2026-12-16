"""문장 단위 제외 규칙 (규칙 3·4). 순수 함수 — 첫 번째로 걸린 규칙 이름 하나를 돌려준다."""

from __future__ import annotations

import re

from .config import (
    R_BRACKET,
    R_CHARS,
    R_FOOTER,
    R_JOSA,
    R_LOWKO,
    R_MARKUP,
    R_MASK,
    R_NOEND,
    R_REPEAT,
    R_SHORT,
    R_URL,
    CleanConfig,
)
from .segment import CODE_SENT, DOUBT_SENT, MASK_SENT, is_terminated

_HANGUL = re.compile(r"[가-힣]")
_LATIN = re.compile(r"[A-Za-z]")
_DISALLOWED = re.compile(r"[^가-힣A-Za-z0-9 .,?!'\"~:;\-%&+·°/$₩€£]")

_URL = re.compile(
    r"(?i)(?:https?://|ftp://|www\.)\S+"
    r"|\b[\w-]+(?:\.[\w-]+)*\.(?:com|net|org|kr|io|info|biz|tv|me|edu|gov|ai|dev|app)\b(?![가-힣])"
    r"|[\w.+-]+@[\w-]+(?:\.[\w-]+)+"
)
_PHONE = re.compile(
    r"(?<![\d-])(?:0\d{1,2}[-.\s]?\d{3,4}[-.\s]?\d{4}|\d{2,4}-\d{3,4}-\d{4}|1(?:5(?:22|33|44|66|77|88|99)|8(?:00|99))-\d{4}|\+\d{1,3}[-\s]\d{1,4}[-\s]\d{3,4}[-\s]?\d{3,4})(?![\d-])"
    r"|(?<![\d-])(?!(?:19|20)\d{2}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])(?!\d))\d{2,6}-\d{2,6}-\d{2,8}(?:-\d{1,8})?(?![\d-])"
)
_MARKUP = re.compile(r"[`|\\^_{}=<>@#*\[\]()]|\$\$|\\\(|\\\[|(?<=[가-힣])[.?!]\d")   # 마지막: 문장 끝 바로 뒤 숫자 = 각주 번호
# 웹 꼬리말: 어느 길이에서나 꼬리말인 것(저작권 표지·조회수 123·댓글 3 …)과, 짧은 줄일 때만 꼬리말로 보는 낱말(저작권·첨부 파일·구독 …).

_FOOTER = re.compile(
    r"(?i)copyright|ⓒ|©|all\s+rights\s+reserved|무단\s*(?:전재|복제|배포|도용)|재배포\s*(?:및\s*)?금지|AI\s*학습\s*이용\s*금지"
    r"|조회\s*(?:수)?\s*[:：]?\s*\d|\bhits?\b\s*[:：]?\s*\d|댓글\s*(?:\(\s*\d+\s*\)|\d+)|\b댓글\s*[:：]|좋아요\s*\d|추천\s*\d"
)
_FOOTER_SHORT = re.compile(
    r"저작권|(?:이전|다음)\s*글|첨부\s*파일|공유하기|구독하기|스크랩하기|기사\s*원문|뉴스레터\s*구독|▶\s*기사|댓글\s*(?:쓰기|달기|등록|작성)|댓글|조회|구독|인쇄|스크랩|답글"
)
FOOTER_SHORT_MAX = 30
_REPEAT_CACHE: dict[tuple[int, int], tuple[re.Pattern, re.Pattern]] = {}


def _repeat_patterns(cfg: CleanConfig) -> tuple[re.Pattern, re.Pattern]:
    key = (cfg.repeat_char_run, cfg.repeat_word_run)
    if key not in _REPEAT_CACHE:
        ch = re.compile(r"(\S)\1{" + str(cfg.repeat_char_run - 1) + r",}")
        wd = re.compile(r"(?<!\S)(\S{1,12})(?:\s+\1){" + str(cfg.repeat_word_run - 1) + r",}(?!\S)")
        _REPEAT_CACHE[key] = (ch, wd)
    return _REPEAT_CACHE[key]


def has_repeat(s: str, cfg: CleanConfig) -> bool:
    """같은 글자 연속, 같은 단어 연속, 또는 단어 다양성이 비정상적으로 낮은가."""
    ch, wd = _repeat_patterns(cfg)
    m = ch.search(s)
    if m and not m.group(1).isdigit():   # 0000 같은 숫자는 앞 규칙(긴 숫자열)이 본다
        return True
    if wd.search(s):
        return True
    words = s.split()
    if len(words) >= 8 and len(set(words)) / len(words) < cfg.repeat_uniq_ratio:
        return True
    return False


# 조사·어미로 시작하는 조각: 앞의 코드 블록·표·수식 줄이 빠지고 그 뒤 줄이 홀로 남은 것(「을 그대로 히스토그램에 옮겨 …」). 「이 방법은」「가 아닌」처럼 지시어·용언일 수 있는 것(이·가·그·은·도·만)과 문장 첫머리에 올 수 있는 부사 「보다 나은」은 넣지 않는다.
JOSA_START = re.compile(
    r"(?:을|를|는|의|에|에서|에게|에게는|에는|에도|에서는|에서도|에서의|으로|으로는|으로도|으로의|로|로는|로도|로의|까지|부터|처럼|라고|이라고|이라는|라는|와의|과의|만의|이나|한테|께서|조차|마저|밖에)"
    r"(?=[\s,.]|$)"
)


def check_sentence(s: str, cfg: CleanConfig) -> str | None:
    """문장이 걸리는 제외 규칙 이름(없으면 None). 순서 = 통계 계상 순서."""
    if MASK_SENT in s:
        return R_MASK
    if DOUBT_SENT in s:
        return R_BRACKET
    if CODE_SENT in s:
        return R_MARKUP
    if _URL.search(s) or _PHONE.search(s):
        return R_URL
    if re.search(r"(?<![\d.,])\d{%d,}" % cfg.long_digit_run, s):
        return R_URL
    if _MARKUP.search(s):
        return R_MARKUP
    if _FOOTER.search(s) or (len(s) <= FOOTER_SHORT_MAX and not s.rstrip(" .!?\"'").endswith(("다", "요", "까", "죠")) and _FOOTER_SHORT.search(s)):
        return R_FOOTER
    if has_repeat(s, cfg):
        return R_REPEAT
    if _DISALLOWED.search(s):
        return R_CHARS
    n_ko = len(_HANGUL.findall(s))
    n_en = len(_LATIN.findall(s))
    if n_ko + n_en == 0 or n_ko / (n_ko + n_en) < cfg.min_hangul_ratio:
        return R_LOWKO
    if not is_terminated(s):
        return R_NOEND
    if n_ko < cfg.min_hangul_chars:
        return R_SHORT
    if JOSA_START.match(s.lstrip(" \"'“”‘’")):
        return R_JOSA
    return None


# ---------------------------------------------------------------- 기계번역 의심 지표 (규칙 4 — 1차는 지표만)
_MT_PATTERNS: tuple[tuple[str, re.Pattern, int], ...] = (
    ("passive_double", re.compile(r"(?:되어|보여|불려|쓰여|만들어|놓여|나뉘어|알려)지(?:다|는|고|며|었|ㄴ|어|기)"), 2),
    ("eui_haeseo", re.compile(r"에\s*의해(?:서)?|에\s*의하여|에\s*의한"), 1),
    ("e_daehae", re.compile(r"에\s*대(?:해서|하여|한)|에\s*관(?:해서|하여|한)"), 1),
    ("ro_inhae", re.compile(r"로\s*인(?:해|하여|한)"), 1),
    ("e_isseoseo", re.compile(r"에\s*있어(?:서|서의)?"), 1),
    ("geosida", re.compile(r"것이다|것입니다|것이었다"), 1),
    ("ganeung", re.compile(r"하는\s*것이\s*가능|할\s*수\s*있는\s*능력|을\s*필요로"), 2),
    ("have", re.compile(r"(?:을|를)\s*가지고\s*있"), 1),
    ("pronoun", re.compile(r"그것(?:은|이|을)|그들(?:은|이|을|의)|그녀(?:는|가|를|의)|당신"), 1),
    ("fact", re.compile(r"는\s*것은\s*사실이|임에\s*틀림|에\s*불과"), 2),
)


def mt_score(s: str) -> tuple[int, list[str]]:
    """번역투 지표 점수와 걸린 지표 이름. 점수는 가중합 + 「의」 과밀(한글 대비 8% 초과 & 4개 이상) 1점."""
    score = 0
    hit: list[str] = []
    for name, rx, w in _MT_PATTERNS:
        if rx.search(s):
            score += w
            hit.append(name)
    n_eui = s.count("의")
    n_ko = len(_HANGUL.findall(s))
    if n_eui >= 4 and n_ko and n_eui / n_ko > 0.08:
        score += 1
        hit.append("eui_dense")
    return score, hit
