"""문서 → 문단 → 문장 분리 (규칙 1·2). 순수 함수만 — pyarrow 불필요.

흐름: `prepare_doc`(정규화·코드블록·마크다운·비식별 가림 표시 보호) → `split_doc`(문단 → 줄 정리·제목 삭제·이어 붙이기 → 문장).
결과 단위는 `(rule, text)` — rule 이 None 이면 문장 후보, 아니면 그 규칙으로 제외된 조각(통계·표본용).
"""

from __future__ import annotations

import html
import re
import unicodedata
from bisect import bisect_left

from .config import R_MARKUP, R_TITLE, CleanConfig

DOUBT_SENT = "\ue002"   # 괄호를 안전하게 못 지운 자리 — 이 문장은 bracket_doubtful 로 제외한다
MASK_SENT = "\ue000"    # 비식별 가림 표시가 있던 자리 — 괄호 삭제에 지워지지 않게 먼저 심어 둔다
CODE_SENT = "\ue001"    # 코드 블록 자리

Unit = tuple["str | None", str]

# ---------------------------------------------------------------- 정규화
_MAP = str.maketrans({
    "“": '"', "”": '"', "„": '"', "‟": '"', "「": '"', "」": '"', "『": '"', "』": '"', "〝": '"', "〞": '"',
    "《": '"', "》": '"', "〈": '"', "〉": '"',
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "´": "'", "`": "`",
    "–": "-", "—": "-", "―": "-", "−": "-", "‒": "-", "﹣": "-",
    "ㆍ": "·", "‧": "·", "・": "·", "∙": "·", "⋅": "·", "∼": "~",
    "\u200b": None, "\u200c": None, "\u200d": None, "\u2060": None, "\ufeff": None, "\u00ad": None,
    "\u2028": "\n", "\u2029": "\n", "\x0b": "\n", "\x0c": "\n",
})
_CIRCLED = {c: None for c in range(0x2460, 0x2474)} | {c: None for c in range(0x2474, 0x2488)} | {c: None for c in range(0x2776, 0x2780)}  # ①-⑳ ⑴-⒇ ❶-❿ (NFKC 가 숫자로 바꿔 TN 을 오염시키기 전에 지운다)
_CTRL = re.compile(r"[\x00-\x08\x0e-\x1f\x7f-\x9f]")
_ENT = re.compile(r"&(?:nbsp|amp|lt|gt|quot|apos|#\d+|#x[0-9a-fA-F]+);")
_BR = re.compile(r"<br\s*/?>", re.I)
_DOTS = re.compile(r"\.{2,}")
_QEX = re.compile(r"[?!]{2,}")
# 장식 물결(「좋아요~~」)만 지운다: 문장·줄 끝(또는 문장부호·따옴표 앞)에 오고 앞이 숫자·공백이 아닌 것. 그 밖의 물결(범위 30일~90일, 월~금)은
# 지우면 글이 달라지므로(원칙 A) 그대로 두고 TN 이 문장째 제외하게 한다.
_TILDE_DECOR = re.compile(r"(?<=[^\s~\d])~+(?=[ \t]*(?:\n|$|[.,?!\"')]))")
_FENCE = re.compile(r"```.*?(?:```|\Z)", re.S)
_BOLD = re.compile(r"\*\*([^\n*]+?)\*\*|__([^\n_]+?)__")
_ITAL = re.compile(r"(?<![*\w])\*([^\n*]+?)\*(?![*\w])")
_MASK_RE = re.compile(
    r"(?i:\[(?:이름|성명|성함|주소|전화번호|연락처|이메일|계좌번호|주민등록번호|생년월일|학교|회사명?|기관|소속(?: 기관)?|직책|직위|사람|인물|지역|장소|날짜|번호|개인정보"
    r"|name|per|person|org|loc|addr|phone|email)\])"
    r"|(?i:<(?:per|org|loc|name|person|addr|phone|email|id|date|url)\w*>)"
    r"|\*{2,}"
    r"|(?<![가-힣])[가-힣]\*[가-힣]{1,2}(?![가-힣])"   # 이름 가림(김*수). 「결정*되며」 같은 각주 별표는 mask 가 아니다
    r"|[○◯◎〇□]{2,}"
    r"|(?<![A-Za-z])[OＯ]{2,}(?![A-Za-z])"
    r"|(?<![A-Za-z])[xX]{3,}(?![A-Za-z])"
)
_BLANK_SPLIT = re.compile(r"\n[ \t]*\n+")


def normalize(text: str) -> str:
    """NFKC·따옴표/대시/가운뎃점 통일·제어문자 제거·줄바꿈 통일·HTML 엔티티/<br> 처리·점/물음표 연속 접기·장식 물결 삭제."""
    t = unicodedata.normalize("NFKC", text.translate(_CIRCLED).translate(_MAP))   # ㆍ(U+318D)는 NFKC 가 옛 한글 자모로 바꾸므로 먼저 통일
    t = t.translate(_MAP)
    if "\r" in t:
        t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = _CTRL.sub("", t)
    t = t.replace("\t", " ")
    if "&" in t:
        t = _ENT.sub(lambda m: html.unescape(m.group(0)).replace("\xa0", " "), t)
    if "<" in t:
        t = _BR.sub("\n", t)
    t = _DOTS.sub(".", t)
    t = _QEX.sub(lambda m: "?" if "?" in m.group(0) else "!", t)
    if "~" in t:
        t = _TILDE_DECOR.sub("", t)
    return t


def prepare_doc(text: str) -> str:
    """문서 한 편을 정리용으로 준비한다: 정규화 → 코드 블록 자리표시 → 마크다운 굵게/기울임 해제 → 비식별 가림 표시 보호."""
    t = normalize(text)
    if "```" in t:
        t = _FENCE.sub("\n\n" + CODE_SENT + "\n\n", t)
    if "*" in t or "__" in t:
        t = _BOLD.sub(lambda m: m.group(1) or m.group(2), t)
        t = _ITAL.sub(r"\1", t)
    t = _MASK_RE.sub(MASK_SENT, t)
    return t


# ---------------------------------------------------------------- 괄호 삭제 (규칙 1)
_BR_PAIRS = (
    ("(", ")"), ("[", "]"), ("{", "}"), ("【", "】"), ("〔", "〕"),
)
_BR_ALL = "()[]{}【】〔〕"
_BR_CACHE: dict[int, list[re.Pattern]] = {}   # bracket_max_span 별 패턴 캐시
_BR_LEFT = re.compile(r"[()\[\]{}【】〔〕]")


def _bracket_patterns(span: int) -> list[re.Pattern]:
    """가장 안쪽 괄호 쌍만 맞추는 패턴들(내용에 어떤 괄호도 없고 span 글자 이하)."""
    if span not in _BR_CACHE:
        cls = re.escape(_BR_ALL)
        _BR_CACHE[span] = [re.compile(re.escape(o) + "[^" + cls + "]{0," + str(span) + "}" + re.escape(c)) for o, c in _BR_PAIRS]
    return _BR_CACHE[span]


_CORP_MARK = {"주", "유", "사", "재", "합", "학", "의", "복"}          # (주)삼성 같은 법인 표지
_JOSA_WORD = re.compile(r"^\s*(?:이며|이고|이다|으로|에서|와|과|를|을|은|는)(?![가-힣])")
_DOUBT_CONTENT = re.compile(r"\d\s*[~∼\-–]\s*\d|[=×÷+<>%/^_~]")
_HANGUL = re.compile(r"[가-힣]")


def _bracket_ok(s: str, start: int, end: int, inner: str) -> bool:
    """이 괄호 쌍을 내용째 지워도 문장이 성립하고 text·pron 정렬이 안 흔들리는가(원칙 A — 확신 없으면 False).

    허용: 앞 낱말에 붙은 주석(`삼성전자(005930)는`), 문장 끝 보충, 맨 앞 [기자·매체], 법인 표지 (주).
    불허(→ 문장 제외): 괄호 속이 명사·성분이라 지우면 조사만 남는 꼴(`분석해 (X)과`, 앞이 공백이고 뒤가 바로 한글), 문장 머리 괄호 뒤가 조사·어미,
    영문자 뒤 함수·수식꼴(`O(n)`, `f(x)`), 괄호 속에 범위·연산·퍼센트·물결, 숫자 바로 뒤 괄호, 안쪽 괄호가 이미 불허.
    """
    if DOUBT_SENT in inner:
        return False
    if inner.strip() in _CORP_MARK:
        return True
    m = _DOUBT_CONTENT.search(inner)
    if m and not (m.group(0) == "=" and _HANGUL.search(inner) and not re.search(r"\d", inner)):   # [서울=뉴시스] 같은 기사 머리표는 허용
        return False
    before, after = s[:start], s[end:]
    prev, nxt = before[-1:], after[:1]
    if prev.isdigit():
        return False
    if prev == "" or prev.isspace():
        if nxt and "가" <= nxt <= "힣":
            return False
        if _JOSA_WORD.match(after):
            return False
    if prev.isascii() and prev.isalnum() and not _HANGUL.search(inner):
        word = re.search(r"[A-Za-z0-9]+$", before)
        if (word and len(word.group(0)) <= 2) or re.search(r"[\d_]|[^\w\s]", inner):
            return False
    return True


def strip_brackets(text: str, max_span: int = 300) -> str:
    """괄호 쌍 `() [] {} 【】 〔〕` 를 안의 내용째 지우되(안쪽부터 반복) **지워도 되는 꼴만**(`_bracket_ok`) 지운다.

    확신 없는 쌍과 짝 없는 괄호는 DOUBT_SENT 로 바꿔 둔다 — 그 문장은 `bracket_doubtful` 로 제외된다(지우고 읽어 보면 뜻이 달라지는 문장을 안 만든다).
    """
    if not _BR_LEFT.search(text):
        return text
    pats = _bracket_patterns(max_span)

    def repl(m: re.Match) -> str:
        return "" if _bracket_ok(m.string, m.start(), m.end(), m.group(0)[1:-1]) else DOUBT_SENT

    for _ in range(8):
        new = text
        for p in pats:
            new = p.sub(repl, new)
        if new == text:
            break
        text = new
    return _BR_LEFT.sub(DOUBT_SENT, text)


# ---------------------------------------------------------------- 줄 단위
_LIST_MARKER = re.compile(
    r"^\s*(?:"
    r"[•·▪▫■□●○◆◇▶▷►▲△▼▽◈◉★☆※♣♠♥♦☞☛→➜➤✔✓✅❖]+\s*"
    r"|[-*+>]+\s+"
    r"|\(?\d{1,3}\s*[\).]\s+"
    r"|\(?[가-하]\s*[\).]\s+"
    r"|\(?[A-Za-z]\s*[\).]\s+"
    r"|[①-⑳⑴-⒇]\s*"
    r"|[IVXivx]{1,4}[\).]\s+"
    r")"
)
# 문답·선택지 머리표(「Q1:」「A4:」「Q.」「A.」 · 객관식 해설의 「A:」~「E:」): 줄·문장 맨 앞(앞의 대시·글머리표·공백은 지나서)에서만 지운다. 대화 머리표 「P:…Q:」 는 Q 만 지운다(v1.8 DTC7-02·05). 머리표인데 TN 이 읽으면 「큐원」「에이포(용지)」로 들려 오독이 된다(v1.7 결정 2).
# 목록 기호와 같은 구조 표지라 같은 방식으로 지우며, 문장 중간의 Q1·A4(분기·용지)와 「Q1과」처럼 콜론·점이 없는 것은 그대로 둔다.
_QA_HEAD = re.compile(r"^[\s\-•·▪▫■□●○◆◇▶▷►▲△▼▽◈◉★☆※→>*+]*[QA-E]\d{0,2}(?:\s?:\s*|\.\s*(?=[가-힣]))")
_MD_HEADING = re.compile(r"^\s*#{1,6}\s+\S")
_MD_HR = re.compile(r"^\s*(?:[-=_*~]\s*){3,}$")
_META_LINE = re.compile(r"^\s*(?:제목|작성자|작성일|등록일|입력|수정|출처|기자|사진|글|취재|편집|사진제공|자료제공|Title|Author|Date|Source)\s*[:：]")
_END_RE = re.compile(r"(?:다|요|까|죠)$")
_END_NOUN_STOP = re.compile(r"(?:중요|필요|주요|바다|마다|불필요|개요|수요|소요|긴요|요요)$")
_CONTINUED = re.compile(r"(?:,|서|고|며|면|는데|지만|으로|에서|까지|부터|에게|이며|이고|하여|해서|라고|처럼|보다|와|과|를|을|은|는)$")
_QUOTATIVE = re.compile(r"(?:이?라(?:고|는|며)?|하(?:고|며)|고|며)(?=\s|$|[,.])")
_DATE_TAIL = re.compile(r"\d{1,4}\.\s*\d{1,2}$")
_INLINE_END = re.compile(
    r"(?:습니다|입니다|합니다|됩니다|니다|세요|에요|예요|어요|아요|해요|군요|네요|죠|까요|했다|한다|이다|였다|었다|았다|겠다|된다|있다|없다)\s+(?=[가-힣A-Za-z0-9\"'])"
)
_TERMINAL = re.compile(r"[.?!]+[\"']*(?=\s|$)")
_ABBREV = {"dr", "mr", "mrs", "ms", "prof", "st", "vs", "etc", "no", "fig", "inc", "co", "ltd", "jr", "sr", "e.g", "i.e", "u.s", "a.m", "p.m"}
_SPACES = re.compile(r"[ ]{2,}")
_SPACE_PUNCT = re.compile(r"\s+([.,?!])")
_EDGE_JUNK = re.compile(r"^[\s\-,;:·]+|[\s\-,;·]+$")


def is_terminated(line: str) -> bool:
    """줄이 문장 끝맺음(. ? ! 또는 다·요·까·죠)으로 끝나는가. 닫는 따옴표는 무시한다."""
    t = line.rstrip(" \"'")
    if not t:
        return False
    if t[-1] in ".?!":
        return True
    return bool(_END_RE.search(t)) and not _END_NOUN_STOP.search(t)


def _split_inline(chunk: str) -> list[str]:
    """한 덩어리를 문장으로 가른다: `. ? !` 뒤 공백, 그리고 확실한 종결어미(~습니다·~세요 등) 뒤 공백. 큰따옴표 안은 가르지 않는다."""
    cuts: list[int] = []
    for m in _TERMINAL.finditer(chunk):
        end = m.end()
        start = m.start()
        # 소수점·날짜("2021. 10. 6.")·약어(Dr. U.S.)·머리글자는 가르지 않는다
        before = chunk[max(0, start - 40):start]    # 앞뒤 40 글자만 본다(긴 덩어리에서 O(n²) 복사 방지)
        after = chunk[end:end + 40].lstrip()
        if before and before[-1].isdigit() and m.group(0)[0] == "." and (after[:1].isdigit() or _DATE_TAIL.search(before)):
            continue
        if m.group(0)[-1] in "\"'" and _QUOTATIVE.match(after):
            continue   # 따옴표로 닫힌 인용 뒤 「~라고 말했다」 는 같은 문장
        tok = re.split(r"\s", before)[-1].lower().strip("\"'(") if before else ""
        if m.group(0)[0] == "." and (tok in _ABBREV or (len(tok) == 1 and tok.isalpha() and tok.isascii())):
            continue
        cuts.append(end)
    for m in _INLINE_END.finditer(chunk):
        cuts.append(m.end(0) - len(m.group(0)) + len(m.group(0).rstrip()))
    if not cuts:
        return [chunk]
    out: list[str] = []
    prev = 0
    qpos = [i for i, ch in enumerate(chunk) if ch == '"']
    for c in sorted(set(cuts)):
        # c 앞에 있는 큰따옴표 개수가 홀수면 따옴표 안
        if bisect_left(qpos, c) % 2 == 1:
            continue
        piece = chunk[prev:c].strip()
        if piece:
            out.append(piece)
        prev = c
    tail = chunk[prev:].strip()
    if tail:
        out.append(tail)
    return out


def tidy_sentence(s: str) -> str:
    """문장 앞뒤의 찌꺼기 기호·여분 공백을 정리한다."""
    s = _SPACES.sub(" ", s)
    s = _SPACE_PUNCT.sub(r"\1", s)
    return _EDGE_JUNK.sub("", s).strip()


def split_paragraph(par: str, cfg: CleanConfig) -> list[Unit]:
    """문단 하나를 줄 정리·제목 삭제·이어 붙이기·문장 분리해 단위 목록으로 만든다.

    제목 판정(휴리스틱): 마크다운 `#` 줄, 메타 줄(`제목:` 등), 또는 「끝맺음 없는 + title_max_chars 이하 + 바로 앞이 경계(문단 처음·끝맺음 줄·제목)」인 줄.
    """
    units: list[Unit] = []
    buf: list[str] = []
    lines = [ln.strip() for ln in par.split("\n")]

    def flush() -> None:
        if buf:
            chunk = " ".join(buf)
            buf.clear()
            for s in _split_inline(chunk):
                s = tidy_sentence(_QA_HEAD.sub("", s, count=1))
                if s:
                    units.append((None, s))

    for li, line in enumerate(lines):
        if not line:
            continue
        if line == CODE_SENT:
            flush()
            units.append((R_MARKUP, "<코드 블록>"))
            continue
        if _MD_HEADING.match(line) or _META_LINE.match(line):
            flush()
            units.append((R_TITLE, line))
            continue
        if _MD_HR.match(line) or line.count("|") >= 2 or line.startswith("|"):
            flush()
            units.append((R_MARKUP, line))
            continue
        line = _LIST_MARKER.sub("", line, count=1)
        line = _QA_HEAD.sub("", line, count=1)
        line = strip_brackets(line, cfg.bracket_max_span).strip()
        line = _SPACES.sub(" ", line)
        if not line:
            continue
        term = is_terminated(line)
        if not term and not buf and len(line) <= cfg.title_max_chars:
            nxt = any(lines[li + 1:])
            if not (nxt and _CONTINUED.search(line)):   # 접속어미·조사·쉼표로 끝나고 뒤 줄이 있으면 이어지는 문장의 앞부분
                units.append((R_TITLE, line))
                continue
        buf.append(line)
        if term:
            flush()
    flush()
    return units


def split_doc(text: str, cfg: CleanConfig) -> list[list[Unit]]:
    """문서 본문(`prepare_doc` 거친 것)을 문단별 단위 목록으로 만든다. 문단 = 빈 줄 경계."""
    out: list[list[Unit]] = []
    for par in _BLANK_SPLIT.split(text):
        if not par.strip():
            continue
        units = split_paragraph(par, cfg)
        if units:
            out.append(units)
    return out
