"""음차 사전 채굴 — 코퍼스의 「한글(English)」·「English(한글)」 병기에서 영어→한글 대응을 뽑는다(외부 다운로드 없음).

병기 한 쌍마다 자음 골격(한글 초·종성 ↔ 영어 자음 글자)이 비슷한지 보고(`plausible`), 같은 영어 단어에 가장 많이 붙은 한글 표기를
표결로 고른다. 번역어(교육(Education))는 자음 골격이 달라 걸러지고, 사람 검수 없이 쓰므로 기준을 보수적으로 둔다.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

from .segment import normalize

_CHO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
_JONG = ["", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ", "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ"]
_KCLS = {"ㄱ": "K", "ㅋ": "K", "ㄲ": "K", "ㄷ": "T", "ㅌ": "T", "ㄸ": "T", "ㅂ": "P", "ㅍ": "P", "ㅃ": "P", "ㅅ": "S", "ㅆ": "S", "ㅈ": "S",
         "ㅊ": "S", "ㅉ": "S", "ㄹ": "L", "ㅁ": "M", "ㄴ": "N", "ㅎ": "H", "ㅇ": "N"}
_ECLS = {"b": "P", "p": "P", "v": "P", "f": "P", "d": "T", "t": "T", "k": "K", "c": "K", "q": "K", "g": "K", "s": "S", "z": "S", "j": "S",
         "l": "L", "r": "L", "m": "M", "n": "N", "h": "H", "x": "KS"}
_PAIR_A = re.compile(r"((?:[가-힣]{1,12}\s){0,3}[가-힣]{1,12})\s?\(\s?([A-Za-z][A-Za-z'\-]*(?:\s[A-Za-z][A-Za-z'\-]*){0,3})\s?\)")
_PAIR_B = re.compile(r"\b([A-Za-z][A-Za-z'\-]{2,})\s?\(\s?([가-힣]{2,12})\s?\)")


def ko_skeleton(ko: str) -> str:
    """한글 낱말의 자음 골격(초성·종성만, 연속 중복 접음. 초성 ㅇ 은 무음)."""
    out: list[str] = []
    for ch in ko:
        o = ord(ch) - 0xAC00
        if not 0 <= o < 11172:
            continue
        cho, jong = o // 588, o % 28
        if _CHO[cho] != "ㅇ":
            out.append(_KCLS[_CHO[cho]])
        if jong:
            j = _JONG[jong]
            for c in j:
                out.append(_KCLS.get(c, ""))
    return _collapse("".join(out))


def en_skeleton(en: str) -> str:
    """영어 낱말의 자음 골격(모음·w·y 는 버리고 c/s/t/p/g 뒤 h 는 묵음, 연속 중복 접음)."""
    low = en.lower()
    out: list[str] = []
    for i, ch in enumerate(low):
        if ch == "h" and i > 0 and low[i - 1] in "csctpg":
            continue
        v = _ECLS.get(ch)
        if v:
            out.append(v)
    return _collapse("".join(out))


def _collapse(s: str) -> str:
    out = []
    for ch in s:
        if not out or out[-1] != ch:
            out.append(ch)
    return "".join(out)


def _lcs(a: str, b: str) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


_LOAN_FINALS = {"", "ㄱ", "ㄴ", "ㄹ", "ㅁ", "ㅂ", "ㅅ", "ㅇ"}   # 외래어 표기법이 받침으로 쓰는 것(ㄱ ㄴ ㄹ ㅁ ㅂ ㅅ ㅇ)


def loan_finals_ok(ko: str) -> bool:
    """한글 표기의 받침이 모두 외래어 표기에 쓰는 것인가(`mot→뫁` 의 ㅌ 받침 같은 오독을 거른다)."""
    return all(_JONG[(ord(ch) - 0xAC00) % 28] in _LOAN_FINALS for ch in ko if "가" <= ch <= "힣")


def plausible(ko: str, en: str, min_ratio: float = 0.8) -> bool:
    """한글 표기가 영어 단어의 음차로 볼 만한가(자음 골격 LCS 비율 ≥ min_ratio, 골격 길이 ≥ 2, 받침이 외래어 표기용일 것)."""
    if not loan_finals_ok(ko):
        return False
    a, b = ko_skeleton(ko), en_skeleton(en)
    if len(a) < 2 or len(b) < 2:
        return False
    return _lcs(a, b) / max(len(a), len(b)) >= min_ratio


def mine_pairs(texts: Iterable[str]) -> Counter:
    """텍스트들에서 (영어 소문자, 한글) 병기 쌍을 센다."""
    cnt: Counter = Counter()
    for t in texts:
        if "(" not in t:
            continue
        t = normalize(t)
        for m in _PAIR_A.finditer(t):
            ko_words = m.group(1).split()
            en_words = m.group(2).split()
            if len(ko_words) < len(en_words):
                continue
            ko_words = ko_words[-len(en_words):]
            for k, e in zip(ko_words, en_words, strict=False):
                if len(e) >= 3 and e.isascii() and not e.isupper() and not re.search(r"[A-Z]", e[1:]) and plausible(k, e):
                    cnt[(e.lower(), k)] += 1
        for m in _PAIR_B.finditer(t):
            e, k = m.group(1), m.group(2)
            if not e.isupper() and not re.search(r"[A-Z]", e[1:]) and plausible(k, e):
                cnt[(e.lower(), k)] += 1
    return cnt


def vote(cnt: Counter, min_count: int, min_share: float) -> list[tuple[str, str, int]]:
    """영어 단어마다 가장 많은 한글 표기를 고른다: 횟수 ≥ min_count 이고 그 단어 병기 전체 중 비율 ≥ min_share."""
    by_en: dict[str, Counter] = defaultdict(Counter)
    for (e, k), n in cnt.items():
        by_en[e][k] += n
    out = []
    for e, c in by_en.items():
        k, n = c.most_common(1)[0]
        if n >= min_count and n / sum(c.values()) >= min_share:
            out.append((e, k, n))
    return sorted(out)


def write_tsv(rows: list[tuple[str, str, int]], out: str) -> None:
    """채굴 결과를 사전 TSV(영어<TAB>한글<TAB>횟수)로 쓴다."""
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        f.write("# 채굴 사전: 코퍼스의 한글(English) 병기에서 표결로 뽑음(clean_dpm_text mine-dict). 형식: 영어<TAB>한글<TAB>횟수\n")
        for e, k, n in rows:
            f.write(f"{e}\t{k}\t{n}\n")


def _mine_file(i: int, f: str, max_docs: int) -> Counter:
    """Arrow 파일 하나의 앞 max_docs 문서에서 병기 쌍을 센다(프로세스 병렬 단위)."""
    from .config import CleanConfig
    from .inputs import InputUnit, iter_docs

    u = InputUnit(i, "mine", "arrow", f, Path(f).name)
    return mine_pairs(d.text for d in iter_docs(u, CleanConfig(), max_docs))


def mine_from_arrow(files: list[str], out: str, max_docs: int, min_count: int, min_share: float, jobs: int = 1) -> int:
    """Arrow 파일들의 앞 max_docs 문서에서 채굴해 TSV 로 쓴다(파일 단위 병렬). 반환: 항목 수."""
    from .runner import run_pool

    cnt: Counter = Counter()
    for c in run_pool(_mine_file, [(i, f, max_docs) for i, f in enumerate(files)], jobs):
        cnt.update(c)
    rows = vote(cnt, min_count, min_share)
    write_tsv(rows, out)
    return len(rows)
