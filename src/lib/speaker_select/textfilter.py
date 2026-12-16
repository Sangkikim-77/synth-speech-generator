"""전사 신뢰도 필터 — 3모델 전사 정규화 CER·간투사·기호 검사·ref_text 선택.

ICL voice clone 은 ref 오디오와 ref 텍스트가 정확히 일치해야 한다(간투사 "음" 불일치 결함).
그래서 ① 3모델이 서로 거의 같게 받아 적었고(쌍별 정규화 CER 최대값 ≤ 임계) ② 어느 모델에도
간투사·숫자·영문·괄호·말줄임이 없는 클립만 남긴다.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from itertools import combinations

from rapidfuzz.distance import Levenshtein

HANGUL_RE = re.compile(r"[가-힣]")
TERMINAL = (".", "?", "!")
DEFAULT_FILLERS = frozenset(
    "음 음음 으음 흐음 어 어어 으 흠 아 아아 에 엄 험 허 응 흐".split()
)
DEFAULT_ALLOWED_PUNCT = frozenset(" .,?!")


def normalize(text: str) -> str:
    """공백·문장부호·기호를 제거하고 문자(L*)·숫자(N*)만 남긴다(NFC)."""
    t = unicodedata.normalize("NFC", text or "")
    return "".join(ch for ch in t if unicodedata.category(ch)[0] in ("L", "N"))


def cer(a: str, b: str) -> float:
    """정규화 문자열 간 대칭 CER = 편집거리 / max(len). 둘 다 빈 문자열이면 0."""
    na, nb = normalize(a), normalize(b)
    denom = max(len(na), len(nb))
    if denom == 0:
        return 0.0
    return Levenshtein.distance(na, nb) / denom


def max_pairwise_cer(texts: list[str]) -> float:
    """쌍별 CER 최대값. 텍스트가 1개 이하이면 0."""
    if len(texts) < 2:
        return 0.0
    return max(cer(a, b) for a, b in combinations(texts, 2))


def syllables(text: str) -> int:
    """한글 음절 수."""
    return len(HANGUL_RE.findall(text or ""))


def _tokens(text: str) -> list[str]:
    return [re.sub(r"[^\w]", "", tok) for tok in (text or "").split()]


def has_filler(text: str, fillers: frozenset[str] = DEFAULT_FILLERS) -> bool:
    """간투사가 단독 토큰(앞뒤 문장부호 제거 후)으로 있으면 True."""
    return any(tok in fillers for tok in _tokens(text))


def bad_chars(text: str, allowed_punct: frozenset[str] = DEFAULT_ALLOWED_PUNCT) -> str | None:
    """한글 음절·허용 문장부호 외 문자가 있으면 사유 문자열(숫자/영문/말줄임/기호), 없으면 None."""
    t = unicodedata.normalize("NFC", text or "")
    if "…" in t or ".." in t:
        return "말줄임"
    for ch in t:
        if HANGUL_RE.match(ch) or ch in allowed_punct:
            continue
        if ch.isdigit():
            return "숫자"
        if ch.isascii() and ch.isalpha():
            return "영문"
        return "기호"
    return None


def is_complete(text: str) -> bool:
    """완결 문장(마침표·물음표·느낌표로 끝남) 여부."""
    return (text or "").rstrip().endswith(TERMINAL)


@dataclass
class TextVerdict:
    ok: bool
    reason: str | None           # 탈락 사유(ok=False) — 깔때기 집계 키
    ref_text: str | None = None
    max_cer: float | None = None
    complete: bool = False
    n_syllables: int = 0
    details: dict = field(default_factory=dict)


def judge_texts(model_texts: dict[str, str | None], ensemble: str | None, *,
                max_cer_thr: float, fillers: frozenset[str] = DEFAULT_FILLERS,
                allowed_punct: frozenset[str] = DEFAULT_ALLOWED_PUNCT) -> TextVerdict:
    """모델별 전사 dict(이름→원문)와 앙상블 결과로 전사 신뢰도를 판정하고 ref_text 를 고른다.

    탈락 사유 순서(깔때기 키): 전사누락 → 간투사 → 숫자/영문/말줄임/기호 → CER초과 → 빈텍스트.
    ref_text = [앙상블, 모델 전사…] 중 허용 문자만 가진 것에서 모델 전사들과의 CER 합이 최소인 것
    (동률이면 완결 문장 우선, 그다음 입력 순서).
    """
    texts = [t for t in model_texts.values()]
    if any(t is None or not str(t).strip() for t in texts) or not texts:
        return TextVerdict(False, "전사누락")
    for t in texts + ([ensemble] if ensemble else []):
        if has_filler(t, fillers):
            return TextVerdict(False, "간투사")
    for t in texts:
        r = bad_chars(t, allowed_punct)
        if r:
            return TextVerdict(False, r)
    mc = max_pairwise_cer(texts)
    if mc > max_cer_thr:
        return TextVerdict(False, "CER초과", max_cer=mc)
    options = ([ensemble] if ensemble and bad_chars(ensemble, allowed_punct) is None else []) + texts
    best = min(
        enumerate(options),
        key=lambda it: (round(sum(cer(it[1], t) for t in texts), 9), not is_complete(it[1]), it[0]),
    )[1].strip()
    n = syllables(best)
    if n == 0:
        return TextVerdict(False, "빈텍스트", max_cer=mc)
    return TextVerdict(True, None, ref_text=best, max_cer=mc, complete=is_complete(best), n_syllables=n)
