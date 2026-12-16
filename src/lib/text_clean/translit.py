"""영어 단어·약어 → 한글 음차 (사전·규칙 기반, 외부 모델·다운로드 없음). 순수 함수 + 사전 로더.

사전 파일(`data/*.tsv`): 한 줄 `영어<TAB>한글`, `#` 주석. 키는 소문자(대소문자 구분이 필요한 약어는 원형 그대로 — 정확히 일치가 먼저).
사전 기본값은 `en_translit_seed.tsv`이다. 추가 사전은 직접 생성해 `--dict`로 지정한다.
"""

from __future__ import annotations

import re
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"

DEFAULT_DICT_FILES = ("en_translit_seed.tsv",)
CAPS_FILE = "caps_allow.tsv"

LETTER_NAMES = {
    "A": "에이", "B": "비", "C": "씨", "D": "디", "E": "이", "F": "에프", "G": "지", "H": "에이치", "I": "아이",
    "J": "제이", "K": "케이", "L": "엘", "M": "엠", "N": "엔", "O": "오", "P": "피", "Q": "큐", "R": "알",
    "S": "에스", "T": "티", "U": "유", "V": "브이", "W": "더블유", "X": "엑스", "Y": "와이", "Z": "제트",
}
_VOWELS = frozenset("aeiouy")
_ACRO_PLURAL = re.compile(r"[A-Z]{2,5}s")
_CAMEL = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+")
_MIXED_LEAD = re.compile(r"[a-z][A-Z]{2,}[a-z]*")   # cAMP · mRNA · eSIM — 소문자 한 글자 + 대문자 약어: 소문자 사전(camp)과 낱말이 달라 사전을 쓰지 않는다
_MIXED_TAIL = re.compile(r"[A-Z][a-z][A-Z]")         # GaN · AdS · ToM · SpA · PoS · TeV — 가운데 소문자 한 글자: 약어인지 낱말(gan·ads·tom)인지 정할 수 없다


def load_dict(files: tuple[str, ...] | list[str] | None = None, data_dir: Path | None = None) -> dict[str, str]:
    """사전 TSV 를 읽어 {키: 한글} 로. 파일이 없으면 건너뛴다(채굴본은 선택). 뒤 파일이 앞 파일을 덮어쓰지 않는다(앞이 우선)."""
    base = data_dir or DATA_DIR
    out: dict[str, str] = {}
    for name in (files or DEFAULT_DICT_FILES):
        p = Path(name)
        if not p.is_absolute():
            p = base / name
        if not p.exists():
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) < 2 or not parts[0] or not parts[1]:
                    continue
                out.setdefault(parts[0], parts[1])
    return out


def load_caps(path: Path | str | None = None) -> dict[str, str]:
    """대문자 토큰 읽기 정책 `data/caps_allow.tsv`({토큰: spell|skip}). 파일이 없으면 빈 정책(= 대문자는 정확한 철자 시드·4자 이상 소문자 사전으로만 읽힌다)."""
    p = Path(path) if path else DATA_DIR / CAPS_FILE
    out: dict[str, str] = {}
    if not p.exists():
        return out
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) >= 2 and parts[0] and parts[1] in ("spell", "skip"):
                out.setdefault(parts[0], parts[1])
    return out


_DEFAULT_CAPS: dict[str, str] | None = None


def default_caps() -> dict[str, str]:
    """기본 정책(프로세스당 한 번 읽는다)."""
    global _DEFAULT_CAPS
    if _DEFAULT_CAPS is None:
        _DEFAULT_CAPS = load_caps()
    return _DEFAULT_CAPS


def spell_letters(tok: str) -> str | None:
    """알파벳 이름 읽기(CAGR → 씨에이지알). 알파벳 이외가 섞이면 None."""
    out = []
    for ch in tok.upper():
        n = LETTER_NAMES.get(ch)
        if n is None:
            return None
        out.append(n)
    return "".join(out)


class Translit:
    """영어 토큰 한 개의 음차기. `read(tok)` 는 한글 읽기 또는 None(사전에 없음)."""

    def __init__(self, table: dict[str, str], caps: dict[str, str] | None = None):
        self.table = table
        self.caps = default_caps() if caps is None else caps   # 대문자 토큰 읽기 정책(spell 만 알파벳 이름으로 읽는다)

    def _read_caps(self, tok: str) -> str | None:
        """전부 대문자인 토큰(2자 이상). 정확한 철자 사전은 이미 위에서 읽혔다. 알파벳 이름으로 읽는 것은 명시 목록(spell)에 든 것뿐 —
        목록에 없으면 4자 이상만 소문자 사전(낱말: FREE→프리), 3자 이하는 읽지 않는다(LED→「레드」·ZIP→「제트아이피」 같은 오독을 막는다)."""
        pol = self.caps.get(tok)
        if pol == "skip":
            return None
        if pol == "spell":
            return spell_letters(tok)
        return self._lookup(tok.lower()) if len(tok) >= 4 else None

    def _lookup(self, low: str) -> str | None:
        # 복수 -s 를 자동으로 붙여 읽지 않는다(Shields→실드스 처럼 소리가 틀린다) — 사전에 그 꼴이 있어야 한다.
        return self.table.get(low)

    def read(self, tok: str) -> str | None:
        """영어 토큰(알파벳, 내부 하이픈·아포스트로피 허용) → 한글. 규칙: 정확한 철자 → 한 글자 → 전부 대문자(≤3 글자 읽기, 4 글자는 사전 없으면 읽기, 5+ 는 사전만) → 사전(소문자 일치만 — 복수 s 를 자동으로 붙이지 않는다) · 대문자 약어 복수(CAFs→알파벳+즈) → 모음 없는 ≤5 글자 약어 읽기 → 낙타표기 분해."""
        if tok in self.table:
            return self.table[tok]
        if "'" in tok:
            return None   # 소유격 's·축약(don't)은 읽는 법을 정할 수 없다
        if _ACRO_PLURAL.fullmatch(tok):
            base = tok[:-1]   # CAFs·EVs·REITs — 대문자 약어 복수: (사전에 그 꼴이 있으면 그것, 없으면) 알파벳 이름 + 즈. 사전 낱말 caf→카페 로 잘못 읽는 것을 막는다
            # 대문자 정책이 먼저다(3R DTC3-03): base 가 시드 정확한 철자이거나 spell 일 때만 읽기 + 「즈」 — 소문자 사전(ICIs→억제제·GAs→가스)은 보지 않는다
            b = self.table.get(base) or (spell_letters(base) if self.caps.get(base) == "spell" else None)
            return None if b is None else b + "즈"
        if "-" in tok:
            low = tok.lower()
            if low in self.table:
                return self.table[low]
            parts = [p for p in tok.split("-") if p]
            if any(len(p) < 2 for p in parts):
                return None   # n-m · A-B 같은 한 글자 조각 조합은 읽는 법을 정할 수 없다
            outs = [self.read(p) for p in parts]
            return None if (not parts or any(o is None for o in outs)) else "".join(outs)  # type: ignore[arg-type]
        if len(tok) == 1:
            return LETTER_NAMES.get(tok.upper())
        if _MIXED_TAIL.fullmatch(tok):
            # 정확한 철자로 사전에 올린 것(IoT·PwC …)은 위에서 이미 읽혔다. 그 밖(GaN·AdS·ToM)은 약어인지 낱말인지 정할 수 없다
            return None
        if tok.isupper():
            return self._read_caps(tok)
        hit = None if _MIXED_LEAD.fullmatch(tok) else self._lookup(tok.lower())
        if hit is not None:
            return hit
        parts = _CAMEL.findall(tok)
        if len(parts) > 1 and "".join(parts) == tok:
            outs = [self.read(p) for p in parts]
            if all(o is not None for o in outs):
                return "".join(outs)  # type: ignore[arg-type]
        return None
