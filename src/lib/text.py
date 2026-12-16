"""음절 수·길이 추정·텍스트 소스 (LLD §6-1)."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from lib.errors import TextParseWarning

HANGUL_FIRST = 0xAC00
HANGUL_LAST = 0xD7A3


def _is_hangul_syllable(ch: str) -> bool:
    """완성형 한글 음절(U+AC00–U+D7A3)인가."""
    return HANGUL_FIRST <= ord(ch) <= HANGUL_LAST


def _is_other_alnum(ch: str) -> bool:
    """한글 음절이 아닌 영숫자(ASCII 영문·숫자 및 기타 문자 체계의 글자·숫자)인가."""
    return ch.isalnum() and not _is_hangul_syllable(ch)


def count_syllables(text: str, other_char_weight: float) -> int:
    """한글 음절 수 + 그 외 영숫자 수 × weight(반올림, .5 는 올림). 공백·기호 0. 결과 ≥ 1.

    Raises: ValueError(빈 문자열 또는 공백뿐).
    """
    if not text or not text.strip():
        raise ValueError("빈 텍스트")
    hangul = sum(1 for ch in text if _is_hangul_syllable(ch))
    other = sum(1 for ch in text if _is_other_alnum(ch))
    n = hangul + math.floor(other * other_char_weight + 0.5)
    return max(1, n)


TEXT_ID_MAX = 128   # utterances.text_id VARCHAR(128) — 저장되는 값(잘린 값)으로 해시한다
SOURCE_ID_MAX = 64  # utterances.source_id·text_shards.source_id VARCHAR(64)


def text_key(text_id: str) -> int:
    """text_id → 64 비트 부호 없는 정수 키(sha1 앞 8 바이트, big-endian). `speaker_text_used.text_key` 의 값.

    DB 쪽 이행 SQL(`lib.db.TEXT_KEY_SQL`)과 같은 값이어야 한다(test_text_key_matches_sql). 저장되는 text_id(128 자 절단)로 계산한다.
    """
    return int.from_bytes(hashlib.sha1(text_id[:TEXT_ID_MAX].encode("utf-8")).digest()[:8], "big")


def estimate_sec(n_syllables: int, syl_per_sec: float) -> float:
    """음절 수 / 발화 속도. Raises: ValueError(속도 ≤ 0)."""
    if syl_per_sec <= 0:
        raise ValueError("syl_per_sec 는 양수여야 한다")
    return n_syllables / syl_per_sec


@dataclass(frozen=True)
class TextItem:
    """입력 텍스트 한 줄."""

    text_id: str
    text: str
    type: str | None
    line: int | None = None   # 샤드 안 줄 번호(0-base). planner 가 커서를 「쓴 줄까지」만 옮기는 데 쓴다 — 없으면 읽은 순서로 추정
    pron: str | None = None   # 발음열(TN 적용한 읽는 말) — 있으면 TTS 입력이자 음절 수·est_sec 의 기준. 없으면(None) text 가 그 자리를 맡는다
    source_id: str | None = None   # 입력 출처 식별자(정제 도구가 붙인다) — 없으면 None


def clean_source_id(v: object) -> str | None:
    """입력의 source_id → 저장값(문자열 64 자 절단). 없음·null·빈 문자열·그 밖의 형식은 None(출처 미상 — 줄을 버리지 않는다)."""
    if isinstance(v, int) and not isinstance(v, bool):
        v = str(v)
    return v[:SOURCE_ID_MAX] if isinstance(v, str) and v else None


def tts_text(text: str, pron: str | None) -> str:
    """TTS 에 보낼 문장 = pron(없으면 text). planner(길이 계산)·작업자(합성 요청)가 같은 규칙을 쓰도록 한 곳에 둔다."""
    return pron if pron else text



_SENTENCE_PERIOD = re.compile(r"(?<=[가-힣])\.(?= *[가-힣])")


def periods_to_commas(pron: str | None) -> str | None:
    '문장 경계 마침표를 쉼표로 바꾼다'
    if not pron:
        return pron
    return _SENTENCE_PERIOD.sub(",", pron)



# (닫는 따옴표·괄호)* 공백* 다음 글자(한글·영문·숫자·여는 따옴표·괄호)가 오는 자리. 다음 글자가 없는(문장 끝) `?`·`!` 는 그대로 — 끝 부호는 유지한다.
_CLOSE = "\"'”’)\\]}」』"
_OPEN = "\"'“‘(\\[「『"
_INNER_QE = re.compile(r"[?!]+(?=[" + _CLOSE + r"]*\s*[가-힣A-Za-z0-9" + _OPEN + r"])")

PUNCT_OFF = "off"                # 합성 입력 부호 치환 없음 — 종전 동작(뒤 잘림 재시도만 마침표 → 쉼표)
PUNCT_PERIODS = "periods"        # B: 문장 경계 마침표 → 쉼표 를 처음 합성부터
PUNCT_PERIODS_QE = "periods_qe"  # C: B + 문장 중간 `?`·`!` → 쉼표(끝 부호는 유지)
PUNCT_MODES = (PUNCT_OFF, PUNCT_PERIODS, PUNCT_PERIODS_QE)


def inner_qe_to_commas(pron: str | None) -> str | None:
    'text'
    if not pron:
        return pron
    return _INNER_QE.sub(",", pron)


def synth_pron(pron: str | None, mode: str) -> str | None:
    """합성 입력(pron)의 부호 치환 — mode 는 `PUNCT_MODES`(planner.pron_punct). off → 그대로 · periods → `periods_to_commas` · periods_qe → 그 뒤 `inner_qe_to_commas`.

    planner 가 처음 합성 때(`TextBuffer._classify`)·재시도(`failures.retry_pron`) 때 같은 함수를 쓴다 — 저장 pron = TTS 입력. 멱등. None·'' 은 그대로(pron 없으면 text 를 읽고 text 로 pron 을 만들지 않는다).
    Raises: ValueError(알 수 없는 mode — 조용히 끄지 않는다).
    """
    if mode not in PUNCT_MODES:
        raise ValueError(f"알 수 없는 pron_punct {mode!r} — {PUNCT_MODES} 중 하나")
    if mode == PUNCT_OFF:
        return pron
    out = periods_to_commas(pron)
    return inner_qe_to_commas(out) if mode == PUNCT_PERIODS_QE else out


class TextSource(ABC):
    """텍스트 샤드 읽기 인터페이스."""

    @abstractmethod
    def read(self, uri: str, start_line: int, max_lines: int) -> list[TextItem]:
        """uri 의 start_line(0-base)부터 최대 max_lines 줄을 읽는다."""


class JsonlShardSource(TextSource):
    """잠정 형식(A-02): 줄마다 {"text_id": str, "text": str, "type": str|null} + 선택 {"pron": str, "source_id": str}.

    pron = 발음열(읽는 말 — 합성 입력), source_id = 출처. 키가 없거나 null 이면 None(기존 시운전 JSONL 하위 호환). 그 밖의 키(est_sec·doc_id·seg 등)는 읽지 않는다.
    잘못된 줄(JSON 오류·필수 키 없음·빈 텍스트·**pron 이 있는데 문자열이 아니거나 비어 있음**)은 건너뛰고 skipped 에 센다(TextParseWarning) —
    pron 을 의도한 줄이 조용히 text 로 합성되는 것을 막는다.
    """

    def __init__(self) -> None:
        """skipped: 누적 건너뛴 줄 수."""
        self.skipped = 0

    def read(self, uri: str, start_line: int = 0, max_lines: int | None = None) -> list[TextItem]:
        """JSONL 파일을 읽는다. max_lines=None 이면 끝까지."""
        out: list[TextItem] = []
        with Path(uri).open(encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i < start_line:
                    continue
                if max_lines is not None and i >= start_line + max_lines:
                    break
                item = self._parse(line, uri, i)
                if item is not None:
                    out.append(dataclasses.replace(item, line=i))
        return out

    def _parse(self, line: str, uri: str, lineno: int) -> TextItem | None:
        """한 줄 파싱. 실패 시 None + 카운트."""
        if not line.strip():
            return None
        try:
            obj = json.loads(line)
            tid, text = obj["text_id"], obj["text"]
            if not isinstance(tid, str | int) or not isinstance(text, str) or not text.strip():
                raise ValueError("text_id/text 형식")
            typ = obj.get("type")
            pron = obj.get("pron")
            if pron is not None and (not isinstance(pron, str) or not pron.strip()):
                raise ValueError("pron 형식(문자열이 아니거나 비어 있음)")
            return TextItem(text_id=str(tid), text=text, type=typ if isinstance(typ, str) else None, pron=pron,
                            source_id=clean_source_id(obj.get("source_id")))
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            self.skipped += 1
            warnings.warn(f"{uri}:{lineno + 1}: 건너뜀 ({e})", TextParseWarning, stacklevel=2)
            return None
