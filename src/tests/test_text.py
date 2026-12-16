"""lib.text — KPI-TX-01·02."""

from __future__ import annotations

import json
import random
import warnings

import pytest

from lib.errors import TextParseWarning
from lib.text import JsonlShardSource, count_syllables, estimate_sec

HANGUL = "가각간갇갈감갑값강개객거건걸검것게겨격견결겸경계고곡곤골곰공과관광괴교구국군굴궁권귀규균그극근글금급기긴길김"
OTHER = "abcXYZ019"
SYMBOLS = " .,!?~-()\"'…·"


def _compose(rng: random.Random) -> tuple[str, int, int]:
    """한글 h 개·영숫자 o 개·기호를 섞은 문장과 (h, o)."""
    h, o, s = rng.randint(0, 40), rng.randint(0, 12), rng.randint(0, 8)
    chars = [rng.choice(HANGUL) for _ in range(h)] + [rng.choice(OTHER) for _ in range(o)]
    chars += [rng.choice(SYMBOLS) for _ in range(s)]
    rng.shuffle(chars)
    text = "".join(chars)
    if not text.strip():
        text, h = "가", 1
    return text, h, o


def test_count_syllables_fixture():
    """KPI-TX-01: 픽스처 50문장 100 % 일치(기대값은 구성 요소 개수로부터 — 함수와 독립)."""
    rng = random.Random(20260930)
    fixture = [_compose(rng) for _ in range(44)]
    # 손으로 센 6 문장(한글, 영숫자, 기호)
    fixture += [("안녕하세요.", 5, 0), ("AI 모델 3개", 3, 3), ("?!…", 0, 0),
                ("GPU", 0, 3), ("2026년 9월 30일", 3, 7), ("오늘 날씨 진짜 좋다.", 8, 0)]
    assert len(fixture) == 50
    w = 0.5
    for text, h, o in fixture:
        expected = max(1, h + int(o * w + 0.5))
        assert count_syllables(text, w) == expected, text


def test_count_syllables_weights_and_empty():
    """가중치 반영(.5 올림), 빈·공백 문자열은 ValueError."""
    assert count_syllables("abc", 0.5) == 2  # 1.5 → 2
    assert count_syllables("ab", 0.5) == 1
    assert count_syllables("abcd", 1.0) == 4
    for bad in ("", "   "):
        with pytest.raises(ValueError):
            count_syllables(bad, 0.5)


def test_estimate_sec():
    """음절 / 속도, 속도 ≤ 0 거부."""
    assert estimate_sec(12, 6.0) == 2.0
    with pytest.raises(ValueError):
        estimate_sec(12, 0)


def test_jsonl_skips_bad_lines(tmp_path):
    """KPI-TX-02: 잘못된 줄은 건너뛰고 카운트, 예외 전파 0."""
    lines = [
        json.dumps({"text_id": "a", "text": "첫 문장", "type": "q"}, ensure_ascii=False),
        "{broken json",
        json.dumps({"text": "id 없음"}, ensure_ascii=False),
        json.dumps({"text_id": "b", "text": "   "}, ensure_ascii=False),
        json.dumps({"text_id": 7, "text": "숫자 id", "type": 3}, ensure_ascii=False),
        "",
        json.dumps(["list"]),
        json.dumps({"text_id": "c", "text": "끝"}, ensure_ascii=False),
    ]
    p = tmp_path / "t.jsonl"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    src = JsonlShardSource()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        items = src.read(str(p))
    assert [i.text_id for i in items] == ["a", "7", "c"]
    assert items[1].type is None and items[0].type == "q"
    assert src.skipped == 4
    assert sum(issubclass(w.category, TextParseWarning) for w in caught) == 4
    part = JsonlShardSource().read(str(p), start_line=4, max_lines=2)
    assert [i.text_id for i in part] == ["7"]
