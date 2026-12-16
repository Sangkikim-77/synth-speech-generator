"""lib.scoring — KPI-SC-01·02·04 (+ cheap/full pass)."""

from __future__ import annotations

import math
import random
from types import SimpleNamespace

import pytest

from lib.config import ProvisionalThresholds
from lib.scoring import cer, cheap_pass, full_pass, hit_token_limit, length_ratio, syl_per_sec, token_cap
from lib.seeds import sub_batch_seed

RATE = 12.5


def test_token_cap_formula():
    """KPI-SC-04: ceil(max(est×stretch, min)×12.5) 픽스처 100 % 일치, 기본 2048 미사용."""
    fixture = [  # (est_sec, stretch, min_sec, 기대값 — 손계산)
        (0.5, 2.0, 3.0, 38),    # max(1.0, 3.0)=3.0 → 37.5 → 38
        (1.5, 2.0, 3.0, 38),    # 3.0 → 38
        (2.0, 2.0, 3.0, 50),    # 4.0 → 50
        (4.4, 2.0, 3.0, 110),   # 8.8 → 110
        (10.0, 2.0, 3.0, 250),  # 20 → 250
        (17.3, 2.0, 3.0, 433),  # 34.6 → 432.5 → 433
        (20.0, 2.0, 3.0, 500),
        (7.0, 1.5, 3.0, 132),   # 10.5 → 131.25 → 132
    ]
    for est, st, mn, want in fixture:
        assert token_cap(est, st, mn, RATE) == want, est
        assert token_cap(est, st, mn, RATE) != 2048
    with pytest.raises(ValueError):
        token_cap(1, 2, 3, 0)


def test_hit_token_limit_both_paths():
    """KPI-SC-01: n_tokens 경로와 길이 대체식 경로 — recall·precision 100 %."""
    cap = 100  # = 8 s
    cases = [  # (n_tokens, duration, 기대)
        (100, 1.0, True), (120, 1.0, True), (99, 9.0, False),  # n_tokens 가 있으면 그것만 본다
        (None, 8.0, True), (None, 7.76, True), (None, 7.74, False), (None, 3.0, False),
    ]
    for n, d, want in cases:
        assert hit_token_limit(n, d, cap, RATE) is want, (n, d)


def test_hit_own_cap_under_batch_max():
    """KPI-SC-01: 정적 배치 max 상한(200 = 16 s)으로 생성돼 자기 상한(50 = 4 s)을 넘긴 발화도 잡는다."""
    own, batch_max = 50, 200
    assert hit_token_limit(None, 9.0, own, RATE) is True       # 자기 상한 기준으로 판정
    assert hit_token_limit(None, 9.0, batch_max, RATE) is False  # 배치 상한으로 보면 놓친다
    assert hit_token_limit(None, 3.0, own, RATE) is False


def _ref_levenshtein(a: str, b: str) -> int:
    """참조 구현: 전체 DP 행렬(검증 대상과 다른 구현)."""
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        d[i][0] = i
    for j in range(len(b) + 1):
        d[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
    return d[-1][-1]


def test_cer_fixture():
    """KPI-SC-02: 픽스처 30쌍 참조 구현과 1e-9 일치."""
    rng = random.Random(7)
    alphabet = "가나다라마바사아 abc"
    ident = lambda s: s  # noqa: E731
    pairs = [("안녕하세요", "안녕하세요"), ("안녕하세요", "안녕하새요"), ("abc", ""), ("가나다", "가나다라마")]
    while len(pairs) < 30:
        r = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 15)))
        h = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 15)))
        pairs.append((r, h))
    for r, h in pairs:
        assert abs(cer(r, h, ident) - _ref_levenshtein(r, h) / len(r)) <= 1e-9
    assert cer("가 나", "가나", lambda s: s.replace(" ", "")) == 0.0
    with pytest.raises(ValueError):
        cer(" ", "a", lambda s: s.strip())


def test_cheap_and_full_pass():
    """잠정 합격: 각 조건 하나씩 어기면 False."""
    th = ProvisionalThresholds()
    good = dict(syl_per_sec=6.0, hit_token_limit=False, lead_sil_ms=100, trail_sil_ms=200, mid_sil_ratio=0.05,
                max_mid_sil_ms=300, clip_ratio=0.0)
    assert cheap_pass(SimpleNamespace(**good), th)
    for k, v in (("syl_per_sec", 2.0), ("syl_per_sec", 10.0), ("hit_token_limit", True), ("lead_sil_ms", 1001),
                 ("trail_sil_ms", 1501), ("mid_sil_ratio", 0.31), ("max_mid_sil_ms", 1501), ("clip_ratio", 0.01)):
        assert not cheap_pass(SimpleNamespace(**{**good, k: v}), th), k
    assert full_pass(True, 0.05, 0.7, th)
    assert not full_pass(True, None, 0.7, th) and not full_pass(False, 0.0, 1.0, th)
    assert not full_pass(True, 0.2, 0.7, th) and not full_pass(True, 0.05, 0.5, th)


def test_simple_ratios_and_seed():
    """syl/s·길이 비율 경계, seed 는 63bit 이내·결정적."""
    assert syl_per_sec(12, 2.0) == 6.0
    assert length_ratio(3.0, 2.0) == 1.5
    for f, args in ((syl_per_sec, (1, 0)), (length_ratio, (1, 0))):
        with pytest.raises(ValueError):
            f(*args)
    s = sub_batch_seed(20260930, 5, 2)
    assert s == sub_batch_seed(20260930, 5, 2) and 0 <= s < 2**63 and s != sub_batch_seed(20260930, 5, 3)
    assert math.log2(s + 1) <= 60
