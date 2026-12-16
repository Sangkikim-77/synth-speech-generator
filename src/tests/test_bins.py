"""lib.bins — KPI-BN-01~03 (R14 철회판: 구간은 표시, 부족분은 화자 단위)."""

from __future__ import annotations

import pytest

from lib.bins import SpeakerBinRow, batch_goal_sec, bin_of, credit_sec, deficit_sec, overflow_bin_id, speaker_quota_sec


def test_bin_of_boundaries(app_cfg):
    """KPI-BN-01: [lo, hi), 마지막 구간 hi 포함. 범위 밖은 표시값(마지막 id + 1)이지 None 이 아니다."""
    bins = app_cfg.planner.length_bins  # 0-2, 2-5, 5-10, 10-15, 15-20
    out = overflow_bin_id(bins)
    assert out == 5
    cases = {0.0: 0, 1.999: 0, 2.0: 1, 4.9999: 1, 5.0: 2, 10.0: 3, 15.0: 4, 19.99: 4, 20.0: 4,
             20.0001: out, -0.1: out, 100.0: out}
    for sec, want in cases.items():
        assert bin_of(sec, bins) == want, sec
    with pytest.raises(ValueError):
        bin_of(1.0, [])


def test_out_of_range_is_tagged_not_dropped(app_cfg):
    """KPI-BN-01: 어떤 길이도 표시 없이 빠지지 않는다 — 극단 값(0·음수·매우 큼·inf)까지 전부 정수 id."""
    bins = app_cfg.planner.length_bins
    for sec in (0.0, 1e-9, 20.0, 20.0000001, 299.0, 1e9, float("inf"), -5.0):
        got = bin_of(sec, bins)
        assert isinstance(got, int) and got is not None
        assert got in {b.id for b in bins} | {overflow_bin_id(bins)}
    # id 가 연속이 아니어도 마지막(최대) id + 1
    from lib.config import LengthBin
    odd = (LengthBin(3, 0.0, 1.0), LengthBin(7, 1.0, 2.0))
    assert bin_of(5.0, odd) == overflow_bin_id(odd) == 8


def test_speaker_quota_equals_target():
    """KPI-BN-02(대체): 화자 quota = 목표시간 × 3600 하나(구간별로 쪼개지 않는다), 오차 ≤ 1e-6 s."""
    assert abs(speaker_quota_sec(100.0) - 360_000.0) <= 1e-6
    assert speaker_quota_sec(0.05) == pytest.approx(180.0)


def test_deficit_formula():
    """KPI-BN-03: 부족분 = **화자별** quota − Σ_구간 (pass + cheap_unqc + planned), 음수 → 0."""
    quota = 1000.0
    rows = [SpeakerBinRow(0, pass_sec=300, cheap_pass_unqc_sec=200, planned_sec=100),
            SpeakerBinRow(1, pass_sec=50, planned_sec=50), SpeakerBinRow(5, cheap_pass_unqc_sec=100)]
    assert credit_sec(rows[0]) == 600
    assert deficit_sec(rows, quota) == 1000 - 600 - 100 - 100       # 구간이 달라도 한 화자의 합으로 계산
    assert deficit_sec([SpeakerBinRow(0, pass_sec=2000)], quota) == 0.0
    assert deficit_sec([], quota) == quota


def test_batch_goal_sec():
    """배치가 채울 길이 = min(target, max(deficit, min)) — 부족분이 크면 target, 작으면 min."""
    assert batch_goal_sec(10_000, 400, 60) == 400
    assert batch_goal_sec(10, 400, 60) == 60
    assert batch_goal_sec(200, 400, 60) == 200
