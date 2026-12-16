'길이 구간 표시·화자 단위 부족분 (LLD §6-2).'

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from lib.config import LengthBin


@dataclass(frozen=True)
class SpeakerBinRow:
    """(화자, 구간) 집계 한 행 — agg_speaker_bin. 구간 열은 표시용이고 부족분은 화자의 행을 합쳐 계산한다."""

    bin_id: int
    pass_sec: float = 0.0
    cheap_pass_unqc_sec: float = 0.0
    planned_sec: float = 0.0


def overflow_bin_id(bins: Sequence[LengthBin]) -> int:
    """범위 밖(첫 구간 시작 미만·마지막 구간 끝 초과) 길이의 표시 id = 가장 큰 구간 id + 1."""
    return max(b.id for b in bins) + 1


def bin_of(est_sec: float, bins: Sequence[LengthBin]) -> int:
    """[lo, hi) 구간 id. 마지막 구간은 hi 포함. 범위 밖이면 `overflow_bin_id` — 버리지 않는다(None 을 돌려주지 않는다)."""
    if not bins:
        raise ValueError("구간이 비어 있다")
    last = bins[-1]
    for b in bins:
        if b.lo_sec <= est_sec < b.hi_sec:
            return b.id
    if est_sec == last.hi_sec:
        return last.id
    return overflow_bin_id(bins)


def speaker_quota_sec(target_hours_per_speaker: float) -> float:
    """화자 하나의 목표 = 시간 × 3600 (구간별로 쪼개지 않는다)."""
    return target_hours_per_speaker * 3600.0


def credit_sec(row: SpeakerBinRow) -> float:
    """pass + cheap_pass_unqc + planned."""
    return row.pass_sec + row.cheap_pass_unqc_sec + row.planned_sec


def deficit_sec(rows: Iterable[SpeakerBinRow], quota: float) -> float:
    """화자 단위 부족분 = max(0, quota − Σ_구간 credit). rows = 그 화자의 구간별 집계 행들."""
    return max(0.0, quota - sum(credit_sec(r) for r in rows))


def batch_goal_sec(deficit: float, target_audio_sec: float, min_audio_sec: float) -> float:
    """배치가 채울 추정 오디오 길이 = min(target, max(deficit, min)). 텍스트는 받은 순서대로 이 길이에 닿을 때까지 담는다."""
    return min(target_audio_sec, max(deficit, min_audio_sec))
