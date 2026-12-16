"""싼 점수·토큰 상한·CER (LLD §6-4). 판정은 저장하지 않는다(D1)."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Protocol

from lib.config import AudioRejectCfg, ProvisionalThresholds
from lib.failures import ERR_RUNAWAY, ERR_SILENT, ERR_TRUNCATED


class UttScores(Protocol):
    """cheap_pass 가 읽는 발화 측정값(속성만 있으면 된다)."""

    syl_per_sec: float
    hit_token_limit: bool
    lead_sil_ms: int
    trail_sil_ms: int
    mid_sil_ratio: float
    max_mid_sil_ms: int
    clip_ratio: float


def syl_per_sec(n_syllables: int, duration_sec: float) -> float:
    """음절/초. duration ≤ 0 → ValueError."""
    if duration_sec <= 0:
        raise ValueError("duration_sec 는 양수여야 한다")
    return n_syllables / duration_sec


def length_ratio(duration_sec: float, est_sec: float) -> float:
    """실제 길이 / 텍스트 기반 추정 길이(늘어짐 1차 지표). est ≤ 0 → ValueError."""
    if est_sec <= 0:
        raise ValueError("est_sec 는 양수여야 한다")
    return duration_sec / est_sec


def token_cap(est_sec: float, stretch: float, min_sec: float, codec_rate_hz: float) -> int:
    """ceil(max(est_sec × stretch, min_sec) × codec_rate_hz) — 텍스트 길이 기반 생성 상한.

    라이브러리 기본 2048(≈164 s) 대신 쓴다: 무한 생성을 끊어 GPU 시간 낭비를 막는다.
    """
    if codec_rate_hz <= 0 or stretch <= 0:
        raise ValueError("codec_rate_hz·stretch 는 양수여야 한다")
    # 부동소수 오차로 정수 경계가 한 칸 올라가지 않게 1e-9 여유를 둔다.
    return math.ceil(max(est_sec * stretch, min_sec) * codec_rate_hz - 1e-9)


def hit_token_limit(
    n_tokens: int | None,
    duration_sec: float,
    token_cap: int,
    codec_rate_hz: float,
    eps_sec: float = 0.25,
) -> bool:
    """발화 자기 상한 도달 여부. n_tokens 있으면 n_tokens ≥ cap, 없으면 duration ≥ cap/rate − eps."""
    if n_tokens is not None:
        return n_tokens >= token_cap
    return duration_sec >= token_cap / codec_rate_hz - eps_sec


def cheap_pass(u: UttScores, th: ProvisionalThresholds) -> bool:
    """syl/s 범위·토큰 상한·앞뒤/중간 무음·클리핑의 잠정 합격 여부(저장하지 않는다)."""
    lo, hi = th.syl_per_sec
    return (
        lo <= u.syl_per_sec <= hi
        and not (th.reject_token_limit and u.hit_token_limit)
        and u.lead_sil_ms <= th.max_lead_silence_ms
        and u.trail_sil_ms <= th.max_trail_silence_ms
        and u.mid_sil_ratio <= th.max_mid_sil_ratio
        and u.max_mid_sil_ms <= th.max_mid_sil_ms
        and u.clip_ratio <= th.max_clip_ratio
    )


def no_voiced_frame(duration_sec: float, lead_sil_ms: int) -> bool:
    """유성 프레임이 하나도 없는가 — `lib.audio.measure` 는 전부 무음이면 lead = trail = round(길이 ms) 를 준다.

    DB 에 저장된 값(duration_sec FLOAT·lead_sil_ms SMALLINT)으로도 같은 답이 나오게 1 ms 를 봐 준다(float32 반올림).
    유성이면 lead 는 마지막 프레임 시작 이하라, 이 식이 참이 되려면 유성 부분이 끝의 1.5 ms 안에만 있어야 한다(사실상 무음).
    """
    return lead_sil_ms >= round(duration_sec * 1000.0) - 1


def reject_reason(duration_sec: float | None, est_sec: float | None, peak_dbfs: float | None, lead_sil_ms: int | None,
                  trail_sil_ms: int | None, hit_limit: bool | None, rj: AudioRejectCfg) -> str | None:
    """합성은 됐지만 쓸 수 없는 소리인가 — 걸리면 에러 문자열(머리 = `lib.failures.ERR_*` → 분류), 아니면 None (LLD §7-3a).

    R1 무음(silent_audio): 유성 프레임 없음 또는 peak_dbfs < silent_peak_dbfs
    R2 잘림(truncated_audio): duration < min_duration_sec 또는 duration ÷ est_sec < min_est_ratio
    R3 상한 폭주(runaway_tail): hit_limit 이고 trail_sil_ms > runaway_trail_ms
    여럿이 걸리면 앞의 것 하나(R1 → R2 → R3). 값이 None 이면 그 값을 쓰는 판정은 하지 않는다(판정할 근거가 없다 — 통과).
    작업자(측정 직후)와 `scripts.mark_bad_audio`(DB 저장값)가 **같은 함수**를 쓴다.
    """
    d = duration_sec
    if d is not None and lead_sil_ms is not None and no_voiced_frame(d, lead_sil_ms):
        pk = "?" if peak_dbfs is None else f"{peak_dbfs:.1f}"
        return f"{ERR_SILENT}: no voiced frame (duration {d:.2f}s, peak {pk} dBFS)"
    if peak_dbfs is not None and peak_dbfs < rj.silent_peak_dbfs:
        return f"{ERR_SILENT}: peak {peak_dbfs:.1f} dBFS < {rj.silent_peak_dbfs:.1f}"
    if d is not None and d < rj.min_duration_sec:
        return f"{ERR_TRUNCATED}: duration {d:.2f}s < {rj.min_duration_sec:.2f}s"
    if d is not None and est_sec is not None and est_sec > 0 and d / est_sec < rj.min_est_ratio:
        return f"{ERR_TRUNCATED}: duration {d:.2f}s / est {est_sec:.2f}s = {d / est_sec:.2f} < {rj.min_est_ratio:.2f}"
    if hit_limit and trail_sil_ms is not None and trail_sil_ms > rj.runaway_trail_ms:
        return f"{ERR_RUNAWAY}: token cap hit, trail silence {int(trail_sil_ms)}ms > {rj.runaway_trail_ms}ms"
    return None


def full_pass(
    cheap_ok: bool, cer: float | None, spk_sim: float | None, th: ProvisionalThresholds
) -> bool:
    """검사 후 잠정 합격 — 검사값이 없으면 False."""
    if not cheap_ok or cer is None or spk_sim is None:
        return False
    return cer <= th.max_cer and spk_sim >= th.min_spk_sim


def _edit_distance(a: str, b: str) -> int:
    """문자 단위 Levenshtein 거리."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(ref: str, hyp: str, normalize: Callable[[str], str]) -> float:
    """문자 편집거리 / len(ref) (정규화 후). 정규화 결과 ref 가 비면 ValueError."""
    r, h = normalize(ref), normalize(hyp)
    if not r:
        raise ValueError("정규화 후 참조가 비었다")
    return _edit_distance(r, h) / len(r)
