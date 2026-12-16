"""FLAC 쓰기·싼 측정값·앞 무음 줄이기 (LLD §6-3). `measure` 는 오디오를 수정하지 않는다(D2) — 수정하는 것은 `trim_lead_silence` 하나뿐이고 작업자가 켰을 때만 부른다."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from lib.config import AudioCfg

REQUIRED_SR = 24000  # R7
SILENT_PEAK_DBFS = -120.0
LUFS_MIN_SEC = 0.4


@dataclass(frozen=True)
class AudioMetrics:
    """발화 한 개의 싼 측정값."""

    duration_sec: float
    lead_sil_ms: int
    trail_sil_ms: int
    mid_sil_ratio: float
    max_mid_sil_ms: int
    lufs: float | None
    peak_dbfs: float
    clip_ratio: float


def _frame_silence(x: np.ndarray, hop: int, threshold_dbfs: float) -> np.ndarray:
    """프레임별 무음 여부(RMS dBFS ≤ threshold). 마지막 부분 프레임도 포함."""
    n = len(x)
    n_frames = (n + hop - 1) // hop
    padded = np.zeros(n_frames * hop, dtype=np.float64)
    padded[:n] = x
    frames = padded.reshape(n_frames, hop)
    lens = np.full(n_frames, hop, dtype=np.float64)
    lens[-1] = n - (n_frames - 1) * hop
    rms = np.sqrt((frames**2).sum(axis=1) / lens)
    with np.errstate(divide="ignore"):
        db = 20.0 * np.log10(rms)
    return db <= threshold_dbfs


def _hop(sr: int, cfg: AudioCfg) -> int:
    """프레임 길이(샘플). `measure`·`trim_lead_silence` 가 같은 프레임 격자를 쓰게 한 곳에 둔다."""
    return max(1, int(round(sr * cfg.frame_ms / 1000.0)))


def _lufs(x: np.ndarray, sr: int) -> float | None:
    """ITU-R BS.1770 통합 라우드니스. 0.4 s 미만·무음 → None."""
    if len(x) / sr < LUFS_MIN_SEC:
        return None
    import pyloudnorm  # 지연 import: 측정 경로에서만 필요

    val = float(pyloudnorm.Meter(sr).integrated_loudness(x.astype(np.float64)))
    return val if np.isfinite(val) else None


def measure(audio: np.ndarray, sr: int, cfg: AudioCfg) -> AudioMetrics:
    """앞뒤 무음·문장 중간 무음·LUFS·피크·클리핑 비율을 잰다. 입력 배열을 수정하지 않는다.

    무음 = frame_ms 프레임 RMS ≤ silence_threshold_dbfs. 전부 무음이면 lead=trail=duration, mid=0.
    중간 무음 = 첫·마지막 비무음 프레임 사이의 무음 런 중 mid_silence_min_ms 이상인 것의 합/duration,
    최장 런 = max_mid_sil_ms. Raises: ValueError(빈 오디오·sr ≤ 0·다채널).
    """
    x = np.asarray(audio)
    if sr <= 0:
        raise ValueError("sr 는 양수여야 한다")
    if x.ndim != 1:
        raise ValueError("mono 1차원 배열이어야 한다")
    n = len(x)
    if n == 0:
        raise ValueError("빈 오디오")
    x = x.astype(np.float64, copy=True)  # 원본 불변(D2)
    duration = n / sr
    dur_ms = duration * 1000.0
    hop = _hop(sr, cfg)
    silent = _frame_silence(x, hop, cfg.silence_threshold_dbfs)
    voiced = np.flatnonzero(~silent)
    absx = np.abs(x)
    peak = float(absx.max())
    peak_dbfs = 20.0 * np.log10(peak) if peak > 0 else SILENT_PEAK_DBFS
    clip_ratio = float(np.mean(absx >= cfg.clip_level))
    if voiced.size == 0:
        full = int(round(dur_ms))
        return AudioMetrics(duration, full, full, 0.0, 0, None, peak_dbfs, clip_ratio)
    first, last = int(voiced[0]), int(voiced[-1])
    lead_ms = first * hop / sr * 1000.0
    end_sample = min((last + 1) * hop, n)
    trail_ms = (n - end_sample) / sr * 1000.0
    frame_ms_exact = hop / sr * 1000.0
    runs: list[float] = []
    run = 0
    for s in silent[first : last + 1]:
        if s:
            run += 1
        elif run:
            runs.append(run * frame_ms_exact)
            run = 0
    counted = [r for r in runs if r >= cfg.mid_silence_min_ms]
    mid_ratio = (sum(counted) / dur_ms) if counted else 0.0
    max_mid = int(round(max(counted))) if counted else 0
    return AudioMetrics(
        duration_sec=duration,
        lead_sil_ms=int(round(lead_ms)),
        trail_sil_ms=int(round(trail_ms)),
        mid_sil_ratio=float(mid_ratio),
        max_mid_sil_ms=max_mid,
        lufs=_lufs(x, sr),
        peak_dbfs=float(peak_dbfs),
        clip_ratio=clip_ratio,
    )


def trim_lead_silence(audio: np.ndarray, sr: int, cfg: AudioCfg, trigger_ms: float, keep_ms: float) -> tuple[np.ndarray, int]:
    """앞 무음이 trigger_ms 를 **넘을 때만** 앞 무음을 keep_ms 로 줄인다. 돌려주는 값 = (오디오, 잘라 낸 샘플 수).

    앞 무음 = `measure` 와 같은 정의(같은 `_frame_silence`·같은 프레임 격자·같은 반올림 — 첫 비무음 프레임의 시작 ms 를 정수로 반올림한 값 `lead_sil_ms`).
    `lead_sil_ms ≤ trigger_ms`·전부 무음(비무음 프레임 없음)이면 **입력 배열을 그대로**(같은 객체, 0) 돌려준다 — 정상 소리는 비트 단위로 변하지 않고, 전부 무음인 소리는 무음 거부(R1)가 원본 그대로 판정한다.
    줄일 때는 첫 비무음 프레임 **바로 앞의 keep_ms 만** 남기고 그 앞을 버린다(말소리 시작 직전의 짧은 무음은 자연스러움을 위해 남긴다).
    자르는 위치는 프레임 경계(첫 비무음 프레임 − keep 프레임 수)라 ① 자른 뒤 말소리 구간의 프레임 분할이 원본과 같아 다시 재도 같은 프레임이 유성이 되고 ② 자른 곳은 전부 무음 프레임(RMS ≤ 임계) 안이라
    말소리는 한 샘플도 건드리지 않으며 페이드가 필요 없다(무음 구간 한가운데에서 시작할 뿐이다). keep 은 프레임 수로 반올림한다(keep_ms=300·프레임 10 ms → 정확히 300 ms).
    입력 배열을 수정하지 않는다(잘라 낸 새 배열을 돌려준다). Raises: ValueError(빈 오디오·sr ≤ 0·다채널·trigger/keep 음수).
    """
    x = np.asarray(audio)
    if sr <= 0:
        raise ValueError("sr 는 양수여야 한다")
    if x.ndim != 1:
        raise ValueError("mono 1차원 배열이어야 한다")
    if len(x) == 0:
        raise ValueError("빈 오디오")
    if trigger_ms < 0 or keep_ms < 0:
        raise ValueError("trigger_ms·keep_ms 는 0 이상이어야 한다")
    hop = _hop(sr, cfg)
    silent = _frame_silence(x.astype(np.float64), hop, cfg.silence_threshold_dbfs)
    voiced = np.flatnonzero(~silent)
    if voiced.size == 0:
        return audio, 0
    first = int(voiced[0])
    if int(round(first * hop / sr * 1000.0)) <= trigger_ms:   # measure 의 lead_sil_ms 와 같은 식
        return audio, 0
    keep_frames = min(first, int(round(keep_ms / 1000.0 * sr / hop)))
    cut = (first - keep_frames) * hop
    if cut == 0:   # keep 이 앞 무음보다 길다 — 줄일 것이 없다
        return audio, 0
    return x[cut:].copy(), cut


def duration_sec(audio: np.ndarray, sr: int) -> float:
    """샘플 수 / sr."""
    if sr <= 0:
        raise ValueError("sr 는 양수여야 한다")
    return len(audio) / sr


def write_flac(path: Path, audio: np.ndarray, sr: int) -> int:
    """PCM_16 FLAC 쓰기 후 fsync, byte 크기 반환. sr ≠ 24000 → ValueError(R7)."""
    if sr != REQUIRED_SR:
        raise ValueError(f"샘플레이트 {sr} ≠ {REQUIRED_SR} (R7)")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        sf.write(f, np.asarray(audio, dtype=np.float32), sr, format="FLAC", subtype="PCM_16")
        f.flush()
        os.fsync(f.fileno())
    return path.stat().st_size
