"""오디오 측정·트리밍 (CPU, numpy/scipy).

공용 lib/audio.py 와 일부 기능(클리핑·LUFS)이 겹친다 — 동시 구현 충돌을 피하려고 이 패키지에 두고
통합은 계획서 §통합에서 한다.
"""

from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np
import pyloudnorm
import soundfile as sf
from scipy.signal import resample_poly

EPS = 1e-10


def load_mono(path: str | Path) -> tuple[np.ndarray, int]:
    """파일을 float32 모노로 읽는다(원본 무수정)."""
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return x.mean(axis=1).astype(np.float32), int(sr)


def resample(x: np.ndarray, sr: int, target: int) -> np.ndarray:
    """정수비 폴리페이즈 리샘플."""
    if sr == target:
        return x.astype(np.float32, copy=False)
    g = gcd(sr, target)
    return resample_poly(x, target // g, sr // g).astype(np.float32)


def clip_ratio(x: np.ndarray, level: float) -> float:
    """|x| ≥ level 인 샘플 비율."""
    if x.size == 0:
        return 0.0
    return float(np.mean(np.abs(x) >= level))


def peak_run_ratio(x: np.ndarray, rel: float = 0.999, min_run: int = 3) -> float:
    """최대 절대값의 rel 배 이상이 min_run 샘플 이상 연속된 구간의 샘플 비율(정규화 후 잘린 파형 탐지)."""
    if x.size == 0:
        return 0.0
    a = np.abs(x)
    peak = float(a.max())
    if peak <= EPS:
        return 0.0
    hot = a >= peak * rel
    # 연속 run 길이
    d = np.diff(np.concatenate(([0], hot.view(np.int8), [0])))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    runs = ends - starts
    return float(runs[runs >= min_run].sum() / x.size)


def lufs(x: np.ndarray, sr: int) -> float:
    """ITU-R BS.1770 통합 음량(LUFS). 너무 짧거나 무음이면 -inf → -99 로 돌린다."""
    if x.size < int(0.5 * sr):
        return -99.0
    v = pyloudnorm.Meter(sr).integrated_loudness(x.astype(np.float64))
    return float(v) if np.isfinite(v) else -99.0


def frame_db(x: np.ndarray, sr: int, frame_ms: float = 10.0) -> np.ndarray:
    """프레임 RMS(dBFS)."""
    n = max(1, int(sr * frame_ms / 1000))
    m = x.size // n
    if m == 0:
        return np.array([-120.0])
    fr = x[: m * n].reshape(m, n)
    return 20 * np.log10(np.sqrt(np.mean(fr * fr, axis=1)) + EPS)


def trim(x: np.ndarray, sr: int, start_sec: float, end_sec: float, pad_sec: float,
         fade_ms: float = 10.0) -> np.ndarray:
    """[start-pad, end+pad] 로 잘라 양끝 fade 를 준다. 패딩이 원본 밖이면 무음으로 채운다."""
    s = int(round((start_sec - pad_sec) * sr))
    e = int(round((end_sec + pad_sec) * sr))
    lead = max(0, -s)
    tail = max(0, e - x.size)
    y = x[max(0, s): min(x.size, e)].astype(np.float32).copy()
    nf = min(int(sr * fade_ms / 1000), y.size // 2)
    if nf > 0:
        ramp = np.linspace(0.0, 1.0, nf, dtype=np.float32)
        y[:nf] *= ramp
        y[-nf:] *= ramp[::-1]
    if lead or tail:
        y = np.concatenate([np.zeros(lead, np.float32), y, np.zeros(tail, np.float32)])
    return y


def f0_median(x16: np.ndarray, mask_fn=None, sr: int = 16000, fmin: float = 60.0,
              fmax: float = 400.0, thr: float = 0.15, hop_ms: float = 10.0) -> tuple[float, float]:
    """YIN(CMND) 기반 F0 중앙값(Hz)과 유성 프레임 비율. 유성 프레임이 없으면 (0, 0).

    mask_fn(t_sec) → bool 이 주어지면 그 시각(프레임 중앙)이 True 인 프레임만 본다(VAD 발화 구간).
    """
    w = int(sr / fmin) + 2                      # 적분 창 = 최장 주기 이상
    tau_min, tau_max = int(sr / fmax), min(int(sr / fmin), w - 1)
    hop = int(sr * hop_ms / 1000)
    n_fr = (x16.size - 2 * w) // hop + 1
    if n_fr <= 0:
        return 0.0, 0.0
    idx = np.arange(2 * w)[None, :] + hop * np.arange(n_fr)[:, None]
    fr = x16[idx].astype(np.float64)
    fr -= fr.mean(axis=1, keepdims=True)
    energy = np.sum(fr[:, :w] ** 2, axis=1)
    keep = energy > 1e-6 * w
    if mask_fn is not None:
        centers = (hop * np.arange(n_fr) + w) / sr
        keep &= np.array([bool(mask_fn(c)) for c in centers])
    fr = fr[keep]
    if fr.shape[0] == 0:
        return 0.0, 0.0
    nfft = 1 << int(np.ceil(np.log2(3 * w)))
    a = np.fft.rfft(fr[:, :w], nfft)
    b = np.fft.rfft(fr, nfft)
    r = np.fft.irfft(np.conj(a) * b, nfft)[:, :w]          # r(τ) = Σ_j f[j] f[j+τ], j<w
    c = np.cumsum(fr ** 2, axis=1)
    e0 = c[:, w - 1][:, None]
    taus = np.arange(w)
    et = c[:, taus + w - 1] - np.concatenate([np.zeros((fr.shape[0], 1)), c[:, : w - 1]], axis=1)
    d = np.maximum(e0 + et - 2 * r, 0.0)
    d[:, 0] = 0.0
    cs = np.cumsum(d[:, 1:], axis=1)
    cmnd = np.ones_like(d)
    cmnd[:, 1:] = d[:, 1:] * taus[1:] / np.maximum(cs, EPS)
    seg = cmnd[:, tau_min: tau_max + 1]
    below = seg < thr
    has = below.any(axis=1)
    first = np.argmax(below, axis=1)[has]
    if first.size == 0:
        return 0.0, 0.0
    # 첫 임계 하회 지점 뒤 짧은 창에서 국소 최솟값으로 보정(YIN step 4 의 벡터화 근사)
    win = np.minimum(first[:, None] + np.arange(20)[None, :], seg.shape[1] - 1)
    t = win[np.arange(first.size), np.argmin(seg[has][np.arange(first.size)[:, None], win], axis=1)]
    f0s = sr / (t + tau_min)
    return float(np.median(f0s)), float(first.size / fr.shape[0])
