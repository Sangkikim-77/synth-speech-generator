'전화(좁은 대역) 음질 지표'

from __future__ import annotations

import numpy as np

N_FFT, HOP = 1024, 256


def power_spectrogram(y: np.ndarray) -> np.ndarray:
    """[주파수 bin, 프레임] 전력. librosa.stft(center=True, pad_mode='constant', window='hann') 와 같은 틀."""
    x = np.pad(y.astype(np.float64), N_FFT // 2)
    n = 1 + (x.size - N_FFT) // HOP
    if n <= 0:
        return np.zeros((N_FFT // 2 + 1, 0))
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)       # 주기적 hann
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
    return (np.abs(np.fft.rfft(x[idx] * win, axis=1)) ** 2).T


def band_metrics(y: np.ndarray, sr: int) -> dict:
    S = power_spectrogram(y)
    if S.shape[1] == 0:
        return {"hi_minus_mid_db": None, "drop_3k_vs_4k_db": None}
    fr = np.linspace(0, sr / 2, S.shape[0])
    e = S.sum(axis=0)
    sp = S[:, e > np.percentile(e, 50)].mean(axis=1) if np.any(e > np.percentile(e, 50)) else S.mean(axis=1)

    def band(lo, hi):
        m = (fr >= lo) & (fr < hi)
        return float(sp[m].mean()) if m.any() else 0.0

    mid, hi = band(1000, 3000), band(4500, 7500)
    edge = band(3000, 3400) / (band(4000, 4400) + 1e-20)
    return {"hi_minus_mid_db": round(float(10 * np.log10(hi / mid + 1e-20)), 1) if mid > 0 else None,
            "drop_3k_vs_4k_db": round(float(10 * np.log10(edge + 1e-20)), 1)}


def is_phone_like(m: dict, thr: float) -> bool:
    v = m.get("hi_minus_mid_db")
    return v is not None and v < thr
