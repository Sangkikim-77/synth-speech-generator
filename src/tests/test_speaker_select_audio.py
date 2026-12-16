"""화자 선별 — 오디오 측정·트리밍·VAD 배치 해석·실모델 스모크 (LLD §16-4)."""

from __future__ import annotations

import os

import numpy as np
import pytest
import soundfile as sf

from lib.speaker_select import audio as A
from lib.speaker_select import vad as V

SR = 24000


def tone(f0: float, sec: float, sr: int = SR, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(sec * sr)) / sr
    return (amp * (np.sin(2 * np.pi * f0 * t) + 0.5 * np.sin(2 * np.pi * 2 * f0 * t))).astype(np.float32)


def test_load_mono_and_resample(tmp_path):
    p = tmp_path / "a.flac"
    st = np.stack([tone(200, 1.0), tone(200, 1.0)], axis=1)
    sf.write(p, st, SR)
    x, sr = A.load_mono(p)
    assert sr == SR and x.ndim == 1 and x.size == SR
    y = A.resample(x, SR, 16000)
    assert y.size == 16000
    assert A.resample(x, SR, SR) is not None


def test_clip_and_peak_run():
    x = np.zeros(1000, np.float32)
    x[:10] = 1.0
    assert A.clip_ratio(x, 0.999) == pytest.approx(0.01)
    assert A.clip_ratio(np.zeros(0), 0.999) == 0.0
    y = tone(100, 0.1) * 0.5
    y[100:110] = y.max()
    assert A.peak_run_ratio(y) >= 10 / y.size
    assert A.peak_run_ratio(np.zeros(10)) == 0.0 and A.peak_run_ratio(np.zeros(0)) == 0.0


def test_lufs_levels():
    loud, quiet = A.lufs(tone(300, 2.0, amp=0.5), SR), A.lufs(tone(300, 2.0, amp=0.05), SR)
    assert loud - quiet == pytest.approx(20.0, abs=0.5)
    assert A.lufs(tone(300, 0.1), SR) == -99.0
    assert A.lufs(np.zeros(SR, np.float32), SR) == -99.0


def test_frame_db():
    db = A.frame_db(np.concatenate([np.zeros(2400, np.float32), tone(200, 0.1)]), SR, 10)
    assert db[:10].max() < -100 and db[-5:].min() > -20
    assert A.frame_db(np.zeros(3, np.float32), SR)[0] == -120.0


def test_trim_pads_and_fades():
    x = tone(200, 2.0)
    y = A.trim(x, SR, 0.5, 1.5, 0.15, 10)
    assert y.size == int(round(1.3 * SR))
    assert abs(y[0]) < 1e-6 and abs(y[-1]) < 1e-6
    z = A.trim(x, SR, 0.05, 1.99, 0.15, 10)          # 원본 밖 패딩은 무음
    assert z.size == int(round((1.99 + 0.15 - 0.05 + 0.15) * SR))
    assert np.all(z[: int(0.1 * SR)] == 0)


@pytest.mark.parametrize("f0", [110.0, 220.0])
def test_f0_median_sine(f0):
    x = A.resample(tone(f0, 1.0), SR, 16000)
    est, vr = A.f0_median(x)
    assert est == pytest.approx(f0, rel=0.03) and vr > 0.8


def test_f0_median_mask_and_silence():
    x = A.resample(tone(150, 1.0), SR, 16000)
    est, _ = A.f0_median(x, mask_fn=lambda t: t < 0.5)
    assert est == pytest.approx(150, rel=0.03)
    assert A.f0_median(np.zeros(16000, np.float32)) == (0.0, 0.0)
    assert A.f0_median(np.zeros(100, np.float32)) == (0.0, 0.0)
    assert A.f0_median(x, mask_fn=lambda t: False) == (0.0, 0.0)


# ---------------------------------------------------------------- VAD 해석
def _probs(spans, total=5.0, fs=V.CHUNK / V.SR):
    n = int(total / fs)
    p = np.zeros(n, np.float32)
    for s, e in spans:
        p[int(s / fs): int(e / fs)] = 0.9
    return p


def test_segments_merge_and_drop():
    segs = V.segments(_probs([(0.5, 1.0), (1.05, 2.0), (3.0, 3.02)]))
    assert len(segs) == 1 and segs[0][0] == pytest.approx(0.5, abs=0.04) and segs[0][1] == pytest.approx(2.0, abs=0.04)


def test_layout_head_and_tail_burst():
    segs = [(0.1, 0.4), (0.9, 3.0), (3.2, 5.0), (5.5, 5.8)]
    lay = V.layout(segs, burst_max_sec=0.6, burst_gap_sec=0.25, head_window_sec=0.5)
    assert lay.head_burst and lay.tail_burst
    assert lay.onset == 0.9 and lay.offset == 5.0 and lay.n_segments == 2
    assert lay.max_gap == pytest.approx(0.2) and 0.9 < lay.speech_ratio <= 1.0


def test_layout_no_burst_and_empty():
    lay = V.layout([(0.3, 3.0), (3.1, 6.0)], burst_max_sec=0.6, burst_gap_sec=0.25, head_window_sec=0.5)
    assert not lay.head_burst and not lay.tail_burst and lay.onset == 0.3
    assert V.layout([], burst_max_sec=0.6, burst_gap_sec=0.25, head_window_sec=0.5) is None
    one = V.layout([(0.2, 0.4)], burst_max_sec=0.6, burst_gap_sec=0.25, head_window_sec=0.5)
    assert one.max_gap == 0.0 and not one.head_burst


# ---------------------------------------------------------------- 실모델(이미지에 있을 때만)
SILERO, DNS, GENDER = "/opt/models/silero/silero_vad.onnx", "/opt/models/dnsmos/sig_bak_ovr.onnx", "/opt/models/gender/model.safetensors"
CAMPP = "/models/hub/models--Wespeaker--wespeaker-voxceleb-campplus-LM"


@pytest.mark.skipif(not os.path.exists(SILERO), reason="silero 모델 없음(컨테이너 밖)")
def test_silero_probs_shape_range():
    p = V.SileroVAD(SILERO).probs(np.random.default_rng(0).normal(0, 0.01, 16000).astype(np.float32))
    assert p.shape == (32,) and np.all((p >= 0) & (p <= 1))


@pytest.mark.skipif(not os.path.exists(DNS), reason="DNSMOS 모델 없음")
def test_dnsmos_range_and_hops():
    from lib.speaker_select.dnsmos import DNSMOS

    x = A.resample(tone(180, 4.0), SR, 16000)
    r = DNSMOS(DNS, max_hops=1)(x)
    assert set(r) == {"sig", "bak", "ovrl"} and all(0.5 < v < 5.5 for v in r.values())
    assert DNSMOS(DNS)(np.zeros(0, np.float32)) == {"sig": 0.0, "bak": 0.0, "ovrl": 0.0}


@pytest.mark.skipif(not os.path.exists(GENDER), reason="성별 모델 없음")
def test_gender_prob_range():
    from lib.speaker_select.gender import GenderClassifier

    p = GenderClassifier(GENDER).p_female(A.resample(tone(220, 2.0), SR, 16000))
    assert 0.0 <= p <= 1.0


@pytest.mark.skipif(not os.path.isdir(CAMPP), reason="wespeaker 모델 없음(/models/hub 미마운트)")
def test_embedder_unit_norm_and_deterministic():
    from lib.speaker_select.analysis import resolve_onnx
    from lib.speaker_select.embed import WespeakerEmbedder

    m = WespeakerEmbedder(resolve_onnx(CAMPP))
    x = A.resample(tone(150, 2.0), SR, 16000)
    e1, e2 = m(x), m(x)
    assert np.linalg.norm(e1) == pytest.approx(1.0, abs=1e-4) and float(e1 @ e2) == pytest.approx(1.0, abs=1e-5)
