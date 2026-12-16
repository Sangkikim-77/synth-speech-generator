"""lib.audio — KPI-AU-01~06 (합성 신호: 사인파 + 무음)."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
import soundfile as sf

from lib.audio import duration_sec, measure, trim_lead_silence, write_flac
from lib.config import AudioCfg

SR = 24000
CFG = AudioCfg()


def tone(sec: float, amp: float = 0.1, hz: float = 220.0) -> np.ndarray:
    """사인파."""
    t = np.arange(int(round(sec * SR))) / SR
    return (amp * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def sil(sec: float) -> np.ndarray:
    """무음."""
    return np.zeros(int(round(sec * SR)), dtype=np.float32)


def test_silence_measure_accuracy():
    """KPI-AU-01: 앞 300 ms·뒤 700 ms 무음 — 오차 ≤ 10 ms. 프레임 경계가 어긋난 경우 포함."""
    for lead, trail in ((0.3, 0.7), (0.3037, 0.7011)):
        x = np.concatenate([sil(lead), tone(2.0), sil(trail)])
        m = measure(x, SR, CFG)
        assert abs(m.lead_sil_ms - lead * 1000) <= 10
        assert abs(m.trail_sil_ms - trail * 1000) <= 10
        assert m.duration_sec == pytest.approx(len(x) / SR)
        assert m.mid_sil_ratio == 0.0 and m.max_mid_sil_ms == 0


def test_all_silent_and_invalid_input():
    """전부 무음 → lead=trail=duration·mid=0·peak −120. 빈·다채널·sr≤0 거부."""
    m = measure(sil(1.0), SR, CFG)
    assert m.lead_sil_ms == m.trail_sil_ms == 1000 and m.mid_sil_ratio == 0 and m.peak_dbfs == -120.0
    assert m.lufs is None
    for bad, sr in ((np.zeros(0, np.float32), SR), (np.zeros((10, 2), np.float32), SR), (tone(0.1), 0)):
        with pytest.raises(ValueError):
            measure(bad, sr, CFG)


def test_lufs_reference_tone():
    """KPI-AU-02: 1 kHz 사인(피크 −20 dBFS) = −23 LUFS ±0.3 LU, 0.4 s 미만 None."""
    m = measure(tone(5.0, amp=0.1, hz=1000.0), SR, CFG)
    assert m.lufs == pytest.approx(-23.0, abs=0.3)
    assert measure(tone(0.39, hz=1000.0), SR, CFG).lufs is None


def test_peak_and_clip_ratio():
    """KPI-AU-03: 피크·클리핑 비율 해석해와 일치(1e-6)."""
    x = np.full(1000, 0.25, dtype=np.float32)
    x[:10] = 1.0
    x[10:15] = -0.9995
    m = measure(x, SR, CFG)
    assert m.peak_dbfs == pytest.approx(0.0, abs=1e-6)
    assert m.clip_ratio == pytest.approx(15 / 1000, abs=1e-6)
    y = np.full(1000, 0.5, dtype=np.float32)
    assert measure(y, SR, CFG).peak_dbfs == pytest.approx(20 * np.log10(0.5), abs=1e-6)
    assert measure(y, SR, CFG).clip_ratio == 0.0


def test_measure_does_not_mutate():
    """KPI-AU-04: 입력 배열 해시 불변."""
    x = np.concatenate([sil(0.2), tone(1.0, amp=1.2), sil(0.2)])
    h = hashlib.sha256(x.tobytes()).hexdigest()
    measure(x, SR, CFG)
    assert hashlib.sha256(x.tobytes()).hexdigest() == h


def test_write_flac_rejects_other_sr(tmp_path):
    """KPI-AU-05: 24 kHz 외 거부, 24 kHz 는 PCM_16 FLAC 로 쓰고 크기 반환."""
    with pytest.raises(ValueError):
        write_flac(tmp_path / "a.flac", tone(0.5), 16000)
    n = write_flac(tmp_path / "sub" / "b.flac", tone(0.5), SR)
    info = sf.info(str(tmp_path / "sub" / "b.flac"))
    assert n > 0 and info.samplerate == SR and info.subtype == "PCM_16" and info.format == "FLAC"


def test_mid_silence_measure():
    """KPI-AU-06: 내부 무음 400·800 ms — max 오차 ≤ 10 ms, ratio 오차 ≤ 0.01, 150 ms 미만 런 무시."""
    x = np.concatenate([sil(0.1), tone(1.0), sil(0.4), tone(1.0), sil(0.8), tone(1.0), sil(0.1),
                        tone(0.5), sil(0.1), tone(0.5), sil(0.1)])
    # 마지막 두 0.1 s 내부 런은 150 ms 미만 → 무시
    m = measure(x, SR, CFG)
    dur = len(x) / SR
    assert abs(m.max_mid_sil_ms - 800) <= 10
    assert abs(m.mid_sil_ratio - (0.4 + 0.8) / dur) <= 0.01
    assert abs(m.lead_sil_ms - 100) <= 10 and abs(m.trail_sil_ms - 100) <= 10


def test_duration_sec():
    """샘플 수 / sr."""
    assert duration_sec(np.zeros(48000), SR) == 2.0
    with pytest.raises(ValueError):
        duration_sec(np.zeros(1), 0)


# ---------------------------------------------------------------- 앞 무음 줄이기 (KPI-AU-07, LLD §6-3)

HOP = int(round(SR * CFG.frame_ms / 1000))   # 240 샘플 = 10 ms 프레임


def quiet(sec: float, dbfs: float = -80.0, seed: int = 0) -> np.ndarray:
    """운영"""

    rng = np.random.default_rng(seed)
    return (10 ** (dbfs / 20) * np.sqrt(2) * rng.standard_normal(int(round(sec * SR)))).astype(np.float32) * 0.7


def lead_case(lead_sec: float, body: float = 2.0, trail: float = 0.1) -> np.ndarray:
    """앞 무음(저잡음) + 사인 + 뒤 무음."""
    return np.concatenate([quiet(lead_sec), tone(body), sil(trail)])


def test_trim_long_lead_to_keep_and_speech_bit_identical():
    """KPI-AU-07: 앞 무음 1.2 s → 300 ms. 말소리·뒤 무음 구간은 원본과 비트 동일, 잘라 낸 길이는 정확히 900 ms, 다시 재면 lead = 300."""
    x = lead_case(1.2)
    out, cut = trim_lead_silence(x, SR, CFG, 1000, 300)
    assert cut == int(0.9 * SR) and len(out) == len(x) - cut and out.dtype == x.dtype
    assert np.array_equal(out[int(0.3 * SR):], x[int(1.2 * SR):])           # 말소리 시작 이후 전부 비트 동일
    assert np.array_equal(out[:int(0.3 * SR)], x[int(0.9 * SR):int(1.2 * SR)])   # 남긴 300 ms = 말소리 바로 앞 무음 그대로
    m0, m1 = measure(x, SR, CFG), measure(out, SR, CFG)
    assert (m0.lead_sil_ms, m1.lead_sil_ms) == (1200, 300)
    assert m1.duration_sec == pytest.approx(m0.duration_sec - 0.9) and m1.trail_sil_ms == m0.trail_sil_ms
    assert (m1.mid_sil_ratio * m1.duration_sec, m1.max_mid_sil_ms) == (m0.mid_sil_ratio * m0.duration_sec, m0.max_mid_sil_ms) == (0.0, 0)
    assert m1.peak_dbfs == m0.peak_dbfs and m1.clip_ratio == m0.clip_ratio
    assert m1.lufs == pytest.approx(m0.lufs, abs=0.05)   # 무음은 절대 게이트(−70 LUFS) 아래라 통합 라우드니스가 같다


def test_trim_cut_not_on_frame_boundary_of_speech_start():
    """말소리가 프레임 경계 안쪽에서 시작(앞 무음 1.2037 s)해도 말소리 프레임부터 비트 동일하게 남고, 잘림이 없다(첫 유성 프레임의 시작 이후 전부 보존)."""
    x = lead_case(1.2037)
    out, cut = trim_lead_silence(x, SR, CFG, 1000, 300)
    first_voiced = (len(quiet(1.2037)) // HOP) * HOP            # 사인이 시작하는 프레임의 시작 샘플
    assert cut == first_voiced - int(0.3 * SR) and cut % HOP == 0
    assert np.array_equal(out[int(0.3 * SR):], x[first_voiced:])
    assert measure(out, SR, CFG).lead_sil_ms == 300
    assert int(np.flatnonzero(np.abs(out) > 0.01)[0]) == int(np.flatnonzero(np.abs(x) > 0.01)[0]) - cut   # 사인의 첫 큰 샘플은 그대로 남아 있다(자른 만큼만 앞당겨진다)


def test_trim_keeps_breath_below_onset():
    """발화 앞의 작은 숨소리(−45 dBFS — 임계 −50 보다 커서 유성 프레임)는 무음이 아니다 — 줄인 뒤에도 전부 남는다(말소리 일부 잘림 0)."""
    breath = quiet(0.2, dbfs=-45.0, seed=3)
    x = np.concatenate([quiet(1.5), breath, tone(1.0), sil(0.1)])
    first_voiced = int(1.5 * SR)
    assert measure(x, SR, CFG).lead_sil_ms == 1500          # 숨소리부터 유성이다
    out, cut = trim_lead_silence(x, SR, CFG, 1000, 300)
    assert cut == first_voiced - int(0.3 * SR)
    assert np.array_equal(out[int(0.3 * SR):], x[first_voiced:])


@pytest.mark.parametrize("lead", [0.0, 0.14, 0.5, 0.999, 1.0])
def test_trim_normal_signal_untouched_same_object(lead):
    """앞 무음 ≤ trigger(경계 1000 ms 포함 — 「넘을 때만」)면 같은 객체·0 샘플 — 정상 소리는 비트 단위로 변하지 않는다."""
    x = lead_case(lead)
    out, cut = trim_lead_silence(x, SR, CFG, 1000, 300)
    assert out is x and cut == 0


def test_trim_just_above_trigger_trims():
    """1010 ms(trigger 1000 ms 를 넘음)는 줄인다 — 경계 바로 위."""
    x = lead_case(1.01)
    out, cut = trim_lead_silence(x, SR, CFG, 1000, 300)
    assert cut == int(0.71 * SR) and measure(out, SR, CFG).lead_sil_ms == 300


def test_trim_all_silent_or_empty_edges():
    """전부 무음이면 그대로(무음 거부 R1 이 원본을 판정) · 빈 소리·다채널·sr ≤ 0·음수 인자는 ValueError."""
    z = quiet(3.0)
    out, cut = trim_lead_silence(z, SR, CFG, 1000, 300)
    assert out is z and cut == 0
    for bad in (np.zeros(0, np.float32), np.zeros((2, 100), np.float32)):
        with pytest.raises(ValueError):
            trim_lead_silence(bad, SR, CFG, 1000, 300)
    with pytest.raises(ValueError):
        trim_lead_silence(z, 0, CFG, 1000, 300)
    for t, k in ((-1, 300), (1000, -1)):
        with pytest.raises(ValueError):
            trim_lead_silence(lead_case(1.2), SR, CFG, t, k)


def test_trim_keep_zero_and_keep_longer_than_lead():
    """keep=0 이면 말소리 프레임부터 시작(lead 0). keep 이 앞 무음보다 길면 줄일 것이 없어 그대로."""
    x = lead_case(1.2)
    out, cut = trim_lead_silence(x, SR, CFG, 1000, 0)
    assert cut == int(1.2 * SR) and measure(out, SR, CFG).lead_sil_ms == 0
    out2, cut2 = trim_lead_silence(x, SR, CFG, 500, 5000)
    assert out2 is x and cut2 == 0


def test_trim_keeps_mid_silence_and_trail_and_does_not_mutate():
    """중간 무음(800 ms)·뒤 무음 지표는 줄이기 전후 같다. 입력 배열은 바뀌지 않는다(해시 불변). float64 도 dtype 이 보존된다."""
    x = np.concatenate([quiet(1.3), tone(1.0), sil(0.8), tone(1.0), sil(0.4)])
    h = hashlib.sha256(x.tobytes()).hexdigest()
    out, cut = trim_lead_silence(x, SR, CFG, 1000, 300)
    assert hashlib.sha256(x.tobytes()).hexdigest() == h and cut > 0
    m0, m1 = measure(x, SR, CFG), measure(out, SR, CFG)
    assert (m1.max_mid_sil_ms, m1.trail_sil_ms) == (m0.max_mid_sil_ms, m0.trail_sil_ms) == (800, 400)
    assert m1.mid_sil_ratio * m1.duration_sec == pytest.approx(m0.mid_sil_ratio * m0.duration_sec)
    out64, cut64 = trim_lead_silence(x.astype(np.float64), SR, CFG, 1000, 300)
    assert out64.dtype == np.float64 and cut64 == cut
