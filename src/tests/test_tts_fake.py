"""lib.tts.fake — KPI-TT-02 (+ 결정성·장애 주입)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from lib.audio import measure
from lib.config import AudioCfg
from lib.errors import TTSOutOfMemory
from lib.tts.base import SpeakerRef, SynthRequest
from lib.tts.fake import FakeTTSAdapter


def _fake(app_cfg, **opts):
    cfg = dataclasses.replace(app_cfg.tts, adapter="lib.tts.fake.FakeTTSAdapter", backend_options={"fake": opts})
    a = FakeTTSAdapter(cfg)
    a.load()
    return a


def _reqs(n, cap=100):
    return [SynthRequest(utt_id=10 + i, text="가나다라마바" * (i + 1), token_cap=cap) for i in range(n)]


def test_output_order_and_len(app_cfg):
    """KPI-TT-02: 결과 len·utt_id 순서 100 % 보존."""
    a = _fake(app_cfg)
    reqs = _reqs(7)
    outs = a.synthesize(a.build_prompt(SpeakerRef("s", "/x", "t")), reqs, seed=1)
    assert [o.utt_id for o in outs] == [r.utt_id for r in reqs]
    assert all(o.sample_rate == 24000 and o.error is None for o in outs)
    # 길이 = 음절 / rate + 앞뒤 무음 0.2 s
    assert len(outs[0].audio) / 24000 == pytest.approx(6 / 6.0 + 0.2, abs=1e-3)


def test_deterministic_and_fault_injection(app_cfg):
    """같은 seed → 같은 출력, 실패·OOM·상한·중간 무음 주입."""
    a = _fake(app_cfg, fail_utt_ids=[11], oom_when_k_gt=4, token_limit_utt_ids=[12], mid_silence_utt_ids=[10])
    p = a.build_prompt(SpeakerRef("s", "/x", "t"))
    o1 = a.synthesize(p, _reqs(3), seed=5)
    o2 = a.synthesize(p, _reqs(3), seed=5)
    assert np.array_equal(o1[0].audio, o2[0].audio)
    assert o1[1].error and o1[1].audio is None
    assert len(o1[2].audio) / 24000 == pytest.approx(100 / 12.5, abs=1e-3)  # 상한 길이까지 늘어남
    assert measure(o1[0].audio, 24000, AudioCfg()).max_mid_sil_ms >= 490
    with pytest.raises(TTSOutOfMemory):
        a.synthesize(p, _reqs(5), seed=5)


def test_static_batch_uses_batch_max_cap(app_cfg):
    """정적 배치(per_request_cap=False)는 서브배치 max 상한으로 생성된다 — 자기 상한 초과 가능."""
    a = _fake(app_cfg, token_limit_utt_ids=[10])
    reqs = [SynthRequest(10, "가나다", 50), SynthRequest(11, "가나다", 200)]
    outs = a.synthesize(a.build_prompt(SpeakerRef("s", "/x", "t")), reqs, seed=0)
    assert len(outs[0].audio) / 24000 == pytest.approx(200 / 12.5, abs=1e-3)
    b = _fake(app_cfg, token_limit_utt_ids=[10], per_request_cap=True)
    outs = b.synthesize(b.build_prompt(SpeakerRef("s", "/x", "t")), reqs, seed=0)
    assert len(outs[0].audio) / 24000 == pytest.approx(50 / 12.5, abs=1e-3)
    assert b.supports_per_request_cap and not a.supports_per_request_cap


def test_icl_requires_ref_text_and_info(app_cfg):
    """ICL 에서 ref_text 없으면 ValueError, x_vector_only 는 허용. info 메타 계약."""
    a = _fake(app_cfg)
    with pytest.raises(ValueError):
        a.build_prompt(SpeakerRef("s", "/x", None))
    b = FakeTTSAdapter(dataclasses.replace(app_cfg.tts, prompt_mode="x_vector_only"))
    assert b.build_prompt(SpeakerRef("s", "/x", None)) == {"speaker_id": "s"}
    info = a.info()
    assert info["backend"] == "fake" and info["prompt_mode"] == "icl" and info["adapter"].endswith("FakeTTSAdapter")
    assert a.export_prompt(SpeakerRef("s", "/x", "t"), None) is None and a.supports_n_tokens is False
    a.close()
