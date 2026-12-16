"""lib.tts.qwen3 — 호출 형태를 가짜 qwen_tts·torch 모듈로 검증(GPU 없이). 실모델 스모크는 [G]."""

from __future__ import annotations

import dataclasses
import os
import sys
import types

import numpy as np
import pytest

from lib.errors import TTSError, TTSLoadError, TTSOutOfMemory
from lib.tts.base import SpeakerRef, SynthRequest
from lib.tts.qwen3 import Qwen3VoiceCloneAdapter, is_cuda_oom, resolve_hf_snapshot


class _Wav:
    """torch 텐서 흉내(detach/float/cpu/numpy)."""

    def __init__(self, arr):
        self.arr = arr

    def detach(self):
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.arr


class _Model:
    calls: list = []
    fail: Exception | None = None
    load_fail: Exception | None = None

    @classmethod
    def from_pretrained(cls, path, **kw):
        if cls.load_fail is not None:
            raise cls.load_fail
        cls.calls.append(("from_pretrained", path, kw))
        return cls()

    def create_voice_clone_prompt(self, **kw):
        self.calls.append(("prompt", kw))
        return ["PROMPT"]

    def generate_voice_clone(self, **kw):
        self.calls.append(("generate", kw))
        if _Model.fail is not None:
            raise _Model.fail
        return [_Wav(np.full(2400 * (i + 1), 0.1, np.float32)) for i in range(len(kw["text"]))], 24000


@pytest.fixture
def stub_libs(monkeypatch):
    """sys.modules 에 가짜 torch·qwen_tts 를 넣는다."""
    torch = types.ModuleType("torch")
    torch.bfloat16 = "bf16"
    torch.seeds = []
    torch.manual_seed = lambda s: torch.seeds.append(s)
    torch.set_num_threads = lambda n: None
    qt = types.ModuleType("qwen_tts")
    qt.Qwen3TTSModel = _Model
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "qwen_tts", qt)
    _Model.calls = []
    _Model.fail = None
    _Model.load_fail = None
    yield torch
    _Model.load_fail = None


def _hf_cache(tmp_path):
    root = tmp_path / "models--Q--TTS"
    (root / "refs").mkdir(parents=True)
    (root / "snapshots" / "abc123").mkdir(parents=True)
    (root / "refs" / "main").write_text("abc123\n")
    return root


def test_resolve_hf_snapshot(tmp_path):
    """refs/main → 스냅샷, 스냅샷만 있으면 마지막, 일반 디렉토리는 그대로, 없음은 FileNotFoundError."""
    root = _hf_cache(tmp_path)
    assert resolve_hf_snapshot(str(root)).endswith("snapshots/abc123")
    (root / "refs" / "main").unlink()
    assert resolve_hf_snapshot(str(root)).endswith("snapshots/abc123")
    plain = tmp_path / "plain"
    plain.mkdir()
    assert resolve_hf_snapshot(str(plain)) == str(plain)
    with pytest.raises(FileNotFoundError):
        resolve_hf_snapshot(str(tmp_path / "none"))


def test_qwen3_adapter_call_shapes(stub_libs, tmp_path, app_cfg, monkeypatch):
    """load·build_prompt·synthesize 가 synth-flow LLD §3.3 호출 형태를 따른다(max_new_tokens=max cap)."""
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    cfg = dataclasses.replace(app_cfg.tts, model_path=str(_hf_cache(tmp_path)), prompt_mode="x_vector_only")
    a = Qwen3VoiceCloneAdapter(cfg)
    with pytest.raises(TTSError):
        a.build_prompt(SpeakerRef("s", "/r.flac", "t"))
    a.load()
    _, path, kw = _Model.calls[0]
    assert path.endswith("abc123") and kw["dtype"] == "bf16" and kw["attn_implementation"] == "sdpa"
    p = a.build_prompt(SpeakerRef("s", "/r.flac", None))
    assert p == "PROMPT" and _Model.calls[1][1]["x_vector_only_mode"] == [True]
    reqs = [SynthRequest(1, "가나다", 40), SynthRequest(2, "라마바사", 90)]
    outs = a.synthesize(p, reqs, seed=77)
    gen = _Model.calls[-1][1]
    assert gen["max_new_tokens"] == 90 and gen["voice_clone_prompt"] == ["PROMPT", "PROMPT"]
    assert gen["language"] == ["Korean", "Korean"] and gen["repetition_penalty"] == 1.05
    assert [o.utt_id for o in outs] == [1, 2] and outs[1].audio.size == 4800 and outs[0].sample_rate == 24000
    assert stub_libs.seeds == [77] and a.synthesize(p, [], 1) == []
    assert a.supports_per_request_cap is False and a.info()["backend"] == "qwen_tts"


def test_qwen3_errors(stub_libs, tmp_path, app_cfg):
    """OOM → TTSOutOfMemory, 기타 → TTSError, 결과 수 불일치 → TTSError, 로드 실패 → TTSLoadError."""
    cfg = dataclasses.replace(app_cfg.tts, model_path=str(_hf_cache(tmp_path)))
    a = Qwen3VoiceCloneAdapter(cfg)
    with pytest.raises(TTSError):
        a.synthesize("P", [SynthRequest(1, "가", 10)], 0)
    a.load()
    _Model.fail = RuntimeError("CUDA out of memory. Tried to allocate")
    with pytest.raises(TTSOutOfMemory):
        a.synthesize("P", [SynthRequest(1, "가", 10)], 0)
    _Model.fail = RuntimeError("boom")
    with pytest.raises(TTSError):
        a.synthesize("P", [SynthRequest(1, "가", 10)], 0)
    _Model.fail = None
    a.model.generate_voice_clone = lambda **kw: ([], 24000)
    with pytest.raises(TTSError):
        a.synthesize("P", [SynthRequest(1, "가", 10)], 0)
    bad = Qwen3VoiceCloneAdapter(dataclasses.replace(cfg, dtype="float99"))
    with pytest.raises(TTSLoadError):
        bad.load()
    _Model.load_fail = OSError("no weights")
    with pytest.raises(TTSLoadError):
        Qwen3VoiceCloneAdapter(cfg).load()
    assert is_cuda_oom(type("OutOfMemoryError", (Exception,), {})()) and not is_cuda_oom(ValueError("x"))


def test_qwen3_import_failure(tmp_path, app_cfg, monkeypatch):
    """qwen_tts 가 없으면 TTSLoadError(개발 이미지 상황)."""
    monkeypatch.setitem(sys.modules, "qwen_tts", None)
    a = Qwen3VoiceCloneAdapter(dataclasses.replace(app_cfg.tts, model_path=str(_hf_cache(tmp_path))))
    with pytest.raises(TTSLoadError):
        a.load()


@pytest.mark.skipif(os.environ.get("SYNTH_GPU_TESTS") != "1", reason="[G] 실 GPU·실모델 — Slurm 에서 SYNTH_GPU_TESTS=1")
def test_qwen3_smoke(app_cfg, tmp_path):  # pragma: no cover - GPU 게이트 밖
    """KPI-TT-03 [G]: k=1·4 성공, sr == 24000."""
    from tests.conftest import write_ref_audio

    cfg = dataclasses.replace(app_cfg.tts, model_path=app_cfg.tts.model_path.replace("{model_size}", "0.6B"))
    a = Qwen3VoiceCloneAdapter(cfg)
    a.load()
    ref = SpeakerRef("s", str(write_ref_audio(tmp_path / "r.flac", 3.0)), "참조 문장입니다.")
    p = a.build_prompt(ref)
    for k in (1, 4):
        outs = a.synthesize(p, [SynthRequest(i, "안녕하세요. 반갑습니다.", 100) for i in range(k)], 1)
        assert len(outs) == k and all(o.sample_rate == 24000 and o.audio is not None for o in outs)
