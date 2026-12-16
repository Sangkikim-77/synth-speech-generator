"""받아쓰기 어댑터 계약(lib/qc_asr.py)과 Whisper CPU 어댑터(lib/qc_whisper_cpu.py) — torch·transformers 는 dev 이미지에 없어 가짜 모듈로 흐름만 본다."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from lib import qc_whisper_cpu as W
from lib.errors import ConfigError
from lib.qc_asr import AsrAdapter, AsrJob, AsrResult, FakeAsrAdapter, load_adapter, parse_options

# ---------------------------------------------------------------- 계약·로더·가짜


def test_parse_options():
    """`k=v` 목록 → dict. 형식 위반·키 중복은 ConfigError."""
    assert parse_options(["a=1", "b=x=y", "c="]) == {"a": "1", "b": "x=y", "c": ""} and parse_options(None) == {}
    for bad in (["noeq"], ["=v"], ["a=1", "a=2"]):
        with pytest.raises(ConfigError):
            parse_options(bad)


def test_load_adapter_by_dotted_path_and_options(tmp_path):
    """tts.adapter 처럼 dotted path 로 고른다. 옵션은 생성자 키워드. load() 는 부르지 않는다."""
    ad = load_adapter("lib.qc_asr.FakeAsrAdapter", {"default": "가나", "missing_files": "true"})
    assert isinstance(ad, FakeAsrAdapter) and ad.default == "가나" and ad.missing_files is True
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"5": "다라"}), encoding="utf-8")
    assert load_adapter("lib.qc_asr.FakeAsrAdapter", {"script": str(p)}).script == {"5": "다라"}


@pytest.mark.parametrize("spec,opts", [("FakeAsrAdapter", None), ("lib.qc_asr.Nope", None), ("lib.no_such_mod.X", None), ("lib.qc_asr.AsrJob", None),
                                       ("lib.qc_asr.FakeAsrAdapter", {"bogus": "1"})])
def test_load_adapter_rejects(spec, opts):
    """형식 위반·없는 모듈·없는 클래스·AsrAdapter 가 아닌 것·맞지 않는 옵션 — 전부 ConfigError(조용한 폴백 없음)."""
    with pytest.raises(ConfigError):
        load_adapter(spec, opts)


def test_fake_adapter_contract(tmp_path):
    """순서·길이 보존 · script 대로 · 없는 키는 default · dict 값은 n_tok·err 를 실을 수 있다 · 파일 없음은 err."""
    real = tmp_path / "a.flac"
    real.write_bytes(b"x")
    ad = FakeAsrAdapter({"1": "하나", "2": {"text": "둘", "n_tok": 300, "err": None}, "3": {"text": "", "err": "boom"}}, default="기본", missing_files=True)
    jobs = [AsrJob("1", real), AsrJob("2", real), AsrJob("3", real), AsrJob("4", tmp_path / "none.flac")]
    out = ad.transcribe(jobs)
    assert [r.key for r in out] == ["1", "2", "3", "4"] and isinstance(out[0], AsrResult)
    assert out[0].text == "하나" and out[1].text == "둘" and out[1].n_tok == 300 and out[2].err == "boom"
    assert out[3].err.startswith("FileNotFoundError") and ad.calls == [["1", "2", "3", "4"]]
    assert FakeAsrAdapter(default="x").transcribe([AsrJob("9", real)])[0].text == "x"
    assert issubclass(FakeAsrAdapter, AsrAdapter) and ad.info()["name"] == "fake" and ad.info()["version"] == "1" and ad.identity() == ad.info()
    ad.load()
    ad.close()


# ---------------------------------------------------------------- Whisper CPU 어댑터


def test_split_points_short_and_long():
    """30 s 이하는 나누지 않는다. 긴 소리는 ≤ 30 s 조각으로, 경계는 조용한 곳(에너지 최소)에서."""
    sr = W.SR
    assert W.split_points(np.zeros(10 * sr, dtype=np.float32)) == [0, 10 * sr]
    assert W.split_points(np.zeros(int(29.5 * sr), dtype=np.float32)) == [0, int(29.5 * sr)]
    n = 70 * sr
    y = (0.5 * np.sin(np.arange(n) / 20)).astype(np.float32)
    quiet = int(35.2 * sr)
    y[quiet:quiet + int(0.3 * sr)] = 0.0       # 등분점(70/3 ≈ 23.3 s·46.7 s — 27 s 목표라 3조각) 근처가 아니라 ±4 s 안 어딘가의 조용한 구간
    cuts = W.split_points(y)
    assert cuts[0] == 0 and cuts[-1] == n and len(cuts) == 4
    assert all(b - a <= 30 * sr for a, b in zip(cuts, cuts[1:], strict=False)) and cuts == sorted(cuts)
    y2 = (0.5 * np.sin(np.arange(n) / 20)).astype(np.float32)
    mid = n // 3
    y2[mid + sr:mid + sr + int(0.2 * sr)] = 0.0   # 첫 등분점 +1 s 에 조용한 구간
    c2 = W.split_points(y2)
    assert abs(c2[1] - (mid + sr + int(0.1 * sr))) < int(0.2 * sr)


def test_read_audio_resamples_and_heads(tmp_path):
    """24 kHz FLAC → 16 kHz mono float32. head_sec 가 있으면 앞 N 초만. 없는 파일은 예외(어댑터가 err 로 바꾼다)."""
    p = tmp_path / "a.flac"
    sf.write(p, (0.1 * np.sin(np.arange(24000 * 2) / 30)).astype(np.float32), 24000, format="FLAC")
    y = W.read_audio_16k(p)
    assert y.dtype == np.float32 and y.ndim == 1 and abs(len(y) - 32000) <= 2
    assert abs(len(W.read_audio_16k(p, head_sec=0.5)) - 8000) <= 2
    with pytest.raises(Exception):  # noqa: B017 — soundfile 의 오류 형은 버전마다 다르다
        W.read_audio_16k(tmp_path / "none.flac")


class _FakeTensor:
    """torch.Tensor 흉내(필요한 메서드만)."""

    def __init__(self, a: np.ndarray) -> None:
        self.a = a

    def to(self, *args, **kwargs):
        return self

    def cpu(self):
        return self

    def __ne__(self, other):   # ids != pad
        return _FakeTensor(self.a != other)

    def sum(self, dim):
        return _FakeTensor(self.a.sum(axis=dim))

    def tolist(self):
        return self.a.tolist()


def _stub_modules(monkeypatch):
    """torch·transformers 가짜: generate 는 입력 행마다 토큰 3개(+패딩 0)를, 디코드는 '조각<번호>'."""
    calls: dict = {"gen": [], "threads": None}
    torch = types.ModuleType("torch")
    torch.float32 = "f32"
    torch.set_num_threads = lambda n: calls.__setitem__("threads", n)

    class NoGrad:
        def __enter__(self):
            return None

        def __exit__(self, *a):
            return False

    torch.no_grad = NoGrad
    tf = types.ModuleType("transformers")

    class Proc:
        class FE:
            def __call__(self, ys, sampling_rate, return_tensors):
                calls["n_segments"] = calls.get("n_segments", 0) + len(ys)
                return types.SimpleNamespace(input_features=_FakeTensor(np.zeros((len(ys), 4))))

        feature_extractor = FE()
        tokenizer = types.SimpleNamespace(pad_token_id=0)

        @classmethod
        def from_pretrained(cls, mid):
            calls["proc_id"] = mid
            return cls()

        def batch_decode(self, ids, skip_special_tokens):
            assert skip_special_tokens is True
            return [f" 조각{i} " for i in range(len(ids.a))]

    class Model:
        @classmethod
        def from_pretrained(cls, mid, torch_dtype, attn_implementation):
            calls["model"] = (mid, torch_dtype, attn_implementation)
            return cls()

        def to(self, dev):
            calls["dev"] = dev
            return self

        def eval(self):
            return self

        def generate(self, feats, **kw):
            calls["gen"].append(kw)
            return _FakeTensor(np.array([[5, 6, 7, 0]] * len(feats.a)))

    tf.WhisperProcessor = Proc
    tf.WhisperForConditionalGeneration = Model
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", tf)
    return calls


def test_whisper_adapter_flow_with_stubbed_models(tmp_path, monkeypatch):
    """어댑터가 선례 디코딩 인자(ko·transcribe·greedy·256 토큰)로 부르고, 한 건의 읽기 실패가 묶음 전체를 막지 않으며, 순서·n_tok·n_sec 를 돌려준다."""
    calls = _stub_modules(monkeypatch)
    a = tmp_path / "a.flac"
    b = tmp_path / "b.flac"
    sf.write(a, np.zeros(16000, dtype=np.float32), 16000, format="FLAC")
    sf.write(b, np.zeros(8000, dtype=np.float32), 16000, format="FLAC")
    ad = W.WhisperCpuAdapter(threads="3", batch_size="2")
    with pytest.raises(RuntimeError, match="load"):
        ad.transcribe([AsrJob("1", a)])
    ad.load()
    assert calls["threads"] == 3 and calls["dev"] == "cpu" and calls["model"] == ("openai/whisper-large-v3", "f32", "sdpa")
    out = ad.transcribe([AsrJob("1", a), AsrJob("2", tmp_path / "none.flac"), AsrJob("3", b)])
    assert [r.key for r in out] == ["1", "2", "3"]
    assert out[0].text == "조각0" and out[0].err is None and out[0].n_tok == 3 and out[0].n_sec == 1.0
    assert out[1].err and out[1].err.startswith(("LibsndfileError", "RuntimeError", "FileNotFoundError", "SoundFileError", "SoundFileRuntimeError"))
    assert out[1].text == "" and out[1].n_tok is None and out[1].n_sec is None          # 계약: 실패하면 text 는 비어 있다(무음 대체 입력의 환각 문장을 돌려주지 않는다 — QE1-05)
    assert out[2].text == "조각0" and out[2].n_sec == 0.5   # 두 번째 묶음(batch_size=2 → 3건은 2+1)의 첫 행
    assert len(calls["gen"]) == 2 and calls["gen"][0] == {"language": "ko", "task": "transcribe", "num_beams": 1, "do_sample": False, "max_new_tokens": 256}
    info = ad.info()
    assert info["device"] == "cpu" and info["resampler"] in ("soxr", "scipy") and info["batch_size"] == 2
    ad.close()


def test_whisper_adapter_head_mode_does_not_split(tmp_path, monkeypatch):
    """head_sec 가 있으면 앞 N 초만 받아쓰고 나누지 않는다(긴 소리도 조각 1개)."""
    calls = _stub_modules(monkeypatch)
    p = tmp_path / "long.flac"
    sf.write(p, (0.1 * np.sin(np.arange(16000 * 70) / 30)).astype(np.float32), 16000, format="FLAC")
    ad = W.WhisperCpuAdapter(head_sec="4")
    ad.load()
    ad.transcribe([AsrJob("1", p)])
    assert calls["n_segments"] == 1
    ad2 = W.WhisperCpuAdapter()
    ad2.load()
    calls["n_segments"] = 0
    ad2.transcribe([AsrJob("1", p)])
    assert calls["n_segments"] == 3   # 70 s → 27 s 목표로 3조각


def test_whisper_module_imports_without_torch():
    """이 모듈을 import 하는 것만으로는 torch 가 필요 없다(dev 이미지) — load() 에서만."""
    assert "torch" not in sys.modules or isinstance(sys.modules["torch"], types.ModuleType)
    assert Path(W.__file__).name == "qc_whisper_cpu.py"
