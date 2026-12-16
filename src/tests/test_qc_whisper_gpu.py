"""Whisper GPU 어댑터(lib/qc_whisper_gpu.py) — torch·transformers·CUDA 는 dev 이미지에 없어 가짜 모듈로 본다.

가짜 모델은 **입력 내용이 답을 정한다**(위치 번호가 아니다): 소리의 첫 표본 값 v(= id/100)가 특징에 실리고, generate 는 id 로 토큰열(id 마다 길이가 다르다)을 내고,
디코드는 토큰에서 문장 `id<N>n<토큰수>` 를 복원한다. 그래서 묶음 분할·OOM 반 나누기·순서 복원이 틀리면 문장이 달라진다.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from lib import qc_whisper_gpu as G
from lib.errors import ConfigError
from lib.qc_asr import AsrAdapter, AsrJob, load_adapter
from lib.qc_whisper_cpu import SR, WhisperCpuAdapter

# ---------------------------------------------------------------- 가짜 torch·transformers


class OOM(RuntimeError):
    """torch.cuda.OutOfMemoryError 흉내."""


class FT:
    """torch.Tensor 흉내(필요한 것만): 행 슬라이스·dtype 변환·ne·sum·tolist."""

    def __init__(self, a: np.ndarray) -> None:
        self.a = a

    def __len__(self) -> int:
        return len(self.a)

    def __getitem__(self, k):
        return FT(self.a[k])

    def to(self, *args, **kwargs):
        return self

    def cpu(self):
        return self

    def __ne__(self, other):   # ids != pad
        return FT(self.a != other)

    def sum(self, dim):
        return FT(self.a.sum(axis=dim))

    def tolist(self):
        return self.a.tolist()


def n_tokens(i: int) -> int:
    """id 마다 다른 토큰 수(1~5)."""
    return i % 5 + 1


class Env:
    """가짜 환경 — 호출 기록과 OOM 한도(`oom_over`: 한 번의 generate 행 수가 이를 넘으면 OOM)."""

    def __init__(self) -> None:
        self.gen_rows: list[int] = []      # 성공한 generate 의 행 수
        self.oom_rows: list[int] = []      # OOM 이 난 시도의 행 수
        self.kw: list[dict] = []
        self.oom_over: int | None = None
        self.cuda = True
        self.threads = None
        self.frac = None
        self.emptied = 0
        self.dev = None
        self.model_args = None


def install(monkeypatch, env: Env | None = None) -> Env:
    """sys.modules 에 가짜 torch·transformers 를 꽂는다."""
    env = env or Env()
    torch = types.ModuleType("torch")
    torch.float32, torch.bfloat16, torch.float16 = "f32", "bf16", "f16"
    torch.__version__ = "0-fake"
    torch.set_num_threads = lambda n: setattr(env, "threads", n)

    class NoGrad:
        def __enter__(self):
            return None

        def __exit__(self, *a):
            return False

    torch.no_grad = NoGrad
    cuda = types.SimpleNamespace(
        is_available=lambda: env.cuda, OutOfMemoryError=OOM, empty_cache=lambda: setattr(env, "emptied", env.emptied + 1),
        get_device_properties=lambda i: types.SimpleNamespace(total_memory=80 * 2**30), get_device_name=lambda i: "FakeGPU",
        set_per_process_memory_fraction=lambda f: setattr(env, "frac", f), max_memory_allocated=lambda: 39 * 2**30, max_memory_reserved=lambda: 40 * 2**30)
    torch.cuda = cuda
    tf = types.ModuleType("transformers")

    class Proc:
        class FE:
            def __call__(self, ys, sampling_rate, return_tensors):
                assert sampling_rate == SR and return_tensors == "pt" and all(len(y) <= SR * 30 for y in ys)
                return types.SimpleNamespace(input_features=FT(np.array([[round(float(y[0]) * 100)] for y in ys])))

        feature_extractor = FE()
        tokenizer = types.SimpleNamespace(pad_token_id=0)

        @classmethod
        def from_pretrained(cls, mid):
            return cls()

        def batch_decode(self, ids, skip_special_tokens):
            assert skip_special_tokens is True
            out = []
            for row in ids.a:
                toks = [int(t) for t in row if t != 0]
                out.append(f" id{toks[0] - 1000}n{len(toks)} ")
            return out

    class Model:
        @classmethod
        def from_pretrained(cls, mid, torch_dtype, attn_implementation):
            env.model_args = (mid, torch_dtype, attn_implementation)
            return cls()

        def to(self, dev):
            env.dev = dev
            return self

        def eval(self):
            return self

        def generate(self, feats, **kw):
            n = len(feats)
            if env.oom_over is not None and n > env.oom_over:
                env.oom_rows.append(n)
                raise OOM("fake out of memory")
            env.gen_rows.append(n)
            env.kw.append(kw)
            ids = [[1000 + int(v)] * n_tokens(int(v)) for v in feats.a[:, 0]]
            w = max(len(r) for r in ids) + 1       # 항상 패딩 1칸 이상(0)
            return FT(np.array([r + [0] * (w - len(r)) for r in ids]))

    tf.WhisperProcessor, tf.WhisperForConditionalGeneration = Proc, Model
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", tf)
    return env


def patch_audio(monkeypatch, table: dict[str, np.ndarray]) -> None:
    """파일 이름 → 소리. 표에 없으면 FileNotFoundError(실제 읽기와 같은 부류의 실패)."""
    def fake(path, head_sec=0.0, resample=None):
        k = Path(path).name
        if k not in table:
            raise FileNotFoundError(f"no such file: {k}")
        y = table[k]
        return y[:int(head_sec * SR)] if head_sec else y
    monkeypatch.setattr(G, "read_audio_16k", fake)


def tone(i: int, sec: float = 1.0) -> np.ndarray:
    """첫 표본이 i/100 인 소리(id 를 싣는다)."""
    y = np.full(int(sec * SR), 0.0, dtype=np.float32)
    y[:] = i / 100
    return y


def jobs_for(ids: list[int]) -> list[AsrJob]:
    return [AsrJob(str(i), Path(f"/x/{i}.flac")) for i in ids]


def loaded(monkeypatch, ids: list[int], env: Env | None = None, **opts) -> tuple[G.WhisperGpuAdapter, Env]:
    """ids 마다 1 s 소리를 가진 어댑터를 적재해 돌려준다."""
    env = install(monkeypatch, env)
    patch_audio(monkeypatch, {f"{i}.flac": tone(i) for i in ids})
    ad = G.WhisperGpuAdapter(**opts)
    ad.load()
    return ad, env


def expect(i: int) -> str:
    return f"id{i}n{n_tokens(i)}"


# ---------------------------------------------------------------- 계약·등록


def test_registered_by_dotted_path_with_string_options():
    """load_adapter 가 dotted path 로 만든다(옵션은 전부 문자열). load() 는 부르지 않는다 — torch 가 없는 이 환경에서도 만들어진다."""
    ad = load_adapter("lib.qc_whisper_gpu.WhisperGpuAdapter", {"batch_size": "32", "dtype": "float16", "head_sec": "4", "io_workers": "3", "mem_gb": "70", "max_new_tokens": "128",
                                                               "threads": "5"})
    assert isinstance(ad, AsrAdapter) and ad.batch_size == 32 and ad.dtype == "float16" and ad.head_sec == 4.0 and ad.io_workers == 3 and ad.mem_gb == 70.0
    assert ad.max_new_tokens == 128 and ad.threads == 5


@pytest.mark.parametrize("opts", [{"dtype": "int8"}, {"batch_size": "abc"}, {"head_sec": "x"}, {"mem_gb": ""}])
def test_bad_options_are_config_errors(opts):
    """잘못된 옵션은 ConfigError(조용한 기본값 없음)."""
    with pytest.raises(ConfigError):
        load_adapter("lib.qc_whisper_gpu.WhisperGpuAdapter", opts)
    with pytest.raises(ConfigError):
        G.WhisperGpuAdapter(**opts)


def test_batch_and_workers_are_clamped_to_one():
    """0·음수 batch_size·io_workers 는 1 로(무한 루프·빈 풀 방지)."""
    ad = G.WhisperGpuAdapter(batch_size="0", io_workers="-3", threads="0")
    assert (ad.batch_size, ad.io_workers, ad.threads) == (1, 1, 1)


def test_identity_excludes_perf_keys_only():
    """batch_size·threads·io_workers·mem_gb 는 identity 에서 빠지고, 측정 의미 옵션(dtype·model·max_new_tokens·head_sec)은 identity 를 바꾼다."""
    base = G.WhisperGpuAdapter()
    ident = base.identity()
    assert not (set(ident) & G.WhisperGpuAdapter.PERF_KEYS) and G.WhisperGpuAdapter.PERF_KEYS == {"batch_size", "threads", "io_workers", "mem_gb"}
    for k in ("name", "version", "model", "device", "dtype", "max_new_tokens", "head_sec", "resampler"):
        assert k in ident
    for perf in ({"batch_size": 8}, {"threads": 7}, {"io_workers": 9}, {"mem_gb": 70}):
        assert G.WhisperGpuAdapter(**perf).identity() == ident, perf
        assert G.WhisperGpuAdapter(**perf).info() != base.info()
    for sem in ({"dtype": "float16"}, {"model": "openai/whisper-large-v2"}, {"max_new_tokens": 128}, {"head_sec": 4}):
        assert G.WhisperGpuAdapter(**sem).identity() != ident, sem
    assert ident["name"] == "whisper-gpu" != WhisperCpuAdapter().identity()["name"]   # CPU 로 시작한 라운드를 GPU 로 잇지 않는다


def test_identity_is_same_before_and_after_load(monkeypatch):
    """cmd_run 은 load() 전에 identity 를 라운드에 고정한다 — load 뒤에 값이 달라지면 재개가 거부된다."""
    ad = G.WhisperGpuAdapter()
    before, info_before = ad.identity(), ad.info()
    install(monkeypatch)
    ad.load()
    assert ad.identity() == before and ad.info() == info_before
    assert "device_name" not in ad.info() and "torch" not in ad.info()


# ---------------------------------------------------------------- load


def test_load_requires_cuda_and_sets_up_model(monkeypatch):
    """CUDA 가 안 보이면 load 가 실패한다(info 는 cuda 인데 CPU 로 도는 일 방지). 보이면 선례 설정: sdpa·cuda·bf16·스레드·메모리 상한."""
    env = install(monkeypatch)
    env.cuda = False
    with pytest.raises(RuntimeError, match="cuda"):
        G.WhisperGpuAdapter().load()
    env.cuda = True
    ad = G.WhisperGpuAdapter(threads="3", mem_gb="40")
    ad.load()
    assert env.model_args == ("openai/whisper-large-v3", "bf16", "sdpa") and env.dev == "cuda" and env.threads == 3
    assert env.frac == pytest.approx(0.5)
    G.WhisperGpuAdapter(mem_gb="0").load()   # 0 = 상한 끔
    assert env.frac == pytest.approx(0.5)    # 바뀌지 않았다
    assert ad.stats() == {"oom_splits": 0, "peak_allocated_mib": 39 * 1024, "peak_reserved_mib": 40 * 1024}
    ad.close()
    assert env.emptied >= 1


def test_transcribe_before_load_raises():
    with pytest.raises(RuntimeError, match="load"):
        G.WhisperGpuAdapter().transcribe(jobs_for([1]))


def test_module_import_does_not_need_torch():
    """이 모듈을 import 하는 것만으로는 torch 가 필요 없다(dev 이미지 — load() 에서만)."""
    assert Path(G.__file__).name == "qc_whisper_gpu.py"
    assert "torch" not in G.__dict__ and "transformers" not in G.__dict__


# ---------------------------------------------------------------- 받아쓰기 흐름


def test_decode_args_match_cpu_adapter_and_results_follow_input(monkeypatch):
    """디코딩 인자는 CPU 어댑터와 같다(ko·transcribe·greedy·256). 결과는 입력 내용(id)을 따르고 n_tok·n_sec 가 채워진다."""
    ad, env = loaded(monkeypatch, [3, 7, 12])
    out = ad.transcribe(jobs_for([3, 7, 12]))
    assert [r.key for r in out] == ["3", "7", "12"] and [r.text for r in out] == [expect(3), expect(7), expect(12)]
    assert [r.n_tok for r in out] == [n_tokens(3), n_tokens(7), n_tokens(12)] and all(r.n_sec == 1.0 and r.err is None for r in out)
    assert env.kw[0] == {"language": "ko", "task": "transcribe", "num_beams": 1, "do_sample": False, "max_new_tokens": 256}
    cpu_kw = {"language": "ko", "task": "transcribe", "num_beams": 1, "do_sample": False, "max_new_tokens": WhisperCpuAdapter().max_new_tokens}
    assert env.kw[0] == cpu_kw


def test_empty_jobs_and_no_calls(monkeypatch):
    ad, env = loaded(monkeypatch, [])
    assert ad.transcribe([]) == [] and env.gen_rows == []


def test_failed_reads_are_isolated_ordered_and_not_sent_to_gpu(monkeypatch):
    """읽기 실패 건은 text='' n_tok=None n_sec=None err 이고 GPU 에 올리지 않는다. 다른 건·순서는 영향이 없다(실패가 맨 앞·가운데·맨 끝)."""
    ad, env = loaded(monkeypatch, [4, 6, 9])
    jobs = [AsrJob("miss0", Path("/x/none0.flac")), AsrJob("4", Path("/x/4.flac")), AsrJob("miss1", Path("/x/none1.flac")),
            AsrJob("6", Path("/x/6.flac")), AsrJob("9", Path("/x/9.flac")), AsrJob("miss2", Path("/x/none2.flac"))]
    out = ad.transcribe(jobs)
    assert [r.key for r in out] == ["miss0", "4", "miss1", "6", "9", "miss2"]
    for k in (0, 2, 5):
        assert out[k].text == "" and out[k].n_tok is None and out[k].n_sec is None and out[k].err.startswith("FileNotFoundError")
    assert [out[k].text for k in (1, 3, 4)] == [expect(4), expect(6), expect(9)] and all(out[k].err is None for k in (1, 3, 4))
    assert sum(env.gen_rows) == 3                      # 실패 3건은 무음으로도 올리지 않았다


def test_all_failed_never_calls_generate(monkeypatch):
    ad, env = loaded(monkeypatch, [])
    out = ad.transcribe(jobs_for([1, 2]))
    assert [r.err is not None and r.text == "" for r in out] == [True, True] and env.gen_rows == []


def test_real_unreadable_file_becomes_err(tmp_path, monkeypatch):
    """실제 soundfile 읽기(가짜 아님)로 없는 파일·손상 파일 — 예외가 아니라 err."""
    env = install(monkeypatch)
    good, bad = tmp_path / "g.flac", tmp_path / "b.flac"
    sf.write(good, np.full(SR, 0.05, dtype=np.float32), SR, format="FLAC")
    bad.write_bytes(b"not a flac")
    ad = G.WhisperGpuAdapter()
    ad.load()
    out = ad.transcribe([AsrJob("a", tmp_path / "none.flac"), AsrJob("b", bad), AsrJob("g", good)])
    assert out[0].err and out[1].err and out[0].text == out[1].text == "" and out[0].n_tok is None
    assert out[2].err is None and out[2].text.startswith("id5") and out[2].n_sec == 1.0 and sum(env.gen_rows) == 1


@pytest.mark.parametrize("bs", [1, 2, 3, 4, 7, 64])
def test_batches_never_exceed_batch_size_rows_and_results_are_batch_independent(monkeypatch, bs):
    """한 번의 generate 는 batch_size 행 이하. 결과는 batch_size 와 무관하게 같다(입력 내용이 답을 정하는 가짜 모델로)."""
    ids = list(range(1, 12))
    ad, env = loaded(monkeypatch, ids, batch_size=str(bs))
    out = ad.transcribe(jobs_for(ids))
    assert [r.text for r in out] == [expect(i) for i in ids]
    assert env.gen_rows and max(env.gen_rows) <= bs and sum(env.gen_rows) == len(ids)
    assert len(env.gen_rows) == -(-len(ids) // bs)


def test_long_audio_is_split_into_ordered_pieces_and_rows_count_toward_batch(monkeypatch):
    """30 s 초과 소리는 조각(행)으로 나눠 따로 받아쓰고 순서대로 공백으로 잇는다. n_tok 은 조각 최댓값, n_sec 은 합. 행 수가 batch_size 를 넘지 않는다."""
    env = install(monkeypatch)
    y = np.concatenate([tone(11, 25), tone(12, 25), tone(13, 20)])   # 70 s, 조각 id 11·12·13
    patch_audio(monkeypatch, {"long.flac": y, "short.flac": tone(20)})
    monkeypatch.setattr(G, "split_points", lambda yy, sr=SR: [0, 25 * SR, 50 * SR, len(yy)] if len(yy) > 30 * SR else [0, len(yy)])
    ad = G.WhisperGpuAdapter(batch_size="2")
    ad.load()
    out = ad.transcribe([AsrJob("L", Path("/x/long.flac")), AsrJob("S", Path("/x/short.flac"))])
    assert out[0].text == f"{expect(11)} {expect(12)} {expect(13)}" and out[0].n_tok == max(n_tokens(11), n_tokens(12), n_tokens(13))
    assert out[0].n_sec == 70.0 and out[1].text == expect(20) and out[1].n_sec == 1.0
    assert env.gen_rows == [2, 2] and max(env.gen_rows) <= 2     # 4행(건수는 2)을 2행씩


def test_real_split_points_pieces_are_le_30s(monkeypatch):
    """실제 split_points 로: 70 s 소리 → 3조각, 모두 ≤ 30 s 이고 합이 70 s."""
    install(monkeypatch)
    patch_audio(monkeypatch, {"long.flac": (0.1 * np.sin(np.arange(70 * SR) / 20)).astype(np.float32) + 0.2})
    ad = G.WhisperGpuAdapter()
    ad.load()
    segs, err = ad._segments(AsrJob("L", Path("/x/long.flac")))
    assert err is None and len(segs) == 3 and all(len(s) <= 30 * SR for s in segs) and sum(len(s) for s in segs) == 70 * SR


def test_head_sec_takes_front_only_without_splitting(monkeypatch):
    """head_sec > 0 이면 앞 N 초만 받아쓴다 — 긴 소리도 조각 1개(나누기 없음). n_sec = head_sec."""
    ad, env = loaded(monkeypatch, [], head_sec="4")
    patch_audio(monkeypatch, {"long.flac": tone(15, 70)})
    out = ad.transcribe([AsrJob("L", Path("/x/long.flac"))])
    assert env.gen_rows == [1] and out[0].n_sec == 4.0 and out[0].text == expect(15)
    ad40, env40 = loaded(monkeypatch, [], head_sec="40")      # 앞 40 s 도 나누지 않는다(30 s 창을 넘는 head_sec 는 첫 30 s 만 — CPU 어댑터와 같은 `[:SR*30]` 자르기)
    patch_audio(monkeypatch, {"long.flac": tone(15, 70)})
    out40 = ad40.transcribe([AsrJob("L", Path("/x/long.flac"))])
    assert env40.gen_rows == [1] and out40[0].n_sec == 30.0


# ---------------------------------------------------------------- OOM


def test_oom_split_gives_identical_results_and_respects_batch(monkeypatch):
    """OOM(행 수가 한도를 넘으면)이면 묶음을 반으로 나눠 다시 한다. 결과 전체(문장·n_tok·n_sec·순서)가 OOM 이 없을 때와 같고, 성공한 generate 는 한도 이하다."""
    ids = list(range(1, 14))
    ad0, env0 = loaded(monkeypatch, ids, batch_size="8")
    base = ad0.transcribe(jobs_for(ids))
    assert ad0.oom_splits == 0
    env = Env()
    env.oom_over = 3
    ad1, env1 = loaded(monkeypatch, ids, env=env, batch_size="8")
    got = ad1.transcribe(jobs_for(ids))
    assert got == base and ad1.oom_splits > 0 and env1.oom_rows and max(env1.gen_rows) <= 3 and sum(env1.gen_rows) == len(ids)
    assert env1.emptied >= ad1.oom_splits and ad1.stats()["oom_splits"] == ad1.oom_splits


def test_oom_split_with_odd_sizes_and_failed_reads_keeps_order(monkeypatch):
    """홀수 행·읽기 실패가 섞여도 반 나누기가 순서를 보존한다(반쪽 이어붙임에서 순서가 뒤집히면 문장이 달라진다)."""
    ids = [5, 6, 7, 8, 9]
    env = Env()
    env.oom_over = 2
    ad, env = loaded(monkeypatch, ids, env=env, batch_size="5")
    jobs = jobs_for([5, 6]) + [AsrJob("m", Path("/x/none.flac"))] + jobs_for([7, 8, 9])
    out = ad.transcribe(jobs)
    assert [r.key for r in out] == ["5", "6", "m", "7", "8", "9"] and [r.text for r in out] == [expect(5), expect(6), "", expect(7), expect(8), expect(9)]
    assert out[2].err and max(env.gen_rows) <= 2


def test_oom_at_single_row_raises(monkeypatch):
    """1행에서도 OOM 이면 예외로 올린다(자원 실패 — 라운드가 failed 가 되고 재개한다). 읽기 실패처럼 err 로 삼키지 않는다."""
    env = Env()
    env.oom_over = 0
    ad, _ = loaded(monkeypatch, [3], env=env)
    with pytest.raises(OOM):
        ad.transcribe(jobs_for([3]))
    assert ad.oom_splits >= 1


def test_non_oom_errors_propagate(monkeypatch):
    """OOM 이 아닌 generate 오류는 삼키지 않는다."""
    ad, env = loaded(monkeypatch, [3])
    ad._model.generate = lambda *a, **k: (_ for _ in ()).throw(ValueError("boom"))
    with pytest.raises(ValueError, match="boom"):
        ad.transcribe(jobs_for([3]))


# ---------------------------------------------------------------- 병렬 읽기·종료


@pytest.mark.parametrize("workers", [1, 4])
def test_parallel_reads_keep_input_order(monkeypatch, workers):
    """읽기 스레드 수와 무관하게 결과가 입력 순서·내용을 따른다(느린 파일이 앞에 있어도)."""
    import time
    ids = list(range(1, 10))
    ad, env = loaded(monkeypatch, ids, io_workers=str(workers), batch_size="4")
    orig = G.read_audio_16k

    def slow(path, head_sec=0.0, resample=None):
        if Path(path).name == "1.flac":
            time.sleep(0.15)
        return orig(path, head_sec, resample)
    monkeypatch.setattr(G, "read_audio_16k", slow)
    out = ad.transcribe(jobs_for(ids))
    assert [r.key for r in out] == [str(i) for i in ids] and [r.text for r in out] == [expect(i) for i in ids]


def test_close_releases_model_and_is_safe_without_load():
    G.WhisperGpuAdapter().close()   # load 안 한 채로 불러도 예외 없음


def test_close_then_transcribe_raises(monkeypatch):
    ad, _ = loaded(monkeypatch, [2])
    ad.close()
    with pytest.raises(RuntimeError, match="load"):
        ad.transcribe(jobs_for([2]))


# ---------------------------------------------------------------- 미리 읽기(prefetch — qc_eval run --overlap)


def _record_generate(ad) -> list[list[int]]:
    """generate 에 들어간 묶음마다 행 내용(id)을 기록한다 — 묶음 구성·순서가 같은지 보려고."""
    seen: list[list[int]] = []
    orig = ad._model.generate

    def gen(feats, **kw):
        seen.append([int(v) for v in feats.a[:, 0]])
        return orig(feats, **kw)
    ad._model.generate = gen
    return seen


def _mixed_jobs(monkeypatch, ids: list[int]) -> list[AsrJob]:
    """1 s 소리 + 70 s 소리(3조각) + 없는 파일이 섞인 jobs(조각 수 ≠ 건수, 읽기 실패 포함)."""
    table = {f"{i}.flac": tone(i) for i in ids}
    table["long.flac"] = np.concatenate([tone(91, 25), tone(92, 25), tone(93, 20)])
    patch_audio(monkeypatch, table)
    monkeypatch.setattr(G, "split_points", lambda yy, sr=SR: [0, 25 * SR, 50 * SR, len(yy)] if len(yy) > 30 * SR else [0, len(yy)])
    js = jobs_for(ids)
    return js[:2] + [AsrJob("L", Path("/x/long.flac")), AsrJob("m", Path("/x/none.flac"))] + js[2:]


@pytest.mark.parametrize("bs", [1, 2, 3, 4, 64])
def test_prefetch_gives_identical_results_and_generate_batches(monkeypatch, bs):
    """prefetch 뒤 transcribe 는 prefetch 없이와 결과(문장·n_tok·n_sec·err·순서)와 generate 묶음(행 내용·순서)이 같다 — 조각 수 ≠ 건수·읽기 실패·마지막 덜 찬 묶음 포함."""
    ids = list(range(1, 10))
    ad0, _ = loaded(monkeypatch, [], batch_size=str(bs))
    jobs = _mixed_jobs(monkeypatch, ids)
    g0 = _record_generate(ad0)
    base = ad0.transcribe(jobs)
    ad1, _ = loaded(monkeypatch, [], batch_size=str(bs))
    jobs = _mixed_jobs(monkeypatch, ids)
    g1 = _record_generate(ad1)
    ad1.prefetch(jobs)
    got = ad1.transcribe(jobs)
    assert got == base and g1 == g0 and g0 and not ad1._pf        # 쓰인 미리 읽기는 남지 않는다
    assert got[3].err and got[2].text == f"{expect(91)} {expect(92)} {expect(93)}"
    ad1.close()


def test_prefetch_is_actually_used_no_second_read(monkeypatch):
    """prefetch 한 jobs 로 transcribe 하면 파일을 다시 읽지 않고(읽기 = 건수 1번씩), 첫 묶음 특징도 다시 만들지 않는다(특징 호출 = 묶음 수)."""
    ids = list(range(1, 8))
    ad, env = loaded(monkeypatch, ids, batch_size="3")
    reads: list[str] = []
    orig_read = G.read_audio_16k

    def counted(path, head_sec=0.0, resample=None):
        reads.append(Path(path).name)
        return orig_read(path, head_sec, resample)
    monkeypatch.setattr(G, "read_audio_16k", counted)
    fe_calls: list[int] = []
    orig_fe = ad._features
    monkeypatch.setattr(ad, "_features", lambda ys: (fe_calls.append(len(ys)), orig_fe(ys))[1])
    ad.prefetch(jobs_for(ids))
    out = ad.transcribe(jobs_for(ids))
    assert [r.text for r in out] == [expect(i) for i in ids]
    assert sorted(reads) == sorted(f"{i}.flac" for i in ids) and sorted(fe_calls) == [1, 3, 3] and env.gen_rows == [3, 3, 1]


def test_prefetch_key_mismatch_is_not_used_and_results_follow_transcribe_jobs(monkeypatch):
    """다른 jobs(순서만 달라도)로 transcribe 하면 미리 읽기를 쓰지 않는다 — 결과는 transcribe 에 준 jobs 를 따른다. 남은 미리 읽기는 close 가 버린다."""
    ids = [4, 5, 6, 7]
    ad, _ = loaded(monkeypatch, ids, batch_size="2")
    ad.prefetch(jobs_for(ids))
    out = ad.transcribe(jobs_for(list(reversed(ids))))
    assert [r.text for r in out] == [expect(i) for i in reversed(ids)] and len(ad._pf) == 1
    ad.close()
    assert not ad._pf and ad._pf_read is None and ad._pf_feat is None


def test_prefetch_is_bounded_and_needs_load(monkeypatch):
    """미리 둔 jobs 묶음은 PREFETCH_MAX 개까지(넘으면 오래된 것을 버린다) · 같은 jobs 를 다시 prefetch 하면 하나로 바뀐다 · load 전 prefetch 는 RuntimeError."""
    with pytest.raises(RuntimeError, match="load"):
        G.WhisperGpuAdapter().prefetch(jobs_for([1]))
    ids = list(range(1, 7))
    ad, _ = loaded(monkeypatch, ids)
    for part in ([1, 2], [3, 4], [5, 6], [5, 6]):
        ad.prefetch(jobs_for(part))
    assert list(ad._pf) == [("3", "4"), ("5", "6")] and G.PREFETCH_MAX == 2
    assert [r.text for r in ad.transcribe(jobs_for([1, 2]))] == [expect(1), expect(2)]     # 버려진 것은 그냥 새로 읽는다
    ad.close()


def test_prefetch_all_failed_reads_and_first_batch_guard(monkeypatch):
    """전부 읽기 실패인 jobs 를 prefetch 해도 generate 없이 err 만 · 첫 묶음 행 수가 어긋나면(일어나면 안 되는 일) RuntimeError 로 멈춘다(다른 입력을 조용히 쓰지 않는다)."""
    ad, env = loaded(monkeypatch, [])
    jobs = [AsrJob("a", Path("/x/none1.flac")), AsrJob("b", Path("/x/none2.flac"))]
    ad.prefetch(jobs)
    out = ad.transcribe(jobs)
    assert [r.err is not None for r in out] == [True, True] and env.gen_rows == []
    from concurrent.futures import Future
    f: Future = Future()
    f.set_result((3, "feats"))
    assert G._FirstBatch(f, 3).result() == "feats"
    with pytest.raises(RuntimeError, match="행 수"):
        G._FirstBatch(f, 2).result()


# ---------------------------------------------------------------- QG-05: 옵션이 generate·info 까지 실제로 간다


def test_non_default_max_new_tokens_reaches_generate_and_info(monkeypatch):
    """max_new_tokens 옵션이 generate 로 실제 전달된다"""

    ad, env = loaded(monkeypatch, [3], max_new_tokens="64")
    ad.transcribe(jobs_for([3]))
    assert env.kw[0]["max_new_tokens"] == 64 and ad.info()["max_new_tokens"] == 64 and ad.identity()["max_new_tokens"] == 64


def test_device_field_is_cuda_in_info_and_identity():
    """info·identity 의 device 는 cuda 다"""

    ad = G.WhisperGpuAdapter()
    assert ad.info()["device"] == "cuda" and ad.identity()["device"] == "cuda"


def test_default_mem_cap_covers_precedent_peak_and_is_applied(monkeypatch):
    """기본 mem_gb(48)는 선례 GPU 시험의 최대 reserved(약 38.6 GiB)보다 크고, load 에서 그대로 상한이 된다(80 GiB 장 → 0.6)."""
    assert G.DEFAULT_MEM_GB == 48.0 and G.DEFAULT_MEM_GB > 38.7 and G.WhisperGpuAdapter().mem_gb == G.DEFAULT_MEM_GB
    env = install(monkeypatch)
    G.WhisperGpuAdapter().load()
    assert env.frac == pytest.approx(48 / 80)


# ---------------------------------------------------------------- slurm/qc_eval_gpu.sbatch — 가짜 docker·nvidia-smi 로 bash 직접 실행 (QG-01·02·03)

import os  # noqa: E402
import shutil  # noqa: E402
import signal  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

SBATCH = Path(__file__).resolve().parents[2] / "slurm" / "qc_eval_gpu.sbatch"
FAKE_DOCKER = """#!/bin/bash
echo "$*" >> "${FAKE_LOG:?}"
case "$1" in
  image|rm|stop) exit 0 ;;
  run)
    if printf '%s\\n' "$@" | grep -qx plan; then echo '{"dry_run": false, "run_id": 77, "plan_path": "/x/77/plan.jsonl"}'; exit 0; fi
    [ -n "${FAKE_RUN_SLEEP:-}" ] && sleep "$FAKE_RUN_SLEEP"
    echo '{"run_id": 77, "status": "done"}'; exit "${FAKE_RUN_RC:-0}" ;;
esac
exit 0
"""
FAKE_SMI = """#!/bin/bash
case "$*" in
  *memory.used*) printf '%s\\n' "${FAKE_SMI_USED-0}" ;;
  *uuid*) echo GPU-fake-uuid ;;
esac
"""
needs_bash = pytest.mark.skipif(shutil.which("bash") is None, reason="bash 없음")


class Sb:
    """sbatch 를 임시 경로·가짜 바이너리로 돌리는 도구."""

    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        fb = tmp / "fakebin"
        fb.mkdir()
        for name, body in (("docker", FAKE_DOCKER), ("nvidia-smi", FAKE_SMI), ("hostname", "#!/bin/bash\necho fakehost\n")):
            (fb / name).write_text(body, encoding="utf-8")
            (fb / name).chmod(0o755)
        for d in ("deps/pymysql", "deps/cryptography", "synth", "hf", "out", "tmp"):
            (tmp / d).mkdir(parents=True)
        vals = {"HOST": "dbhost", "PORT": "3307", "USER": "u", "PASSWORD": "pwsecret", "NAME": "synth_speech"}
        keys = "".join(f"{p}{k}={v}\n" for p in ("DB_RO_", "DB_QC_") for k, v in vals.items())
        (tmp / "env").write_text(keys + "DB_ROOT_PASSWORD=rootsecret\n", encoding="utf-8")
        self.log = tmp / "calls.log"
        self.log.write_text("", encoding="utf-8")

    def env(self, **extra: str) -> dict[str, str]:
        e = {k: v for k, v in os.environ.items() if k in ("PATH", "LANG")}
        e.update(PATH=f"{self.tmp / 'fakebin'}:{e.get('PATH', '/usr/bin:/bin')}", FAKE_LOG=str(self.log), PROJECT=str(SBATCH.parents[1]),
                 SLURM_JOB_ID="4242", SLURM_JOB_GPUS="0", ENV_SRC=str(self.tmp / "env"), OUT_DIR=str(self.tmp / "out"), DEPS=str(self.tmp / "deps"),
                 SYNTH=str(self.tmp / "synth"), HF_CACHE=str(self.tmp / "hf"), TMPDIR=str(self.tmp / "tmp"), WAIT_IDLE_SEC="0")
        e.update(extra)
        return e

    def calls(self) -> list[str]:
        return self.log.read_text(encoding="utf-8").splitlines()

    def run(self, **extra: str) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", str(SBATCH)], env=self.env(**extra), capture_output=True, text=True, timeout=60, cwd=self.tmp)


@pytest.fixture()
def sb(tmp_path):
    return Sb(tmp_path)


def started(calls: list[str], name: str) -> bool:
    return any(c.startswith("run ") and f"--name {name} " in c for c in calls)


@needs_bash
def test_sbatch_plan_then_run_happy_path_secrets_and_cleanup(sb):
    """plan → run 이 이어지고(run_id 77), 비밀 값은 docker 인자에 없으며, 끝나면 비밀 디렉터리가 지워지고 run 컨테이너도 정리 목록에 있어 rm -f 가 불린다."""
    r = sb.run(EVAL_VERSION="w3gpu-1")
    assert r.returncode == 0, r.stdout + r.stderr
    calls = sb.calls()
    assert started(calls, "qc_plan_4242") and started(calls, "qc_run_4242") and any("--run-id 77" in c for c in calls)
    assert not any("--gpus" in c for c in calls if "--name qc_plan_4242" in c) and any('--gpus "device=GPU-fake-uuid"' in c for c in calls if "--name qc_run_4242" in c)
    assert not any(s in " ".join(calls) + r.stdout + r.stderr for s in ("rootsecret", "pwsecret", "DB_ROOT", " -e DB_"))
    assert "rm -f qc_run_4242" in calls and "rm -f qc_plan_4242" in calls
    assert list((sb.tmp / "tmp").iterdir()) == []


@needs_bash
def test_sbatch_term_stops_and_removes_the_run_container(sb):
    """QG-01: 시간 상한 TERM 이 오면 **GPU run 컨테이너**에 docker stop 이 불리고 EXIT 에서 rm -f 가 불린다(백그라운드 서브셸이 이름을 잃지 않는다). exit 143·비밀 디렉터리 삭제."""
    outf = sb.tmp / "stdout.txt"   # 파이프를 쓰지 않는다 — 가짜 docker 의 sleep 이 파이프를 쥐고 있어 EOF 까지 기다리게 된다
    with outf.open("w") as fh:
        p = subprocess.Popen(["bash", str(SBATCH)], env=sb.env(RUN_ID="5", FAKE_RUN_SLEEP="30"), stdout=fh, stderr=subprocess.STDOUT, text=True,
                             cwd=sb.tmp, start_new_session=True)
    try:
        for _ in range(100):
            if started(sb.calls(), "qc_run_4242"):
                break
            time.sleep(0.1)
        assert started(sb.calls(), "qc_run_4242")
        time.sleep(0.3)
        p.send_signal(signal.SIGTERM)
        p.wait(timeout=30)
    finally:
        os.killpg(p.pid, signal.SIGKILL)
    calls = sb.calls()
    assert p.returncode == 143, outf.read_text()
    assert "stop -t 20 qc_run_4242" in calls and "rm -f qc_run_4242" in calls and calls.index("stop -t 20 qc_run_4242") < calls.index("rm -f qc_run_4242")
    assert list((sb.tmp / "tmp").iterdir()) == []


@needs_bash
def test_sbatch_dry_run_with_run_id_is_refused_and_dry_run_alone_uses_no_gpu(sb):
    """QG-02: RUN_ID+DRY_RUN=1 은 실제 GPU run 이 도는 조합이라 exit 2 로 거부(컨테이너 0). EVAL_VERSION+DRY_RUN=1 은 plan --dry-run 하나만(--gpus·GPU 조회 없음)."""
    r = sb.run(RUN_ID="5", DRY_RUN="1")
    assert r.returncode == 2 and "DRY_RUN" in r.stdout and not any(c.startswith("run ") for c in sb.calls())
    sb.log.write_text("", encoding="utf-8")
    r2 = sb.run(EVAL_VERSION="v1", DRY_RUN="1")
    runs = [c for c in sb.calls() if c.startswith("run ")]
    assert r2.returncode == 0 and len(runs) == 1 and "--dry-run" in runs[0] and "--gpus" not in runs[0]


@needs_bash
@pytest.mark.parametrize("used", ["", "N/A", "abc"])
def test_sbatch_unreadable_gpu_usage_is_fail_closed(sb, used):
    """QG-03: nvidia-smi 사용량이 비었거나 숫자가 아니면 시작하지 않는다(exit 6, 컨테이너 0, 비밀 디렉터리 삭제)."""
    r = sb.run(RUN_ID="5", FAKE_SMI_USED=used)
    assert r.returncode == 6 and "fail-closed" in r.stdout and not any(c.startswith("run ") for c in sb.calls())
    assert list((sb.tmp / "tmp").iterdir()) == []


@needs_bash
@pytest.mark.parametrize("used,rc", [("0", 0), ("1000", 0), ("1001", 6), ("5000", 6)])
def test_sbatch_idle_threshold_controls(sb, used, rc):
    """대조군: 1000 MiB 이하면 시작(run 컨테이너 있음), 초과면 WAIT_IDLE_SEC 뒤 exit 6(컨테이너 없음) — fail-closed 가 무조건 거부가 아님을 보인다."""
    r = sb.run(RUN_ID="5", FAKE_SMI_USED=used)
    assert r.returncode == rc and started(sb.calls(), "qc_run_4242") == (rc == 0)


@needs_bash
def test_sbatch_interface_errors_exit_2_without_containers(sb):
    """RUN_ID·EVAL_VERSION 둘 다 없음 · 둘 다 있음 · 정수 아님 · ARM 오류: exit 2 이고 컨테이너를 띄우지 않는다."""
    for extra in ({}, {"RUN_ID": "1", "EVAL_VERSION": "x"}, {"RUN_ID": "1a"}, {"EVAL_VERSION": "x", "ARM": "foo"}):
        assert sb.run(**extra).returncode == 2, extra
    assert not any(c.startswith("run ") for c in sb.calls())


@needs_bash
def test_sbatch_run_failure_code_is_propagated(sb):
    """qc_eval 의 종료 코드(5 = 받아쓰기 실패)가 그대로 전파되고 재개 안내가 나온다."""
    r = sb.run(RUN_ID="5", FAKE_RUN_RC="5")
    assert r.returncode == 5 and "같은 RUN_ID" in r.stdout
