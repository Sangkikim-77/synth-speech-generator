'Whisper large-v3 GPU 받아쓰기 어댑터 (LLD §12-3)'

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import numpy as np

from lib.errors import ConfigError
from lib.qc_asr import AsrAdapter, AsrJob, AsrResult
from lib.qc_whisper_cpu import SR, _resampler, read_audio_16k, split_points

log = logging.getLogger(__name__)

DTYPES = ("bfloat16", "float16", "float32")
DEFAULT_MEM_GB = 48.0   # 이 프로세스의 GPU 메모리 상한 기본(GiB). 선례 GPU 시험(bf16·bs64·상한 70)의 최대 reserved 약 38.6 GiB(allocated 약 20.5 GiB)에 25 % 여유 — 선례 이전 기본 24 는 그보다 작아 OOM 반분이 잦아질 수 있었다(추정). 상한은 속도·자원일 뿐 identity 가 아니다
LOOKAHEAD = 2   # 특징 추출을 GPU 계산보다 앞서 해 두는 묶음 수
PREFETCH_MAX = 2   # prefetch 로 미리 둔 jobs 묶음(chunk) 수 상한 — qc_eval --overlap 은 chunk k 를 받아쓰기 직전에 k+1 을 미리 둔다(그 순간 k·k+1 두 개)


class _FirstBatch:
    """prefetch 가 미리 만든 첫 묶음 특징(Future 처럼 `.result()`) — 행 수가 transcribe 가 만들 묶음과 다르면 RuntimeError(조용히 다른 입력을 쓰지 않는다)."""

    def __init__(self, fut: Future, n: int) -> None:
        self.fut, self.n = fut, n

    def result(self) -> Any:
        m, feats = self.fut.result()
        if m != self.n:
            raise RuntimeError(f"prefetch 첫 묶음 행 수 {m} ≠ {self.n}")
        return feats


class WhisperGpuAdapter(AsrAdapter):
    """Whisper large-v3 GPU 받아쓰기. 옵션은 `--asr-option` 문자열(model·dtype·max_new_tokens·head_sec·batch_size·threads·io_workers·mem_gb)."""

    name = "whisper-gpu"
    version = "large-v3-gpu-1"
    PERF_KEYS = frozenset({"batch_size", "threads", "io_workers", "mem_gb"})   # 속도·자원만 바꾼다(받아쓰기 값 불변 — 추정). 나머지는 측정 의미

    def __init__(self, model: str = "openai/whisper-large-v3", dtype: str = "bfloat16", max_new_tokens: int | str = 256,
                 head_sec: float | str = 0.0, batch_size: int | str = 64, threads: int | str = 2, io_workers: int | str = 4,
                 mem_gb: float | str = DEFAULT_MEM_GB) -> None:
        """옵션(문자열 허용)을 형으로 바꿔 둔다 — 모델은 load() 때 읽는다. Raises: ConfigError(dtype 이 목록 밖 · 값이 숫자가 아님)."""
        if dtype not in DTYPES:
            raise ConfigError("--asr-option", f"dtype 은 {DTYPES} 중 하나여야 한다(받음: {dtype!r})")
        try:
            self.max_new_tokens = int(max_new_tokens)
            self.head_sec = float(head_sec)
            self.batch_size = max(1, int(batch_size))
            self.threads = max(1, int(threads))
            self.io_workers = max(1, int(io_workers))
            self.mem_gb = float(mem_gb)
        except (TypeError, ValueError) as e:
            raise ConfigError("--asr-option", f"숫자 옵션을 읽을 수 없다: {e}") from e
        self.model_id = model
        self.dtype = dtype
        self.oom_splits = 0           # 시험·로그용 — OOM 으로 묶음을 반으로 나눈 횟수
        self._resample: Any = None
        self._torch: Any = None
        self._proc: Any = None
        self._model: Any = None
        self._pf: dict[tuple[str, ...], tuple[list[Future], Future]] = {}   # prefetch(jobs 키 → (조각 Future 목록, 첫 묶음 Future))
        self._pf_read: ThreadPoolExecutor | None = None
        self._pf_feat: ThreadPoolExecutor | None = None

    def info(self) -> dict[str, Any]:
        """어댑터 설명(재현에 필요한 값). load() 전후로 같다 — 재표본기는 import 가능 여부로 정해지므로 load 와 무관하게 읽는다."""
        return {"name": self.name, "version": self.version, "model": self.model_id, "device": "cuda", "dtype": self.dtype,
                "max_new_tokens": self.max_new_tokens, "head_sec": self.head_sec, "resampler": _resampler()[0],
                "batch_size": self.batch_size, "threads": self.threads, "io_workers": self.io_workers, "mem_gb": self.mem_gb}

    def stats(self) -> dict[str, Any]:
        """실행 뒤 자원 기록(로그용 — info 에 넣지 않는다: 측정 의미가 아니고 load 뒤에야 안다)."""
        out: dict[str, Any] = {"oom_splits": self.oom_splits}
        if self._torch is not None:
            cuda = self._torch.cuda
            out["peak_allocated_mib"] = round(cuda.max_memory_allocated() / 2**20)
            out["peak_reserved_mib"] = round(cuda.max_memory_reserved() / 2**20)
        return out

    def load(self) -> None:
        """torch·transformers import + GPU 확인 + 모델 적재(오프라인 캐시 전제 — HF_HUB_OFFLINE 은 호출자가 준다). Raises: RuntimeError(CUDA 가 안 보임)."""
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        if not torch.cuda.is_available():
            raise RuntimeError("torch.cuda.is_available() == False — 컨테이너에 GPU 가 안 보인다(info 는 device=cuda 인데 CPU 로 도는 일을 막는다)")
        torch.set_num_threads(self.threads)
        self._torch = torch
        if self.mem_gb > 0:   # 같은 GPU 의 다른 프로세스를 보호 — 넘으면 이 프로세스가 OOM 을 내고 transcribe 가 묶음을 나눈다
            total = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1.0, self.mem_gb * 2**30 / total))
        self._proc = WhisperProcessor.from_pretrained(self.model_id)
        self._model = WhisperForConditionalGeneration.from_pretrained(
            self.model_id, torch_dtype=getattr(torch, self.dtype), attn_implementation="sdpa").to("cuda").eval()
        self._resample = _resampler()[1]
        log.info("Whisper GPU 적재: %s dtype=%s batch_size=%d io_workers=%d mem_gb=%g device=%s torch=%s", self.model_id, self.dtype, self.batch_size,
                 self.io_workers, self.mem_gb, torch.cuda.get_device_name(0), torch.__version__)

    def _segments(self, job: AsrJob) -> tuple[list[np.ndarray], str | None]:
        """한 건을 조각 목록으로. 읽기 실패는 ([], 사유) — 무음으로 대체해 GPU 에 올리지 않는다."""
        try:
            y = read_audio_16k(job.path, self.head_sec, self._resample)
        except Exception as e:   # noqa: BLE001 — 파일 없음·손상: 기록하고 이 건만 건너뛴다
            return [], f"{type(e).__name__}: {str(e)[:120]}"
        cuts = [0, len(y)] if self.head_sec else split_points(y)
        return [np.asarray(y[cuts[s]:cuts[s + 1]][:SR * 30], dtype=np.float32) for s in range(len(cuts) - 1)], None

    def _features(self, ys: list[np.ndarray]) -> Any:
        """조각 묶음 → 특징 텐서(CPU)."""
        return self._proc.feature_extractor(ys, sampling_rate=SR, return_tensors="pt").input_features

    def _generate(self, feats: Any) -> list[tuple[str, int]] | None:
        """한 번의 generate + 디코드 → 행별 (문장, 토큰 수). GPU 메모리 부족이면 None."""
        torch = self._torch
        try:
            with torch.no_grad():
                ids = self._model.generate(feats.to("cuda", getattr(torch, self.dtype)), language="ko", task="transcribe", num_beams=1,
                                           do_sample=False, max_new_tokens=self.max_new_tokens).cpu()
        except torch.cuda.OutOfMemoryError:
            return None
        texts = self._proc.batch_decode(ids, skip_special_tokens=True)
        ntok = (ids != self._proc.tokenizer.pad_token_id).sum(dim=1).tolist()
        return [(t, int(n)) for t, n in zip(texts, ntok, strict=True)]

    def _run(self, feats: Any) -> list[tuple[str, int]]:
        """OOM 이면 묶음을 반으로 나눠 다시 한다(행별 결과를 이어 붙인다 — 패딩 텐서를 잇지 않는다). 1행에서도 OOM 이면 예외."""
        rows = self._generate(feats)
        if rows is not None:
            return rows
        n = len(feats)
        self.oom_splits += 1
        log.warning("OOM_SPLIT rows=%d (누적 %d)", n, self.oom_splits)
        self._torch.cuda.empty_cache()
        if n <= 1:
            raise self._torch.cuda.OutOfMemoryError("1행에서도 GPU 메모리가 부족하다(mem_gb 를 늘리거나 다른 프로세스를 확인)")
        h = n // 2
        return self._run(feats[:h]) + self._run(feats[h:])

    def prefetch(self, jobs: Sequence[AsrJob]) -> None:
        """다음 `transcribe(jobs)` 의 읽기·재표본과 첫 묶음 특징 추출을 백그라운드로 시작한다(모듈 머리말 「미리 읽기」). 읽기 스레드는 io_workers 의 절반(최소 1) —
        GPU 계산 시간 안에 끝나면 되므로 넓게 펴서 메인(GPU 를 먹이는) 스레드와 CPU 를 덜 다툰다(추정). Raises: RuntimeError(load 전)."""
        if self._model is None:
            raise RuntimeError("load() 를 먼저 부를 것")
        if self._pf_read is None or self._pf_feat is None:
            self._pf_read = ThreadPoolExecutor(max_workers=max(1, self.io_workers // 2), thread_name_prefix="whisper-pf-read")
            self._pf_feat = ThreadPoolExecutor(max_workers=1, thread_name_prefix="whisper-pf-feat")
        key = tuple(j.key for j in jobs)
        self._drop(self._pf.pop(key, None))
        segs = [self._pf_read.submit(self._segments, j) for j in jobs]
        self._pf[key] = (segs, self._pf_feat.submit(self._first_features, segs))
        while len(self._pf) > PREFETCH_MAX:
            self._drop(self._pf.pop(next(iter(self._pf))))

    def _first_features(self, segs: list[Future]) -> tuple[int, Any]:
        """앞에서부터 조각을 batch_size 행까지 모아 특징을 만든다 → (행 수, 특징). 전부 모아도 batch_size 보다 적으면 전부(= transcribe 의 마지막 묶음과 같다)."""
        ys: list[np.ndarray] = []
        for f in segs:
            ys += f.result()[0]
            if len(ys) >= self.batch_size:
                break
        ys = ys[:self.batch_size]
        return len(ys), (self._features(ys) if ys else None)

    @staticmethod
    def _drop(entry: tuple[list[Future], Future] | None) -> None:
        """미리 읽기 하나를 버린다(시작 안 한 것은 취소 — 도는 것은 끝나고 버려진다)."""
        if entry is None:
            return
        for f in (*entry[0], entry[1]):
            f.cancel()

    def transcribe(self, jobs: Sequence[AsrJob]) -> list[AsrResult]:
        """jobs 순서대로 결과를 낸다. 한 번의 generate 는 조각 `batch_size` 행 이하. 읽기 실패 건은 text='' n_tok=None 과 err.
        같은 jobs 로 prefetch 해 둔 것이 있으면 그 읽기·첫 묶음 특징을 쓴다(조각·묶음 구성은 같다)."""
        if self._model is None:
            raise RuntimeError("load() 를 먼저 부를 것")
        pf = self._pf.pop(tuple(j.key for j in jobs), None) if self._pf else None
        rows: list[tuple[int, np.ndarray]] = []   # (jobs 안 위치, 조각) — 읽은 순서 = 묶음에 들어간 순서
        errs: dict[int, str] = {}
        texts: list[str] = []
        ntok: list[int] = []
        pending: deque[Future] = deque()          # 특징 추출 중이거나 끝난 묶음(GPU 차례 대기)

        def drain(keep: int) -> None:
            while len(pending) > keep:
                for t, n in self._run(pending.popleft().result()):
                    texts.append(t)
                    ntok.append(n)

        # 읽기 풀과 특징 풀을 나눈다 — 한 풀이면 특징 작업이 뒤 건의 읽기 뒤에 줄을 선다. 읽기는 GPU 계산 중에도 백그라운드로 계속된다.
        with ThreadPoolExecutor(max_workers=self.io_workers) as readers, ThreadPoolExecutor(max_workers=2) as extractors:
            start = 0                             # rows 에서 아직 특징 추출에 안 보낸 첫 위치
            read = (f.result() for f in pf[0]) if pf is not None else readers.map(self._segments, jobs)   # 둘 다 입력 순서를 지킨다(map · 미리 읽은 Future 목록)
            for i, (segs, err) in enumerate(read):
                if err:
                    errs[i] = err
                rows += [(i, s) for s in segs]
                while len(rows) - start >= self.batch_size:
                    pending.append(_FirstBatch(pf[1], self.batch_size) if pf is not None and start == 0 else
                                   extractors.submit(self._features, [s for _, s in rows[start:start + self.batch_size]]))
                    start += self.batch_size
                    drain(LOOKAHEAD)
            if start < len(rows):
                pending.append(_FirstBatch(pf[1], len(rows)) if pf is not None and start == 0 else
                               extractors.submit(self._features, [s for _, s in rows[start:]]))
            drain(0)
        by_job: dict[int, list[int]] = {}
        for k, (i, _) in enumerate(rows):
            by_job.setdefault(i, []).append(k)
        out: list[AsrResult] = []
        for i, j in enumerate(jobs):
            if i in errs:   # 계약: 실패하면 text='' 이고 err 에 사유(QE1-05)
                out.append(AsrResult(j.key, "", None, None, errs[i]))
                continue
            ks = by_job.get(i, [])
            out.append(AsrResult(j.key, " ".join(texts[k].strip() for k in ks).strip(), int(max((ntok[k] for k in ks), default=0)),
                                 round(sum(len(rows[k][1]) / SR for k in ks), 3), None))
        return out

    def close(self) -> None:
        """미리 읽기를 버리고(스레드 정리) 로그에 자원 기록을 남기고 모델 참조를 놓는다."""
        while self._pf:
            self._drop(self._pf.pop(next(iter(self._pf))))
        for ex in (self._pf_read, self._pf_feat):
            if ex is not None:
                ex.shutdown(wait=True, cancel_futures=True)
        self._pf_read = self._pf_feat = None
        if self._model is not None:
            log.info("Whisper GPU 종료 stats=%s", self.stats())
            if self._torch is not None:
                self._torch.cuda.empty_cache()
        self._model = self._proc = None
