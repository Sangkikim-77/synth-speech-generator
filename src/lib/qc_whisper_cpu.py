'Whisper large-v3 CPU 받아쓰기 어댑터 (LLD §12-3)'

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from lib.qc_asr import AsrAdapter, AsrJob, AsrResult

log = logging.getLogger(__name__)

SR = 16000
SEG_MAX = 29.5   # 이보다 길면 나눈다(Whisper 입력 창 30 s)
SEG_TGT = 27.0   # 나눌 때 조각 목표 길이


def split_points(y: np.ndarray, sr: int = SR) -> list[int]:
    """30 s 초과 소리를 조각 경계(샘플 번호)로 — 등분점 ±4 s 안에서 50 ms 창 에너지가 가장 낮은 곳. 조각은 모두 ≤ 30 s. 짧으면 [0, n]."""
    n = len(y)
    if n <= SEG_MAX * sr:
        return [0, n]
    k = math.ceil(n / (SEG_TGT * sr))
    win, hop = int(0.05 * sr), int(0.01 * sr)
    e = np.convolve(y.astype(np.float64) ** 2, np.ones(win), mode="valid")[::hop]
    cuts = [0]
    for i in range(1, k):
        c = i * n // k
        lo = max(cuts[-1] + sr, c - 4 * sr)
        hi = min(n - sr, c + 4 * sr, cuts[-1] + 30 * sr - win)
        a, b = lo // hop, max(lo // hop + 1, hi // hop)
        j = a + int(np.argmin(e[a:b])) if b <= len(e) and b > a else c // hop
        cuts.append(j * hop + win // 2)
    cuts.append(n)
    return cuts


def _resampler() -> tuple[str, Any]:
    """('soxr', fn) 또는 ('scipy', fn) — fn(y, sr_in) → 16 kHz float32."""
    try:
        import soxr  # type: ignore[import-not-found]

        return "soxr", lambda y, sr: soxr.resample(y, sr, SR, quality="HQ")
    except ImportError:
        from math import gcd

        from scipy.signal import resample_poly

        def f(y: np.ndarray, sr: int) -> np.ndarray:
            g = gcd(SR, sr)
            return resample_poly(y, SR // g, sr // g).astype(np.float32)

        return "scipy", f


def read_audio_16k(path: str | Path, head_sec: float = 0.0, resample: Any = None) -> np.ndarray:
    """FLAC 등을 읽어 mono 16 kHz float32 로. head_sec > 0 이면 앞 head_sec 초만. Raises: soundfile 오류(파일 없음·손상)."""
    import soundfile as sf

    y, sr = sf.read(str(path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR:
        y = (resample or _resampler()[1])(y, sr)
    y = np.asarray(y, dtype=np.float32)
    return y[:int(head_sec * SR)] if head_sec else y


class WhisperCpuAdapter(AsrAdapter):
    """Whisper large-v3 CPU(fp32) 받아쓰기. 옵션은 `--asr-option` 문자열(model·threads·batch_size·dtype·max_new_tokens·head_sec)."""

    name = "whisper-cpu"
    version = "large-v3-1"
    PERF_KEYS = frozenset({"threads", "batch_size"})   # 속도만 바꾼다(받아쓰기 값 불변 — 추정). 나머지(model·dtype·max_new_tokens·head_sec·resampler)는 측정 의미

    def __init__(self, model: str = "openai/whisper-large-v3", threads: int | str = 8, batch_size: int | str = 4,
                 dtype: str = "float32", max_new_tokens: int | str = 256, head_sec: float | str = 0.0) -> None:
        """옵션(문자열 허용)을 형으로 바꿔 둔다 — 모델은 load() 때 읽는다."""
        self.model_id = model
        self.threads = int(threads)
        self.batch_size = max(1, int(batch_size))
        self.dtype = dtype
        self.max_new_tokens = int(max_new_tokens)
        self.head_sec = float(head_sec)
        self._resample: Any = None
        self._resampler_name = ""
        self._torch: Any = None
        self._proc: Any = None
        self._model: Any = None

    def info(self) -> dict[str, Any]:
        """어댑터 설명(재현에 필요한 값)."""
        return {"name": self.name, "version": self.version, "model": self.model_id, "device": "cpu", "dtype": self.dtype,
                "max_new_tokens": self.max_new_tokens, "head_sec": self.head_sec, "batch_size": self.batch_size,
                "threads": self.threads, "resampler": self._resampler_name or _resampler()[0]}

    def load(self) -> None:
        """torch·transformers import + 모델 적재(오프라인 캐시 전제 — HF_HUB_OFFLINE 은 호출자가 준다)."""
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        torch.set_num_threads(self.threads)
        self._torch = torch
        self._proc = WhisperProcessor.from_pretrained(self.model_id)
        self._model = WhisperForConditionalGeneration.from_pretrained(
            self.model_id, torch_dtype=getattr(torch, self.dtype), attn_implementation="sdpa").to("cpu").eval()
        self._resampler_name, self._resample = _resampler()
        log.info("Whisper CPU 적재: %s threads=%d dtype=%s resampler=%s", self.model_id, self.threads, self.dtype, self._resampler_name)

    def _segments(self, job: AsrJob) -> tuple[list[np.ndarray], str | None]:
        """한 건을 조각 목록으로(읽기 실패는 (무음 1조각, 사유))."""
        try:
            y = read_audio_16k(job.path, self.head_sec, self._resample)
            err = None
        except Exception as e:   # noqa: BLE001 — 파일 없음·손상: 기록하고 무음으로 대체(선례와 같다)
            y, err = np.zeros(1600, dtype=np.float32), f"{type(e).__name__}: {str(e)[:120]}"
        cuts = [0, len(y)] if self.head_sec else split_points(y)
        return [np.asarray(y[cuts[s]:cuts[s + 1]][:SR * 30], dtype=np.float32) for s in range(len(cuts) - 1)], err

    def transcribe(self, jobs: Sequence[AsrJob]) -> list[AsrResult]:
        """jobs 순서대로 결과를 낸다(batch_size 건씩 묶어 generate). 읽기 실패 건은 err."""
        if self._model is None:
            raise RuntimeError("load() 를 먼저 부를 것")
        torch = self._torch
        out: list[AsrResult] = []
        for b in range(0, len(jobs), self.batch_size):
            part = jobs[b:b + self.batch_size]
            ys: list[np.ndarray] = []
            owner: list[int] = []
            errs: dict[int, str | None] = {}
            for i, j in enumerate(part):
                segs, errs[i] = self._segments(j)
                ys += segs
                owner += [i] * len(segs)
            feats = self._proc.feature_extractor(ys, sampling_rate=SR, return_tensors="pt").input_features
            with torch.no_grad():
                ids = self._model.generate(feats.to("cpu", getattr(torch, self.dtype)), language="ko", task="transcribe", num_beams=1,
                                           do_sample=False, max_new_tokens=self.max_new_tokens).cpu()
            texts = self._proc.batch_decode(ids, skip_special_tokens=True)
            ntok = (ids != self._proc.tokenizer.pad_token_id).sum(dim=1).tolist()
            for i, j in enumerate(part):
                idx = [k for k, o in enumerate(owner) if o == i]
                if errs[i]:   # 계약: 실패하면 text='' 이고 err 에 사유(무음 대체 입력에서 나온 환각 문장을 돌려주지 않는다 — QE1-05)
                    out.append(AsrResult(j.key, "", None, None, errs[i]))
                    continue
                out.append(AsrResult(j.key, " ".join(texts[k].strip() for k in idx).strip(), int(max(ntok[k] for k in idx)),
                                     round(sum(len(ys[k]) / SR for k in idx), 3), errs[i]))
        return out

    def close(self) -> None:
        """모델 참조를 놓는다."""
        self._model = self._proc = None
