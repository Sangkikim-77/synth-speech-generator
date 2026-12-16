'① 공식 qwen-tts voice clone(Base) 어댑터'

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np

from lib.errors import TTSError, TTSLoadError, TTSOutOfMemory
from lib.tts.base import SpeakerRef, SynthOutput, SynthRequest, TTSAdapter


def resolve_hf_snapshot(model_path: str) -> str:
    """HF 캐시 models--*/ 디렉토리면 refs/main 이 가리키는 스냅샷으로 해석한다(synth-flow 9차 수정).

    이미 스냅샷(또는 일반 모델 디렉토리)이면 그대로. Raises: FileNotFoundError.
    """
    p = Path(model_path)
    if not p.is_dir():
        raise FileNotFoundError(f"모델 경로 없음: {model_path}")
    ref = p / "refs" / "main"
    if ref.is_file():
        snap = p / "snapshots" / ref.read_text().strip()
        if snap.is_dir():
            return str(snap)
    snaps = sorted((p / "snapshots").glob("*")) if (p / "snapshots").is_dir() else []
    if snaps:
        return str(snaps[-1])
    return str(p)


def is_cuda_oom(exc: BaseException) -> bool:
    """CUDA OOM 인가(torch.OutOfMemoryError 또는 메시지)."""
    return type(exc).__name__ in ("OutOfMemoryError", "CudaOutOfMemoryError") or (
        "out of memory" in str(exc).lower()
    )


class Qwen3VoiceCloneAdapter(TTSAdapter):
    """프로세스 내 모델, HF generate 정적 배치 — supports_per_request_cap=False."""

    BACKEND = "qwen_tts"
    EXEC_KIND = "static"

    def __init__(self, cfg: Any) -> None:
        """모델은 load() 에서 올린다."""
        super().__init__(cfg)
        self.model: Any = None
        self._torch: Any = None
        self._lib_version: str | None = None

    def load(self) -> None:
        """Qwen3TTSModel.from_pretrained(device_map=cuda, dtype, attn_implementation)."""
        path = resolve_hf_snapshot(self.cfg.model_path)
        try:
            import torch  # noqa: PLC0415
            from qwen_tts import Qwen3TTSModel  # noqa: PLC0415
        except ImportError as e:
            raise TTSLoadError(f"qwen_tts/torch import 실패: {e}") from e
        self._torch = torch
        try:
            import importlib.metadata as md  # noqa: PLC0415

            self._lib_version = md.version("qwen-tts")
        except Exception:  # noqa: BLE001 - 버전 조회 실패는 치명적이지 않다
            self._lib_version = None
        dtype = getattr(torch, self.cfg.dtype, None)
        if dtype is None:
            raise TTSLoadError(f"알 수 없는 dtype {self.cfg.dtype}")
        n_threads = os.environ.get("OMP_NUM_THREADS")
        if n_threads and n_threads.isdigit():
            torch.set_num_threads(int(n_threads))
        try:
            self.model = Qwen3TTSModel.from_pretrained(
                path,
                device_map=self.options.get("device_map", "cuda"),
                dtype=dtype,
                attn_implementation=self.cfg.attn_implementation,
            )
        except Exception as e:  # noqa: BLE001
            raise TTSLoadError(f"모델 로드 실패({path}): {e}") from e

    def build_prompt(self, ref: SpeakerRef) -> Any:
        """create_voice_clone_prompt(ref_audio=[path], ref_text=[t], x_vector_only_mode=[bool]).

        반환이 리스트면 첫 항목을 프롬프트로 쓴다(서브배치마다 [prompt]*k 로 복제).
        """
        self._require_ref_text(ref)
        if self.model is None:
            raise TTSError("load() 전에 build_prompt 호출")
        items = self.model.create_voice_clone_prompt(
            ref_audio=[ref.ref_audio_path],
            ref_text=[ref.ref_text or ""],
            x_vector_only_mode=[self.cfg.prompt_mode == "x_vector_only"],
        )
        if isinstance(items, list | tuple):
            if len(items) != 1:
                raise TTSError(f"프롬프트 1개를 기대했으나 {len(items)}개")
            return items[0]
        return items

    def _seed(self, seed: int) -> None:
        """torch·numpy·random seed 설정."""
        random.seed(seed)
        np.random.seed(seed % (2**32))
        if self._torch is not None:
            self._torch.manual_seed(seed)

    def synthesize(self, prompt: Any, reqs: list[SynthRequest], seed: int) -> list[SynthOutput]:
        """generate_voice_clone(text=[..], language=[..], voice_clone_prompt=[prompt]*k,
        max_new_tokens=max(token_cap), **generation_kwargs) → (wavs, sr)."""
        if self.model is None:
            raise TTSError("load() 전에 synthesize 호출")
        if not reqs:
            return []
        k = len(reqs)
        self._seed(seed)
        try:
            wavs, sr = self.model.generate_voice_clone(
                text=[r.text for r in reqs],
                language=[self.cfg.language] * k,
                voice_clone_prompt=[prompt] * k,
                max_new_tokens=max(r.token_cap for r in reqs),
                **self.cfg.generation_kwargs,
            )
        except Exception as e:  # noqa: BLE001
            if is_cuda_oom(e):
                raise TTSOutOfMemory(str(e)) from e
            raise TTSError(f"generate_voice_clone 실패: {e}") from e
        if len(wavs) != k:
            raise TTSError(f"결과 수 {len(wavs)} ≠ 요청 {k}")
        outs = []
        for r, w in zip(reqs, wavs, strict=True):
            arr = w.detach().float().cpu().numpy() if hasattr(w, "detach") else np.asarray(w, np.float32)
            arr = np.asarray(arr, dtype=np.float32).reshape(-1)
            err = None if arr.size else "빈 오디오"
            outs.append(SynthOutput(r.utt_id, arr if arr.size else None, int(sr), None, err))
        return outs

    def info(self) -> dict:
        """qwen-tts 버전 포함."""
        d = super().info()
        d["library_version"] = self._lib_version
        d["attn_implementation"] = self.cfg.attn_implementation
        return d
