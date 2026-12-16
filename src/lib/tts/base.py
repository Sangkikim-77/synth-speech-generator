"""TTSAdapter 인터페이스 (LLD §5). 작업자·planner·벤치는 백엔드를 모른다."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from lib.config import TTSCfg


@dataclass(frozen=True)
class SpeakerRef:
    """화자 참조 음성. 정본은 DB 의 BLOB 이다 — 작업자는 배치 시작 때 DB 에서 읽어 ref_audio_bytes 를 채운다.

    ref_audio_path 는 참고용(등록 당시 호스트 경로, NULL 가능)이고 파일 기반 백엔드(qwen_tts, ref_audio_transport=path)와
    벤치만 쓴다. ref_audio_bytes 가 있으면 어댑터는 그것을 쓴다(파일을 읽지 않는다).
    """

    speaker_id: str
    ref_audio_path: str | None
    ref_text: str | None
    ref_audio_bytes: bytes | None = field(default=None, repr=False, compare=False)
    ref_audio_format: str | None = None
    ref_audio_sha256: str | None = None


@dataclass(frozen=True)
class SynthRequest:
    """발화 한 개 요청. token_cap = 텍스트 길이 기반 생성 상한(LLD §7-3)."""

    utt_id: int
    text: str
    token_cap: int


@dataclass
class SynthOutput:
    """발화 한 개 결과. 개별 실패는 error 로 표시한다."""

    utt_id: int
    audio: np.ndarray | None
    sample_rate: int
    n_tokens: int | None
    error: str | None


def backend_options_for(cfg: TTSCfg, backend: str) -> dict:
    """backend_options 에서 이 백엔드의 dict 를 고른다.

    backend_options 가 {backend 이름: dict} 형태(벤치에서 여러 백엔드를 한 config 로 돌릴 때)면
    그 하위 dict, 아니면 전체를 그대로 쓴다.
    """
    opts = cfg.backend_options or {}
    sub = opts.get(backend)
    return dict(sub) if isinstance(sub, dict) else dict(opts)


class TTSAdapter(ABC):
    """TTS 백엔드 어댑터.

    EXEC_KIND: "static"(프로세스 내 정적 배치 — 서브배치 k 로 호출) | "server"(연속 배칭 서버 —
    동시성 C 로 발화별 호출). 벤치 격자 구성과 러너가 이 값을 본다.
    """

    BACKEND: str = "abstract"
    EXEC_KIND: str = "static"

    def __init__(self, cfg: TTSCfg) -> None:
        """cfg: tts 절. 백엔드별 옵션은 backend_options_for(cfg, BACKEND)."""
        self.cfg = cfg
        self.options = backend_options_for(cfg, self.BACKEND)

    @abstractmethod
    def load(self) -> None:
        """모델을 GPU 에 올리거나 서버 연결을 확인한다. Raises: FileNotFoundError, TTSLoadError."""

    @abstractmethod
    def build_prompt(self, ref: SpeakerRef) -> Any:
        """화자 프롬프트. Raises: ValueError(prompt_mode='icl' 인데 ref_text 없음)."""

    def export_prompt(self, ref: SpeakerRef, out_dir: Path) -> Path | None:
        """화자 프롬프트 디스크 사전계산. 미지원 백엔드는 None."""
        return None

    @property
    def supports_per_request_cap(self) -> bool:
        """발화별 token_cap 을 개별 적용하면 True. False 면 서브배치 max(token_cap)."""
        return False

    @property
    def supports_n_tokens(self) -> bool:
        """생성 토큰 수를 돌려주면 True."""
        return False

    @abstractmethod
    def synthesize(self, prompt: Any, reqs: list[SynthRequest], seed: int) -> list[SynthOutput]:
        """reqs 순서대로 결과(len 동일). Raises: TTSOutOfMemory, TTSError."""

    def close(self) -> None:
        """자원 해제(서버 종료 등). 기본은 아무것도 하지 않는다."""
        return None

    def info(self) -> dict:
        """메타데이터 계약(R10) — gen_configs.params_json 과 벤치 run_meta 에 들어간다."""
        return {
            "tts_model": self.cfg.tts_model,
            "backend": self.BACKEND,
            "model_size": self.cfg.model_size,
            "prompt_mode": self.cfg.prompt_mode,
            "adapter": f"{type(self).__module__}.{type(self).__qualname__}",
            "library_version": None,
            "commit": None,
        }

    def _require_ref_text(self, ref: SpeakerRef) -> None:
        """ICL 모드에서 ref_text 가 없으면 ValueError."""
        if self.cfg.prompt_mode == "icl" and not (ref.ref_text and ref.ref_text.strip()):
            raise ValueError(f"prompt_mode=icl 인데 화자 {ref.speaker_id} 의 ref_text 가 없다")
