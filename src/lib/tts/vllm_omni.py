"""② vLLM-Omni 어댑터 — 2차 슬라이스 (LLD §5-3). 인터페이스 자리만 둔다.

참조 구현: /data/homin.ryu/vllm-omni_qwen3-tts_v0/src/qwen3tts_batch/worker.py (이식 예정).
"""

from __future__ import annotations

from typing import Any

from lib.config import TTSCfg
from lib.tts.base import SpeakerRef, SynthOutput, SynthRequest, TTSAdapter

NOT_YET = "vllm_omni 백엔드는 2차 슬라이스 — 아직 구현되지 않았다(LLD §5-3)"


class VllmOmniAdapter(TTSAdapter):
    """프로세스 내 오프라인 엔진(GPU 당 1 인스턴스, c=128) — 미구현."""

    BACKEND = "vllm_omni"
    EXEC_KIND = "server"

    def __init__(self, cfg: TTSCfg) -> None:
        """미구현이므로 즉시 NotImplementedError."""
        raise NotImplementedError(NOT_YET)

    def load(self) -> None:  # pragma: no cover - 생성자가 막는다
        """미구현."""
        raise NotImplementedError(NOT_YET)

    def build_prompt(self, ref: SpeakerRef) -> Any:  # pragma: no cover
        """미구현."""
        raise NotImplementedError(NOT_YET)

    def synthesize(self, prompt: Any, reqs: list[SynthRequest], seed: int) -> list[SynthOutput]:  # pragma: no cover
        """미구현."""
        raise NotImplementedError(NOT_YET)
