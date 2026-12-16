"""어댑터 로더 (LLD §5). cfg.adapter(dotted path)로만 백엔드를 고른다."""

from __future__ import annotations

import importlib

from lib.config import TTSCfg
from lib.errors import ConfigError
from lib.tts.base import TTSAdapter

# 벤치 CLI 의 --backends 이름 → 어댑터 dotted path.
BACKENDS: dict[str, str] = {
    "qwen_tts": "lib.tts.qwen3.Qwen3VoiceCloneAdapter",
    "vllm_omni": "lib.tts.vllm_omni.VllmOmniAdapter",
    "sglang_omni": "lib.tts.sglang_omni.SglangOmniAdapter",
    "fake": "lib.tts.fake.FakeTTSAdapter",
}


def resolve_class(dotted: str) -> type[TTSAdapter]:
    """dotted path → TTSAdapter 하위 클래스. Raises: ConfigError."""
    mod_name, _, cls_name = dotted.rpartition(".")
    if not mod_name:
        raise ConfigError("tts.adapter", f"dotted path 가 아니다: {dotted!r}")
    try:
        mod = importlib.import_module(mod_name)
    except ImportError as e:
        raise ConfigError("tts.adapter", f"모듈 import 실패 {mod_name}: {e}") from e
    cls = getattr(mod, cls_name, None)
    if not (isinstance(cls, type) and issubclass(cls, TTSAdapter)):
        raise ConfigError("tts.adapter", f"{dotted} 는 TTSAdapter 하위 클래스가 아니다")
    return cls


def load_adapter(cfg: TTSCfg) -> TTSAdapter:
    """cfg.adapter 를 import 해 인스턴스를 만든다(load() 는 호출하지 않는다)."""
    return resolve_class(cfg.adapter)(cfg)
