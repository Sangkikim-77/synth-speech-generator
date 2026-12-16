"""lib.tts.registry — KPI-TT-01."""

from __future__ import annotations

import dataclasses

import pytest

from lib.errors import ConfigError
from lib.tts.fake import FakeTTSAdapter
from lib.tts.qwen3 import Qwen3VoiceCloneAdapter
from lib.tts.registry import BACKENDS, load_adapter, resolve_class
from lib.tts.sglang_omni import SglangOmniAdapter


def test_load_adapter_by_path(app_cfg):
    """KPI-TT-01: config dotted path 만 바꿔 백엔드 전환(호출부 코드 변경 0)."""
    expect = {"fake": FakeTTSAdapter, "qwen_tts": Qwen3VoiceCloneAdapter, "sglang_omni": SglangOmniAdapter}
    for name, cls in expect.items():
        a = load_adapter(dataclasses.replace(app_cfg.tts, adapter=BACKENDS[name]))
        assert type(a) is cls and a.BACKEND == name
    with pytest.raises(NotImplementedError):
        load_adapter(dataclasses.replace(app_cfg.tts, adapter=BACKENDS["vllm_omni"]))


@pytest.mark.parametrize("bad", ["nodots", "lib.tts.nope.X", "lib.tts.fake.Missing", "lib.config.AppConfig"])
def test_bad_adapter_paths(bad):
    """잘못된 dotted path 는 ConfigError."""
    with pytest.raises(ConfigError):
        resolve_class(bad)
