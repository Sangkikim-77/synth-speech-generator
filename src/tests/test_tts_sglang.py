"""lib.tts.sglang_omni — 가짜 서버로 요청 본문·오류 매핑·서버 수명 검증."""

from __future__ import annotations

import base64
import dataclasses
import socket
import sys

import pytest

from lib.errors import ConfigError, TTSError, TTSLoadError
from lib.tts.base import SpeakerRef, SynthRequest
from lib.tts.sglang_omni import SglangOmniAdapter
from tests import sglang_stub
from tests.conftest import PROJECT, write_ref_audio

COMMIT = "072753f80709d81f3af4f1a77a1c048a81fbe4bd"


def _cfg(app_cfg, **opts):
    base = {"commit": COMMIT, "model_id": "Qwen/Qwen3-TTS-12Hz-{model_size}-Base", **opts}
    return dataclasses.replace(app_cfg.tts, model_size="0.6B", backend_options={"sglang_omni": base})


@pytest.fixture
def server():
    srv, bodies, mode = sglang_stub.serve()
    yield f"http://127.0.0.1:{srv.server_address[1]}", bodies, mode
    srv.shutdown()


def test_requires_commit_and_valid_transport(app_cfg):
    """커밋 고정이 없으면 ConfigError(비공식 백엔드), transport 는 base64|path."""
    with pytest.raises(ConfigError):
        SglangOmniAdapter(dataclasses.replace(app_cfg.tts, backend_options={}))
    with pytest.raises(ConfigError):
        SglangOmniAdapter(_cfg(app_cfg, ref_audio_transport="s3"))


def test_request_body_and_audio(app_cfg, server, tmp_path):
    """요청 본문: 발화별 max_new_tokens=token_cap·seed·ref_audio(base64)·repetition_penalty, 응답 → float32 24 kHz."""
    url, bodies, _ = server
    a = SglangOmniAdapter(_cfg(app_cfg, base_url=url))
    a.load()
    ref = write_ref_audio(tmp_path / "r.flac")
    p = a.build_prompt(SpeakerRef("s", str(ref), "참조"))
    assert p["ref_audio"].startswith("data:audio/flac;base64,")
    assert base64.b64decode(p["ref_audio"].split(",", 1)[1]) == ref.read_bytes()
    outs = a.synthesize(p, [SynthRequest(5, "안녕하세요", 40), SynthRequest(6, "반갑습니다 여러분", 90)], seed=2**40 + 3)
    assert [o.utt_id for o in outs] == [5, 6] and all(o.error is None and o.sample_rate == 24000 for o in outs)
    b = bodies[-1]
    assert b["max_new_tokens"] == 90 and bodies[-2]["max_new_tokens"] == 40
    assert b["model"] == "Qwen/Qwen3-TTS-12Hz-0.6B-Base" and b["language"] == "Korean"
    assert b["ref_text"] == "참조" and b["repetition_penalty"] == 1.05 and 0 <= b["seed"] < 2**31
    assert "x_vector_only_mode" not in b
    assert a.supports_per_request_cap and a.info()["commit"] == COMMIT
    a.close()


def test_x_vector_only_and_path_transport(app_cfg, server):
    """x_vector_only 모드는 플래그를, path 전송은 경로 그대로를 보낸다(ICL 아니면 ref_text 없어도 됨)."""
    url, _, _ = server
    cfg = dataclasses.replace(_cfg(app_cfg, base_url=url, ref_audio_transport="path"), prompt_mode="x_vector_only")
    a = SglangOmniAdapter(cfg)
    p = a.build_prompt(SpeakerRef("s", "/srv/ref.flac", None))
    assert p == {"ref_audio": "/srv/ref.flac", "x_vector_only_mode": True}
    icl = SglangOmniAdapter(_cfg(app_cfg, base_url=url))
    with pytest.raises(ValueError):
        icl.build_prompt(SpeakerRef("s", "/srv/ref.flac", None))


def test_error_mapping(app_cfg, server):
    """HTTP 오류·OOM·디코드 실패·다채널은 발화별 error, 전부 연결 실패면 TTSError."""
    url, _, mode = server
    a = SglangOmniAdapter(_cfg(app_cfg, base_url=url))
    p = {"ref_audio": "x", "ref_text": "t"}
    req = [SynthRequest(1, "가나다", 40)]
    mode.update(status=500, text="CUDA out of memory")
    assert a.synthesize(p, req, 0)[0].error.startswith("oom: ")
    mode.update(status=400, text="bad")
    assert a.synthesize(p, req, 0)[0].error.startswith("http 400")
    mode.clear()
    mode["garbage"] = True
    assert a.synthesize(p, req, 0)[0].error.startswith("decode")
    mode.clear()
    mode["stereo"] = True
    assert "다채널" in a.synthesize(p, req, 0)[0].error
    dead = SglangOmniAdapter(_cfg(app_cfg, base_url="http://127.0.0.1:9", request_timeout_sec=2))
    with pytest.raises(TTSError):
        dead.synthesize(p, req, 0)


def test_load_health_and_model_check(app_cfg, server):
    """외부 서버: health 실패 → TTSLoadError, 다른 모델 서빙 → TTSLoadError."""
    url, _, _ = server
    with pytest.raises(TTSLoadError):
        SglangOmniAdapter(_cfg(app_cfg, base_url="http://127.0.0.1:9")).load()
    other = SglangOmniAdapter(dataclasses.replace(_cfg(app_cfg, base_url=url), model_size="1.7B"))
    with pytest.raises(TTSLoadError):
        other.load()


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_launch_cmd_starts_and_stops_server(app_cfg):
    """launch_cmd: 서버 프로세스를 띄워 health 대기 후 close() 로 종료. 즉시 죽는 명령은 TTSLoadError."""
    port = _free_port()
    cmd = [sys.executable, "-m", "tests.sglang_stub", "--port", "{port}", "--model", "{model_id}"]
    import os
    env_pp = os.environ.get("PYTHONPATH", "")
    os.environ["PYTHONPATH"] = f"{PROJECT / 'src'}:{env_pp}"
    try:
        a = SglangOmniAdapter(_cfg(app_cfg, base_url=f"http://127.0.0.1:{port}", launch_cmd=cmd, startup_timeout_sec=30))
        a.load()
        assert a._proc is not None and a._proc.poll() is None
        a.close()
        assert a._proc.poll() is not None
        a.close()  # 두 번째 close 는 무해
        bad = SglangOmniAdapter(_cfg(app_cfg, base_url=f"http://127.0.0.1:{_free_port()}",
                                     launch_cmd=f"{sys.executable} -c 'raise SystemExit(4)'", startup_timeout_sec=30))
        with pytest.raises(TTSLoadError):
            bad.load()
    finally:
        os.environ["PYTHONPATH"] = env_pp


def test_sampling_fields_and_seed_not_sent_when_disabled(app_cfg, server, tmp_path):
    'test tts sglang'
    url, bodies, _ = server
    assert app_cfg.tts.backend_options["sglang_omni"]["send_seed"] is False
    cfg = dataclasses.replace(app_cfg.tts, model_size="0.6B", backend_options={"sglang_omni": {
        **app_cfg.tts.backend_options["sglang_omni"], "base_url": url}})
    a = SglangOmniAdapter(cfg)
    a.load()
    p = a.build_prompt(SpeakerRef("s", str(write_ref_audio(tmp_path / "r.flac")), "참조"))
    a.synthesize(p, [SynthRequest(1, "안녕하세요", 40)], seed=123)
    b = bodies[-1]
    assert "seed" not in b
    assert (b["temperature"], b["top_k"], b["top_p"], b["repetition_penalty"]) == (0.9, 50, 1.0, 1.05)
    assert a.info()["send_seed"] is False
    on = SglangOmniAdapter(_cfg(app_cfg, base_url=url, send_seed=True))
    on.synthesize(p, [SynthRequest(2, "안녕하세요", 40)], seed=123)
    assert bodies[-1]["seed"] == 123 and on.info()["send_seed"] is True
