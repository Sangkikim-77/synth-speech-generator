"""③ SGLang-Omni 어댑터 — 서버 + HTTP 클라이언트 (LLD §5-3, 비공식이라 커밋 고정 필수).

요청 스키마 근거(확인 — 고정 커밋 072753f8 소스 sglang_omni/serve/protocol.py CreateSpeechRequest):
POST /v1/audio/speech {model, input, language, ref_audio, ref_text, x_vector_only_mode,
max_new_tokens, seed, repetition_penalty, response_format}. 시험 합성 클라이언트
src/temp/sglang_trial/synth_client.py 의 base64 data URI 방식을 기본으로 따른다.
서버는 연속 배칭이라 발화별 token_cap 을 개별 적용한다(supports_per_request_cap=True).
생성 토큰 수 반환은 미확인 → n_tokens=None.
"""

from __future__ import annotations

import base64
import io
import mimetypes
import os
import shlex
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import requests
import soundfile as sf

from lib.config import TTSCfg
from lib.errors import ConfigError, TTSError, TTSLoadError
from lib.tts.base import SpeakerRef, SynthOutput, SynthRequest, TTSAdapter

GEN_FIELDS = ("temperature", "top_p", "top_k", "repetition_penalty")


def _data_uri(path: str) -> str:
    """오디오 파일 → data:<mime>;base64,... (시험 클라이언트와 같은 형식)."""
    mime = mimetypes.guess_type(path)[0] or "audio/flac"
    if path.lower().endswith(".flac"):
        mime = "audio/flac"
    return f"data:{mime};base64," + base64.b64encode(Path(path).read_bytes()).decode()


def data_uri_from_bytes(data: bytes, fmt: str | None = "flac") -> str:
    """오디오 바이트(DB BLOB) → data:<mime>;base64,... (파일 경로 방식과 같은 형식)."""
    return f"data:audio/{(fmt or 'flac').lower()};base64," + base64.b64encode(data).decode()


class SglangOmniAdapter(TTSAdapter):
    """backend_options(sglang_omni): commit(필수), base_url, model_id({model_size} 치환), launch_cmd,
    startup_timeout_sec, request_timeout_sec, ref_audio_transport("base64"|"path"), image, send_seed(기본 true)."""

    BACKEND = "sglang_omni"
    EXEC_KIND = "server"

    def __init__(self, cfg: TTSCfg) -> None:
        """commit 이 없으면 ConfigError(비공식 — 커밋 고정)."""
        super().__init__(cfg)
        o = self.options
        if not o.get("commit"):
            raise ConfigError("tts.backend_options.sglang_omni.commit", "비공식 백엔드라 커밋 고정 필수")
        self.commit = str(o["commit"])
        self.base_url = str(o.get("base_url", "http://127.0.0.1:8000")).rstrip("/")
        self.model_id = str(o.get("model_id", cfg.tts_model)).format(model_size=cfg.model_size)
        self.request_timeout = float(o.get("request_timeout_sec", 900))
        self.startup_timeout = float(o.get("startup_timeout_sec", 1500))
        self.send_seed = bool(o.get("send_seed", True))   # false: 재현 강제 안 함 — seed 를 요청에 싣지 않는다
        self.transport = str(o.get("ref_audio_transport", "base64"))
        if self.transport not in ("base64", "path"):
            raise ConfigError("tts.backend_options.sglang_omni.ref_audio_transport", "base64|path")
        self._local = threading.local()
        self._proc: subprocess.Popen | None = None

    # ------------------------------------------------------------ 서버 수명

    def _session(self) -> requests.Session:
        """쓰레드별 keep-alive 세션."""
        s = getattr(self._local, "session", None)
        if s is None:
            s = requests.Session()
            self._local.session = s
        return s

    def _healthy(self) -> bool:
        """GET /health 가 200 인가."""
        try:
            return self._session().get(self.base_url + "/health", timeout=5).status_code == 200
        except requests.RequestException:
            return False

    def _launch(self) -> None:
        """launch_cmd 가 있으면 서버를 띄운다(프로세스 그룹 단위로 관리)."""
        cmd = self.options.get("launch_cmd")
        if not cmd:
            return
        fmt = {
            "model_id": self.model_id,
            "model_size": self.cfg.model_size,
            "port": self.base_url.rsplit(":", 1)[-1],
            "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
        }
        argv = shlex.split(cmd.format(**fmt)) if isinstance(cmd, str) else [str(a).format(**fmt) for a in cmd]
        self._proc = subprocess.Popen(argv, start_new_session=True)  # noqa: S603 - config 가 준 명령

    def load(self) -> None:
        """(필요 시 서버 기동 후) /health 대기, /v1/models 로 모델 일치 확인. Raises: TTSLoadError."""
        self._launch()
        deadline = time.monotonic() + (self.startup_timeout if self._proc else 5.0)
        while not self._healthy():
            if self._proc is not None and self._proc.poll() is not None:
                raise TTSLoadError(f"서버 프로세스 종료(exit {self._proc.returncode})")
            if time.monotonic() > deadline:
                self.close()
                raise TTSLoadError(f"서버 health 실패: {self.base_url}")
            time.sleep(1.0)
        try:
            r = self._session().get(self.base_url + "/v1/models", timeout=10)
        except requests.RequestException:
            return
        if r.status_code == 200 and self.model_id not in r.text:
            self.close()
            raise TTSLoadError(f"서버가 {self.model_id} 가 아닌 모델을 서빙 중: {r.text[:200]}")

    def close(self) -> None:
        """띄운 서버를 종료(TERM → 30 s → KILL)."""
        if self._proc is None or self._proc.poll() is not None:
            return
        try:
            os.killpg(self._proc.pid, signal.SIGTERM)
            self._proc.wait(timeout=30)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(self._proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    # ------------------------------------------------------------ 합성

    def build_prompt(self, ref: SpeakerRef) -> Any:
        """요청 본문에 넣을 화자 필드(base64 는 화자당 1회만 인코딩)."""
        self._require_ref_text(ref)
        if self.transport == "path":
            if not ref.ref_audio_path:
                raise ValueError(f"화자 {ref.speaker_id}: ref_audio_transport=path 인데 ref_audio_path 가 없다")
            audio = ref.ref_audio_path
        elif ref.ref_audio_bytes is not None:   # 정본 = DB BLOB(작업자가 읽어 sha256 확인 후 채운다)
            audio = data_uri_from_bytes(ref.ref_audio_bytes, ref.ref_audio_format)
        elif ref.ref_audio_path:                # 벤치·파일 기반 호출
            audio = _data_uri(ref.ref_audio_path)
        else:
            raise ValueError(f"화자 {ref.speaker_id}: 참조 음성 바이트도 경로도 없다")
        prompt: dict[str, Any] = {"ref_audio": audio}
        if ref.ref_text:
            prompt["ref_text"] = ref.ref_text
        if self.cfg.prompt_mode == "x_vector_only":
            prompt["x_vector_only_mode"] = True
        return prompt

    @property
    def supports_per_request_cap(self) -> bool:
        """서버 연속 배칭 — 발화별 상한."""
        return True

    def _one(self, prompt: dict, req: SynthRequest, seed: int) -> SynthOutput:
        """발화 1개 요청. 실패는 error 로 돌려준다(OOM 은 'oom:' 접두)."""
        body: dict[str, Any] = {
            "model": self.model_id,
            "input": req.text,
            "language": self.cfg.language,
            "response_format": "wav",
            "max_new_tokens": req.token_cap,
            **prompt,
        }
        if self.send_seed:
            body["seed"] = int(seed % (2**31))
        for k in GEN_FIELDS:
            if k in self.cfg.generation_kwargs:
                body[k] = self.cfg.generation_kwargs[k]
        try:
            r = self._session().post(
                self.base_url + "/v1/audio/speech", json=body, timeout=self.request_timeout
            )
        except requests.RequestException as e:
            return SynthOutput(req.utt_id, None, 0, None, f"http: {e}")
        if r.status_code != 200:
            text = r.text[:300]
            tag = "oom: " if "out of memory" in text.lower() else f"http {r.status_code}: "
            return SynthOutput(req.utt_id, None, 0, None, tag + text)
        try:
            wav, sr = sf.read(io.BytesIO(r.content), dtype="float32")
        except Exception as e:  # noqa: BLE001
            return SynthOutput(req.utt_id, None, 0, None, f"decode: {e}")
        if wav.ndim != 1:
            return SynthOutput(req.utt_id, None, int(sr), None, f"다채널 응답 {wav.shape}")
        return SynthOutput(req.utt_id, np.asarray(wav, np.float32), int(sr), None, None)

    def synthesize(self, prompt: Any, reqs: list[SynthRequest], seed: int) -> list[SynthOutput]:
        """발화별 순차 요청(동시성은 호출부 쓰레드가 만든다). 전부 연결 실패면 TTSError."""
        outs = [self._one(prompt, r, seed) for r in reqs]
        if outs and all(o.error and o.error.startswith("http: ") for o in outs):
            raise TTSError(f"서버 연결 실패: {outs[0].error}")
        return outs

    def info(self) -> dict:
        """commit·이미지 포함."""
        d = super().info()
        d["commit"] = self.commit
        d["library_version"] = self.options.get("image")
        d["model_id"] = self.model_id
        d["send_seed"] = self.send_seed   # false 면 DB 의 seed 열은 서버에 적용되지 않은 값(기록용)
        return d
