"""SGLang-Omni 서버 흉내(테스트용). /health · /v1/models · /v1/audio/speech.

python -m tests.sglang_stub --port N [--model M] 로도 띄울 수 있다(launch_cmd 경로 시험).
"""

from __future__ import annotations

import argparse
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import soundfile as sf


def make_handler(model: str, bodies: list, mode: dict):
    """요청 본문을 bodies 에 쌓는 핸들러. mode['status'] 로 오류 응답을 흉내낸다."""

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # 조용히
            pass

        def _send(self, code: int, data: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # noqa: N802
            if self.path == "/health":
                self._send(200, b"ok", "text/plain")
            elif self.path == "/v1/models":
                self._send(200, json.dumps({"data": [{"id": model}]}).encode(), "application/json")
            else:
                self._send(404, b"", "text/plain")

        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            bodies.append(body)
            st = mode.get("status", 200)
            if st != 200:
                self._send(st, mode.get("text", "err").encode(), "text/plain")
                return
            if mode.get("garbage"):
                self._send(200, b"not a wav", "audio/wav")
                return
            sec = max(0.3, len(body["input"]) / 6.0)
            t = np.arange(int(sec * mode.get("sr", 24000))) / mode.get("sr", 24000)
            y = 0.1 * np.sin(2 * np.pi * 220 * t)
            if mode.get("stereo"):
                y = np.stack([y, y], axis=1)
            buf = io.BytesIO()
            sf.write(buf, y.astype(np.float32), mode.get("sr", 24000), format="WAV")
            self._send(200, buf.getvalue(), "audio/wav")

    return H


def serve(port: int = 0, model: str = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"):
    """백그라운드 서버 기동 → (server, bodies, mode)."""
    bodies: list = []
    mode: dict = {}
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(model, bodies, mode))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, bodies, mode


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-TTS-12Hz-0.6B-Base")
    a = ap.parse_args()
    s, _, _ = serve(a.port, a.model)
    threading.Event().wait()
