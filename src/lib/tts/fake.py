"""FakeTTSAdapter — 테스트·E2E·가짜 벤치용 결정적 백엔드 (LLD §5-3 말미)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from lib.config import TTSCfg
from lib.errors import TTSOutOfMemory
from lib.text import count_syllables
from lib.tts.base import SpeakerRef, SynthOutput, SynthRequest, TTSAdapter

FAKE_SR = 24000
EDGE_SIL_SEC = 0.1
MID_SIL_SEC = 0.5
TONE_HZ = 220.0


class FakeTTSAdapter(TTSAdapter):
    """0.1·sin(2π·220·t) 에 앞뒤 무음 100 ms. 유성 길이 = 음절 수 / rate.

    backend_options(fake): rate(음절/s, 6.0), kind("static"|"server"), fail_utt_ids,
    oom_when_k_gt, token_limit_utt_ids(→ 상한 길이까지 늘림), mid_silence_utt_ids(→ 중간 무음 500 ms),
    lead_silence_utt_ids(→ 앞 무음을 lead_silence_sec(기본 1.2 s)로 — nia000260 의 앞 무음 재현),
    delay_sec_per_utt, delay_sec_per_call, per_request_cap(bool), other_char_weight(0.5).
    같은 seed·입력 → 같은 출력.
    """

    BACKEND = "fake"

    def __init__(self, cfg: TTSCfg) -> None:
        """옵션을 읽는다. kind 가 server 면 EXEC_KIND 도 server."""
        super().__init__(cfg)
        o = self.options
        self.rate = float(o.get("rate", 6.0))
        self.EXEC_KIND = str(o.get("kind", "static"))
        self.fail_ids = set(o.get("fail_utt_ids", []))
        self.oom_when_k_gt = o.get("oom_when_k_gt")
        self.token_limit_ids = set(o.get("token_limit_utt_ids", []))
        self.mid_sil_ids = set(o.get("mid_silence_utt_ids", []))
        self.lead_sil_ids = set(o.get("lead_silence_utt_ids", []))
        self.lead_sil_sec = float(o.get("lead_silence_sec", 1.2))
        self.delay_per_utt = float(o.get("delay_sec_per_utt", 0.0))
        self.delay_per_call = float(o.get("delay_sec_per_call", 0.0))
        self.per_request_cap = bool(o.get("per_request_cap", self.EXEC_KIND == "server"))
        self.other_weight = float(o.get("other_char_weight", 0.5))
        self.loaded = False

    def load(self) -> None:
        """아무것도 올리지 않는다."""
        self.loaded = True

    def build_prompt(self, ref: SpeakerRef) -> Any:
        """화자 ID 를 프롬프트로 쓴다. ICL 이면 ref_text 필수."""
        self._require_ref_text(ref)
        return {"speaker_id": ref.speaker_id}

    @property
    def supports_per_request_cap(self) -> bool:
        """옵션 per_request_cap."""
        return self.per_request_cap

    def _voiced_sec(self, req: SynthRequest, cap: int) -> float:
        """유성 구간 길이. 상한(cap 토큰) 을 넘지 않는다."""
        cap_sec = cap / self.cfg.codec_frame_rate_hz
        if req.utt_id in self.token_limit_ids:
            return max(cap_sec - 2 * EDGE_SIL_SEC, 0.01)
        natural = count_syllables(req.text, self.other_weight) / self.rate
        return min(natural, max(cap_sec - 2 * EDGE_SIL_SEC, 0.01))

    def _render(self, req: SynthRequest, cap: int, seed: int) -> np.ndarray:
        """발화 파형 생성(결정적)."""
        voiced = self._voiced_sec(req, cap)
        rng = np.random.default_rng((seed + req.utt_id) % (2**63))
        amp = 0.1 * (1.0 + 0.05 * rng.uniform(-1.0, 1.0))
        t = np.arange(int(round(voiced * FAKE_SR))) / FAKE_SR
        tone = (amp * np.sin(2 * np.pi * TONE_HZ * t)).astype(np.float32)
        if req.utt_id in self.mid_sil_ids:
            half = len(tone) // 2
            tone = np.concatenate([tone[:half], np.zeros(int(MID_SIL_SEC * FAKE_SR), np.float32), tone[half:]])
        edge = np.zeros(int(EDGE_SIL_SEC * FAKE_SR), dtype=np.float32)
        lead = np.zeros(int(round(self.lead_sil_sec * FAKE_SR)), dtype=np.float32) if req.utt_id in self.lead_sil_ids else edge
        return np.concatenate([lead, tone, edge])

    def synthesize(self, prompt: Any, reqs: list[SynthRequest], seed: int) -> list[SynthOutput]:
        """결정적 합성. oom_when_k_gt 초과 시 TTSOutOfMemory."""
        if self.oom_when_k_gt is not None and len(reqs) > int(self.oom_when_k_gt):
            raise TTSOutOfMemory(f"fake OOM: k={len(reqs)} > {self.oom_when_k_gt}")
        delay = self.delay_per_call + self.delay_per_utt * len(reqs)
        if delay > 0:
            time.sleep(delay)
        batch_cap = max((r.token_cap for r in reqs), default=0)
        outs: list[SynthOutput] = []
        for r in reqs:
            if r.utt_id in self.fail_ids:
                outs.append(SynthOutput(r.utt_id, None, FAKE_SR, None, "fake failure"))
                continue
            cap = r.token_cap if self.per_request_cap else batch_cap
            outs.append(SynthOutput(r.utt_id, self._render(r, cap, seed), FAKE_SR, None, None))
        return outs

    def info(self) -> dict:
        """fake 메타."""
        d = super().info()
        d["library_version"] = "fake-1"
        return d
