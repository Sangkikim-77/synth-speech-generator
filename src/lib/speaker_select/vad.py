"""Silero VAD v5 (ONNX, CPU) 래퍼 + 발화 구간·앞뒤 잡음(간투사·숨) 검사.

선택 근거: Silero VAD 는 MIT·ONNX 단일 파일(2.3 MB)로 onnxruntime CPU 에서 실시간의 수백 배로 돈다.
webrtcvad 는 에너지 기반에 가까워 숨·잡음을 발화로 오판하기 쉽고, pyannote 는 torch+GPU 전제라 무겁다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SR = 16000
CHUNK = 512          # v5: 16 kHz 에서 32 ms
CONTEXT = 64         # v5 OnnxWrapper 가 앞에 붙이는 문맥 샘플 수


class SileroVAD:
    """silero_vad.onnx(v5) 프레임 확률 계산기. 스레드 1개로 연다(프로세스 병렬 전제)."""

    def __init__(self, model_path: str):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(model_path, sess_options=so, providers=["CPUExecutionProvider"])

    def probs(self, x16: np.ndarray) -> np.ndarray:
        """16 kHz 파형 → 32 ms 프레임별 발화 확률."""
        n = int(np.ceil(x16.size / CHUNK))
        pad = np.zeros(n * CHUNK, np.float32)
        pad[: x16.size] = x16
        state = np.zeros((2, 1, 128), np.float32)
        ctx = np.zeros((1, CONTEXT), np.float32)
        sr = np.array(SR, dtype=np.int64)
        out = np.empty(n, np.float32)
        for i in range(n):
            chunk = pad[i * CHUNK:(i + 1) * CHUNK][None, :]
            x = np.concatenate([ctx, chunk], axis=1)
            p, state = self.sess.run(None, {"input": x, "state": state, "sr": sr})
            out[i] = float(p.reshape(-1)[0])
            ctx = x[:, -CONTEXT:]
        return out


def segments(probs: np.ndarray, *, thr: float = 0.5, frame_sec: float = CHUNK / SR,
             min_gap_sec: float = 0.1, min_seg_sec: float = 0.05) -> list[tuple[float, float]]:
    """프레임 확률 → 발화 구간 [(start, end)] 초. 짧은 틈은 잇고 너무 짧은 구간은 버린다."""
    on = probs >= thr
    segs: list[list[float]] = []
    i, n = 0, len(on)
    while i < n:
        if on[i]:
            j = i
            while j < n and on[j]:
                j += 1
            s, e = i * frame_sec, j * frame_sec
            if segs and s - segs[-1][1] < min_gap_sec:
                segs[-1][1] = e
            else:
                segs.append([s, e])
            i = j
        else:
            i += 1
    return [(s, e) for s, e in segs if e - s >= min_seg_sec]


@dataclass
class SpeechLayout:
    onset: float                 # 본 발화 시작(초)
    offset: float                # 본 발화 끝(초)
    n_segments: int
    head_burst: bool             # 본 발화 앞에 짧게 떨어진 소리(간투사·숨 추정)
    tail_burst: bool             # 본 발화 뒤에 짧게 떨어진 소리
    max_gap: float               # 본 발화 내부 최장 무음(초)
    speech_ratio: float          # 본 발화 구간 중 VAD 발화 비율


def layout(segs: list[tuple[float, float]], *, burst_max_sec: float, burst_gap_sec: float,
           head_window_sec: float) -> SpeechLayout | None:
    """발화 구간 배치를 해석한다. 발화가 없으면 None.

    head_burst: 첫 구간이 head_window 안에서 시작하고 길이 ≤ burst_max, 다음 구간과 틈 ≥ burst_gap.
    (예: "음… 오늘은" → 0.3 s 짧은 소리 + 0.4 s 무음 + 본 발화) 끝쪽도 대칭(tail_burst).
    head/tail 로 판정된 구간은 본 발화에서 뺀다(트리밍 경계 계산용 — 판정 결과는 제외 사유로 쓴다).
    """
    if not segs:
        return None
    s = list(segs)
    head = tail = False
    if (len(s) >= 2 and s[0][0] <= head_window_sec and s[0][1] - s[0][0] <= burst_max_sec
            and s[1][0] - s[0][1] >= burst_gap_sec):
        head = True
        s = s[1:]
    if (len(s) >= 2 and s[-1][1] - s[-1][0] <= burst_max_sec
            and s[-1][0] - s[-2][1] >= burst_gap_sec):
        tail = True
        s = s[:-1]
    gaps = [b[0] - a[1] for a, b in zip(s, s[1:], strict=False)]
    span = s[-1][1] - s[0][0]
    voiced = sum(e - b for b, e in s)
    return SpeechLayout(onset=s[0][0], offset=s[-1][1], n_segments=len(s), head_burst=head,
                        tail_burst=tail, max_gap=max(gaps) if gaps else 0.0,
                        speech_ratio=voiced / span if span > 0 else 0.0)
