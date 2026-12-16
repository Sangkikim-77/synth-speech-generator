"""화자 임베딩 — wespeaker ONNX (VoxCeleb 학습 CAM++ / ResNet293), CPU.

특징량은 wespeaker 참조 구현과 같다: 16 kHz, 파형 × 2^15, Kaldi fbank 80 mel(25/10 ms, hamming,
dither 0), 발화 단위 평균 차감(CMN). ONNX 입력 [B, T, 80] → 임베딩 [B, D].
"""

from __future__ import annotations

import numpy as np


def fbank(x16: np.ndarray) -> np.ndarray:
    import torch
    import torchaudio.compliance.kaldi as kaldi

    wav = torch.from_numpy(x16.astype(np.float32) * (1 << 15))[None, :]
    feats = kaldi.fbank(wav, num_mel_bins=80, frame_length=25, frame_shift=10, dither=0.0,
                        sample_frequency=16000, window_type="hamming", use_energy=False)
    feats = feats - feats.mean(dim=0, keepdim=True)
    return feats.numpy().astype(np.float32)


class WespeakerEmbedder:
    def __init__(self, model_path: str):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(model_path, sess_options=so, providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name

    def __call__(self, x16: np.ndarray) -> np.ndarray:
        """L2 정규화된 임베딩 벡터."""
        f = fbank(x16)[None, :, :]
        e = self.sess.run(None, {self.in_name: f})[0][0].astype(np.float32)
        return e / (np.linalg.norm(e) + 1e-9)
