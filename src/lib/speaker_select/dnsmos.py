"""DNSMOS P.835 (SIG/BAK/OVRL) — 비지도 음질 점수, ONNX CPU.

선택 근거: 참조 신호가 필요 없는(non-intrusive) 공개 음질 추정기 중 ① MIT ② 1.2 MB ONNX 하나로
onnxruntime CPU 에서 돈다 ③ 잡음(BAK)과 음성 왜곡(SIG)을 분리해 준다. 대안 UTMOS/NISQA 는 torch
모델·영어 TTS 편향(UTMOS) 또는 라이선스·유지보수 문제로 뒤로 뺐다. 한국어 검증은 없음(미확인) —
절대값보다 같은 데이터 안의 **상대 순위**로 쓴다.

계산은 microsoft/DNS-Challenge@591184a DNSMOS/dnsmos_local.py 를 그대로 따른다
(9.01 s 창·1 s hop·짧으면 자기 반복·비개인화 polyfit). P.808 모델은 쓰지 않는다.
편차 1개: 창 수를 max_hops 로 자른다(6~10 s 클립은 자기 반복 후 16~20 s 가 되어 창이 7~11 개 —
같은 음성을 겹쳐 반복 채점하는 비용이다. 1창이 이미 원 클립 전체를 덮는다).
"""

from __future__ import annotations

import numpy as np

SR = 16000
INPUT_LENGTH = 9.01
P_OVR = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
P_SIG = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
P_BAK = np.poly1d([-0.13166888, 1.60915514, -0.39604546])


class DNSMOS:
    def __init__(self, model_path: str, max_hops: int | None = None):
        import onnxruntime as ort

        self.max_hops = max_hops

        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(model_path, sess_options=so, providers=["CPUExecutionProvider"])

    def __call__(self, x16: np.ndarray) -> dict[str, float]:
        audio = x16.astype(np.float32)
        if audio.size == 0:
            return {"sig": 0.0, "bak": 0.0, "ovrl": 0.0}
        len_samples = int(INPUT_LENGTH * SR)
        while audio.size < len_samples:
            audio = np.append(audio, audio)
        num_hops = int(np.floor(audio.size / SR) - INPUT_LENGTH) + 1
        if self.max_hops:
            num_hops = min(num_hops, self.max_hops)
        sig, bak, ovr = [], [], []
        for idx in range(num_hops):
            seg = audio[int(idx * SR): int((idx + INPUT_LENGTH) * SR)]
            if seg.size < len_samples:
                continue
            s, b, o = self.sess.run(None, {"input_1": seg[None, :]})[0][0]
            sig.append(P_SIG(s))
            bak.append(P_BAK(b))
            ovr.append(P_OVR(o))
        return {"sig": float(np.mean(sig)), "bak": float(np.mean(bak)), "ovrl": float(np.mean(ovr))}
