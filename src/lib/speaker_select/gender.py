"""성별 분류 — ECAPA-TDNN 이진 분류기 (CPU, torch).

출처: github.com/JaesungHuh/voice-gender-classifier @49bcbec model.py (MIT), 가중치 HF
JaesungHuh/voice-gender-classifier @db12221 (VoxCeleb2 dev 파인튜닝, VoxCeleb1 식별 test 98.7% —
모델 카드 주장, 한국어 정확도는 미확인). 원 코드의 huggingface_hub Mixin·파일 로더만 걷어내고
구조·특징량(프리엠퍼시스 + log-mel 80, 16 kHz)은 그대로 옮겼다(가중치 키 호환).
출력 = 여성 확률 p_female (클래스 0 = male, 1 = female).
"""

from __future__ import annotations

import math

import numpy as np


def _build():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torchaudio

    class SEModule(nn.Module):
        def __init__(self, channels, bottleneck=128):
            super().__init__()
            self.se = nn.Sequential(
                nn.AdaptiveAvgPool1d(1), nn.Conv1d(channels, bottleneck, kernel_size=1, padding=0),
                nn.ReLU(), nn.Conv1d(bottleneck, channels, kernel_size=1, padding=0), nn.Sigmoid())

        def forward(self, x):
            return x * self.se(x)

    class Bottle2neck(nn.Module):
        def __init__(self, inplanes, planes, kernel_size, dilation, scale=8):
            super().__init__()
            width = int(math.floor(planes / scale))
            self.conv1 = nn.Conv1d(inplanes, width * scale, kernel_size=1)
            self.bn1 = nn.BatchNorm1d(width * scale)
            self.nums = scale - 1
            num_pad = math.floor(kernel_size / 2) * dilation
            self.convs = nn.ModuleList([nn.Conv1d(width, width, kernel_size=kernel_size, dilation=dilation,
                                                  padding=num_pad) for _ in range(self.nums)])
            self.bns = nn.ModuleList([nn.BatchNorm1d(width) for _ in range(self.nums)])
            self.conv3 = nn.Conv1d(width * scale, planes, kernel_size=1)
            self.bn3 = nn.BatchNorm1d(planes)
            self.relu = nn.ReLU()
            self.width = width
            self.se = SEModule(planes)

        def forward(self, x):
            residual = x
            out = self.bn1(self.relu(self.conv1(x)))
            spx = torch.split(out, self.width, 1)
            sp = spx[0]
            parts = []
            for i in range(self.nums):
                if i > 0:
                    sp = sp + spx[i]
                sp = self.bns[i](self.relu(self.convs[i](sp)))
                parts.append(sp)
            out = torch.cat(parts + [spx[self.nums]], 1)
            out = self.bn3(self.relu(self.conv3(out)))
            return self.se(out) + residual

    class ECAPAGender(nn.Module):
        def __init__(self, C=1024):
            super().__init__()
            self.conv1 = nn.Conv1d(80, C, kernel_size=5, stride=1, padding=2)
            self.relu = nn.ReLU()
            self.bn1 = nn.BatchNorm1d(C)
            self.layer1 = Bottle2neck(C, C, kernel_size=3, dilation=2, scale=8)
            self.layer2 = Bottle2neck(C, C, kernel_size=3, dilation=3, scale=8)
            self.layer3 = Bottle2neck(C, C, kernel_size=3, dilation=4, scale=8)
            self.layer4 = nn.Conv1d(3 * C, 1536, kernel_size=1)
            self.attention = nn.Sequential(
                nn.Conv1d(4608, 256, kernel_size=1), nn.ReLU(), nn.BatchNorm1d(256), nn.Tanh(),
                nn.Conv1d(256, 1536, kernel_size=1), nn.Softmax(dim=2))
            self.bn5 = nn.BatchNorm1d(3072)
            self.fc6 = nn.Linear(3072, 192)
            self.bn6 = nn.BatchNorm1d(192)
            self.fc7 = nn.Linear(192, 2)
            self.mel = torchaudio.transforms.MelSpectrogram(
                sample_rate=16000, n_fft=512, win_length=400, hop_length=160, f_min=20, f_max=7600,
                window_fn=torch.hamming_window, n_mels=80)

        def logfbank(self, x):
            flipped = torch.FloatTensor([-0.97, 1.0]).unsqueeze(0).unsqueeze(0)
            x = F.pad(x.unsqueeze(1), (1, 0), "reflect")
            x = F.conv1d(x, flipped).squeeze(1)
            x = (self.mel(x) + 1e-6).log()
            return x - torch.mean(x, dim=-1, keepdim=True)

        def forward(self, x):
            x = self.bn1(self.relu(self.conv1(self.logfbank(x))))
            x1 = self.layer1(x)
            x2 = self.layer2(x + x1)
            x3 = self.layer3(x + x1 + x2)
            x = self.relu(self.layer4(torch.cat((x1, x2, x3), dim=1)))
            t = x.size()[-1]
            gx = torch.cat((x, torch.mean(x, dim=2, keepdim=True).repeat(1, 1, t),
                            torch.sqrt(torch.var(x, dim=2, keepdim=True).clamp(min=1e-4)).repeat(1, 1, t)), dim=1)
            w = self.attention(gx)
            mu = torch.sum(x * w, dim=2)
            sg = torch.sqrt((torch.sum((x ** 2) * w, dim=2) - mu ** 2).clamp(min=1e-4))
            x = self.bn5(torch.cat((mu, sg), 1))
            x = self.relu(self.bn6(self.fc6(x)))
            return self.fc7(x)

    return ECAPAGender


class GenderClassifier:
    def __init__(self, weights_path: str):
        import torch
        from safetensors.torch import load_file

        torch.set_num_threads(1)
        self.torch = torch
        self.model = _build()()
        missing, unexpected = self.model.load_state_dict(load_file(weights_path), strict=False)
        bad = [k for k in missing if not k.startswith("mel.")]
        if bad or unexpected:
            raise RuntimeError(f"gender weights mismatch: missing={bad[:5]} unexpected={unexpected[:5]}")
        self.model.eval()

    def p_female(self, x16: np.ndarray) -> float:
        with self.torch.no_grad():
            logits = self.model(self.torch.from_numpy(x16.astype(np.float32))[None, :])
            return float(self.torch.softmax(logits, dim=1)[0, 1])
