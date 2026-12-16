"""통계 누적·병합·표본 추출(저장소 표본 — 무작위 키 방식이라 입력 단위별로 뽑은 뒤 합쳐도 전체에서 균등 표본이 된다)."""

from __future__ import annotations

import heapq
import random
from collections import Counter

EST_BINS = (1.5, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0)   # 구간 [1.5,5) [5,10) … [25,30] (+ 30 초과 칸은 안전용)
UNK_KEEP = 20_000                                      # 입력 단위별 미등재 단어 장부는 상위 이만 개만 남긴다


def est_bin(sec: float) -> str:
    """est_sec 구간 이름."""
    if sec < EST_BINS[0]:
        return "<1.5"
    for lo, hi in zip(EST_BINS, EST_BINS[1:], strict=False):
        if sec < hi or (hi == EST_BINS[-1] and sec <= hi):
            return f"{lo:g}-{hi:g}"
    return ">30"


class Reservoir:
    """무작위 키 k 개 표본: 항목마다 U(0,1) 키를 붙여 가장 작은 키 k 개를 남긴다(병합해도 균등)."""

    def __init__(self, k: int, rng: random.Random):
        self.k = k
        self.rng = rng
        self._heap: list[tuple[float, int, object]] = []   # (-key, seq, item) — 가장 큰 key 가 위
        self._seq = 0

    def add(self, item: object) -> None:
        """항목 하나를 후보로 넣는다."""
        key = self.rng.random()
        self._seq += 1
        if len(self._heap) < self.k:
            heapq.heappush(self._heap, (-key, self._seq, item))
        elif -key > self._heap[0][0]:
            heapq.heapreplace(self._heap, (-key, self._seq, item))

    def to_list(self) -> list[list]:
        """[[key, item], …] 를 key 오름차순으로."""
        return [[-nk, it] for nk, _, it in sorted(self._heap, key=lambda x: -x[0])]


def merge_samples(lists: list[list[list]], k: int) -> list[list]:
    """여러 `Reservoir.to_list()` 결과를 합쳐 key 가 가장 작은 k 개를 낸다."""
    allv = [x for lst in lists for x in lst]
    allv.sort(key=lambda x: x[0])
    return allv[:k]


class Stats:
    """한 입력 단위(또는 소스)의 통계. 카운터·est 분포·미등재 영어·표본."""

    def __init__(self) -> None:
        self.c: Counter = Counter()          # 정수 카운터(docs, units, ex.<rule>, mt.<지표> …)
        self.est_hist: Counter = Counter()
        self.est_total: float = 0.0          # 묶음 est_sec 합(초)
        self.unk: Counter = Counter()        # 미등재 영어 단어 → 그 단어가 든 제외 문장 수
        self.samples: dict[str, list[list]] = {}

    def to_dict(self) -> dict:
        """JSON 직렬화(미등재 장부는 UNK_KEEP 개로 자른다)."""
        return {
            "c": dict(self.c), "est_hist": dict(self.est_hist), "est_total": round(self.est_total, 3),
            "unk": dict(self.unk.most_common(UNK_KEEP)), "samples": self.samples,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Stats:
        """to_dict 의 역."""
        s = cls()
        s.c = Counter(d.get("c", {}))
        s.est_hist = Counter(d.get("est_hist", {}))
        s.est_total = float(d.get("est_total", 0.0))
        s.unk = Counter(d.get("unk", {}))
        s.samples = d.get("samples", {})
        return s

    def merge(self, other: Stats, sample_caps: dict[str, int]) -> None:
        """other 를 더한다. 표본은 이름별 상한(sample_caps, 없으면 30)으로 다시 뽑는다."""
        self.c.update(other.c)
        self.est_hist.update(other.est_hist)
        self.est_total += other.est_total
        self.unk.update(other.unk)
        for name in set(self.samples) | set(other.samples):
            cap = sample_caps.get(name, sample_caps.get(name.split(":")[0], 30))
            self.samples[name] = merge_samples([self.samples.get(name, []), other.samples.get(name, [])], cap)
