"""문서 한 편을 정제해 살아남은 문장(적힌 글·읽는 말·예상 초·해시)으로 만든다. 순수 함수 + 통계 누적."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

from .bundle import Sent, est_sec, split_long
from .config import R_MT, R_TN_UNK, R_TOOLONG, CleanConfig
from .filters import check_sentence, mt_score
from .segment import prepare_doc, split_doc
from .stats import Reservoir, Stats
from .tn import Translit, to_pron

SAMPLE_TEXT_MAX = 400


@dataclass(frozen=True)
class Surv:
    """규칙을 다 통과한 문장."""

    text: str
    pron: str
    est: float
    h: int          # 공백 정규화한 text 의 64 비트 해시(중복 제거 키)
    brk: bool = False   # 원문에서 이 문장 바로 앞 자리에 제외된 문장(제목·표·규칙 제외·TN 제외 …)이 있었다 → 앞 문장과 이어 붙이면 안 된다(5R 결정)


def sent_hash(text: str) -> int:
    """공백을 하나로 접은 text 의 64 비트 해시."""
    norm = " ".join(text.split())
    return int.from_bytes(hashlib.blake2b(norm.encode("utf-8"), digest_size=8).digest(), "big")


class DocProcessor:
    """입력 단위(파일) 하나를 처리하는 동안 통계·제외 표본을 모은다."""

    def __init__(self, cfg: CleanConfig, tr: Translit, stats: Stats, rng: random.Random):
        self.cfg = cfg
        self.tr = tr
        self.stats = stats
        self.rng = rng
        self._res: dict[str, Reservoir] = {}

    def reservoir(self, name: str, k: int) -> Reservoir:
        """이름별 표본 저장소(없으면 만든다)."""
        r = self._res.get(name)
        if r is None:
            r = self._res[name] = Reservoir(k, random.Random(self.rng.random()))
        return r

    def exclude(self, rule: str, text: str, extra: object = None) -> None:
        """제외 한 건을 규칙별 카운터와 표본(규칙마다 review_per_rule 개)에 계상한다."""
        self.stats.c["ex." + rule] += 1
        item = {"rule": rule, "text": text[:SAMPLE_TEXT_MAX]}
        if extra:
            item["note"] = extra
        self.reservoir("ex:" + rule, self.cfg.review_per_rule).add(item)

    def process(self, text: str) -> list[list[Surv]]:
        """문서 본문 → 문단별 생존 문장 목록(빈 문단은 뺀다). 제외된 단위는 통계·표본에 계상한다."""
        cfg, st = self.cfg, self.stats
        st.c["docs"] += 1
        out: list[list[Surv]] = []
        for par in split_doc(prepare_doc(text), cfg):
            st.c["paragraphs"] += 1
            surv: list[Surv] = []
            broken = False     # 직전 단위가 제외돼 연속이 끊겼다(5R: 빠진 문장을 건너뛰어 앞뒤를 잇지 않는다)
            for rule, s in par:
                st.c["units"] += 1
                if rule is None:
                    rule = R_TOOLONG if len(s) > cfg.max_sentence_chars else check_sentence(s, cfg)
                if rule is not None:
                    self.exclude(rule, s)
                    broken = True
                    continue
                r = to_pron(s, self.tr)
                if r.pron is None:
                    if r.reason == R_TN_UNK:
                        for w in set(r.unk):
                            st.unk[w] += 1
                    self.exclude(r.reason or "pron_invalid", s, list(r.unk) or None)
                    broken = True
                    continue
                score, hits = mt_score(s)
                if score >= cfg.mt_flag_threshold:
                    st.c["mt.flagged"] += 1
                    for n in hits:
                        st.c["mt.ind." + n] += 1
                    self.reservoir("mt", cfg.review_per_rule).add({"text": s[:SAMPLE_TEXT_MAX], "pron": r.pron[:SAMPLE_TEXT_MAX], "score": score, "hits": hits})
                    if cfg.mt_exclude:
                        self.exclude(R_MT, s, hits)
                        broken = True
                        continue
                est = est_sec(r.pron, cfg.syl_per_sec)
                if est > cfg.max_sec:
                    # 30초 넘는 문장은 여기서 쉼표로 쪼갠다 — 조각도 hash·dedup 을 거쳐 같은 조각의 중복이 남지 않게(판정 DTC-06)
                    pieces = split_long(Sent(s, r.pron, est), self.tr, cfg)
                    if pieces is None:
                        self.exclude(R_TOOLONG, s)
                        broken = True
                        continue
                    st.c["long_split_sentences"] += 1
                    st.c["long_split_extra_pieces"] += len(pieces) - 1   # 쪼갠 문장은 단위 수가 늘어난다(항등식 보정)
                    st.c["survivors"] += len(pieces)
                    surv.extend(Surv(p.text, p.pron, p.est, sent_hash(p.text), brk=broken and k == 0) for k, p in enumerate(pieces))
                    broken = False
                    continue
                st.c["survivors"] += 1
                surv.append(Surv(s, r.pron, est, sent_hash(s), brk=broken))
                broken = False
            if surv:
                out.append(surv)
        return out

    def finish(self) -> None:
        """표본 저장소를 통계에 옮겨 담는다."""
        for name, r in self._res.items():
            self.stats.samples[name] = r.to_list()
