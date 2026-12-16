"""길이 묶기 (규칙 7). 순수 함수 — 문단 안에서 이웃 문장을 이어 목표 길이(1.5~30초 균등 무작위, 시드 고정)에 맞춘다."""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass

from .config import CleanConfig
from .filters import JOSA_START
from .tn import Translit, to_pron

_HANGUL = re.compile(r"[가-힣]")
_COMMA_SPLIT = re.compile(r"(?<=,)\s+")


@dataclass(frozen=True)
class Sent:
    """묶기 입력 문장: 적힌 글·읽는 말·예상 초."""

    text: str
    pron: str
    est: float


def count_syllables(pron: str) -> int:
    """pron 의 한글 음절 수(공백·부호 제외)."""
    return len(_HANGUL.findall(pron))


def est_sec(pron: str, syl_per_sec: float) -> float:
    """예상 길이(초) = pron 음절 수 / syl_per_sec."""
    return count_syllables(pron) / syl_per_sec


def make_rng(seed: int, doc_key: str, para_idx: int) -> random.Random:
    """(시드, 문서, 문단 번호)로 정해지는 재현 가능한 난수기. 같은 문단은 항상 같은 목표 길이를 뽑는다."""
    h = hashlib.blake2b(f"{seed}|{doc_key}|{para_idx}".encode(), digest_size=8).digest()
    return random.Random(int.from_bytes(h, "big"))


def split_long(sent: Sent, tr: Translit, cfg: CleanConfig) -> list[Sent] | None:
    """max_sec 를 넘는 문장을 쉼표(뒤 공백) 자리에서 나눠 각 조각이 max_sec 이하가 되게 한다. 못 나누면 None.

    조각마다 TN 을 다시 돌려 text/pron 의 문장 경계를 맞춘다. 끝의 쉼표는 지운다.
    """
    clauses = [c for c in _COMMA_SPLIT.split(sent.text) if c.strip()]
    if len(clauses) < 2:
        return None
    pieces: list[Sent] = []
    cur: list[str] = []
    cur_pron: list[str] = []
    cur_est = 0.0

    def emit() -> None:
        pieces.append(Sent(" ".join(cur).rstrip(",").strip(), ", ".join(cur_pron), cur_est))

    for c in clauses:
        r = to_pron(c.rstrip(",").strip(), tr)
        if r.pron is None:
            return None
        e = est_sec(r.pron, cfg.syl_per_sec)
        if e > cfg.max_sec:
            return None
        if cur and cur_est + e > cfg.max_sec:
            if JOSA_START.match(c.strip()):
                return None   # 조사로 시작하는 조각(앞이 잘린 글)이 생기는 자리에서는 나누지 않는다 — 그 문장은 too_long 으로 제외
            emit()
            cur, cur_pron, cur_est = [], [], 0.0
        cur.append(c.strip())
        cur_pron.append(r.pron)
        cur_est += e
    if cur:
        emit()
    return pieces


def bundle_paragraph(units: list[Sent], rng: random.Random, cfg: CleanConfig) -> tuple[list[list[Sent]], list[Sent]]:
    """문단의 문장 목록을 묶음 목록으로 만든다 → (묶음들, 제외된 문장들).

    묶음 시작마다 목표 길이 T 를 [min_sec, max_sec] 균등에서 뽑고, 문장을 이어 합이 T 이상이 되면 끊는다(그 문장 포함).
    다음 문장을 더하면 max_sec 를 넘으면 그 앞에서 끊는다. 문단 끝(또는 넘침으로 끊긴) 조각이 min_sec 미만이면 앞 묶음에 붙이되
    붙여서 max_sec 를 넘으면 단독으로 두지 않고 제외한다(1.5초 미만이므로).
    """
    bundles: list[list[Sent]] = []
    bsum: list[float] = []
    dropped: list[Sent] = []

    def close(group: list[Sent], total: float) -> None:
        if total >= cfg.min_sec:
            bundles.append(group)
            bsum.append(total)
        elif bundles and bsum[-1] + total <= cfg.max_sec:
            bundles[-1] = bundles[-1] + group
            bsum[-1] += total
        else:
            dropped.extend(group)

    cur: list[Sent] = []
    cur_s = 0.0
    target = rng.uniform(cfg.min_sec, cfg.max_sec)
    for u in units:
        if cur and cur_s + u.est > cfg.max_sec:
            close(cur, cur_s)
            cur, cur_s = [], 0.0
            target = rng.uniform(cfg.min_sec, cfg.max_sec)
        cur.append(u)
        cur_s += u.est
        if cur_s >= target:
            close(cur, cur_s)
            cur, cur_s = [], 0.0
            target = rng.uniform(cfg.min_sec, cfg.max_sec)
    if cur:
        close(cur, cur_s)
    return bundles, dropped
