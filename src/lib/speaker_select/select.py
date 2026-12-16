"""순도·게이트·점수·성별·중복 제거·층화 선택·사후 검증 루프 — 순수 함수(numpy).

입력은 항상 "기존 확정 셋 + 새 후보" 이다(증분 배치). 기존 셋 화자는 절대 빼지 않고, 새 후보만
기존 셋과 서로에 대해 중복 검사한다.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

GENDERS = ("F", "M")


# ---------------------------------------------------------------- 클립 게이트
def gate_clip(res: dict, cfg: dict) -> list[str]:
    """후보 클립 오디오 게이트. 탈락 사유 목록(빈 목록 = 통과). 사유 문자열은 깔때기 키."""
    a = cfg["audio"]
    if res.get("error"):
        return [f"오류:{res['error']}"]
    r = []
    # 시작·끝에 조용한 구간이 min_edge_quiet_sec 이상 있어야 한다(에너지 기준 — analysis.energy_bounds).
    # voice clone 은 ref 의 시작·끝 모양까지 흉내 낸다(사람 청취: 앞머리 "음" 누출, 끝 끊김).
    q = float(a["min_edge_quiet_sec"])
    if a["edge_mode"] == "prof" and "edge_prof" not in res:
        return ["오류:경계프로파일없음"]             # 분석 버전 1 결과 — prof 모드로 판정 불가
    if a["edge_mode"] == "prof":                 # 저장된 경계 프로파일로 다시 잰다(재분석 없음)
        from .analysis import prof_edges

        pe = prof_edges(res, float(a["edge_prof_rel_db"]), float(a["pad_sec"]))
        lead, trail, pre_gap, post_gap, trim_dur = (pe["lead_quiet"], pe["trail_quiet"], pe["pre_gap"],
                                                    pe["post_gap"], pe["trim_dur"])
    else:
        sfx = "_strict" if a["edge_mode"] == "strict" else ""
        lead, trail = res["lead_quiet" + sfx], res["trail_quiet" + sfx]
        pre_gap, post_gap, trim_dur = res["pre_gap"], res["post_gap"], res["trim_dur"]
    if lead < q:
        r.append("앞잘림")
    if trail < q:
        r.append("끝잘림")
    if res["head_burst"] or pre_gap > float(a["max_pre_gap_sec"]):
        r.append("앞머리소리")
    if res["tail_burst"] or post_gap > float(a["max_post_gap_sec"]):
        r.append("꼬리소리")
    lo, hi = a["trimmed_duration_sec"]
    if not lo <= trim_dur <= hi:
        r.append("다듬은길이")
    if res["max_gap"] > float(a["max_internal_gap_sec"]):
        r.append("내부무음")
    if res["speech_ratio"] < float(a["min_speech_ratio"]):
        r.append("발화비율")
    if res["clip_ratio"] > float(a["max_clip_ratio"]) or res["peak_run"] > float(a["max_peak_run_ratio"]):
        r.append("클리핑")
    lo, hi = a["lufs_range"]
    if not lo <= res["lufs"] <= hi:
        r.append("음량")
    lo, hi = a["syl_per_sec"]
    if not lo <= res["syl_per_sec"] <= hi:
        r.append("발화속도")
    if (res["ovrl"] < float(a["min_dnsmos_ovrl"]) or res["sig"] < float(a["min_dnsmos_sig"])
            or res["bak"] < float(a["min_dnsmos_bak"])):
        r.append("DNSMOS")
    return r


def quiet_runs_from_prof(prof: dict, rel_thr: float) -> tuple[float, float]:
    """경계 프로파일(본 발화 바깥, p90 대비 dB)로 주어진 임계에서 앞·뒤 연속 조용 길이(초)를 다시 잰다.

    analysis._connected_bounds 와 같은 규칙: 발화 경계에서 바깥으로 임계 초과가 이어지는 데까지 넓힌 뒤
    붙어 있는 조용 프레임 수. 프로파일 창(0.6 s) 밖은 모른다 → 창 끝에서 멈춘다(과소 추정 쪽).
    """
    def run(arr):
        i = 0
        while i < len(arr) and arr[i] > rel_thr:
            i += 1
        j = i
        while j < len(arr) and arr[j] <= rel_thr:
            j += 1
        return (j - i) * 0.01

    return run(list(reversed(prof["pre"]))), run(prof["post"])


def edge_sensitivity(rows: list[dict], recs: dict, cfg: dict,
                     rels: tuple = (-40, -35, -30, -25, -20), quiets: tuple = (0.05, 0.10)) -> list[dict]:
    """경계 임계(p90 대비 dB)·최소 조용 길이 격자별 — 다른 게이트는 그대로 두고 통과 클립·화자 수."""
    base = []
    for r in rows:
        if r["role"] != "candidate" or r.get("error") or "edge_prof" not in r:
            continue
        other = [g for g in gate_clip(r, cfg) if g not in ("앞잘림", "끝잘림")]
        if not other:
            base.append(r)
    out = []
    for rel in rels:
        for q in quiets:
            ok = [r for r in base if min(quiet_runs_from_prof(r["edge_prof"], rel)) >= q]
            out.append({"rel_db": rel, "min_quiet_sec": q, "clips": len(ok),
                        "speakers": len({recs[r["clip_uid"]]["speaker_key"] for r in ok})})
    return out


def clip_score(res: dict, text: dict, purity_cos: float, w: dict) -> float:
    return float(w["ovrl"] * res["ovrl"] + w["sig"] * res["sig"] + w["cer"] * float(text["max_cer"])
                 + w["purity"] * purity_cos + w["complete"] * float(bool(text["complete"])))


# ---------------------------------------------------------------- 순도
def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    if v.ndim == 1:
        return v / (np.linalg.norm(v) + 1e-9)
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)


def purity(embs: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """화자 한 명의 클립 임베딩 [n, D] → (클립별 자기 제외 중심 코사인, 그 중앙값, 전체 중심).

    n == 1 이면 자기 제외 중심이 없으므로 cos = nan.
    """
    e = unit(embs)
    n = e.shape[0]
    total = e.sum(axis=0)
    if n == 1:
        return np.array([np.nan], np.float32), float("nan"), unit(total)
    loo = unit(total[None, :] - e)
    cos = np.sum(e * loo, axis=1)
    return cos.astype(np.float32), float(np.median(cos)), unit(total)


def refined_centroid(embs: np.ndarray, cos: np.ndarray, min_cos: float) -> np.ndarray:
    """순도 통과 클립만으로 중심을 다시 잡는다(통과가 없으면 전체)."""
    keep = np.nan_to_num(cos, nan=1.0) >= min_cos
    return unit(unit(embs)[keep].sum(axis=0) if keep.any() else unit(embs).sum(axis=0))


def split_mixed(embs: np.ndarray, min_frac: float, max_between_cos: float, iters: int = 10
                ) -> tuple[np.ndarray | None, float, bool]:
    """화자 ID 혼합(화자분리가 두 사람을 한 ID 로 묶음) 탐지 — 구면 2-means.

    반환 (다수 군집 마스크 | None, 두 군집 중심 코사인, 동수 여부). 두 군집이 서로 다른 사람(중심 코사인
    < max_between_cos)이고 소수 군집이 max(2, min_frac·n) 이상이면 혼합으로 본다. 사람 청취 사례:
    ch11_SPEAKER_41 = 여성(7904 회차)·남성(4076·4275 회차) 혼합(두 클립 CAM++ 코사인 0.39).
    """
    e = unit(embs)
    n = e.shape[0]
    if n < 4:
        return None, float("nan"), False
    sim = e @ e.T
    i, j = np.unravel_index(int(np.argmin(sim)), sim.shape)
    c = np.stack([e[i], e[j]])
    lab = np.zeros(n, int)
    for _ in range(iters):
        lab = np.argmax(e @ c.T, axis=1)
        if lab.min() == lab.max():
            return None, 1.0, False
        c = unit(np.stack([e[lab == k].sum(axis=0) for k in (0, 1)]))
    between = float(c[0] @ c[1])
    counts = np.bincount(lab, minlength=2)
    if between < max_between_cos and counts.min() >= max(2, int(np.ceil(min_frac * n))):
        return lab == int(np.argmax(counts)), between, bool(counts[0] == counts[1])
    return None, between, False


# ---------------------------------------------------------------- 성별
def assign_gender(p_females: list[float], p_hi: float) -> tuple[str, float]:
    """클립별 여성 확률 → (F|M|U, 평균 확률). 성별은 전부 '추정'."""
    if not p_females:
        return "U", float("nan")
    p = float(np.mean(p_females))
    if p >= p_hi:
        return "F", p
    if p <= 1 - p_hi:
        return "M", p
    return "U", p


def gender_targets(n_new: int, existing: Counter, ratio_f: float) -> dict[str, int]:
    """누적(기존 + 이번) 여성 비율이 ratio_f 에 가깝도록 이번 배치의 성별 목표 수."""
    n_exist = existing.get("F", 0) + existing.get("M", 0)
    want_f = round(ratio_f * (n_exist + n_new)) - existing.get("F", 0)
    want_f = int(min(max(want_f, 0), n_new))
    return {"F": want_f, "M": n_new - want_f}


# ---------------------------------------------------------------- 선택
@dataclass
class Speaker:
    key: str
    group: str
    gender: str
    score: float
    emb_p: np.ndarray                 # primary 모델 화자 중심(단위벡터)
    emb_v: np.ndarray | None = None   # verify 모델 화자 중심(단위벡터)
    existing: bool = False
    payload: dict = field(default_factory=dict)


class DupRule:
    '동일 인물 판정 규칙'

    def __init__(self, d: dict):
        self.kind = d.get("rule", "fused")
        self.tp, self.tv = float(d["thr_primary"]), float(d["thr_verify"])
        self.wp, self.wv = (float(x) for x in d.get("fused_weights", [0.5, 0.5]))
        self.tf = float(d.get("thr_fused", 0.74))
        if self.kind not in ("fused", "union"):
            raise ValueError(f"dedup.rule: fused|union — {self.kind!r}")

    def margin(self, cp, cv):
        cp, cv = np.asarray(cp, np.float32), np.asarray(cv, np.float32)
        if self.kind == "union":
            return np.maximum(cp - self.tp, cv - self.tv)
        return self.wp * cp + self.wv * cv - self.tf


class DupIndex:
    """수락된 화자 중심 행렬 — 새 후보와 가장 가까운(여유 최대) 수락 화자를 즉시 계산(용량 2배 증설)."""

    def __init__(self, dim_p: int, dim_v: int | None):
        self.keys: list[str] = []
        self.pos: dict[str, int] = {}
        self.n = 0
        self._P = np.zeros((64, dim_p), np.float32)
        self._V = np.zeros((64, dim_v), np.float32) if dim_v else None

    def add(self, s: Speaker) -> None:
        if self.n == self._P.shape[0]:
            self._P = np.vstack([self._P, np.zeros_like(self._P)])
            if self._V is not None:
                self._V = np.vstack([self._V, np.zeros_like(self._V)])
        self._P[self.n] = s.emb_p
        if self._V is not None:
            self._V[self.n] = s.emb_v
        self.keys.append(s.key)
        self.pos[s.key] = self.n
        self.n += 1

    def nearest(self, s: Speaker, rule: DupRule, human: dict | None = None
                ) -> tuple[float, float, float, str | None, str | None]:
        """(여유 최대값, 그 화자의 cp, cv, 키, 사람 판정 적용 종류). 수락 화자가 없으면 (-inf, -1, -1, None, None).

        human = {상대 키: "same"|"diff"} — 사람 판정이 점수보다 우선: same 은 여유 +1(무조건 중복),
        diff 는 −inf(절대 중복 아님). 적용 종류는 판정이 결정을 실제로 바꿨을 때만 "same"/"diff".
        """
        if not self.n:
            return float("-inf"), -1.0, -1.0, None, None
        cp = self._P[: self.n] @ s.emb_p
        cv = (self._V[: self.n] @ s.emb_v if self._V is not None and s.emb_v is not None
              else np.full(self.n, -1.0, np.float32))
        m = rule.margin(cp, cv).astype(np.float64)
        before = m.copy()
        for other, rel in (human or {}).items():
            j = self.pos.get(other)
            if j is not None:
                m[j] = 1.0 if rel == "same" else float("-inf")
        i = int(np.argmax(m))
        applied = None
        if m[i] >= 0 and before[i] < 0:
            applied = "same"
        elif m[i] < 0 and np.max(before) >= 0:
            applied = "diff"
        return float(m[i]), float(cp[i]), float(cv[i]), self.keys[i], applied


def greedy_select(pool: list[Speaker], existing: list[Speaker], cfg: dict, n_target: int,
                  banned: set[str] | None = None, human: dict | None = None) -> tuple[list[Speaker], dict]:
    """점수순 리더 클러스터링 + 성별 층화 + 그룹 상한.

    - 풀을 점수 내림차순으로 훑으며, 수락된 화자(기존 셋 포함)와 중복(DupRule)이면 버린다(대표 = 점수 최고).
    - 성별 목표(gender_targets)를 채우고, 부족하면 fill_with_other_gender 일 때 다른 성별로 채운다.
    반환: (선택 화자, 통계)
    """
    g = cfg["gender"]
    cap = int(cfg["select"]["group_cap"])
    rule = DupRule(cfg["dedup"])
    banned = banned or set()
    dim_v = next((s.emb_v.shape[0] for s in pool + existing if s.emb_v is not None), None)
    idx = DupIndex(pool[0].emb_p.shape[0] if pool else (existing[0].emb_p.shape[0] if existing else 1), dim_v)
    for s in existing:
        idx.add(s)
    stratify = bool(g["stratify"])
    if stratify:
        targets = gender_targets(n_target, Counter(s.gender for s in existing), float(g["target_female_ratio"]))
        allowed = set(GENDERS) | ({"U"} if g["allow_unknown"] else set())
    else:
        targets = {}
        allowed = set(GENDERS) | {"U"}
    groups: Counter = Counter(s.group for s in existing)
    chosen: list[Speaker] = []
    count: Counter = Counter()
    stats = {"rule": rule.kind, "targets": dict(targets), "dup_dropped": 0, "dup_cross_group": 0,
             "dup_same_group": 0, "dup_vs_existing": 0, "cap_skipped": 0, "dup_pairs": [],
             "human_same_applied": 0, "human_diff_applied": 0}
    human = human or {}
    ordered = sorted(pool, key=lambda s: -s.score)
    dropped: set[str] = set()
    key2 = {s.key: s for s in existing}
    taken: set[str] = set()

    def try_take(s: Speaker, quota_ok) -> bool:
        if s.key in banned or s.key in dropped or s.gender not in allowed:
            return False
        if not quota_ok(s):
            return False
        if groups[s.group] >= cap:
            stats["cap_skipped"] += 1
            return False
        m, cp, cv, near, applied = idx.nearest(s, rule, human.get(s.key))
        if applied:
            stats[f"human_{applied}_applied"] += 1
        if m >= 0:
            dropped.add(s.key)
            stats["dup_dropped"] += 1
            other = key2.get(near)
            if other is not None and other.existing:
                stats["dup_vs_existing"] += 1
            if other is not None and other.group == s.group:
                stats["dup_same_group"] += 1
            else:
                stats["dup_cross_group"] += 1
            stats["dup_pairs"].append((s.key, near, round(cp, 4), round(cv, 4)))
            return False
        idx.add(s)
        key2[s.key] = s
        chosen.append(s)
        taken.add(s.key)
        groups[s.group] += 1
        count[s.gender] += 1
        return True

    def within_target(s: Speaker) -> bool:
        if not stratify:
            return True
        return count[s.gender] < targets.get(s.gender, 0) or (s.gender == "U" and len(chosen) < n_target)

    for s in ordered:
        if len(chosen) >= n_target:
            break
        try_take(s, within_target)
    if stratify and len(chosen) < n_target and g["fill_with_other_gender"]:
        for s in ordered:
            if len(chosen) >= n_target:
                break
            if s.key in taken:
                continue
            try_take(s, lambda _s: True)
    stats["selected"] = dict(count)
    stats["shortfall"] = ({k: max(0, targets[k] - count.get(k, 0)) for k in GENDERS} if stratify
                          else {"total": max(0, n_target - len(chosen))})
    return chosen, stats


# ---------------------------------------------------------------- 사후 검증
def pair_matrix_violations(sel: list[Speaker], rule: DupRule, near_margin: float, human: dict | None = None
                           ) -> tuple[list[tuple], list[tuple]]:
    """전 쌍 코사인(두 모델)을 다시 계산해 (초과 쌍, 근접 쌍) 반환. 기존-기존 쌍은 제외.

    쌍 = (i, j, cos_p, cos_v). 초과 = 여유 ≥ 0, 근접 = −near_margin ≤ 여유 < 0 (임계에 가까운 순).
    """
    if len(sel) < 2:
        return [], []
    P = np.stack([s.emb_p for s in sel])
    Sp = P @ P.T
    has_v = all(s.emb_v is not None for s in sel)
    Sv = (lambda M: M @ M.T)(np.stack([s.emb_v for s in sel])) if has_v else np.full_like(Sp, -1.0)
    iu, ju = np.triu_indices(len(sel), k=1)
    cp, cv = Sp[iu, ju], Sv[iu, ju]
    m = rule.margin(cp, cv).astype(np.float64)
    if human:                                    # 사람 판정 우선: same → 초과, diff → 비교 제외
        pos = {s.key: k for k, s in enumerate(sel)}
        flat = {(min(a, b), max(a, b)): k for k, (a, b) in enumerate(zip(iu.tolist(), ju.tolist(), strict=True))}
        for ka, others in human.items():
            for kb, rel in others.items():
                if ka in pos and kb in pos and pos[ka] != pos[kb]:
                    k = flat[(min(pos[ka], pos[kb]), max(pos[ka], pos[kb]))]
                    m[k] = 1.0 if rel == "same" else float("-inf")
    ex = np.array([s.existing for s in sel])
    keep = ~(ex[iu] & ex[ju])
    over_m = keep & (m >= 0)
    near_m = keep & (m < 0) & (m >= -near_margin)

    def pack(mask):
        return [(int(i), int(j), float(a), float(b))
                for i, j, a, b in zip(iu[mask], ju[mask], cp[mask], cv[mask], strict=True)]

    over, near = pack(over_m), pack(near_m)
    order = np.argsort(-m[near_m], kind="stable")
    return over, [near[k] for k in order]


def verify_loop(pool: list[Speaker], existing: list[Speaker], cfg: dict, n_target: int, human: dict | None = None
                ) -> tuple[list[Speaker], dict, list[tuple]]:
    """선택 → 전 쌍 재계산 → 초과 쌍의 새 화자(점수 낮은 쪽)를 금지하고 재선택 → 수렴까지 반복.

    반환: (최종 새 화자, 통계(반복별 초과 수 포함), 최종 근접 쌍 [(Speaker, Speaker, cp, cv)])
    """
    d = cfg["dedup"]
    rule = DupRule(d)
    margin = float(d["near_margin"])
    banned: set[str] = set()
    history = []
    for it in range(int(d["max_verify_iter"])):
        chosen, stats = greedy_select(pool, existing, cfg, n_target, banned, human)
        allsel = list(existing) + chosen
        over, near = pair_matrix_violations(allsel, rule, margin, human)
        history.append({"iter": it, "selected": len(chosen), "violations": len(over), "near": len(near)})
        if not over:
            stats["verify_history"] = history
            stats["converged"] = True
            return chosen, stats, [(allsel[i], allsel[j], a, b) for i, j, a, b in near]
        for i, j, _a, _b in over:
            si, sj = allsel[i], allsel[j]
            cands = [s for s in (si, sj) if not s.existing]
            banned.add(min(cands, key=lambda s: s.score).key)
    stats["verify_history"] = history
    stats["converged"] = False
    return chosen, stats, [(allsel[i], allsel[j], a, b) for i, j, a, b in near]


# ---------------------------------------------------------------- 임계값 보정
def eer_threshold(same: np.ndarray, diff: np.ndarray) -> tuple[float, float]:
    """같은 화자 점수·다른 화자 점수 → (EER, 그 임계값). FRR(t)=P(same<t), FAR(t)=P(diff≥t)."""
    same, diff = np.sort(np.asarray(same)), np.sort(np.asarray(diff))
    if same.size == 0 or diff.size == 0:
        return float("nan"), float("nan")
    ts = np.unique(np.concatenate([same, diff]))
    frr = np.searchsorted(same, ts, side="left") / same.size
    far = 1 - np.searchsorted(diff, ts, side="left") / diff.size
    k = int(np.argmin(np.abs(frr - far)))
    return float((frr[k] + far[k]) / 2), float(ts[k])


def histogram(values: np.ndarray, lo: float = -0.2, hi: float = 1.0, bins: int = 60) -> dict:
    h, edges = np.histogram(np.clip(values, lo, hi), bins=bins, range=(lo, hi))
    return {"edges": [round(float(e), 3) for e in edges], "counts": h.astype(int).tolist()}


def group_clip_pairs(embs_by_speaker: dict[str, np.ndarray], groups: dict[str, str], rng: np.random.Generator,
                     n_pairs: int = 200000) -> tuple[np.ndarray, np.ndarray]:
    """보정용 점수 표본: (같은 화자 ID 내 클립 쌍, 다른 그룹(채널) 화자 간 클립 쌍)."""
    same = []
    for e in embs_by_speaker.values():
        if e.shape[0] >= 2:
            u = unit(e)
            s = u @ u.T
            iu = np.triu_indices(e.shape[0], k=1)
            same.append(s[iu])
    same_a = np.concatenate(same) if same else np.zeros(0)
    keys = list(embs_by_speaker)
    flat = [(k, i) for k in keys for i in range(embs_by_speaker[k].shape[0])]
    diff = []
    if len(keys) >= 2 and flat:
        a = rng.integers(0, len(flat), n_pairs)
        b = rng.integers(0, len(flat), n_pairs)
        for x, y in zip(a, b, strict=False):
            (k1, i1), (k2, i2) = flat[x], flat[y]
            if groups[k1] == groups[k2]:
                continue
            diff.append(float(unit(embs_by_speaker[k1][i1]) @ unit(embs_by_speaker[k2][i2])))
    return same_a, np.array(diff)


def split_half_centroids(embs_by_speaker: dict[str, np.ndarray], min_n: int = 4) -> np.ndarray:
    """같은 화자 ID 클립을 반으로 나눈 두 중심의 코사인(중심 대 중심 '같은 사람' 분포)."""
    out = []
    for e in embs_by_speaker.values():
        n = e.shape[0]
        if n >= min_n:
            u = unit(e)
            out.append(float(unit(u[: n // 2].sum(0)) @ unit(u[n // 2:].sum(0))))
    return np.array(out)


def cross_group_centroids(centroids: dict[str, np.ndarray], groups: dict[str, str], rng: np.random.Generator,
                          n_pairs: int = 200000) -> np.ndarray:
    keys = list(centroids)
    if len(keys) < 2:
        return np.zeros(0)
    M = np.stack([centroids[k] for k in keys])
    a = rng.integers(0, len(keys), n_pairs)
    b = rng.integers(0, len(keys), n_pairs)
    ok = np.array([groups[keys[x]] != groups[keys[y]] for x, y in zip(a, b, strict=False)])
    return np.sum(M[a[ok]] * M[b[ok]], axis=1)


def summarize(sel: list[Speaker]) -> dict:
    by = defaultdict(Counter)
    for s in sel:
        by["gender"][s.gender] += 1
        by["platform"][s.payload.get("platform", "?")] += 1
        by["split_role"][s.payload.get("split_role") or "none"] += 1
        by["source"][s.payload.get("source", "?")] += 1
    groups = Counter(s.group for s in sel)
    return {k: dict(v.most_common()) for k, v in by.items()} | {
        "n": len(sel), "groups": len(groups), "max_per_group": max(groups.values()) if groups else 0}
