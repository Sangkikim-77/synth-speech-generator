"""앞뒤 조용함 기준 완화 시험용 후보 목록(합성 비교는 별도) — 완화군·대조군 각 n 명.

- 완화군: 다른 모든 클립 게이트·클립 순도는 통과하고 **앞잘림/끝잘림에서만** 떨어진 클립(끝잘림 우선)의
  화자. 최종 선택에 없는 화자만. 끝 조용 구간 길이 분위 구간마다 고르게, 성별(F0 추정) 섞고, 채널 안 겹침.
- 대조군: 현재 기준을 통과한 최종 ref 에서 같은 방식으로 섞어 고른다.
출력은 엔진 비교 벤치의 speakers 형식 `[{name, source_speaker_id, audio, text, dur, f0_median}]` + 끝 조용
구간 길이·끝 음량 등 추가 키. 완화군 ref 는 최종 ref 와 같은 방식(analysis.write_ref)으로 다듬어 쓴다.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import analysis
from . import audio as A
from . import select as S

EDGE_REASONS = {"앞잘림", "끝잘림"}


def end_levels(path: str | Path) -> dict:
    """다듬은 ref 의 끝·시작 20 ms 음량(파일 p90 대비 dB)."""
    x, sr = A.load_mono(path)
    db = A.frame_db(x, sr, 10.0)
    p90 = float(np.percentile(db, 90))
    return {"end_rel_db": round(float(db[-2:].max()) - p90, 1), "start_rel_db": round(float(db[:2].max()) - p90, 1)}


def f0_gender(f0: float | None, boundary: float = 165.0) -> str:
    return "U" if not f0 else ("F" if f0 >= boundary else "M")


def spread_pick(items: list[dict], n: int, key: str, n_bins: int = 5, spread_key: str | None = None) -> list[dict]:
    """key 의 분위 구간(n_bins)마다 고르게, 성별 번갈아, 채널(group) 안 겹치게 n 개.

    items 는 dict(필수 키: key, "gender", "group"); 구간 안에서는 spread_key 값이 고르게 퍼지도록 정렬 후
    등간격으로 훑는다.
    """
    if not items:
        return []
    vals = np.array([it[key] for it in items], float)
    edges = np.unique(np.quantile(vals, np.linspace(0, 1, n_bins + 1)))
    bins = defaultdict(list)
    for it, v in zip(items, vals, strict=True):
        b = int(np.clip(np.searchsorted(edges, v, side="right") - 1, 0, max(len(edges) - 2, 0)))
        bins[b].append(it)
    for b in bins:
        if spread_key:
            bins[b].sort(key=lambda it: it[spread_key])
    order = sorted(bins)
    quota = {b: n // len(order) + (1 if k < n % len(order) else 0) for k, b in enumerate(order)}
    used_groups: set[str] = set()
    out: list[dict] = []
    taken: set[int] = set()
    for b in sorted(order, key=lambda x: len(bins[x])):     # 적은 구간부터 — 선택지가 없는 구간이 성별을 먼저 정한다
        pool = bins[b]
        got = 0
        step = max(1, len(pool) // max(quota[b], 1))
        ordered = pool[::step] + [it for k, it in enumerate(pool) if k % step]
        while got < quota[b]:
            nf = sum(x["gender"] == "F" for x in out)
            g = "F" if nf <= len(out) - nf else "M"             # 전체에서 적은 쪽 성별부터
            free = [it for it in ordered if it["group"] not in used_groups and id(it) not in taken]
            pick = next((it for it in free if it["gender"] == g), None) or (free[0] if free else None)
            if pick is None:
                break
            out.append(pick)
            taken.add(id(pick))
            used_groups.add(pick["group"])
            got += 1
    if len(out) < n:                       # 구간이 비어 모자라면 남은 것에서 채운다
        for it in items:
            if len(out) >= n:
                break
            if id(it) not in taken and it["group"] not in used_groups:
                out.append(it)
                taken.add(id(it))
                used_groups.add(it["group"])
    return sorted(out[:n], key=lambda it: it[key])


def relaxed_candidates(rows: list[dict], E: np.ndarray, recs: dict, cfg: dict, exclude_keys: set[str]) -> list[dict]:
    """앞잘림/끝잘림에서만 떨어진 후보 클립(화자당 최고 점수 1개, 클립 순도 통과)."""
    pc, w = cfg["purity"], cfg["select"]["weights"]
    by = defaultdict(list)
    for i, r in enumerate(rows):
        if r.get("has_emb"):
            by[recs[r["clip_uid"]]["speaker_key"]].append(i)
    best: dict[str, dict] = {}
    for key, idx in by.items():
        if key in exclude_keys or len(idx) < int(pc["min_clips"]):
            continue
        cos, med, _ = S.purity(E[idx])
        if med < float(pc["min_speaker_median_cos"]):
            continue
        for i, c in zip(idx, cos, strict=True):
            r = rows[i]
            if r["role"] != "candidate" or c < float(pc["min_clip_cos"]):
                continue
            reasons = set(S.gate_clip(r, cfg))
            if not reasons or not reasons <= EDGE_REASONS:
                continue
            rec = recs[r["clip_uid"]]
            sc = S.clip_score(r, rec["text"], float(c), w) + (1.0 if reasons == {"끝잘림"} else 0.0)   # 끝 쪽 우선
            if key not in best or sc > best[key]["score"]:
                best[key] = {"rec": rec, "res": r, "score": sc, "reasons": sorted(reasons),
                             "trail_quiet": r["trail_quiet"], "edge_db_end": r["edge_db_end"],
                             "gender": f0_gender(r.get("f0")), "group": rec["group"], "speaker_key": key}
    return list(best.values())


def _entry(name: str, rec: dict, res: dict, audio: str, extra: dict) -> dict:
    lv = end_levels(audio)
    return {"name": name, "source_speaker_id": rec["source_ref"].get("speaker_id", rec["speaker_key"]),
            "audio": str(Path(audio).resolve()), "text": rec["ref_text"],
            "dur": round(A.load_mono(audio)[0].size / int(res["sr"]), 3), "f0_median": res.get("f0"),
            "trail_quiet_sec": res["trail_quiet"], "lead_quiet_sec": res["lead_quiet"],
            "end_rel_db": lv["end_rel_db"], "start_rel_db": lv["start_rel_db"],
            "edge_db_end_orig": res.get("edge_db_end"), "group": rec["group"], "platform": rec.get("platform"),
            "clip_uid": rec["clip_uid"], **extra}


def build_edge_test(cfg: dict, run: Path, out: Path, n: int = 20, log=print) -> dict:
    from . import pipeline as P

    recs = {r["clip_uid"]: r for r in P.jl_read(run / "work" / "candidates.jsonl")}
    rows, E = P.load_audio_results(run)
    refs = P.jl_read(run / "refs.jsonl")
    selected_base = {r.get("crawl_speaker_key") for r in refs}
    (out / "refs").mkdir(parents=True, exist_ok=True)

    cands = relaxed_candidates(rows, E, recs, cfg, selected_base)
    log(f"[edge_test] 완화군 후보 화자 {len(cands)}")
    relaxed = []
    for k, c in enumerate(spread_pick(cands, n, "trail_quiet", spread_key="edge_db_end"), start=1):
        name = f"relaxed_{k:02d}_{c['gender']}"
        dst = out / "refs" / f"{name}.flac"
        analysis.write_ref(c["rec"], c["res"], cfg, dst)
        relaxed.append(_entry(name, c["rec"], c["res"], str(dst),
                              {"gender_est": c["gender"], "gender_basis": "F0(추정)", "fail_reasons": c["reasons"],
                               "speaker_key": c["speaker_key"]}))

    res_by_uid = {r["clip_uid"]: r for r in rows}
    ctrl_items = []
    for r in refs:
        uid = r.get("clip_uid") or f"{r['source']}:{r['source_ref']['segment_id']}"
        res = res_by_uid.get(uid)
        if res is None:
            continue
        ctrl_items.append({"ref": r, "res": res, "rec": recs[uid], "trail_quiet": res["trail_quiet"],
                           "edge_db_end": res.get("edge_db_end", 0.0), "gender": r["gender_est"], "group": r["group"]})
    control = []
    for k, c in enumerate(spread_pick(ctrl_items, n, "trail_quiet", spread_key="edge_db_end"), start=1):
        r = c["ref"]
        control.append(_entry(f"control_{k:02d}_{c['gender']}", c["rec"], c["res"], str(run / r["audio"]),
                              {"gender_est": r["gender_est"], "gender_basis": "ECAPA 분류기(추정)",
                               "ref_speaker_id": r["ref_speaker_id"]}))

    def dist(xs, k):
        v = np.array([x[k] for x in xs], float)
        return {q: round(float(np.percentile(v, q)), 3) for q in (0, 25, 50, 75, 100)} if v.size else {}

    summary = {"run": str(run), "n_relaxed_pool": len(cands),
               "relaxed": {"n": len(relaxed), "trail_quiet_sec": dist(relaxed, "trail_quiet_sec"),
                           "end_rel_db": dist(relaxed, "end_rel_db"),
                           "gender": {g: sum(x["gender_est"] == g for x in relaxed) for g in "FMU"},
                           "channels": len({x["group"] for x in relaxed})},
               "control": {"n": len(control), "trail_quiet_sec": dist(control, "trail_quiet_sec"),
                           "end_rel_db": dist(control, "end_rel_db"),
                           "gender": {g: sum(x["gender_est"] == g for x in control) for g in "FMU"},
                           "channels": len({x["group"] for x in control})}}
    for fn, obj in (("relaxed.json", relaxed), ("control.json", control), ("summary.json", summary)):
        (out / fn).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary
