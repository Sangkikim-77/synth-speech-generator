"""단계 실행 — scan → audio → pool → extras → select. 각 단계는 산출 파일이 있으면 건너뛴다(재개).

run 디렉터리(output/speaker_refs/<run_id>/):
  work/candidates.jsonl · work/funnel_scan.json · work/provider_meta.json      (scan)
  work/audio/part_NNNNN.{jsonl,npy}                                           (audio — 체크포인트)
  work/pool.jsonl · work/pool_emb.npz · work/funnel_pool.json                 (pool)
  work/extras/part_NNNNN.{jsonl,npy}                                          (extras)
  refs/<id>.flac · refs/reserves/<id>_rK.flac · refs.jsonl · embeddings_*.npy ·
  embeddings_index.jsonl · calibration.json · verify_pairs.csv · selection_report.md ·
  run_meta.json · listen/                                                     (select)
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from . import analysis, report
from . import select as S
from .config import digest
from .providers import Funnel, get_provider

PKG = Path(__file__).resolve().parent


# ---------------------------------------------------------------- 공통
def jl_write(path: Path, rows) -> int:
    """rows 를 JSONL 로 원자적으로 쓴다. 행을 만드는 도중 실패하면 *.tmp 를 지우고 다시 던진다(대상 파일 없음)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    n = 0
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                n += 1
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, path)
    return n


def jl_read(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def json_write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, path)


def code_hash() -> str:
    h = hashlib.sha256()
    files = sorted(PKG.rglob("*.py")) + sorted(PKG.rglob("*.yaml"))
    cli = PKG.parents[1] / "scripts" / "select_speakers.py"
    for p in files + ([cli] if cli.exists() else []):
        h.update(p.relative_to(PKG.parents[1]).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def _timed(meta: dict, name: str):
    class T:
        def __enter__(self):
            self.t = time.time()

        def __exit__(self, *a):
            meta.setdefault("stage_sec", {})[name] = round(time.time() - self.t, 1)
    return T()


def merge_stage_sec(run: Path, meta: dict) -> None:
    """단계 시간을 work/stage_sec.json 에 누적(재개 실행 간 보존)하고 meta 에 합친다."""
    p = run / "work" / "stage_sec.json"
    old = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    old.update(meta.get("stage_sec", {}))
    json_write(p, old)
    meta["stage_sec"] = old


# ---------------------------------------------------------------- 1. scan
def stage_scan(cfg: dict, run: Path, provider=None) -> None:
    out = run / "work" / "candidates.jsonl"
    if out.exists():
        return
    provider = provider or get_provider(cfg["provider"]["name"], cfg, run=run)
    funnel = Funnel()
    jl_write(out, provider.scan(funnel))
    json_write(run / "work" / "funnel_scan.json", funnel.to_dict())
    json_write(run / "work" / "provider_meta.json", {"source": provider.source, **provider.meta})


def _run_parts(workers: int, init, cfg: dict, fn, jobs):
    """workers == 1 이면 현재 프로세스에서(테스트·디버그), 아니면 spawn 풀에서 부분 작업을 돈다."""
    if workers == 1:
        init(cfg)
        for j in jobs:
            yield fn(j)
        return
    with get_context("spawn").Pool(workers, initializer=init, initargs=(cfg,)) as pool:
        yield from pool.imap_unordered(fn, jobs)


# ---------------------------------------------------------------- 2. audio
_M = None
_CFG = None


def _init_audio(cfg):
    global _M, _CFG
    _CFG = cfg
    _M = analysis.load_models(cfg)


def _audio_part(args):
    part_path, recs = args[0], args[1]
    cached = args[2] if len(args) > 2 else [None] * len(recs)
    rows, embs = [], []
    for rec, hit in zip(recs, cached, strict=True):
        if hit is not None:
            res, e = hit
        else:
            res, e = analysis.analyze(rec, _M, _CFG)
            res["has_emb"] = e is not None
        res["rec_sig"] = rec_sig(rec)
        rows.append(res)
        embs.append(e if e is not None else None)
    dim = next((x.shape[0] for x in embs if x is not None), 1)
    E = np.stack([x if x is not None else np.zeros(dim, np.float32) for x in embs]) if embs else np.zeros((0, dim))
    np.save(str(part_path) + ".npy", E.astype(np.float32))
    jl_write(Path(str(part_path) + ".jsonl"), rows)
    return len(rows)


def rec_sig(rec: dict) -> str:
    """클립 분석 입력의 지문 — 같으면 이전 run 의 분석 결과를 재사용할 수 있다."""
    key = {k: rec.get(k) for k in ("clip_uid", "audio_path", "role", "context")}
    key["n_syllables"] = (rec.get("text") or {}).get("n_syllables")
    v = analysis.ANALYSIS_VERSION.get(rec.get("role"), 1)
    if v != 1:                                   # 버전 1 은 필드 도입 전 결과와 같은 지문(하위 호환)
        key["analysis_version"] = v
    return hashlib.sha1(json.dumps(key, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def legacy_sig(rec: dict) -> str:
    """rec_sig 필드가 없던 run(분석 버전 1) 의 지문 — 버전 1 로 계산."""
    key = {k: rec.get(k) for k in ("clip_uid", "audio_path", "role", "context")}
    key["n_syllables"] = (rec.get("text") or {}).get("n_syllables")
    return hashlib.sha1(json.dumps(key, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


# 클립 분석 결과(analysis.analyze)를 실제로 바꾸는 audio 설정 키. 나머지(trimmed_duration_sec·lufs_range·
# min_dnsmos_* 등)는 pool 단계 게이트에서만 쓰여 바꿔도 분석을 다시 할 필요가 없다.
ANALYSIS_AUDIO_KEYS = ("pad_sec", "fade_ms", "vad_thr", "vad_min_gap_sec", "vad_min_seg_sec", "burst_max_sec",
                       "burst_gap_sec", "head_window_sec", "edge_quiet_rel_p90", "edge_quiet_over_floor",
                       "edge_floor_pct", "edge_quiet_min_rel_p90", "context_search_sec", "context_min_corr",
                       "clip_level")


def audio_cfg_digest(cfg: dict) -> str:
    """오디오 분석 결과를 좌우하는 설정만의 지문(게이트 임계값은 제외)."""
    m = cfg["models"]
    a = cfg["audio"]
    return digest({"audio": {k: a.get(k) for k in ANALYSIS_AUDIO_KEYS},
                   "models": {k: m[k] for k in ("silero_vad", "dnsmos", "dnsmos_max_hops", "embed_primary")}})


def _prior_digest(d: Path) -> str | None:
    """이전 run 의 분석 설정 지문. 지문 규칙이 바뀌기 전 run 은 run_meta.json 의 설정 전문으로 다시 계산."""
    meta_p = d / "work" / "audio_meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    if meta.get("rule") == "analysis_keys_v1":
        return meta.get("audio_cfg_digest")
    rm = d / "run_meta.json"
    if rm.exists():
        return audio_cfg_digest(json.loads(rm.read_text(encoding="utf-8"))["config"])
    return None


def load_reuse_cache(dirs: list[str], cfg: dict, log=print) -> dict:
    """이전 run 들의 오디오 분석 결과 {rec_sig: (res, emb)} — 오디오 설정 지문이 같은 run 만."""
    cache: dict = {}
    want = audio_cfg_digest(cfg)
    for d in dirs or []:
        d = Path(d)
        got = _prior_digest(d)
        if got != want:
            log(f"[audio] 재사용 건너뜀 {d}: 오디오 설정 지문 {got} ≠ {want}")
            continue
        recs = {r["clip_uid"]: r for r in jl_read(d / "work" / "candidates.jsonl")}
        rows, E = load_audio_results(d)
        for r, e in zip(rows, E, strict=True):
            sig = r.get("rec_sig") or legacy_sig(recs[r["clip_uid"]])
            cache[sig] = (r, e if r.get("has_emb") else None)
    return cache


def stage_audio(cfg: dict, run: Path, log=print, reuse_from: list[str] | None = None) -> None:
    recs = jl_read(run / "work" / "candidates.jsonl")
    d = run / "work" / "audio"
    d.mkdir(parents=True, exist_ok=True)
    json_write(run / "work" / "audio_meta.json", {"audio_cfg_digest": audio_cfg_digest(cfg), "rule": "analysis_keys_v1"})
    cache = load_reuse_cache(reuse_from, cfg, log) if reuse_from else {}
    ps = int(cfg["run"]["part_size"])
    jobs, n_hit = [], 0
    for i in range(0, len(recs), ps):
        p = d / f"part_{i // ps:05d}"
        if not Path(str(p) + ".jsonl").exists():
            part = recs[i:i + ps]
            hits = [cache.get(rec_sig(r)) for r in part]
            n_hit += sum(h is not None for h in hits)
            jobs.append((p, part, hits))
    log(f"[audio] clips={len(recs)} parts_todo={len(jobs)} reused={n_hit} workers={cfg['run']['workers']}")
    if not jobs:
        return
    t0, done = time.time(), 0
    for n in _run_parts(int(cfg["run"]["workers"]), _init_audio, cfg, _audio_part, jobs):
        done += n
        el = time.time() - t0
        log(f"[audio] {done} clips {el:.0f}s ({done / max(el, 1e-6):.1f} clip/s)")


def load_audio_results(run: Path) -> tuple[list[dict], np.ndarray]:
    rows, embs = [], []
    for j in sorted((run / "work" / "audio").glob("part_*.jsonl")):
        rows += jl_read(j)
        embs.append(np.load(str(j)[: -len(".jsonl")] + ".npy"))
    return rows, (np.concatenate(embs) if embs else np.zeros((0, 1), np.float32))


# ---------------------------------------------------------------- 3. pool
def stage_pool(cfg: dict, run: Path) -> None:
    if (run / "work" / "pool.jsonl").exists():
        return
    recs = {r["clip_uid"]: r for r in jl_read(run / "work" / "candidates.jsonl")}
    rows, E = load_audio_results(run)
    funnel = Funnel()
    pc = cfg["purity"]
    w = cfg["select"]["weights"]
    by_spk: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_spk[recs[r["clip_uid"]]["speaker_key"]].append(i)

    n_cand = sum(1 for r in rows if r["role"] == "candidate")
    funnel.stage("오디오 분석 완료(후보 클립)", n_cand,
                 len({recs[r["clip_uid"]]["speaker_key"] for r in rows if r["role"] == "candidate"}))
    gate_pass: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        if r["role"] != "candidate":
            continue
        reasons = S.gate_clip(r, cfg)
        for reason in reasons:
            funnel.reject("오디오 게이트(중복 계상)", reason)
        if reasons:
            funnel.reject("오디오 게이트(첫 사유)", reasons[0])
        else:
            gate_pass[recs[r["clip_uid"]]["speaker_key"]].append(i)
    funnel.stage("오디오 게이트 통과", sum(map(len, gate_pass.values())), len(gate_pass),
                 note=f"경계 기준 edge_mode={cfg['audio']['edge_mode']}")
    # 경계 기준 비교(같은 분석 결과로 floor / strict 통과 수) — 사람 결정 재료
    compare = {}
    for mode in ("floor", "strict"):
        c2 = {**cfg, "audio": {**cfg["audio"], "edge_mode": mode}}
        ok = [i for i, r in enumerate(rows) if r["role"] == "candidate" and not S.gate_clip(r, c2)]
        compare[mode] = {"clips": len(ok), "speakers": len({recs[rows[i]["clip_uid"]]["speaker_key"] for i in ok})}
    ctx = Counter(r.get("src", {}).get("kind", "?") for r in rows if r["role"] == "candidate" and not r.get("error"))
    funnel_extra = {"edge_compare": compare, "context_kind": dict(ctx),
                    "edge_sensitivity": S.edge_sensitivity(rows, recs, cfg)}

    pool, cents, calib_embs, groups = [], [], {}, {}
    n_pure_clips = 0
    split_on = bool(pc["split_mixed"])

    def build(key: str, emb_idx: list[int], gate_idx: list[int], split_role: str | None,
              between: float, base_key: str) -> None:
        """화자(또는 혼합ID 의 한 무리) 하나를 순도 검사해 풀에 넣는다."""
        nonlocal n_pure_clips
        if len(emb_idx) < int(pc["min_clips"]):
            funnel.reject("화자 순도", "임베딩부족")
            return
        cos, med, _ = S.purity(E[emb_idx])
        cos_by = dict(zip(emb_idx, cos.tolist(), strict=True))
        if med < float(pc["min_speaker_median_cos"]):
            funnel.reject("화자 순도", "화자ID일관성")
            return
        ok = [i for i in gate_idx if cos_by.get(i, -1) >= float(pc["min_clip_cos"])]
        if not ok:
            funnel.reject("화자 순도", "클립순도")
            return
        n_pure_clips += len(ok)
        centroid = S.refined_centroid(E[emb_idx], cos, float(pc["min_clip_cos"]))
        ranked = sorted(ok, key=lambda i: -S.clip_score(rows[i], recs[rows[i]["clip_uid"]]["text"], cos_by[i], w))
        keep = ranked[: 1 + int(cfg["run"]["reserves_per_speaker"])]
        first = recs[rows[keep[0]]["clip_uid"]]
        clips = []
        for i in keep:
            rec = recs[rows[i]["clip_uid"]]
            clips.append({"rec": rec, "res": rows[i], "purity_cos": round(cos_by[i], 4),
                          "score": round(S.clip_score(rows[i], rec["text"], cos_by[i], w), 4)})
        pool.append({"speaker_key": key, "base_speaker_key": base_key, "group": first["group"],
                     "member_clip_uids": [rows[i]["clip_uid"] for i in emb_idx],
                     "source": first["source"], "platform": first.get("platform", "unknown"),
                     "score": clips[0]["score"], "speaker_median_cos": round(med, 4), "n_emb": len(emb_idx),
                     "n_pass": len(ok), "speaker_mixed": split_role is not None, "split_role": split_role,
                     "mix_between_cos": None if np.isnan(between) else round(between, 4), "clips": clips})
        cents.append(centroid)
        calib_embs[key] = E[emb_idx][np.nan_to_num(cos, nan=1.0) >= float(pc["min_clip_cos"])]
        groups[key] = first["group"]

    for key, idxs in sorted(by_spk.items()):
        emb_idx = [i for i in idxs if rows[i].get("has_emb")]
        if key not in gate_pass:
            continue
        if len(emb_idx) < int(pc["min_clips"]):
            funnel.reject("화자 순도", "임베딩부족")
            continue
        mask, between, tie = S.split_mixed(E[emb_idx], float(pc["mix_min_frac"]), float(pc["mix_max_between_cos"]))
        if mask is None:
            build(key, emb_idx, gate_pass[key], None, between, key)
            continue
        major = [k for k, m in zip(emb_idx, mask, strict=True) if m]
        minor = [k for k, m in zip(emb_idx, mask, strict=True) if not m]
        if split_on:
            # 두 사람이 섞인 ID → 두 무리를 각각 별개 화자 후보로(#a = 다수, #b = 소수, 동수면 둘 다 tie).
            # 잘못 나뉜 경우는 select 의 동일 인물 합치기(DupRule)가 다시 합친다.
            funnel.reject("화자 순도(참고)", "혼합ID→두 화자로 분리" + ("(동수)" if tie else ""))
            ra, rb = ("tie", "tie") if tie else ("major", "minor")
            gset = set(gate_pass[key])
            build(f"{key}#a", major, [i for i in major if i in gset], ra, between, key)
            build(f"{key}#b", minor, [i for i in minor if i in gset], rb, between, key)
        else:                                            # 1차 동작(비교용): 다수만, 동수면 제외
            if tie:
                funnel.reject("화자 순도", "혼합ID(동수)")
                continue
            funnel.reject("화자 순도(참고)", "혼합ID→다수군집만")
            build(key, major, [i for i in gate_pass[key] if i in set(major)], "major", between, key)
    funnel.stage("화자 순도 통과(= 선택 풀)", n_pure_clips, len(pool))
    jl_write(run / "work" / "pool.jsonl", pool)
    np.savez_compressed(run / "work" / "pool_emb.npz", centroids=np.stack(cents) if cents else np.zeros((0, 1)),
                        **{f"c{i}": calib_embs[p["speaker_key"]] for i, p in enumerate(pool)})
    json_write(run / "work" / "funnel_pool.json", {**funnel.to_dict(), **funnel_extra})


# ---------------------------------------------------------------- 4. extras (verify 임베딩·성별)
_X = None


def make_extras_models(cfg):
    """(verify 임베더, 성별 분류기). 테스트는 이 함수를 가짜로 바꾼다."""
    from .embed import WespeakerEmbedder
    from .gender import GenderClassifier

    return (WespeakerEmbedder(analysis.resolve_onnx(cfg["models"]["embed_verify"])),
            GenderClassifier(cfg["models"]["gender"]))


def _init_extras(cfg):
    global _X, _CFG
    _CFG = cfg
    _X = make_extras_models(cfg)


def extras_sig(sp: dict, cfg: dict) -> str:
    """화자 extras 입력 지문 — 같은 클립·같은 다듬기·같은 모델이면 이전 결과를 재사용."""
    key = {"clips": [(c["rec"]["clip_uid"], rec_sig(c["rec"]), c["res"].get("trim"), c["res"].get("trim_strict"))
                     for c in sp["clips"]],
           "edge_mode": cfg["audio"]["edge_mode"], "p_hi": cfg["gender"]["p_hi"],
           "models": [cfg["models"]["embed_verify"], cfg["models"]["gender"]]}
    return hashlib.sha1(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()


def _extras_part(args):
    from . import audio as A

    part_path, speakers = args[0], args[1]
    cached = args[2] if len(args) > 2 else [None] * len(speakers)
    emb_v, rows = [], []
    ph = float(_CFG["gender"]["p_hi"])
    for sp, hit in zip(speakers, cached, strict=True):
        if hit is not None:
            rows.append(hit[0])
            emb_v.append(hit[1])
            continue
        vs, pf, f0 = [], [], []
        for k, c in enumerate(sp["clips"]):
            y, sr = analysis.ref_audio(c["res"], _CFG)
            s = A.resample(y, sr, 16000)
            vs.append(_X[0](s))
            # 성별: 최고 클립 1개, 불확실하면 다음 클립까지
            if k == 0 or (k == 1 and 1 - ph < pf[0] < ph):
                pf.append(_X[1].p_female(s))
            if c["res"].get("f0"):
                f0.append(c["res"]["f0"])
        emb_v.append(S.unit(np.sum(S.unit(np.stack(vs)), axis=0)))
        rows.append({"speaker_key": sp["speaker_key"], "p_female_clips": [round(p, 4) for p in pf],
                     "f0_median": round(float(np.median(f0)), 1) if f0 else 0.0, "sig": extras_sig(sp, _CFG)})
    np.save(str(part_path) + ".npy", np.stack(emb_v).astype(np.float32))
    jl_write(Path(str(part_path) + ".jsonl"), rows)
    return len(rows)


def stage_extras(cfg: dict, run: Path, log=print, reuse_from: list[str] | None = None) -> None:
    pool = jl_read(run / "work" / "pool.jsonl")
    d = run / "work" / "extras"
    d.mkdir(parents=True, exist_ok=True)
    cache = {}
    for rd in reuse_from or []:
        info, ev = load_extras(Path(rd))
        cache.update({r["sig"]: (r, ev[k]) for k, r in info.items() if r.get("sig")})
    ps = max(1, int(cfg["run"]["part_size"]) // 4)
    jobs, n_hit = [], 0
    for i in range(0, len(pool), ps):
        p = d / f"part_{i // ps:05d}"
        if not Path(str(p) + ".jsonl").exists():
            part = pool[i:i + ps]
            hits = [cache.get(extras_sig(sp, cfg)) for sp in part]
            hits = [None if h is None else ({**h[0], "speaker_key": sp["speaker_key"]}, h[1])
                    for h, sp in zip(hits, part, strict=True)]
            n_hit += sum(h is not None for h in hits)
            jobs.append((p, part, hits))
    log(f"[extras] speakers={len(pool)} parts_todo={len(jobs)} reused={n_hit}")
    if not jobs:
        return
    t0, done = time.time(), 0
    for n in _run_parts(int(cfg["run"]["workers"]), _init_extras, cfg, _extras_part, jobs):
        done += n
        log(f"[extras] {done} speakers {time.time() - t0:.0f}s")


def load_extras(run: Path) -> tuple[dict, dict]:
    info, ev = {}, {}
    for j in sorted((run / "work" / "extras").glob("part_*.jsonl")):
        E = np.load(str(j)[: -len(".jsonl")] + ".npy")
        for r, e in zip(jl_read(j), E, strict=False):
            info[r["speaker_key"]] = r
            ev[r["speaker_key"]] = e
    return info, ev


# ---------------------------------------------------------------- 5. select
EMB_FILES = {"primary": "embeddings_primary.npy", "verify": "embeddings_verify.npy"}


def model_ids(cfg: dict) -> dict:
    return {k: analysis.sha256_file(analysis.resolve_onnx(cfg["models"][f"embed_{k}"])) for k in EMB_FILES}


def load_existing(dirs: list[str], cfg: dict, mids: dict, run: Path | None = None) -> list[S.Speaker]:
    """기존 확정 셋(이전 run 디렉터리들) → Speaker(existing=True). 임베딩 모델이 다르면 거부."""
    out = []
    for d in dirs:
        d = Path(d)
        idx = jl_read(d / "embeddings_index.jsonl")
        meta = json.loads((d / "embeddings_meta.json").read_text(encoding="utf-8"))
        for k in EMB_FILES:
            if meta["model_sha256"][k] != mids[k]:
                raise ValueError(f"기존 셋 {d} 의 {k} 임베딩 모델이 현재와 다르다 — 재계산 필요")
        P, Vv = np.load(d / EMB_FILES["primary"]), np.load(d / EMB_FILES["verify"])
        refs = {r["ref_speaker_id"]: r for r in jl_read(d / "refs.jsonl")}
        for i, row in enumerate(idx):
            r = refs[row["ref_speaker_id"]]
            out.append(S.Speaker(key=row["ref_speaker_id"], group=r["group"], gender=r["gender_est"],
                                 score=float(r["scores"]["score"]), emb_p=P[i], emb_v=Vv[i], existing=True,
                                 payload={"ref_speaker_id": r["ref_speaker_id"], "source": r["source"],
                                          "platform": r.get("platform", "unknown"), "batch": r["batch"],
                                          "audio_rel": r["audio"], "ref_text": r["ref_text"],
                                          "listen_prefix": os.path.relpath(d.resolve(), (run / "listen").resolve()) + "/"
                                          if run else str(d.resolve()) + "/"}))
    return out


def next_id_number(existing: list[S.Speaker], prefix: str) -> int:
    nums = [int(s.key[len(prefix):]) for s in existing if s.key.startswith(prefix) and s.key[len(prefix):].isdigit()]
    return max(nums, default=0) + 1


def stage_select(cfg: dict, run: Path, existing_dirs: list[str] | None = None, run_meta: dict | None = None,
                 log=print) -> dict:
    pool = jl_read(run / "work" / "pool.jsonl")
    Z = np.load(run / "work" / "pool_emb.npz")
    cents = Z["centroids"]
    info, ev = load_extras(run)
    g = cfg["gender"]
    mids = model_ids(cfg)
    existing = load_existing(existing_dirs or [], cfg, mids, run)

    speakers, calib_embs, groups = [], {}, {}
    n_no_extras = 0
    for i, p in enumerate(pool):
        calib_embs[p["speaker_key"]] = Z[f"c{i}"]
        groups[p["speaker_key"]] = p["group"]
        x = info.get(p["speaker_key"])
        if x is None:
            n_no_extras += 1
            continue
        gender, pf = S.assign_gender(x["p_female_clips"], float(g["p_hi"]))
        p.update(gender_est=gender, p_female=round(pf, 4), f0_median=x["f0_median"])
        speakers.append(S.Speaker(key=p["speaker_key"], group=p["group"], gender=gender, score=p["score"],
                                  emb_p=cents[i], emb_v=ev[p["speaker_key"]], payload=p))

    # --- 임계값 보정 통계(이 데이터 분포) ---
    rng = np.random.default_rng(int(cfg["run"]["seed"]))
    same_clip, diff_clip = S.group_clip_pairs(calib_embs, groups, rng)
    split = S.split_half_centroids(calib_embs)
    cross_c = S.cross_group_centroids({s.key: s.emb_p for s in speakers}, groups, rng)
    cross_v = S.cross_group_centroids({s.key: s.emb_v for s in speakers}, groups, rng)
    eer_clip, thr_clip = S.eer_threshold(same_clip, diff_clip)
    eer_cent, thr_cent = S.eer_threshold(split, cross_c)
    pct = lambda a, qs: {f"p{q}": round(float(np.percentile(a, q)), 4) for q in qs} if len(a) else {}  # noqa: E731
    calibration = {
        "primary": {
            "same_id_clip_pairs": {"n": int(len(same_clip)), **pct(same_clip, (1, 5, 50))},
            "cross_group_clip_pairs": {"n": int(len(diff_clip)), **pct(diff_clip, (50, 99, 99.9))},
            "clip_eer": round(eer_clip, 4), "clip_eer_thr": round(thr_clip, 4),
            "split_half_centroids": {"n": int(len(split)), **pct(split, (0.5, 1, 2, 5, 50))},
            "cross_group_centroids": {"n": int(len(cross_c)), **pct(cross_c, (50, 99, 99.9, 99.99))},
            "centroid_eer": round(eer_cent, 4), "centroid_eer_thr": round(thr_cent, 4),
            "hist": {"same_clip": S.histogram(same_clip), "cross_clip": S.histogram(diff_clip),
                     "split_half": S.histogram(split), "cross_centroid": S.histogram(cross_c)},
            "frac_cross_centroid_ge_thr": round(float(np.mean(cross_c >= cfg["dedup"]["thr_primary"])), 6)
            if len(cross_c) else None,
        },
        "verify": {
            "cross_group_centroids": {"n": int(len(cross_v)), **pct(cross_v, (50, 99, 99.9, 99.99))},
            "hist": {"cross_centroid": S.histogram(cross_v)},
            "frac_cross_centroid_ge_thr": round(float(np.mean(cross_v >= cfg["dedup"]["thr_verify"])), 6)
            if len(cross_v) else None,
        },
    }
    # 융합 점수(w_p·cp + w_v·cv) = 가중 연결 벡터의 내적 — 같은 무작위 쌍으로 두 모델을 함께 본다
    rule = S.DupRule(cfg["dedup"])
    fused_vec = {s.key: np.concatenate([np.sqrt(rule.wp) * s.emb_p, np.sqrt(rule.wv) * s.emb_v]) for s in speakers}
    cross_f = S.cross_group_centroids(fused_vec, groups, rng)
    frac_f = float(np.mean(cross_f >= rule.tf)) if len(cross_f) else float("nan")
    calibration["fused"] = {
        "rule": rule.kind, "thr_fused": rule.tf, "weights": [rule.wp, rule.wv],
        "cross_group_centroids": {"n": int(len(cross_f)), **pct(cross_f, (50, 99, 99.9, 99.99))},
        "frac_cross_ge_thr": round(frac_f, 7),
        "expected_false_matches_per_candidate_at_5000": round(frac_f * int(cfg["run"]["target_speakers"]), 3),
        "hist": {"cross_centroid": S.histogram(cross_f)},
        "note": "다른 채널 쌍에도 실제 같은 사람(게스트·재방송)이 섞여 있어 이 비율은 거짓 일치율의 상한이다",
    }
    # 풀 전체 중복 구조(채널 무시 전 쌍) — 같은 그룹/다른 그룹 쌍 수·융합 점수 히스토그램
    calibration["pool_pairs"] = pool_pair_stats(speakers, cfg)

    n_target = int(cfg["run"]["target_speakers"])
    human, human_stats = load_human_judgements(cfg, speakers + list(existing), pool)
    chosen, stats, near = S.verify_loop(speakers, existing, cfg, n_target, human)
    stats.update(human_stats)
    log(f"[select] pool={len(speakers)} chosen={len(chosen)} stats={ {k: v for k, v in stats.items() if k != 'dup_pairs'} }")

    # --- 산출 ---
    prefix = cfg["run"]["id_prefix"]
    nxt = next_id_number(existing, prefix)
    for k, s in enumerate(chosen):
        s.payload["ref_speaker_id"] = f"{prefix}{nxt + k:06d}"
    refs = report.write_refs(cfg, run, chosen, near, log=log)
    order = [s.payload["ref_speaker_id"] for s in chosen]
    # 0명 선택도 정상 결과다(전원 기존 셋과 중복 등) — 빈 (0, D) 임베딩으로 쓰면 다음 배치의 --existing 이 된다
    pool_all = chosen + speakers + list(existing)
    for k, attr in (("primary", "emb_p"), ("verify", "emb_v")):
        dim = next((getattr(x, attr).shape[0] for x in pool_all if getattr(x, attr) is not None), 0)
        M = np.stack([getattr(x, attr) for x in chosen]) if chosen else np.zeros((0, dim))
        np.save(run / EMB_FILES[k], M.astype(np.float32))
    jl_write(run / "embeddings_index.jsonl", ({"row": i, "ref_speaker_id": rid} for i, rid in enumerate(order)))
    json_write(run / "embeddings_meta.json", {
        "kind": "speaker_centroid_l2norm", "model_sha256": mids,
        "model_path": {k: analysis.resolve_onnx(cfg["models"][f"embed_{k}"]) for k in EMB_FILES},
        "note": "증분 배치의 중복 검사 기준 — 같은 모델(sha256)로 만든 임베딩끼리만 비교한다"})
    json_write(run / "calibration.json", calibration)
    report.write_pairs_csv(run, near, cfg)

    funnel_scan = json.loads((run / "work" / "funnel_scan.json").read_text(encoding="utf-8"))
    funnel_pool = json.loads((run / "work" / "funnel_pool.json").read_text(encoding="utf-8"))
    extra_stage = {"stage": "성별·검증 임베딩 완료", "clips": None, "speakers": len(speakers),
                   "note": f"누락 {n_no_extras}"}
    gcount = Counter(s.gender for s in speakers)
    summary = {
        "run_id": run.name, "batch": cfg["run"]["batch"], "n_selected": len(chosen), "target": n_target,
        "pool_gender": dict(gcount), "select_stats": {k: v for k, v in stats.items() if k != "dup_pairs"},
        "dup_pairs_sample": stats.get("dup_pairs", [])[:50],
        "batch_summary": S.summarize(chosen),
        "cumulative_summary": S.summarize(list(existing) + chosen),
        "n_existing": len(existing),
        "near_pairs": len(near),
        "phone": {"n": len(refs), "phone_like": sum(bool(r.get("phone_like")) for r in refs),
                  "ratio": round(sum(bool(r.get("phone_like")) for r in refs) / max(len(refs), 1), 4),
                  "thr_hi_minus_mid_db": cfg["phone"]["hi_minus_mid_thr"]},
    }
    json_write(run / "work" / "select_summary.json", summary)
    meta = dict(run_meta or {})
    meta.update({"config": cfg, "config_digest": digest(cfg), "code_hash": code_hash(),
                 "model_sha256": {**mids, "dnsmos": analysis.sha256_file(cfg["models"]["dnsmos"]),
                                  "silero_vad": analysis.sha256_file(cfg["models"]["silero_vad"]),
                                  "gender": analysis.sha256_file(cfg["models"]["gender"])},
                 "provider": json.loads((run / "work" / "provider_meta.json").read_text(encoding="utf-8")),
                 "existing_dirs": existing_dirs or [], "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    json_write(run / "run_meta.json", meta)
    report.write_report(cfg, run, funnel_scan, funnel_pool, extra_stage, summary, calibration, refs, pool, meta)
    report.write_listen(cfg, run, refs)
    report.write_pair_listen(cfg, run, near)
    by_key = {x.key: x for x in speakers + list(existing)}
    merged = [(by_key[a], by_key[b], cp, cv) for a, b, cp, cv in stats.get("dup_pairs", [])
              if a in by_key and b in by_key]
    summary["merged_listen_pairs"] = report.write_merged_listen(cfg, run, merged, log=log)
    json_write(run / "work" / "select_summary.json", summary)
    return summary


def load_human_judgements(cfg: dict, speakers: list, pool: list[dict]) -> tuple[dict, dict]:
    """사람 동일 화자 판정(이전 run 의 pair_judgements*.json)을 이번 풀의 화자 키에 옮긴다.

    판정 파일의 a/b 는 그 run 의 ref_speaker_id 다. 그 run 의 refs.jsonl 로 ref(+예비) 클립을 찾고, 이번 풀에서
    그 클립을 멤버로 가진 화자(혼합ID 분리 #a/#b 포함)로 옮긴다. 못 찾으면 원 화자 키가 하나뿐일 때만 그 키.
    반환: ({키: {상대 키: "same"|"diff"}}, 통계). "모름" 은 쓰지 않는다.
    """
    uid2key: dict[str, str] = {}
    base2keys: dict[str, list[str]] = defaultdict(list)
    for p in pool:
        for u in p.get("member_clip_uids", []):
            uid2key[u] = p["speaker_key"]
        base2keys[p.get("base_speaker_key", p["speaker_key"])].append(p["speaker_key"])
    for x in speakers:                                   # 기존 셋 화자는 ref_speaker_id 가 곧 키
        if x.existing:
            uid2key.setdefault(x.key, x.key)
    out: dict[str, dict[str, str]] = defaultdict(dict)
    st = Counter()
    for item in cfg["dedup"].get("human_judgements") or []:
        refs = {r["ref_speaker_id"]: r for r in jl_read(Path(item["refs"]))}
        judg = json.loads(Path(item["judgements"]).read_text(encoding="utf-8"))

        def key_of(rid: str, refs: dict = refs) -> str | None:
            r = refs.get(rid)
            if r is None:
                return uid2key.get(rid)
            def uid(x):
                return x.get("clip_uid") or (f"{r['source']}:{x['source_ref']['segment_id']}"
                                             if "segment_id" in x.get("source_ref", {}) else None)

            uids = [u for u in [uid(r)] + [uid(e) for e in r.get("reserves", [])] if u]
            for u in uids:
                if u in uid2key:
                    return uid2key[u]
            sr_ = r["source_ref"]
            base = r.get("crawl_speaker_key") or f"{r['source']}:{sr_.get('channel_id')}:{sr_.get('speaker_id')}"
            ks = base2keys.get(base, [])
            return ks[0] if len(ks) == 1 else None

        for j in judg:
            st["loaded"] += 1
            rel = {"같음": "same", "다름": "diff"}.get(j.get("judge"))
            if rel is None:
                st["unknown_skipped"] += 1
                continue
            ka, kb = key_of(j["a"]), key_of(j["b"])
            if not ka or not kb or ka == kb:
                st[f"unmapped_{rel}"] += 1
                continue
            out[ka][kb] = out[kb][ka] = rel
            st[f"mapped_{rel}"] += 1
    return dict(out), {"human_judgements": dict(st)}


def pool_pair_stats(speakers: list[S.Speaker], cfg: dict, block: int = 2048) -> dict:
    """풀 전체(채널 경계 무시) 쌍 — 중복 규칙 초과 쌍 수(같은/다른 그룹)와 융합 점수 히스토그램."""
    if len(speakers) < 2:
        return {}
    rule = S.DupRule(cfg["dedup"])
    P = np.stack([s.emb_p for s in speakers])
    Vm = np.stack([s.emb_v for s in speakers])
    grp = np.array([s.group for s in speakers])
    c = Counter()
    deg = np.zeros(len(speakers), int)
    hist = {"same": np.zeros(50, int), "cross": np.zeros(50, int)}
    for a in range(0, len(speakers), block):
        sp = P[a:a + block] @ P.T
        sv = Vm[a:a + block] @ Vm.T
        for r in range(sp.shape[0]):
            i = a + r
            cp, cv = sp[r, i + 1:], sv[r, i + 1:]
            same = grp[i + 1:] == grp[i]
            fu = rule.wp * cp + rule.wv * cv
            for lab, msk in (("same", same), ("cross", ~same)):
                hist[lab] += np.histogram(fu[msk], bins=50, range=(0.0, 1.0))[0]
            js = np.flatnonzero(rule.margin(cp, cv) >= 0)
            deg[i] += len(js)
            deg[i + 1 + js] += 1
            c["same_group"] += int(same[js].sum())
            c["cross_group"] += int((~same[js]).sum())
    edges = [round(x, 2) for x in np.linspace(0, 1, 51)]
    return {"rule": rule.kind, "dup_pairs_same_group": c["same_group"], "dup_pairs_cross_group": c["cross_group"],
            "speakers_with_dup": int((deg > 0).sum()), "max_degree": int(deg.max()),
            "fused_hist_edges": edges, "fused_hist_same_group": hist["same"].tolist(),
            "fused_hist_cross_group": hist["cross"].tolist()}
