"""정제 파이프라인 실행기 — 4단계(hash → dedup → emit → merge). 입력 파일 단위 프로세스 병렬.

단계(모두 재실행 안전: 결과 파일은 tmp→rename 으로 원자적으로 만들고, 있으면 건너뛴다):
  hash   입력 파일별로 정제를 끝까지 돌려 「살아남은 문장」의 64 비트 해시 배열을 `_work/hash/<unit>.npz` 에 저장.
  dedup  모든 배열을 입력 순서대로 이어 붙여 정렬 → 처음 나온 것만 keep. `_work/keep/<unit>.npz` (keep 마스크 + 문서 id 중복 표).
  emit   입력 파일별로 정제를 다시 돌려(순수 함수라 같은 결과) keep 마스크로 중복 문장을 빼고 길이 묶기 → `_work/emit/<unit>.jsonl(+.stats.json)`.
  merge  소스별로 shard_lines 줄씩 part-NNNNN.jsonl 로 다시 자르고 part 통계·소스 통계·review_sample 을 쓴다.
"""

from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import multiprocessing
import os
import random
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .bundle import Sent, bundle_paragraph, count_syllables, est_sec, make_rng
from .config import R_DUP, R_TAIL, CleanConfig
from .docproc import DocProcessor
from .inputs import InputUnit, discover, iter_docs
from .stats import Stats, est_bin
from .translit import DATA_DIR, DEFAULT_DICT_FILES, Translit, load_dict

WORK = "_work"


# ---------------------------------------------------------------- 공통
@dataclass
class RunOptions:
    """실행 옵션."""

    root: str
    sources: list[str]
    out_dir: str
    cfg: CleanConfig = field(default_factory=CleanConfig)
    jobs: int = 1
    dict_files: list[str] | None = None
    limit_arrow: int | None = None      # Arrow 파일마다 앞 N 행만(시험)
    limit_json: int | None = None       # JSON 파일마다 앞 N 레코드만(시험)
    max_files: int | None = None        # 소스마다 앞 N 파일만(시험)
    phases: tuple[str, ...] = ("hash", "dedup", "emit", "merge")
    force: bool = False
    clean_work: bool = False            # 성공 뒤 중간 산출물(hash·keep·emit·ids) 삭제


def atomic_write_text(path: Path, text: str) -> None:
    """tmp 에 쓰고 rename."""
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj: object) -> None:
    """JSON 을 원자적으로 쓴다."""
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=1))


_TR: dict[tuple, Translit] = {}


def get_translit(dict_files: list[str] | None) -> Translit:
    """프로세스당 한 번 사전을 읽는다."""
    key = tuple(dict_files or ())
    if key not in _TR:
        _TR[key] = Translit(load_dict(dict_files))
    return _TR[key]


def dict_fingerprint(dict_files: list[str] | None) -> str:
    """사전 파일 내용 지문(사전이 바뀌면 중간 산출물을 재사용하지 않게)."""
    h = hashlib.sha1()
    names = list(dict_files or DEFAULT_DICT_FILES) + ["caps_allow.tsv"]   # 대문자 읽기 정책도 출력을 바꾼다
    for n in names:
        p = Path(n) if Path(n).is_absolute() else DATA_DIR / n
        h.update(n.encode())
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


def doc_hash(doc_id: str) -> int:
    """문서 id 의 64 비트 해시."""
    return int.from_bytes(hashlib.blake2b(doc_id.encode("utf-8"), digest_size=8).digest(), "big")


def work_dirs(out: Path) -> dict[str, Path]:
    """작업 폴더 경로들."""
    w = out / WORK
    return {n: w / n for n in ("hash", "keep", "emit", "ids")} | {"root": w}


def run_pool(fn, tasks: list[tuple], jobs: int) -> list:
    """tasks 의 각 인자 튜플로 fn 을 병렬 실행해 결과를 입력 순서대로 돌려준다. jobs<=1 이면 같은 프로세스에서."""
    if jobs <= 1 or len(tasks) <= 1:
        return [fn(*t) for t in tasks]
    ctx = multiprocessing.get_context("fork")
    with cf.ProcessPoolExecutor(max_workers=min(jobs, len(tasks)), mp_context=ctx) as ex:
        futs = [ex.submit(fn, *t) for t in tasks]
        return [f.result() for f in futs]


# ---------------------------------------------------------------- 1. hash
def hash_unit(unit: InputUnit, cfg: CleanConfig, dict_files: list[str] | None, limit: int | None, wd: str) -> dict:
    """입력 파일 하나의 살아남은 문장·문서 id 해시를 저장한다. 이미 있으면 건너뜀."""
    dst = Path(wd) / "hash" / f"{unit.key}.npz"
    if dst.exists():
        return {"unit": unit.key, "skipped": True}
    t0 = time.time()
    tr = get_translit(dict_files)
    stats = Stats()
    proc = DocProcessor(cfg, tr, stats, random.Random(cfg.seed * 1000003 + unit.index))
    h: list[int] = []
    d: list[int] = []
    n_chars = 0
    for doc in iter_docs(unit, cfg, limit):
        d.append(doc_hash(doc.doc_id))
        n_chars += len(doc.text)
        for para in proc.process(doc.text):
            h.extend(s.h for s in para)
    tmp = dst.with_name(dst.name + f".tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        np.savez(f, h=np.asarray(h, dtype=np.uint64), d=np.asarray(d, dtype=np.uint64))
    os.replace(tmp, dst)
    return {"unit": unit.key, "docs": len(d), "sents": len(h), "chars": n_chars, "sec": round(time.time() - t0, 2)}


# ---------------------------------------------------------------- 2. dedup
def dedup(units: list[InputUnit], wd: str) -> dict:
    """모든 해시 배열을 입력 순서로 이어 붙여 처음 나온 문장·문서 id 만 남기는 마스크를 만든다."""
    w = Path(wd)
    hs, ds, hn, dn = [], [], [], []
    for u in units:
        with np.load(w / "hash" / f"{u.key}.npz") as z:
            hs.append(z["h"])
            ds.append(z["d"])
        hn.append(len(hs[-1]))
        dn.append(len(ds[-1]))
    H = np.concatenate(hs) if hs else np.zeros(0, np.uint64)
    D = np.concatenate(ds) if ds else np.zeros(0, np.uint64)
    del hs, ds
    keep = _first_occurrence(H)
    dkeep = _first_occurrence(D)
    off_h = off_d = 0
    info = {"sentences": int(len(H)), "unique_sentences": int(keep.sum()), "docs": int(len(D)), "doc_id_dups": int((~dkeep).sum())}
    for u, a, b in zip(units, hn, dn, strict=False):
        dst = w / "keep" / f"{u.key}.npz"
        tmp = dst.with_name(dst.name + f".tmp{os.getpid()}")
        with open(tmp, "wb") as f:
            np.savez(f, keep=keep[off_h:off_h + a], dkeep=dkeep[off_d:off_d + b])
        os.replace(tmp, dst)
        off_h += a
        off_d += b
    atomic_write_json(w / "dedup.json", info)
    return info


def _first_occurrence(a: np.ndarray) -> np.ndarray:
    """a 에서 같은 값이 여러 번이면 가장 앞의 것만 True 인 마스크(안정 정렬)."""
    n = len(a)
    keep = np.zeros(n, dtype=bool)
    if n == 0:
        return keep
    order = np.argsort(a, kind="stable")
    s = a[order]
    first = np.ones(n, dtype=bool)
    first[1:] = s[1:] != s[:-1]
    keep[order[first]] = True
    return keep


# ---------------------------------------------------------------- 3. emit
def emit_unit(unit: InputUnit, cfg: CleanConfig, dict_files: list[str] | None, limit: int | None, wd: str) -> dict:
    """입력 파일 하나를 정제 → 중복 제거 → 길이 묶기 → shard 로 쓴다. 이미 있으면 건너뜀."""
    w = Path(wd)
    dst = w / "emit" / f"{unit.key}.jsonl"
    stats_path = w / "emit" / f"{unit.key}.stats.json"
    if dst.exists() and stats_path.exists():
        return {"unit": unit.key, "skipped": True}
    t0 = time.time()
    tr = get_translit(dict_files)
    with np.load(w / "keep" / f"{unit.key}.npz") as z:
        keep = z["keep"]
        dkeep = z["dkeep"]
    stats = Stats()
    rng = random.Random(cfg.seed * 1000003 + unit.index)
    proc = DocProcessor(cfg, tr, stats, rng)
    bundle_res = proc.reservoir("bundles", cfg.review_bundles)
    n_lines = 0
    gi = 0       # 살아남은 문장의 입력 단위 안 순번(hash 단계와 같은 순서)
    di = 0       # 문서 순번
    n_chars = 0
    tmp = dst.with_name(dst.name + f".tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as out:
        for doc in iter_docs(unit, cfg, limit):
            n_chars += len(doc.text)
            did = doc.doc_id if dkeep[di] else f"{doc.doc_id}~{unit.index}.{di}"
            if not dkeep[di]:
                stats.c["doc_id_renamed"] += 1
            di += 1
            seg = 0
            for pi, para in enumerate(proc.process(doc.text)):
                # 문단을 「원문에서 연속한 문장」 구간으로 가른다 — 제외된 문장(process 의 brk)과 중복 제거로 빠진 문장 자리에서 끊고,
                # 구간마다 따로 묶는다(빠진 문장을 건너뛰어 앞뒤를 잇지 않는다. 1.5 초 미만 조각은 앞 구간과도 연속이 아니라 제외 — 구간 안 규칙은 그대로)
                runs: list[list[Sent]] = []
                cur: list[Sent] = []
                gap = False
                for s in para:
                    if keep[gi]:
                        if (s.brk or gap) and cur:
                            runs.append(cur)
                            cur = []
                        cur.append(Sent(s.text, s.pron, s.est))
                        gap = False
                    else:
                        proc.exclude(R_DUP, s.text)
                        gap = True
                    gi += 1
                if cur:
                    runs.append(cur)
                bundles: list[list[Sent]] = []
                for ri, run in enumerate(runs):
                    bs, dropped = bundle_paragraph(run, make_rng(cfg.seed, did, pi * 100000 + ri), cfg)
                    bundles.extend(bs)
                    for s in dropped:
                        proc.exclude(R_TAIL, s.text)
                for b in bundles:
                    text = " ".join(s.text for s in b)
                    pron = " ".join(s.pron for s in b)
                    est = est_sec(pron, cfg.syl_per_sec)
                    text_id = f"{unit.source_id}:{did}:{seg:03d}"
                    rec = {"text_id": text_id, "source_id": unit.source_id, "doc_id": did, "seg": seg, "n_sent": len(b),
                           "text": text, "pron": pron, "est_sec": round(est, 3), "origin": doc.origin, "type": unit.source_id}
                    out.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                    seg += 1
                    n_lines += 1
                    stats.c["bundles"] += 1
                    stats.c["sent_in_bundles"] += len(b)
                    stats.c["bundle_syllables"] += count_syllables(pron)
                    stats.est_hist[est_bin(est)] += 1
                    stats.est_total += est
                    bundle_res.add({"text_id": text_id, "text": text, "pron": pron, "est_sec": round(est, 3), "origin": doc.origin})
    if gi != len(keep) or di != len(dkeep):
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"hash 단계와 emit 단계의 문장/문서 수가 다름(unit {unit.key}): {gi}!={len(keep)} 또는 {di}!={len(dkeep)}")
    proc.finish()
    stats.c["chars_in"] += n_chars
    os.replace(tmp, dst)
    sec = time.time() - t0
    d = stats.to_dict()
    d["n_lines"] = n_lines
    d["unit"] = {"key": unit.key, "source_id": unit.source_id, "label": unit.label, "sec": round(sec, 2)}
    atomic_write_json(stats_path, d)
    return {"unit": unit.key, "lines": n_lines, "docs": di, "chars": n_chars, "sec": round(sec, 2)}


# ---------------------------------------------------------------- 4. merge
def part_name(k: int) -> str:
    """part-NNNNN"""
    return f"part-{k:05d}"


def plan_parts(shard_lines: list[int], per_part: int) -> list[list[tuple[int, int, int]]]:
    """shard 별 줄 수 → part 별 [(shard 번호, 시작 줄, 끝 줄)] 계획. 마지막 part 만 per_part 보다 짧을 수 있다."""
    total = sum(shard_lines)
    parts: list[list[tuple[int, int, int]]] = []
    si, off = 0, 0
    for p_start in range(0, total, per_part):
        need = min(per_part, total - p_start)
        segs = []
        while need > 0:
            while off >= shard_lines[si]:
                si += 1
                off = 0
            take = min(need, shard_lines[si] - off)
            segs.append((si, off, off + take))
            off += take
            need -= take
        parts.append(segs)
    return parts


def build_part(src_dir: str, shard_paths: list[str], segs: list[tuple[int, int, int]], k: int, wd: str, source_id: str) -> dict:
    """part 하나를 만든다(jsonl → stats.json 순서로 원자적으로). stats.json 이 있으면 완료로 보고 건너뜀."""
    sd = Path(src_dir)
    name = part_name(k)
    jl = sd / f"{name}.jsonl"
    st = sd / f"{name}.stats.json"
    if jl.exists() and st.exists():
        return {"part": k, "skipped": True}
    tmp = jl.with_name(jl.name + f".tmp{os.getpid()}")
    hist: Counter = Counter()
    est_total = 0.0
    docs: set[str] = set()
    n = n_sent = 0
    ids: list[int] = []
    first = last = None
    with open(tmp, "w", encoding="utf-8") as out:
        for si, a, b in segs:
            with open(shard_paths[si], encoding="utf-8") as f:
                for ln, line in enumerate(f):
                    if ln < a:
                        continue
                    if ln >= b:
                        break
                    out.write(line)
                    rec = json.loads(line)
                    n += 1
                    n_sent += rec["n_sent"]
                    est_total += rec["est_sec"]
                    hist[est_bin(rec["est_sec"])] += 1
                    docs.add(rec["doc_id"])
                    ids.append(doc_hash(rec["text_id"]))
                    last = rec["text_id"]
                    if first is None:
                        first = last
    os.replace(tmp, jl)
    idp = Path(wd) / "ids" / source_id
    idp.mkdir(parents=True, exist_ok=True)
    np.save(idp / f"{name}.npy", np.asarray(ids, dtype=np.uint64))
    atomic_write_json(st, {"part": k, "lines": n, "docs": len(docs), "sentences": n_sent, "est_sec_total": round(est_total, 3),
                           "est_hours": round(est_total / 3600, 4), "est_hist": dict(hist), "first_text_id": first, "last_text_id": last,
                           "bytes": jl.stat().st_size})
    return {"part": k, "lines": n}


def _count_dups(wd: str, source_id: str) -> int:
    """소스 전체 text_id 해시 중복 수(0 이어야 한다)."""
    arrs = [np.load(p) for p in sorted((Path(wd) / "ids" / source_id).glob("part-*.npy"))]
    if not arrs:
        return 0
    a = np.concatenate(arrs)
    return int(len(a) - len(np.unique(a)))


def merge_source(source_id: str, units: list[InputUnit], opts: RunOptions) -> dict:
    """소스 하나의 shard 들을 part 로 다시 자르고 통계·표본을 쓴다(part 단위 병렬)."""
    out = Path(opts.out_dir)
    wd = work_dirs(out)
    sd = out / source_id
    sd.mkdir(parents=True, exist_ok=True)
    for stale in sd.glob("*.tmp*"):   # 이전 실행이 중간에 죽어 남긴 임시 파일
        stale.unlink(missing_ok=True)
    shard_paths: list[str] = []
    shard_lines: list[int] = []
    merged = Stats()
    caps = {"bundles": opts.cfg.review_bundles, "ex": opts.cfg.review_per_rule, "mt": opts.cfg.review_per_rule}
    unit_info = []
    for u in units:
        d = json.loads((wd["emit"] / f"{u.key}.stats.json").read_text(encoding="utf-8"))
        shard_paths.append(str(wd["emit"] / f"{u.key}.jsonl"))
        shard_lines.append(int(d["n_lines"]))
        merged.merge(Stats.from_dict(d), caps)
        unit_info.append(d["unit"])
    plan = plan_parts(shard_lines, opts.cfg.shard_lines)
    tasks = [(str(sd), shard_paths, segs, k, str(wd["root"]), source_id) for k, segs in enumerate(plan)]
    run_pool(build_part, tasks, opts.jobs)
    dups = _count_dups(str(wd["root"]), source_id)
    report = build_report(source_id, merged, opts.cfg, len(units), len(plan), sum(shard_lines), dups, unit_info)
    atomic_write_json(sd / "stats.json", report)
    atomic_write_json(sd / "review_sample.json", build_review(source_id, merged))
    if dups:
        raise RuntimeError(f"{source_id}: text_id 중복 {dups}건")
    return report


def build_report(source_id: str, st: Stats, cfg: CleanConfig, n_files: int, n_parts: int, n_lines: int, dups: int, unit_info: list[dict]) -> dict:
    """소스 통계 JSON(규칙 8)."""
    c = st.c
    units = c["units"]
    ex = {k[3:]: v for k, v in c.items() if k.startswith("ex.")}
    ex_rep = {r: {"n": n, "ratio_of_sentences_in": round(n / units, 5) if units else 0.0} for r, n in sorted(ex.items(), key=lambda x: -x[1])}
    unk_n = ex.get("tn_unknown_english", 0)
    secs = sum(float(u.get("sec", 0)) for u in unit_info)
    hist = {k: st.est_hist.get(k, 0) for k in ("<1.5", "1.5-5", "5-10", "10-15", "15-20", "20-25", "25-30", ">30")}
    mt = {k[3:]: v for k, v in c.items() if k.startswith("mt.")}
    return {
        "source_id": source_id,
        "input_files": n_files,
        "docs_in": c["docs"],
        "paragraphs": c["paragraphs"],
        "sentences_in": units,
        "excluded": ex_rep,
        "excluded_total": sum(ex.values()),
        "survivors_before_dedup": c["survivors"],
        "sentences_in_bundles": c["sent_in_bundles"],
        "long_sentences_split": c["long_split_sentences"],
        "long_split_extra_pieces": c["long_split_extra_pieces"],
        "bundles": c["bundles"],
        "bundle_ratio_of_sentences_in": round(c["sent_in_bundles"] / units, 5) if units else 0.0,
        "unknown_english": {
            "sentences_excluded": unk_n,
            "ratio_of_sentences_in": round(unk_n / units, 5) if units else 0.0,
            "top": [[w, n] for w, n in st.unk.most_common(cfg.unk_top)],
        },
        "est_sec": {
            "hist": hist,
            "mean": round(st.est_total / c["bundles"], 3) if c["bundles"] else 0.0,
            "total_sec": round(st.est_total, 1),
            "total_hours": round(st.est_total / 3600, 2),
        },
        "mt_suspect": {"flagged_sentences": mt.get("flagged", 0), "ratio_of_survivors": round(mt.get("flagged", 0) / c["survivors"], 5) if c["survivors"] else 0.0,
                       "indicators": {k[4:]: v for k, v in mt.items() if k.startswith("ind.")}},
        "doc_id_renamed": c["doc_id_renamed"],
        "text_id_dups": dups,
        "parts": n_parts,
        "lines": n_lines,
        "chars_in": c["chars_in"],
        "emit_cpu_sec": round(secs, 1),
        "config": cfg.to_dict(),
    }


def build_review(source_id: str, st: Stats) -> dict:
    """review_sample.json(규칙 9): 묶음 표본 + 규칙별 제외 문장 표본 + 기계번역 의심 표본."""
    s = st.samples
    return {
        "source_id": source_id,
        "bundles": [x[1] for x in s.get("bundles", [])],
        "excluded_by_rule": {k[3:]: [x[1] for x in v] for k, v in sorted(s.items()) if k.startswith("ex:")},
        "mt_suspect": [x[1] for x in s.get("mt", [])],
    }


# ---------------------------------------------------------------- 전체
def fingerprint(opts: RunOptions, units: list[InputUnit]) -> dict:
    """중간 산출물 재사용 여부를 가르는 지문."""
    return {
        "cfg": opts.cfg.to_dict(), "dict": dict_fingerprint(opts.dict_files),
        "limits": [opts.limit_arrow, opts.limit_json, opts.max_files],
        "units": [(u.index, u.source_id, u.label, os.path.getsize(u.path)) for u in units],
    }


def run(opts: RunOptions, log=print) -> dict:
    """전체 실행. 반환: 단계별 소요·소스별 통계 요약."""
    out = Path(opts.out_dir)
    wd = work_dirs(out)
    for p in wd.values():
        p.mkdir(parents=True, exist_ok=True)
    units = discover(opts.root, opts.sources, opts.max_files)
    fp = fingerprint(opts, units)
    fpp = wd["root"] / "fingerprint.json"
    if fpp.exists() and not opts.force:
        if json.loads(fpp.read_text(encoding="utf-8")) != json.loads(json.dumps(fp)):
            raise RuntimeError(f"{fpp} 와 설정·입력·사전이 다르다 — 이전 중간 산출물을 쓸 수 없다. 다른 --out 을 쓰거나 --force 로 _work 를 비운다.")
    if opts.force:
        import shutil
        for n in ("hash", "keep", "emit", "ids"):
            shutil.rmtree(wd[n], ignore_errors=True)
            wd[n].mkdir(parents=True, exist_ok=True)
    for n in ("hash", "keep", "emit", "ids"):
        for stale in wd[n].rglob("*.tmp*"):
            stale.unlink(missing_ok=True)
    atomic_write_json(fpp, fp)
    summary: dict = {"units": len(units), "phases": {}}

    def lim(u: InputUnit) -> int | None:
        return opts.limit_arrow if u.kind == "arrow" else opts.limit_json

    wds = str(wd["root"])
    if "hash" in opts.phases:
        t0 = time.time()
        res = run_pool(hash_unit, [(u, opts.cfg, opts.dict_files, lim(u), wds) for u in units], opts.jobs)
        summary["phases"]["hash"] = {"sec": round(time.time() - t0, 1), "units": res}
        log(f"[hash] {len(units)} 파일 {summary['phases']['hash']['sec']}초")
    if "dedup" in opts.phases:
        t0 = time.time()
        info = dedup(units, wds)
        summary["phases"]["dedup"] = {"sec": round(time.time() - t0, 1), **info}
        log(f"[dedup] 문장 {info['sentences']} → 고유 {info['unique_sentences']} ({summary['phases']['dedup']['sec']}초)")
    if "emit" in opts.phases:
        t0 = time.time()
        res = run_pool(emit_unit, [(u, opts.cfg, opts.dict_files, lim(u), wds) for u in units], opts.jobs)
        summary["phases"]["emit"] = {"sec": round(time.time() - t0, 1), "units": res}
        log(f"[emit] {len(units)} 파일 {summary['phases']['emit']['sec']}초")
    if "merge" in opts.phases:
        t0 = time.time()
        reports = {}
        for sid in opts.sources:
            su = [u for u in units if u.source_id == sid]
            reports[sid] = merge_source(sid, su, opts)
            log(f"[merge] {sid}: 묶음 {reports[sid]['lines']} · part {reports[sid]['parts']}")
        summary["phases"]["merge"] = {"sec": round(time.time() - t0, 1)}
        summary["reports"] = {sid: {k: r[k] for k in ("docs_in", "sentences_in", "bundles", "parts", "text_id_dups")} | {"hours": r["est_sec"]["total_hours"]} for sid, r in reports.items()}
        if opts.clean_work:
            import shutil
            for n in ("hash", "keep", "emit", "ids"):
                shutil.rmtree(wd[n], ignore_errors=True)
    atomic_write_json(out / "run_summary.json", summary)
    return summary
