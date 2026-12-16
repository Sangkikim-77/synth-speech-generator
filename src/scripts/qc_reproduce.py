'승격한 지표(`lib.qc_metrics`)가 선례 측정을 그대로 재현하는지 대조한다'

from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
from typing import Any

_SRC = str(Path(__file__).resolve().parents[1])
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from lib.qc_metrics import THRESHOLDS, make_all_refs, measure, syl  # noqa: E402

_G: dict[str, Any] = {}


def load_asr(paths: list[str]) -> dict[str, dict[str, Any]]:
    """받아쓰기 조각 JSONL 들 → key 별 {text, n_tok}. 조각이 다 모이지 않은 key 는 뺀다(선례 analyze.py 와 같다)."""
    seg: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    for fn in sorted(paths):
        with open(fn, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if "seg" in r:
                        seg[r["key"]][r["seg"]] = r
    out: dict[str, dict[str, Any]] = {}
    for k, d in seg.items():
        nseg = max(r["nseg"] for r in d.values())
        if len(d) < nseg:
            continue
        ss = [d[i] for i in range(nseg)]
        out[k] = {"text": " ".join(r["text"] for r in ss).strip(), "n_tok": max(r["n_tok"] for r in ss)}
    return out


def _init(asr: dict[str, dict[str, Any]], ref_syl: dict[str, str], all_refs: list[tuple[str, str]]) -> None:
    _G.update(asr=asr, ref_syl=ref_syl, all_refs=all_refs)


def _one(u: dict[str, Any]) -> dict[str, Any] | None:
    a = _G["asr"].get(str(u["utt_id"]))
    if a is None:
        return None
    m = measure(utt_id=u["utt_id"], speaker_id=u["speaker_id"], text=u["text"], pron=u["pron"], hyp=a["text"], n_tok=a["n_tok"],
                ref_syl=_G["ref_syl"].get(u["speaker_id"], ""), all_refs=_G["all_refs"])
    return {"cer": m["cer"], "bad": m["bad_flag"], "leak": m["leak_flag"], "runaway": int((a["n_tok"] or 0) >= 250), "empty": m["empty_flag"]}


def reproduce(sample: list[dict[str, Any]], asr: dict[str, dict[str, Any]], speakers: dict[str, dict[str, Any]], procs: int = 1) -> dict[str, Any]:
    """측정을 다시 돌려 요약(summary.json 의 overall.mean·overall.bad_rate·flags 와 같은 이름)을 낸다."""
    ref_texts = {sid: v.get("ref_text") for sid, v in speakers.items()}
    ref_syl = {s: syl(t or "") for s, t in ref_texts.items()}
    all_refs = make_all_refs(ref_texts)
    if procs > 1:
        with Pool(procs, initializer=_init, initargs=(asr, ref_syl, all_refs)) as pool:
            res = pool.map(_one, sample, chunksize=200)
    else:
        _init(asr, ref_syl, all_refs)
        res = [_one(u) for u in sample]
    R = [r for r in res if r is not None]
    n = len(R)
    th = THRESHOLDS[1]
    return {"n_utts_sampled": len(sample), "n_utts_asr": n,
            "mean": round(sum(min(1.0, r["cer"]) for r in R) / n, 4) if n else None,
            "bad_rate": round(sum(1 for r in R if min(1.0, r["cer"]) > th["bad_cer"]) / n, 4) if n else None,
            "flags": {"bad": sum(r["bad"] for r in R), "leak": sum(r["leak"] for r in R), "runaway": sum(r["runaway"] for r in R),
                      "empty": sum(r["empty"] for r in R)}}


def compare_with_summary(got: dict[str, Any], summary: dict[str, Any]) -> list[str]:
    """선례 summary.json 과 다른 항목의 설명 목록(비면 일치)."""
    diffs: list[str] = []
    want = {"n_utts_asr": summary["n_utts_asr"], "mean": summary["overall"]["mean"], "bad_rate": summary["overall"]["bad_rate"]}
    for k, v in want.items():
        if got[k] != v:
            diffs.append(f"{k}: 선례 {v} ≠ 재계산 {got[k]}")
    for k in ("bad", "leak", "runaway", "empty"):
        if got["flags"][k] != summary["flags"][k]:
            diffs.append(f"flags.{k}: 선례 {summary['flags'][k]} ≠ 재계산 {got['flags'][k]}")
    return diffs


def main(argv: list[str] | None = None) -> int:
    """재현 결과를 JSON 한 줄로 출력한다(불일치면 종료 1)."""
    ap = argparse.ArgumentParser(prog="qc_reproduce", description=__doc__.split("\n")[0])
    ap.add_argument("--asr-glob", required=True)
    ap.add_argument("--sample", required=True)
    ap.add_argument("--speakers", required=True)
    ap.add_argument("--summary", default=None)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)
    paths = glob.glob(args.asr_glob)
    if not paths:
        print(f"받아쓰기 파일 없음: {args.asr_glob}", file=sys.stderr)
        return 2
    sample = [json.loads(line) for line in open(args.sample, encoding="utf-8") if line.strip()]
    speakers = {r["speaker_id"]: r for r in (json.loads(line) for line in open(args.speakers, encoding="utf-8") if line.strip())}
    if args.limit:
        sample = sample[:args.limit]
    got = reproduce(sample, load_asr(paths), speakers, args.procs)
    out: dict[str, Any] = {"recomputed": got}
    rc = 0
    if args.summary and not args.limit:
        diffs = compare_with_summary(got, json.load(open(args.summary, encoding="utf-8")))
        out["diffs"] = diffs
        out["match"] = not diffs
        rc = 0 if not diffs else 1
    print(json.dumps(out, ensure_ascii=False))
    return rc


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
