"""지난 품질 평가 라운드를 다른 측정 임계판으로 **다시 계산만** 한다 — 저장된 받아쓰기 글(qc_samples.asr_text)로 측정 플래그를 재산출해 표·파일로 낸다 (LLD §12-3 v1.43).

    python -m scripts.qc_recompute --config config.yaml [--env-file .env] [--read-prefix DB_RO_] (--run-id ID [ID …] | --eval-version V)
           [--to-version 2] [--out-dir output/qc_recompute] [--page 2000] [--procs 1] [--limit N]

**읽기만 한다**: 연결은 읽기 전용 세션(`transaction_read_only=1`) 하나뿐이고 qc_samples·qc_runs·utterances 를 포함해 아무 표도 바꾸지 않는다(쓰기 연결을 열지 않는다).
결과는 `<out-dir>/<이름>_v<판>_<시각>/` 아래 파일뿐이다 — `summary.json`(라운드별·전체 건수) · `changes.tsv`(플래그가 바뀐 행과 자기 검사가 어긋난 행 — 문장·받아쓰기 포함)
· `v<판>_<종류>.txt`(새 판에서 그 플래그가 켜진 utt_id — `qc_mark_retry --utt-file` 에 그대로 넣을 수 있다. 다시 계산한 행만).
다시 계산할 수 있는 행은 **받아쓰기 글이 저장된 행**뿐이다(`--store-asr-text all` 라운드는 전부, `flagged` 라운드는 v1 플래그가 켜졌던 행만). 글이 없는 행은 「다시 계산 못 함」으로
따로 센다 — 새 판 0 으로 세지 않는다(새 판이 새로 켤 수 있는 행이 거기 있을 수 있다). 발화가 정리로 지워진 행(목표 문장 없음)도 따로 센다.
**자기 검사**: 저장된 판(행의 threshold_version)으로도 다시 계산해 저장된 플래그와 맞는지 센다 — 받아쓰기 글과 지표 코드가 저장 당시와 같다는 증거다. 누출은 화자 ref_text 가
그 뒤에 바뀌었으면 달라질 수 있어 따로 센다. 누출 밖의 플래그·반복 단위가 하나라도 어긋나면 종료 코드 1(표는 그래도 낸다).
진행 중(running) 라운드도 읽는다 — 읽는 동안 행이 늘 수 있고, 그때까지 쌓인 행만 센다(summary 의 status·n_rows).
종료 코드: 0 · 1 자기 검사 불일치(누출 밖) · 2 설정·인자 오류(라운드 없음 포함) · 3 DB 불가 · 4 qc_* 표 없음.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import Counter
from collections.abc import Sequence
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import pymysql

_SRC = str(Path(__file__).resolve().parents[1])
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from lib import qc_repo, qc_sampler  # noqa: E402
from lib.config import load_config, load_db_creds  # noqa: E402
from lib.db import Db  # noqa: E402
from lib.errors import ConfigError, DBUnavailable  # noqa: E402
from lib.qc_metrics import THRESHOLD_VERSION, THRESHOLDS, make_all_refs, measure_versions, syl  # noqa: E402
from scripts.retry_failed import ER_NO_SUCH_TABLE, EXIT_CONFIG, EXIT_DB, EXIT_OK, EXIT_SCHEMA  # noqa: E402

log = logging.getLogger("qc_recompute")
EXIT_SELFCHECK = 1
FLAGS = ("bad", "leak", "tail", "repeat", "collapse", "empty")
LIST_KINDS = ("tail", "repeat", "collapse", "empty")
STRICT = tuple(f for f in FLAGS if f != "leak")      # 자기 검사에서 반드시 같아야 하는 플래그(누출은 ref_text 가 바뀌면 달라질 수 있다)
TSV_COLS = ("run_id", "utt_id", "speaker_id", "change", "selfcheck", "cer", "n_tok", "len_ratio", "repeat_unit_old", "repeat_unit_new", "text", "pron",
            "asr_text")
ROW_SQL = ("SELECT q.utt_id, q.speaker_id, q.threshold_version, q.asr_text, q.n_tok, q.repeat_unit, q.bad_flag, q.leak_flag, q.tail_flag,"
           " q.repeat_flag, q.collapse_flag, q.empty_flag, u.utt_id AS u_utt, u.text, u.pron"
           " FROM qc_samples q LEFT JOIN utterances u ON u.utt_id = q.utt_id"
           " WHERE q.run_id = %s AND q.read_error IS NULL AND q.asr_text IS NOT NULL AND q.utt_id > %s ORDER BY q.utt_id LIMIT %s")
_G: dict[str, Any] = {}


# ---------------------------------------------------------------- 한 행 (순수 함수)


def recompute_row(row: dict[str, Any], to_version: int, ref_syl: dict[str, str], all_refs: Sequence[tuple[str, str]]) -> dict[str, Any]:
    """저장된 측정 행 하나(+ 발화 text·pron) → {stored, self, new, unit_old, unit_self, unit_new, cer, len_ratio}. 판정이 아니라 다시 잰 측정 플래그다.

    stored = 행에 저장된 플래그(그 행의 판) · self = 같은 판으로 다시 잰 것(자기 검사) · new = to_version 으로 다시 잰 것.
    """
    v_old = int(row["threshold_version"])
    got = measure_versions(utt_id=int(row["utt_id"]), speaker_id=row["speaker_id"], text=row["text"] or "", pron=row["pron"], hyp=row["asr_text"],
                           n_tok=None if row["n_tok"] is None else int(row["n_tok"]), ref_syl=ref_syl.get(row["speaker_id"], ""), all_refs=all_refs,
                           versions=tuple(dict.fromkeys((v_old, to_version))))
    me, new = got[v_old], got[to_version]
    return {"stored": {f: int(row[f + "_flag"] or 0) for f in FLAGS}, "self": {f: me[f + "_flag"] for f in FLAGS}, "new": {f: new[f + "_flag"] for f in FLAGS},
            "unit_old": row["repeat_unit"] or "", "unit_self": me["repeat_unit"], "unit_new": new["repeat_unit"], "cer": new["cer"], "len_ratio": new["len_ratio"]}


def _init(to_version: int, ref_syl: dict[str, str], all_refs: list[tuple[str, str]]) -> None:
    _G.update(to=to_version, ref_syl=ref_syl, all_refs=all_refs)


def _one(row: dict[str, Any]) -> dict[str, Any]:
    return recompute_row(row, _G["to"], _G["ref_syl"], _G["all_refs"])


# ---------------------------------------------------------------- 집계


class Tally:
    """라운드 하나(또는 전체)의 건수."""

    def __init__(self) -> None:
        self.c: Counter = Counter()

    def add(self, r: dict[str, Any]) -> tuple[str, str]:
        """다시 잰 행 하나를 센다. 반환 (바뀐 플래그 설명, 자기 검사 어긋난 항목 설명) — 둘 다 비면 표에 싣지 않는다."""
        c = self.c
        c["recomputed"] += 1
        change, bad = [], []
        for f in FLAGS:
            s, me, n = r["stored"][f], r["self"][f], r["new"][f]
            c[f"stored_{f}"] += s
            c[f"new_{f}"] += n
            if s and not n:
                c[f"{f}_1to0"] += 1
            if n and not s:
                c[f"{f}_0to1"] += 1
            if s != n:
                change.append(f"{f}:{s}>{n}")
            if me != s:
                c[f"selfcheck_{f}"] += 1
                bad.append(f"{f}:{s}≠{me}")
        if r["unit_self"] != r["unit_old"]:
            c["selfcheck_repeat_unit"] += 1
            bad.append(f"unit:{r['unit_old']!r}≠{r['unit_self']!r}")
        if change:
            c["changed_rows"] += 1
        return " ".join(change), " ".join(bad)

    def merge(self, other: Tally) -> None:
        """다른 집계를 더한다."""
        self.c.update(other.c)

    def to_dict(self) -> dict[str, Any]:
        """summary.json 의 한 칸."""
        c = self.c
        out: dict[str, Any] = {k: c[k] for k in ("n_rows", "n_text", "not_recomputable", "orphan", "recomputed", "changed_rows")}
        out["flags"] = {f: {"stored": c[f"stored_{f}"], "new": c[f"new_{f}"], "1to0": c[f"{f}_1to0"], "0to1": c[f"{f}_0to1"]} for f in FLAGS}
        out["selfcheck"] = {**{f: c[f"selfcheck_{f}"] for f in FLAGS}, "repeat_unit": c["selfcheck_repeat_unit"]}
        out["selfcheck_ok"] = all(c[f"selfcheck_{f}"] == 0 for f in STRICT) and c["selfcheck_repeat_unit"] == 0
        return out


# ---------------------------------------------------------------- DB (읽기만)


def select_runs(rdb: Db, run_ids: Sequence[int] | None, eval_version: str | None) -> list[dict[str, Any]]:
    """고른 라운드(run_id·eval_version·arm·status·design 의 임계판). 없는 run_id 가 있으면 ConfigError."""
    if run_ids:
        sql, args = f"SELECT run_id, eval_version, arm, status, design FROM qc_runs WHERE run_id IN ({','.join(['%s'] * len(run_ids))}) ORDER BY run_id", list(run_ids)
    else:
        sql, args = "SELECT run_id, eval_version, arm, status, design FROM qc_runs WHERE eval_version=%s ORDER BY run_id", [eval_version]
    got = rdb.call_with_retry(lambda cur: (cur.execute(sql, args), list(cur.fetchall()))[1])
    missing = sorted(set(run_ids or ()) - {int(r["run_id"]) for r in got})
    if missing or not got:
        raise ConfigError("--run-id/--eval-version", f"라운드가 없다: {missing or eval_version!r}")
    for r in got:
        d = r.pop("design")
        d = (json.loads(d) if isinstance(d, str | bytes) else d) or {}
        r["threshold_version"] = int(d.get("threshold_version", THRESHOLD_VERSION))
    return got


def run_counts(rdb: Db, run_id: int) -> dict[str, int]:
    """라운드의 측정 행 수(읽기 실패 제외)와 그중 받아쓰기 글이 있는 행 수."""
    r = rdb.call_with_retry(lambda cur: (cur.execute(
        "SELECT COUNT(*) AS n, COALESCE(SUM(asr_text IS NOT NULL), 0) AS t FROM qc_samples WHERE run_id=%s AND read_error IS NULL", (run_id,)), cur.fetchone())[1])
    return {"n_rows": int(r["n"]), "n_text": int(r["t"])}


def pages(rdb: Db, run_id: int, page: int, limit: int | None) -> Any:
    """글이 있는 측정 행을 utt_id 순으로 page 개씩(keyset — 진행 중 라운드에서도 같은 행을 두 번 읽지 않는다). limit 이면 그만큼만."""
    last, seen = 0, 0
    while True:
        n = page if limit is None else min(page, limit - seen)
        if n <= 0:
            return
        rows = rdb.call_with_retry(lambda cur, last=last, n=n: (cur.execute(ROW_SQL, (run_id, last, n)), list(cur.fetchall()))[1])
        if not rows:
            return
        yield rows
        seen += len(rows)
        last = int(rows[-1]["utt_id"])


# ---------------------------------------------------------------- 실행


def recompute(rdb: Db, runs: list[dict[str, Any]], to_version: int, out: Path, page: int = 2000, procs: int = 1, limit: int | None = None) -> dict[str, Any]:
    """라운드들을 다시 계산해 out 아래에 summary.json·changes.tsv·v<판>_<종류>.txt 를 쓴다. 반환 summary."""
    ref_texts = qc_sampler.load_ref_texts(rdb)
    ref_syl = {s: syl(t or "") for s, t in ref_texts.items()}
    all_refs = make_all_refs(ref_texts)
    out.mkdir(parents=True, exist_ok=False)
    lists: dict[str, list[int]] = {k: [] for k in LIST_KINDS}
    total = Tally()
    per_run: list[dict[str, Any]] = []
    pool = Pool(procs, initializer=_init, initargs=(to_version, ref_syl, all_refs)) if procs > 1 else None
    if pool is None:
        _init(to_version, ref_syl, all_refs)
    t0 = time.time()
    try:
        with (out / "changes.tsv").open("w", encoding="utf-8") as tsv:
            tsv.write("\t".join(TSV_COLS) + "\n")
            for run in runs:
                rid = int(run["run_id"])
                t = Tally()
                t.c.update(run_counts(rdb, rid))
                for rows in pages(rdb, rid, page, limit):
                    ok = [r for r in rows if r["u_utt"] is not None]
                    t.c["orphan"] += len(rows) - len(ok)
                    res = pool.map(_one, ok, chunksize=50) if pool is not None else [_one(r) for r in ok]
                    for r, x in zip(ok, res, strict=True):
                        change, bad = t.add(x)
                        for k in LIST_KINDS:
                            if x["new"][k]:
                                lists[k].append(int(r["utt_id"]))
                        if change or bad:
                            vals = (rid, r["utt_id"], r["speaker_id"], change, bad, x["cer"], r["n_tok"], x["len_ratio"], x["unit_old"], x["unit_new"],
                                    r["text"], r["pron"], r["asr_text"])
                            tsv.write("\t".join("" if v is None else str(v).replace("\t", " ").replace("\n", " ") for v in vals) + "\n")
                    log.info("run %d: %d 행 다시 계산 (%.1f s)", rid, t.c["recomputed"], time.time() - t0)
                t.c["not_recomputable"] = t.c["n_rows"] - t.c["n_text"]
                total.merge(t)
                per_run.append({"run_id": rid, "eval_version": run["eval_version"], "arm": run["arm"], "status": run["status"],
                                "from_version": run["threshold_version"], **t.to_dict()})
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    for k, ids in lists.items():
        (out / f"v{to_version}_{k}.txt").write_text(f"# v{to_version} {k}_flag=1 (다시 계산한 행만 — 글이 없는 행은 빠져 있다)\n" + "".join(f"{u}\n" for u in sorted(set(ids))),
                                                    encoding="utf-8")
    summary = {"to_version": to_version, "out_dir": str(out), "limit": limit, "sec": round(time.time() - t0, 1), "runs": per_run, "total": total.to_dict(),
               "note": "읽기 전용 다시 계산 — qc_samples 는 바뀌지 않았다. not_recomputable = 받아쓰기 글이 저장되지 않은 행(새 판 0 이 아니다)"}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return summary


def fresh_dir(base: Path) -> Path:
    """아직 없는 출력 폴더 이름(같은 초에 또 돌면 -2, -3 … — 이전 결과를 덮어쓰지 않는다)."""
    p, k = base, 1
    while p.exists():
        k += 1
        p = base.with_name(f"{base.name}-{k}")
    return p


def main(argv: list[str] | None = None) -> int:
    """다시 계산하고 summary 를 JSON 한 줄로 출력한다."""
    ap = argparse.ArgumentParser(prog="qc_recompute", description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--env-file", default=".env")
    ap.add_argument("--read-prefix", default="DB_RO_", help="읽기 전용 계정의 env 접두(세션 READ ONLY 로 연다 — 이 도구는 쓰기 연결을 열지 않는다)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--run-id", type=int, nargs="+")
    src.add_argument("--eval-version")
    ap.add_argument("--to-version", type=int, choices=sorted(THRESHOLDS), default=max(THRESHOLDS))
    ap.add_argument("--out-dir", default="output/qc_recompute")
    ap.add_argument("--page", type=int, default=2000, help="한 번에 읽는 행 수")
    ap.add_argument("--procs", type=int, default=1, help="CPU 프로세스 수")
    ap.add_argument("--limit", type=int, default=None, help="라운드마다 앞 N 행만(시험·견적용)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    rdb = None
    try:
        if args.page < 1 or args.procs < 1 or (args.limit is not None and args.limit < 1):
            raise ConfigError("--page/--procs/--limit", "1 이상이어야 한다")
        cfg = load_config(args.config, env_path=args.env_file)
        rdb = qc_repo.open_reader(load_db_creds(args.read_prefix), 2, cfg.db.retry_max_sec)
        runs = select_runs(rdb, args.run_id, args.eval_version)
        name = args.eval_version or "runs-" + "-".join(str(r) for r in args.run_id)
        summary = recompute(rdb, runs, args.to_version, fresh_dir(Path(args.out_dir) / f"{name}_v{args.to_version}_{time.strftime('%Y%m%d-%H%M%S')}"),
                            args.page, args.procs, args.limit)
    except (ConfigError, ValueError, FileExistsError) as e:
        log.error("설정·인자 오류: %s", e)
        return EXIT_CONFIG
    except pymysql.err.ProgrammingError as e:
        if e.args and e.args[0] == ER_NO_SUCH_TABLE:
            log.error("qc_* 표가 없다(스키마 v8 이행 전)")
            return EXIT_SCHEMA
        raise
    except DBUnavailable as e:
        log.error("DB 불가: %s", e)
        return EXIT_DB
    finally:
        if rdb is not None:
            rdb.close()
    print(json.dumps(summary, ensure_ascii=False, default=str))
    if not summary["total"]["selfcheck_ok"]:
        log.error("자기 검사 불일치 — 저장된 판으로 다시 잰 플래그가 저장값과 다르다(누출 밖): %s", summary["total"]["selfcheck"])
        return EXIT_SELFCHECK
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
