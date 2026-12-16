"""품질 평가 보고 — qc_samples ⨝ utterances ⨝ speakers 통계(화자·길이 구간·설정판·플랫폼별) 와 라운드 전체 요약 (LLD §12-3·§13).

    python -m scripts.qc_report --config config.yaml (--run-id ID | --latest [--arm base]) [--group-by overall|speaker|bin|config|platform]
           [--min-n 1] [--limit N] [--format json|tsv] [--read-prefix DB_RO_]

**읽기 전용**(세션 READ ONLY 연결) — 아무것도 쓰지 않는다. 기본은 화자별(불량률 내림차순). `overall` 은 라운드 전체 비율 + Wilson 95 % 구간 + 가중 비율.
KPI 비율은 arm=base 라운드에서만 의미가 있다(위험 암은 편향 표본). 정리(purge)로 지워진 발화는 JOIN 에서 빠지므로 `orphans` 를 함께 낸다.
출력에 측정 임계판(`threshold_version`)을 싣는다. 판이 섞인 라운드·eval_version 은 세지 않고 거부한다(exit 2 — v1·v2 는 반복·붕괴·빈 소리 정의가 다르다).
종료 코드: 0 · 2 인자·설정 오류(라운드 없음·임계판 섞임 포함) · 3 DB 불가 · 4 qc_* 표 없음(스키마 v8 이행 전).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import pymysql

_SRC = str(Path(__file__).resolve().parents[1])
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from lib import qc_repo, qc_report  # noqa: E402
from lib.config import load_config, load_db_creds  # noqa: E402
from lib.errors import ConfigError, DBUnavailable  # noqa: E402
from scripts.retry_failed import ER_NO_SUCH_TABLE, EXIT_CONFIG, EXIT_DB, EXIT_OK, EXIT_SCHEMA  # noqa: E402

log = logging.getLogger("qc_report")
TSV_COLS = ("group", "n", "n_error", "n_speakers", "cer_mean", "bad", "bad_rate", "leak", "leak_chance_exp", "tail", "repeat", "collapse", "empty",
            "dur_mean", "hit_rate", "weight_sum")


def to_tsv(rows: list[dict[str, Any]]) -> str:
    """보고 행 → TSV(헤더 포함)."""
    lines = ["\t".join(TSV_COLS)]
    for r in rows:
        lines.append("\t".join("" if r.get(c) is None else str(r[c]) for c in TSV_COLS))
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """보고를 stdout 에 낸다."""
    ap = argparse.ArgumentParser(prog="qc_report", description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--env-file", default=".env")
    ap.add_argument("--read-prefix", default="DB_RO_")
    sel = ap.add_mutually_exclusive_group(required=True)
    sel.add_argument("--run-id", type=int)
    sel.add_argument("--latest", action="store_true")
    sel.add_argument("--combined-eval-version", default=None, metavar="V", help="한 eval_version 의 모든 암(기본·확인·위험)을 합친 화자별 보기(발화 중복 제거 — KPI 비율의 근거가 아니다)")
    ap.add_argument("--arm", choices=qc_repo.ARMS, default=None, help="--latest 일 때 암 지정")
    ap.add_argument("--group-by", choices=("overall", *qc_report.GROUPS), default="speaker")
    ap.add_argument("--min-n", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--format", choices=("json", "tsv"), default="json")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    rdb = None
    try:
        cfg = load_config(args.config, env_path=args.env_file)
        rdb = qc_repo.open_reader(load_db_creds(args.read_prefix), 1, cfg.db.retry_max_sec)
        if args.combined_eval_version:
            crows = qc_report.combined_by_speaker(rdb, args.combined_eval_version, args.min_n, args.limit)
            if args.format == "tsv":
                text = to_tsv(crows).rstrip("\n")
            else:
                text = json.dumps({"combined_eval_version": args.combined_eval_version, "threshold_version": crows[0]["threshold_version"] if crows else None,
                                   "note": "모든 암 합산(발화 중복 제거) — KPI 비율의 근거가 아니다", "rows": crows}, ensure_ascii=False, default=str)
            print(text)
            return EXIT_OK
        run_id = args.run_id if not args.latest else qc_report.latest_run_id(rdb, args.arm)
        if run_id is None:
            raise ConfigError("--latest", "끝난(done) 라운드가 없다")
        head = qc_report.overall(rdb, run_id)
        if args.group_by == "overall":
            out: Any = {**head, "orphans": qc_report.orphan_count(rdb, run_id)}
            text = json.dumps(out, ensure_ascii=False, default=str)
        else:
            rows = qc_report.by_group(rdb, run_id, args.group_by, args.min_n, args.limit)
            if args.format == "tsv":
                text = to_tsv(rows).rstrip("\n")
            else:
                text = json.dumps({"run": {k: head[k] for k in ("run_id", "eval_version", "kind", "arm", "status", "n", "threshold_version")}, "group_by": args.group_by,
                                   "orphans": qc_report.orphan_count(rdb, run_id), "rows": rows}, ensure_ascii=False, default=str)
    except (ConfigError, ValueError) as e:
        log.error("설정·인자 오류: %s", e)
        return EXIT_CONFIG
    except pymysql.err.ProgrammingError as e:
        if e.args and e.args[0] == ER_NO_SUCH_TABLE:
            log.error("qc_* 표가 없다(스키마 v8 이행 전) — `make db-schema` 를 먼저 실행할 것")
            return EXIT_SCHEMA
        raise
    except DBUnavailable as e:
        log.error("DB 불가: %s", e)
        return EXIT_DB
    finally:
        if rdb is not None:
            rdb.close()
    print(text)
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
