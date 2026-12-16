"""텍스트 샤드 등록 (LLD §13).

    python -m scripts.register_text_shards --config config.yaml --glob '/path/texts/*.jsonl' [--infra ID] [--source-id ID] [--dry-run]

줄 수를 세고 text_shards 에 넣는다(이미 등록된 uri 는 다른 인프라 포함 건너뜀). 형식 검사는 planner 의
reader 가 줄 단위로 한다(잘못된 줄은 건너뛰고 카운트).

source_id: 샤드의 출처 식별자. --source-id 로 주면 그 값, 안 주면 파일 줄들이 가진 source_id 가 **한 가지뿐일 때** 그 값(source_id 없는 줄은 세지 않는다 — 두 가지 이상 섞였거나 하나도 없으면 NULL, 섞였으면 경고).
정본은 발화 행(utterances.source_id)이고 샤드 값은 요약이다. 요약 출력의 pron_lines 는 pron 키가 있는 줄 수(합성 입력이 text 가 아니라 pron 이 되는 줄).
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import sys
from pathlib import Path

from lib import repo
from lib.config import load_config, load_db_creds
from lib.db import Db
from lib.errors import ConfigError, DBUnavailable
from lib.text import clean_source_id

log = logging.getLogger("register_text_shards")


def count_lines(path: str) -> int:
    """파일 줄 수(마지막 줄 개행 없음도 1줄)."""
    n = 0
    last = b"\n"
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            n += chunk.count(b"\n")
            last = chunk[-1:]
    return n + (0 if last == b"\n" else 1)


def scan_shard(path: str) -> tuple[str | None, int, int]:
    """(공통 source_id | None, source_id 가 서로 다른 값의 수, pron 이 있는 줄 수). JSON 이 아닌 줄은 건너뛴다(형식 검사는 planner 몫)."""
    sids: set[str] = set()
    n_pron = 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if not isinstance(obj, dict):
                continue
            sid = clean_source_id(obj.get("source_id"))
            if sid is not None:
                sids.add(sid)
            if obj.get("pron") is not None:
                n_pron += 1
    return (next(iter(sids)) if len(sids) == 1 else None), len(sids), n_pron


def main(argv: list[str] | None = None) -> int:
    """등록 실행. 종료 코드 0 · 1(대상 없음) · 2 설정 오류 · 3 DB 불가."""
    ap = argparse.ArgumentParser(prog="register_text_shards")
    ap.add_argument("--config", required=True)
    ap.add_argument("--env-file", default=".env")
    ap.add_argument("--glob", required=True)
    ap.add_argument("--infra", default=None)
    ap.add_argument("--source-id", default=None, help="샤드 출처 식별자(없으면 파일 안 source_id 가 모두 같을 때 그 값)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        cfg = load_config(args.config, env_path=args.env_file)
    except ConfigError as e:
        log.error("설정 오류: %s", e)
        return 2
    infra = args.infra or cfg.infra.infra_id
    files = sorted(str(Path(p).resolve()) for p in glob.glob(args.glob))
    if not files:
        log.error("대상 파일 없음: %s", args.glob)
        return 1
    counts = {"inserted": 0, "exists": 0, "lines": 0, "pron_lines": 0}
    db = None
    if not args.dry_run:
        try:
            db = Db(load_db_creds(cfg.db.env_prefix), cfg.db.pool_size, cfg.db.retry_max_sec)
        except ConfigError as e:
            log.error("설정 오류: %s", e)
            return 2
    try:
        for p in files:
            n = count_lines(p)
            file_sid, n_sid, n_pron = scan_shard(p)
            sid = clean_source_id(args.source_id) if args.source_id else file_sid
            if args.source_id is None and n_sid > 1:
                log.warning("%s: source_id 가 %d 가지로 섞여 있다 — 샤드 요약 값은 NULL(발화 행에는 줄마다 기록된다)", p, n_sid)
            counts["lines"] += n
            counts["pron_lines"] += n_pron
            if db is not None:
                counts[repo.register_text_shard(db, infra, p, n, sid)] += 1
    except DBUnavailable as e:
        log.error("DB 불가: %s", e)
        return 3
    finally:
        if db is not None:
            db.close()
    print(json.dumps({"infra_id": infra, "dry_run": args.dry_run, "files": len(files), **counts},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
