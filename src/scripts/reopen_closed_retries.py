'반복 실패로 닫힌 뒤 잘림 실패 행을 한 번 다시 연다'

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pymysql

_SRC = str(Path(__file__).resolve().parents[1])
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from lib.config import load_config, load_db_creds  # noqa: E402
from lib.db import Db  # noqa: E402
from lib.errors import ConfigError, DBUnavailable  # noqa: E402
from lib.failures import reopen_closed  # noqa: E402
from scripts.retry_failed import ER_NO_SUCH_TABLE, EXIT_CONFIG, EXIT_DB, EXIT_OK, EXIT_SCHEMA, cli_user  # noqa: E402

log = logging.getLogger("reopen_closed_retries")


def main(argv: list[str] | None = None) -> int:
    """고른(또는 연) 결과를 JSON 한 줄로 출력한다."""
    ap = argparse.ArgumentParser(prog="reopen_closed_retries", description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--env-file", default=".env")
    ap.add_argument("--utt-id", type=int, nargs="+", help="이 실패 발화 utt_id 안에서만")
    ap.add_argument("--requester-prefix", default=None, help="닫히기 전 요청자(requested_by)가 이 문자열로 시작하는 행만")
    ap.add_argument("--requested-by", default=None, help="새 요청자 기록(기본 reopen:<사용자>)")
    ap.add_argument("--confirm", action="store_true", help="실제로 연다(없으면 dry-run — 세기만)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        cfg = load_config(args.config, env_path=args.env_file)
        db = Db(load_db_creds(cfg.db.env_prefix), 1, cfg.db.retry_max_sec)
    except ConfigError as e:
        log.error("설정 오류: %s", e)
        return EXIT_CONFIG
    who = args.requested_by or f"reopen:{cli_user()}"
    try:
        res = reopen_closed(db, args.utt_id, args.requester_prefix, who, dry_run=not args.confirm)
    except pymysql.err.ProgrammingError as e:
        if e.args and e.args[0] == ER_NO_SUCH_TABLE:
            log.error("utt_failures 표가 없다(스키마 v5 이행 전) — `make db-schema` 를 먼저 실행할 것")
            return EXIT_SCHEMA
        raise
    except DBUnavailable as e:
        log.error("DB 불가: %s", e)
        return EXIT_DB
    finally:
        db.close()
    print(json.dumps({"dry_run": not args.confirm, "requested_by": who, **res}, ensure_ascii=False))
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
