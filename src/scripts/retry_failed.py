'실패 발화 재시도 요청'

from __future__ import annotations

import argparse
import getpass
import json
import logging
import os
import sys
from pathlib import Path

import pymysql

_SRC = str(Path(__file__).resolve().parents[1])
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from lib.config import load_config, load_db_creds  # noqa: E402
from lib.db import Db  # noqa: E402
from lib.errors import ConfigError, DBUnavailable  # noqa: E402
from lib.failures import ERROR_KINDS, request_retry  # noqa: E402

log = logging.getLogger("retry_failed")
EXIT_OK, EXIT_CONFIG, EXIT_DB, EXIT_SCHEMA = 0, 2, 3, 4
ER_NO_SUCH_TABLE = 1146


def cli_user() -> str:
    """요청자 기록용 사용자 이름. 컨테이너에서 임의 uid 로 돌면(`--user uid:gid`) passwd 에 없어 getpass 가 KeyError 를 내므로 uid 로 대신한다."""
    try:
        return getpass.getuser()
    except (KeyError, OSError):
        return f"uid{os.getuid()}"


def main(argv: list[str] | None = None) -> int:
    """요청을 넣고 JSON 한 줄(matched·updated·utt_ids)을 출력한다."""
    ap = argparse.ArgumentParser(prog="retry_failed", description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--env-file", default=".env")
    sel = ap.add_mutually_exclusive_group(required=True)
    sel.add_argument("--utt-id", type=int, nargs="+", help="재시도할 실패 발화 utt_id")
    sel.add_argument("--error-kind", nargs="+", choices=ERROR_KINDS, help="이 분류의 실패를 전부")
    ap.add_argument("--requested-by", default=None, help="요청자 기록(기본 cli:<사용자>)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        cfg = load_config(args.config, env_path=args.env_file)
        db = Db(load_db_creds(cfg.db.env_prefix), 1, cfg.db.retry_max_sec)
    except ConfigError as e:
        log.error("설정 오류: %s", e)
        return EXIT_CONFIG
    who = args.requested_by or f"cli:{cli_user()}"
    try:
        res = request_retry(db, args.utt_id, args.error_kind, who, args.dry_run)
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
    print(json.dumps({"dry_run": args.dry_run, "requested_by": who, **res}, ensure_ascii=False))
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
