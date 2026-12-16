'스키마 적용·이행 (멱등)'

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
from lib.db import NO_FILL_PENDING, Db, apply_schema, failure_ledger, migrate_schema, reconcile_failures  # noqa: E402
from lib.errors import ConfigError, DBUnavailable, SchemaError  # noqa: E402

log = logging.getLogger("apply_schema")
SCHEMA = Path(__file__).resolve().parents[2] / "schema" / "synth_speech.sql"


EXIT_PLANNER_ACTIVE = 5


def planner_lock_holder(db: Db, infra_id: str) -> int | None:
    """`synth_planner:<infra>` 잠금을 쥔 접속 ID(없으면 None) — IS_USED_LOCK. planner·purge_trial 이 쓰는 잠금 이름과 같다."""
    return db.call_with_retry(lambda cur: (cur.execute("SELECT IS_USED_LOCK(%s) AS holder", (f"synth_planner:{infra_id}",)),
                                           cur.fetchone()["holder"])[1])


def main(argv: list[str] | None = None) -> int:
    """적용(또는 dry-run) 후 JSON 한 줄 출력."""
    ap = argparse.ArgumentParser(prog="apply_schema", description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--env-file", default=".env")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--reconcile", action="store_true", help="v5 틈 메우기(옛 작업자가 남긴 실패 채우기 + queued 닫기) — 스키마는 안 바꾼다")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        cfg = load_config(args.config, env_path=args.env_file)
        db = Db(load_db_creds(cfg.db.env_prefix), 1, cfg.db.retry_max_sec)
    except ConfigError as e:
        log.error("설정 오류: %s", e)
        return 2
    try:
        if args.dry_run:
            version = db.call_with_retry(lambda cur: (cur.execute(
                "SELECT v FROM schema_meta WHERE k='schema_version'"), cur.fetchone())[1])
            print(json.dumps({"dry_run": True, "schema_version": version and version["v"],
                              "pending": migrate_schema(db, dry_run=True)}, ensure_ascii=False))
        elif args.reconcile:
            print(json.dumps({"reconcile": reconcile_failures(db)}, ensure_ascii=False, default=str))
        else:
            pending = migrate_schema(db, dry_run=True)
            version = db.call_with_retry(lambda cur: (cur.execute("SELECT v FROM schema_meta WHERE k='schema_version'"), cur.fetchone())[1])
            no_fill = bool(version) and int(version["v"]) >= 5 and set(pending) <= NO_FILL_PENDING   # v5 이상 → v6·v7·v8 만: 채우기가 없어 planner 가 돌아도 안전하다
            holder = planner_lock_holder(db, cfg.infra.infra_id) if pending and not no_fill else None
            if holder is not None:
                log.error("planner 가 활성이다(잠금 synth_planner:%s 를 접속 %s 이 쥠) — 이행 중에 만들어진 발화는 채우기에서 빠진다. "
                          "planner 를 정지한 뒤 다시 실행할 것(예: docker compose stop planner)", cfg.infra.infra_id, holder)
                return EXIT_PLANNER_ACTIVE
            n = apply_schema(db, SCHEMA)
            after = migrate_schema(db, dry_run=True)
            print(json.dumps({"dry_run": False, "statements": n, "migrated": pending, "pending_after": after,
                              "failure_ledger": None if after else failure_ledger(db)}, ensure_ascii=False, default=str))
    except SchemaError as e:
        log.error("이행 불가: %s", e)
        return 4
    except (DBUnavailable, pymysql.MySQLError) as e:   # 권한 부족(1142 등)도 여기 — 위 doc 의 관리자 실행 안내 참고
        log.error("DB 오류: %s", e)
        return 3
    finally:
        db.close()
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
