"""스키마 v8(품질 평가 표 3개)을 v7 로 되돌린다 — qc_speaker_roll·qc_samples·qc_runs 를 DROP 하고 schema_version 을 7 로 (LLD §3 「v8 롤백」).

    python -m scripts.rollback_schema_v8 --config config.yaml [--env-file .env] [--confirm]

**기본은 dry-run**(지울 표와 행 수만 출력 — 아무것도 바꾸지 않는다). `--confirm` 일 때만 `schema/rollback_v8.sql` 을 실행한다. 지우는 것은 qc_* 3개 표뿐이고
다른 표(utterances·batches·agg_*·speakers …)에는 쓰지 않는다 — 이 표들은 소리 파일·utterances 에서 다시 만들 수 있는 측정 결과다. 접속 계정은 config 의 db.env_prefix(앱 계정 — DROP 권한 필요).
현재 버전이 8 이 아니면(이미 7 이거나 그보다 낮으면) 아무것도 하지 않는다(멱등). 종료 코드: 0 · 2 설정 오류 · 3 DB 불가·권한 부족.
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

from lib.config import load_config, load_db_creds  # noqa: E402
from lib.db import Db, split_sql  # noqa: E402
from lib.errors import ConfigError, DBUnavailable  # noqa: E402
from lib.qc_repo import table_counts  # noqa: E402

log = logging.getLogger("rollback_schema_v8")
ROLLBACK_SQL = Path(__file__).resolve().parents[2] / "schema" / "rollback_v8.sql"


def rollback(db: Db, confirm: bool) -> dict[str, Any]:
    """dry-run 이면 계획만, confirm 이면 실행. 반환 {dry_run, schema_version, counts, executed}."""
    version = db.call_with_retry(lambda cur: (cur.execute("SELECT v FROM schema_meta WHERE k='schema_version'"), cur.fetchone())[1])
    v = None if version is None else str(version["v"])
    counts = table_counts(db)
    out: dict[str, Any] = {"dry_run": not confirm, "schema_version": v, "counts": counts, "executed": 0}
    if v != "8":
        out["note"] = "schema_version 이 8 이 아니라 아무것도 하지 않는다"
        return out
    if not confirm:
        return out
    stmts = split_sql(ROLLBACK_SQL.read_text(encoding="utf-8"))

    def run(cur: Any) -> int:
        for s in stmts:
            cur.execute(s)
        return len(stmts)

    out["executed"] = db.call_with_retry(run)   # DROP 은 암묵 커밋이라 문장 단위로 반영된다 — 문장이 모두 멱등(IF EXISTS · v='8' 조건)이라 다시 실행하면 이어서 끝난다
    return out


def main(argv: list[str] | None = None) -> int:
    """결과를 JSON 한 줄로 출력한다."""
    ap = argparse.ArgumentParser(prog="rollback_schema_v8", description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--env-file", default=".env")
    ap.add_argument("--confirm", action="store_true", help="실제로 DROP(없으면 dry-run)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        cfg = load_config(args.config, env_path=args.env_file)
        db = Db(load_db_creds(cfg.db.env_prefix), 1, cfg.db.retry_max_sec)
    except ConfigError as e:
        log.error("설정 오류: %s", e)
        return 2
    try:
        res = rollback(db, args.confirm)
    except (DBUnavailable, pymysql.MySQLError) as e:
        log.error("DB 오류: %s", e)
        return 3
    finally:
        db.close()
    print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
