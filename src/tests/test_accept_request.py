'test accept request'

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from dataclasses import replace

import pymysql
import pytest

from lib import accept, failures, repo
from lib import db as dbmod
from lib.config import ACCEPT_MAX_PER_TICK, parse_config
from lib.db import Db, apply_schema, split_sql
from lib.errors import ConfigError, DBUnavailable, SchemaError
from scripts import accept_failed_audio as acc
from scripts import apply_schema as apply_cli
from scripts import e2e_smoke, mark_bad_audio, retry_failed
from tests.conftest import PROJECT, config_dict
from tests.dbkit import SCHEMA, drop_database, reset, server_creds
from tests.test_accept_failed_audio import BAD, KINDS, REASON, archive, dupes, final, scenario, sha
from tests.test_bad_audio import fs, ledger_ok, planner_of, reference_state, shaped_worker, snapshot, stored_files
from tests.test_synth_worker import INFRA
from tests.test_synth_worker import rows as _rows
from workflows import planner as pl
from workflows import synth_worker as sw

WHO = "청취자 김"   # 모니터가 requested_by 에 쓰는 이름(또는 접속 IP)


def rows(db, sql, args=()):
    """조회(list)."""
    return list(_rows(db, sql, args))


def run(db, sql, args=()):
    """쓰기."""
    db.call_with_retry(lambda cur: cur.execute(sql, args or None))


@pytest.fixture(autouse=True)
def log_paths(tmp_path, monkeypatch):
    """판단 기록은 시험 폴더에 — planner(lib.accept.LOG_PATH)·CLI(acc.LOG_PATH) 둘 다. 저장소 output/ 를 건드리지 않는다."""
    p = tmp_path / "out" / "accept_failed_audio.log"
    monkeypatch.setattr(accept, "LOG_PATH", p)
    monkeypatch.setattr(acc, "LOG_PATH", p)
    return p


ACCEPT_UPDATE = ("UPDATE utt_failures SET retry_state='accept_requested', requested_at=NOW(), requested_by=%s WHERE utt_id IN ({ids}) AND infra_id=%s AND "
                 + failures.ACCEPTABLE_SQL)


def accept_request(db_or_conn, *ids: int, who: str = WHO) -> int:
    """모니터가 낼 채택 요청 UPDATE(계약 §3-10 — 조건은 ACCEPTABLE_SQL·acceptable_params() 그대로). 바뀐 행 수."""
    sql = ACCEPT_UPDATE.format(ids=",".join(["%s"] * len(ids)))
    args = (who, *ids, INFRA, *failures.acceptable_params())
    if isinstance(db_or_conn, Db):
        return db_or_conn.call_with_retry(lambda cur: (cur.execute(sql, args), int(cur.rowcount))[1])
    with db_or_conn.cursor() as cur:
        cur.execute(sql, args)
        return int(cur.rowcount)


def frow(db, uid: int) -> dict:
    """utt_failures 한 행."""
    return rows(db, "SELECT * FROM utt_failures WHERE utt_id=%s", (uid,))[0]


def tick(cfg, db):
    """DB 에 쓰는 planner 한 tick."""
    return planner_of(cfg, db).tick()


def conn(creds, autocommit: bool = True):
    """날 pymysql 연결(경합 시험용)."""
    return pymysql.connect(host=creds.host, port=creds.port, user=creds.user, password=creds.password, database=creds.database, charset="utf8mb4",
                           autocommit=autocommit, cursorclass=pymysql.cursors.DictCursor)


def to_v6(db) -> None:
    """v6 판 DB 흉내: retry_state ENUM 에 accept_requested 없음 · schema_version 6."""
    run(db, "ALTER TABLE utt_failures MODIFY COLUMN retry_state ENUM('none','requested','queued','done','failed_again') NOT NULL DEFAULT 'none'")
    run(db, "UPDATE schema_meta SET v='6' WHERE k='schema_version'")


def col_def(db) -> list[dict]:
    """utt_failures.retry_state 열 정의 전부(형·NULL·기본값·위치·문자 집합·정렬)."""
    return rows(db, "SELECT COLUMN_TYPE AS t, IS_NULLABLE AS n, COLUMN_DEFAULT AS d, ORDINAL_POSITION AS pos, CHARACTER_SET_NAME AS cs, COLLATION_NAME AS co"
                    " FROM information_schema.COLUMNS WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='utt_failures' AND COLUMN_NAME='retry_state'")


# ---------------------------------------------------------------- 계약(이름·값 — 모니터가 import 한다)


def test_contract_names_values_and_placeholder_count():
    """모니터가 읽는 이름의 값·의미는 그대로이고, 새 이름은 이 값이다. ACCEPTABLE_SQL 의 %s 수 == len(acceptable_params()) == 4(모니터는 다르면 단추를 끈다)."""
    assert failures.ACCEPT_REQUESTED == "accept_requested"
    assert failures.RETRY_STATES == ("none", "requested", "queued", "done", "failed_again")                      # v5 재시도 고리 5종 — 그대로
    assert failures.RETRY_STATE_ENUM == (*failures.RETRY_STATES, "accept_requested")                             # ENUM 정의 순서 — 새 값은 맨 끝
    assert (failures.REFUSE_PREFIX, failures.ORIGIN_SEP, failures.ACCEPT_PREFIX, failures.REFUSED_LIKE) == ("재시도 불가: ", " | 원래: ", "채택: ", "재시도 불가: %")
    assert failures.REQUESTABLE_SQL == ("retry_state IN ('none','failed_again') AND retry_utt_id IS NULL AND (error IS NULL OR error NOT LIKE %s ESCAPE '!')")
    assert failures.BAD_AUDIO_KINDS == ("silent_audio", "truncated_audio", "runaway_tail")
    assert failures.ERROR_KINDS == ("empty_audio", "sample_rate", "timeout", "oom", "server_error", "decode", "other", *failures.BAD_AUDIO_KINDS)
    assert failures.ACCEPTABLE_SQL == ("retry_state IN ('none','failed_again') AND retry_utt_id IS NULL AND error_kind IN (%s,%s,%s)"
                                       " AND audio_path IS NOT NULL AND audio_path <> '' AND (error IS NULL OR error NOT LIKE %s ESCAPE '!')")
    assert failures.acceptable_params() == ("silent_audio", "truncated_audio", "runaway_tail", "채택: %")
    assert failures.ACCEPTABLE_SQL.count("%s") == len(failures.acceptable_params()) == 4
    assert failures.ACCEPTABLE_STATES == ("none", "failed_again") and "'accept_requested'" not in failures.ACCEPTABLE_SQL
    assert failures.ACCEPT_SCHEMA_VERSION == 7 and dbmod.SCHEMA_VERSION == 8 and dbmod.RUNTIME_MIN_SCHEMA_VERSION == 6
    assert failures.ACCEPT_MONITOR_REASON == "모니터에서 사람이 문제 없음으로 판단" and acc.check_reason(failures.ACCEPT_MONITOR_REASON) == failures.ACCEPT_MONITOR_REASON
    assert failures.is_accept_requested({"retry_state": "accept_requested"}) and not failures.is_accept_requested({"retry_state": "requested"})
    assert accept.CLI_STATES == ("none", "failed_again", "accept_requested") and accept.PLANNER_STATES == ("accept_requested",)
    assert acc.LOCK is accept.LOCK == "accept_failed_audio:{infra}" and acc.apply_one is accept.apply_one and acc.move_to_final is accept.move_to_final


def test_enum_definition_is_the_same_in_schema_file_lld_and_migration(fresh_db):
    """ENUM 정의(값·순서)가 schema 파일 · LLD §3 전문 사본 · 이행 DDL 에서 같다. 새 DB 의 열 형은 그 ENUM."""
    line = "retry_state   ENUM('none','requested','queued','done','failed_again','accept_requested') NOT NULL DEFAULT 'none',"
    assert line in SCHEMA.read_text(encoding="utf-8")
    assert dbmod.V7_RETRY_STATE_DDL == "ENUM('none','requested','queued','done','failed_again','accept_requested') NOT NULL DEFAULT 'none'"
    assert col_def(fresh_db)[0]["t"] == dbmod.enum_type(failures.RETRY_STATE_ENUM) == "enum('none','requested','queued','done','failed_again','accept_requested')"
    assert "('schema_version', '8')" in SCHEMA.read_text(encoding="utf-8")
    assert rows(fresh_db, "SELECT v FROM schema_meta")[0]["v"] == "8" and dbmod.migrate_schema(fresh_db, dry_run=True) == []


def _combo_rows():
    """상태 6 × retry_utt_id 3(없음·자기·남) × 분류 10 × 보관 경로 3(NULL·빈 문자열·있음) × error 6 = 3240 조합."""
    errors = (None, "truncated audio: x", "재시도 불가: 반복 실패(truncated_audio) | 원래: truncated audio: x", "재열기: 반복 실패(truncated_audio) | 원래: t",
              "채택: 사람 | 원래: t", "채택 보류(앞에 콜론 없음)")
    out, uid = [], 0
    for st in failures.RETRY_STATE_ENUM:
        for link in ("none", "self", "other"):
            for kind in failures.ERROR_KINDS:
                for ap in (None, "", "_failed_audio/s/1/9.flac"):
                    for err in errors:
                        uid += 1
                        out.append({"utt_id": uid, "retry_state": st, "retry_utt_id": None if link == "none" else uid if link == "self" else 999_999_999,
                                    "error_kind": kind, "audio_path": ap, "error": err})
    return out


def test_acceptable_sql_python_predicate_and_cli_are_the_same_set(mdb):
    """정본 하나: DB 가 ACCEPTABLE_SQL 로 고른 집합 == failures.is_acceptable(파이썬) == CLI 판정(lib.accept.judge_db 가 쓰는 accept_row_reason, CLI 상태 중 요청 가능 상태) —
    3240 조합 전부. 「재시도 불가」로 닫힌 행·「재열기」 행은 들어가고, 「채택: 」 행·요청/진행/채택요청/done 행·재시도 발화 있음·경로 NULL/빈 문자열·다른 분류는 빠진다."""
    combos = _combo_rows()
    mdb.call_with_retry(lambda cur: cur.executemany(
        "INSERT INTO utt_failures (utt_id, infra_id, batch_id, speaker_id, text_id, error, error_kind, est_sec, n_syllables, failed_at, retry_state, retry_utt_id, audio_path)"
        " VALUES (%s, %s, 1, 's1', CONCAT('t', %s), %s, %s, 1.0, 6, NOW(), %s, %s, %s)",
        [(r["utt_id"], INFRA, r["utt_id"], r["error"], r["error_kind"], r["retry_state"], r["retry_utt_id"], r["audio_path"]) for r in combos]))
    sql_set = {int(r["utt_id"]) for r in rows(mdb, "SELECT utt_id FROM utt_failures WHERE " + failures.ACCEPTABLE_SQL, failures.acceptable_params())}
    py_set = {r["utt_id"] for r in combos if failures.is_acceptable(r)}
    cli_set = {r["utt_id"] for r in combos if r["retry_state"] in failures.ACCEPTABLE_STATES and failures.accept_row_reason(r, accept.CLI_STATES) is None}
    assert sql_set == py_set == cli_set and len(sql_set) == 2 * 3 * 5      # 상태 2 × 분류 3 × error 5(6 중 「채택: 」 만 빠진다) · 재시도 발화 없음 · 경로 있음
    assert {r["error"] for r in combos if r["utt_id"] in sql_set} == {None, "truncated audio: x", "재시도 불가: 반복 실패(truncated_audio) | 원래: truncated audio: x",
                                                                      "재열기: 반복 실패(truncated_audio) | 원래: t", "채택 보류(앞에 콜론 없음)"}
    assert {(r["retry_state"], r["retry_utt_id"], r["audio_path"]) for r in combos if r["utt_id"] in sql_set} == {
        ("none", None, "_failed_audio/s/1/9.flac"), ("failed_again", None, "_failed_audio/s/1/9.flac")}
    # 모니터 UPDATE 그대로: 바뀐 행 = 그 집합, 바뀐 열 = 세 열뿐. 다시 내면 0행(이미 accept_requested — 요청 가능 조건 밖)
    before = {int(r["utt_id"]): r for r in rows(mdb, "SELECT * FROM utt_failures")}
    assert accept_request(mdb, *sorted(r["utt_id"] for r in combos)) == len(sql_set)
    after = {int(r["utt_id"]): r for r in rows(mdb, "SELECT * FROM utt_failures")}
    changed = {u for u in after if after[u] != before[u]}
    assert changed == sql_set
    for u in changed:
        diff = {k for k in after[u] if after[u][k] != before[u][k]}
        assert diff <= {"retry_state", "requested_at", "requested_by"} and after[u]["retry_state"] == "accept_requested" and after[u]["requested_by"] == WHO
    assert accept_request(mdb, *sorted(sql_set)) == 0


def test_accept_row_reason_messages_and_order():
    """사유 문구(CLI 출력 그대로)와 순서: 분류 → 상태 → 재시도 발화 → 보관 경로 → 채택 표시."""
    base = {"error_kind": "truncated_audio", "retry_state": "none", "retry_utt_id": None, "audio_path": "_failed_audio/s/1/2.flac", "error": "truncated audio"}
    assert failures.accept_row_reason(base) is None and failures.is_acceptable(base)
    assert failures.accept_row_reason({**base, "error_kind": "other", "retry_state": "done"}) == "분류 other(거부 판정 3종이 아님 — 소리가 없다)"
    assert failures.accept_row_reason({**base, "retry_state": "queued", "retry_utt_id": 3}) == "재시도 상태 queued(요청·진행 중이거나 끝남)"
    assert failures.accept_row_reason({**base, "retry_state": "accept_requested"}) == "재시도 상태 accept_requested(요청·진행 중이거나 끝남)"
    assert failures.accept_row_reason({**base, "retry_state": "accept_requested"}, accept.PLANNER_STATES) is None
    assert failures.accept_row_reason({**base, "retry_utt_id": 9, "audio_path": None}) == "재시도 발화가 이미 있음(retry_utt_id)"
    assert failures.accept_row_reason({**base, "audio_path": None, "error": "채택: x"}) == "보관 소리 없음(audio_path NULL)"
    assert failures.accept_row_reason({**base, "audio_path": ""}) == "보관 소리 없음(audio_path 빈 문자열)"
    assert failures.accept_row_reason({**base, "error": "채택: x | 원래: y"}) == "이미 채택된 행(error 「채택: 」)"
    assert failures.accept_row_reason({**base, "error": None}) is None


# ---------------------------------------------------------------- 스키마 v6 → v7


def _spy_sql(m) -> list[str]:
    """Db.call_with_retry 가 낸 SQL 문장을 모은다(m = monkeypatch.context() — 나가면 풀린다)."""
    seen: list[str] = []
    orig = Db.call_with_retry

    def spy(self, fn):
        def wrapped(cur):
            class Spy:
                def __getattr__(self, n):
                    return getattr(cur, n)

                def execute(self, q, *a):
                    seen.append(q)
                    return cur.execute(q, *a)

            return fn(Spy())
        return orig(self, wrapped)

    m.setattr(Db, "call_with_retry", spy)
    return seen


def test_migration_v6_to_v7_is_idempotent_instant_and_preserves_rows(tmp_path, fresh_db, monkeypatch):
    """v6 → v7: retry_state ENUM 끝에 값 하나(MODIFY … ALGORITHM=INSTANT — 실행된 SQL 로 확인), 버전 7, 채우기 없음. 기존 행·값 보존. dry-run 무변화. 두 번째는 할 일 없음.
    이행 뒤 열 정의(형·NULL·기본값·위치·문자 집합·정렬)가 새 DB 와 같다."""
    db = fresh_db
    fresh = col_def(db)
    path, cfg, root = scenario(tmp_path, db)
    run(db, "UPDATE utt_failures SET retry_state='failed_again', error=CONCAT('재시도 불가: x | 원래: ', error) WHERE utt_id=7")
    want = rows(db, "SELECT * FROM utt_failures ORDER BY utt_id")
    assert {r["retry_state"] for r in want} == {"none", "failed_again"}
    to_v6(db)
    assert col_def(db)[0]["t"] == dbmod.enum_type(failures.RETRY_STATES) and rows(db, "SELECT * FROM utt_failures ORDER BY utt_id") == want
    assert dbmod.migrate_schema(db, dry_run=True) == [dbmod.V7_ENUM_ITEM, "schema_version:8"]
    assert col_def(db)[0]["t"] == dbmod.enum_type(failures.RETRY_STATES) and rows(db, "SELECT v FROM schema_meta")[0]["v"] == "6"    # dry-run: 안 바꾼다
    called = []
    with monkeypatch.context() as m:
        m.setattr(dbmod, "backfill_failures", lambda *a, **k: called.append(1))
        m.setattr(dbmod, "backfill_reuse", lambda *a, **k: called.append(2))
        seen = _spy_sql(m)
        assert dbmod.migrate_schema(db) == [dbmod.V7_ENUM_ITEM, "schema_version:8"]
    assert [q for q in seen if q.startswith("ALTER")] == [
        "ALTER TABLE utt_failures MODIFY COLUMN retry_state ENUM('none','requested','queued','done','failed_again','accept_requested') NOT NULL DEFAULT 'none',"
        " ALGORITHM=INSTANT"] and called == []
    assert col_def(db) == fresh and rows(db, "SELECT v FROM schema_meta")[0]["v"] == "8"
    assert rows(db, "SELECT * FROM utt_failures ORDER BY utt_id") == want
    assert dbmod.migrate_schema(db) == [] and dbmod.migrate_schema(db, dry_run=True) == []
    assert apply_schema(db, SCHEMA) > 0 and col_def(db) == fresh and rows(db, "SELECT * FROM utt_failures ORDER BY utt_id") == want


def test_migration_instant_on_production_collation():
    """생산 DB 의 기본 정렬"""

    base = server_creds()
    if base is None:
        pytest.skip("DB_TEST_HOST 미설정")
    name = f"ssg_t_{uuid.uuid4().hex[:10]}"
    admin = Db(base, 1, 5)
    admin.call_with_retry(lambda cur: cur.execute(f"CREATE DATABASE `{name}` DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci"))
    admin.close()
    creds = replace(base, database=name)
    db = Db(creds, 2, 10)
    try:
        apply_schema(db, SCHEMA)
        fresh = col_def(db)
        assert fresh[0]["co"] == "utf8mb4_0900_ai_ci"
        run(db, "INSERT INTO utt_failures (utt_id, infra_id, batch_id, speaker_id, text_id, error, error_kind, est_sec, n_syllables, failed_at, retry_state)"
                " VALUES (1, 'i', 1, 's', 't', 'truncated audio', 'truncated_audio', 1, 6, NOW(), 'failed_again')")
        to_v6(db)
        assert dbmod.migrate_schema(db) == [dbmod.V7_ENUM_ITEM, "schema_version:8"]
        assert col_def(db) == fresh and rows(db, "SELECT retry_state FROM utt_failures") == [{"retry_state": "failed_again"}]
    finally:
        drop_database(db, creds)


def test_unknown_enum_definition_refuses_and_changes_nothing(fresh_db):
    """열 정의가 v6 의 것도 v7 의 것도 아니면 SchemaError(dry-run 도) — 손으로 바꾼 정의를 덮어쓰지 않는다. apply_schema CLI 는 exit 4."""
    run(fresh_db, "ALTER TABLE utt_failures MODIFY COLUMN retry_state ENUM('none','requested','queued','done','failed_again','other') NOT NULL DEFAULT 'none'")
    run(fresh_db, "UPDATE schema_meta SET v='6' WHERE k='schema_version'")
    for dry in (True, False):
        with pytest.raises(SchemaError, match="retry_state"):
            dbmod.migrate_schema(fresh_db, dry_run=dry)
    assert "'other'" in col_def(fresh_db)[0]["t"] and rows(fresh_db, "SELECT v FROM schema_meta")[0]["v"] == "6"


def test_target_checks_only_up_to_that_version(fresh_db):
    """target(작업자·planner 의 시작 검사 = RUNTIME_MIN_SCHEMA_VERSION 6): 그 판까지만 본다 — v6 · v7 DB 는 할 일 없음, v5 DB 는 v6 항목만. 이행(dry_run 아님)에는 못 쓴다."""
    db = fresh_db
    assert dbmod.migrate_schema(db, dry_run=True, target=6) == []                                          # v7
    to_v6(db)
    assert dbmod.migrate_schema(db, dry_run=True, target=6) == []                                          # v6
    assert dbmod.migrate_schema(db, dry_run=True) == [dbmod.V7_ENUM_ITEM, "schema_version:8"]
    run(db, "ALTER TABLE utt_failures DROP COLUMN audio_path")
    run(db, "UPDATE schema_meta SET v='5' WHERE k='schema_version'")
    assert dbmod.migrate_schema(db, dry_run=True, target=6) == ["utt_failures.audio_path", "schema_version:6"]
    with pytest.raises(ValueError, match="dry_run"):
        dbmod.migrate_schema(db, target=6)


def test_apply_schema_cli_v6_to_v7_runs_with_planner_active(tmp_path, fresh_db, capsys):
    """v6 → v7(채우기 없음)은 planner 가 돌고 있어도(잠금 보유) 적용한다(exit 0) — 대조표도 함께. 채우기가 필요한 판(v4 이하)은 여전히 거부(exit 5)."""
    db = fresh_db
    path, _cfg, _root = scenario(tmp_path, db)
    holder = Db(db.creds, 1, 5)
    try:
        assert holder.advisory_lock(f"synth_planner:{INFRA}")
        to_v6(db)
        assert apply_cli.main(["--config", str(path), "--env-file", "none", "--dry-run"]) == 0
        assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["pending"] == [dbmod.V7_ENUM_ITEM, "schema_version:8"]
        assert apply_cli.main(["--config", str(path), "--env-file", "none"]) == 0
        out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert out["migrated"] == [dbmod.V7_ENUM_ITEM, "schema_version:8"] and out["pending_after"] == [] and out["failure_ledger"]["missing"] == 0
        assert rows(db, "SELECT v FROM schema_meta")[0]["v"] == "8" and col_def(db)[0]["t"].endswith(",'accept_requested')")
        run(db, "UPDATE schema_meta SET v='4' WHERE k='schema_version'")
        assert apply_cli.main(["--config", str(path), "--env-file", "none"]) == apply_cli.EXIT_PLANNER_ACTIVE
    finally:
        holder.close()


def test_v6_enum_rejects_accept_requested_write(fresh_db):
    """v6 DB 에 'accept_requested' 를 쓰면 MySQL 이 거부한다"""

    db = fresh_db
    run(db, "INSERT INTO utt_failures (utt_id, infra_id, batch_id, speaker_id, text_id, error, error_kind, est_sec, n_syllables, failed_at, audio_path)"
            " VALUES (5, %s, 1, 's', 't', 'runaway tail', 'runaway_tail', 1, 6, NOW(), '_failed_audio/s/1/5.flac')", (INFRA,))
    to_v6(db)
    with pytest.raises(pymysql.MySQLError) as e:
        accept_request(db, 5)
    assert e.value.args[0] == 1265 and frow(db, 5)["retry_state"] == "none"


# ---------------------------------------------------------------- 작업자·planner 호환(최소 요구 v6)


def test_new_worker_and_planner_start_on_v6_and_v7_not_on_v5(tmp_path, fresh_db):
    """작업자의 최소 요구는 v6 그대로 — 새 작업자·새 planner 는 v6(ENUM 에 값 없음)·v7 에서 시작한다(v7 이행 전에 재시작해도 멈추지 않는다). v5 에서는 지금처럼 멈춘다."""
    db = fresh_db
    path, cfg, _root = scenario(tmp_path, db, n_batches=0)
    items = tuple(repo.PlannedUtt(f"x{j}", "가나다라마바.", None, 6, 1.0) for j in range(3))
    for label in ("v6", "v7"):
        if label == "v6":
            to_v6(db)
        repo.insert_planned_batch(db, repo.BatchPlan(INFRA, "s1", 0, items[:1] if label == "v6" else items[1:2]), cfg.config_version)
        assert sw.main(["--config", str(path), "--env-file", "none", "--once"]) == 0, label
        assert pl.main(["--config", str(path), "--env-file", "none", "--once"]) == 0, label
        assert rows(db, "SELECT COUNT(*) AS n FROM batches WHERE status='pending'")[0]["n"] == 0
        apply_schema(db, SCHEMA)
    run(db, "ALTER TABLE utt_failures DROP COLUMN audio_path")
    run(db, "UPDATE schema_meta SET v='5' WHERE k='schema_version'")
    assert sw.main(["--config", str(path), "--env-file", "none", "--once"]) == sw.EXIT_CONFIG
    assert pl.main(["--config", str(path), "--env-file", "none", "--once"]) == pl.EXIT_SCHEMA


def test_planner_tick_on_v6_db_has_nothing_to_accept(tmp_path, fresh_db):
    """v6 DB(ENUM 에 그 값이 없다)에서 새 planner tick: 채택 요청 조회는 0행(오류 아님)이고 나머지 tick 은 그대로."""
    db = fresh_db
    path, cfg, _root = scenario(tmp_path, db)
    to_v6(db)
    assert accept.pending_requests(db, INFRA, 50) == []
    rep = tick(cfg, db)
    assert (rep.accept_requested, rep.accept_reverted, rep.accept_revert_reasons) == (0, 0, {})


def test_old_worker_paths_leave_accept_requested_rows_alone(tmp_path, mdb):
    """v7 DB 에서 작업자 경로(옛 작업자와 같은 확정 코드 — 이번에 바꾼 것은 시작 검사 한 줄뿐): 새 실패 행은 none 으로 들어가고, accept_requested 행은 확정·재시도 닫기·
    옛 INSERT(audio_path 없는 열 목록)·전체 맞추기가 건드리지 않는다. 옛 작업자의 시작 검사(SCHEMA_VERSION 6 판의 migrate_schema)와 같은 target=6 검사는 v7 에서 통과."""
    path, cfg, root = scenario(tmp_path, mdb, n_batches=1)
    assert accept_request(mdb, 6) == 1
    keep = frow(mdb, 6)
    assert dbmod.migrate_schema(mdb, dry_run=True, target=6) == []
    items = tuple(repo.PlannedUtt(f"n{j}", "가나다라마바.", None, 6, 1.0) for j in range(4))
    repo.insert_planned_batch(mdb, repo.BatchPlan(INFRA, "s1", 0, items), cfg.config_version)
    first = rows(mdb, "SELECT first_utt_id FROM batches ORDER BY batch_id DESC LIMIT 1")[0]["first_utt_id"]
    assert shaped_worker(cfg, mdb, {first + 1: "silent"}, fail_utt_ids=[first + 2]).run(once=True) == 0
    new = {int(r["utt_id"]): r["retry_state"] for r in rows(mdb, "SELECT utt_id, retry_state FROM utt_failures WHERE utt_id >= %s", (first,))}
    assert new == {first + 1: "none", first + 2: "none"}
    from tests.test_failed_audio_archive import OLD_INSERT
    run(mdb, "DELETE FROM utt_failures WHERE utt_id=%s", (first + 2,))
    mdb.call_with_retry(lambda cur: cur.execute(OLD_INSERT, ("n", "0", "old-worker", "other", first + 2)))
    assert frow(mdb, first + 2)["retry_state"] == "none" and frow(mdb, first + 2)["audio_path"] is None
    dbmod.reconcile_failures(mdb)
    assert frow(mdb, 6) == keep


# ---------------------------------------------------------------- planner 처리 — 성공


def test_planner_accepts_monitor_requests_like_the_cli(tmp_path, mdb, log_paths):
    """모니터 요청 → planner tick: 채택(발화 synthesized·파일 정식 위치·실패 행 done · retry_utt_id 자기 · 「채택: <모니터 사유> | 원래: …」 · 채택자 = 요청 행의 requested_by)
    · 집계·원장 대조 0 · (화자, text_id) 중복 0 · e2e 불변식 ⑪⑫ · 판단 기록(요청 전 상태 accept_requested). 요청 없는 행은 그대로."""
    path, cfg, root = scenario(tmp_path, mdb)
    fr0 = {int(r["utt_id"]): r for r in rows(mdb, "SELECT * FROM utt_failures")}
    before = {u: sha(archive(root, mdb, u)) for u in (6, 7)}
    assert accept_request(mdb, 6, 7, 10) == 2                                  # 10 은 다른 분류(소리 없음) — 요청 조건 밖
    assert {u: frow(mdb, u)["retry_state"] for u in (6, 7, 10, 2)} == {6: "accept_requested", 7: "accept_requested", 10: "none", 2: "none"}
    rep = tick(cfg, mdb)
    assert (rep.accept_requested, rep.accept_reverted, rep.accept_revert_reasons) == (2, 0, {})
    for u in (6, 7):
        f = frow(mdb, u)
        assert (f["retry_state"], f["retry_utt_id"], f["audio_path"], f["requested_by"]) == ("done", u, None, WHO)
        assert f["error"] == failures.ACCEPT_PREFIX + failures.ACCEPT_MONITOR_REASON + failures.ORIGIN_SEP + fr0[u]["error"] and f["error_kind"] == KINDS[u]
        assert not archive(root, mdb, u).exists() and sha(final(root, cfg, mdb, u)) == before[u]
        assert rows(mdb, "SELECT status FROM utterances WHERE utt_id=%s", (u,))[0]["status"] == "synthesized"
    assert frow(mdb, 2)["retry_state"] == "none" and archive(root, mdb, 2).exists()
    assert ledger_ok(mdb) == [] and dupes(mdb) == []
    inv = e2e_smoke.check_failure_invariants(mdb, expect_failed=4, expect_retried=0)
    assert all(v[0] for v in inv.values()) and inv["11_every_failure_recorded"][1]["accepted"] == 2, inv
    lines = [json.loads(x) for x in log_paths.read_text(encoding="utf-8").splitlines()]
    assert [x["utt_id"] for x in lines] == [6, 7]
    assert all(x["retry_state_before"] == "accept_requested" and x["requested_by"] == WHO == x["requested_by_before"]
               and x["reason"] == failures.ACCEPT_MONITOR_REASON and x["recovered"] is False for x in lines)
    assert tick(cfg, mdb).accept_requested == 0                               # 멱등 — 다음 tick 은 할 일 없음


def test_planner_result_equals_cli_result(tmp_path, mdb, monkeypatch):
    """같은 로직: 모니터 요청 + planner 채택 결과 == CLI 채택 결과(배치 합계·화자 구간 집계·시간 집계·발화 상태·파일 집합·발화 측정 열). 다른 것은 실패 행의 사유·채택자뿐."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    path, cfg, root = scenario(tmp_path / "a", mdb)
    first_batch = rows(mdb, "SELECT MIN(batch_id) AS b FROM batches")[0]["b"]
    assert acc.main(["--config", str(path), "--env-file", "none", "--utt-id", *[str(u) for u in BAD], "--requested-by", WHO, "--confirm", "--reason", REASON]) == 0
    sel = ("SELECT utt_id, filepath, file_bytes, sample_rate, hit_token_limit, lead_sil_ms, trail_sil_ms, max_mid_sil_ms, status, error, n_syllables, bin_id,"
           " CAST(duration_sec AS DOUBLE) AS dur, CAST(syl_per_sec AS DOUBLE) AS sps, CAST(mid_sil_ratio AS DOUBLE) AS mid, CAST(clip_ratio AS DOUBLE) AS clip,"
           " CAST(peak_dbfs AS DOUBLE) AS peak, CAST(lufs AS DOUBLE) AS lufs, token_cap, n_tokens, seed, sub_idx, config_version FROM utterances"
           " WHERE utt_id IN (2, 4, 6, 7, 14) ORDER BY utt_id")
    got, ua = reference_state(mdb, root), rows(mdb, sel)
    fa = rows(mdb, "SELECT utt_id, retry_state, retry_utt_id, audio_path, error_kind, requested_by, SUBSTRING_INDEX(error, ' | 원래: ', -1) AS orig FROM utt_failures ORDER BY utt_id")
    reset(mdb)
    run(mdb, f"ALTER TABLE batches AUTO_INCREMENT = {int(first_batch)}")
    _p, cfg2, root2 = scenario(tmp_path / "b", mdb)
    assert accept_request(mdb, *BAD) == len(BAD)
    assert tick(cfg2, mdb).accept_requested == len(BAD)
    want, ub = reference_state(mdb, root2), rows(mdb, sel)
    fb = rows(mdb, "SELECT utt_id, retry_state, retry_utt_id, audio_path, error_kind, requested_by, SUBSTRING_INDEX(error, ' | 원래: ', -1) AS orig FROM utt_failures ORDER BY utt_id")
    del got["fails"], want["fails"]
    assert got == want and fa == fb and ua == ub


# ---------------------------------------------------------------- planner 처리 — 되돌림·실패·상한·잠금


def test_changed_conditions_are_reverted_to_original_state_with_reasons(tmp_path, mdb):
    """요청 뒤 조건이 바뀐 행은 accept_requested 로 남기지 않고 원래 상태로(none · 「재시도 불가」 행은 failed_again, error 보존): 파일 없음 · 경로 NULL · 배치 합계 불일치 ·
    같은 문장의 다른 행이 열림. 나머지 행(6)은 그대로 채택. 사유별 건수는 tick 로그(TickReport)에."""
    path, cfg, root = scenario(tmp_path, mdb)
    run(mdb, "UPDATE utt_failures SET retry_state='failed_again', error=CONCAT('재시도 불가: 반복 실패(silent_audio) | 원래: ', error) WHERE utt_id=2")
    e2 = frow(mdb, 2)["error"]
    assert accept_request(mdb, 2, 4, 6, 7, 14) == 5
    archive(root, mdb, 2).unlink()                                             # 파일 없음
    run(mdb, "UPDATE utt_failures SET audio_path=NULL WHERE utt_id=4")        # 경로가 지워짐
    b2 = rows(mdb, "SELECT batch_id FROM utterances WHERE utt_id=14")[0]["batch_id"]
    run(mdb, "UPDATE batches SET cheap_pass_sec=cheap_pass_sec+1 WHERE batch_id=%s", (b2,))   # 배치 합계 불일치(시간 집계 키를 같이 쓰는 6 의 원장 대조에는 안 걸리는 열)
    k7 = rows(mdb, "SELECT speaker_id, text_id FROM utterances WHERE utt_id=7")[0]
    run(mdb, "UPDATE utt_failures SET speaker_id=%s, text_id=%s, retry_state='requested' WHERE utt_id=10", (k7["speaker_id"], k7["text_id"]))   # 같은 문장의 다른 행이 열림
    rep = tick(cfg, mdb)
    assert rep.accept_requested == 1 and frow(mdb, 6)["retry_state"] == "done"
    assert rep.accept_reverted == 4 and rep.accept_revert_reasons == {
        "보관 소리 파일 없음": 1, "보관 소리 없음(audio_path NULL)": 1, "배치 cheap_pass_sec ≠ 저장 측정값으로 다시 낸 싼 점수 합": 1,
        "같은 문장의 다른 재시도가 열려 있거나 성공함((화자, text_id) 중복 0)": 1}
    assert (frow(mdb, 2)["retry_state"], frow(mdb, 2)["error"]) == ("failed_again", e2)
    for u in (4, 7, 14):
        f = frow(mdb, u)
        assert f["retry_state"] == "none" and f["error"].startswith(("silent", "truncated", "runaway")) and f["requested_by"] == WHO
    assert archive(root, mdb, 7).exists() and archive(root, mdb, 14).exists() and not final(root, cfg, mdb, 7).exists()
    assert rows(mdb, "SELECT COUNT(*) AS n FROM utt_failures WHERE retry_state='accept_requested'")[0]["n"] == 0


def test_one_row_error_is_reverted_and_others_continue(tmp_path, mdb, monkeypatch):
    """한 행에서 예상 밖 오류(파일을 옮긴 뒤 터짐 — 롤백)가 나도 그 행만 되돌리고(파일도 보관 위치로) 다음 행을 계속한다. 파일 단계 뒤 중단(AcceptAbort)도 같다."""
    path, cfg, root = scenario(tmp_path, mdb)
    real = accept.apply_one

    def flaky(cur, plan, t, th, reason, who):
        if t.utt_id == 6:
            accept.move_to_final(os.path.realpath(root), t.audio_path, t.final_rel)   # 파일만 옮기고
            raise RuntimeError("boom")                                                # 커밋 전에 터진다
        if t.utt_id == 7:
            accept.move_to_final(os.path.realpath(root), t.audio_path, t.final_rel)
            raise accept.AcceptAbort("집계 행이 없다(시험)", after_move=True)
        return real(cur, plan, t, th, reason, who)

    monkeypatch.setattr(accept, "apply_one", flaky)
    a6, a7 = sha(archive(root, mdb, 6)), sha(archive(root, mdb, 7))
    assert accept_request(mdb, 6, 7, 14) == 3
    rep = tick(cfg, mdb)
    assert rep.accept_requested == 1 and frow(mdb, 14)["retry_state"] == "done"
    assert rep.accept_revert_reasons == {"처리 오류(RuntimeError)": 1, "집계 행이 없다(시험)": 1}
    assert frow(mdb, 6)["retry_state"] == frow(mdb, 7)["retry_state"] == "none"
    assert sha(archive(root, mdb, 6)) == a6 and sha(archive(root, mdb, 7)) == a7 and not final(root, cfg, mdb, 6).exists() and not final(root, cfg, mdb, 7).exists()
    assert ledger_ok(mdb) == [] and dupes(mdb) == []


def test_limit_per_tick_and_order(tmp_path, mdb):
    """tick 당 planner.accept_max_per_tick 행(요청 시각 순) — 나머지는 accept_requested 로 남아 다음 tick 에."""
    path, cfg, root = scenario(tmp_path, mdb, planner__accept_max_per_tick=2)
    assert cfg.planner.accept_max_per_tick == 2
    for u in (14, 7, 6, 4, 2):                                                 # 요청 시각 순서 = 14, 7, 6, 4, 2
        assert accept_request(mdb, u) == 1
        run(mdb, "UPDATE utt_failures SET requested_at=NOW() - INTERVAL %s SECOND WHERE utt_id=%s", (u, u))
    order = [int(r["utt_id"]) for r in rows(mdb, "SELECT utt_id FROM utt_failures WHERE retry_state='accept_requested' ORDER BY requested_at")]
    seen = []
    for n in (2, 2, 1, 0):
        rep = tick(cfg, mdb)
        assert rep.accept_requested == n
        seen += [u for u in order if frow(mdb, u)["retry_state"] == "done" and u not in seen]
    assert seen == order and ledger_ok(mdb) == []


def test_waits_while_the_cli_holds_the_lock(tmp_path, mdb):
    """CLI(같은 advisory lock)가 실행 중이면 그 tick 은 건드리지 않는다(행은 accept_requested 그대로) — 잠금이 풀리면 다음 tick 에 처리."""
    path, cfg, root = scenario(tmp_path, mdb)
    assert accept_request(mdb, 6) == 1
    other = Db(mdb.creds, 1, 5)
    try:
        assert other.advisory_lock(accept.LOCK.format(infra=INFRA))
        res = accept.process_requests(mdb, cfg, 50)
        assert (res.waiting, res.seen, res.accepted) == (1, 0, []) and frow(mdb, 6)["retry_state"] == "accept_requested"
    finally:
        other.close()
    assert tick(cfg, mdb).accept_requested == 1


def test_dry_run_changes_nothing(tmp_path, mdb, log_paths):
    """planner --dry-run(읽기 전용 미리보기): 채택될 수·되돌릴 수만 세고 DB·파일·판단 기록 무변화."""
    path, cfg, root = scenario(tmp_path, mdb)
    assert accept_request(mdb, 6, 7) == 2
    archive(root, mdb, 7).unlink()
    db0, fs0 = snapshot(mdb), fs(root)
    rep = pl.Planner(cfg, mdb, pl.resolve_text_reader("lib.text.JsonlShardSource"), dry_run=True).tick()
    assert (rep.accept_requested, rep.accept_reverted, rep.accept_revert_reasons) == (1, 1, {"보관 소리 파일 없음": 1})
    assert snapshot(mdb) == db0 and fs(root) == fs0 and not log_paths.exists()


def test_unwritable_judgment_log_reverts_instead_of_accepting_unrecorded(tmp_path, mdb, monkeypatch):
    """판단 기록 파일을 열 수 없으면 기록 없는 채택을 만들지 않는다(CLI 와 같은 규칙) — 요청을 그 사유로 되돌리고 파일·집계는 그대로."""
    path, cfg, root = scenario(tmp_path, mdb)
    d = tmp_path / "logdir"
    d.mkdir()
    monkeypatch.setattr(accept, "LOG_PATH", d)
    assert accept_request(mdb, 6) == 1
    fs0 = fs(root)
    rep = tick(cfg, mdb)
    assert (rep.accept_requested, rep.accept_revert_reasons) == (0, {"판단 기록 파일에 쓸 수 없다": 1})
    assert frow(mdb, 6)["retry_state"] == "none" and fs(root) == fs0 and ledger_ok(mdb) == []


def test_ledger_mismatch_reverts_only_rows_touching_bad_keys(tmp_path, mdb):
    """사전 원장 대조가 어긋나면(건드릴 집계가 이미 원장과 다르다) 그 키를 건드리는 행만 되돌리고 나머지는 채택한다(CLI 는 전체를 멈추는 경우)."""
    path, cfg, root = scenario(tmp_path, mdb)
    spk14 = rows(mdb, "SELECT speaker_id FROM utterances WHERE utt_id=14")[0]["speaker_id"]
    assert spk14 == "s2"
    run(mdb, "UPDATE agg_speaker_bin SET synth_utts=synth_utts+1 WHERE speaker_id='s2'")
    assert accept_request(mdb, 6, 14) == 2
    rep = tick(cfg, mdb)
    assert rep.accept_requested == 1 and rep.accept_revert_reasons == {accept.LEDGER_BLOCK: 1}
    assert frow(mdb, 6)["retry_state"] == "done" and frow(mdb, 14)["retry_state"] == "none" and archive(root, mdb, 14).exists()


def test_recovers_a_file_moved_by_an_interrupted_attempt(tmp_path, mdb):
    """앞선 시도가 파일을 정식 위치로 옮긴 뒤 커밋 전에 끊겼으면(행은 accept_requested) 다음 tick 이 「이미 정식 위치」로 이어서 끝낸다(판단 기록 recovered)."""
    path, cfg, root = scenario(tmp_path, mdb)
    assert accept_request(mdb, 6) == 1
    a, f = archive(root, mdb, 6), final(root, cfg, mdb, 6)
    f.parent.mkdir(parents=True, exist_ok=True)
    a.rename(f)
    assert tick(cfg, mdb).accept_requested == 1 and frow(mdb, 6)["retry_state"] == "done" and f.exists() and ledger_ok(mdb) == []


def test_moved_file_is_restored_when_the_request_cannot_be_accepted(tmp_path, mdb, log_paths):
    """앞선 시도가 옮겨 둔 파일이 있는데 이제 채택할 수 없으면(같은 문장의 다른 행이 열림) 파일을 보관 위치로 되돌리고 요청을 되돌린다."""
    path, cfg, root = scenario(tmp_path, mdb)
    assert accept_request(mdb, 6) == 1
    a, f = archive(root, mdb, 6), final(root, cfg, mdb, 6)
    f.parent.mkdir(parents=True, exist_ok=True)
    a.rename(f)
    k = rows(mdb, "SELECT speaker_id, text_id FROM utterances WHERE utt_id=6")[0]
    run(mdb, "UPDATE utt_failures SET speaker_id=%s, text_id=%s, retry_state='requested' WHERE utt_id=10", (k["speaker_id"], k["text_id"]))
    rep = tick(cfg, mdb)
    assert rep.accept_reverted == 1 and frow(mdb, 6)["retry_state"] == "none" and a.exists() and not f.exists()


def test_unexpected_failure_does_not_stop_batch_creation(tmp_path, mdb, monkeypatch, caplog):
    """채택 처리의 예상 밖 오류는 tick 을 멈추지 않는다(배치 생성·재시도 처리는 계속, 로그 ERROR) — 요청은 그대로 남아 다음 tick 에. DB 불가는 그대로 올린다."""
    path, cfg, root = scenario(tmp_path, mdb)
    assert accept_request(mdb, 6) == 1
    assert retry_failed.main(["--config", str(path), "--env-file", "none", "--utt-id", "7"]) == 0
    monkeypatch.setattr(accept, "process_requests", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("bug")))
    rep = tick(cfg, mdb)
    assert rep.retry_batches == 1 and rep.accept_requested == 0 and frow(mdb, 6)["retry_state"] == "accept_requested"
    assert any("채택 요청 처리 실패" in r.getMessage() and r.levelname == "ERROR" for r in caplog.records)
    monkeypatch.setattr(accept, "process_requests", lambda *a, **k: (_ for _ in ()).throw(DBUnavailable("down")))
    with pytest.raises(DBUnavailable):
        tick(cfg, mdb)


def test_revert_only_touches_accept_requested_rows_and_infers_state_from_error(mdb):
    """revert_accept_request: accept_requested 행만 바꾼다(다른 5 상태는 0행) — error 가 「재시도 불가: 」로 시작하면 failed_again, 아니면 none(NULL 포함). error·경로·요청자는 그대로."""
    errs = (None, "truncated audio: x", "재시도 불가: 반복 실패(truncated_audio) | 원래: t", "재열기: 반복 실패(truncated_audio) | 원래: t", "재시도 불가(콜론 없음)")
    vals, uid = [], 0
    for st in failures.RETRY_STATE_ENUM:
        for e in errs:
            uid += 1
            vals.append((uid, INFRA, uid, e, st))
    mdb.call_with_retry(lambda cur: cur.executemany(
        "INSERT INTO utt_failures (utt_id, infra_id, batch_id, speaker_id, text_id, error, error_kind, est_sec, n_syllables, failed_at, retry_state, requested_by, audio_path)"
        " VALUES (%s, %s, 1, 's', CONCAT('t', %s), %s, 'truncated_audio', 1, 6, NOW(), %s, 'who', '_failed_audio/s/1/1.flac')", vals))
    before = {int(r["utt_id"]): r for r in rows(mdb, "SELECT * FROM utt_failures")}
    n = sum(mdb.call_with_retry(lambda cur, u=u: failures.revert_accept_request(cur, u)) for u in before)
    after = {int(r["utt_id"]): r for r in rows(mdb, "SELECT * FROM utt_failures")}
    assert n == len(errs)
    for u, b in before.items():
        a = after[u]
        if b["retry_state"] != "accept_requested":
            assert a == b
        else:
            assert a["retry_state"] == ("failed_again" if (b["error"] or "").startswith("재시도 불가: ") else "none")
            assert {k: v for k, v in a.items() if k != "retry_state"} == {k: v for k, v in b.items() if k != "retry_state"}


def test_accept_runs_before_auto_retry_in_the_same_tick(tmp_path, mdb):
    """같은 tick 에 같은 문장의 다른 실패 행이 자동 재시도로 올라와도 사람의 채택이 먼저다(채택 → 그 행의 재시도는 「같은 문장이 이미 합성됨」으로 닫힌다).
    순서가 거꾸면 재시도 배치가 먼저 생기고 채택은 「같은 문장의 다른 재시도가 열려 있음」으로 되돌려진다."""
    from lib.config import AutoRetryCfg
    path, cfg, root = scenario(tmp_path, mdb)
    k = rows(mdb, "SELECT speaker_id, text_id FROM utterances WHERE utt_id=7")[0]
    run(mdb, "UPDATE utt_failures SET speaker_id=%s, text_id=%s, error_kind='truncated_audio', error='truncated audio: dup' WHERE utt_id=10",
        (k["speaker_id"], k["text_id"]))                                       # 같은 (화자, text_id) 의 다른 실패 행(none — 자동 재시도 대상)
    run(mdb, "UPDATE utt_failures SET retry_state='failed_again', error=CONCAT('재시도 불가: 시험 | 원래: ', error) WHERE utt_id IN (6, 14)")   # 다른 뒤 잘림 행은 자동 재시도 밖으로
    assert accept_request(mdb, 7) == 1
    cfg2 = replace(cfg, planner=replace(cfg.planner, auto_retry=AutoRetryCfg(("truncated_audio",), 0, 200)))
    rep = planner_of(cfg2, mdb).tick()
    assert rep.accept_requested == 1 and frow(mdb, 7)["retry_state"] == "done"
    assert rep.auto_retry_requested == 1 and rep.retry_refused == 1 and rep.retry_batches == 0
    assert frow(mdb, 10)["retry_state"] == "failed_again" and frow(mdb, 10)["error"].startswith("재시도 불가: 같은 문장이 이미 합성됨")
    assert dupes(mdb) == [] and ledger_ok(mdb) == []


def test_dangerous_or_foreign_audio_path_reverts_only_that_row(tmp_path, mdb):
    """CLI 가 전체를 멈추는(exit 4) 발화별 거부 — 실패 행의 audio_path 가 그 발화의 보관 경로가 아니다(남의 소리) — 는 planner 에서 그 행만 되돌리고 나머지(7)는 채택한다. 남의 소리는 옮기지 않는다."""
    path, cfg, root = scenario(tmp_path, mdb)
    assert accept_request(mdb, 6, 7) == 2
    other = frow(mdb, 14)["audio_path"]
    run(mdb, "UPDATE utt_failures SET audio_path=%s WHERE utt_id=6", (other,))
    a14 = sha(archive(root, mdb, 14))
    rep = tick(cfg, mdb)
    assert rep.accept_requested == 1 and frow(mdb, 7)["retry_state"] == "done"
    assert list(rep.accept_revert_reasons) == [f"audio_path {other!r} 가 그 발화의 보관 경로({failures_relpath(mdb, 6)})가 아니다"]
    assert frow(mdb, 6)["retry_state"] == "none" and sha(archive(root, mdb, 14)) == a14 and archive(root, mdb, 6).exists()


def failures_relpath(db, uid: int) -> str:
    """그 발화의 보관 경로(storage_root 상대)."""
    from lib import storage
    u = rows(db, "SELECT speaker_id, batch_id FROM utterances WHERE utt_id=%s", (uid,))[0]
    return storage.failed_relpath(u["speaker_id"], u["batch_id"], uid)


def test_row_that_left_accept_requested_is_not_reverted_or_counted(tmp_path, mdb, monkeypatch):
    """읽은 뒤 이미 다른 상태가 된 행(그 사이 누가 처리함 — 경합 흉내: 읽은 목록에 none·done 행이 끼었다)은 되돌리지도 세지도 않는다(되돌림 UPDATE 는 accept_requested 행만 — 0행)."""
    path, cfg, root = scenario(tmp_path, mdb)
    assert accept_request(mdb, 6) == 1
    assert acc.main(["--config", str(path), "--env-file", "none", "--utt-id", "7", "--requested-by", "cli-op", "--confirm", "--reason", REASON]) == 0
    before = {u: frow(mdb, u) for u in (2, 7)}
    monkeypatch.setattr(accept, "pending_requests", lambda db, infra, limit: [2, 6, 7])          # 2(none)·7(done — CLI 가 채택) 이 끼어 있다
    res = accept.process_requests(mdb, cfg, 50)
    assert res.accepted == [6] and res.reverted == {} and {u: frow(mdb, u) for u in (2, 7)} == before


def test_post_check_mismatch_is_reported_in_the_tick(tmp_path, mdb, monkeypatch, caplog):
    """채택 뒤 사후 원장 대조(새 스냅샷 · 채택한 키)가 어긋나면 tick 로그 accept_ledger_mismatches 와 ERROR 로그로 알린다(커밋된 채택은 되돌릴 수 없다 — 사람 확인)."""
    path, cfg, root = scenario(tmp_path, mdb)
    real = accept.apply_one

    def apply_and_corrupt(cur, plan, t, th, reason, who):
        out = real(cur, plan, t, th, reason, who)
        cur.execute("UPDATE agg_worker_hourly SET utt_ok=utt_ok+1")                                # 같은 트랜잭션에서 시간 집계를 어긋나게
        return out

    monkeypatch.setattr(accept, "apply_one", apply_and_corrupt)
    assert accept_request(mdb, 6) == 1
    rep = tick(cfg, mdb)
    assert rep.accept_requested == 1 and rep.accept_ledger_mismatches >= 1
    assert any("채택 뒤 원장 대조 불일치" in r.getMessage() and r.levelname == "ERROR" for r in caplog.records)


def test_cli_can_process_an_accept_requested_row(tmp_path, mdb, log_paths, capsys):
    """CLI 도 accept_requested 행을 같은 조건으로 채택한다(그때 사유·채택자는 CLI 의 것) — planner 가 멈춰 있을 때의 손 처리."""
    path, cfg, root = scenario(tmp_path, mdb)
    assert accept_request(mdb, 6) == 1
    assert acc.main(["--config", str(path), "--env-file", "none", "--utt-id", "6", "--json"]) == 0
    s = json.loads(capsys.readouterr().out)
    assert s["targets"] == 1 and s["items"][0]["retry_state"] == "accept_requested"
    assert acc.main(["--config", str(path), "--env-file", "none", "--utt-id", "6", "--requested-by", "cli-op", "--confirm", "--reason", REASON]) == 0
    f = frow(mdb, 6)
    assert (f["retry_state"], f["requested_by"]) == ("done", "cli-op") and f["error"].startswith(failures.ACCEPT_PREFIX + REASON + failures.ORIGIN_SEP)
    assert tick(cfg, mdb).accept_requested == 0 and ledger_ok(mdb) == []


# ---------------------------------------------------------------- 다른 경로 무간섭 · 경합


def test_other_paths_do_not_touch_accept_requested_rows(tmp_path, mdb, monkeypatch):
    """accept_requested 행은 자동 재시도(auto_request) · 사람 재시도 요청(REQUESTABLE_SQL — CLI·모니터 문장) · 재열기 · mark_bad_audio · reconcile · refuse_retry ·
    재시도 배치 만들기 어디에도 걸리지 않는다(각각 시험). 같은 조건의 none 행(대조군)은 걸린다."""
    path, cfg, root = scenario(tmp_path, mdb)
    run(mdb, "UPDATE utt_failures SET retry_state='failed_again', error=CONCAT('재시도 불가: 반복 실패(truncated_audio) | 원래: ', error) WHERE utt_id IN (6, 14)")
    assert accept_request(mdb, 6, 7, 2) == 3                                   # 6(닫힌 뒤 잘림) · 7(끝 폭주) · 2(무음) — 14(닫힌 뒤 잘림)·4(무음)는 대조군
    snap = {u: frow(mdb, u) for u in (6, 7, 2)}

    def untouched():
        assert {u: frow(mdb, u) for u in (6, 7, 2)} == snap

    assert failures.auto_request(mdb, INFRA, failures.BAD_AUDIO_KINDS, 0, 200, dry_run=True) == 1      # 대조군 4(무음 none) 만
    assert failures.auto_request(mdb, INFRA, failures.BAD_AUDIO_KINDS, 0, 200) == 1 and frow(mdb, 4)["retry_state"] == "requested"
    untouched()
    assert failures.request_retry(mdb, utt_ids=[6, 7, 2], requested_by="x") == {"matched": 0, "updated": 0, "utt_ids": []}
    assert failures.request_retry(mdb, error_kinds=list(failures.BAD_AUDIO_KINDS), requested_by="x")["utt_ids"] == []
    from lib.monitor_retry import RetryWriter
    sql, params = RetryWriter.build_update([6, 7, 2], "mon")
    assert mdb.call_with_retry(lambda cur: (cur.execute(sql, params), cur.rowcount)[1]) == 0
    untouched()
    with monkeypatch.context() as m:
        m.setattr(failures, "retry_pron", lambda kind, pron: (pron or "") + ",")                            # 치환으로 pron 이 바뀐다고 치고(조건 하나만 남긴다)
        out = failures.reopen_closed(mdb, dry_run=False)
    assert out["matched"] == 1 and out["utt_ids"] == [14] and frow(mdb, 14)["retry_state"] == "requested"   # 대조군 14 는 열리고 6 은 아니다
    untouched()
    assert mark_bad_audio.main(["--config", str(path), "--env-file", "none", "--confirm"]) == 0              # 대상은 성공 발화뿐 — 채택 요청 행의 발화는 failed
    untouched()
    dbmod.reconcile_failures(mdb)
    assert mdb.call_with_retry(lambda cur: failures.refuse_retry(cur, "utt_id IN (6, 7, 2)", (), "시험")) == 0
    assert repo.requested_retries(mdb, INFRA, 200) and all(r.utt_id not in (6, 7, 2) for r in repo.requested_retries(mdb, INFRA, 200))
    untouched()


def _race(creds, first_sql: tuple, second_sql: tuple) -> tuple[int, int]:
    """첫 UPDATE 를 트랜잭션 안에서 내고(행 잠금 보유) 둘째를 다른 연결에서 낸 뒤(잠금 대기) 첫째를 커밋 — (첫째 행 수, 둘째 행 수)."""
    a = conn(creds, autocommit=False)
    got: list[int] = []
    try:
        a.begin()
        with a.cursor() as cur:
            cur.execute(*first_sql)
            n1 = int(cur.rowcount)

        def other():
            b = conn(creds)
            try:
                with b.cursor() as cur2:
                    cur2.execute(*second_sql)
                    got.append(int(cur2.rowcount))
            finally:
                b.close()

        t = threading.Thread(target=other)
        t.start()
        time.sleep(0.8)
        assert t.is_alive()                                                    # 행 잠금을 기다린다
        a.commit()
        t.join(20)
        assert not t.is_alive()
    finally:
        a.close()
    return n1, got[0]


def test_race_accept_request_vs_retry_request_one_side_wins(tmp_path, mdb):
    """같은 행에 채택 요청과 재시도 요청(사람 — REQUESTABLE_SQL · 자동 — auto_request 와 같은 조건)이 동시에 들어오면 먼저 바꾼 쪽만 적용되고 늦은 쪽은 0행(UPDATE 의 WHERE)."""
    path, cfg, root = scenario(tmp_path, mdb)
    acc_sql = (ACCEPT_UPDATE.format(ids="%s"), (WHO, 6, INFRA, *failures.acceptable_params()))
    retry_sql = ("UPDATE utt_failures SET retry_state='requested', requested_at=NOW(), requested_by=%s WHERE utt_id IN (%s) AND " + failures.REQUESTABLE_SQL,
                 ("mon", 6, failures.REFUSED_LIKE))
    assert _race(mdb.creds, acc_sql, retry_sql) == (1, 0) and frow(mdb, 6)["retry_state"] == "accept_requested"
    acc_sql7 = (acc_sql[0], (WHO, 7, INFRA, *failures.acceptable_params()))
    retry_sql7 = (retry_sql[0], ("mon", 7, failures.REFUSED_LIKE))
    assert _race(mdb.creds, retry_sql7, acc_sql7) == (1, 0) and frow(mdb, 7)["retry_state"] == "requested"


# ---------------------------------------------------------------- 모니터 계정 권한(grants 파일 그대로)


def test_monitor_account_from_grants_file_can_request_accept_and_nothing_else(tmp_path, mdb):
    """schema/grants_synth_mon_retry.sql 의 문장 그대로 만든 계정(utt_failures SELECT + 세 열 UPDATE 뿐)이 채택 요청 UPDATE 를 낼 수 있다(WHERE 가 읽는 열은 SELECT 로 덮인다 —
    권한을 더하지 않는다). 그 계정으로 다른 열(error)·다른 표(utterances)는 못 바꾼다."""
    path, cfg, root = scenario(tmp_path, mdb)
    user, pw = f"acc_t_{uuid.uuid4().hex[:8]}", f"Pw-{uuid.uuid4().hex[:12]}"
    admin = Db(replace(mdb.creds, database="mysql"), 1, 5)
    grants = (PROJECT / "schema" / "grants_synth_mon_retry.sql").read_text(encoding="utf-8")
    try:
        for stmt in split_sql(grants.replace("<DB_NAME>", mdb.creds.database).replace("<PASSWORD>", pw).replace("synth_mon_retry", user)):
            admin.call_with_retry(lambda cur, s=stmt: cur.execute(s))
        c = conn(replace(mdb.creds, user=user, password=pw))
        try:
            assert accept_request(c, 6, 7, 10) == 2
            with c.cursor() as cur:
                for bad in ("UPDATE utt_failures SET error='x' WHERE utt_id=6", "UPDATE utterances SET status='synthesized' WHERE utt_id=6",
                            "UPDATE utt_failures SET retry_utt_id=6 WHERE utt_id=6"):
                    with pytest.raises(pymysql.MySQLError) as e:
                        cur.execute(bad)
                    assert e.value.args[0] in (1142, 1143), bad
        finally:
            c.close()
    finally:
        admin.call_with_retry(lambda cur: cur.execute(f"DROP USER IF EXISTS '{user}'@'%'"))
        admin.close()
    assert frow(mdb, 6)["retry_state"] == frow(mdb, 7)["retry_state"] == "accept_requested" and frow(mdb, 10)["retry_state"] == "none"
    assert tick(cfg, mdb).accept_requested == 2 and ledger_ok(mdb) == []


# ---------------------------------------------------------------- 설정 · 불변식


def test_accept_max_per_tick_config_default_validation_and_cap():
    """planner.accept_max_per_tick: 키가 없는 옛 config 는 50 · config.yaml 은 50 · 1~200 정수만(위반 → ConfigError). 상한 200 = CLI 의 한 번 상한(MAX_UTTS)."""
    import yaml
    d = config_dict()
    assert parse_config(yaml.safe_dump(d, allow_unicode=True)).planner.accept_max_per_tick == 50 == d["planner"]["accept_max_per_tick"]
    d["planner"].pop("accept_max_per_tick")
    assert parse_config(yaml.safe_dump(d, allow_unicode=True)).planner.accept_max_per_tick == 50
    for v, ok in ((1, True), (200, True), (0, False), (201, False), (True, False), ("5", False), (2.0, False)):
        d["planner"]["accept_max_per_tick"] = v
        if ok:
            assert parse_config(yaml.safe_dump(d, allow_unicode=True)).planner.accept_max_per_tick == v
        else:
            with pytest.raises(ConfigError, match="accept_max_per_tick"):
                parse_config(yaml.safe_dump(d, allow_unicode=True))
    assert ACCEPT_MAX_PER_TICK == acc.MAX_UTTS == 200


def test_e2e_invariant_counts_pending_accept_requests_as_open(tmp_path, mdb):
    """e2e 불변식 ⑫ 는 처리 안 된 채택 요청(accept_requested)을 열린 고리로 센다 — planner 가 처리하면 닫힌다."""
    path, cfg, root = scenario(tmp_path, mdb)
    assert accept_request(mdb, 6) == 1
    inv = e2e_smoke.check_failure_invariants(mdb)
    assert inv["12_retry_loop_closed"][0] is False and inv["12_retry_loop_closed"][1]["open"] == [6]
    assert tick(cfg, mdb).accept_requested == 1
    assert e2e_smoke.check_failure_invariants(mdb)["12_retry_loop_closed"][0] is True


def test_stored_files_match_after_mixed_tick(tmp_path, mdb):
    """채택·되돌림이 섞인 tick 뒤 저장소의 합성 파일 집합 == DB synthesized 발화의 filepath(고아 파일 없음)."""
    path, cfg, root = scenario(tmp_path, mdb)
    assert accept_request(mdb, 2, 6, 7) == 3
    archive(root, mdb, 2).unlink()
    tick(cfg, mdb)
    assert stored_files(root) == {r["filepath"] for r in rows(mdb, "SELECT filepath FROM utterances WHERE status='synthesized'")}
    assert {u: frow(mdb, u)["retry_state"] for u in (2, 6, 7)} == {2: "none", 6: "done", 7: "done"}


def test_db_env_untouched(schema_db):
    """이 모듈이 세션 DB 의 구조를 바꾸지 않는다(ENUM 을 되돌리는 시험은 전용 DB(fresh_db)에서만) — 다음 시험이 v7 표를 그대로 쓴다."""
    db, _creds = schema_db
    assert col_def(db)[0]["t"] == dbmod.enum_type(failures.RETRY_STATE_ENUM)

