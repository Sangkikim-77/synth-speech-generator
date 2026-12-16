"""MySQL 커넥션 풀·트랜잭션 (LLD §4-1).

- 모든 세션: READ COMMITTED(갭 락 최소화), time_zone '+09:00'(시각은 DB NOW() 기준).
- 연결 오류(2003/2006/2013/2055 · InterfaceError)는 지수 백오프로 재시도하고, 소진 시 DBUnavailable.
  데드락(1213)·잠금 대기 초과(1205)도 트랜잭션이 이미 롤백된 상태라 재시도한다(LLD 대비 추가 — 보고).
  그 외 오류는 즉시 전파한다.
- 풀은 DBUtils 없이 단순 LIFO 큐(의존성 최소화 — LLD 는 DBUtils.PooledDB, 동작 동일).
"""

from __future__ import annotations

import logging
import queue
import re
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TypeVar

import pymysql
import pymysql.cursors

from lib.config import DbCreds
from lib.errors import DBUnavailable, SchemaError
from lib.failures import RETRY_STATE_ENUM, RETRY_STATES, classify_error, sync_retry_results

log = logging.getLogger(__name__)
T = TypeVar("T")

CONN_ERRNOS = frozenset({2003, 2006, 2013, 2055})
TRANSIENT_ERRNOS = frozenset({1205, 1213})
INIT_SQL = "SET SESSION transaction_isolation='READ-COMMITTED', time_zone='+09:00'"


def is_connection_error(exc: BaseException) -> bool:
    """재연결로 풀릴 수 있는 연결 오류인가."""
    if isinstance(exc, pymysql.err.InterfaceError):
        return True
    if isinstance(exc, pymysql.err.OperationalError) and exc.args:
        return exc.args[0] in CONN_ERRNOS
    return False


def is_transient_error(exc: BaseException) -> bool:
    """트랜잭션 재실행으로 풀리는 서버 오류(데드락·잠금 대기 초과)인가."""
    return isinstance(exc, pymysql.err.OperationalError) and bool(exc.args) and exc.args[0] in TRANSIENT_ERRNOS


class Db:
    """커넥션 풀 + 트랜잭션 도우미."""

    def __init__(
        self,
        creds: DbCreds,
        pool_size: int,
        retry_max_sec: float = 120,
        connect: Callable[[], Any] | None = None,
    ) -> None:
        """connect: 테스트 주입용 커넥션 팩토리(기본 pymysql.connect)."""
        self.creds = creds
        self.pool_size = max(1, int(pool_size))
        self.retry_max_sec = float(retry_max_sec)
        self._connect_fn = connect or self._default_connect
        self._pool: queue.LifoQueue = queue.LifoQueue()
        self._lock = threading.Lock()
        self._lock_conn: Any = None
        self._closed = False

    # ------------------------------------------------------------ 커넥션

    def _default_connect(self) -> Any:
        """pymysql 커넥션(autocommit 끔, DictCursor)."""
        c = self.creds
        return pymysql.connect(
            host=c.host,
            port=c.port,
            user=c.user,
            password=c.password,
            database=c.database,
            charset="utf8mb4",
            autocommit=False,
            cursorclass=pymysql.cursors.DictCursor,
            connect_timeout=10,
            init_command=INIT_SQL,
        )

    def _get(self) -> Any:
        """풀에서 하나 꺼내거나 새로 만든다."""
        try:
            conn = self._pool.get_nowait()
        except queue.Empty:
            return self._connect_fn()
        try:
            conn.ping(reconnect=False)
        except Exception:  # noqa: BLE001 - 끊긴 커넥션은 버리고 새로
            self._discard(conn)
            return self._connect_fn()
        return conn

    def _put(self, conn: Any) -> None:
        """풀에 반납(상한 초과분은 닫는다)."""
        if self._closed or self._pool.qsize() >= self.pool_size:
            self._discard(conn)
        else:
            self._pool.put(conn)

    @staticmethod
    def _discard(conn: Any) -> None:
        """조용히 닫는다."""
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------ 트랜잭션

    @contextmanager
    def tx(self) -> Iterator[Any]:
        """BEGIN … COMMIT. 예외 시 ROLLBACK 후 재발생."""
        conn = self._get()
        broken = False
        try:
            conn.begin()
            cur = conn.cursor()
            try:
                yield cur
                conn.commit()
            finally:
                cur.close()
        except BaseException as e:
            broken = is_connection_error(e)
            if not broken:
                try:
                    conn.rollback()
                except Exception:  # noqa: BLE001
                    broken = True
            raise
        finally:
            if broken:
                self._discard(conn)
            else:
                self._put(conn)

    def call_with_retry(self, fn: Callable[[Any], T]) -> T:
        """fn(cursor) 를 한 트랜잭션으로 실행. 연결·일시 오류만 재시도, 소진 → DBUnavailable."""
        deadline = time.monotonic() + self.retry_max_sec
        attempt = 0
        while True:
            try:
                with self.tx() as cur:
                    return fn(cur)
            except Exception as e:
                if not (is_connection_error(e) or is_transient_error(e)):
                    raise
                attempt += 1
                wait = min(0.2 * (2 ** min(attempt, 6)), 10.0)
                if time.monotonic() + wait > deadline:
                    raise DBUnavailable(f"DB 재시도 소진({attempt}회): {e}") from e
                log.warning("DB 일시 오류, %.1fs 후 재시도(%d): %s", wait, attempt, e)
                time.sleep(wait)

    # ------------------------------------------------------------ 단일 활성 잠금

    def _connect_retry(self) -> Any:
        """새 커넥션(연결 오류는 retry_max_sec 동안 백오프 재시도, 소진 → DBUnavailable)."""
        deadline = time.monotonic() + self.retry_max_sec
        attempt = 0
        while True:
            try:
                return self._connect_fn()
            except Exception as e:
                if not is_connection_error(e):
                    raise
                attempt += 1
                wait = min(0.2 * (2 ** min(attempt, 6)), 10.0)
                if time.monotonic() + wait > deadline:
                    raise DBUnavailable(f"DB 연결 불가({attempt}회): {e}") from e
                time.sleep(wait)

    def advisory_lock(self, name: str) -> bool:
        """GET_LOCK(name, 0) — 전용 커넥션을 유지한다(끊기면 잠금도 풀린다). 연결 불가 → DBUnavailable."""
        with self._lock:
            try:
                if self._lock_conn is None:
                    self._lock_conn = self._connect_retry()
                    self._lock_conn.autocommit(True)
                with self._lock_conn.cursor() as cur:
                    cur.execute("SELECT GET_LOCK(%s, 0) AS got", (name,))
                    row = cur.fetchone()
            except Exception as e:
                if is_connection_error(e):
                    if self._lock_conn is not None:
                        self._discard(self._lock_conn)
                    self._lock_conn = None
                    raise DBUnavailable(f"advisory lock 연결 오류: {e}") from e
                raise
        return bool(row and row["got"] == 1)

    def lock_held(self, name: str) -> bool:
        """전용 커넥션이 여전히 name 잠금을 보유하는가(끊겼으면 False)."""
        with self._lock:
            if self._lock_conn is None:
                return False
            try:
                with self._lock_conn.cursor() as cur:
                    cur.execute("SELECT IS_USED_LOCK(%s) = CONNECTION_ID() AS mine", (name,))
                    row = cur.fetchone()
            except Exception:  # noqa: BLE001
                return False
        return bool(row and row["mine"] == 1)

    def close(self) -> None:
        """풀·잠금 커넥션을 모두 닫는다."""
        self._closed = True
        while True:
            try:
                self._discard(self._pool.get_nowait())
            except queue.Empty:
                break
        with self._lock:
            if self._lock_conn is not None:
                self._discard(self._lock_conn)
                self._lock_conn = None


# ---------------------------------------------------------------- 스키마 적용

_SKIP_RE = re.compile(r"^\s*(CREATE\s+DATABASE|USE)\b", re.IGNORECASE)
_COMMENT_RE = re.compile(r"--\s.*$")


def split_sql(text: str) -> list[str]:
    """DDL 파일 → 문장 목록. `-- ` 주석 제거, CREATE DATABASE·USE 는 건너뛴다(접속 DB 에 적용)."""
    body = "\n".join(_COMMENT_RE.sub("", line) for line in text.splitlines())
    out = []
    for stmt in body.split(";"):
        s = stmt.strip()
        if s and not _SKIP_RE.match(s):
            out.append(s)
    return out


# speakers v2(참조 음성 BLOB 이 정본) — schema/synth_speech.sql 의 CREATE TABLE 과 같은 정의여야 한다(test_schema 가 대조).
# MySQL 8.0 은 ADD COLUMN IF NOT EXISTS 가 없어 information_schema 로 있는 열을 보고 없는 것만 더한다(멱등).
SCHEMA_VERSION = 8

# 둘 다 그 값이 없는 v6 에서도 그대로 돈다(작업자는 그 상태를 읽지도 쓰지도 않고, planner 는 그 상태의 행이 없을 뿐이다) — 그래서 v7 이행 전에 새 코드로 재시작해도 멈추지 않는다.
RUNTIME_MIN_SCHEMA_VERSION = 6
V4_TABLES = ("speaker_keys", "speaker_text_used", "planner_reuse")   # v4(R17 텍스트 재사용)에서 더해진 표 — CREATE 만으로 이행(ALTER 없음)
V8_TABLES = ("qc_runs", "qc_samples", "qc_speaker_roll")   # v8(품질 평가)에서 더해진 표 — CREATE 만으로 이행(ALTER·채우기 없음). 롤백 = schema/rollback_v8.sql
V5_TABLES = ("utt_failures",)                                      # v5(실패 탭 + 재시도)에서 더해진 표 — CREATE 후 기존 failed 발화를 채운다(`backfill_failures`)
# lib.text.text_key 와 같은 값을 SQL 로: sha1(text_id) 앞 16 hex = 앞 8 바이트(big-endian) → 부호 없는 64 비트. test_text_key_matches_sql 이 대조한다.
TEXT_KEY_SQL = "CAST(CONV(SUBSTRING(SHA1({col}),1,16),16,10) AS UNSIGNED)"
BACKFILL_CHUNK = 20000   # 이행 때 utterances 를 utt_id 범위로 이만큼씩 나눠 읽는다(한 트랜잭션이 커지지 않게)
SPEAKERS_V2_COLUMNS: tuple[tuple[str, str], ...] = (
    ("ref_audio_blob", "MEDIUMBLOB NOT NULL"),
    ("ref_audio_sha256", "CHAR(64) NOT NULL"),
    ("ref_audio_format", "VARCHAR(8) NOT NULL DEFAULT 'flac'"),
    ("ref_sample_rate", "INT NULL"),
    ("platform", "VARCHAR(32) NULL"),
    ("gender_est", "VARCHAR(8) NULL"),
    ("phone_like", "TINYINT(1) NULL"),
    ("dnsmos_ovrl", "FLOAT NULL"),
    ("source_ref", "JSON NULL"),
    ("select_batch", "VARCHAR(64) NULL"),
    ("meta", "JSON NULL"),
)


# v5 에서 기존 표에 더하는 열(발음열 연결 — 구현은 별도 작업. 열 이름은 고정): 순수 추가·NULL 허용이라 옛 코드(열 목록을 명시한 INSERT/SELECT)는 그대로 돈다.

V5_COLUMNS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    ("utterances", (("pron", "TEXT NULL"), ("source_id", "VARCHAR(64) NULL"))),   # pron: TTS 입력 발음열(NULL 이면 text 를 그대로 보낸다) · source_id: 원본 텍스트 출처
    ("text_shards", (("source_id", "VARCHAR(64) NULL"),)),
)
# v6 에서 기존 표에 더하는 열: 거부된 소리의 보관 경로(storage_root 상대 — `lib.storage.failed_relpath`). 순수 추가·NULL 허용·INSTANT 라 돌고 있는 옛 작업자(열 목록을 명시한 INSERT)는 그대로 돈다.
V6_COLUMNS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    ("utt_failures", (("audio_path", "VARCHAR(255) NULL"),)),
)

# 메타데이터만 바뀌어 ALGORITHM=INSTANT 로 된다(MySQL 8.0 — 다시 쓰는 형태면 조용히 복사하지 않고 오류로 멈춘다). 기존 행·값의 내부 번호는 그대로다.
V7_ENUM_ITEM = "utt_failures.retry_state:accept_requested"
V7_RETRY_STATE_DDL = "ENUM(" + ",".join(f"'{v}'" for v in RETRY_STATE_ENUM) + ") NOT NULL DEFAULT 'none'"   # schema/synth_speech.sql 의 정의와 같다(test_accept_request 가 대조)


def enum_type(values: tuple[str, ...]) -> str:
    """information_schema.COLUMNS.COLUMN_TYPE 꼴의 ENUM 표기(`enum('a','b')`)."""
    return "enum(" + ",".join(f"'{v}'" for v in values) + ")"


# 이행이 이것만 남았으면(이미 v5 이상) 채우기가 없어 planner 를 멈추지 않아도 된다 — v5→v6(열 하나)·v6→v7(ENUM 값 하나). apply_schema 의 planner 잠금 가드가 쓴다.
# v7→v8 은 표 세 개를 더할 뿐이라 채울 것이 없다 — planner·작업자가 돌고 있어도 된다(V8_TABLES 를 여기 넣지 않으면 apply_schema 가 planner 잠금 가드로 exit 5 한다).
NO_FILL_PENDING = frozenset({"utt_failures.audio_path", V7_ENUM_ITEM, *V8_TABLES, f"schema_version:{SCHEMA_VERSION}"})


def migrate_schema(db: Db, dry_run: bool = False, target: int | None = None) -> list[str]:
    """이전 판 DB 를 현재 판으로 이행(멱등). 더한/바꾼 항목 이름 목록을 반환(이미 최신이면 빈 목록).

    v1 → v2: speakers 에 참조 음성 BLOB·메타 열 추가, ref_audio_path 를 NULL 허용으로. 행이 이미 있는 표에 NOT NULL
    BLOB 열을 더하면 빈 값이 들어가 조용히 틀리므로 SchemaError — 먼저 화자를 비우거나 백필한다.
    v5 → v6: utt_failures.audio_path(NULL 허용) 열 하나를 ALGORITHM=INSTANT 로 더하고 버전을 올린다 — 채울 것이 없어(기존 행은 NULL = 보관 파일 없음) 이미 v5 인 DB 는 실패 행을 다시 훑지 않는다.
    v6 → v7: utt_failures.retry_state ENUM 끝에 'accept_requested' 를 `MODIFY … ALGORITHM=INSTANT` 로 더하고 버전을 올린다(채우기 없음). 열 정의가 v6 의 것도 v7 의 것도 아니면
    SchemaError(손으로 바꾼 정의를 덮어쓰지 않는다).
    v7 → v8: 품질 평가 표 3개(qc_runs·qc_samples·qc_speaker_roll)를 더하고 버전을 올린다 — CREATE 만(기존 표 ALTER 없음·채우기 없음). 표는 apply_schema 가 schema 파일의 CREATE 로 만들고
    여기서는 「더할 항목」으로만 알린다(target ≥ 8 일 때만 — 작업자·planner 의 시작 검사는 묻지 않는다). 롤백은 scripts.rollback_schema_v8.
    dry_run=True 면 아무것도 바꾸지 않고 「바꿀 항목」만 돌려준다(SchemaError 도 같은 조건에서 낸다).
    target: 이 판까지만 본다(dry_run 전용 — 기본 SCHEMA_VERSION). 작업자·planner 가 시작 전에 `RUNTIME_MIN_SCHEMA_VERSION` 으로 부른다(그 판 위의 항목·버전은 묻지 않는다).
    Raises: ValueError(dry_run 이 아닌데 target 이 SCHEMA_VERSION 이 아님 — 낮은 판으로 「이행」하지 않는다).
    """
    target = SCHEMA_VERSION if target is None else int(target)
    if not dry_run and target != SCHEMA_VERSION:
        raise ValueError(f"target={target} 은 dry_run 에서만 쓴다(이행은 늘 현재 판 {SCHEMA_VERSION} 까지)")

    def run(cur: Any) -> list[str]:
        cur.execute("SELECT COLUMN_NAME AS c, IS_NULLABLE AS n FROM information_schema.COLUMNS"
                    " WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='speakers'")
        have = {r["c"]: r["n"] for r in cur.fetchall()}
        changed: list[str] = []
        missing = [(c, d) for c, d in SPEAKERS_V2_COLUMNS if c not in have]
        if missing:
            cur.execute("SELECT COUNT(*) AS n FROM speakers")
            n = cur.fetchone()["n"]
            if n:
                raise SchemaError(f"speakers 에 {n} 행이 있어 NOT NULL 참조 음성 열을 더할 수 없다 — 백필 후 이행할 것")
            if not dry_run:
                cur.execute("ALTER TABLE speakers " + ", ".join(f"ADD COLUMN {c} {d}" for c, d in missing))
            changed += [c for c, _ in missing]
        if have.get("ref_audio_path") == "NO":
            if not dry_run:
                cur.execute("ALTER TABLE speakers MODIFY ref_audio_path VARCHAR(512) NULL")
            changed.append("ref_audio_path:NULL")
        # v2 → v3: planner_stats(텍스트 사용 통계 — R14 철회). 표 자체는 schema 의 CREATE TABLE IF NOT EXISTS 가 만든다.
        # v3 → v4: speaker_keys·speaker_text_used·planner_reuse(R17) — 역시 CREATE 만. 열을 바꾸는 ALTER 는 없다(권한 미확인 — 생산 DB 의 앱 계정).
        cur.execute("SELECT TABLE_NAME AS t FROM information_schema.TABLES WHERE TABLE_SCHEMA=DATABASE()")
        have_tables = {r["t"] for r in cur.fetchall()}
        if "planner_stats" not in have_tables:
            changed.append("planner_stats")
        changed += [t for t in V4_TABLES if t not in have_tables]
        changed += [t for t in V5_TABLES if t not in have_tables]
        if target >= 8:
            changed += [t for t in V8_TABLES if t not in have_tables]
        for tbl, cols in V5_COLUMNS + V6_COLUMNS:
            if tbl not in have_tables:
                continue
            cur.execute("SELECT COLUMN_NAME AS c FROM information_schema.COLUMNS WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME=%s", (tbl,))
            got = {r["c"] for r in cur.fetchall()}
            add = [(c, d) for c, d in cols if c not in got]
            if add:
                if not dry_run:
                    cur.execute(f"ALTER TABLE {tbl} " + ", ".join(f"ADD COLUMN {c} {d}" for c, d in add) + ", ALGORITHM=INSTANT")
                changed += [f"{tbl}.{c}" for c, _ in add]
        if target >= 7 and "utt_failures" in have_tables:   # 표가 없으면(v4 이하) schema 파일의 CREATE 가 v7 정의로 만든다
            cur.execute("SELECT COLUMN_TYPE AS t FROM information_schema.COLUMNS WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='utt_failures'"
                        " AND COLUMN_NAME='retry_state'")
            col = cur.fetchone()
            got_t = None if col is None else str(col["t"])
            if got_t != enum_type(RETRY_STATE_ENUM):
                if got_t != enum_type(RETRY_STATES):
                    raise SchemaError(f"utt_failures.retry_state 정의가 v6({enum_type(RETRY_STATES)})도 v7 도 아니다({got_t}) — 손으로 확인할 것")
                if not dry_run:
                    cur.execute(f"ALTER TABLE utt_failures MODIFY COLUMN retry_state {V7_RETRY_STATE_DDL}, ALGORITHM=INSTANT")
                changed.append(V7_ENUM_ITEM)
        cur.execute("SELECT v FROM schema_meta WHERE k='schema_version'")
        row = cur.fetchone()
        if row is not None:
            ver_seen.append(int(row["v"]))
            if int(row["v"]) < target:
                changed.append(f"schema_version:{target}")
        if not dry_run:
            cur.execute("UPDATE schema_meta SET v='2' WHERE k='schema_version' AND v='1'")
            cur.execute("UPDATE schema_meta SET v='3' WHERE k='schema_version' AND v='2'")
        return changed

    ver_seen: list[int] = []   # run() 가 읽은 이행 전 버전(재시도되면 마지막 값)
    changed = db.call_with_retry(run)
    if not dry_run and f"schema_version:{SCHEMA_VERSION}" in changed:
        if all(t not in changed for t in V4_TABLES + V5_TABLES):   # 표가 있어야 채울 수 있다(apply_schema 는 표를 먼저 만든다)
            ver = ver_seen[-1] if ver_seen else 0
            if ver < 4:   # v1~v3 에서 올라올 때만 — 이미 v4 인 DB 가 v5 로 올라올 때 다시 훑지 않는다(멱등이지만 비싸다)
                changed.append("speaker_text_used:backfill")
                backfill_reuse(db)
            if ver < 5:   # v6 은 열 하나뿐 — v5 DB 가 올라올 때 실패 행을 다시 훑지 않는다
                changed.append("utt_failures:backfill")
                backfill_failures(db)
            db.call_with_retry(lambda cur: cur.execute(
                "UPDATE schema_meta SET v=%s WHERE k='schema_version' AND CAST(v AS UNSIGNED) < %s",
                (str(SCHEMA_VERSION), SCHEMA_VERSION)))
    return changed


def backfill_failures(db: Db) -> dict[str, int]:
    """v4 → v5 이행: 이미 실패한 발화(status='failed')를 utt_failures 에 채운다(멱등 — 이미 있는 행은 건드리지 않는다).

    utterances 에는 status 인덱스가 없어 전수를 훑지 않는다: **`batches.n_failed > 0` 인 배치**(수천 행)만 골라 그 배치의 utt_id 범위(PK — 파티션 프루닝)에서 failed 발화를
    읽는다. node·gpu·worker_id 는 그 배치 행에서(마지막 처리 노드·GPU·작업자). error_kind 는 `lib.failures.classify_error`. failed_at = 발화의 synth_at.
    이행 중 **옛 작업자**가 확정한 실패는 표에 안 들어가므로 이행 뒤 이 함수를 한 번 더 부른다(`apply_schema --reconcile`) — 멱등이라 겹쳐도 안전하다.
    반환 {batches(훑은 배치 수), failed_found(그 안의 실패 발화), utt_failures_rows(채운 뒤 표의 전체 행 수)}.
    """
    out = {"batches": 0, "failed_found": 0, "utt_failures_rows": 0}
    bs = db.call_with_retry(lambda cur: (cur.execute(
        "SELECT batch_id, first_utt_id, last_utt_id, node, gpu_index, worker_id FROM batches WHERE n_failed > 0 ORDER BY batch_id"),
        list(cur.fetchall()))[1])
    for b in bs:
        def run(cur: Any, b: dict = b) -> int:
            cur.execute("SELECT utt_id, infra_id, batch_id, speaker_id, text_id, error, est_sec, n_syllables, token_cap, synth_at FROM utterances"
                        " WHERE utt_id BETWEEN %s AND %s AND status='failed'", (b["first_utt_id"], b["last_utt_id"]))
            rows = cur.fetchall()
            if not rows:
                return 0
            cur.executemany(
                "INSERT INTO utt_failures (utt_id, infra_id, batch_id, speaker_id, text_id, node, gpu, worker_id, error, error_kind,"
                " est_sec, n_syllables, token_cap, failed_at) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,"
                " COALESCE(%s, NOW())) ON DUPLICATE KEY UPDATE utt_id=utt_id",
                [(r["utt_id"], r["infra_id"], r["batch_id"], r["speaker_id"], r["text_id"], b["node"], b["gpu_index"], b["worker_id"],
                  r["error"], classify_error(r["error"]), r["est_sec"], r["n_syllables"], r["token_cap"], r["synth_at"]) for r in rows])
            return len(rows)

        out["batches"] += 1
        out["failed_found"] += db.call_with_retry(run)
    out["utt_failures_rows"] = db.call_with_retry(lambda cur: (cur.execute("SELECT COUNT(*) AS n FROM utt_failures"), int(cur.fetchone()["n"]))[1])
    log.info("v5 이행 채우기: %s", out)
    return out


def reconcile_failures(db: Db) -> dict[str, Any]:
    """이행 직후·옛 작업자가 남긴 틈을 메운다(멱등): 빠진 실패 발화 채우기 + 재시도 발화가 이미 확정됐는데 `queued` 로 남은 행 닫기. 대조표(`failure_ledger`)를 함께 돌려준다."""
    filled = backfill_failures(db)
    closed = db.call_with_retry(lambda cur: sync_retry_results(cur))
    return {"backfill": filled, "queued_closed": closed, "ledger": failure_ledger(db)}


def failure_ledger(db: Db) -> dict[str, Any]:
    """이행·재시도 뒤 대조표: 실패 발화 수(batches.n_failed 합) vs utt_failures 행 수, 빠진 발화(앞 20개), 재시도 상태·분류별 건수.

    `missing` 이 0 이어야 한다(0 이 아니면 옛 작업자가 쓴 실패가 표에 없다 → `apply_schema --reconcile`).
    """

    def run(cur: Any) -> dict[str, Any]:
        cur.execute("SELECT COALESCE(SUM(n_failed), 0) AS n FROM batches")
        failed = int(cur.fetchone()["n"])
        cur.execute("SELECT COUNT(*) AS n FROM utt_failures")
        rows = int(cur.fetchone()["n"])
        missing_ids: list[int] = []
        cur.execute("SELECT first_utt_id, last_utt_id FROM batches WHERE n_failed > 0 ORDER BY batch_id")
        for b in list(cur.fetchall()):
            cur.execute("SELECT u.utt_id FROM utterances u LEFT JOIN utt_failures f ON f.utt_id=u.utt_id"
                        " WHERE u.utt_id BETWEEN %s AND %s AND u.status='failed' AND f.utt_id IS NULL", (b["first_utt_id"], b["last_utt_id"]))
            missing_ids += [int(r["utt_id"]) for r in cur.fetchall()]
        cur.execute("SELECT retry_state AS k, COUNT(*) AS n FROM utt_failures GROUP BY retry_state")
        by_state = {r["k"]: int(r["n"]) for r in cur.fetchall()}
        cur.execute("SELECT error_kind AS k, COUNT(*) AS n FROM utt_failures GROUP BY error_kind")
        by_kind = {r["k"]: int(r["n"]) for r in cur.fetchall()}
        return {"failed_utterances": failed, "utt_failures_rows": rows, "missing": len(missing_ids), "missing_utt_ids": missing_ids[:20],
                "by_retry_state": by_state, "by_error_kind": by_kind}

    return db.call_with_retry(run)


def backfill_reuse(db: Db, chunk: int = BACKFILL_CHUNK) -> dict[str, int]:
    """v3 → v4 이행: 이미 만들어진 발화에서 speaker_text_used 를 채우고(멱등 — INSERT IGNORE), 다 읽힌 샤드를 다시 연다.

    이행 뒤에도 같은 화자가 같은 문장을 다시 받지 않으려면 **지금까지의 발화가 전부 기록**돼 있어야 한다. utt_id 범위로 나눠 트랜잭션을
    작게 유지한다(5억 행을 한 번에 읽지 않는다 — 다만 이행 시점의 발화 수는 그보다 훨씬 적다). 이행 중에는 planner 를 멈춘다(운영 절차):
    돌고 있는 옛 planner 는 이 표를 모르므로 그 사이 만든 발화는 기록되지 않는다.
    옛 planner 는 샤드를 다 읽으면 status='exhausted' 로 닫았다 — v4 는 바퀴를 돌며 다시 읽으므로 줄이 있는 샤드를 다시 연다(커서 = n_lines → 다음 바퀴 0 번째 줄부터).
    """
    out = {"utterances": 0, "inserted": 0, "reopened": 0}
    lo_hi = db.call_with_retry(lambda cur: (cur.execute("SELECT MIN(utt_id) AS lo, MAX(utt_id) AS hi FROM utterances"), cur.fetchone())[1])
    if lo_hi and lo_hi["lo"] is not None:
        key = TEXT_KEY_SQL.format(col="u.text_id")
        for a in range(int(lo_hi["lo"]), int(lo_hi["hi"]) + 1, chunk):
            def run(cur: Any, a: int = a) -> tuple[int, int]:
                b = a + chunk - 1
                cur.execute("INSERT INTO speaker_keys (speaker_id) SELECT d.speaker_id FROM (SELECT DISTINCT speaker_id FROM utterances"
                            " WHERE utt_id BETWEEN %s AND %s) d LEFT JOIN speaker_keys k ON k.speaker_id=d.speaker_id"
                            " WHERE k.speaker_id IS NULL ORDER BY d.speaker_id", (a, b))
                cur.execute("SELECT COUNT(*) AS n FROM utterances WHERE utt_id BETWEEN %s AND %s", (a, b))
                n = int(cur.fetchone()["n"])
                cur.execute(f"INSERT IGNORE INTO speaker_text_used (speaker_no, text_key) SELECT k.speaker_no, {key} FROM utterances u"
                            " JOIN speaker_keys k ON k.speaker_id=u.speaker_id WHERE u.utt_id BETWEEN %s AND %s", (a, b))
                return n, cur.rowcount

            n, ins = db.call_with_retry(run)
            out["utterances"] += n
            out["inserted"] += ins

    def reopen(cur: Any) -> int:
        cur.execute("UPDATE text_shards SET status='open' WHERE status='exhausted' AND n_lines > 0")
        return int(cur.rowcount)

    out["reopened"] = db.call_with_retry(reopen)
    log.info("v4 이행 채우기: %s", out)
    return out


def apply_schema(db: Db, sql_path: str | Path) -> int:
    """schema/synth_speech.sql 을 접속한 DB 에 적용(멱등) 하고 이전 판이면 이행한다. 적용한 문장 수 반환."""
    stmts = split_sql(Path(sql_path).read_text(encoding="utf-8"))

    def run(cur: Any) -> int:
        for s in stmts:
            cur.execute(s)
        return len(stmts)

    n = db.call_with_retry(run)
    changed = migrate_schema(db)
    if changed:
        log.info("스키마 이행: %s", changed)
    return n
