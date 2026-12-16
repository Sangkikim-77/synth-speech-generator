'실패 문장 재시도 요청·채택 요청'

from __future__ import annotations

import logging
import os
import re
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import pymysql

from lib import failures as canon_mod
from lib.config import DbCreds
from lib.failures import REFUSED_LIKE, REQUESTABLE_SQL

log = logging.getLogger("monitor_retry")

RETRY_PREFIX = "DB_RETRY_"
RETRY_KEYS = ("HOST", "PORT", "USER", "PASSWORD", "NAME")
MAX_IDS = 200                 # 한 번에 요청할 수 있는 문장 수
MAX_NAME = 64                 # requested_by 길이(열 VARCHAR(64))
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")
_UPDATE_HEAD = ("UPDATE utt_failures SET retry_state='requested', requested_at=CONVERT_TZ(UTC_TIMESTAMP(), '+00:00', '+09:00'),"
                " requested_by=%s WHERE utt_id IN (")
# 재시도 요청 조건은 **파이프라인 정본**(lib/failures.py `REQUESTABLE_SQL`·`REFUSED_LIKE`)을 그대로 쓴다 — 모니터는 따로 쓰지 않는다.
#   retry_state IN ('none','failed_again') AND retry_utt_id IS NULL AND (error IS NULL OR error NOT LIKE %s ESCAPE '!')   (자리표시자 1개 = REFUSED_LIKE)
# 화면의 「재시도 버튼이 켜지는 행」(monitor_failures 의 retryable, 파이썬)도 같은 정본 상수(REFUSE_PREFIX)로 판정한다. 모니터가 덧붙이는 것은 소스 인프라 범위(`AND infra_id IN`)뿐이다.
_UPDATE_TAIL = ") AND (" + REQUESTABLE_SQL + ")"      # 정본은 괄호로 감싼다 — 정본에 괄호 없는 최상위 OR 가 있어도 utt_id·인프라 조건과 섞이지 않는다
_UPDATE_ACCEPT_HEAD = ("UPDATE utt_failures SET retry_state=%s, requested_at=CONVERT_TZ(UTC_TIMESTAMP(), '+00:00', '+09:00'),"
                       " requested_by=%s WHERE utt_id IN (")


@dataclass(frozen=True)
class AcceptCanon:
    """채택 요청의 파이프라인 정본 — 상태 값 · 요청 조건 SQL 조각 · 그 파라미터를 주는 함수(호출 때마다 정본에서 읽는다)."""

    state: str
    sql: str
    params: Callable[[], Sequence[Any]]


def accept_canon() -> AcceptCanon | None:
    """`lib.failures` 의 정본 세 이름(`ACCEPT_REQUESTED`·`ACCEPTABLE_SQL`·`acceptable_params`)이 모두 있을 때만 돌려준다. 하나라도 없거나 형이 틀리거나 ACCEPTABLE_SQL 의
    자리표시자 수가 acceptable_params() 값 수와 다르면 None = 채택 기능 꺼짐(마지막 둘은 파이프라인 정의 문제라 사유를 경고로 한 번 남긴다).

    이름은 **호출 때마다** 모듈 속성에서 읽는다(import 시점에 묶지 않는다 — 파이프라인 반영 전·후를 같은 코드가 다루고, 시험이 계약 고정값으로 바꿔 끼울 수 있다).
    """
    state = getattr(canon_mod, "ACCEPT_REQUESTED", None)
    sql = getattr(canon_mod, "ACCEPTABLE_SQL", None)
    params = getattr(canon_mod, "acceptable_params", None)
    if not (isinstance(state, str) and state and isinstance(sql, str) and sql.strip() and callable(params)):
        return None
    try:
        n_params = len(list(params()))
    except Exception as e:  # noqa: BLE001 - 정본 함수가 실패하면 파라미터를 알 수 없으니 끈다
        _warn_once(f"acceptable_params() 실패: {type(e).__name__}")
        return None
    if sql.count("%s") != n_params:
        _warn_once(f"정본 ACCEPTABLE_SQL 의 자리표시자 {sql.count('%s')}개와 acceptable_params() 값 {n_params}개가 다르다")
        return None
    return AcceptCanon(state, sql, params)


_warned: set[str] = set()


def _warn_once(msg: str) -> None:
    """같은 사유의 경고는 한 번만 남긴다(목록 요청마다 반복하지 않는다)."""
    if msg not in _warned:
        _warned.add(msg)
        log.warning("채택 기능 꺼짐: %s", msg)


def same_db(read: DbCreds, retry: DbCreds) -> bool:
    """재시도 계정이 읽기 소스와 같은 DB 를 가리키는가 (host·port·database 가 같을 때만 — 다른 DB 에 utt_id 를 잘못 쓰지 않도록)."""
    return (read.host, read.port, read.database) == (retry.host, retry.port, retry.database)


class RetryRequestError(ValueError):
    """재시도 요청 값이 잘못됐다 (utt_ids 형식·개수)."""


class AcceptUnavailable(RuntimeError):
    """채택 요청을 만들 수 없다 — 파이프라인 정본이 없거나(반영 전) 정본 SQL 의 자리표시자 수와 정본 파라미터 수가 맞지 않는다."""


def retry_creds_from_env(environ: Mapping[str, str] | None = None) -> DbCreds | None:
    """DB_RETRY_* 5키 → 접속 정보. **하나라도 없거나 PORT 가 정수가 아니면 None**(기능 끔 — 폴백 없음). 값은 로그에 쓰지 않는다."""
    env = os.environ if environ is None else environ
    present = [k for k in RETRY_KEYS if env.get(f"{RETRY_PREFIX}{k}")]
    if len(present) != len(RETRY_KEYS):
        if present:      # 일부만 있으면 설정 실수일 가능성이 크다 — 빠진 키 이름만 알린다
            log.warning("재시도 기능 꺼짐: %s 키가 없다(5키가 모두 있어야 켜진다)",
                        [f"{RETRY_PREFIX}{k}" for k in RETRY_KEYS if k not in present])
        else:
            log.info("재시도 기능 꺼짐: %s* 설정 없음", RETRY_PREFIX)
        return None
    try:
        port = int(env[f"{RETRY_PREFIX}PORT"])
    except ValueError:
        log.warning("재시도 기능 꺼짐: %sPORT 가 정수가 아니다", RETRY_PREFIX)
        return None
    return DbCreds(env[f"{RETRY_PREFIX}HOST"], port, env[f"{RETRY_PREFIX}USER"], env[f"{RETRY_PREFIX}PASSWORD"],
                   env[f"{RETRY_PREFIX}NAME"])


def validate_utt_ids(raw: Any) -> list[int]:
    """요청 본문의 utt_ids → 정수 목록(중복 제거·순서 유지). 목록이 아니거나 비었거나 상한(200) 초과, 정수가 아닌 값(문자열·실수·참/거짓)이면 오류."""
    if not isinstance(raw, list) or not raw:
        raise RetryRequestError("utt_ids 는 비어 있지 않은 목록이어야 합니다")
    if len(raw) > MAX_IDS:
        raise RetryRequestError(f"한 번에 {MAX_IDS}건까지만 요청할 수 있습니다 (받은 건수 {len(raw)})")
    out: list[int] = []
    for v in raw:
        if isinstance(v, bool) or not isinstance(v, int) or not (0 < v < 2**63):
            raise RetryRequestError("utt_ids 에는 양의 정수만 넣을 수 있습니다")
        if v not in out:
            out.append(v)
    return out


def clean_requester(raw: Any, default: str) -> str:
    """요청자 이름: 문자열이 아니면 오류, 제어문자 제거·공백 정리·64자 자르기, 비면 default(접속 IP)."""
    if raw is not None and not isinstance(raw, str):
        raise RetryRequestError("requested_by 는 문자열이어야 합니다")
    name = _CTRL_RE.sub(" ", raw or "").strip()[:MAX_NAME].strip()
    return name or str(default or "unknown")[:MAX_NAME]


class RetryWriter:
    """재시도 요청 쓰기 도구. `request()` 한 번 = 연결 하나 + UPDATE 한 문장."""

    def __init__(self, creds: DbCreds, connect: Callable[[], Any] | None = None) -> None:
        """connect: 테스트 주입용 커넥션 팩토리(기본 pymysql.connect). 주입한 커넥션은 autocommit 이어야 한다."""
        self.creds = creds
        self._connect = connect or self._default_connect
        self.sql_log: deque = deque(maxlen=200)       # 이 계정으로 낸 SQL 문장(테스트·감사용) — 값은 없고 문장 틀만

    def _default_connect(self) -> Any:
        """pymysql 연결 — autocommit(UPDATE 하나가 한 트랜잭션), 읽기 전용 세션이 아니다(쓰기 계정이므로)."""
        c = self.creds
        return pymysql.connect(host=c.host, port=c.port, user=c.user, password=c.password, database=c.database,
                               charset="utf8mb4", autocommit=True, connect_timeout=5, read_timeout=15, write_timeout=15)

    @staticmethod
    def build_update(utt_ids: Sequence[int], requested_by: str, infra_ids: Sequence[str] = ()) -> tuple[str, list[Any]]:
        """계약 §3-1 의 UPDATE 문(+ 화면과 같은 재시도 가능 조건)과 파라미터. 소스에 묶인 인프라가 있으면 그 인프라의 행만 바꾼다(읽기 화면과 같은 범위)."""
        ids = validate_utt_ids(list(utt_ids))
        sql = _UPDATE_HEAD + ",".join(["%s"] * len(ids)) + _UPDATE_TAIL
        params: list[Any] = [requested_by[:MAX_NAME], *ids, REFUSED_LIKE]
        if infra_ids:
            sql += " AND infra_id IN (" + ",".join(["%s"] * len(infra_ids)) + ")"
            params += list(infra_ids)
        return sql, params

    @staticmethod
    def build_accept(utt_ids: Sequence[int], requested_by: str, infra_ids: Sequence[str] = ()) -> tuple[str, list[Any]]:
        """채택 요청 UPDATE 문과 파라미터 — WHERE 는 `utt_id IN (…) AND <정본 ACCEPTABLE_SQL>` (+ 소스 인프라 범위). 정본이 없거나 자리표시자 수가 파라미터 수와 다르면 AcceptUnavailable.

        파라미터 순서: 상태 값 · 요청자 · utt_id 들 · 정본 파라미터(그대로) · 인프라. 정본 SQL 은 한 글자도 고치지 않고 괄호 안에 넣어 `) AND (<정본>)` 로 붙인다(정본에 괄호 없는 최상위 OR 가 있어도 utt_id·인프라 조건과 섞이지 않는다).
        """
        c = accept_canon()
        if c is None:
            raise AcceptUnavailable("채택 정본(lib.failures 의 ACCEPT_REQUESTED·ACCEPTABLE_SQL·acceptable_params)이 없거나 자리표시자 수와 파라미터 수가 맞지 않는다")
        ids = validate_utt_ids(list(utt_ids))
        cp = list(c.params())
        sql = _UPDATE_ACCEPT_HEAD + ",".join(["%s"] * len(ids)) + ") AND (" + c.sql + ")"
        params: list[Any] = [c.state, requested_by[:MAX_NAME], *ids, *cp]
        if infra_ids:
            sql += " AND infra_id IN (" + ",".join(["%s"] * len(infra_ids)) + ")"
            params += list(infra_ids)
        return sql, params

    def _execute(self, sql: str, params: Sequence[Any]) -> int:
        """연결 하나 + UPDATE 한 문장 + 닫기. 반환: 바뀐 행 수."""
        self.sql_log.append(sql)
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                return int(cur.rowcount)
        finally:
            try:
                conn.close()
            except Exception:  # noqa: BLE001 - 닫기 실패가 요청 결과를 바꾸지 않는다
                log.debug("재시도 연결 닫기 실패", exc_info=True)

    def request(self, utt_ids: Sequence[int], requested_by: str, infra_ids: Sequence[str] = ()) -> int:
        """utt_ids 중 retry_state 가 none·failed_again 인 행을 requested 로 바꾼다. 반환: 실제로 바뀐 행 수.

        Raises: RetryRequestError(값 오류) · pymysql.MySQLError(연결·권한·SQL 오류 — 메시지에 비밀번호는 없다).
        """
        sql, params = self.build_update(utt_ids, requested_by, infra_ids)
        return self._execute(sql, params)

    def accept(self, utt_ids: Sequence[int], requested_by: str, infra_ids: Sequence[str] = ()) -> int:
        """utt_ids 중 정본 ACCEPTABLE_SQL 에 맞는 행을 accept_requested 로 바꾼다(채택 요청 — 실제 채택은 planner). 반환: 실제로 바뀐 행 수.

        Raises: RetryRequestError(값 오류) · AcceptUnavailable(정본 없음·불일치) · pymysql.MySQLError(연결·권한·SQL 오류 — 스키마 v7 이전이면 ENUM 에 값이 없어 오류).
        """
        sql, params = self.build_accept(utt_ids, requested_by, infra_ids)
        return self._execute(sql, params)

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> RetryWriter | None:
        """DB_RETRY_* 5키가 다 있을 때만 만든다(없으면 None = 기능 꺼짐)."""
        creds = retry_creds_from_env(environ)
        return cls(creds) if creds else None
