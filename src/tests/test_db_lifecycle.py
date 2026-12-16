"""db 재시도 규칙(KPI-DB-08)·lifecycle(GracefulStop·Heartbeat) 단위 테스트 — DB 불필요."""

from __future__ import annotations

import os
import signal
import threading
import time

import pymysql
import pytest

from lib.config import DbCreds
from lib.db import Db, is_connection_error, split_sql
from lib.errors import DBUnavailable
from lib.lifecycle import GracefulStop, Heartbeat


class FakeCursor:
    """최소 커서."""

    def __init__(self, conn):
        self.conn = conn

    def execute(self, sql, args=None):
        self.conn.executed.append(sql)

    def fetchone(self):
        return {"got": 1, "mine": 1}

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeConn:
    """최소 커넥션."""

    def __init__(self, fail_ping=False):
        self.executed: list[str] = []
        self.commits = 0
        self.rollbacks = 0
        self.closed = False
        self.fail_ping = fail_ping

    def ping(self, reconnect=False):
        if self.fail_ping:
            raise pymysql.err.OperationalError(2006, "gone")

    def begin(self):
        pass

    def cursor(self):
        return FakeCursor(self)

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1

    def close(self):
        self.closed = True

    def autocommit(self, v):
        pass


CREDS = DbCreds("h", 1, "u", "p", "d")


def make_db(**kw):
    """FakeConn 팩토리 Db."""
    conns: list[FakeConn] = []

    def connect():
        c = FakeConn()
        conns.append(c)
        return c

    return Db(CREDS, 2, connect=connect, **kw), conns


def test_retry_only_connection_errors(monkeypatch):
    """KPI-DB-08: 연결 오류(2006·2013·2003·InterfaceError)·데드락만 재시도, 그 외 즉시 전파, 소진 → DBUnavailable."""
    monkeypatch.setattr("lib.db.time.sleep", lambda s: None)
    db, conns = make_db(retry_max_sec=60)
    calls = []

    def flaky(cur):
        calls.append(1)
        if len(calls) < 3:
            raise pymysql.err.OperationalError(2013 if len(calls) == 1 else 1213, "lost / deadlock")
        return "ok"

    assert db.call_with_retry(flaky) == "ok" and len(calls) == 3
    calls.clear()

    def syntax(cur):
        calls.append(1)
        raise pymysql.err.ProgrammingError(1064, "syntax")

    with pytest.raises(pymysql.err.ProgrammingError):
        db.call_with_retry(syntax)
    assert len(calls) == 1
    with pytest.raises(ValueError):
        db.call_with_retry(lambda cur: (_ for _ in ()).throw(ValueError("app")))
    db2, _ = make_db(retry_max_sec=0)
    with pytest.raises(DBUnavailable):
        db2.call_with_retry(lambda cur: (_ for _ in ()).throw(pymysql.err.InterfaceError("closed")))
    assert is_connection_error(pymysql.err.OperationalError(2003, "x"))
    assert not is_connection_error(pymysql.err.OperationalError(1213, "x"))
    assert not is_connection_error(ValueError())


def test_tx_commit_rollback_and_pool():
    """tx: 정상 COMMIT, 앱 예외 ROLLBACK 후 재사용, 연결 오류 커넥션은 폐기, 풀 상한."""
    db, conns = make_db()
    with db.tx() as cur:
        cur.execute("SELECT 1")
    assert conns[0].commits == 1
    with pytest.raises(KeyError), db.tx():
        raise KeyError("x")
    assert conns[0].rollbacks == 1 and len(conns) == 1  # 재사용
    with pytest.raises(pymysql.err.OperationalError), db.tx():
        raise pymysql.err.OperationalError(2006, "gone")
    assert conns[0].closed
    # 동시 3개 → 풀 상한 2, 초과분은 닫힘
    gens = [db.tx() for _ in range(3)]
    for g in gens:
        g.__enter__()
    for g in gens:
        g.__exit__(None, None, None)
    assert db._pool.qsize() == 2
    # 끊긴 풀 커넥션은 버리고 새로
    c = db._pool.get_nowait()
    c.fail_ping = True
    db._pool.put(c)
    n_before = len(conns)
    with db.tx():
        pass
    assert c.closed and len(conns) == n_before + 1
    assert db.advisory_lock("n") and db.lock_held("n")
    db.close()
    assert db.lock_held("n") is False


def test_split_sql_strips_comments():
    """주석 제거·빈 문장 제거."""
    assert split_sql("-- a;\nCREATE TABLE t (a INT); -- b\nUSE x;\n\n;INSERT IGNORE INTO t VALUES (1);") == \
        ["CREATE TABLE t (a INT)", "INSERT IGNORE INTO t VALUES (1)"]


def test_advisory_lock_connection_errors_become_db_unavailable(monkeypatch):
    """BM-06: 잠금 커넥션 연결 오류는 재시도 후 DBUnavailable(원시 pymysql 예외가 새지 않는다), 그 외는 그대로."""
    monkeypatch.setattr("lib.db.time.sleep", lambda s: None)

    def refuse():
        raise pymysql.err.OperationalError(2003, "refused")

    db = Db(CREDS, 1, retry_max_sec=0.5, connect=refuse)
    with pytest.raises(DBUnavailable):
        db.advisory_lock("n")

    def boom():
        raise ValueError("app")

    with pytest.raises(ValueError):
        Db(CREDS, 1, connect=boom).advisory_lock("n")


def test_graceful_stop_signals():
    """SIGTERM 1회: stop, 2회: hard. uninstall 로 복원."""
    prev = signal.getsignal(signal.SIGTERM)
    g = GracefulStop()
    g.install()
    try:
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(0.05)
        assert g.stop_event.is_set() and not g.hard_event.is_set() and g.reason == "sigterm"
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(0.05)
        assert g.hard_event.is_set()
    finally:
        g.uninstall()
    assert signal.getsignal(signal.SIGTERM) == prev


def test_heartbeat_survives_failures():
    """heartbeat 실패는 로그만 — 타이머가 멈추지 않는다."""
    n = {"i": 0}
    done = threading.Event()

    def beat():
        n["i"] += 1
        if n["i"] % 2:
            raise RuntimeError("db down")
        if n["i"] >= 6:
            done.set()

    hb = Heartbeat(beat, 0.01)
    hb.start()
    assert done.wait(3)
    hb.stop()
    assert hb.failures >= 3 and hb.beats >= 3
