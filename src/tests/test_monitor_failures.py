'실패 탭 + 재시도 통합 테스트'

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pymysql
import pytest

from lib import monitor_failures as mf
from lib import monitor_queries as mq
from lib.config import DbCreds
from lib.db import Db
from lib.monitor_retry import RetryWriter, retry_creds_from_env
from tests import monitorkit as kit
from tests.conftest import PROJECT
from tests.dbkit import create_database, drop_database, reset, server_creds
from workflows import monitor_app

URL = "/api/monitoring/failures"
RETRY_URL = "/api/monitoring/retry"


# ---------------------------------------------------------------- 픽스처


@pytest.fixture(scope="module")
def fdb():
    """utt_failures 를 가진 전용 임시 DB (모듈 공용). DB_TEST_* 없으면 skip."""
    if server_creds() is None:
        pytest.skip("DB_TEST_HOST 미설정 — 통합 테스트는 src/tests/run_with_mysql.sh 로 실행")
    db, creds = create_database()
    kit.create_failures_table(db)
    yield db, creds
    drop_database(db, creds)


@pytest.fixture(scope="module")
def accounts(fdb):
    """실제 계정 둘: 읽기 전용(SELECT 만) · 재시도(utt_failures 의 retry_state·requested_at·requested_by UPDATE + 그 표 SELECT 만)."""
    db, creds = fdb
    tag = creds.database[-8:]
    ro_u, rt_u = f"mon_ro_{tag}", f"mon_retry_{tag}"
    ro_pw, rt_pw = f"RoPw-{tag}-x", f"RtPw-{tag}-S3cr3t"
    admin = Db(replace(creds, database="mysql"), 1, 5)
    q = creds.database

    def ex(sql: str) -> None:
        admin.call_with_retry(lambda cur: cur.execute(sql))

    ex(f"CREATE USER '{ro_u}'@'%' IDENTIFIED BY '{ro_pw}'")
    ex(f"GRANT SELECT ON `{q}`.* TO '{ro_u}'@'%'")
    # 재시도 계정은 **원본 schema/grants_synth_mon_retry.sql 의 문장 그대로** 만든다(자리표시자 <DB_NAME>·<PASSWORD> 와 계정 이름만 바꿔서) —
    # 시험이 따로 쓴 권한이 아니라 관리자가 실제로 실행할 권한으로 UPDATE 의 WHERE(retry_utt_id·error 읽기)까지 통과하는지 본다.
    from lib.db import split_sql
    grants = (PROJECT / "schema" / "grants_synth_mon_retry.sql").read_text(encoding="utf-8")
    assert "synth_mon_retry" in grants and "<DB_NAME>" in grants and "<PASSWORD>" in grants
    for stmt in split_sql(grants.replace("<DB_NAME>", q).replace("<PASSWORD>", rt_pw).replace("synth_mon_retry", rt_u)):
        ex(stmt)
    yield SimpleNamespace(ro=replace(creds, user=ro_u, password=ro_pw), retry=replace(creds, user=rt_u, password=rt_pw),
                          retry_user=rt_u, retry_password=rt_pw, ro_password=ro_pw, admin=admin)
    ex(f"DROP USER IF EXISTS '{ro_u}'@'%'")
    ex(f"DROP USER IF EXISTS '{rt_u}'@'%'")
    admin.close()


@dataclass
class FEnv:
    """한 시험의 앱·소스·재시도 도구."""

    app: Any
    client: Any
    src: monitor_app.Source
    db: Db
    creds: DbCreds
    accounts: Any
    writer: RetryWriter | None
    tmp: Path

    def get(self, status: int = 200, **params: Any) -> Any:
        """GET /failures → JSON."""
        r = self.client.get(URL, query_string=params)
        assert r.status_code == status, (params, r.status_code, r.get_data(as_text=True)[:300])
        return r.get_json()

    def post(self, body: Any, status: int = 200, **kw: Any) -> Any:
        """POST /retry (JSON) → JSON."""
        r = self.client.post(RETRY_URL, json=body, **kw)
        assert r.status_code == status, (body, r.status_code, r.get_data(as_text=True)[:300])
        return r.get_json()

    def rows(self) -> dict[int, dict[str, Any]]:
        """utt_failures 현재 상태 (관리자 연결)."""
        got = self.db.call_with_retry(lambda cur: (cur.execute(
            "SELECT utt_id, retry_state, requested_at, requested_by, retry_utt_id, error FROM utt_failures"), cur.fetchall())[1])
        return {int(r["utt_id"]): r for r in got}


def _make(fdb, accounts, tmp_path, writer: RetryWriter | None | str = "real", infra_ids: tuple = (kit.INFRA,),
          name: str = "test") -> FEnv:
    db, creds = fdb
    reset(db)
    db.call_with_retry(lambda cur: cur.execute("DELETE FROM utt_failures"))
    storage = tmp_path / "storage"
    kit.seed_all(db, storage)
    kit.seed_failures(db)
    w = RetryWriter(accounts.retry) if writer == "real" else writer
    src = kit.make_source(accounts.ro, name=name, infra_ids=infra_ids, audio_root=str(storage))
    app = kit.make_app(kit.make_cfg(), [src], ref_roots=[storage], retry=w)
    return FEnv(app, app.test_client(), src, db, creds, accounts, w, tmp_path)


@pytest.fixture
def fenv(fdb, accounts, tmp_path):
    """시드된 DB + 읽기 전용 계정 소스 + 재시도 계정(켜짐)."""
    e = _make(fdb, accounts, tmp_path)
    yield e
    e.src.mdb.db.close()


@pytest.fixture
def fenv_off(fdb, accounts, tmp_path):
    """같은 DB, 재시도 기능 꺼짐(DB_RETRY_* 없음 → retry=None)."""
    e = _make(fdb, accounts, tmp_path, writer=None)
    yield e
    e.src.mdb.db.close()


# ---------------------------------------------------------------- 목록·필터·분류별 건수


def test_failures_list_fields_text_and_order(fenv):
    """최신순 · 문장은 utterances 에서(PK 점조회) · 열이 계약대로 · 재시도 가능 여부(none·failed_again 만) · 다른 인프라 행은 안 보인다."""
    d = fenv.get()
    assert d["has_table"] is True and d["retry_enabled"] is True and d["retry_configured"] is True and d["errors"] == []
    assert d["total"] == 6 and d["total_all"] == 6 and 9999 not in [i["utt_id"] for i in d["items"]]     # 기본 보기: done(3005)은 숨김
    assert [i["utt_id"] for i in d["items"]] == kit.FAIL_VISIBLE
    first = d["items"][0]
    assert first["text"] == "실패한 문장" and first["error"] == "boom" and first["error_kind"] == "server_error"
    assert (first["speaker_id"], first["batch_id"], first["node"], first["gpu"], first["worker_id"]) == ("spk_a", 100, "node-a", "0", "w1")
    assert (first["est_sec"], first["n_syllables"], first["token_cap"]) == (2.5, 12, 300)
    assert first["failed_at"] and first["source"] == "test" and first["retry_state"] == "none"
    assert {i["utt_id"] for i in d["items"] if i["can_retry"]} == kit.FAIL_RETRYABLE
    assert d["nodes"] == ["node-a", "node-b"]


def test_failures_kind_counts_and_filters(fenv):
    """분류별 건수 · 분류/노드/재시도 상태/기간 필터와 조합. 분류별 건수는 분류 필터를 뺀 나머지 필터 기준."""
    d = fenv.get()
    assert d["kinds"] == [{"kind": "empty_audio", "n": 2}, {"kind": "server_error", "n": 2}, {"kind": "other", "n": 1},
                          {"kind": "timeout", "n": 1}]                                           # 숨긴 done(sample_rate)은 세지 않는다
    ids = lambda **p: [i["utt_id"] for i in fenv.get(**p)["items"]]  # noqa: E731
    assert ids(kind="empty_audio") == [3001, 3002]
    assert ids(node="node-a") == [1005, 3001, 3004]
    assert ids(retry_state="none") == [1005, 3001, 3006]
    assert ids(retry_state="done") == [] and ids(retry_state="done", all=1) == [3005] and ids(retry_state="failed_again") == [3004]
    assert ids(period="today") == [1005, 3001, 3002]
    assert ids(period="7d") == [1005, 3001, 3002, 3003]
    assert ids(period="all") == kit.FAIL_VISIBLE and ids(all=1) == kit.FAIL_ORDER
    assert ids(kind="server_error", period="7d") == [1005] and ids(kind="server_error", node="node-b") == [3006]
    t = fenv.get(period="today", kind="empty_audio")
    assert t["total"] == 2 and t["total_all"] == 6
    assert t["kinds"] == [{"kind": "empty_audio", "n": 2}, {"kind": "server_error", "n": 1}]      # 분류 필터를 뺀 오늘 분포
    assert fenv.get(kind="nope")["items"] == [] and fenv.get(kind="nope")["total"] == 0
    for bad in ({"retry_state": "weird"}, {"view_state": "done"}, {"period": "month"}, {"limit": "0"}, {"limit": "101"}, {"offset": "-1"}, {"offset": "x"}):
        assert "error" in fenv.get(400, **bad)


def test_failures_paging(fenv):
    """offset/limit 으로 쪽 나누기 — 합계는 그대로, 쪽마다 최신순 이어짐."""
    p1, p2, p3 = fenv.get(limit=2, offset=0), fenv.get(limit=2, offset=2), fenv.get(limit=2, offset=4)
    v = kit.FAIL_VISIBLE
    assert [i["utt_id"] for i in p1["items"]] == v[:2] and [i["utt_id"] for i in p2["items"]] == v[2:4]
    assert [i["utt_id"] for i in p3["items"]] == v[4:] and p1["total"] == p2["total"] == p3["total"] == 6
    assert fenv.get(limit=2, offset=6)["items"] == []


def test_failures_done_row_links_the_new_utterance_audio(fenv):
    """재시도 성공(done) 행은 기본 보기에서 숨기지만(all=1 로 보면) 새 발화의 음성 주소(기존 /audio 경로)와 길이를 단다(API 필드는 유지). 아닌 행은 retry=None."""
    assert 3005 not in [i["utt_id"] for i in fenv.get()["items"]]
    items = {i["utt_id"]: i for i in fenv.get(all=1)["items"]}
    r = items[3005]["retry"]
    assert items[3005]["retry_utt_id"] == 1001 and r["utt_id"] == 1001 and r["duration_sec"] == pytest.approx(2.0)
    assert r["audio_url"] == "/audio/test/spk_a/100/1001.flac"
    assert fenv.client.get(r["audio_url"]).status_code == 200
    assert all(items[u]["retry"] is None for u in items if u != 3005)


def test_failures_text_and_error_are_returned_raw_for_the_page_to_escape(fenv):
    """DB 글은 가공 없이 JSON 으로 나간다(escape 는 화면의 esc() 몫 — harness 가 점검). 스크립트 모양 글도 그대로 보존."""
    items = {i["utt_id"]: i for i in fenv.get()["items"]}
    assert items[3004]["text"] == "<img src=x onerror=alert(1)>" and items[3004]["error"] == "<script>alert(1)</script>"


# ---------------------------------------------------------------- 처리할 일 목록(기본 보기) — 숨김 · 세 상태(+재시도 불가) · N회째


def _ids(d: Any) -> list[int]:
    return [i["utt_id"] for i in d["items"]]


def test_default_view_hides_done_and_superseded_failed_again(fenv):
    """숨김 2종: retry_state='done' · 이어진 행(retry_utt_id 가 표에 있음)이 있는 failed_again. 순환(5001↔5002)도 둘 다 숨고 멈추지 않는다.
    건수(total·total_all)·분류별 건수는 같은 기본 보기 기준이고, all=1 이면 숨긴 행까지 보인다(view_state='hidden')."""
    kit.seed_chains(fenv.db)
    d = fenv.get(limit=100)
    shown = set(_ids(d))
    assert not (kit.CHAIN_HIDDEN | {3005}) & shown
    assert shown == set(kit.FAIL_VISIBLE) | set(kit.CHAIN_VISIBLE)
    assert d["total"] == d["total_all"] == len(shown) == 10
    assert sum(k["n"] for k in d["kinds"]) == 10 and {k["kind"]: k["n"] for k in d["kinds"]}["other"] == 1 + len(kit.CHAIN_VISIBLE)     # 3004 + 사슬 4 (sample_rate 3005 는 숨김)
    everything = fenv.get(limit=100, all=1)
    assert everything["total"] == 10 + len(kit.CHAIN_HIDDEN) + 1 and {i["utt_id"]: i["view_state"] for i in everything["items"]}[4001] == "hidden"
    assert {i["view_state"] for i in d["items"]} <= {"need", "running", "failed", "refused"}              # 기본 보기에는 hidden 이 없다


def test_default_view_states_attempt_and_buttons(fenv):
    """세 상태(+재시도 불가): need = none 이고 재시도로 생긴 행이 아님 · running = requested·queued · failed = 재시도로 생긴 none 행 또는 이어진 행 없는 failed_again ·
    refused = 「재시도 불가: 」로 닫힌 failed_again. failed 는 retry_utt_id 사슬을 거슬러 센 N회째. 버튼: need·failed 만 누를 수 있다."""
    kit.seed_chains(fenv.db)
    by = {i["utt_id"]: i for i in fenv.get(limit=100)["items"]}
    g = lambda u: (by[u]["view_state"], by[u]["attempt"], by[u]["retries"])  # noqa: E731    (화면 분류, 사슬 위치, 재시도한 횟수)
    assert [g(u) for u in (1005, 3001, 3006)] == [("need", 1, 0)] * 3
    assert [g(u) for u in (3002, 3003)] == [("running", 1, 0)] * 2                                          # requested · queued — 아직 재시도 결과가 없다
    assert g(3004) == ("failed", 1, 1)                                                                       # 이어진 행 없는 failed_again: 그 행까지 한 재시도 = 위치 = 1
    assert g(4002) == ("failed", 2, 1) and g(4103) == ("failed", 3, 2)                                       # 재시도로 생긴 새 실패: 위치 − 1 (첫 재시도 실패 = 1회째)
    assert g(4202) == ("running", 2, 1) and g(3007) == ("refused", 1, 1)
    assert by[3007]["view_state"] == "refused" and by[3007]["refuse_reason"] == "화자 spk_x 비활성"
    assert all(i["refuse_reason"] is None for u, i in by.items() if u != 3007)
    assert {u for u, i in by.items() if i["can_retry"]} == {1005, 3001, 3006, 3004, 4002, 4103}              # need·failed 만
    assert not any(by[u]["can_retry"] for u in (3002, 3003, 4202, 3007))                                   # 재시도 중·재시도 불가는 끔
    # 서버 조건도 같다: 재시도로 생긴 행(4002, none)만 받고, 재시도 중(4202)·재시도 불가(3007)는 건너뛴다
    assert fenv.post({"utt_ids": [4002, 4202, 3007]})["changed"] == 1
    assert fenv.rows()[4002]["retry_state"] == "requested" and fenv.rows()[4202]["retry_state"] == "requested" and fenv.rows()[3007]["retry_state"] == "failed_again"


def test_default_view_filters_counts_and_paging(fenv):
    """재시도 상태 필터(view_state)와 분류·기간 조합, 쪽 나누기·건수가 기본 보기 기준으로 맞는다."""
    kit.seed_chains(fenv.db)
    q = lambda **p: fenv.get(limit=100, **p)  # noqa: E731
    assert set(_ids(q(view_state="need"))) == {1005, 3001, 3006}
    assert set(_ids(q(view_state="running"))) == {3002, 3003, 4202}
    assert set(_ids(q(view_state="failed"))) == {3004, 4002, 4103}
    assert _ids(q(view_state="refused")) == [3007]
    r = q(view_state="need")
    assert r["total"] == 3 and r["total_all"] == 10 and [k["n"] for k in r["kinds"]] == [2, 1]              # 분류별 건수도 필터 안의 분포
    assert set(_ids(q(view_state="failed", kind="other"))) == {3004, 4002, 4103} and q(view_state="failed", kind="timeout")["total"] == 0
    assert set(_ids(q(view_state="need", period="today"))) == {1005, 3001}
    pages = [_ids(fenv.get(limit=4, offset=o)) for o in (0, 4, 8, 12)]
    assert [len(p) for p in pages] == [4, 4, 2, 0] and len(set(sum(pages, []))) == 10
    assert all(fenv.get(limit=4, offset=o)["total"] == 10 for o in (0, 4, 8))
    assert fenv.get(view_state="need", retry_state="requested")["items"] == []                              # DB 상태 필터와 겹쳐도 동작(감사용)


def test_default_view_reads_only_utt_failures_light_columns_and_never_scans_utterances(fenv):
    """숨김·분류·N회째 계산은 utt_failures 만 읽는다. utterances 는 문장·읽은 말 때문에 쪽 안의 PK 점조회로만(가드 꼴)."""
    kit.seed_chains(fenv.db)
    fenv.src.mdb.sql_log.clear()
    fenv.get(limit=100)
    utt = [s for s in fenv.src.mdb.sql_log if re.search(r"\butterances\b", s, re.I)]
    assert utt and all(re.fullmatch(r"SELECT [\w, ]+ FROM utterances WHERE utt_id IN \(%s(,%s)*\)", s) for s in utt)
    assert not [s for s in fenv.src.mdb.sql_log if re.match(r"\s*(INSERT|UPDATE|DELETE)", s, re.I)]


def test_failures_pron_shown_only_when_different_and_v4_has_no_error(fenv):
    """실패 탭 「읽은 말」: pron 이 문장과 다르면 값(HTML 모양 글도 가공 없이), NULL·같음이면 None. pron 열이 없는 v4 에서는 오류 없이 None.
    utterances 쿼리는 계속 PK 점조회 꼴이다."""
    fenv.src.mdb.sql_log.clear()
    items = {i["utt_id"]: i for i in fenv.get()["items"]}
    assert items[3001]["pron"] == "빈 소리가 난 문장입니다 (읽은 말)" and items[3004]["pron"] == "<b>발음</b> & 'x'"
    assert items[3002]["pron"] is None and items[1005]["pron"] is None and items[3006]["pron"] is None        # 같음·NULL → 숨김
    utt = [s for s in fenv.src.mdb.sql_log if re.search(r"\butterances\b", s, re.I)]
    assert utt and all(re.fullmatch(r"SELECT [\w, ]+, pron FROM utterances WHERE utt_id IN \(%s(,%s)*\)", s) for s in utt)
    assert all(mq._UTT_IN_RE.fullmatch(s) for s in utt)
    fenv.db.call_with_retry(lambda cur: cur.execute("ALTER TABLE utterances DROP COLUMN pron"))
    try:
        fenv.src.mdb._cache.clear()
        fenv.src.mdb.sql_log.clear()
        old = {i["utt_id"]: i for i in fenv.get()["items"]}
        assert len(old) == 6 and all(i["pron"] is None for i in old.values()) and old[3001]["text"] == "빈 소리가 난 문장입니다."
        assert [i["utt_id"] for i in old.values()] == kit.FAIL_VISIBLE
        assert not [s for s in fenv.src.mdb.sql_log if "pron" in s.lower() and "information_schema" not in s.lower()]
    finally:
        fenv.db.call_with_retry(lambda cur: cur.execute("ALTER TABLE utterances ADD COLUMN pron TEXT NULL"))
        fenv.src.mdb._cache.clear()


def test_monitorkit_uses_the_original_schema_table(fenv):
    """시험 표는 시험용 DDL 이 아니라 원본 schema(v5)의 utt_failures 다: est_sec·n_syllables 는 NOT NULL 이고 4개 인덱스·열 구성이 schema 와 같다."""
    cols = {r["COLUMN_NAME"]: r["IS_NULLABLE"] for r in fenv.db.call_with_retry(lambda cur: (cur.execute(
        "SELECT COLUMN_NAME, IS_NULLABLE FROM information_schema.COLUMNS WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='utt_failures'"), cur.fetchall())[1])}
    assert cols["est_sec"] == "NO" and cols["n_syllables"] == "NO" and cols["token_cap"] == "YES" and "text" not in cols
    assert cols["audio_path"] == "YES" and kit.has_audio_path_column(fenv.db)                    # v6: 원본 schema 에 audio_path 가 있다 → monitorkit.ensure_audio_path_column 은 ALTER 를 건너뛴다
    assert not hasattr(kit, "FAILURES_DDL")


def test_failures_text_missing_when_utterance_is_gone(fenv):
    """문장 원문이 지워진 행(정리된 발화)도 목록에는 나오고 text 만 None."""
    fenv.db.call_with_retry(lambda cur: cur.execute("DELETE FROM utterances WHERE utt_id=3006"))
    items = {i["utt_id"]: i for i in fenv.get()["items"]}
    assert items[3006]["text"] is None and items[3001]["text"]


def test_failures_v4_without_table_is_a_notice_not_an_error(fenv):
    """표가 없는 DB(스키마 v4 이하): 200 + has_table=False, 목록·건수 비어 있고 재시도는 켜져 있어도 꺼진 것으로 보인다. POST 는 409."""
    fenv.db.call_with_retry(lambda cur: cur.execute("DROP TABLE utt_failures"))
    try:
        fenv.src.mdb._cache.clear()
        d = fenv.get()
        assert d["has_table"] is False and d["retry_enabled"] is False and d["retry_configured"] is True
        assert d["items"] == [] and d["total"] == 0 and d["kinds"] == [] and d["errors"] == []
        assert "표가 없" in fenv.post({"utt_ids": [1005]}, 409)["error"]
    finally:
        kit.create_failures_table(fenv.db)                    # 다음 시험을 위해 복원
        kit.seed_failures(fenv.db)
        fenv.src.mdb._cache.clear()


def test_failures_table_with_missing_required_columns_counts_as_no_table(fenv):
    """화면에 꼭 필요한 열(utt_id·failed_at·retry_state·error_kind)이 없으면 오류가 아니라 「표 없음」 안내로 다룬다."""
    fenv.db.call_with_retry(lambda cur: cur.execute("ALTER TABLE utt_failures DROP COLUMN error_kind"))
    try:
        fenv.src.mdb._cache.clear()
        assert fenv.get()["has_table"] is False
    finally:
        kit.create_failures_table(fenv.db)
        kit.seed_failures(fenv.db)
        fenv.src.mdb._cache.clear()


def test_failures_with_text_column_prefers_it_and_still_reads_utterances_only_by_pk(fenv):
    """utt_failures 에 text 열이 생기면 문장은 그것을 쓴다(utterances 의 문장이 아니라). utterances 는 읽은 말(pron)·재시도 음성 때문에 PK 점조회로만 읽는다."""
    fenv.db.call_with_retry(lambda cur: (cur.execute("ALTER TABLE utt_failures ADD COLUMN text TEXT NULL"),
                                         cur.execute("UPDATE utt_failures SET text=CONCAT('복사본 ', utt_id)")))
    try:
        fenv.src.mdb._cache.clear()
        fenv.src.mdb.sql_log.clear()
        items = {i["utt_id"]: i for i in fenv.get(retry_state="none")["items"]}
        assert items[1005]["text"] == "복사본 1005"
        utt = [s for s in fenv.src.mdb.sql_log if re.search(r"\butterances\b", s, re.I)]
        assert all(re.fullmatch(r"SELECT [\w, ]+ FROM utterances WHERE utt_id IN \(%s(,%s)*\)", s) for s in utt)
    finally:
        kit.create_failures_table(fenv.db)
        kit.seed_failures(fenv.db)
        fenv.src.mdb._cache.clear()


# ---------------------------------------------------------------- utterances 는 PK 점조회만 (R5)


def test_failures_read_utterances_only_by_pk_point_lookup(fenv):
    """실패 탭이 보낸 utterances 쿼리는 전부 `utt_id IN (%s,…)` 점조회(≤ 200개) — 범위(BETWEEN)·집계·정렬·JOIN 이 없고 실행 계획은 PK."""
    log = fenv.src.mdb.sql_log
    log.clear()
    fenv.get(limit=100)
    fenv.get(all=1)
    utt = [s for s in log if re.search(r"\butterances\b", s, re.I)]
    assert utt and all(re.fullmatch(r"SELECT [\w, ]+ FROM utterances WHERE utt_id IN \(%s(,%s)*\)", s) for s in utt)
    assert all(s.count("%s") <= mq.UTT_IN_MAX for s in utt)
    assert not [s for s in utt if re.search(r"\b(BETWEEN|COUNT|SUM|AVG|GROUP BY|ORDER|JOIN|SELECT\s+\*)", s, re.I)]
    sql = "EXPLAIN SELECT utt_id, text, filepath FROM utterances WHERE utt_id IN (1001,1005,3001,3002)"
    plan = fenv.db.call_with_retry(lambda cur: (cur.execute(sql), cur.fetchall())[1])
    assert plan[0]["type"] == "range" and plan[0]["key"] == "PRIMARY"


def test_guard_rejects_range_and_aggregate_utterance_reads(fenv):
    """MonitorDb 가드: IN 점조회 모양이 아니거나 200개를 넘으면 실행 전에 거부한다(utt_failures 쪽 쿼리는 허용)."""
    m = fenv.src.mdb
    ok = "SELECT utt_id, text FROM utterances WHERE utt_id IN (%s,%s)"
    assert len(m.rows(ok, [1001, 1002])) == 2
    union_in = "SELECT text FROM utterances UNION ALL SELECT text FROM utterances WHERE utt_id IN (%s)"
    for bad in (union_in, "SELECT utt_id FROM utterances WHERE utt_id IN (%s) UNION SELECT utt_id FROM utterances",
                "SELECT text FROM utterances GROUP BY text UNION SELECT text FROM utterances WHERE utt_id IN (%s)",
                "SELECT a.utt_id FROM utterances a, utterances b WHERE a.utt_id IN (%s)", "SELECT utt_id FROM utterances NATURAL JOIN batches WHERE utt_id IN (%s)",
                "SELECT DISTINCT text FROM utterances WHERE utt_id IN (%s)", "SELECT COUNT(*) AS n FROM utterances WHERE utt_id IN (%s,%s)",
                "SELECT utt_id FROM utterances WHERE utt_id IN (%s,%s) ORDER BY RAND()",
                "SELECT utt_id FROM utterances WHERE utt_id IN (%s,%s) AND status='failed'",
                "SELECT * FROM utterances WHERE utt_id IN (%s,%s)",
                "SELECT utt_id FROM utterances WHERE utt_id IN (SELECT utt_id FROM utt_failures)",
                "SELECT utt_id FROM utterances WHERE utt_id IN (1,2)",
                "SELECT u.utt_id FROM utt_failures f JOIN utterances u ON u.utt_id=f.utt_id WHERE f.utt_id IN (%s)",
                "SELECT utt_id FROM utterances WHERE speaker_id IN (%s,%s)",
                "SELECT utt_id FROM utterances WHERE utt_id IN (" + ",".join(["%s"] * (mq.UTT_IN_MAX + 1)) + ")"):
        with pytest.raises(mq.UtteranceScanError):
            m.rows(bad, [1] * bad.count("%s"))
    assert m.rows("SELECT utt_id FROM utterances WHERE utt_id IN (" + ",".join(["%s"] * mq.UTT_IN_MAX) + ")", list(range(1, mq.UTT_IN_MAX + 1))) is not None
    assert m.rows("SELECT COUNT(*) AS n FROM utt_failures")[0]["n"] == 8


# ---------------------------------------------------------------- 재시도 쓰기


def test_retry_updates_only_none_and_failed_again(fenv):
    """계약 §3-1: none·failed_again 만 requested 로 — requested·queued·done 은 그대로. 요청자·시각이 채워지고 다른 행·열은 안 바뀐다."""
    before = fenv.rows()
    ids = [1005, 3001, 3002, 3003, 3004, 3005, 3006, 123456789]            # 마지막은 없는 번호
    res = fenv.post({"utt_ids": ids, "requested_by": "홍길동"})
    assert res == {"changed": 4, "asked": 8, "requested_by": "홍길동", "source": "test"}
    after = fenv.rows()
    for uid in kit.FAIL_RETRYABLE:
        assert after[uid]["retry_state"] == "requested" and after[uid]["requested_by"] == "홍길동" and after[uid]["requested_at"] is not None
    for uid in (3002, 3003, 3005):                                         # 이미 requested·queued·done — 안 바뀜
        assert after[uid] == before[uid]
    assert after[9999] == before[9999]                                      # 요청하지 않은 행
    assert all(after[u]["error"] == before[u]["error"] and after[u]["retry_utt_id"] == before[u]["retry_utt_id"] for u in after)
    assert fenv.post({"utt_ids": [1005], "requested_by": "또"})["changed"] == 0     # 같은 문장 두 번째 요청은 건너뜀
    assert fenv.rows()[1005]["requested_by"] == "홍길동"
    assert [i["retry_state"] for i in fenv.get()["items"] if i["utt_id"] == 1005] == ["requested"]
    assert not [i for i in fenv.get()["items"] if i["utt_id"] == 1005 and i["can_retry"]]


def test_retry_after_failed_again_can_be_requested_again(fenv):
    """또 실패(failed_again)한 문장은 다시 요청된다 — 요청 시각·요청자가 새로 쓰인다."""
    assert fenv.post({"utt_ids": [3004], "requested_by": "다시"})["changed"] == 1
    assert fenv.rows()[3004]["retry_state"] == "requested" and fenv.rows()[3004]["requested_by"] == "다시"


def _insert_failure(fenv: Any, utt_id: int, error: str | None, state: str = "none", retry_utt_id: int | None = None) -> None:
    fenv.db.call_with_retry(lambda cur: cur.execute(
        "INSERT INTO utt_failures (utt_id, infra_id, batch_id, speaker_id, text_id, node, gpu, worker_id, error, error_kind, est_sec, n_syllables,"
        " token_cap, failed_at, retry_state, retry_utt_id) VALUES (%s,%s,100,'spk_a',%s,'node-a','0','w1',%s,'other',2.0,5,300,NOW(),%s,%s)",
        (utt_id, kit.INFRA, f"x{utt_id}", error, state, retry_utt_id)))


def test_server_accepts_exactly_the_rows_whose_button_is_on(fenv):
    """화면의 can_retry(재시도 필요·재시도 실패·이어진 행 없는 failed_again)와 서버 UPDATE 조건이 같은 판정이다:
    숨긴 행(이어진 행이 있는 failed_again·done)·재시도 불가·재시도 중은 서버도 0건, 받는 행만 requested 로 바뀐다. 전부 grants 파일 그대로의 계정으로."""
    kit.seed_chains(fenv.db)
    _insert_failure(fenv, 4501, "boom", "failed_again", 99999)        # 이어진 행이 표에서 지워진 failed_again(retry_utt_id 만 남음) — 화면은 단추를 끈다
    _insert_failure(fenv, 4601, None, "none")                           # error 가 NULL 인 재시도 필요 — 서버가 받아야 한다
    _insert_failure(fenv, 4602, "재시도 불가: 화자 비활성", "none")        # none 이어도 접두면 서버가 받지 않는다 — 화면 단추도 꺼야 한다(MR6-01)
    everything = fenv.get(limit=100, all=1)["items"]
    want = {i["utt_id"] for i in everything if i["can_retry"]}
    assert want == {1005, 3001, 3006, 3004, 4002, 4103, 4601}                                             # 재시도 필요 + 재시도 실패(새 행·이어진 행 없는 failed_again) + NULL 오류
    assert {i["utt_id"]: i["view_state"] for i in everything}[4501] == "failed" and 4501 not in want
    before = fenv.rows()
    res = fenv.post({"utt_ids": [i["utt_id"] for i in everything]})
    after = fenv.rows()
    changed = {u for u in after if after[u]["retry_state"] == "requested" and before[u]["retry_state"] != "requested"}
    assert changed == want and res["changed"] == len(want) and res["asked"] == len(everything)
    for u in set(before) - changed:                                                                        # 안 받은 행은 아무 열도 바뀌지 않는다
        assert after[u] == before[u], u
    for u in (4001, 4101, 4102, 4201, 5001, 5002, 4301, 3005, 3007, 3002, 3003, 4202, 4501, 4602):        # 숨김·done·재시도 불가(none+접두 포함)·재시도 중·끊어진 행
        assert u not in changed, u


def test_server_refuses_each_condition_one_by_one(fenv):
    """조건을 하나씩: retry_utt_id 가 있으면 · 사유가 「재시도 불가: 」로 시작하면 · 상태가 none·failed_again 이 아니면 각각 0건. error NULL·접두와 닮았지만 다른 글은 받는다."""
    from lib.failures import REFUSE_PREFIX
    _insert_failure(fenv, 4701, "boom", "failed_again", 4702)           # retry_utt_id 때문에만 막힘
    _insert_failure(fenv, 4702, "boom", "none")
    _insert_failure(fenv, 4703, REFUSE_PREFIX + "화자 비활성 | 원래: boom", "failed_again")    # 접두 때문에만 막힘
    _insert_failure(fenv, 4704, REFUSE_PREFIX + "화자 비활성", "none")                              # none 이어도 접두면 막힘
    _insert_failure(fenv, 4705, "재시도 불가", "failed_again")                                       # 접두(「: 」 포함)가 아님 → 받는다
    _insert_failure(fenv, 4706, "원래: " + REFUSE_PREFIX, "none")                                  # 접두가 앞이 아님 → 받는다
    _insert_failure(fenv, 4707, None, "failed_again")                                                # NULL 오류 → 받는다
    for blocked in (4701, 4703, 4704, 3005, 3002, 3003):
        assert fenv.post({"utt_ids": [blocked]})["changed"] == 0, blocked
        assert fenv.rows()[blocked]["retry_state"] != "requested" or blocked in (3002,), blocked
    for ok in (4702, 4705, 4706, 4707):
        assert fenv.post({"utt_ids": [ok]})["changed"] == 1, ok
        assert fenv.rows()[ok]["retry_state"] == "requested"


@pytest.fixture
def sql_mode_switch(accounts):
    """서버 전역 sql_mode 에 NO_BACKSLASH_ESCAPES 를 켜고 끄는 도구(새로 여는 연결부터 적용 — 재시도 연결은 요청마다 새로 열린다). 시험이 끝나면 원래대로."""
    admin = accounts.admin
    old = admin.call_with_retry(lambda cur: (cur.execute("SELECT @@GLOBAL.sql_mode AS m"), cur.fetchone())[1])["m"]

    def switch(no_backslash: bool) -> str:
        modes = [x for x in old.split(",") if x and x != "NO_BACKSLASH_ESCAPES"] + (["NO_BACKSLASH_ESCAPES"] if no_backslash else [])
        admin.call_with_retry(lambda cur: cur.execute("SET GLOBAL sql_mode=%s", (",".join(modes),)))
        rc = accounts.retry                                                     # 재시도 계정으로 새 연결을 열어 실제 적용 여부를 본다
        conn = pymysql.connect(host=rc.host, port=rc.port, user=rc.user, password=rc.password, database=rc.database)
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT @@SESSION.sql_mode")
                return str(cur.fetchone()[0])
        finally:
            conn.close()

    yield switch
    admin.call_with_retry(lambda cur: cur.execute("SET GLOBAL sql_mode=%s", (old,)))


@pytest.mark.parametrize("prefix", ["a%b_c: ", "w!x: ", "a\\b: ", "p!%q: "])
def test_server_like_pattern_is_escaped_and_passed_as_parameter(fenv, monkeypatch, prefix):
    """접두 안의 % _ ! \\ 는 리터럴이다(ESCAPE '!'): 접두를 바꿔도 그 글만 막고, 와일드카드로 읽으면 닮을 글(aXbYc: …)은 받는다. 패턴은 SQL 문장이 아니라 파라미터다."""
    from lib import monitor_retry
    from lib.failures import like_escape
    monkeypatch.setattr(monitor_retry, "REFUSED_LIKE", like_escape(prefix) + "%")                         # 정본 상수를 접두만 바꿔 대체(이스케이프는 정본 함수)
    similar = prefix.replace("%", "XY").replace("_", "Z").replace("!", "?").replace("\\", "/")           # 와일드카드·이스케이프를 다른 글자로 바꾼 닮은 글
    _insert_failure(fenv, 4801, prefix + "사유", "none")
    _insert_failure(fenv, 4802, similar + "닮은 글", "none")
    _insert_failure(fenv, 4803, prefix.rstrip(": ") + " 콜론 없음", "none")
    assert fenv.post({"utt_ids": [4801]})["changed"] == 0
    assert similar != prefix and fenv.post({"utt_ids": [4802, 4803]})["changed"] == 2
    sql, params = monitor_retry.RetryWriter.build_update([1], "x")
    assert params[-1] == like_escape(prefix) + "%" and "ESCAPE '!'" in sql and prefix not in sql and sql.count("%s") == len(params)


@pytest.mark.parametrize("no_backslash", [False, True])
def test_retry_post_works_with_and_without_no_backslash_escapes(fenv, sql_mode_switch, no_backslash):
    """서버 sql_mode 에 NO_BACKSLASH_ESCAPES 가 있어도 없어도 POST 가 된다(ESCAPE '\\' 였다면 켠 쪽에서 ERROR 1210). 따옴표·백슬래시가 든 요청자 이름도 그대로 저장된다."""
    mode = sql_mode_switch(no_backslash)
    assert ("NO_BACKSLASH_ESCAPES" in mode) is no_backslash, mode
    kit.seed_chains(fenv.db)
    res = fenv.post({"utt_ids": [1005, 3001, 3007, 4001, 4002], "requested_by": "o'neil \\ \"x\""})
    assert res["changed"] == 3 and res["requested_by"] == "o'neil \\ \"x\""                                # 1005·3001·4002 만 — 3007(재시도 불가)·4001(이어진 행)은 안 받음
    rows = fenv.rows()
    assert {u for u in (1005, 3001, 4002) if rows[u]["retry_state"] == "requested"} == {1005, 3001, 4002}
    assert rows[1005]["requested_by"] == "o'neil \\ \"x\"" and rows[3007]["retry_state"] == "failed_again"


def test_screen_and_server_agree_on_every_state_retry_utt_error_combination(fenv):
    """한 조합표로 고정: 상태 5종 × retry_utt_id(없음 · 표에 있는 행 · 지워진 행) × error(NULL · 「재시도 불가: 」 접두 · 콜론 없는 「재시도 불가」 · 그 밖) = 60행.
    DB 에서 읽은 같은 행으로 화면 판정(retryable·can_retry)과 실제 UPDATE 결과(grants 파일 그대로의 계정)가 모든 조합에서 같다."""
    from lib import monitor_failures as mf
    from lib.failures import REFUSE_PREFIX
    states = ("none", "requested", "queued", "done", "failed_again")
    succs = {"none": None, "existing": 9000, "dangling": 99999}
    errors = {"null": None, "prefix": REFUSE_PREFIX + "화자 비활성 | 원래: boom", "nocolon": "재시도 불가", "other": "boom"}
    _insert_failure(fenv, 9000, "boom", "none")                                                           # 「표에 있는 행」 후속 — 자기 자신도 조합표의 한 행이다
    combos: dict[int, tuple[str, str, str]] = {}
    for a, st in enumerate(states):
        for b, sk in enumerate(succs):
            for c, ek in enumerate(errors):
                uid = 6000 + a * 100 + b * 10 + c
                _insert_failure(fenv, uid, errors[ek], st, succs[sk])
                combos[uid] = (st, sk, ek)
    assert len(combos) == 60
    light = fenv.db.call_with_retry(lambda cur: (cur.execute(
        f"SELECT utt_id, retry_state, retry_utt_id, LEFT(error, {len(REFUSE_PREFIX)}) AS err_head, error_kind, failed_at FROM utt_failures WHERE infra_id='{kit.INFRA}'"), cur.fetchall())[1])
    pure = mf.classify_failures(light)
    screen = {u for u, x in pure.items() if x["retryable"]}
    # 기대(조합표를 손으로 풀어 쓴 것): none·failed_again 이고 retry_utt_id 가 없고 접두가 아닌 error(NULL·콜론 없음·그 밖)
    hand = {u for u, (st, sk, ek) in combos.items() if st in ("none", "failed_again") and sk == "none" and ek != "prefix"} | {9000} | {1005, 3001, 3006, 3004}
    assert screen == hand and len(hand) == 2 * 3 + 5
    items = {i["utt_id"]: i for i in fenv.get(limit=100, all=1)["items"]}
    api = {u: i["can_retry"] for u, i in items.items()}
    assert {u for u, v in api.items() if v} == screen and set(combos) <= set(api)                           # 화면 API 의 단추도 같은 집합

    def want_view(st: str, sk: str, ek: str) -> str:                                                       # 화면 분류도 같은 조합표로 손으로 풀어 고정(MR7-01)
        if st == "done" or (st == "failed_again" and sk == "existing"):
            return "hidden"
        if st in ("requested", "queued"):
            return "running"
        if ek == "prefix":
            return "refused"
        return "failed" if st == "failed_again" else "need"
    assert {u: items[u]["view_state"] for u in combos} == {u: want_view(*c) for u, c in combos.items()}
    assert items[9000]["view_state"] == "failed"                                                              # 재시도로 생긴 행(none)
    before = fenv.rows()
    res = fenv.post({"utt_ids": sorted(before)})
    after = fenv.rows()
    changed = {u for u in after if after[u]["retry_state"] == "requested" and before[u]["retry_state"] != "requested"}
    assert changed == screen and res["changed"] == len(screen)                                             # 실제 UPDATE 결과 = 화면 판정
    for u in set(before) - changed:
        assert after[u] == before[u], u


def _fill_failures(fenv: Any, n: int, base: int = 70000) -> None:
    """utt_failures 에 오래된 실패 n 행을 더한다(failed_at 은 전부 시드보다 오래됨, 서로 구분되게 분 단위로)."""
    def go(cur: Any) -> None:
        for i in range(n):
            cur.execute("INSERT INTO utt_failures (utt_id, infra_id, batch_id, speaker_id, text_id, node, gpu, worker_id, error, error_kind, est_sec, n_syllables,"
                        " token_cap, failed_at, retry_state) VALUES (%s,%s,100,'spk_a','fill','node-a','0','w1','boom','other',2.0,5,300,"
                        "NOW() - INTERVAL %s DAY - INTERVAL %s MINUTE,'none')", (base + i, kit.INFRA, 100, i))
    fenv.db.call_with_retry(go)


def test_light_row_cap_truncates_to_the_newest_rows_and_reports_it(fenv, monkeypatch):
    """MR5-02: 가벼운 열 읽기는 상한(LIGHT_ROW_CAP, 최신순)이 있다. 상한 안에서는 이전과 같은 결과(truncated=false, 정렬·LIMIT 없는 질의)이고,
    넘으면 truncated=true·total_rows(COUNT(*) 한 번, 실제 행 수)·calculated_rows(상한)를 싣고 최근 행들만으로 계산한다."""
    from lib import monitor_failures as mf
    base = fenv.get(limit=100)
    assert base["truncated"] is False and base["total_rows"] == 6 and base["calculated_rows"] == 6            # 기본 보기는 해결된(done 3005) 행을 읽지 않는다 — 7 행 중 미해결 6
    fenv.src.mdb.sql_log.clear()
    fenv.get(limit=100)
    light_sql = [s for s in fenv.src.mdb.sql_log if s.startswith("SELECT utt_id, retry_state")]
    assert len(light_sql) == 1 and "LIMIT" not in light_sql[0] and "ORDER BY" not in light_sql[0] and "WHERE retry_state <> 'done'" in light_sql[0]
    counts = [s for s in fenv.src.mdb.sql_log if "COUNT(*)" in s]
    assert counts == ["SELECT COUNT(*) AS n, COALESCE(SUM(retry_state <> 'done'), 0) AS n_unresolved FROM utt_failures WHERE 1=1 AND infra_id IN (%s)"]    # 한 번, utt_failures 만
    assert fenv.get(limit=100, all=1)["total_rows"] == 7 and fenv.get(limit=100, all=1)["calculated_rows"] == 7                                       # 표 전체가 필요한 보기는 7 행 그대로
    _fill_failures(fenv, 30)                                                                                 # 7 + 30 = 37 행
    monkeypatch.setattr(mf, "LIGHT_ROW_CAP", 37)                                                             # 경계: 행 수가 정확히 상한이면 잘리지 않는다(LIMIT 없음)
    fenv.src.mdb.sql_log.clear()
    exact = fenv.get(limit=100, all=1)
    assert exact["truncated"] is False and exact["total_rows"] == exact["calculated_rows"] == 37 and exact["total"] == 37
    assert [s for s in fenv.src.mdb.sql_log if s.startswith("SELECT utt_id, retry_state")] and not [s for s in fenv.src.mdb.sql_log if "LIMIT" in s]
    monkeypatch.setattr(mf, "LIGHT_ROW_CAP", 36)                                                             # 상한 + 1 행이면 잘린다
    over = fenv.get(limit=100, all=1)
    assert over["truncated"] is True and over["total_rows"] == 37 and over["calculated_rows"] == 36
    monkeypatch.setattr(mf, "LIGHT_ROW_CAP", 10)
    fenv.src.mdb.sql_log.clear()
    cut = fenv.get(limit=100, all=1)
    assert cut["truncated"] is True and cut["total_rows"] == 37 and cut["calculated_rows"] == 10
    assert len(cut["items"]) == 10 and cut["total"] == cut["total_all"] == 10                                # 건수·목록은 계산한 범위 기준
    assert {i["utt_id"] for i in cut["items"] if i["utt_id"] < 70000} == set(kit.FAIL_ORDER)                # 시드 7행(오늘~40일 전)이 가장 새롭다 — 채운 행(100일 전~)은 오래된 것부터 잘린다
    light = [s for s in fenv.src.mdb.sql_log if s.startswith("SELECT utt_id, retry_state")]
    assert len(light) == 1 and "ORDER BY failed_at DESC, utt_id DESC LIMIT 10" in light[0]
    assert not [s for s in fenv.src.mdb.sql_log if re.search(r"\butterances\b", s) and "IN (" not in s]
    monkeypatch.setattr(mf, "LIGHT_ROW_CAP", 20_000)                                                         # 상한을 넉넉히 하면 같은 데이터가 잘리지 않는다
    full = fenv.get(limit=100, all=1)
    assert full["truncated"] is False and full["total_rows"] == 37 and full["calculated_rows"] == 37 and full["total"] == 37


def test_light_row_cap_chain_cut_is_safe_and_multisource_merges_flags(fenv, monkeypatch):
    """상한이 사슬을 자르면: 오래된 앞행은 계산에서 빠지고 새 행은 재시도 필요(숨김 아님·단추 켜짐)로 보인다. 앞행이 남고 이어진 행이 잘리는 일은 없다.
    소스가 여럿이면 truncated 는 하나라도 잘렸을 때 true, 행 수는 합산한다."""
    from lib import monitor_failures as mf
    _insert_failure(fenv, 80001, "boom", "failed_again", 80002)                                              # 앞행(오래됨)
    _insert_failure(fenv, 80002, "boom", "none")                                                             # 이어진 새 행
    fenv.db.call_with_retry(lambda cur: cur.execute("UPDATE utt_failures SET failed_at = NOW() - INTERVAL 200 DAY WHERE utt_id=80001"))
    full = {i["utt_id"]: i for i in fenv.get(limit=100)["items"]}
    assert 80001 not in full and full[80002]["view_state"] == "failed" and full[80002]["retries"] == 1
    monkeypatch.setattr(mf, "LIGHT_ROW_CAP", 8)                                                              # 8 행 시드 중 가장 오래된 80001 만 잘린다
    cut = fenv.get(limit=100, all=1)
    got = {i["utt_id"]: i for i in cut["items"]}
    assert cut["truncated"] is True and cut["calculated_rows"] == 8 and 80001 not in got and cut["total_rows"] == 9
    assert got[80002]["view_state"] == "need" and got[80002]["can_retry"] is True and got[80002]["retries"] == 0     # 숨겨지지 않고 단추가 켜진다(앞부분 정보만 없음)
    other = kit.make_source(fenv.accounts.ro, name="other", infra_ids=(kit.OTHER_INFRA,))
    app = kit.make_app(kit.make_cfg(), [fenv.src, other], retry=None)
    d = app.test_client().get(URL, query_string={"limit": 100, "all": 1}).get_json()
    assert d["truncated"] is True and d["total_rows"] == 9 + 1 and d["calculated_rows"] == 8 + 1               # test 소스는 잘림, other 는 1행 그대로(표 전체 보기)
    other.mdb.db.close()


def test_retry_account_has_exactly_the_documented_grants(fenv, accounts):
    """grants 파일 그대로 만든 재시도 계정의 권한: utt_failures SELECT + 세 열 UPDATE 뿐(SHOW GRANTS) — WHERE 가 읽는 retry_utt_id·error 는 표 SELECT 로 충분하다."""
    got = [str(list(r.values())[0]) for r in accounts.admin.call_with_retry(
        lambda cur: (cur.execute(f"SHOW GRANTS FOR '{accounts.retry_user}'@'%'"), cur.fetchall())[1])]
    plain = [g.replace("`", "") for g in got]
    assert any("GRANT SELECT, UPDATE (requested_at, requested_by, retry_state) ON" in g and ".utt_failures TO" in g for g in plain), got
    assert len(got) == 2 and "GRANT USAGE ON *.*" in got[0]


def test_retry_requested_at_is_kst_like_other_sessions(fenv):
    """requested_at 은 다른 세션의 NOW()(time_zone +09:00)와 같은 값이어야 한다 — 이 연결이 시간대 설정 문장을 내지 않아도."""
    fenv.post({"utt_ids": [1005]})
    diff = fenv.db.call_with_retry(lambda cur: (cur.execute(
        "SELECT TIMESTAMPDIFF(SECOND, requested_at, NOW()) AS d FROM utt_failures WHERE utt_id=1005"), cur.fetchone())[1])["d"]
    assert -3 <= diff <= 15


def test_retry_requested_by_defaults_to_client_ip_and_is_trimmed(fenv):
    """이름이 없으면 접속 IP(request.remote_addr) · 64자로 자름 · 제어문자 제거 · 문자열이 아니면 400."""
    assert fenv.post({"utt_ids": [1005]}, environ_overrides={"REMOTE_ADDR": "10.1.2.3"})["requested_by"] == "10.1.2.3"
    assert fenv.rows()[1005]["requested_by"] == "10.1.2.3"
    assert fenv.post({"utt_ids": [3001], "requested_by": "   "})["requested_by"] == "127.0.0.1"     # 테스트 클라이언트의 기본 주소
    long = fenv.post({"utt_ids": [3006], "requested_by": "가" * 100})["requested_by"]
    assert long == "가" * 64 and fenv.rows()[3006]["requested_by"] == "가" * 64
    fenv.db.call_with_retry(lambda cur: cur.execute("UPDATE utt_failures SET retry_state='none'"))
    assert fenv.post({"utt_ids": [1005], "requested_by": "a\nb\x00c"})["requested_by"] == "a b c"
    assert "error" in fenv.post({"utt_ids": [1005], "requested_by": 123}, 400)


def test_retry_validates_utt_ids(fenv):
    """정수만 · 비어 있으면 안 됨 · 한 번에 200건까지. 거부된 요청은 DB 를 안 바꾼다."""
    before = fenv.rows()
    for bad in (None, [], "1005", {"a": 1}, ["1005"], [1005.5], [True], [-1], [0], [2**63], [1005, "x"], list(range(1, 202))):
        assert "error" in fenv.post({"utt_ids": bad}, 400), bad
    assert "error" in fenv.post({}, 400)
    assert fenv.client.post(RETRY_URL, data="utt_ids=1005").status_code == 415                  # JSON 이 아니면 거부
    assert fenv.client.post(RETRY_URL, json=[1005]).status_code == 415
    assert fenv.rows() == before
    ok = fenv.post({"utt_ids": list(range(10_000, 10_200))})                                    # 정확히 200건은 허용
    assert ok["asked"] == 200 and ok["changed"] == 0
    assert fenv.post({"utt_ids": [1005, 1005, 1005]})["asked"] == 1                              # 중복은 한 번으로


def test_retry_is_scoped_to_the_source_infra(fenv):
    """다른 인프라의 행(9999)은 소스가 보는 범위 밖이라 utt_id 를 알아도 바꿀 수 없다."""
    assert fenv.post({"utt_ids": [9999]})["changed"] == 0
    assert fenv.rows()[9999]["retry_state"] == "none"


# ---------------------------------------------------------------- 꺼짐 · 폴백 없음


def test_retry_off_when_no_account(fenv_off):
    """재시도 계정이 없으면: 목록은 보이되 retry_enabled=False · 행마다 can_retry=False · POST 403 · DB 불변 · 읽기 계정이 쓰기를 시도하지도 않는다."""
    d = fenv_off.get()
    assert d["has_table"] and d["retry_enabled"] is False and d["retry_configured"] is False and d["total"] == 6
    assert not any(i["can_retry"] for i in d["items"])
    before = fenv_off.rows()
    fenv_off.src.mdb.sql_log.clear()
    r = fenv_off.post({"utt_ids": [1005, 3001]}, 403)
    assert "꺼져" in r["error"]
    assert fenv_off.rows() == before
    assert not [s for s in fenv_off.src.mdb.sql_log if re.match(r"\s*(UPDATE|INSERT|DELETE)", s, re.I)]
    assert fenv_off.client.post(RETRY_URL, data="x").status_code == 403                         # 본문 검사보다 먼저 꺼짐을 알린다


@pytest.mark.parametrize("missing", ["HOST", "PORT", "USER", "PASSWORD", "NAME"])
def test_retry_off_if_any_one_of_five_keys_is_missing(missing, fdb, accounts, tmp_path):
    """DB_RETRY_* 5키 중 하나라도 없으면(또는 비어 있으면) 기능이 꺼지고(from_env=None) 읽기 계정으로 쓰지 않는다."""
    c = accounts.retry
    env = {"DB_RETRY_HOST": c.host, "DB_RETRY_PORT": str(c.port), "DB_RETRY_USER": c.user, "DB_RETRY_PASSWORD": c.password,
           "DB_RETRY_NAME": c.database}
    assert RetryWriter.from_env(env) is not None                                                  # 대조군: 다 있으면 켜진다
    for variant in ({k: v for k, v in env.items() if k != f"DB_RETRY_{missing}"}, {**env, f"DB_RETRY_{missing}": ""}):
        w = RetryWriter.from_env(variant)
        assert w is None
        e = _make(fdb, accounts, tmp_path, writer=w)
        try:
            assert e.get()["retry_enabled"] is False
            assert e.post({"utt_ids": [1005]}, 403) and e.rows()[1005]["retry_state"] == "none"
        finally:
            e.src.mdb.db.close()


def test_retry_off_when_port_is_not_an_integer():
    """PORT 가 정수가 아니어도 폴백 없이 꺼진다."""
    env = {"DB_RETRY_HOST": "h", "DB_RETRY_PORT": "abc", "DB_RETRY_USER": "u", "DB_RETRY_PASSWORD": "p", "DB_RETRY_NAME": "n"}
    assert retry_creds_from_env(env) is None
    assert retry_creds_from_env({**env, "DB_RETRY_PORT": "3306"}).port == 3306


def test_main_enables_retry_only_with_five_keys(fdb, accounts, tmp_path, monkeypatch, caplog):
    """main(): --env-file 의 DB_RETRY_* 5키를 읽어 켜고, 하나라도 없으면 끈다 — 로그에 비밀번호가 없다."""
    import yaml

    from tests.dbkit import ENV_PREFIX, export_env, mk_config_dict
    db, creds = fdb
    export_env(accounts.ro, monkeypatch)
    d = mk_config_dict(tmp_path)
    d["monitoring"] = {"port": 8080, "cache_refresh_sec": 0, "stall_after_sec": 600, "dead_after_sec": 180,
                       "sources": [{"name": "test", "env_prefix": ENV_PREFIX, "infra_ids": [kit.INFRA]}]}
    cfgp = tmp_path / "c.yaml"
    cfgp.write_text(yaml.safe_dump(d, allow_unicode=True, sort_keys=False), encoding="utf-8")
    seen: list[Any] = []
    monkeypatch.setattr(monitor_app, "create_app", lambda *a, **k: seen.append(a[-1]))            # --check 는 앱을 쓰지 않는다
    caplog.set_level(logging.INFO)
    keys = [f"DB_RETRY_{k}" for k in ("HOST", "PORT", "USER", "PASSWORD", "NAME")]
    env_file = tmp_path / "r.env"
    c = accounts.retry
    try:
        env_file.write_text(f"DB_RETRY_HOST={c.host}\nDB_RETRY_PORT={c.port}\nDB_RETRY_USER={c.user}\nDB_RETRY_PASSWORD={c.password}\n", encoding="utf-8")
        monitor_app.main(["--config", str(cfgp), "--env-file", str(env_file), "--check"])
        assert seen[-1] is None                                                                    # 4키뿐 → 꺼짐
        env_file.write_text(env_file.read_text() + f"DB_RETRY_NAME={c.database}\n", encoding="utf-8")
        monitor_app.main(["--config", str(cfgp), "--env-file", str(env_file), "--check"])
        assert isinstance(seen[-1], RetryWriter) and seen[-1].creds == accounts.retry
    finally:
        for k in keys:                                                                             # load_config 가 os.environ 에 채운 값을 치운다
            os.environ.pop(k, None)
    assert accounts.retry_password not in caplog.text
    assert "재시도 기능: 켜짐" in caplog.text and "재시도 기능 꺼짐" in caplog.text


def test_multi_source_retry_requires_source_and_matching_db(fdb, accounts, tmp_path):
    """소스가 여럿이면 source 가 필요하고, 재시도 계정이 그 소스의 DB 를 가리킬 때만 쓴다(다른 DB 에 엉뚱히 쓰지 않도록). 목록은 소스를 합쳐 최신순."""
    db, creds = fdb
    e = _make(fdb, accounts, tmp_path)
    other = kit.make_source(accounts.ro, name="other", infra_ids=(kit.OTHER_INFRA,))
    app = kit.make_app(kit.make_cfg(), [e.src, other], retry=RetryWriter(accounts.retry))
    c = app.test_client()
    try:
        d = c.get(URL).get_json()
        assert d["total"] == 7 and d["retry_enabled"] is True and {i["source"] for i in d["items"]} == {"test", "other"}
        assert d["items"][0]["utt_id"] == 9999 or d["items"][0]["utt_id"] == 1005                  # failed_at 최신순 병합(9999 는 NOW())
        assert [i["utt_id"] for i in c.get(URL, query_string={"source": "other"}).get_json()["items"]] == [9999]
        assert c.post(RETRY_URL, json={"utt_ids": [9999]}).status_code == 400                      # source 필요
        assert c.post(RETRY_URL, json={"utt_ids": [9999], "source": "nope"}).status_code == 404
        assert c.post(RETRY_URL, json={"utt_ids": [9999], "source": "test"}).get_json()["changed"] == 0
        assert c.post(RETRY_URL, json={"utt_ids": [9999], "source": "other"}).get_json()["changed"] == 1
        wrong = kit.make_app(kit.make_cfg(), [e.src, other], retry=RetryWriter(replace(accounts.retry, database="elsewhere"))).test_client()
        d2 = wrong.get(URL).get_json()
        assert d2["retry_enabled"] is False and d2["retry_configured"] is True and not any(i["can_retry"] for i in d2["items"])
        assert wrong.post(RETRY_URL, json={"utt_ids": [1005], "source": "test"}).status_code == 403
    finally:
        other.mdb.db.close()
        e.src.mdb.db.close()


def test_single_source_retry_account_must_point_to_the_same_db(fdb, accounts, tmp_path, caplog):
    """소스가 하나여도 재시도 계정의 host·port·DB 가 읽기 DB 와 다르면 재시도를 끈다(다른 DB 에 쓰지 않는다) — 이유를 화면용 문구로 알린다."""
    db, creds = fdb
    other = replace(creds, database="ssg_t_other_db")
    admin = accounts.admin
    admin.call_with_retry(lambda cur: cur.execute(f"CREATE DATABASE IF NOT EXISTS `{other.database}`"))
    try:
        admin.call_with_retry(lambda cur: cur.execute(f"GRANT SELECT, UPDATE ON `{other.database}`.* TO '{accounts.retry_user}'@'%'"))
        for bad in (replace(accounts.retry, database=other.database), replace(accounts.retry, port=accounts.retry.port + 1),
                    replace(accounts.retry, host="elsewhere.invalid")):
            e = _make(fdb, accounts, tmp_path, writer=RetryWriter(bad))
            try:
                d = e.get()
                assert d["retry_configured"] is True and d["retry_enabled"] is False and not any(i["can_retry"] for i in d["items"])
                assert "달라" in d["retry_note"]
                assert e.post({"utt_ids": [1005]}, 403)["error"].startswith("이 소스에는 재시도를 쓸 수 없습니다")
                assert e.rows()[1005]["retry_state"] == "none"
            finally:
                e.src.mdb.db.close()
        ok = _make(fdb, accounts, tmp_path)                                                         # 대조군: 같은 DB 면 켜진다
        try:
            assert ok.get()["retry_enabled"] is True and ok.get()["retry_note"] is None and ok.post({"utt_ids": [1005]})["changed"] == 1
        finally:
            ok.src.mdb.db.close()
    finally:
        admin.call_with_retry(lambda cur: cur.execute(f"DROP DATABASE IF EXISTS `{other.database}`"))


# ---------------------------------------------------------------- 읽기 세션은 읽기 전용 · 재시도 계정은 UPDATE 한 문장만


def test_read_session_stays_read_only_after_retry_is_enabled(fenv):
    """재시도가 켜져 있어도 모니터의 읽기 세션은 읽기 전용이다 — 같은 표에 쓰려 하면 거부(1792). 조회가 보낸 SQL 은 전부 SELECT/EXPLAIN."""
    fenv.src.mdb.sql_log.clear()
    fenv.get()
    fenv.post({"utt_ids": [1005]})
    fenv.get()
    assert all(re.match(r"\s*SELECT\b", s, re.I) for s in fenv.src.mdb.sql_log)
    with pytest.raises(pymysql.err.OperationalError) as ei:
        fenv.src.mdb.db.call_with_retry(lambda cur: cur.execute("UPDATE utt_failures SET retry_state='requested' WHERE utt_id=3001"))
    assert ei.value.args[0] in (1792, 1142, 1143, 1044)       # 읽기 전용 트랜잭션(1792) 또는 계정에 쓰기 권한 없음 — 어느 쪽이든 쓰기 불가
    assert fenv.rows()[3001]["retry_state"] == "none"
    assert mq.health(fenv.src.mdb)["read_only"] is True
    # 대조: 쓰기 권한이 있는 계정(root)이어도 모니터의 읽기 세션은 transaction_read_only=1 이라 쓸 수 없다(권한이 아니라 세션이 막는다)
    rw = kit.make_source(fenv.creds, name="rw").mdb
    with pytest.raises(pymysql.err.OperationalError) as ei2:
        rw.db.call_with_retry(lambda cur: cur.execute("UPDATE utt_failures SET retry_state='requested' WHERE utt_id=3001"))
    assert ei2.value.args[0] == 1792 and fenv.rows()[3001]["retry_state"] == "none"
    rw.db.close()


def test_retry_connects_only_on_request_and_runs_one_statement(fenv):
    """재시도 연결은 요청 때만 열린다(조회·잘못된 요청·꺼진 소스는 0회) · 연결 하나에서 UPDATE 한 문장만 · 쓰고 나면 닫는다."""
    opened: list[Any] = []
    orig = fenv.writer._connect

    def counting() -> Any:
        conn = orig()
        opened.append(conn)
        return conn

    fenv.writer._connect = counting
    fenv.get()
    fenv.get(retry_state="none")
    fenv.post({"utt_ids": "bad"}, 400)
    fenv.client.post(RETRY_URL, data="x")
    assert opened == []
    fenv.post({"utt_ids": [1005]})
    assert len(opened) == 1 and not opened[0].open
    assert len(fenv.writer.sql_log) == 1 and re.match(r"UPDATE utt_failures SET retry_state='requested'", fenv.writer.sql_log[0])


def test_retry_account_privileges_and_server_side_statement_log(fenv, accounts):
    """실제 열 단위 권한 계정: ① POST 성공 ② 같은 계정으로 다른 열 UPDATE·DELETE·다른 표 SELECT 는 서버가 거부 ③ 서버 일반 로그에 이 계정이 낸 쿼리는 그 UPDATE 하나(+ 드라이버의 SET NAMES)뿐."""
    admin = accounts.admin
    ex = lambda sql: admin.call_with_retry(lambda cur: (cur.execute(sql), cur.fetchall())[1])  # noqa: E731
    ex("SET GLOBAL log_output='TABLE'")
    ex("SET GLOBAL general_log='ON'")
    try:
        res = fenv.post({"utt_ids": [1005, 3001], "requested_by": "권한시험"})
    finally:
        ex("SET GLOBAL general_log='OFF'")
    assert res["changed"] == 2
    logged = ex(f"SELECT command_type AS t, CONVERT(argument USING utf8mb4) AS a FROM mysql.general_log WHERE user_host LIKE '{accounts.retry_user}%'")
    queries = [r["a"] for r in logged if r["t"] == "Query"]
    # pymysql 은 접속 직후 문자 집합 협상 문장 `SET NAMES utf8mb4` 를 자동으로 보낸다(드라이버 동작 — 끌 수 없다). 데이터에 닿는 문장은 UPDATE 하나뿐이다.
    assert queries.count("SET NAMES utf8mb4") == 1 and len([q for q in queries if q != "SET NAMES utf8mb4"]) == 1, logged
    assert [q for q in queries if q != "SET NAMES utf8mb4"][0].startswith("UPDATE utt_failures SET retry_state='requested'"), logged
    assert {r["t"] for r in logged} <= {"Connect", "Query", "Quit"}
    assert accounts.retry_password not in "".join(r["a"] for r in logged)
    rc = accounts.retry

    def as_retry(sql: str) -> None:
        conn = pymysql.connect(host=rc.host, port=rc.port, user=rc.user, password=rc.password, database=rc.database, autocommit=True)
        try:
            with conn.cursor() as cur:
                cur.execute(sql)
        finally:
            conn.close()

    as_retry("UPDATE utt_failures SET requested_by='직접' WHERE utt_id=3006")                      # 허용된 열은 된다(대조군)
    for denied in ("UPDATE utt_failures SET error='x' WHERE utt_id=3006", "UPDATE utt_failures SET retry_utt_id=1 WHERE utt_id=3006",
                   "UPDATE utt_failures SET failed_at=NOW() WHERE utt_id=3006", "DELETE FROM utt_failures WHERE utt_id=3006",
                   "INSERT INTO utt_failures (utt_id, infra_id, batch_id, speaker_id, text_id, error_kind, failed_at) VALUES (5,'a',1,'s','t','k',NOW())",
                   "SELECT text FROM utterances LIMIT 1", "UPDATE batches SET status='failed'", "DROP TABLE utt_failures"):
        with pytest.raises(pymysql.err.OperationalError) as ei:
            as_retry(denied)
        assert ei.value.args[0] in (1142, 1143, 1044, 1045), denied                                  # 명령·열 접근 거부
    assert fenv.rows()[3006]["error"] == "500 Internal" and 3006 in fenv.rows()


# ---------------------------------------------------------------- 비밀 미노출


def test_secrets_never_appear_in_responses_logs_or_page(fenv, accounts, caplog):
    """재시도·읽기 계정 비밀번호는 어떤 응답(정상·오류)·로그·화면 HTML 에도 없다. 연결 실패(503)에서도 마찬가지."""
    caplog.set_level(logging.DEBUG)
    secrets = [accounts.retry_password, accounts.ro_password, fenv.creds.password]
    bodies = [fenv.client.get(URL).get_data(as_text=True), fenv.client.get("/monitoring").get_data(as_text=True),
              fenv.client.get("/api/monitoring/health").get_data(as_text=True)]
    bodies.append(fenv.client.post(RETRY_URL, json={"utt_ids": [1005], "requested_by": "x"}).get_data(as_text=True))
    bodies.append(fenv.client.post(RETRY_URL, json={"utt_ids": "bad"}).get_data(as_text=True))
    wrong_pw = "Wrong-" + accounts.retry_password[::-1]
    dead = RetryWriter(replace(accounts.retry, password=wrong_pw))                                  # 같은 DB, 틀린 비밀번호 → 접속 거부(1045)
    app2 = kit.make_app(kit.make_cfg(), [fenv.src], retry=dead)
    r = app2.test_client().post(RETRY_URL, json={"utt_ids": [3001], "requested_by": "x"})
    assert r.status_code == 503 and "재시도 요청을 저장하지 못했습니다" in r.get_json()["error"]
    secrets.append(wrong_pw)
    bodies.append(r.get_data(as_text=True))
    for s in secrets:
        assert all(s not in b for b in bodies), s
        assert s not in caplog.text, s
    assert accounts.retry_user not in "".join(bodies[:3])                                          # 계정 이름도 화면에 안 나온다
    assert accounts.retry_password not in repr(fenv.writer.creds) and accounts.retry_password not in repr(fenv.writer.__dict__.get("creds"))




SNAP = "/api/monitoring/snapshot"


def _snap(fenv: Any) -> dict[str, Any]:
    r = fenv.client.get(SNAP)
    assert r.status_code == 200, r.get_data(as_text=True)[:300]
    return r.get_json()


def _seed_success_chains(fenv: Any) -> None:
    """재시도 성공 사슬을 더한다(seed_chains 뒤, kit.SUCCEEDED_LINES): 4401→4402(성공, 새 발화 1003) · 4501→4502→4503(성공, 1004) · 4601(성공인데 새 발화 행이 없음).
    기대: 성공 줄 = 3005(1회째)·4301(1회째)·4402(2회째)·4503(3회째)·4601(1회째), 앞쪽 failed_again 4401·4501·4502 는 숨김."""
    kit.seed_success_chains(fenv.db)


def test_snapshot_chip_number_equals_failure_tab_default_view_count(fenv):
    """상태 탭 칩 N(open_fail) = 실패 탭 기본 보기 total_all, 오늘 칸 = 같은 분류에서 failed_at 이 오늘인 행(period=today 의 total).
    사슬(숨김)·재시도 불가(refused)·재시도 중(running)·재시도 성공(done)이 섞인 시드에서도 같다. 누적 시도 기준 옛 필드는 그대로."""
    kit.seed_chains(fenv.db)
    _seed_success_chains(fenv)
    tab, today = fenv.get(limit=100), fenv.get(limit=100, period="today")
    assert {i["view_state"] for i in tab["items"]} == {"need", "running", "failed", "refused"} and tab["total_all"] == 10
    s = _snap(fenv)
    assert s["open_fail"] == tab["total_all"] == 10 and s["today_open_fail"] == today["total"] and s["open_fail_basis"] == "open" and s["open_fail_truncated"] is False
    assert fenv.get(limit=100, view_state="succeeded")["total_all"] == 10                                    # 성공 이력을 골라도 「처리할 실패」 건수는 기본 보기 기준
    ok_sum, fail_sum = _expected_totals(fenv)
    assert s["utt_fail"] != s["open_fail"] and s["utt_fail"] == fail_sum                                       # 옛 필드: 집계표(agg_daily·시간별) 합 — 의미 불변
    assert s["fail_rate"] == pytest.approx(fail_sum / (ok_sum + fail_sum))


def _expected_totals(fenv: Any) -> tuple[int, int]:
    """집계표 시드에서 계산한 (누적 성공 합, 누적 실패 합) — test_monitor.py 의 expected_daily 와 같은 기대값."""
    from tests.test_monitor import expected_daily
    now = fenv.src.mdb.now()
    exp = expected_daily({"now": now, "hour0": now.replace(minute=0, second=0, microsecond=0)})
    return int(sum(v["ok"] for v in exp.values())), int(sum(v["fail"] for v in exp.values()))


def test_snapshot_open_fail_rate_and_today_use_open_fail_over_ok_plus_open_fail(fenv):
    """실패율 = N ÷ (성공 문장 + N). 전체 칸 분모 = utt_ok(750), 오늘 칸 분모 = today_utt_ok + 오늘 N. 기본 시드만으로 숫자를 고정한다:
    해결 안 된 실패 6건(need 3·running 2·failed 1 — done 3005 는 뺀다), 오늘(자정 이후) 3건(1005·3001·3002)."""
    s = _snap(fenv)
    assert (s["open_fail"], s["today_open_fail"]) == (6, 3) and s["utt_ok"] == 750
    assert s["open_fail_rate"] == pytest.approx(6 / (750 + 6)) and s["today_open_fail_rate"] == pytest.approx(3 / (s["today_utt_ok"] + 3))
    fenv.db.call_with_retry(lambda cur: cur.execute("UPDATE utt_failures SET retry_state='done', retry_utt_id=1001 WHERE utt_id=3001"))      # 재시도로 성공하면 빠진다
    s2 = _snap(fenv)
    assert (s2["open_fail"], s2["today_open_fail"]) == (5, 2) and s2["open_fail_rate"] == pytest.approx(5 / (750 + 5))
    assert s2["utt_fail"] == s["utt_fail"] and s2["fail_rate"] == s["fail_rate"] and s2["today_utt_fail"] == s["today_utt_fail"]            # 옛 필드는 집계표라 그대로


def test_snapshot_open_fail_reads_only_utt_failures_and_never_utterances(fenv):
    """칩 계산은 utt_failures 만 읽는다(COUNT 한 번 + 가벼운 열 한 번 — 실패 탭과 같은 질의). utterances 는 건드리지 않고 쓰기도 없다."""
    fenv.src.mdb.sql_log.clear()
    _snap(fenv)
    log = list(fenv.src.mdb.sql_log)
    fail_sql = [s for s in log if "utt_failures" in s and "information_schema" not in s]
    assert len(fail_sql) == 2 and fail_sql[0].startswith("SELECT COUNT(*) AS n, COALESCE(SUM(retry_state <> 'done'), 0) AS n_unresolved FROM utt_failures") and fail_sql[1].startswith("SELECT utt_id, retry_state")
    assert "WHERE retry_state <> 'done'" in fail_sql[1] and "LIMIT" not in fail_sql[1]                          # 해결된 행은 DB 쿼리가 거른다
    assert not [s for s in log if re.search(r"\butterances\b", s, re.I)] and not [s for s in log if re.match(r"\s*(INSERT|UPDATE|DELETE)", s, re.I)]


def test_snapshot_v4_without_failure_table_falls_back_to_legacy_values_without_error(fenv):
    """utt_failures 가 없는 DB: 오류 없이 예전 값(누적 시도)으로 대신하고 open_fail_basis='legacy'."""
    fenv.db.call_with_retry(lambda cur: cur.execute("DROP TABLE utt_failures"))
    try:
        fenv.src.mdb._cache.clear()
        s = _snap(fenv)
        assert s["errors"] == [] and s["open_fail_basis"] == "legacy" and s["open_fail_truncated"] is False
        assert s["open_fail"] == s["utt_fail"] and s["today_open_fail"] == s["today_utt_fail"] and s["utt_fail"] > 0
        assert s["open_fail_rate"] == s["fail_rate"] and s["today_open_fail_rate"] == s["today_fail_rate"]
    finally:
        kit.create_failures_table(fenv.db)
        kit.seed_failures(fenv.db)
        fenv.src.mdb._cache.clear()


def test_snapshot_open_fail_is_marked_truncated_when_the_light_row_cap_cuts(fenv, monkeypatch):
    """LIGHT_ROW_CAP 으로 잘리면 칩 숫자는 계산한 범위(최신순) 기준이고 open_fail_truncated=true — 실패 탭 total_all 과 여전히 같다. 안 잘리면 false."""
    from lib import monitor_failures as mf
    kit.seed_chains(fenv.db)
    assert _snap(fenv)["open_fail_truncated"] is False
    monkeypatch.setattr(mf, "LIGHT_ROW_CAP", 5)
    fenv.src.mdb._cache.clear()
    s, tab = _snap(fenv), fenv.get(limit=100)
    assert s["open_fail_truncated"] is True and tab["truncated"] is True and s["open_fail"] == tab["total_all"] and s["open_fail"] <= 5


def _bulk_done(fenv: Any, n: int, base: int = 1_000_000, kind: str = "truncated_audio") -> None:
    """재시도로 해결된(done) 실패 n 행을 한 문장으로 더한다 — failed_at 은 최근 하루 안(시드의 오래된 행보다 새롭다), 새 발화(retry_utt_id)는 표에 없다."""
    def go(cur: Any) -> None:
        cur.execute("SET SESSION cte_max_recursion_depth = 1000000")
        cur.execute("INSERT INTO utt_failures (utt_id, infra_id, batch_id, speaker_id, text_id, node, gpu, worker_id, error, error_kind, est_sec, n_syllables,"
                    " token_cap, failed_at, retry_state, retry_utt_id)"
                    " WITH RECURSIVE seq(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM seq WHERE i < %s)"
                    " SELECT %s + i, %s, 100, 'spk_a', CONCAT('d', i), 'node-a', '0', 'w1', 'truncated audio: x', %s, 2.0, 5, 300,"
                    " NOW() - INTERVAL i SECOND, 'done', 90000000 + i FROM seq", (n, base, kit.INFRA, kind))
    fenv.db.call_with_retry(go)


def _old_open_rows(fenv: Any) -> None:
    """오래된(300일 전) 미해결 행: 80003(none · 재시도 필요) · 80004(이어진 행 없는 failed_again · 재시도 실패) + 이어진 행이 done 인 사슬 80001(failed_again) → 80002(done, 최근) — 80001 은 숨김."""
    _insert_failure(fenv, 80001, "boom", "failed_again", 80002)
    _insert_failure(fenv, 80002, "boom", "done", 91111111)
    _insert_failure(fenv, 80003, "boom", "none")
    _insert_failure(fenv, 80004, "boom", "failed_again")
    fenv.db.call_with_retry(lambda cur: cur.execute("UPDATE utt_failures SET failed_at = NOW() - INTERVAL 300 DAY WHERE utt_id IN (80001, 80003, 80004)"))


def test_resolved_rows_over_the_cap_do_not_push_out_old_open_rows_and_no_scary_banner(fenv):
    'test monitor failures'
    _old_open_rows(fenv)
    _bulk_done(fenv, 20_100)
    assert fenv.db.call_with_retry(lambda cur: (cur.execute("SELECT COUNT(*) AS n FROM utt_failures"), cur.fetchone()["n"])[1]) > mf.LIGHT_ROW_CAP == 20_000
    d = fenv.get(limit=100)
    assert d["truncated"] is False and d["total"] == d["total_all"] == 8                                       # 시드 미해결 6 + 80003 + 80004 (80001 은 이어진 행이 있어 숨김, done 은 해결)
    assert {80003, 80004, 3006} <= {i["utt_id"] for i in d["items"]} and 80001 not in {i["utt_id"] for i in d["items"]}
    assert d["total_rows"] == d["calculated_rows"] == 9                                                         # 읽은 행 = 미해결 8 + 숨김 failed_again 80001(시도 횟수 계산용) — done 20,100 은 읽지 않는다
    by = {i["utt_id"]: i for i in d["items"]}
    assert by[80003]["view_state"] == "need" and by[80004]["view_state"] == "failed" and by[80004]["can_retry"] is True
    s = _snap(fenv)
    assert (s["open_fail"], s["open_fail_truncated"]) == (8, False) and s["open_fail"] == d["total_all"]
    assert {k["kind"]: k["n"] for k in d["kinds"]} == {"empty_audio": 2, "server_error": 2, "other": 3, "timeout": 1}
    old = mf.read_light(fenv.src.mdb)                                                                          # 옛 방식: 표 전체를 최신 20,000 행까지만
    assert old["truncated"] is True and 80003 not in {int(r["utt_id"]) for r in old["light"] if mf.is_open(r)}
    hist = fenv.get(limit=100, view_state="succeeded")                                                          # 이력 보기는 표 전체가 필요해 한도로 잘리지만, 처리할 실패 건수는 정확하다
    assert hist["truncated"] is True and hist["total_all"] == 8
    assert fenv.get(limit=100, all=1)["truncated"] is True


def test_truncated_flag_is_set_only_when_open_rows_exceed_the_cap(fenv, monkeypatch):
    """미해결(읽을) 행이 정확히 한도면 안 잘리고, 한도 + 1 이면 잘린다 — done 행이 아무리 많아도 상관없다. 칩의 open_fail_truncated(「+」)·실패 탭 truncated 가 함께 움직인다."""
    _bulk_done(fenv, 60)
    monkeypatch.setattr(mf, "LIGHT_ROW_CAP", 10)
    fenv.src.mdb._cache.clear()
    d, s = fenv.get(limit=100), _snap(fenv)
    assert d["truncated"] is False and d["total_all"] == 6 and d["total_rows"] == d["calculated_rows"] == 6 and (s["open_fail"], s["open_fail_truncated"]) == (6, False)
    for u in range(80101, 80105):                                                                                # 미해결 6 + 4 = 10 = 한도
        _insert_failure(fenv, u, "boom", "none")
    d, s = fenv.get(limit=100), _snap(fenv)
    assert d["truncated"] is False and d["total_all"] == 10 and (s["open_fail"], s["open_fail_truncated"]) == (10, False)
    _insert_failure(fenv, 80105, "boom", "none")                                                                 # 한도 + 1
    d, s = fenv.get(limit=100), _snap(fenv)
    assert d["truncated"] is True and d["total_rows"] == 11 and d["calculated_rows"] == 10 and d["total_all"] == 10
    assert (s["open_fail"], s["open_fail_truncated"]) == (10, True) and s["open_fail"] == d["total_all"]
    assert 80105 in {i["utt_id"] for i in d["items"]} and 3006 not in {i["utt_id"] for i in d["items"]}          # 최신순이라 가장 오래된(40일 전) 미해결 3006 이 잘린다


def test_default_view_classification_equals_the_full_table_classification(fenv):
    """done 을 DB 에서 거른 읽기(기본 보기)가 표 전체 읽기와 같은 분류를 낸다: 미해결 행의 집합·view_state·attempt·retries·retryable 이 모두 같다.
    사슬(4001~5002)·재시도 성공 사슬(done 로 끝남 — 이어진 행이 done 이라 읽지 않는 경우: 4401→4402·4501→4502→4503)·순환·재시도 불가를 함께 둔다."""
    kit.seed_chains(fenv.db)
    _seed_success_chains(fenv)
    _insert_failure(fenv, 80201, "boom", "failed_again", 9999)                                                   # 이어진 행(9999)이 다른 인프라 — 이 소스에서는 이어진 행이 없는 것(숨기지 않는다)
    full, part = mf.read_light(fenv.src.mdb, include_resolved=True), mf.read_light(fenv.src.mdb, include_resolved=False)
    keys = ("view_state", "attempt", "retries", "retryable")
    pick = lambda d: {int(r["utt_id"]): tuple(r[k] for k in keys) for r in d["light"] if mf.is_open(r)}  # noqa: E731
    assert pick(full) == pick(part) and len(pick(full)) == 11 and pick(part)[80201][0] == "failed"
    assert not {4401, 4501, 4502} & set(pick(part)) and {4402, 4503, 4601, 3005, 4301} & {int(r["utt_id"]) for r in part["light"]} == set()      # 해결된 행은 읽지 않고, 숨김 판정은 같다
    assert part["total_rows"] < full["total_rows"] and part["truncated"] is False and full["truncated"] is False


def test_succeeded_filter_shows_one_line_per_sentence_with_n_and_sound_and_no_button(fenv):
    """재시도 성공 필터: 사슬 끝(done) 한 줄(앞쪽 failed_again 숨김) · retries 가 N회째 · 새 발화 소리 주소(기존 /audio 경로, 실제로 열림) · 새 발화 행이 없으면 audio_url=None ·
    단추 없음(can_retry=false). 기본 보기에는 성공 행이 없고 「처리할 실패」 건수는 기본 보기 기준 그대로. 분류별 건수·total 은 고른 필터 기준."""
    kit.seed_chains(fenv.db)
    _seed_success_chains(fenv)
    d = fenv.get(limit=100, view_state="succeeded")
    by = {i["utt_id"]: i for i in d["items"]}
    assert set(by) == {3005, 4301, 4402, 4503, 4601} and d["total"] == 5 and not {4401, 4501, 4502} & set(by)
    assert {u: i["retries"] for u, i in by.items()} == kit.SUCCEEDED_LINES
    assert all(i["succeeded"] is True and i["can_retry"] is False and i["retryable"] is False and i["retry_state"] == "done" for i in by.values())
    assert [by[u]["retry"]["audio_url"] for u in (3005, 4301, 4402, 4503)] == [f"/audio/test/spk_a/100/{n}.flac" for n in (1001, 1002, 1003, 1004)]
    assert all(fenv.client.get(by[u]["retry"]["audio_url"]).status_code == 200 for u in (3005, 4402))
    assert by[4601]["retry"]["audio_url"] is None and by[4601]["retry"]["utt_id"] == 99998
    assert d["total_all"] == 10 and sum(k["n"] for k in d["kinds"]) == 5 and {k["kind"]: k["n"] for k in d["kinds"]} == {"sample_rate": 1, "other": 4}
    assert fenv.get(limit=100, view_state="succeeded", kind="sample_rate")["total"] == 1 and fenv.get(limit=100, view_state="succeeded", kind="sample_rate")["items"][0]["utt_id"] == 3005
    assert [len(fenv.get(limit=2, offset=o, view_state="succeeded")["items"]) for o in (0, 2, 4)] == [2, 2, 1]
    default = fenv.get(limit=100)
    assert not set(by) & {i["utt_id"] for i in default["items"]} and all(i["succeeded"] is False for i in default["items"]) and default["total"] == default["total_all"] == 10
    allv = fenv.get(limit=100, all=1)
    assert {i["utt_id"]: i["view_state"] for i in allv["items"]}[3005] == "hidden" and allv["total"] == allv["total_all"] == 24   # 기존 all=1 보기는 그대로(시드 7 + 사슬 11 + 성공 사슬 6 = 24, done 은 hidden)
    assert "error" in fenv.get(400, view_state="done")


def test_server_still_refuses_retry_on_succeeded_rows(fenv):
    """재시도 성공 행에는 단추가 없을 뿐 아니라 서버 UPDATE 도 0건이다(REQUESTABLE_SQL 정본 — done 은 받지 않는다)."""
    kit.seed_chains(fenv.db)
    _seed_success_chains(fenv)
    before = fenv.rows()
    assert fenv.post({"utt_ids": [3005, 4301, 4402, 4503, 4601]})["changed"] == 0
    assert fenv.rows() == before


# ---------------------------------------------------------------- 실패한 소리 (스키마 v6 utt_failures.audio_path → fail_audio_url)


def _restore_failures(fenv: FEnv) -> None:
    """실패 시험 표를 원본 schema 의 것으로 되돌리고 시드를 다시 넣는다(열 변경 시험 뒤 — 같은 모듈의 다음 시험을 위해)."""
    kit.create_failures_table(fenv.db)
    kit.seed_failures(fenv.db)
    fenv.src.mdb._cache.clear()


def _fail_urls(d: Any) -> dict[int, Any]:
    return {i["utt_id"]: i["fail_audio_url"] for i in d["items"]}


def test_fail_audio_url_is_built_from_audio_path_and_served_by_audio_route(fenv):
    """열 있음 + 경로 있음 → fail_audio_url 은 기존 /audio/<소스>/<상대경로> 형식이고 GET 이 200(소리 바이트 그대로). 경로가 NULL 인 행·그 밖의 행은 None.
    utt_failures 읽기에는 audio_path 가 들어가고, utterances 는 계속 PK 점조회로만 읽는다(범위·집계 없음)."""
    paths = kit.seed_fail_audio(fenv.db, fenv.tmp / "storage")
    try:
        fenv.src.mdb._cache.clear()
        fenv.src.mdb.sql_log.clear()
        d = fenv.get()
        urls = _fail_urls(d)
        assert urls[3001] == "/audio/test/_failed_audio/spk_a/100/3001.flac" and urls[3006] == "/audio/test/_failed_audio/spk_a/100/3006.flac"
        assert [u for u, v in urls.items() if v is None] == [u for u in kit.FAIL_VISIBLE if u not in paths]            # 나머지(1005·3002·3003·3004)는 모두 None
        for uid, rel in paths.items():
            r = fenv.client.get(urls[uid])
            assert r.status_code == 200 and r.data == (fenv.tmp / "storage" / rel).read_bytes(), uid
        sel = [s for s in fenv.src.mdb.sql_log if re.search(r"FROM utt_failures WHERE utt_id IN", s)]
        assert sel and all("audio_path" in s for s in sel)
        utt = [s for s in fenv.src.mdb.sql_log if re.search(r"\butterances\b", s, re.I)]
        assert utt and all(mq._UTT_IN_RE.fullmatch(s) for s in utt)                                                      # 범위·집계 없이 PK IN 점조회만
        assert not [s for s in fenv.src.mdb.sql_log if re.match(r"\s*(INSERT|UPDATE|DELETE)", s, re.I)]
    finally:
        _restore_failures(fenv)


def test_fail_audio_url_is_none_when_column_exists_but_every_path_is_null(fenv):
    """열 있음 + 모두 NULL → 항목마다 fail_audio_url 키는 있고 값은 None(소리 단추를 그리지 않는다). 오류 없음."""
    kit.ensure_audio_path_column(fenv.db)
    try:
        fenv.src.mdb._cache.clear()
        d = fenv.get()
        assert d["errors"] == [] and len(d["items"]) == 6
        assert all("fail_audio_url" in i and i["fail_audio_url"] is None for i in d["items"])
    finally:
        _restore_failures(fenv)


def test_fail_audio_column_missing_v5_is_silent(fenv):
    """열 없음(v5 이하) → 오류 없이 200, 모든 항목 fail_audio_url=None, 그리고 utt_failures 읽기 SQL 에 audio_path 가 아예 없다(없는 열을 읽지 않는다)."""
    kit.drop_audio_path_column(fenv.db)
    try:
        fenv.src.mdb._cache.clear()
        fenv.src.mdb.sql_log.clear()
        d = fenv.get()
        assert d["errors"] == [] and d["has_table"] is True and len(d["items"]) == 6
        assert all(i["fail_audio_url"] is None for i in d["items"])
        assert not [s for s in fenv.src.mdb.sql_log if "audio_path" in s and "information_schema" not in s.lower()]
    finally:
        _restore_failures(fenv)


def test_fail_audio_dangerous_paths_are_refused_by_the_audio_route(fenv):
    """audio_path 에 위험한 값(.. · 절대경로 · 심볼릭 링크 · NUL · 소리 아닌 확장자)이 들어와도 /audio 의 같은 경로 검사가 막는다 — 응답에 비밀이 한 글자도 없다.
    검사를 느슨하게 하지 않았다는 대조군으로 정상 경로는 200. (절대경로 `/…` 는 주소가 `//` 가 돼 서버가 주소를 고쳐 보내는 308 을 거쳐 root 안 상대경로로 풀리므로 404 다.)"""
    storage = fenv.tmp / "storage"
    (fenv.tmp / "secret.flac").write_bytes(b"TOP-SECRET")
    (storage / "link.flac").symlink_to(fenv.tmp / "secret.flac")
    (storage / "notes.txt").write_text("TOP-SECRET")
    ok = kit.seed_fail_audio(fenv.db, storage, {3001: "_failed_audio/spk_a/100/3001.flac"})
    bad = {1005: "../secret.flac", 3002: str(fenv.tmp / "secret.flac"), 3003: "link.flac", 3004: "_failed_audio/x\x00.flac", 3006: "notes.txt"}
    for uid, rel in bad.items():
        fenv.db.call_with_retry(lambda cur, rel=rel, uid=uid: cur.execute("UPDATE utt_failures SET audio_path=%s WHERE utt_id=%s", (rel, uid)))
    try:
        fenv.src.mdb._cache.clear()
        urls = _fail_urls(fenv.get())
        assert fenv.client.get(urls[3001]).status_code == 200 and ok                                                    # 대조군
        want = {1005: 403, 3003: 403, 3004: 403, 3006: 403}
        for uid, code in want.items():
            r = fenv.client.get(urls[uid])
            assert r.status_code == code and b"TOP-SECRET" not in r.data, (uid, bad[uid], r.status_code)
        r = fenv.client.get(urls[3002], follow_redirects=True)                                                          # 절대경로: 주소 정리(308) 뒤 root 아래 상대경로 → 없음
        assert r.status_code in (403, 404) and b"TOP-SECRET" not in r.data, (urls[3002], r.status_code)
        assert fenv.client.get(urls[3002]).status_code == 308 and r.status_code == 404
    finally:
        _restore_failures(fenv)


def test_fail_audio_url_has_no_raw_html_characters(fenv):
    """audio_path 가 HTML 모양 글이어도 주소는 조각마다 퍼센트 인코딩돼 따옴표·꺾쇠가 그대로 나가지 않는다(화면은 그 위에 esc() 를 한 번 더 한다 — harness 가 점검)."""
    kit.seed_fail_audio(fenv.db, fenv.tmp / "storage", {3001: 'a"><img src=x onerror=alert(1)>/b\'c.flac'}, write_files=False)
    try:
        fenv.src.mdb._cache.clear()
        u = _fail_urls(fenv.get())[3001]
        assert u.startswith("/audio/test/a%22%3E%3Cimg") and not set('"<>\' ') & set(u)
    finally:
        _restore_failures(fenv)


def test_fail_audio_url_is_none_when_the_source_has_no_audio_root(fdb, accounts, tmp_path):
    """음성 폴더(audio_root)가 없는 소스는 audio_path 가 있어도 fail_audio_url=None 이고 /audio 는 404 — 들어보기와 같은 규칙."""
    e = _make(fdb, accounts, tmp_path)
    try:
        kit.seed_fail_audio(e.db, tmp_path / "storage")
        src = kit.make_source(accounts.ro, audio_root=None)
        c = kit.make_app(kit.make_cfg(), [src], retry=None).test_client()
        d = c.get(URL).get_json()
        assert d["errors"] == [] and all(i["fail_audio_url"] is None for i in d["items"])
        assert c.get("/audio/test/_failed_audio/spk_a/100/3001.flac").status_code == 404
        src.mdb.db.close()
    finally:
        _restore_failures(e)
        e.src.mdb.db.close()
