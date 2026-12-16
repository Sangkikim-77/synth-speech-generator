'실패 탭 「실패 아님(채택)」 시험'

from __future__ import annotations

import logging
import re
from contextlib import nullcontext
from dataclasses import replace
from typing import Any

import pymysql
import pytest

from lib import failures as canon_mod
from lib import monitor_failures as mf
from lib.config import DbCreds
from lib.failures import ACCEPT_PREFIX, BAD_AUDIO_KINDS, REFUSE_PREFIX, REOPEN_PREFIX
from lib.monitor_page import PAGE_HTML
from lib.monitor_retry import AcceptUnavailable, RetryWriter, accept_canon
from tests import monitorkit as kit
from tests.test_monitor_failures import (  # noqa: F401  (픽스처 재사용 — 같은 원본 grants 계정·같은 시드)
    FEnv,
    _make,
    accounts,
    fdb,
)

URL = "/api/monitoring/failures"
ACCEPT_URL = "/api/monitoring/accept"
AUDIO_REL = "_failed_audio/spk_a/100/{u}.flac"
SHAPES = {
    "param": {},                                                                                         # ACCEPTABLE_SQL 이 자리표시자 3개(BAD_AUDIO_KINDS)
    "literal": {"ACCEPTABLE_SQL": kit.ACCEPT_SQL_LITERAL, "acceptable_params": lambda: ()},               # 자리표시자 0개
}


# ---------------------------------------------------------------- 픽스처


def _canon_missing() -> list[str]:
    return [n for n in kit.CANON_NAMES if not hasattr(canon_mod, n)]


@pytest.fixture(params=["param", "literal", "canon"])
def aenv(request, fdb, accounts, tmp_path):  # noqa: F811
    """채택 기능이 켜진 환경: 시드 DB + v7 ENUM + 원본 grants 의 재시도 계정 + 정본(계약 고정값 두 모양 · 진짜 정본).
    진짜 정본(`canon`)은 HEAD 의 lib.failures 그대로다 — 세 이름이 없으면 실패한다(정본이 사라지는 회귀를 잡는다)."""
    db, _creds = fdb
    if request.param == "canon":
        assert not _canon_missing(), f"파이프라인 정본이 없다: lib.failures 에 {_canon_missing()} 없음"
        ctx: Any = nullcontext()
        state = canon_mod.ACCEPT_REQUESTED
    else:
        ctx = kit.canon_patch("contract", **SHAPES[request.param])
        state = kit.ACCEPT_STATE
    kit.ensure_audio_path_column(db)
    with ctx:
        kit.set_accept_enum(db, True, state)
        e = _make(fdb, accounts, tmp_path)
        yield e
        e.src.mdb.db.close()


@pytest.fixture
def cenv(fdb, accounts, tmp_path):  # noqa: F811
    """계약 고정값(param 모양)만 쓰는 환경 — 정본 모양과 무관한 시험용(분류·필터·꺼짐 등)."""
    db, _creds = fdb
    kit.ensure_audio_path_column(db)
    with kit.canon_patch("contract"):
        kit.set_accept_enum(db, True)
        e = _make(fdb, accounts, tmp_path)
        yield e
        e.src.mdb.db.close()


def _post(e: FEnv, body: Any, status: int = 200, **kw: Any) -> Any:
    r = e.client.post(ACCEPT_URL, json=body, **kw)
    assert r.status_code == status, (body, r.status_code, r.get_data(as_text=True)[:300])
    return r.get_json()


def _full_rows(e: FEnv) -> dict[int, dict[str, Any]]:
    got = e.db.call_with_retry(lambda cur: (cur.execute(
        "SELECT utt_id, retry_state, requested_at, requested_by, retry_utt_id, error, audio_path, error_kind FROM utt_failures"), cur.fetchall())[1])
    return {int(r["utt_id"]): r for r in got}


def _bulk(e: FEnv, rows: list[tuple]) -> None:
    """(utt_id, 분류, 에러, 재시도 상태, 이어진 행, audio_path, 몇 초 전 실패) 행을 utt_failures 에 넣는다."""
    def go(cur: Any) -> None:
        for (uid, kind, err, st, succ, audio, ago) in rows:
            cur.execute("INSERT INTO utt_failures (utt_id, infra_id, batch_id, speaker_id, text_id, node, gpu, worker_id, error, error_kind, est_sec, n_syllables,"
                        " token_cap, failed_at, retry_state, retry_utt_id, audio_path) VALUES (%s,%s,100,'spk_a',%s,'node-a','0','w1',%s,%s,2.0,5,300,"
                        "NOW() - INTERVAL %s SECOND,%s,%s,%s)", (uid, kit.INFRA, f"a{uid}", err, kind, ago, st, succ, audio))
    e.db.call_with_retry(go)
    e.src.mdb._cache.clear()


def _items(e: FEnv, **params: Any) -> dict[int, dict[str, Any]]:
    """목록 API 를 쪽마다 끝까지 읽어 {utt_id: 항목}."""
    out: dict[int, dict[str, Any]] = {}
    off = 0
    while True:
        d = e.get(limit=100, offset=off, **params)
        out.update({i["utt_id"]: i for i in d["items"]})
        off += 100
        if off >= d["total"]:
            return out


# ---------------------------------------------------------------- 서버 조건 = 화면 판정 (조합표)

STATES = ("none", "requested", "queued", "done", "failed_again", "accept_requested")
SUCCS = {"none": None, "existing": 9000, "dangling": 99999}
ERRS = {"null": None, "refuse": REFUSE_PREFIX + "반복 실패(runaway_tail) | 원래: runaway tail x", "reopen": REOPEN_PREFIX + "반복 실패(runaway_tail) | 원래: runaway tail x",
        "accepted": ACCEPT_PREFIX + "들어 보니 정상 | 원래: runaway tail x", "other": "runaway tail: trail 900 ms"}
KINDS = ("truncated_audio", "timeout")
AUDIOS = {"none": None, "path": "path", "empty": ""}


def _combo_rows() -> tuple[list[tuple], dict[int, tuple]]:
    rows, combos, i = [], {}, 0
    for st in STATES:
        for sk, succ in SUCCS.items():
            for ek, err in ERRS.items():
                for kind in KINDS:
                    for ak, ap in AUDIOS.items():
                        uid = 10000 + i
                        rows.append((uid, kind, err, st, succ, (AUDIO_REL.format(u=uid) if ap == "path" else ap), 60 + i))
                        combos[uid] = (st, sk, ek, kind, ak)
                        i += 1
    return rows, combos


def _want_view(st: str, sk: str, ek: str) -> str:
    """화면 분류를 조합표로 손으로 푼 것(재시도 필요·실패·중·불가·채택 중·숨김)."""
    if st == "done" or (st == "failed_again" and sk == "existing"):
        return "hidden"
    if st in ("requested", "queued"):
        return "running"
    if st == "accept_requested":
        return "accepting"
    if ek == "refuse":
        return "refused"
    return "failed" if st == "failed_again" else "need"


def test_screen_and_server_agree_on_every_state_succ_error_kind_audio_combination(aenv):
    """조합표 6 상태 × retry_utt_id 3 × 에러 머리 5(NULL·재시도 불가·재열기·채택·그 밖) × 분류 2 × 소리 경로 3(NULL·있음·빈 글) = 540행.
    ① 손으로 푼 규칙(거부 판정 분류 · 소리 경로가 NULL 도 빈 글도 아님 · 재시도 발화 없음 · none·failed_again)이 ② 읽기 계정의 정본 SQL 점조회(acceptable_ids) ③ 화면 API 의 acceptable·can_accept ④ 서버 UPDATE 가 바꾼 행과 모두 같다.
    닫힌 행(재시도 불가)·재열기 행도 대상이고(이미 「채택: 」 머리인 행만 뺀다), 안 받은 행은 아무 열도 안 바뀌며, 받은 행은 상태·요청자·시각 외에 안 바뀐다(error·retry_utt_id·audio_path 그대로). 서버는 grants 파일 그대로의 계정이다."""
    rows, combos = _combo_rows()
    _bulk(aenv, [(9000, "timeout", "boom", "none", None, None, 5)] + rows)
    assert len(combos) == 540

    def hand(c: tuple) -> bool:
        st, sk, ek, kind, ak = c
        return kind in BAD_AUDIO_KINDS and ak == "path" and sk == "none" and st in ("none", "failed_again") and ek != "accepted"

    want = {u for u, c in combos.items() if hand(c)}
    assert len(want) == 2 * 1 * 4 * 1 * 1                                                                  # 상태 2 × 소리 경로(있음) 1 × 에러 4 = 8 — 에러 머리는 「채택: 」만 뺀다(이미 채택된 표시), 빈 글 경로는 받지 않는다
    full = _full_rows(aenv)
    probed: set[int] = set()
    for k in range(0, len(full), 200):                                                                     # ② 읽기 계정 점조회
        probed |= mf.acceptable_ids(aenv.src.mdb, sorted(full)[k:k + 200])
    assert probed == want
    items = _items(aenv, all=1)
    assert set(combos) <= set(items)
    assert {u for u in combos if items[u]["acceptable"]} == want                                          # ③ 화면 API
    assert {u for u in combos if items[u]["can_accept"]} == want                                          # 단추 = 서버가 받는 행(소리 주소는 경로가 있으면 늘 있다)
    assert all(items[u]["can_accept"] is False for u in items if u not in want)
    assert {u: items[u]["view_state"] for u in combos} == {u: _want_view(*c[:3]) for u, c in combos.items()}
    assert {u: items[u]["accepted"] for u in combos} == {u: (c[0] == "done" and c[2] == "accepted") for u, c in combos.items()}
    assert {u: items[u]["succeeded"] for u in combos} == {u: c[0] == "done" for u, c in combos.items()}       # HEAD 뜻 그대로(채택된 행도 succeeded)
    before = _full_rows(aenv)
    ids = sorted(before)
    changed_total = 0
    for k in range(0, len(ids), 200):
        changed_total += _post(aenv, {"utt_ids": ids[k:k + 200], "requested_by": "조합표"})["changed"]
    after = _full_rows(aenv)
    changed = {u for u in after if after[u]["retry_state"] == "accept_requested" and before[u]["retry_state"] != "accept_requested"}
    assert changed == want and changed_total == len(want)                                                  # ④ 서버
    for u in set(before) - changed:
        assert after[u] == before[u], u
    for u in changed:
        assert after[u]["requested_by"] == "조합표" and after[u]["requested_at"] is not None
        assert {k: after[u][k] for k in ("error", "retry_utt_id", "audio_path", "error_kind")} == {k: before[u][k] for k in ("error", "retry_utt_id", "audio_path", "error_kind")}
    assert sum(_post(aenv, {"utt_ids": ids[k:k + 200]})["changed"] for k in range(0, len(ids), 200)) == 0   # 두 번째 요청은 0건(이미 채택 요청 중 — 멱등)
    now = _items(aenv, all=1)
    assert all(now[u]["view_state"] == "accepting" and now[u]["can_accept"] is False and now[u]["acceptable"] is False for u in changed)


def test_accept_is_scoped_to_the_source_infra_and_validates_like_retry(aenv):
    """다른 인프라의 행(9999)은 utt_id 를 알아도 못 바꾼다 · 값 검증·상한·오류 형식은 /retry 와 같다(거부된 요청은 DB 를 안 바꾼다)."""
    _bulk(aenv, [(7001, "runaway_tail", "runaway tail", "none", None, AUDIO_REL.format(u=7001), 10)])
    aenv.db.call_with_retry(lambda cur: cur.execute("UPDATE utt_failures SET error_kind='silent_audio', audio_path='_failed_audio/x.flac' WHERE utt_id=9999"))
    assert _post(aenv, {"utt_ids": [9999]})["changed"] == 0 and _full_rows(aenv)[9999]["retry_state"] == "none"
    before = _full_rows(aenv)
    for bad in (None, [], "7001", {"a": 1}, ["7001"], [7001.5], [True], [-1], [0], [2**63], [7001, "x"], list(range(1, 202))):
        assert "error" in _post(aenv, {"utt_ids": bad}, 400), bad
    assert "error" in _post(aenv, {}, 400) and "error" in _post(aenv, {"utt_ids": [7001], "requested_by": 5}, 400)
    assert "error" in _post(aenv, {"utt_ids": [7001], "source": 5}, 400) and "error" in _post(aenv, {"utt_ids": [7001], "source": "nope"}, 404)
    assert aenv.client.post(ACCEPT_URL, data="utt_ids=7001").status_code == 415 and aenv.client.post(ACCEPT_URL, json=[7001]).status_code == 415
    assert _full_rows(aenv) == before
    ok = _post(aenv, {"utt_ids": [7001, 7001], "requested_by": "  홍길동  ", "source": "test"})
    assert ok == {"changed": 1, "asked": 1, "requested_by": "홍길동", "source": "test"}
    assert _post(aenv, {"utt_ids": list(range(20_000, 20_200))})["asked"] == 200                          # 정확히 200건은 허용


def test_accept_requested_by_defaults_to_client_ip_and_requested_at_is_kst(aenv):
    """이름이 없으면 접속 IP · 64자 자름 · 요청 시각은 /retry 와 같은 KST 식(다른 세션의 NOW() 와 같은 값)."""
    _bulk(aenv, [(7001, "runaway_tail", "runaway tail", "none", None, AUDIO_REL.format(u=7001), 10), (7002, "silent_audio", "silent audio", "none", None, AUDIO_REL.format(u=7002), 11)])
    assert _post(aenv, {"utt_ids": [7001]}, environ_overrides={"REMOTE_ADDR": "10.1.2.3"})["requested_by"] == "10.1.2.3"
    assert _full_rows(aenv)[7001]["requested_by"] == "10.1.2.3"
    assert len(_post(aenv, {"utt_ids": [7002], "requested_by": "가" * 100})["requested_by"]) == 64
    diff = aenv.db.call_with_retry(lambda cur: (cur.execute("SELECT TIMESTAMPDIFF(SECOND, requested_at, NOW()) AS d FROM utt_failures WHERE utt_id=7001"), cur.fetchone())[1])["d"]
    assert -3 <= diff <= 15


# ---------------------------------------------------------------- 정본 대조 — 모니터 UPDATE 에 정본 SQL·정본 함수 반환값이 그대로 들어간다


class _SpyConn:
    """cur.execute 로 나가는 (SQL, 파라미터)를 가로채는 가짜 연결(DB 없음)."""

    def __init__(self, sink: list) -> None:
        self.sink = sink

    def cursor(self) -> Any:
        sink = self.sink

        class Cur:
            rowcount = 3

            def __enter__(self) -> Any:
                return self

            def __exit__(self, *a: Any) -> None:
                return None

            def execute(self, sql: str, params: Any = None) -> None:
                sink.append((sql, params))
        return Cur()

    def close(self) -> None:
        return None


def test_monitor_update_carries_canon_sql_verbatim_and_canon_params_as_returned():
    """정본이 있으면(계약 고정값으로 대신 시험) 모니터 UPDATE 는 ① `) AND (<정본 ACCEPTABLE_SQL>)` — 괄호 안에 정본이 한 글자도 안 고쳐진 채 들어가고 ② acceptable_params() 의 반환값을 순서·값 그대로 넘기며
    ③ 파라미터를 모니터가 만들지 않는다(정본 함수가 돌려준 것이 BAD_AUDIO_KINDS 와 달라도 그대로 — 모니터는 모른다) ④ 인프라 범위는 맨 끝."""
    sink: list = []
    w = RetryWriter(DbCreds("h", 1, "u", "p", "d"), connect=lambda: _SpyConn(sink))
    sql_canon = "error_kind IN (%s,%s) AND foo = %s"
    with kit.canon_patch("contract", ACCEPTABLE_SQL=sql_canon, acceptable_params=lambda: ("zz1", "zz2", "zz3")):
        assert w.accept([5, 6], "나", ("i1", "i2")) == 3
    (sql, params), = sink
    assert sql == ("UPDATE utt_failures SET retry_state=%s, requested_at=CONVERT_TZ(UTC_TIMESTAMP(), '+00:00', '+09:00'), requested_by=%s WHERE utt_id IN (%s,%s) AND "
                   "(" + sql_canon + ") AND infra_id IN (%s,%s)")
    assert params == ["accept_requested", "나", 5, 6, "zz1", "zz2", "zz3", "i1", "i2"]


def test_accept_canon_needs_all_three_names_and_matching_placeholder_count():
    """세 이름 중 하나라도 없거나 형이 틀리면 None · 자리표시자 수와 파라미터 수가 다르면 AcceptUnavailable(UPDATE 를 만들지 않는다)."""
    with kit.canon_patch("absent"):
        assert accept_canon() is None
        with pytest.raises(AcceptUnavailable):
            RetryWriter.build_accept([1], "x")
    for name in kit.CANON_NAMES:
        with kit.canon_patch("contract", **{name: kit.MISSING}):
            assert accept_canon() is None, name
    for bad in ({"ACCEPT_REQUESTED": ""}, {"ACCEPT_REQUESTED": 5}, {"ACCEPTABLE_SQL": "  "}, {"ACCEPTABLE_SQL": None}, {"acceptable_params": ("a", "b", "c")}, {"acceptable_params": None}):
        with kit.canon_patch("contract", **bad):
            assert accept_canon() is None, bad
    with kit.canon_patch("contract", acceptable_params=lambda: 1 / 0):                                   # 정본 함수가 예외를 내면 파라미터를 알 수 없어 꺼진다(오류로 퍼지지 않는다)
        assert accept_canon() is None
    with kit.canon_patch("contract"):
        assert accept_canon() is not None
        RetryWriter.build_accept([1], "x")
    with kit.canon_patch("contract", acceptable_params=lambda: ("a", "b")):                              # 자리표시자 3 ≠ 파라미터 2
        with pytest.raises(AcceptUnavailable):
            RetryWriter.build_accept([1], "x")
    with kit.canon_patch("contract", ACCEPTABLE_SQL=kit.ACCEPT_SQL_LITERAL, acceptable_params=lambda: ("a",)):   # 자리표시자 0 ≠ 파라미터 1
        with pytest.raises(AcceptUnavailable):
            RetryWriter.build_accept([1], "x")


def test_canon_in_pipeline_matches_the_contract():
    """정본(lib.failures)이 생기면: 상태 값 'accept_requested' · 머리말 「채택: 」 · acceptable_params() 가 SQL 의 자리표시자 수와 같은 길이 · 모니터가 그 정본으로 UPDATE 를 만든다.
    정본이 없으면 실패한다(xfail·skip 아님)."""
    assert not _canon_missing(), _canon_missing()
    assert canon_mod.ACCEPT_REQUESTED == kit.ACCEPT_STATE and canon_mod.ACCEPT_PREFIX == "채택: "
    cp = list(canon_mod.acceptable_params())
    assert canon_mod.ACCEPTABLE_SQL.count("%s") == len(cp)
    sql, params = RetryWriter.build_accept([5], "x")
    assert canon_mod.ACCEPTABLE_SQL in sql and params == ["accept_requested", "x", 5, *cp]
    assert all(k in BAD_AUDIO_KINDS for k in ("silent_audio", "truncated_audio", "runaway_tail"))


# ---------------------------------------------------------------- 꺼짐: 정본 없음 · v7 이전 · 재시도 계정 없음 — 버튼이 숨고 POST 는 409/403, 오류는 없다


@pytest.mark.parametrize("off", ["absent", "no-state", "no-sql", "no-params", "bad-params", "enum-v6", "sql-mismatch"])
def test_accept_is_off_without_canon_or_on_v6_db_but_everything_else_works(off, fdb, accounts, tmp_path, caplog):  # noqa: F811
    """정본 세 이름 중 하나라도 없음 / DB 가 v7 이전(ENUM 에 상태 없음) / 정본 SQL 과 파라미터 수가 다름 → accept_enabled=False · 모든 행 can_accept=False · POST 409 · DB 불변 ·
    목록·재시도는 그대로(오류 0). 서버 로그에 ERROR 도 없다."""
    db, _ = fdb
    kit.ensure_audio_path_column(db)
    kit.set_accept_enum(db, off != "enum-v6")
    patches = {"absent": ("absent", {}), "no-state": ("contract", {"ACCEPT_REQUESTED": kit.MISSING}), "no-sql": ("contract", {"ACCEPTABLE_SQL": kit.MISSING}),
               "no-params": ("contract", {"acceptable_params": kit.MISSING}), "bad-params": ("contract", {"acceptable_params": ("a", "b", "c")}),
               "enum-v6": ("contract", {}), "sql-mismatch": ("contract", {"acceptable_params": lambda: ("a",)})}
    mode, over = patches[off]
    with kit.canon_patch(mode, **over):
        e = _make(fdb, accounts, tmp_path)
        try:
            _bulk(e, [(7001, "runaway_tail", "runaway tail", "none", None, AUDIO_REL.format(u=7001), 10)])
            with caplog.at_level(logging.WARNING):
                d = e.get(limit=100)
                assert d["errors"] == [] and d["has_table"] is True and d["accept_enabled"] is False and d["retry_enabled"] is True
                assert 7001 in {i["utt_id"] for i in d["items"]} and not any(i["can_accept"] for i in d["items"])
                assert not any(i["acceptable"] for i in d["items"])                                                # 꺼져 있으면 acceptable 도 False(정본 SQL 을 묻지 않는다)
                before = _full_rows(e)
                r = _post(e, {"utt_ids": [7001, 1005]}, 409)
                assert "error" in r and _full_rows(e) == before
                assert e.get(limit=100, view_state="accepting")["total"] == 0 and e.get(limit=100, view_state="accepted")["total"] == 0     # 필터 값은 받고 건수 0
                assert e.client.post("/api/monitoring/retry", json={"utt_ids": [1005]}).get_json()["changed"] == 1     # 재시도는 영향 없음
            assert not [rec for rec in caplog.records if rec.levelno >= logging.ERROR], caplog.text
        finally:
            e.src.mdb.db.close()
    kit.set_accept_enum(db, True)


def test_accept_is_403_without_retry_account_and_when_the_account_points_to_another_db(fdb, accounts, tmp_path):  # noqa: F811
    """재시도 계정이 없으면 403(본문 검사보다 먼저) · 계정이 다른 DB 를 가리키면 그 소스에서 403 · 목록은 accept_enabled=False."""
    db, _ = fdb
    kit.ensure_audio_path_column(db)
    kit.set_accept_enum(db, True)
    with kit.canon_patch("contract"):
        e = _make(fdb, accounts, tmp_path, writer=None)
        try:
            d = e.get(limit=100)
            assert d["retry_enabled"] is False and d["accept_enabled"] is False and not any(i["can_accept"] for i in d["items"])
            assert e.client.post(ACCEPT_URL, data="x").status_code == 403 and "꺼져" in _post(e, {"utt_ids": [1005]}, 403)["error"]
            other = kit.make_source(accounts.ro, name="other", infra_ids=(kit.OTHER_INFRA,))
            wrong = kit.make_app(kit.make_cfg(), [e.src, other], retry=RetryWriter(replace(accounts.retry, database="elsewhere"))).test_client()
            assert wrong.get(URL).get_json()["accept_enabled"] is False
            assert wrong.post(ACCEPT_URL, json={"utt_ids": [1005], "source": "test"}).status_code == 403
            assert wrong.post(ACCEPT_URL, json={"utt_ids": [1005]}).status_code == 400                       # 소스가 여럿이면 source 필요(/retry 와 같다)
            other.mdb.db.close()
        finally:
            e.src.mdb.db.close()


def test_enum_probe_is_cached_and_follows_the_upgrade_after_expiry(cenv, monkeypatch):
    """ENUM 판정은 information_schema.COLUMN_TYPE 으로 하고 TTL 안에서는 다시 묻지 않는다(캐시). 판정이 만료된 뒤에는 v7 이행을 따라간다(모니터 재기동 없이 버튼이 켜진다)."""
    m = cenv.src.mdb
    kit.set_accept_enum(cenv.db, False)
    m._cache.clear()
    m.sql_log.clear()
    assert mf.accept_schema_ok(m) is False and mf.accept_schema_ok(m) is False and mf.accept_schema_ok(m) is False
    assert len([c for c in m.sql_log if "COLUMN_TYPE" in c]) == 1                                          # 세 번 물어도 한 번만 읽는다
    kit.set_accept_enum(cenv.db, True)
    assert mf.accept_schema_ok(m) is False                                                                 # 아직 캐시 — 이행 직후 최대 60초는 이전 판정
    kit.set_accept_enum(cenv.db, True, "accept_requested_x")                                               # 부분 문자열이 겹치는 다른 값만 있으면 꺼진다(값 목록을 파싱해 정확히 비교)
    monkeypatch.setattr(mf, "_COLS_TTL_SEC", 0.0)
    assert mf.accept_schema_ok(m) is False
    kit.set_accept_enum(cenv.db, True)
    monkeypatch.setattr(mf, "_COLS_TTL_SEC", 0.0)
    assert mf.accept_schema_ok(m) is True
    monkeypatch.setattr(mf, "_COLS_TTL_SEC", 60.0)                                                         # 방금 True 가 캐시에 있다 — 정본 상태 값이 바뀌면 그 캐시를 쓰지 않는다
    assert mf.accept_schema_ok(m) is True
    with kit.canon_patch("contract", ACCEPT_REQUESTED="다른_상태"):                                         # 정본 상태 값이 ENUM 에 없으면 꺼짐(캐시도 정본 값별)
        assert mf.accept_schema_ok(m) is False
    with kit.canon_patch("absent"):
        assert mf.accept_schema_ok(m) is False


# ---------------------------------------------------------------- 분류 · 필터 · 건수 (순수 + DB)


def _light(*rows: tuple) -> list[dict[str, Any]]:
    """(utt_id, 상태, 이어진 행, err_head) → classify_failures 입력."""
    return [{"utt_id": u, "retry_state": st, "retry_utt_id": succ, "err_head": head, "error_kind": "runaway_tail", "failed_at": None}
            for (u, st, succ, head) in rows]


def test_classify_accepting_accepted_and_succeeded_are_distinct():
    """채택 중(accept_requested) = 열린 실패(accepting) · done+「채택: 」 = accepted(숨김, succeeded 는 HEAD 그대로 True — 덧붙인 표시) · 그 밖 done = succeeded · 접두가 머리가 아니면 채택이 아니다.
    채택 중은 재시도·재열기 대상이 아니다(retryable=False). 정본 이름이 없으면 accept_requested 분기는 없다(DB 에도 있을 수 없다)."""
    rows = _light((1, "accept_requested", None, ""), (2, "done", 2, ACCEPT_PREFIX + "정상"), (3, "done", 900, ""), (4, "done", 901, "원래: 채택: "),
                  (5, "none", None, ""), (6, "none", None, REFUSE_PREFIX), (7, "accept_requested", None, REFUSE_PREFIX), (8, "failed_again", None, ACCEPT_PREFIX))
    with kit.canon_patch("contract"):
        c = mf.classify_failures(rows)
    assert c[1]["view_state"] == "accepting" and c[1]["retryable"] is False and c[1]["succeeded"] is False and c[1]["accepted"] is False
    assert c[7]["view_state"] == "accepting"                                                                # 접두가 있어도 채택 요청 상태가 먼저다(재시도 불가 아님)
    assert c[2]["view_state"] == "hidden" and c[2]["accepted"] is True and c[2]["succeeded"] is True and c[2]["retryable"] is False
    assert c[3]["accepted"] is False and c[3]["succeeded"] is True and c[4]["accepted"] is False and c[4]["succeeded"] is True
    assert c[8]["accepted"] is False and c[8]["view_state"] == "failed"                                     # 상태가 done 이 아니면 접두만으로 채택이 아니다
    assert [mf.is_open(dict(r, **c[r["utt_id"]])) for r in rows] == [True, False, False, False, True, True, True, True]   # 채택 중은 열린 실패(재시도 중과 같은 쪽)
    with kit.canon_patch("absent"):
        assert mf.classify_failures(_light((1, "accept_requested", None, "")))[1]["view_state"] != "accepting"


def test_classify_accepted_keeps_head_retries_and_chain_position():
    """채택됨의 retries 도 HEAD 계산(done 은 사슬 위치 n) 그대로이고 attempt 는 자기 가리킴에 끊기지 않는다."""
    rows = _light((11, "done", 11, ACCEPT_PREFIX), (10, "failed_again", 11, "x"), (21, "done", 900, ""), (20, "failed_again", 21, "x"))   # 자기를 가리키는 행이 앞에 와도 사슬이 끊기지 않는다
    c = mf.classify_failures(rows)
    assert c[11]["retries"] == 2 and c[11]["attempt"] == 2 and c[21]["retries"] == 2 and c[21]["attempt"] == 2


def test_accepting_is_counted_with_open_failures_and_listed_by_default(cenv):
    """채택 중 = 처리할 실패(total_all)·상태 탭 칩 숫자에 재시도 중처럼 센다. 기본 보기·필터 「채택 중」에 보이고 「재시도 중」 필터에는 없다. 단추는 둘 다 꺼진다."""
    base = cenv.get(limit=100)
    _bulk(cenv, [(7101, "runaway_tail", "runaway tail", "accept_requested", None, AUDIO_REL.format(u=7101), 5),
                 (7102, "silent_audio", "silent audio", "requested", None, AUDIO_REL.format(u=7102), 6)])
    d = cenv.get(limit=100)
    by = {i["utt_id"]: i for i in d["items"]}
    assert d["total"] == base["total"] + 2 and d["total_all"] == base["total_all"] + 2
    assert by[7101]["view_state"] == "accepting" and by[7101]["can_retry"] is False and by[7101]["can_accept"] is False and by[7101]["retryable"] is False
    assert by[7102]["view_state"] == "running"
    assert [i["utt_id"] for i in cenv.get(limit=100, view_state="accepting")["items"]] == [7101]
    assert 7101 not in {i["utt_id"] for i in cenv.get(limit=100, view_state="running")["items"]}
    assert cenv.get(limit=100, view_state="accepting")["total"] == 1 and cenv.get(limit=100, view_state="accepting")["total_all"] == d["total_all"]
    snap = cenv.client.get("/api/monitoring/snapshot").get_json()
    assert snap["open_fail"] == d["total_all"]                                                              # 칩 숫자 = 실패 탭의 처리할 실패


def test_accepted_rows_are_hidden_by_default_and_shown_by_the_accepted_filter_with_the_canonical_sound(cenv):
    """채택이 끝난 행(done · retry_utt_id=자기 · 「채택: 」): 기본 보기·처리할 실패 건수에 없고, 필터 「채택됨」(문장당 한 줄)과 「재시도 성공」 이력(HEAD 그대로)에 보인다 — 정식 위치 소리(기존 retry.audio_url 방식)가 실제로 열린다.
    접두가 머리가 아니면 채택이 아니라 재시도 성공뿐이다. 분류별 건수·total 은 고른 필터 기준."""
    base = cenv.get(limit=100)
    rel = "spk_a/100/7201.flac"
    from tests.conftest import write_ref_audio
    f = cenv.tmp / "storage" / rel
    write_ref_audio(f, 0.3)
    cenv.db.call_with_retry(lambda cur: cur.execute(
        "INSERT INTO utterances (utt_id, batch_id, seq, infra_id, speaker_id, bin_id, text_id, text, n_syllables, est_sec, status, filepath, file_bytes, duration_sec, sample_rate)"
        " VALUES (7201,100,901,%s,'spk_a',2,'a7201','채택된 문장',10,2.0,'synthesized',%s,5000,2.0,24000)", (kit.INFRA, rel)))
    _bulk(cenv, [(7201, "runaway_tail", ACCEPT_PREFIX + "들어 보니 정상 | 원래: runaway tail", "done", 7201, None, 100),
                 (7202, "truncated_audio", "원래: " + ACCEPT_PREFIX + "x", "done", 1001, None, 101)])
    d = cenv.get(limit=100)
    assert 7201 not in {i["utt_id"] for i in d["items"]} and d["total_all"] == base["total_all"] and d["total"] == base["total"]      # 기본 보기: 숨김
    a = cenv.get(limit=100, view_state="accepted")
    assert [i["utt_id"] for i in a["items"]] == [7201] and a["total"] == 1 and a["total_all"] == base["total_all"]
    it = a["items"][0]
    assert it["accepted"] is True and it["succeeded"] is True and it["can_retry"] is False and it["can_accept"] is False and it["retry_state"] == "done"
    assert it["retry"]["audio_url"] == "/audio/test/spk_a/100/7201.flac" and it["retry"]["utt_id"] == 7201 and it["text"] == "채택된 문장"
    assert cenv.client.get(it["retry"]["audio_url"]).status_code == 200
    assert {k["kind"]: k["n"] for k in a["kinds"]} == {"runaway_tail": 1}
    assert a["items"][0]["error"].startswith(ACCEPT_PREFIX)
    sx = cenv.get(limit=100, view_state="succeeded")
    s = {i["utt_id"]: i for i in sx["items"]}
    assert {3005, 7201, 7202} <= set(s) and s[7201]["accepted"] is True and s[7202]["accepted"] is False      # 「재시도 성공」 이력에 채택 행이 HEAD 그대로 남고 accepted 표시만 덧붙는다
    assert s[7201]["retries"] == 1 and s[7201]["retry"]["audio_url"] == "/audio/test/spk_a/100/7201.flac"
    assert cenv.get(limit=100, view_state="accepted", kind="timeout")["total"] == 0
    allv = {i["utt_id"]: i for i in cenv.get(limit=100, all=1)["items"]}
    assert allv[7201]["view_state"] == "hidden" and allv[7201]["accepted"] is True and allv[7202]["accepted"] is False
    assert "error" in cenv.get(400, view_state="done") and "accepted" in cenv.get(400, view_state="x")["error"]


def test_can_accept_needs_audio_url_enabled_account_and_acceptable_row(cenv, accounts):  # noqa: F811
    """can_accept = 기능 켜짐 + acceptable + 재시도 필요/실패/불가 분류 + 소리 주소. 닫힌 행(재시도 불가)도 켜진다(계약 §3-9). 소리 경로가 없거나 음성 폴더가 없으면 꺼진다."""
    _bulk(cenv, [(7301, "runaway_tail", "runaway tail", "none", None, AUDIO_REL.format(u=7301), 10),                       # 재시도 필요 — 켜짐
                 (7302, "silent_audio", REFUSE_PREFIX + "반복 실패(silent_audio) | 원래: silent audio", "failed_again", None, AUDIO_REL.format(u=7302), 11),   # 닫힌 행 — 켜짐
                 (7303, "truncated_audio", REOPEN_PREFIX + "반복 실패(truncated_audio) | 원래: truncated audio", "none", None, AUDIO_REL.format(u=7303), 12),  # 재열기 행 — 켜짐
                 (7304, "runaway_tail", "runaway tail", "none", None, None, 13),                                           # 소리 경로 없음 — 꺼짐
                 (7305, "timeout", "read timed out", "none", None, AUDIO_REL.format(u=7305), 14),                          # 거부 판정 분류 아님 — 꺼짐
                 (7306, "runaway_tail", "runaway tail", "none", 7301, AUDIO_REL.format(u=7306), 15)])                       # 재시도 발화가 있음 — 꺼짐
    d = cenv.get(limit=100)
    by = {i["utt_id"]: i for i in d["items"]}
    assert d["accept_enabled"] is True
    assert {u for u, i in by.items() if i["can_accept"]} == {7301, 7302, 7303}
    assert by[7302]["view_state"] == "refused" and by[7302]["can_retry"] is False and by[7302]["acceptable"] is True
    assert by[7304]["acceptable"] is False and by[7305]["acceptable"] is False and by[7306]["acceptable"] is False
    assert all(i["fail_audio_url"] for u, i in by.items() if i["can_accept"])
    src = kit.make_source(accounts.ro, audio_root=None)                                                       # 음성 폴더가 없으면 소리 주소가 없어 단추가 꺼진다(서버 조건은 그대로 acceptable)
    c = kit.make_app(kit.make_cfg(), [src], retry=RetryWriter(accounts.retry)).test_client()
    d2 = c.get(URL, query_string={"limit": 100}).get_json()
    by2 = {i["utt_id"]: i for i in d2["items"]}
    assert by2[7301]["acceptable"] is True and by2[7301]["fail_audio_url"] is None and by2[7301]["can_accept"] is False
    src.mdb.db.close()


def test_accept_is_off_when_audio_path_column_is_missing_and_never_queries_it(cenv):
    """채택 조건이 읽는 audio_path(v6)가 없는 표에서는 ENUM 이 v7 모양이어도 채택이 꺼지고 그 열을 묻는 쿼리를 내지 않는다(오류도 없다)."""
    cenv.db.call_with_retry(lambda cur: cur.execute("ALTER TABLE utt_failures DROP COLUMN audio_path"))
    try:
        cenv.src.mdb._cache.clear()
        cenv.src.mdb.sql_log.clear()
        d = cenv.get(limit=100)
        assert d["errors"] == [] and d["accept_enabled"] is False and not any(i["can_accept"] or i["acceptable"] for i in d["items"])
        assert not [q for q in cenv.src.mdb.sql_log if "audio_path" in q and "information_schema" not in q.lower()]
        assert _post(cenv, {"utt_ids": [1005]}, 409)
    finally:
        kit.ensure_audio_path_column(cenv.db)


def test_acceptable_probe_failure_turns_off_buttons_only(cenv, monkeypatch):
    """읽기 계정의 정본 SQL 점조회가 실패하면 그 소스의 채택 단추만 꺼진다(목록은 오류 없이 그대로)."""
    _bulk(cenv, [(7701, "runaway_tail", "runaway tail", "none", None, AUDIO_REL.format(u=7701), 10)])
    assert any(i["can_accept"] for i in cenv.get(limit=100)["items"])
    monkeypatch.setattr(mf, "acceptable_ids", lambda m, ids: (_ for _ in ()).throw(RuntimeError("boom")))
    d = cenv.get(limit=100)
    assert d["errors"] == [] and d["total"] > 0 and not any(i["can_accept"] or i["acceptable"] for i in d["items"])


def test_canon_with_top_level_or_selects_the_same_rows_as_its_parenthesized_form(cenv):
    """정본 SQL 에 괄호 없는 최상위 OR 가 있어도 UPDATE·점조회가 utt_id·인프라 조건을 벗어난 행을 잡지 않는다 — 정본을 괄호로 감싸 붙이므로 같은 뜻의 괄호판과 잡는 행이 같다."""
    rows = [(7901, "runaway_tail", "x", "none", None, AUDIO_REL.format(u=7901), 10), (7902, "runaway_tail", "x", "failed_again", None, AUDIO_REL.format(u=7902), 11),
            (7903, "runaway_tail", "x", "failed_again", None, AUDIO_REL.format(u=7903), 12)]
    _bulk(cenv, rows)
    or_sql = "retry_state='none' OR retry_state='failed_again'"          # 감싸지 않으면 `utt_id IN (7901) AND retry_state='none' OR retry_state='failed_again'` 로 모든 failed_again 행이 걸린다
    for sql in (or_sql, "(" + or_sql + ")"):
        with kit.canon_patch("contract", ACCEPTABLE_SQL=sql, acceptable_params=lambda: ()):
            assert mf.acceptable_ids(cenv.src.mdb, [7901]) == {7901}
            assert _post(cenv, {"utt_ids": [7901]})["changed"] == 1
        got = _full_rows(cenv)
        assert [got[u]["retry_state"] for u in (7901, 7902, 7903)] == ["accept_requested", "failed_again", "failed_again"], sql
        cenv.db.call_with_retry(lambda cur: cur.execute("UPDATE utt_failures SET retry_state='none' WHERE utt_id=7901"))


def test_acceptable_ids_asks_canon_sql_verbatim_with_canon_params(cenv):
    """acceptable_ids 는 정본 SQL·정본 파라미터를 그대로 읽기 계정 점조회에 쓴다(utt_id IN + 정본) — 정본 없음·빈 입력은 DB 에 묻지 않는다."""
    m = cenv.src.mdb
    _bulk(cenv, [(7801, "runaway_tail", "runaway tail", "none", None, AUDIO_REL.format(u=7801), 10)])
    m.sql_log.clear()
    assert mf.acceptable_ids(m, [7801, 1005]) == {7801}
    q = [s for s in m.sql_log if s.startswith("SELECT utt_id FROM utt_failures")]
    assert len(q) == 1 and q[0].endswith(" AND (" + kit.ACCEPT_SQL_PARAM + ")") and "utt_id IN (%s,%s)" in q[0]
    m.sql_log.clear()
    assert mf.acceptable_ids(m, []) == set()
    with kit.canon_patch("absent"):
        assert mf.acceptable_ids(m, [7801]) == set()
    assert not m.sql_log


def test_accept_post_error_paths_never_leak_secrets_and_never_change_rows(cenv, monkeypatch, caplog):
    """읽기 DB 를 못 읽으면 503 · 표가 없으면(v4) 409 · 쓰기 계정이 거부당하면 오류 번호만 담은 503 · 정본이 요청 도중 맞지 않게 되면 409 — 어느 경우에도 행은 안 바뀌고 응답·로그에 비밀번호가 없다."""
    _bulk(cenv, [(7601, "runaway_tail", "runaway tail", "none", None, AUDIO_REL.format(u=7601), 10)])
    before = _full_rows(cenv)
    pw = cenv.accounts.retry_password
    with monkeypatch.context() as mp:                                                                         # 읽기 DB 오류
        mp.setattr(mf, "has_table", lambda m: (_ for _ in ()).throw(RuntimeError("boom " + pw)))
        r = _post(cenv, {"utt_ids": [7601]}, 503)
        assert "읽지 못해" in r["error"] and pw not in str(r)
    with monkeypatch.context() as mp:                                                                         # 정본이 확인 뒤에 맞지 않게 됨(경쟁)
        mp.setattr(RetryWriter, "accept", lambda self, *a, **k: (_ for _ in ()).throw(AcceptUnavailable("x")))
        assert "맞지 않" in _post(cenv, {"utt_ids": [7601]}, 409)["error"]
    denied = RetryWriter(cenv.accounts.retry, connect=lambda: (_ for _ in ()).throw(pymysql.err.OperationalError(1142, "UPDATE command denied " + pw)))
    app = kit.make_app(kit.make_cfg(), [cenv.src], retry=denied)                                              # 쓰기 계정 오류(권한 회수 등)
    r = app.test_client().post(ACCEPT_URL, json={"utt_ids": [7601]})
    assert r.status_code == 503 and "1142" in r.get_json()["error"] and pw not in r.get_data(as_text=True) and pw not in caplog.text
    assert _full_rows(cenv) == before
    cenv.db.call_with_retry(lambda cur: cur.execute("DROP TABLE utt_failures"))                               # 표 없음(스키마 v4)
    cenv.src.mdb._cache.clear()
    try:
        assert "표가 없" in _post(cenv, {"utt_ids": [7601]}, 409)["error"]
        assert cenv.get()["accept_enabled"] is False and cenv.get()["has_table"] is False
    finally:
        kit.create_failures_table(cenv.db)
        kit.ensure_audio_path_column(cenv.db)
        kit.set_accept_enum(cenv.db, True)


# ---------------------------------------------------------------- 권한 — 원본 grants 파일 그대로의 계정으로 채택 UPDATE 가 된다


def test_retry_account_from_original_grants_is_enough_for_accept(aenv, accounts):  # noqa: F811
    """원본 schema/grants_synth_mon_retry.sql 그대로 만든 계정(utt_failures SELECT + 세 열 UPDATE)으로 채택 요청이 된다 — UPDATE 는 세 열만 쓰고 WHERE 는 error_kind·audio_path·retry_utt_id·retry_state 를
    읽으므로 표 SELECT 로 충분하다. ① 서버 일반 로그에 이 계정이 낸 문장은 UPDATE 하나(+ 드라이버의 SET NAMES) ② 같은 계정으로 다른 열·삭제·삽입은 서버가 거부 ③ 권한 목록이 문서 그대로."""
    _bulk(aenv, [(7401, "runaway_tail", "runaway tail", "none", None, AUDIO_REL.format(u=7401), 10), (7402, "silent_audio", "silent audio", "failed_again", None, AUDIO_REL.format(u=7402), 11)])
    got = [str(list(r.values())[0]) for r in accounts.admin.call_with_retry(lambda cur: (cur.execute(f"SHOW GRANTS FOR '{accounts.retry_user}'@'%'"), cur.fetchall())[1])]
    assert any("GRANT SELECT, UPDATE (requested_at, requested_by, retry_state) ON" in g.replace("`", "") for g in got) and len(got) == 2        # 권한은 늘리지 않았다
    admin = accounts.admin
    ex = lambda sql: admin.call_with_retry(lambda cur: (cur.execute(sql), cur.fetchall())[1])  # noqa: E731
    ex("SET GLOBAL log_output='TABLE'")
    ex("SET GLOBAL general_log='OFF'")
    ex("TRUNCATE TABLE mysql.general_log")                                                                    # 같은 계정을 쓴 앞 변형의 기록이 섞이지 않게
    ex("SET GLOBAL general_log='ON'")
    try:
        res = _post(aenv, {"utt_ids": [7401, 7402, 1005], "requested_by": "권한시험"})
    finally:
        ex("SET GLOBAL general_log='OFF'")
    assert res["changed"] == 2 and {u: r["retry_state"] for u, r in _full_rows(aenv).items() if u in (7401, 7402, 1005)} == {7401: "accept_requested", 7402: "accept_requested", 1005: "none"}
    logged = ex(f"SELECT command_type AS t, CONVERT(argument USING utf8mb4) AS a FROM mysql.general_log WHERE user_host LIKE '{accounts.retry_user}%'")
    queries = [r["a"] for r in logged if r["t"] == "Query"]
    data = [q for q in queries if q != "SET NAMES utf8mb4"]
    assert queries.count("SET NAMES utf8mb4") == 1 and len(data) == 1 and data[0].startswith("UPDATE utt_failures SET retry_state='accept_requested'"), logged
    assert accounts.retry_password not in "".join(r["a"] for r in logged) and {r["t"] for r in logged} <= {"Connect", "Query", "Quit"}
    rc = accounts.retry

    def as_retry(sql: str) -> None:
        conn = pymysql.connect(host=rc.host, port=rc.port, user=rc.user, password=rc.password, database=rc.database, autocommit=True)
        try:
            with conn.cursor() as cur:
                cur.execute(sql)
        finally:
            conn.close()

    as_retry("UPDATE utt_failures SET requested_by='직접' WHERE utt_id=7401")                                  # 허용된 열은 된다(대조군)
    for denied in ("UPDATE utt_failures SET audio_path=NULL WHERE utt_id=7401", "UPDATE utt_failures SET error='x' WHERE utt_id=7401",
                   "UPDATE utt_failures SET retry_utt_id=7401 WHERE utt_id=7401", "UPDATE utt_failures SET error_kind='other' WHERE utt_id=7401",
                   "DELETE FROM utt_failures WHERE utt_id=7401", "UPDATE utterances SET status='failed'"):
        with pytest.raises(pymysql.err.OperationalError) as ei:
            as_retry(denied)
        assert ei.value.args[0] in (1142, 1143, 1044, 1045), denied
    assert 7401 in _full_rows(aenv) and _full_rows(aenv)[7401]["audio_path"] == AUDIO_REL.format(u=7401)


def test_accept_update_on_v6_enum_is_never_sent_by_the_monitor(cenv):
    """v7 이전 DB 에서는 서버 sql_mode 가 느슨하면 ENUM 밖 값이 빈 글로 저장될 수 있다 — 그래서 모니터가 UPDATE 전에 ENUM 을 확인하고 막는다(409). 쓰기 계정이 낸 문장 틀은 0건."""
    kit.set_accept_enum(cenv.db, False)
    cenv.src.mdb._cache.clear()
    _bulk(cenv, [(7501, "runaway_tail", "runaway tail", "none", None, AUDIO_REL.format(u=7501), 10)])
    before = _full_rows(cenv)
    cenv.writer.sql_log.clear()
    _post(cenv, {"utt_ids": [7501]}, 409)
    assert not [q for q in cenv.writer.sql_log if q.startswith("UPDATE")] and _full_rows(cenv) == before


# ---------------------------------------------------------------- 화면 정적 고정 (js_smoke 는 node 가 있는 곳에서만 돈다)


def _fn(name: str) -> str:
    """페이지 JS 의 함수 본문(다음 최상위 function/var 전까지) — 정적 단언용."""
    head = f"function {name}("
    assert PAGE_HTML.count(head) == 1, name
    rest = PAGE_HTML.split(head, 1)[1]
    return re.split(r"\n(?:function |var |\$\(|document\.|/\* )", rest, maxsplit=1)[0]


def test_page_accept_flow_is_pinned_statically():
    """화면: ① 채택 단추는 소리 주소가 있고 can_accept 인 행에만 켜진다(꺼진 것은 disabled) ② 확인 창은 재시도 창을 재사용하되 문구·대상 API 가 갈린다(채택 = /api/monitoring/accept)
    ③ 문구에 「정상 합성 결과로 데이터에 넣습니다. 되돌리기는 어렵습니다」 ④ 확인 창 문구는 textContent(DB 글이 HTML 로 해석되지 않는다) ⑤ closeRetry 가 모드를 되돌리고 보류 갱신을 실행한다
    ⑥ 갱신 보류 규칙은 그대로(확인 창이 열려 있으면 쉬고 닫을 때 한 번)."""
    st, op, sub, close = _fn("flState"), _fn("openRetry"), _fn("submitRetry"), PAGE_HTML.split("function closeRetry(){", 1)[1].split("}\n", 1)[0]
    assert "data-fl-accept" in st and "it.fail_audio_url" in st and "it.can_accept" in st and "esc(key)" in st and ">실패 아님</button>" in st
    assert "정상 합성 결과로 데이터에 넣습니다. 되돌리기는 어렵습니다" in op and "$('fl-modal-msg').textContent" in op and ".innerHTML" not in op
    assert "fl-modal-msg').innerHTML" not in PAGE_HTML and "fl-modal-title').innerHTML" not in PAGE_HTML
    assert "'/api/monitoring/accept'" in sub and "'/api/monitoring/retry'" in sub and "flMode === 'accept'" in sub
    assert "flMode = 'retry'" in close and "runPendingRefresh()" in close
    assert "$('fl-modal').style.display === 'none'" in PAGE_HTML.split("function runPendingRefresh(){", 1)[1].split("}\n", 1)[0]
    assert "$('fl-modal').style.display === 'none') refresh(false)" in PAGE_HTML                              # 30초 갱신은 확인 창이 열려 있으면 쉰다
    assert 'id="fl-accept-sel"' in PAGE_HTML and '<option value="accepting">채택 중</option>' in PAGE_HTML and '<option value="accepted">채택됨</option>' in PAGE_HTML
    assert "accepting: '채택 중'" in PAGE_HTML and "accepted: '채택됨(문제 없음)'" in PAGE_HTML
    assert "it.accepted ? 'accepted'" in st and "(vs === 'succeeded' || vs === 'accepted')" in st                # 채택됨 행은 단추 대신 정식 위치 소리(기존 succeeded 방식)
