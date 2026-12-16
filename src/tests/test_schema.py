"""DDL 검사 (LLD §3) — KPI-SC-03·DB-07·DB-09."""

from __future__ import annotations

import pytest

from lib import db as dbmod
from lib import repo
from lib.db import apply_schema, split_sql
from lib.errors import DuplicateSpeakerText
from lib.text import text_key
from tests.dbkit import SCHEMA

VERDICT_WORDS = ("pass", "verdict", "reject", "accept", "is_ok")


def test_split_sql_skips_database_statements():
    """CREATE DATABASE·USE 는 건너뛰고 테이블 19개 + 시드 INSERT 2개가 남는다."""
    stmts = split_sql(SCHEMA.read_text(encoding="utf-8"))
    assert not any(s.upper().startswith(("CREATE DATABASE", "USE ")) for s in stmts)
    assert sum(s.upper().startswith("CREATE TABLE") for s in stmts) == 19
    assert sum(s.upper().startswith("INSERT IGNORE") for s in stmts) == 2


def test_no_verdict_column(mdb):
    """KPI-SC-03: utterances 에 판정 컬럼이 없다(D1 — 점수만 저장)."""
    cols = mdb.call_with_retry(lambda cur: (cur.execute(
        "SELECT COLUMN_NAME AS c FROM information_schema.COLUMNS WHERE TABLE_SCHEMA=DATABASE()"
        " AND TABLE_NAME='utterances'"), [r["c"] for r in cur.fetchall()])[1])
    assert "cer" in cols and "spk_sim" in cols
    assert [c for c in cols if any(w in c.lower() for w in VERDICT_WORDS)] == []


def test_ddl_idempotent(fresh_db):
    """KPI-DB-07: DDL 2회 적용 오류 0, 시드 행 중복 0."""
    apply_schema(fresh_db, SCHEMA)
    n = fresh_db.call_with_retry(lambda cur: (cur.execute("SELECT COUNT(*) AS n FROM id_alloc"),
                                              cur.fetchone()["n"])[1])
    assert n == 1


def test_utt_id_range_contiguous(mdb):
    """KPI-DB-09: 배치 발화 utt_id = first_utt_id + seq, 범위 연속·겹침 없음."""
    for k in range(20):   # 같은 화자에게 같은 text_id 는 못 준다(R17) — 배치마다 다른 text_id
        items = tuple(repo.PlannedUtt(f"t{k}_{i}", "가나다라.", None, 4, 0.7) for i in range(5))
        repo.insert_planned_batch(mdb, repo.BatchPlan("inf", "s1", 0, items), "v")

    def q(cur):
        cur.execute("SELECT b.batch_id, b.first_utt_id, b.last_utt_id, MIN(u.utt_id - u.seq) AS base,"
                    " MAX(u.utt_id - u.seq) AS base2, COUNT(*) AS n FROM batches b JOIN utterances u"
                    " ON u.batch_id=b.batch_id GROUP BY b.batch_id ORDER BY b.first_utt_id")
        return cur.fetchall()

    rows = mdb.call_with_retry(q)
    prev_last = 0
    for r in rows:
        assert r["base"] == r["base2"] == r["first_utt_id"]
        assert r["last_utt_id"] - r["first_utt_id"] + 1 == r["n"] == 5
        assert r["first_utt_id"] == prev_last + 1
        prev_last = r["last_utt_id"]


def q(db, sql, args=()):
    """조회(여러 행)."""
    return db.call_with_retry(lambda cur: (cur.execute(sql, args), list(cur.fetchall()))[1])


def test_text_key_matches_sql(mdb):
    """이행 SQL(TEXT_KEY_SQL)과 파이썬(text_key)이 같은 64 비트 키를 낸다 — 한글·긴 text_id(128 자 절단) 포함. 어긋나면 이행으로 채운 기록이 planner 의 조회와 안 맞는다."""
    for t in ("t1", "가나다-1", "trial-r1-17", "x" * 300, "é-ß"):
        got = q(mdb, "SELECT " + dbmod.TEXT_KEY_SQL.format(col="%s") + " AS k", (t[:128],))[0]["k"]
        assert int(got) == text_key(t) < 2 ** 64


def v3_like(db):
    """v3 판 DB 흉내: 발화는 있고 읽은 기록·화자 키는 없으며 샤드는 다 읽어 닫힌 상태. 반환 = 기대하는 (화자, text_id) 집합."""
    pairs = set()
    for k, spk in enumerate(("s1", "s2", "s1", "s3")):
        items = tuple(repo.PlannedUtt(f"u{k}_{i}", "가나다라.", None, 4, 0.7) for i in range(5))
        repo.insert_planned_batch(db, repo.BatchPlan("inf", spk, 0, items), "v")
        pairs |= {(spk, u.text_id) for u in items}
    items = (repo.PlannedUtt("shared", "가나다라.", None, 4, 0.7),)      # 다른 화자가 같은 문장을 읽은 것(재사용)
    for spk in ("s1", "s2"):
        repo.insert_planned_batch(db, repo.BatchPlan("inf", spk, 0, items), "v")
        pairs.add((spk, "shared"))
    repo.register_text_shard(db, "inf", "/a.jsonl", 30)
    repo.register_text_shard(db, "inf", "/empty.jsonl", 0)
    db.call_with_retry(lambda cur: (cur.execute("DELETE FROM speaker_text_used"), cur.execute("DELETE FROM speaker_keys"),
                                    cur.execute("UPDATE text_shards SET status='exhausted', cursor_line=30 WHERE n_lines=30"),
                                    cur.execute("UPDATE schema_meta SET v='3' WHERE k='schema_version'")))
    return pairs


def recorded_pairs(db):
    """읽은 기록을 (화자, text_key) 로."""
    return {(r["speaker_id"], int(r["text_key"])) for r in q(
        db, "SELECT k.speaker_id, t.text_key FROM speaker_text_used t JOIN speaker_keys k ON k.speaker_no=t.speaker_no")}


def test_migration_v3_to_v4_backfills_read_records_and_reopens_shards(mdb):
    """v3 → v4 이행(R17): 이미 있는 발화에서 (화자, text_id) 읽은 기록을 채워야 이행 뒤에도 같은 화자가 같은 문장을 다시 받지 않는다. 멱등, dry-run 은 아무것도 안 바꾼다.
    다 읽어 닫힌 샤드(옛 planner)는 다시 연다 — 바퀴를 돌며 재사용하므로. 줄이 0 인 샤드는 그대로 닫힌 채."""
    pairs = v3_like(mdb)
    want = {(s, text_key(t)) for s, t in pairs}
    assert q(mdb, "SELECT COUNT(*) AS n FROM speaker_text_used")[0]["n"] == 0
    pending = dbmod.migrate_schema(mdb, dry_run=True)
    assert "schema_version:8" in pending and q(mdb, "SELECT v FROM schema_meta")[0]["v"] == "3"      # dry-run: 안 바꾼다
    assert q(mdb, "SELECT COUNT(*) AS n FROM speaker_text_used")[0]["n"] == 0
    changed = dbmod.migrate_schema(mdb)
    assert "speaker_text_used:backfill" in changed and q(mdb, "SELECT v FROM schema_meta")[0]["v"] == "8"
    assert recorded_pairs(mdb) == want
    assert {r["status"] for r in q(mdb, "SELECT status FROM text_shards WHERE n_lines > 0")} == {"open"}
    assert [r["status"] for r in q(mdb, "SELECT status FROM text_shards WHERE n_lines = 0")] == ["exhausted"]
    assert dbmod.migrate_schema(mdb) == []                                                           # 두 번째는 할 일 없음
    with pytest.raises(DuplicateSpeakerText):                                                        # 이행분도 유일 제약이 막는다
        repo.insert_planned_batch(mdb, repo.BatchPlan("inf", "s1", 0, (repo.PlannedUtt("u0_0", "가나다라.", None, 4, 0.7),)), "v")
    # 작은 청크(7 개 utt_id 씩)로 다시 채워도 같다 — 청크 경계가 행을 빠뜨리거나 겹치지 않는다
    mdb.call_with_retry(lambda cur: (cur.execute("DELETE FROM speaker_text_used"), cur.execute("DELETE FROM speaker_keys")))
    out = dbmod.backfill_reuse(mdb, chunk=7)
    assert out["utterances"] == len(pairs) and recorded_pairs(mdb) == want
    assert dbmod.backfill_reuse(mdb, chunk=7)["inserted"] == 0                                       # 멱등


def test_apply_schema_v3_to_v4_end_to_end(mdb):
    """운영 경로(apply_schema = make db-schema): 표 생성 → 기록 채우기 → 버전 6(v3 에서 올라오면 v4 채우기도 한다). 반복 실행해도 같다."""
    pairs = v3_like(mdb)
    dbmod.apply_schema(mdb, SCHEMA)
    assert q(mdb, "SELECT v FROM schema_meta")[0]["v"] == "8" and recorded_pairs(mdb) == {(s, text_key(t)) for s, t in pairs}
    n = q(mdb, "SELECT COUNT(*) AS n FROM speaker_text_used")[0]["n"]
    dbmod.apply_schema(mdb, SCHEMA)
    assert q(mdb, "SELECT COUNT(*) AS n FROM speaker_text_used")[0]["n"] == n
