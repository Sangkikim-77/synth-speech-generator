"""스키마 v8(품질 평가 표 3개) — 이행·롤백·권한·D1·LLD 동기화. 기존 표 ALTER 없음 · 작업자·planner 의 시작 검사 불변 · 롤백이 qc_* 밖을 건드리지 않음."""

from __future__ import annotations

import json
import re

import pytest

from lib import db as dbmod
from lib.db import Db, apply_schema, split_sql
from lib.qc_repo import QC_TABLES, table_counts
from scripts import apply_schema as apply_cli
from scripts import rollback_schema_v8 as rb
from tests.conftest import PROJECT
from tests.dbkit import SCHEMA, mk_config_dict, write_config
from tests.qckit import INFRA, SqlSpy, populate, snapshot

VERDICT_WORDS = ("pass", "verdict", "reject", "accept", "is_ok")



def q(db, sql, args=()):
    """조회."""
    return db.call_with_retry(lambda cur: (cur.execute(sql, args or None), list(cur.fetchall()))[1])


def run(db, sql, args=()):
    """쓰기."""
    db.call_with_retry(lambda cur: cur.execute(sql, args or None))


def to_v7(db):
    """v7 판 DB 흉내: qc_* 표 없음 · schema_version 7."""
    for t in ("qc_speaker_roll", "qc_samples", "qc_runs"):
        run(db, f"DROP TABLE {t}")
    run(db, "UPDATE schema_meta SET v='7' WHERE k='schema_version'")


def no_meta(snap):
    """schema_meta 를 뺀 지문(이행·롤백은 버전 행만 바꾼다)."""
    return {k: v for k, v in snap.items() if k != "schema_meta"}


# ---------------------------------------------------------------- 표 모양


def set_version(db, v):
    """dbkit.reset 은 schema_version 을 '6' 으로 시드한다 — 이 시험이 보는 판으로 맞춘다."""
    run(db, "UPDATE schema_meta SET v=%s WHERE k='schema_version'", (v,))


def test_v8_tables_and_keys(mdb):
    """새 표 3개가 있고 PK 가 제안서 형태다: qc_runs(run_id) · qc_samples(run_id, utt_id) · qc_speaker_roll(run_id, speaker_id, arm). utt_id 로 JOIN 하는 보조 인덱스."""
    pk = {r["t"]: r["cols"] for r in q(mdb, "SELECT TABLE_NAME AS t, GROUP_CONCAT(COLUMN_NAME ORDER BY SEQ_IN_INDEX) AS cols FROM information_schema.STATISTICS"
                                          " WHERE TABLE_SCHEMA=DATABASE() AND INDEX_NAME='PRIMARY' AND TABLE_NAME LIKE 'qc\\_%' GROUP BY TABLE_NAME")}
    assert pk == {"qc_runs": "run_id", "qc_samples": "run_id,utt_id", "qc_speaker_roll": "run_id,speaker_id,arm"}
    idx = {r["i"] for r in q(mdb, "SELECT INDEX_NAME AS i FROM information_schema.STATISTICS WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='qc_samples'")}
    assert {"idx_utt", "idx_speaker_run"} <= idx
    assert dbmod.SCHEMA_VERSION == 8 and dbmod.V8_TABLES == QC_TABLES and "('schema_version', '8')" in SCHEMA.read_text(encoding="utf-8")


def test_no_verdict_column_in_qc_tables(mdb):
    """D1: qc_* 어느 표에도 합격/불합격 판정 열이 없다(점수·측정 플래그만). 플래그 열은 *_flag."""
    cols = q(mdb, "SELECT TABLE_NAME AS t, COLUMN_NAME AS c FROM information_schema.COLUMNS WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME LIKE 'qc\\_%'")
    assert len(cols) > 40
    assert [x for x in cols if any(w in x["c"].lower() for w in VERDICT_WORDS)] == []
    assert {"bad_flag", "leak_flag", "tail_flag", "repeat_flag", "collapse_flag", "empty_flag", "threshold_version", "cer", "cer_a", "cer_b", "cer_c"} <= {x["c"] for x in cols}


def test_qc_tables_do_not_alter_existing_columns(mdb):
    """기존 표(utterances 등)의 열 구성은 v7 과 같다 — qc_* 열이 섞이지 않았고 utterances 의 cer·asr_text·spk_sim·qc_version·qc_at 은 그대로 존재(쓰지 않을 뿐)."""
    cols = {r["c"] for r in q(mdb, "SELECT COLUMN_NAME AS c FROM information_schema.COLUMNS WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='utterances'")}
    assert {"cer", "asr_text", "spk_sim", "qc_version", "qc_at", "pron", "source_id"} <= cols and not any(c.startswith("qc_") and c not in ("qc_version", "qc_at") for c in cols)


# ---------------------------------------------------------------- 이행 v7 → v8


def test_migrate_v7_to_v8_dry_run_and_apply(fresh_db, tmp_path, monkeypatch):
    """v7 DB: dry-run 은 표 3개 + 버전만 알리고 아무것도 안 바꾼다 · 적용은 CREATE 만(ALTER 없음) · 기존 표 지문 불변 · 두 번째는 할 일 없음."""
    db = fresh_db
    populate(db, tmp_path / "a", n_spk=3, write_audio=False)
    to_v7(db)
    assert dbmod.migrate_schema(db, dry_run=True) == [*QC_TABLES, "schema_version:8"]
    assert table_counts(db) == {t: -1 for t in QC_TABLES} and q(db, "SELECT v FROM schema_meta")[0]["v"] == "7"
    before = no_meta(snapshot(db))
    spy = SqlSpy(monkeypatch)
    apply_schema(db, SCHEMA)
    assert not [s for s in spy.stmts if s.upper().startswith("ALTER")]
    bad = [s for s in spy.writes() if not s.upper().startswith(("CREATE TABLE IF NOT EXISTS", "INSERT IGNORE", "UPDATE SCHEMA_META"))]
    assert bad == [], bad
    assert no_meta(snapshot(db)) == before
    assert q(db, "SELECT v FROM schema_meta")[0]["v"] == "8" and table_counts(db) == {t: 0 for t in QC_TABLES}
    assert dbmod.migrate_schema(db, dry_run=True) == [] and dbmod.migrate_schema(db) == []


def test_apply_schema_keeps_existing_qc_rows(mdb):
    """적용을 다시 해도(CREATE IF NOT EXISTS) qc_* 에 쌓인 측정은 그대로다."""
    run(mdb, "INSERT INTO qc_runs (eval_version, kind, arm) VALUES ('e', 'weekly', 'base')")
    rid = q(mdb, "SELECT run_id FROM qc_runs")[0]["run_id"]
    run(mdb, "INSERT INTO qc_samples (run_id, utt_id, speaker_id, arm, threshold_version, cer) VALUES (%s, 5, 's', 'base', 1, 0.5)", (rid,))
    apply_schema(mdb, SCHEMA)
    apply_schema(mdb, SCHEMA)
    assert table_counts(mdb)["qc_runs"] == 1 and q(mdb, "SELECT cer FROM qc_samples")[0]["cer"] == 0.5


def test_runtime_start_check_does_not_ask_for_qc_tables(fresh_db):
    '작업자·planner 의 시작 검사(target=RUNTIME_MIN_SCHEMA_VERSION=6)는 qc_* 표를 묻지 않는다'
    db = fresh_db
    to_v7(db)
    assert dbmod.RUNTIME_MIN_SCHEMA_VERSION == 6
    assert dbmod.migrate_schema(db, dry_run=True, target=dbmod.RUNTIME_MIN_SCHEMA_VERSION) == []
    assert dbmod.migrate_schema(db, dry_run=True, target=7) == []
    assert dbmod.migrate_schema(db, dry_run=True, target=8) == [*QC_TABLES, "schema_version:8"]


def test_v8_pending_does_not_trip_planner_guard():
    """채울 것이 없는 이행이라 apply_schema 의 planner 잠금 가드 대상이 아니다 — 표 3개와 버전 8 이 NO_FILL_PENDING 에 있다."""
    assert set(QC_TABLES) | {"schema_version:8"} <= dbmod.NO_FILL_PENDING and {"utt_failures.audio_path", dbmod.V7_ENUM_ITEM} <= dbmod.NO_FILL_PENDING


def test_apply_cli_v7_to_v8_runs_while_planner_is_active(fresh_db, tmp_path, capsys):
    """planner 가 돌고 있어도(잠금 보유) v7 → v8 은 적용된다(exit 0). 채우기가 필요한 판(v3)은 같은 조건에서 여전히 거부(exit 5) — 대조군."""
    db = fresh_db
    populate(db, tmp_path / "a", n_spk=3, write_audio=False)
    cfg_path, _ = write_config(tmp_path / "c.yaml", mk_config_dict(tmp_path / "a", INFRA))
    holder = Db(db.creds, 1, 5)
    try:
        assert holder.advisory_lock(f"synth_planner:{INFRA}")
        to_v7(db)
        assert apply_cli.main(["--config", str(cfg_path), "--env-file", "none", "--dry-run"]) == 0
        assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["pending"] == [*QC_TABLES, "schema_version:8"]
        assert apply_cli.main(["--config", str(cfg_path), "--env-file", "none"]) == 0
        out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert out["pending_after"] == [] and out["migrated"] == [*QC_TABLES, "schema_version:8"]
        assert q(db, "SELECT v FROM schema_meta")[0]["v"] == "8"
        to_v7(db)
        run(db, "UPDATE schema_meta SET v='3' WHERE k='schema_version'")
        assert apply_cli.main(["--config", str(cfg_path), "--env-file", "none"]) == apply_cli.EXIT_PLANNER_ACTIVE
    finally:
        holder.close()


# ---------------------------------------------------------------- 롤백


def rb_main(cfg_path, *extra):
    """롤백 CLI."""
    return rb.main(["--config", str(cfg_path), "--env-file", "none", *extra])


def test_rollback_dry_run_changes_nothing(mdb, tmp_path, capsys):
    """기본 dry-run: 지울 표와 행 수만 낸다 — 표·버전 그대로."""
    set_version(mdb, '8')
    populate(mdb, tmp_path / "a", n_spk=2, write_audio=False)
    cfg_path, _ = write_config(tmp_path / "c.yaml", mk_config_dict(tmp_path / "a", INFRA))
    run(mdb, "INSERT INTO qc_runs (eval_version, kind, arm) VALUES ('e', 'weekly', 'base')")
    before = snapshot(mdb)
    assert rb_main(cfg_path) == 0
    out = json.loads(capsys.readouterr().out.strip())
    assert out["dry_run"] is True and out["schema_version"] == "8" and out["counts"]["qc_runs"] == 1 and out["executed"] == 0
    assert snapshot(mdb) == before and table_counts(mdb)["qc_runs"] == 1


def test_rollback_confirm_drops_only_qc_tables(mdb, tmp_path, capsys):
    """--confirm: qc_* 3개만 DROP + 버전 7. qc_* 밖 모든 표의 CHECKSUM·행 수 동일(schema_meta 의 버전 행만 다르다). 다시 실행하면 할 일 없음(멱등)."""
    set_version(mdb, '8')
    populate(mdb, tmp_path / "a", n_spk=2, write_audio=False)
    cfg_path, _ = write_config(tmp_path / "c.yaml", mk_config_dict(tmp_path / "a", INFRA))
    run(mdb, "INSERT INTO qc_runs (eval_version, kind, arm) VALUES ('e', 'weekly', 'base')")
    before = no_meta(snapshot(mdb))
    meta_before = q(mdb, "SELECT k, v FROM schema_meta ORDER BY k")
    assert rb_main(cfg_path, "--confirm") == 0
    out = json.loads(capsys.readouterr().out.strip())
    assert out["dry_run"] is False and out["executed"] == 4
    assert table_counts(mdb) == {t: -1 for t in QC_TABLES}
    assert no_meta(snapshot(mdb)) == before
    assert q(mdb, "SELECT v FROM schema_meta WHERE k='schema_version'")[0]["v"] == "7"
    assert [r for r in q(mdb, "SELECT k, v FROM schema_meta ORDER BY k") if r["k"] != "schema_version"] == [r for r in meta_before if r["k"] != "schema_version"]
    assert rb_main(cfg_path, "--confirm") == 0 and "아무것도 하지 않는다" in json.loads(capsys.readouterr().out.strip())["note"]
    apply_schema(mdb, SCHEMA)                                    # 롤백 뒤 다시 이행하면 새 표가 돌아온다(왕복)
    assert table_counts(mdb) == {t: 0 for t in QC_TABLES} and q(mdb, "SELECT v FROM schema_meta WHERE k='schema_version'")[0]["v"] == "8"


def test_rollback_sql_mentions_only_qc_and_version():
    """롤백 SQL 의 모든 문장이 qc_* DROP 이거나 schema_version 한 행의 UPDATE 뿐이다(정적 검사)."""
    stmts = split_sql(rb.ROLLBACK_SQL.read_text(encoding="utf-8"))
    assert len(stmts) == 4
    for s in stmts:
        assert re.fullmatch(r"DROP TABLE IF EXISTS qc_(speaker_roll|samples|runs)", s) or s == "UPDATE schema_meta SET v='7' WHERE k='schema_version' AND v='8'"


def test_rollback_control_mutant_is_caught(mdb, tmp_path, monkeypatch, capsys):
    """뮤턴트(대조): 롤백 SQL 이 qc_* 밖 표(agg_daily)도 DROP 하면 위 지문 비교가 반드시 다르다 — 시험의 구분력."""
    set_version(mdb, '8')
    cfg_path, _ = write_config(tmp_path / "c.yaml", mk_config_dict(tmp_path / "a", INFRA))
    evil = tmp_path / "evil.sql"
    evil.write_text(rb.ROLLBACK_SQL.read_text(encoding="utf-8") + "DROP TABLE IF EXISTS agg_daily;\n", encoding="utf-8")
    monkeypatch.setattr(rb, "ROLLBACK_SQL", evil)
    before = no_meta(snapshot(mdb))
    assert rb_main(cfg_path, "--confirm") == 0
    capsys.readouterr()
    assert "agg_daily" in before and "agg_daily" not in snapshot(mdb) and no_meta(snapshot(mdb)) != before
    apply_schema(mdb, SCHEMA)


def test_rollback_noop_unless_version_8(mdb, tmp_path, capsys):
    """버전이 8 이 아니면(7 이하) 아무것도 하지 않는다 — 우연히 다른 판에서 표를 지우지 않는다."""
    cfg_path, _ = write_config(tmp_path / "c.yaml", mk_config_dict(tmp_path / "a", INFRA))
    run(mdb, "UPDATE schema_meta SET v='7' WHERE k='schema_version'")
    assert rb_main(cfg_path, "--confirm") == 0
    out = json.loads(capsys.readouterr().out.strip())
    assert out["executed"] == 0 and table_counts(mdb)["qc_runs"] == 0


def test_rollback_missing_config_or_db_exit_codes(tmp_path, capsys):
    """설정이 없으면 exit 2."""
    assert rb.main(["--config", str(tmp_path / "none.yaml"), "--env-file", "none"]) == 2


# ---------------------------------------------------------------- 권한·문서 동기화


def test_grants_file_only_qc_tables_no_delete():
    """쓰기 계정 GRANT 는 qc_* 3개 표의 SELECT·INSERT·UPDATE 뿐 — DELETE·다른 표·전역 권한이 없다."""
    text = (PROJECT / "schema" / "grants_synth_qc.sql").read_text(encoding="utf-8")
    grants = [ln for ln in text.splitlines() if ln.startswith("GRANT")]
    assert len(grants) == 3 and {re.search(r"`<DB_NAME>`\.`(\w+)`", g).group(1) for g in grants} == set(QC_TABLES)
    assert all(g.startswith("GRANT SELECT, INSERT, UPDATE ON") for g in grants)
    assert "DELETE" not in "\n".join(ln for ln in text.splitlines() if not ln.startswith("--")) and "*.*" not in "\n".join(grants)


def _ddl(text: str, names: tuple[str, ...]) -> dict[str, str]:
    """SQL 텍스트에서 지정 표의 CREATE TABLE 문(주석 제거·공백 정규화)."""
    out = {}
    for s in split_sql(text):
        m = re.match(r"CREATE TABLE IF NOT EXISTS (\w+)", s)
        if m and m.group(1) in names:
            out[m.group(1)] = " ".join(s.split())
    return out


def test_schema_version_and_qc_tables():
    sql = SCHEMA.read_text(encoding="utf-8")
    assert set(_ddl(sql, QC_TABLES)) == set(QC_TABLES)
    assert "('schema_version', '8')" in sql


def test_split_sql_counts_v8_tables():
    """schema 파일에 CREATE TABLE 이 19개 — v8 표 3개가 들어 있다."""
    stmts = split_sql(SCHEMA.read_text(encoding="utf-8"))
    assert sum(1 for s in stmts if re.match(r"CREATE TABLE IF NOT EXISTS qc_", s)) == 3


@pytest.mark.parametrize("name", ["rollback_v8.sql", "grants_synth_qc.sql"])
def test_ops_sql_files_exist(name):
    """운영 SQL 파일이 있다."""
    assert (PROJECT / "schema" / name).is_file()
