"""참조 문장 고치기(scripts.set_ref_text) — KPI-OP-06(제안) · 캐시 연동 KPI-TT-08(제안). 일회성 MySQL + 가짜 백엔드.

시나리오(`rt`): 화자 s0·s1(대상, 등록 뒤 비활성 — 합성 기록 없음 = `purge_speakers delete` 뒤 상태) · s2(비대상, 활성).
등록은 실제 `register_speakers` CLI(refs.jsonl — 참조 문장 끝에 「그리고 누출」이 붙은 옛 문장)로 한다.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymysql
import pymysql.cursors
import pytest

from lib.db import Db
from lib.errors import ConfigError, DBUnavailable
from lib.tts.base import SpeakerRef
from scripts import purge_speakers as ps
from scripts import register_speakers
from scripts import set_ref_text as sr
from tests.dbkit import mk_config_dict, write_config, write_ref_audio
from tests.test_purge_speakers import _waits, _watch, add, mk_worker, one, rows, run, snapshot_db
from workflows import synth_worker as sw

INFRA = "test-infra"
S0, S1, S2 = "s0", "s1", "s2"
TARGETS = (S0, S1)


def old_text(i: int) -> str:
    """등록 때의 (누출이 붙은) 옛 문장."""
    return f"참조 문장 {i} 입니다. 그리고 누출"


def new_text(i: int) -> str:
    """고친 문장."""
    return f"참조 문장 {i} 입니다."


@dataclass
class Rt:
    """시나리오 핸들."""

    db: Db
    tmp: Path
    cfg_path: Path
    cfg: Any
    refs: Path
    sha: dict[str, str]
    journal: Path


def register(rt_cfg_path: Path, tmp: Path, refs: Path) -> tuple[int, dict]:
    """register_speakers CLI → (종료 코드, 출력 JSON)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = register_speakers.main(["--config", str(rt_cfg_path), "--env-file", str(tmp / "none.env"), "--file", str(refs)])
    return code, json.loads(buf.getvalue().strip().splitlines()[-1])


@pytest.fixture
def rt(tmp_path, mdb):
    """s0·s1 비활성(합성 기록 0) · s2 활성. 환경변수 SSGT_ 는 mdb 가 넣는다."""
    root = tmp_path / "store"
    root.mkdir()
    d = mk_config_dict(root, INFRA)
    d["infra"]["audio_subdir"] = "audio"
    path, cfg = write_config(tmp_path / "config.yaml", d)
    rdir = tmp_path / "refs"
    rdir.mkdir()
    lines = []
    for i, s in enumerate((S0, S1, S2)):
        write_ref_audio(rdir / f"{s}.flac", sec=1.0 + 0.1 * i)
        lines.append(json.dumps({"ref_speaker_id": s, "audio": f"{s}.flac", "ref_text": old_text(i), "platform": "nia_x", "note": i},
                                ensure_ascii=False))
    refs = rdir / "refs.jsonl"
    refs.write_text("\n".join(lines) + "\n", encoding="utf-8")
    code, out = register(path, tmp_path, refs)
    assert code == 0 and out["inserted"] == 3
    run(mdb, "UPDATE speakers SET active=0 WHERE speaker_id IN ('s0','s1')")
    sha = {r["speaker_id"]: r["ref_audio_sha256"] for r in rows(mdb, "SELECT speaker_id, ref_audio_sha256 FROM speakers")}
    return Rt(mdb, tmp_path, path, cfg, refs, sha, tmp_path / "j" / "journal.jsonl")


def write_fixes(path: Path, items: list[dict]) -> Path:
    """입력 JSONL."""
    path.write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in items), encoding="utf-8")
    return path


def fix(rt: Rt, i: int, **over: Any) -> dict:
    """화자 s{i} 의 정상 입력 한 줄(over 로 바꿈)."""
    s = f"s{i}"
    return {"speaker_id": s, "ref_sha256": rt.sha[s], "expected_old_ref_text": old_text(i), "new_ref_text": new_text(i), **over}


def targets_file(rt: Rt, name: str = "fix.jsonl", **over0: Any) -> Path:
    """s0·s1 정상 입력(over0 은 s0 줄에만)."""
    return write_fixes(rt.tmp / name, [fix(rt, 0, **over0), fix(rt, 1)])


def cli(rt: Rt, fixes: Path, *extra: str) -> int:
    """실제 CLI 진입점."""
    return sr.main(["--config", str(rt.cfg_path), "--env-file", str(rt.tmp / "none.env"), "--file", str(fixes), "--journal", str(rt.journal), *extra])


def last_json(out: str) -> dict:
    """출력 마지막 줄 JSON."""
    return json.loads(out.strip().splitlines()[-1])


def texts(db: Db) -> dict[str, str]:
    """{화자: ref_text}."""
    return {r["speaker_id"]: r["ref_text"] for r in rows(db, "SELECT speaker_id, ref_text FROM speakers")}


def journal_lines(rt: Rt) -> list[dict]:
    """감사 기록."""
    return [json.loads(x) for x in rt.journal.read_text(encoding="utf-8").splitlines()] if rt.journal.exists() else []


# ---------------------------------------------------------------- 입력 검증 (DB 없음)


@pytest.mark.parametrize("line,frag", [
    ("{not json", "JSON 아님"),
    ("[1, 2]", "JSON 객체가 아니다"),
    ('{"speaker_id": "a", "ref_sha256": "' + "a" * 64 + '", "expected_old_ref_text": "x"}', "키 없음"),
    ('{"speaker_id": "a b", "ref_sha256": "' + "a" * 64 + '", "expected_old_ref_text": "x", "new_ref_text": "y"}', "speaker_id 형식"),
    ('{"speaker_id": "a", "ref_sha256": "' + "A" * 64 + '", "expected_old_ref_text": "x", "new_ref_text": "y"}', "소문자 16진 64자"),
    ('{"speaker_id": "a", "ref_sha256": "abc", "expected_old_ref_text": "x", "new_ref_text": "y"}', "소문자 16진 64자"),
    ('{"speaker_id": "a", "ref_sha256": "' + "a" * 64 + '", "expected_old_ref_text": null, "new_ref_text": "y"}', "expected_old_ref_text 는 문자열"),
    ('{"speaker_id": "a", "ref_sha256": "' + "a" * 64 + '", "expected_old_ref_text": "x", "new_ref_text": ""}', "new_ref_text 가 비었다"),
    ('{"speaker_id": "a", "ref_sha256": "' + "a" * 64 + '", "expected_old_ref_text": "x", "new_ref_text": " \\t "}', "new_ref_text 가 비었다"),
    ('{"speaker_id": "a", "ref_sha256": "' + "a" * 64 + '", "expected_old_ref_text": "x", "new_ref_text": 3}', "new_ref_text 가 비었다"),
    ('{"speaker_id": "a", "ref_sha256": "' + "a" * 64 + '", "expected_old_ref_text": "x", "new_ref_text": "x"}', "바꿀 것이 없다"),
])
def test_read_fixes_rejects_bad_lines(tmp_path, line, frag):
    """KPI-OP-06: 형식이 틀린 줄이 하나라도 있으면 파일 전체 거부(ConfigError — 줄 번호와 사유)."""
    good = json.dumps({"speaker_id": "ok", "ref_sha256": "b" * 64, "expected_old_ref_text": "x", "new_ref_text": "y"})
    p = tmp_path / "f.jsonl"
    p.write_text(good + "\n" + line + "\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=frag) as e:
        sr.read_fixes(p)
    assert "2행" in str(e.value)


def test_read_fixes_ok_dup_empty_missing(tmp_path):
    """정상 줄(그 밖의 키 무시·빈 줄 무시·값 그대로) · 중복 id · 빈 파일 · 없는 파일."""
    row = {"speaker_id": "a", "ref_sha256": "c" * 64, "expected_old_ref_text": " 옛 ", "new_ref_text": " 새 문장 ", "reason": "누출"}
    p = write_fixes(tmp_path / "f.jsonl", [row])
    p.write_text(p.read_text(encoding="utf-8") + "\n\n", encoding="utf-8")
    assert sr.read_fixes(p) == [sr.Fix("a", "c" * 64, " 옛 ", " 새 문장 ")]          # 앞뒤 공백을 지우지 않는다(등록과 같다)
    with pytest.raises(ConfigError, match="중복 speaker_id a"):
        sr.read_fixes(write_fixes(tmp_path / "d.jsonl", [row, row]))
    (tmp_path / "e.jsonl").write_text("\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="한 줄도 없다"):
        sr.read_fixes(tmp_path / "e.jsonl")
    with pytest.raises(ConfigError, match="파일 없음"):
        sr.read_fixes(tmp_path / "none.jsonl")


def test_new_text_rule_is_the_register_rule():
    """new_ref_text 규칙 = 등록(ICL) 규칙 — 같은 함수(`register_speakers.has_ref_text`)를 쓴다: 공백만이면 둘 다 거부, 공백이 섞인 문장은 둘 다 통과."""
    for t, ok in (("", False), ("   ", False), ("\t\n", False), (None, False), (3, False), (" 가 ", True), ("가", True)):
        assert register_speakers.has_ref_text(t) is ok
        obj = {"speaker_id": "a", "ref_audio": "/x.flac", "ref_text": t}
        if ok:
            assert register_speakers.parse_ref(obj, "icl", check_audio=False)[0].ref_text == t
        else:
            with pytest.raises(ValueError, match="ref_text 없음"):
                register_speakers.parse_ref(obj, "icl", check_audio=False)
    assert sr.has_ref_text is register_speakers.has_ref_text


# ---------------------------------------------------------------- dry-run · confirm


def test_dry_run_reports_and_changes_nothing(rt, capsys):
    """KPI-OP-06: dry-run 은 화자마다 옛 문장 → 새 문장을 보여 주고 DB 를 하나도 바꾸지 않는다 · 감사 기록 없음 · exit 0."""
    f = targets_file(rt)
    db0 = snapshot_db(rt.db)
    capsys.readouterr()
    assert cli(rt, f) == 0
    out = capsys.readouterr().out
    assert "DRY-RUN" in out and "바꿀 것 2" in out and f"「{old_text(0)}」 → 「{new_text(0)}」" in out and "--confirm" in out
    j = last_json(out)
    assert (j["mode"], j["change"], j["already"], j["refused"], j["exit"]) == ("dry-run", 2, 0, 0, 0)
    assert {x["speaker_id"]: (x["before"], x["after"], x["ref_audio_sha256"]) for x in j["items"]} == {
        s: (old_text(i), new_text(i), rt.sha[s]) for i, s in enumerate(TARGETS)}
    assert snapshot_db(rt.db) == db0 and not rt.journal.exists()


def test_dry_run_runs_in_read_only_session(rt, monkeypatch):
    """dry-run 판정은 읽기 전용 세션에서만 돈다 — 판정 코드가 쓰기를 시도해도 MySQL 이 막는다(1792 → exit 3, 무변경)."""
    def evil(cur, *a, **k):
        cur.execute("DELETE FROM speakers")

    monkeypatch.setattr(sr, "assess", evil)
    with pytest.raises(pymysql.err.OperationalError) as e:
        ps.read_only(rt.db.creds, 5, lambda cur: sr.assess(cur, INFRA, []))
    assert e.value.args[0] == 1792
    assert cli(rt, targets_file(rt)) == 3 and one(rt.db, "SELECT COUNT(*) FROM speakers") == 3


def test_confirm_changes_only_ref_text_of_targets_then_idempotent(rt, capsys):
    """KPI-OP-06: --confirm 은 대상 speakers.ref_text 만 바꾼다(다른 열·active·다른 화자·다른 모든 표 무변경 · 값은 글자 그대로 — 뒤 공백 포함) ·
    감사 기록에 sha256·옛 문장·새 문장·입력 sha256 · 다시 실행하면 「이미 새 문장」(무변경, exit 0)."""
    tail = new_text(1) + " "                                                    # 뒤 공백도 그대로(utf8mb4_unicode_ci 의 PAD SPACE 비교에 기대지 않는다)
    f = write_fixes(rt.tmp / "fix.jsonl", [fix(rt, 0), fix(rt, 1, new_ref_text=tail)])
    spk0 = {r["speaker_id"]: r for r in rows(rt.db, "SELECT * FROM speakers")}
    rest0 = snapshot_db(rt.db, exclude=("speakers",))
    capsys.readouterr()
    assert cli(rt, f, "--confirm") == 0
    j = last_json(capsys.readouterr().out)
    assert (j["mode"], j["committed"], j["change"], j["exit"]) == ("confirm", True, 2, 0)
    spk1 = {r["speaker_id"]: r for r in rows(rt.db, "SELECT * FROM speakers")}
    want = {S0: new_text(0), S1: tail, S2: old_text(2)}
    for s, r in spk1.items():
        assert r["ref_text"] == want[s]
        assert {k: v for k, v in r.items() if k != "ref_text"} == {k: v for k, v in spk0[s].items() if k != "ref_text"}, s
    assert snapshot_db(rt.db, exclude=("speakers",)) == rest0
    (rec,) = journal_lines(rt)
    assert rec["tool"] == "set_ref_text" and rec["exit"] == 0 and rec["committed"] is True and rec["infra_id"] == INFRA
    assert rec["file_sha256"] == hashlib.sha256(f.read_bytes()).hexdigest() and rec["refused"] == [] and rec["already"] == []
    assert rec["changed"] == [{"speaker_id": S0, "ref_audio_sha256": rt.sha[S0], "before": old_text(0), "after": new_text(0)},
                              {"speaker_id": S1, "ref_audio_sha256": rt.sha[S1], "before": old_text(1), "after": tail}]
    db1 = snapshot_db(rt.db)
    assert cli(rt, f, "--confirm") == 0                                         # 멱등
    j = last_json(capsys.readouterr().out)
    assert (j["already"], j["change"]) == (2, 0) and snapshot_db(rt.db) == db1
    rec2 = journal_lines(rt)[1]
    assert rec2["committed"] is True and rec2["changed"] == [] and rec2["already"] == [S0, S1]


def test_whitespace_is_significant(rt, capsys):
    """KPI-OP-06: 문장 비교는 글자 그대로다 — DB 문장 뒤 공백 하나가 달라도 「옛 문장 불일치」로 거부, 새 문장 뒤 공백 하나만 달라도 「이미 새 문장」이 아니라 바꾼다
    (MySQL utf8mb4_unicode_ci 의 PAD SPACE 비교였다면 둘 다 같다고 본다)."""
    run(rt.db, "UPDATE speakers SET ref_text=%s WHERE speaker_id='s0'", (old_text(0) + " ",))
    assert cli(rt, write_fixes(rt.tmp / "a.jsonl", [fix(rt, 0)])) == 4
    assert "expected_old_ref_text 와 다르다" in capsys.readouterr().out
    run(rt.db, "UPDATE speakers SET ref_text=%s WHERE speaker_id='s1'", (new_text(1),))
    f = write_fixes(rt.tmp / "b.jsonl", [fix(rt, 1, expected_old_ref_text=new_text(1), new_ref_text=new_text(1) + " ")])
    assert cli(rt, f, "--confirm") == 0 and texts(rt.db)[S1] == new_text(1) + " "
    assert journal_lines(rt)[0]["changed"][0]["after"] == new_text(1) + " "


def test_speaker_rows_locked_against_concurrent_activation(rt, monkeypatch):
    """KPI-OP-06: 쓰기 트랜잭션은 대상 speakers 행을 잠근 채 검사·UPDATE 한다 — 그 사이 다른 세션의 활성화(active=1)는 우리 커밋까지 기다린다
    (잠그지 않으면 활성화가 먼저 커밋돼 「비활성일 때만」 조건이 검사 뒤에 깨진 채로 문장을 바꾼다)."""
    st: dict[str, Any] = {}
    orig = ps.residual

    def activate_then_count(cur, speakers):                                     # 검사 도중(쓰기 트랜잭션 안)에 다른 세션이 활성화를 시도
        if not st:
            st["t"] = threading.Thread(target=lambda: st.__setitem__("n", run(rt.db, "UPDATE speakers SET active=1 WHERE speaker_id='s1'")))
            st["t"].start()
            st["waits"] = _watch(rt.db, 1.0)
        return orig(cur, speakers)

    monkeypatch.setattr(ps, "residual", activate_then_count)
    assert cli(rt, targets_file(rt), "--confirm") == 0
    st["t"].join(30)
    assert st["waits"] > 0 and st["n"] == 1 and texts(rt.db)[S1] == new_text(1)


def raw_conn(db: Db) -> Any:
    """시험용 별도 세션(자동 커밋 끔) — 다른 세션이 행을 잡은 상태를 만든다."""
    c = db.creds
    return pymysql.connect(host=c.host, port=c.port, user=c.user, password=c.password, database=c.database, autocommit=False,
                           cursorclass=pymysql.cursors.DictCursor, connect_timeout=10)


def _wait_for_lock_wait(db: Db, sec: float = 10.0) -> bool:
    """다른 세션의 잠금 대기가 생길 때까지(최대 sec)."""
    t_end = time.monotonic() + sec
    while time.monotonic() < t_end:
        if _waits(db) > 0:
            return True
        time.sleep(0.05)
    return False


def test_lock_order_speakers_before_bins(rt):
    """SRT-02: 잠금 순서는 speakers 행 → agg_speaker_bin 행이다 — 다른 세션이 대상 구간 행을 잡고 있어 도구가 기다리는 동안 그 화자의 speakers 행은
    **이미** 잠겨 있다(`FOR UPDATE NOWAIT` → 3572) · 대상 아닌 화자 행은 안 잠긴다(대조군) · 잡은 세션이 풀면 그대로 끝난다(exit 0)."""
    f = targets_file(rt)
    hold = raw_conn(rt.db)
    probe = raw_conn(rt.db)
    res: dict[str, int] = {}
    t = threading.Thread(target=lambda: res.__setitem__("code", cli(rt, f, "--confirm")))
    try:
        hold.cursor().execute("SELECT speaker_id FROM agg_speaker_bin WHERE speaker_id='s0' FOR UPDATE")
        t.start()
        assert _wait_for_lock_wait(rt.db)                                       # 도구가 구간 행에서 기다리는 중
        pc = probe.cursor()
        with pytest.raises(pymysql.err.OperationalError) as e:
            pc.execute("SELECT speaker_id FROM speakers WHERE speaker_id='s0' FOR UPDATE NOWAIT")
        assert e.value.args[0] == 3572
        pc.execute("SELECT speaker_id FROM speakers WHERE speaker_id='s2' FOR UPDATE NOWAIT")
        assert pc.fetchone()["speaker_id"] == S2
        probe.rollback()
    finally:
        hold.rollback()
        hold.close()
        probe.close()
    t.join(60)
    assert res["code"] == 0 and texts(rt.db)[S0] == new_text(0)


def test_already_wins_over_active_and_batches(rt, capsys):
    """SRT-03: 검사 순서 — 「이미 새 문장」은 active·합성 기록 검사보다 먼저다. 고친 뒤 활성화하고 배치가 생긴 화자에 같은 입력을 다시 돌려도
    거부가 아니라 「이미 새 문장」(dry-run·--confirm exit 0, 무변경)."""
    f = targets_file(rt)
    assert cli(rt, f, "--confirm") == 0
    run(rt.db, "UPDATE speakers SET active=1 WHERE speaker_id IN ('s0','s1')")
    add(rt.db, rt.cfg, S0, 2, "after-fix")
    db0 = snapshot_db(rt.db)
    capsys.readouterr()
    assert cli(rt, f) == 0
    j = last_json(capsys.readouterr().out)
    assert (j["already"], j["refused"], j["change"]) == (2, 0, 0)
    assert cli(rt, f, "--confirm") == 0 and snapshot_db(rt.db) == db0
    assert journal_lines(rt)[-1]["already"] == [S0, S1]


def test_lock_wait_timeout_refuses_and_journals(rt, monkeypatch):
    """SRT-04: 잠금 대기 초과(1205)가 재시도 뒤에도 계속되면 exit 4 · 무변경 · 감사 기록 committed=false·error 「잠금 대기 초과」 — 실제 잠금으로 재현."""
    monkeypatch.setattr(sr, "LOCK_WAIT_SEC", 1)
    monkeypatch.setattr(sr, "TX_RETRIES", 0)
    f = targets_file(rt)
    db0 = snapshot_db(rt.db)
    hold = raw_conn(rt.db)
    try:
        hold.cursor().execute("SELECT speaker_id FROM agg_speaker_bin WHERE speaker_id='s1' FOR UPDATE")
        assert cli(rt, f, "--confirm") == 4
    finally:
        hold.rollback()
        hold.close()
    assert snapshot_db(rt.db) == db0
    (rec,) = journal_lines(rt)
    assert rec["exit"] == 4 and rec["committed"] is False and rec["changed"] == [] and "잠금 대기 초과" in rec["error"]


def test_lock_timeout_with_db_down_for_redisplay_still_journals(rt, monkeypatch):
    """잠금 대기 초과 뒤 화자별 사유를 보여 주려는 재판정(표시용)이 DB 오류로 실패해도 exit 4 그대로 · 기록 한 줄(사유 목록만 빠짐)."""
    def timeout(*a, **k):
        raise ps.LockTimeout("잠금 대기 초과·교착 1회: 시험")

    orig = sr.assess

    def down_outside(cur, infra, fixes, lock=False):
        if not lock:
            raise DBUnavailable("재판정 중 DB 끊김")
        return orig(cur, infra, fixes, lock)

    monkeypatch.setattr(ps, "run_tx", timeout)
    monkeypatch.setattr(sr, "assess", down_outside)
    assert cli(rt, targets_file(rt), "--confirm") == 4
    (rec,) = journal_lines(rt)
    assert rec["exit"] == 4 and rec["committed"] is False and rec["refused"] == [] and "잠금 대기 초과" in rec["error"]


def test_journal_refused_list_is_the_locked_decision(rt, monkeypatch):
    """SRT-07: 거부면 기록·출력의 거부 목록은 잠근 상태의 판정이다 — 잠금 밖에서 다시 판정한 결과(여기서는 일부러 다르게 만든 것)를 쓰지 않는다."""
    _make_state(rt, "pending", S1)
    orig = sr.assess

    def outside_differs(cur, infra, fixes, lock=False):
        items = orig(cur, infra, fixes, lock)
        if not lock:                                                            # 잠금 밖 판정만 바꿔 놓는다(재판정을 쓰면 기록이 이것을 따른다)
            for x in items:
                x["status"], x["reasons"] = "change", []
        return items

    monkeypatch.setattr(sr, "assess", outside_differs)
    assert cli(rt, targets_file(rt), "--confirm") == 4
    (rec,) = journal_lines(rt)
    assert [x["speaker_id"] for x in rec["refused"]] == [S1] and "'batches'" in rec["refused"][0]["reasons"][0]


def _make_state(rt: Rt, case: str, spk: str = S0) -> None:
    """화자 spk 에 거부 사유 하나를 만든다(다른 대상 화자는 정상)."""
    if case == "active":
        run(rt.db, "UPDATE speakers SET active=1 WHERE speaker_id=%s", (spk,))
    elif case == "old_mismatch":
        run(rt.db, "UPDATE speakers SET ref_text='누가 그 사이 고침' WHERE speaker_id=%s", (spk,))
    elif case == "other_infra":
        run(rt.db, "UPDATE speakers SET infra_id='other-infra' WHERE speaker_id=%s", (spk,))
    elif case in ("pending", "synth_running", "synthesized"):
        bid = add(rt.db, rt.cfg, spk, 3, case)
        if case == "synth_running":
            run(rt.db, "UPDATE batches SET status='synth_running', claim_token='t', worker_id='w', claimed_at=NOW(), heartbeat_at=NOW()"
                       " WHERE batch_id=%s", (bid,))
        elif case == "synthesized":
            assert mk_worker(rt.cfg, rt.db, f"{INFRA}/n/g0/p1/rt").run(once=True) == 0
            assert one(rt.db, "SELECT status FROM batches WHERE batch_id=%s", (bid,)) == "synthesized"
    elif case == "used_only":
        run(rt.db, "INSERT INTO speaker_keys (speaker_id) VALUES (%s)", (spk,))
        run(rt.db, "INSERT INTO speaker_text_used (speaker_no, text_key) SELECT speaker_no, 7 FROM speaker_keys WHERE speaker_id=%s", (spk,))
    elif case == "exhausted":
        run(rt.db, "INSERT INTO speaker_keys (speaker_id, exh_lines) VALUES (%s, 5)", (spk,))
    elif case == "failure_only":
        run(rt.db, "INSERT INTO utt_failures (utt_id, infra_id, batch_id, speaker_id, text_id, error, error_kind, est_sec, n_syllables, failed_at)"
                   " VALUES (99999, %s, 1, %s, 'x', 'e', 'other', 1, 6, NOW())", (INFRA, spk))
    elif case == "agg_nonzero":
        run(rt.db, "UPDATE agg_speaker_bin SET synth_sec=1 WHERE speaker_id=%s AND bin_id=2", (spk,))


REFUSAL_CASES = {
    "sha_mismatch": "sha256 이 입력과 다르다", "old_mismatch": "expected_old_ref_text 와 다르다", "active": "active=1",
    "pending": "'batches'", "synth_running": "'batches'", "synthesized": "'batches'", "used_only": "'speaker_text_used'",
    "exhausted": "'speaker_keys_exhausted'", "failure_only": "'utt_failures'", "agg_nonzero": "'agg_speaker_bin_nonzero'",
    "missing": "DB 에 없음", "other_infra": "다른 인프라"}


@pytest.mark.parametrize("pos", [0, 1], ids=["first_line", "second_line"])
@pytest.mark.parametrize("case", list(REFUSAL_CASES))
def test_refusals_change_nothing(rt, case, pos, capsys):
    """KPI-OP-06: 한 명이라도 거부면(sha 불일치·옛 문장 불일치·active=1·배치(pending·점유·합성 완료)·읽은 기록·소진 표시·실패 행·0 아닌 구간 행·DB 에 없음·다른 인프라)
    dry-run·--confirm 모두 exit 4 · 정상인 다른 화자도 안 바뀐다(전부 아니면 전무) · 감사 기록 committed=false·changed 빈 목록·거부 사유.
    거부 화자를 파일의 첫 줄·둘째 줄 양쪽에 둔다(SRT-05 — 둘째 이후 화자의 검사를 건너뛰는 결함이 첫 줄 시험만으로는 안 잡힌다)."""
    over = {"ref_sha256": "0" * 64} if case == "sha_mismatch" else {"speaker_id": "ghost"} if case == "missing" else {}
    f = write_fixes(rt.tmp / "fix.jsonl", [fix(rt, i, **(over if i == pos else {})) for i in (0, 1)])
    _make_state(rt, case, f"s{pos}")
    sid = "ghost" if case == "missing" else f"s{pos}"
    db0 = snapshot_db(rt.db)
    capsys.readouterr()
    assert cli(rt, f) == 4
    j = last_json(capsys.readouterr().out)
    bad = {x["speaker_id"]: x for x in j["items"] if x["status"] == "refused"}
    assert set(bad) == {sid} and REFUSAL_CASES[case] in "; ".join(bad[sid]["reasons"]) and j["change"] == 1
    assert cli(rt, f, "--confirm") == 4
    out = capsys.readouterr().out
    assert "아무것도 안 바꿈" in out and "바꿈:" not in out
    assert snapshot_db(rt.db) == db0
    (rec,) = journal_lines(rt)
    assert rec["exit"] == 4 and rec["committed"] is False and rec["changed"] == [] and [x["speaker_id"] for x in rec["refused"]] == [sid]
    assert REFUSAL_CASES[case] in rec["error"]


def _apply(rt: Rt, fixes: list[sr.Fix]) -> list[dict]:
    rw = ps.make_rw_db(rt.db.creds, 2, 10)
    try:
        return ps.run_tx(rw, lambda cur: sr.apply(cur, INFRA, fixes), 0)
    finally:
        rw.close()


@pytest.mark.parametrize("change", ["late_batch", "text_changed", "activated"])
def test_apply_rechecks_under_lock(rt, change):
    """KPI-OP-06: 판정(잠금 없음) 뒤 배치가 생기거나 문장·active 가 바뀌면 쓰기 트랜잭션 안 재검사가 거부한다(롤백 — s1 도 무변경)."""
    fixes = sr.read_fixes(targets_file(rt))
    items = rt.db.call_with_retry(lambda cur: sr.assess(cur, INFRA, fixes))
    assert [x["status"] for x in items] == ["change", "change"]
    if change == "late_batch":
        add(rt.db, rt.cfg, S0, 2, "late")
    elif change == "text_changed":
        run(rt.db, "UPDATE speakers SET ref_text='다른 세션이 고침' WHERE speaker_id='s1'")
    else:
        run(rt.db, "UPDATE speakers SET active=1 WHERE speaker_id='s0'")
    db0 = snapshot_db(rt.db)
    with pytest.raises(ps.Refused):
        _apply(rt, fixes)
    assert snapshot_db(rt.db) == db0


def test_late_planner_batch_waits_for_commit_and_gets_new_text(rt, monkeypatch):
    """KPI-OP-06·TT-08: 우리가 대상 구간 행을 잠근 뒤 들어온 planner 배치 삽입(지난 tick)은 그 행에서 기다렸다가 우리 커밋 뒤에 들어간다 —
    그 배치를 집는 작업자는 **새 문장**으로 프롬프트를 만든다(옛 문장으로 합성될 창이 없다)."""
    st: dict[str, Any] = {}
    orig = ps.residual

    def race_then_count(cur, speakers):                                         # 잠근 뒤·합성 기록 세기 직전(쓰기 트랜잭션 안)에 끼워 넣는다
        if not st:
            st["t"] = threading.Thread(target=lambda: st.__setitem__("bid", add(rt.db, rt.cfg, S0, 2, "race")))
            st["t"].start()
            st["waits"] = _watch(rt.db, 1.0)
        return orig(cur, speakers)

    monkeypatch.setattr(ps, "residual", race_then_count)
    assert cli(rt, targets_file(rt), "--confirm") == 0
    st["t"].join(30)
    assert st["waits"] > 0 and texts(rt.db)[S0] == new_text(0)
    assert one(rt.db, "SELECT COUNT(*) FROM batches WHERE batch_id=%s AND status='pending'", (st["bid"],)) == 1
    worker = mk_worker(rt.cfg, rt.db, f"{INFRA}/n/g0/p1/race")
    seen: list[str | None] = []
    build = worker.adapter.build_prompt
    monkeypatch.setattr(worker.adapter, "build_prompt", lambda ref: (seen.append(ref.ref_text), build(ref))[1])
    assert worker.run(once=True) == 0 and seen == [new_text(0)]


# ---------------------------------------------------------------- 종단: purge → 문장 고치기 → activate → 같은 작업자가 새 문장으로


def test_flow_purge_fix_activate_live_worker_uses_new_text(rt, monkeypatch, capsys):
    """KPI-OP-06·TT-08 종단: 활성 화자 s2 가 합성 중(작업자 캐시에 옛 문장 프롬프트) → purge_speakers deactivate·cancel·delete → set_ref_text --confirm →
    purge check --refs(원래 refs.jsonl — 옛 문장) exit 0 · activate --refs exit 0(activate 는 sha 만 본다) → 원래 refs 로 다시 등록해도 exists(문장 되돌아가지 않음) →
    **재시작 안 한 같은 작업자**가 새 배치를 새 문장 프롬프트로 합성(캐시 키에 문장 — 새 키로 다시 만듦)."""
    worker = mk_worker(rt.cfg, rt.db, f"{INFRA}/n/g0/p1/flow")
    seen: list[str | None] = []
    build = worker.adapter.build_prompt
    monkeypatch.setattr(worker.adapter, "build_prompt", lambda ref: (seen.append(ref.ref_text), build(ref))[1])
    add(rt.db, rt.cfg, S2, 3, "before")
    assert worker.run(once=True) == 0 and seen == [old_text(2)]
    ids = rt.tmp / "ids.txt"
    ids.write_text("s2\n", encoding="utf-8")

    def purge(phase: str, *extra: str) -> int:
        return ps.main([phase, "--config", str(rt.cfg_path), "--env-file", str(rt.tmp / "none.env"), "--speaker-file", str(ids),
                        "--journal", str(rt.tmp / "pj.jsonl"), "--settle-sec", "0", "--poll-sec", "0.1", *extra])

    f = write_fixes(rt.tmp / "fix2.jsonl", [fix(rt, 2)])
    assert cli(rt, f, "--confirm") == 4                                         # 활성·합성 기록 — 거부(대조군)
    assert purge("deactivate", "--confirm") == 0 and purge("cancel", "--confirm") == 0 and purge("delete", "--confirm") == 0
    assert purge("check") == 0
    assert cli(rt, f, "--confirm") == 0 and texts(rt.db)[S2] == new_text(2)
    assert purge("check", "--refs", str(rt.refs)) == 0                          # refs.jsonl 의 문장은 옛 것 — check 는 sha 만 본다
    assert purge("activate", "--confirm", "--refs", str(rt.refs)) == 0
    assert one(rt.db, "SELECT active FROM speakers WHERE speaker_id='s2'") == 1
    code, out = register(rt.cfg_path, rt.tmp, rt.refs)
    assert code == 0 and out["exists"] == 3 and texts(rt.db)[S2] == new_text(2)   # 같은 sha 면 exists — 옛 문장으로 되돌아가지 않는다
    builds0 = worker.prompts.builds
    add(rt.db, rt.cfg, S2, 3, "after")
    assert worker.run(once=True) == 0 and seen == [old_text(2), new_text(2)]
    assert worker.prompts.builds == builds0 + 1
    keys = [k for k in worker.prompts._d if k[3] == S2]
    assert {k[5] for k in keys} == {old_text(2), new_text(2)} and {k[4] for k in keys} == {rt.sha[S2]}
    assert one(rt.db, "SELECT COUNT(*) FROM batches WHERE speaker_id='s2' AND status='synthesized'") == 1


# ---------------------------------------------------------------- 설정·기록·DB 오류 · 커밋 직전/뒤 실패


def test_config_and_journal_errors_touch_nothing(rt, tmp_path, caplog):
    """exit 2(DB 를 건드리기 전): 입력 위반 · 파일 없음 · --confirm 의 빈 기록 경로(「감사 기록이 필수」) · 열 수 없는 기록 경로 · 오래된 스키마."""
    db0 = snapshot_db(rt.db)
    bad = write_fixes(tmp_path / "bad.jsonl", [fix(rt, 0, new_ref_text="  ")])
    assert cli(rt, bad, "--confirm") == 2
    assert cli(rt, tmp_path / "none.jsonl") == 2
    f = targets_file(rt)
    caplog.clear()
    assert sr.main(["--config", str(rt.cfg_path), "--env-file", str(rt.tmp / "none.env"), "--file", str(f), "--journal", "", "--confirm"]) == 2
    assert "감사 기록이 필수" in caplog.text
    (tmp_path / "afile").write_text("x", encoding="utf-8")
    assert sr.main(["--config", str(rt.cfg_path), "--env-file", str(rt.tmp / "none.env"), "--file", str(f),
                    "--journal", str(tmp_path / "afile" / "j.jsonl"), "--confirm"]) == 2
    assert snapshot_db(rt.db) == db0 and not rt.journal.exists()
    run(rt.db, "UPDATE schema_meta SET v='5' WHERE k='schema_version'")
    assert cli(rt, f) == 2 and not rt.journal.exists()                         # dry-run 은 기록하지 않는다
    assert cli(rt, f, "--confirm") == 2
    run(rt.db, "UPDATE schema_meta SET v='6' WHERE k='schema_version'")
    assert snapshot_db(rt.db) == db0
    (rec,) = journal_lines(rt)                                                  # 기록 파일을 연 뒤의 --confirm 은 스키마 미달도 한 줄(v1.30)
    assert rec["exit"] == 2 and rec["committed"] is False and "스키마 v5" in rec["error"]


def test_db_unavailable_exit_3(rt, monkeypatch):
    """DB 불가 → exit 3. dry-run 은 기록 없음 · --confirm 은 기록 한 줄(committed=false — SRT-01)."""
    def down(*a, **k):
        raise DBUnavailable("down")

    monkeypatch.setattr(ps, "read_only", down)
    assert cli(rt, targets_file(rt)) == 3 and not rt.journal.exists()
    assert cli(rt, targets_file(rt), "--confirm") == 3
    (rec,) = journal_lines(rt)
    assert rec["exit"] == 3 and rec["committed"] is False and rec["changed"] == [] and "DB 오류(스키마 확인" in rec["error"]


DB_FAULTS = {"unavailable": lambda: DBUnavailable("evaluator: DB 연결 끊김"), "mysql_error": lambda: pymysql.err.InternalError(1644, "boom")}


@pytest.mark.parametrize("fault", list(DB_FAULTS))
def test_db_error_before_commit_journals_exit_3(rt, monkeypatch, fault, capsys):
    """SRT-01 ⓐ: UPDATE 뒤·커밋 전 DB 오류(연결 불가·서버 오류) → 롤백(앞서 UPDATE 한 화자도) · exit 3 · 감사 기록 한 줄(committed=false·changed 빈 목록·
    「커밋 안 됨」과 커밋 도중 끊김이면 dry-run 으로 확인하라는 안내)."""
    orig = sr.apply

    def fail_after_updates(cur, infra, fixes):
        orig(cur, infra, fixes)                                                 # 두 화자 UPDATE 까지 한 뒤
        raise DB_FAULTS[fault]()

    monkeypatch.setattr(sr, "apply", fail_after_updates)
    db0 = snapshot_db(rt.db)
    capsys.readouterr()
    assert cli(rt, targets_file(rt), "--confirm") == 3
    assert snapshot_db(rt.db) == db0
    (rec,) = journal_lines(rt)
    assert rec["exit"] == 3 and rec["committed"] is False and rec["changed"] == []
    assert "커밋 안 됨" in rec["error"] and "dry-run" in rec["error"]
    j = last_json(capsys.readouterr().out)
    assert j["committed"] is False and j["exit"] == 3


@pytest.mark.parametrize("fault", list(DB_FAULTS))
def test_db_error_after_commit_journals_exit_5(rt, monkeypatch, fault):
    'test set ref text'
    def down(cur, ids):
        raise DB_FAULTS[fault]()

    monkeypatch.setattr(sr, "read_texts", down)
    assert cli(rt, targets_file(rt), "--confirm") == 5
    assert texts(rt.db)[S0] == new_text(0) and texts(rt.db)[S1] == new_text(1)
    (rec,) = journal_lines(rt)
    assert rec["exit"] == 5 and rec["committed"] is True and [x["speaker_id"] for x in rec["changed"]] == [S0, S1]
    assert "문장은 바뀐 상태" in rec["error"]


def test_new_text_byte_cap_matches_column(rt, capsys):
    """SRT-06: 새 문장 바이트 상한 = 열 `speakers.ref_text` 의 바이트 상한(information_schema 로 고정 — 열 형이 바뀌면 여기서 깨진다) ·
    정확히 상한(65,535 B)은 엄격 모드 DB 에 그대로 들어가고 다시 읽어 같다 · 1 B 넘으면 dry-run 에서도 exit 2(DB 무변경)."""
    assert one(rt.db, "SELECT CHARACTER_OCTET_LENGTH FROM information_schema.COLUMNS WHERE TABLE_SCHEMA=DATABASE()"
                      " AND TABLE_NAME='speakers' AND COLUMN_NAME='ref_text'") == sr.REF_TEXT_MAX_BYTES
    edge = "가" * (sr.REF_TEXT_MAX_BYTES // 3)                                  # 3 B × 21,845 = 65,535 B
    assert len(edge.encode("utf-8")) == sr.REF_TEXT_MAX_BYTES
    over = write_fixes(rt.tmp / "over.jsonl", [fix(rt, 0, new_ref_text=edge + "a"), fix(rt, 1)])
    db0 = snapshot_db(rt.db)
    assert cli(rt, over) == 2 and cli(rt, over, "--confirm") == 2 and snapshot_db(rt.db) == db0
    assert cli(rt, write_fixes(rt.tmp / "edge.jsonl", [fix(rt, 0, new_ref_text=edge)]), "--confirm") == 0
    assert texts(rt.db)[S0] == edge


def test_read_fixes_byte_cap_and_unencodable(tmp_path):
    """SRT-06: 입력 단계 검사 — 65,535 B 통과 · 65,536 B 「열 상한」 · 짝 없는 서로게이트(JSON `\\ud800`) 「UTF-8 로 쓸 수 없는 글자」."""
    base = {"speaker_id": "a", "ref_sha256": "d" * 64, "expected_old_ref_text": "x"}
    edge = "가" * (sr.REF_TEXT_MAX_BYTES // 3)
    p = tmp_path / "ok.jsonl"
    p.write_text(json.dumps({**base, "new_ref_text": edge}) + "\n", encoding="utf-8")
    assert sr.read_fixes(p)[0].new == edge
    for new, frag in ((edge + "a", "열 상한 65535 B"), ("가\ud800", "UTF-8 로 쓸 수 없는 글자")):
        p.write_text(json.dumps({**base, "new_ref_text": new}) + "\n", encoding="utf-8")   # ensure_ascii 기본 — 서로게이트는 \ud800 로 적힌다
        with pytest.raises(ConfigError, match=frag):
            sr.read_fixes(p)


def test_update_row_count_mismatch_rolls_back(rt, monkeypatch):
    """UPDATE 가 1행이 아니면 롤백(exit 5) — 앞서 바꾼 화자도 되돌아간다 · 기록 committed=false."""
    orig = sr.assess

    def vanish(cur, infra, fixes, lock=False):
        items = orig(cur, infra, fixes, lock)
        if lock:
            cur.execute("DELETE FROM speakers WHERE speaker_id='s1'")           # 같은 트랜잭션 — 롤백되면 되살아난다
        return items

    monkeypatch.setattr(sr, "assess", vanish)
    db0 = snapshot_db(rt.db)
    assert cli(rt, targets_file(rt), "--confirm") == 5
    assert snapshot_db(rt.db) == db0
    (rec,) = journal_lines(rt)
    assert rec["committed"] is False and rec["changed"] == [] and "UPDATE 행 수 0" in rec["error"]


def test_after_commit_reread_and_journal_failures_exit_5(rt, monkeypatch):
    """커밋 뒤 다시 읽은 문장이 다르거나 기록을 못 쓰면 exit 5(변경은 이미 커밋 — 기록에 committed=true·바꾼 화자)."""
    with monkeypatch.context() as m:                                            # undo() 는 mdb 의 환경변수까지 되돌리므로 범위를 좁힌다
        m.setattr(sr, "read_texts", lambda cur, ids: {})
        assert cli(rt, targets_file(rt), "--confirm") == 5
    (rec,) = journal_lines(rt)
    assert rec["committed"] is True and len(rec["changed"]) == 2 and "다시 읽은 문장" in rec["error"]
    assert texts(rt.db)[S0] == new_text(0)
    run(rt.db, "UPDATE speakers SET ref_text=%s WHERE speaker_id='s0'", (old_text(0),))

    def broken(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(sr, "journal_record", broken)
    assert cli(rt, targets_file(rt, "fix3.jsonl"), "--confirm") == 5 and texts(rt.db)[S0] == new_text(0)
    assert len(journal_lines(rt)) == 1


# ---------------------------------------------------------------- 캐시 키 (DB 없음)


def test_prompt_cache_key_changes_with_ref_text(app_cfg):
    """KPI-TT-08: 같은 화자·같은 sha256 이라도 참조 문장이 바뀌면 새 키(프롬프트를 다시 만든다) · 같은 문장이면 재사용 · 키에 문장이 들어 있다."""
    cache = sw.PromptCache(sw.resolve_tts_cfg(app_cfg.tts))
    calls: list[str | None] = []
    for t in ("옛 문장 누출", "옛 문장 누출", "옛 문장", "옛 문장"):
        cache.get(SpeakerRef("s", None, t, ref_audio_sha256="aaa"), lambda r: calls.append(r.ref_text))
    assert calls == ["옛 문장 누출", "옛 문장"] and cache.builds == 2
    k = cache.key("s", "aaa", "옛 문장")
    assert k[3:] == ("s", "aaa", "옛 문장") and k != cache.key("s", "aaa", "옛 문장 누출") and cache.key("s") == cache.key("s", None, None)
