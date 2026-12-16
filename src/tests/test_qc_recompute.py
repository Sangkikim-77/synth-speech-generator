"""지난 라운드 다시 계산(scripts/qc_recompute.py — LLD §12-3 v1.43) — 일회성 MySQL. **아무 표도 바뀌지 않는다**(qc_* 포함 모든 표의 CHECKSUM·행 수 + 쓰기 문장 0)
· 저장된 받아쓰기 글로 v1→v2 플래그 변화를 센다 · 글이 없는 행은 「다시 계산 못 함」 · 자기 검사(저장 판으로 다시 잰 값 = 저장값) 불일치는 exit 1."""

from __future__ import annotations

import json
from pathlib import Path

import pymysql
import pytest

from lib.errors import DBUnavailable
from scripts import qc_recompute as R
from tests.qckit import SqlSpy, truth_script
from tests.test_qc_eval import cli, env, plan, plan_items, rows, run_fake  # noqa: F401
from tests.test_qc_threshold_v2 import defects


def every_print(db) -> dict:
    """모든 표(qc_* 포함)의 (CHECKSUM, 행 수) — qckit.snapshot 은 qc_* 를 빼므로 따로 뜬다."""
    names = db.call_with_retry(lambda cur: (cur.execute("SELECT TABLE_NAME AS t FROM information_schema.TABLES WHERE TABLE_SCHEMA=DATABASE() ORDER BY 1"),
                                            [r["t"] for r in cur.fetchall()])[1])

    def q(cur, t):
        cur.execute(f"CHECKSUM TABLE `{t}`")
        ck = cur.fetchone()["Checksum"]
        cur.execute(f"SELECT COUNT(*) AS n FROM `{t}`")
        return ck, int(cur.fetchone()["n"])

    return {t: db.call_with_retry(lambda cur, t=t: q(cur, t)) for t in names}


def recompute(env, capsys, *argv: str) -> tuple[int, dict | None]:  # noqa: F811
    """qc_recompute CLI → (종료 코드, summary JSON)."""
    capsys.readouterr()
    rc = R.main(["--config", str(env.common[1]), "--env-file", "none", "--read-prefix", "SSGT_", "--out-dir", str(env.tmp / "rc"), *argv])
    out = capsys.readouterr().out.strip()
    return rc, (json.loads(out.splitlines()[-1]) if out else None)


@pytest.fixture
def v1_round(env, capsys):  # noqa: F811
    """판 1 라운드(받아쓰기 글 전부 저장) — 첫 화자 발화 넷에 v1·v2 가 갈리는 받아쓰기(defects)."""
    o = plan(capsys, env, "--limit-speakers", "2", n=6, ev="old")
    over, u = defects(env, plan_items(env, o["run_id"]))
    script = truth_script(env.db, env.tmp / "s.json", over)
    assert run_fake(capsys, env, o["run_id"], script, "--store-asr-text", "all")[0] == 0
    return env, o["run_id"], u, script


def test_recompute_is_read_only_and_counts_transitions(v1_round, capsys, monkeypatch):
    """v1 라운드를 v2 로: 반복 오탐 해제 1 · 붕괴 해제 2(반복 오탐 + 토큰 상한) · 빈 소리 새로 1 · 진짜 반복은 그대로. 자기 검사 통과(exit 0).
    모든 표(qc_* 포함)의 지문이 같고 실행된 쓰기 문장이 0 이다 — 대조군: 같은 지문 함수가 qc_samples 한 행 변경은 잡는다."""
    env, rid, u, _ = v1_round  # noqa: F811
    before = every_print(env.db)
    spy = SqlSpy(monkeypatch)
    rc, s = recompute(env, capsys, "--run-id", str(rid))
    assert rc == 0 and spy.writes() == [] and spy.stmts
    assert every_print(env.db) == before
    t = s["total"]
    assert t["n_rows"] == t["n_text"] == t["recomputed"] == 12 and t["not_recomputable"] == 0 and t["orphan"] == 0 and t["selfcheck_ok"] is True
    f = t["flags"]
    assert f["repeat"] == {"stored": 2, "new": 1, "1to0": 1, "0to1": 0}
    assert f["collapse"] == {"stored": 3, "new": 1, "1to0": 2, "0to1": 0}
    assert f["empty"] == {"stored": 0, "new": 1, "1to0": 0, "0to1": 1}
    assert t["changed_rows"] == 3 and s["runs"][0]["from_version"] == 1 and s["to_version"] == 2
    out = Path(s["out_dir"])
    tsv = (out / "changes.tsv").read_text(encoding="utf-8").splitlines()
    assert tsv[0].split("\t") == list(R.TSV_COLS) and len(tsv) == 4
    by = {int(line.split("\t")[1]): line.split("\t") for line in tsv[1:]}
    assert set(by) == {u["fp"], u["hm"], u["cap"]} and by[u["fp"]][3] == "repeat:1>0 collapse:1>0" and by[u["fp"]][8] == "제조" and by[u["fp"]][9] == ""
    assert by[u["hm"]][3] == "empty:0>1" and by[u["cap"]][3] == "collapse:1>0" and by[u["hm"]][12] == "흠"
    lists = {k: [int(x) for x in (out / f"v2_{k}.txt").read_text(encoding="utf-8").splitlines() if not x.startswith("#")] for k in R.LIST_KINDS}
    assert lists == {"tail": [], "repeat": [u["rep"]], "collapse": [u["rep"]], "empty": [u["hm"]]}
    assert json.loads((out / "summary.json").read_text(encoding="utf-8"))["total"] == t
    env.db.call_with_retry(lambda cur: cur.execute("UPDATE qc_samples SET bad_flag=1-bad_flag WHERE run_id=%s AND utt_id=%s", (rid, u["rep"])))
    assert every_print(env.db) != before                                     # 대조군: 진짜 변경은 지문이 잡는다


def test_flagged_only_round_counts_rows_without_text_as_not_recomputable(env, capsys):  # noqa: F811
    """`--store-asr-text flagged` 라운드: 글이 없는 행(v1 플래그가 없던 행)은 다시 계산 못 함으로 센다 — 새 판 0 이 아니다. v1 플래그가 켜졌던 행만 다시 잰다.
    정리로 지워진 발화(목표 문장 없음)는 orphan 으로 센다."""
    o = plan(capsys, env, "--limit-speakers", "2", n=6, ev="fl")
    over, u = defects(env, plan_items(env, o["run_id"]))
    assert run_fake(capsys, env, o["run_id"], truth_script(env.db, env.tmp / "s.json", over))[0] == 0   # 기본 flagged
    env.db.call_with_retry(lambda cur: cur.execute("DELETE FROM utterances WHERE utt_id=%s", (u["rep"],)))
    rc, s = recompute(env, capsys, "--eval-version", "fl")
    t = s["total"]
    assert rc == 0 and t["n_rows"] == 12 and t["n_text"] == 4 and t["not_recomputable"] == 8 and t["orphan"] == 1 and t["recomputed"] == 3
    assert t["flags"]["empty"] == {"stored": 0, "new": 1, "1to0": 0, "0to1": 1}        # 「흠」 행은 v1 에서 불량(CER 1.0)이라 글이 저장돼 다시 잴 수 있었다
    assert t["flags"]["repeat"]["1to0"] == 1 and t["flags"]["collapse"]["1to0"] == 2   # 지워진 진짜 반복 행은 세지 않는다
    assert s["runs"][0]["status"] == "done"


def test_selfcheck_mismatch_exits_1_but_leak_only_does_not(v1_round, capsys):
    """저장된 플래그가 저장 판으로 다시 잰 값과 다르면(글·코드가 저장 당시와 다르다) exit 1 — 표는 그래도 낸다. 누출만 다르면(ref_text 가 바뀔 수 있다) 세기만 하고 exit 0."""
    env, rid, u, _ = v1_round  # noqa: F811
    env.db.call_with_retry(lambda cur: cur.execute("UPDATE qc_samples SET leak_flag=1 WHERE run_id=%s AND utt_id=%s", (rid, u["rep"])))
    rc, s = recompute(env, capsys, "--run-id", str(rid))
    assert rc == 0 and s["total"]["selfcheck"]["leak"] == 1 and s["total"]["selfcheck_ok"] is True
    env.db.call_with_retry(lambda cur: cur.execute("UPDATE qc_samples SET tail_flag=1, repeat_unit='가' WHERE run_id=%s AND utt_id=%s", (rid, u["cap"])))
    rc, s = recompute(env, capsys, "--run-id", str(rid))
    assert rc == 1 and s["total"]["selfcheck"]["tail"] == 1 and s["total"]["selfcheck"]["repeat_unit"] == 1 and s["total"]["selfcheck_ok"] is False
    line = [x for x in (Path(s["out_dir"]) / "changes.tsv").read_text(encoding="utf-8").splitlines()[1:] if int(x.split("\t")[1]) == u["cap"]][0]
    assert "tail:1≠0" in line.split("\t")[4] and "unit:'가'≠''" in line.split("\t")[4]


def test_limit_page_procs_and_same_version(v1_round, capsys):
    """--limit(라운드마다 앞 N 행) · --page 1(한 행씩 keyset) · --procs 2(프로세스 풀)가 같은 결과 · --to-version 1(저장 판과 같다)이면 바뀐 것 0."""
    env, rid, _u, _ = v1_round  # noqa: F811
    _, full = recompute(env, capsys, "--run-id", str(rid))
    rc, paged = recompute(env, capsys, "--run-id", str(rid), "--page", "1", "--procs", "2")
    assert rc == 0 and paged["total"] == full["total"]
    rc, lim = recompute(env, capsys, "--run-id", str(rid), "--limit", "5", "--page", "2")
    assert rc == 0 and lim["total"]["recomputed"] == 5 and lim["limit"] == 5
    rc, same = recompute(env, capsys, "--run-id", str(rid), "--to-version", "1")
    assert rc == 0 and same["total"]["changed_rows"] == 0 and same["to_version"] == 1


def test_errors(env, capsys, monkeypatch):  # noqa: F811
    """없는 라운드·eval_version · 잘못된 인자 → exit 2 · qc 표 없음 → 4 · DB 불가 → 3. 출력 폴더를 덮어쓰지 않는다(이름에 시각)."""
    assert recompute(env, capsys, "--run-id", "424242")[0] == 2
    assert recompute(env, capsys, "--eval-version", "none")[0] == 2
    assert recompute(env, capsys, "--run-id", "1", "--page", "0")[0] == 2

    def no_table(*a, **k):
        raise pymysql.err.ProgrammingError(1146, "Table 'qc_runs' doesn't exist")

    def down(*a, **k):
        raise DBUnavailable("x")

    monkeypatch.setattr(R, "select_runs", no_table)
    assert recompute(env, capsys, "--run-id", "1")[0] == 4
    monkeypatch.setattr(R, "select_runs", down)
    assert recompute(env, capsys, "--run-id", "1")[0] == 3


def test_recompute_row_pure():
    """한 행 다시 계산(순수 함수): stored = 저장값 · self = 저장 판 · new = 새 판. 저장 판과 새 판이 같으면 한 번만 잰다."""
    from lib import qc_metrics as M

    refs = M.make_all_refs({f"s{i:02d}": "참조 문장 끝말" for i in range(25)})
    row = {"utt_id": 1, "speaker_id": "s01", "threshold_version": 1, "asr_text": "민법 제420조, 제425조, 제748조, 제826조, 제830조.", "n_tok": 40,
           "repeat_unit": "제조", "text": "민법 제420조, 제425조, 제748조, 제826조, 제830조.", "pron": "민법 제사백이십조, 제사백이십오조, 제칠백사십팔조, 제팔백이십육조, 제팔백삼십조.",
           **{f"{f}_flag": 0 for f in R.FLAGS}, "repeat_flag": 1, "collapse_flag": 1}
    x = R.recompute_row(row, 2, {}, refs)
    assert x["stored"]["repeat"] == x["self"]["repeat"] == 1 and x["new"]["repeat"] == 0 and x["unit_self"] == "제조" and x["unit_new"] == ""
    same = R.recompute_row({**row, "threshold_version": 2}, 2, {}, refs)
    assert same["self"] == same["new"]
