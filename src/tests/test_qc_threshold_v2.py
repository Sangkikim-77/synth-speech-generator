"""측정 임계판 2 의 배선(LLD §12-3 v1.43) — 일회성 MySQL: qc_eval 이 plan 에서 판을 못 박고 run·roll 이 그 판으로만 재고 쌓는다 · 한 eval_version 에 판이 섞이지 않는다 ·
qc_report 는 판이 섞인 묶음을 거부하고 판을 싣는다 · qc_mark_retry 는 고른 판(기본 1)의 라운드·행만 쓴다. **기본은 어디서나 1** 이다(돌고 있는 평가와 섞이지 않게)."""

from __future__ import annotations

import json

import pytest

from lib import qc_repo, qc_report
from scripts import qc_mark_retry as qm
from scripts import qc_report as report_cli
from tests.qckit import truth_script
from tests.test_qc_eval import cli, env, plan, plan_items, rows, run_fake  # noqa: F401
from tests.test_qc_mark_retry import qc_round, scenario

FLAGS = ("bad_flag", "leak_flag", "tail_flag", "repeat_flag", "collapse_flag", "empty_flag")


def defects(env, items: list[dict]) -> tuple[dict, dict]:  # noqa: F811
    """첫 화자 발화 넷에 v1·v2 가 갈리는 받아쓰기를 넣는다: 숫자만 다른 되풀이(v1 반복 오탐) · 「흠」(v2 빈 소리) · 정답인데 토큰 상한(v1 붕괴 오탐) · 진짜 반복(둘 다)."""
    first = sorted(i["utt_id"] for i in items)[:4]
    t = {r["utt_id"]: r["text"] for r in rows(env.db, "SELECT utt_id, text FROM utterances")}
    fp, hm, cap, rep = first
    over = {fp: t[fp] + " 제1조 제2조 제3조 제4조 제5조", hm: "흠", cap: {"text": t[cap], "n_tok": 256}, rep: t[rep] + " " + "아" * 12}
    return over, {"fp": fp, "hm": hm, "cap": cap, "rep": rep}


def samples(env, rid: int) -> dict[int, dict]:  # noqa: F811
    """라운드의 qc_samples(utt_id → 행)."""
    return {r["utt_id"]: r for r in rows(env.db, "SELECT * FROM qc_samples WHERE run_id=%s", (rid,))}


# ---------------------------------------------------------------- qc_eval


def test_plan_default_is_v1_and_v2_round_measures_with_v2(env, capsys):  # noqa: F811
    """같은 표본·같은 받아쓰기를 판 1(기본)과 판 2 라운드로 재면: 판 1 은 반복 오탐·붕괴 오탐을 내고 빈 소리를 놓치며, 판 2 는 반대다. 행·롤업·design 에 판이 남는다."""
    o1 = plan(capsys, env, "--limit-speakers", "2", n=6, ev="v1-round")
    o2 = plan(capsys, env, "--limit-speakers", "2", "--threshold-version", "2", n=6, ev="v2-round")
    assert o1["threshold_version"] == 1 and o2["threshold_version"] == 2
    assert qc_repo.get_run(env.db, o1["run_id"])["design"]["threshold_version"] == 1 and qc_repo.get_run(env.db, o2["run_id"])["design"]["threshold_version"] == 2
    items = plan_items(env, o1["run_id"])
    assert sorted(i["utt_id"] for i in items) == sorted(i["utt_id"] for i in plan_items(env, o2["run_id"]))   # 같은 seed·화자 = 같은 표본
    over, u = defects(env, items)
    script = truth_script(env.db, env.tmp / "v2.json", over)
    for o in (o1, o2):
        rc, res = run_fake(capsys, env, o["run_id"], script)
        assert rc == 0 and res["status"] == "done" and res["threshold_version"] == o["threshold_version"]
    a, b = samples(env, o1["run_id"]), samples(env, o2["run_id"])
    assert {r["threshold_version"] for r in a.values()} == {1} and {r["threshold_version"] for r in b.values()} == {2}
    assert (a[u["fp"]]["repeat_flag"], a[u["fp"]]["collapse_flag"], a[u["fp"]]["repeat_unit"]) == (1, 1, "제조")
    assert (b[u["fp"]]["repeat_flag"], b[u["fp"]]["collapse_flag"], b[u["fp"]]["repeat_unit"]) == (0, 0, "")
    assert (a[u["hm"]]["empty_flag"], b[u["hm"]]["empty_flag"]) == (0, 1)
    assert (a[u["cap"]]["collapse_flag"], b[u["cap"]]["collapse_flag"]) == (1, 0) and a[u["cap"]]["cer"] == b[u["cap"]]["cer"] == 0
    assert a[u["rep"]]["repeat_flag"] == b[u["rep"]]["repeat_flag"] == 1 and a[u["rep"]]["collapse_flag"] == b[u["rep"]]["collapse_flag"] == 1
    for uid in set(a) - set(u.values()):                                  # 나머지(정답)는 두 판이 같다
        assert all(a[uid][f] == b[uid][f] == 0 for f in FLAGS)
    roll = rows(env.db, "SELECT run_id, threshold_version FROM qc_speaker_roll WHERE run_id IN (%s, %s)", (o1["run_id"], o2["run_id"]))
    assert {(r["run_id"], r["threshold_version"]) for r in roll} == {(o1["run_id"], 1), (o2["run_id"], 2)}
    rc, out = cli(capsys, env, "roll", "--run-id", str(o2["run_id"]))
    assert rc == 0 and out["threshold_version"] == 2
    assert {r["threshold_version"] for r in rows(env.db, "SELECT threshold_version FROM qc_speaker_roll WHERE run_id=%s", (o2["run_id"],))} == {2}


def test_one_eval_version_one_threshold_version(env, capsys):  # noqa: F811
    """한 eval_version 에 다른 판의 라운드가 있으면 plan 을 거부한다(exit 2 — dry-run 도). 같은 판은 된다(대조군). 거부된 plan 은 아무것도 만들지 않는다."""
    plan(capsys, env, "--limit-speakers", "1", n=3, ev="mix")
    before = rows(env.db, "SELECT COUNT(*) AS n FROM qc_runs")[0]["n"]
    for extra in ((), ("--dry-run",)):
        rc, _ = cli(capsys, env, "plan", "--eval-version", "mix", "--limit-speakers", "1", "--n-per-speaker", "3", "--threshold-version", "2", *extra)
        assert rc == 2
    assert rows(env.db, "SELECT COUNT(*) AS n FROM qc_runs")[0]["n"] == before
    rc, out = cli(capsys, env, "plan", "--eval-version", "mix", "--limit-speakers", "1", "--n-per-speaker", "3", "--dry-run")
    assert rc == 0 and out["threshold_version"] == 1
    assert qc_repo.run_threshold_versions(env.db, "mix") == {1} and qc_repo.run_threshold_versions(env.db, "none") == set()
    plan(capsys, env, "--limit-speakers", "1", "--threshold-version", "2", n=3, ev="mix-v2")
    assert qc_repo.run_threshold_versions(env.db, "mix-v2") == {2}
    with pytest.raises(SystemExit) as e:                                    # 모르는 판(argparse choices)
        cli(capsys, env, "plan", "--eval-version", "x", "--threshold-version", "9")
    assert e.value.code == 2


def test_run_and_roll_refuse_unknown_round_version(env, capsys):  # noqa: F811
    """design 에 이 코드가 모르는 판이 적힌 라운드는 run·roll 이 거부한다(exit 2 — 조용히 1 로 재지 않는다). design 에 판이 없는 옛 라운드는 1 로 잰다."""
    o = plan(capsys, env, "--limit-speakers", "1", n=3, ev="unk")
    env.db.call_with_retry(lambda cur: cur.execute("UPDATE qc_runs SET design=JSON_SET(design, '$.threshold_version', 9) WHERE run_id=%s", (o["run_id"],)))
    rc, _ = run_fake(capsys, env, o["run_id"])
    assert rc == 2 and rows(env.db, "SELECT COUNT(*) AS n FROM qc_samples WHERE run_id=%s", (o["run_id"],))[0]["n"] == 0
    assert cli(capsys, env, "roll", "--run-id", str(o["run_id"]))[0] == 2
    env.db.call_with_retry(lambda cur: cur.execute("UPDATE qc_runs SET design=JSON_REMOVE(design, '$.threshold_version') WHERE run_id=%s", (o["run_id"],)))
    rc, res = run_fake(capsys, env, o["run_id"])
    assert rc == 0 and res["threshold_version"] == 1 and {r["threshold_version"] for r in samples(env, o["run_id"]).values()} == {1}


# ---------------------------------------------------------------- qc_report


@pytest.fixture
def two_rounds(env, capsys):  # noqa: F811
    """판 2 라운드(eval_version r2) 하나가 끝난 상태 + 읽기 연결."""
    o = plan(capsys, env, "--limit-speakers", "2", "--threshold-version", "2", n=4, ev="r2")
    assert run_fake(capsys, env, o["run_id"])[0] == 0
    rdb = qc_repo.open_reader(env.db.creds, 1, 5)
    yield env, rdb, o["run_id"]
    rdb.close()


def report(env, capsys, *argv: str) -> tuple[int, dict | None]:  # noqa: F811
    """qc_report CLI → (종료 코드, JSON)."""
    capsys.readouterr()
    rc = report_cli.main(["--config", str(env.common[1]), "--env-file", "none", "--read-prefix", "SSGT_", *argv])
    out = capsys.readouterr().out.strip()
    return rc, (json.loads(out) if out else None)


def test_report_shows_version_and_refuses_mixed_round(two_rounds, capsys):
    """보고에 판이 실린다(overall·화자별·합쳐 보기). 한 라운드 안에 판이 섞이면 overall·by_group 이 ValueError, CLI 는 exit 2 — 대조군(섞이기 전)은 통과."""
    env, rdb, rid = two_rounds  # noqa: F811
    assert qc_report.overall(rdb, rid)["threshold_version"] == 2 and qc_report.run_threshold_version(rdb, rid) == 2
    rc, out = report(env, capsys, "--run-id", str(rid))
    assert rc == 0 and out["run"]["threshold_version"] == 2
    rc, out = report(env, capsys, "--combined-eval-version", "r2")
    assert rc == 0 and out["threshold_version"] == 2 and {r["threshold_version"] for r in out["rows"]} == {2}
    assert qc_report.run_threshold_version(rdb, 424242) is None and qc_report.eval_threshold_version(rdb, "none") is None
    env.db.call_with_retry(lambda cur: cur.execute("UPDATE qc_samples SET threshold_version=1 WHERE run_id=%s ORDER BY utt_id LIMIT 1", (rid,)))
    for f in (lambda: qc_report.overall(rdb, rid), lambda: qc_report.by_group(rdb, rid, "speaker"), lambda: qc_report.combined_by_speaker(rdb, "r2")):
        with pytest.raises(ValueError, match="임계판이 섞였다"):
            f()
    assert report(env, capsys, "--run-id", str(rid))[0] == 2
    assert report(env, capsys, "--run-id", str(rid), "--group-by", "overall")[0] == 2
    assert report(env, capsys, "--combined-eval-version", "r2")[0] == 2


def test_combined_view_refuses_rounds_of_different_versions(two_rounds, capsys):
    """같은 eval_version 에 판이 다른 라운드가 있으면(plan 이 막지만 손으로 넣은 경우) 합쳐 보기가 거부한다 — 라운드별 보고는 각자 판으로 된다."""
    env, rdb, rid = two_rounds  # noqa: F811
    other = env.db.call_with_retry(lambda cur: (cur.execute("INSERT INTO qc_runs (eval_version, kind, arm, status, design) VALUES ('r2', 'weekly', 'base', 'done',"
                                                            " JSON_OBJECT('threshold_version', 1))"), cur.lastrowid)[1])
    uid = rows(env.db, "SELECT utt_id, speaker_id FROM qc_samples WHERE run_id=%s ORDER BY utt_id LIMIT 1", (rid,))[0]
    qc_repo.insert_samples(env.db, other, "base", [{"utt_id": uid["utt_id"], "speaker_id": uid["speaker_id"], "cer": 0.0, **{f: 0 for f in FLAGS}}], 1)
    with pytest.raises(ValueError, match="eval_version 'r2'"):
        qc_report.combined_by_speaker(rdb, "r2")
    assert qc_report.overall(rdb, other)["threshold_version"] == 1 and qc_report.overall(rdb, rid)["threshold_version"] == 2


# ---------------------------------------------------------------- qc_mark_retry


def set_design_version(db, rid: int, v: int) -> None:
    """라운드 design 에 임계판을 적는다(qc_eval plan 이 하는 일)."""
    db.call_with_retry(lambda cur: cur.execute("UPDATE qc_runs SET design=JSON_OBJECT('threshold_version', %s) WHERE run_id=%s", (v, rid)))


def test_mark_retry_uses_only_the_chosen_version(tmp_path, mdb, capsys):
    """기본(판 1)은 판 2 라운드를 통째로 빼고 판 1 라운드만 쓴다 · `--threshold-version 2` 는 반대 · 판 2 라운드 안의 판 1 행이 있는 발화는 건너뛴다(사유에 판).
    확정(--confirm)도 고른 판의 대상만 바꾼다."""
    path, _cfg, _root = scenario(tmp_path, mdb)
    T = {"tail_flag": 1, "len_ratio": 0.55, "tail_missing_syl": 6}
    r1 = qc_round(mdb, {2: T, 3: T})                    # 판 1(design 없음 = 1)
    r2 = qc_round(mdb, {10: T, 11: T}, th=2)
    set_design_version(mdb, r2, 2)
    r2b = qc_round(mdb, {12: T})                         # 행은 판 1 인데 라운드는 판 2 — 섞인 발화
    set_design_version(mdb, r2b, 2)

    def dry(*extra):
        capsys.readouterr()
        assert qm.main(["--config", str(path), "--env-file", "none", "--run-id", str(r1), str(r2), str(r2b), "--json", *extra]) == 0
        return json.loads(capsys.readouterr().out)

    s1 = dry()
    assert s1["threshold_version"] == 1 and [r["run_id"] for r in s1["runs"]] == [r1] and s1["targets"] == 2
    assert {r["run_id"]: r["threshold_version"] for r in s1["runs_excluded"]} == {r2: 2, r2b: 2}
    s2 = dry("--threshold-version", "2")
    assert s2["threshold_version"] == 2 and sorted(r["run_id"] for r in s2["runs"]) == [r2, r2b] and s2["targets"] == 2
    assert s2["skipped"] == {"측정 임계판 불일치(qc threshold_version ≠ 2)": 1} and [r["run_id"] for r in s2["runs_excluded"]] == [r1]
    capsys.readouterr()
    assert qm.main(["--config", str(path), "--env-file", "none", "--run-id", str(r1), str(r2), "--threshold-version", "2"]) == 0
    text = capsys.readouterr().out
    assert "임계판 2" in text and f"{r1}(done, 판 1)" in text
    assert qm.main(["--config", str(path), "--env-file", "none", "--run-id", str(r1), str(r2), "--threshold-version", "2", "--confirm"]) == 0
    st = {r["utt_id"]: r["status"] for r in rows(mdb, "SELECT utt_id, status FROM utterances WHERE utt_id IN (2, 3, 10, 11, 12)")}
    assert st == {2: "synthesized", 3: "synthesized", 10: "failed", 11: "failed", 12: "synthesized"}
    with pytest.raises(SystemExit) as e:                                    # 모르는 판(argparse choices)
        qm.main(["--config", str(path), "--env-file", "none", "--run-id", str(r1), "--threshold-version", "3"])
    assert e.value.code == 2
