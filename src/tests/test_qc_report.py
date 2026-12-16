"""품질 평가 보고(lib/qc_report.py · scripts/qc_report.py) — qc_samples ⨝ utterances ⨝ speakers 통계. 읽기 전용."""

from __future__ import annotations

import json

import pytest

from lib import qc_metrics as M
from lib import qc_repo, qc_report
from scripts import qc_report as cli_mod
from tests.qckit import SqlSpy, spk_id, truth_script
from tests.test_qc_eval import cli, env, plan, plan_items, rows, run_fake  # noqa: F401

POP = 30


@pytest.fixture
def done_run(env, capsys):  # noqa: F811
    """화자 4명 전수(120건) 라운드 — 화자 0 의 앞 10 건은 엉뚱한 받아쓰기(불량). 일부 화자는 platform 지정."""
    env.db.call_with_retry(lambda cur: (cur.execute("UPDATE speakers SET platform='radio' WHERE speaker_id IN (%s, %s)", (spk_id(0), spk_id(1))),
                                        cur.execute("UPDATE speakers SET platform='nia_1' WHERE speaker_id=%s", (spk_id(2),))))
    out = plan(capsys, env, "--limit-speakers", "4", n=POP)
    items = plan_items(env, out["run_id"])
    over = {i["utt_id"]: "전혀 다른 문장이 나왔습니다 정말로 그렇습니다" for i in [x for x in items if x["speaker_id"] == spk_id(0)][:10]}
    script = truth_script(env.db, env.tmp / "r.json", over)
    assert run_fake(capsys, env, out["run_id"], script)[0] == 0
    rdb = qc_repo.open_reader(env.db.creds, 1, 5)
    yield env, rdb, out["run_id"]
    rdb.close()


def test_by_speaker_join_stats(done_run):
    """화자별: 행 4 · 합 n 120 · 불량률 내림차순(화자 0 이 맨 위 10/30) · Wilson 구간은 lib.qc_metrics.wilson 과 같다."""
    _env, rdb, rid = done_run
    r = qc_report.by_group(rdb, rid, "speaker")
    assert len(r) == 4 and sum(x["n"] for x in r) == 120 and r[0]["group"] == spk_id(0)
    assert r[0]["bad"] == 10 and r[0]["bad_rate"] == round(10 / 30, 4) and r[0]["bad_ci95"] == list(M.wilson(10, 30))
    assert all(x["bad"] == 0 and x["bad_ci95"][0] == 0.0 for x in r[1:]) and r[1]["bad_ci95"] == list(M.wilson(0, 30))
    assert r[0]["dur_mean"] == 3.0 and r[0]["n_speakers"] == 1 and r[0]["weight_sum"] == 30.0


def test_group_by_bin_config_platform(done_run):
    """utterances(bin·config_version)·speakers(platform)에 실제로 JOIN 한다 — 합은 항상 같고 묶음 이름이 발화·화자 표의 값이다."""
    _env, rdb, rid = done_run
    by_bin = qc_report.by_group(rdb, rid, "bin")
    assert sorted(x["group"] for x in by_bin) == [0, 1, 2] and sum(x["n"] for x in by_bin) == 120 and sum(x["bad"] for x in by_bin) == 10
    by_cfg = qc_report.by_group(rdb, rid, "config")
    assert sorted(x["group"] for x in by_cfg) == ["cv0", "cv1"] and sum(x["n"] for x in by_cfg) == 120
    by_pl = {x["group"]: x for x in qc_report.by_group(rdb, rid, "platform")}
    assert set(by_pl) == {"radio", "nia_1", None} and by_pl["radio"]["n"] == 60 and by_pl["nia_1"]["n"] == 30 and by_pl[None]["n"] == 30
    assert by_pl["radio"]["bad"] == 10 and by_pl["radio"]["n_speakers"] == 2


def test_min_n_limit_and_bad_group(done_run):
    """--min-n 으로 작은 묶음을 거르고 --limit 으로 자른다. 알 수 없는 group 은 ValueError(SQL 조각이 입력에서 오지 않는다)."""
    _env, rdb, rid = done_run
    assert qc_report.by_group(rdb, rid, "speaker", min_n=31) == []
    assert len(qc_report.by_group(rdb, rid, "speaker", limit=2)) == 2
    with pytest.raises(ValueError):
        qc_report.by_group(rdb, rid, "speaker; DROP TABLE utterances")


def test_overall(done_run):
    """라운드 전체: n·비율·Wilson·가중 비율(가중치 1 이므로 같다)·메타. base 암이면 주의 문구가 구간 한계를 말한다."""
    _env, rdb, rid = done_run
    o = qc_report.overall(rdb, rid)
    assert o["n"] == 120 and o["bad"] == 10 and o["bad_rate"] == round(10 / 120, 4) and o["bad_ci95"] == list(M.wilson(10, 120))
    assert o["bad_rate_weighted"] == round(10 / 120, 5) and o["arm"] == "base" and o["status"] == "done" and o["n_speakers"] == 4
    assert o["leak"] == 0 and o["leak_ci95"] == list(M.wilson(0, 120)) and "Wilson" in o["note"]
    with pytest.raises(ValueError):
        qc_report.overall(rdb, 424242)


def test_orphans_drop_out_of_join(done_run):
    """정리로 발화가 지워지면 JOIN 통계에서 조용히 빠진다 — orphan_count 가 그만큼을 세어 준다."""
    e, rdb, rid = done_run
    ids = [r["utt_id"] for r in rows(e.db, "SELECT utt_id FROM qc_samples WHERE run_id=%s ORDER BY utt_id LIMIT 3", (rid,))]
    e.db.call_with_retry(lambda cur: cur.execute("DELETE FROM utterances WHERE utt_id IN (%s,%s,%s)", ids))
    assert qc_report.orphan_count(rdb, rid) == 3
    assert sum(x["n"] for x in qc_report.by_group(rdb, rid, "speaker")) == 117


def test_latest_run_id(done_run, capsys):
    """가장 최근 끝난(done) 라운드 · 암 지정 · 아직 planned 인 라운드는 무시."""
    e, rdb, rid = done_run
    assert qc_report.latest_run_id(rdb) == rid and qc_report.latest_run_id(rdb, "base") == rid and qc_report.latest_run_id(rdb, "risk") is None
    plan(capsys, e, "--limit-speakers", "2", ev="other")          # planned 상태
    assert qc_report.latest_run_id(rdb) == rid


def test_report_is_read_only(done_run, monkeypatch):
    """보고는 아무것도 쓰지 않는다(쓰기 문장 0)."""
    _env, rdb, rid = done_run
    spy = SqlSpy(monkeypatch)
    qc_report.overall(rdb, rid)
    qc_report.by_group(rdb, rid, "speaker")
    qc_report.orphan_count(rdb, rid)
    assert spy.writes() == [] and spy.stmts


def run_cli(e, capsys, *argv):
    """qc_report CLI."""
    capsys.readouterr()
    rc = cli_mod.main(["--config", e.common[1], "--env-file", "none", "--read-prefix", "SSGT_", *argv])
    return rc, capsys.readouterr().out.strip()


def test_cli_formats_and_errors(done_run, capsys):
    """json(기본)·tsv·overall·--latest · 라운드 없음 exit 2 · 끝난 라운드 없음 exit 2."""
    e, _rdb, rid = done_run
    rc, out = run_cli(e, capsys, "--run-id", str(rid))
    d = json.loads(out)
    assert rc == 0 and d["group_by"] == "speaker" and d["rows"][0]["group"] == spk_id(0) and d["orphans"] == 0 and d["run"]["arm"] == "base"
    rc, out = run_cli(e, capsys, "--latest", "--group-by", "bin", "--format", "tsv")
    lines = out.splitlines()
    assert rc == 0 and lines[0].startswith("group\tn\tn_error") and len(lines) == 4
    rc, out = run_cli(e, capsys, "--latest", "--group-by", "overall")
    assert rc == 0 and json.loads(out)["n"] == 120 and json.loads(out)["orphans"] == 0
    assert run_cli(e, capsys, "--run-id", "424242")[0] == 2
    e.db.call_with_retry(lambda cur: cur.execute("UPDATE qc_runs SET status='failed'"))
    assert run_cli(e, capsys, "--latest")[0] == 2
    assert qc_report.GROUPS.keys() == {"speaker", "bin", "config", "platform"}
    assert cli_mod.to_tsv([{"group": "a", "n": 1, "cer_mean": None}]).splitlines()[1].startswith("a\t1\t\t")
