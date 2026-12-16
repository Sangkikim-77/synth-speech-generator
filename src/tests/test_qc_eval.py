"""qc_eval CLI(표본 계획 → 받아쓰기·지표 → 새 표 적재 → 롤업) — 일회성 MySQL 통합 시험.

핵심 불변식(제안서 §11 「집계 불변」): 평가가 운영 합성 표(qc_* 가 아닌 모든 표)를 **한 바이트도** 바꾸지 않는다 — CHECKSUM TABLE·행 수가 평가 전후 같고, 실행된 쓰기 문장이 전부 qc_* 를 대상으로 한다.
이 시험이 변경을 실제로 잡는지는 「뮤턴트」(qc_eval 이 utterances.cer 를 쓰는 경우)로 확인한다.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pymysql
import pytest

from lib import qc_metrics as M
from lib import qc_repo
from lib.qc_asr import AsrAdapter, AsrJob, AsrResult, FakeAsrAdapter
from scripts import qc_eval
from tests import qckit
from tests.dbkit import mk_config_dict, write_config
from tests.qckit import INFRA, N_BATCH, N_PER, N_SPK, SqlSpy, populate, ref_text, snapshot, spk_id, truth_script

POP = N_BATCH * N_PER


class BadKeyAdapter(AsrAdapter):
    """계약 위반 시험용 — 결과 키를 어긋나게 돌려준다."""

    name = "badkey"
    version = "1"

    def transcribe(self, jobs):
        return [AsrResult("x" + j.key, "가") for j in jobs]


class BoomAdapter(AsrAdapter):
    """묶음 전체가 예외로 죽는 어댑터."""

    name = "boom"
    version = "1"

    def transcribe(self, jobs):
        raise RuntimeError("모델이 죽었다")


class FakeV2(FakeAsrAdapter):
    """다른 판의 어댑터(측정기가 바뀐 것)."""

    version = "2"


@pytest.fixture
def env(mdb, tmp_path, monkeypatch):
    """화자 25 × 30 발화 + 소리 파일 + config + 공통 인자. SQL 을 가로채는 spy 도 함께."""
    root = tmp_path / "audio"
    info = populate(mdb, root)
    cfg_path, _ = write_config(tmp_path / "config.yaml", mk_config_dict(root, INFRA))
    out_dir = tmp_path / "qc_out"
    common = ["--config", str(cfg_path), "--env-file", "none", "--read-prefix", "SSGT_", "--write-prefix", "SSGT_", "--out-dir", str(out_dir)]
    return type("Env", (), {"db": mdb, "root": root, "info": info, "common": common, "out": out_dir, "tmp": tmp_path, "mp": monkeypatch})


def cli(capsys, env, *argv: str) -> tuple[int, dict[str, Any] | None]:
    """qc_eval 실행 → (종료 코드, stdout 마지막 JSON 줄)."""
    capsys.readouterr()
    rc = qc_eval.main([*env.common, *argv])
    lines = capsys.readouterr().out.strip().splitlines()
    return rc, (json.loads(lines[-1]) if lines else None)


def plan_items(env, run_id: int) -> list[dict[str, Any]]:
    """plan.jsonl 의 항목."""
    return [json.loads(line) for line in (env.out / str(run_id) / "plan.jsonl").read_text(encoding="utf-8").splitlines()]


def rows(db, sql: str, args=()) -> list[dict[str, Any]]:
    """조회."""
    return db.call_with_retry(lambda cur: (cur.execute(sql, args), list(cur.fetchall()))[1])


def plan(capsys, env, *extra: str, n: int = 6, ev: str = "t-1") -> dict[str, Any]:
    """기본 암 plan(성공을 요구)."""
    rc, out = cli(capsys, env, "plan", "--eval-version", ev, "--n-per-speaker", str(n), "--seed", "11", *extra)
    assert rc == 0, out
    return out


def run_fake(capsys, env, run_id: int, script: Path | None = None, *extra: str, adapter: str = "lib.qc_asr.FakeAsrAdapter",
             opts: tuple[str, ...] = ()) -> tuple[int, dict[str, Any] | None]:
    """run 하위 명령(가짜 어댑터 — script 가 없으면 정답 그대로)."""
    script = script or truth_script(env.db, env.tmp / "truth.json")
    o: list[str] = []
    for kv in (f"script={script}", *opts):
        o += ["--asr-option", kv]
    return cli(capsys, env, "run", "--run-id", str(run_id), "--asr-adapter", adapter, *o, *extra)


# ---------------------------------------------------------------- 불변식 (핵심)


def test_full_cycle_leaves_production_tables_untouched(env, capsys, monkeypatch):
    """plan → run → roll → report 전체가 운영 합성 표를 바꾸지 않는다: qc_* 밖 모든 표의 CHECKSUM·행 수 동일 + 실행한 쓰기 문장은 전부 qc_* 대상(agg_speaker_bin·batches.status·utterances 포함).
    그리고 qc_* 쪽에는 계획한 만큼이 실제로 쌓인다(「아무것도 안 해서」 통과한 것이 아님)."""
    from scripts import qc_report

    before = snapshot(env.db)
    assert {"agg_speaker_bin", "batches", "utterances", "speakers"} <= set(before)
    spy = SqlSpy(monkeypatch)
    out = plan(capsys, env)
    rc, res = run_fake(capsys, env, out["run_id"])
    assert rc == 0 and res["status"] == "done" and res["n_measured"] == out["n_planned"] == N_SPK * 6 and res["n_error"] == 0
    rc = qc_report.main(["--config", str(env.common[1]), "--env-file", "none", "--read-prefix", "SSGT_", "--run-id", str(out["run_id"]), "--group-by", "overall"])
    assert rc == 0
    assert snapshot(env.db) == before
    assert spy.non_qc_writes() == [] and spy.writes()
    assert rows(env.db, "SELECT COUNT(*) AS n FROM qc_samples")[0]["n"] == N_SPK * 6
    assert rows(env.db, "SELECT COUNT(*) AS n FROM qc_speaker_roll")[0]["n"] == N_SPK
    assert rows(env.db, "SELECT status, n_planned, n_measured FROM qc_runs") == [{"status": "done", "n_planned": N_SPK * 6, "n_measured": N_SPK * 6}]


def test_invariant_check_catches_a_writing_mutant(env, capsys, monkeypatch):
    """뮤턴트(대조): qc_eval 이 측정값을 utterances.cer 에 쓰면(기존 qc_worker 경로의 흉내) 위 불변식 시험이 **반드시 잡는다** — 시험이 구분력을 가졌다는 증거."""
    before = snapshot(env.db)
    orig = qc_repo.insert_samples

    def evil(db, run_id, arm, rows_, th=M.THRESHOLD_VERSION):
        n = orig(db, run_id, arm, rows_, th)
        db.call_with_retry(lambda cur: cur.executemany("UPDATE utterances SET cer=%s WHERE utt_id=%s", [(r.get("cer"), r["utt_id"]) for r in rows_]))
        return n

    monkeypatch.setattr(qc_repo, "insert_samples", evil)
    spy = SqlSpy(monkeypatch)
    out = plan(capsys, env, n=2)
    assert run_fake(capsys, env, out["run_id"])[0] == 0
    assert snapshot(env.db) != before and any("UPDATE utterances" in s for s in spy.non_qc_writes())


def test_reader_connection_is_read_only(env):
    """읽기 연결은 세션 READ ONLY — 쓰기는 MySQL 이 1792 로 거부한다(운영 합성 표를 못 바꾸는 것이 구조로 막힌다). 읽기는 된다. 쓰기 연결은 쓸 수 있다(대조군)."""
    r = qc_repo.open_reader(env.db.creds, 1, 5)
    try:
        assert r.call_with_retry(lambda cur: (cur.execute("SELECT COUNT(*) AS n FROM utterances"), cur.fetchone()["n"])[1]) == N_SPK * POP
        with pytest.raises(pymysql.err.OperationalError) as ei:
            r.call_with_retry(lambda cur: cur.execute("UPDATE utterances SET cer=1 WHERE utt_id=1"))
        assert ei.value.args[0] == 1792
        with pytest.raises(pymysql.err.OperationalError) as ei2:
            r.call_with_retry(lambda cur: cur.execute("INSERT INTO qc_runs (eval_version, kind, arm) VALUES ('x', 'y', 'base')"))
        assert ei2.value.args[0] == 1792
    finally:
        r.close()
    env.db.call_with_retry(lambda cur: cur.execute("UPDATE utterances SET cer=1 WHERE utt_id=1"))   # 대조군: 같은 계정의 일반 연결은 쓴다


# ---------------------------------------------------------------- 계획


def test_plan_dry_run_writes_nothing(env, capsys, monkeypatch):
    """--dry-run: 세기만 — 계획 파일·qc_runs 행 없음, 쓰기 문장 0. 화자별 요약과 환산 시간은 낸다."""
    spy = SqlSpy(monkeypatch)
    rc, out = cli(capsys, env, "plan", "--eval-version", "t-1", "--n-per-speaker", "6", "--dry-run", "--seed", "1")
    assert rc == 0 and out["dry_run"] is True and out["n_planned"] == N_SPK * 6 and out["n_speakers"] == N_SPK
    assert out["speakers"][0] == {"speaker_id": spk_id(0), "population": POP, "pool": POP, "planned": 6} and out["eta"]["cpu_hours"] > 0
    assert spy.writes() == [] and not env.out.exists()
    assert rows(env.db, "SELECT COUNT(*) AS n FROM qc_runs")[0]["n"] == 0


def test_plan_writes_plan_file_and_run_row(env, capsys):
    """plan: plan.jsonl(본문 포함) + speakers.tsv + qc_runs(planned, design 에 seed·sha256). 가중치는 풀/뽑은 수."""
    out = plan(capsys, env, "--limit-speakers", "3", n=10)
    run = qc_repo.get_run(env.db, out["run_id"])
    assert run["status"] == "planned" and run["arm"] == "base" and run["kind"] == "weekly" and run["n_planned"] == 30
    assert run["design"]["seed"] == 11 and run["design"]["plan_sha256"] == out["plan_sha256"] and run["design"]["n_per_speaker"] == 10
    items = plan_items(env, out["run_id"])
    assert len(items) == 30 and {i["weight"] for i in items} == {3.0} and all(i["text"] and i["filepath"] for i in items)
    tsv = (env.out / str(out["run_id"]) / "speakers.tsv").read_text(encoding="utf-8").splitlines()
    assert tsv[0] == "speaker_id\tpopulation\tpool\tplanned" and len(tsv) == 4


def test_plan_is_reproducible_by_seed(env, capsys):
    """같은 seed → 같은 계획(sha256 동일), 다른 seed → 다르다."""
    a = plan(capsys, env, "--limit-speakers", "4")
    b = plan(capsys, env, "--limit-speakers", "4")
    assert a["plan_sha256"] == b["plan_sha256"] and a["run_id"] != b["run_id"]
    rc, c = cli(capsys, env, "plan", "--eval-version", "t-1", "--n-per-speaker", "6", "--seed", "99", "--limit-speakers", "4")
    assert rc == 0 and c["plan_sha256"] != a["plan_sha256"]


def test_plan_speaker_selection_order_budget(env, capsys):
    """--speaker/--speakers-file 로 대상 지정 · --limit-speakers · --budget(넘으면 화자 추가를 멈춘다) · 순서 id/stale."""
    f = env.tmp / "sp.txt"
    f.write_text(f"{spk_id(5)}\n# x\n{spk_id(2)}\n", encoding="utf-8")
    rc, out = cli(capsys, env, "plan", "--eval-version", "t-1", "--dry-run", "--speakers-file", str(f), "--speaker", spk_id(9), "--order", "id")
    assert rc == 0 and [s["speaker_id"] for s in out["speakers"]] == [spk_id(2), spk_id(5), spk_id(9)]
    rc, out = cli(capsys, env, "plan", "--eval-version", "t-1", "--dry-run", "--n-per-speaker", "5", "--budget", "12")
    assert rc == 0 and out["n_speakers"] == 3 and out["n_planned"] == 15
    # stale: 한 번 잰 화자는 뒤로 간다
    done = plan(capsys, env, "--speaker", spk_id(0), spk_id(1), n=3)
    assert run_fake(capsys, env, done["run_id"])[0] == 0
    rc, out = cli(capsys, env, "plan", "--eval-version", "t-1", "--dry-run", "--order", "stale")
    ids = [s["speaker_id"] for s in out["speakers"]]
    assert rc == 0 and ids[0] == spk_id(2) and ids[:3] == [spk_id(2), spk_id(3), spk_id(4)]
    rc, out = cli(capsys, env, "plan", "--eval-version", "t-1", "--dry-run", "--order", "stale", "--limit-speakers", str(N_SPK))
    assert rc == 0 and [s["speaker_id"] for s in out["speakers"]][-2:] == [spk_id(0), spk_id(1)]


def test_plan_excludes_measured_same_eval_version(env, capsys):
    """같은 eval_version 으로 잰 발화는 다음 계획에서 빠지고(비복원), 다른 eval_version 이면 다시 뽑힌다. --no-exclude-measured 로 끌 수 있다."""
    a = plan(capsys, env, "--speaker", spk_id(0), n=10)
    assert run_fake(capsys, env, a["run_id"])[0] == 0
    first = {i["utt_id"] for i in plan_items(env, a["run_id"])}
    b = plan(capsys, env, "--speaker", spk_id(0), n=10)
    second = {i["utt_id"] for i in plan_items(env, b["run_id"])}
    assert not (first & second) and {i["weight"] for i in plan_items(env, b["run_id"])} == {2.0}   # 풀 20 / 10
    c = plan(capsys, env, "--speaker", spk_id(0), n=10, ev="other-ver")
    assert {i["utt_id"] for i in plan_items(env, c["run_id"])} == first                              # 같은 seed·다른 판 → 처음과 같은 표본
    rc, d = cli(capsys, env, "plan", "--eval-version", "t-1", "--speaker", spk_id(0), "--n-per-speaker", "10", "--seed", "11", "--no-exclude-measured")
    assert rc == 0 and {i["utt_id"] for i in plan_items(env, d["run_id"])} == first


def test_plan_argument_errors(env, capsys):
    """인자 오류는 exit 2 — eval_version 비었음·너무 김 · n<1 · 뽑힌 게 0 건(이미 전부 잰 화자)."""
    assert cli(capsys, env, "plan", "--eval-version", "")[0] == 2
    assert cli(capsys, env, "plan", "--eval-version", "x" * 33)[0] == 2
    assert cli(capsys, env, "plan", "--eval-version", "t-1", "--n-per-speaker", "0")[0] == 2
    a = plan(capsys, env, "--speaker", spk_id(0), n=500)
    assert run_fake(capsys, env, a["run_id"])[0] == 0
    assert cli(capsys, env, "plan", "--eval-version", "t-1", "--speaker", spk_id(0))[0] == 2


# ---------------------------------------------------------------- 위험 화자 전수

def test_risk_arm_requires_cap_or_all(env, capsys):
    """위험 암은 상한(--risk-max-per-speaker) 또는 전수 확인(--risk-all) 없이는 시작하지 않는다 — 화자 한 명 전수가 CPU 로 40시간이라서."""
    f = env.tmp / "risk.txt"
    f.write_text(f"{spk_id(3)}\n{spk_id(4)}\n", encoding="utf-8")
    rc, out = cli(capsys, env, "plan", "--eval-version", "t-1", "--arm", "risk", "--risk-speakers-file", str(f))
    assert rc == 2 and rows(env.db, "SELECT COUNT(*) AS n FROM qc_runs")[0]["n"] == 0
    rc, out = cli(capsys, env, "plan", "--eval-version", "t-1", "--arm", "risk", "--risk-speakers-file", str(f), "--risk-all", "--dry-run")
    assert rc == 0 and out["n_planned"] == 2 * POP and out["speakers"][0]["planned"] == POP
    rc, out = cli(capsys, env, "plan", "--eval-version", "t-1", "--arm", "risk", "--risk-speakers-file", str(f), "--risk-max-per-speaker", "7")
    assert rc == 0 and out["n_planned"] == 14
    run = qc_repo.get_run(env.db, out["run_id"])
    assert run["arm"] == "risk" and run["kind"] == "risk" and run["design"]["risk_max_per_speaker"] == 7
    assert {i["weight"] for i in plan_items(env, out["run_id"])} == {POP / 7}


def test_risk_arm_bad_inputs(env, capsys):
    """위험 명단이 비었거나 등록·활성이 아닌 화자가 있으면 exit 2."""
    f = env.tmp / "risk.txt"
    f.write_text("# 비었다\n", encoding="utf-8")
    assert cli(capsys, env, "plan", "--eval-version", "t", "--arm", "risk", "--risk-speakers-file", str(f), "--risk-all")[0] == 2
    f.write_text(f"{spk_id(3)}\nnobody999\n", encoding="utf-8")
    assert cli(capsys, env, "plan", "--eval-version", "t", "--arm", "risk", "--risk-speakers-file", str(f), "--risk-all")[0] == 2
    assert cli(capsys, env, "plan", "--eval-version", "t", "--arm", "risk", "--risk-all")[0] == 2


def test_risk_from_previous_run_suspects(env, capsys):
    """이전 라운드에서 의심(누출) 표시가 붙은 화자가 다음 위험 명단이 된다(--risk-from-run). 위험 암 전수는 안 잰 것만이라 다시 돌리면 줄어든다."""
    out = plan(capsys, env, "--speaker", spk_id(2), spk_id(3), n=POP)
    items = [i for i in plan_items(env, out["run_id"]) if i["speaker_id"] == spk_id(2)]
    lead = M.syl(ref_text(2))[-6:]
    over = {i["utt_id"]: f"{lead} {i['text']}" for i in items[:6]}        # 화자 2 의 발화 6 건에 참조 끝말이 붙었다
    script = truth_script(env.db, env.tmp / "leak.json", over)
    assert run_fake(capsys, env, out["run_id"], script)[0] == 0
    assert qc_repo.suspect_speakers(env.db, out["run_id"]) == [spk_id(2)]
    # 화자 2 는 이미 전수를 쟀으므로(같은 eval_version) 위험 암 계획이 비어 exit 2(뽑힌 것 0)
    rc2, _ = cli(capsys, env, "plan", "--eval-version", "t-1", "--arm", "risk", "--risk-from-run", str(out["run_id"]), "--risk-all")
    assert rc2 == 2
    rc3, risk2 = cli(capsys, env, "plan", "--eval-version", "t-2", "--arm", "risk", "--risk-from-run", str(out["run_id"]), "--risk-all")
    assert rc3 == 0 and risk2["n_planned"] == POP and [s["speaker_id"] for s in risk2["speakers"]] == [spk_id(2)]


# ---------------------------------------------------------------- 실행·측정·롤업


def test_run_measures_planted_defects_and_rolls_up(env, capsys):
    """알려진 불량 주입(양성 대조): 누출·끝 잘림·반복·빈 소리·폭주(n_tok)·CER 불량이 각각 해당 플래그로 qc_samples 에 쌓이고 정상은 0. 화자 롤업의 의심 표시(누출·불량 화자)가 선다."""
    out = plan(capsys, env, "--speaker", spk_id(2), spk_id(3), spk_id(4), n=POP)
    items = plan_items(env, out["run_id"])
    by = {s: [i for i in items if i["speaker_id"] == spk_id(s)] for s in (2, 3, 4)}
    lead = M.syl(ref_text(2))[-6:]
    over: dict[int, Any] = {}
    leak_ids = [i["utt_id"] for i in by[2][:4]]
    for i in by[2][:4]:
        over[i["utt_id"]] = f"{lead} {i['text']}"
    cut_id, rep_id, empty_id, run_id_, bad_id = (by[3][0]["utt_id"], by[3][1]["utt_id"], by[3][2]["utt_id"], by[3][3]["utt_id"], by[3][4]["utt_id"])
    t = {i["utt_id"]: i["text"] for i in items}
    over[cut_id] = t[cut_id][: int(len(t[cut_id]) * 0.4)]
    over[rep_id] = t[rep_id] + " " + "아" * 9
    over[empty_id] = ""
    over[run_id_] = {"text": t[run_id_], "n_tok": 256}
    over[bad_id] = "전혀 다른 문장이 나왔습니다 정말로 그렇습니다"
    for i in by[4][:12]:
        over[i["utt_id"]] = "엉뚱한 소리 엉뚱한 소리 엉뚱한 소리"          # 화자 4: 12/30 불량 → 불량 화자
    script = truth_script(env.db, env.tmp / "defects.json", over)
    rc, res = run_fake(capsys, env, out["run_id"], script)
    assert rc == 0 and res["status"] == "done" and res["roll_rows"] == 3
    q = {r["utt_id"]: r for r in rows(env.db, "SELECT * FROM qc_samples WHERE run_id=%s", (out["run_id"],))}
    for u in leak_ids:
        assert q[u]["leak_flag"] == 1 and q[u]["lead_extra_syl"] == 6 and q[u]["leak_sim"] >= 0.75 and q[u]["asr_text"].startswith(lead)
    assert q[cut_id]["tail_flag"] == 1 and q[cut_id]["tail_missing_syl"] >= 3 and q[cut_id]["len_ratio"] < 0.7 and q[cut_id]["bad_flag"] == 1
    assert q[rep_id]["repeat_flag"] == 1 and q[rep_id]["collapse_flag"] == 1 and q[rep_id]["repeat_unit"] == "아"
    assert q[empty_id]["empty_flag"] == 1 and q[empty_id]["cer"] == 1.0
    assert q[run_id_]["collapse_flag"] == 1 and q[run_id_]["n_tok"] == 256 and q[run_id_]["bad_flag"] == 0
    assert q[bad_id]["bad_flag"] == 1 and q[bad_id]["leak_flag"] == 0
    normal = [r for u, r in q.items() if u not in {*leak_ids, cut_id, rep_id, empty_id, run_id_, bad_id} and r["speaker_id"] != spk_id(4)]
    assert normal and all(r["cer"] == 0 and not any(r[f] for f in ("bad_flag", "leak_flag", "tail_flag", "repeat_flag", "collapse_flag", "empty_flag")) for r in normal)
    assert all(r["threshold_version"] == 1 and r["weight"] == 1.0 and r["spk_sim"] is None and r["arm"] == "base" for r in q.values())
    roll = {r["speaker_id"]: r for r in rows(env.db, "SELECT * FROM qc_speaker_roll WHERE run_id=%s", (out["run_id"],))}
    assert roll[spk_id(2)]["n_leak"] == 4 and roll[spk_id(2)]["suspect_leak"] == 1 and roll[spk_id(2)]["suspect_bad"] == 0
    assert roll[spk_id(4)]["n_bad"] == 12 and roll[spk_id(4)]["suspect_bad"] == 1 and roll[spk_id(4)]["suspect_leak"] == 0
    assert roll[spk_id(3)]["n_tail"] == 1 and roll[spk_id(3)]["n_repeat"] == 1 and roll[spk_id(3)]["n_empty"] == 1
    assert roll[spk_id(3)]["n_collapse"] == sum(r["collapse_flag"] for r in q.values() if r["speaker_id"] == spk_id(3)) >= 2
    assert roll[spk_id(3)]["weight_sum"] == POP and roll[spk_id(3)]["n"] == POP and roll[spk_id(3)]["threshold_version"] == 1
    assert rows(env.db, "SELECT n_measured, n_error FROM qc_runs WHERE run_id=%s", (out["run_id"],))[0] == {"n_measured": 90, "n_error": 0}


def test_run_is_resumable_and_idempotent(env, capsys):
    """--max-utts 로 끊어 돌려도 이어서 끝난다 · 이미 쌓인 것은 다시 받아쓰지 않는다(어댑터 호출에 안 나온다) · 끝난 라운드를 다시 돌리면 할 일 0 · qc_samples 행은 늘지 않는다."""
    out = plan(capsys, env, "--limit-speakers", "5")
    rid = out["run_id"]
    rc, r1 = run_fake(capsys, env, rid, None, "--max-utts", "12", "--chunk-size", "5")
    assert rc == 0 and r1["measured_now"] == 12 and r1["status"] == "running" and r1["remaining"] == 18 and r1["roll_rows"] == 0
    assert qc_repo.get_run(env.db, rid)["status"] == "running" and rows(env.db, "SELECT COUNT(*) AS n FROM qc_speaker_roll")[0]["n"] == 0
    first = {r["utt_id"]: r["measured_at"] for r in rows(env.db, "SELECT utt_id, measured_at FROM qc_samples WHERE run_id=%s", (rid,))}
    rc, r2 = run_fake(capsys, env, rid)
    assert rc == 0 and r2["measured_now"] == 18 and r2["status"] == "done" and r2["remaining"] == 0 and r2["roll_rows"] == 5
    after = {r["utt_id"]: r["measured_at"] for r in rows(env.db, "SELECT utt_id, measured_at FROM qc_samples WHERE run_id=%s", (rid,))}
    assert len(after) == 30 and all(after[u] == t for u, t in first.items())          # 먼저 쌓인 행은 그대로(다시 쓰지 않았다)
    rc, r3 = run_fake(capsys, env, rid)
    assert rc == 0 and r3["measured_now"] == 0 and r3["status"] == "done" and rows(env.db, "SELECT COUNT(*) AS n FROM qc_samples")[0]["n"] == 30


def test_roll_is_idempotent_and_matches_samples(env, capsys):
    """roll 은 몇 번 불러도 같고(행 수·값), qc_samples 의 합과 맞는다."""
    out = plan(capsys, env, "--limit-speakers", "3")
    assert run_fake(capsys, env, out["run_id"])[0] == 0
    a = rows(env.db, "SELECT speaker_id, n, n_bad, weight_sum, cer_mean FROM qc_speaker_roll ORDER BY speaker_id")
    rc, res = cli(capsys, env, "roll", "--run-id", str(out["run_id"]))
    assert rc == 0 and res["roll_rows"] == 3 and a == rows(env.db, "SELECT speaker_id, n, n_bad, weight_sum, cer_mean FROM qc_speaker_roll ORDER BY speaker_id")
    assert sum(r["n"] for r in a) == rows(env.db, "SELECT COUNT(*) AS n FROM qc_samples")[0]["n"] == 18
    assert cli(capsys, env, "roll", "--run-id", "9999")[0] == 2


def test_weight_is_pool_over_n_and_sums_to_pool(env, capsys):
    """가중치 = 풀/뽑은 수: 화자 풀 30·표본 6 → 5.0 이고 라운드의 화자별 가중치 합 = 풀(롤업 weight_sum). 두 번째 라운드는 풀이 줄어 가중치가 바뀐다."""
    out = plan(capsys, env, "--limit-speakers", "2")
    assert run_fake(capsys, env, out["run_id"])[0] == 0
    assert {r["weight"] for r in rows(env.db, "SELECT weight FROM qc_samples")} == {5.0}
    assert {r["weight_sum"] for r in rows(env.db, "SELECT weight_sum FROM qc_speaker_roll")} == {30.0}
    out2 = plan(capsys, env, "--limit-speakers", "2", "--order", "id")
    assert {i["weight"] for i in plan_items(env, out2["run_id"])} == {24 / 6}


def test_read_errors_are_recorded_not_measured(env, capsys):
    """소리 파일이 없으면 그 행은 read_error 로 쌓이고(측정값 NULL) 롤업은 n 이 아니라 n_error 로 센다 · 오류 행은 다음 계획의 「이미 잰」 에 들지 않는다(다시 뽑힐 수 있다)."""
    out = plan(capsys, env, "--speaker", spk_id(0), n=POP)
    items = plan_items(env, out["run_id"])
    for i in items[:4]:
        (env.root / i["filepath"]).unlink()
    rc, res = run_fake(capsys, env, out["run_id"], None, opts=("missing_files=true",))
    assert rc == 0 and res["n_error"] == 4 and res["n_measured"] == POP and res["status"] == "done"
    q = rows(env.db, "SELECT * FROM qc_samples WHERE read_error IS NOT NULL")
    assert len(q) == 4 and all(r["cer"] is None and r["bad_flag"] is None and r["read_error"].startswith("FileNotFoundError") for r in q)
    roll = rows(env.db, "SELECT * FROM qc_speaker_roll")[0]
    assert roll["n"] == POP - 4 and roll["n_error"] == 4 and roll["weight_sum"] == POP - 4
    rc, nxt = cli(capsys, env, "plan", "--eval-version", "t-1", "--speaker", spk_id(0), "--n-per-speaker", "50", "--dry-run")
    assert rc == 0 and nxt["speakers"][0]["pool"] == 4 and nxt["n_planned"] == 4          # 오류 4건만 다시 뽑을 수 있다


def test_unsafe_filepath_is_not_read(env, capsys):
    """DB 의 filepath 가 절대경로·`..` 이면 읽지 않고 read_error — 어댑터는 그 키를 받지 않는다."""
    out = plan(capsys, env, "--speaker", spk_id(0), n=POP)
    items = plan_items(env, out["run_id"])
    assert len(items) == POP
    p = env.out / str(out["run_id"]) / "plan.jsonl"
    lines = p.read_text(encoding="utf-8").splitlines()
    first, second = json.loads(lines[0]), json.loads(lines[1])
    first["filepath"], second["filepath"] = "../../etc/passwd", "/abs/path.flac"
    lines[0], lines[1] = json.dumps(first, ensure_ascii=False), json.dumps(second, ensure_ascii=False)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    qc_repo.set_run_status(env.db, out["run_id"], "planned", design_patch={"plan_sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    script = truth_script(env.db, env.tmp / "t.json")
    rc, res = run_fake(capsys, env, out["run_id"], script)
    assert rc == 0 and res["n_error"] == 2
    bad = rows(env.db, "SELECT utt_id, read_error FROM qc_samples WHERE read_error IS NOT NULL")
    assert {r["utt_id"] for r in bad} == {first["utt_id"], second["utt_id"]} and all("filepath" in r["read_error"] for r in bad)


def test_store_asr_text_modes(env, capsys):
    """--store-asr-text: none(저장 안 함) · flagged(플래그 있는 행만, 기본) · all."""
    counts = {}
    for mode in ("none", "flagged", "all"):
        out = plan(capsys, env, "--speaker", spk_id(0), n=4, ev=f"e-{mode}")
        items = plan_items(env, out["run_id"])
        script = truth_script(env.db, env.tmp / f"{mode}.json", {items[0]["utt_id"]: ""})
        assert run_fake(capsys, env, out["run_id"], script, "--store-asr-text", mode)[0] == 0
        counts[mode] = rows(env.db, "SELECT SUM(asr_text IS NOT NULL) AS n FROM qc_samples WHERE run_id=%s", (out["run_id"],))[0]["n"]
    assert counts == {"none": 0, "flagged": 1, "all": 4}


def test_adapter_contract_violation_fails_the_run_and_resumes(env, capsys):
    """어댑터가 계약을 어기면(결과 키 불일치) 조용히 어긋난 값을 쌓지 않고 라운드를 failed 로 남긴다(exit 5) — 아무것도 안 쌓였고, 좋은 어댑터로 같은 run 을 이어 끝낼 수 있다. 묶음 전체 예외도 같다."""
    out = plan(capsys, env, "--limit-speakers", "2")
    rid = out["run_id"]
    rc, _ = cli(capsys, env, "run", "--run-id", str(rid), "--asr-adapter", "tests.test_qc_eval.BadKeyAdapter")
    assert rc == 5 and qc_repo.get_run(env.db, rid)["status"] == "failed" and rows(env.db, "SELECT COUNT(*) AS n FROM qc_samples")[0]["n"] == 0
    assert "ValueError" in qc_repo.get_run(env.db, rid)["error"]
    rc, _ = cli(capsys, env, "run", "--run-id", str(rid), "--asr-adapter", "tests.test_qc_eval.BoomAdapter")
    assert rc == 5 and "RuntimeError" in qc_repo.get_run(env.db, rid)["error"]
    assert "adapter" not in qc_repo.get_run(env.db, rid)["design"]          # 아무것도 못 쌓은 어댑터는 라운드를 못 박지 않는다
    rc, res = run_fake(capsys, env, rid)
    assert rc == 0 and res["status"] == "done" and res["n_measured"] == 12 and qc_repo.get_run(env.db, rid)["design"]["adapter"]["name"] == "fake"


def test_adapter_change_midway_is_refused(env, capsys):
    """한 라운드를 시작한 측정기(이름·판)와 다른 어댑터로 잇지 않는다(exit 2) — 판이 다른 측정값을 섞지 않는다."""
    out = plan(capsys, env, "--limit-speakers", "2")
    assert run_fake(capsys, env, out["run_id"], None, "--max-utts", "3")[0] == 0
    rc, _ = run_fake(capsys, env, out["run_id"], None, adapter="tests.test_qc_eval.FakeV2")
    assert rc == 2 and rows(env.db, "SELECT COUNT(*) AS n FROM qc_samples")[0]["n"] == 3
    assert run_fake(capsys, env, out["run_id"])[0] == 0                                    # 같은 어댑터로는 이어진다


def test_plan_file_tamper_and_missing(env, capsys):
    """계획 파일이 바뀌었거나(sha256 불일치) 없으면 exit 2 — 아무것도 쌓지 않는다."""
    out = plan(capsys, env, "--limit-speakers", "2")
    p = env.out / str(out["run_id"]) / "plan.jsonl"
    p.write_text(p.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert run_fake(capsys, env, out["run_id"])[0] == 2
    p.unlink()
    assert run_fake(capsys, env, out["run_id"])[0] == 2
    assert rows(env.db, "SELECT COUNT(*) AS n FROM qc_samples")[0]["n"] == 0


def test_run_and_status_unknown_run_and_bad_args(env, capsys):
    """없는 라운드 · 잘못된 어댑터 지정 · chunk-size 0 은 exit 2. status 는 qc_runs 행을 낸다."""
    assert run_fake(capsys, env, 4242)[0] == 2
    out = plan(capsys, env, "--limit-speakers", "2")
    assert cli(capsys, env, "run", "--run-id", str(out["run_id"]), "--asr-adapter", "nope")[0] == 2
    assert run_fake(capsys, env, out["run_id"], None, "--chunk-size", "0")[0] == 2
    rc, st = cli(capsys, env, "status", "--run-id", str(out["run_id"]))
    assert rc == 0 and st["status"] == "planned" and st["arm"] == "base" and st["design"]["plan_lines"] == 12
    assert cli(capsys, env, "status", "--run-id", "4242")[0] == 2


def test_missing_credentials_fail_closed(env, capsys, monkeypatch):
    """접속 키가 없으면 폴백하지 않고 exit 2(읽기·쓰기 접두 각각)."""
    for k in ("HOST", "PASSWORD"):
        monkeypatch.delenv(f"SSGT_{k}")
    rc, _ = cli(capsys, env, "plan", "--eval-version", "t")
    assert rc == 2


def test_tables_missing_exit_4(fresh_db, tmp_path, capsys):
    """스키마 v8 이행 전(qc_* 없음)이면 exit 4 로 이행을 안내한다."""
    fresh_db.call_with_retry(lambda cur: [cur.execute(f"DROP TABLE {t}") for t in ("qc_speaker_roll", "qc_samples", "qc_runs")])
    populate(fresh_db, tmp_path / "a", n_spk=22, write_audio=False)
    cfg_path, _ = write_config(tmp_path / "c.yaml", mk_config_dict(tmp_path / "a", INFRA))
    rc = qc_eval.main(["--config", str(cfg_path), "--env-file", "none", "--read-prefix", "SSGT_", "--write-prefix", "SSGT_", "--out-dir", str(tmp_path / "o"),
                       "plan", "--eval-version", "t"])
    assert rc == 4
    capsys.readouterr()
    assert qc_eval.main(["--config", str(cfg_path), "--env-file", "none", "--read-prefix", "SSGT_", "--write-prefix", "SSGT_", "status", "--run-id", "1"]) == 4


def test_too_few_speakers_for_chance_baseline(mdb, tmp_path, capsys, monkeypatch):
    """화자가 21명 미만이면 누출 우연 기대치를 낼 수 없어 run 이 exit 2(조용히 0 으로 두지 않는다)."""
    populate(mdb, tmp_path / "a", n_spk=5)
    cfg_path, _ = write_config(tmp_path / "c.yaml", mk_config_dict(tmp_path / "a", INFRA))
    common = ["--config", str(cfg_path), "--env-file", "none", "--read-prefix", "SSGT_", "--write-prefix", "SSGT_", "--out-dir", str(tmp_path / "o")]
    assert qc_eval.main([*common, "plan", "--eval-version", "t", "--n-per-speaker", "3"]) == 0
    rid = json.loads(capsys.readouterr().out.strip().splitlines()[-1])["run_id"]
    script = truth_script(mdb, tmp_path / "s.json")
    rc = qc_eval.main([*common, "run", "--run-id", str(rid), "--asr-adapter", "lib.qc_asr.FakeAsrAdapter", "--asr-option", f"script={script}"])
    assert rc == 2


def test_chunking_honors_chunk_size_and_contract_helpers(env, capsys):
    """어댑터는 chunk-size 건씩 받는다(마지막은 나머지) · measure_chunk 는 길이·키 불일치를 ValueError."""
    out = plan(capsys, env, "--limit-speakers", "2")      # 12 건
    seen: list[int] = []

    class Spy(FakeAsrAdapter):
        def transcribe(self, jobs):
            seen.append(len(jobs))
            return super().transcribe(jobs)

    script = truth_script(env.db, env.tmp / "t.json")
    env.mp.setattr(qc_eval, "load_adapter", lambda spec, opts=None: Spy(**(opts or {})))
    rc, _ = cli(capsys, env, "run", "--run-id", str(out["run_id"]), "--asr-adapter", "x.Y", "--asr-option", f"script={script}", "--chunk-size", "5")
    assert rc == 0 and seen == [5, 5, 2]
    with pytest.raises(ValueError, match="길이"):
        qc_eval.measure_chunk([qc_eval.PlanItem(1, "s", 0, 0, 1.0, "f", None, None, "가", None)], [], {}, [], "none")
    with pytest.raises(ValueError, match="키"):
        qc_eval.measure_chunk([qc_eval.PlanItem(1, "s", 0, 0, 1.0, "f", None, None, "가", None)], [AsrResult("2", "가")], {}, [], "none")
    assert AsrJob("1", Path("a")).dur is None


def test_safe_audio_path_and_asr_text_policy():
    """경로 안전: 비었음·절대·`..` 은 None · 정상은 root 아래. 저장 정책 함수."""
    root = Path("/r")
    assert qc_eval._safe_audio_path(root, None) is None and qc_eval._safe_audio_path(root, "") is None
    assert qc_eval._safe_audio_path(root, "/etc/x") is None and qc_eval._safe_audio_path(root, "a/../../x") is None
    assert qc_eval._safe_audio_path(root, "a/b.flac") == Path("/r/a/b.flac")
    assert qc_eval._asr_text_for("none", {"bad_flag": 1}, "t") is None and qc_eval._asr_text_for("all", {}, "t") == "t"
    assert qc_eval._asr_text_for("flagged", {"bad_flag": 0, "leak_flag": 1}, "t") == "t" and qc_eval._asr_text_for("flagged", {"bad_flag": 0}, "t") is None


def test_plan_file_roundtrip(tmp_path):
    """write_plan / read_plan: 줄 수·sha256 일치, 원자적(임시 파일 안 남는다)."""
    from lib.qc_sampler import PlanItem, SpeakerPlan

    it = PlanItem(7, "s", 1, 2, 3.5, "a/b.flac", 1.5, "cv", "텍스트", None)
    n, sha = qc_eval.write_plan(tmp_path / "p" / "plan.jsonl", [SpeakerPlan("s", 10, 10, (it,)), SpeakerPlan("t", 0, 0, ())])
    items, sha2 = qc_eval.read_plan(tmp_path / "p" / "plan.jsonl")
    assert n == 1 and items == [it] and sha == sha2 and [p.name for p in (tmp_path / "p").iterdir()] == ["plan.jsonl"]
    assert qc_eval.plan_file(Path("o"), 5) == Path("o/5/plan.jsonl")


def test_unused_constants_sanity():
    """모듈 상수: 읽기 접두 기본값은 읽기 전용 계정(DB_RO_), 쓰기는 qc 전용(DB_QC_) — 서로 다르다."""
    ap = qc_eval.build_parser()
    a = ap.parse_args(["--config", "c", "status", "--run-id", "1"])
    assert a.read_prefix == "DB_RO_" and a.write_prefix == "DB_QC_" and N_BATCH * N_PER == POP and qckit.N_SPK == N_SPK
