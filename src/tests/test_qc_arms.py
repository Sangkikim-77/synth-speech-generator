'test qc arms'

# ruff: noqa: F811  (pytest 픽스처를 import 한 뒤 인자로 받는다)
from __future__ import annotations

import json
from typing import Any

import pymysql
import pytest

from lib import qc_metrics as M
from lib import qc_repo, qc_report
from lib.qc_asr import FakeAsrAdapter
from scripts import qc_eval
from scripts import qc_report as cli_report
from tests.qckit import N_SPK, SqlSpy, ref_text, snapshot, spk_id, truth_script
from tests.test_qc_eval import POP, cli, env, plan, plan_items, rows, run_fake  # noqa: F401

LEAKER = 5


def leaky_script(env, name: str):
    """화자 LEAKER 의 모든 발화에 그 화자 ref_text 끝말이 앞에 붙는 받아쓰기(나머지는 정답)."""
    lead = M.syl(ref_text(LEAKER))[-6:]
    ids = rows(env.db, "SELECT utt_id, text FROM utterances WHERE speaker_id=%s", (spk_id(LEAKER),))
    return truth_script(env.db, env.tmp / name, {int(r["utt_id"]): f"{lead} {r['text']}" for r in ids})


def overall(env, run_id: int) -> dict[str, Any]:
    """라운드 전체 요약(읽기 전용 연결)."""
    r = qc_repo.open_reader(env.db.creds, 1, 5)
    try:
        return qc_report.overall(r, run_id)
    finally:
        r.close()


# ---------------------------------------------------------------- QE1-01


def test_risk_census_does_not_move_the_base_headline(env, capsys):
    'test qc arms'
    script = leaky_script(env, "leaky.json")
    r1 = plan(capsys, env, ev="ev-x")
    assert run_fake(capsys, env, r1["run_id"], script)[0] == 0
    o1 = overall(env, r1["run_id"])
    assert o1["n"] == N_SPK * 6 and o1["leak"] == 6 and o1["n_speakers"] == N_SPK

    risk_file = env.tmp / "risk.txt"
    risk_file.write_text(f"{spk_id(LEAKER)}\n", encoding="utf-8")
    rc, rp = cli(capsys, env, "plan", "--eval-version", "ev-x", "--arm", "risk", "--risk-speakers-file", str(risk_file), "--risk-all")
    assert rc == 0 and rp["n_planned"] == POP - 6                                          # 위험 암은 이미 잰 것(기본 암 6)을 건너뛴다
    assert run_fake(capsys, env, rp["run_id"], script)[0] == 0
    assert rows(env.db, "SELECT arm, COUNT(*) AS n FROM qc_samples WHERE speaker_id=%s GROUP BY arm ORDER BY arm", (spk_id(LEAKER),)) == [{"arm": "base", "n": 6}, {"arm": "risk", "n": POP - 6}]

    r3 = plan(capsys, env, ev="ev-x")
    items = [i for i in plan_items(env, r3["run_id"]) if i["speaker_id"] == spk_id(LEAKER)]
    assert len(items) == 6 and {i["weight"] for i in items} == {(POP - 6) / 6}              # 풀 = 30 − 기본 암 6(위험 암 24 는 풀을 줄이지 않는다)
    assert run_fake(capsys, env, r3["run_id"], script)[0] == 0
    o3 = overall(env, r3["run_id"])
    assert (o3["n"], o3["leak"], o3["n_speakers"]) == (N_SPK * 6, 6, N_SPK) and o3["leak_rate"] == o1["leak_rate"] == round(6 / 150, 4)
    assert o3["arm"] == "base" and overall(env, rp["run_id"])["arm"] == "risk"
    # 대조(옛 동작 = 모든 암 제외): 모든 암의 기록은 30 건 전부라 그 화자의 풀이 비었을 것이다 — 기본 암 제외는 12 건뿐
    assert len(qc_repo.measured_utts(env.db, "ev-x", spk_id(LEAKER), None)) == POP
    assert len(qc_repo.measured_utts(env.db, "ev-x", spk_id(LEAKER), qc_repo.BASE_ARMS)) == 12


def test_measured_utts_arm_filter(env, capsys):
    """measured_utts: arms=None 은 모든 암, BASE_ARMS 는 base·confirm 만, 빈 목록은 빈 집합. 위험 암 기록은 기본 암 제외에 들지 않는다."""
    a = plan(capsys, env, "--speaker", spk_id(0), n=4, ev="ev-a")
    run_fake(capsys, env, a["run_id"])
    rf = env.tmp / "r.txt"
    rf.write_text(f"{spk_id(0)}\n", encoding="utf-8")
    rc, rp = cli(capsys, env, "plan", "--eval-version", "ev-a", "--arm", "risk", "--risk-speakers-file", str(rf), "--risk-max-per-speaker", "5")
    assert rc == 0
    run_fake(capsys, env, rp["run_id"])
    rc, cp = cli(capsys, env, "plan", "--eval-version", "ev-a", "--arm", "confirm", "--speaker", spk_id(0), "--n-per-speaker", "3", "--seed", "3")
    assert rc == 0
    run_fake(capsys, env, cp["run_id"])
    allm = qc_repo.measured_utts(env.db, "ev-a", spk_id(0))
    base_only = qc_repo.measured_utts(env.db, "ev-a", spk_id(0), ("base",))
    both = qc_repo.measured_utts(env.db, "ev-a", spk_id(0), qc_repo.BASE_ARMS)
    risk_only = qc_repo.measured_utts(env.db, "ev-a", spk_id(0), ("risk",))
    assert len(base_only) == 4 and len(risk_only) == 5 and len(both) == 7 and allm == base_only | risk_only | both and both < allm
    assert qc_repo.measured_utts(env.db, "ev-a", spk_id(0), ()) == set() and qc_repo.BASE_ARMS == ("base", "confirm")


def test_base_plan_after_base_rounds_still_excludes(env, capsys):
    """기본 암끼리의 비복원은 그대로다(같은 eval_version 의 기본 암이 잰 발화는 다음 기본 라운드에서 빠진다)."""
    a = plan(capsys, env, "--speaker", spk_id(1), n=10, ev="ev-b")
    run_fake(capsys, env, a["run_id"])
    b = plan(capsys, env, "--speaker", spk_id(1), n=10, ev="ev-b")
    assert not ({i["utt_id"] for i in plan_items(env, a["run_id"])} & {i["utt_id"] for i in plan_items(env, b["run_id"])})


def test_combined_report_merges_arms_without_double_count(env, capsys):
    """보고서에서 따로 합쳐 본다: 같은 eval_version 의 기본·위험 암을 화자별로 합산(발화 중복 제거) — 위험 화자는 전수(30)가 보이고 arms 에 두 암이 나온다. 라운드 보고는 암별 그대로."""
    script = leaky_script(env, "leaky2.json")
    r1 = plan(capsys, env, ev="ev-c")
    assert run_fake(capsys, env, r1["run_id"], script)[0] == 0
    rf = env.tmp / "risk.txt"
    rf.write_text(f"{spk_id(LEAKER)}\n", encoding="utf-8")
    rc, rp = cli(capsys, env, "plan", "--eval-version", "ev-c", "--arm", "risk", "--risk-speakers-file", str(rf), "--risk-all", "--no-exclude-measured")
    assert rc == 0 and rp["n_planned"] == POP                                                # 제외를 끄면 기본 암이 잰 것도 다시(중복 측정)
    assert run_fake(capsys, env, rp["run_id"], script)[0] == 0
    r = qc_repo.open_reader(env.db.creds, 1, 5)
    try:
        comb = {x["group"]: x for x in qc_report.combined_by_speaker(r, "ev-c")}
        assert comb[spk_id(LEAKER)]["n"] == POP and comb[spk_id(LEAKER)]["leak"] == POP and comb[spk_id(LEAKER)]["arms"] == "base,risk"
        assert comb[spk_id(0)]["n"] == 6 and comb[spk_id(0)]["arms"] == "base" and len(comb) == N_SPK
        assert qc_report.combined_by_speaker(r, "ev-c", min_n=7)[0]["group"] == spk_id(LEAKER) and len(qc_report.combined_by_speaker(r, "ev-c", min_n=7)) == 1
        assert len(qc_report.combined_by_speaker(r, "ev-c", limit=3)) == 3 and qc_report.combined_by_speaker(r, "none") == []
        assert qc_report.overall(r, r1["run_id"])["leak"] == 6                               # 기본 라운드 숫자는 위험 암과 무관
    finally:
        r.close()
    capsys.readouterr()
    base = ["--config", env.common[1], "--env-file", "none", "--read-prefix", "SSGT_", "--combined-eval-version", "ev-c"]
    assert cli_report.main(base) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["rows"][0]["group"] == spk_id(LEAKER) and "KPI" in d["note"]
    assert cli_report.main([*base, "--format", "tsv", "--limit", "2"]) == 0 and len(capsys.readouterr().out.strip().splitlines()) == 3


# ---------------------------------------------------------------- QE1-03


class PerfFake(FakeAsrAdapter):
    """성능 옵션(threads)만 다른 같은 측정기 — PERF_KEYS 로 identity 에서 뺀다."""

    name = "perffake"
    PERF_KEYS = frozenset({"threads"})

    def __init__(self, threads: str = "1", **kw: Any) -> None:
        super().__init__(**kw)
        self.threads = threads

    def info(self) -> dict[str, Any]:
        return {**super().info(), "threads": self.threads}


def test_adapter_options_are_part_of_round_identity(env, capsys):
    """한 라운드는 첫 측정이 쌓일 때 측정기 identity"""

    out = plan(capsys, env, "--limit-speakers", "2")
    assert run_fake(capsys, env, out["run_id"], None, "--max-utts", "3")[0] == 0
    run = qc_repo.get_run(env.db, out["run_id"])
    assert run["design"]["adapter_identity"]["script_sha"] and run["design"]["adapter"]["name"] == "fake"
    rc, _ = run_fake(capsys, env, out["run_id"], None, opts=("default=zz",))                  # 같은 script·다른 default
    assert rc == 2 and rows(env.db, "SELECT COUNT(*) AS n FROM qc_samples")[0]["n"] == 3
    other = env.tmp / "other.json"
    other.write_text(json.dumps({"1": "다른 답"}), encoding="utf-8")
    rc, _ = cli(capsys, env, "run", "--run-id", str(out["run_id"]), "--asr-adapter", "lib.qc_asr.FakeAsrAdapter", "--asr-option", f"script={other}")
    assert rc == 2 and rows(env.db, "SELECT COUNT(*) AS n FROM qc_samples")[0]["n"] == 3
    rc, res = run_fake(capsys, env, out["run_id"], None, opts=("missing_files=false",))        # 같은 값(기본값을 명시) — 같은 측정기
    assert rc == 0 and res["status"] == "done"


def test_perf_only_options_do_not_break_resume(env, capsys):
    """성능 옵션(PERF_KEYS)만 바뀐 재개는 허용한다(스레드 수를 바꿔 이어 돌리기) — 의미 옵션(default)이 바뀌면 거부."""
    out = plan(capsys, env, "--limit-speakers", "2")
    script = truth_script(env.db, env.tmp / "t.json")
    a = "tests.test_qc_arms.PerfFake"
    assert run_fake(capsys, env, out["run_id"], script, "--max-utts", "4", adapter=a, opts=("threads=1",))[0] == 0
    assert run_fake(capsys, env, out["run_id"], script, "--max-utts", "4", adapter=a, opts=("threads=8",))[0] == 0
    assert qc_repo.get_run(env.db, out["run_id"])["design"]["adapter"]["threads"] == "1"       # 처음 값이 기록
    rc, _ = run_fake(capsys, env, out["run_id"], script, adapter=a, opts=("threads=8", "default=q"))
    assert rc == 2
    assert run_fake(capsys, env, out["run_id"], script, adapter=a, opts=("threads=2",))[0] == 0


def test_identity_contract():
    """AsrAdapter.identity() = info() − PERF_KEYS. Whisper 어댑터는 model·dtype·max_new_tokens·head_sec·resampler 가 측정 의미, threads·batch_size 만 성능."""
    from lib.qc_whisper_cpu import WhisperCpuAdapter

    a, b = WhisperCpuAdapter(threads="2", batch_size="8"), WhisperCpuAdapter(threads="16", batch_size="1")
    assert a.identity() == b.identity() and "threads" not in a.identity() and "batch_size" not in a.identity() and a.info()["threads"] == 2
    for kw in ({"head_sec": "4"}, {"model": "openai/whisper-small"}, {"dtype": "bfloat16"}, {"max_new_tokens": "128"}):
        assert WhisperCpuAdapter(**kw).identity() != a.identity(), kw
    assert a.identity()["resampler"] in ("soxr", "scipy") and FakeAsrAdapter({"1": "a"}).identity() != FakeAsrAdapter({"1": "b"}).identity()
    assert FakeAsrAdapter(default="x").identity() != FakeAsrAdapter().identity() and FakeAsrAdapter({"1": "a"}).identity() == FakeAsrAdapter({"1": "a"}).identity()


# ---------------------------------------------------------------- QE1-04


@pytest.mark.parametrize("stmt,target", [
    ("UPDATE agg_speaker_bin SET qc_sec=qc_sec+1", "agg_speaker_bin"),
    ("UPDATE batches SET qc_attempt=1 WHERE batch_id IN (SELECT run_id FROM qc_runs)", "batches"),
    ("INSERT INTO utterances SELECT * FROM qc_samples", "utterances"),
    ("INSERT IGNORE INTO qc_samples (a) VALUES (1)", "qc_samples"),
    ("insert into `qc_runs` (a) values (1)", "qc_runs"),
    ("UPDATE qc_speaker_roll SET n=1", "qc_speaker_roll"),
    ("DELETE FROM utterances WHERE utt_id IN (SELECT utt_id FROM qc_samples)", "utterances"),
    ("REPLACE INTO agg_daily VALUES (1)", "agg_daily"),
    ("ALTER TABLE utterances ADD COLUMN qc_x INT", "utterances"),
    ("DROP TABLE IF EXISTS qc_runs", "qc_runs"),
    ("CREATE TABLE IF NOT EXISTS qc_runs (a INT)", "qc_runs"),
    ("TRUNCATE TABLE batches", "batches"),
])
def test_spy_target_parsing(stmt, target):
    """SqlSpy 는 쓰기 문장의 **대상 표**로 판정한다 — 열 이름(qc_sec)·부분 질의(FROM qc_samples)에 `qc_` 가 있어도 비 qc 표 쓰기는 비 qc 로 센다(QE1-04)."""
    assert SqlSpy.target_of(stmt) == target


def test_spy_counts_only_qc_table_writes(monkeypatch):
    """문장 단위: 비 qc 표를 겨냥한 쓰기는 `qc_` 글자가 있어도 non_qc_writes 에 들고, 해석 못 하는 쓰기도 들며(fail-closed), qc 표 쓰기·읽기는 안 든다."""
    spy = SqlSpy(monkeypatch)
    spy.stmts += ["UPDATE agg_speaker_bin SET qc_sec=qc_sec+1", "UPDATE batches SET qc_attempt=1", "INSERT INTO qc_samples (a) VALUES (1)", "SELECT * FROM utterances",
                  "UPDATE utterances SET cer=1 WHERE utt_id IN (SELECT utt_id FROM qc_samples)", "WEIRD", "INSERT INTO (broken"]
    assert spy.non_qc_writes() == ["UPDATE agg_speaker_bin SET qc_sec=qc_sec+1", "UPDATE batches SET qc_attempt=1",
                                   "UPDATE utterances SET cer=1 WHERE utt_id IN (SELECT utt_id FROM qc_samples)", "INSERT INTO (broken"]


@pytest.mark.parametrize("evil", [
    "UPDATE batches SET status='qc_done' WHERE status='synthesized'",                 # commit_qc 식: 배치 상태 전이(픽스처 배치가 synthesized 라 실제로 바뀐다)
    "UPDATE agg_speaker_bin SET qc_sec = qc_sec + 1, pass_sec = pass_sec + 1",        # credit 이동
    "UPDATE batches SET qc_attempt = 1",
    "UPDATE utterances SET qc_version = 1, qc_at = NOW()",
])
def test_commit_qc_style_mutants_are_caught_twice(env, capsys, monkeypatch, evil):
    """commit_qc 흉내(qc_worker 보류 경로)를 평가에 몰래 섞는 뮤턴트 4종 — 지문(CHECKSUM·행 수) 단언과 쓰기 대상 단언이 **둘 다** 잡는다. 픽스처 배치는 `synthesized`(운영과 같다)라 `qc_done` 전이도 무변경이 아니다."""
    assert rows(env.db, "SELECT DISTINCT status FROM batches") == [{"status": "synthesized"}]
    before = snapshot(env.db)
    orig = qc_repo.insert_samples

    def evil_insert(db, run_id, arm, rows_, th=M.THRESHOLD_VERSION):
        n = orig(db, run_id, arm, rows_, th)
        db.call_with_retry(lambda cur: cur.execute(evil))
        return n

    monkeypatch.setattr(qc_repo, "insert_samples", evil_insert)
    spy = SqlSpy(monkeypatch)
    out = plan(capsys, env, n=2)
    assert run_fake(capsys, env, out["run_id"])[0] == 0
    assert snapshot(env.db) != before
    assert [s for s in spy.non_qc_writes() if evil in s]


def test_split_accounts_rw(env, capsys):
    """권한이 다른 두 계정으로 전 구간이 돈다: 읽기 계정(SELECT 만)·쓰기 계정(qc_* SELECT·INSERT·UPDATE 만, utterances·speakers 읽기 권한 없음). 읽기를 쓰기 계정으로 보내는 변형(M06)은 1142 로 실패한다."""
    db = env.db
    name = db.creds.database
    stmts = ["DROP USER IF EXISTS 'qct_w'@'%'", "DROP USER IF EXISTS 'qct_r'@'%'", "CREATE USER 'qct_w'@'%' IDENTIFIED BY 'pw-w'", "CREATE USER 'qct_r'@'%' IDENTIFIED BY 'pw-r'",
             f"GRANT SELECT ON `{name}`.* TO 'qct_r'@'%'"] + [f"GRANT SELECT, INSERT, UPDATE ON `{name}`.`{t}` TO 'qct_w'@'%'" for t in qc_repo.QC_TABLES]
    for s in stmts:
        db.call_with_retry(lambda cur, s=s: cur.execute(s))
    try:
        c = db.creds
        for prefix, user, pw in (("SSGR_", "qct_r", "pw-r"), ("SSGW_", "qct_w", "pw-w")):
            for k, v in (("HOST", c.host), ("PORT", str(c.port)), ("USER", user), ("PASSWORD", pw), ("NAME", name)):
                env.mp.setenv(f"{prefix}{k}", v)
        common = ["--config", env.common[1], "--env-file", "none", "--read-prefix", "SSGR_", "--write-prefix", "SSGW_", "--out-dir", str(env.out)]
        capsys.readouterr()
        assert qc_eval.main([*common, "plan", "--eval-version", "ev-s", "--n-per-speaker", "2", "--limit-speakers", "22"]) == 0
        rid = json.loads(capsys.readouterr().out.strip().splitlines()[-1])["run_id"]
        script = truth_script(db, env.tmp / "s.json")
        assert qc_eval.main([*common, "run", "--run-id", str(rid), "--asr-adapter", "lib.qc_asr.FakeAsrAdapter", "--asr-option", f"script={script}"]) == 0
        assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["status"] == "done"
        assert cli_report.main(["--config", env.common[1], "--env-file", "none", "--read-prefix", "SSGR_", "--run-id", str(rid), "--group-by", "overall"]) == 0
        capsys.readouterr()
        w = qc_repo.open_reader(c.__class__(c.host, c.port, "qct_w", "pw-w", name), 1, 5)       # 쓰기 계정 — 읽기 권한이 없다
        try:
            with pytest.raises(pymysql.err.OperationalError) as ei:
                w.call_with_retry(lambda cur: cur.execute("SELECT COUNT(*) FROM utterances"))
            assert ei.value.args[0] == 1142
        finally:
            w.close()
    finally:
        for s in ("DROP USER IF EXISTS 'qct_w'@'%'", "DROP USER IF EXISTS 'qct_r'@'%'"):
            db.call_with_retry(lambda cur, s=s: cur.execute(s))
