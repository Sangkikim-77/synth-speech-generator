"""재검사 연결(`scripts/qc_retest.py` · `slurm/qc_retest.sbatch`, LLD §13-6 v1.48) — 일회성 MySQL(수집 SQL) + 가짜 docker·sbatch·squeue·scancel·nvidia-smi(제어기). 실제 GPU·Teams 없음.

라운드 스크립트는 **진짜 `slurm/qc_eval_gpu.sbatch`** 를 그대로 돌린다(가짜는 바이너리뿐) — 제어기가 그 스크립트에 주는 환경(plan 에 `--utt-ids-file`·`--arm confirm`·`--threshold-version`,
`--n-per-speaker` 없음, run 에 `--store-asr-text all`)을 가짜 docker 의 인자 기록으로 확인한다.

고정하는 성질: 수집(재시도 발화 · synthesized · 미측정 · `qc:` 요청자 · 이미 넣은 id 제외 · 읽기 전용 세션) · 0건 쉼 · 주기 상한·초과 알림 하루 한 번 · dry-run 은 plan 을 안 만들고 상태를 따로 씀 ·
열린 라운드 먼저 이어서(같은 RUN_ID) · TERM(실패 아님 · 후속 job 유지 · 마커가 있으면 정지) · STOP/HALT 마커 · 연속 실패 3 → HALT(재시작을 넘어 셈) · plan 에서 전부 빠짐은 실패가 아님 ·
판 불일치 HALT · 알림 축소(정상 주기 생략 · 이상 즉시 · 하루 한 번 요약) · 구 state 호환 · 시크릿 비노출 · status · sbatch 가드.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import threading
import time
from pathlib import Path

import pymysql
import pytest

from scripts import qc_retest as R
from scripts.purge_trial import make_readonly_db
from tests.conftest import PROJECT
from tests.test_bad_audio import rows, run
from tests.test_qc_chain import FAKE_DOCKER, FAKE_SBATCH, FAKE_SCANCEL, FAKE_SMI, FAKE_SQUEUE, needs_bash
from tests.test_qc_mark_retry import qc_round, scenario


@pytest.fixture(autouse=True)
def _deadline():
    """시험 하나가 120 s 를 넘으면 실패로 끝낸다(무한 루프 하네스 방지). pytest-timeout 이 이미지에 없어 SIGALRM 으로."""
    def boom(signum, frame):
        raise TimeoutError("시험 120 s 초과 — 루프가 끝나지 않는다")

    old = signal.signal(signal.SIGALRM, boom)
    signal.alarm(120)
    yield
    signal.alarm(0)
    signal.signal(signal.SIGALRM, old)


# ---------------------------------------------------------------- 수집 SQL (일회성 MySQL)


def fail_row(db, uid: int, by: str, retry: int | None) -> None:
    """utt_failures 한 행 — 실패한 발화 uid 의 요청(requested_by)과 재시도로 만든 발화(retry_utt_id)."""
    run(db, "INSERT INTO utt_failures (utt_id, infra_id, batch_id, speaker_id, text_id, error_kind, est_sec, n_syllables, failed_at, retry_state, requested_by, retry_utt_id)"
            " SELECT u.utt_id, u.infra_id, u.batch_id, u.speaker_id, u.text_id, 'other', 1, 1, NOW(), 'done', %s, %s FROM utterances u WHERE u.utt_id=%s", (by, retry, uid))


@pytest.fixture()
def retest_db(tmp_path, mdb):
    """재시도 발화가 여러 처지에 있는 DB. 재시도 발화 → 처지: 11 합성·미측정(대상) · 12 합성 대기(planned) · 13 합성·이미 측정(그리고 스스로 다시 qc 재시도 요청 → 재불량) ·
    14 요청자 cli(대상 아님) · (utt 5 의 요청은 retry_utt_id 없음) · 15 합성·미측정(대상) · 16 합성·미측정(13 의 재시도 — 사슬의 다음 고리, 대상) · 9 재합성 실패(failed)."""
    path, cfg, root = scenario(tmp_path, mdb)
    fail_row(mdb, 1, "qc:5:tail", 11)
    fail_row(mdb, 2, "qc:5:repeat", 12)
    fail_row(mdb, 3, "qc:5:tail", 13)
    fail_row(mdb, 4, "cli:me", 14)
    fail_row(mdb, 5, "qc:5:tail", None)
    fail_row(mdb, 6, "qc:5:collapse", 15)
    fail_row(mdb, 8, "qc:5:tail", 9)
    fail_row(mdb, 13, "qc:9:tail", 16)
    fail_row(mdb, 11, "cli:me", None)           # 재시도 발화 11 이 사람 요청으로 실패 행을 가짐 — qc 재시도 요청이 아니므로 「재불량」이 아니다
    run(mdb, "UPDATE utterances SET status='planned' WHERE utt_id=12")
    run(mdb, "UPDATE utterances SET status='failed' WHERE utt_id=9")
    qc_round(mdb, {13: {}})
    return mdb, path


def test_collect_picks_only_synthesized_unmeasured_qc_retries(retest_db):
    """대상 = qc: 요청의 retry_utt_id 중 synthesized · qc_samples 에 없음. 합성 대기·재합성 실패·이미 측정·cli 요청자·retry_utt_id 없음은 빠진다."""
    db, _ = retest_db
    got = R.collect_ids(db, 100)
    assert got["ids"] == [11, 15, 16] and got["overflow"] is False and got["excluded"] == 0 and got["cleared"] == []


def test_collect_limit_overflow_exclude_and_cleared(retest_db):
    """상한: 정확히 limit 이면 넘침 아님, 초과하면 overflow(나머지는 다음 주기). 이미 넣은 id 는 제외(excluded) · 그중 이제 qc_samples 에 있는 것은 cleared(기억에서 지운다). 쪽 크기 1 로도 같다."""
    db, _ = retest_db
    assert R.collect_ids(db, 3)["overflow"] is False and R.collect_ids(db, 3)["ids"] == [11, 15, 16]
    g = R.collect_ids(db, 2)
    assert g["ids"] == [11, 15] and g["overflow"] is True
    g = R.collect_ids(db, 100, exclude=[11, 13, 999])
    assert g["ids"] == [15, 16] and g["excluded"] == 1 and g["cleared"] == [13]
    assert R.collect_ids(db, 2, exclude=[11], page=1)["ids"] == [15, 16] and R.collect_ids(db, 100, page=1)["ids"] == [11, 15, 16]


def test_stats_counts_the_whole_cycle(retest_db):
    """현황: 전체 6(재시도 발화) · 합성 대기 1 · 재합성 실패 1 · 합성 4 · 측정 완료 1 · 재검사 대기 3(바로 고리 3 · 사슬 뒷고리 0) · 재불량 1(13 이 스스로 다시 qc 재시도 요청됨).
    limit=0 은 현황만."""
    db, _ = retest_db
    got = R.collect_ids(db, 0)
    assert got["ids"] == [] and got["stats"] == {"total": 6, "planned": 1, "failed": 1, "synthesized": 4, "measured": 1, "bad_again": 1,
                                                 "waiting_direct": 3, "waiting_chain": 0, "chain_cut": 0, "waiting_retest": 3}
    assert R.retest_stats(db) == got["stats"]


def test_collect_works_in_a_read_only_session_and_changes_nothing(retest_db, schema_db):
    """읽기 전용 세션(INSERT/UPDATE 가 MySQL 에서 거부)으로도 돈다 — SQL 이 SELECT 뿐이다."""
    db, _ = retest_db
    ro = make_readonly_db(schema_db[1], 10)
    try:
        assert R.collect_ids(ro, 100)["ids"] == [11, 15, 16]
        with pytest.raises(pymysql.err.MySQLError) as e:
            ro.call_with_retry(lambda cur: cur.execute("DELETE FROM qc_samples"))
        assert e.value.args[0] == 1792
    finally:
        ro.close()
    assert rows(db, "SELECT COUNT(*) AS n FROM qc_samples")[0]["n"] == 1
    for sql in (R.ELIGIBLE_SQL, R.STATS_SQL, R.MEASURED_AMONG_SQL):
        assert sql.lstrip().upper().startswith("SELECT") and not any(w in sql.upper() for w in ("INSERT", "UPDATE ", "DELETE"))


def test_collect_cli_prints_json_and_reads_exclude_file(retest_db, tmp_path, capsys):
    """컨테이너 안 진입점 `collect`: 읽기 전용 계정 접두(SSGT_ 환경)로 JSON 한 줄. exclude 파일(한 줄 하나 · # 주석)을 읽는다 · 키가 없으면 exit 2."""
    db, cfg_path = retest_db
    ex = tmp_path / "ex.txt"
    ex.write_text("# 이미 넣은 id\n11\n\n", encoding="utf-8")
    envf = tmp_path / "e.env"
    envf.write_text("", encoding="utf-8")
    assert R.main(["collect", "--config", str(cfg_path), "--env-file", str(envf), "--read-prefix", "SSGT_", "--limit", "5", "--exclude-file", str(ex)]) == 0
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["ids"] == [15, 16] and out["excluded"] == 1
    assert R.main(["collect", "--config", str(cfg_path), "--env-file", str(envf), "--read-prefix", "NOPE_", "--limit", "5"]) == R.EXIT_CONFIG


# ---------------------------------------------------------------- 제어기 (가짜 docker + 진짜 qc_eval_gpu.sbatch)

# 가짜 docker 에 수집 컨테이너(이름 qc_retest_collect_<job>)를 더한다 — 나머지(plan·run)는 qc_chain 시험의 것을 그대로.
COLLECT_FAKE = r'''if name.startswith("qc_retest_collect_"):
    envf = Path(next(a.rsplit(":", 2)[0] for a in args if a.endswith(":/secrets/ro.env:ro")))
    exf = Path(next(a.rsplit(":", 2)[0] for a in args if a.endswith(":/work/exclude.txt:ro")))
    kv = dict(l.split("=", 1) for l in envf.read_text().splitlines())
    sub = args[args.index("python") + 3]
    with open(ST / "collect_seen.log", "a") as f:
        f.write(json.dumps({"mode": oct(envf.stat().st_mode & 0o777), "keys": sorted(kv), "exclude": [int(x) for x in exf.read_text().split()], "sub": sub,
                            "limit": int(opt("--limit")) if opt("--limit") else None, "prefix": opt("--read-prefix"), "user": opt("--user"),
                            "image": args[args.index("python") - 1]}) + "\n")
    if sub == "metrics":
        print(json.dumps(pop("metrics_out", {"metrics": {}})))
        sys.exit(0)
    c = pop("collects", {"rc": 0, "out": {"ids": [], "overflow": False, "excluded": 0, "cleared": [], "stats": {"total": 0}}})
    print("INFO collect user=" + kv.get("DB_RO_USER", ""), file=sys.stderr)    # 비밀이 출력에 섞인 경우 — 가려야 한다
    if c.get("touch"):
        Path(c["touch"]).write_text("x")
    if c.get("sleep"):
        time.sleep(c["sleep"])
    print(json.dumps(c["out"]))
    sys.exit(c["rc"])
'''
FAKE = FAKE_DOCKER.replace('if name.startswith("qc_chain_probe_"):', COLLECT_FAKE + 'if name.startswith("qc_chain_probe_"):', 1)
DRY = '    if "--dry-run" in args:\n'
assert FAKE.count(DRY) == 1
FAKE = FAKE.replace(DRY, DRY + '        time.sleep(float((ST / "dry_sleep").read_text())) if (ST / "dry_sleep").exists() else None   # 세기 도중 TERM 시험용\n')
assert COLLECT_FAKE in FAKE


def out_of(ids, overflow=False, cleared=(), stats=None, excluded=0):
    """가짜 수집 컨테이너의 한 번 응답."""
    return {"rc": 0, "out": {"ids": list(ids), "overflow": overflow, "excluded": excluded, "cleared": list(cleared),
                             "stats": stats if stats is not None else {"total": len(ids), "waiting_retest": len(ids)}}}


SAMPLE_METRICS = {"requests": {"total": 2290, "by_kind": {"collapse": 70, "repeat": 830, "tail": 1390}, "by_date": {"2026-11-05": 1000, "2026-11-06": 1290}}, "resynth_done": 2288,
                  "retested": {"unique": 2146, "rows": 2157, "waiting": 139, "read_error_rows": 3},
                  "recheck": {"rows": 2157, "bad": 135, "rate": 0.0626, "by_kind": {"collapse": {"rows": 61, "bad": 9}, "repeat": {"rows": 812, "bad": 118}, "tail": {"rows": 1284, "bad": 8}},
                              "bad_flag": 140, "leak": 12, "cer_gt_0_3": 25, "avg_cer": 0.1291},
                  "baseline": {"run_id": 14, "n": 100, "avg_cer": 0.25}, "again": {"requested": 130, "resynth_done": 130, "retested": 130}, "closed": 4}


class H:
    """제어기 시험 도구 — 임시 경로·가짜 바이너리·시나리오 파일."""

    def __init__(self, tmp: Path, mp: pytest.MonkeyPatch) -> None:
        self.tmp, self.mp = tmp, mp
        self.st, self.rt = tmp / "state", tmp / "retest"
        fb = tmp / "fakebin"
        for d in (self.st, fb, tmp / "deps/pymysql", tmp / "deps/cryptography", tmp / "synth", tmp / "hf", tmp / "out", tmp / "tmp"):
            d.mkdir(parents=True)
        for name, body in (("docker", FAKE), ("nvidia-smi", FAKE_SMI), ("hostname", "#!/bin/bash\necho fakehost\n"), ("sbatch", FAKE_SBATCH),
                           ("squeue", FAKE_SQUEUE), ("scancel", FAKE_SCANCEL)):
            (fb / name).write_text(body, encoding="utf-8")
            (fb / name).chmod(0o755)
        vals = {"HOST": "rohost", "PORT": "3307", "USER": "rouser", "PASSWORD": "pwsecret", "NAME": "synth_speech"}
        self.envf = tmp / "env"
        self.envf.write_text("".join(f"{p}{k}={v}\n" for p in ("DB_RO_", "DB_QC_") for k, v in vals.items()) + "DB_ROOT_PASSWORD=rootsecret\n", encoding="utf-8")
        for k in [k for k in os.environ if k.startswith(("SLURM_", "SBATCH_"))]:
            mp.delenv(k)
        env = dict(PATH=f"{fb}:{os.environ.get('PATH', '/usr/bin:/bin')}", FAKE_STATE=str(self.st), PROJECT=str(PROJECT), SYNTH=str(tmp / "synth"), HF_CACHE=str(tmp / "hf"),
                   DEPS=str(tmp / "deps"), TMPDIR=str(tmp / "tmp"), WAIT_IDLE_SEC="0", SLURM_JOB_ID="4242", SLURM_JOB_GPUS="0", SLURMD_NODENAME="node33",
                   SLURM_JOB_NAME="qc-retest", SLURM_CPUS_PER_TASK="6", NOTIFY_TEAMS="1", TERM_GRACE_SEC="5")
        for k, v in env.items():
            mp.setenv(k, v)
        mp.setattr(R, "SUCCESSOR_ENV_KEEP", R.SUCCESSOR_ENV_KEEP | {"FAKE_STATE"})    # 가짜 sbatch 가 상태 폴더를 찾는 키 — 시험에서만 후속 환경 허용 목록에 더한다
        for k in ("THRESHOLD_VERSION", "RESUME_RUN_ID", "DTYPE", "HEAD_SEC", "MAX_NEW_TOKENS", "MODEL", "RUN_CPUS", "MAX_UTTS", "N_PER_SPEAKER", "STORE_ASR_TEXT",
                  "UTT_IDS_FILE", "SEED", "ORDER", "ARM", "EVAL_VERSION", "RUN_ID", "http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
            mp.delenv(k, raising=False)
        self.sent: list[tuple[str, list[str]]] = []
        mp.setattr(R.notify, "send_teams", lambda env_file, title, lines, **kw: (self.sent.append((title, list(lines))) or (True, "HTTP 200")))
        self.scenario(plans=[{"rc": 0, "n_planned": 3}], runs=[{}], left=0)

    def scenario(self, **kw: object) -> None:
        for k, v in kw.items():
            if k == "left":
                (self.st / "left.txt").write_text(str(v))
            elif k == "jobs":
                (self.st / "jobs.json").write_text(json.dumps(v))
            else:
                (self.st / f"{k}.json").write_text(json.dumps(v))

    def go(self, *argv: str, confirm: bool = True, cycles: int | None = 1, **env: str) -> int:
        for k, v in env.items():
            self.mp.setenv(k, v)
        a = ["run", "--project", str(PROJECT), "--state-dir", str(self.rt), "--env-file", str(self.envf), "--out-dir", str(self.tmp / "out"),
             "--interval-sec", "0", "--fail-sleep-sec", "0", *argv]
        if confirm:
            a.append("--confirm")
        if cycles:
            a += ["--max-cycles", str(cycles)]
        return R.main(a)

    def docker(self) -> list[list[str]]:
        p = self.st / "docker.log"
        return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []

    def runs(self, prefix: str) -> list[list[str]]:
        return [a for a in self.docker() if a and a[0] == "run" and a[a.index("--name") + 1].startswith(prefix)]

    def collects(self) -> list[dict]:
        p = self.st / "collect_seen.log"
        return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []

    def sbatch(self) -> list[dict]:
        p = self.st / "sbatch.log"
        return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []

    def scancels(self) -> list[str]:
        p = self.st / "scancel.log"
        return p.read_text().split() if p.exists() else []

    def state(self, dry: bool = False) -> dict:
        return json.loads((self.rt / ("state.dryrun.json" if dry else "state.json")).read_text(encoding="utf-8"))

    def write_state(self, dry: bool = False, **kw: object) -> None:
        self.rt.mkdir(parents=True, exist_ok=True)
        (self.rt / ("state.dryrun.json" if dry else "state.json")).write_text(json.dumps(kw), encoding="utf-8")

    def events(self, dry: bool = False) -> list[dict]:
        p = self.rt / ("events.dryrun.jsonl" if dry else "events.jsonl")
        return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []

    def kinds(self) -> list[str]:
        return [e["event"] for e in self.events()]

    def submitted(self) -> list[int]:
        return R.read_id_file(self.rt / "submitted.txt")

    def titles(self) -> list[str]:
        return [t for t, _ in self.sent]


@pytest.fixture()
def h(tmp_path, monkeypatch):
    return H(tmp_path, monkeypatch)


def arg(a: list[str], k: str) -> str | None:
    return a[a.index(k) + 1] if k in a else None


@needs_bash
def test_confirm_round_collects_plans_and_runs_exactly_the_ids_file(h, capsys):
    """확정 한 주기: 수집(읽기 전용 계정 · 0400 · 상한 5000) → ids 파일(한 줄 하나) → 라운드. plan 에 --utt-ids-file · --arm confirm · --eval-version w3gpu-retest · --threshold-version 1 · --n-per-speaker 없음,
    run 에 --store-asr-text all. 상속된 표집·의미 키(N_PER_SPEAKER·STORE_ASR_TEXT=flagged·SEED·ORDER·UTT_IDS_FILE·ARM=base)는 덮어쓰거나 지운다.
    넣은 id 는 기억 · 후속 job 은 afterany 로 한 번(slurm 변수·시크릿 없이) · 비밀은 출력·감사 기록·docker 인자·임시 폴더에 남지 않는다."""
    h.scenario(collects=[out_of([11, 15, 16])], plans=[{"rc": 0, "n_planned": 3}], runs=[{"n_measured": 3, "measured_now": 3}])
    assert h.go(N_PER_SPEAKER="500", STORE_ASR_TEXT="flagged", SEED="7", ORDER="id", UTT_IDS_FILE="/nope", ARM="base") == R.EXIT_OK
    c = h.collects()
    assert len(c) == 1 and c[0]["mode"] == "0o400" and c[0]["keys"] == ["DB_RO_HOST", "DB_RO_NAME", "DB_RO_PASSWORD", "DB_RO_PORT", "DB_RO_USER"]
    assert c[0]["limit"] == 5000 and c[0]["prefix"] == "DB_RO_" and c[0]["exclude"] == [] and c[0]["image"] == "synth-speech-dev:0.1" and c[0]["sub"] == "collect"
    plan, runc = h.runs("qc_plan_"), h.runs("qc_run_")
    assert len(plan) == 1 and len(runc) == 1
    ids_file = arg(plan[0], "--utt-ids-file")
    assert Path(ids_file).parent == h.rt and Path(ids_file).name.startswith("ids_") and R.read_id_file(ids_file) == [11, 15, 16]
    assert [ln for ln in Path(ids_file).read_text().splitlines() if not ln.startswith("#")] == ["11", "15", "16"]
    assert arg(plan[0], "--eval-version") == "w3gpu-retest" and arg(plan[0], "--arm") == "confirm" and arg(plan[0], "--threshold-version") == "1"
    assert arg(plan[0], "--created-by") == "qc_retest"
    assert not any(k in plan[0] for k in ("--n-per-speaker", "--seed", "--order", "--dry-run", "--speakers-file"))
    assert arg(runc[0], "--store-asr-text") == "all" and arg(runc[0], "--run-id") == "100" and "--cpus=6" in runc[0]
    st = h.state()
    assert st["round"] is None and st["rounds_done"] == 1 and st["totals"]["measured"] == 3 and st["consecutive_failures"] == 0 and st["cycles"] == 1
    assert h.submitted() == [11, 15, 16]
    sb = h.sbatch()
    assert len(sb) == 1 and sb[0]["slurm_env"] == [] and not sb[0]["secret_in_env"]
    a = sb[0]["args"]
    assert "--dependency=afterany:4242" in a and "--nodelist=node33" in a and a[-1] == str(PROJECT / "slurm" / "qc_retest.sbatch")
    blob = capsys.readouterr().out + json.dumps(h.docker()) + (h.rt / "events.jsonl").read_text() + json.dumps(h.sent) + (h.rt / "state.json").read_text()
    assert not any(s in blob for s in ("pwsecret", "rootsecret", "rouser"))
    assert list((h.tmp / "tmp").iterdir()) == []                       # 비밀 파일·스크립트 사본 정리
    assert h.sent == []                                                # 정상 주기는 Teams 로 보내지 않는다


@needs_bash
def test_dry_run_collects_but_never_plans_and_uses_its_own_state(h):
    """dry-run(기본 — --confirm 없음): 수집만(읽기 전용). plan·run 컨테이너 0 · ids 파일 없음 · 넣은 id 기억 없음 · 후속 job 없음. 상태·감사 기록이 `.dryrun` 으로 따로라 확정 상태를 건드리지 않는다."""
    h.write_state(mode="CONFIRM", cycles=9, consecutive_failures=0, round=None, submitted_marker="x")
    h.scenario(collects=[out_of([5, 6])])
    assert h.go(confirm=False) == R.EXIT_OK
    assert h.runs("qc_plan_") == [] and h.runs("qc_run_") == [] and len(h.collects()) == 1
    assert list(h.rt.glob("ids_*")) == [] and not (h.rt / "submitted.dryrun.txt").exists() and h.sbatch() == []
    s = h.state(dry=True)
    assert s["mode"] == "DRY-RUN" and s["last"]["status"] == "dry-run" and s["last"]["targets"] == 2 and s["last"]["sample"] == [5, 6]
    assert h.state()["cycles"] == 9 and h.state()["mode"] == "CONFIRM"          # 확정 상태 무접촉
    assert h.events(dry=True)[-1]["event"] == "cycle"


@needs_bash
def test_zero_ids_rests_without_touching_gpu(h):
    """대상 0 → 쉰다(status empty · 라운드·ids 파일·기억 없음 · 실패 아님)."""
    h.write_state(mode="CONFIRM", consecutive_failures=2)
    h.scenario(collects=[out_of([])])
    assert h.go() == R.EXIT_OK
    assert h.runs("qc_plan_") == [] and h.runs("qc_run_") == [] and list(h.rt.glob("ids_*")) == [] and h.submitted() == []
    st = h.state()
    assert st["last"]["status"] == "empty" and st["consecutive_failures"] == 0 and st["round"] is None


@needs_bash
def test_second_cycle_excludes_remembered_ids_and_forgets_measured(h):
    """이미 넣은 id 는 다음 주기 수집에 제외 목록으로 간다(재투입 방지 — 최종 근거는 DB). 수집이 「이제 qc_samples 에 있다」(cleared)고 한 id 는 기억에서 지운다."""
    h.scenario(collects=[out_of([11, 15]), out_of([16], cleared=[11])], plans=[{"rc": 0, "n_planned": 2}, {"rc": 0, "n_planned": 1}], runs=[{}])
    assert h.go(cycles=2) == R.EXIT_OK
    c = h.collects()
    assert c[0]["exclude"] == [] and c[1]["exclude"] == [11, 15]
    assert h.submitted() == [15, 16] and h.state()["rounds_done"] == 2 and h.state()["last_stats"]["stuck"] == 1
    assert len(h.runs("qc_plan_")) == 2


@needs_bash
def test_cap_is_passed_and_overflow_alerts_once_a_day(h):
    """주기당 상한은 수집 --limit 으로 간다. 대상이 상한을 넘치면(overflow) Teams 로 하루 한 번만 알리고(주기마다 아님) 이번 몫만 넣는다. 정상 주기는 알리지 않는다."""
    h.scenario(collects=[out_of([11], overflow=True), out_of([15], overflow=True)], plans=[{"rc": 0, "n_planned": 1}], runs=[{}])
    assert h.go("--max-per-cycle", "7", cycles=2) == R.EXIT_OK
    assert [c["limit"] for c in h.collects()] == [7, 7]
    assert len(h.sent) == 1 and "상한 초과" in h.sent[0][0] and "7" in h.sent[0][1][0]
    assert h.state()["daily_summary"][time.strftime("%Y-%m-%d")]["overflow"] == 2


@needs_bash
def test_open_round_resumes_with_same_run_id_before_any_new_collect(h):
    """끝나지 않은 라운드(run_id 있음 — TERM·노드 장애 뒤)가 있으면 새 수집보다 먼저 같은 RUN_ID 로 이어 한다(새 plan 없음 · 수집 컨테이너 없음)."""
    ids = h.rt / "ids_x.txt"
    h.rt.mkdir(parents=True)
    ids.write_text("11\n15\n", encoding="utf-8")
    h.write_state(mode="CONFIRM", round={"ids_file": str(ids), "n": 2, "run_id": 77, "attempts": 1})
    h.scenario(runs=[{"n_measured": 2, "measured_now": 2}])
    assert h.go() == R.EXIT_OK
    assert h.collects() == [] and h.runs("qc_plan_") == [] and [arg(a, "--run-id") for a in h.runs("qc_run_")] == ["77"]
    st = h.state()
    assert st["round"] is None and st["rounds_done"] == 1


@needs_bash
def test_stop_marker_at_start_runs_nothing_and_cancels_successor(h):
    """STOP 마커가 있으면 컨테이너 0 · exit 0 · 대기 중 후속 job 취소. HALT(자동) 마커는 거부(4)하되 후속은 건드리지 않는다. dry-run 의 HALT.dryrun 은 확정 모드를 막지 않는다(대조군)."""
    h.rt.mkdir(parents=True)
    h.write_state(mode="CONFIRM", successor_job="9001", status="interrupted")
    h.scenario(jobs={"9001": "PENDING"})
    (h.rt / "STOP").write_text("x")
    assert h.go() == R.EXIT_OK and h.docker() == [] and h.scancels() == ["9001"]
    (h.rt / "STOP").unlink()
    (h.rt / "HALT").write_text("{}")
    assert h.go() == R.EXIT_REFUSED and h.docker() == []
    (h.rt / "HALT").unlink()
    (h.rt / "HALT.dryrun").write_text("{}")
    h.scenario(collects=[out_of([])])
    assert h.go() == R.EXIT_OK and len(h.collects()) == 1                        # 대조군: 확정 모드는 dry-run 의 HALT 에 막히지 않는다
    assert h.go(confirm=False) == R.EXIT_REFUSED                                 # dry-run 은 자기 HALT.dryrun 에 막힌다


@needs_bash
def test_stop_marker_made_during_a_cycle_ends_the_loop(h):
    """주기 도중 사람이 STOP 을 만들면 그 주기를 끝내고 다음 주기를 시작하지 않는다(exit 0 · 후속 job 취소)."""
    h.rt.mkdir(parents=True)
    h.scenario(collects=[{**out_of([]), "touch": str(h.rt / "STOP")}, out_of([11])])
    assert h.go(cycles=5) == R.EXIT_OK
    assert len(h.collects()) == 1 and h.state()["status"] == "stopped" and h.scancels() == ["9001"]


@needs_bash
def test_three_consecutive_collect_failures_halt_with_marker_and_one_alert(h):
    """수집 실패 3연속 → HALT(exit 5 · 마커 + 사유 · Teams 한 번 — 1·2번째 실패는 알리지 않는다 · 대기 중 후속 취소)."""
    h.scenario(collects=[{"rc": 3, "out": {}}])
    assert h.go(cycles=10) == R.EXIT_HALTED
    assert len(h.collects()) == 3 and h.state()["consecutive_failures"] == 3 and h.kinds().count("cycle_failed") == 3
    halt = json.loads((h.rt / "HALT").read_text())
    assert "연속 실패 3번" in halt["reason"] and halt["mode"] == "CONFIRM"
    assert len(h.sent) == 1 and "자동 정지" in h.sent[0][0] and h.scancels() == ["9001"]
    assert h.go() == R.EXIT_REFUSED                                              # 사람이 마커를 지우기 전에는 다시 시작하지 않는다


@needs_bash
def test_failures_are_counted_across_restarts(h):
    """연속 실패는 재시작을 넘어 센다(상태 파일) — 이미 2 면 한 번 더 실패로 HALT."""
    h.write_state(mode="CONFIRM", consecutive_failures=2)
    h.scenario(collects=[{"rc": 3, "out": {}}])
    assert h.go(cycles=10) == R.EXIT_HALTED and len(h.collects()) == 1


@needs_bash
def test_round_failures_retry_the_same_run_and_halt_at_three(h):
    """라운드(run)가 rc 5 로 3연속 실패 → HALT. 첫 실패 뒤 plan 이 만든 run_id 가 기록돼 2·3번째는 새 plan 없이 같은 RUN_ID 로 이어 한다."""
    h.scenario(collects=[out_of([11, 15])], plans=[{"rc": 0, "n_planned": 2}], runs=[{"rc": 5, "status": "failed", "measured_now": 0}])
    assert h.go(cycles=10) == R.EXIT_HALTED
    assert len(h.runs("qc_plan_")) == 1 and [arg(a, "--run-id") for a in h.runs("qc_run_")] == ["100", "100", "100"] and len(h.collects()) == 1
    st = h.state()
    assert st["consecutive_failures"] == 3 and st["round"]["run_id"] == 100 and h.submitted() == [11, 15]


@needs_bash
def test_gpu_not_idle_counts_as_failure(h):
    """GPU 가 비어 있지 않으면(라운드 스크립트 exit 6) 실패로 센다 — 합성 작업자·다른 job 과 같은 장을 쓰지 않는다."""
    h.scenario(collects=[out_of([11])])
    assert h.go(FAKE_SMI_USED="5000", cycles=1) == R.EXIT_OK
    st = h.state()
    assert st["consecutive_failures"] == 1 and st["round"] is not None and st["round"]["run_id"] is None and st["last"]["status"] == "failed"


@needs_bash
def test_plan_with_nothing_plannable_is_a_skip_not_a_failure(h):
    """plan 이 rc 2(뽑힌 발화 0 — 지정 id 가 전부 음원 없음·없는 id)이고 세기(DRY_RUN=1, GPU 안 씀)도 0 이면 실패가 아니라 「건너뜀」: id 는 기억해 매 주기 다시 모으지 않고 라운드는 닫는다.
    대조군: 세기가 0 이 아니면(설정·DB 문제) 실패."""
    h.scenario(collects=[out_of([11, 15])], plans=[{"rc": 2}], left=0)
    assert h.go() == R.EXIT_OK
    st = h.state()
    assert st["last"]["status"] == "unplannable" and st["round"] is None and st["consecutive_failures"] == 0 and h.submitted() == [11, 15]
    assert st["totals"]["dropped"] == 2 and h.runs("qc_run_") == []
    assert any("--dry-run" in a for a in h.runs("qc_plan_"))
    h.scenario(collects=[out_of([16])], plans=[{"rc": 2}], left=5)
    assert h.go() == R.EXIT_OK
    assert h.state()["consecutive_failures"] == 1 and h.state()["round"]["run_id"] is None and h.state()["last"]["status"] == "failed"


@needs_bash
def test_threshold_mismatch_halts(h):
    """plan 이 라운드에 기록한 임계판이 고정값과 다르면(한 eval_version = 한 판) 라운드를 끊고 HALT."""
    h.scenario(collects=[out_of([11])], plans=[{"rc": 0, "n_planned": 1, "tv": 2}])
    assert h.go() == R.EXIT_HALTED
    assert "임계판 2" in json.loads((h.rt / "HALT").read_text())["reason"]


def _term_when(pred, extra_before=None) -> threading.Thread:
    """pred 가 참이 되면 이 프로세스에 SIGTERM — 제어기의 처리기가 걸려 있을 때만(아니면 pytest 전체가 죽는다)."""
    def go() -> None:
        for _ in range(300):
            if pred():
                break
            time.sleep(0.05)
        else:
            return
        time.sleep(0.3)
        if extra_before:
            extra_before()
        if signal.getsignal(signal.SIGTERM) not in (signal.SIG_DFL, signal.SIG_IGN, None):
            os.kill(os.getpid(), signal.SIGTERM)

    t = threading.Thread(target=go, daemon=True)
    t.start()
    return t


@needs_bash
def test_term_interrupts_round_keeps_it_open_and_next_job_resumes(h):
    """시간 상한 TERM: 라운드 스크립트에 TERM → run 컨테이너 정지 → exit 143. 실패로 세지 않고 열린 라운드(run_id 포함)·후속 job 을 남긴다. 후속 job(새 id)은 새 plan 없이 같은 RUN_ID 로 이어 한다."""
    h.scenario(collects=[out_of([11, 15])], plans=[{"rc": 0, "n_planned": 2}], runs=[{"sleep": 30}, {"n_measured": 2, "measured_now": 2}])
    t = _term_when(lambda: bool(h.runs("qc_run_")))
    assert h.go(cycles=None) == R.EXIT_TERM
    t.join(5)
    st = h.state()
    assert st["status"] == "interrupted" and st["consecutive_failures"] == 0 and st["round"]["run_id"] == 100 and h.scancels() == [] and h.submitted() == [11, 15]
    assert ["stop", "-t", "20", "qc_run_4242"] in h.docker() and not (h.rt / "HALT").exists()
    assert h.go(SLURM_JOB_ID="9001") == R.EXIT_OK
    assert [arg(a, "--run-id") for a in h.runs("qc_run_")] == ["100", "100"] and len(h.runs("qc_plan_")) == 1 and h.state()["rounds_done"] == 1


@needs_bash
def test_term_with_stop_marker_stops_and_cancels_successor(h):
    """`scancel`(TERM)에 STOP 마커가 함께 있으면 정지로 끝내고(exit 0) 대기 중 후속 job 을 취소한다."""
    h.rt.mkdir(parents=True)
    h.scenario(collects=[out_of([11])], runs=[{"sleep": 30}])
    t = _term_when(lambda: bool(h.runs("qc_run_")), extra_before=lambda: (h.rt / "STOP").write_text("x"))
    assert h.go(cycles=None) == R.EXIT_OK
    t.join(5)
    assert h.state()["status"] == "stopped" and h.scancels() == ["9001"]


@needs_bash
def test_term_during_collect_is_not_a_failure(h):
    """수집 도중 TERM 은 실패로 세지 않는다(143 — 후속 job 이 잇는다)."""
    h.scenario(collects=[{**out_of([11]), "sleep": 30}])
    t = _term_when(lambda: bool(h.collects()))
    assert h.go(cycles=None) == R.EXIT_TERM
    t.join(5)
    assert h.state()["consecutive_failures"] == 0 and h.state()["status"] == "interrupted"


@needs_bash
def test_other_owner_alive_refuses_and_dead_owner_counts_abnormal_end(h):
    """앞 job(owner)이 아직 살아 있으면 시작 거부(4 — 이중 실행 방지). 죽었으면(상태 running 인 채) 비정상 종료로 실패 1회를 세고 그 job 의 컨테이너를 지운다. 대조군: 같은 id 의 재시작은 거부하지 않는다."""
    h.write_state(mode="CONFIRM", status="running", owner_job="4000")
    h.scenario(jobs={"4000": "RUNNING"}, collects=[out_of([])])
    assert h.go() == R.EXIT_REFUSED and h.runs("qc_retest_collect_") == []
    h.scenario(jobs={"4000": "GONE"})
    assert h.go() == R.EXIT_OK
    assert ["rm", "-f", "qc_plan_4000", "qc_run_4000", "qc_retest_collect_4000"] in h.docker() and "abnormal_end" in h.kinds()
    assert h.state()["consecutive_failures"] == 0                                # 이어진 정상 주기가 되돌린다


@needs_bash
def test_lock_refuses_second_instance(h):
    """같은 모드의 도구가 이미 돌면(flock) 거부(4) — 다른 모드(dry-run)는 따로 잠근다."""
    h.rt.mkdir(parents=True)
    held = R.hold_lock(h.rt / "retest.lock")
    try:
        assert h.go() == R.EXIT_REFUSED
        h.scenario(collects=[out_of([])])
        assert h.go(confirm=False) == R.EXIT_OK
    finally:
        held.close()


@needs_bash
def test_legacy_state_without_new_keys_is_read(h):
    """키가 적던 구 state 도 그대로 읽는다(없는 키는 기본값)."""
    h.write_state(mode="CONFIRM", cycles=3)
    h.scenario(collects=[out_of([])])
    assert h.go() == R.EXIT_OK
    st = h.state()
    assert st["cycles"] == 4 and st["consecutive_failures"] == 0 and st["totals"] == {} and st["round"] is None


@needs_bash
def test_daily_summary_is_sent_once_for_yesterday_only(h):
    """하루 한 번 요약: 날짜가 바뀐 뒤 첫 주기에 어제 요약 한 번만(재시작해도 다시 안 보낸다). 정상 주기 자체는 알리지 않는다."""
    h.write_state(mode="CONFIRM", daily_summary={"2020-01-01": {"cycles": 5, "collected": 9, "rounds": 2, "measured": 9, "errors": 1, "dropped": 0, "failures": 0,
                                                                   "overflow": 0, "dry_targets": 0}})
    h.scenario(collects=[out_of([])])
    assert h.go(cycles=2) == R.EXIT_OK
    assert len(h.sent) == 1 and "일일 요약" in h.sent[0][0] and "2020-01-01" in h.sent[0][1][0] and "주기 5" in h.sent[0][1][0] and "읽기 오류 1" in h.sent[0][1][0]
    assert h.state()["summary_sent"] == "2020-01-01"
    assert h.go() == R.EXIT_OK and len(h.sent) == 1


@needs_bash
def test_notify_off_records_audit_only(h):
    """--no-notify(또는 NOTIFY_TEAMS=0)면 아무것도 보내지 않고 감사 기록에만 남긴다."""
    h.scenario(collects=[{"rc": 3, "out": {}}])
    assert h.go("--no-notify", cycles=10) == R.EXIT_HALTED
    assert h.sent == [] and any(e["event"] == "notify" and e["sent"] is False for e in h.events())


@needs_bash
def test_unexpected_exception_halts_with_alert(h, monkeypatch):
    """예상 밖 예외는 바로 HALT(마커 + Teams) — 조용히 죽지 않는다."""
    monkeypatch.setattr(R.Retest, "collect", lambda self, limit, exclude: (_ for _ in ()).throw(RuntimeError("boom")))
    assert h.go(cycles=3) == R.EXIT_HALTED
    assert "예상 밖 오류 RuntimeError" in json.loads((h.rt / "HALT").read_text())["reason"] and len(h.sent) == 1


@needs_bash
def test_collect_refuses_loopback_and_missing_keys(h):
    """읽기 계정 키가 모자라거나 DB 호스트가 loopback 이면 컨테이너를 띄우지 않고 실패(값은 싣지 않는다)."""
    h.envf.write_text("DB_RO_HOST=localhost\nDB_RO_PORT=1\nDB_RO_USER=u\nDB_RO_PASSWORD=p\nDB_RO_NAME=n\n", encoding="utf-8")
    assert h.go(cycles=1) == R.EXIT_OK and h.collects() == [] and h.state()["consecutive_failures"] == 1
    assert "loopback" in [e for e in h.events() if e["event"] == "cycle_failed"][-1]["why"]
    h.envf.write_text("DB_RO_HOST=rohost\n", encoding="utf-8")
    assert h.go(cycles=1) == R.EXIT_OK and h.collects() == [] and h.state()["consecutive_failures"] == 2
    assert "5키가 다 있어야" in [e for e in h.events() if e["event"] == "cycle_failed"][-1]["why"]
    assert h.go(cycles=1) == R.EXIT_HALTED and h.collects() == []


def test_round_env_denies_semantic_keys_and_forces_ours(h):
    """라운드 환경: 의미 키 제거 · 우리 값 강제(열린 라운드는 RUN_ID 만 — plan 옵션과 함께 줄 수 없다) · dry 세기는 DRY_RUN=1."""
    for k in ("MAX_UTTS", "NO_EXCLUDE_MEASURED", "RISK_ALL", "BUDGET", "LIMIT_SPEAKERS", "N_PER_SPEAKER", "SEED", "SPEAKERS_FILE", "STORE_ASR_TEXT", "UTT_IDS_FILE", "RUN_ID"):
        h.mp.setenv(k, "1")
    args = R.argparse.Namespace(project=str(PROJECT), state_dir=str(h.rt), env_file=str(h.envf), read_prefix="DB_RO_", collect_image="i", collect_timeout_sec=9)
    rt = R.Retest(R.build_cfg(args, confirm=True))
    e = rt.round_env({"ids_file": "/x/ids.txt", "run_id": None})
    assert not any(k in e for k in ("MAX_UTTS", "NO_EXCLUDE_MEASURED", "RISK_ALL", "BUDGET", "LIMIT_SPEAKERS", "N_PER_SPEAKER", "SEED", "SPEAKERS_FILE", "RUN_ID"))
    assert (e["EVAL_VERSION"], e["ARM"], e["UTT_IDS_FILE"], e["STORE_ASR_TEXT"], e["THRESHOLD_VERSION"], e["DRY_RUN"], e["RUN_CPUS"]) == ("w3gpu-retest", "confirm", "/x/ids.txt", "all", "1", "0", "6")
    e = rt.round_env({"ids_file": "/x/ids.txt", "run_id": 55})
    assert e["RUN_ID"] == "55" and "EVAL_VERSION" not in e and "UTT_IDS_FILE" not in e and e["STORE_ASR_TEXT"] == "all"
    assert rt.round_env({"ids_file": "/x/ids.txt", "run_id": 55}, dry=True)["DRY_RUN"] == "1" and "RUN_ID" not in rt.round_env({"ids_file": "/x/ids.txt", "run_id": 55}, dry=True)


@pytest.mark.parametrize("bad", [["--eval-version", "bad name"], ["--max-per-cycle", "0"], ["--max-fails", "0"], ["--read-prefix", "ro_"], ["--interval-sec", "-1"]])
def test_bad_arguments_exit_2(h, bad):
    """설정·인자 오류는 exit 2(컨테이너·상태 없음)."""
    assert h.go(*bad) == R.EXIT_CONFIG and h.docker() == [] and not (h.rt / "state.json").exists()


def test_corrupt_state_file_is_refused_not_reset(h):
    """깨진 상태 파일은 조용히 새로 시작하지 않는다(넣은 id·연속 실패를 잃는다) — exit 2."""
    h.rt.mkdir(parents=True)
    (h.rt / "state.json").write_text("{깨짐", encoding="utf-8")
    assert h.go() == R.EXIT_CONFIG and h.docker() == []


# ---------------------------------------------------------------- status


def test_status_shows_last_cycle_counts_and_live_numbers(h, capsys):
    """status: 마지막 주기·건수·열린 라운드·누계·재검사 현황(대기·측정 완료·재불량). `--live` 는 읽기 전용 수집 컨테이너로 현황을 새로(limit 0). 상태 없음·깨짐은 안내/exit 2."""
    base = ["status", "--project", str(PROJECT), "--state-dir", str(h.rt), "--env-file", str(h.envf), "--no-squeue"]
    assert R.main(base) == R.EXIT_OK and "상태 없음" in capsys.readouterr().out
    h.write_state(mode="CONFIRM", status="running", owner_job="4242", cycles=7, consecutive_failures=1, updated_at="t",
                  last={"now": "2026-11-06 10:00:00", "status": "done", "collected": 120, "overflow": True, "n_measured": 118},
                  round={"ids_file": "/x", "n": 30, "run_id": None, "attempts": 2}, totals={"rounds": 4, "measured": 400, "errors": 3, "dropped": 5},
                  last_stats={"at": "a", "total": 500, "planned": 10, "failed": 2, "waiting_retest": 30, "measured": 450, "bad_again": 12})
    (h.rt / "HALT").write_text("{}")
    assert R.main(base) == R.EXIT_OK
    out = capsys.readouterr().out
    for want in ("주기 7", "연속 실패 1", "모은 재시도 발화 120", "상한 초과", "측정 118", "plan 전", "30건", "시도 2", "라운드 4", "측정 400", "읽기 오류 3", "빠진 5",
                 "재검사 대기 30", "측정 완료 450", "재불량(다시 재시도 요청됨) 12", "합성 대기 10", "정지 마커"):
        assert want in out, want
    h.scenario(collects=[out_of([], stats={"total": 9, "planned": 0, "failed": 0, "waiting_retest": 4, "measured": 5, "bad_again": 1})],
               metrics_out=[{"metrics": SAMPLE_METRICS}])
    assert R.main([*base, "--live", "--json"]) == R.EXIT_OK
    js = json.loads(capsys.readouterr().out)
    assert js["last_stats"]["total"] == 9 and [(c["sub"], c["limit"]) for c in h.collects()] == [("collect", 0), ("metrics", None)] and js["marker"].endswith("HALT")
    assert js["metrics"]["requests"]["total"] == 2290 and js["live_error"] is None
    assert R.main([*base, "--live"]) == R.EXIT_OK
    out = capsys.readouterr().out
    assert "재합성 지표" in out and "재시도 요청 2,290" in out and "6.3%" in out and "정지 마커" in out
    h.scenario(metrics_out=[{"nope": 1}])                                  # 지표 컨테이너가 이상한 답 → 표 대신 한 줄 안내(상태 줄은 그대로)
    assert R.main([*base, "--live"]) == R.EXIT_OK
    out = capsys.readouterr().out
    assert "--live 실패" in out and "주기 7" in out and "재합성 지표" not in out
    (h.rt / "state.json").write_text("{깨짐", encoding="utf-8")
    assert R.main(base) == R.EXIT_CONFIG


# ---------------------------------------------------------------- sbatch


def test_sbatch_header_and_confirm_gate(tmp_path):
    """slurm/qc_retest.sbatch: 머리 gpu 1 · cpus 6 · 시간 제한 없음(`--time` 줄 없음 — 사용자 규칙) · TERM@120 · 문법 검사 · exec 로 제어기(TERM 직접). CONFIRM=0(기본)은 dry-run(--confirm 없음).
    CONFIRM=1 은 src/ 에 커밋 안 된 변경이 있으면 시작 안 함(exit 4) · git 이 답하지 못해도(저장소 아님) 안 함 · 깨끗하면 --confirm · ALLOW_DIRTY_SRC=1 은 경고를 남기고 진행."""
    sb = PROJECT / "slurm" / "qc_retest.sbatch"
    text = sb.read_text(encoding="utf-8")
    assert subprocess.run(["bash", "-n", str(sb)], capture_output=True).returncode == 0
    for want in ("COLLECT_IMAGE:-synth-speech-dev:0.1", "docker image inspect", "#SBATCH --gres=gpu:1", "#SBATCH --cpus-per-task=6", "#SBATCH --signal=B:TERM@120", 'CONFIRM="${CONFIRM:-0}"',
                 "status --porcelain -- src", "exec python3 -u"):
        assert want in text, want
    assert not re.search(r"^#SBATCH\s+(--time|-t)\b", text, re.M) and "--time" not in text     # 시간 제한 없음(사용자 규칙) — 되살리지 않는다
    proj = tmp_path / "proj"
    (proj / "src" / "scripts").mkdir(parents=True)
    (proj / "src" / "scripts" / "qc_retest.py").write_text("import sys\nprint('ARGS', *sys.argv[1:])\n", encoding="utf-8")
    git = ["git", "-C", str(proj), "-c", "user.email=a@b", "-c", "user.name=t"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "x"], check=True)
    fb = tmp_path / "fakebin"
    fb.mkdir()
    (fb / "docker").write_text('#!/bin/bash\n[ "$1 $2" = "image inspect" ] || exit 0\ncase ",${FAKE_IMAGES-synth-speech-dev:0.1,synth-speech-bench:0.1}," in *",$3,"*) exit 0 ;; esac\n'
                               'echo "Error: No such image: $3" >&2; exit 1\n', encoding="utf-8")
    (fb / "docker").chmod(0o755)
    env = {"PATH": f"{fb}:{os.environ['PATH']}", "PROJECT": str(proj), "HOME": str(tmp_path), "RETEST_ARGS": "--interval-sec 900"}

    def go(**kw):
        return subprocess.run(["bash", str(sb)], env={**env, **kw}, capture_output=True, text=True, timeout=60)

    p = go()
    assert p.returncode == 0 and "ARGS run --collect-image synth-speech-dev:0.1 --interval-sec 900" in p.stdout and "--confirm" not in p.stdout
    p = go(CONFIRM="1")
    assert p.returncode == 0 and "ARGS run --collect-image synth-speech-dev:0.1 --confirm --interval-sec 900" in p.stdout
    (proj / "src" / "scripts" / "dirty.py").write_text("x", encoding="utf-8")
    p = go(CONFIRM="1")
    assert p.returncode == 4 and "시작하지 않는다" in p.stdout and "ARGS" not in p.stdout
    p = go(CONFIRM="1", ALLOW_DIRTY_SRC="1")
    assert p.returncode == 0 and "ALLOW_DIRTY_SRC=1" in p.stdout and "--confirm" in p.stdout
    assert go(CONFIRM="0").returncode == 0                                       # 대조군: dry-run 은 검사 없이
    # 이미지 사전 검사(QRT-02): 이 노드에 없으면 제어기를 띄우기 전에 exit 2 — 33번에는 dev:0.1·bench:0.1 만 있다(dev:0.3 은 없다)
    p = go(FAKE_IMAGES="synth-speech-bench:0.1")
    assert p.returncode == 2 and "synth-speech-dev:0.1 가 없다" in p.stdout and "ARGS" not in p.stdout
    p = go(FAKE_IMAGES="synth-speech-dev:0.1")
    assert p.returncode == 2 and "synth-speech-bench:0.1 가 없다" in p.stdout and "ARGS" not in p.stdout
    p = go(COLLECT_IMAGE="synth-speech-dev:0.3")                                  # 기본 이미지가 아닌 것을 지정하면 그것을 확인한다(없음)
    assert p.returncode == 2 and "synth-speech-dev:0.3 가 없다" in p.stdout
    p = go(COLLECT_IMAGE="synth-speech-dev:0.3", FAKE_IMAGES="synth-speech-dev:0.3,synth-speech-bench:0.1")
    assert p.returncode == 0 and "--collect-image synth-speech-dev:0.3" in p.stdout                       # 대조군: 있으면 그 값을 넘긴다
    p = go(CONFIRM="1", PROJECT=str(tmp_path))                                   # git 저장소가 아니면 답하지 못한다 → fail-closed (cd 는 되지만 src/scripts 가 없다)
    assert p.returncode == 4






@pytest.fixture()
def chain_db(tmp_path, mdb):
    '재시도 사슬이 여러 모양인 DB(utt 1~16 은 모두 합성된 상태에서 시작'
    path, cfg, root = scenario(tmp_path, mdb)
    fail_row(mdb, 1, "qc:5:tail", 9)
    fail_row(mdb, 9, "auto:truncated_audio", 10)
    fail_row(mdb, 2, "qc:5:repeat", 11)
    fail_row(mdb, 11, "qc:7:repeat", 12)
    fail_row(mdb, 3, "qc:5:tail", 13)
    fail_row(mdb, 13, "auto:truncated_audio", 14)
    fail_row(mdb, 14, "cli:me", 15)
    fail_row(mdb, 15, "채택자", 15)                                   # 채택 행 모양(retry_utt_id = 자기) — 고리가 아니다
    fail_row(mdb, 4, "qc:5:collapse", 16)
    fail_row(mdb, 16, "auto:truncated_audio", None)
    fail_row(mdb, 5, "cli:me", 6)
    fail_row(mdb, 6, "auto:truncated_audio", 7)
    run(mdb, "UPDATE utterances SET status='failed' WHERE utt_id IN (9, 13, 14, 16, 6)")
    qc_round(mdb, {11: {}})
    return mdb, path


def direct_only(db) -> list[int]:
    """종전 수집(qc: 요청의 retry_utt_id 만) — 회귀 대조용."""
    return [int(r["utt_id"]) for r in rows(db, "SELECT f.retry_utt_id AS utt_id FROM utt_failures f JOIN utterances u ON u.utt_id = f.retry_utt_id"
                                                " WHERE LEFT(f.requested_by, 3) = 'qc:' AND u.status = 'synthesized'"
                                                " AND NOT EXISTS (SELECT 1 FROM qc_samples q WHERE q.utt_id = f.retry_utt_id) ORDER BY 1")]


def test_collect_follows_retry_chain_through_worker_rejection(chain_db):
    'N2 재현: 재합성 발화가 작업자에게 거부되고 auto: 자동 재시도로 다시 합성된 발화(사례 A 의 10'
    db, _ = chain_db
    assert direct_only(db) == [12]                                       # 종전 규칙: 10·15 를 빠뜨린다(재현)
    got = R.collect_ids(db, 100)
    assert got["ids"] == [10, 12, 15] and got["via_chain"] == 2 and got["chain_cut"] == 0 and got["overflow"] is False
    ch = R.chain_descendants(db)
    assert ch["ids"] == [10, 15] and ch["cut"] == 0
    assert R.chain_descendants(db, max_hops=2)["cut"] == 1               # 고리 상한을 넘으면 조용히 버리지 않고 센다(14 → 15 고리)
    st = R.retest_stats(db)                                              # 현황의 대기 수도 수집과 같은 범위(바로 고리 12 + 사슬 뒷고리 10·15 — QB-03 · gpu_scaler 가 이 값을 쓴다)
    assert (st["waiting_direct"], st["waiting_chain"], st["chain_cut"], st["waiting_retest"]) == (1, 2, 0, 3) and got["stats"] == st


def test_chain_collect_respects_limit_exclude_and_measured(chain_db):
    """사슬로 모은 발화도 상한(utt_id 순 · 넘치면 overflow)·이미 넣은 id(excluded)·측정됨(cleared · 빠짐)을 같은 규칙으로 따른다. 쪽 크기 1 로도 같다."""
    db, _ = chain_db
    g = R.collect_ids(db, 2)
    assert g["ids"] == [10, 12] and g["overflow"] is True and g["via_chain"] == 1
    g = R.collect_ids(db, 100, exclude=[10, 999])
    assert g["ids"] == [12, 15] and g["excluded"] == 1 and g["cleared"] == []
    assert R.collect_ids(db, 100, page=1)["ids"] == [10, 12, 15]
    qc_round(db, {10: {}})                                               # 10 을 재면 대상에서 빠지고 기억에서 지울 id 로 나온다
    assert R.collect_ids(db, 100)["ids"] == [12, 15] and R.chain_descendants(db)["ids"] == [15]    # 사슬 끝도 측정되면 빠진다(기억과 무관하게 DB 가 근거)
    g = R.collect_ids(db, 100, exclude=[10])
    assert g["ids"] == [12, 15] and g["cleared"] == [10]
    assert R.collect_ids(db, 0)["ids"] == [] and R.collect_ids(db, 0)["via_chain"] == 0     # 현황만(사슬 뒷고리를 ids 에 넣지 않는다)


def test_status_counts_chain_tails_as_waiting(chain_db, monkeypatch):
    """QB-03 수리: `status --live` 가 부르는 현황(collect_ids limit 0)·`retest_stats` 의 재검사 대기 = 바로 고리 + 사슬 뒷고리(수집 대상과 같은 수).
    limit 0 은 ids·via_chain·overflow·excluded 를 건드리지 않는다. 사슬 끝을 재면 대기에서 빠진다. 고리 상한을 넘으면 chain_cut 으로 보인다(조용히 버리지 않는다)."""
    db, _ = chain_db
    full = R.collect_ids(db, 100)
    got = R.collect_ids(db, 0)
    assert (got["ids"], got["overflow"], got["via_chain"], got["excluded"]) == ([], False, 0, 0)
    assert got["stats"]["waiting_retest"] == len(full["ids"]) == 3 and got["stats"]["waiting_chain"] == full["via_chain"] == 2
    assert R.retest_stats(db, R.chain_descendants(db)) == R.retest_stats(db) == got["stats"]
    assert R.retest_stats(db, {"ids": [], "cut": 0})["waiting_retest"] == 1     # 넘긴 사슬 결과를 그대로 쓴다(두 번 따라가지 않는다)
    calls = []
    real = R.chain_descendants
    monkeypatch.setattr(R, "chain_descendants", lambda d, *a, **k: (calls.append(1), real(d, *a, **k))[1])
    for lim in (0, 100):
        calls.clear()
        R.collect_ids(db, lim)
        assert len(calls) == 1                                           # 수집 한 번에 사슬은 한 번만 따라간다(대기 수도 그 결과로)
    monkeypatch.setattr(R, "chain_descendants", real)
    lines = "\n".join(R.summarize({"last_stats": {**got["stats"], "at": "t"}}))
    assert "재검사 대기 3(사슬 뒷고리 2 포함)" in lines
    assert "사슬 뒷고리" not in "\n".join(R.summarize({"last_stats": {"at": "t", "waiting_retest": 4}}))   # 옛 상태 파일(키 없음)도 그대로 보인다
    qc_round(db, {10: {}, 15: {}})
    st = R.retest_stats(db)
    assert (st["waiting_direct"], st["waiting_chain"], st["waiting_retest"]) == (1, 0, 1)
    assert R.retest_stats(db, R.chain_descendants(db, max_hops=1))["chain_cut"] >= 1


def test_chain_sql_is_select_only_and_runs_read_only(chain_db, schema_db):
    """사슬 SQL 도 SELECT 뿐이고 읽기 전용 세션에서 돈다."""
    db, _ = chain_db
    for sql in (R.CHAIN_START_SQL, R.CHAIN_NEXT_SQL, R.CHAIN_TAIL_SQL):
        assert sql.lstrip().upper().startswith("SELECT") and not any(w in sql.upper() for w in ("INSERT", "UPDATE ", "DELETE"))
    ro = make_readonly_db(schema_db[1], 10)
    try:
        assert R.collect_ids(ro, 100)["ids"] == [10, 12, 15]
    finally:
        ro.close()


def test_successor_env_is_allowlisted_with_confirm_from_mode():
    """후속 환경 = 허용 목록 키만 + CONFIRM(제어기 모드). 우회(ALLOW_DIRTY_SRC·ALLOW_BUSY_GPU)·시간 제한(CHAIN_TIME)·Slurm·GPU·TMPDIR·비밀은 빠진다."""
    base = {"PATH": "/bin", "HOME": "/h", "PROJECT": "/p", "BATCH_SIZE": "32", "RETEST_ARGS": "--interval-sec 900", "ALLOW_DIRTY_SRC": "1", "ALLOW_BUSY_GPU": "1",
            "CHAIN_TIME": "1-00:00:00", "SBATCH_TIMELIMIT": "1", "SLURM_JOB_ID": "1", "CUDA_VISIBLE_DEVICES": "3", "TMPDIR": "/tmp/job1", "DB_PASSWORD": "pw",
            "CONFIRM": "0"}
    env = R.successor_env(base, True)
    assert env == {"PATH": "/bin", "HOME": "/h", "PROJECT": "/p", "BATCH_SIZE": "32", "RETEST_ARGS": "--interval-sec 900", "CONFIRM": "1"}
    assert R.successor_env(base, False)["CONFIRM"] == "0"
    assert not any(k.startswith(("ALLOW_", "SLURM_", "SBATCH_", "SRUN_")) or k in ("CHAIN_TIME", "CUDA_VISIBLE_DEVICES", "TMPDIR", "CONFIRM") for k in R.SUCCESSOR_ENV_KEEP)


SBATCH_ENV_DUMP = r"""#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
ST = Path(os.environ["FAKE_STATE"])
with open(ST / "sbatch_env.log", "a") as f:
    f.write(json.dumps({"args": sys.argv[1:], "keys": sorted(os.environ), "CONFIRM": os.environ.get("CONFIRM"), "BATCH_SIZE": os.environ.get("BATCH_SIZE")}) + "\n")
print("9001;cluster")
"""


@needs_bash
def test_successor_job_gets_only_allowlisted_env(h):
    """N4: 확정 제어기가 후속 job 을 낼 때 넘기는 환경 — 일회성 우회(ALLOW_DIRTY_SRC=1)·GPU 고정·비밀은 빠지고, 운영 손잡이(BATCH_SIZE)는 잇고, CONFIRM 은
    환경에 없어도 제어기 모드(확정)로 1. 감사 기록 successor_submitted 에 넘긴 키 이름만 남는다(값 없음)."""
    (h.tmp / "fakebin" / "sbatch").write_text(SBATCH_ENV_DUMP, encoding="utf-8")
    h.mp.delenv("CONFIRM", raising=False)
    h.scenario(collects=[out_of([])])
    assert h.go(ALLOW_DIRTY_SRC="1", BATCH_SIZE="32", CUDA_VISIBLE_DEVICES="3", EXTRA_SECRET="pwsecret", ALLOW_BUSY_GPU="1") == R.EXIT_OK
    got = [json.loads(x) for x in (h.st / "sbatch_env.log").read_text().splitlines()]
    assert len(got) == 1
    keys = set(got[0]["keys"])
    assert keys <= R.SUCCESSOR_ENV_KEEP | {"FAKE_STATE", "CONFIRM"}, keys - R.SUCCESSOR_ENV_KEEP
    assert not keys & {"ALLOW_DIRTY_SRC", "ALLOW_BUSY_GPU", "CUDA_VISIBLE_DEVICES", "EXTRA_SECRET", "TMPDIR"} and not any(k.startswith("SLURM_") for k in keys)
    assert got[0]["CONFIRM"] == "1" and got[0]["BATCH_SIZE"] == "32"
    ev = [e for e in h.events() if e["event"] == "successor_submitted"]
    assert len(ev) == 1 and "ALLOW_DIRTY_SRC" not in ev[0]["env_keys"] and "CONFIRM" in ev[0]["env_keys"]
    assert "pwsecret" not in (h.rt / "events.jsonl").read_text()


def test_sbatch_drops_allow_dirty_src_before_controller(tmp_path):
    """qc_retest.sbatch: ALLOW_DIRTY_SRC=1 은 이 job 의 src/ 검사만 건너뛰고(경고 줄) 제어기 프로세스에는 넘어가지 않는다(후속 환경 허용 목록과 이중). 대조군: 다른 환경은 그대로 닿는다."""
    sb = PROJECT / "slurm" / "qc_retest.sbatch"
    proj = tmp_path / "proj"
    (proj / "src" / "scripts").mkdir(parents=True)
    (proj / "src" / "scripts" / "qc_retest.py").write_text("import os\nprint('ADS', os.environ.get('ALLOW_DIRTY_SRC'), 'KEEP', os.environ.get('KEEP_ME'))\n", encoding="utf-8")
    git = ["git", "-C", str(proj), "-c", "user.email=a@b", "-c", "user.name=t"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "x"], check=True)
    (proj / "src" / "scripts" / "dirty.py").write_text("x", encoding="utf-8")
    fb = tmp_path / "fakebin"
    fb.mkdir()
    (fb / "docker").write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    (fb / "docker").chmod(0o755)
    env = {"PATH": f"{fb}:{os.environ['PATH']}", "PROJECT": str(proj), "HOME": str(tmp_path), "CONFIRM": "1", "ALLOW_DIRTY_SRC": "1", "KEEP_ME": "yes"}
    p = subprocess.run(["bash", str(sb)], env=env, capture_output=True, text=True, timeout=60)
    assert p.returncode == 0 and "ALLOW_DIRTY_SRC=1" in p.stdout and "ADS None KEEP yes" in p.stdout


# ---------------------------------------------------------------- 수리 1R (QRT-01·03·05·06) + 재합성 지표


@needs_bash
def test_restart_after_halt_marker_removed_resets_failures_and_runs(h):
    """QRT-01: 연속 실패 3 으로 HALT 된 뒤 사람이 마커를 지우고 같은 명령으로 다시 시작하면 연속 실패를 0 으로 되돌리고(restart 감사 기록) 수집이 돈다 —
    되돌리지 않으면 시작하자마자 다시 HALT 한다. 대조군: 마커가 남아 있으면 그대로 거부(연속 실패·상태 무변화 · 컨테이너 0)."""
    h.scenario(collects=[{"rc": 3, "out": {}}])
    assert h.go(cycles=10) == R.EXIT_HALTED and h.state()["consecutive_failures"] == 3
    n_docker = len(h.docker())
    assert h.go() == R.EXIT_REFUSED and len(h.docker()) == n_docker and h.state()["consecutive_failures"] == 3 and h.state()["status"] == "halted"   # 마커가 남아 있다
    (h.rt / "HALT").unlink()
    h.scenario(collects=[out_of([])])
    assert h.go() == R.EXIT_OK
    st = h.state()
    assert st["consecutive_failures"] == 0 and st["last"]["status"] == "empty" and len(h.collects()) == 4
    ev = [e for e in h.events() if e["event"] == "restart"]
    assert len(ev) == 1 and ev[0]["previous"] == "halted" and ev[0]["consecutive_failures_was"] == 3 and not (h.rt / "HALT").exists()


@needs_bash
def test_dead_owner_failures_still_accumulate_to_halt(h):
    """QRT-01 대조군: 상태 running 인 채 죽은 앞 job(owner)의 비정상 종료는 여전히 실패로 쌓인다 — 이미 2 면 이번 시작이 3 번째라 수집 전에 HALT(컨테이너 정리 · 후속 취소 · 문면에 비정상 종료)."""
    h.write_state(mode="CONFIRM", status="running", owner_job="4000", consecutive_failures=2, successor_job="9001")
    h.scenario(jobs={"4000": "GONE", "9001": "PENDING"}, collects=[out_of([])])
    assert h.go() == R.EXIT_HALTED
    assert h.collects() == [] and ["rm", "-f", "qc_plan_4000", "qc_run_4000", "qc_retest_collect_4000"] in h.docker() and h.scancels() == ["9001"]
    assert "앞 job 비정상 종료 포함" in json.loads((h.rt / "HALT").read_text())["reason"] and "restart" not in h.kinds()


@needs_bash
def test_failed_collect_cycle_is_recorded_in_last_and_cycle_count(h):
    """QRT-03: 수집이 실패한 주기도 기록한다 — state 의 마지막 주기(status failed · 오류)·주기 수·하루 요약 주기 수·감사 기록 cycle 이 갱신돼 status 가 낡은 성공 주기를 보이지 않는다."""
    h.write_state(mode="CONFIRM", cycles=5, last={"now": "옛날", "status": "done"})
    h.scenario(collects=[{"rc": 3, "out": {}}])
    assert h.go() == R.EXIT_OK
    st = h.state()
    assert st["cycles"] == 6 and st["consecutive_failures"] == 1 and st["last"]["status"] == "failed" and "collect" in st["last"]["error"] and st["last"]["now"] != "옛날"
    assert st["daily_summary"][time.strftime("%Y-%m-%d")]["cycles"] == 1 and st["daily_summary"][time.strftime("%Y-%m-%d")]["failures"] == 1
    assert [e for e in h.events() if e["event"] == "cycle"][-1]["status"] == "failed"


@needs_bash
def test_stop_marker_wakes_the_wait_within_a_second(h):
    """QRT-05: 주기 사이 대기(--interval-sec 30) 중에 STOP 이 생기면 1초 안에 깬다(sbatch·LLD 가 사용자에게 약속) — 30 s 를 다 기다리지 않는다."""
    h.rt.mkdir(parents=True)
    h.scenario(collects=[out_of([])])

    def go() -> None:
        for _ in range(200):
            if h.collects():
                break
            time.sleep(0.05)
        time.sleep(0.5)
        (h.rt / "STOP").write_text("x")

    t = threading.Thread(target=go, daemon=True)
    t.start()
    t0 = time.monotonic()
    assert h.go("--interval-sec", "30", cycles=5) == R.EXIT_OK
    t.join(5)
    assert time.monotonic() - t0 < 8 and len(h.collects()) == 1 and h.state()["status"] == "stopped"


@needs_bash
def test_round_timeout_kills_the_round_and_counts_one_failure(h):
    """QRT-05: 라운드가 --round-timeout-sec 를 넘기면 끊고(스크립트 TERM → run 컨테이너 정지) 실패 1회. 열린 라운드(run_id)·넣은 id 기억은 남아 다음 주기에 같은 RUN_ID 로 잇는다."""
    h.scenario(collects=[out_of([11, 15])], plans=[{"rc": 0, "n_planned": 2}], runs=[{"sleep": 30}])
    t0 = time.monotonic()
    assert h.go("--round-timeout-sec", "2", "--term-grace-sec", "10") == R.EXIT_OK
    assert time.monotonic() - t0 < 25
    st = h.state()
    assert st["consecutive_failures"] == 1 and st["round"]["run_id"] == 100 and h.submitted() == [11, 15] and st["last"]["status"] == "failed"
    assert "시간 초과(2s)" in [e for e in h.events() if e["event"] == "cycle_failed"][-1]["why"] and ["stop", "-t", "20", "qc_run_4242"] in h.docker()


@needs_bash
def test_run_not_done_but_progressing_stays_open_and_resumes_next_cycle(h):
    """QRT-05: run 이 rc 0 인데 done 이 아니고 이번에 잰 것이 있으면(측정 남음) 실패가 아니라 「continue」 — 라운드를 열어 둔 채 다음 주기에 같은 RUN_ID 로 잇고 끝나면 닫는다.
    대조군: 이번에 잰 것이 0 이면 진척 없음 = 실패 1회."""
    h.scenario(collects=[out_of([11, 15])], plans=[{"rc": 0, "n_planned": 2}], runs=[{"status": "running", "measured_now": 5, "remaining": 10}, {"n_measured": 15, "measured_now": 10}])
    assert h.go(cycles=2) == R.EXIT_OK
    assert [arg(a, "--run-id") for a in h.runs("qc_run_")] == ["100", "100"] and len(h.runs("qc_plan_")) == 1 and len(h.collects()) == 1
    ev = [e for e in h.events() if e["event"] == "cycle"]
    assert ev[0]["status"] == "continue" and ev[0]["run_id"] == 100 and ev[1]["status"] == "done"
    assert h.state()["round"] is None and h.state()["rounds_done"] == 1 and h.state()["consecutive_failures"] == 0


@needs_bash
def test_run_without_progress_is_a_failure(h):
    """QRT-05 대조군: rc 0 이지만 이번에 잰 것이 0 이고 done 이 아니면 진척 없음 — 실패 1회(열린 라운드는 그대로)."""
    h.scenario(collects=[out_of([11])], plans=[{"rc": 0, "n_planned": 1}], runs=[{"status": "running", "measured_now": 0, "remaining": 1}])
    assert h.go() == R.EXIT_OK
    st = h.state()
    assert st["consecutive_failures"] == 1 and st["round"]["run_id"] == 100 and "진척 없이" in [e for e in h.events() if e["event"] == "cycle_failed"][-1]["why"]


@needs_bash
def test_term_during_the_unplannable_count_is_not_a_failure(h):
    """QRT-06: plan 이 rc 2 라 「전부 빠졌나」 세기(DRY_RUN=1)를 도는 중 TERM 이 와도 실패로 세지 않는다 — 143(후속 job 이 잇는다) · 연속 실패 0 · 열린 라운드 그대로."""
    h.scenario(collects=[out_of([11, 15])], plans=[{"rc": 2}], left=0)
    (h.st / "dry_sleep.json").write_text("0")
    (h.st / "dry_sleep").write_text("30")
    t = _term_when(lambda: any("--dry-run" in a for a in h.runs("qc_plan_")))
    assert h.go(cycles=None) == R.EXIT_TERM
    t.join(5)
    st = h.state()
    assert st["consecutive_failures"] == 0 and st["status"] == "interrupted" and st["round"] is not None and "cycle_failed" not in h.kinds()





def build_resynth(db) -> dict:
    """`qc:` 재시도 요청 2,290 · 재합성 2,288 · 재검사(고유) 2,146(측정 행 2,157) · 재불량 135(repeat 118/812 · tail 8/1284 · collapse 9/61) · 재요청 130 인 DB 를 만든다.

    A 층 2,160 행(utt 1..2160 — 재시도 발화 100000+u)과 B 층 130 행(A 중 재요청된 130 의 재시도 발화가 스스로 `qc:` 요청 행이 된 것 — 그 재시도 발화 200000+).
    A: repeat 714(측정 696 · 대기 18) · tail 1382(고유 측정 1265 · 중복 측정 11 · 읽기 오류만 3 · retry 없음 2 · 대기 112) · collapse 64(측정 55 · 대기 9). B: repeat 116 · tail 8 · collapse 6(전부 측정).
    재불량 = A 의 repeat 118(그중 재요청 116) · tail 8(8) · collapse 9(6). 방해물: `cli:` 요청자 행(측정·불량)·읽기 오류 행(플래그·cer 가 켜진 채)·base 암 라운드 둘(최신이 평균 cer 0.25)·반복 실패로 닫힌 행 4.
    반환: 기대값 계산에 쓰는 재료."""
    A: list[tuple] = []     # (utt_id, kind, retry_id | None, requested_at, retry_state, error)
    uid = 0

    def add(kind, n, **kw):
        nonlocal uid
        out = []
        for _ in range(n):
            uid += 1
            out.append(uid)
            A.append((uid, kind))
        return out

    rep_meas, rep_wait = add("repeat", 696), add("repeat", 18)
    tail_meas, tail_err, tail_noretry, tail_wait = add("tail", 1265), add("tail", 3), add("tail", 2), add("tail", 112)
    col_meas = add("collapse", 55)
    col_wait = add("collapse", 9)
    assert uid == 2160
    retry = {u: 100000 + u for u, _ in A if u not in tail_noretry}
    bad_rep, bad_tail, bad_col = rep_meas[:118], tail_meas[:8], col_meas[:9]
    again = bad_rep[:116] + bad_tail + bad_col[:6]                       # 재불량 뒤 다시 재요청된 130
    assert len(again) == 130
    flagged = {u: "repeat" for u in again[:116]} | {u: "tail" for u in again[116:124]} | {u: "collapse" for u in again[124:]}
    closed = rep_wait[:2] + tail_wait[:2]

    def mk_fail(rows):
        db.call_with_retry(lambda cur: cur.executemany(
            "INSERT INTO utt_failures (utt_id, infra_id, batch_id, speaker_id, text_id, error_kind, est_sec, n_syllables, failed_at, retry_state, requested_at, requested_by,"
            " retry_utt_id, error) VALUES (%s, 'i', 1, 's', 't', 'other', 1, 1, NOW(), %s, %s, %s, %s, %s)", rows))

    kind_of = dict(A)
    rows = []
    for u, k in A:
        day = "2026-11-05 10:00:00" if u <= 1000 else "2026-11-06 10:00:00"
        st = "failed_again" if u in closed or u == col_wait[0] else "done"
        err = "재시도 불가: 반복 실패(truncated) | 원래: x" if u in closed else ("재시도 불가: 원래 에러 | 원래: y" if u == col_wait[0] else None)   # 닫힘이지만 반복 실패가 아닌 것은 안 센다
        rows.append((u, st, day, f"qc:5:{k}", retry.get(u), err))
    for u, k in flagged.items():
        rows.append((retry[u], "done", "2026-11-06 12:00:00", f"qc:20:{k}", 200000 + u, None))
    rows += [(900001, "done", "2026-11-06 10:00:00", "cli:me", 800001, None), (900002, "failed_again", "2026-11-06 10:00:00", "cli:me", None, "재시도 불가: 반복 실패(x)"),
             (900003, "done", "2026-11-06 10:00:00", "mark_bad_audio", 800003, None),
             (retry[rep_wait[5]], "done", "2026-11-06 10:00:00", "cli:me", 800005, None)]   # 재시도 발화가 사람 요청 행을 가짐 — qc 재요청(2단)이 아니다   # qc 가 아닌 요청 — 어디에도 세지 않는다
    mk_fail(rows)

    def run_row(arm, ev):
        db.call_with_retry(lambda cur: cur.execute("INSERT INTO qc_runs (eval_version, kind, arm, status) VALUES (%s, 'k', %s, 'done')", (ev, arm)))
        return int(rows_of(db, "SELECT MAX(run_id) AS m FROM qc_runs")[0]["m"])

    r_old, r_base, r_ret1, r_ret2 = run_row("base", "w3gpu-2"), run_row("base", "w3gpu-2"), run_row("confirm", "w3gpu-retest"), run_row("confirm", "w3gpu-retest")
    r_late_confirm = run_row("confirm", "w3gpu-retest")          # base 보다 늦은 confirm 라운드 — 기준(최신 base)에 섞이면 안 된다
    meas: list[tuple] = []     # (run, utt, tail, repeat, collapse, bad_flag, leak, cer, read_error)

    def m(run, utt, tail=0, repeat=0, collapse=0, bad=0, leak=0, cer=0.125, err=None):
        meas.append((run, utt, tail, repeat, collapse, bad, leak, cer, err))

    bad_set = set(bad_rep) | set(bad_tail) | set(bad_col)
    for u in rep_meas + tail_meas + col_meas:
        k = kind_of[u]
        if u in bad_set:
            two = k == "repeat" and u in bad_rep[:20]                 # 반복 + 붕괴 두 플래그가 켜진 행도 한 번만 센다
            m(r_ret1, retry[u], tail=int(k == "tail"), repeat=int(k == "repeat"), collapse=int(k == "collapse" or two), bad=1)
        else:
            m(r_ret1, retry[u])
    for u in tail_meas[8:19]:                                          # 같은 재합성본을 두 번째 라운드도 잼 — 행만 늘고 고유 수는 그대로
        m(r_ret2, retry[u])
    for u in tail_err:
        m(r_ret1, retry[u], tail=1, cer=0.9, err="소리 읽기 실패")        # 읽기 오류 행은 어떤 합계에도 안 든다(플래그·cer 가 켜져 있어도)
    for u in flagged:
        m(r_ret2, 200000 + u)
    # 지표 열: bad_flag 140(재불량 135 + 5) · 누출 12 · cer>0.3 25
    extra = [i for i, x in enumerate(meas) if x[8] is None and x[5] == 0][:5]
    for i in extra:
        meas[i] = (*meas[i][:5], 1, *meas[i][6:])
    ok_idx = [i for i, x in enumerate(meas) if x[8] is None]
    for i in ok_idx[100:112]:
        meas[i] = (*meas[i][:6], 1, *meas[i][7:])
    for i in ok_idx[200:225]:
        meas[i] = (*meas[i][:7], 0.5, None)
    meas += [(r_ret1, 800001, 1, 1, 1, 1, 1, 0.9, None), (r_ret1, 800003, 1, 0, 0, 1, 0, 0.9, None)]            # cli·mark_bad_audio 요청의 재시도 발화 — 세지 않는다
    meas += [(r_old, 500000 + i, 0, 0, 0, 0, 0, 0.5, None) for i in range(50)] + [(r_base, 500100 + i, 0, 0, 0, 0, 0, 0.25, None) for i in range(100)]
    meas += [(r_late_confirm, 700000 + i, 0, 0, 0, 0, 0, 1.0, None) for i in range(10)]
    db.call_with_retry(lambda cur: cur.executemany(
        "INSERT INTO qc_samples (run_id, utt_id, speaker_id, arm, threshold_version, tail_flag, repeat_flag, collapse_flag, bad_flag, leak_flag, cer, read_error)"
        " VALUES (%s, %s, 's', 'x', 1, %s, %s, %s, %s, %s, %s, %s)", meas))
    return {"r_base": r_base, "meas": meas}


def rows_of(db, sql, args=()):
    return rows(db, sql, args)


def test_resynth_metrics_reproduce_the_reported_numbers(mdb, schema_db):
    'test qc retest'
    info = build_resynth(mdb)
    ro = make_readonly_db(schema_db[1], 10)
    try:
        m = R.resynth_metrics(ro)
    finally:
        ro.close()
    assert m["requests"]["total"] == 2290 and m["requests"]["by_kind"] == {"collapse": 70, "repeat": 830, "tail": 1390}
    assert m["requests"]["by_date"] == {"2026-11-05": 1000, "2026-11-06": 1290}
    assert m["resynth_done"] == 2288
    assert m["retested"] == {"unique": 2146, "rows": 2157, "waiting": 139, "read_error_rows": 3}
    rc = m["recheck"]
    assert rc["rows"] == 2157 and rc["bad"] == 135 and rc["rate"] == round(135 / 2157, 4)
    assert rc["by_kind"] == {"collapse": {"rows": 61, "bad": 9}, "repeat": {"rows": 812, "bad": 118}, "tail": {"rows": 1284, "bad": 8}}
    ok = [x for x in info["meas"] if x[8] is None and x[1] < 300000 and x[1] >= 100000]
    assert len(ok) == 2157 and rc["bad_flag"] == 140 and rc["leak"] == 12 and rc["cer_gt_0_3"] == 25
    assert rc["avg_cer"] == round(sum(x[7] for x in ok) / len(ok), 4)
    assert m["baseline"] == {"run_id": info["r_base"], "n": 100, "avg_cer": 0.25}
    assert m["again"] == {"requested": 130, "resynth_done": 130, "retested": 130} and m["closed"] == 4
    text = "\n".join(R.render_metrics(m))
    for want in ("재시도 요청 2,290", "재합성 완료(새 발화 있음) 2,288", "재검사 완료(고유 재합성본) 2,146(측정 행 2,157)", "재검사 대기 139", "재불량 135/2,157 = 6.3%", "repeat 118/812 (14.5%)",
                 "tail 8/1,284 (0.6%)", "collapse 9/61 (14.8%)", "bad_flag 140", "누출 12", "cer>0.3 25", f"최신 base 라운드 {info['r_base']} 평균 cer 0.25", "재요청(2단) 130",
                 "사슬이 닫힌(반복 실패) 4", "2026-11-05 1,000", "spk_sim 은 저장 안 돼 없음"):
        assert want in text, want


def test_resynth_metrics_empty_db_and_cli(mdb, tmp_path, capsys, retest_db):
    """빈 DB 는 0·None(나눗셈 0 없음) · 표도 그려진다. 컨테이너 안 진입점 `metrics` 는 JSON {metrics: …} 한 줄(읽기 전용 계정 접두 SSGT_)."""
    path = retest_db[1]
    m = R.resynth_metrics(retest_db[0])        # retest_db 의 작은 데이터 — 값은 build_resynth 시험이 따로 고정
    assert m["requests"]["total"] == 7 and m["baseline"]["run_id"] is not None and m["baseline"]["n"] == 1
    envf = tmp_path / "e.env"
    envf.write_text("", encoding="utf-8")
    assert R.main(["metrics", "--config", str(path), "--env-file", str(envf), "--read-prefix", "SSGT_"]) == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1]) == {"metrics": json.loads(json.dumps(m))}
    assert R.main(["metrics", "--config", str(path), "--env-file", str(envf), "--read-prefix", "NOPE_"]) == R.EXIT_CONFIG
    run(mdb, "DELETE FROM utt_failures")
    run(mdb, "DELETE FROM qc_samples")
    e = R.resynth_metrics(mdb)
    assert e["requests"] == {"total": 0, "by_kind": {}, "by_date": {}} and e["recheck"]["rate"] is None and e["recheck"]["avg_cer"] is None and e["baseline"]["avg_cer"] is None
    text = "\n".join(R.render_metrics(e))
    assert "재시도 요청 0" in text and "재불량 0/0 = -" in text and "평균 cer -" in text
