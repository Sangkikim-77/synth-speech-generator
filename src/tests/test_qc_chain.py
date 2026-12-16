"""품질 평가 체인(scripts/qc_chain.py · slurm/qc_chain.sbatch)과 qc_eval_gpu.sbatch 의 RUN_CPUS — 가짜 docker·sbatch·squeue·scancel·nvidia-smi.

라운드 스크립트는 **진짜 `slurm/qc_eval_gpu.sbatch`** 를 그대로 돌린다(가짜는 바이너리뿐) — 체인이 그 스크립트의 출력(plan JSON·「plan 끝: RUN_ID」·run JSON·진행 줄)과
종료 코드(0·2·5·6·143)를 실제 모양 그대로 읽는지 본다. 가짜 docker 는 이름(--name)으로 컨테이너 종류를 가르고, 시나리오 파일(plans·runs·probes·retry)을 차례로 쓴다.
"""

from __future__ import annotations

import http.server
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from scripts import qc_chain as Q

PROJECT = Path(__file__).resolve().parents[2]
ROUND = PROJECT / "slurm" / "qc_eval_gpu.sbatch"
CHAIN_SBATCH = PROJECT / "slurm" / "qc_chain.sbatch"
needs_bash = pytest.mark.skipif(shutil.which("bash") is None, reason="bash 없음")
pytestmark = needs_bash

FAKE_DOCKER = r'''#!/usr/bin/env python3
import json, os, sys, time
from pathlib import Path
ST = Path(os.environ["FAKE_STATE"])
args = sys.argv[1:]
with open(ST / "docker.log", "a", encoding="utf-8") as f:
    f.write(json.dumps(args, ensure_ascii=False) + "\n")


def pop(name, default):
    p = ST / f"{name}.json"
    if not p.exists():
        return default
    q = json.loads(p.read_text())
    if not q:
        return default
    item = q.pop(0) if len(q) > 1 else q[0]      # 마지막 항목은 계속 쓴다
    p.write_text(json.dumps(q))
    return item


def opt(k):
    return args[args.index(k) + 1] if k in args else None


if not args or args[0] != "run":
    sys.exit(0)
name = opt("--name") or ""
if name.startswith("qc_chain_probe_"):
    pr = pop("probes", {"threshold_version": 1, "metrics_version": 1, "available": [1], "thresholds_sha256": "aaa",
                        "adapter": {"name": "whisper-gpu", "version": "large-v3-gpu-1"}})
    if pr.get("rc"):
        print("probe boom", file=sys.stderr)
        sys.exit(pr["rc"])
    print(json.dumps(pr))
    sys.exit(0)
if name.startswith("qc_retry_"):
    envf = Path(next(a.rsplit(":", 2)[0] for a in args if a.endswith(":/secrets/app.env:ro")))
    kv = dict(l.split("=", 1) for l in envf.read_text().splitlines())
    (ST / "retry_seen.json").write_text(json.dumps({"mode": oct(envf.stat().st_mode & 0o777), "keys": sorted(kv), "host_is_ro": kv.get("DB_HOST") == "rohost"}))
    r = pop("retry", {"rc": 0, "out": {"targets": 3, "by_qc_kind": {"tail": 2, "repeat": 1}, "skipped": {"x": 1}, "blockers": []}})
    print("2026 INFO qc_mark_retry: user=" + kv.get("DB_USER", ""), file=sys.stderr)   # 비밀이 출력에 섞인 경우 — 체인이 가려야 한다
    if r.get("sleep"):
        time.sleep(r["sleep"])
    print(json.dumps(r["out"]))
    sys.exit(r["rc"])
out_dir = opt("--out-dir")
if name.startswith("qc_plan_"):
    if "--dry-run" in args:
        print(json.dumps({"dry_run": True, "n_planned": int((ST / "left.txt").read_text()) if (ST / "left.txt").exists() else 0}))
        sys.exit(0)
    b = pop("plans", {"rc": 0, "n_planned": 1000})
    if b.get("rc"):
        print("ERROR 뽑힌 발화가 0 건이다", file=sys.stderr)
        sys.exit(b["rc"])
    c = ST / "next_run"
    rid = int(c.read_text()) if c.exists() else 100
    c.write_text(str(rid + 1))
    d = Path(out_dir) / str(rid)
    d.mkdir(parents=True, exist_ok=True)
    n = b["n_planned"]
    (d / "speakers.tsv").write_text(f"speaker_id\tpopulation\tpool\tplanned\nA\t{n * 10}\t{n * 9}\t{n // 2}\nB\t{n * 10}\t{n * 9}\t{n - n // 2}\n")
    tv = b["tv"] if "tv" in b else int(opt("--threshold-version") or 1)     # qc_eval 이 라운드에 기록하는 판(인자 → 기본 1)
    print(json.dumps({"dry_run": False, "run_id": rid, "plan_path": str(d / "plan.jsonl"), "n_planned": n, "threshold_version": tv}))
    sys.exit(0)
if name.startswith("qc_run_"):
    rid = int(opt("--run-id"))
    b = pop("runs", {})
    if b.get("touch"):
        Path(b["touch"]).write_text("x")
    print(f"2026-11-05 01:30:22,656 INFO qc_eval: run {rid}: 256/1000 (13.3 utt/s)", file=sys.stderr, flush=True)
    if b.get("sleep"):
        time.sleep(b["sleep"])
    out = {"run_id": rid, "measured_now": b.get("measured_now", 1000), "n_measured": b.get("n_measured", 1000), "n_error": b.get("n_error", 0),
           "remaining": b.get("remaining", 0), "status": b.get("status", "done"), **({"threshold_version": b["tv"]} if "tv" in b else {})}
    print(json.dumps(out))
    sys.exit(b.get("rc", 0))
sys.exit(0)
'''
FAKE_SMI = """#!/bin/bash
case "$*" in
  *memory.used*) printf '%s\\n' "${FAKE_SMI_USED-0}" ;;
  *uuid*) echo GPU-fake-uuid ;;
esac
"""
FAKE_SBATCH = r'''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
ST = Path(os.environ["FAKE_STATE"])
with open(ST / "sbatch.log", "a") as f:
    f.write(json.dumps({"args": sys.argv[1:], "slurm_env": sorted(k for k in os.environ if k.startswith("SLURM_")),
                        "secret_in_env": any("pwsecret" in v for v in os.environ.values())}) + "\n")
rc = int(os.environ.get("FAKE_SBATCH_RC", "0"))
if rc:
    print("sbatch: error", file=sys.stderr)
    sys.exit(rc)
c = ST / "next_job"
n = int(c.read_text()) if c.exists() else 9001
c.write_text(str(n + 1))
jp = ST / "jobs.json"
j = json.loads(jp.read_text()) if jp.exists() else {}
j[str(n)] = "PENDING"
jp.write_text(json.dumps(j))
print(f"{n};cluster")
'''
FAKE_SQUEUE = r'''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
ST = Path(os.environ["FAKE_STATE"])
a = sys.argv[1:]
jid = a[a.index("-j") + 1]
jp = ST / "jobs.json"
j = json.loads(jp.read_text()) if jp.exists() else {}
if jid in j and j[jid] != "GONE":
    print(j[jid])
    sys.exit(0)
print("slurm_load_jobs error: Invalid job id specified", file=sys.stderr)
sys.exit(1)
'''
FAKE_SCANCEL = r'''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
ST = Path(os.environ["FAKE_STATE"])
with open(ST / "scancel.log", "a") as f:
    f.write(" ".join(sys.argv[1:]) + "\n")
jp = ST / "jobs.json"
j = json.loads(jp.read_text()) if jp.exists() else {}
for x in sys.argv[1:]:
    j[x] = "CANCELLED"
jp.write_text(json.dumps(j))
'''


class H:
    """체인 시험 도구 — 임시 경로·가짜 바이너리·시나리오 파일."""

    def __init__(self, tmp: Path, mp: pytest.MonkeyPatch) -> None:
        self.tmp, self.mp = tmp, mp
        self.st = tmp / "state"
        fb = tmp / "fakebin"
        for d in (self.st, fb, tmp / "deps/pymysql", tmp / "deps/cryptography", tmp / "synth", tmp / "hf", tmp / "out", tmp / "tmp", tmp / "chain"):
            d.mkdir(parents=True)
        for name, body in (("docker", FAKE_DOCKER), ("nvidia-smi", FAKE_SMI), ("hostname", "#!/bin/bash\necho fakehost\n"), ("sbatch", FAKE_SBATCH),
                           ("squeue", FAKE_SQUEUE), ("scancel", FAKE_SCANCEL)):
            (fb / name).write_text(body, encoding="utf-8")
            (fb / name).chmod(0o755)
        vals = {"HOST": "rohost", "PORT": "3307", "USER": "rouser", "PASSWORD": "pwsecret", "NAME": "synth_speech"}
        keys = "".join(f"{p}{k}={v}\n" for p in ("DB_RO_", "DB_QC_") for k, v in vals.items())
        self.envf = tmp / "env"
        self.envf.write_text(keys + "DB_HOST=apphost\nDB_PORT=3307\nDB_USER=appuser\nDB_PASSWORD=apppwsecret\nDB_NAME=synth_speech\nDB_ROOT_PASSWORD=rootsecret\n",
                             encoding="utf-8")
        self.spk = tmp / "shard0.txt"
        self.spk.write_text("A\nB\n", encoding="utf-8")
        for k in [k for k in os.environ if k.startswith(("SLURM_", "SBATCH_"))]:
            mp.delenv(k)
        env = dict(PATH=f"{fb}:{os.environ.get('PATH', '/usr/bin:/bin')}", FAKE_STATE=str(self.st), PROJECT=str(PROJECT), EVAL_VERSION="t1", SHARD="s0",
                   SPEAKERS_FILE=str(self.spk), CHAIN_DIR=str(tmp / "chain"), STOP_FILE=str(tmp / "STOP"), OUT_DIR=str(tmp / "out"), ENV_SRC=str(self.envf),
                   SYNTH=str(tmp / "synth"), HF_CACHE=str(tmp / "hf"), DEPS=str(tmp / "deps"), TMPDIR=str(tmp / "tmp"), WAIT_IDLE_SEC="0",
                   SLURM_JOB_ID="4242", SLURM_JOB_GPUS="0", SLURMD_NODENAME="node33", SLURM_JOB_NAME="qc-chain-s0", SLURM_CPUS_PER_TASK="6",
                   FAIL_SLEEP_SEC="0", TERM_GRACE_SEC="5", NOTIFY_TEAMS="0", THREADS="3")
        for k, v in env.items():
            mp.setenv(k, v)
        for k in ("THRESHOLD_VERSION", "RESUME_RUN_ID", "DTYPE", "HEAD_SEC", "MAX_NEW_TOKENS", "MODEL", "RUN_CPUS", "MAX_UTTS",
                  "http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
            mp.delenv(k, raising=False)
        self.ev = tmp / "chain" / "t1"
        # 기본 시나리오는 반드시 끝난다(라운드 하나 → plan rc 2 · 남은 발화 0): 거동이 틀린 코드(뮤턴트)가 매달리지 않고 틀린 상태로 끝나게
        self.scenario(plans=[{"rc": 0, "n_planned": 1000}, {"rc": 2}], left=0)

    def scenario(self, **kw: object) -> None:
        for k, v in kw.items():
            if k == "left":
                (self.st / "left.txt").write_text(str(v))
            elif k == "jobs":
                (self.st / "jobs.json").write_text(json.dumps(v))
            else:
                (self.st / f"{k}.json").write_text(json.dumps(v))

    def run(self, **env: str) -> int:
        for k, v in env.items():
            self.mp.setenv(k, v)
        return Q.main(["run"])

    def docker(self) -> list[list[str]]:
        p = self.st / "docker.log"
        return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []

    def runs(self, prefix: str) -> list[list[str]]:
        return [a for a in self.docker() if a and a[0] == "run" and a[a.index("--name") + 1].startswith(prefix)]

    def sbatch(self) -> list[dict]:
        p = self.st / "sbatch.log"
        return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []

    def scancels(self) -> list[str]:
        p = self.st / "scancel.log"
        return p.read_text().split() if p.exists() else []

    def state(self) -> dict:
        return json.loads((self.ev / "s0.state.json").read_text(encoding="utf-8"))

    def write_state(self, **kw: object) -> None:
        base = {"eval_version": "t1", "shard": "s0", "status": "new", "rounds": [], "consecutive_failures": 0, "gpu_busy": 0, "job_starts": 0}
        self.ev.mkdir(parents=True, exist_ok=True)
        (self.ev / "s0.state.json").write_text(json.dumps({**base, **kw}), encoding="utf-8")

    def events(self) -> list[dict]:
        p = self.ev / "s0.events.jsonl"
        return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []

    def kinds(self) -> list[str]:
        return [e["event"] for e in self.events()]


@pytest.fixture()
def h(tmp_path, monkeypatch):
    return H(tmp_path, monkeypatch)


def arg(a: list[str], k: str) -> str | None:
    return a[a.index(k) + 1] if k in a else None


# ---------------------------------------------------------------- 정상 흐름


def test_full_chain_adopts_resume_run_then_rounds_until_nothing_left(h, capsys):
    """체인 밖 라운드(RESUME_RUN_ID=2)를 첫 라운드로 이어 받고(plan 없이 run 만) → 새 plan 라운드 → plan rc 2 면 BUDGET=1 dry-run 으로 세어 0 이면 끝(exit 0).
    라운드마다 재시도 dry-run(확정 없음) · 후속 job 은 afterany 로 한 번 제출되고 끝에서 취소된다 · 체인은 화자 파일·라운드 크기·base 암·CPU 6 을 넘긴다."""
    d = h.tmp / "out" / "2"
    d.mkdir()
    (d / "speakers.tsv").write_text("speaker_id\tpopulation\tpool\tplanned\nA\t30000\t30000\t500\nB\t20000\t20000\t500\n")
    h.scenario(plans=[{"rc": 0, "n_planned": 1000}, {"rc": 2}], runs=[{"measured_now": 0, "n_measured": 1000}, {}], left=0)
    assert h.run(RESUME_RUN_ID="2") == Q.EXIT_OK
    st = h.state()
    assert st["status"] == "done" and "안 잰 발화가 0" in st["stop_reason"]
    assert [(r["round"], r["mode"], r["run_id"], r["status"]) for r in st["rounds"]] == [(1, "resume", 2, "done"), (2, "plan", 100, "done")]
    assert st["rounds"][0]["population"] == 50000 and st["rounds"][0]["pool_before"] == 50000
    runs = h.runs("qc_run_")
    assert [arg(a, "--run-id") for a in runs] == ["2", "100"] and all("--cpus=6" in a for a in runs)
    plans = h.runs("qc_plan_")
    assert len(plans) == 3 and "--dry-run" not in plans[0] and "--dry-run" not in plans[1]
    assert arg(plans[0], "--speakers-file") == str(h.spk) and arg(plans[0], "--n-per-speaker") == "500" and arg(plans[0], "--arm") == "base"
    assert "--dry-run" in plans[2] and arg(plans[2], "--budget") == "1" and arg(plans[2], "--order") == "id"
    retry = h.runs("qc_retry_")
    assert [arg(a, "--run-id") for a in retry] == ["2", "100"] and all(arg(a, "--kinds") == "tail,repeat" for a in retry)
    assert not any("--confirm" in a for a in h.docker())                                     # 재시도 연결은 확정하지 않는다
    assert not any("--threshold-version" in a for a in retry)                                # 인자가 없는 도구(probe retry_selectable 없음)에는 넘기지 않는다
    for rid in (2, 100):
        rec = json.loads((h.ev / f"retry_dryrun_{rid}.json").read_text())
        assert rec["rc"] == 0 and rec["summary"]["targets"] == 3 and rec["mode"] == "dry-run" and "--confirm" in rec["confirm"]
    sb = h.sbatch()
    assert len(sb) == 1 and sb[0]["slurm_env"] == [] and not sb[0]["secret_in_env"]
    a = sb[0]["args"]
    assert "--dependency=afterany:4242" in a and "--nodelist=node33" in a and "--job-name=qc-chain-s0" in a and a[-1] == str(PROJECT / "slurm" / "qc_chain.sbatch")
    assert h.scancels() == ["9001"]                                                          # 끝났으니 대기 중 후속 job 취소
    pin = json.loads((h.ev / "pin.json").read_text())
    assert pin["threshold_version"] == 1 and pin["measure"] == {"DTYPE": "", "HEAD_SEC": "", "MAX_NEW_TOKENS": "", "MODEL": ""}
    out = capsys.readouterr().out
    assert not any(s in out + json.dumps(h.docker()) + (h.ev / "s0.events.jsonl").read_text() for s in ("pwsecret", "rootsecret", "apppwsecret", "rouser"))
    assert list((h.tmp / "tmp").iterdir()) == []                                              # 비밀 파일·스크립트 사본 정리
    assert json.loads((h.st / "retry_seen.json").read_text()) == {"mode": "0o400", "keys": ["DB_HOST", "DB_NAME", "DB_PASSWORD", "DB_PORT", "DB_USER"],
                                                                   "host_is_ro": True}


def test_round_env_strips_semantic_keys_and_passes_speed_keys(h):
    """비복원 끄기·상한·위험 암·RUN_ID 등은 라운드에 안 넘기고(전수 라운드의 의미가 바뀐다), THREADS 같은 속도 키는 그대로."""
    for k in ("MAX_UTTS", "NO_EXCLUDE_MEASURED", "RISK_ALL", "BUDGET", "RUN_ID", "LIMIT_SPEAKERS"):
        h.mp.setenv(k, "1")
    ch = Q.Chain(Q.Cfg.from_env(os.environ))
    env = ch.round_env({"EVAL_VERSION": "t1"})
    assert not any(k in env for k in ("MAX_UTTS", "NO_EXCLUDE_MEASURED", "RISK_ALL", "BUDGET", "RUN_ID", "LIMIT_SPEAKERS"))
    assert env["ARM"] == "base" and env["THREADS"] == "3" and env["RUN_CPUS"] == "6" and env["EVAL_VERSION"] == "t1" and env["DRY_RUN"] == "0"


# ---------------------------------------------------------------- 정지 마커


@pytest.mark.parametrize("where", ["global", "ev", "shard"])
def test_stop_marker_at_start_uses_no_gpu_and_cancels_pending_successor(h, where):
    """job 시작 때 마커가 있으면 컨테이너를 하나도 띄우지 않고 끝내며(exit 0), 앞 job 이 남긴 대기 중 후속 job 을 취소한다."""
    h.write_state(status="interrupted", owner_job="4000", successor_job="9001", rounds=[{"round": 1, "mode": "plan", "run_id": 100, "status": "running"}])
    h.scenario(jobs={"9001": "PENDING", "4000": "GONE"})
    marker = {"global": h.tmp / "STOP", "ev": h.ev / "STOP", "shard": h.ev / "STOP.s0"}[where]
    marker.write_text("x")
    assert h.run() == Q.EXIT_OK
    assert h.docker() == [] and h.state()["status"] == "stopped" and h.scancels() == ["9001"]


def test_other_shard_marker_does_not_stop_this_shard(h):
    """대조군: 다른 shard 의 마커는 이 shard 를 멈추지 않는다."""
    (h.ev).mkdir(parents=True)
    (h.ev / "STOP.s1").write_text("x")
    h.scenario(plans=[{"rc": 0, "n_planned": 10}, {"rc": 2}], left=0)
    assert h.run() == Q.EXIT_OK and h.state()["status"] == "done" and len(h.runs("qc_run_")) == 1


def test_stop_marker_between_rounds(h):
    """라운드 도중 마커가 생기면 그 라운드는 끝까지 하고 다음 라운드를 올리지 않는다."""
    h.ev.mkdir(parents=True)
    h.scenario(runs=[{"touch": str(h.ev / "STOP.s0")}, {}])
    assert h.run() == Q.EXIT_OK
    assert len(h.runs("qc_run_")) == 1 and h.state()["status"] == "stopped" and h.state()["rounds"][0]["status"] == "done"
    assert h.scancels() == ["9001"]


# ---------------------------------------------------------------- 실패·재시도


def test_consecutive_failures_resume_same_run_then_halt(h):
    """run 실패(rc 5)는 같은 RUN_ID 로 이어서 다시 하고, MAX_FAILS 번 연달아 실패하면 체인을 멈춘다(exit 1, 알림 기록, 후속 취소)."""
    h.scenario(runs=[{"rc": 5}])
    assert h.run(MAX_FAILS="3") == Q.EXIT_HALTED
    assert [arg(a, "--run-id") for a in h.runs("qc_run_")] == ["100", "100", "100"]
    assert len([a for a in h.runs("qc_plan_") if "--dry-run" not in a]) == 1
    st = h.state()
    assert st["status"] == "failed" and st["consecutive_failures"] == 3 and st["rounds"][0]["attempts"] == 3
    assert any(e["event"] == "notify" and "failed" in e["title"] for e in h.events()) and h.scancels() == ["9001"]


def test_failure_counter_persists_across_jobs(h):
    """연속 실패 수는 상태 파일에 남아 다음 job 에서도 이어진다(2 + 1 = 3 → 멈춤)."""
    h.write_state(status="interrupted", owner_job="4000", consecutive_failures=2, rounds=[{"round": 1, "mode": "plan", "run_id": 100, "status": "running"}])
    h.scenario(runs=[{"rc": 5}])
    assert h.run(MAX_FAILS="3") == Q.EXIT_HALTED and h.state()["status"] == "failed" and len(h.runs("qc_run_")) == 1


def test_live_owner_refuses_and_dead_owner_counts_abnormal_end(h):
    """다른 job 이 이 shard 를 돌리는 중이면 시작하지 않는다(exit 2, 상태 그대로). 그 job 이 끝나 있으면 비정상 종료로 1 을 세고 이어서 한다."""
    h.write_state(status="running", owner_job="4000", rounds=[{"round": 1, "mode": "plan", "run_id": 100, "status": "running"}])
    h.scenario(jobs={"4000": "RUNNING"})
    assert h.run() == Q.EXIT_CONFIG and h.docker() == [] and h.state()["owner_job"] == "4000" and h.sbatch() == []
    assert any(e["event"] == "notify" and "시작 거부" in e["title"] for e in h.events())     # 체인이 조용히 끝나지 않게 알린다
    h.scenario(jobs={"4000": "GONE"}, plans=[{"rc": 2}], left=0)
    assert h.run() == Q.EXIT_OK
    assert "abnormal_end" in h.kinds() and [arg(a, "--run-id") for a in h.runs("qc_run_")] == ["100"]
    assert ["rm", "-f", "qc_plan_4000", "qc_run_4000", "qc_retry_4000", "qc_chain_probe_4000"] in h.docker()   # 죽은 앞 job 의 컨테이너 정리


def test_requeue_keeps_pending_successor(h):
    """재큐(같은 job id 가 다시 시작): 앞 시도를 비정상 종료로 세고, 대기 중인 후속 job 을 그대로 둔다(두 번째 제출 없음)."""
    h.write_state(status="running", owner_job="4242", successor_job="9001", rounds=[])
    h.scenario(jobs={"9001": "PENDING"}, plans=[{"rc": 2}], left=0)
    assert h.run() == Q.EXIT_OK
    assert h.sbatch() == [] and "successor_kept" in h.kinds() and "abnormal_end" in h.kinds()


def test_gpu_busy_retries_then_releases(h):
    """배정 GPU 가 쓰이고 있으면(exit 6) GPU_BUSY_MAX 번까지 다시 해 보고 멈춘다 — plan·run 컨테이너 없음(합성 작업자와 같은 장을 쓰지 않는다)."""
    assert h.run(FAKE_SMI_USED="5000", GPU_BUSY_MAX="2") == Q.EXIT_HALTED
    assert h.state()["status"] == "gpu_busy" and h.state()["gpu_busy"] == 2 and h.runs("qc_plan_") == [] and h.runs("qc_run_") == []


def test_round_timeout_counts_failure_then_resumes(h):
    """라운드가 ROUND_TIMEOUT_SEC 를 넘으면 끊고(컨테이너 정지) 실패 1 로 센 뒤 같은 RUN_ID 로 이어서 한다. 성공하면 연속 실패가 0 으로."""
    h.scenario(runs=[{"sleep": 30}, {}], plans=[{"rc": 0, "n_planned": 10}, {"rc": 2}], left=0)
    assert h.run(ROUND_TIMEOUT_SEC="2") == Q.EXIT_OK
    assert [arg(a, "--run-id") for a in h.runs("qc_run_")] == ["100", "100"]
    assert any(e["event"] == "round_failed" and "시간 초과" in e["reason"] for e in h.events()) and h.state()["consecutive_failures"] == 0
    assert ["stop", "-t", "20", "qc_run_4242"] in h.docker()


def test_stuck_run_and_stall_guards(h):
    """run 이 rc 0 인데 진척 0·남은 발화 있음 → 실패로 센다(무한 재개 방지). 라운드가 새로 잰 발화(읽기 오류 제외)가 0 이면 멈춘다(stalled)."""
    stuck = {"status": "running", "measured_now": 0, "remaining": 5}
    h.scenario(runs=[stuck, stuck, {}])
    assert h.run(MAX_FAILS="2") == Q.EXIT_HALTED and h.state()["status"] == "failed" and len(h.runs("qc_run_")) == 2
    h2 = H(h.tmp / "b", h.mp)
    h2.scenario(runs=[{"n_measured": 10, "n_error": 10}])
    assert h2.run() == Q.EXIT_HALTED and h2.state()["status"] == "stalled" and len(h2.runs("qc_run_")) == 1


def test_plan_failure_with_work_left_is_a_failure_not_done(h):
    """plan rc 2 인데 dry-run 이 남은 발화를 세면(> 0) 끝이 아니라 실패다 — rc 2 를 「전수 끝」으로 읽지 않는다."""
    h.scenario(plans=[{"rc": 2}], left=5)
    assert h.run(MAX_FAILS="2") == Q.EXIT_HALTED and h.state()["status"] == "failed" and h.runs("qc_run_") == []


def test_probe_failure_counts_and_halts(h):
    """판정 기준 확인(probe)이 실패하면 라운드를 올리지 않고 실패로 센다."""
    h.scenario(probes=[{"rc": 1}])
    assert h.run(MAX_FAILS="2") == Q.EXIT_HALTED and h.runs("qc_plan_") == [] and h.state()["status"] == "failed"


# ---------------------------------------------------------------- 판정 기준 고정


def test_threshold_version_request_must_match_code(h):
    """THRESHOLD_VERSION=2 를 요청했는데 qc_eval 이 기록할 판(코드 기본)이 1 이면 시작하지 않는다(exit 2, plan 없음). 1 이면 진행(대조군)."""
    assert h.run(THRESHOLD_VERSION="2") == Q.EXIT_CONFIG
    assert h.state()["status"] == "pin_mismatch" and "THRESHOLD_VERSION=2" in h.state()["stop_reason"] and h.runs("qc_plan_") == []
    h2 = H(h.tmp / "b", h.mp)
    h2.scenario(plans=[{"rc": 0, "n_planned": 10}, {"rc": 2}], left=0)
    assert h2.run(THRESHOLD_VERSION="1") == Q.EXIT_OK and h2.state()["status"] == "done"


P2 = {"threshold_version": 1, "metrics_version": 1, "available": [1, 2], "thresholds_sha256": {"1": "aaa", "2": "bbb"}, "selectable": True, "retry_selectable": True,
      "adapter": {"name": "whisper-gpu", "version": "large-v3-gpu-1"}}


def test_threshold_version_is_passed_to_every_plan_when_qc_eval_can_select(h):
    """qc_eval 에 --threshold-version 이 있으면 THRESHOLD_VERSION=2 를 새 라운드 plan 과 「남은 발화 세기」 dry-run 에 모두 명시해 넘기고, pin 은 판 2·그 판 임계표."""
    h.scenario(probes=[P2])
    assert h.run(THRESHOLD_VERSION="2") == Q.EXIT_OK
    plans = h.runs("qc_plan_")
    assert len(plans) == 3 and all(arg(a, "--threshold-version") == "2" for a in plans)
    pin = json.loads((h.ev / "pin.json").read_text())
    assert pin["threshold_version"] == 2 and pin["thresholds_sha256"] == "bbb"
    retry = h.runs("qc_retry_")
    assert retry and all(arg(a, "--threshold-version") == "2" for a in retry)          # 재시도 dry-run 도 같은 판의 라운드만 읽는다
    assert "--threshold-version 2 --confirm" in json.loads((h.ev / "retry_dryrun_100.json").read_text())["confirm"]


def test_pinned_version_is_kept_without_env_and_recorded_version_is_checked(h):
    """THRESHOLD_VERSION 을 안 줘도 pin 의 판(2)을 계속 명시한다(코드 기본 1 로 섞이지 않게) · plan 이 다른 판을 기록하면(코드 결함 흉내) 멈춘다."""
    h.ev.mkdir(parents=True)
    (h.ev / "pin.json").write_text(json.dumps({"threshold_version": 2, "metrics_version": 1, "thresholds_sha256": "bbb", "arm": "base",
                                               "adapter": P2["adapter"], "measure": {"DTYPE": "", "HEAD_SEC": "", "MAX_NEW_TOKENS": "", "MODEL": ""}}))
    h.scenario(probes=[P2])
    assert h.run() == Q.EXIT_OK and all(arg(a, "--threshold-version") == "2" for a in h.runs("qc_plan_"))
    h2 = H(h.tmp / "b", h.mp)
    h2.scenario(probes=[P2], plans=[{"rc": 0, "n_planned": 10, "tv": 1}, {"rc": 2}], runs=[{"sleep": 30}])
    t0 = time.monotonic()
    assert h2.run(THRESHOLD_VERSION="2") == Q.EXIT_CONFIG and time.monotonic() - t0 < 20      # 그 라운드를 끝까지 재지 않고 바로 끊는다
    assert h2.state()["status"] == "pin_mismatch" and "임계판 1 ≠ 고정값 2" in h2.state()["stop_reason"]
    assert not h2.runs("qc_run_") or ["stop", "-t", "20", "qc_run_4242"] in h2.docker()


def test_resumed_run_with_other_version_is_refused(h):
    """이어 받은 run 이 다른 판으로 쟀다고 돌려주면(run JSON 의 threshold_version) 다음 라운드를 올리지 않는다."""
    h.scenario(probes=[P2], runs=[{"tv": 1}])
    h.write_state(rounds=[{"round": 1, "mode": "resume", "run_id": 2, "status": "running"}])
    assert h.run(THRESHOLD_VERSION="2") == Q.EXIT_CONFIG and "run 이 기록한 측정 임계판 1" in h.state()["stop_reason"]


def test_non_default_version_needs_selectable_qc_eval(h):
    """판 2 가 코드에 있어도 qc_eval 에 판 선택 인자가 없으면(selectable false) 시작하지 않는다 — 코드 기본만 기록되므로."""
    h.scenario(probes=[{**P2, "selectable": False}])
    assert h.run(THRESHOLD_VERSION="2") == Q.EXIT_CONFIG and "--threshold-version" in h.state()["stop_reason"] and h.runs("qc_plan_") == []


def test_pin_mismatch_on_measure_option_and_mid_chain_threshold_change(h):
    """같은 eval_version 의 고정값과 측정 옵션(DTYPE)이 다르면 거부 · 라운드 사이에 임계(thresholds_sha256)가 바뀌면 다음 라운드를 올리지 않는다."""
    h.ev.mkdir(parents=True)
    (h.ev / "pin.json").write_text(json.dumps({"threshold_version": 1, "metrics_version": 1, "thresholds_sha256": "aaa", "arm": "base",
                                               "adapter": {"name": "whisper-gpu", "version": "large-v3-gpu-1"},
                                               "measure": {"DTYPE": "float16", "HEAD_SEC": "", "MAX_NEW_TOKENS": "", "MODEL": ""}}))
    assert h.run() == Q.EXIT_CONFIG and "measure" in h.state()["stop_reason"]
    h2 = H(h.tmp / "b", h.mp)
    p1 = {"threshold_version": 1, "metrics_version": 1, "available": [1, 2], "thresholds_sha256": "aaa", "adapter": {"name": "whisper-gpu", "version": "v"}}
    h2.scenario(probes=[p1, {**p1, "thresholds_sha256": "bbb"}])
    assert h2.run() == Q.EXIT_CONFIG
    assert len(h2.runs("qc_run_")) == 1 and h2.state()["status"] == "pin_mismatch" and "thresholds_sha256" in h2.state()["stop_reason"]


def test_code_change_is_recorded_and_notified_once(h):
    """측정 관련 파일 해시가 라운드 사이에 바뀌면 감사 기록·알림 한 번(고정값이 같으면 계속)."""
    seq = iter([{"a": "1"}, {"a": "2"}, {"a": "2"}, {"a": "2"}])
    h.mp.setattr(Q, "code_digest", lambda root: next(seq))
    h.scenario(plans=[{"rc": 0, "n_planned": 10}, {"rc": 0, "n_planned": 10}, {"rc": 2}], left=0)
    assert h.run() == Q.EXIT_OK
    assert h.kinds().count("code_changed") == 1


# ---------------------------------------------------------------- TERM


def _term_when(h: H, pred, extra_before=None) -> threading.Thread:
    """pred 가 참이 되면 이 프로세스에 SIGTERM — 체인의 처리기가 걸려 있을 때만(아니면 pytest 전체가 죽는다. 그때는 보내지 않고 시험의 단언이 실패하게 둔다)."""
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


def test_term_interrupts_round_keeps_successor_and_next_job_resumes(h):
    """시간 상한 TERM: 라운드 스크립트에 TERM 을 넘겨 run 컨테이너를 멈추고(docker stop) exit 143. 실패로 세지 않고 후속 job 을 남긴다.
    후속 job(새 id)이 시작하면 같은 RUN_ID 로 이어서 한다(새 plan 없음)."""
    h.scenario(runs=[{"sleep": 30}, {}], plans=[{"rc": 0, "n_planned": 10}, {"rc": 2}], left=0)
    t = _term_when(h, lambda: bool(h.runs("qc_run_")))
    assert h.run() == Q.EXIT_TERM
    t.join(5)
    st = h.state()
    assert st["status"] == "interrupted" and st["consecutive_failures"] == 0 and st["rounds"][0]["run_id"] == 100 and h.scancels() == []
    assert ["stop", "-t", "20", "qc_run_4242"] in h.docker()
    assert h.run(SLURM_JOB_ID="9001") == Q.EXIT_OK
    assert [arg(a, "--run-id") for a in h.runs("qc_run_")] == ["100", "100"] and len([a for a in h.runs("qc_plan_") if "--dry-run" not in a]) == 2


def test_term_with_stop_marker_stops_and_cancels_successor(h):
    """`stop --now`(마커 + scancel)의 TERM: 마커가 있으면 정지로 끝내고 대기 중 후속 job 을 취소한다."""
    h.scenario(runs=[{"sleep": 30}])
    h.ev.mkdir(parents=True)
    t = _term_when(h, lambda: bool(h.runs("qc_run_")), extra_before=lambda: (h.ev / "STOP").write_text("x"))
    assert h.run() == Q.EXIT_TERM
    t.join(5)
    assert h.state()["status"] == "stopped" and h.scancels() == ["9001"]


def test_chain_sbatch_execs_controller_and_header(h, tmp_path):
    """qc_chain.sbatch: 머리 cpus 6 · gpu 1 · TERM@120 · exec python3 run(설정 오류면 2 — 제어기의 종료 코드가 그대로)."""
    text = CHAIN_SBATCH.read_text(encoding="utf-8")
    assert "#SBATCH --cpus-per-task=6" in text and "#SBATCH --gres=gpu:1" in text and "#SBATCH --signal=B:TERM@120" in text
    assert 'exec python3 -u "$PROJECT/src/scripts/qc_chain.py" run' in text
    env = {k: v for k, v in os.environ.items() if k not in ("EVAL_VERSION",)}
    r = subprocess.run(["bash", str(CHAIN_SBATCH)], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and "EVAL_VERSION" in r.stdout


def test_chain_as_subprocess_handles_real_sigterm(h, tmp_path):
    """제어기를 실제 프로세스로(python3 qc_chain.py run) 띄워 SIGTERM 을 보내면 143 으로 끝나고 run 컨테이너 정지를 부른다."""
    h.scenario(runs=[{"sleep": 30}])
    p = subprocess.Popen([sys.executable, str(PROJECT / "src" / "scripts" / "qc_chain.py"), "run"], env=dict(os.environ),
                         stdout=(tmp_path / "o.txt").open("w"), stderr=subprocess.STDOUT, start_new_session=True)
    try:
        for _ in range(200):
            if h.runs("qc_run_"):
                break
            time.sleep(0.05)
        time.sleep(0.5)
        p.send_signal(signal.SIGTERM)
        p.wait(timeout=30)
    finally:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    assert p.returncode == 143 and ["stop", "-t", "20", "qc_run_4242"] in h.docker() and h.state()["status"] == "interrupted"


# ---------------------------------------------------------------- 후속 job·재시작


def test_successor_submit_failure_warns_and_continues(h):
    """후속 job 제출이 실패하면 기록·알림만 하고 라운드는 계속 돈다."""
    h.scenario(plans=[{"rc": 0, "n_planned": 10}, {"rc": 2}], left=0)
    assert h.run(FAKE_SBATCH_RC="1") == Q.EXIT_OK and "successor_submit_failed" in h.kinds() and h.state()["status"] == "done"


def test_leftover_successor_exits_and_human_restart_resets(h):
    """앞 job 이 체인을 끝낸 뒤 남은 후속 job(나)은 아무것도 안 하고 끝난다. 사람이 새로 제출한 job 은 연속 실패를 0 으로 되돌리고 이어서 한다."""
    h.write_state(status="failed", owner_job="4000", successor_job="4242", consecutive_failures=3, rounds=[{"round": 1, "run_id": 100, "status": "running"}])
    assert h.run() == Q.EXIT_OK and h.docker() == [] and "nothing_to_do" in h.kinds()
    h.scenario(plans=[{"rc": 2}], left=0)
    assert h.run(SLURM_JOB_ID="5555") == Q.EXIT_OK
    assert "restart" in h.kinds() and [arg(a, "--run-id") for a in h.runs("qc_run_")] == ["100"] and h.state()["status"] == "done"


@pytest.mark.parametrize("env", [{"EVAL_VERSION": "bad/name"}, {"SHARD": ""}, {"SPEAKERS_FILE": "/nope/x.txt"}, {"THRESHOLD_VERSION": "x"},
                                 {"RETRY_KINDS": "tail,foo"}, {"N_PER_SPEAKER": "0"}, {"RESUME_RUN_ID": "1a"}, {"RETRY_DB_PREFIX": "bad"}])
def test_config_errors_exit_2_without_side_effects(h, env):
    """설정 오류는 exit 2 — 컨테이너·제출·상태 파일 없음."""
    assert h.run(**env) == Q.EXIT_CONFIG and h.docker() == [] and h.sbatch() == [] and not (h.ev / "s0.state.json").exists()


# ---------------------------------------------------------------- 재시도 dry-run·알림


def test_retry_dryrun_failure_and_missing_secrets_do_not_stop_chain(h):
    """재시도 dry-run 이 rc 4(예: qc 표 읽기 권한 없음)여도, 계정 키가 loopback 이어도 기록만 하고 체인은 계속한다."""
    h.scenario(retry=[{"rc": 4, "out": {"blockers": ["qc 표 읽기 권한 없음"]}}], plans=[{"rc": 0, "n_planned": 10}, {"rc": 2}], left=0)
    assert h.run() == Q.EXIT_OK
    rec = json.loads((h.ev / "retry_dryrun_100.json").read_text())
    assert rec["rc"] == 4 and all("rouser" not in x for x in rec["stderr_tail"]) and any("***" in x for x in rec["stderr_tail"])
    assert any(e["event"] == "notify" and "재시도 dry-run 실패(rc=4)" in e["lines"][0] for e in h.events())
    h2 = H(h.tmp / "b", h.mp)
    h2.envf.write_text(h2.envf.read_text().replace("DB_HOST=apphost", "DB_HOST=localhost"))
    h2.scenario(plans=[{"rc": 0, "n_planned": 10}, {"rc": 2}], left=0)
    assert h2.run(RETRY_DB_PREFIX="DB_") == Q.EXIT_OK and h2.runs("qc_retry_") == []
    assert "loopback" in json.loads((h2.ev / "retry_dryrun_100.json").read_text())["error"]


def test_retry_dryrun_hang_is_cut_and_chain_continues(h):
    """재시도 dry-run 이 RETRY_TIMEOUT_SEC 를 넘으면 끊고(컨테이너 rm -f) 기록만 — 다음 라운드로 간다."""
    h.scenario(retry=[{"rc": 0, "sleep": 30, "out": {}}], plans=[{"rc": 0, "n_planned": 10}, {"rc": 2}], left=0)
    t0 = time.monotonic()
    assert h.run(RETRY_TIMEOUT_SEC="1") == Q.EXIT_OK and time.monotonic() - t0 < 25
    rec = json.loads((h.ev / "retry_dryrun_100.json").read_text())
    assert rec["rc"] is None and "시간 초과" in rec["error"] and ["rm", "-f", "qc_retry_4242"] in h.docker()
    assert list((h.tmp / "tmp").iterdir()) == []


def test_round_script_ignoring_term_is_killed_and_containers_removed(h):
    """라운드 스크립트가 TERM 을 무시하면 TERM_GRACE_SEC 뒤 KILL 하고 컨테이너 이름(qc_plan_·qc_run_<job>)을 rm -f 한다 — 실패로 센다."""
    bad = h.tmp / "stubborn.sh"
    bad.write_text("#!/bin/bash\ntrap '' TERM\nwhile :; do sleep 0.2; done\n")
    assert h.run(ROUND_SCRIPT=str(bad), ROUND_TIMEOUT_SEC="1", TERM_GRACE_SEC="1", MAX_FAILS="1") == Q.EXIT_HALTED
    assert ["rm", "-f", "qc_plan_4242", "qc_run_4242"] in h.docker() and "시간 초과" in h.state()["stop_reason"]


def test_failure_cap_reached_at_start_halts_before_any_container(h):
    """앞 job 들이 연달아 비정상 종료해 이번 시작에서 한도에 닿으면 컨테이너 없이 멈춘다(크래시 루프 방지)."""
    h.write_state(status="running", owner_job="4000", consecutive_failures=2, successor_job="9001")
    h.scenario(jobs={"4000": "GONE", "9001": "PENDING"})
    assert h.run(MAX_FAILS="3") == Q.EXIT_HALTED
    assert [a for a in h.docker() if a[0] == "run"] == [] and h.sbatch() == [] and h.state()["status"] == "failed" and h.scancels() == ["9001"]
    assert h.docker() == [["rm", "-f", "qc_plan_4000", "qc_run_4000", "qc_retry_4000", "qc_chain_probe_4000"]]


class _Hook(http.server.BaseHTTPRequestHandler):
    posts: list = []

    def do_POST(self) -> None:  # noqa: N802
        n = int(self.headers.get("Content-Length", 0))
        _Hook.posts.append((self.path, json.loads(self.rfile.read(n))))
        self.send_response(200)
        self.end_headers()

    def log_message(self, *a) -> None:
        pass


def test_teams_one_line_per_round_without_exposing_url(h, capsys):
    """라운드마다 한 줄(측정 수·재시도 dry-run 건수·「확정은 사람 승인 후」) + 끝 알림. 웹훅 주소(서명 포함)는 출력·기록에 나오지 않는다."""
    srv = http.server.HTTPServer(("127.0.0.1", 0), _Hook)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    _Hook.posts = []
    try:
        h.envf.write_text(h.envf.read_text() + f"TEAMS_WEBHOOK_URL=http://127.0.0.1:{srv.server_port}/hook?sig=SECRETSIG\n")
        h.scenario(plans=[{"rc": 0, "n_planned": 10}, {"rc": 2}], left=0)
        assert h.run(NOTIFY_TEAMS="1") == Q.EXIT_OK
    finally:
        srv.shutdown()
    texts = [p[1]["text"] for p in _Hook.posts]
    assert len(texts) == 2 and "라운드 1 끝(run 100)" in texts[0] and "재시도 dry-run 대상 3건" in texts[0] and "사람 승인 후" in texts[0]
    assert "done" in texts[1]
    assert "SECRETSIG" not in capsys.readouterr().out + (h.ev / "s0.events.jsonl").read_text()


def test_notify_failure_is_recorded_not_raised(h, monkeypatch):
    """웹훅에 닿지 않으면 3번 시도 뒤 기록만(예외 종류만 — 주소 없음)."""
    h.envf.write_text(h.envf.read_text() + "TEAMS_WEBHOOK_URL=http://127.0.0.1:9/hook?sig=SECRETSIG\n")
    monkeypatch.setattr(Q.time, "sleep", lambda s: None)
    h.mp.setenv("NOTIFY_TEAMS", "1")
    ch = Q.Chain(Q.Cfg.from_env(os.environ))
    ch.notify("t", ["l"])
    ev = h.events()[-1]
    assert ev["event"] == "notify" and ev["sent"] is False and ev["why"].startswith("URLError") and "SECRETSIG" not in json.dumps(ev)
    h.envf.write_text(h.envf.read_text().replace("TEAMS_WEBHOOK_URL", "X"))
    ch.notify("t", ["l"])
    assert h.events()[-1]["why"] == "TEAMS_WEBHOOK_URL 없음"


# ---------------------------------------------------------------- status · stop


def test_status_one_line_per_shard_and_totals(h, capsys):
    """상태 파일만으로 shard 한 줄(라운드·run 진행률·속도·라운드 ETA·전수 %·전수 ETA) + 합계. --json 은 같은 값."""
    h.write_state(status="running", owner_job="4242", successor_job="9001", consecutive_failures=1, updated_at="2026-11-05 20:00:00",
                  rounds=[{"round": 1, "run_id": 2, "status": "done", "n_measured": 1000, "n_error": 0, "rate": 10.0},
                          {"round": 2, "run_id": 8, "status": "running", "population": 10000, "pool_before": 9000, "n_planned": 1000}],
                  progress={"run_id": 8, "done": 500, "total": 1000, "rate": 10.0})
    h.scenario(jobs={"4242": "RUNNING", "9001": "PENDING"})
    assert Q.main(["status", "--chain-dir", str(h.tmp / "chain")]) == 0
    out = capsys.readouterr().out.splitlines()
    line = out[0]
    assert line.startswith("t1/s0 running") and "job 4242(RUNNING) 후속 9001(PENDING)" in line and "라운드 2(끝 1)" in line
    assert "run 8 500/1,000 50.0% 10.0/s 남은 0.0h" in line and "전수 15.0% (1,500/10,000*)" in line and "연속 실패 1" in line
    assert out[1].startswith("t1 합계: shard 1 (running 1) · 전수 15.0%") and "가장 늦은 shard 남은 ≈0.2h" in out[1]
    assert Q.main(["status", "--chain-dir", str(h.tmp / "chain"), "--json", "--no-squeue"]) == 0
    row = json.loads(capsys.readouterr().out)[0]
    assert row["pct"] == 15.0 and row["eta_sec"] == 850.0 and row["job_state"] == ""
    assert Q.main(["status", "--chain-dir", str(h.tmp / "nothing")]) == 0 and "체인 상태 없음" in capsys.readouterr().out


def test_status_done_round_and_terminal_reason(h, capsys):
    """끝난 체인: 라운드 진행은 측정 수, 사유가 줄 끝에."""
    h.write_state(status="done", owner_job="4242", stop_reason="전수 끝",
                  rounds=[{"round": 1, "run_id": 2, "status": "done", "n_measured": 1000, "n_error": 10, "n_planned": 1000, "population": 1000, "pool_before": 1000}])
    assert Q.main(["status", "--chain-dir", str(h.tmp / "chain"), "--no-squeue"]) == 0
    line = capsys.readouterr().out.splitlines()[0]
    assert "run 2 1,000/1,000 100.0%" in line and "전수 99.0%" in line and line.endswith("사유: 전수 끝")


def test_stop_command_marker_and_now(h, capsys):
    """stop: 마커를 만들고, --now 면 대기 중 후속 job → 도는 job 순으로 scancel."""
    h.write_state(status="running", owner_job="4242", successor_job="9001")
    h.scenario(jobs={"4242": "RUNNING", "9001": "PENDING"})
    assert Q.main(["stop", "--eval-version", "t1", "--shard", "s0", "--chain-dir", str(h.tmp / "chain"), "--now"]) == 0
    assert (h.ev / "STOP.s0").exists() and h.scancels() == ["9001", "4242"]
    assert Q.main(["stop", "--eval-version", "t1", "--chain-dir", str(h.tmp / "chain")]) == 0 and (h.ev / "STOP").exists()
    assert Q.main(["stop", "--eval-version", "../x", "--chain-dir", str(h.tmp / "chain")]) == Q.EXIT_CONFIG


def test_job_state_retries_then_unknown_counts_as_alive(h, monkeypatch):
    """squeue 가 계속 실패하면 'UNKNOWN'(살아 있는 것으로 — 이중 실행 방지). 끝난 job(Invalid job id)은 ''."""
    monkeypatch.setattr(Q.time, "sleep", lambda s: None)
    (h.tmp / "fakebin" / "squeue").write_text("#!/bin/bash\necho boom >&2\nexit 1\n")
    assert Q.job_state("1") == "UNKNOWN" and "UNKNOWN" in Q.ALIVE and Q.job_state(None) == ""


def test_helpers_census_secrets_redact(h, tmp_path):
    """speakers.tsv 합 · 계정 키 부족 · 가리기."""
    p = tmp_path / "s.tsv"
    p.write_text("speaker_id\tpopulation\tpool\tplanned\nA\t10\t8\t2\nbad\nB\t5\t5\t1\n")
    assert Q.read_census(p) == {"population": 15, "pool": 13, "planned": 3, "speakers": 2} and Q.read_census(tmp_path / "none") is None
    e = tmp_path / "e"
    e.write_text("X_HOST=h\nX_PORT=1\n")
    with pytest.raises(Q.ChainError, match="값 있는 키 2개"):
        Q.db_secrets(e, "X_")
    assert Q.redact("user=bob pw=s3cr3t", {"DB_USER": "bob", "DB_PASSWORD": "s3cr3t"}) == "user=*** pw=***"
    assert Q.last_json("x\n{bad\n{\"a\": 1}\n") == {"a": 1} and Q.last_json("[1]\n") is None


# ---------------------------------------------------------------- qc_eval_gpu.sbatch — RUN_CPUS (v1.42 변경) 동작 보존


def _round(h: H, **env: str) -> subprocess.CompletedProcess:
    e = {k: v for k, v in os.environ.items() if k not in ("SLURM_CPUS_PER_TASK", "RUN_CPUS", "EVAL_VERSION")}
    e.update(RUN_ID="5", **env)
    return subprocess.run(["bash", str(ROUND)], env=e, capture_output=True, text=True, timeout=60, cwd=h.tmp)


@pytest.mark.parametrize("env,cpus", [({}, "8"), ({"SLURM_CPUS_PER_TASK": "8"}, "8"), ({"SLURM_CPUS_PER_TASK": "6"}, "6"),
                                      ({"SLURM_CPUS_PER_TASK": "6", "RUN_CPUS": "4"}, "4")])
def test_round_script_run_cpus_follows_allocation(h, env, cpus):
    """run 컨테이너 --cpus: Slurm 밖·머리 8 그대로면 종전과 같은 8(동작 보존) · --cpus-per-task=6 이면 6 · RUN_CPUS 가 이긴다. plan 컨테이너는 그대로 2."""
    r = _round(h, **env)
    assert r.returncode == 0, r.stdout + r.stderr
    runs = h.runs("qc_run_")
    assert len(runs) == 1 and f"--cpus={cpus}" in runs[0] and sum(a.startswith("--cpus") for a in runs[0]) == 1 and f"cpus={cpus}" in r.stdout


@pytest.mark.parametrize("bad", ["0", "abc", "6x"])
def test_round_script_bad_run_cpus_exit_2_without_containers(h, bad):
    """RUN_CPUS 가 1 이상의 정수가 아니면 exit 2, 컨테이너 없음."""
    r = _round(h, RUN_CPUS=bad)
    assert r.returncode == 2 and "RUN_CPUS" in r.stdout and h.docker() == []


@pytest.mark.parametrize("tv,expect", [(None, None), ("2", "2")])
def test_round_script_passes_threshold_version_only_when_set(h, tv, expect):
    """qc_eval_gpu.sbatch: THRESHOLD_VERSION 을 주면 plan 에 --threshold-version, 안 주면 넘기지 않는다(종전과 같음)."""
    e = {k: v for k, v in os.environ.items() if k not in ("RUN_ID", "THRESHOLD_VERSION")}
    if tv:
        e["THRESHOLD_VERSION"] = tv
    r = subprocess.run(["bash", str(ROUND)], env={**e, "EVAL_VERSION": "t1"}, capture_output=True, text=True, timeout=60, cwd=h.tmp)
    assert r.returncode == 0, r.stdout + r.stderr
    assert arg(h.runs("qc_plan_")[0], "--threshold-version") == expect


def test_round_script_plan_container_cpus_unchanged(h):
    """EVAL_VERSION(plan + run)에서 plan 컨테이너는 종전 그대로 --cpus=2 --memory=8g."""
    e = {k: v for k, v in os.environ.items() if k not in ("RUN_ID",)}
    r = subprocess.run(["bash", str(ROUND)], env={**e, "EVAL_VERSION": "t1"}, capture_output=True, text=True, timeout=60, cwd=h.tmp)
    assert r.returncode == 0, r.stdout + r.stderr
    plan = h.runs("qc_plan_")[0]
    assert "--cpus=2" in plan and "--memory=8g" in plan


@pytest.mark.parametrize("given", [False, True])
def test_round_script_utt_ids_file_only_when_set_and_mounted_read_only(h, given):
    """UTT_IDS_FILE(v1.47): 주면 plan 에 --utt-ids-file 을 넘기고 `--n-per-speaker` 는 넘기지 않으며(표집 옵션과 상호 배타) 그 파일 하나만 같은 경로로 읽기 전용 마운트 ·
    안 주면 종전 그대로(--n-per-speaker 20 · --utt-ids-file 없음 · 그 마운트 없음)."""
    f = h.tmp / "ids.txt"
    f.write_text("1\n2\n", encoding="utf-8")
    sampling = ("SPEAKERS_FILE", "SEED", "ORDER", "BUDGET", "LIMIT_SPEAKERS", "RISK_SPEAKERS_FILE", "RISK_FROM_RUN", "RISK_MAX_PER_SPEAKER", "RISK_ALL")
    # 발화 지정 경로는 표집 변수가 하나도 없는 환경에서 돌린다 — 하니스 기본 환경의 SPEAKERS_FILE 이 남으면 실제 qc_eval 이 exit 2 로 거부할 조합을 정상 경로로 고정하게 된다(QEU-03)
    e = {k: v for k, v in os.environ.items() if k not in ("RUN_ID", "UTT_IDS_FILE", "N_PER_SPEAKER") and not (given and k in sampling)}
    if given:
        e["UTT_IDS_FILE"] = str(f)
    r = subprocess.run(["bash", str(ROUND)], env={**e, "EVAL_VERSION": "t1", "ARM": "confirm"}, capture_output=True, text=True, timeout=60, cwd=h.tmp)
    assert r.returncode == 0, r.stdout + r.stderr
    plan = h.runs("qc_plan_")[0]
    assert (arg(plan, "--utt-ids-file"), arg(plan, "--n-per-speaker"), f"{f}:{f}:ro" in plan) == ((str(f), None, True) if given else (None, "20", False))
    assert arg(plan, "--arm") == "confirm"
    if given:
        assert not any(a in plan for a in ("--speakers-file", "--seed", "--order", "--budget", "--limit-speakers", "--risk-speakers-file", "--risk-all"))
    else:
        assert arg(plan, "--speakers-file") == str(h.spk)                                  # 대조군: 종전 경로는 표집 옵션을 그대로 넘긴다


@pytest.mark.parametrize("env", [{"RUN_ID": "5"}, {"N_PER_SPEAKER": "20"}, {"UTT_IDS_FILE": "relative.txt"}, {"UTT_IDS_FILE": "/no/such/ids.txt"}])
def test_round_script_utt_ids_file_bad_combinations_exit_2_without_containers(h, env):
    """UTT_IDS_FILE 은 RUN_ID(이어서)·N_PER_SPEAKER(표집 옵션)와 함께 줄 수 없고, 상대경로·없는 파일이면 exit 2 — 컨테이너를 띄우지 않는다."""
    f = h.tmp / "ids.txt"
    f.write_text("1\n", encoding="utf-8")
    e = {k: v for k, v in os.environ.items() if k not in ("RUN_ID", "UTT_IDS_FILE", "N_PER_SPEAKER", "EVAL_VERSION")}
    e.update({"UTT_IDS_FILE": str(f), "EVAL_VERSION": "t1", **env})
    if "RUN_ID" in env:
        e.pop("EVAL_VERSION")
    r = subprocess.run(["bash", str(ROUND)], env=e, capture_output=True, text=True, timeout=60, cwd=h.tmp)
    assert r.returncode == 2 and "UTT_IDS_FILE" in r.stdout and h.runs("qc_") == []   # 컨테이너 실행(run) 없음 — 이미지 존재 확인(inspect)은 있을 수 있다
