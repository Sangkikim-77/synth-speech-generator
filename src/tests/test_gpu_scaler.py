'유동 GPU 조정기(`scripts/gpu_scaler.py`)'

from __future__ import annotations

import json
import os
import shlex
import subprocess
from pathlib import Path

import pytest

from scripts import gpu_scaler as G
from scripts.gpu_scaler import Decision, Job, Obs, Params, Paths, View
from tests.conftest import PROJECT

ME = G.whoami()
NODE = "gpu-node"
SECRET = "s3cr3t-pw-xyz"


def J(jid: int | str, name: str, state: str = "RUNNING", node: str = NODE, dep: str = "(null)", user: str = ME, start: str = "2026-11-24T10:00:00") -> Job:
    """squeue 한 줄과 같은 Job."""
    return Job(str(jid), state, "" if state == "PENDING" else node, node, dep, user, "Dependency" if state == "PENDING" else "None",
               "N/A" if state == "PENDING" else start, name)


def line(j: Job) -> str:
    """Job → squeue 출력 줄(SQUEUE_FMT 순서)."""
    return "|".join([j.id, j.state, j.nodes, j.req, j.dep, j.user, j.reason, j.start, j.name])


def chains() -> list[Job]:
    """전수검사 체인 6 + 각 체인의 afterany 후속"""

    run = [J(182412 + i, f"qc-chain-s{i}", start="2026-11-05T18:37:55") for i in range(6)]
    return run + [J(182420 + i, f"qc-chain-s{i}", "PENDING", dep=f"afterany:{182412 + i}(unfulfilled)") for i in range(6)]


def others() -> list[Job]:
    """손대면 안 되는 것 — 다른 노드의 내 학습 job · 같은 노드의 남의 job."""
    return [J(400001, "training-a", node="node[03-04]"), J(400002, "training-b", node="node[01-02]"),
            J(777001, "synth-worker", user="someone-else")]


BASE, EXTRA, RETEST, SUCC = "500001", "500002", "300100", "300101"


def world_synth2() -> list[Job]:
    """예시: 체인 6 + 합성 2(기본 500001 · 유동 500002)."""
    return chains() + others() + [J(BASE, "synth-worker", start="2026-11-24T07:29:12"), J(EXTRA, "synth-worker", start="2026-11-24T18:06:08")]


def world_retest() -> list[Job]:
    """체인 6 + 기본 합성 1 + 재검사 1(+ 그 afterany 후속)."""
    return chains() + others() + [J(BASE, "synth-worker", start="2026-11-24T07:29:12"), J(RETEST, "qc-retest", start="2026-11-24T12:00:00"),
                                  J(SUCC, "qc-retest", "PENDING", dep=f"afterany:{RETEST}(unfulfilled)")]


def world_empty() -> list[Job]:
    """체인 6 + 기본 합성 1 — 유동 칸이 빔."""
    return chains() + others() + [J(BASE, "synth-worker", start="2026-11-24T07:29:12")]


def view(jobs: list[Job], draining: set[str] = frozenset()) -> View:
    """내 job 만(사용자 재확인 후) 분류."""
    return G.classify(G.parse_squeue("\n".join(line(j) for j in jobs), ME), NODE, set(draining))


def obs(jobs: list[Job], demand: int = 0, pending: int = 100, **kw) -> Obs:
    """관측 — 재검사 대상은 waiting 에 싣는다(requested·queued 는 따로 시험)."""
    rs = kw.pop("retest_state", {"status": "running", "owner_job": RETEST, "round": None, "successor_job": SUCC})
    return Obs(view(jobs, kw.pop("draining", set())), retest_waiting=demand, pending_batches=pending, retest_state=rs, **kw)


# ---------------------------------------------------------------- squeue → 역할


def test_parse_and_classify_todays_snapshot():
    """오늘 모양: 체인 6(후속 PENDING 6 은 자리 아님) · 합성 2 → 유동 칸 = synth. 다른 노드의 학습 job · 남의 job 은 보지 않는다."""
    v = view(world_synth2())
    assert [j.id for j in v.chains] == [str(182412 + i) for i in range(6)]
    assert [j.id for j in v.synth] == [BASE, EXTRA] and not v.retest and not v.successors and not v.retest_pending and not v.odd
    assert G.flex_role(v) == "synth" and G.youngest(v.synth).id == EXTRA
    assert "777001" not in json.dumps(v.ids()) and "400001" not in json.dumps(v.ids())


def test_parse_drops_other_users_and_bad_lines_and_keeps_pipes_in_name():
    """-u 를 믿지 않고 사용자를 다시 본다 · 형식이 깨진 줄·배열 job id 는 버린다 · 이름에 | 가 있어도 마지막 칸이라 깨지지 않는다."""
    text = "\n".join([line(J(1, "synth-worker", user="other")), "garbage", "12_3|RUNNING|n|n|(null)|" + ME + "|None|N/A|x", line(J(2, "a|b"))])
    got = G.parse_squeue(text, ME)
    assert [(j.id, j.name) for j in got] == [("2", "a|b")]


def test_classify_successor_pending_draining_and_odd():
    """재검사 후속(afterany:<도는 재검사>)은 successors · 합성 뒤 교대 대기 재검사는 retest_pending · 정지 마커 있는 합성은 draining · COMPLETING 은 odd."""
    jobs = world_retest() + [J(400, "qc-retest", "PENDING", dep=f"afterany:{BASE}(unfulfilled)"), J(401, "synth-worker", "COMPLETING")]
    v = view(jobs, draining={BASE})
    assert [j.id for j in v.successors] == [SUCC] and [j.id for j in v.retest_pending] == ["400"]
    assert [j.id for j in v.draining] == [BASE] and not v.synth and [j.id for j in v.odd] == ["401"]
    assert G.dep_ids("afterany:182412(unfulfilled),afterok:5") == {"182412", "5"} and G.dep_ids("(null)") == set()


# ---------------------------------------------------------------- 결정표


P = Params(node=NODE, min_interval_sec=1200, release_cycles=3)
NOW = 1_800_000_000.0


@pytest.mark.parametrize("world, demand, streak, pending, extra, action, want", [
    # 유동 = 추가 합성
    (world_synth2, 1, 0, 100, {}, "to_retest", "retest"),                             # (b) 대상 ≥ 1 → 재검사 되살림 + 추가 합성 정지
    (world_synth2, 1, 0, 100, {"src_dirty": True}, "hold", None),                     # src 미커밋 → 제출 대신 경고(합성은 그대로)
    (world_synth2, 0, 9, 100, {}, "hold", "synth"),                                   # 이미 synth
    # 유동 = 빔
    (world_empty, 1, 0, 100, {}, "fill_retest", "retest"),
    (world_empty, 1, 0, 100, {"src_dirty": True}, "fill_synth", "synth"),             # 재검사를 못 띄우면 빈 칸은 합성으로
    (world_empty, 1, 0, 0, {"src_dirty": True}, "hold", None),                        # …합성 대기도 없으면 그대로
    (world_empty, 0, 3, 100, {}, "fill_synth", "synth"),                              # 0 이 N 주기 연속 + 합성 대기
    (world_empty, 0, 2, 100, {}, "hold", None),                                       # 아직 N 주기 안 됨
    (world_empty, 0, 3, 0, {}, "hold", None),                                         # (c) 합성 대기 없음 → 추가 합성 안 만듦
    # 유동 = 재검사
    (world_retest, 0, 3, 100, {}, "to_synth", "synth"),                               # (b) 0 이 N 주기 + 합성 대기 → 합성으로
    (world_retest, 0, 2, 100, {}, "hold", None),                                      # 히스테리시스
    (world_retest, 0, 3, 0, {}, "hold", None),                                        # (c)
    (world_retest, 7, 0, 100, {}, "hold", "retest"),
    (world_retest, 7, 0, 100, {"src_dirty": True}, "hold", "retest"),                 # 도는 재검사는 src 상태와 무관하게 둔다(검사는 시작 때만)
])
def test_decision_table(world, demand, streak, pending, extra, action, want):
    """결정표(규칙 a·b·c + 재검사를 띄울 수 없을 때)."""
    d = G.decide(obs(world(), demand, pending, **extra), {"zero_streak": streak}, P, NOW)
    assert (d.action, d.want) == (action, want), d.reason
    if extra.get("src_dirty") and demand and want != "retest":
        assert any("exit 4" in w for w in d.warnings)


def test_to_retest_steps_submit_after_youngest_then_graceful_stop_never_base():
    """합성 → 재검사: 막내(500002)의 afterany 로 재검사를 먼저 내고 그 막내를 graceful 정지. 기본(가장 오래된) 합성 job 은 어떤 경우에도 정지 대상이 아니다."""
    d = G.decide(obs(world_synth2(), 1), {}, P, NOW)
    assert d.steps == [{"kind": "submit_retest", "dep": EXTRA}, {"kind": "graceful_stop", "job": EXTRA}]
    three = world_synth2() + [J(213999, "synth-worker", start="2026-11-24T18:10:00")]
    d3 = G.decide(obs(three, 1), {}, P, NOW)
    assert d3.steps[-1] == {"kind": "graceful_stop", "job": "213999"} and all(s.get("job") != BASE for s in d3.steps)


def test_to_synth_steps_cancel_successor_first_then_stop_marker_then_afterany_synth():
    """재검사 → 합성: 후속 취소 → 조정기 STOP → afterany:<재검사> 합성. 돌고 있는 재검사에는 scancel 단계가 없다."""
    d = G.decide(obs(world_retest(), 0), {"zero_streak": 5}, P, NOW)
    assert [s["kind"] for s in d.steps] == ["cancel_pending", "retest_stop", "submit_synth"]
    assert d.steps[0]["job"] == SUCC and d.steps[1]["job"] == RETEST and d.steps[2]["dep"] == RETEST
    assert all(not (s["kind"] == "cancel_pending" and s["job"] == RETEST) for s in d.steps)


def test_to_synth_waits_for_open_round_and_state_mismatch():
    """열린 라운드가 있으면 끝날 때까지 기다린다 · 상태 파일 소유 job 이 도는 job 과 다르면 기다린다."""
    o = obs(world_retest(), 0, retest_state={"status": "running", "owner_job": RETEST, "round": {"run_id": 9}})
    assert G.decide(o, {"zero_streak": 5}, P, NOW).action == "wait"
    o = obs(world_retest(), 0, retest_state={"status": "running", "owner_job": "999"})
    assert G.decide(o, {"zero_streak": 5}, P, NOW).action == "wait"


def test_requested_and_queued_count_as_retest_demand():
    """재검사 대상 = requested + queued + 재합성 끝·미측정 — 셋 중 하나만 있어도 대상이다."""
    for kw in ({"retest_requested": 1}, {"retest_queued": 2}):
        o = Obs(view(world_synth2()), pending_batches=10, **kw)
        assert o.demand == sum(kw.values()) and G.decide(o, {}, P, NOW).action == "to_retest"


def test_threshold_band_is_hysteresis():
    """임계 10: 대상 5 는 되살리지도(합성 유지) 끝내지도(재검사 유지) 않는다."""
    p = Params(node=NODE, threshold=10)
    assert G.decide(obs(world_synth2(), 5), {}, p, NOW).action == "hold"
    assert G.decide(obs(world_retest(), 5), {"zero_streak": 0}, p, NOW).action == "hold"
    assert G.decide(obs(world_synth2(), 10), {}, p, NOW).action == "to_retest"


@pytest.mark.parametrize("kw, word", [({"retest_halt": True}, "HALT"), ({"retest_stop": "human"}, "STOP"), ({"retest_blocked": True}, "RETEST_BLOCKED")])
def test_retest_blockers(kw, word):
    """사람 STOP · HALT · RETEST_BLOCKED 면 재검사를 띄우지 않는다(합성 유지 + 경고)."""
    d = G.decide(obs(world_synth2(), 3, **kw), {}, P, NOW)
    assert d.action == "hold" and any(word in w for w in d.warnings)


def test_our_stop_marker_is_removed_before_revive():
    """조정기가 쓴 STOP 이 남아 있으면 되살리기 첫 단계가 그것을 지우는 것이다."""
    d = G.decide(obs(world_empty(), 1, retest_stop="ours"), {}, P, NOW)
    assert d.action == "fill_retest" and [s["kind"] for s in d.steps] == ["retest_unstop", "submit_retest"]


def test_min_interval_between_transitions():
    """마지막 전환 뒤 20분 안에는 바꾸지 않는다(wait) — 지나면 바꾼다."""
    o = obs(world_synth2(), 1)
    assert G.decide(o, {"last_transition_at": NOW - 600}, P, NOW).action == "wait"
    assert G.decide(o, {"last_transition_at": NOW - 1201}, P, NOW).action == "to_retest"


def test_min_interval_also_counts_human_made_changes():
    """test_gpu_scaler"""

    jobs = world_empty() + [J(214082, "qc-retest", start=G.now_str(NOW - 120).replace(" ", "T")), J(214089, "qc-retest", "PENDING", dep="afterany:214082(unfulfilled)")]
    o = obs(jobs, 0, retest_state={"status": "running", "owner_job": "214082", "round": None, "successor_job": "214089"})
    d = G.decide(o, {"zero_streak": 3}, P, NOW)
    assert d.action == "wait" and "최소 간격" in d.reason and not d.steps
    d = G.decide(o, {"zero_streak": 3}, P, NOW + 1200)
    assert d.action == "to_synth" and d.steps[0] == {"kind": "cancel_pending", "job": "214089", "why": "재검사 job 214082 의 afterany 후속"}


@pytest.mark.parametrize("jobs, kw, st", [
    (world_synth2() + [J(500, "synth-worker", "PENDING")], {}, {}),                                       # 합성 재제출 대기
    (world_empty() + [J(501, "qc-retest", "PENDING", dep=f"afterany:{EXTRA}(unfulfilled)")], {}, {}),      # 교대 대기
    (world_synth2(), {"draining": {EXTRA}}, {}),                                                           # 정지 중
    (world_synth2() + [J(502, "qc-retest", "COMPLETING")], {}, {}),                                         # 전이 중
    (world_retest(), {"retest_stop": "ours"}, {}),                                                         # 재검사가 조정기 STOP 으로 끝나는 중
    (world_synth2(), {}, {"inflight": {"kind": "to_retest"}}),
    (world_synth2() + [J(503, "qc-retest", start="2026-11-24T12:00:00"), J(504, "qc-retest", start="2026-11-24T12:00:00")], {}, {}),
])
def test_one_transition_at_a_time(jobs, kw, st):
    """진행 중 전환(정지 중·대기·전이 중·조정기 STOP 으로 끝나는 중·inflight)이 있으면 다음 전환은 없다."""
    d = G.decide(obs(jobs, 5, **kw), {"zero_streak": 9, **st}, P, NOW)
    assert d.action == "wait" and not d.steps


def test_minimum_configuration_missing_is_hold():
    """도는 합성 job 이 0 이면 아무것도 하지 않는다(기본 합성 job 을 새로 만들지 않는다 — 사람 확인)."""
    d = G.decide(obs(chains(), 5), {"zero_streak": 9}, P, NOW)
    assert d.action == "hold" and "최소 구성" in d.reason
    d = G.decide(obs(chains()[:5] + [J(BASE, "synth-worker"), J(EXTRA, "synth-worker")], 0), {}, P, NOW)
    assert any("전수검사 job 5개" in w for w in d.warnings)


def test_hysteresis_simulation_no_flapping():
    """가짜 세계에서 10분마다 tick: 대상이 1·0 으로 번갈아도 재검사를 끝내지 않는다(0 이 3 주기 연속이 아님). 0 이 3 번 이어지면 합성으로, 그 뒤 대상이 다시 생겨도
    20분 간격을 지킨다. 전환 횟수를 센다."""
    flex, st, now, log = "retest", {"zero_streak": 0}, NOW, []

    def tick(demand: int) -> str:
        nonlocal flex, now
        now += 600
        jobs = {"retest": world_retest, "synth": world_synth2, "empty": world_empty}[flex]()
        st["zero_streak"] = st["zero_streak"] + 1 if demand == 0 else 0
        d = G.decide(obs(jobs, demand), st, P, now)
        if d.steps:
            flex = d.want
            st["last_transition_at"] = now
            log.append((now, d.action))
        return d.action

    acts = [tick(dem) for dem in [1, 0, 1, 0, 1, 0, 0, 1, 0, 0]]
    assert log == [] and set(acts) == {"hold"}            # 번갈아·2 주기 연속까지 → 전환 0
    acts = [tick(dem) for dem in [0, 1, 1, 1, 0, 0, 0, 0]]
    # 0 이 세 번째로 이어진 주기에 합성으로 · 바로 다음 대상 1 은 20분 간격에 막힘(wait) · 20분째에 재검사로 · 그 뒤 0 이 3 주기 연속 → 다시 합성(간격 충족)
    assert acts == ["to_synth", "wait", "to_retest", "hold", "hold", "hold", "to_synth", "hold"]
    assert all(b[0] - a[0] >= P.min_interval_sec for a, b in zip(log, log[1:], strict=False))


# ---------------------------------------------------------------- 명령 · 안전 관문


def test_submit_commands_match_precedents_and_have_no_time():
    """제출 명령은 선례"""

    argv, extra = G.submit_cmd("submit_synth", PROJECT, NODE, None)
    assert argv == ["sbatch", "--parsable", "--export=ALL", f"--nodelist={NODE}", str(PROJECT / "slurm" / "synth_worker.sbatch")]
    assert extra == {"RESUBMIT_ARGS": f"--nodelist={NODE}"}
    argv, extra = G.submit_cmd("submit_retest", PROJECT, NODE, EXTRA)
    assert argv == ["sbatch", "--parsable", f"--nodelist={NODE}", f"--dependency=afterany:{EXTRA}", "--export=ALL,CONFIRM=1", str(PROJECT / "slurm" / "qc_retest.sbatch")]
    assert extra == {}
    for a in (G.submit_cmd("submit_synth", PROJECT, NODE, "1")[0], G.submit_cmd("submit_retest", PROJECT, NODE, None)[0]):
        G.check_cmd(a)
        assert not any(x.startswith(("--time", "-t")) for x in a)


def test_submitted_sbatch_scripts_have_no_time_limit():
    """조정기가 내는 두 스크립트의 #SBATCH 머리에 --time 이 없다(사용자 규칙 — 넣으면 이 시험이 막는다)."""
    for name in ("synth_worker.sbatch", "qc_retest.sbatch"):
        heads = [ln for ln in (PROJECT / "slurm" / name).read_text(encoding="utf-8").splitlines() if ln.startswith("#SBATCH")]
        assert heads and not [h for h in heads if "--time" in h or h.split()[1:2] == ["-t"]], name


def test_graceful_command_is_ssh_to_node_single_job_no_all():
    """graceful_stop.sh 는 그 노드에서(ssh BatchMode) 그 job 하나만 — `--all` 없음."""
    argv = G.graceful_cmd(NODE, PROJECT, "/data/x/stop", EXTRA, 60)
    assert argv[:6] == ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", NODE]
    assert shlex.split(argv[6]) == ["env", "STOP_MARKER_DIR=/data/x/stop", "bash", str(PROJECT / "slurm" / "graceful_stop.sh"), EXTRA, "--wait", "60"]
    G.check_cmd(argv)


@pytest.mark.parametrize("argv, env", [
    (["sbatch", "--time=1-00:00:00", "x"], None), (["sbatch", "-t", "5", "x"], None), (["sbatch", "--time", "5", "x"], None),
    (["ssh", "n", "bash graceful_stop.sh --all"], None),
    (["sbatch", "x"], {"ALLOW_DIRTY_SRC": "1"}), (["sbatch", "x"], {"CHAIN_TIME": "1-0"}), (["sbatch", "x"], {"SLURM_JOB_ID": "1"}),
    (["sbatch", "x"], {"SBATCH_TIMELIMIT": "5"}),
])
def test_check_cmd_refuses(argv, env):
    """마지막 관문: --time(모든 꼴) · --all · 우회·시간 제한 환경 키는 실행하지 않는다."""
    with pytest.raises(G.SafetyError):
        G.check_cmd(argv, env)


def test_submit_env_is_allowlist():
    """sbatch 환경 = 허용 목록 + 사용자 이름 + 조정기가 정한 키. ALLOW_DIRTY_SRC·CHAIN_TIME·SLURM_*·RETEST_ARGS·PROCS 는 빠진다."""
    base = {"PATH": "/usr/bin:/bin", "HOME": "/h", "ALLOW_DIRTY_SRC": "1", "CHAIN_TIME": "9", "SLURM_JOB_ID": "1", "SBATCH_X": "1", "RETEST_ARGS": "--x",
            "PROCS": "4", "DB_PASSWORD": SECRET}
    env = G.submit_env(base, {"RESUBMIT_ARGS": "--nodelist=n"})
    assert env == {"PATH": "/usr/bin:/bin", "HOME": "/h", "USER": ME, "LOGNAME": ME, "RESUBMIT_ARGS": "--nodelist=n"}
    G.check_cmd(["sbatch", "x"], env)


# ---------------------------------------------------------------- 조정기 tick (가짜 셸)


MUTATING = ("sbatch", "scancel", "ssh")


class FakeShell:
    """가짜 Slurm·ssh·docker·git. 바꾸는 명령은 세계(world)를 바꾸고, dry-run 에서 불리면 시험을 실패시킨다. scancel 은 PENDING 이 아니면 시험을 실패시킨다."""

    def __init__(self, jobs: list[Job], probe: dict, stop_dir: Path, mutating_ok: bool = True) -> None:
        self.world = {j.id: j for j in jobs}
        self.probe, self.stop_dir, self.mutating_ok = probe, stop_dir, mutating_ok
        self.calls: list[tuple[list[str], dict | None]] = []
        self.dirty, self.git_rc, self.graceful_rc, self.squeue_rc, self.sbatch_rc = "", 0, 0, 0, 0
        self.sacct_out, self.next_id = "FAILED|4:0\n", 300500

    def run(self, argv, timeout, env=None, cwd=None):
        argv = list(argv)
        self.calls.append((argv, dict(env) if env is not None else None))
        cmd = argv[0]
        if cmd == "squeue":
            if "-j" in argv:
                j = self.world.get(argv[argv.index("-j") + 1])
                return 0, f"{j.state}|{j.user}\n" if j else "", ""
            return self.squeue_rc, "\n".join(line(j) for j in self.world.values()), "" if self.squeue_rc == 0 else "slurm down"
        if cmd == "docker":
            if argv[1] == "run" and getattr(self, "probe_rc", 0):
                return self.probe_rc, f"pw {SECRET}\n", f"Traceback … password={SECRET} user=ro_user"
            return (0, "log line\n" + json.dumps(self.probe) + "\n", "") if argv[1] == "run" else (0, "", "")
        if cmd == "git":
            return self.git_rc, self.dirty, "" if self.git_rc == 0 else "fatal: not a git repository"
        if cmd == "sacct":
            return 0, self.sacct_out, ""
        assert cmd in MUTATING, argv
        assert self.mutating_ok, f"dry-run 이 바꾸는 명령을 불렀다: {argv}"
        if cmd == "sbatch":
            if self.sbatch_rc:
                return self.sbatch_rc, "", "sbatch: error"
            self.next_id += 1
            jid = str(self.next_id)
            dep = next((a.split("=", 1)[1] for a in argv if a.startswith("--dependency=")), "(null)")
            name = "qc-retest" if argv[-1].endswith("qc_retest.sbatch") else "synth-worker"
            self.world[jid] = J(jid, name, "PENDING", dep=dep)
            return 0, f"{jid}\n", ""
        if cmd == "scancel":
            j = self.world.get(argv[1])
            assert j is not None and j.state == "PENDING", f"돌고 있는(또는 없는) job 에 scancel: {argv}"
            del self.world[argv[1]]
            return 0, "", ""
        rest = shlex.split(argv[-1])
        job = rest[rest.index("--wait") - 1]
        (self.stop_dir / job).touch()
        return self.graceful_rc, getattr(self, "graceful_out", f"TERM → synth-{job}-0\n전부 종료"), ""

    def mut(self) -> list[list[str]]:
        """불린 바꾸는 명령들."""
        return [a for a, _ in self.calls if a[0] in MUTATING]

    def start(self, jid: str, start: str = "2026-11-24T18:30:00") -> None:
        """대기 job 을 RUNNING 으로(가짜 스케줄러)."""
        j = self.world[jid]
        self.world[jid] = J(jid, j.name, "RUNNING", start=start)

    def end(self, jid: str) -> None:
        """job 이 끝남."""
        self.world.pop(jid, None)


def probe_json(stop_dir: Path, waiting: int = 0, pending: int = 100, requested: int = 0, queued: int = 0) -> dict:
    """probe 컨테이너가 내는 JSON."""
    return {"retest": {"requested": requested, "queued": queued, "waiting": waiting, "stats": {}},
            "synth": {"pending_batches": pending, "running_batches": 2, "shortfall_h": 1234.5, "speakers_short": 10}, "stop_marker_dir": str(stop_dir)}


class Rig:
    """조정기 + 가짜 셸 + 임시 폴더 + 가짜 시계."""

    def __init__(self, tmp: Path, jobs: list[Job], confirm: bool = True, **probe_kw) -> None:
        self.tmp, self.confirm = tmp, confirm
        self.stop_dir = tmp / "stop"
        self.stop_dir.mkdir(exist_ok=True)
        (tmp / "retest").mkdir(exist_ok=True)
        self.envf = tmp / ".env"
        self.envf.write_text(f"DB_RO_HOST=db.example\nDB_RO_PORT=3307\nDB_RO_USER=ro_user\nDB_RO_PASSWORD={SECRET}\nDB_RO_NAME=synth\nDB_PASSWORD=other\n", encoding="utf-8")
        self.sh = FakeShell(jobs, probe_json(self.stop_dir, **probe_kw), self.stop_dir, mutating_ok=confirm)
        self.now = NOW
        self.params = Params(node=NODE)

    @property
    def paths(self) -> Paths:
        return Paths(PROJECT, self.tmp / "scaler", self.tmp / "retest", self.envf, self.tmp / "config.yaml", self.confirm)

    def scaler(self) -> G.Scaler:
        return G.Scaler(self.params, self.paths, self.sh, clock=lambda: self.now)

    def tick(self, advance: float = 600) -> int:
        self.now += advance
        return self.scaler().tick()

    def events(self) -> list[dict]:
        return [json.loads(x) for x in self.paths.events.read_text(encoding="utf-8").splitlines()]

    def last(self) -> dict:
        return [e for e in self.events() if e["event"] == "tick"][-1]

    def retest_state(self, **kw) -> None:
        (self.tmp / "retest" / "state.json").write_text(json.dumps({"status": "running", "owner_job": RETEST, "round": None, "successor_job": SUCC, **kw}))


def test_dry_run_changes_nothing_and_records_separately(tmp_path):
    """dry-run: 전환할 상황이어도 바꾸는 명령 0(가짜 셸이 불리면 실패) · STOP 마커 안 씀 · 상태·감사 기록은 .dryrun · 기록에 명령이 실린다."""
    r = Rig(tmp_path, world_synth2(), confirm=False, waiting=3)
    assert r.tick() == G.EXIT_OK
    assert r.sh.mut() == [] and not (tmp_path / "retest" / "STOP").exists() and list(r.stop_dir.iterdir()) == []
    assert r.paths.events.name == "events.dryrun.jsonl" and r.paths.state.name == "state.dryrun.json" and r.paths.state.exists()
    rec = r.last()
    assert rec["decision"]["action"] == "to_retest" and all(x["dry_run"] for x in rec["results"])
    assert rec["results"][0]["argv"][:3] == ["sbatch", "--parsable", f"--nodelist={NODE}"] and rec["results"][1]["argv"][0] == "ssh"
    assert rec["inputs"]["retest_demand"] == 3 and rec["inputs"]["pending_batches"] == 100 and rec["inputs"]["jobs"]["synth"] == [BASE, EXTRA]
    st = json.loads(r.paths.state.read_text())
    assert st["inflight"] is None and "last_transition_at" not in st


def test_confirm_to_retest_order_then_settles(tmp_path):
    """확정: 재검사 제출(afterany:막내) → 그 막내 graceful 정지(ssh). 다음 tick 은 정지 중이라 대기. 막내가 빠지고 재검사가 돌면 전환 끝 · 안정 시간 뒤 감시 끝."""
    r = Rig(tmp_path, world_synth2(), waiting=3)
    assert r.tick() == G.EXIT_OK
    m = r.sh.mut()
    assert m[0][0] == "sbatch" and f"--dependency=afterany:{EXTRA}" in m[0] and m[0][-1].endswith("qc_retest.sbatch") and "--export=ALL,CONFIRM=1" in m[0]
    assert m[1][0] == "ssh" and EXTRA in shlex.split(m[1][-1]) and BASE not in " ".join(m[1]) and len(m) == 2
    env = next(e for a, e in r.sh.calls if a[0] == "sbatch")
    assert "ALLOW_DIRTY_SRC" not in env and not any(k.startswith("SLURM_") for k in env) and "CHAIN_TIME" not in env
    new = str(r.sh.next_id)
    st = json.loads(r.paths.state.read_text())
    assert st["inflight"]["stop_job"] == EXTRA and st["inflight"]["new_job"] == new and new in st["watch"] and st["last_transition_at"] == r.now
    assert r.tick() == G.EXIT_OK and r.last()["decision"]["action"] == "wait" and len(r.sh.mut()) == 2     # 정지 중 · 교대 대기
    r.sh.end(EXTRA)
    r.sh.start(new, start=G.now_str(r.now + 60).replace(" ", "T"))
    r.tick()
    assert any(e["event"] == "transition_done" for e in r.events()) and json.loads(r.paths.state.read_text())["inflight"] is None
    r.tick(advance=1900)
    assert any(e["event"] == "settled" and e["job"] == new for e in r.events())
    assert new not in json.loads(r.paths.state.read_text())["watch"]


def test_graceful_stop_failure_rolls_back_pending_retest(tmp_path):
    """정지(ssh)가 실패하면(rc 255) 이번에 낸 PENDING 재검사를 되돌린다(scancel — 조정기가 낸 PENDING 이라 허용) · 기동 실패 1회 · 전환으로 세지 않음."""
    r = Rig(tmp_path, world_synth2(), waiting=3)
    r.sh.graceful_rc = 255
    r.tick()
    m = r.sh.mut()
    assert [a[0] for a in m] == ["sbatch", "ssh", "scancel"] and m[2][1] == str(r.sh.next_id)
    st = json.loads(r.paths.state.read_text())
    assert st["start_failures"] == 1 and "last_transition_at" not in st and st["inflight"] is None and st["watch"] == {}
    assert r.last()["ok"] is False and r.last()["results"][-1]["rollback"] is True


def test_graceful_stop_rc2_is_in_progress_not_failure(tmp_path):
    """graceful_stop rc 2(대기 시간 넘김 — 마커·TERM 은 보냄)는 실패가 아니다(다음 tick 이 squeue 로 확인)."""
    r = Rig(tmp_path, world_synth2(), waiting=3)
    r.sh.graceful_rc = 2
    r.tick()
    assert r.last()["ok"] is True and [a[0] for a in r.sh.mut()] == ["sbatch", "ssh"]


def test_confirm_to_synth_cancels_successor_writes_our_stop_and_never_scancels_running(tmp_path):
    """재검사 → 합성: 후속(PENDING) scancel → 조정기 STOP(내용에 표시) → afterany:<재검사> 합성. 돌고 있는 재검사에는 scancel 이 없다(가짜 셸이 막는다)."""
    r = Rig(tmp_path, world_retest(), waiting=0)
    r.retest_state()
    for _ in range(2):
        r.tick()
    assert r.sh.mut() == [] and r.last()["decision"]["action"] == "hold"        # 0 이 2 주기 — 아직
    r.tick()
    m = r.sh.mut()
    assert m[0] == ["scancel", SUCC] and m[1][0] == "sbatch" and f"--dependency=afterany:{RETEST}" in m[1] and m[1][-1].endswith("synth_worker.sbatch")
    env = next(e for a, e in r.sh.calls if a[0] == "sbatch")
    assert env["RESUBMIT_ARGS"] == f"--nodelist={NODE}"
    stop = tmp_path / "retest" / "STOP"
    assert stop.read_text().startswith("gpu_scaler token=") and f"retest_job={RETEST}" in stop.read_text()
    assert G.Scaler(r.params, r.paths, r.sh).retest_stop_kind() == "ours"


def test_revive_removes_only_our_stop_and_respects_human_stop(tmp_path):
    """되살릴 때 조정기 STOP 은 지우고 제출한다. 사람이 손댄 STOP(내용이 다르거나 touch 로 시각이 바뀜)은 지우지 않고 경고(재검사 제출 없음)."""
    r = Rig(tmp_path, world_retest(), waiting=0)
    r.retest_state()
    for _ in range(3):
        r.tick()
    stop = tmp_path / "retest" / "STOP"
    new_synth = str(r.sh.next_id)
    r.sh.end(RETEST)
    r.sh.start(new_synth)
    r.sh.probe = probe_json(r.stop_dir, waiting=4)
    r.tick(advance=1300)
    assert r.last()["decision"]["action"] == "to_retest" and not stop.exists()
    assert r.last()["results"][0]["kind"] == "retest_unstop" and r.last()["results"][1]["kind"] == "submit_retest"
    # 사람 STOP
    (tmp_path / "b").mkdir()
    r2 = Rig(tmp_path / "b", world_synth2(), waiting=4)
    (tmp_path / "b" / "retest" / "STOP").write_text("human\n")
    r2.tick()
    assert r2.sh.mut() == [] and r2.last()["decision"]["action"] == "hold" and (tmp_path / "b" / "retest" / "STOP").exists()
    assert any("STOP" in w for w in r2.last()["decision"]["warnings"])


def test_touched_our_stop_becomes_human(tmp_path):
    """조정기 STOP 이라도 사람이 touch(수정 시각 변경)하면 사람 것으로 본다 — 지우지 않는다."""
    r = Rig(tmp_path, world_retest(), waiting=0)
    r.retest_state()
    for _ in range(3):
        r.tick()
    stop = tmp_path / "retest" / "STOP"
    st = os.stat(stop)
    os.utime(stop, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    assert G.Scaler(r.params, r.paths, r.sh).retest_stop_kind() == "human"


def test_dirty_src_untracked_file_blocks_retest_submission_with_warning(tmp_path):
    """src/ 에 추적 안 된 파일(`?? src/...`)만 있어도 더럽다 — 재검사 제출 대신 경고(합성 유지 · 바꾸는 명령 0). git 이 실패해도 더러운 것으로 본다."""
    r = Rig(tmp_path, world_synth2(), waiting=3)
    r.sh.dirty = "?? src/scripts/gpu_scaler.py\n"
    r.tick()
    assert r.sh.mut() == [] and r.last()["decision"]["action"] == "hold" and r.last()["inputs"]["src_dirty"] is True
    assert "gpu_scaler.py" in r.last()["inputs"]["src_detail"] and any("exit 4" in w for w in r.last()["decision"]["warnings"])
    r.sh.dirty, r.sh.git_rc = "", 128
    r.tick()
    assert r.sh.mut() == [] and r.last()["inputs"]["src_dirty"] is True and "rc=128" in r.last()["inputs"]["src_detail"]


def test_src_status_with_real_git(tmp_path):
    """진짜 git: 추적 안 된 파일·수정된 파일은 더럽다 · 깨끗하면 아니다 · 저장소가 아니면 더럽다(fail-closed). qc_retest.sbatch 와 같은 명령."""
    repo = tmp_path / "proj"
    (repo / "src").mkdir(parents=True)
    git = ["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t"]
    subprocess.run([*git, "init", "-q"], check=True)
    (repo / "src" / "a.py").write_text("x = 1\n")
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-qm", "init"], check=True)
    pa = Paths(repo, tmp_path / "s", tmp_path / "r", tmp_path / ".env", tmp_path / "c", True)
    sc = G.Scaler(Params(), pa)
    assert sc.src_status() == (False, "")
    (repo / "src" / "new.py").write_text("y = 2\n")
    dirty, detail = sc.src_status()
    assert dirty and "?? src/new.py" in detail
    (repo / "src" / "new.py").unlink()
    (repo / "src" / "a.py").write_text("x = 3\n")
    assert sc.src_status()[0] is True
    (repo / "out.txt").write_text("not src\n")
    subprocess.run([*git, "checkout", "-q", "--", "src"], check=True)
    assert sc.src_status() == (False, "")                    # src/ 밖 변경은 보지 않는다(sbatch 검사와 같다)
    pa2 = Paths(tmp_path / "nope", tmp_path / "s", tmp_path / "r", tmp_path / ".env", tmp_path / "c", True)
    assert G.Scaler(Params(), pa2).src_status()[0] is True


def test_scancel_refused_for_running_or_unknown_job(tmp_path):
    """scancel 관문: 돌고 있는 job · 조정기가 내지 않은 job 은 거부(SafetyError → 단계 실패, scancel 호출 0)."""
    r = Rig(tmp_path, world_synth2())
    sc = r.scaler()
    v = view(world_synth2())
    for job in (EXTRA, BASE, "182420", "777001"):          # 도는 합성 · 기본 합성 · 체인 후속(PENDING 이지만 남의 몫) · 남의 job
        res, ok = sc.execute(Decision("x", "", "synth", steps=[{"kind": "cancel_pending", "job": job}]), v)
        assert ok is False and "scancel 거부" in res[0]["safety"]
    sc.state["submitted"] = [EXTRA]                         # 조정기가 냈어도 RUNNING 이면 거부
    res, ok = sc.execute(Decision("x", "", "synth", steps=[{"kind": "cancel_pending", "job": EXTRA}]), v)
    assert ok is False and r.sh.mut() == []


def test_unknown_step_and_bad_paths_are_refused(tmp_path):
    """모르는 단계 · 정지 마커 폴더를 모름(probe 전) · 조정기 것이 아닌 STOP 지우기는 실행하지 않는다."""
    r = Rig(tmp_path, world_synth2())
    sc = r.scaler()
    v = view(world_synth2())
    for step in ({"kind": "rm_rf"}, {"kind": "graceful_stop", "job": EXTRA}, {"kind": "retest_unstop"}):
        res, ok = sc.execute(Decision("x", "", "synth", steps=[step]), v)
        assert ok is False and res[0]["safety"]
    assert r.sh.mut() == []


def test_retest_stop_never_overwrites_existing_marker(tmp_path):
    """이미 STOP 이 있으면(사람) 덮어쓰지 않고 그 단계가 실패한다."""
    r = Rig(tmp_path, world_retest())
    (tmp_path / "retest" / "STOP").write_text("human\n")
    sc = r.scaler()
    res, ok = sc.execute(Decision("x", "", "retest", steps=[{"kind": "retest_stop", "job": RETEST}]), view(world_retest()))
    assert ok is False and (tmp_path / "retest" / "STOP").read_text() == "human\n"


def test_started_retest_that_dies_early_blocks_retest_and_falls_back_to_synth(tmp_path):
    """조정기가 띄운 재검사 job 이 안정 전에 사라지면(sacct exit 4 등) RETEST_BLOCKED + 기동 실패 — 다음 결정은 재검사를 다시 띄우지 않고 빈 칸을 합성으로 채운다."""
    r = Rig(tmp_path, world_empty(), waiting=2)
    r.tick()
    new = str(r.sh.next_id)
    assert r.last()["decision"]["action"] == "fill_retest"
    r.sh.end(new)
    r.tick(advance=1300)
    assert r.paths.retest_blocked.exists() and "4:0" in r.paths.retest_blocked.read_text()
    rec = r.last()
    assert any("안정 전에 끝났다" in w for w in rec["decision"]["warnings"]) and rec["decision"]["action"] == "fill_synth"
    assert json.loads(r.paths.state.read_text())["start_failures"] == 1


def test_settled_job_resets_start_failures(tmp_path):
    """조정기가 띄운 job 이 안정 시간(30분) 넘게 돌면 감시가 끝나고 기동 실패 수가 0 이 된다(「연속」 실패의 끊김)."""
    r = Rig(tmp_path, world_synth2(), waiting=0)
    r.paths.state_dir.mkdir(parents=True)
    G.C.write_json(r.paths.state, {"start_failures": 2, "watch": {EXTRA: {"role": "synth", "at": "x"}}, "zero_streak": 0})
    r.tick()
    st = json.loads(r.paths.state.read_text())
    assert st["start_failures"] == 0 and st["watch"] == {} and any(e["event"] == "settled" for e in r.events())


def test_scaler_stopping_its_own_watched_job_is_not_a_failure(tmp_path):
    """조정기가 띄워 아직 안정 전인 재검사 job 을 조정기 스스로 STOP 으로 끝내면, 그 job 이 사라져도 실패로 세지 않는다(감시에서 뺀다)."""
    r = Rig(tmp_path, world_empty(), waiting=2)
    r.tick()
    new = str(r.sh.next_id)
    assert r.last()["decision"]["action"] == "fill_retest"
    r.sh.start(new, start=G.now_str(r.now).replace(" ", "T"))       # 방금 시작 — 안정(30분) 전
    (tmp_path / "retest" / "state.json").write_text(json.dumps({"status": "running", "owner_job": new, "round": None}))
    r.sh.probe = probe_json(r.stop_dir, waiting=0)
    for _ in range(3):
        r.tick(advance=500)                                          # 0 이 3 주기 · 25분 — 아직 안정 전
    assert r.last()["decision"]["action"] == "to_synth" and new not in json.loads(r.paths.state.read_text())["watch"]
    r.sh.end(new)
    r.tick(advance=500)
    st = json.loads(r.paths.state.read_text())
    assert st["start_failures"] == 0 and not r.paths.retest_blocked.exists()
    assert not any("안정 전에 끝났다" in w for w in r.last()["decision"]["warnings"])


def test_unplaced_pending_synth_resubmit_blocks_transitions(tmp_path):
    """500001 모양: 시간 상한(2일)에 끝나 RESUBMIT_ARGS 없이 재제출된 합성 job 은 노드 지정이 없다 — 어느 칸을 쓸지 모르므로 뜰 때까지 아무 전환도 하지 않는다."""
    for req in ("", "(null)"):
        jobs = chains() + others() + [J(EXTRA, "synth-worker", start="2026-11-24T18:06:08"), J(214000, "synth-worker", "PENDING", node=req)]
        v = view(jobs)
        assert [j.id for j in v.unplaced] == ["214000"] and G.flex_role(v) == "empty"
        d = G.decide(obs(jobs, 3), {"zero_streak": 9}, P, NOW)
        assert d.action == "wait" and "노드 지정 없이" in d.reason and not d.steps


def test_young_victim_is_not_stopped_while_booting():
    """막내 합성 job 이 시작한 지 30분 안쪽이면(기동 중 — 작업자 컨테이너가 없어 graceful_stop 의 TERM 이 닿지 않는다) 정지하지 않고 기다린다."""
    young = G.now_str(NOW - 1500).replace(" ", "T")              # 25분 — 최소 간격(20분)은 지났고 기동 여유(30분)는 안 지남
    jobs = world_empty() + [J(EXTRA, "synth-worker", start=young)]
    d = G.decide(obs(jobs, 3), {}, P, NOW)
    assert d.action == "wait" and "기동" in d.reason and not d.steps
    jobs = world_empty() + [J(EXTRA, "synth-worker", start=G.now_str(NOW - 1900).replace(" ", "T"))]
    assert G.decide(obs(jobs, 3), {}, P, NOW).action == "to_retest"


def test_graceful_stop_that_signals_nobody_is_a_failure_and_marker_removed(tmp_path):
    """graceful_stop 이 rc 0 이어도 「TERM →」 줄이 없으면(아무 작업자도 신호를 못 받음 — job 은 계속 돈다) 실패: 방금 생긴 정지 마커를 지우고 대기 재검사를 되돌린다."""
    r = Rig(tmp_path, world_synth2(), waiting=3)
    r.sh.graceful_out = "전부 종료"
    r.tick()
    res = r.last()["results"]
    assert res[1]["kind"] == "graceful_stop" and res[1]["ok"] is False and res[1]["nothing_signalled"] is True
    assert not (r.stop_dir / EXTRA).exists() and res[1]["marker_removed"].endswith(EXTRA)
    assert [a[0] for a in r.sh.mut()] == ["sbatch", "ssh", "scancel"] and json.loads(r.paths.state.read_text())["start_failures"] == 1


def test_consecutive_start_failures_halt(tmp_path):
    """sbatch 가 계속 실패하면 연속 실패 3 에서 HALT · 그 뒤 tick 은 거부(4) · 사람이 HALT 를 지우면 0 부터."""
    r = Rig(tmp_path, world_empty(), waiting=2)
    r.sh.sbatch_rc = 1
    assert [r.tick(advance=1300) for _ in range(3)] == [0, 0, G.EXIT_HALTED]
    assert r.paths.halt.exists() and r.tick() == G.EXIT_REFUSED
    r.paths.halt.unlink()
    r.sh.sbatch_rc = 0
    assert r.tick(advance=1300) == 0 and any(e["event"] == "restart" for e in r.events())
    assert json.loads(r.paths.state.read_text())["start_failures"] == 0


def test_observe_failures_halt_and_no_decision(tmp_path):
    """squeue 가 안 되면 결정하지 않는다(바꾸는 명령 0) · 3 번 이어지면 HALT. 한 번 성공하면 0 으로."""
    r = Rig(tmp_path, world_synth2(), waiting=3)
    r.sh.squeue_rc = 1
    assert [r.tick() for _ in range(2)] == [0, 0]
    r.sh.squeue_rc = 0
    r.sh.dirty = "?? src/x\n"
    r.tick()
    assert json.loads(r.paths.state.read_text())["observe_failures"] == 0
    r.sh.squeue_rc = 1
    assert [r.tick() for _ in range(3)] == [0, 0, G.EXIT_HALTED] and r.sh.mut() == []


def test_probe_failure_and_missing_db_keys_are_observe_failures(tmp_path):
    """probe 컨테이너가 실패하거나 .env 에 DB_RO_ 5키가 없으면 관측 실패(결정 없음)."""
    r = Rig(tmp_path, world_synth2(), waiting=3)
    r.sh.probe = {"nope": 1}
    r.tick()
    assert [e for e in r.events() if e["event"] == "observe_failed"] and r.sh.mut() == []
    r.envf.write_text("DB_RO_HOST=127.0.0.1\nDB_RO_PORT=1\nDB_RO_USER=u\nDB_RO_PASSWORD=p\nDB_RO_NAME=n\n")
    r.tick()
    assert "loopback" in r.events()[-1]["why"]
    r.envf.write_text("DB_RO_HOST=h\n")
    r.tick()
    assert "5키" in r.events()[-1]["why"]


def test_stop_marker_refuses_without_any_command(tmp_path):
    """사람 STOP(<state-dir>/STOP)이 있으면 아무 명령도 부르지 않고 거부(4)."""
    r = Rig(tmp_path, world_synth2(), waiting=3)
    r.paths.state_dir.mkdir(parents=True)
    r.paths.stop.touch()
    assert r.tick() == G.EXIT_REFUSED and r.sh.calls == []


def test_audit_has_no_secrets_and_no_env_dump(tmp_path):
    """감사 기록·출력에 DB 비밀번호·사용자가 없다 · sbatch 환경은 조정기가 정한 키(env_set)만 싣는다."""
    r = Rig(tmp_path, world_synth2(), waiting=3)
    r.sh.probe["note"] = f"pw={SECRET} user=ro_user"         # probe 출력에 비밀이 섞여도 가린다
    r.tick()
    text = r.paths.events.read_text()
    assert SECRET not in text and "ro_user" not in text and "PATH" not in text and "HOME" not in text
    assert r.last()["results"][0]["env_set"] == {}
    probe_call = next(a for a, _ in r.sh.calls if a[0] == "docker")
    assert SECRET not in " ".join(probe_call) and any(x.endswith(":/secrets/ro.env:ro") for x in probe_call)
    r.sh.probe_rc = 3                                         # probe 가 실패하며 오류 출력에 비밀이 섞여도 기록·출력에는 가려진다
    r.tick()
    text = r.paths.events.read_text()
    assert r.events()[-1]["event"] == "observe_failed" and "***" in r.events()[-1]["why"] and SECRET not in text and "ro_user" not in text


def test_lock_refuses_overlapping_tick(tmp_path):
    """같은 모드 tick 이 겹치면 두 번째는 거부(4)."""
    r = Rig(tmp_path, world_synth2())
    lock = G.hold_lock(r.paths.lock)
    try:
        args = ["tick", "--project", str(PROJECT), "--state-dir", str(r.paths.state_dir), "--retest-dir", str(tmp_path / "retest"), "--confirm"]
        assert G.main(args) == G.EXIT_REFUSED
    finally:
        lock.close()


def test_stale_draining_warns(tmp_path):
    """정지 마커가 stop_timeout 보다 오래된 합성 job 은 경고(scancel 은 하지 않는다)."""
    r = Rig(tmp_path, world_synth2(), waiting=3)
    m = r.stop_dir / EXTRA
    m.touch()
    os.utime(m, (NOW - 7200, NOW - 7200))
    r.tick()
    d = r.last()["decision"]
    assert d["action"] == "wait" and any("정지 마커가" in w for w in d["warnings"]) and r.sh.mut() == []


def test_status_and_cli_validation(tmp_path, capsys):
    """status: 상태 없음 · 있음(마지막 결정·마커) · JSON. 인자 검증 실패는 2."""
    base = ["--project", str(PROJECT), "--state-dir", str(tmp_path / "scaler"), "--retest-dir", str(tmp_path / "retest")]
    assert G.main(["status", *base]) == 0 and "상태 없음" in capsys.readouterr().out
    r = Rig(tmp_path, world_synth2(), waiting=3)
    r.tick()
    r.paths.halt.write_text("{}")
    assert G.main(["status", *base]) == 0
    out = capsys.readouterr().out
    assert "to_retest" in out and "HALT" in out
    assert G.main(["status", *base, "--json"]) == 0 and json.loads(capsys.readouterr().out)["last"]["action"] == "to_retest"
    assert G.main(["tick", *base, "--node", "bad node!"]) == G.EXIT_CONFIG
    assert G.main(["tick", *base, "--retest-threshold", "0"]) == G.EXIT_CONFIG


def test_cli_tick_dry_run_with_patched_shell(tmp_path, monkeypatch, capsys):
    """CLI 경로(cmd_tick → Scaler(Shell)) — Shell.run 을 가짜로 바꿔 dry-run 한 번. 바꾸는 명령 0."""
    jobs = world_empty() + [J(EXTRA, "synth-worker", start="2026-01-01T00:00:00")]    # 진짜 시계를 쓰므로 막내는 오래전에 시작한 것으로(기동 중 대기에 걸리지 않게)
    r = Rig(tmp_path, jobs, confirm=False, waiting=1)
    monkeypatch.setattr(G.Shell, "run", lambda self, *a, **k: r.sh.run(*a, **k))
    args = ["tick", "--project", str(PROJECT), "--state-dir", str(r.paths.state_dir), "--retest-dir", str(tmp_path / "retest"), "--env-file", str(r.envf)]
    assert G.main(args) == 0 and r.sh.mut() == []
    assert "to_retest" in capsys.readouterr().out


def test_whoami_falls_back_when_passwd_has_no_entry(monkeypatch):
    """passwd 에 없으면(컨테이너) USER → LOGNAME → uid 순."""
    def boom(uid):
        raise KeyError(uid)

    monkeypatch.setattr(G.pwd, "getpwuid", boom)
    monkeypatch.setenv("USER", "u1")
    assert G.whoami() == "u1"
    monkeypatch.delenv("USER")
    monkeypatch.setenv("LOGNAME", "u2")
    assert G.whoami() == "u2"
    monkeypatch.delenv("LOGNAME")
    assert G.whoami() == str(os.getuid())


def test_real_shell_runs_and_reports_missing_binary():
    """진짜 Shell: 명령 실행 · 없는 명령은 rc None."""
    assert G.Shell().run(["true"], 10) == (0, "", "")
    assert G.Shell().run(["/nonexistent/bin/x"], 10)[0] is None


# ---------------------------------------------------------------- probe SQL (일회성 MySQL)


from tests.test_bad_audio import run as sql_run  # noqa: E402
from tests.test_qc_retest import retest_db  # noqa: E402,F401


def test_probe_db_counts_requested_queued_waiting_and_pending(retest_db, schema_db, tmp_path, capsys):  # noqa: F811
    """probe: qc: 요청의 requested·queued 수(cli 요청자 제외) · 재합성 끝·미측정(qc_retest 와 같은 수) · pending 배치 · 부족분. 읽기 전용 세션으로 돈다. CLI 도 같은 JSON."""
    from scripts.purge_trial import make_readonly_db

    db, cfg_path = retest_db
    sql_run(db, "UPDATE utt_failures SET retry_state='requested' WHERE utt_id IN (5, 4)")     # 5 = qc:(대상) · 4 = cli:me(아님)
    sql_run(db, "UPDATE utt_failures SET retry_state='queued' WHERE utt_id=2")
    infra = db.call_with_retry(lambda cur: (cur.execute("SELECT infra_id FROM batches LIMIT 1"), cur.fetchone())[1])["infra_id"]
    pend = db.call_with_retry(lambda cur: (cur.execute("SELECT COUNT(*) AS n FROM batches WHERE infra_id=%s AND status='pending'", (infra,)), cur.fetchone())[1])["n"]
    ro = make_readonly_db(schema_db[1], 10)
    try:
        got = G.probe_db(ro, infra, 100.0)
    finally:
        ro.close()
    assert got["retest"]["requested"] == 1 and got["retest"]["queued"] == 1 and got["retest"]["waiting"] == 3
    assert got["synth"]["pending_batches"] == pend and got["synth"]["shortfall_h"] >= 0 and got["synth"]["speakers_short"] >= 0
    envf = tmp_path / "e.env"
    envf.write_text("", encoding="utf-8")
    assert G.main(["probe", "--config", str(cfg_path), "--env-file", str(envf), "--read-prefix", "SSGT_"]) == 0
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["retest"]["requested"] == 1 and out["stop_marker_dir"]
    assert G.main(["probe", "--config", str(cfg_path), "--env-file", str(envf), "--read-prefix", "NOPE_"]) == G.EXIT_CONFIG


from tests.test_qc_retest import chain_db  # noqa: E402,F401,F811  — 재시도 사슬이 여러 모양인 DB


def test_probe_db_retest_demand_includes_chain_tails(chain_db, schema_db):  # noqa: F811
    'QB-03 수리: 재검사 수요(waiting)는 qc_retest 가 실제로 모으는 것과 같다'
    from scripts import qc_retest as RT
    from scripts.purge_trial import make_readonly_db

    db, _ = chain_db
    infra = db.call_with_retry(lambda cur: (cur.execute("SELECT infra_id FROM batches LIMIT 1"), cur.fetchone())[1])["infra_id"]
    ro = make_readonly_db(schema_db[1], 10)
    try:
        got = G.probe_db(ro, infra, 100.0)
        want = len(RT.collect_ids(ro, 100)["ids"])
    finally:
        ro.close()
    assert got["retest"]["waiting"] == want == 3 and got["retest"]["stats"]["waiting_chain"] == 2 and got["retest"]["stats"]["waiting_direct"] == 1
