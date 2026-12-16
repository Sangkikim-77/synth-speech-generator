'유동 GPU 조정기(scaler)'

from __future__ import annotations

import argparse
import fcntl
import json
import os
import pwd
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_SRC = str(Path(__file__).resolve().parents[1])
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from scripts import qc_chain as C  # noqa: E402  (표준 라이브러리만 — JSON·.env·redact 헬퍼 재사용)

PROJECT_DEFAULT = Path(__file__).resolve().parents[2]
EXIT_OK, EXIT_CONFIG, EXIT_REFUSED, EXIT_HALTED = 0, 2, 4, 5
SYNTH, RETEST, CHAIN = "synth-worker", "qc-retest", "qc-chain"
SQUEUE_FMT = "%i|%T|%N|%n|%E|%u|%r|%S|%j"          # 이름은 마지막(| 가 들어가도 깨지지 않게)
JOB_RE = re.compile(r"\d{1,12}")
NODE_RE = re.compile(r"[A-Za-z0-9._-]{1,64}")
SAFE_PATH_RE = re.compile(r"/[A-Za-z0-9._/-]+")
ENV_KEEP = ("PATH", "HOME", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "SHELL")   # sbatch --export=ALL 로 job 에 가는 환경 — 이것만
TIME_ARG_RE = re.compile(r"^(--time|-t|--time-min)(=|$)")
SUBMITTED_KEEP = 50


class ObserveError(Exception):
    """squeue·DB 등 관측을 못 했다(이번 tick 은 결정하지 않는다 — 실패 1회)."""


class SafetyError(Exception):
    """안전 규칙 위반 명령(실행하지 않는다)."""


def now_str(t: float | None = None) -> str:
    """노드 지역 시각."""
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))


def whoami() -> str:
    """내 사용자 이름 — passwd 먼저(cron 은 USER 를 안 줄 수 있다), passwd 에 없으면(컨테이너) USER·LOGNAME, 그것도 없으면 uid."""
    try:
        return pwd.getpwuid(os.getuid()).pw_name
    except KeyError:
        return os.environ.get("USER") or os.environ.get("LOGNAME") or str(os.getuid())


# ---------------------------------------------------------------- 순수 로직: squeue → 역할


@dataclass(frozen=True)
class Job:
    """squeue 한 줄."""

    id: str
    state: str
    nodes: str
    req: str
    dep: str
    user: str
    reason: str
    start: str
    name: str

    def node(self) -> str:
        """할당된 노드(대기 중이면 요청한 노드)."""
        return self.req if self.state == "PENDING" else self.nodes

    def started_epoch(self) -> float | None:
        """시작 시각(epoch) — 모르면 None."""
        try:
            return time.mktime(time.strptime(self.start, "%Y-%m-%dT%H:%M:%S"))
        except ValueError:
            return None


def parse_squeue(text: str, me: str) -> list[Job]:
    """`squeue -h -o SQUEUE_FMT` 출력 → Job 목록. 사용자가 내가 아닌 줄은 버린다(-u 를 믿지 않고 한 번 더)."""
    out: list[Job] = []
    for line in text.splitlines():
        parts = line.strip().split("|", 8)
        if len(parts) != 9 or not JOB_RE.fullmatch(parts[0]):
            continue
        j = Job(*parts)
        if j.user == me:
            out.append(j)
    return out


def dep_ids(dep: str) -> set[str]:
    """`afterany:182412(unfulfilled)` → {'182412'}."""
    return set(re.findall(r"after\w*:(\d+)", dep or ""))


@dataclass
class View:
    """한 노드의 내 job 을 역할별로."""

    chains: list[Job] = field(default_factory=list)          # qc-chain RUNNING(세기만)
    synth: list[Job] = field(default_factory=list)           # synth-worker RUNNING · 정지 마커 없음
    draining: list[Job] = field(default_factory=list)        # synth-worker RUNNING · 정지 마커 있음(graceful 정지 중)
    synth_pending: list[Job] = field(default_factory=list)
    retest: list[Job] = field(default_factory=list)          # qc-retest RUNNING
    successors: list[Job] = field(default_factory=list)      # qc-retest PENDING · 돌고 있는 qc-retest 의 afterany 후속(자리를 더 쓰지 않는다)
    retest_pending: list[Job] = field(default_factory=list)  # qc-retest PENDING · 그 밖(교대 대기 등)
    odd: list[Job] = field(default_factory=list)             # 손대는 이름인데 RUNNING·PENDING 이 아님(COMPLETING 등 — 전이 중)
    unplaced: list[Job] = field(default_factory=list)        # 손대는 이름의 PENDING 인데 노드 지정이 없음(어느 노드에 뜰지 모름 — 예: --nodelist 없이 재제출된 합성 job)

    def ids(self) -> dict[str, list[str]]:
        """감사 기록용 — 역할별 job id."""
        return {k: [j.id for j in getattr(self, k)] for k in ("chains", "synth", "draining", "synth_pending", "retest", "successors", "retest_pending", "odd", "unplaced")}


def classify(jobs: Sequence[Job], node: str, draining_ids: set[str]) -> View:
    """내 job 을 그 노드의 역할로 나눈다. synth-worker·qc-retest 가 아닌 이름(학습 job 등)은 보지 않는다 — qc-chain 은 세기만."""
    v = View()
    v.unplaced = [j for j in jobs if j.name in (SYNTH, RETEST) and j.state == "PENDING" and j.req in ("", "(null)")]
    here = [j for j in jobs if j.node() == node]
    running_retest = {j.id for j in here if j.name == RETEST and j.state == "RUNNING"}
    for j in here:
        if j.name.startswith(CHAIN):
            if j.state == "RUNNING":
                v.chains.append(j)
        elif j.name not in (SYNTH, RETEST):
            continue
        elif j.state not in ("RUNNING", "PENDING"):
            v.odd.append(j)
        elif j.name == SYNTH:
            (v.synth_pending if j.state == "PENDING" else v.draining if j.id in draining_ids else v.synth).append(j)
        elif j.state == "RUNNING":
            v.retest.append(j)
        else:
            (v.successors if dep_ids(j.dep) & running_retest else v.retest_pending).append(j)
    return v


def flex_role(v: View) -> str:
    """유동 칸이 지금 무엇인가: retest(재검사 job 이 돎) · synth(합성 ≥ 2 — 막내가 유동) · empty."""
    if v.retest:
        return "retest"
    return "synth" if len(v.synth) >= 2 else "empty"


def youngest(jobs: Sequence[Job]) -> Job:
    """가장 늦게 시작한 job(같으면 큰 id) — 정지 대상은 늘 이것(기본 합성 job 은 남는다)."""
    return max(jobs, key=lambda j: (j.started_epoch() or 0.0, int(j.id)))


# ---------------------------------------------------------------- 순수 로직: 결정


@dataclass
class Params:
    """결정·실행 매개변수."""

    node: str = "gpu-node"
    threshold: int = 1
    release_cycles: int = 3
    min_interval_sec: float = 1200.0
    synth_min_pending: int = 1
    chains_expected: int = 6
    max_fails: int = 3
    stop_wait_sec: int = 60
    settle_sec: float = 1800.0
    stop_timeout_sec: float = 3600.0


@dataclass
class Obs:
    """한 tick 의 관측(입력 지표)."""

    view: View
    retest_requested: int = 0
    retest_queued: int = 0
    retest_waiting: int = 0
    pending_batches: int = 0
    running_batches: int = 0
    shortfall_h: float = 0.0
    src_dirty: bool = False
    src_detail: str = ""
    retest_state: dict[str, Any] = field(default_factory=dict)
    retest_stop: str = ""          # "" 없음 · "ours" 조정기가 쓴 STOP · "human" 그 밖
    retest_halt: bool = False
    retest_blocked: bool = False   # 조정기의 RETEST_BLOCKED 마커
    stale_draining: list[str] = field(default_factory=list)   # 정지 마커가 stop_timeout 보다 오래된 합성 job

    @property
    def demand(self) -> int:
        """재검사 대상 = qc: 요청 requested + queued(곧 재합성) + 재합성 끝·미측정."""
        return self.retest_requested + self.retest_queued + self.retest_waiting

    def inputs(self) -> dict[str, Any]:
        """감사 기록용 입력 지표(시크릿 없음)."""
        rs = self.retest_state
        return {"jobs": self.view.ids(), "retest_demand": self.demand, "retest_requested": self.retest_requested, "retest_queued": self.retest_queued,
                "retest_waiting": self.retest_waiting, "pending_batches": self.pending_batches, "running_batches": self.running_batches,
                "shortfall_h": self.shortfall_h, "src_dirty": self.src_dirty, "src_detail": self.src_detail[:300],
                "retest_status": {k: rs.get(k) for k in ("status", "owner_job", "successor_job")} | {"round_open": bool(rs.get("round"))},
                "retest_stop": self.retest_stop, "retest_halt": self.retest_halt, "retest_blocked": self.retest_blocked}


@dataclass
class Decision:
    """한 tick 의 결정. action: hold · wait · to_retest · fill_retest · to_synth · fill_synth."""

    action: str
    reason: str
    flex: str
    want: str | None = None
    warnings: list[str] = field(default_factory=list)
    steps: list[dict[str, Any]] = field(default_factory=list)


def retest_blockers(o: Obs) -> list[str]:
    """재검사 job 을 지금 새로 띄울 수 없는 이유들(빈 목록 = 띄울 수 있음)."""
    out = []
    if o.retest_halt:
        out.append("qc_retest HALT 마커가 있다(사람이 원인을 보고 지운다)")
    if o.retest_stop == "human":
        out.append("qc_retest STOP 마커(조정기가 쓴 것이 아님)가 있다")
    if o.retest_blocked:
        out.append("조정기 RETEST_BLOCKED — 앞서 띄운 재검사 job 이 안정 전에 끝났다(원인 확인 뒤 사람이 지운다)")
    if o.src_dirty:
        out.append("src/ 에 커밋 안 된 변경이 있다 — qc_retest.sbatch(CONFIRM=1)가 exit 4 로 거부한다(ALLOW_DIRTY_SRC 우회는 사람 결정)")
    return out


def busy_reasons(v: View, o: Obs, st: Mapping[str, Any]) -> list[str]:
    """진행 중인 전환이 있으면 그 이유들 — 끝날 때까지 다음 전환을 하지 않는다."""
    out = []
    if v.odd:
        out.append(f"전이 중 상태의 job {[(j.id, j.state) for j in v.odd]}")
    if v.unplaced:
        out.append(f"노드 지정 없이 대기 중인 job {[(j.id, j.name) for j in v.unplaced]} — 어느 노드의 자리를 쓸지 모른다(뜰 때까지 기다린다)")
    if v.draining:
        out.append(f"정지 중인 합성 job {[j.id for j in v.draining]}")
    if v.synth_pending:
        out.append(f"대기 중인 합성 job {[j.id for j in v.synth_pending]}")
    if v.retest_pending:
        out.append(f"대기 중인 재검사 job {[j.id for j in v.retest_pending]}")
    if len(v.retest) > 1:
        out.append(f"재검사 job 이 {len(v.retest)}개 돈다 — 사람 확인")
    if v.retest and o.retest_stop == "ours":
        out.append(f"재검사 job {v.retest[0].id} 이 조정기 STOP 으로 끝나는 중")
    if st.get("inflight"):
        out.append(f"전환 진행 중 {st['inflight']}")
    return out


def decide(o: Obs, st: Mapping[str, Any], p: Params, now: float) -> Decision:
    """관측 + 조정기 상태(zero_streak·last_transition_at·inflight) → 결정(실행하지 않는다)."""
    v = o.view
    flex = flex_role(v)
    warn: list[str] = []
    if len(v.chains) != p.chains_expected:
        warn.append(f"전수검사 job {len(v.chains)}개(기대 {p.chains_expected}) — 조정기는 체인을 건드리지 않는다")
    if o.stale_draining:
        warn.append(f"정지 마커가 {p.stop_timeout_sec / 60:.0f}분 넘게 남은 합성 job {o.stale_draining} — graceful 정지가 늦다(사람 확인 · scancel 은 하지 않는다)")
    if not v.synth and not v.draining and not v.synth_pending:
        return Decision("hold", "최소 구성 미달 — 도는 합성 job 0(조정기는 기본 합성 job 을 새로 만들지 않는다 · 사람 확인)", flex, None, warn)
    busy = busy_reasons(v, o, st)
    if busy:
        return Decision("wait", "; ".join(busy), flex, None, warn)
    synth_demand = o.pending_batches >= p.synth_min_pending
    streak = int(st.get("zero_streak", 0))
    want: str | None = None
    if o.demand >= p.threshold:
        blockers = retest_blockers(o)
        if flex == "retest" or not blockers:
            want, why = "retest", f"재검사 대상 {o.demand} ≥ 임계 {p.threshold}"
        else:
            warn.append(f"재검사 대상 {o.demand} 건 — 재검사 job 을 띄울 수 없다: " + " · ".join(blockers))
            if flex == "empty" and synth_demand:
                want, why = "synth", "재검사를 띄울 수 없어 빈 유동 칸을 합성으로 채운다"
            else:
                why = "재검사를 띄울 수 없다 — 그대로 둔다"
    elif o.demand == 0 and streak >= p.release_cycles:
        if synth_demand:
            want, why = "synth", f"재검사 대상 0 이 {streak} 주기 연속 · 합성 대기 배치 {o.pending_batches}"
        else:
            why = f"재검사 대상 0 이 {streak} 주기 연속이나 합성 대기 배치 {o.pending_batches} < {p.synth_min_pending} — 추가 합성 job 을 만들지 않는다"
    elif o.demand == 0:
        why = f"재검사 대상 0 — 연속 {streak}/{p.release_cycles} 주기(히스테리시스)"
    else:
        why = f"재검사 대상 {o.demand} 이 0 과 임계 {p.threshold} 사이(히스테리시스) — 그대로 둔다"
    if want is None or want == flex:
        return Decision("hold", why if want is None else f"이미 {flex} — {why}", flex, want, warn)
    # 최소 간격은 조정기의 마지막 전환과 **그 노드에서 가장 늦게 시작한 합성·재검사 job** 중 늦은 쪽부터 잰다 — 사람이 손으로 바꾼 것(조정기 기록에 없음)도 곧바로 뒤집지 않는다
    last = max(float(st.get("last_transition_at") or 0.0), max(((j.started_epoch() or 0.0) for j in v.synth + v.retest), default=0.0))
    if last and now - last < p.min_interval_sec:
        return Decision("wait", f"{want} 로 바꿀 차례이나 전환 사이 최소 간격 {p.min_interval_sec / 60:.0f}분 중 {(now - last) / 60:.1f}분 지남"
                                "(조정기 전환 · 가장 최근에 시작한 job 기준)", flex, want, warn)
    if want == "retest":
        unstop = [{"kind": "retest_unstop"}] if o.retest_stop == "ours" else []
        if flex == "synth":
            victim = youngest(v.synth)
            age = now - (victim.started_epoch() or now)
            if age < p.settle_sec:      # 기동 중(서버만 있고 작업자 컨테이너가 없음)이면 graceful_stop.sh 가 아무에게도 TERM 을 못 보낸다
                return Decision("wait", f"{why} — 정지할 막내 합성 job {victim.id} 가 시작한 지 {age / 60:.0f}분(< {p.settle_sec / 60:.0f}분) — 기동이 끝난 뒤에 정지한다",
                                flex, want, warn)
            steps = unstop + [{"kind": "submit_retest", "dep": victim.id}, {"kind": "graceful_stop", "job": victim.id}]
            return Decision("to_retest", f"{why} — 추가 합성 job {victim.id} 를 graceful 정지하고 그 뒤(afterany)에 재검사 job", flex, want, warn, steps)
        return Decision("fill_retest", f"{why} — 빈 유동 칸에 재검사 job", flex, want, warn, unstop + [{"kind": "submit_retest", "dep": None}])
    if flex == "retest":
        r, rs = v.retest[0], o.retest_state
        if rs.get("round"):
            return Decision("wait", f"{why} — 재검사 job {r.id} 에 열린 라운드가 있다(끝난 뒤에 바꾼다)", flex, want, warn)
        if str(rs.get("owner_job")) != r.id or rs.get("status") != "running":
            return Decision("wait", f"{why} — qc_retest 상태 파일(owner {rs.get('owner_job')} · {rs.get('status')})이 돌고 있는 job {r.id} 와 맞지 않는다", flex, want, warn)
        steps = [{"kind": "cancel_pending", "job": s.id, "why": f"재검사 job {r.id} 의 afterany 후속"} for s in v.successors]
        steps += [{"kind": "retest_stop", "job": r.id}, {"kind": "submit_synth", "dep": r.id}]
        return Decision("to_synth", f"{why} — 재검사 job {r.id} 의 후속을 먼저 취소하고 STOP 으로 끝낸 뒤(afterany) 추가 합성 job", flex, want, warn, steps)
    return Decision("fill_synth", f"{why} — 빈 유동 칸에 추가 합성 job", flex, want, warn, [{"kind": "submit_synth", "dep": None}])


# ---------------------------------------------------------------- 순수 로직: 명령


def submit_env(base: Mapping[str, str], extra: Mapping[str, str]) -> dict[str, str]:
    """sbatch(--export=ALL) 에 넘기는 환경 — 허용 목록 키 + 사용자 이름 + 이 조정기가 정한 값만. ALLOW_DIRTY_SRC·CHAIN_TIME·SLURM_* 등은 빠진다."""
    env = {k: base[k] for k in ENV_KEEP if k in base}
    name = whoami()
    env.update(USER=name, LOGNAME=name, **extra)
    return env


def submit_cmd(kind: str, project: Path, node: str, dep: str | None) -> tuple[list[str], dict[str, str]]:
    """합성·재검사 job 제출 명령과 이 조정기가 정하는 환경 키"""

    d = [f"--dependency=afterany:{dep}"] if dep else []
    if kind == "submit_synth":
        return (["sbatch", "--parsable", "--export=ALL", f"--nodelist={node}", *d, str(project / "slurm" / "synth_worker.sbatch")],
                {"RESUBMIT_ARGS": f"--nodelist={node}"})
    return ["sbatch", "--parsable", f"--nodelist={node}", *d, "--export=ALL,CONFIRM=1", str(project / "slurm" / "qc_retest.sbatch")], {}


def graceful_cmd(node: str, project: Path, stop_dir: str, job: str, wait: int) -> list[str]:
    """그 노드에서 graceful_stop.sh <job>(docker 가 노드마다 따로라 ssh 로). `--all` 은 쓰지 않는다 — 기본 합성 job 까지 멈춘다."""
    remote = shlex.join(["env", f"STOP_MARKER_DIR={stop_dir}", "bash", str(project / "slurm" / "graceful_stop.sh"), job, "--wait", str(int(wait))])
    return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", node, remote]


def check_cmd(argv: Sequence[str], env: Mapping[str, str] | None = None) -> None:
    """모든 바꾸는 명령의 마지막 관문. Raises: SafetyError(--time · --all · 시간 제한 환경 · 우회 환경)."""
    for a in argv:
        for piece in shlex.split(a) if " " in a else [a]:
            if TIME_ARG_RE.match(piece) or piece == "--all":
                raise SafetyError(f"금지 인자 {piece!r}")
    for k in (env or {}):
        if k in ("ALLOW_DIRTY_SRC", "CHAIN_TIME", "SBATCH_TIMELIMIT") or k.startswith(("SLURM_", "SBATCH_", "SRUN_")):
            raise SafetyError(f"금지 환경 키 {k}")


# ---------------------------------------------------------------- 셸(주입 가능)


class Shell:
    """명령 실행(시험은 가짜로 바꾼다). 반환 (rc, stdout, stderr) — 시작 실패·시간 초과는 rc None."""

    def run(self, argv: Sequence[str], timeout: float, env: Mapping[str, str] | None = None, cwd: Path | None = None) -> tuple[int | None, str, str]:
        """명령 한 번."""
        try:
            r = subprocess.run(list(argv), capture_output=True, text=True, timeout=timeout, env=dict(env) if env is not None else None, cwd=cwd)
        except (OSError, subprocess.TimeoutExpired) as e:
            return None, "", type(e).__name__
        return r.returncode, r.stdout, r.stderr


# ---------------------------------------------------------------- 파일·경로


@dataclass
class Paths:
    """조정기·qc_retest 의 상태 경로."""

    project: Path
    state_dir: Path
    retest_dir: Path
    env_file: Path
    config: Path
    confirm: bool

    @property
    def sfx(self) -> str:
        """dry-run 은 따로 쓴다."""
        return "" if self.confirm else ".dryrun"

    @property
    def state(self) -> Path:
        """조정기 상태."""
        return self.state_dir / f"state{self.sfx}.json"

    @property
    def events(self) -> Path:
        """감사 기록(JSONL)."""
        return self.state_dir / f"events{self.sfx}.jsonl"

    @property
    def lock(self) -> Path:
        """같은 모드 tick 겹침 방지."""
        return self.state_dir / f"scaler{self.sfx}.lock"

    @property
    def stop(self) -> Path:
        """사람 정지 마커(두 모드 다)."""
        return self.state_dir / "STOP"

    @property
    def halt(self) -> Path:
        """자동 정지 마커."""
        return self.state_dir / f"HALT{self.sfx}"

    @property
    def retest_blocked(self) -> Path:
        """조정기가 띄운 재검사 job 이 안정 전에 끝났다(사람이 지운다)."""
        return self.state_dir / f"RETEST_BLOCKED{self.sfx}"


def hold_lock(path: Path) -> Any | None:
    """flock(배타·비차단). 못 잡으면 None."""
    path.parent.mkdir(parents=True, exist_ok=True)
    f = path.open("a+")
    try:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    return f


# ---------------------------------------------------------------- 조정기(관측 · 실행 · 기록)


class Scaler:
    """tick 한 번: 마커 → 관측 → 진행 중 전환·감시 job 정리 → 결정 → (--confirm) 실행 → 기록."""

    def __init__(self, p: Params, paths: Paths, sh: Shell | None = None, probe_image: str = "synth-speech-dev:0.1", read_prefix: str = "DB_RO_",
                 probe_timeout: int = 300, clock: Callable[[], float] = time.time) -> None:
        self.p, self.paths, self.sh = p, paths, sh or Shell()
        self.probe_image, self.read_prefix, self.probe_timeout, self.clock = probe_image, read_prefix, probe_timeout, clock
        self.mode = "CONFIRM" if paths.confirm else "DRY-RUN"
        self.me = whoami()
        self.state: dict[str, Any] = C.read_json(paths.state) or {}
        for k, v in (("zero_streak", 0), ("observe_failures", 0), ("start_failures", 0), ("watch", {}), ("submitted", []), ("inflight", None)):
            self.state.setdefault(k, v)
        self.stop_dir = ""

    # ---- 기록
    def save(self) -> None:
        """상태(원자적)."""
        self.state["updated_at"] = now_str(self.clock())
        C.write_json(self.paths.state, self.state)

    def record(self, kind: str, **kw: Any) -> dict[str, Any]:
        """감사 기록 한 줄 + 출력 한 줄."""
        rec = {"at": now_str(self.clock()), "mode": self.mode, "node": self.p.node, "event": kind, **kw}
        self.paths.state_dir.mkdir(parents=True, exist_ok=True)
        with self.paths.events.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        d = kw.get("decision") or {}
        print(f"[gpu_scaler {self.mode}] {kind} {d.get('action', '')} — {d.get('reason', kw.get('why', ''))}"[:600], flush=True)
        for w in d.get("warnings") or []:
            print(f"  경고: {w}", flush=True)
        return rec

    # ---- 관측
    def squeue(self) -> list[Job]:
        """내 job 목록. Raises: ObserveError."""
        rc, out, err = self.sh.run(["squeue", "-u", self.me, "-h", "-o", SQUEUE_FMT], 60)
        if rc != 0:
            raise ObserveError(f"squeue rc={rc}: {err.strip()[-200:]}")
        return parse_squeue(out, self.me)

    def probe(self) -> dict[str, Any]:
        """dev 이미지 컨테이너에서 `probe`(읽기 전용 DB) → JSON. 비밀은 0400 파일 마운트(인자·환경에 없음). Raises: ObserveError."""
        pa = self.paths
        vals = C.env_values(pa.env_file)
        keys = {f"{self.read_prefix}{k}": vals.get(f"{self.read_prefix}{k}", "") for k in C.DB_KEYS}
        if sum(1 for v in keys.values() if v) != len(C.DB_KEYS):
            raise ObserveError(f"{pa.env_file.name} 에 {self.read_prefix}HOST/PORT/USER/PASSWORD/NAME 5키가 다 있어야 한다")
        if keys[f"{self.read_prefix}HOST"] in C.LOOPBACK:
            raise ObserveError(f"{self.read_prefix}HOST 가 loopback — 컨테이너에서 닿지 않는다")
        secrets = {"DB_PASSWORD": keys[f"{self.read_prefix}PASSWORD"], "DB_USER": keys[f"{self.read_prefix}USER"]}
        tmp = Path(tempfile.mkdtemp(prefix="gpu-scaler-probe."))
        name = f"gpu_scaler_probe_{os.getpid()}"
        try:
            envf = tmp / "ro.env"
            fd = os.open(envf, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write("".join(f"{k}={v}\n" for k, v in keys.items()))
            envf.chmod(0o400)
            cmd = ["docker", "run", "--rm", "--init", "--name", name, "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp", "-e", "PYTHONDONTWRITEBYTECODE=1",
                   "--cpus=1", "--memory=2g", "-v", f"{pa.project}/src:/app/src:ro", "-v", f"{pa.config}:/app/config.yaml:ro", "-v", f"{envf}:/secrets/ro.env:ro",
                   "-w", "/app/src", self.probe_image, "python", "-m", "scripts.gpu_scaler", "probe", "--config", "/app/config.yaml", "--env-file", "/secrets/ro.env",
                   "--read-prefix", self.read_prefix]
            rc, out, err = self.sh.run(cmd, self.probe_timeout)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        if rc is None:
            self.sh.run(["docker", "rm", "-f", name], 60)
        obj = C.last_json(C.redact(out, secrets))
        if rc != 0 or not obj or "retest" not in obj or "synth" not in obj:
            raise ObserveError(f"probe 실패 rc={rc}: {C.redact(err, secrets).strip()[-300:]}")
        return obj

    def src_status(self) -> tuple[bool, str]:
        """qc_retest.sbatch 와 같은 검사(`git status --porcelain -- src` — 추적 안 된 파일도 더럽다). git 이 답하지 못하면 더러운 것으로 본다(fail-closed)."""
        rc, out, err = self.sh.run(["git", "-C", str(self.paths.project), "status", "--porcelain", "--", "src"], 60)
        if rc != 0:
            return True, f"git 으로 src/ 상태를 확인할 수 없다(rc={rc}): {err.strip()[-200:]}"
        lines = out.splitlines()
        return bool(lines), (f"{len(lines)}개: " + " · ".join(ln.strip() for ln in lines[:8])) if lines else ""

    def retest_stop_kind(self) -> str:
        """qc_retest STOP 마커가 조정기 것인가(내용·수정 시각이 기록과 같음) — 아니면 사람 것."""
        stop = self.paths.retest_dir / "STOP"
        if not stop.exists():
            return ""
        mine = self.state.get("retest_stop") or {}
        try:
            same = stop.read_text(encoding="utf-8") == mine.get("content") and stop.stat().st_mtime_ns == mine.get("mtime_ns")
        except OSError:
            same = False
        return "ours" if same else "human"

    def observe(self, jobs: list[Job], probe: Mapping[str, Any]) -> Obs:
        """관측 묶음(squeue 결과 + probe JSON + 파일)."""
        self.stop_dir = str(probe.get("stop_marker_dir") or "")
        now = self.clock()
        draining, stale = set(), []
        for j in jobs:
            if j.name == SYNTH and j.state == "RUNNING" and self.stop_dir:
                m = Path(self.stop_dir) / j.id
                if m.exists():
                    draining.add(j.id)
                    if now - m.stat().st_mtime > self.p.stop_timeout_sec:
                        stale.append(j.id)
        dirty, detail = self.src_status()
        try:
            rs = C.read_json(self.paths.retest_dir / "state.json") or {}
        except ValueError:
            rs = {"status": "unreadable"}
        rt, sy = probe["retest"], probe["synth"]
        return Obs(classify(jobs, self.p.node, draining), int(rt.get("requested", 0)), int(rt.get("queued", 0)), int(rt.get("waiting", 0)),
                   int(sy.get("pending_batches", 0)), int(sy.get("running_batches", 0)), float(sy.get("shortfall_h", 0.0)), dirty, detail, rs,
                   self.retest_stop_kind(), (self.paths.retest_dir / "HALT").exists(), self.paths.retest_blocked.exists(), stale)

    # ---- 진행 중 전환 · 감시
    def sacct(self, job: str) -> str:
        """끝난 job 의 상태|종료코드(못 읽으면 '?')."""
        rc, out, _ = self.sh.run(["sacct", "-j", job, "-X", "-n", "-P", "-o", "State,ExitCode"], 60)
        return out.strip().splitlines()[0] if rc == 0 and out.strip() else "?"

    def settle(self, jobs: list[Job]) -> list[str]:
        """조정기가 띄운 job 감시: 안정(settle_sec 이상 RUNNING)이면 감시 끝 · 그 전에 사라지면 실패(재검사면 RETEST_BLOCKED). 진행 중 전환이 끝났으면 지운다. 반환: 실패 사유들."""
        st, now, by = self.state, self.clock(), {j.id: j for j in jobs}
        fails = []
        for jid, w in list(st["watch"].items()):
            j = by.get(jid)
            if j is None:
                acct = self.sacct(jid)
                fails.append(f"조정기가 띄운 {w['role']} job {jid} 가 안정 전에 끝났다(sacct {acct})")
                if w["role"] == "retest":
                    C.write_json(self.paths.retest_blocked, {"at": now_str(now), "job": jid, "sacct": acct,
                                                              "hint": "qc_retest 로그(output/qc_eval/logs/retest_<job>.log)를 보고 원인을 고친 뒤 이 파일을 지운다"})
                del st["watch"][jid]
            elif j.state == "RUNNING" and (j.started_epoch() or now) <= now - self.p.settle_sec:
                del st["watch"][jid]
                st["start_failures"] = 0
                self.record("settled", job=jid, role=w["role"])
        inf = st.get("inflight")
        if inf:
            stop_alive = bool(inf.get("stop_job")) and inf["stop_job"] in by
            new = by.get(str(inf.get("new_job")))
            if not stop_alive and (new is None or new.state == "RUNNING"):
                self.record("transition_done", inflight=inf, new_state=new.state if new else "gone")
                st["inflight"] = None
        if fails:
            st["start_failures"] = int(st.get("start_failures", 0)) + len(fails)
        return fails

    # ---- 실행
    def allowed_cancel(self, job: str, view: View) -> bool:
        """scancel 허용: 돌고 있는 재검사 job 의 afterany 후속(PENDING) · 이 조정기가 제출해 기록한 job(PENDING) 뿐."""
        if job in {j.id for j in view.successors}:
            return True
        if job not in self.state.get("submitted", []):
            return False
        rc, out, _ = self.sh.run(["squeue", "-h", "-j", job, "-u", self.me, "-o", "%T|%u"], 60)
        return rc == 0 and out.strip() == f"PENDING|{self.me}"

    def do(self, step: dict[str, Any], view: View, made: list[str]) -> dict[str, Any]:
        """바꾸는 단계 하나(--confirm 에서만 불린다). 반환: 감사 기록용 결과(ok 포함)."""
        pa, k = self.paths, step["kind"]
        res: dict[str, Any] = {**step}
        if k in ("submit_synth", "submit_retest"):
            argv, extra = submit_cmd(k, pa.project, self.p.node, step.get("dep"))
            env = submit_env(os.environ, extra)
            check_cmd(argv, env)
            rc, out, err = self.sh.run(argv, 120, env=env, cwd=pa.project)
            jid = out.strip().split(";")[0]
            res.update(argv=argv, env_set=extra, rc=rc, out=out.strip()[-200:], err=err.strip()[-300:], ok=rc == 0 and bool(JOB_RE.fullmatch(jid)))
            if res["ok"]:
                res["new_job"] = jid
                made.append(jid)
                self.state["submitted"] = (self.state.get("submitted", []) + [jid])[-SUBMITTED_KEEP:]
                self.state["watch"][jid] = {"role": "synth" if k == "submit_synth" else "retest", "at": now_str(self.clock())}
        elif k == "graceful_stop":
            if not self.stop_dir or not SAFE_PATH_RE.fullmatch(self.stop_dir) or not SAFE_PATH_RE.fullmatch(str(pa.project)):
                raise SafetyError(f"정지 마커 폴더·프로젝트 경로 형식: {self.stop_dir!r}")
            argv = graceful_cmd(self.p.node, pa.project, self.stop_dir, step["job"], self.p.stop_wait_sec)
            check_cmd(argv)
            rc, out, err = self.sh.run(argv, self.p.stop_wait_sec + 90)
            # 0 = 다 빠짐 · 2 = 마커·TERM 은 보냈고 아직 빠지는 중(정상 — 다음 tick 이 squeue 로 확인).
            # 단 rc 0 이어도 「TERM →」 줄이 없으면 아무 작업자도 신호를 못 받았다(기동 중 · 다른 노드) — job 은 계속 돈다. 실패로 보고, 방금 생긴 정지 마커를 지운다
            # (대상은 마커가 없던 합성 job 이었다 — classify 가 draining 이 아닌 것만 고른다 — 그래서 그 마커는 이 단계가 만든 것이다).
            signalled = "TERM →" in out
            res.update(argv=argv, rc=rc, out=out.strip()[-300:], err=err.strip()[-300:], ok=rc in (0, 2) and signalled)
            if rc in (0, 2) and not signalled:
                mk = Path(self.stop_dir) / step["job"]
                res["nothing_signalled"] = True
                if mk.exists():
                    mk.unlink()
                    res["marker_removed"] = str(mk)
            self.state["watch"].pop(step["job"], None)
        elif k == "cancel_pending":
            if not self.allowed_cancel(step["job"], view):     # 되돌림(이번에 낸 job)도 같은 관문 — PENDING 이 아니면 취소하지 않는다
                raise SafetyError(f"scancel 거부: job {step['job']} 는 허용 대상(재검사 후속 · 조정기가 낸 PENDING)이 아니다")
            argv = ["scancel", step["job"]]
            check_cmd(argv)
            rc, out, err = self.sh.run(argv, 60)
            res.update(argv=argv, rc=rc, err=err.strip()[-300:], ok=rc == 0)
        elif k == "retest_stop":
            stop = pa.retest_dir / "STOP"
            content = f"gpu_scaler token={uuid.uuid4().hex} retest_job={step['job']} at={now_str(self.clock())}\n"
            try:
                fd = os.open(stop, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)      # 이미 있으면(사람 마커) 덮지 않는다
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(content)
                self.state["retest_stop"] = {"content": content, "mtime_ns": stop.stat().st_mtime_ns, "job": step["job"]}
                self.state["watch"].pop(step["job"], None)
                res.update(path=str(stop), ok=True)
            except OSError as e:
                res.update(path=str(stop), err=type(e).__name__, ok=False)
        elif k == "retest_unstop":
            stop = pa.retest_dir / "STOP"
            if self.retest_stop_kind() != "ours":
                raise SafetyError("qc_retest STOP 이 조정기 것이 아니다 — 지우지 않는다")
            stop.unlink()
            self.state.pop("retest_stop", None)
            res.update(path=str(stop), ok=True)
        else:
            raise SafetyError(f"모르는 단계 {k}")
        return res

    def execute(self, d: Decision, view: View) -> tuple[list[dict[str, Any]], bool]:
        """결정의 단계를 순서대로. 하나라도 실패하면 멈추고, 정지 단계가 실패했으면 이번에 낸 PENDING job 을 되돌린다(scancel — 조정기가 낸 것만)."""
        out: list[dict[str, Any]] = []
        made: list[str] = []
        for step in d.steps:
            try:
                r = self.do(step, view, made)
            except SafetyError as e:
                r = {**step, "ok": False, "safety": str(e)}
            out.append(r)
            if not r["ok"]:
                if step["kind"] == "graceful_stop":
                    for jid in made:
                        try:
                            out.append({**self.do({"kind": "cancel_pending", "job": jid, "why": "되돌림 — 정지 실패"}, view, made), "rollback": True})
                        except SafetyError as e:
                            out.append({"kind": "cancel_pending", "job": jid, "rollback": True, "ok": False, "safety": str(e)})
                        self.state["watch"].pop(jid, None)
                return out, False
        stop_job = next((s.get("job") for s in d.steps if s["kind"] in ("graceful_stop", "retest_stop")), None)
        self.state["last_transition_at"] = self.clock()
        self.state["inflight"] = {"kind": d.action, "stop_job": stop_job, "new_job": made[-1] if made else None, "at": now_str(self.clock())}
        return out, True

    # ---- tick
    def halt(self, reason: str) -> int:
        """자동 정지 마커(사람이 지운다)."""
        C.write_json(self.paths.halt, {"at": now_str(self.clock()), "reason": reason, "mode": self.mode})
        self.state["status"] = "halted"
        self.save()
        self.record("halt", why=reason)
        return EXIT_HALTED

    def tick(self) -> int:
        """한 번 보고 한 번 결정한다."""
        pa, st = self.paths, self.state
        for m in (pa.stop, pa.halt):
            if m.exists():
                self.record("refused", why=f"정지 마커 {m}")
                return EXIT_REFUSED
        if st.get("status") == "halted":     # 사람이 HALT 를 지웠다 — 연속 실패를 0 으로
            st.update(status="running", observe_failures=0, start_failures=0)
            self.record("restart", why="HALT 마커가 지워짐")
        try:
            jobs = self.squeue()
            probe = self.probe()
            obs = self.observe(jobs, probe)
        except ObserveError as e:
            st["observe_failures"] = int(st.get("observe_failures", 0)) + 1
            self.save()
            self.record("observe_failed", why=str(e), consecutive=st["observe_failures"])
            return self.halt(f"관측 연속 실패 {st['observe_failures']}번 — {e}") if st["observe_failures"] >= self.p.max_fails else EXIT_OK
        st["observe_failures"] = 0
        st["zero_streak"] = int(st.get("zero_streak", 0)) + 1 if obs.demand == 0 else 0
        fails = self.settle(jobs) if pa.confirm else []
        obs.retest_blocked = pa.retest_blocked.exists()     # settle 이 방금 RETEST_BLOCKED 를 썼을 수 있다
        d = decide(obs, st, self.p, self.clock())
        d.warnings += fails
        results: list[dict[str, Any]] = []
        ok = True
        if d.steps:
            if pa.confirm:
                results, ok = self.execute(d, obs.view)
                if not ok:
                    st["start_failures"] = int(st.get("start_failures", 0)) + 1
            else:
                results = [self.preview(s) for s in d.steps]
        st["last"] = {"at": now_str(self.clock()), "action": d.action, "reason": d.reason, "flex": d.flex, "ok": ok}
        self.save()
        self.record("tick", inputs=obs.inputs() | {"zero_streak": st["zero_streak"]}, decision=asdict(d), results=results, ok=ok)
        if int(st.get("start_failures", 0)) >= self.p.max_fails:
            return self.halt(f"전환·기동 연속 실패 {st['start_failures']}번 — 감사 기록 {pa.events} 를 본다")
        return EXIT_OK

    def preview(self, step: dict[str, Any]) -> dict[str, Any]:
        """dry-run: 실행할 명령만(아무것도 바꾸지 않는다)."""
        k, pa = step["kind"], self.paths
        if k in ("submit_synth", "submit_retest"):
            argv, extra = submit_cmd(k, pa.project, self.p.node, step.get("dep"))
            return {**step, "argv": argv, "env_set": extra, "dry_run": True}
        if k == "graceful_stop":
            return {**step, "argv": graceful_cmd(self.p.node, pa.project, self.stop_dir or "<stop_marker_dir>", step["job"], self.p.stop_wait_sec), "dry_run": True}
        if k == "cancel_pending":
            return {**step, "argv": ["scancel", step["job"]], "dry_run": True}
        return {**step, "path": str(pa.retest_dir / "STOP"), "dry_run": True}


# ---------------------------------------------------------------- probe (컨테이너 — 읽기 전용 DB)

RETRY_STATE_SQL = ("SELECT retry_state, COUNT(*) AS n FROM utt_failures WHERE retry_state IN ('requested', 'queued') AND LEFT(requested_by, 3) = 'qc:'"
                   " GROUP BY retry_state")
RUNNING_SQL = "SELECT COUNT(*) AS n FROM batches WHERE infra_id=%s AND status='synth_running'"


def probe_db(db: Any, infra_id: str, target_hours_per_speaker: float) -> dict[str, Any]:
    """읽기 전용 SELECT 만 — 재검사 대상(requested·queued·재합성 끝·미측정)과 합성 대기(pending 배치·부족분)."""
    from lib import repo
    from lib.bins import deficit_sec, speaker_quota_sec
    from scripts.qc_retest import retest_stats

    by = {r["retry_state"]: int(r["n"]) for r in db.call_with_retry(lambda cur: (cur.execute(RETRY_STATE_SQL), list(cur.fetchall()))[1])}
    stats = retest_stats(db)
    running = db.call_with_retry(lambda cur: (cur.execute(RUNNING_SQL, (infra_id,)), cur.fetchone())[1])
    rows: dict[str, list[Any]] = {}
    for s in repo.speaker_bin_state(db, infra_id):
        rows.setdefault(s.speaker_id, []).append(s.row)
    quota = speaker_quota_sec(target_hours_per_speaker)
    deficits = [deficit_sec(rs, quota) for rs in rows.values()]
    return {"retest": {"requested": by.get("requested", 0), "queued": by.get("queued", 0), "waiting": int(stats["waiting_retest"]), "stats": stats},
            "synth": {"pending_batches": int(repo.count_pending(db, infra_id)), "running_batches": int(running["n"] or 0),
                      "shortfall_h": round(sum(deficits) / 3600.0, 1), "speakers_short": sum(1 for x in deficits if x > 0)}}


def cmd_probe(args: argparse.Namespace) -> int:
    """컨테이너 안 — 읽기 전용 세션으로 probe_db 를 돌려 JSON 한 줄. 종료 코드: 0 · 2 설정 · 3 DB 불가."""
    from lib.config import load_config, load_db_creds
    from lib.errors import ConfigError, DBUnavailable
    from scripts.purge_trial import make_readonly_db

    try:
        cfg = load_config(args.config, env_path=args.env_file)
        creds = load_db_creds(args.read_prefix)
    except (ConfigError, OSError, ValueError) as e:
        print(f"설정 오류: {type(e).__name__}", file=sys.stderr)
        return EXIT_CONFIG
    db = make_readonly_db(creds, cfg.db.retry_max_sec)
    try:
        out = probe_db(db, cfg.infra.infra_id, cfg.planner.target_hours_per_speaker)
    except DBUnavailable as e:
        print(f"DB 불가: {type(e).__name__}", file=sys.stderr)
        return 3
    finally:
        db.close()
    out["stop_marker_dir"] = cfg.slurm.stop_marker_dir or f"{cfg.infra.storage_root}/_control/stop"
    print(json.dumps(out, ensure_ascii=False), flush=True)
    return EXIT_OK


# ---------------------------------------------------------------- CLI


def build(args: argparse.Namespace, confirm: bool) -> tuple[Params, Paths]:
    """인자 → Params·Paths. Raises: ValueError(값 오류)."""
    project = Path(args.project)
    p = Params(node=args.node, threshold=args.retest_threshold, release_cycles=args.release_cycles, min_interval_sec=args.min_interval_min * 60.0,
               synth_min_pending=args.synth_min_pending, chains_expected=args.chains_expected, max_fails=args.max_fails, stop_wait_sec=args.stop_wait_sec,
               settle_sec=args.settle_min * 60.0, stop_timeout_sec=args.stop_timeout_min * 60.0)
    if not NODE_RE.fullmatch(p.node):
        raise ValueError(f"node 형식: {p.node!r}")
    if min(p.threshold, p.release_cycles, p.synth_min_pending, p.max_fails) < 1 or min(p.min_interval_sec, p.stop_wait_sec, p.settle_sec, p.stop_timeout_sec) < 0:
        raise ValueError("임계·주기·상한은 1 이상, 시간은 0 이상")
    pa = Paths(project, Path(args.state_dir or project / "output" / "qc_eval" / "scaler"), Path(args.retest_dir or project / "output" / "qc_eval" / "retest"),
               Path(args.env_file or project / ".env"), Path(args.config or project / "config.yaml"), confirm)
    return p, pa


def cmd_tick(args: argparse.Namespace) -> int:
    """`tick` — 한 번 보고 한 번 결정."""
    try:
        p, pa = build(args, args.confirm)
    except ValueError as e:
        print(f"[gpu_scaler] 설정 오류: {e}", flush=True)
        return EXIT_CONFIG
    lock = hold_lock(pa.lock)
    if lock is None:
        print(f"[gpu_scaler] 같은 모드의 tick 이 이미 돈다(잠금 {pa.lock})", flush=True)
        return EXIT_REFUSED
    try:
        try:
            sc = Scaler(p, pa, probe_image=args.probe_image, read_prefix=args.read_prefix, probe_timeout=args.probe_timeout_sec)
        except ValueError as e:
            print(f"[gpu_scaler] 상태 파일을 읽을 수 없다: {e}", flush=True)
            return EXIT_CONFIG
        return sc.tick()
    finally:
        lock.close()


def cmd_status(args: argparse.Namespace) -> int:
    """상태 파일과 마지막 결정을 보인다(아무것도 바꾸지 않는다)."""
    _, pa = build(args, not args.dry_run)
    try:
        st = C.read_json(pa.state)
    except ValueError as e:
        print(f"상태 파일을 읽을 수 없다 {pa.state}: {e}")
        return EXIT_CONFIG
    if st is None:
        print(f"상태 없음: {pa.state}")
        return EXIT_OK
    markers = [str(m) for m in (pa.stop, pa.halt, pa.retest_blocked) if m.exists()]
    if args.json:
        print(json.dumps({**st, "markers": markers}, ensure_ascii=False, default=str))
        return EXIT_OK
    last = st.get("last") or {}
    print(f"gpu_scaler [{'CONFIRM' if pa.confirm else 'DRY-RUN'}] 갱신 {st.get('updated_at', '-')} · 재검사 대상 0 연속 {st.get('zero_streak', 0)} 주기"
          f" · 관측 실패 {st.get('observe_failures', 0)} · 기동 실패 {st.get('start_failures', 0)}")
    print(f"  마지막: {last.get('at', '-')} {last.get('action', '-')} (유동 칸 {last.get('flex', '-')}) — {last.get('reason', '-')}")
    lt = st.get("last_transition_at")
    print(f"  마지막 전환: {now_str(float(lt)) if lt else '없음'} · 진행 중: {st.get('inflight') or '없음'} · 감시 중: {st.get('watch') or '없음'}")
    for m in markers:
        print(f"  마커: {m} — 원인을 확인한 뒤 사람이 지운다")
    return EXIT_OK


def add_common(ap: argparse.ArgumentParser) -> None:
    """tick·status 공통 인자."""
    ap.add_argument("--project", default=os.environ.get("PROJECT") or str(PROJECT_DEFAULT))
    ap.add_argument("--state-dir", default=None, help="기본 <project>/output/qc_eval/scaler")
    ap.add_argument("--retest-dir", default=None, help="qc_retest 상태 폴더(기본 <project>/output/qc_eval/retest)")
    ap.add_argument("--env-file", default=None, help="기본 <project>/.env(DB_RO_ 5키만 읽는다)")
    ap.add_argument("--config", default=None, help="기본 <project>/config.yaml")
    ap.add_argument("--node", default="gpu-node")
    ap.add_argument("--retest-threshold", type=int, default=1, help="재검사 대상이 이 이상이면 재검사 job 을 되살린다")
    ap.add_argument("--release-cycles", type=int, default=3, help="재검사 대상 0 이 이 주기 연속이면 재검사를 끝낼 수 있다(히스테리시스)")
    ap.add_argument("--min-interval-min", type=float, default=20.0, help="전환 사이 최소 간격(분)")
    ap.add_argument("--synth-min-pending", type=int, default=1, help="합성 대기 = pending 배치가 이 이상")
    ap.add_argument("--chains-expected", type=int, default=6)
    ap.add_argument("--max-fails", type=int, default=3, help="관측·기동 연속 실패 이 횟수면 HALT")
    ap.add_argument("--stop-wait-sec", type=int, default=60, help="graceful_stop.sh --wait(넘기면 「빠지는 중」으로 보고 다음 tick 이 확인)")
    ap.add_argument("--settle-min", type=float, default=30.0, help="조정기가 띄운 job 이 이만큼 돌면 「안정」(그 전에 끝나면 실패)")
    ap.add_argument("--stop-timeout-min", type=float, default=60.0, help="정지 마커가 이보다 오래 남은 합성 job 은 경고")


def main(argv: list[str] | None = None) -> int:
    """CLI."""
    ap = argparse.ArgumentParser(prog="gpu_scaler", description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tick", help="한 번 보고 한 번 결정(기본 dry-run)")
    add_common(t)
    t.add_argument("--confirm", action="store_true", help="실제로 Slurm 을 바꾼다(없으면 dry-run — 명령만 출력·기록)")
    t.add_argument("--probe-image", default="synth-speech-dev:0.1")
    t.add_argument("--read-prefix", default="DB_RO_")
    t.add_argument("--probe-timeout-sec", type=int, default=300)
    s = sub.add_parser("status", help="마지막 결정·진행 중 전환")
    add_common(s)
    s.add_argument("--dry-run", action="store_true", help="dry-run 상태를 본다")
    s.add_argument("--json", action="store_true")
    pr = sub.add_parser("probe", help="(컨테이너 안) 읽기 전용 DB 지표 — tick 이 부른다")
    pr.add_argument("--config", required=True)
    pr.add_argument("--env-file", required=True)
    pr.add_argument("--read-prefix", default="DB_RO_")
    args = ap.parse_args(argv)
    if args.cmd == "probe":
        return cmd_probe(args)
    if args.cmd == "status":
        return cmd_status(args)
    return cmd_tick(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
