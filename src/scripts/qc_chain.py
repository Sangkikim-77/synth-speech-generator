'품질 평가 체인'

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_DEFAULT = Path(__file__).resolve().parents[2]
TERMINAL = ("stopped", "done", "stalled", "failed", "gpu_busy", "pin_mismatch")
ALIVE = ("RUNNING", "PENDING", "CONFIGURING", "SUSPENDED", "REQUEUED", "REQUEUE_HOLD", "REQUEUE_FED", "RESIZING", "SIGNALING", "STAGE_OUT", "UNKNOWN")
EXIT_OK, EXIT_HALTED, EXIT_CONFIG, EXIT_TERM = 0, 1, 2, 143
RC_CONFIG, RC_GPU_BUSY = 2, 6
EV_RE = re.compile(r"[A-Za-z0-9._-]{1,32}")
SHARD_RE = re.compile(r"[A-Za-z0-9_-]{1,32}")
PREFIX_RE = re.compile(r"[A-Z][A-Z0-9_]{0,15}_")
QC_KINDS = ("tail", "repeat", "collapse")
PROGRESS_RE = re.compile(r"run (\d+): (\d+)/(\d+) \(([\d.]+) utt/s\)")
RUN_ID_RE = re.compile(r"plan 끝: RUN_ID=(\d+)")
# 라운드 스크립트에 넘기지 않는 키 — 체인이 정하거나(모드·암·화자·라운드 크기), 전수 라운드의 의미를 바꾼다(비복원 끄기·상한·위험 암)
ROUND_DENY = frozenset({"RUN_ID", "EVAL_VERSION", "DRY_RUN", "MAX_UTTS", "BUDGET", "LIMIT_SPEAKERS", "RISK_SPEAKERS_FILE", "RISK_FROM_RUN",
                        "RISK_MAX_PER_SPEAKER", "RISK_ALL", "NO_EXCLUDE_MEASURED", "ARM", "SPEAKERS_FILE", "N_PER_SPEAKER", "NOTE", "CREATED_BY", "RUN_CPUS",
                        "THRESHOLD_VERSION"})
MEASURE_KEYS = ("DTYPE", "HEAD_SEC", "MAX_NEW_TOKENS", "MODEL")   # 측정 의미(어댑터 identity) — eval_version 안에서 고정
CODE_FILES = ("lib/qc_metrics.py", "lib/qc_asr.py", "lib/qc_whisper_gpu.py", "lib/qc_whisper_cpu.py", "lib/qc_repo.py", "lib/qc_sampler.py",
              "scripts/qc_eval.py")   # 라운드마다 sha256 을 기록만 한다(바뀌면 알림 — 고정값이 같으면 계속)
DB_KEYS = ("HOST", "PORT", "USER", "PASSWORD", "NAME")
LOOPBACK = ("127.0.0.1", "localhost", "::1")
PROBE_CODE = (   # 판 기본값·있는 판·판마다 임계표 sha256·qc_eval 에 판 선택 인자(--threshold-version)가 있는지·어댑터 이름/판
    "import hashlib, json\n"
    "from pathlib import Path\n"
    "from lib import qc_metrics as m\n"
    "from lib.qc_whisper_gpu import WhisperGpuAdapter as A\n"
    "d = lambda t: hashlib.sha256(json.dumps(t, sort_keys=True).encode()).hexdigest()\n"
    "print(json.dumps({'threshold_version': m.THRESHOLD_VERSION, 'metrics_version': m.METRICS_VERSION, 'available': sorted(m.THRESHOLDS),\n"
    "  'thresholds_sha256': {str(v): d(t) for v, t in m.THRESHOLDS.items()},\n"
    "  'selectable': '--threshold-version' in Path('scripts/qc_eval.py').read_text(encoding='utf-8'),\n"
    "  'retry_selectable': '--threshold-version' in Path('scripts/qc_mark_retry.py').read_text(encoding='utf-8'),\n"
    "  'adapter': {'name': A.name, 'version': A.version}}))\n"
)


class ChainError(Exception):
    """설정·고정값·준비 오류(체인을 시작하지 않거나 그 라운드를 실패로 센다)."""


def now_str() -> str:
    """사람이 읽는 지금 시각(노드 지역 시간)."""
    return time.strftime("%Y-%m-%d %H:%M:%S")


def read_json(path: Path) -> dict[str, Any] | None:
    """JSON 파일 → dict. 없으면 None."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def write_json(path: Path, obj: Any) -> None:
    """원자적으로 쓴다(임시 파일 → rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def last_json(text: str) -> dict[str, Any] | None:
    """출력에서 마지막으로 읽히는 JSON 객체 한 줄."""
    for line in reversed(text.splitlines()):
        s = line.strip()
        if s.startswith("{"):
            try:
                obj = json.loads(s)
            except ValueError:
                continue
            if isinstance(obj, dict):
                return obj
    return None


def env_values(path: Path) -> dict[str, str]:
    """.env 의 `KEY=VAL` 줄 → dict(값은 출력하지 않는다). 파일이 없으면 빈 dict."""
    out: dict[str, str] = {}
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return out
    for line in text.splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def db_secrets(env_src: Path, prefix: str) -> dict[str, str]:
    """`<prefix>HOST/PORT/USER/PASSWORD/NAME` 5키 → `DB_*` 이름(qc_mark_retry 가 읽는 config db.env_prefix)으로. Raises: ChainError(값 없음·loopback — 값은 싣지 않는다)."""
    vals = env_values(env_src)
    got = {f"DB_{k}": vals.get(f"{prefix}{k}", "") for k in DB_KEYS}
    n = sum(1 for v in got.values() if v)
    if n != len(DB_KEYS):
        raise ChainError(f"{env_src.name} 에 {prefix}HOST/PORT/USER/PASSWORD/NAME 5키가 다 있어야 한다(값 있는 키 {n}개)")
    if got["DB_HOST"] in LOOPBACK:
        raise ChainError(f"{prefix}HOST 가 loopback 이다 — 컨테이너(bridge)에서 DB 에 닿지 않는다")
    return got


def redact(text: str, secrets: Mapping[str, str]) -> str:
    """비밀 값(PASSWORD·USER)이 출력에 섞였으면 가린다."""
    for k in ("DB_PASSWORD", "DB_USER"):
        v = secrets.get(k)
        if v and len(v) >= 3:
            text = text.replace(v, "***")
    return text


def code_digest(src_root: Path, files: tuple[str, ...] = CODE_FILES) -> dict[str, str]:
    """측정에 관여하는 코드 파일의 sha256 앞 12자(없으면 'missing')."""
    out: dict[str, str] = {}
    for rel in files:
        p = src_root / rel
        out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()[:12] if p.is_file() else "missing"
    return out


def read_census(path: Path) -> dict[str, int] | None:
    """plan 이 쓴 speakers.tsv → {population, pool, planned, speakers} 합. 없으면 None."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()[1:]
    except FileNotFoundError:
        return None
    tot = {"population": 0, "pool": 0, "planned": 0, "speakers": 0}
    for line in lines:
        parts = line.split("\t")
        if len(parts) >= 4 and parts[1].isdigit():
            tot["population"] += int(parts[1])
            tot["pool"] += int(parts[2])
            tot["planned"] += int(parts[3])
            tot["speakers"] += 1
    return tot


def _int_env(env: Mapping[str, str], key: str, default: int, minimum: int = 0) -> int:
    """정수 환경변수(비었으면 default). Raises: ChainError."""
    raw = env.get(key, "")
    if raw == "":
        return default
    if not raw.isdigit() or int(raw) < minimum:
        raise ChainError(f"{key} 는 {minimum} 이상의 정수여야 한다: {raw!r}")
    return int(raw)


# ---------------------------------------------------------------- Slurm


def job_state(job_id: str | None, tries: int = 3) -> str:
    """squeue 로 본 job 상태(RUNNING·PENDING …). 끝나 목록에 없으면 ''. squeue 가 계속 실패하면 'UNKNOWN'(살아 있는 것으로 다룬다 — 이중 실행 방지)."""
    if not job_id:
        return ""
    for i in range(tries):
        try:
            r = subprocess.run(["squeue", "-h", "-j", str(job_id), "-o", "%T"], capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            r = None
        if r is not None:
            if r.returncode == 0:
                lines = r.stdout.strip().splitlines()
                return lines[0].strip() if lines else ""
            if "Invalid job id" in r.stderr:
                return ""
        if i + 1 < tries:
            time.sleep(2)
    return "UNKNOWN"


def scancel(job_id: str) -> bool:
    """scancel 한 번(성공 여부)."""
    try:
        return subprocess.run(["scancel", str(job_id)], capture_output=True, text=True, timeout=60).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


# ---------------------------------------------------------------- 설정


@dataclass
class Cfg:
    """체인 설정(환경변수에서)."""

    project: Path
    eval_version: str
    shard: str
    speakers_file: Path
    n_per_speaker: int
    threshold_version: int | None
    resume_run_id: int | None
    max_fails: int
    gpu_busy_max: int
    fail_sleep_sec: int
    round_timeout_sec: int
    term_grace_sec: int
    resubmit: bool
    chain_time: str
    notify: bool
    retry_dryrun: bool
    retry_kinds: str
    retry_image: str
    retry_db_prefix: str
    retry_timeout_sec: int
    image: str
    chain_dir: Path
    stop_file: Path
    qc_out_dir: Path
    env_src: Path
    synth: Path
    round_script: Path
    chain_script: Path
    run_cpus: int
    job: str
    node: str
    job_name: str
    measure: dict[str, str]

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> Cfg:
        """환경변수 → Cfg. Raises: ChainError."""
        project = Path(env.get("PROJECT") or PROJECT_DEFAULT)
        ev, shard = env.get("EVAL_VERSION", ""), env.get("SHARD", "")
        if not EV_RE.fullmatch(ev):
            raise ChainError(f"EVAL_VERSION 은 1~32자 [A-Za-z0-9._-] 여야 한다: {ev!r}")
        if not SHARD_RE.fullmatch(shard):
            raise ChainError(f"SHARD 는 1~32자 [A-Za-z0-9_-] 여야 한다: {shard!r}")
        spk = Path(env.get("SPEAKERS_FILE") or project / "output" / "qc_eval" / "shards" / f"{shard}.txt")
        if not spk.is_absolute() or not spk.is_file():
            raise ChainError(f"SPEAKERS_FILE 은 있는 절대경로 파일이어야 한다: {spk}")
        tv = env.get("THRESHOLD_VERSION", "")
        if tv and not tv.isdigit():
            raise ChainError(f"THRESHOLD_VERSION 은 정수: {tv!r}")
        rr = env.get("RESUME_RUN_ID", "")
        if rr and not rr.isdigit():
            raise ChainError(f"RESUME_RUN_ID 는 정수: {rr!r}")
        kinds = env.get("RETRY_KINDS", "tail,repeat")
        if not kinds or any(k not in QC_KINDS for k in kinds.split(",")):
            raise ChainError(f"RETRY_KINDS 는 {QC_KINDS} 중(쉼표): {kinds!r}")
        prefix = env.get("RETRY_DB_PREFIX", "DB_RO_")
        if not PREFIX_RE.fullmatch(prefix):
            raise ChainError(f"RETRY_DB_PREFIX 형식: {prefix!r}")
        job = env.get("SLURM_JOB_ID", "")
        chain_dir = Path(env.get("CHAIN_DIR") or project / "output" / "qc_eval" / "chain")
        return cls(
            project=project, eval_version=ev, shard=shard, speakers_file=spk,
            n_per_speaker=_int_env(env, "N_PER_SPEAKER", 500, 1), threshold_version=int(tv) if tv else None,
            resume_run_id=int(rr) if rr else None, max_fails=_int_env(env, "MAX_FAILS", 3, 1), gpu_busy_max=_int_env(env, "GPU_BUSY_MAX", 3, 1),
            fail_sleep_sec=_int_env(env, "FAIL_SLEEP_SEC", 120), round_timeout_sec=_int_env(env, "ROUND_TIMEOUT_SEC", 86400, 1),
            term_grace_sec=_int_env(env, "TERM_GRACE_SEC", 90, 1), resubmit=env.get("RESUBMIT", "1") == "1" and bool(job),
            chain_time=env.get("CHAIN_TIME", ""), notify=env.get("NOTIFY_TEAMS", "1") == "1", retry_dryrun=env.get("RETRY_DRYRUN", "1") == "1",
            retry_kinds=kinds, retry_image=env.get("RETRY_IMAGE", "synth-speech-dev:0.1"), retry_db_prefix=prefix,
            retry_timeout_sec=_int_env(env, "RETRY_TIMEOUT_SEC", 1800, 1), image=env.get("IMAGE", "synth-speech-bench:0.1"),
            chain_dir=chain_dir, stop_file=Path(env.get("STOP_FILE") or project / "output" / "qc_eval" / "STOP"), qc_out_dir=Path(env.get("OUT_DIR") or project / "output" / "qc"), env_src=Path(env.get("ENV_SRC") or project / ".env"),
            synth=Path(env.get("SYNTH") or "/data/synth_speech"),
            round_script=Path(env.get("ROUND_SCRIPT") or project / "slurm" / "qc_eval_gpu.sbatch"),
            chain_script=Path(env.get("CHAIN_SCRIPT") or project / "slurm" / "qc_chain.sbatch"),
            run_cpus=_int_env(env, "RUN_CPUS", _int_env(env, "SLURM_CPUS_PER_TASK", 6, 1), 1),
            job=job or f"manual{os.getpid()}", node=env.get("SLURMD_NODENAME") or (os.uname().nodename.split(".")[0] if job else ""),
            job_name=env.get("SLURM_JOB_NAME", "qc-chain"), measure={k: env.get(k, "") for k in MEASURE_KEYS},
        )

    @property
    def ev_dir(self) -> Path:
        """이 eval_version 의 체인 폴더."""
        return self.chain_dir / self.eval_version

    def markers(self) -> list[Path]:
        """정지 마커 후보(하나라도 있으면 다음 라운드를 올리지 않는다)."""
        return [self.stop_file, self.ev_dir / "STOP", self.ev_dir / f"STOP.{self.shard}"]


# ---------------------------------------------------------------- 체인


@dataclass
class RoundResult:
    """라운드 스크립트 한 번의 결과(출력에서 읽은 것)."""

    rc: int = -1
    run_id: int | None = None
    plan: dict[str, Any] | None = None
    run: dict[str, Any] | None = None
    dry: dict[str, Any] | None = None
    timed_out: bool = False
    terminated: bool = False
    abort: str | None = None      # plan 이 고정값과 다른 측정 임계판을 기록했다 — 라운드를 바로 끊는다


class Chain:
    """shard 하나의 체인 — 상태 파일을 읽고 라운드를 반복한다."""

    def __init__(self, cfg: Cfg) -> None:
        self.cfg = cfg
        self.state_path = cfg.ev_dir / f"{cfg.shard}.state.json"
        self.events_path = cfg.ev_dir / f"{cfg.shard}.events.jsonl"
        self.pin_path = cfg.ev_dir / "pin.json"
        self.state: dict[str, Any] = read_json(self.state_path) or {
            "eval_version": cfg.eval_version, "shard": cfg.shard, "speakers_file": str(cfg.speakers_file), "status": "new",
            "rounds": [], "consecutive_failures": 0, "gpu_busy": 0, "job_starts": 0}
        self.term_requested = False
        self.pinned_tv: int | None = None     # 이 eval_version 의 측정 임계판(고정값)
        self.round_tv: str | None = None      # 라운드 스크립트에 넘길 THRESHOLD_VERSION(qc_eval 에 판 선택 인자가 있을 때만)
        self.retry_tv: str | None = None      # 재시도 dry-run 에 넘길 --threshold-version(qc_mark_retry 에 그 인자가 있을 때만 — 없으면 그 도구는 판 1 라운드만 읽는다)
        self._lock = threading.Lock()
        self._last_progress_save = 0.0

    # ---- 기록
    def save(self) -> None:
        """상태 파일(원자적)."""
        with self._lock:
            self.state["updated_at"] = now_str()
            write_json(self.state_path, self.state)

    def event(self, kind: str, **kw: Any) -> None:
        """감사 기록 한 줄(JSONL) + 로그."""
        rec = {"at": now_str(), "job": self.cfg.job, "event": kind, **kw}
        self.cfg.ev_dir.mkdir(parents=True, exist_ok=True)
        with self.events_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        print(f"[qc_chain {self.cfg.shard}] {kind} {json.dumps(kw, ensure_ascii=False, default=str)}", flush=True)

    def notify(self, title: str, lines: list[str]) -> None:
        """Teams(Power Automate 웹훅) — 주소는 ENV_SRC 의 TEAMS_WEBHOOK_URL, 출력하지 않는다. 실패해도 체인은 계속한다(retry 3 · timeout 30 s)."""
        base = {"title": title, "lines": lines}
        if not self.cfg.notify:
            self.event("notify", sent=False, why="NOTIFY_TEAMS=0", **base)
            return
        url = env_values(self.cfg.env_src).get("TEAMS_WEBHOOK_URL", "")
        if not url:
            self.event("notify", sent=False, why="TEAMS_WEBHOOK_URL 없음", **base)
            return
        card = {"$schema": "http://adaptivecards.io/schemas/adaptive-card.json", "type": "AdaptiveCard", "version": "1.4",
                "body": [{"type": "TextBlock", "text": title, "weight": "Bolder", "size": "Medium", "wrap": True}]
                + [{"type": "TextBlock", "text": ln, "wrap": True} for ln in lines]}
        payload = {"type": "message", "text": "**" + title + "**\n\n" + "\n\n".join(lines),
                   "attachments": [{"contentType": "application/vnd.microsoft.card.adaptive", "content": card}]}
        why = ""
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    self.event("notify", sent=True, http=r.status, **base)
                    return
            except Exception as e:  # noqa: BLE001 — 알림 실패는 체인을 멈추지 않는다. 예외 문면은 주소를 담을 수 있어 싣지 않는다(종류·HTTP 코드만)
                why = type(e).__name__ + (f" {e.code}" if isinstance(getattr(e, "code", None), int) else "")
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
        self.event("notify", sent=False, why=why, **base)

    def sleep(self, sec: float) -> None:
        """TERM 이 오면 바로 깨는 sleep."""
        end = time.monotonic() + sec
        while not self.term_requested and time.monotonic() < end:
            time.sleep(min(1.0, max(0.0, end - time.monotonic())))

    def stop_marker(self) -> Path | None:
        """있는 정지 마커."""
        return next((p for p in self.cfg.markers() if p.exists()), None)

    # ---- 후속 job
    def ensure_successor(self) -> None:
        """후속 job(afterany:<나>)이 대기 중이 아니면 제출한다(재큐로 다시 시작해도 하나만)."""
        sj = self.state.get("successor_job")
        if sj and sj != self.cfg.job and job_state(sj) == "PENDING":
            self.event("successor_kept", successor=sj)
            return
        env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "SBATCH_", "SRUN_"))}
        args = ["sbatch", "--parsable", f"--dependency=afterany:{self.cfg.job}", f"--job-name={self.cfg.job_name}"]
        if self.cfg.node:
            args.append(f"--nodelist={self.cfg.node}")
        if self.cfg.chain_time:
            args.append(f"--time={self.cfg.chain_time}")
        args += ["--export=ALL", str(self.cfg.chain_script)]
        try:
            r = subprocess.run(args, env=env, capture_output=True, text=True, timeout=120, cwd=self.cfg.project)
            jid = r.stdout.strip().split(";")[0]
            ok = r.returncode == 0 and jid.isdigit()
        except (OSError, subprocess.TimeoutExpired):
            ok, jid = False, ""
        self.state["successor_job"] = jid if ok else None
        self.save()
        self.event("successor_submitted" if ok else "successor_submit_failed", successor=jid if ok else None, args=args[1:])
        if not ok:
            self.notify(f"[QC 체인] {self.cfg.eval_version} {self.cfg.shard} 후속 job 제출 실패",
                        [f"job {self.cfg.job} 의 시간 상한에서 체인이 멈춘다 — 라운드는 계속 돈다(이 job 안). 필요하면 같은 설정으로 다시 제출"])

    def remove_containers(self, job: str) -> None:
        """비정상 종료한 앞 시도의 컨테이너(이름에 그 job id)를 지운다 — 그 job 의 GPU 는 Slurm 이 이미 거뒀으므로 남은 컨테이너는 남의 GPU 를 쓴다(같은 노드의 docker 만 보인다)."""
        names = [f"qc_plan_{job}", f"qc_run_{job}", f"qc_retry_{job}", f"qc_chain_probe_{job}"]
        try:
            rc = subprocess.run(["docker", "rm", "-f", *names], capture_output=True, text=True, timeout=120).returncode
        except (OSError, subprocess.TimeoutExpired):
            rc = None
        self.event("orphan_cleanup", job=job, names=names, rc=rc)

    def cancel_successor(self) -> None:
        """대기 중인 후속 job 을 취소한다(체인이 끝났을 때)."""
        sj = self.state.get("successor_job")
        if sj and sj != self.cfg.job and job_state(sj) == "PENDING":
            self.event("successor_cancelled", successor=sj, ok=scancel(sj))

    # ---- 고정값
    def probe(self) -> dict[str, Any]:
        """라운드와 같은 이미지·같은 src 로 판정 기준 판·임계·측정기 이름을 읽는다(DB·GPU 없음). Raises: ChainError."""
        name = f"qc_chain_probe_{self.cfg.job}"
        cmd = ["docker", "run", "--rm", "--name", name, "--network", "none", "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp",
               "-e", "PYTHONDONTWRITEBYTECODE=1", "--cpus=1", "--memory=2g", "-v", f"{self.cfg.project}/src:/app/src:ro", "-w", "/app/src",
               self.cfg.image, "python", "-c", PROBE_CODE]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        except subprocess.TimeoutExpired as e:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True)
            raise ChainError("판정 기준 확인(probe) 시간 초과") from e
        obj = last_json(r.stdout)
        if r.returncode != 0 or not obj or "threshold_version" not in obj:
            raise ChainError(f"판정 기준 확인(probe) 실패 rc={r.returncode}: {r.stderr.strip()[-300:]}")
        return obj

    def check_pin(self, probe: dict[str, Any]) -> str | None:
        """eval_version 의 고정값(판정 기준 판·그 판 임계표·지표 판·측정기·측정 옵션)과 비교한다. 처음이면 만든다. 반환: 불일치 사유 또는 None.

        쓸 판 = THRESHOLD_VERSION(주면) → 고정값의 판(있으면) → 코드 기본. qc_eval 에 판 선택 인자가 있으면 그 판을 라운드마다 **명시해** 넘기고(코드 기본이 바뀌어도 섞이지 않게),
        없으면 코드 기본과 같은 판만 쓸 수 있다.
        """
        pin = read_json(self.pin_path)
        want, default = self.cfg.threshold_version, int(probe["threshold_version"])
        avail = [int(v) for v in probe.get("available") or [default]]
        tv = want if want is not None else int((pin or {}).get("threshold_version", default))
        if tv not in avail:
            return f"THRESHOLD_VERSION={tv} 는 코드에 없는 판이다(있는 판 {avail}) — 판정 기준이 들어온 뒤에 쓴다"
        selectable = bool(probe.get("selectable"))
        if tv != default and not selectable:
            return f"THRESHOLD_VERSION={tv} 를 쓰려면 qc_eval 에 판 선택 인자(--threshold-version)가 있어야 한다 — 이 코드는 기본 판 {default} 만 기록한다"
        self.pinned_tv, self.round_tv = tv, (str(tv) if selectable else None)
        self.retry_tv = str(tv) if probe.get("retry_selectable") else None
        digests = probe.get("thresholds_sha256")
        cur = {"threshold_version": tv, "metrics_version": probe.get("metrics_version"),
               "thresholds_sha256": digests.get(str(tv)) if isinstance(digests, dict) else digests, "adapter": probe.get("adapter"),
               "measure": self.cfg.measure, "arm": "base"}
        if pin is None:
            self.cfg.ev_dir.mkdir(parents=True, exist_ok=True)
            try:
                with open(self.pin_path, "x", encoding="utf-8") as f:   # 여러 shard 가 동시에 시작해도 하나만 만든다
                    json.dump({"eval_version": self.cfg.eval_version, **cur, "created_at": now_str(), "created_by": f"{self.cfg.job}/{self.cfg.shard}"},
                              f, ensure_ascii=False, indent=1)
                self.event("pin_created", **cur)
                return None
            except FileExistsError:
                pin = read_json(self.pin_path) or {}
        diff = sorted(k for k in cur if pin.get(k) != cur[k])
        if diff:
            return (f"eval_version {self.cfg.eval_version} 의 고정값과 다르다 {diff} (고정 {[pin.get(k) for k in diff]} · 지금 {[cur[k] for k in diff]})"
                    " — 같은 eval_version 에서 판정 기준·측정 설정을 바꾸지 않는다: 체인을 멈추고 새 eval_version 으로 다시 시작")
        return None

    # ---- 라운드 실행
    def round_env(self, extra: Mapping[str, str]) -> dict[str, str]:
        """라운드 스크립트 환경: 지금 환경 − ROUND_DENY + 체인이 정하는 값."""
        c = self.cfg
        env = {k: v for k, v in os.environ.items() if k not in ROUND_DENY}
        env.update(PROJECT=str(c.project), ARM="base", SPEAKERS_FILE=str(c.speakers_file), N_PER_SPEAKER=str(c.n_per_speaker), RUN_CPUS=str(c.run_cpus),
                   NOTE=f"qc_chain {c.shard} job {c.job}", CREATED_BY=f"qc_chain:{c.shard}", DRY_RUN="0", OUT_DIR=str(c.qc_out_dir))
        if self.round_tv:
            env["THRESHOLD_VERSION"] = self.round_tv   # qc_eval_gpu.sbatch → plan --threshold-version(새 라운드·dry-run 세기 모두 같은 판)
        env.update(extra)
        return env

    def _parse(self, line: str, res: RoundResult) -> None:
        """라운드 출력 한 줄에서 run_id(plan 끝 줄·plan JSON)·run JSON·dry-run JSON·진행 줄을 읽는다."""
        s = line.strip()
        m = RUN_ID_RE.search(s)
        if m:
            res.run_id = int(m.group(1))
        m = PROGRESS_RE.search(s)
        if m:
            with self._lock:
                self.state["progress"] = {"run_id": int(m.group(1)), "done": int(m.group(2)), "total": int(m.group(3)), "rate": float(m.group(4)),
                                          "at": now_str(), "ts": time.time()}
        if s.startswith("{"):
            try:
                obj = json.loads(s)
            except ValueError:
                return
            if not isinstance(obj, dict):
                return
            if "measured_now" in obj:
                res.run = obj
            elif obj.get("dry_run") is True:
                res.dry = obj
            elif "n_planned" in obj and "run_id" in obj:
                res.plan = obj
                res.run_id = int(obj["run_id"])
                got = obj.get("threshold_version")
                if got is not None and self.pinned_tv is not None and int(got) != self.pinned_tv:
                    res.abort = f"plan 이 기록한 측정 임계판 {got} ≠ 고정값 {self.pinned_tv}"

    def _pump(self, stream: Any, res: RoundResult) -> None:
        """라운드 출력을 이 job 로그로 옮기며 읽는다(별도 스레드)."""
        for line in stream:
            try:
                sys.stdout.write(line)
                sys.stdout.flush()
                self._parse(line, res)
            except Exception as e:  # noqa: BLE001 — 이 스레드가 죽으면 파이프가 차서 라운드가 멈춘다. 읽기만 건너뛰고 계속 비운다
                print(f"[qc_chain] 출력 줄 읽기 오류(계속): {type(e).__name__}", flush=True)

    def _kill(self, proc: subprocess.Popen) -> int:
        """라운드 프로세스 묶음에 TERM(스크립트 trap 이 컨테이너를 멈춘다) → 유예 뒤 KILL → 남은 컨테이너 rm -f."""
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=self.cfg.term_grace_sec)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            subprocess.run(["docker", "rm", "-f", f"qc_plan_{self.cfg.job}", f"qc_run_{self.cfg.job}"], capture_output=True)
        return proc.returncode

    def run_round(self, extra: Mapping[str, str]) -> RoundResult:
        """`bash <ROUND_SCRIPT>` 한 번 — 출력은 그대로 이 job 로그로, 그 안의 JSON·진행 줄을 읽는다. TERM·시간 초과면 끊는다."""
        res = RoundResult()
        snap = Path(tempfile.mkdtemp(prefix=f"qc-chain-round-{self.cfg.job}.", dir=os.environ.get("TMPDIR") or None))
        script = snap / self.cfg.round_script.name   # bash 는 스크립트를 실행하면서 읽는다 — 라운드 도중 저장소 파일이 고쳐져도 이 라운드는 시작 때 사본으로 돈다
        shutil.copyfile(self.cfg.round_script, script)
        try:
            return self._run_script(script, extra, res)
        finally:
            shutil.rmtree(snap, ignore_errors=True)

    def _run_script(self, script: Path, extra: Mapping[str, str], res: RoundResult) -> RoundResult:
        """사본 스크립트를 새 세션(프로세스 묶음)으로 돌리고 1 s 마다 TERM·시간 초과를 본다."""
        proc = subprocess.Popen(["bash", str(script)], env=self.round_env(extra), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1, start_new_session=True, cwd=self.cfg.project)
        pump = threading.Thread(target=self._pump, args=(proc.stdout, res), daemon=True)
        pump.start()
        t0 = time.monotonic()
        while True:
            try:
                rc = proc.wait(timeout=1)
                break
            except subprocess.TimeoutExpired:
                pass
            if self.state.get("progress") and time.time() - self._last_progress_save >= 60:   # 진행 줄 저장(status 용) — 저장은 이 스레드에서만
                self._last_progress_save = time.time()
                self.save()
            if self.term_requested:
                res.terminated = True
                rc = self._kill(proc)
                break
            if res.abort:
                rc = self._kill(proc)
                break
            if time.monotonic() - t0 > self.cfg.round_timeout_sec:
                res.timed_out = True
                rc = self._kill(proc)
                break
        pump.join(timeout=10)
        res.rc = rc
        return res

    def count_left(self) -> int | None:
        """안 잰 발화가 남았는지 센다 — plan --dry-run 을 BUDGET=1 · ORDER=id 로(남은 화자가 하나라도 있으면 거기서 멈춘다. GPU 안 씀). 실패면 None."""
        res = self.run_round({"EVAL_VERSION": self.cfg.eval_version, "DRY_RUN": "1", "BUDGET": "1", "ORDER": "id"})
        if res.rc != 0 or res.dry is None or "n_planned" not in res.dry:
            return None
        return int(res.dry["n_planned"])

    # ---- 재시도 dry-run (자동 확정 없음)
    def retry_dryrun(self, rnd: dict[str, Any]) -> dict[str, Any]:
        """`qc_mark_retry --run-id N --kinds … --json`(dry-run)을 읽기 전용 계정으로 — 결과를 retry_dryrun_<N>.json 에. 실패해도 체인은 계속한다."""
        c = self.cfg
        run_id = rnd["run_id"]
        out = c.ev_dir / f"retry_dryrun_{run_id}.json"
        tvarg = f" --threshold-version {self.retry_tv}" if self.retry_tv else ""
        rec: dict[str, Any] = {"at": now_str(), "run_id": run_id, "kinds": c.retry_kinds, "threshold_version": self.retry_tv, "db_prefix": c.retry_db_prefix,
                               "image": c.retry_image, "mode": "dry-run",
                               "confirm": f"사람 승인 후 LLD §13-3 의 3 confirm — QM --run-id {run_id} --kinds {c.retry_kinds}{tvarg} --confirm (체인은 확정하지 않는다)"}
        try:
            secrets = db_secrets(c.env_src, c.retry_db_prefix)
        except ChainError as e:
            rec.update(rc=None, error=str(e))
            write_json(out, rec)
            return rec
        tmp = Path(tempfile.mkdtemp(prefix=f"qc-chain-{c.job}.", dir=os.environ.get("TMPDIR") or None))
        name = f"qc_retry_{c.job}"
        t0 = time.time()
        try:
            envf = tmp / "app.env"
            fd = os.open(envf, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write("".join(f"{k}={v}\n" for k, v in secrets.items()))
            os.chmod(envf, 0o400)
            cmd = ["docker", "run", "--rm", "--init", "--name", name, "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp",
                   "-e", "PYTHONDONTWRITEBYTECODE=1", "--cpus=2", "--memory=8g", "-v", f"{c.project}/src:/app/src:ro",
                   "-v", f"{c.project}/config.yaml:/app/config.yaml:ro", "-v", f"{c.synth}:{c.synth}:ro", "-v", f"{envf}:/secrets/app.env:ro",
                   "-w", "/app/src", c.retry_image, "python", "-m", "scripts.qc_mark_retry", "--config", "/app/config.yaml",
                   "--env-file", "/secrets/app.env", "--run-id", str(run_id), "--kinds", c.retry_kinds, "--json"]
            if self.retry_tv:
                cmd += ["--threshold-version", self.retry_tv]   # 이 판의 라운드·측정 행만(기본 판 1 로 읽으면 판 2 라운드가 통째로 빠져 0건으로 보인다)
            rc, out_s, err_s, why = self._run_polled(cmd, c.retry_timeout_sec, tmp)
            if why:
                subprocess.run(["docker", "rm", "-f", name], capture_output=True)
                rec.update(rc=None, error=why)
            else:
                rec.update(rc=rc, summary=last_json(redact(out_s, secrets)), stderr_tail=redact(err_s, secrets).strip().splitlines()[-20:])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        rec["duration_sec"] = round(time.time() - t0, 1)
        write_json(out, rec)
        return rec

    def _run_polled(self, cmd: list[str], timeout: int, tmp: Path) -> tuple[int | None, str, str, str]:
        """명령을 돌리되 TERM·시간 초과면 끊는다. 반환 (rc, stdout, stderr, 끊은 사유 또는 '')."""
        with (tmp / "out").open("w+", encoding="utf-8") as fo, (tmp / "err").open("w+", encoding="utf-8") as fe:
            proc = subprocess.Popen(cmd, stdout=fo, stderr=fe, text=True)
            t0, why = time.monotonic(), ""
            while proc.poll() is None:
                if self.term_requested:
                    why = "TERM 으로 중단"
                elif time.monotonic() - t0 > timeout:
                    why = f"시간 초과({timeout}s)"
                if why:
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    break
                time.sleep(0.5)
            fo.seek(0)
            fe.seek(0)
            return proc.returncode, fo.read(), fe.read(), why

    def notify_round(self, rnd: dict[str, Any], retry: dict[str, Any] | None) -> None:
        """라운드 끝 한 줄 알림."""
        c = self.cfg
        s = (retry or {}).get("summary") or {}
        if retry is None:
            rp = "재시도 dry-run 꺼짐"
        elif retry.get("rc") == 0 and s:
            kinds = " · ".join(f"{k} {v:,}" for k, v in (s.get("by_qc_kind") or {}).items()) or "없음"
            rp = f"재시도 dry-run 대상 {int(s.get('targets') or 0):,}건({kinds}) · 건너뜀 {sum((s.get('skipped') or {}).values()):,}"
        else:
            rp = f"재시도 dry-run 실패(rc={retry.get('rc')}) — retry_dryrun_{rnd['run_id']}.json"
        line = (f"{c.eval_version} {c.shard} 라운드 {rnd['round']} 끝(run {rnd['run_id']}): 측정 {int(rnd.get('n_measured') or 0):,} · 읽기 오류 "
                f"{int(rnd.get('n_error') or 0):,} · {rp} — 확정(--confirm)은 사람 승인 후(LLD §13-3)")
        self.notify(f"[QC 체인] {c.eval_version} {c.shard} 라운드 {rnd['round']}", [line])

    # ---- 흐름
    def finish(self, status: str, code: int, reason: str) -> int:
        """체인을 끝낸다: 상태 기록 · 후속 job 취소 · 알림."""
        self.state.update(status=status, stop_reason=reason, ended_at=now_str())
        self.save()
        self.cancel_successor()
        self.event("finish", status=status, reason=reason, exit=code)
        self.notify(f"[QC 체인] {self.cfg.eval_version} {self.cfg.shard} 끝 — {status}", [reason])
        return code

    def interrupted(self) -> int:
        """TERM: 정지 마커가 있으면 정지(후속 취소), 없으면 시간 상한 등으로 보고 후속 job 이 잇게 둔다."""
        mk = self.stop_marker()
        if mk is not None:
            return self.finish("stopped", EXIT_TERM, f"TERM + 정지 마커 {mk}")
        self.state.update(status="interrupted", ended_at=now_str())
        self.save()
        self.event("interrupted", successor=self.state.get("successor_job"))
        return EXIT_TERM

    def current_round(self) -> dict[str, Any] | None:
        """끝나지 않은 마지막 라운드."""
        rounds = self.state["rounds"]
        return rounds[-1] if rounds and rounds[-1].get("status") != "done" else None

    def census(self, rnd: dict[str, Any], plan_path: str | None = None) -> None:
        """그 라운드 plan 의 speakers.tsv 합(모집단·풀)을 라운드 기록에."""
        path = Path(plan_path).with_name("speakers.tsv") if plan_path else self.cfg.qc_out_dir / str(rnd["run_id"]) / "speakers.tsv"
        cen = read_census(path)
        if cen:
            rnd.update(population=cen["population"], pool_before=cen["pool"], n_planned=rnd.get("n_planned") or cen["planned"], speakers=cen["speakers"])

    def start(self) -> int:
        """job 시작 — 남은 후속 · 정지 마커 · 다른 job · 비정상 종료 · 사람 재시작을 가린 뒤 라운드를 돈다."""
        st, me = self.state, self.cfg.job
        if st.get("status") in TERMINAL and st.get("successor_job") == me:
            self.event("nothing_to_do", reason=f"앞 job 이 체인을 끝냈다({st['status']})")
            return EXIT_OK
        mk = self.stop_marker()
        if mk is not None:
            if st.get("status") not in TERMINAL:
                return self.finish("stopped", EXIT_OK, f"정지 마커 {mk}")
            self.event("nothing_to_do", reason=f"정지 마커 {mk}")
            return EXIT_OK
        owner = st.get("owner_job")
        if st.get("status") == "running" and owner:
            if owner != me:
                s = job_state(owner)
                if s in ALIVE:
                    why = f"job {owner}({s})가 이 shard 를 돌리고 있다 — job {me} 는 시작하지 않는다(상태는 건드리지 않음 · 후속 job 도 내지 않는다)"
                    self.event("refused", reason=why)
                    self.notify(f"[QC 체인] {self.cfg.eval_version} {self.cfg.shard} 시작 거부",
                                [why + " — 이중 제출이면 무시, squeue 가 UNKNOWN 이면 owner 가 끝났는지 보고 다시 제출"])
                    return EXIT_CONFIG
            st["consecutive_failures"] = int(st.get("consecutive_failures", 0)) + 1    # 앞 시도(owner)가 상태를 정리하지 못하고 끝났다(죽음·재큐)
            self.event("abnormal_end", owner=owner, consecutive_failures=st["consecutive_failures"])
            self.remove_containers(owner)
        elif st.get("status") in TERMINAL:
            self.event("restart", previous=st.get("status"), reason=st.get("stop_reason"))
            st.update(consecutive_failures=0, gpu_busy=0)
        if st["consecutive_failures"] >= self.cfg.max_fails:
            return self.finish("failed", EXIT_HALTED, f"연속 실패 {st['consecutive_failures']}회(앞 job 비정상 종료 포함) — 원인 확인 뒤 다시 제출")
        st.update(status="running", owner_job=me, node=self.cfg.node, started_at=now_str(), job_starts=int(st.get("job_starts", 0)) + 1, stop_reason=None)
        self.save()
        self.event("start", node=self.cfg.node, rounds=len(st["rounds"]), consecutive_failures=st["consecutive_failures"])
        if self.cfg.resubmit:
            self.ensure_successor()
        return self.loop()

    def loop(self) -> int:
        """라운드 반복."""
        c, st = self.cfg, self.state
        while True:
            mk = self.stop_marker()
            if mk is not None:
                return self.finish("stopped", EXIT_OK, f"정지 마커 {mk}")
            if self.term_requested:
                return self.interrupted()
            try:
                probe = self.probe()
            except ChainError as e:
                code = self.failure(None, str(e))
                if code is not None:
                    return code
                continue
            bad = self.check_pin(probe)
            if bad:
                return self.finish("pin_mismatch", EXIT_CONFIG, bad)
            rnd = self.current_round()
            if rnd is None:
                mode, rid = ("resume", c.resume_run_id) if not st["rounds"] and c.resume_run_id else ("plan", None)
                rnd = {"round": len(st["rounds"]) + 1, "mode": mode, "run_id": rid, "status": "running", "attempts": 0, "started_at": now_str()}
                if rid:
                    self.census(rnd)
                st["rounds"].append(rnd)
            digest = code_digest(c.project / "src")
            prev = next((r.get("code") for r in reversed(st["rounds"][:-1]) if r.get("code")), None)
            if prev and prev != digest and rnd.get("code") != digest:
                changed = sorted(k for k in digest if prev.get(k) != digest[k])
                self.event("code_changed", files=changed)
                self.notify(f"[QC 체인] {c.eval_version} {c.shard} 코드 변경", [f"측정 관련 파일이 바뀌었다 {changed} — 판정 기준·측정기 고정값은 같아 계속한다(감사용 기록)"])
            rnd.update(code=digest, job=c.job, attempts=int(rnd.get("attempts", 0)) + 1)
            self.save()
            extra = {"RUN_ID": str(rnd["run_id"])} if rnd.get("run_id") else {"EVAL_VERSION": c.eval_version}
            self.event("round_start", round=rnd.get("round"), run_id=rnd.get("run_id"), mode=rnd.get("mode"), attempt=rnd["attempts"])
            res = self.run_round(extra)
            code = self.after_round(rnd, res)
            if code is not None:
                return code

    def failure(self, rnd: dict[str, Any] | None, reason: str) -> int | None:
        """실패 하나를 센다 — 한도면 체인을 멈추고 아니면 쉬었다가 같은 라운드(run_id 가 있으면 이어서)를 다시."""
        st = self.state
        st["consecutive_failures"] = int(st.get("consecutive_failures", 0)) + 1
        if rnd is not None:
            rnd["last_error"] = reason
        self.save()
        self.event("round_failed", round=(rnd or {}).get("round"), run_id=(rnd or {}).get("run_id"), reason=reason,
                   consecutive_failures=st["consecutive_failures"])
        if st["consecutive_failures"] >= self.cfg.max_fails:
            return self.finish("failed", EXIT_HALTED, f"연속 실패 {st['consecutive_failures']}회 — 마지막: {reason}")
        self.sleep(self.cfg.fail_sleep_sec)
        return self.interrupted() if self.term_requested else None

    def after_round(self, rnd: dict[str, Any], res: RoundResult) -> int | None:
        """라운드 결과 판정. 반환: 체인 종료 코드 또는 None(계속)."""
        st = self.state
        if res.run_id and not rnd.get("run_id"):
            rnd["run_id"] = res.run_id
        if res.plan:
            rnd["n_planned"] = res.plan.get("n_planned")
            self.census(rnd, res.plan.get("plan_path"))
        prog = st.get("progress") or {}
        for what, out in (("plan", res.plan), ("run", res.run)):   # 라운드가 실제로 기록한 판이 고정값과 다르면 다음 라운드를 올리지 않는다
            got = (out or {}).get("threshold_version")
            if got is not None and self.pinned_tv is not None and int(got) != self.pinned_tv:
                self.save()
                return self.finish("pin_mismatch", EXIT_CONFIG, f"{what} 이 기록한 측정 임계판 {got} ≠ 고정값 {self.pinned_tv} (run {rnd.get('run_id')}) — 섞지 않는다. 새 eval_version 으로")
        if res.terminated:
            self.save()
            return self.interrupted()
        run = res.run or {}
        if res.rc == 0 and run.get("status") == "done":
            rnd.update(status="done", ended_at=now_str(), rc=0, n_measured=run.get("n_measured"), n_error=run.get("n_error"),
                       measured_now=run.get("measured_now"), rate=prog.get("rate") if prog.get("run_id") == rnd["run_id"] else rnd.get("rate"))
            st.update(consecutive_failures=0, gpu_busy=0)
            self.save()
            self.event("round_done", round=rnd["round"], run_id=rnd["run_id"], n_measured=rnd["n_measured"], n_error=rnd["n_error"])
            retry = self.retry_dryrun(rnd) if self.cfg.retry_dryrun else None
            if retry is not None:
                rnd["retry_dryrun"] = {"rc": retry.get("rc"), "targets": (retry.get("summary") or {}).get("targets"), "error": retry.get("error")}
                self.save()
            self.notify_round(rnd, retry)
            if int(run.get("n_measured") or 0) - int(run.get("n_error") or 0) <= 0:
                return self.finish("stalled", EXIT_HALTED, f"run {rnd['run_id']} 이 새로 잰 발화(읽기 오류 제외)가 0 — 남은 발화가 읽히지 않는다. 사람 확인")
            return None
        if res.rc == 0 and run:
            if int(run.get("measured_now") or 0) > 0:
                return None   # 남은 발화가 있다 — 같은 run_id 로 이어서
            return self.failure(rnd, f"run {rnd.get('run_id')} 이 진척 없이 끝났다(남은 {run.get('remaining')})")
        if res.rc == RC_CONFIG and not rnd.get("run_id"):
            left = self.count_left()
            if self.term_requested:
                return self.interrupted()
            if left == 0:
                st["rounds"].remove(rnd)
                return self.finish("done", EXIT_OK, f"eval_version {self.cfg.eval_version} 에서 이 shard 의 안 잰 발화가 0 — 전수 끝(합성이 늘면 다시 시작하면 이어진다)")
            return self.failure(rnd, f"plan 실패(rc=2 · 남은 발화 {left if left is not None else '세기 실패'}) — 설정·DB 확인")
        if res.rc == RC_GPU_BUSY:
            st["gpu_busy"] = int(st.get("gpu_busy", 0)) + 1
            self.save()
            self.event("gpu_busy", count=st["gpu_busy"])
            if st["gpu_busy"] >= self.cfg.gpu_busy_max:
                return self.finish("gpu_busy", EXIT_HALTED, f"배정된 GPU 가 {st['gpu_busy']}번 연속 비어 있지 않았다(합성 작업자·다른 job 과 같은 장을 쓰지 않는다) — GPU 를 반납하고 멈춘다")
            self.sleep(self.cfg.fail_sleep_sec)
            return self.interrupted() if self.term_requested else None
        why = f"시간 초과({self.cfg.round_timeout_sec}s)" if res.timed_out else f"라운드 스크립트 rc={res.rc}"
        return self.failure(rnd, why)


# ---------------------------------------------------------------- status · stop


def _fmt_h(sec: float | None) -> str:
    """초 → 「4.3h」·「19.1일」."""
    if sec is None:
        return "?"
    return f"{sec / 3600:.1f}h" if sec < 2 * 86400 else f"{sec / 86400:.1f}일"


def summarize(st: dict[str, Any], states: Mapping[str, str]) -> dict[str, Any]:
    """상태 하나 → 요약(라운드·진행률·ETA). states = job id → squeue 상태."""
    rounds = st.get("rounds") or []
    cur = rounds[-1] if rounds else {}
    prog = st.get("progress") or {}
    live = bool(cur) and prog.get("run_id") == cur.get("run_id") and cur.get("status") != "done"
    if cur.get("status") == "done":
        measured = int(cur.get("n_measured") or 0) - int(cur.get("n_error") or 0)
    else:
        measured = int(prog.get("done") or 0) if live else 0
    rate = (prog.get("rate") if live else None) or next((r.get("rate") for r in reversed(rounds) if r.get("rate")), None)
    pop, pool = cur.get("population"), cur.get("pool_before")
    covered = (pop - pool + measured) if pop is not None and pool is not None else None
    remaining = max(0, pool - measured) if pool is not None else None
    return {
        "eval_version": st.get("eval_version"), "shard": st.get("shard"), "status": st.get("status"),
        "job": st.get("owner_job"), "job_state": states.get(str(st.get("owner_job")), ""),
        "successor": st.get("successor_job"), "successor_state": states.get(str(st.get("successor_job")), ""),
        "rounds": len(rounds), "rounds_done": sum(1 for r in rounds if r.get("status") == "done"), "run_id": cur.get("run_id"),
        "round_done": prog.get("done") if live else (cur.get("n_measured") if cur.get("status") == "done" else None),
        "round_total": prog.get("total") if live else cur.get("n_planned"), "rate": rate,
        "round_eta_sec": ((prog["total"] - prog["done"]) / rate) if live and rate else None,
        "population": pop, "covered": covered, "pct": (100.0 * covered / pop) if covered is not None and pop else None,
        "eta_sec": (remaining / rate) if remaining is not None and rate else None,
        "consecutive_failures": st.get("consecutive_failures", 0), "updated_at": st.get("updated_at"), "stop_reason": st.get("stop_reason"),
    }


def render(s: dict[str, Any]) -> str:
    """요약 → 한 줄."""
    job = f"job {s['job']}({s['job_state'] or '-'})" + (f" 후속 {s['successor']}({s['successor_state'] or '-'})" if s["successor"] else "")
    rnd = f"라운드 {s['rounds']}(끝 {s['rounds_done']})"
    if s["run_id"]:
        done, tot = s["round_done"], s["round_total"]
        frac = f"{done:,}/{tot:,} {100.0 * done / tot:.1f}%" if done is not None and tot else "?"
        rnd += f" run {s['run_id']} {frac}" + (f" {s['rate']:.1f}/s" if s["rate"] else "") + (f" 남은 {_fmt_h(s['round_eta_sec'])}" if s["round_eta_sec"] else "")
    cen = (f"전수 {s['pct']:.1f}% ({s['covered']:,}/{s['population']:,}*) 남은 ≈{_fmt_h(s['eta_sec'])}" if s["pct"] is not None else "전수 ?")
    tail = f" · 사유: {s['stop_reason']}" if s["status"] in TERMINAL and s["stop_reason"] else ""
    return f"{s['eval_version']}/{s['shard']} {s['status']} · {job} · {rnd} · {cen} · 연속 실패 {s['consecutive_failures']} · 갱신 {s['updated_at']}{tail}"


def load_states(chain_dir: Path, ev: str | None) -> list[dict[str, Any]]:
    """체인 상태 파일들."""
    dirs = [chain_dir / ev] if ev else sorted(p for p in chain_dir.glob("*") if p.is_dir())
    out = []
    for d in dirs:
        for p in sorted(d.glob("*.state.json")):
            st = read_json(p)
            if st:
                out.append(st)
    return out


def cmd_status(args: argparse.Namespace) -> int:
    """shard 마다 한 줄 + eval_version 별 합계."""
    states = load_states(Path(args.chain_dir), args.eval_version)
    jobs = {str(j) for st in states for j in (st.get("owner_job"), st.get("successor_job")) if j}
    sq = {j: job_state(j, tries=1) for j in sorted(jobs)} if not args.no_squeue else {}
    rows = [summarize(st, sq) for st in states]
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, default=str))
        return EXIT_OK
    if not rows:
        print(f"체인 상태 없음: {args.chain_dir}")
        return EXIT_OK
    for r in rows:
        print(render(r))
    for ev in sorted({r["eval_version"] for r in rows}):
        rs = [r for r in rows if r["eval_version"] == ev]
        pop = sum(r["population"] or 0 for r in rs)
        cov = sum(r["covered"] or 0 for r in rs)
        etas = [r["eta_sec"] for r in rs if r["eta_sec"] is not None]
        print(f"{ev} 합계: shard {len(rs)} (running {sum(r['status'] == 'running' for r in rs)}) · 전수 "
              f"{(100.0 * cov / pop) if pop else 0:.1f}% ({cov:,}/{pop:,}*) · 가장 늦은 shard 남은 ≈{_fmt_h(max(etas) if etas else None)}")
    print("* 분모 = 그 라운드 plan 시점의 화자별 성공 발화 합(합성이 계속되면 커진다) · ETA = 남은 풀 ÷ 마지막 처리 속도")
    return EXIT_OK


def cmd_stop(args: argparse.Namespace) -> int:
    """정지 마커를 만든다(다음 라운드를 올리지 않는다). --now 면 대기 중 후속 job → 도는 job 순으로 scancel(TERM → 라운드 컨테이너 정지, 같은 run_id 로 이어서 할 수 있다)."""
    ev_dir = Path(args.chain_dir) / args.eval_version
    ev_dir.mkdir(parents=True, exist_ok=True)
    marker = ev_dir / (f"STOP.{args.shard}" if args.shard else "STOP")
    marker.write_text(f"{now_str()} {os.environ.get('USER', '')}\n", encoding="utf-8")
    print(f"정지 마커: {marker} — 도는 라운드가 끝나면 체인이 멈춘다(다시 시작: 마커를 지우고 같은 설정으로 제출)")
    if args.now:
        for st in load_states(Path(args.chain_dir), args.eval_version):
            if args.shard and st.get("shard") != args.shard:
                continue
            for jid in (st.get("successor_job"), st.get("owner_job")):
                s = job_state(jid, tries=1) if jid else ""
                if jid and s in ALIVE:
                    print(f"scancel {jid}({s}) {st.get('shard')}: {'ok' if scancel(str(jid)) else '실패'}")
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    """CLI."""
    ap = argparse.ArgumentParser(prog="qc_chain", description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run", help="체인 실행(slurm/qc_chain.sbatch 안에서 — 설정은 환경변수)")
    default_dir = str(PROJECT_DEFAULT / "output" / "qc_eval" / "chain")
    s = sub.add_parser("status", help="shard 마다 한 줄")
    s.add_argument("--eval-version", default=None)
    s.add_argument("--chain-dir", default=os.environ.get("CHAIN_DIR") or default_dir)
    s.add_argument("--json", action="store_true")
    s.add_argument("--no-squeue", action="store_true", help="squeue 를 부르지 않는다")
    p = sub.add_parser("stop", help="정지 마커(+ --now 면 scancel)")
    p.add_argument("--eval-version", required=True)
    p.add_argument("--shard", default=None)
    p.add_argument("--chain-dir", default=os.environ.get("CHAIN_DIR") or default_dir)
    p.add_argument("--now", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "status":
        return cmd_status(args)
    if args.cmd == "stop":
        if not EV_RE.fullmatch(args.eval_version) or (args.shard and not SHARD_RE.fullmatch(args.shard)):
            print("eval_version·shard 형식 오류")
            return EXIT_CONFIG
        return cmd_stop(args)
    try:
        cfg = Cfg.from_env(os.environ)
    except ChainError as e:
        print(f"[qc_chain] 설정 오류: {e}", flush=True)
        return EXIT_CONFIG
    ch = Chain(cfg)

    def on_term(signum: int, frame: Any) -> None:
        ch.term_requested = True
        print(f"[qc_chain {cfg.shard}] 신호 {signum} — 도는 라운드를 멈추고 기록한다", flush=True)

    old = {sig: signal.signal(sig, on_term) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        return ch.start()
    finally:
        for sig, h in old.items():
            signal.signal(sig, h)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
