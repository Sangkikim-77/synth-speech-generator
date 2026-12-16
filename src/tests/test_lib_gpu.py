"""slurm/lib_gpu.sh — 가짜 docker·nvidia-smi 로 서버 2개 기동 인자·순차 기동·GPU UUID 지정·작업자 1:1 연결·TERM 전파 검증.

실제 GPU·도커 없이 셸 로직을 실행한다(fakebin/docker 는 인자를 JSON 줄로 기록하고 launch_env 만 호스트 파이썬으로 실제 실행).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from lib.config import parse_config
from tests.conftest import PROJECT, REPO_CONFIG

FAKEBIN = Path(__file__).parent / "fakebin"
JOB = "77"


@pytest.fixture
def box(tmp_path):
    """가짜 도구 PATH 와 상태 폴더. run(script, **env) → (returncode, stdout, 기록된 docker 호출 목록)."""
    bindir = tmp_path / "bin"
    shutil.copytree(FAKEBIN, bindir)
    for f in bindir.iterdir():
        f.chmod(0o755)
    state = tmp_path / "state"
    state.mkdir()
    (state / "free").write_text("81559")
    log = tmp_path / "docker.log"
    log.write_text("")
    proj = tmp_path / "proj"          # 시험용 가짜 프로젝트 루트 — 실제 .env(생산 비밀)를 읽지 않는다
    proj.mkdir()
    (proj / ".env").write_text(
        "DB_HOST=cpu-node\nDB_PORT=3307\nDB_USER=synth_app\nDB_PASSWORD=app-pw\nDB_NAME=synth_speech\n"
        "DB_ROOT_PASSWORD=root-pw\nDB_RO_HOST=h\nDB_RO_PASSWORD=ro-pw\nDB_TEST_PASSWORD=t-pw\nHF_HOME=/hf\nCONTAINER_UID=1\n",
        encoding="utf-8")

    def run(script: str, timeout: float = 60, **env: str):
        full = {
            **os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", "FAKE_STATE": str(state), "FAKE_LOG": str(log),
            "FAKE_PROJECT": str(PROJECT), "FAKE_GPU": "3", "PROJECT": str(proj), "CONFIG": "config.yaml",
            "WORKER_IMAGE": "img", "SGLANG_SRC": "/sg", "HF_CACHE": "/hf", "REF_ROOT": "/refs", "CA": "/ca", "JOB": JOB,
            "IDENT": str(tmp_path / "ident"), "LOGDIR": str(tmp_path), "UIDGID": "1000:1000",
            "SSG_HEALTH_POLL_SEC": "0.1", "SSG_WORKER_GAP_SEC": "0.1", "SSG_SUPERVISE_POLL_SEC": "0.2",
            "SLURM_JOB_GPUS": "", "CUDA_VISIBLE_DEVICES": "3", **env,
        }
        p = subprocess.run(["bash", "-c", f"set -euo pipefail\nsource {PROJECT}/slurm/lib_gpu.sh\n{script}"],
                           capture_output=True, text=True, env=full, timeout=timeout, cwd=PROJECT)
        calls = [json.loads(ln) for ln in log.read_text().splitlines() if ln.strip()]
        return p.returncode, p.stdout + p.stderr, calls

    return run


def arg_after(call: list[str], flag: str) -> str:
    return call[call.index(flag) + 1]


def server_runs(calls):
    return [c for c in calls if c[:2] == ["run", "-d"]]


def worker_runs(calls):
    return [c for c in calls if c[0] == "run" and "-d" not in c[:3] and "--init" in c]


def test_two_servers_sequential_with_per_server_fraction(box):
    """서버 2개: 순차 기동(앞 서버 health 통과 후 다음), 서버마다 다른 mem_fraction_static, 같은 동시성·graph·쓰레드 제한."""
    rc, out, calls = box("gpu_resolve; load_launch_env; start_servers")
    assert rc == 0, out
    srv = server_runs(calls)
    assert [arg_after(c, "--name") for c in srv] == [f"synth-sglang-{JOB}-1", f"synth-sglang-{JOB}-2"]
    f1, f2 = (float(arg_after(c, "--tts_engine.engine.mem_fraction_static")) for c in srv)
    # 첫 서버: 빈 GPU(81559 MiB) → static ÷ (79.65 − 5) ; 둘째: 첫 서버가 18000 MiB 잡은 뒤 → static ÷ (62.07 − 5)
    sg = parse_config(REPO_CONFIG.read_text(encoding="utf-8")).tts.backend_options["sglang_omni"]["server_static_gb"]
    assert f1 == pytest.approx(sg / (81559 / 1024 - 5.0), abs=1e-4)
    assert f2 == pytest.approx(sg / ((81559 - 18000) / 1024 - 5.0), abs=1e-4) and f2 > f1
    for c in srv:
        assert arg_after(c, "--tts_engine.engine.max_running_requests") == "64"
        assert arg_after(c, "--tts_engine.engine.max_queued_requests") == "64"
        assert arg_after(c, "--tts_engine.engine.cuda_graph_max_bs") == "64"
        assert arg_after(c, "--port") == "8000"                       # 서버마다 자기 netns 라 포트가 겹치지 않는다
        envs = {c[i + 1] for i, a in enumerate(c) if a == "-e"}
        assert {"OMP_NUM_THREADS=2", "MKL_NUM_THREADS=2", "NUMEXPR_NUM_THREADS=2", "OPENBLAS_NUM_THREADS=2",
                "TOKENIZERS_PARALLELISM=false", "TORCHINDUCTOR_COMPILE_THREADS=1"} <= envs
    # 순차: 첫 서버 health(exec)가 둘째 서버 run 보다 앞
    idx = {json.dumps(c): i for i, c in enumerate(calls)}
    first_exec = next(i for i, c in enumerate(calls) if c[0] == "exec" and c[1] == f"synth-sglang-{JOB}-1")
    assert first_exec < idx[json.dumps(srv[1])]


def test_gpu_given_as_uuid_not_number(box):
    """Slurm 이 준 번호(3)를 UUID 로 바꿔 --gpus 에 넘긴다 — 번호를 넘기면 노드 전체 번호라 남의 GPU 를 잡는다."""
    rc, out, calls = box("gpu_resolve; echo IDX=$GPU_INDEX UUID=$GPU_UUID; load_launch_env; start_servers")
    assert rc == 0 and "IDX=3 UUID=GPU-FAKE-3" in out
    for c in server_runs(calls):
        assert arg_after(c, "--gpus") == '"device=GPU-FAKE-3"'


def test_slurm_job_gpus_has_priority(box):
    """SLURM_JOB_GPUS(할당된 전역 번호)가 있으면 CUDA_VISIBLE_DEVICES 보다 우선한다."""
    rc, out, _ = box("gpu_resolve; echo IDX=$GPU_INDEX UUID=$GPU_UUID", SLURM_JOB_GPUS="5", CUDA_VISIBLE_DEVICES="0")
    assert rc == 0 and "IDX=5 UUID=GPU-FAKE-5" in out
    rc, out, _ = box("gpu_resolve; echo IDX=$GPU_INDEX", SLURM_JOB_GPUS="", CUDA_VISIBLE_DEVICES="GPU-FAKE-6")
    assert rc == 0 and "IDX=6" in out                       # UUID 로 줘도 번호를 되찾는다
    rc, out, _ = box("gpu_resolve", SLURM_JOB_GPUS="", CUDA_VISIBLE_DEVICES="")
    assert rc == 2 and "GPU 번호 없음" in out
    rc, out, _ = box("gpu_resolve", SLURM_JOB_GPUS="", CUDA_VISIBLE_DEVICES="abc")
    assert rc == 2


def test_busy_gpu_is_refused(box):
    """고른 GPU 가 이미 쓰이면(번호 오류·남의 사용) 시작하지 않는다(6). ALLOW_BUSY_GPU=1 이면 경고만."""
    rc, out, _ = box("gpu_resolve; gpu_require_idle", CUDA_VISIBLE_DEVICES="0")      # GPU 0 은 40 GiB 사용 중
    assert rc == 6 and "이미" in out
    rc, out, _ = box("gpu_resolve; gpu_require_idle", CUDA_VISIBLE_DEVICES="0", ALLOW_BUSY_GPU="1")
    assert rc == 0
    rc, _, _ = box("gpu_resolve; gpu_require_idle")                                    # GPU 3 은 비어 있다
    assert rc == 0


def test_insufficient_free_memory_starts_nothing(box, tmp_path):
    """여유가 서버 1개 필요량(config 의 static + peak_extra 에서 계산 — 현재 8+23 = 31 GiB) 미만이면 서버를 하나도 띄우지 않는다."""
    (tmp_path / "state" / "free").write_text("10000")
    rc, out, calls = box("gpu_resolve; load_launch_env; start_servers")
    assert rc == 2 and server_runs(calls) == [] and "여유" in out


def test_dead_server_aborts_startup(box):
    """서버가 health 전에 죽으면 5 로 중단하고 다음 서버를 띄우지 않는다."""
    rc, out, calls = box("gpu_resolve; load_launch_env; start_servers", FAKE_DEAD_SERVER="1")
    assert rc == 5 and "기동 실패" in out and len(server_runs(calls)) == 1


def test_worker_per_server_shares_its_network_namespace(box):
    """작업자는 서버와 1:1: 서버 k 의 netns 를 공유, proc-index 는 GPU 안에서 겹치지 않고, GPU 번호는 UUID 가 아니라 번호."""
    script = ("gpu_resolve; load_launch_env; start_servers; make_worker_env; start_workers 1; "
              "forward_term; supervise_workers; echo CODES=${WORKER_CODES[*]}")
    rc, out, calls = box(script)
    assert rc == 0 and "CODES=0 0" in out, out
    w = worker_runs(calls)
    assert [arg_after(c, "--name") for c in w] == [f"synth-{JOB}-1", f"synth-{JOB}-2"]
    assert [arg_after(c, "--network") for c in w] == [f"container:synth-sglang-{JOB}-1", f"container:synth-sglang-{JOB}-2"]
    assert [arg_after(c, "--proc-index") for c in w] == ["1", "2"]
    for c in w:
        assert arg_after(c, "--gpu-index") == "3"                    # DB gpu_index 열은 VARCHAR(16) — UUID 를 넣으면 넘친다
        envs = {c[i + 1] for i, a in enumerate(c) if a == "-e"}
        assert {"SSG_PROCS=1", "CUDA_VISIBLE_DEVICES=3", "OMP_NUM_THREADS=2", "TOKENIZERS_PARALLELISM=false"} <= envs
        assert arg_after(c, "--config") == "/app/config.yaml" and arg_after(c, "--env-file").endswith("worker.env")
        assert "/refs:/refs:ro" in c


def test_worker_env_file_has_only_db_keys(box, tmp_path):
    """작업자 컨테이너에는 DB 5키와 HF_HOME 만 넘긴다 — root 비밀번호·읽기 전용·시험 키는 공유 GPU 노드의 docker inspect 에 노출되면 안 된다."""
    rc, out, calls = box("gpu_resolve; load_launch_env; make_worker_env; stat -c %a $IDENT/worker.env")
    assert rc == 0 and out.strip().endswith("600"), out
    keys = {ln.split("=", 1)[0] for ln in (tmp_path / "ident" / "worker.env").read_text(encoding="utf-8").splitlines()}
    assert keys == {"DB_HOST", "DB_PORT", "DB_USER", "DB_PASSWORD", "DB_NAME", "HF_HOME"}
    text = (tmp_path / "ident" / "worker.env").read_text(encoding="utf-8")
    assert "root-pw" not in text and "ro-pw" not in text and "t-pw" not in text


def test_worker_env_requires_all_five_db_keys(box, tmp_path):
    """DB 키가 하나라도 비면(값 없음) 3 으로 중단 — 작업자가 접속 직전에야 죽지 않게. start_workers 는 worker.env 없이는 거부."""
    (tmp_path / "proj" / ".env").write_text("DB_HOST=h\nDB_PORT=3307\nDB_USER=u\nDB_PASSWORD=\nDB_NAME=n\n", encoding="utf-8")
    rc, out, _ = box("gpu_resolve; load_launch_env; make_worker_env")
    assert rc == 3 and "5키" in out
    rc, out, calls = box("gpu_resolve; load_launch_env; start_workers 1")
    assert rc == 3 and "make_worker_env" in out and worker_runs(calls) == []


def test_procs_per_server_numbering(box):
    """서버당 작업자 2개면 서버 1 → 작업자 1,2 / 서버 2 → 작업자 3,4, proc-index 1~4."""
    script = ("gpu_resolve; load_launch_env; start_servers; make_worker_env; start_workers 2; "
              "forward_term; supervise_workers; echo CODES=${WORKER_CODES[*]}")
    rc, out, calls = box(script)
    assert rc == 0 and "CODES=0 0 0 0" in out, out
    w = worker_runs(calls)
    assert [arg_after(c, "--proc-index") for c in w] == ["1", "2", "3", "4"]
    assert [arg_after(c, "--network") for c in w] == [f"container:synth-sglang-{JOB}-{k}" for k in (1, 1, 2, 2)]


def test_sigterm_is_forwarded_and_codes_collected_under_set_e(box):
    """Slurm 의 SIGTERM(시간 제한 300 s 전)을 trap 이 작업자 전부에 전달하고, 깨워진 wait(128+)에 set -e 가 죽지 않아 종료 코드를 끝까지 모은다."""
    script = ("trap forward_term TERM INT; gpu_resolve; load_launch_env; start_servers; make_worker_env; start_workers 1; "
              "( sleep 1; kill -TERM $$ ) & supervise_workers; echo CODES=${WORKER_CODES[*]}")
    rc, out, calls = box(script)
    assert rc == 0 and "CODES=0 0" in out and "TERM → 작업자 2개" in out, out
    assert ["kill", "--signal=TERM", f"synth-{JOB}-1"] in calls and ["kill", "--signal=TERM", f"synth-{JOB}-2"] in calls


def test_first_worker_exit_terminates_the_rest(box):
    """작업자 하나가 먼저 끝나면(서버 사망 등) 나머지에 TERM 을 보내 job 전체를 정리한다 — 종료 코드는 그대로 모은다."""
    script = ("gpu_resolve; load_launch_env; start_servers; make_worker_env; start_workers 1; supervise_workers; "
              "echo CODES=${WORKER_CODES[*]}")
    rc, out, calls = box(script, FAKE_WORKER_EXIT_FIRST=f"synth-{JOB}-1", FAKE_WORKER_EXIT_CODE="5")
    assert rc == 0 and "먼저 종료" in out and "CODES=5 0" in out, out
    assert ["kill", "--signal=TERM", f"synth-{JOB}-2"] in calls


def test_stop_during_startup_does_not_start_more(box):
    """기동 중 정지 요청(STOPPING=1)이면 다음 서버를 띄우지 않고 130."""
    rc, out, calls = box("gpu_resolve; load_launch_env; STOPPING=1; start_servers")
    assert rc == 130 and server_runs(calls) == []


def test_cleanup_removes_everything(box):
    """EXIT 정리: 작업자·서버 컨테이너 제거와 서버 정지 호출."""
    script = ("gpu_resolve; load_launch_env; start_servers; make_worker_env; start_workers 1; forward_term; supervise_workers; "
              "stop_servers; cleanup_containers")
    rc, out, calls = box(script)
    assert rc == 0, out
    removed = {c[-1] for c in calls if c[:2] == ["rm", "-f"]}
    assert {f"synth-{JOB}-1", f"synth-sglang-{JOB}-1", f"synth-sglang-{JOB}-2"} <= removed
    assert ["stop", "-t", "30", f"synth-sglang-{JOB}-1"] in calls


# ---- 정적 점검: sbatch 들의 문법과 핵심 약속 ----------------------------------------------------------------

SLURM = PROJECT / "slurm"


@pytest.mark.parametrize("name", ["synth_worker.sbatch", "smoke_gpu.sbatch", "bench_tts.sbatch", "lib_gpu.sh",
                                  "graceful_stop.sh", "submit_gpus.sh"])
def test_shell_syntax(name):
    """bash -n 문법 검사."""
    assert subprocess.run(["bash", "-n", str(SLURM / name)], capture_output=True).returncode == 0


def directives(name: str) -> dict[str, str]:
    out = {}
    for ln in (SLURM / name).read_text(encoding="utf-8").splitlines():
        if ln.startswith("#SBATCH "):
            k, _, v = ln[len("#SBATCH "):].partition("=")
            out[k.strip()] = v.strip()
    return out


GPUS_PER_NODE = 8
NODE_CPU_EFCTV_MIN = 52


def test_sbatch_directives():
    """생산·시험 모두 GPU 1장·gpu·CPU 6. 시험은 nodelist 를 고정하지 않는다."""
    for name in ("synth_worker.sbatch", "smoke_gpu.sbatch"):
        d = directives(name)
        assert d["--gres"] == "gpu:1" and d["--partition"] == "gpu" and d["--cpus-per-task"] == "6", name
        assert "--nodelist" not in d
    assert directives("synth_worker.sbatch")["--signal"] == "B:TERM@300"


def test_cpus_per_task_lets_all_eight_jobs_start_on_a_node():
    """PR-02: 노드 유효 CPU(CPUEfctv 56, 단일 노드 은 52)에서 GPU 8장 = job 8개가 다 떠야 한다 — CPU 8 이면 7개(단일 노드 은 6개)만 뜬다."""
    cpus = int(directives("synth_worker.sbatch")["--cpus-per-task"])
    assert cpus * GPUS_PER_NODE <= NODE_CPU_EFCTV_MIN, f"{cpus} CPU x {GPUS_PER_NODE} job > 유효 CPU {NODE_CPU_EFCTV_MIN}"
    assert cpus >= 4


def body_lines(name: str) -> list[str]:
    return [ln for ln in (SLURM / name).read_text(encoding="utf-8").splitlines() if not ln.lstrip().startswith("#")]


def test_smoke_worker_uses_smoke_env_not_production_env():
    """PR-03 M13: 시험 작업자·준비·확인이 모두 시험 env(smoke.env)를 쓴다. WORKER_ENV_REL 지정이 빠지면 작업자가 $PROJECT/.env(생산 DB)를 쓴다."""
    body = body_lines("smoke_gpu.sbatch")
    set_at = [i for i, ln in enumerate(body) if ln.lstrip().startswith("CONFIG=") and "WORKER_ENV_REL=" in ln]
    assert len(set_at) == 1 and "smoke.env" in body[set_at[0]] and "$JOB" in body[set_at[0]]
    make_at = next(i for i, ln in enumerate(body) if ln.strip().startswith("make_worker_env"))
    start_at = next(i for i, ln in enumerate(body) if ln.strip().startswith("start_workers"))
    assert set_at[0] < make_at < start_at                           # 작업자 env 를 만들기 전에 지정한다
    env_args = [ln for ln in body if "--env-file" in ln]
    assert env_args and all("smoke.env" in ln for ln in env_args)
    assert not any(ln.strip().startswith("WORKER_ENV_REL=") and "smoke.env" not in ln for ln in body)   # 생산 .env 로 되돌리는 대입 없음


def test_worker_env_follows_worker_env_rel_not_production_env(box, tmp_path):
    """WORKER_ENV_REL 이 지정되면 worker.env 는 그 파일에서만 만들고(생산 .env 의 DB 값은 안 섞인다), 작업자는 그 파일을 --env-file 로 받는다."""
    (tmp_path / "proj" / "smoke.env").write_text(
        "DB_HOST=smoke-ip\nDB_PORT=3306\nDB_USER=root\nDB_PASSWORD=smoke-pw\nDB_NAME=synth_speech_smoke\n", encoding="utf-8")
    script = "gpu_resolve; load_launch_env; make_worker_env; start_servers; start_workers 1; forward_term; supervise_workers"
    rc, out, calls = box(script, WORKER_ENV_REL="smoke.env")
    assert rc == 0, out
    text = (tmp_path / "ident" / "worker.env").read_text(encoding="utf-8")
    assert "smoke-ip" in text and "smoke-pw" in text and "cpu-node" not in text and "app-pw" not in text
    app_runs = [c for c in worker_runs(calls) if "workflows.synth_worker" in c]
    assert app_runs and all(c[len(c) - 1 - c[::-1].index("--env-file") + 1] == "/app/smoke.env" for c in app_runs)   # 앱 인자의 마지막 --env-file


def test_server_stops_only_after_workers_are_gone():
    """PR-03 M16: TERM 때 작업자(그레이스풀)를 먼저 빼고 서버를 나중에 정지한다 — 순서를 sbatch 가 고정한다(supervise_workers 뒤 stop_servers)."""
    for name in ("synth_worker.sbatch", "smoke_gpu.sbatch"):
        body = body_lines(name)
        sup = next(i for i, ln in enumerate(body) if ln.strip() == "supervise_workers")
        stops = [i for i, ln in enumerate(body) if ln.strip().startswith("stop_servers")]
        assert stops and min(stops) > sup, f"{name}: 서버 정지가 작업자 종료 대기보다 앞선다"


def test_term_precedes_server_stop_in_call_order(box):
    """작업자 TERM 호출이 모두 서버 stop 호출보다 먼저 일어난다(가짜 docker 호출 순서)."""
    rc, out, calls = box("gpu_resolve; load_launch_env; start_servers; make_worker_env; start_workers 1; forward_term; "
                         "supervise_workers; stop_servers")
    assert rc == 0, out
    kills = [i for i, c in enumerate(calls) if c[:1] == ["kill"]]
    stops = [i for i, c in enumerate(calls) if c[:1] == ["stop"]]
    assert kills and stops and max(kills) < min(stops)


def test_graceful_stop_all_parses_job_ids_from_server_names(box, tmp_path):
    """PR-03 M15: --all 은 서버 컨테이너 synth-sglang-<job>-<k> 에서 job id(숫자만)를 뽑는다 — `152400-1` 같은 접미 포함 이름이면 마커가 어긋난다."""
    markers = tmp_path / "stopmarkers"
    names = "\n".join(["synth-sglang-152400-1", "synth-sglang-152400-2", "synth-sglang-152401-1", "synth-152400-1", "synth-152401-1"])
    rc, out, calls = box(f"bash {SLURM / 'graceful_stop.sh'} --all --wait 0 || true", FAKE_PS_NAMES=names,
                         STOP_MARKER_DIR=str(markers))
    assert sorted(p.name for p in markers.iterdir()) == ["152400", "152401"], out        # job 당 마커 1개, 서버 번호(-1/-2) 없음
    killed = [c[-1] for c in calls if c[:2] == ["kill", "--signal=TERM"]]
    assert sorted(killed) == ["synth-152400-1", "synth-152401-1"]                       # 작업자에만 TERM(서버는 아님)


def test_smoke_never_touches_production_db_or_storage():
    """시험은 자기 일회성 MySQL(smoke.env)과 output/smoke_gpu 저장소만 쓴다 — 생산 .env·/data/synth_speech 를 참조하지 않는다."""
    body = "\n".join(ln for ln in (SLURM / "smoke_gpu.sbatch").read_text(encoding="utf-8").splitlines()
                     if not ln.lstrip().startswith("#"))
    assert "smoke.env" in body and "/synth_speech" not in body.replace("synth_speech_smoke", "")
    assert "PROJECT/.env" not in body and '"$PROJECT/.env' not in body
    assert "--tmpfs /var/lib/mysql" in body                   # 디스크에 남지 않는 일회성 DB


def test_tool_containers_mount_data_read_only():
    """PR-06: 시험 준비·확인(smoke TOOL)과 생산 운영(Makefile PROD_TOOL)은 /data 를 읽기 전용으로만 마운트한다 — 쓰는 곳은 저장소 루트뿐."""
    smoke = "\n".join(body_lines("smoke_gpu.sbatch"))
    assert "-v /data:/data:ro" in smoke and "-v /data:/data " not in smoke
    assert '-v "$PROJECT:$PROJECT"' in smoke                       # 시험 출력(output/smoke_gpu/<job>)은 호스트 절대경로로 쓰므로 저장소 루트는 rw
    make = (PROJECT / "Makefile").read_text(encoding="utf-8")
    prod = next(ln for ln in make.splitlines() if ln.startswith("PROD_TOOL"))
    assert "-v $(DATA_DIR):/data:ro" in prod


# ---- 일일 DB 덤프 (src/scripts/db_dump.sh) ----------------------------------------------------------------------

DUMP = PROJECT / "src" / "scripts" / "db_dump.sh"
ENV_TXT = "DB_RO_HOST=cpu-node\nDB_RO_PORT=3307\nDB_RO_USER=synth_ro\nDB_RO_PASSWORD=s3cret-pw\nDB_RO_NAME=synth_speech\n"


def test_db_dump_atomic_and_password_not_in_argv(box, tmp_path):
    """덤프: 읽기 전용 계정으로 mysqldump(single-transaction·hex-blob), 비밀번호는 argv 에 없다, 검증된 덤프만 최종 이름으로."""
    envf = tmp_path / "e.env"
    envf.write_text(ENV_TXT, encoding="utf-8")
    out = tmp_path / "dumps"
    rc, text, calls = box(f"bash {DUMP} --env {envf} --out-dir {out}; echo RC=$?")
    assert "RC=0" in text and "덤프 완료" in text, text
    files = list(out.glob("synth_speech-*.sql.gz"))
    assert len(files) == 1 and not list(out.glob("*.tmp.*"))
    import gzip
    assert gzip.open(files[0]).read().decode() == "-- fake dump\n-- Dump completed on 2026-10-01  3:30:00\n"
    dump_call = next(c for c in calls if "mysqldump" in c)
    flat = " ".join(dump_call)
    assert "s3cret-pw" not in flat and "MYSQL_PWD" in dump_call           # 비밀번호는 환경변수로만(값은 argv 에 없다)
    for want in ("-hcpu-node", "-P3307", "-usynth_ro", "--single-transaction", "--hex-blob", "--no-tablespaces",
                 "synth_speech"):
        assert want in dump_call


@pytest.mark.parametrize("dump_out", ["", "-- fake dump\nINSERT INTO t VALUES (1);\n"])
def test_db_dump_rejects_empty_or_truncated_dump_even_with_exit_0(box, tmp_path, dump_out):
    """PR-05: mysqldump 가 0 으로 끝나도 내용이 없거나 `-- Dump completed` 로 끝나지 않으면(잘림) 성공으로 치지 않는다 — 최종 파일 없음, exit 3."""
    envf = tmp_path / "e.env"
    envf.write_text(ENV_TXT, encoding="utf-8")
    out = tmp_path / "dumps"
    rc, text, _ = box(f"bash {DUMP} --env {envf} --out-dir {out} || echo RC=$?", FAKE_DUMP_OUT=dump_out)
    assert "RC=3" in text and "덤프 완료" not in text, text
    assert not list(out.glob("synth_speech-*.sql.gz")) and not list(out.glob("*.tmp.*"))


def test_db_dump_failure_leaves_no_partial_file_and_prunes_only_old(box, tmp_path):
    """mysqldump 가 실패하면(비정상 종료) 최종 파일이 생기지 않고 비0 종료. 성공 시 오래된 덤프만 지우고 다른 파일은 둔다."""
    envf = tmp_path / "e.env"
    envf.write_text(ENV_TXT, encoding="utf-8")
    out = tmp_path / "dumps"
    out.mkdir()
    rc, text, _ = box(f"bash {DUMP} --env {envf} --out-dir {out} || echo RC=$?", FAKE_DUMP_RC="2")
    assert "RC=2" in text and not list(out.glob("synth_speech-*.sql.gz")) and not list(out.glob("*.tmp.*"))
    old = out / "synth_speech-2020-01-01.sql.gz"
    keep = out / "notes.txt"
    old.write_bytes(b"x")
    keep.write_text("keep", encoding="utf-8")
    os.utime(old, (1_000_000_000, 1_000_000_000))
    os.utime(keep, (1_000_000_000, 1_000_000_000))               # 다른 파일도 오래됐지만 덤프 이름이 아니라 지우면 안 된다
    rc, text, _ = box(f"bash {DUMP} --env {envf} --out-dir {out} --keep-days 14; echo RC=$?")
    assert "RC=0" in text and not old.exists() and keep.exists() and len(list(out.glob("synth_speech-2*.sql.gz"))) == 1


def test_db_dump_refuses_incomplete_env(box, tmp_path):
    """DB_RO_* 가 하나라도 비면 2 로 중단(조용히 다른 계정·빈 값으로 덤프하지 않는다)."""
    envf = tmp_path / "e.env"
    envf.write_text(ENV_TXT.replace("DB_RO_PASSWORD=s3cret-pw", "DB_RO_PASSWORD="), encoding="utf-8")
    rc, text, calls = box(f"bash {DUMP} --env {envf} --out-dir {tmp_path / 'd'} || echo RC=$?")
    assert "RC=2" in text and "DB_RO_PASSWORD" in text and not any("mysqldump" in c for c in calls)
