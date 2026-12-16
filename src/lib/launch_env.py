"""서버 기동 인자·수용 한도의 단일 정본 해석 (BM-02/03/04).

sbatch 들(`slurm/synth_worker.sbatch`·`slurm/smoke_gpu.sbatch`·`slurm/bench_tts.sbatch`)이 이 모듈의 출력을 eval 해
SGLang-Omni 서버에 같은 값(모델 id·커밋·이미지·포트·max_running/queued_requests·cuda_graph_max_bs·서버 메모리)을
넘긴다. DB 의존 없음(벤치 이미지에서도 돈다).

    python -m lib.launch_env --config config.yaml [--model-size 1.7B]        # 셸 변수 SSG_*
    python -m lib.launch_env --config config.yaml --free-mib 81559           # 이 순간 여유 메모리로 서버 비율 한 줄

GPU 1장에 서버를 N 개(servers_per_gpu) 띄운다. sglang 의 mem_fraction_static 은 **서버가 weight 를 올리는 순간의
여유 메모리** 대비 비율이라(80 GB 가 아니다) 서버마다 기동 직전 여유 메모리로 따로 계산한다(`server_mem_fraction`).
"""

from __future__ import annotations

import argparse
import shlex
import sys

from lib.config import AppConfig, ConfigError, TTSCfg, load_config
from lib.tts.base import backend_options_for
from lib.tts.registry import resolve_class

SERVER_KEYS = ("servers_per_gpu", "max_running_requests", "max_queued_requests", "cuda_graph_max_bs",
               "server_static_gb", "launch_overhead_gb", "peak_extra_gb", "gpu_peak_budget_gb")
MAX_FRACTION = 0.85    # sglang 비율 상한(이 이상은 합성 중 추가 사용분을 못 담는다)
MIN_FRACTION = 0.05    # 이보다 작으면 KV 풀이 사실상 0


def backend_of(tts: TTSCfg) -> str:
    """cfg.adapter 의 BACKEND 이름."""
    return resolve_class(tts.adapter).BACKEND


def server_options(tts: TTSCfg, backend: str) -> dict:
    """서버 기동 인자(없으면 ConfigError — 폴백 없음: 서버 기본 16/16·0.85 는 생산에 부적합하다).

    검사: 서버 수 ≥ 1 · running ≥ 1 · queued ≥ 0 · cuda_graph_max_bs ≥ running(작으면 큰 배치가 graph 를 못 탄다) ·
    **서버 수 × (static + peak_extra) ≤ gpu_peak_budget_gb**(합성 중 최고치 합계가 GPU 를 넘지 않게).
    """
    opts = backend_options_for(tts, backend)
    where = f"tts.backend_options.{backend}"
    missing = [k for k in SERVER_KEYS if opts.get(k) in (None, "")]
    if missing:
        raise ConfigError(where, f"서버 기동 인자 누락 {missing} — config 단일 정본에 둘 것")
    servers = int(opts["servers_per_gpu"])
    running = int(opts["max_running_requests"])
    queued = int(opts["max_queued_requests"])
    graph = int(opts["cuda_graph_max_bs"])
    static, overhead = float(opts["server_static_gb"]), float(opts["launch_overhead_gb"])
    extra, budget = float(opts["peak_extra_gb"]), float(opts["gpu_peak_budget_gb"])
    if servers < 1:
        raise ConfigError(f"{where}.servers_per_gpu", "1 이상이어야 한다")
    if running < 1 or queued < 0:
        raise ConfigError(where, "max_running_requests ≥ 1, max_queued_requests ≥ 0")
    if graph < running:
        raise ConfigError(f"{where}.cuda_graph_max_bs",
                          f"{graph} < max_running_requests {running} — 서버 기동 실패 또는 graph 미사용")
    if static <= 0 or overhead < 0 or extra < 0 or budget <= 0:
        raise ConfigError(where, "server_static_gb·gpu_peak_budget_gb > 0, launch_overhead_gb·peak_extra_gb ≥ 0")
    if servers * (static + extra) > budget:
        raise ConfigError(
            f"{where}.gpu_peak_budget_gb",
            f"서버 {servers} × (static {static} + peak_extra {extra}) = {servers * (static + extra)} GiB"
            f" > 예산 {budget} GiB — OOM 위험",
        )
    return {"servers_per_gpu": servers, "max_running_requests": running, "max_queued_requests": queued,
            "cuda_graph_max_bs": graph, "server_static_gb": static, "launch_overhead_gb": overhead,
            "peak_extra_gb": extra, "gpu_peak_budget_gb": budget}


def server_mem_fraction(tts: TTSCfg, backend: str, free_mib: float) -> float:
    'launch env'
    so = server_options(tts, backend)
    free_gb = free_mib / 1024.0
    need = so["server_static_gb"] + so["peak_extra_gb"]
    if free_gb < need:
        raise ConfigError("gpu", f"여유 메모리 {free_gb:.1f} GiB < 서버 1개 필요량 {need:.1f} GiB(static + peak_extra)"
                                 " — 띄우지 않는다")
    frac = so["server_static_gb"] / (free_gb - so["launch_overhead_gb"])
    if not MIN_FRACTION <= frac < MAX_FRACTION:
        raise ConfigError("gpu", f"계산된 mem_fraction_static {frac:.4f} 가 [{MIN_FRACTION}, {MAX_FRACTION}) 밖"
                                 f" (여유 {free_gb:.1f} GiB)")
    return round(frac, 4)


def check_capacity(tts: TTSCfg, backend: str, procs: int, concurrency: int) -> dict:
    """**서버 1개당** in-flight(그 서버에 붙은 작업자 수 procs × C) ≤ 서버 수용 한도(running + queued).

    작업자는 자기 서버에만 요청을 보내므로(서버와 1:1 — 서버마다 네트워크 네임스페이스를 공유) 한도는 서버별이다.
    위반 → ConfigError(작업자 exit 2).
    """
    so = server_options(tts, backend)
    capacity = so["max_running_requests"] + so["max_queued_requests"]
    if procs * concurrency > capacity:
        raise ConfigError(
            f"tts.backend_options.{backend}",
            f"procs({procs}) × concurrency({concurrency}) = {procs * concurrency} > 서버 수용 한도 "
            f"running({so['max_running_requests']}) + queued({so['max_queued_requests']}) = {capacity} — 503 queue full",
        )
    return {**so, "capacity": capacity, "procs": procs, "concurrency": concurrency}


def launch_env(cfg: AppConfig, model_size: str | None = None) -> dict[str, str]:
    """sbatch 용 셸 변수(config 단일 출처 — R10 하드코딩 금지)."""
    tts = cfg.tts
    size = model_size or tts.model_size
    backend = backend_of(tts)
    opts = backend_options_for(tts, backend)
    base_url = str(opts.get("base_url", "http://127.0.0.1:8000"))
    env = {
        "SSG_BACKEND": backend,
        "SSG_MODEL_SIZE": size,
        "SSG_MODEL_ID": str(opts.get("model_id", tts.tts_model)).replace("{model_size}", size),
        "SSG_SERVER_COMMIT": str(opts.get("commit", "")),
        "SSG_SERVER_IMAGE": str(opts.get("image", "")),
        "SSG_SERVER_PORT": base_url.rstrip("/").rsplit(":", 1)[-1],
        "SSG_CONCURRENCY": str(opts.get("concurrency", cfg.synth_worker.sub_batch_size)),
        "SSG_STORAGE_ROOT": cfg.infra.storage_root,
        "SSG_STOP_MARKER_DIR": cfg.slurm.stop_marker_dir or f"{cfg.infra.storage_root}/_control/stop",
        "SSG_MIN_RUNTIME_SEC": str(int(cfg.slurm.min_runtime_sec)),
        "SSG_PROCS_PER_SERVER": str(cfg.slurm.procs_per_server),
        "SSG_OMP_THREADS": str(cfg.threads.omp_num_threads),
        "SSG_SEND_SEED": "1" if opts.get("send_seed", True) else "0",
        "SSG_CONFIG_VERSION": cfg.config_version,
        "SSG_DB_ENV_PREFIX": cfg.db.env_prefix,
    }
    if backend == "sglang_omni":
        so = server_options(tts, backend)
        env.update({
            "SSG_SERVERS_PER_GPU": str(so["servers_per_gpu"]),
            "SSG_SERVER_STATIC_GB": str(so["server_static_gb"]),
            "SSG_CUDA_GRAPH_MAX_BS": str(so["cuda_graph_max_bs"]),
            "SSG_MAX_RUNNING_REQUESTS": str(so["max_running_requests"]),
            "SSG_MAX_QUEUED_REQUESTS": str(so["max_queued_requests"]),
            "SSG_SERVER_CAPACITY": str(so["max_running_requests"] + so["max_queued_requests"]),
        })
    return env


def render(env: dict[str, str]) -> str:
    """KEY='value' 줄들(셸 eval 용)."""
    return "\n".join(f"{k}={shlex.quote(v)}" for k, v in env.items())


def main(argv: list[str] | None = None) -> int:
    """출력 후 0, 설정 오류 2. --free-mib 가 있으면 SSG_SERVER_FRAC 한 줄만(서버 기동 직전 호출)."""
    ap = argparse.ArgumentParser(prog="launch_env")
    ap.add_argument("--config", required=True)
    ap.add_argument("--model-size", default=None)
    ap.add_argument("--free-mib", type=float, default=None,
                    help="지금 GPU 의 여유 메모리(MiB). 주면 이 값으로 서버 비율(SSG_SERVER_FRAC)만 출력")
    args = ap.parse_args(argv)
    try:
        cfg = load_config(args.config, env_path=None)
        if args.free_mib is not None:
            frac = server_mem_fraction(cfg.tts, backend_of(cfg.tts), args.free_mib)
            print(render({"SSG_SERVER_FRAC": f"{frac:.4f}"}))
        else:
            print(render(launch_env(cfg, args.model_size)))
    except ConfigError as e:
        print(f"설정 오류: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
