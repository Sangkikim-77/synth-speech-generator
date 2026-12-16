'서버 기동 인자·수용 한도 단일 정본(lib.launch_env)'

from __future__ import annotations

import shlex
from dataclasses import replace

import pytest

from lib import launch_env as le
from lib.config import parse_config
from lib.errors import ConfigError
from tests.conftest import config_dict, config_text

FREE_80G = 81559
HARNESS_STATIC_GB = 12.0


def frac_formula(static_gb: float, free_gib: float, overhead_gb: float = 5.0) -> float:
    """기대 비율 공식: static ÷ (여유 − launch_overhead)."""
    return static_gb / (free_gib - overhead_gb)


def parse_env(text: str) -> dict[str, str]:
    """KEY='v' 줄 → dict."""
    return {k: (shlex.split(v)[0] if v else "") for k, v in (ln.split("=", 1) for ln in text.strip().splitlines())}


def opts_of(app_cfg) -> dict:
    return app_cfg.tts.backend_options["sglang_omni"]


def test_repo_config_defaults_are_production_safe(app_cfg):
    """저장소 config: 기본 엔진 sglang_omni, GPU 당 서버 2개 × (서버당 작업자 1 × 동시성 64 ≤ 한도 128), 메모리 합계 ≤ 예산."""
    env = le.launch_env(app_cfg)
    assert env["SSG_BACKEND"] == "sglang_omni"
    assert int(env["SSG_SERVERS_PER_GPU"]) == 2 and int(env["SSG_CONCURRENCY"]) == 64
    assert int(env["SSG_PROCS_PER_SERVER"]) * int(env["SSG_CONCURRENCY"]) <= int(env["SSG_SERVER_CAPACITY"])
    assert env["SSG_CUDA_GRAPH_MAX_BS"] == "64" and env["SSG_MAX_RUNNING_REQUESTS"] == "64"
    o = opts_of(app_cfg)
    assert int(env["SSG_SERVERS_PER_GPU"]) * (o["server_static_gb"] + o["peak_extra_gb"]) <= o["gpu_peak_budget_gb"]
    assert app_cfg.project.deadline is None


def test_thread_limits_and_sampling_come_from_config(app_cfg):
    """쓰레드 수는 config threads.omp_num_threads, 샘플링은 tts.generation_kwargs(T 0.9·top_k 50·top_p 1.0·rp 1.05), seed 는 안 보냄."""
    env = le.launch_env(app_cfg)
    assert env["SSG_OMP_THREADS"] == "2" and env["SSG_SEND_SEED"] == "0"
    assert app_cfg.tts.generation_kwargs == {"temperature": 0.9, "top_k": 50, "top_p": 1.0, "repetition_penalty": 1.05}


def test_cli_prints_all_server_args(tmp_path, capsys):
    """CLI 출력 = sbatch 들이 eval 하는 변수. --model-size 로 모델 id 치환."""
    p = tmp_path / "c.yaml"
    p.write_text(config_text(), encoding="utf-8")
    assert le.main(["--config", str(p), "--model-size", "1.7B"]) == 0
    env = parse_env(capsys.readouterr().out)
    opts = config_dict()["tts"]["backend_options"]["sglang_omni"]
    assert env["SSG_MODEL_ID"] == opts["model_id"].replace("{model_size}", "1.7B") and env["SSG_MODEL_SIZE"] == "1.7B"
    for k, key in (("SSG_SERVERS_PER_GPU", "servers_per_gpu"), ("SSG_SERVER_STATIC_GB", "server_static_gb"),
                   ("SSG_MAX_RUNNING_REQUESTS", "max_running_requests"),
                   ("SSG_MAX_QUEUED_REQUESTS", "max_queued_requests"),
                   ("SSG_CUDA_GRAPH_MAX_BS", "cuda_graph_max_bs")):
        assert float(env[k]) == float(opts[key])
    assert env["SSG_SERVER_CAPACITY"] == str(opts["max_running_requests"] + opts["max_queued_requests"])
    assert env["SSG_SERVER_PORT"] == "8000" and env["SSG_SERVER_COMMIT"] == opts["commit"]
    assert "SSG_MEM_FRACTION_STATIC" not in env   # 비율은 서버마다 기동 직전에 계산한다(--free-mib)


@pytest.mark.parametrize("patch", [
    {"max_running_requests": 0}, {"max_queued_requests": None}, {"cuda_graph_max_bs": None},
    {"server_static_gb": None}, {"servers_per_gpu": 0}, {"cuda_graph_max_bs": 32},
    {"server_static_gb": 0}, {"peak_extra_gb": -1},
    {"server_static_gb": 20.0},      # 2 × (20 + 23) = 86 > 70 — 합성 중 최고치 합계가 예산 초과
    {"servers_per_gpu": 3},          # 3 × (8 + 23) = 93 > 70
])
def test_rejects_unsafe_or_missing_server_args(tmp_path, capsys, patch):
    """누락·0·graph < running·메모리 예산 초과는 ConfigError(폴백 없음 — 서버 기본 16/16 로 조용히 뜨지 않게)."""
    def mut(d):
        d["tts"]["backend_options"]["sglang_omni"].update(patch)

    p = tmp_path / "c.yaml"
    p.write_text(config_text(mut), encoding="utf-8")
    assert le.main(["--config", str(p)]) == 2
    assert "설정 오류" in capsys.readouterr().err


def test_budget_boundary_is_inclusive(app_cfg):
    """servers × (static + peak_extra) == 예산 은 통과(경계 포함), 0.01 만 넘어도 거부 — 경계는 config 값으로 만든다."""
    o = opts_of(app_cfg)
    need = o["servers_per_gpu"] * (o["server_static_gb"] + o["peak_extra_gb"])
    t = replace(app_cfg.tts, backend_options={"sglang_omni": {**o, "gpu_peak_budget_gb": need}})
    le.server_options(t, "sglang_omni")
    t2 = replace(app_cfg.tts, backend_options={"sglang_omni": {**o, "gpu_peak_budget_gb": need - 0.01}})
    with pytest.raises(ConfigError, match="예산"):
        le.server_options(t2, "sglang_omni")


def test_check_capacity_is_per_server(app_cfg):
    """서버 1개당 작업자 수 × C ≤ running + queued(= 128) 만 통과. 위반은 503 을 예고하는 ConfigError."""
    t = app_cfg.tts
    assert le.check_capacity(t, "sglang_omni", 1, 64)["capacity"] == 128
    assert le.check_capacity(t, "sglang_omni", 2, 64)["procs"] == 2     # 128 == 128 경계
    with pytest.raises(ConfigError, match="503"):
        le.check_capacity(t, "sglang_omni", 2, 65)


def test_per_server_memory_fraction_matches_measured_harness(app_cfg):
    '서버마다 따로 계산: 첫 서버는 빈 GPU 의 여유, 둘째는 첫 서버가 잡은 뒤의 여유 → 둘째 비율이 더 크다.'
    o = opts_of(app_cfg)
    assert o["launch_overhead_gb"] == 5.0   # 식의 상수 5.0 가정 확인
    # ① 식 — static 을 하네스 값으로 고정
    th = replace(app_cfg.tts, backend_options={"sglang_omni": {**o, "server_static_gb": HARNESS_STATIC_GB}})
    h1 = le.server_mem_fraction(th, "sglang_omni", FREE_80G)
    h2 = le.server_mem_fraction(th, "sglang_omni", 61 * 1024)
    assert h1 == pytest.approx(HARNESS_STATIC_GB / (FREE_80G / 1024 - 5.0), abs=1e-4) and 0.158 < h1 < 0.163
    assert h2 == pytest.approx(HARNESS_STATIC_GB / (61 - 5.0), abs=1e-4) and h2 > h1
    assert h1 * (FREE_80G / 1024 - 5.0) == pytest.approx(HARNESS_STATIC_GB, abs=0.01)
    assert h2 * (61 - 5.0) == pytest.approx(HARNESS_STATIC_GB, abs=0.01)
    # ② 현재 config 값
    sg = o["server_static_gb"]
    t = app_cfg.tts
    f1 = le.server_mem_fraction(t, "sglang_omni", FREE_80G)
    f2 = le.server_mem_fraction(t, "sglang_omni", 61 * 1024)
    assert f1 == pytest.approx(frac_formula(sg, FREE_80G / 1024), abs=1e-4) and f2 > f1
    assert f2 == pytest.approx(frac_formula(sg, 61), abs=1e-4)
    assert f1 * (FREE_80G / 1024 - 5.0) == pytest.approx(sg, abs=0.01)


def test_memory_fraction_refuses_when_gpu_is_busy(app_cfg):
    """여유가 서버 1개 필요량(static + peak_extra)보다 작으면(남이 쓰는 GPU) 띄우지 않는다."""
    o = opts_of(app_cfg)
    need_mib = (o["server_static_gb"] + o["peak_extra_gb"]) * 1024
    with pytest.raises(ConfigError, match="여유"):
        le.server_mem_fraction(app_cfg.tts, "sglang_omni", need_mib - 1024)
    le.server_mem_fraction(app_cfg.tts, "sglang_omni", need_mib)   # 경계는 통과


def test_memory_fraction_bounds(app_cfg):
    """계산 비율이 [0.05, 0.85) 밖이면 거부(예: static 이 거의 전체인 설정)."""
    big = replace(app_cfg.tts, backend_options={"sglang_omni": {**opts_of(app_cfg), "server_static_gb": 34.0,
                                                               "peak_extra_gb": 0.0, "gpu_peak_budget_gb": 100.0,
                                                               "launch_overhead_gb": 5.0}})
    with pytest.raises(ConfigError, match="밖"):
        le.server_mem_fraction(big, "sglang_omni", 41 * 1024)   # 34 ÷ 36 = 0.94


def test_cli_free_mib_prints_only_fraction(tmp_path, capsys):
    """--free-mib: sbatch 가 서버 기동 직전에 부르는 형태 — SSG_SERVER_FRAC 한 줄. 여유 부족이면 exit 2."""
    p = tmp_path / "c.yaml"
    p.write_text(config_text(), encoding="utf-8")
    assert le.main(["--config", str(p), "--free-mib", str(FREE_80G)]) == 0
    out = parse_env(capsys.readouterr().out)
    sg = opts_of(parse_config(config_text()))["server_static_gb"]
    assert list(out) == ["SSG_SERVER_FRAC"]
    assert float(out["SSG_SERVER_FRAC"]) == pytest.approx(frac_formula(sg, FREE_80G / 1024), abs=1e-4)
    assert le.main(["--config", str(p), "--free-mib", "1000"]) == 2
    assert "여유" in capsys.readouterr().err


def test_non_sglang_backend_has_no_server_args(app_cfg):
    """정적 백엔드는 서버 인자를 내지 않는다(sbatch 는 sglang_omni 가 아니면 중단)."""
    cfg = replace(app_cfg, tts=replace(app_cfg.tts, adapter="lib.tts.fake.FakeTTSAdapter"))
    env = le.launch_env(cfg)
    assert env["SSG_BACKEND"] == "fake" and "SSG_MAX_RUNNING_REQUESTS" not in env
    assert parse_config(config_text()).tts.adapter.endswith("SglangOmniAdapter")
