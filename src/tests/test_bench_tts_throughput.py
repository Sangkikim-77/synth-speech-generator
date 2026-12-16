"""scripts.bench_tts_throughput — 창 계산·경합 구간 분해·결과 필드·격자·종료 코드·가짜 백엔드 종단."""

from __future__ import annotations

import csv
import json
import os
import stat
import time
from pathlib import Path

import pytest

from scripts import bench_tts_throughput as bt
from tests.conftest import config_text


def _call(w, th, ts, te, audio, k=1, bin_id=0, **kw):
    """합성 호출 레코드(발화 k 개가 audio 초를 나눠 가진다)."""
    utts = [{"utt_id": i, "bin": bin_id, "dur": audio / k, "hit": False, "lead": 100, "trail": 120, "mid": 0.0,
             "len_ratio": 1.0, "sps": 6.0, "n_tokens": None, "error": None} for i in range(k)]
    rec = {"w": w, "th": th, "t_start": ts, "t_end": te, "k": k, "oom": False, "error": None, "utts": utts}
    rec.update(kw)
    return rec


def _static_calls(start, end, call_sec, audio_per_call, w=0):
    """[start, end) 동안 연속 호출."""
    out, t = [], start
    while t < end:
        out.append(_call(w, 0, t, t + call_sec, audio_per_call, k=4))
        t += call_sec
    return out


def test_prorata_avoids_batch_completion_artifact(app_cfg):
    """HANDOFF §5-12 함정: 창 [19.5, 20.5] 에 배치 완료 1회가 몰려도 처리량은 실제 10× 로 나온다."""
    calls = _static_calls(0.0, 60.0, 10.0, 100.0)  # 10 s 호출이 오디오 100 s → 10×
    bins = app_cfg.planner.length_bins
    m = bt.compute_metrics(calls, {}, 19.5, 20.5, bins, 1, 1, min_calls=5)
    completion_only = sum(100.0 for c in calls if 19.5 <= c["t_end"] <= 20.5) / 1.0
    assert completion_only == 100.0  # 완료 시각만 세면 100× (틀린 값)
    assert m["speed_x_gpu"] == pytest.approx(10.0)
    assert "워커·쓰레드별 창 안 호출 최소" in m["degraded"]  # 표본 부족은 사유로 드러난다
    long = bt.compute_metrics(calls, {}, 5.0, 55.0, bins, 1, 1, min_calls=5)
    assert long["speed_x_gpu"] == pytest.approx(10.0) and long["degraded"] == ""
    assert long["utt_per_sec"] == pytest.approx(0.4)


def test_segments_expose_contention(app_cfg):
    """경합 방어: 후반에 처리량이 반토막 나면 10구간 speed_x 와 cv 가 드러낸다."""
    calls = _static_calls(0.0, 50.0, 1.0, 10.0) + [_call(0, 0, 50.0 + i * 2, 52.0 + i * 2, 10.0, k=4) for i in range(25)]
    m = bt.compute_metrics(calls, {}, 0.0, 100.0, app_cfg.planner.length_bins, 1, 1, min_calls=5)
    assert m["speed_x_seg01"] == pytest.approx(10.0) and m["speed_x_seg10"] == pytest.approx(5.0)
    assert m["speed_x_seg_cv"] > 0.15
    assert "seg_cv" in bt.contention_flag(m, 1, 1)
    assert "gpu_procs 1→3" in bt.contention_flag({"speed_x_seg_cv": 0.01}, 1, 3)
    assert bt.contention_flag({"speed_x_seg_cv": None}, None, None) == ""


def test_utterance_stats_cpu_and_degraded(app_cfg):
    """발화 통계·실패·OOM·상한·CPU 코어·조기 종료 degraded."""
    bins = app_cfg.planner.length_bins
    c1 = _call(0, 0, 0.0, 2.0, 8.0, k=2, bin_id=1)
    c1["utts"][1].update(error="fake failure")
    c1["utts"][0].update(hit=True, sps=7.0, n_tokens=33)
    c2 = _call(0, 0, 2.0, 4.0, 8.0, k=2, bin_id=2)
    c3 = {"w": 0, "th": 0, "t_start": 4.0, "t_end": 4.1, "k": 2, "oom": True, "error": "oom: x", "utts": []}
    c4 = {"w": 0, "th": 0, "t_start": 4.1, "t_end": 10.0, "k": 3, "oom": False, "error": "TTSError: y", "utts": []}
    w1 = _call(1, 0, 0.0, 3.0, 6.0, k=1)  # 워커 1 은 정상 종료 기록 없음
    cpu = {0: [(0.0, 0.0), (10.0, 20.0)], 1: [(0.0, 0.0), (10.0, 5.0)]}
    m = bt.compute_metrics([c1, c2, c3, c4, w1], cpu, 0.0, 10.0, bins, 2, 1, min_calls=1, finished={0})
    assert m["oom_count"] == 1 and m["fail_count"] == 1 + 3
    assert m["n_utts_window"] == 4 + 1 + 2 + 3
    assert m["token_cap_hit_rate"] == pytest.approx(1 / 4)
    assert m["syl_per_sec_median_bin1"] == 7.0 and m["syl_per_sec_median_bin2"] == 6.0
    assert m["syl_per_sec_median_bin0"] == 6.0 and m["syl_per_sec_median_bin4"] is None
    assert m["n_tokens_available"] is True and m["cpu_cores"] == pytest.approx(2.5)
    assert m["rtf_p50"] is not None and "워커 1 가 정상 종료 기록 없이" in m["degraded"]
    empty = bt.compute_metrics([], {}, 0.0, 10.0, bins, 1, 2, min_calls=1)
    assert "측정 창에 호출 없음" in empty["degraded"] and empty["speed_x_gpu"] == 0 and empty["cpu_cores"] is None


def test_overlap_and_gpu_metrics():
    """겹침 비율(길이 0 호출 포함)·GPU 지표."""
    assert bt._overlap_frac(0, 10, 5, 20) == 0.5 and bt._overlap_frac(3, 3, 0, 5) == 1.0
    assert bt._overlap_frac(7, 7, 0, 5) == 0.0
    g = bt.gpu_metrics([(0, 10, 100), (5, 50, 900), (20, 90, 500)], 1, 10)
    assert g == {"gpu_util_mean": 50.0, "gpu_mem_peak_mb": 900}
    assert bt.gpu_metrics([], 0, 1) == {"gpu_util_mean": None, "gpu_mem_peak_mb": None}


def _args(**kw):
    base = ["--config", "c", "--texts", "t", "--speakers", "s"]
    for k, v in kw.items():
        base += [f"--{k.replace('_', '-')}", str(v)]
    return bt.parse_args(base)


def test_build_cells_grid(app_cfg):
    """격자: qwen_tts = procs×sub_batch×attn, sglang = concurrency, 공통 × threads."""
    cells = bt.build_cells(_args(backends="qwen_tts,sglang_omni", model_sizes="0.6B,1.7B", prompt_modes="icl",
                                 procs="1,2", sub_batch="1,8", concurrency="16,64", attn="sdpa,flash_attention_2",
                                 threads="2"), app_cfg)
    q = [c for c in cells if c.backend == "qwen_tts"]
    s = [c for c in cells if c.backend == "sglang_omni"]
    assert len(q) == 2 * 2 * 2 * 2 and len(s) == 2 * 2
    assert all(c.exec_kind == "server" and c.procs == 1 and c.attn == "-" for c in s)
    c = next(c for c in q if c.model_size == "1.7B" and c.attn == "flash_attention_2")
    assert c.tts_cfg.model_path.endswith("Qwen3-TTS-12Hz-1.7B-Base") and "1.7B" in c.tts_cfg.tts_model
    assert c.tts_cfg.attn_implementation == "flash_attention_2" and c.tts_cfg.adapter.endswith("Qwen3VoiceCloneAdapter")
    assert len({c.cell_id for c in cells}) == len(cells)


@pytest.mark.parametrize("kw,msg", [
    ({"backends": "vllm_omni"}, "2차 슬라이스"),
    ({"backends": "tensorrt"}, "알 수 없는 백엔드"),
    ({"model_sizes": "7B"}, "model-sizes"),
    ({"attn": "flash3"}, "attn"),
    ({"procs": "0"}, "procs"),
    ({"sub_batch": "a"}, "sub-batch"),
])
def test_build_cells_rejects(app_cfg, kw, msg):
    """1차 범위 밖·잘못된 축은 SetupError(종료 2)."""
    with pytest.raises(bt.SetupError) as ei:
        bt.build_cells(_args(**kw), app_cfg)
    assert msg in str(ei.value) and ei.value.code == 2


def test_sglang_without_commit_is_config_error(app_cfg, tmp_path):
    """sglang_omni 에 commit 이 없으면 셀 확장 단계에서 SetupError."""
    import dataclasses
    cfg = dataclasses.replace(app_cfg, tts=dataclasses.replace(app_cfg.tts, backend_options={}))
    with pytest.raises(bt.SetupError):
        bt.build_cells(_args(backends="sglang_omni"), cfg)


# ------------------------------------------------------------------ CLI 종단


def _write_cfg(tmp_path: Path, fake_opts: dict | None = None) -> Path:
    def m(d):
        if fake_opts is not None:
            d["tts"]["backend_options"]["fake"] = fake_opts
    p = tmp_path / "config.yaml"
    p.write_text(config_text(m), encoding="utf-8")
    return p


def _cli(tmp_path, texts_file, speakers_file, cfg=None, **kw):
    argv = ["--config", str(cfg or _write_cfg(tmp_path)), "--texts", str(texts_file), "--speakers", str(speakers_file),
            "--out", str(tmp_path / "out")]
    for k, v in kw.items():
        argv += [f"--{k.replace('_', '-')}", str(v)]
    return argv


def null_probe(needs_gpu):
    return bt.NullGpuProbe()


@pytest.mark.parametrize("kw,code", [
    ({"backends": "vllm_omni"}, 2),
    ({"backends": "fake", "stage": "quality"}, 2),
    ({"backends": "fake", "measure_sec": 0}, 2),
    ({"backends": "fake", "min_calls": 0}, 2),
    ({"backends": "qwen_tts"}, 5),
    ({"backends": "sglang_omni"}, 5),
])
def test_exit_codes(tmp_path, texts_file, speakers_file, kw, code):
    """종료 코드: 2 설정 오류(1차 범위 밖 포함) · 5 GPU 없음."""
    assert bt.main(_cli(tmp_path, texts_file, speakers_file, **kw), probe_factory=null_probe) == code


def test_exit_2_on_bad_inputs(tmp_path, texts_file, speakers_file):
    """config·텍스트·화자 파일 문제, ICL ref_text 누락, 결과 덮어쓰기는 종료 2."""
    ok = _cli(tmp_path, texts_file, speakers_file, backends="fake")
    assert bt.main(["--config", str(tmp_path / "nope.yaml")] + ok[2:], probe_factory=null_probe) == 2
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text(config_text(lambda d: d["infra"].__setitem__("infra_id", "BAD")), encoding="utf-8")
    assert bt.main(["--config", str(bad_cfg)] + ok[2:], probe_factory=null_probe) == 2
    t_idx = ok.index("--texts") + 1
    for content in (None, '{"text_id": "x", "text": "' + "가" * 500 + '"}\n'):  # 없음 / 구간 밖뿐
        p = tmp_path / "t_bad.jsonl"
        if content is None:
            p.unlink(missing_ok=True)
        else:
            p.write_text(content, encoding="utf-8")
        argv = list(ok)
        argv[t_idx] = str(p)
        assert bt.main(argv, probe_factory=null_probe) == 2
    s_idx = ok.index("--speakers") + 1
    cases = ["", "not json\n", '{"speaker_id": "a", "ref_audio": "/none.flac"}\n',
             f'{{"speaker_id": "a", "ref_audio": "{texts_file}"}}\n',  # ref_text 없음 + icl
             f'{{"speaker_id": "a", "ref_audio": "{texts_file}", "ref_text": "x"}}\n' * 2]  # 중복
    for content in cases:
        p = tmp_path / "s_bad.jsonl"
        p.write_text(content, encoding="utf-8")
        argv = list(ok)
        argv[s_idx] = str(p)
        assert bt.main(argv, probe_factory=null_probe) == 2, content
    argv = list(ok)
    argv[s_idx] = str(tmp_path / "missing.jsonl")
    assert bt.main(argv, probe_factory=null_probe) == 2
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "results.csv").write_text("x")
    assert bt.main(ok, probe_factory=null_probe) == 2


def test_cli_end_to_end_fake_static(tmp_path, texts_file, speakers_file):
    """가짜 백엔드 정적 배치 격자(procs 1·2 × sub_batch 2)를 끝까지 — results.csv·summary.md·run_meta.json·샘플."""
    cfg = _write_cfg(tmp_path, {"rate": 6.0, "delay_sec_per_call": 0.02, "delay_sec_per_utt": 0.005})
    argv = _cli(tmp_path, texts_file, speakers_file, cfg=cfg, backends="fake", procs="1,2", sub_batch="2",
                warmup_sec=0.3, measure_sec=1.5, min_calls=3, save_samples=1)
    t = time.time()
    assert bt.main(argv, probe_factory=null_probe) == 0
    assert time.time() - t < 60
    out = tmp_path / "out"
    raw = (out / "results.csv").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")  # utf-8-sig
    rows = list(csv.DictReader((out / "results.csv").open(encoding="utf-8-sig")))
    assert [r["procs"] for r in rows] == ["1", "2"]
    fields = bt.result_fields(bt.load_config(cfg, env_path=None).planner.length_bins)
    assert list(rows[0].keys()) == fields
    for r in rows:
        assert r["error"] == "" and float(r["wall_sec"]) == pytest.approx(1.5)
        assert r["fail_count"] == "0" and r["oom_count"] == "0" and r["gpu_util_mean"] == ""
    loaded = [r["degraded"] for r in rows if r["degraded"]]
    if not loaded:  # 처리량 단언은 정상 측정(degraded 없음)일 때만 — CPU 부족은 제품이 degraded 로 표시한다(BM-01 과 같은 원칙)
        for r in rows:
            assert float(r["speed_x_gpu"]) > 0 and r["speed_x_seg10"] != "" and r["cpu_cores"] != "", r
        assert float(rows[1]["speed_x_gpu"]) > float(rows[0]["speed_x_gpu"]) * 1.3  # 사본 2개면 처리량 증가
    meta = json.loads((out / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["db_or_storage_touched"] is False and meta["config_version"]
    assert meta["backend_info"][rows[0]["cell_id"]]["backend"] == "fake"
    assert meta["fixture"]["skipped_bad_lines"] == 1 and meta["lld_5_2_unverified"]["k_list_prompt"].startswith("이번")
    assert "구간당 200 문장 미만" in " ".join(meta["warnings"])
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "필요 배율" in summary and rows[0]["cell_id"] in summary
    samples = list((out / "samples").rglob("*.flac"))
    assert samples and len(samples) <= 2 * 5  # 셀 2개 × 구간 5개 × 1
    assert (out / "cells" / rows[1]["cell_id"] / "records_w1.jsonl").is_file()


def test_cli_end_to_end_fake_server_kind(tmp_path, texts_file, speakers_file):
    """가짜 서버형(동시성 C 쓰레드) 셀 — 쓰레드 수만큼 처리량이 늘고 발화별 상한이 적용된다."""
    cfg = _write_cfg(tmp_path, {"kind": "server", "delay_sec_per_call": 0.03})
    argv = _cli(tmp_path, texts_file, speakers_file, cfg=cfg, backends="fake", concurrency="1,4",
                warmup_sec=0.2, measure_sec=1.2, min_calls=3, required_x=100)
    assert bt.main(argv, probe_factory=null_probe) == 0
    rows = list(csv.DictReader((tmp_path / "out" / "results.csv").open(encoding="utf-8-sig")))
    assert [r["concurrency"] for r in rows] == ["1", "4"] and all(r["procs"] == "1" for r in rows)
    summary = (tmp_path / "out" / "summary.md").read_text(encoding="utf-8")
    assert "100.0×" in summary
    # BM-01: 동시성은 부하와 무관한 구조 증거로 단언한다 — 서로 다른 쓰레드가 호출을 남겼고 호출 구간이 겹친다.
    c1, _ = bt.read_records(tmp_path / "out" / "cells" / rows[0]["cell_id"] / "records_w0.jsonl")
    c4, _ = bt.read_records(tmp_path / "out" / "cells" / rows[1]["cell_id"] / "records_w0.jsonl")
    if rows[1]["degraded"] and len({c["th"] for c in c4}) < 4:
        pytest.skip(f"노드 CPU 부족 — 제품이 셀을 degraded 로 정직하게 표시: {rows[1]['degraded']}")
    assert {c["th"] for c in c1} == {0}
    assert {c["th"] for c in c4} == {0, 1, 2, 3}
    events = sorted([(c["t_start"], 1) for c in c4] + [(c["t_end"], -1) for c in c4])
    inflight = peak = 0
    for _, d in events:
        inflight += d
        peak = max(peak, inflight)
    assert peak >= 2, peak
    # 처리량 비율은 두 셀 모두 정상 측정(degraded 없음)일 때만 의미가 있다 — 아니면 사유를 남기고 건너뛴다.
    if rows[0]["degraded"] or rows[1]["degraded"]:
        pytest.skip(f"처리량 비율 생략(부하 부족): {rows[0]['degraded']!r} / {rows[1]['degraded']!r}")
    assert float(rows[1]["speed_x_gpu"]) > 1.8 * float(rows[0]["speed_x_gpu"])
    assert "필요 GPU 수" in summary  # 후보 셀이 있을 때만 출력된다


def test_cli_cell_load_failure_is_recorded(tmp_path, texts_file, speakers_file, monkeypatch):
    """워커 로드 실패는 셀 error 로 기록되고 실행은 계속(종료 0)."""
    monkeypatch.setitem(bt.BACKENDS, "fake", "lib.tts.fake.NoSuchAdapter")
    monkeypatch.setattr(bt, "exec_kind_of", lambda b, cfg: "static")
    argv = _cli(tmp_path, texts_file, speakers_file, backends="fake", warmup_sec=0, measure_sec=0.5)
    assert bt.main(argv, probe_factory=null_probe) == 0
    rows = list(csv.DictReader((tmp_path / "out" / "results.csv").open(encoding="utf-8-sig")))
    assert "load 실패" in rows[0]["error"]
    assert "최고 셀: 없음" in (tmp_path / "out" / "summary.md").read_text(encoding="utf-8")


# ------------------------------------------------------------------ 보조 함수


def test_required_x_eligible_and_unverified(app_cfg):
    """필요 배율(override·마감일·기본값), 후보 조건, §5-2 미확인 요약."""
    import dataclasses
    assert bt.required_x(app_cfg, 200.0) == (200.0, "--required-x 지정")
    assert bt.required_x(app_cfg, None)[0] == pytest.approx(app_cfg.project.target_hours / (90 * 24))
    cfg = dataclasses.replace(app_cfg, project=dataclasses.replace(app_cfg.project, start_date="2026-10-01",
                                                                   deadline="2026-12-30"))
    x, basis = bt.required_x(cfg, None)
    assert x == pytest.approx(cfg.project.target_hours * 3600 / (90 * 86400)) and "90일" in basis
    good = {"error": "", "degraded": "", "oom_count": 0, "n_utts_window": 1000, "fail_count": 5}
    assert bt.eligible(good) and not bt.eligible({**good, "fail_count": 6})
    assert not bt.eligible({**good, "oom_count": 1}) and not bt.eligible({**good, "n_utts_window": 0})
    rows = [{"backend": "qwen_tts", "cell_id": "a", "sub_batch": 4, "attn": "sdpa", "error": "",
             "n_tokens_available": False},
            {"backend": "qwen_tts", "cell_id": "b", "sub_batch": 1, "attn": "flash_attention_2", "error": "x"}]
    u = bt.unverified_checks(rows)
    assert "1개" in u["k_list_prompt"] and "대체식" in u["n_tokens_returned"] and "flash_attention_2: 오류 셀 1개" in u["fa2_vs_sdpa"]


def test_git_sha_and_read_records(tmp_path):
    """.git 직접 읽기(ref·packed-refs·detached), 잘린 records 줄 무시."""
    g = tmp_path / ".git"
    (g / "refs" / "heads").mkdir(parents=True)
    (g / "HEAD").write_text("ref: refs/heads/main\n")
    (g / "refs" / "heads" / "main").write_text("aaa\n")
    assert bt.git_sha(tmp_path) == "aaa"
    (g / "refs" / "heads" / "main").unlink()
    (g / "packed-refs").write_text("# pack\nbbb refs/heads/main\n")
    assert bt.git_sha(tmp_path) == "bbb"
    (g / "HEAD").write_text("ccc\n")
    assert bt.git_sha(tmp_path) == "ccc"
    assert bt.git_sha(tmp_path / "none") is None
    r = tmp_path / "r.jsonl"
    r.write_text('{"w": 0, "t_start": 1, "t_end": 2}\n\n{"type": "cpu", "w": 0, "samples": [[0, 0]]}\n{"trunc', encoding="utf-8")
    calls, cpu = bt.read_records(r)
    assert len(calls) == 1 and cpu == [(0, 0)]
    assert bt.read_records(tmp_path / "none.jsonl") == ([], [])


def test_nvidia_smi_probe_with_stub(tmp_path, monkeypatch):
    """nvidia-smi 병행 샘플링·GPU 정보·프로세스 수 — PATH 에 가짜 nvidia-smi."""
    script = tmp_path / "bin" / "nvidia-smi"
    script.parent.mkdir()
    script.write_text(
        "#!/bin/sh\n"
        'case "$*" in\n'
        '  *-L*) echo "GPU 0: NVIDIA H100 80GB HBM3 (UUID: x)";;\n'
        '  *compute-apps*) printf "11\\n22\\n";;\n'
        '  *-lms*) while true; do echo "57, 1234"; echo "bad line"; sleep 0.05; done;;\n'
        '  *index,name*) echo "0, NVIDIA H100 80GB HBM3, 550.54, 81559";;\n'
        "esac\n")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{script.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,4")
    p = bt.NvidiaSmiProbe()
    assert p.gpu_index == "3" and p.available() and p.compute_procs() == 2
    assert p.gpu_info() == [{"index": "0", "name": "NVIDIA H100 80GB HBM3", "driver": "550.54", "memory_total_mb": "81559"}]
    p.start()
    time.sleep(0.4)
    samples = p.stop()
    assert samples and samples[0][1:] == (57.0, 1234.0)
    assert isinstance(bt.default_probe_factory(True), bt.NvidiaSmiProbe)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    assert not bt.NvidiaSmiProbe().available()
    assert isinstance(bt.default_probe_factory(False), bt.NullGpuProbe)
    n = bt.NullGpuProbe()
    assert n.gpu_info() == [] and n.stop() == [] and n.compute_procs() is None and n.start() is None
