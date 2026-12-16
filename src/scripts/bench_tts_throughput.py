"""GPU 처리량 벤치마크 (LLD §9-1, WBS 0-1a) — 1차 슬라이스.

    python -m scripts.bench_tts_throughput --config config.yaml --texts fx.jsonl --speakers refs.jsonl \
        --backends qwen_tts,sglang_omni --model-sizes 0.6B,1.7B --prompt-modes icl,x_vector_only \
        --procs 1,2 --sub-batch 1,8 --concurrency 16,64 --attn sdpa --threads 2 \
        --warmup-sec 60 --measure-sec 300 --out output/bench/<run_id>/ [--save-samples 5]

종료 코드: 0 정상 · 2 설정 오류 · 5 GPU 없음.
1차 범위 밖(명확한 오류 = 종료 2): --backends vllm_omni, --stage quality.
DB·저장소 무접촉 — 쓰기는 --out 아래뿐.

처리량 창(선행 자산 HANDOFF.md §5-12 의 함정 회피): 정적 배치는 완료 시각이 배치 단위로 뭉쳐,
창 안에서 "완료된" 오디오만 세면 창이 처리량 대신 배치 지연을 잰다. 그래서 호출마다 오디오를
[시작, 끝] 구간에 균등 배분하고 측정 창과 겹친 비율만큼 센다(pro-rata). 워커·쓰레드별 창 안
호출 수가 min_calls 미만이면 값은 내되 degraded 사유를 붙이고 요약의 최고 셀 후보에서 뺀다.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import datetime as dt
import json
import math
import os
import queue
import shutil
import socket
import statistics
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from lib import scoring
from lib.bins import bin_of, overflow_bin_id
from lib.config import MODEL_SIZES, PROMPT_MODES, AppConfig, LengthBin, load_config
from lib.errors import ConfigError
from lib.text import JsonlShardSource, count_syllables, estimate_sec
from lib.tts.base import SpeakerRef
from lib.tts.registry import BACKENDS, resolve_class
from scripts.bench_worker import BenchText

EXIT_OK, EXIT_CONFIG, EXIT_NO_GPU = 0, 2, 5
N_SEGMENTS = 10
ATTN_CHOICES = ("sdpa", "flash_attention_2", "eager")
NOT_IN_SLICE_BACKENDS = {"vllm_omni": "vllm_omni 백엔드는 2차 슬라이스 — 아직 구현되지 않았다(LLD §5-3)"}
GPU_UTILIZATION_FACTOR = 0.85  # LLD §9-1 summary 필요 GPU 수 식

SRC_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = SRC_DIR.parent


class SetupError(Exception):
    """실행 전 검증 실패 — 종료 코드를 담는다."""

    def __init__(self, msg: str, code: int = EXIT_CONFIG) -> None:
        """msg: 사유, code: 종료 코드(2 또는 5)."""
        super().__init__(msg)
        self.code = code


@dataclass(frozen=True)
class Cell:
    """벤치 격자의 한 칸."""

    cell_id: str
    backend: str
    model_size: str
    prompt_mode: str
    attn: str
    procs: int
    sub_batch: int
    concurrency: int
    threads: int
    exec_kind: str
    tts_cfg: Any  # TTSCfg


# ------------------------------------------------------------------ 입력


def _csv_list(s: str) -> list[str]:
    """'a,b' → ['a','b']."""
    return [x.strip() for x in s.split(",") if x.strip()]


def _int_list(s: str, name: str) -> list[int]:
    """'1,2' → [1,2] (양의 정수). 위반 → SetupError."""
    try:
        vals = [int(x) for x in _csv_list(s)]
    except ValueError as e:
        raise SetupError(f"--{name}: 정수 목록이어야 한다 ({s!r})") from e
    if not vals or any(v < 1 for v in vals):
        raise SetupError(f"--{name}: 1 이상의 정수가 하나 이상 필요 ({s!r})")
    return vals


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """CLI 인자(LLD §9-1). 인자 오류는 argparse 가 종료 2 로 끝낸다."""
    ap = argparse.ArgumentParser(prog="bench_tts_throughput", description="GPU 처리량 벤치마크 (LLD §9-1)")
    ap.add_argument("--config", required=True)
    ap.add_argument("--texts", required=True, help="구간별 층화 표본 JSONL(A-02 형식)")
    ap.add_argument("--speakers", required=True, help='JSONL {"speaker_id","ref_audio","ref_text"?}')
    ap.add_argument("--backends", default="qwen_tts")
    ap.add_argument("--model-sizes", default="0.6B")
    ap.add_argument("--prompt-modes", default="icl")
    ap.add_argument("--procs", default="1", help="정적 배치 백엔드: GPU 1장 위 모델 사본 수")
    ap.add_argument("--sub-batch", default="1", help="정적 배치 크기")
    ap.add_argument("--concurrency", default="16", help="서버 백엔드: 동시 요청 수")
    ap.add_argument("--attn", default="sdpa", help="qwen_tts 만")
    ap.add_argument("--threads", default="2", help="OMP_NUM_THREADS 축")
    ap.add_argument("--stage", default="screen", choices=("screen", "quality"))
    ap.add_argument("--asr-adapter", default=None)
    ap.add_argument("--speaker-adapter", default=None)
    ap.add_argument("--warmup-sec", type=float, default=60.0)
    ap.add_argument("--measure-sec", type=float, default=300.0)
    ap.add_argument("--out", default=None, help="기본 output/bench/<run_id>/")
    ap.add_argument("--save-samples", type=int, default=0, help="셀마다 구간별 샘플 FLAC 수")
    ap.add_argument("--min-calls", type=int, default=5, help="워커·쓰레드별 창 안 최소 호출 수(미만 → degraded)")
    ap.add_argument("--required-x", type=float, default=None, help="필요 배율(기본: config 마감일 또는 90일 기준)")
    ap.add_argument("--load-timeout", type=float, default=1800.0, help="모델 로드 대기 상한(초)")
    ap.add_argument("--call-timeout", type=float, default=900.0, help="측정 종료 후 진행 중 호출 대기 상한(초)")
    return ap.parse_args(argv)


def load_texts(path: str, cfg: AppConfig) -> tuple[list[BenchText], dict]:
    """텍스트 JSONL → 구간·음절·상한이 붙은 BenchText 목록 + 통계. 구간 밖은 버리고 센다."""
    p = Path(path)
    if not p.is_file():
        raise SetupError(f"--texts 파일 없음: {p}")
    src = JsonlShardSource()
    items = src.read(str(p))
    bins: Sequence[LengthBin] = cfg.planner.length_bins
    out: list[BenchText] = []
    dropped = 0
    for it in items:
        n = count_syllables(it.text, cfg.planner.other_char_weight)
        est = estimate_sec(n, cfg.planner.speaking_rate_syl_per_sec)
        b = bin_of(est, bins)
        if b == overflow_bin_id(bins):   # 벤치는 구간별 처리량을 재므로 구간 밖 텍스트는 입력에서 뺀다(생산 planner 는 거르지 않는다)
            dropped += 1
            continue
        cap = scoring.token_cap(est, cfg.tts.token_cap_stretch, cfg.tts.token_cap_min_sec, cfg.tts.codec_frame_rate_hz)
        out.append(BenchText(it.text_id, it.text, b, n, est, cap))
    if not out:
        raise SetupError(f"--texts: 구간 안 텍스트가 0 개 (읽음 {len(items)}, 건너뜀 {src.skipped}, 구간 밖 {dropped})")
    per_bin = {b.id: sum(1 for t in out if t.bin_id == b.id) for b in bins}
    return out, {"n_read": len(items), "n_used": len(out), "skipped_bad_lines": src.skipped,
                 "out_of_range": dropped, "per_bin": per_bin}


def load_speakers(path: str) -> list[SpeakerRef]:
    """화자 JSONL → SpeakerRef 목록. 파일·ref_audio 없음 → SetupError."""
    p = Path(path)
    if not p.is_file():
        raise SetupError(f"--speakers 파일 없음: {p}")
    refs: list[SpeakerRef] = []
    for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            o = json.loads(line)
            ref = SpeakerRef(str(o["speaker_id"]), str(o["ref_audio"]), o.get("ref_text") or None)
        except (ValueError, KeyError, TypeError) as e:
            raise SetupError(f"--speakers {p}:{i}: 형식 오류 ({e})") from e
        if not Path(ref.ref_audio_path).is_file():
            raise SetupError(f"--speakers {p}:{i}: ref_audio 없음 {ref.ref_audio_path}")
        refs.append(ref)
    if not refs:
        raise SetupError("--speakers: 화자 0 명")
    if len({r.speaker_id for r in refs}) != len(refs):
        raise SetupError("--speakers: speaker_id 중복")
    return refs


def cell_tts_cfg(cfg: AppConfig, backend: str, size: str, mode: str, attn: str) -> Any:
    """셀용 TTSCfg — adapter·model_size·prompt_mode·attn 교체, {model_size} 치환."""
    t = cfg.tts
    return dataclasses.replace(
        t,
        adapter=BACKENDS[backend],
        model_size=size,
        prompt_mode=mode,
        attn_implementation=attn if attn != "-" else t.attn_implementation,
        tts_model=t.tts_model.replace("{model_size}", size),
        model_path=t.model_path.replace("{model_size}", size),
    )


def exec_kind_of(backend: str, tts_cfg: Any) -> str:
    """어댑터 인스턴스를 만들어(로드 없이) 실행 형태를 본다. 생성자 ConfigError 도 여기서 난다."""
    return resolve_class(BACKENDS[backend])(tts_cfg).EXEC_KIND


def build_cells(args: argparse.Namespace, cfg: AppConfig) -> list[Cell]:
    """격자 확장: 정적 = procs × sub_batch × attn(qwen_tts 만), 서버 = concurrency. 공통 × threads."""
    backends = _csv_list(args.backends)
    for b in backends:
        if b in NOT_IN_SLICE_BACKENDS:
            raise SetupError(NOT_IN_SLICE_BACKENDS[b])
        if b not in BACKENDS:
            raise SetupError(f"--backends: 알 수 없는 백엔드 {b!r} (가능: {sorted(BACKENDS)})")
    sizes = _csv_list(args.model_sizes)
    modes = _csv_list(args.prompt_modes)
    attns = _csv_list(args.attn)
    for v, allowed, name in ((sizes, MODEL_SIZES, "model-sizes"), (modes, PROMPT_MODES, "prompt-modes"),
                             (attns, ATTN_CHOICES, "attn")):
        bad = [x for x in v if x not in allowed]
        if bad or not v:
            raise SetupError(f"--{name}: {bad or '비어 있음'} — 가능: {allowed}")
    procs = _int_list(args.procs, "procs")
    subs = _int_list(args.sub_batch, "sub-batch")
    concs = _int_list(args.concurrency, "concurrency")
    threads = _int_list(args.threads, "threads")
    cells: list[Cell] = []
    for b in backends:
        for size in sizes:
            for mode in modes:
                probe_cfg = cell_tts_cfg(cfg, b, size, mode, "-")
                try:
                    kind = exec_kind_of(b, probe_cfg)
                except ConfigError as e:
                    raise SetupError(f"{b}: {e}") from e
                if kind == "server":
                    combos = [(1, 1, c, "-") for c in concs]
                else:
                    cell_attns = attns if b == "qwen_tts" else ["-"]
                    combos = [(p, k, 0, a) for p in procs for k in subs for a in cell_attns]
                for p, k, c, a in combos:
                    for t in threads:
                        cid = f"{b}-{size}-{mode}-p{p}-b{k}-c{c}-{a}-t{t}"
                        cells.append(Cell(cid, b, size, mode, a, p, k, c, t, kind,
                                          cell_tts_cfg(cfg, b, size, mode, a)))
    return cells


# ------------------------------------------------------------------ GPU 관측


class NullGpuProbe:
    """GPU 없음(가짜 백엔드) — 관측값은 None."""

    def available(self) -> bool:
        """GPU 없음."""
        return False

    def gpu_info(self) -> list[dict]:
        """빈 목록."""
        return []

    def start(self) -> None:
        """아무것도 하지 않는다."""

    def stop(self) -> list[tuple[float, float, float]]:
        """샘플 없음."""
        return []

    def compute_procs(self) -> int | None:
        """알 수 없음."""
        return None


class NvidiaSmiProbe(NullGpuProbe):
    """nvidia-smi 병행 샘플링(1 s) + GPU 프로세스 수 스냅샷."""

    def __init__(self, gpu_index: str | None = None) -> None:
        """gpu_index: nvidia-smi -i 값. 기본은 CUDA_VISIBLE_DEVICES 첫 항목 또는 0."""
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
        self.gpu_index = gpu_index or (cvd if cvd.isdigit() else "0")
        self._proc: subprocess.Popen | None = None
        self._samples: list[tuple[float, float, float]] = []
        self._th: threading.Thread | None = None

    def _run(self, argv: list[str]) -> str | None:
        """nvidia-smi 1회 실행 — 실패 시 None."""
        try:
            r = subprocess.run(argv, capture_output=True, text=True, timeout=20, check=False)  # noqa: S603
        except (OSError, subprocess.TimeoutExpired):
            return None
        return r.stdout if r.returncode == 0 else None

    def available(self) -> bool:
        """nvidia-smi -L 이 GPU 를 1개 이상 보이면 True."""
        if shutil.which("nvidia-smi") is None:
            return False
        out = self._run(["nvidia-smi", "-L"])
        return bool(out and "GPU" in out)

    def gpu_info(self) -> list[dict]:
        """GPU 이름·드라이버·메모리."""
        out = self._run(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total",
                         "--format=csv,noheader,nounits"]) or ""
        rows = []
        for line in out.strip().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) == 4:
                rows.append({"index": parts[0], "name": parts[1], "driver": parts[2], "memory_total_mb": parts[3]})
        return rows

    def start(self) -> None:
        """nvidia-smi -lms 1000 을 띄우고 줄마다 (t, util%, mem MiB) 를 기록."""
        self._samples = []
        self._proc = subprocess.Popen(  # noqa: S603
            ["nvidia-smi", "-i", self.gpu_index, "--query-gpu=utilization.gpu,memory.used",
             "--format=csv,noheader,nounits", "-lms", "1000"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        )
        self._th = threading.Thread(target=self._read, daemon=True)
        self._th.start()

    def _read(self) -> None:
        """샘플 줄 파싱."""
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            parts = [x.strip() for x in line.split(",")]
            try:
                self._samples.append((time.time(), float(parts[0]), float(parts[1])))
            except (ValueError, IndexError):
                continue

    def stop(self) -> list[tuple[float, float, float]]:
        """샘플링 종료."""
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        if self._th is not None:
            self._th.join(timeout=5)
        return list(self._samples)

    def compute_procs(self) -> int | None:
        """보이는 GPU 의 compute 프로세스 수(컨테이너 안이면 할당된 GPU 만 보인다)."""
        out = self._run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"])
        return None if out is None else len([x for x in out.splitlines() if x.strip()])


# ------------------------------------------------------------------ 창·지표 계산


def _overlap_frac(ts: float, te: float, a: float, b: float) -> float:
    """호출 [ts, te] 중 [a, b] 와 겹친 비율. 길이 0 호출은 ts ∈ [a, b) 이면 1."""
    if te <= ts:
        return 1.0 if a <= ts < b else 0.0
    return max(0.0, min(te, b) - max(ts, a)) / (te - ts)


def _median(vals: list[float]) -> float | None:
    """중앙값(빈 목록 None)."""
    return statistics.median(vals) if vals else None


def _interp_cpu(samples: list[tuple[float, float]], t: float) -> float:
    """CPU 누적 시간 샘플을 t 에서 선형 보간."""
    ts = [s[0] for s in samples]
    cs = [s[1] for s in samples]
    return float(np.interp(t, ts, cs))


def compute_metrics(
    calls: list[dict],
    cpu: dict[int, list[tuple[float, float]]],
    ws: float,
    we: float,
    bins: Sequence[LengthBin],
    n_workers: int,
    threads_per_worker: int,
    min_calls: int,
    finished: set[int] | None = None,
) -> dict[str, Any]:
    """측정 창 [ws, we] 의 셀 지표(pro-rata 처리량 + 10구간 + 발화 통계 + degraded 사유).

    처리량·utt/s·구간 speed_x 는 호출 오디오를 호출 구간에 균등 배분해 창과 겹친 만큼 센다.
    발화 통계(rtf·실패·상한·무음·syl/s)는 창과 겹친 호출의 발화 전부. oom_count 는 전 구간(웜업 포함) 호출 수.
    finished: 정상 종료 기록(최종 CPU 레코드)을 남긴 워커 — 없는 워커는 degraded 사유가 된다.
    """
    wall = we - ws
    m: dict[str, Any] = {"wall_sec": wall}
    seg_edges = np.linspace(ws, we, N_SEGMENTS + 1)
    seg_audio = [0.0] * N_SEGMENTS
    audio_total = utt_total = 0.0
    in_win: list[dict] = []
    per_stream: dict[tuple[int, int], int] = {(w, t): 0 for w in range(n_workers) for t in range(threads_per_worker)}
    for c in calls:
        ok = [u for u in c.get("utts", []) if u.get("error") is None]
        ok_audio = sum(u["dur"] for u in ok)
        f = _overlap_frac(c["t_start"], c["t_end"], ws, we)
        if f <= 0:
            continue
        in_win.append(c)
        per_stream[(c["w"], c["th"])] = per_stream.get((c["w"], c["th"]), 0) + 1
        audio_total += ok_audio * f
        utt_total += len(ok) * f
        for i in range(N_SEGMENTS):
            seg_audio[i] += ok_audio * _overlap_frac(c["t_start"], c["t_end"], seg_edges[i], seg_edges[i + 1])
    seg_len = wall / N_SEGMENTS
    segs = [a / seg_len for a in seg_audio]
    for i, s in enumerate(segs, 1):
        m[f"speed_x_seg{i:02d}"] = round(s, 4)
    mean_seg = statistics.fmean(segs)
    m["speed_x_seg_cv"] = round(statistics.pstdev(segs) / mean_seg, 4) if mean_seg > 0 else None
    m["audio_sec_total"] = round(audio_total, 3)
    m["speed_x_gpu"] = round(audio_total / wall, 4)
    m["utt_per_sec"] = round(utt_total / wall, 4)

    utts = [u for c in in_win for u in c.get("utts", [])]
    ok_u = [u for u in utts if u.get("error") is None]
    rtfs = [(c["t_end"] - c["t_start"]) / u["dur"] for c in in_win for u in c.get("utts", [])
            if u.get("error") is None and u["dur"] > 0]
    m["rtf_p50"] = round(float(np.percentile(rtfs, 50)), 4) if rtfs else None
    m["rtf_p99"] = round(float(np.percentile(rtfs, 99)), 4) if rtfs else None
    m["oom_count"] = sum(1 for c in calls if c.get("oom"))
    call_err_utts = sum(c["k"] for c in in_win if c.get("error") and not c.get("oom"))
    m["fail_count"] = sum(1 for u in utts if u.get("error") is not None) + call_err_utts
    m["n_utts_window"] = len(utts) + call_err_utts + sum(c["k"] for c in in_win if c.get("oom"))
    m["token_cap_hit_rate"] = round(sum(1 for u in ok_u if u["hit"]) / len(ok_u), 4) if ok_u else None
    m["lead_sil_ms_median"] = _median([u["lead"] for u in ok_u])
    m["trail_sil_ms_median"] = _median([u["trail"] for u in ok_u])
    mid = _median([u["mid"] for u in ok_u])
    m["mid_sil_ratio_median"] = round(mid, 4) if mid is not None else None
    lr = _median([u["len_ratio"] for u in ok_u])
    m["length_ratio_median"] = round(lr, 4) if lr is not None else None
    for b in bins:
        v = _median([u["sps"] for u in ok_u if u["bin"] == b.id and u.get("sps") is not None])
        m[f"syl_per_sec_median_bin{b.id}"] = round(v, 3) if v is not None else None
    m["n_tokens_available"] = any(u.get("n_tokens") is not None for u in ok_u)

    cores = 0.0
    for samples in cpu.values():
        if len(samples) >= 2:
            cores += (_interp_cpu(samples, we) - _interp_cpu(samples, ws)) / wall
    m["cpu_cores"] = round(cores, 3) if cpu else None

    m["n_calls_min"] = min(per_stream.values()) if per_stream else 0
    reasons = []
    if not in_win:
        reasons.append("측정 창에 호출 없음")
    elif m["n_calls_min"] < min_calls:
        reasons.append(f"워커·쓰레드별 창 안 호출 최소 {m['n_calls_min']} < {min_calls} (창을 늘릴 것)")
    if finished is not None:
        reasons += [f"워커 {w} 가 정상 종료 기록 없이 끝났다" for w in range(n_workers) if w not in finished]
    if audio_total <= 0 and in_win:
        reasons.append("창 안 성공 오디오 0")
    m["degraded"] = "; ".join(reasons)
    return m


def gpu_metrics(samples: list[tuple[float, float, float]], ws: float, we: float) -> dict[str, Any]:
    """GPU util 평균(창 안)·메모리 피크(셀 전체)."""
    if not samples:
        return {"gpu_util_mean": None, "gpu_mem_peak_mb": None}
    win = [s[1] for s in samples if ws <= s[0] <= we]
    return {
        "gpu_util_mean": round(statistics.fmean(win), 2) if win else None,
        "gpu_mem_peak_mb": max(s[2] for s in samples),
    }


def contention_flag(m: dict, procs_start: int | None, procs_end: int | None, cv_limit: float = 0.15) -> str:
    """경합 의심 표시 — 구간 편차 과다 또는 GPU 프로세스 수 증가(선행 자산 HANDOFF.md §0.5)."""
    flags = []
    cv = m.get("speed_x_seg_cv")
    if cv is not None and cv > cv_limit:
        flags.append(f"seg_cv {cv:.2f}>{cv_limit}")
    if procs_start is not None and procs_end is not None and procs_end > procs_start:
        flags.append(f"gpu_procs {procs_start}→{procs_end}")
    return "; ".join(flags)


# ------------------------------------------------------------------ 셀 실행


def read_records(path: Path) -> tuple[list[dict], list[tuple[float, float]]]:
    """워커 records JSONL → (호출 목록, CPU 샘플)."""
    calls: list[dict] = []
    cpu: list[tuple[float, float]] = []
    if not path.is_file():
        return calls, cpu
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            o = json.loads(line)
        except ValueError:
            continue  # 강제 종료로 잘린 마지막 줄
        if o.get("type") == "cpu":
            cpu = [tuple(s) for s in o["samples"]]
        else:
            calls.append(o)
    return calls, cpu


def _reader(idx: int, stream: Any, q: queue.Queue) -> None:
    """자식 stdout 에서 이벤트 줄만 큐에 넣는다(라이브러리 출력은 무시)."""
    for line in stream:
        s = line.strip()
        if s.startswith('{"event"'):
            try:
                q.put((idx, json.loads(s)))
            except ValueError:
                pass
    q.put((idx, {"event": "eof"}))


@dataclass
class RunCtx:
    """셀 실행 공통 문맥."""

    cfg: AppConfig
    texts: list[BenchText]
    speakers: list[SpeakerRef]
    out: Path
    warmup_sec: float
    measure_sec: float
    save_samples: int
    min_calls: int
    load_timeout: float
    call_timeout: float
    probe: Any


def _spec(cell: Cell, ctx: RunCtx, w: int, cdir: Path) -> dict:
    """워커 w 의 사양 dict."""
    return {
        "cell_id": cell.cell_id, "worker_idx": w, "exec_kind": cell.exec_kind,
        "threads_per_worker": cell.concurrency if cell.exec_kind == "server" else 1,
        "sub_batch": cell.sub_batch, "tts_cfg": dataclasses.asdict(cell.tts_cfg),
        "audio_cfg": dataclasses.asdict(ctx.cfg.audio),
        "texts": [dataclasses.asdict(t) for t in ctx.texts],
        "speakers": [dataclasses.asdict(s) for s in ctx.speakers],
        "warmup_sec": ctx.warmup_sec, "measure_sec": ctx.measure_sec,
        "global_seed": ctx.cfg.tts.global_seed,
        "records_path": str(cdir / f"records_w{w}.jsonl"),
        "samples_dir": str(ctx.out / "samples" / cell.cell_id) if ctx.save_samples > 0 and w == 0 else None,
        "save_samples": ctx.save_samples,
    }


def _kill_all(procs: list[subprocess.Popen]) -> None:
    """남은 자식 종료."""
    for p in procs:
        if p.poll() is None:
            p.terminate()
    for p in procs:
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()


def run_cell(cell: Cell, ctx: RunCtx) -> dict[str, Any]:
    """셀 1개: 자식 P 개 기동 → 전원 ready → 공통 t0 → warmup+measure → 지표."""
    cdir = ctx.out / "cells" / cell.cell_id
    cdir.mkdir(parents=True, exist_ok=True)
    n_workers = cell.procs if cell.exec_kind == "static" else 1
    threads_pw = cell.concurrency if cell.exec_kind == "server" else 1
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(SRC_DIR), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    env["OMP_NUM_THREADS"] = str(cell.threads)
    row: dict[str, Any] = {"error": "", "degraded": "", "contention": ""}
    events: dict[int, list[dict]] = {w: [] for w in range(n_workers)}
    q: queue.Queue = queue.Queue()
    procs: list[subprocess.Popen] = []
    logs = []
    ctx.probe.start()
    try:
        for w in range(n_workers):
            spec_path = cdir / f"spec_w{w}.json"
            spec_path.write_text(json.dumps(_spec(cell, ctx, w, cdir), ensure_ascii=False), encoding="utf-8")
            log = (cdir / f"worker{w}.log").open("w", encoding="utf-8")
            logs.append(log)
            p = subprocess.Popen(  # noqa: S603
                [sys.executable, "-m", "scripts.bench_worker", "--spec", str(spec_path)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, env=env,
            )
            procs.append(p)
            threading.Thread(target=_reader, args=(w, p.stdout, q), daemon=True).start()
        ready: set[int] = set()
        deadline = time.monotonic() + ctx.load_timeout
        while len(ready) < n_workers:
            try:
                w, ev = q.get(timeout=max(0.1, deadline - time.monotonic()))
            except queue.Empty:
                row["error"] = f"로드 시간 초과({ctx.load_timeout:.0f}s)"
                break
            events[w].append(ev)
            if ev["event"] == "ready":
                ready.add(w)
            elif ev["event"] in ("error", "eof"):
                row["error"] = f"워커 {w} {ev.get('stage', '')} 실패: {ev.get('error', '출력 없이 종료')}"[:500]
                break
        if row["error"]:
            _kill_all(procs)
            return row
        t0 = time.time() + 0.5
        for p in procs:
            assert p.stdin is not None
            p.stdin.write(json.dumps({"t0": t0}) + "\n")
            p.stdin.flush()
        ws, we = t0 + ctx.warmup_sec, t0 + ctx.warmup_sec + ctx.measure_sec
        time.sleep(max(0.0, ws - time.time()))
        procs_start, load_start = ctx.probe.compute_procs(), os.getloadavg()[0]
        time.sleep(max(0.0, we - time.time()))
        procs_end, load_end = ctx.probe.compute_procs(), os.getloadavg()[0]
        end_deadline = time.monotonic() + ctx.call_timeout
        for p in procs:
            try:
                p.wait(timeout=max(0.1, end_deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                row["error"] = f"측정 종료 후 {ctx.call_timeout:.0f}s 안에 끝나지 않은 호출 — 강제 종료"
        _kill_all(procs)
    finally:
        gpu_samples = ctx.probe.stop()
        for log in logs:
            log.close()
    calls: list[dict] = []
    cpu: dict[int, list[tuple[float, float]]] = {}
    for w in range(n_workers):
        c, s = read_records(cdir / f"records_w{w}.jsonl")
        calls.extend(c)
        if s:
            cpu[w] = s
    m = compute_metrics(calls, cpu, ws, we, ctx.cfg.planner.length_bins, n_workers, threads_pw, ctx.min_calls,
                        finished=set(cpu))
    row.update(m)
    row.update(gpu_metrics(gpu_samples, ws, we))
    row.update(gpu_procs_start=procs_start, gpu_procs_end=procs_end,
               loadavg_start=round(load_start, 2), loadavg_end=round(load_end, 2))
    row["contention"] = contention_flag(m, procs_start, procs_end)
    row["load_sec"] = round(max((e.get("load_sec", 0.0) for evs in events.values() for e in evs
                                 if e["event"] == "ready"), default=0.0), 2)
    row["_info"] = next((e["info"] for evs in events.values() for e in evs if e["event"] == "ready"), None)
    with (cdir / "gpu_samples.csv").open("w", encoding="utf-8") as f:
        f.write("t,util_pct,mem_mb\n")
        f.writelines(f"{t:.3f},{u},{mm}\n" for t, u, mm in gpu_samples)
    return row


# ------------------------------------------------------------------ 산출물


def result_fields(bins: Sequence[LengthBin]) -> list[str]:
    """results.csv 열(LLD §9-1 의 1차 범위분 + 경합 방어·코어 사용량)."""
    return (
        ["cell_id", "backend", "model_size", "prompt_mode", "attn", "procs", "sub_batch", "concurrency", "threads",
         "audio_sec_total", "wall_sec", "speed_x_gpu", "rtf_p50", "rtf_p99", "utt_per_sec", "gpu_util_mean",
         "gpu_mem_peak_mb", "oom_count", "fail_count", "n_utts_window", "token_cap_hit_rate",
         "lead_sil_ms_median", "trail_sil_ms_median", "mid_sil_ratio_median", "length_ratio_median"]
        + [f"syl_per_sec_median_bin{b.id}" for b in bins]
        + ["n_tokens_available", "cpu_cores", "load_sec"]
        + [f"speed_x_seg{i:02d}" for i in range(1, N_SEGMENTS + 1)]
        + ["speed_x_seg_cv", "gpu_procs_start", "gpu_procs_end", "loadavg_start", "loadavg_end",
           "n_calls_min", "contention", "degraded", "error"]
    )


def write_results(rows: list[dict], fields: list[str], path: Path) -> None:
    """results.csv (utf-8-sig)."""
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})


def eligible(r: dict, max_fail_rate: float = 0.005) -> bool:
    """최고 셀 후보: 오류·degraded 없음, OOM 0, 실패율 ≤ 0.5 % (evaluation_plan §4 ①②)."""
    if r.get("error") or r.get("degraded") or r.get("oom_count"):
        return False
    n = r.get("n_utts_window") or 0
    return n > 0 and (r.get("fail_count") or 0) / n <= max_fail_rate


def required_x(cfg: AppConfig, override: float | None) -> tuple[float, str]:
    """필요 배율과 근거 문구."""
    if override is not None:
        return override, "--required-x 지정"
    p = cfg.project
    if p.start_date and p.deadline:
        days = (dt.date.fromisoformat(p.deadline) - dt.date.fromisoformat(p.start_date)).days
        if days > 0:
            return p.target_hours * 3600 / (days * 86400), f"config {p.start_date}~{p.deadline} ({days}일, 누적 0 가정)"
    return p.target_hours / (90 * 24), "마감일 미정, 90일 무중단 가정"


def write_summary(rows: list[dict], cfg: AppConfig, req: tuple[float, str], path: Path, stage: str) -> dict | None:
    """summary.md — 셀 표, 품질 허용 범위 안 최고 셀, 필요 GPU 수. 최고 셀 dict 반환."""
    ok = [r for r in rows if eligible(r)]
    best = max(ok, key=lambda r: r["speed_x_gpu"]) if ok else None
    lines = [
        "# GPU 처리량 벤치마크 요약", "",
        f"- config_version: `{cfg.config_version}` · stage: `{stage}` · 셀 {len(rows)}개 (후보 {len(ok)}개)",
        f"- 필요 배율: **{req[0]:.1f}×** — {req[1]}",
        "- 품질 지표(CER·화자유사도)는 1차 슬라이스 밖(`--stage quality` 미구현) — 후보 조건은 "
        "오류·degraded 없음·OOM 0·실패율 ≤ 0.5 % 만 적용했다.", "",
    ]
    if best:
        gpus = math.ceil(req[0] / (best["speed_x_gpu"] * GPU_UTILIZATION_FACTOR))
        lines += [f"## 최고 셀: `{best['cell_id']}` — speed_x_gpu **{best['speed_x_gpu']:.2f}**", "",
                  f"필요 GPU 수 = ceil({req[0]:.1f} / ({best['speed_x_gpu']:.2f} × {GPU_UTILIZATION_FACTOR})) "
                  f"= **{gpus}** (yield 미반영)", ""]
    else:
        lines += ["## 최고 셀: 없음 — 후보 조건을 만족한 셀이 없다", ""]
    lines += ["## 셀", "",
              "| cell | speed_x_gpu | rtf_p50 | rtf_p99 | util% | mem MiB | cores | oom | fail | cap_hit | seg_cv | 경합 | degraded | error |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: -(r.get("speed_x_gpu") or 0)):
        cells = [r["cell_id"], r.get("speed_x_gpu"), r.get("rtf_p50"), r.get("rtf_p99"), r.get("gpu_util_mean"),
                 r.get("gpu_mem_peak_mb"), r.get("cpu_cores"), r.get("oom_count"), r.get("fail_count"),
                 r.get("token_cap_hit_rate"), r.get("speed_x_seg_cv"), r.get("contention"), r.get("degraded"),
                 r.get("error")]
        lines.append("| " + " | ".join("" if v is None else str(v).replace("|", "/") for v in cells) + " |")
    lines += ["", "> 결과로 백엔드·GPU 수를 정하는 것은 사람 게이트다(WBS 0-1d). "
              "경합 표시가 있는 셀은 재실행한다(선행 자산 HANDOFF.md §0.5)."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return best


def git_sha(root: Path = PROJECT_DIR) -> str | None:
    """.git 을 직접 읽어 HEAD sha(컨테이너에 git 이 없어도 동작)."""
    g = root / ".git"
    try:
        head = (g / "HEAD").read_text().strip()
        if not head.startswith("ref: "):
            return head
        ref = head[5:]
        if (g / ref).is_file():
            return (g / ref).read_text().strip()
        packed = g / "packed-refs"
        if packed.is_file():
            for line in packed.read_text().splitlines():
                if line.endswith(" " + ref):
                    return line.split()[0]
    except OSError:
        return None
    return None


def host_name() -> str:
    """노드 이름 — 컨테이너 안이면 hostname 이 컨테이너 ID 라 NODE_NAME(sbatch 주입)을 우선한다."""
    return os.environ.get("NODE_NAME") or socket.gethostname().split(".")[0]


def unverified_checks(rows: list[dict]) -> dict[str, str]:
    """LLD §5-2 미확인 4건 — 이번 실행 결과로 알 수 있는 만큼만 적는다."""
    q = [r for r in rows if r["backend"] == "qwen_tts"]
    if not q:
        na = "이번 실행에 qwen_tts 셀 없음 — 미확인"
        return {"k_list_prompt": na, "n_tokens_returned": na, "codec_rate_12_5hz": na, "fa2_vs_sdpa": na}
    k_ok = [r["cell_id"] for r in q if r["sub_batch"] > 1 and not r.get("error")]
    attn = {a: [r["cell_id"] for r in q if r["attn"] == a and r.get("error")] for a in {r["attn"] for r in q}}
    return {
        "k_list_prompt": f"sub_batch>1 무오류 셀 {len(k_ok)}개: {k_ok[:5]}" if k_ok else "sub_batch>1 무오류 셀 없음 — 미확인",
        "n_tokens_returned": "반환됨" if any(r.get("n_tokens_available") for r in q) else "반환 안 됨(어댑터가 None) — 대체식 사용",
        "codec_rate_12_5hz": "미확인 — 1차 슬라이스는 자동 검증하지 않는다(max_new_tokens 축소 절차 수동)",
        "fa2_vs_sdpa": "; ".join(f"{a}: 오류 셀 {len(v)}개" for a, v in sorted(attn.items())),
    }


# ------------------------------------------------------------------ main


def prepare(args: argparse.Namespace, probe_factory: Callable[[bool], Any]) -> tuple[AppConfig, list[Cell], list[BenchText], dict, list[SpeakerRef], Any, list[str]]:
    """실행 전 검증 전부. 실패 → SetupError(종료 2·5)."""
    if args.stage == "quality":
        raise SetupError("--stage quality 는 2차 슬라이스 — ASR·화자유사도 모델 미정(WBS 0-0), 아직 구현되지 않았다")
    if args.measure_sec <= 0 or args.warmup_sec < 0:
        raise SetupError("--measure-sec > 0, --warmup-sec ≥ 0 이어야 한다")
    if args.save_samples < 0 or args.min_calls < 1:
        raise SetupError("--save-samples ≥ 0, --min-calls ≥ 1 이어야 한다")
    try:
        cfg = load_config(args.config, env_path=None)
    except ConfigError as e:
        raise SetupError(f"config: {e}") from e
    cells = build_cells(args, cfg)
    texts, text_stats = load_texts(args.texts, cfg)
    speakers = load_speakers(args.speakers)
    warnings_: list[str] = []
    if any(c.prompt_mode == "icl" for c in cells):
        missing = [s.speaker_id for s in speakers if not s.ref_text]
        if missing:
            raise SetupError(f"prompt_mode=icl 인데 ref_text 없는 화자: {missing}")
    if len(speakers) < 4:
        warnings_.append(f"화자 {len(speakers)}명 < 4 (LLD §9-1 권장)")
    thin = [b for b, n in text_stats["per_bin"].items() if n < 200]
    if thin:
        warnings_.append(f"구간당 200 문장 미만: bin {thin} (LLD §9-1 권장)")
    needs_gpu = any(c.backend != "fake" for c in cells)
    probe = probe_factory(needs_gpu)
    if needs_gpu and not probe.available():
        raise SetupError("GPU 없음 — nvidia-smi 가 GPU 를 보이지 않는다", EXIT_NO_GPU)
    return cfg, cells, texts, text_stats, speakers, probe, warnings_


def default_probe_factory(needs_gpu: bool) -> Any:
    """GPU 백엔드면 nvidia-smi, 가짜 백엔드는 nvidia-smi 가 있으면 쓰고 없으면 Null."""
    p = NvidiaSmiProbe()
    if needs_gpu or p.available():
        return p
    return NullGpuProbe()


def main(argv: Sequence[str] | None = None, probe_factory: Callable[[bool], Any] = default_probe_factory) -> int:
    """CLI 진입점. 종료 코드 0/2/5."""
    args = parse_args(argv)
    try:
        cfg, cells, texts, text_stats, speakers, probe, warns = prepare(args, probe_factory)
        run_id = dt.datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + host_name()
        out = (Path(args.out) if args.out else Path("output/bench") / run_id).resolve()
        if (out / "results.csv").exists():
            raise SetupError(f"{out}/results.csv 가 이미 있다 — 덮어쓰지 않는다")
        out.mkdir(parents=True, exist_ok=True)
    except SetupError as e:
        print(f"[bench] 설정 오류: {e}", file=sys.stderr)
        return e.code
    for w in warns:
        print(f"[bench] 경고: {w}", file=sys.stderr)
    ctx = RunCtx(cfg, texts, speakers, out, args.warmup_sec, args.measure_sec, args.save_samples,
                 args.min_calls, args.load_timeout, args.call_timeout, probe)
    fields = result_fields(cfg.planner.length_bins)
    rows: list[dict] = []
    infos: dict[str, Any] = {}
    started = dt.datetime.now().isoformat(timespec="seconds")
    for i, cell in enumerate(cells, 1):
        print(f"[bench] ({i}/{len(cells)}) {cell.cell_id}", file=sys.stderr)
        row = run_cell(cell, ctx)
        row.update({k: getattr(cell, k) for k in ("cell_id", "backend", "model_size", "prompt_mode", "attn",
                                                   "procs", "sub_batch", "concurrency", "threads")})
        infos[cell.cell_id] = row.pop("_info", None)
        rows.append(row)
        write_results(rows, fields, out / "results.csv")  # 셀마다 갱신 — 중단돼도 앞 셀은 남는다
    req = required_x(cfg, args.required_x)
    best = write_summary(rows, cfg, req, out / "summary.md", args.stage)
    meta = {
        "run_id": out.name, "started": started, "finished": dt.datetime.now().isoformat(timespec="seconds"),
        "host": host_name(), "argv": list(argv) if argv is not None else sys.argv[1:],
        "git_sha": git_sha(), "config_path": str(args.config), "config_version": cfg.config_version,
        "config_sha1": cfg.raw_sha1, "tts_models": sorted({c.tts_cfg.tts_model for c in cells}),
        "backend_info": infos, "gpu": probe.gpu_info(), "fixture": text_stats, "n_speakers": len(speakers),
        "warmup_sec": args.warmup_sec, "measure_sec": args.measure_sec, "stage": args.stage,
        "warnings": warns, "required_x": {"value": req[0], "basis": req[1]},
        "best_cell": best["cell_id"] if best else None, "lld_5_2_unverified": unverified_checks(rows),
        "db_or_storage_touched": False,
    }
    (out / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[bench] 완료: {out}", file=sys.stderr)
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
