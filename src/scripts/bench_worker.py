"""GPU 처리량 벤치마크 자식 프로세스 (LLD §9-1).

부모(scripts.bench_tts_throughput)가 셀마다 P 개를 같은 GPU 위에 띄운다. 프로토콜(stdout JSON 줄):
  1. 모델 로드·화자 프롬프트 준비 후 {"event": "ready", ...}
  2. stdin 에서 {"t0": epoch} 한 줄을 받는다(전 워커 공통 시작 시각)
  3. t0 + warmup + measure 까지 호출을 반복하며 호출마다 records JSONL 한 줄을 쓴다
  4. {"event": "done"} 또는 {"event": "error"} 후 종료(오류 exit 3)

호출 = 정적 배치 백엔드는 같은 구간 발화 k 개(서브배치), 서버 백엔드는 쓰레드 C 개가 각자 발화 1 개.
창·처리량 계산은 부모가 한다 — 여기서는 호출의 시작·끝 시각과 발화별 측정값만 남긴다.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from lib import audio as audio_mod
from lib import scoring
from lib.config import AudioCfg, TTSCfg
from lib.errors import TTSError, TTSOutOfMemory
from lib.seeds import sub_batch_seed
from lib.tts.base import SpeakerRef, SynthRequest, TTSAdapter
from lib.tts.registry import load_adapter

CPU_SAMPLE_SEC = 1.0


@dataclass(frozen=True)
class BenchText:
    """벤치 입력 텍스트(부모가 음절 수·구간·상한을 미리 계산해 넘긴다)."""

    text_id: str
    text: str
    bin_id: int
    n_syl: int
    est_sec: float
    token_cap: int


def spec_tts_cfg(d: dict) -> TTSCfg:
    """spec 의 tts dict → TTSCfg."""
    return TTSCfg(**d)


class TextCycler:
    """구간별로 텍스트를 순환 공급한다(결정적). 호출마다 같은 구간에서 k 개."""

    def __init__(self, texts: list[BenchText], offset: int = 0) -> None:
        """offset: 워커·쓰레드마다 시작점을 달리해 같은 텍스트만 반복하지 않게 한다."""
        self.by_bin: dict[int, list[BenchText]] = {}
        for t in texts:
            self.by_bin.setdefault(t.bin_id, []).append(t)
        if not self.by_bin:
            raise ValueError("텍스트가 없다")
        self.bins = sorted(self.by_bin)
        self.pos = {b: offset % len(v) for b, v in self.by_bin.items()}
        self.offset = offset

    def next_batch(self, call_idx: int, k: int) -> list[BenchText]:
        """call_idx 번째 호출의 텍스트 k 개(구간은 호출마다 순환)."""
        b = self.bins[(call_idx + self.offset) % len(self.bins)]
        pool = self.by_bin[b]
        out = []
        for _ in range(k):
            out.append(pool[self.pos[b]])
            self.pos[b] = (self.pos[b] + 1) % len(pool)
        return out


class CpuSampler:
    """프로세스 CPU 시간(모든 쓰레드 합)을 주기적으로 기록 — 부모가 창 경계에서 보간한다."""

    def __init__(self, interval: float = CPU_SAMPLE_SEC) -> None:
        """interval: 샘플 주기(초)."""
        self.interval = interval
        self.samples: list[tuple[float, float]] = []
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        """주기 샘플링."""
        while True:
            self.samples.append((time.time(), time.process_time()))
            if self._stop.wait(self.interval):
                break

    def start(self) -> None:
        """시작."""
        self._th.start()

    def stop(self) -> list[tuple[float, float]]:
        """종료 후 마지막 샘플 추가, 전체 반환."""
        self._stop.set()
        self._th.join(timeout=5)
        self.samples.append((time.time(), time.process_time()))
        return self.samples


def measure_output(
    out: Any, t: BenchText, audio_cfg: AudioCfg, codec_rate: float
) -> dict[str, Any]:
    """SynthOutput 하나 → 발화 레코드(dict). 실패·샘플레이트 불일치는 error 로."""
    rec: dict[str, Any] = {
        "utt_id": out.utt_id, "text_id": t.text_id, "bin": t.bin_id, "n_syl": t.n_syl,
        "est": t.est_sec, "cap": t.token_cap, "n_tokens": out.n_tokens, "error": out.error,
    }
    if out.error is None and out.audio is None:
        rec["error"] = "빈 오디오"
    if rec["error"] is None and out.sample_rate != audio_mod.REQUIRED_SR:
        rec["error"] = f"sample_rate {out.sample_rate} ≠ {audio_mod.REQUIRED_SR}"
    if rec["error"] is not None:
        return rec
    m = audio_mod.measure(out.audio, out.sample_rate, audio_cfg)
    rec.update(
        dur=m.duration_sec, lead=m.lead_sil_ms, trail=m.trail_sil_ms, mid=m.mid_sil_ratio,
        maxmid=m.max_mid_sil_ms, lufs=m.lufs, peak=m.peak_dbfs, clip=m.clip_ratio,
        hit=scoring.hit_token_limit(out.n_tokens, m.duration_sec, t.token_cap, codec_rate),
        sps=scoring.syl_per_sec(t.n_syl, m.duration_sec) if m.duration_sec > 0 else None,
        len_ratio=scoring.length_ratio(m.duration_sec, t.est_sec),
    )
    return rec


class WorkerRun:
    """한 워커 프로세스의 측정 루프(쓰레드 n_threads 개)."""

    def __init__(self, spec: dict, adapter: TTSAdapter, records: TextIO) -> None:
        """spec: 부모가 준 셀 사양, adapter: load() 끝난 어댑터, records: JSONL 출력."""
        self.spec = spec
        self.adapter = adapter
        self.records = records
        self.lock = threading.Lock()
        self.audio_cfg = AudioCfg(**spec["audio_cfg"])
        self.texts = [BenchText(**t) for t in spec["texts"]]
        self.speakers = [SpeakerRef(**s) for s in spec["speakers"]]
        self.codec_rate = float(spec["tts_cfg"]["codec_frame_rate_hz"])
        self.prompts: dict[str, Any] = {}
        self.samples_left: dict[int, int] = {}
        self.n_calls = 0
        self.errors: list[str] = []

    def prepare_prompts(self) -> float:
        """화자 프롬프트를 한 번씩 만든다(LLD §5-1 — 재사용). 소요 초 반환."""
        t = time.time()
        for s in self.speakers:
            self.prompts[s.speaker_id] = self.adapter.build_prompt(s)
        return time.time() - t

    def _save_samples(self, texts: list[BenchText], outs: list[Any], speaker: str) -> None:
        """--save-samples: 워커 0·쓰레드 0 만, 구간별 N 개까지 FLAC 저장."""
        sdir = self.spec.get("samples_dir")
        if not sdir:
            return
        for t, o in zip(texts, outs, strict=True):
            left = self.samples_left.get(t.bin_id, int(self.spec.get("save_samples", 0)))
            if left <= 0 or o.error or o.audio is None or o.sample_rate != audio_mod.REQUIRED_SR:
                continue
            path = Path(sdir) / f"bin{t.bin_id}" / f"{speaker}_{t.text_id}.flac"
            audio_mod.write_flac(path, o.audio, o.sample_rate)
            (path.with_suffix(".txt")).write_text(t.text, encoding="utf-8")
            self.samples_left[t.bin_id] = left - 1

    def one_call(self, thread_idx: int, call_idx: int, cycler: TextCycler, k: int) -> dict:
        """호출 1회 → 레코드."""
        w = int(self.spec["worker_idx"])
        stream = w * 1000 + thread_idx
        texts = cycler.next_batch(call_idx, k)
        speaker = self.speakers[(call_idx + stream) % len(self.speakers)]
        seed = sub_batch_seed(int(self.spec["global_seed"]), stream, call_idx)
        reqs = [
            SynthRequest(utt_id=stream * 10_000_000 + call_idx * k + j, text=t.text, token_cap=t.token_cap)
            for j, t in enumerate(texts)
        ]
        rec: dict[str, Any] = {
            "w": w, "th": thread_idx, "call": call_idx, "k": k, "bin": texts[0].bin_id,
            "speaker": speaker.speaker_id, "seed": seed, "oom": False, "error": None,
        }
        rec["t_start"] = time.time()
        try:
            outs = self.adapter.synthesize(self.prompts[speaker.speaker_id], reqs, seed)
        except TTSOutOfMemory as e:
            rec.update(t_end=time.time(), oom=True, error=f"oom: {e}"[:300], utts=[])
            return rec
        except (TTSError, Exception) as e:  # noqa: BLE001 - 호출 전체 실패도 기록하고 계속
            rec.update(t_end=time.time(), error=f"{type(e).__name__}: {e}"[:300], utts=[])
            return rec
        rec["t_end"] = time.time()
        rec["cpu"] = time.process_time()
        if len(outs) != len(reqs):
            rec.update(error=f"결과 수 {len(outs)} ≠ 요청 {len(reqs)}", utts=[])
            return rec
        rec["utts"] = [measure_output(o, t, self.audio_cfg, self.codec_rate) for o, t in zip(outs, texts, strict=True)]
        if w == 0 and thread_idx == 0:
            self._save_samples(texts, outs, speaker.speaker_id)
        rec["t_post"] = time.time()
        return rec

    def _thread_main(self, thread_idx: int, t_stop: float) -> None:
        """쓰레드 루프 — 새 호출은 t_stop 전에만 시작한다(진행 중 호출은 끝까지)."""
        exec_kind = self.spec["exec_kind"]
        k = 1 if exec_kind == "server" else int(self.spec["sub_batch"])
        offset = int(self.spec["worker_idx"]) * 7919 + thread_idx * 104729
        cycler = TextCycler(self.texts, offset=offset)
        call_idx = 0
        while time.time() < t_stop:
            rec = self.one_call(thread_idx, call_idx, cycler, k)
            with self.lock:
                self.records.write(json.dumps(rec, ensure_ascii=False) + "\n")
                self.records.flush()
                self.n_calls += 1
            call_idx += 1

    def run(self, t0: float) -> int:
        """t0 까지 대기 후 t0 + warmup + measure 까지 측정. 총 호출 수 반환."""
        t_stop = t0 + float(self.spec["warmup_sec"]) + float(self.spec["measure_sec"])
        n_threads = int(self.spec["threads_per_worker"])
        delay = t0 - time.time()
        if delay > 0:
            time.sleep(delay)
        cpu = CpuSampler()
        cpu.start()
        ths = [threading.Thread(target=self._thread_main, args=(i, t_stop), daemon=True) for i in range(n_threads)]
        for th in ths:
            th.start()
        for th in ths:
            th.join()
        samples = cpu.stop()
        with self.lock:
            self.records.write(json.dumps({"type": "cpu", "w": self.spec["worker_idx"], "samples": samples}) + "\n")
            self.records.flush()
        return self.n_calls


def _emit(stream: TextIO, obj: dict) -> None:
    """부모에게 이벤트 한 줄."""
    stream.write(json.dumps(obj, ensure_ascii=False) + "\n")
    stream.flush()


def main(argv: list[str] | None = None, stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout) -> int:
    """자식 진입점. 0 = 정상, 3 = 로드·프롬프트 실패."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--spec", required=True, help="셀 사양 JSON 경로")
    a = ap.parse_args(argv)
    spec = json.loads(Path(a.spec).read_text(encoding="utf-8"))
    cfg = spec_tts_cfg(spec["tts_cfg"])
    adapter: TTSAdapter | None = None
    try:
        t = time.time()
        adapter = load_adapter(cfg)
        adapter.load()
        load_sec = time.time() - t
        with Path(spec["records_path"]).open("w", encoding="utf-8") as rec_f:
            run = WorkerRun(spec, adapter, rec_f)
            try:
                prompt_sec = run.prepare_prompts()
            except Exception as e:  # noqa: BLE001
                _emit(stdout, {"event": "error", "stage": "prompt", "error": f"{type(e).__name__}: {e}"})
                return 3
            _emit(stdout, {"event": "ready", "load_sec": load_sec, "prompt_sec": prompt_sec, "info": adapter.info()})
            line = stdin.readline()
            if not line.strip():
                _emit(stdout, {"event": "error", "stage": "start", "error": "시작 신호 없음(부모 종료)"})
                return 3
            n = run.run(float(json.loads(line)["t0"]))
        _emit(stdout, {"event": "done", "n_calls": n})
        return 0
    except Exception as e:  # noqa: BLE001 - 로드 실패 사유를 부모에게 전달
        _emit(stdout, {"event": "error", "stage": "load", "error": f"{type(e).__name__}: {e}"})
        return 3
    finally:
        if adapter is not None:
            adapter.close()


if __name__ == "__main__":
    sys.exit(main())
