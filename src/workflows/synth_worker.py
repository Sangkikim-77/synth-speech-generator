"""합성 작업자 (LLD §7). 배치 점유 → 합성 → tmp 쓰기·싼 점수 → 확정. 그레이스풀 셧다운(§7-5).

    python -m workflows.synth_worker --config config.yaml --proc-index 1 [--gpu-index N]
           [--max-batches N] [--once] [--env-file .env]

종료 코드: 0 정상(그레이스풀 포함) · 2 설정/모델 로드 실패 · **스키마 이행 필요**(`schema_version<6` — 재제출 금지: 실패 발화를 쓸 표·열(`utt_failures.audio_path`)이 없어 확정이 매번 깨진다. `make db-schema` 후 재제출) · 3 DB 불가 · 4 저장소 연속 실패
· 5 TTS 서버 연속 실패(LLD 대비 추가 — 서버가 죽으면 job 을 끝내 재제출로 서버를 다시 띄운다).

GPU 1장 = TTS 서버 N개(③ SGLang-Omni, 기본 2) + 서버마다 작업자 프로세스 P개(기본 1 — 서버와 네트워크 네임스페이스를 공유). 서버형 어댑터(EXEC_KIND='server')는
서브배치 발화를 쓰레드 C 개로 동시에 요청한다(C = backend_options.<backend>.concurrency, 없으면 sub_batch_size).
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import os
import socket
import sys
import time
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any

from lib import launch_env, repo, storage
from lib.audio import measure, trim_lead_silence
from lib.config import AppConfig, TTSCfg, lead_trim_trigger_ms, load_config, load_db_creds
from lib.db import RUNTIME_MIN_SCHEMA_VERSION, Db, migrate_schema
from lib.errors import (
    ConfigError,
    DBUnavailable,
    LeaseLost,
    SchemaError,
    StorageError,
    TTSError,
    TTSLoadError,
    TTSOutOfMemory,
)
from lib.failures import BAD_AUDIO_KINDS, classify_error
from lib.lifecycle import GracefulStop, Heartbeat
from lib.scoring import cheap_pass, hit_token_limit, reject_reason, syl_per_sec, token_cap
from lib.seeds import sub_batch_seed
from lib.tts.base import SpeakerRef, SynthOutput, SynthRequest, TTSAdapter, backend_options_for
from lib.tts.registry import load_adapter

log = logging.getLogger("synth_worker")

EXIT_OK, EXIT_CONFIG, EXIT_DB, EXIT_STORAGE, EXIT_TTS = 0, 2, 3, 4, 5
MAX_CONSECUTIVE_FAILURES = 3
COMMITTED, RELEASED, LEASE_LOST, FAILED = "committed", "released", "lease_lost", "failed"


def resolve_tts_cfg(tts: TTSCfg) -> TTSCfg:
    """tts_model·model_path 의 {model_size} 자리표시자를 치환(벤치와 같은 규칙)."""
    return dataclasses.replace(
        tts,
        tts_model=tts.tts_model.replace("{model_size}", tts.model_size),
        model_path=tts.model_path.replace("{model_size}", tts.model_size),
    )


def set_thread_env(omp_num_threads: int) -> None:
    """수치 라이브러리 쓰레드 수(이미 지정돼 있으면 존중)."""
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(k, str(omp_num_threads))


def make_worker_id(infra_id: str, node: str, gpu: str | None, proc: int, job: str | None) -> str:
    """{infra}/{node}/g{gpu}/p{proc}/{slurm_job}."""
    return f"{infra_id}/{node}/g{gpu if gpu not in (None, '') else 'x'}/p{proc}/{job or 'local'}"[:160]


RETRIABLE_PREFIXES = ("http 503", "http 429")


def is_retriable(out: SynthOutput | None) -> bool:
    """서버 수용 한도 초과(503 queue full·429) 응답인가 — 재시도 대상."""
    return out is not None and bool(out.error) and out.error.startswith(RETRIABLE_PREFIXES)


def worker_procs(cfg: AppConfig) -> int:
    """서버 1개에 붙는 작업자 수: sbatch 가 넘긴 SSG_PROCS, 없으면 slurm.procs_per_server."""
    return int(os.environ.get("SSG_PROCS") or cfg.slurm.procs_per_server)


def server_concurrency(tts: TTSCfg, adapter: TTSAdapter, sub_batch_size: int) -> int | None:
    """서버형 어댑터의 동시 요청 수 C(backend_options.<backend>.concurrency, 없으면 sub_batch_size). 정적은 None."""
    if adapter.EXEC_KIND != "server":
        return None
    return max(1, int(backend_options_for(tts, adapter.BACKEND).get("concurrency", sub_batch_size)))


class PromptCache:
    """화자 프롬프트 LRU(LLD §5-1). 키에 tts_model·model_size·prompt_mode 를 넣어 설정을 섞지 않는다."""

    def __init__(self, tts: TTSCfg, maxsize: int = 8) -> None:
        """tts: 캐시 키 구성용."""
        self.tts = tts
        self.maxsize = maxsize
        self._d: OrderedDict[tuple, Any] = OrderedDict()
        self.builds = 0

    def key(self, speaker_id: str, sha256: str | None = None, ref_text: str | None = None) -> tuple:
        """(tts_model, model_size, prompt_mode, speaker_id, 참조 음성 sha256, 참조 문장) — 화자 음성이나 참조 문장이 바뀌면 새 키.

        참조 문장(ref_text)도 키에 넣는다(v1.29): 프롬프트에 그 문장이 들어가므로(ICL) 소리는 그대로 두고 문장만 고친 화자(`scripts.set_ref_text`)도
        다음 배치부터 새 문장으로 프롬프트를 다시 만든다 — 작업자 재시작 불필요."""
        return (self.tts.tts_model, self.tts.model_size, self.tts.prompt_mode, speaker_id, sha256, ref_text)

    def get(self, ref: SpeakerRef, build: Callable[[SpeakerRef], Any]) -> Any:
        """캐시 적중 시 재사용, 아니면 build(ref)."""
        k = self.key(ref.speaker_id, ref.ref_audio_sha256, ref.ref_text)
        if k in self._d:
            self._d.move_to_end(k)
            return self._d[k]
        v = build(ref)
        self.builds += 1
        self._d[k] = v
        if len(self._d) > self.maxsize:
            self._d.popitem(last=False)
        return v


def gen_params(cfg: AppConfig, tts: TTSCfg, adapter: TTSAdapter, concurrency: int | None) -> dict:
    """gen_configs.params_json (R10 — 백엔드·버전·생성 파라미터)."""
    return {
        **adapter.info(),
        "generation_kwargs": tts.generation_kwargs,
        "language": tts.language,
        "dtype": tts.dtype,
        "attn_implementation": tts.attn_implementation,
        "codec_frame_rate_hz": tts.codec_frame_rate_hz,
        "token_cap_stretch": tts.token_cap_stretch,
        "token_cap_min_sec": tts.token_cap_min_sec,
        "sample_rate": tts.sample_rate,
        "global_seed": tts.global_seed,
        "sub_batch_size": cfg.synth_worker.sub_batch_size,
        "concurrency": concurrency,
        **lead_trim_params(cfg),
    }


def lead_trim_params(cfg: AppConfig) -> dict:
    """앞 무음 줄이기를 켰을 때만 gen_configs.params_json 에 싣는 후처리 기록(R10 — 저장된 소리가 어떻게 만들어졌는지). 끄면 {} — 키가 없어 끄고 되돌리면 옛 gen_config 행을 그대로 다시 쓴다."""
    lt = cfg.postprocess.lead_trim
    if not lt.enabled:
        return {}
    return {"postprocess": {"lead_trim": {"trigger_ms": lead_trim_trigger_ms(cfg), "keep_ms": lt.keep_ms}}}


class SynthWorker:
    """점유·합성·확정 루프."""

    def __init__(self, cfg: AppConfig, db: Db, adapter: TTSAdapter, info: repo.WorkerInfo, stop: GracefulStop,
                 gen_config_id: int, tts: TTSCfg | None = None, clock: Callable[[], float] = time.monotonic) -> None:
        """tts: 치환된 tts 절(기본 resolve_tts_cfg(cfg.tts))."""
        self.cfg = cfg
        self.db = db
        self.adapter = adapter
        self.info = info
        self.stop = stop
        self.gen_config_id = gen_config_id
        self.tts = tts or resolve_tts_cfg(cfg.tts)
        self.clock = clock
        self.audio_subdir = cfg.infra.audio_subdir
        self.storage_root = cfg.infra.storage_root   # 거부된 소리 보관(`_failed_audio/…`)은 audio_subdir 밖, storage_root 바로 아래
        self.root = storage.audio_root(cfg.infra.storage_root, self.audio_subdir)   # 쓰는 곳. DB filepath 는 storage_root 상대(접두 포함)
        self.k = max(1, cfg.synth_worker.sub_batch_size)
        self.server = adapter.EXEC_KIND == "server"
        self.concurrency = server_concurrency(self.tts, adapter, self.k)
        if self.concurrency:  # 서버형: 서브배치 = 동시 요청 수(k < C 면 쓰레드가 놀아 서버 연속 배칭을 못 채운다)
            self.k = self.concurrency
        opts = backend_options_for(self.tts, adapter.BACKEND)
        self.retry_max = int(opts.get("retry_max", 5))
        self.retry_backoff = float(opts.get("retry_backoff_sec", 1.0))
        self._pool = ThreadPoolExecutor(self.concurrency, thread_name_prefix="tts") if self.server else None
        self.prompts = PromptCache(self.tts)
        self.storage_failures = 0
        self.tts_failures = 0
        self.outcomes: list[str] = []
        self.lead_trim = cfg.postprocess.lead_trim
        self.lead_trim_trigger_ms = lead_trim_trigger_ms(cfg)
        self.lead_trimmed = 0   # 앞 무음을 줄인 발화 수(누적 · 뒤에 거부된 발화 포함 — 배치 확정 로그가 배치 몫을 낸다)
        if self.lead_trim.enabled:
            log.info("앞 무음 줄이기 켜짐: 앞 무음 > %d ms 이면 %d ms 만 남긴다", self.lead_trim_trigger_ms, self.lead_trim.keep_ms)

    # ------------------------------------------------------------ 합성 호출

    def _synth_static(self, prompt: Any, reqs: list[SynthRequest], seed: int) -> list[SynthOutput]:
        """정적 배치 호출. OOM 이면 절반으로 나눠 재시도, oom_min_sub_batch 미만이면 그 발화들 failed."""
        try:
            return self.adapter.synthesize(prompt, reqs, seed)
        except TTSOutOfMemory:
            half = len(reqs) // 2
            if half < max(1, self.cfg.synth_worker.oom_min_sub_batch):
                log.warning("OOM: 최소 크기에서도 실패 — %d 발화 failed", len(reqs))
                return [SynthOutput(r.utt_id, None, 0, None, "oom") for r in reqs]
            log.warning("OOM: 서브배치 %d → %d+%d 분할 재시도", len(reqs), half, len(reqs) - half)
            return self._synth_static(prompt, reqs[:half], seed) + self._synth_static(prompt, reqs[half:], seed)

    def _synth_server(self, prompt: Any, reqs: list[SynthRequest], seed: int) -> list[SynthOutput]:
        """서버형: 발화별 요청을 쓰레드 풀로 동시에. 전부 연결 실패면 TTSError."""
        assert self._pool is not None
        futs = [self._pool.submit(self.adapter.synthesize, prompt, [r], seed) for r in reqs]
        outs: list[SynthOutput] = []
        errors = 0
        for r, f in zip(reqs, futs, strict=True):
            try:
                got = f.result()
                outs.append(got[0] if got else SynthOutput(r.utt_id, None, 0, None, "empty response"))
            except TTSError as e:
                errors += 1
                outs.append(SynthOutput(r.utt_id, None, 0, None, f"tts: {e}"))
        if reqs and errors == len(reqs):
            raise TTSError(outs[0].error or "tts failure")
        return outs

    def synth(self, prompt: Any, reqs: list[SynthRequest], seed: int) -> list[SynthOutput]:
        """utt_id 로 결과를 맞춰 reqs 순서로 반환(백엔드 출력 순서에 의존하지 않는다).

        서버형: 503/429(수용 한도 초과)는 발화 실패가 아니라 재시도(지수 백오프, retry_max 회). 소진되면
        TTSError → 호출부가 배치를 반납한다(attempt 유지, 텍스트 소모 없음 — BM-03).
        """
        if not self.server:
            by_id = {o.utt_id: o for o in self._synth_static(prompt, reqs, seed)}
        else:
            by_id = {o.utt_id: o for o in self._synth_server(prompt, reqs, seed)}
            for attempt in range(self.retry_max):
                busy = [r for r in reqs if is_retriable(by_id.get(r.utt_id))]
                if not busy:
                    break
                delay = self.retry_backoff * (2 ** attempt)
                log.warning("서버 수용 한도 초과 %d건 — %.1fs 후 재시도(%d/%d)", len(busy), delay, attempt + 1,
                            self.retry_max)
                if self.stop.hard_event.wait(delay):
                    break
                by_id.update({o.utt_id: o for o in self._synth_server(prompt, busy, seed)})
            still = [r.utt_id for r in reqs if is_retriable(by_id.get(r.utt_id))]
            if still:
                raise TTSError(f"서버 수용 한도 초과 재시도 소진: {len(still)}건 ({by_id[still[0]].error})")
        return [by_id.get(r.utt_id) or SynthOutput(r.utt_id, None, 0, None, "missing output") for r in reqs]

    # ------------------------------------------------------------ 결과 처리

    def _result(self, batch: repo.ClaimedBatch, u: repo.UttRow, req: SynthRequest, out: SynthOutput,
                seed: int, sub_idx: int) -> repo.UttResult:
        """발화 결과 → tmp FLAC + 싼 점수. 쓸 수 없는 소리(무음·잘림·상한 폭주 — `scoring.reject_reason`)는 합성 파일 집합에 넣지 않고 실패로 돌린다
        (같은 확정 트랜잭션에서 utt_failures 행이 생긴다 — 다른 실패와 같은 경로). 그 소리는 실패 탭에서 들을 수 있게 tmp 에 따로(`{utt_id}.rejected.flac`) 써 두고
        `audio_path` 에 보관 경로를 **예정값**으로 싣는다 — 실제 이동·확정은 `_archive_rejected`(확정 직전)가 하며, 쓰기·이동이 실패하면 NULL(보관 못 함) + 경고다. Raises: StorageError."""
        base = dict(utt_id=u.utt_id, seed=seed, sub_idx=sub_idx, token_cap=req.token_cap,
                    n_tokens=out.n_tokens, n_syllables=u.n_syllables)
        err = out.error
        if err is None and (out.audio is None or len(out.audio) == 0):
            err = "empty audio"
        if err is None and out.sample_rate != self.tts.sample_rate:
            err = f"sample_rate {out.sample_rate} != {self.tts.sample_rate}"
        if err is not None:
            return repo.UttResult(ok=False, relpath=None, file_bytes=None, duration_sec=None, sample_rate=None,
                                  hit_token_limit=None, metrics=None, error=err, **base)
        audio = out.audio
        m = measure(audio, out.sample_rate, self.cfg.audio)
        gen_sec = m.duration_sec   # 합성 직후 길이 — 토큰 상한 도달(hit_token_limit 의 대체식)은 생성이 낸 길이로 본다(줄이기 전 값)
        if self.lead_trim.enabled and m.lead_sil_ms > self.lead_trim_trigger_ms:   # 앞 무음 줄이기: 기준을 넘을 때만 · 이후 모든 판정·측정·저장은 줄인 소리 기준
            audio, cut = trim_lead_silence(audio, out.sample_rate, self.cfg.audio, self.lead_trim_trigger_ms, self.lead_trim.keep_ms)
            if cut:
                self.lead_trimmed += 1
                m = measure(audio, out.sample_rate, self.cfg.audio)
        hit = hit_token_limit(out.n_tokens, gen_sec, req.token_cap, self.tts.codec_frame_rate_hz)
        bad = reject_reason(m.duration_sec, u.est_sec, m.peak_dbfs, m.lead_sil_ms, m.trail_sil_ms, hit,
                            self.cfg.synth_worker.audio_reject)
        if bad is not None:   # 측정값은 에러 문자열에 남기고 열은 비운다(다른 실패 행과 같은 모양 — 긴 무음의 ms 가 SMALLINT 를 넘칠 일도 없다)
            keep = None
            if classify_error(bad) in BAD_AUDIO_KINDS:   # 보관 대상은 거부 판정 3종뿐(다른 실패는 소리가 없다) — 판정 자체는 바꾸지 않는다
                try:
                    storage.write_tmp_rejected(self.root, batch.speaker_id, batch.batch_id, batch.token, u.utt_id, audio, out.sample_rate)
                    keep = storage.failed_relpath(batch.speaker_id, batch.batch_id, u.utt_id)
                except StorageError as e:   # 보관은 부가 기능 — 못 써도 실패 판정·확정은 그대로 간다
                    log.warning("utt %d 거부된 소리를 tmp 에 못 씀(보관 안 함): %s", u.utt_id, e)
            return repo.UttResult(ok=False, relpath=None, file_bytes=None, duration_sec=None, sample_rate=None,
                                  hit_token_limit=hit, metrics=None, error=bad, audio_path=keep, **base)
        nbytes = storage.write_tmp(self.root, batch.speaker_id, batch.batch_id, batch.token, u.utt_id,
                                   audio, out.sample_rate)
        sps = syl_per_sec(u.n_syllables, m.duration_sec)
        scores = SimpleNamespace(syl_per_sec=sps, hit_token_limit=hit, lead_sil_ms=m.lead_sil_ms,
                                 trail_sil_ms=m.trail_sil_ms, mid_sil_ratio=m.mid_sil_ratio,
                                 max_mid_sil_ms=m.max_mid_sil_ms, clip_ratio=m.clip_ratio)
        return repo.UttResult(
            ok=True, relpath=storage.utt_relpath(batch.speaker_id, batch.batch_id, u.utt_id, self.audio_subdir), file_bytes=nbytes,
            duration_sec=m.duration_sec, sample_rate=out.sample_rate, hit_token_limit=hit, metrics=m, error=None,
            syl_per_sec=sps, cheap_ok=cheap_pass(scores, self.cfg.thresholds.provisional), **base,
        )

    def _build_prompt(self, ref: SpeakerRef) -> Any:
        """캐시 미스 때만: DB 에서 참조 음성 BLOB 을 읽어(sha256 검증 — 손상이면 SpeakerAudioError) 어댑터 프롬프트를 만든다.

        정본은 DB 다. 파일 경로는 읽지 않는다(어댑터가 ref_audio_bytes 를 우선 쓴다)."""
        return self.adapter.build_prompt(repo.load_speaker_audio(self.db, ref))

    def _archive_rejected(self, batch: repo.ClaimedBatch, results: list[repo.UttResult]) -> tuple[list[repo.UttResult], list[str]]:
        """확정 직전: 예정 보관 경로가 있는 실패 발화의 tmp 소리를 보관 경로로 옮긴다. (결과 목록, 실제로 옮긴 경로들).

        이동이 실패한 발화는 audio_path=None 으로 돌리고 경고만 남긴다(NULL = 보관 못 함). 옮긴 경로들은 확정이 롤백되면 `_drop_archived` 가 지운다."""
        out: list[repo.UttResult] = []
        moved: list[str] = []
        for r in results:
            if r.ok or not r.audio_path:
                out.append(r)
                continue
            try:
                rel = storage.archive_rejected(self.storage_root, self.root, batch.speaker_id, batch.batch_id, batch.token, r.utt_id)
            except StorageError as e:
                log.warning("utt %d 거부된 소리 보관 이동 실패(audio_path NULL): %s", r.utt_id, e)
                out.append(dataclasses.replace(r, audio_path=None))
                continue
            moved.append(rel)
            out.append(dataclasses.replace(r, audio_path=rel))
        return out, moved

    def _drop_archived(self, rels: list[str], why: str) -> None:
        """옮겨 둔 보관 파일을 지운다(확정 롤백·재시도 성공 뒤 정리). 못 지워도 경고만 — 고아 파일은 DB 가 가리키지 않아 해롭지 않다."""
        for rel in rels:
            try:
                storage.remove_failed(self.storage_root, rel)
            except StorageError as e:
                log.warning("보관 파일 삭제 실패(%s) %s: %s", why, rel, e)

    def _release(self, batch: repo.ClaimedBatch, why: str) -> str:
        """점유 반납 + tmp 삭제(attempt 유지)."""
        storage.cleanup_tmp(self.root, batch.speaker_id, batch.batch_id, batch.token)
        repo.release_batch(self.db, batch.batch_id, batch.token, "pending")
        log.info("batch %d 반납(%s)", batch.batch_id, why)
        return RELEASED

    def _should_finish(self, done: int, remaining: int, elapsed: float) -> bool:
        """SIGTERM 후 남은 발화를 grace 예산 안에 마칠 수 있는가(§7-5)."""
        if self.stop.hard_event.is_set() or done == 0:
            return False
        return remaining * (elapsed / done) <= self.cfg.synth_worker.grace_budget_sec - 30

    # ------------------------------------------------------------ 배치

    def process_batch(self, batch: repo.ClaimedBatch) -> str:
        """배치 1개 처리 → committed | released | lease_lost | failed."""
        t0 = self.clock()
        trim0 = self.lead_trimmed
        items = repo.load_batch_items(self.db, batch)
        if len(items) != batch.n_utts:
            repo.fail_batch(self.db, batch, f"items {len(items)} != n_utts {batch.n_utts}")
            return FAILED
        ref = repo.get_speaker(self.db, batch.speaker_id)
        if ref is None:
            repo.fail_batch(self.db, batch, f"speaker {batch.speaker_id} 없음")
            return FAILED
        try:
            prompt = self.prompts.get(ref, self._build_prompt)
        except (OSError, ValueError, TTSError) as e:
            log.error("batch %d 프롬프트 실패: %s", batch.batch_id, e)
            repo.fail_batch(self.db, batch, f"prompt: {e}")
            return FAILED
        tts = self.tts
        results: list[repo.UttResult] = []
        finishing = False
        done = 0
        for sub_idx, start in enumerate(range(0, len(items), self.k)):
            if self.stop.stop_event.is_set():
                if not finishing:
                    finishing = self._should_finish(done, len(items) - done, self.clock() - t0)
                if not finishing or self.stop.hard_event.is_set():
                    return self._release(batch, f"shutdown({self.stop.reason})")
            chunk = items[start:start + self.k]
            reqs = [SynthRequest(u.utt_id, u.synth_text, token_cap(u.est_sec, tts.token_cap_stretch,
                                                              tts.token_cap_min_sec, tts.codec_frame_rate_hz))
                    for u in chunk]
            seed = sub_batch_seed(tts.global_seed, batch.batch_id, sub_idx)
            try:
                outs = self.synth(prompt, reqs, seed)
            except TTSError as e:
                self.tts_failures += 1
                log.error("batch %d TTS 전체 실패(%d연속): %s", batch.batch_id, self.tts_failures, e)
                return self._release(batch, "tts error")
            self.tts_failures = 0
            try:
                for u, req, out in zip(chunk, reqs, outs, strict=True):
                    results.append(self._result(batch, u, req, out, seed, sub_idx))
            except StorageError as e:
                self.storage_failures += 1
                log.error("batch %d 저장 실패(%d연속): %s", batch.batch_id, self.storage_failures, e)
                return self._release(batch, "storage error")
            if not repo.touch_progress(self.db, batch.batch_id, batch.token):
                storage.cleanup_tmp(self.root, batch.speaker_id, batch.batch_id, batch.token)
                log.warning("batch %d lease 상실 — 즉시 중단", batch.batch_id)
                return LEASE_LOST
            repo.worker_state(self.db, self.info.worker_id, "working", batch.batch_id, progress=True)
            done += len(chunk)
        ok_ids = [r.utt_id for r in results if r.ok]
        fail_ids = [r.utt_id for r in results if not r.ok]
        meta = repo.CommitMeta(self.info.worker_id, self.gen_config_id, tts.tts_model, self.cfg.config_version,
                               self.cfg.thresholds.provisional.version, self.clock() - t0)
        results, moved = self._archive_rejected(batch, results)
        try:
            retired = repo.commit_synth(
                self.db, batch, results,
                lambda: storage.finalize_batch(self.root, batch.speaker_id, batch.batch_id, batch.token,
                                               ok_ids, fail_ids),
                meta,
            )
        except LeaseLost:
            # 보관 파일은 지우지 않는다: 점유를 잃었으면 같은 경로를 이어받은 다른 작업자가 이미 확정했을 수 있어(결정적 경로) 지우면 그쪽 파일을 잃는다.
            storage.cleanup_tmp(self.root, batch.speaker_id, batch.batch_id, batch.token)
            log.warning("batch %d 확정 거부(LeaseLost)", batch.batch_id)
            return LEASE_LOST
        except StorageError as e:
            self._drop_archived(moved, "확정 롤백")   # 반납 전에 — 반납 뒤에는 다른 작업자가 같은 경로를 쓸 수 있다
            self.storage_failures += 1
            log.error("batch %d finalize 실패(%d연속): %s", batch.batch_id, self.storage_failures, e)
            return self._release(batch, "finalize error")
        except BaseException:
            self._drop_archived(moved, "확정 롤백")
            raise
        if self.cfg.synth_worker.keep_retired_audio:   # 기본 꺼짐. 켜면 지우지 않는다 — DB 의 audio_path 는 이미 NULL 이라 경로를 로그에 남긴다(storage.failed_relpath 로 다시 만들 수도 있다)
            if retired:
                log.info("[keep_retired_audio] batch %d 재시도 성공 — 옛 보관 파일 %d개를 지우지 않는다(릴리스 대기): %s", batch.batch_id, len(retired), retired)
        else:
            self._drop_archived(retired, "재시도 성공")   # 커밋이 끝난 뒤에만: 이 확정으로 done 이 된 원래 행의 보관 파일(audio_path 는 이미 NULL)
        self.storage_failures = 0
        log.info("batch %d 확정: ok=%d failed=%d lead_trim=%d %.1fs", batch.batch_id, len(ok_ids), len(fail_ids),
                 self.lead_trimmed - trim0, self.clock() - t0)
        return COMMITTED

    # ------------------------------------------------------------ 루프

    def run(self, max_batches: int | None = None, once: bool = False) -> int:
        """메인 루프. 종료 코드 반환."""
        sw = self.cfg.synth_worker
        n = 0
        while not self.stop.stop_event.is_set():
            if max_batches is not None and n >= max_batches:
                break
            batch = repo.claim_batch(self.db, self.cfg.infra.infra_id, "pending", "synth_running", self.info,
                                     self.clock())
            if batch is None:
                if once:
                    break
                repo.worker_state(self.db, self.info.worker_id, "idle")
                self.stop.stop_event.wait(sw.poll_interval_sec)
                continue
            repo.worker_state(self.db, self.info.worker_id, "working", batch.batch_id)
            outcome = self.process_batch(batch)
            self.outcomes.append(outcome)
            n += 1
            if self.storage_failures >= MAX_CONSECUTIVE_FAILURES:
                return EXIT_STORAGE
            if self.tts_failures >= MAX_CONSECUTIVE_FAILURES:
                return EXIT_TTS
            if self.tts_failures:
                self.stop.stop_event.wait(sw.poll_interval_sec)
        return EXIT_OK

    def close(self) -> None:
        """쓰레드 풀 정리."""
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)


# ---------------------------------------------------------------- 진입점


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """CLI 인자."""
    ap = argparse.ArgumentParser(prog="synth_worker", description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--env-file", default=".env")
    ap.add_argument("--proc-index", type=int, default=1)
    ap.add_argument("--gpu-index", default=None)
    ap.add_argument("--max-batches", type=int, default=None)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--print-launch-env", action="store_true",
                    help="sbatch 가 eval 할 서버 기동 변수(config 에서 해석)를 출력하고 종료 — 모델·커밋·경로의 단일 출처")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """작업자 1개 실행."""
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        cfg = load_config(args.config, env_path=args.env_file)
        if args.print_launch_env:
            print(launch_env.render(launch_env.launch_env(cfg)))
            return EXIT_OK
        creds = load_db_creds(cfg.db.env_prefix)
    except ConfigError as e:
        log.error("설정 오류: %s", e)
        return EXIT_CONFIG
    set_thread_env(cfg.threads.omp_num_threads)
    tts = resolve_tts_cfg(cfg.tts)
    stop = GracefulStop()
    stop.install()
    db = Db(creds, cfg.db.pool_size, cfg.db.retry_max_sec)
    node = os.environ.get("NODE_NAME") or socket.gethostname().split(".")[0]
    gpu = args.gpu_index if args.gpu_index is not None else os.environ.get("CUDA_VISIBLE_DEVICES")
    job = os.environ.get("SLURM_JOB_ID")
    info = repo.WorkerInfo(
        worker_id=make_worker_id(cfg.infra.infra_id, node, gpu, args.proc_index, job), infra_id=cfg.infra.infra_id,
        role="synth", node=node[:64], gpu_index=gpu, proc_index=args.proc_index, slurm_job_id=job, pid=os.getpid(),
        tts_model=tts.tts_model, config_version=cfg.config_version,
    )
    hb: Heartbeat | None = None
    adapter: TTSAdapter | None = None
    worker: SynthWorker | None = None
    code = EXIT_OK
    reason: str | None = None
    try:
        # 이행 안 된 DB 에서는 실패 발화 확정(utt_failures INSERT)이 깨져 배치가 매번 되돌려진다 — 시작 전에 막는다. 요구 판은 v6(RUNTIME_MIN_SCHEMA_VERSION) — v7(채택 요청 상태)은 작업자와 무관하다
        pending = migrate_schema(db, dry_run=True, target=RUNTIME_MIN_SCHEMA_VERSION)
        if pending:
            raise SchemaError(f"스키마 이행이 필요하다 {pending} — `make db-schema` 를 먼저 실행할 것")
        repo.upsert_worker(db, info)
        hb = Heartbeat(lambda: repo.worker_heartbeat(db, info.worker_id), cfg.synth_worker.heartbeat_interval_sec)
        hb.start()
        limits = None
        conc = None
        try:
            adapter = load_adapter(tts)
            conc = server_concurrency(tts, adapter, cfg.synth_worker.sub_batch_size)
            if adapter.BACKEND == "sglang_omni":  # 서버 수용 한도 검사는 서버 접속 전에(BM-03)
                limits = launch_env.check_capacity(tts, adapter.BACKEND, worker_procs(cfg), conc or 1)
            adapter.load()
        except (ConfigError, TTSLoadError, FileNotFoundError, ImportError) as e:
            log.error("TTS 로드 실패: %s", e)
            code, reason = EXIT_CONFIG, f"error:{type(e).__name__}"
        if adapter is not None and code == EXIT_OK:
            gid = repo.get_or_create_gen_config(db, tts.tts_model, cfg.config_version,
                                                {**gen_params(cfg, tts, adapter, conc), "server": limits})
            worker = SynthWorker(cfg, db, adapter, info, stop, gid, tts)
            repo.worker_state(db, info.worker_id, "idle")
            code = worker.run(args.max_batches, args.once)
            reason = {EXIT_STORAGE: "error:storage", EXIT_TTS: "error:tts"}.get(code)
    except SchemaError as e:
        log.error("%s", e)
        code, reason = EXIT_CONFIG, "error:schema"
    except DBUnavailable as e:
        log.error("DB 불가: %s", e)
        code, reason = EXIT_DB, "error:db"
    finally:
        if worker is not None:
            worker.close()
        if adapter is not None:
            adapter.close()
        try:
            repo.worker_state(db, info.worker_id, "stopped", stop_reason=reason or stop.reason or "done")
        except Exception as e:  # noqa: BLE001 - 종료 경로: DB 가 없으면 기록만 못 한다
            log.warning("종료 상태 기록 실패: %s", e)
        if hb is not None:
            hb.stop()
        db.close()
        stop.uninstall()
    log.info("종료 code=%d reason=%s", code, reason or stop.reason)
    return code


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
