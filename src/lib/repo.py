"""SQL 정본 (LLD §4-2~§4-5). 함수 하나 = 트랜잭션 하나.

모든 점유 후 쓰기는 `WHERE claim_token = token` 조건을 단다(lease). 시각은 DB NOW() 기준.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from typing import Any

import numpy as np
import pymysql

from lib import failures
from lib.audio import AudioMetrics
from lib.bins import SpeakerBinRow
from lib.blob_check import verified_ref_audio
from lib.config import LengthBin
from lib.db import Db
from lib.errors import DuplicateSpeakerText, LeaseLost, RetryStateChanged, SchemaError, SpeakerAudioError
from lib.text import text_key, tts_text
from lib.tts.base import SpeakerRef

PARTITION_ROWS = 40_000_000
SPEAKER_NO_MAX = 65_535   # speaker_keys.speaker_no SMALLINT UNSIGNED


def f32(x: float) -> float:
    'MySQL FLOAT(단정밀도) 에 저장될 값. DOUBLE 집계와 FLOAT 컬럼을 오가는 값은 이것으로 맞추고, 읽을 때는'
    return float(np.float32(x))


# ---------------------------------------------------------------- 자료형


@dataclass(frozen=True)
class WorkerInfo:
    """workers 행."""

    worker_id: str
    infra_id: str
    role: str  # synth | qc | planner
    node: str
    gpu_index: str | None = None
    proc_index: int | None = None
    slurm_job_id: str | None = None
    pid: int | None = None
    tts_model: str | None = None
    config_version: str | None = None


@dataclass(frozen=True)
class SpeakerAudio:
    """화자 참조 음성 원본(DB speakers.ref_audio_blob). sha256 은 data 의 해시여야 한다(`make_speaker_audio` 로 만든다)."""

    data: bytes = field(repr=False)
    sha256: str
    fmt: str = "flac"
    sample_rate: int | None = None

    @property
    def mime(self) -> str:
        """재생·data URI 용 MIME(audio/flac …)."""
        return f"audio/{self.fmt.lower()}"


def make_speaker_audio(data: bytes, fmt: str = "flac", sample_rate: int | None = None) -> SpeakerAudio:
    """바이트 → SpeakerAudio(sha256 계산). Raises: ValueError(빈 바이트)."""
    if not data:
        raise ValueError("참조 음성이 비었다")
    return SpeakerAudio(data, hashlib.sha256(data).hexdigest(), fmt.lower(), sample_rate)


@dataclass(frozen=True)
class SpeakerInfo:
    """speakers 의 선택 메타(출처 무관 — R15). 값이 없으면 None."""

    platform: str | None = None
    gender_est: str | None = None
    phone_like: bool | None = None
    dnsmos_ovrl: float | None = None
    source_ref: dict | None = None
    select_batch: str | None = None
    meta: dict | None = None


@dataclass(frozen=True)
class ClaimedBatch:
    """점유한 배치."""

    batch_id: int
    infra_id: str
    speaker_id: str
    bin_id: int
    n_utts: int
    first_utt_id: int
    last_utt_id: int
    est_audio_sec: float
    token: str
    attempt: int
    claimed_at_monotonic: float = 0.0


@dataclass(frozen=True)
class UttRow:
    """배치 발화(합성 입력)."""

    utt_id: int
    seq: int
    text: str
    n_syllables: int
    est_sec: float
    pron: str | None = None   # 있으면 TTS 입력(없으면 text) — synth_text

    @property
    def synth_text(self) -> str:
        """TTS 에 보낼 문장 = pron(없으면 text)."""
        return tts_text(self.text, self.pron)


@dataclass
class UttResult:
    """발화 합성 결과. cheap_ok 는 잠정 합격(저장하지 않고 배치 cheap_pass_sec 합산에만 쓴다 — D1).

    audio_path(v6): 실패(ok=False)한 발화의 **거부된 소리 보관 경로**(storage_root 상대, `lib.storage.failed_relpath`) — 작업자가 파일을 이미 옮겨 둔 경우에만 값이 있다.
    commit_synth 는 이 값을 utt_failures.audio_path 로 쓴다(성공 발화·보관 안 한 실패는 None).
    """

    utt_id: int
    ok: bool
    relpath: str | None
    file_bytes: int | None
    duration_sec: float | None
    sample_rate: int | None
    seed: int
    sub_idx: int
    token_cap: int
    n_tokens: int | None
    hit_token_limit: bool | None
    metrics: AudioMetrics | None
    n_syllables: int
    error: str | None
    syl_per_sec: float | None = None
    cheap_ok: bool = False
    audio_path: str | None = None


@dataclass(frozen=True)
class CommitMeta:
    """commit_synth 가 함께 기록하는 값(LLD §4-4 의 '…' 부분을 명시화)."""

    worker_id: str
    gen_config_id: int
    tts_model: str
    config_version: str
    threshold_version: int
    busy_sec: float


@dataclass(frozen=True)
class PlannedUtt:
    """planner 가 배정한 텍스트 한 줄. bin_id 는 길이 구간 **표시**(bins.bin_of — 범위 밖도 표시값을 받는다).

    None 이면 배치의 bin_id 를 따른다(구간을 섞지 않는 호출자·옛 테스트와의 호환).
    """

    text_id: str
    text: str
    type: str | None
    n_syllables: int       # 합성 입력(pron, 없으면 text)의 음절 수 — est_sec·bin_id 도 같은 기준
    est_sec: float
    bin_id: int | None = None
    pron: str | None = None        # 발음열(합성 입력). None 이면 text 로 합성한다
    source_id: str | None = None   # 입력 출처 식별자


@dataclass(frozen=True)
class BatchPlan:
    """배치 = 화자 1명 + 받은 순서대로 담은 텍스트 N개(구간은 섞여도 된다).

    advances = ((shard_id, new_cursor), …): 이 배치를 만들 때 함께 확정할 텍스트 샤드 커서(같은 트랜잭션 — 배치와 소비가 한 몸).
    invalid_n = 그 커서 이동에 포함된 「쓸 수 없는 줄」(읽기 불가·빈 줄·합성 불가 길이) 수 — texts_invalid 로 센다.
    dup_skipped = 그 커서 이동에 포함된 「이 화자가 이미 읽은 문장이라 건너뛴 줄」 수(R17) — planner_reuse.texts_dup_skipped 로 센다.
    exhausted_lines = 이 배치를 끝으로 이 화자가 받은 텍스트를 전부 읽었다고 판정됐을 때의 전체 샤드 줄 수 합(speaker_keys.exh_lines 에 기록 — 소진 노출). None 이면 해당 없음.
    advances 는 **절대 위치**(바퀴 포함 — text_shards.cursor_line)다.
    """

    infra_id: str
    speaker_id: str
    bin_id: int   # 배치 단위 값(file_bytes·cheap_pass_sec)을 agg_speaker_bin 에 적립하는 구간 = batches.bin_id. planner 는 첫 발화의 구간을 준다
    items: tuple[PlannedUtt, ...]
    advances: tuple[tuple[int, int], ...] = ()
    invalid_n: int = 0
    dup_skipped: int = 0
    exhausted_lines: int | None = None

    @property
    def est_audio_sec(self) -> float:
        """추정 오디오 합."""
        return float(sum(u.est_sec for u in self.items))

    def item_bin(self, u: PlannedUtt) -> int:
        """발화의 구간 표시(없으면 배치의 bin_id)."""
        return self.bin_id if u.bin_id is None else u.bin_id


def split_est(batch_est: float, items: Iterable[tuple[int, float]]) -> dict[int, float]:
    """배치 추정 길이를 구간별로 나눈다(agg_speaker_bin.planned_sec 의 가산·차감이 정확히 상쇄되도록 한 곳에서 계산).

    구간이 하나뿐이면 batches.est_audio_sec 그대로(옛 단일 구간 배치와 같다), 섞였으면 구간별 f32 합.
    """
    acc: dict[int, float] = {}
    for b, e in items:
        acc[b] = acc.get(b, 0.0) + f32(e)
    if len(acc) == 1:
        return {next(iter(acc)): batch_est}
    return {b: f32(v) for b, v in acc.items()}


@dataclass
class ReclaimReport:
    """회수 결과."""

    requeued: list[int] = field(default_factory=list)
    failed: list[int] = field(default_factory=list)
    qc_requeued: list[int] = field(default_factory=list)
    qc_failed: list[int] = field(default_factory=list)
    workers_lost: int = 0


@dataclass(frozen=True)
class SpeakerBinState:
    """planner 입력: (화자, 구간) 집계 한 행."""

    speaker_id: str
    row: SpeakerBinRow
    synth_sec: float = 0.0
    synth_syllables: int = 0


@dataclass(frozen=True)
class ShardRow:
    """text_shards 행."""

    shard_id: int
    uri: str
    n_lines: int
    cursor_line: int


# ---------------------------------------------------------------- 점유·lease


RETRY_CLAIM_CANDIDATES = 64   # 재시도 우선 점유가 잠금 없이 읽는 후보 수(동시 작업자 수보다 넉넉히)


def claim_batch(db: Db, infra_id: str, from_status: str, to_status: str, worker: WorkerInfo,
                now_monotonic: float = 0.0) -> ClaimedBatch | None:
    """SELECT … FOR UPDATE SKIP LOCKED 로 1개 점유(§4-3). 없으면 None.

    **재시도 배치 우선**: 재시도 발화(`utt_failures.retry_state='queued'` 의 retry_utt_id)가 든 배치를 먼저 집는다 — 스키마 변경 없이 작은 utt_failures
    에서 출발해 utterances·batches 를 PK 점조회로 따라간다(batches 수백만 행을 훑지 않는다). **2단계**: ① 후보 batch_id 를 **잠금 없이** 읽고(정렬 대상 전부를
    잠그지 않는다) ② 그 PK 들에서 `LIMIT 1 FOR UPDATE SKIP LOCKED` 로 **한 행만** 잠근다. 후보가 없거나 모두 다른 작업자 몫이면 기존 FIFO(idx_claim).
    """
    token = uuid.uuid4().hex
    cols = ("b.batch_id, b.speaker_id, b.bin_id, b.n_utts, CAST(b.est_audio_sec AS DOUBLE) AS est_audio_sec, b.attempt,"
            " b.first_utt_id, b.last_utt_id")

    def run(cur: Any) -> ClaimedBatch | None:
        cur.execute(
            "SELECT DISTINCT b.batch_id FROM utt_failures f JOIN utterances u ON u.utt_id=f.retry_utt_id JOIN batches b ON b.batch_id=u.batch_id"
            " WHERE f.retry_state='queued' AND f.infra_id=%s AND b.infra_id=%s AND b.status=%s ORDER BY b.batch_id LIMIT %s",
            (infra_id, infra_id, from_status, RETRY_CLAIM_CANDIDATES),
        )
        ids = [int(c["batch_id"]) for c in cur.fetchall()]
        r = None
        if ids:
            cur.execute(
                f"SELECT {cols} FROM batches b WHERE b.batch_id IN ({','.join(['%s'] * len(ids))}) AND b.infra_id=%s AND b.status=%s"
                " ORDER BY b.batch_id LIMIT 1 FOR UPDATE SKIP LOCKED",
                (*ids, infra_id, from_status),
            )
            r = cur.fetchone()
        if r is None:
            cur.execute(
                f"SELECT {cols} FROM batches b WHERE b.infra_id=%s AND b.status=%s ORDER BY b.batch_id LIMIT 1 FOR UPDATE SKIP LOCKED",
                (infra_id, from_status),
            )
            r = cur.fetchone()
        if r is None:
            return None
        cur.execute(
            "UPDATE batches SET status=%s, claim_token=%s, worker_id=%s, node=%s, gpu_index=%s,"
            " claimed_at=NOW(), heartbeat_at=NOW() WHERE batch_id=%s",
            (to_status, token, worker.worker_id, worker.node, worker.gpu_index, r["batch_id"]),
        )
        return ClaimedBatch(
            batch_id=int(r["batch_id"]), infra_id=infra_id, speaker_id=r["speaker_id"], bin_id=int(r["bin_id"]),
            n_utts=int(r["n_utts"]), first_utt_id=int(r["first_utt_id"]), last_utt_id=int(r["last_utt_id"]),
            est_audio_sec=float(r["est_audio_sec"]), token=token, attempt=int(r["attempt"]),
            claimed_at_monotonic=now_monotonic,
        )

    return db.call_with_retry(run)


def touch_progress(db: Db, batch_id: int, token: str) -> bool:
    """진행 신호. 0행 → False(lease 상실)."""

    def run(cur: Any) -> bool:
        cur.execute("SELECT 1 FROM batches WHERE batch_id=%s AND claim_token=%s FOR UPDATE", (batch_id, token))
        if cur.fetchone() is None:
            return False
        cur.execute("UPDATE batches SET heartbeat_at=NOW() WHERE batch_id=%s AND claim_token=%s", (batch_id, token))
        return True

    return db.call_with_retry(run)


def load_batch_items(db: Db, batch: ClaimedBatch) -> list[UttRow]:
    """배치 발화(utt_id 범위 — 파티션 프루닝)."""

    def run(cur: Any) -> list[UttRow]:
        cur.execute(
            "SELECT utt_id, seq, text, n_syllables, est_sec, pron FROM utterances"
            " WHERE utt_id BETWEEN %s AND %s ORDER BY utt_id",
            (batch.first_utt_id, batch.last_utt_id),
        )
        return [UttRow(int(r["utt_id"]), int(r["seq"]), r["text"], int(r["n_syllables"]), float(r["est_sec"]), r["pron"])
                for r in cur.fetchall()]

    return db.call_with_retry(run)


def get_speaker(db: Db, speaker_id: str) -> SpeakerRef | None:
    """speakers 행 → SpeakerRef (BLOB 은 읽지 않는다 — 바이트가 필요하면 `load_speaker_audio`)."""

    def run(cur: Any) -> SpeakerRef | None:
        cur.execute("SELECT speaker_id, ref_audio_path, ref_text, ref_audio_format, ref_audio_sha256"
                    " FROM speakers WHERE speaker_id=%s", (speaker_id,))
        r = cur.fetchone()
        if r is None:
            return None
        return SpeakerRef(r["speaker_id"], r["ref_audio_path"], r["ref_text"], None, r["ref_audio_format"],
                          r["ref_audio_sha256"])

    return db.call_with_retry(run)


def get_speaker_ref_audio(db: Db, speaker_id: str) -> SpeakerAudio | None:
    """화자의 참조 음성 원본(BLOB)을 읽고 sha256 으로 검증한다. 화자가 없으면 None.

    모니터의 「화자 참조 음성」 재생과 작업자(`load_speaker_audio`)가 같이 쓴다.
    Raises: SpeakerAudioError(BLOB 이 비었거나 sha256 불일치 = 손상).
    """

    def run(cur: Any) -> dict | None:
        cur.execute("SELECT ref_audio_blob, ref_audio_sha256, ref_audio_format, ref_sample_rate"
                    " FROM speakers WHERE speaker_id=%s", (speaker_id,))
        return cur.fetchone()

    r = db.call_with_retry(run)
    if r is None:
        return None
    data, got = verified_ref_audio(speaker_id, r["ref_audio_blob"], r["ref_audio_sha256"])
    return SpeakerAudio(data, got, r["ref_audio_format"] or "flac", r["ref_sample_rate"])


def load_speaker_audio(db: Db, ref: SpeakerRef) -> SpeakerRef:
    """ref 에 DB BLOB 바이트를 채워 돌려준다(sha256 검증 포함). Raises: SpeakerAudioError(없음·손상)."""
    a = get_speaker_ref_audio(db, ref.speaker_id)
    if a is None:
        raise SpeakerAudioError(f"화자 {ref.speaker_id} 없음")
    return replace(ref, ref_audio_bytes=a.data, ref_audio_format=a.fmt, ref_audio_sha256=a.sha256)


def _utt_bin_est(cur: Any, first_utt_id: int, last_utt_id: int) -> list[tuple[int, int, float]]:
    """배치 발화의 (utt_id, 구간 표시, 추정 길이) — PK 범위 점조회(파티션 프루닝). est 는 DB 에 저장된 FLOAT 값 그대로."""
    cur.execute("SELECT utt_id, bin_id, CAST(est_sec AS DOUBLE) AS est FROM utterances"
                " WHERE utt_id BETWEEN %s AND %s ORDER BY utt_id", (first_utt_id, last_utt_id))
    return [(int(r["utt_id"]), int(r["bin_id"]), float(r["est"])) for r in cur.fetchall()]


def _metric(m: AudioMetrics | None, name: str) -> Any:
    return None if m is None else getattr(m, name)


def commit_synth(db: Db, batch: ClaimedBatch, results: Sequence[UttResult], finalize: Callable[[], int],
                 meta: CommitMeta) -> list[str]:
    """합성 확정(§4-4). finalize() 는 배치 행 잠금 안에서 tmp→최종 rename 후 총 byte 반환.

    반환(v6): 이 확정으로 done 이 된 원래 실패 행의 **보관 파일 경로**(storage_root 상대) — 재시도가 성공했으므로 호출자가 **커밋이 성공한 뒤** 지운다(audio_path 는 이미 NULL).
    실패 발화의 `UttResult.audio_path`(작업자가 옮겨 둔 거부된 소리)는 같은 트랜잭션에서 utt_failures.audio_path 로 들어간다.
    Raises: LeaseLost(점유 상실), StorageError(finalize 실패 — ROLLBACK 됨).
    """
    ok = [r for r in results if r.ok]
    audio_sec = float(sum(f32(r.duration_sec or 0.0) for r in ok))
    cheap_sec = float(sum(f32(r.duration_sec or 0.0) for r in ok if r.cheap_ok))
    n_ok, n_failed = len(ok), len(results) - len(ok)
    done_audio: list[str] = []   # run() 이 다시 실행돼도(재시도) 마지막 시도의 값만 남도록 시도마다 비운다

    def run(cur: Any) -> None:
        done_audio.clear()
        cur.execute("SELECT status, claim_token, CAST(est_audio_sec AS DOUBLE) AS est_audio_sec, node, gpu_index FROM batches"
                    " WHERE batch_id=%s FOR UPDATE",
                    (batch.batch_id,))
        r = cur.fetchone()
        if r is None or r["status"] != "synth_running" or r["claim_token"] != batch.token:
            raise LeaseLost(batch.batch_id)
        est = float(r["est_audio_sec"])
        total_bytes = int(finalize())
        rows = []
        for u in results:
            m = u.metrics
            rows.append((
                "synthesized" if u.ok else "failed", u.relpath if u.ok else None, u.file_bytes if u.ok else None,
                u.duration_sec if u.ok else None, u.sample_rate if u.ok else None, u.seed, u.sub_idx,
                meta.gen_config_id, meta.tts_model, meta.config_version, u.token_cap, u.n_tokens,
                None if u.hit_token_limit is None else int(u.hit_token_limit), u.syl_per_sec,
                _metric(m, "lead_sil_ms"), _metric(m, "trail_sil_ms"), _metric(m, "mid_sil_ratio"),
                _metric(m, "max_mid_sil_ms"), _metric(m, "lufs"), _metric(m, "peak_dbfs"), _metric(m, "clip_ratio"),
                (u.error or "")[:512] or None, u.utt_id,
            ))
        cur.executemany(
            "UPDATE utterances SET status=%s, filepath=%s, file_bytes=%s, duration_sec=%s, sample_rate=%s,"
            " seed=%s, sub_idx=%s, gen_config_id=%s, tts_model=%s, config_version=%s, token_cap=%s, n_tokens=%s,"
            " hit_token_limit=%s, syl_per_sec=%s, lead_sil_ms=%s, trail_sil_ms=%s, mid_sil_ratio=%s,"
            " max_mid_sil_ms=%s, lufs=%s, peak_dbfs=%s, clip_ratio=%s, error=%s, synth_at=NOW()"
            " WHERE utt_id=%s",
            rows,
        )
        # 실패 발화는 같은 트랜잭션에서 utt_failures 에 한 행씩(스키마 v5 — 어긋남 0), 이 배치가 재시도 배치면 원래 행을 done/failed_again 으로 닫는다.
        failures.record_failures(cur, [(u.utt_id, u.error) for u in results if not u.ok], r["node"], r["gpu_index"], meta.worker_id,
                                 {u.utt_id: u.audio_path for u in results if not u.ok and u.audio_path})
        done_audio.extend(failures.retry_done_audio(cur, batch.first_utt_id, batch.last_utt_id))   # 비우기(아래 sync) 전에 — 파일은 커밋 뒤 호출자가 지운다
        failures.sync_retry_results(cur, batch.first_utt_id, batch.last_utt_id)
        cur.execute(
            "UPDATE batches SET status='synthesized', synth_done_at=NOW(), audio_sec=%s, file_bytes=%s, n_ok=%s,"
            " n_failed=%s, cheap_pass_sec=%s, threshold_version=%s, tts_model=%s, claim_token=NULL, error=NULL"
            " WHERE batch_id=%s",
            (audio_sec, total_bytes, n_ok, n_failed, cheap_sec, meta.threshold_version, meta.tts_model,
             batch.batch_id),
        )
        cur.execute(
            "INSERT INTO agg_worker_hourly (hour, worker_id, infra_id, role, batches, utt_ok, utt_fail, audio_sec,"
            " busy_sec, file_bytes) VALUES (DATE_FORMAT(NOW(), '%%Y-%%m-%%d %%H:00:00'), %s, %s, 'synth', 1, %s, %s,"
            " %s, %s, %s) ON DUPLICATE KEY UPDATE batches=batches+1, utt_ok=utt_ok+VALUES(utt_ok),"
            " utt_fail=utt_fail+VALUES(utt_fail), audio_sec=audio_sec+VALUES(audio_sec),"
            " busy_sec=busy_sec+VALUES(busy_sec), file_bytes=file_bytes+VALUES(file_bytes)",
            (meta.worker_id, batch.infra_id, n_ok, n_failed, audio_sec, float(meta.busy_sec), total_bytes),
        )
        # 구간은 표시이므로 합성량·planned 는 발화의 구간별로, 배치 단위 값(file_bytes·cheap)은 배치의 적립 구간(batch.bin_id)에 올린다.
        ub = _utt_bin_est(cur, batch.first_utt_id, batch.last_utt_id)
        bin_of_utt = {uid: b for uid, b, _ in ub}
        per: dict[int, dict[str, float]] = {}

        def slot(b: int) -> dict[str, float]:
            return per.setdefault(b, {"est": 0.0, "sec": 0.0, "n": 0, "syl": 0, "bytes": 0, "cheap": 0.0})

        for b, e in split_est(est, [(b, e) for _, b, e in ub]).items():
            slot(b)["est"] = e
        for r in ok:
            d = slot(bin_of_utt[r.utt_id])
            d["sec"] += f32(r.duration_sec or 0.0)
            d["n"] += 1
            d["syl"] += r.n_syllables
        slot(batch.bin_id)["bytes"] = total_bytes
        slot(batch.bin_id)["cheap"] = cheap_sec
        for b, d in per.items():
            cur.execute(
                "UPDATE agg_speaker_bin SET planned_sec=planned_sec-%s, synth_sec=synth_sec+%s, synth_utts=synth_utts+%s,"
                " synth_syllables=synth_syllables+%s, file_bytes=file_bytes+%s,"
                " cheap_pass_unqc_sec=cheap_pass_unqc_sec+%s WHERE speaker_id=%s AND bin_id=%s",
                (d["est"], d["sec"], int(d["n"]), int(d["syl"]), int(d["bytes"]), d["cheap"], batch.speaker_id, b),
            )

    db.call_with_retry(run)
    return list(done_audio)


def release_batch(db: Db, batch_id: int, token: str, back_to: str = "pending") -> bool:
    """점유 반납(attempt 유지 — 실패가 아니다)."""

    def run(cur: Any) -> bool:
        cur.execute(
            "UPDATE batches SET status=%s, claim_token=NULL, worker_id=NULL WHERE batch_id=%s AND claim_token=%s",
            (back_to, batch_id, token),
        )
        return cur.rowcount == 1

    return db.call_with_retry(run)


def fail_batch(db: Db, batch: ClaimedBatch, error: str) -> bool:
    """배치 단위 치명 오류(ref_audio 없음·프롬프트 실패) → failed + planned_sec 역연산(LLD §7-3 ⑤)."""

    def run(cur: Any) -> bool:
        cur.execute("SELECT claim_token FROM batches WHERE batch_id=%s FOR UPDATE", (batch.batch_id,))
        r = cur.fetchone()
        if r is None or r["claim_token"] != batch.token:
            return False
        cur.execute(
            "UPDATE batches SET status='failed', claim_token=NULL, error=%s WHERE batch_id=%s",
            (error[:2000], batch.batch_id),
        )
        for b, e in split_est(batch.est_audio_sec, [(b, e) for _, b, e in
                                                    _utt_bin_est(cur, batch.first_utt_id, batch.last_utt_id)]).items():
            cur.execute("UPDATE agg_speaker_bin SET planned_sec=planned_sec-%s WHERE speaker_id=%s AND bin_id=%s",
                        (e, batch.speaker_id, b))
        failures.fail_retry_links(cur, batch.first_utt_id, batch.last_utt_id, error[:120])   # 재시도 배치였다면 원래 행이 queued 로 남지 않게
        return True

    return db.call_with_retry(run)


def reclaim_stale(db: Db, infra_id: str, after_sec: float, max_attempts: int, limit: int = 500,
                  dead_after_sec: float | None = None) -> ReclaimReport:
    """진행 신호가 after_sec 넘게 없는 점유 배치를 회수(§4-5). 확정 중(잠금 보유) 배치는 건너뛴다."""

    def run(cur: Any) -> ReclaimReport:
        rep = ReclaimReport()
        cur.execute(
            "SELECT batch_id, status, attempt, qc_attempt, CAST(est_audio_sec AS DOUBLE) AS est_audio_sec, speaker_id,"
            " first_utt_id, last_utt_id FROM batches"
            " WHERE infra_id=%s AND status IN ('synth_running','qc_running')"
            " AND heartbeat_at < NOW() - INTERVAL %s SECOND ORDER BY batch_id LIMIT %s FOR UPDATE SKIP LOCKED",
            (infra_id, float(after_sec), int(limit)),
        )
        for r in cur.fetchall():
            bid = int(r["batch_id"])
            if r["status"] == "synth_running":
                if int(r["attempt"]) + 1 < max_attempts:
                    cur.execute("UPDATE batches SET status='pending', attempt=attempt+1, claim_token=NULL,"
                                " worker_id=NULL WHERE batch_id=%s", (bid,))
                    rep.requeued.append(bid)
                else:
                    cur.execute("UPDATE batches SET status='failed', attempt=attempt+1, claim_token=NULL,"
                                " error='reclaim: max attempts' WHERE batch_id=%s", (bid,))
                    ub = _utt_bin_est(cur, int(r["first_utt_id"]), int(r["last_utt_id"]))
                    for b, e in split_est(float(r["est_audio_sec"]), [(b, e) for _, b, e in ub]).items():
                        cur.execute("UPDATE agg_speaker_bin SET planned_sec=planned_sec-%s"
                                    " WHERE speaker_id=%s AND bin_id=%s", (e, r["speaker_id"], b))
                    failures.fail_retry_links(cur, int(r["first_utt_id"]), int(r["last_utt_id"]), "reclaim: max attempts")
                    rep.failed.append(bid)
            else:
                if int(r["qc_attempt"]) + 1 < max_attempts:
                    cur.execute("UPDATE batches SET status='synthesized', qc_attempt=qc_attempt+1,"
                                " claim_token=NULL WHERE batch_id=%s", (bid,))
                    rep.qc_requeued.append(bid)
                else:
                    cur.execute("UPDATE batches SET status='qc_failed', qc_attempt=qc_attempt+1,"
                                " claim_token=NULL WHERE batch_id=%s", (bid,))
                    rep.qc_failed.append(bid)
        if dead_after_sec is not None:
            cur.execute(
                "UPDATE workers SET state='stopped', stop_reason='lost' WHERE infra_id=%s"
                " AND state IN ('starting','idle','working','stopping')"
                " AND last_heartbeat < NOW() - INTERVAL %s SECOND",
                (infra_id, float(dead_after_sec)),
            )
            rep.workers_lost = cur.rowcount
        return rep

    return db.call_with_retry(run)


# ---------------------------------------------------------------- planner 쓰기


def _ensure_planner_stats(cur: Any, infra_id: str) -> None:
    """planner_stats 행이 없으면 만든다. cursor_baseline = 지금까지 소비된 줄(이전 판 planner 의 분 — 쓴/버린/무효를 구분할 수 없다)."""
    cur.execute("INSERT IGNORE INTO planner_stats (infra_id, cursor_baseline)"
                " SELECT %s, COALESCE(SUM(cursor_line), 0) FROM text_shards WHERE infra_id=%s", (infra_id, infra_id))


def _apply_cursor_advances(cur: Any, infra_id: str, advances: Iterable[tuple[int, int]]) -> None:
    """샤드 커서(절대 위치 — 바퀴 포함)를 앞으로만 옮긴다(GREATEST — 멱등·단조). 샤드는 다 읽어도 닫지 않는다 — 다음 바퀴를 읽는다(R17)."""
    for shard_id, new in advances:
        cur.execute("UPDATE text_shards SET cursor_line=GREATEST(cursor_line, %s) WHERE shard_id=%s AND infra_id=%s",
                    (int(new), int(shard_id), infra_id))


def _ensure_speaker_key(cur: Any, speaker_id: str) -> int:
    """화자 정수 키(speaker_keys.speaker_no)를 돌려준다 — 없으면 발급한다(SMALLINT UNSIGNED, ≤ 65,535)."""
    cur.execute("SELECT speaker_no FROM speaker_keys WHERE speaker_id=%s", (speaker_id,))
    row = cur.fetchone()
    if row is None:
        try:
            cur.execute("INSERT INTO speaker_keys (speaker_id) VALUES (%s)", (speaker_id,))
        except pymysql.err.IntegrityError:   # 다른 쓰기 경로가 먼저 발급했거나(경쟁) 정수 키가 바닥났다
            cur.execute("SELECT speaker_no FROM speaker_keys WHERE speaker_id=%s", (speaker_id,))
            row = cur.fetchone()
            if row is None:
                raise SchemaError(f"speaker_no 를 발급할 수 없다 — SMALLINT UNSIGNED 한도({SPEAKER_NO_MAX}) 초과 가능") from None
            return int(row["speaker_no"])
        return int(cur.lastrowid)
    return int(row["speaker_no"])


def _count_reuse(cur: Any, infra_id: str, dup_skipped: int) -> None:
    """planner_reuse 행을 만들고(없으면) 건너뛴 줄 수를 더한다."""
    cur.execute("INSERT INTO planner_reuse (infra_id, texts_dup_skipped) VALUES (%s, %s)"
                " ON DUPLICATE KEY UPDATE texts_dup_skipped=texts_dup_skipped+VALUES(texts_dup_skipped)",
                (infra_id, int(dup_skipped)))


def _insert_batch_rows(cur: Any, plan: BatchPlan, config_version: str, per_bin: dict[int, float], est: float) -> tuple[int, int]:
    """id_alloc 에서 N 개 예약 → batches 1행 + utterances N행 + planned_sec 증가. (batch_id, first_utt_id) 반환. 호출자의 트랜잭션 안에서 실행한다."""
    n = len(plan.items)
    cur.execute("SELECT next_id FROM id_alloc WHERE name='utt_id' FOR UPDATE")
    first = int(cur.fetchone()["next_id"])
    cur.execute("UPDATE id_alloc SET next_id=next_id+%s WHERE name='utt_id'", (n,))
    cur.execute(
        "INSERT INTO batches (infra_id, speaker_id, bin_id, n_utts, est_audio_sec, first_utt_id, last_utt_id,"
        " config_version) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
        (plan.infra_id, plan.speaker_id, plan.bin_id, n, est, first, first + n - 1, config_version),
    )
    batch_id = int(cur.lastrowid)
    cur.executemany(
        "INSERT INTO utterances (utt_id, batch_id, seq, infra_id, speaker_id, bin_id, text_id, text, type,"
        " n_syllables, est_sec, pron, source_id) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
        [(first + i, batch_id, i, plan.infra_id, plan.speaker_id, plan.item_bin(u), u.text_id[:128], u.text,
          u.type, u.n_syllables, u.est_sec, u.pron, u.source_id) for i, u in enumerate(plan.items)],
    )
    for b, e in per_bin.items():
        cur.execute(
            "INSERT INTO agg_speaker_bin (speaker_id, bin_id, infra_id, planned_sec) VALUES (%s, %s, %s, %s)"
            " ON DUPLICATE KEY UPDATE planned_sec=planned_sec+VALUES(planned_sec)",
            (plan.speaker_id, b, plan.infra_id, e),
        )
    return batch_id, first


def insert_planned_batch(db: Db, plan: BatchPlan, config_version: str) -> int:
    """id_alloc 에서 N 개 예약 → batches 1행 + utterances N행 + planned_sec 증가 + (화자, text_id) 기록 + (있으면) 텍스트 커서 전진·통계. batch_id 반환.

    **한 트랜잭션**: 텍스트의 소비(커서 전진)는 그 텍스트가 배치에 들어간 것과 함께 확정된다 — 커서가 앞서 간 줄은 반드시 배치에 있다.
    **(화자, text_id) 유일(R17)**: speaker_text_used 에 먼저 넣는다 — 이미 있으면 DB 가 1062 로 거부하고(DuplicateSpeakerText) 삽입 전체가 롤백된다.
    batches.bin_id = 첫 발화의 구간(배치 단위 값의 적립 구간 — 구간을 섞어도 NOT NULL 로 둔다).
    """
    n = len(plan.items)
    if n == 0:
        raise ValueError("빈 배치")
    est = f32(plan.est_audio_sec)
    per_bin = split_est(est, [(plan.item_bin(u), u.est_sec) for u in plan.items])

    def run(cur: Any) -> int:
        speaker_no = _ensure_speaker_key(cur, plan.speaker_id)
        try:
            cur.executemany("INSERT INTO speaker_text_used (speaker_no, text_key) VALUES (%s, %s)",
                            [(speaker_no, text_key(u.text_id)) for u in plan.items])
        except pymysql.err.IntegrityError as e:
            if e.args and e.args[0] == 1062:
                raise DuplicateSpeakerText(plan.speaker_id, str(e)) from e
            raise
        batch_id, _first = _insert_batch_rows(cur, plan, config_version, per_bin, est)
        _ensure_planner_stats(cur, plan.infra_id)
        _apply_cursor_advances(cur, plan.infra_id, plan.advances)
        cur.execute("UPDATE planner_stats SET texts_assigned=texts_assigned+%s, texts_invalid=texts_invalid+%s"
                    " WHERE infra_id=%s", (n, int(plan.invalid_n), plan.infra_id))
        _count_reuse(cur, plan.infra_id, plan.dup_skipped)
        if plan.exhausted_lines is not None:
            cur.execute("UPDATE speaker_keys SET exh_lines=%s WHERE speaker_no=%s", (int(plan.exhausted_lines), speaker_no))
        return batch_id

    return db.call_with_retry(run)


def insert_retry_batch(db: Db, plan: BatchPlan, failed_utt_ids: Sequence[int], config_version: str) -> int:
    '재시도 배치'
    n = len(plan.items)
    if n == 0 or n != len(failed_utt_ids):
        raise ValueError("재시도 배치: 발화 수와 원래 발화 수가 다르거나 비었다")
    if plan.advances or plan.invalid_n or plan.dup_skipped or plan.exhausted_lines is not None:
        raise ValueError("재시도 배치는 텍스트 커서·통계를 건드리지 않는다")
    est = f32(plan.est_audio_sec)
    per_bin = split_est(est, [(plan.item_bin(u), u.est_sec) for u in plan.items])

    def run(cur: Any) -> int:
        marks = ",".join(["%s"] * n)
        cur.execute(f"SELECT utt_id FROM utt_failures WHERE utt_id IN ({marks}) AND retry_state='requested' FOR UPDATE",
                    [int(u) for u in failed_utt_ids])
        if len(cur.fetchall()) != n:
            raise RetryStateChanged(f"재시도 요청 {n}건 중 일부가 더는 requested 가 아니다")
        batch_id, first = _insert_batch_rows(cur, plan, config_version, per_bin, est)
        # v5 열(발음열 연결): 원래 발화의 pron·source_id 도 그대로 물려받는다 — text 만 복사하면 재시도분이 pron NULL 로 text 를 읽는 조용한 오류가 난다.

        cur.executemany("UPDATE utterances n JOIN utterances o ON o.utt_id=%s SET n.pron=COALESCE(%s, o.pron), n.source_id=o.source_id WHERE n.utt_id=%s",
                        [(int(u), plan.items[i].pron, first + i) for i, u in enumerate(failed_utt_ids)])
        cur.executemany("UPDATE utt_failures SET retry_state='queued', retry_utt_id=%s WHERE utt_id=%s AND retry_state='requested'",
                        [(first + i, int(u)) for i, u in enumerate(failed_utt_ids)])
        return batch_id

    return db.call_with_retry(run)


@dataclass(frozen=True)
class RetryRequest:
    """`requested` 인 실패 행 + 재시도에 필요한 원본 발화·화자 상태(planner 입력)."""

    utt_id: int
    speaker_id: str
    text_id: str
    error: str | None
    exists: bool                  # 원본 utterances 행이 있는가
    text: str | None
    type: str | None
    n_syllables: int
    est_sec: float
    bin_id: int
    speaker_active: bool | None   # None = speakers 행 없음
    error_kind: str | None = None
    pron: str | None = None        # 원본 발화의 pron(합성 입력 — None 이면 text 로 합성했다)


def requested_retries(db: Db, infra_id: str, limit: int) -> list[RetryRequest]:
    """`requested` 행(요청 시각 순)과 원본 발화·화자 상태. 원본 발화는 PK 점조회(파티션 프루닝)."""

    def run(cur: Any) -> list[RetryRequest]:
        cur.execute(
            "SELECT f.utt_id, f.speaker_id, f.text_id, f.error, f.error_kind, u.utt_id AS u_id, u.text, u.type, u.n_syllables,"
            " CAST(u.est_sec AS DOUBLE) AS est_sec, u.bin_id, u.pron, s.active AS spk_active"
            " FROM utt_failures f LEFT JOIN utterances u ON u.utt_id=f.utt_id LEFT JOIN speakers s ON s.speaker_id=f.speaker_id"
            " WHERE f.infra_id=%s AND f.retry_state='requested' ORDER BY f.requested_at, f.utt_id LIMIT %s", (infra_id, int(limit)))
        return [RetryRequest(int(r["utt_id"]), r["speaker_id"], r["text_id"], r["error"], r["u_id"] is not None, r["text"], r["type"],
                             int(r["n_syllables"] or 0), float(r["est_sec"] or 0.0), int(r["bin_id"] or 0),
                             None if r["spk_active"] is None else bool(r["spk_active"]), r["error_kind"], r["pron"]) for r in cur.fetchall()]

    return db.call_with_retry(run)


def retry_peers(db: Db, keys: Sequence[tuple[str, str]]) -> dict[tuple[str, str], list[tuple[int, str, str]]]:
    '(화자, text_id) 별로 같은 문장의 실패 행들 [(utt_id, retry_state, error_kind)]'
    out: dict[tuple[str, str], list[tuple[int, str, str]]] = {}
    spk = sorted({s for s, _ in keys})
    if not spk:
        return out
    want = set(keys)

    def run(cur: Any) -> None:
        cur.execute("SELECT utt_id, speaker_id, text_id, retry_state, error_kind FROM utt_failures WHERE speaker_id IN ("
                    + ",".join(["%s"] * len(spk)) + ")", spk)
        for r in cur.fetchall():
            k = (r["speaker_id"], r["text_id"])
            if k in want:
                out.setdefault(k, []).append((int(r["utt_id"]), r["retry_state"], r["error_kind"]))

    db.call_with_retry(run)
    return out


def refuse_retries(db: Db, utt_id: int, reason: str) -> bool:
    """재시도 불가 — `requested` 행을 failed_again + 「재시도 불가: <사유>」 로 닫는다. 이미 다른 상태면 False."""
    return db.call_with_retry(lambda cur: failures.refuse_retry(cur, "utt_id=%s AND retry_state='requested'", (utt_id,), reason)) == 1


def commit_text_cursor(db: Db, infra_id: str, advances: Sequence[tuple[int, int]], invalid_n: int,
                       dup_skipped: int = 0, exhausted: tuple[str, int] | None = None) -> None:
    """배치 없이 커서만 전진(남은 줄이 전부 쓸 수 없는 줄·이미 읽은 줄일 때) — 그 줄들을 texts_invalid·texts_dup_skipped 로 센다.

    exhausted = (speaker_id, 전체 샤드 줄 수 합): 그 화자를 「소진」으로 표시한다(받은 텍스트를 전부 읽었는데 더 담을 줄이 없다).
    """

    def run(cur: Any) -> None:
        _ensure_planner_stats(cur, infra_id)
        _apply_cursor_advances(cur, infra_id, advances)
        cur.execute("UPDATE planner_stats SET texts_invalid=texts_invalid+%s WHERE infra_id=%s",
                    (int(invalid_n), infra_id))
        _count_reuse(cur, infra_id, dup_skipped)
        if exhausted is not None:
            spk_no = _ensure_speaker_key(cur, exhausted[0])
            cur.execute("UPDATE speaker_keys SET exh_lines=%s WHERE speaker_no=%s", (int(exhausted[1]), spk_no))

    db.call_with_retry(run)


@dataclass(frozen=True)
class SpeakerKey:
    """speaker_keys 한 행."""

    speaker_no: int
    exh_lines: int | None


def speaker_keys(db: Db) -> dict[str, SpeakerKey]:
    """speaker_id → (정수 키, 소진 표시). 화자 1만 명이라 한 번에 읽는다."""

    def run(cur: Any) -> dict[str, SpeakerKey]:
        cur.execute("SELECT speaker_id, speaker_no, exh_lines FROM speaker_keys")
        return {r["speaker_id"]: SpeakerKey(int(r["speaker_no"]), None if r["exh_lines"] is None else int(r["exh_lines"]))
                for r in cur.fetchall()}

    return db.call_with_retry(run)


def used_text_keys(db: Db, speaker_no: int, keys: Sequence[int]) -> set[int]:
    """그 화자가 이미 읽은 text_key 들(주어진 후보 중). PK 점조회 — 후보 수만큼의 인덱스 탐색."""
    if not keys:
        return set()

    def run(cur: Any) -> set[int]:
        cur.execute("SELECT text_key FROM speaker_text_used WHERE speaker_no=%s AND text_key IN (" + ",".join(["%s"] * len(keys)) + ")",
                    (speaker_no, *[int(k) for k in keys]))
        return {int(r["text_key"]) for r in cur.fetchall()}

    return db.call_with_retry(run)


def reuse_facts(db: Db, infra_id: str) -> dict[str, Any]:
    """텍스트 재사용 사실(KPI-PL-10·12·13) — text_shards(수십 행)·planner_*·speaker_keys 만 읽는다(utterances 를 훑지 않는다).

    total_lines = 줄이 있는 샤드의 줄 수 합(고유 줄 수). passes_done = 모든 샤드가 끝낸 바퀴 수(최소), passes_max = 가장 많이 돈 샤드의 바퀴 수(올림 — 읽고 있는 바퀴 포함).
    reuse_mean = 배치에 담은 줄 ÷ 고유 줄 수(= 문장당 평균 사용 횟수, 이 planner 가 센 구간). reuse_max = passes_max(상한 — 한 줄은 한 바퀴에 최대 한 번
    쓰이므로 정확한 값은 이 이하이고, 건너뛴 줄이 없으면 같다). 정확한 문장별 최대는 utterances GROUP BY text_id(전수 — 시험·감사용).
    unaccounted = 지나간 줄 − baseline − 배정 − 무효 − 건너뜀 (항상 0 — 0 이 아니면 줄이 어디에도 안 잡힌 것).
    speakers_exhausted = 소진 표시가 현재 줄 수 합과 같은 화자 수.
    """

    def run(cur: Any) -> dict[str, Any]:
        cur.execute("SELECT n_lines, cursor_line FROM text_shards WHERE infra_id=%s AND n_lines > 0", (infra_id,))
        sh = cur.fetchall()
        total = sum(int(r["n_lines"]) for r in sh)
        consumed = sum(int(r["cursor_line"]) for r in sh)
        cur.execute("SELECT cursor_baseline, texts_assigned, texts_invalid FROM planner_stats WHERE infra_id=%s", (infra_id,))
        st = cur.fetchone() or {"cursor_baseline": 0, "texts_assigned": 0, "texts_invalid": 0}
        cur.execute("SELECT texts_dup_skipped FROM planner_reuse WHERE infra_id=%s", (infra_id,))
        ru = cur.fetchone() or {"texts_dup_skipped": 0}
        cur.execute("SELECT COUNT(*) AS n FROM speaker_keys WHERE exh_lines IS NOT NULL AND exh_lines=%s", (total,))
        exh = int(cur.fetchone()["n"])
        base, asg, inv, dup = (int(st["cursor_baseline"]), int(st["texts_assigned"]), int(st["texts_invalid"]),
                               int(ru["texts_dup_skipped"]))
        return {"total_lines": total, "consumed": consumed, "baseline": base, "assigned": asg, "invalid": inv,
                "dup_skipped": dup, "unaccounted": consumed - base - asg - inv - dup,
                "passes_done": min((int(r["cursor_line"]) // int(r["n_lines"]) for r in sh), default=0),
                "passes_max": max((-(-int(r["cursor_line"]) // int(r["n_lines"])) for r in sh), default=0),
                "reuse_mean": (asg / total) if total else 0.0, "reuse_max": max(
                    (-(-int(r["cursor_line"]) // int(r["n_lines"])) for r in sh), default=0),
                "speakers_exhausted": exh}

    return db.call_with_retry(run)


def advance_shard_cursor(db: Db, shard_id: int, expected_cursor: int, new_cursor: int, exhausted: bool) -> bool:
    """낙관적 커서 전진(소비 확정). 다른 곳이 먼저 옮겼으면 False."""

    def run(cur: Any) -> bool:
        cur.execute(
            "UPDATE text_shards SET cursor_line=%s, status=%s WHERE shard_id=%s AND cursor_line=%s",
            (new_cursor, "exhausted" if exhausted else "open", shard_id, expected_cursor),
        )
        return cur.rowcount == 1

    return db.call_with_retry(run)


def open_shards(db: Db, infra_id: str) -> list[ShardRow]:
    """소비 가능한 텍스트 샤드."""

    def run(cur: Any) -> list[ShardRow]:
        cur.execute("SELECT shard_id, uri, n_lines, cursor_line FROM text_shards"
                    " WHERE infra_id=%s AND status='open' ORDER BY shard_id", (infra_id,))
        return [ShardRow(int(r["shard_id"]), r["uri"], int(r["n_lines"]), int(r["cursor_line"]))
                for r in cur.fetchall()]

    return db.call_with_retry(run)


def speaker_bin_state(db: Db, infra_id: str) -> list[SpeakerBinState]:
    """활성 화자의 agg_speaker_bin 전체(인프라)."""

    def run(cur: Any) -> list[SpeakerBinState]:
        cur.execute(
            "SELECT a.speaker_id, a.bin_id, a.pass_sec, a.cheap_pass_unqc_sec, a.planned_sec, a.synth_sec,"
            " a.synth_syllables FROM agg_speaker_bin a JOIN speakers s ON s.speaker_id=a.speaker_id"
            " WHERE a.infra_id=%s AND s.active=1 ORDER BY a.speaker_id, a.bin_id",
            (infra_id,),
        )
        return [
            SpeakerBinState(
                r["speaker_id"],
                SpeakerBinRow(int(r["bin_id"]), float(r["pass_sec"]), float(r["cheap_pass_unqc_sec"]),
                              float(r["planned_sec"])),
                float(r["synth_sec"]), int(r["synth_syllables"]),
            )
            for r in cur.fetchall()
        ]

    return db.call_with_retry(run)


def count_pending(db: Db, infra_id: str) -> int:
    """pending 배치 수(idx_claim 커버)."""

    def run(cur: Any) -> int:
        cur.execute("SELECT COUNT(*) AS n FROM batches WHERE infra_id=%s AND status='pending'", (infra_id,))
        return int(cur.fetchone()["n"])

    return db.call_with_retry(run)


def ensure_partitions(db: Db, headroom_rows: int = PARTITION_ROWS) -> list[str]:
    """next_id + headroom 이 pmax 경계를 넘으면 pmax 를 REORGANIZE 해 증설(pmax 가 비었을 때만). 추가된 이름 반환."""

    def read(cur: Any) -> tuple[int, list[tuple[str, int | None]], bool]:
        cur.execute("SELECT next_id FROM id_alloc WHERE name='utt_id'")
        nxt = int(cur.fetchone()["next_id"])
        cur.execute(
            "SELECT PARTITION_NAME AS name, PARTITION_DESCRIPTION AS descr FROM information_schema.PARTITIONS"
            " WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='utterances' ORDER BY PARTITION_ORDINAL_POSITION"
        )
        parts = [(r["name"], None if r["descr"] == "MAXVALUE" else int(r["descr"])) for r in cur.fetchall()]
        cur.execute("SELECT 1 FROM utterances PARTITION (pmax) LIMIT 1")
        empty = cur.fetchone() is None
        return nxt, parts, empty

    nxt, parts, pmax_empty = db.call_with_retry(read)
    bounded = [(n, d) for n, d in parts if d is not None]
    if not bounded or parts[-1][0] != "pmax":
        return []
    top = bounded[-1][1]
    need = nxt + headroom_rows
    if need < top or not pmax_empty:
        return []
    idx = len(bounded)
    new: list[tuple[str, int]] = []
    while top <= need:
        top += PARTITION_ROWS
        new.append((f"p{idx:03d}", top))
        idx += 1
    spec = ", ".join(f"PARTITION {n} VALUES LESS THAN ({b})" for n, b in new)
    ddl = f"ALTER TABLE utterances REORGANIZE PARTITION pmax INTO ({spec}, PARTITION pmax VALUES LESS THAN MAXVALUE)"
    db.call_with_retry(lambda cur: cur.execute(ddl))
    return [n for n, _ in new]


def refresh_agg_daily_cur(cur: Any, infra_id: str, days: Sequence[date] | None = None) -> None:
    """refresh_agg_daily 의 본체 — 호출자의 트랜잭션(cur) 안에서 실행한다(purge_trial 이 정리와 같은 트랜잭션에서 재계산)."""
    if days is None:
        cur.execute("SELECT CURDATE() AS d")
        today = cur.fetchone()["d"]
        ds = [today - timedelta(days=1), today]
    else:
        ds = list(days)
    for d in ds:
        cur.execute("DELETE FROM agg_daily WHERE day=%s AND infra_id=%s", (d, infra_id))
        cur.execute(
            "INSERT INTO agg_daily (day, infra_id, synth_sec, synth_utts, synth_fail, qc_sec, file_bytes,"
            " busy_sec, batches, refreshed_at)"
            " SELECT DATE(hour), infra_id,"
            " SUM(CASE WHEN role='synth' THEN audio_sec ELSE 0 END),"
            " SUM(CASE WHEN role='synth' THEN utt_ok ELSE 0 END),"
            " SUM(CASE WHEN role='synth' THEN utt_fail ELSE 0 END),"
            " SUM(CASE WHEN role='qc' THEN audio_sec ELSE 0 END),"
            " SUM(file_bytes), SUM(busy_sec), SUM(CASE WHEN role='synth' THEN batches ELSE 0 END), NOW()"
            " FROM agg_worker_hourly WHERE infra_id=%s AND hour >= %s AND hour < %s"
            " GROUP BY DATE(hour), infra_id",
            (infra_id, d, d + timedelta(days=1)),
        )


def refresh_agg_daily(db: Db, infra_id: str, days: Sequence[date] | None = None) -> None:
    """agg_worker_hourly → agg_daily 롤업(오늘·어제 기본, 멱등 REPLACE). 날짜는 DB 기준."""
    db.call_with_retry(lambda cur: refresh_agg_daily_cur(cur, infra_id, days))


# ---------------------------------------------------------------- 등록·설정


def get_or_create_gen_config(db: Db, tts_model: str, config_version: str, params: dict) -> int:
    """sha1(정렬 params_json) UPSERT 후 id."""
    body = json.dumps(params, sort_keys=True, ensure_ascii=False, default=str)
    sha1 = hashlib.sha1(body.encode("utf-8")).hexdigest()

    def run(cur: Any) -> int:
        cur.execute(
            "INSERT INTO gen_configs (sha1, tts_model, config_version, params_json) VALUES (%s, %s, %s, %s)"
            " ON DUPLICATE KEY UPDATE gen_config_id=LAST_INSERT_ID(gen_config_id)",
            (sha1, tts_model, config_version, body),
        )
        return int(cur.lastrowid)

    return db.call_with_retry(run)


def _read_ref_file(path: str | None) -> SpeakerAudio:
    """ref_audio_path 의 파일 → SpeakerAudio (audio 를 따로 안 줬을 때의 입력). Raises: ValueError."""
    if not path:
        raise ValueError("참조 음성 바이트도 경로도 없다")
    try:
        data = open(path, "rb").read()  # noqa: SIM115 - 한 번 읽고 끝
    except OSError as e:
        raise ValueError(f"참조 음성 읽기 실패: {e}") from e
    return make_speaker_audio(data, os.path.splitext(path)[1].lstrip(".") or "flac")


def _j(obj: dict | None) -> str | None:
    return None if obj is None else json.dumps(obj, ensure_ascii=False, default=str)


LIVE_BATCH_STATUS = ("synth_running", "qc_running")   # 점유 중 — 작업자가 이 배치의 참조 음성을 쥐고 있다


def register_speaker(db: Db, infra_id: str, ref: SpeakerRef, bins: Sequence[LengthBin],
                     ref_duration_sec: float | None = None, audio: SpeakerAudio | None = None,
                     info: SpeakerInfo | None = None, replace_audio: bool = False, allow_in_use: bool = False) -> str:
    """speakers(참조 음성 BLOB 이 정본) + agg_speaker_bin(구간별 0 행). 결과 문자열만 돌려준다(이전 sha256 은 `register_speaker_detail`).

    audio 를 안 주면 ref.ref_audio_bytes, 그것도 없으면 ref.ref_audio_path 의 파일을 읽는다(ValueError).
    반환: 'inserted' | 'exists'(같은 sha256 — 건너뜀) | 'conflict'(다른 인프라 전속) | 'mismatch'(같은 화자인데 sha256 이
    다르다 — 거부) | 'replaced'(replace_audio=True 로 교체) | 'in_use'(replace_audio 인데 이미 점유·합성된 배치가 있어 거부 —
    화자 목소리가 도중에 바뀌면 안 된다).
    `allow_in_use=True`(replace_audio 와 함께만 — 아니면 ValueError)는 **그 화자 하나**에 한해 in_use 거부를 건너뛴다(같은 화자
    녹음에서 자른 참조로 바꾸는 경우 — 기존 합성음은 그대로 둔다). 호출자가 명시한 화자에만 준다. 추가 반환: 'replaced_in_use'
    (합성 기록이 있는데 allow_in_use 로 교체함) | 'busy'(점유 중 배치 synth_running·qc_running 이 있어 교체 안 함) |
    'missing'(없는 화자 — allow_in_use 는 교체 전용이라 새로 만들지 않는다). 합성 기록이 없으면 allow_in_use 여도 'replaced'.
    """
    return register_speaker_detail(db, infra_id, ref, bins, ref_duration_sec, audio, info, replace_audio, allow_in_use)[0]


def register_speaker_detail(db: Db, infra_id: str, ref: SpeakerRef, bins: Sequence[LengthBin],
                            ref_duration_sec: float | None = None, audio: SpeakerAudio | None = None,
                            info: SpeakerInfo | None = None, replace_audio: bool = False,
                            allow_in_use: bool = False) -> tuple[str, str | None]:
    """`register_speaker` + 행을 잠근 시점의 이전 sha256((결과, 이전 sha256) — 새로 넣었거나 없는 화자면 None). 감사용."""
    if allow_in_use and not replace_audio:
        raise ValueError("allow_in_use 는 replace_audio=True 와 함께만 쓴다")
    if audio is None:
        audio = make_speaker_audio(ref.ref_audio_bytes, ref.ref_audio_format or "flac") \
            if ref.ref_audio_bytes else _read_ref_file(ref.ref_audio_path)
    info = info or SpeakerInfo()

    def cols() -> tuple:
        return (ref.ref_audio_path, audio.data, audio.sha256, audio.fmt, audio.sample_rate, ref.ref_text,
                ref_duration_sec, info.platform, info.gender_est,
                None if info.phone_like is None else int(info.phone_like), info.dnsmos_ovrl, _j(info.source_ref),
                info.select_batch, _j(info.meta))

    def run(cur: Any) -> tuple[str, str | None]:
        cur.execute("SELECT infra_id, ref_audio_sha256 FROM speakers WHERE speaker_id=%s FOR UPDATE", (ref.speaker_id,))
        r = cur.fetchone()
        if r is None and allow_in_use:
            return "missing", None
        if r is not None:
            old = r["ref_audio_sha256"]
            if r["infra_id"] != infra_id:
                return "conflict", old
            if old == audio.sha256:
                return "exists", old
            if not replace_audio:
                return "mismatch", old
            cur.execute("SELECT DISTINCT status FROM batches WHERE speaker_id=%s AND status <> 'pending'",
                        (ref.speaker_id,))
            used = {str(x["status"]) for x in cur.fetchall()}
            if used and not allow_in_use:
                return "in_use", old
            if used & set(LIVE_BATCH_STATUS):   # 진행 중 배치가 목소리를 중간에 바꾸지 않게 — 그 배치가 끝난 뒤에 다시
                return "busy", old
            cur.execute(
                "UPDATE speakers SET ref_audio_path=%s, ref_audio_blob=%s, ref_audio_sha256=%s, ref_audio_format=%s,"
                " ref_sample_rate=%s, ref_text=%s, ref_duration_sec=%s, platform=%s, gender_est=%s, phone_like=%s,"
                " dnsmos_ovrl=%s, source_ref=%s, select_batch=%s, meta=%s WHERE speaker_id=%s",
                (*cols(), ref.speaker_id),
            )
            return ("replaced_in_use" if used else "replaced"), old
        cur.execute(
            "INSERT INTO speakers (ref_audio_path, ref_audio_blob, ref_audio_sha256, ref_audio_format, ref_sample_rate,"
            " ref_text, ref_duration_sec, platform, gender_est, phone_like, dnsmos_ovrl, source_ref, select_batch, meta,"
            " speaker_id, infra_id) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
            (*cols(), ref.speaker_id, infra_id),
        )
        cur.executemany(
            "INSERT IGNORE INTO agg_speaker_bin (speaker_id, bin_id, infra_id) VALUES (%s, %s, %s)",
            [(ref.speaker_id, b.id, infra_id) for b in bins],
        )
        return "inserted", None

    return db.call_with_retry(run)


def register_text_shard(db: Db, infra_id: str, uri: str, n_lines: int, source_id: str | None = None) -> str:
    """text_shards 1행. 'inserted' | 'exists'(다른 인프라 포함 — 이미 있는 행의 source_id 는 바꾸지 않는다)."""
    h = hashlib.sha1(uri.encode("utf-8")).hexdigest()

    def run(cur: Any) -> str:
        cur.execute(
            "INSERT IGNORE INTO text_shards (infra_id, uri, uri_hash, n_lines, status, source_id) VALUES (%s, %s, %s, %s, %s, %s)",
            (infra_id, uri, h, n_lines, "open" if n_lines > 0 else "exhausted", source_id),
        )
        return "inserted" if cur.rowcount == 1 else "exists"

    return db.call_with_retry(run)


# ---------------------------------------------------------------- workers


def upsert_worker(db: Db, w: WorkerInfo) -> None:
    """workers 행 생성·재기동 시 초기화."""

    def run(cur: Any) -> None:
        cur.execute(
            "INSERT INTO workers (worker_id, infra_id, role, node, gpu_index, proc_index, slurm_job_id, pid, state,"
            " current_batch_id, started_at, last_heartbeat, last_progress_at, tts_model, config_version, stop_reason)"
            " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'starting', NULL, NOW(), NOW(), NULL, %s, %s, NULL)"
            " ON DUPLICATE KEY UPDATE infra_id=VALUES(infra_id), role=VALUES(role), node=VALUES(node),"
            " gpu_index=VALUES(gpu_index), proc_index=VALUES(proc_index), slurm_job_id=VALUES(slurm_job_id),"
            " pid=VALUES(pid), state='starting', current_batch_id=NULL, started_at=NOW(), last_heartbeat=NOW(),"
            " last_progress_at=NULL, tts_model=VALUES(tts_model), config_version=VALUES(config_version),"
            " stop_reason=NULL",
            (w.worker_id, w.infra_id, w.role, w.node, w.gpu_index, w.proc_index, w.slurm_job_id, w.pid,
             w.tts_model, w.config_version),
        )

    db.call_with_retry(run)


def worker_heartbeat(db: Db, worker_id: str) -> None:
    """생존 타이머."""
    db.call_with_retry(lambda cur: cur.execute("UPDATE workers SET last_heartbeat=NOW() WHERE worker_id=%s",
                                               (worker_id,)))


def worker_state(db: Db, worker_id: str, state: str, current_batch_id: int | None = None,
                 stop_reason: str | None = None, progress: bool = False) -> None:
    """상태 전이(+진행 신호)."""
    sql = ("UPDATE workers SET state=%s, current_batch_id=%s, stop_reason=%s, last_heartbeat=NOW()"
           + (", last_progress_at=NOW()" if progress else "") + " WHERE worker_id=%s")
    db.call_with_retry(lambda cur: cur.execute(sql, (state, current_batch_id, stop_reason, worker_id)))
