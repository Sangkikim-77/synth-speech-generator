'실패한 소리 채택 엔진'

from __future__ import annotations

import json
import logging
import os
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, TextIO

import numpy as np
import soundfile as sf

from lib import repo, storage
from lib.audio import AudioMetrics, measure
from lib.config import AppConfig, DbCreds, ProvisionalThresholds
from lib.db import Db
from lib.errors import DBUnavailable, StorageError
from lib.failures import (
    ACCEPT_MONITOR_REASON,
    ACCEPT_MONITOR_WHO,
    ACCEPT_PREFIX,
    ACCEPT_REQUESTED,
    ACCEPTABLE_STATES,
    ORIGIN_SEP,
    accept_row_reason,
    is_accepted,
    revert_accept_request,
)
from lib.repo import f32
from lib.scoring import hit_token_limit, reject_reason, syl_per_sec
from scripts.mark_bad_audio import BATCH_COLS, UTT_COLS, _cheap_ok, _close
from scripts.purge_trial import hour_of, inspect_file, ledger_mismatches, make_readonly_db

log = logging.getLogger("accept_failed_audio")

LOCK = "accept_failed_audio:{infra}"   # advisory lock — CLI(--confirm)는 계획 전에 잡아 끝날 때까지, planner 는 요청을 처리하는 동안 쥔다(두 실행이 겹치지 않게)
LOG_PATH = Path(__file__).resolve().parents[2] / "output" / "accept_failed_audio.log"   # 판단 기록(gitignore 영역, 추가만) — CLI·planner 가 같은 파일에 쓴다
KST = timezone(timedelta(hours=9))
SMALLINT_MAX, MEDIUMINT_MAX = 32767, 8388607
CLI_STATES = (*ACCEPTABLE_STATES, ACCEPT_REQUESTED)   # CLI 가 채택할 수 있는 실패 행 상태 — 모니터 요청 조건의 상태 + 아직 처리 안 된 모니터 요청
PLANNER_STATES = (ACCEPT_REQUESTED,)                 # planner 는 모니터가 요청한 행만 처리한다


class AcceptAbort(RuntimeError):
    """잠근 뒤 조건이 깨졌거나 적용 결과가 맞지 않아 그 발화를 중단(DB 롤백 — 함수 안에서 던지므로 커밋되지 않았다).

    after_move: 파일 단계(정식 위치로 옮김 또는 이미 정식 위치 확인)를 지난 뒤인가 — 그 뒤의 중단은 예상 밖이라 거기서 멈춘다(exit 5). 앞이면 그 발화만 건너뛴다.
    어느 쪽이든 호출 측은 파일을 보관 위치로 되돌린다(`move_back` — 보관 자리가 비고 정식 위치에 있을 때만).
    """

    def __init__(self, msg: str, after_move: bool = False) -> None:
        """msg: 사유, after_move: 파일 단계 뒤의 중단인가."""
        super().__init__(msg)
        self.after_move = after_move


# ---------------------------------------------------------------- 자료형


@dataclass
class Measured:
    """파일에서 다시 잰 값(작업자 `_result` 의 성공 경로와 같은 계산)."""

    file_bytes: int
    sample_rate: int
    m: AudioMetrics
    hit: bool
    sps: float
    cheap_ok: bool
    rule_now: str | None     # 다시 잰 값으로 거부 규칙을 돌린 결과(None = 이제 통과) — 판단 기록용

    def judged(self, est: float, token_cap: int | None, n_tokens: int | None) -> dict[str, Any]:
        """판단 기록·출력용 판정 수치."""
        d = self.m.duration_sec
        return {"duration_sec": round(d, 3), "est_sec": round(est, 3), "ratio": round(d / est, 3) if est > 0 else None,
                "peak_dbfs": round(self.m.peak_dbfs, 2), "lead_sil_ms": self.m.lead_sil_ms, "trail_sil_ms": self.m.trail_sil_ms,
                "hit_token_limit": self.hit, "token_cap": token_cap, "n_tokens": n_tokens, "lufs": None if self.m.lufs is None else round(self.m.lufs, 2),
                "file_bytes": self.file_bytes}


@dataclass
class Target:
    """채택할 발화 하나(계획 시점 판정 + 측정)."""

    utt_id: int
    batch_id: int
    speaker_id: str
    text_id: str
    utt_bin: int                 # 발화의 구간(synth_* 적립)
    batch_bin: int               # 배치 적립 구간(file_bytes·cheap)
    n_syllables: int
    est: float
    token_cap: int | None
    n_tokens: int | None
    error: str                   # 원래 에러(실패 행 error 전체)
    error_kind: str
    retry_state: str
    requested_by: str | None
    audio_path: str              # 보관 경로(storage_root 상대)
    final_rel: str               # 정식 위치(storage_root 상대) = utterances.filepath
    worker_id: str
    hour: datetime               # agg_worker_hourly 키(배치 확정 시각의 시)
    file_at: str                 # archive | final(이전 실행이 이미 옮김)
    measured: Measured

    def sb_delta(self) -> dict[tuple[str, int], dict[str, float]]:
        """agg_speaker_bin 에 더할 양(키별) — 작업자 commit_synth 의 귀속 그대로."""
        dur = f32(self.measured.m.duration_sec)
        out: dict[tuple[str, int], dict[str, float]] = {}

        def slot(k: tuple[str, int]) -> dict[str, float]:
            return out.setdefault(k, {"synth_sec": 0.0, "synth_utts": 0, "synth_syllables": 0, "file_bytes": 0, "cheap_pass_unqc_sec": 0.0})

        u = slot((self.speaker_id, self.utt_bin))
        u["synth_sec"] += dur
        u["synth_utts"] += 1
        u["synth_syllables"] += self.n_syllables
        b = slot((self.speaker_id, self.batch_bin))
        b["file_bytes"] += self.measured.file_bytes
        b["cheap_pass_unqc_sec"] += dur if self.measured.cheap_ok else 0.0
        return out

    @property
    def sb_keys(self) -> set[tuple[str, int]]:
        """건드리는 agg_speaker_bin 키."""
        return {(self.speaker_id, self.utt_bin), (self.speaker_id, self.batch_bin)}


@dataclass
class Plan:
    """처리 계획 — build_plan 이 읽기 전용 스냅샷에서 만든다."""

    infra_id: str
    storage_root: str
    audio_subdir: str
    requested: list[int]
    targets: list[Target] = field(default_factory=list)
    skipped: Counter = field(default_factory=Counter)
    skip_examples: dict[str, list[int]] = field(default_factory=dict)
    skip_of: dict[int, str] = field(default_factory=dict)
    restore: list[tuple[int, str, str]] = field(default_factory=list)   # (utt_id, 보관 경로, 정식 위치) — 정식 위치로 옮겼는데 채택되지 않은 파일
    orphans: list[int] = field(default_factory=list)   # 실패 발화인데 정식 위치에 파일이 있고 되돌릴 수도 없다(실패 행이 보관 경로를 안 가리킴) — 출력만, 사람 확인
    blockers: list[str] = field(default_factory=list)
    states: tuple[str, ...] = CLI_STATES   # 채택할 수 있는 실패 행 상태(CLI: none·failed_again·accept_requested · planner: accept_requested 만) — 판정·적용 UPDATE 가 같이 쓴다
    blocked_of: dict[int, str] = field(default_factory=dict)   # 발화별 거부 사유(blockers 의 「utt N: 」 뒤 — planner 가 그 행만 되돌릴 때 쓴다. CLI 는 blockers 로 전체를 멈춘다)

    def block(self, utt_id: int, reason: str) -> None:
        """발화 하나의 거부 사유(위험 경로·남의 보관 경로) — blockers 에 「utt N: 사유」 로, blocked_of 에 사유만."""
        self.blockers.append(f"utt {utt_id}: {reason}")
        self.blocked_of[utt_id] = reason

    def skip(self, reason: str, utt_id: int) -> None:
        """건너뜀 기록(사유별 건수 + 예시)."""
        self.skipped[reason] += 1
        ex = self.skip_examples.setdefault(reason, [])
        if len(ex) < 5:
            ex.append(utt_id)
        self.skip_of[utt_id] = reason

    @property
    def empty(self) -> bool:
        """할 일이 없다(멱등 — 두 번째 실행)."""
        return not self.targets and not self.restore

    def sb_delta(self) -> dict[tuple[str, int], dict[str, float]]:
        """전체 agg_speaker_bin 증가량."""
        out: dict[tuple[str, int], dict[str, float]] = {}
        for t in self.targets:
            for k, d in t.sb_delta().items():
                acc = out.setdefault(k, dict.fromkeys(d, 0))
                for c, v in d.items():
                    acc[c] += v
        return out

    @property
    def sb_keys(self) -> list[tuple[str, int]]:
        """건드리는 agg_speaker_bin 키 전부."""
        return sorted({k for t in self.targets for k in t.sb_keys})

    def hourly_keys(self) -> list[tuple[datetime, str]]:
        """건드리는 agg_worker_hourly 키."""
        return sorted({(t.hour, t.worker_id) for t in self.targets})


# ---------------------------------------------------------------- 판정 (계획·적용이 같이 쓴다)


UTT_SEL = ("SELECT utt_id, batch_id, infra_id, speaker_id, bin_id, text_id, n_syllables, CAST(est_sec AS DOUBLE) AS est, status, filepath,"
           " token_cap, n_tokens, hit_token_limit FROM utterances WHERE utt_id=%s")
FAIL_SEL = ("SELECT utt_id, infra_id, speaker_id, text_id, error, error_kind, retry_state, retry_utt_id, audio_path, requested_by"
            " FROM utt_failures WHERE utt_id=%s")


@dataclass
class State:
    """판정에 쓰는 DB 상태 한 벌(발화·실패 행·배치·배치 발화·같은 문장의 실패 행)."""

    u: dict | None
    f: dict | None = None
    b: dict | None = None
    utts: list[dict] = field(default_factory=list)
    chain: list[dict] = field(default_factory=list)


def read_state(cur: Any, utt_id: int, lock: bool) -> State:
    """lock=True 면 배치 → 발화 → 실패 행 순서로 FOR UPDATE(작업자 확정과 같은 앞부분 순서). 배치 발화·같은 문장 실패 행은 잠그지 않고 읽는다."""
    fu = " FOR UPDATE" if lock else ""
    cur.execute(UTT_SEL, (utt_id,))
    u = cur.fetchone()
    if u is None:
        return State(None)
    cur.execute(f"SELECT {BATCH_COLS} FROM batches WHERE batch_id=%s{fu}", (u["batch_id"],))
    b = cur.fetchone()
    if lock:
        cur.execute(UTT_SEL + fu, (utt_id,))
        u = cur.fetchone()
    cur.execute(FAIL_SEL + fu, (utt_id,))
    f = cur.fetchone()
    utts: list[dict] = []
    if b is not None:
        cur.execute(f"SELECT {UTT_COLS} FROM utterances WHERE utt_id BETWEEN %s AND %s AND batch_id=%s ORDER BY utt_id",
                    (b["first_utt_id"], b["last_utt_id"], b["batch_id"]))
        utts = list(cur.fetchall())
    cur.execute("SELECT f.utt_id, f.retry_state, f.retry_utt_id, r.status AS rstatus FROM utt_failures f LEFT JOIN utterances r ON r.utt_id=f.retry_utt_id"
                " WHERE f.speaker_id=%s AND f.text_id=%s", (u["speaker_id"], u["text_id"]))
    return State(u, f, b, utts, list(cur.fetchall()))


def already_accepted(st: State, final_rel: str | None) -> bool:
    """이 발화가 이미 채택됐는가(멱등) — 실패 행이 채택 표시이고 발화가 그 정식 위치로 synthesized."""
    return (st.u is not None and st.f is not None and is_accepted(st.f["error"], st.f["retry_state"])
            and st.u["status"] == "synthesized" and (final_rel is None or st.u["filepath"] == final_rel))


def judge_db(st: State, infra_id: str, th: ProvisionalThresholds, states: Sequence[str] = CLI_STATES) -> str | None:
    """DB 조건(파일 제외). 맞으면 None, 아니면 건너뜀 사유. 실패 행 단위 조건(분류·상태·재시도 발화·보관 경로·채택 표시)은 `failures.accept_row_reason`(정본 — 모니터 요청 조건 `ACCEPTABLE_SQL` 과 같은 상수)."""
    u, f, b = st.u, st.f, st.b
    if u is None or u["infra_id"] != infra_id:
        return "발화 없음(또는 다른 인프라)"
    if f is not None and is_accepted(f["error"], f["retry_state"]):
        return "이미 채택됨"
    if u["status"] != "failed":
        return f"발화 상태 {u['status']}(실패가 아님)"
    if f is None:
        return "실패 행(utt_failures) 없음"
    why = accept_row_reason(f, states)
    if why is not None:
        return why
    others = [c for c in st.chain if int(c["utt_id"]) != int(u["utt_id"])
              and (c["retry_state"] in ("requested", "queued", "done") or (c["retry_utt_id"] is not None and int(c["retry_utt_id"]) != int(u["utt_id"])
                                                                         and c["rstatus"] == "synthesized"))]
    if others:
        return "같은 문장의 다른 재시도가 열려 있거나 성공함((화자, text_id) 중복 0)"
    if b is None:
        return "배치 행 없음"
    if b["status"] != "synthesized":
        return f"배치 상태 {b['status']}"
    if b["synth_done_at"] is None or not b["worker_id"]:
        return "배치 확정 시각·작업자 없음(시간 집계 키를 알 수 없다)"
    if u["token_cap"] is None:
        return "token_cap 없음(상한 도달을 판정할 수 없다)"
    return batch_check(b, st.utts, th)


def batch_check(b: dict, utts: Sequence[dict], th: ProvisionalThresholds) -> str | None:
    """배치 합계 == 그 발화들로 다시 낸 값(`mark_bad_audio.make_fix` 와 같은 대조 — 다르면 정확히 올릴 수 없다). 맞으면 None."""
    ok = [x for x in utts if x["status"] == "synthesized"]
    n_failed = sum(1 for x in utts if x["status"] == "failed")
    if len(utts) != int(b["n_utts"]) or len(ok) != int(b["n_ok"] or 0) or n_failed != int(b["n_failed"] or 0):
        return "배치 발화 수가 n_ok·n_failed 와 안 맞음"
    if b["threshold_version"] is not None and int(b["threshold_version"]) != th.version:
        return f"싼 점수 판정 판(threshold_version {b['threshold_version']} ≠ config {th.version})"
    cheap = [_cheap_ok(x, th) for x in ok]
    if any(v is None for v in cheap):
        return "성공 발화의 측정값이 비어 싼 점수를 다시 낼 수 없음"
    if not _close(f32(float(sum(f32(float(x["dur"])) for x in ok))), float(b["audio_sec"] or 0.0)):
        return "배치 audio_sec ≠ 성공 발화 길이 합"
    if sum(int(x["file_bytes"] or 0) for x in ok) != int(b["file_bytes"] or 0):
        return "배치 file_bytes ≠ 성공 발화 파일 크기 합"
    if not _close(f32(float(sum(f32(float(x["dur"])) for x, c in zip(ok, cheap, strict=True) if c))), float(b["cheap_pass_sec"] or 0.0)):
        return "배치 cheap_pass_sec ≠ 저장 측정값으로 다시 낸 싼 점수 합"
    return None


def new_batch_totals(utts: Sequence[dict], th: ProvisionalThresholds, t: Target) -> dict[str, Any]:
    """t 를 성공으로 넣은 배치 합계 — 작업자처럼 성공 발화를 utt_id 순으로 f32(dur) 더한다(batch_check 를 통과한 상태에서 부른다)."""
    ok = [(int(x["utt_id"]), f32(float(x["dur"])), int(x["file_bytes"] or 0), bool(_cheap_ok(x, th))) for x in utts if x["status"] == "synthesized"]
    ok.append((t.utt_id, f32(t.measured.m.duration_sec), t.measured.file_bytes, t.measured.cheap_ok))
    ok.sort()
    return {"n_ok": len(ok), "n_failed": sum(1 for x in utts if x["status"] == "failed") - 1,
            "audio_sec": float(sum(d for _u, d, _b, _c in ok)), "file_bytes": sum(b for _u, _d, b, _c in ok),
            "cheap_pass_sec": float(sum(d for _u, d, _b, c in ok if c))}


# ---------------------------------------------------------------- 파일


def file_states(root_real: str, audio_path: str, final_rel: str) -> tuple[str, str, str]:
    """(보관 소리 상태, 정식 위치 상태, 거부 사유) — 상태는 ok·missing·refused(`purge_trial.inspect_file`). 보관 경로는 `storage.failed_abspath`(형식·링크)도 본다."""
    try:
        storage.failed_abspath(root_real, audio_path)
    except StorageError as e:
        return "refused", "", f"보관 경로 거부: {e}"
    a, fin = inspect_file(root_real, audio_path), inspect_file(root_real, final_rel)
    if a.status == "refused":
        return "refused", fin.status, f"보관 경로 거부: {a.reason}"
    if fin.status == "refused":
        return a.status, "refused", f"정식 위치 거부: {fin.reason}"
    return a.status, fin.status, ""


def measure_file(path: str, u: dict, cfg: AppConfig) -> Measured | str:
    """파일을 읽어 작업자와 같은 계산으로 잰다. 쓸 수 없으면 사유 문자열."""
    try:
        audio, sr = sf.read(path, dtype="float32", always_2d=False)
    except (OSError, RuntimeError) as e:   # sf.LibsndfileError 는 RuntimeError 의 하위
        return f"소리 파일을 읽을 수 없음({type(e).__name__})"
    if np.asarray(audio).ndim != 1:
        return "모노가 아님"
    if sr != cfg.tts.sample_rate:
        return f"샘플레이트 {sr} ≠ {cfg.tts.sample_rate}"
    if len(audio) == 0:
        return "빈 소리"
    m = measure(audio, sr, cfg.audio)
    if max(m.lead_sil_ms, m.trail_sil_ms) > SMALLINT_MAX or m.max_mid_sil_ms > MEDIUMINT_MAX:
        return "측정값이 열 범위를 넘음(무음이 너무 길다)"
    hit = hit_token_limit(None if u["n_tokens"] is None else int(u["n_tokens"]), m.duration_sec, int(u["token_cap"]), cfg.tts.codec_frame_rate_hz)
    sps = syl_per_sec(int(u["n_syllables"]), m.duration_sec)
    # 싼 점수는 저장될 형(FLOAT → f32, ms 는 정수)으로 판정한다 — 나중에 저장값으로 다시 낸 답(mark_bad_audio._cheap_ok)과 같게
    cheap = _cheap_ok({"sps": f32(sps), "hit_token_limit": int(hit), "lead_sil_ms": m.lead_sil_ms, "trail_sil_ms": m.trail_sil_ms,
                       "mid": f32(m.mid_sil_ratio), "max_mid_sil_ms": m.max_mid_sil_ms, "clip": f32(m.clip_ratio)}, cfg.thresholds.provisional)
    rule = reject_reason(m.duration_sec, float(u["est"]), m.peak_dbfs, m.lead_sil_ms, m.trail_sil_ms, hit, cfg.synth_worker.audio_reject)
    return Measured(os.path.getsize(path), int(sr), m, bool(hit), sps, bool(cheap), rule)


# ---------------------------------------------------------------- 계획 (읽기 전용)


def build_plan(cur: Any, cfg: AppConfig, utt_ids: Sequence[int], states: Sequence[str] = CLI_STATES, ledger: bool = True) -> Plan:
    """읽기만 한다(cur = 읽기 전용 스냅샷 트랜잭션). 조건 판정 → 파일 검사·측정 → 사전 원장 대조.

    states: 채택할 수 있는 실패 행 상태(`Plan.states`). ledger=False 면 사전 원장 대조를 하지 않는다(planner 가 대상을 추린 뒤 직접 한 번 한다 — `plan_requests`).
    """
    infra, root = cfg.infra.infra_id, cfg.infra.storage_root
    plan = Plan(infra, root, cfg.infra.audio_subdir, list(utt_ids), states=tuple(states))
    root_real = os.path.realpath(root)
    th = cfg.thresholds.provisional
    for uid in sorted(set(utt_ids)):
        st = read_state(cur, uid, lock=False)
        final_rel = None if st.u is None else storage.utt_relpath(st.u["speaker_id"], st.u["batch_id"], uid, plan.audio_subdir)
        why = judge_db(st, infra, th, plan.states)
        if why is None:
            assert st.u is not None and st.f is not None and st.b is not None and final_rel is not None
            want = storage.failed_relpath(st.u["speaker_id"], st.u["batch_id"], uid)
            if st.f["audio_path"] != want:
                plan.block(uid, f"audio_path {st.f['audio_path']!r} 가 그 발화의 보관 경로({want})가 아니다")
                continue
            a, fin, bad = file_states(root_real, want, final_rel)
            if bad:
                plan.block(uid, bad)
                continue
            if a == "ok" and fin == "ok":
                plan.skip("정식 위치에 이미 파일이 있음(덮어쓰지 않는다)", uid)
                continue
            if a == "missing" and fin == "missing":
                plan.skip("보관 소리 파일 없음", uid)
                continue
            where = "archive" if a == "ok" else "final"
            got = measure_file(os.path.join(root_real, want if where == "archive" else final_rel), st.u, cfg)
            if isinstance(got, str):
                plan.skip(got, uid)
                continue
            u, f, b = st.u, st.f, st.b
            plan.targets.append(Target(uid, int(u["batch_id"]), u["speaker_id"], u["text_id"], int(u["bin_id"]), int(b["bin_id"]), int(u["n_syllables"]),
                                       float(u["est"]), u["token_cap"], u["n_tokens"], f["error"] or "", f["error_kind"], f["retry_state"],
                                       f["requested_by"], want, final_rel, b["worker_id"], hour_of(b["synth_done_at"]), where, got))
            continue
        plan.skip(why, uid)
        # 되돌림: 채택되지 않은 실패 발화인데 보관 소리는 없고 정식 위치에 있다 = 이전 실행이 옮긴 뒤 DB 를 못 바꿨고 그 사이 조건이 깨졌다
        if why != "이미 채택됨" and st.u is not None and st.f is not None and st.u["status"] == "failed" and final_rel is not None \
                and storage.is_failed_relpath(st.f["audio_path"]) and st.f["audio_path"] == storage.failed_relpath(st.u["speaker_id"], st.u["batch_id"], uid):
            a, fin, bad = file_states(root_real, st.f["audio_path"], final_rel)
            if bad:
                plan.block(uid, bad)
            elif a == "missing" and fin == "ok":
                plan.restore.append((uid, st.f["audio_path"], final_rel))
        elif why != "이미 채택됨" and st.u is not None and st.u["status"] == "failed" and final_rel is not None \
                and inspect_file(root_real, final_rel).status == "ok":
            plan.orphans.append(uid)
    if ledger and plan.targets and not plan.blockers:
        bad = ledger_mismatches(cur, infra, plan.sb_keys, plan.hourly_keys())
        plan.blockers += [f"사전 원장 대조: {m}" for m in bad[:20]]
    return plan


def run_plan(creds: DbCreds, cfg: AppConfig, utt_ids: Sequence[int], states: Sequence[str] = CLI_STATES) -> Plan:
    """읽기 전용 세션·단일 스냅샷 트랜잭션으로 계획을 만든다."""
    ro = make_readonly_db(creds, cfg.db.retry_max_sec)
    try:
        return ro.call_with_retry(lambda cur: build_plan(cur, cfg, utt_ids, states))
    finally:
        ro.close()


# ---------------------------------------------------------------- 적용


def move_to_final(root_real: str, audio_path: str, final_rel: str) -> bool:
    """보관 소리 → 정식 위치(같은 파일시스템 os.replace). 옮겼으면 True, 이미 정식 위치(보관 없음·정식 있음)면 False. 그 밖은 StorageError."""
    a, fin, bad = file_states(root_real, audio_path, final_rel)
    if bad:
        raise StorageError(bad)
    if a == "missing" and fin == "ok":
        return False
    if a != "ok" or fin != "missing":
        raise StorageError(f"옮길 수 없는 상태(보관 {a}, 정식 위치 {fin})")
    dst = Path(root_real) / final_rel
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if os.path.realpath(dst.parent) != str(dst.parent):
            raise StorageError(f"정식 위치 폴더가 심볼릭 링크를 지난다: {dst.parent}")
        os.replace(Path(root_real) / audio_path, dst)
    except OSError as e:
        raise StorageError(f"정식 위치로 이동 실패 {audio_path} -> {final_rel}: {e}") from e
    return True


def move_back(root_real: str, audio_path: str, final_rel: str) -> bool:
    """정식 위치 → 보관 소리(되돌림). 되돌렸으면 True. 보관 자리에 이미 파일이 있거나 정식 위치에 없으면 아무것도 안 하고 False."""
    a, fin, bad = file_states(root_real, audio_path, final_rel)
    if bad or a != "missing" or fin != "ok":
        if bad:
            log.error("되돌림 거부 %s: %s", final_rel, bad)
        return False
    try:
        os.replace(Path(root_real) / final_rel, Path(root_real) / audio_path)
    except OSError as e:
        log.error("되돌림 실패 %s -> %s: %s", final_rel, audio_path, e)
        return False
    return True


def apply_one(cur: Any, plan: Plan, t: Target, th: ProvisionalThresholds, reason: str, who: str) -> dict[str, Any]:
    """한 발화 한 트랜잭션: 잠금 → 조건 재확인 → 파일 이동 → 발화·실패 행·배치 → agg_worker_hourly → agg_daily → agg_speaker_bin. 어긋나면 AcceptAbort(호출 측 ROLLBACK)."""
    st = read_state(cur, t.utt_id, lock=True)
    if already_accepted(st, t.final_rel):
        return {"already": True, "moved": False}
    why = judge_db(st, plan.infra_id, th, plan.states)
    if why is not None:
        raise AcceptAbort(f"계획 이후 상태가 바뀜: {why}")
    assert st.u is not None and st.f is not None and st.b is not None
    if (st.f["audio_path"], int(st.b["bin_id"]), int(st.u["bin_id"]), st.b["worker_id"], hour_of(st.b["synth_done_at"])) != \
            (t.audio_path, t.batch_bin, t.utt_bin, t.worker_id, t.hour):
        raise AcceptAbort("계획 이후 보관 경로·구간·확정 기록이 바뀜")
    root_real = os.path.realpath(plan.storage_root)
    try:
        moved = move_to_final(root_real, t.audio_path, t.final_rel)
    except StorageError as e:
        raise AcceptAbort(str(e)) from e
    size = os.path.getsize(Path(root_real) / t.final_rel)
    if size != t.measured.file_bytes:
        raise AcceptAbort(f"파일 크기가 계획 때와 다름({size} ≠ {t.measured.file_bytes})", after_move=True)
    m = t.measured.m
    cur.execute("UPDATE utterances SET status='synthesized', filepath=%s, file_bytes=%s, duration_sec=%s, sample_rate=%s, hit_token_limit=%s,"
                " syl_per_sec=%s, lead_sil_ms=%s, trail_sil_ms=%s, mid_sil_ratio=%s, max_mid_sil_ms=%s, lufs=%s, peak_dbfs=%s, clip_ratio=%s, error=NULL"
                " WHERE utt_id=%s AND status='failed'",
                (t.final_rel, size, m.duration_sec, t.measured.sample_rate, int(t.measured.hit), t.measured.sps, m.lead_sil_ms, m.trail_sil_ms,
                 m.mid_sil_ratio, m.max_mid_sil_ms, m.lufs, m.peak_dbfs, m.clip_ratio, t.utt_id))
    if cur.rowcount != 1:
        raise AcceptAbort(f"utterances 갱신 {cur.rowcount}행 ≠ 1", after_move=True)
    cur.execute("UPDATE utt_failures SET retry_state='done', retry_utt_id=utt_id, audio_path=NULL, requested_at=NOW(), requested_by=%s,"
                " error=LEFT(CONCAT(%s, %s, %s, SUBSTRING_INDEX(COALESCE(error, ''), %s, -1)), 512)"
                f" WHERE utt_id=%s AND retry_state IN ({','.join(['%s'] * len(plan.states))}) AND retry_utt_id IS NULL AND audio_path=%s",
                (who[:64], ACCEPT_PREFIX, reason, ORIGIN_SEP, ORIGIN_SEP, t.utt_id, *plan.states, t.audio_path))
    if cur.rowcount != 1:
        raise AcceptAbort(f"utt_failures 갱신 {cur.rowcount}행 ≠ 1", after_move=True)
    nb = new_batch_totals(st.utts, th, t)
    cur.execute("UPDATE batches SET n_ok=%s, n_failed=%s, audio_sec=%s, file_bytes=%s, cheap_pass_sec=%s WHERE batch_id=%s AND status='synthesized'",
                (nb["n_ok"], nb["n_failed"], nb["audio_sec"], nb["file_bytes"], nb["cheap_pass_sec"], t.batch_id))
    if cur.rowcount != 1:
        raise AcceptAbort(f"batches 갱신 {cur.rowcount}행 ≠ 1", after_move=True)
    dur = f32(m.duration_sec)
    cur.execute("UPDATE agg_worker_hourly SET utt_ok=utt_ok+1, utt_fail=utt_fail-1, audio_sec=audio_sec+%s, file_bytes=file_bytes+%s"
                " WHERE hour=%s AND worker_id=%s AND role='synth' AND utt_fail >= 1", (dur, size, t.hour, t.worker_id))
    if cur.rowcount != 1:
        raise AcceptAbort(f"agg_worker_hourly ({t.hour}, {t.worker_id}) 행이 없거나 utt_fail 이 0", after_move=True)
    repo.refresh_agg_daily_cur(cur, plan.infra_id, [t.hour.date()])
    for (spk, b), d in sorted(t.sb_delta().items()):
        cur.execute("UPDATE agg_speaker_bin SET synth_sec=synth_sec+%s, synth_utts=synth_utts+%s, synth_syllables=synth_syllables+%s,"
                    " file_bytes=file_bytes+%s, cheap_pass_unqc_sec=cheap_pass_unqc_sec+%s WHERE speaker_id=%s AND bin_id=%s",
                    (d["synth_sec"], int(d["synth_utts"]), int(d["synth_syllables"]), int(d["file_bytes"]), d["cheap_pass_unqc_sec"], spk, b))
        if cur.rowcount != 1:
            raise AcceptAbort(f"agg_speaker_bin ({spk}, {b}) 행이 없다", after_move=True)
    return {"already": False, "moved": moved, "batch": nb}


def restore_files(creds: DbCreds, plan: Plan, retry_max_sec: float) -> dict[str, int]:
    """되돌림 목록: 실패 행이 여전히 그 보관 경로를 가리키는 실패 발화인지 다시 본 뒤 정식 위치 → 보관 위치."""
    out = {"restored": 0, "skipped": 0}
    if not plan.restore:
        return out
    ro = make_readonly_db(creds, retry_max_sec)
    try:
        for uid, ap, fin in plan.restore:
            st = ro.call_with_retry(lambda cur, uid=uid: (cur.execute(
                "SELECT u.status, f.audio_path, f.retry_state, f.error FROM utterances u JOIN utt_failures f ON f.utt_id=u.utt_id WHERE u.utt_id=%s",
                (uid,)), cur.fetchone())[1])
            if st and st["status"] == "failed" and st["audio_path"] == ap and not is_accepted(st["error"], st["retry_state"]) \
                    and move_back(os.path.realpath(plan.storage_root), ap, fin):
                out["restored"] += 1
            else:
                out["skipped"] += 1
    finally:
        ro.close()
    return out


def log_line(t: Target, reason: str, who: str, recovered: bool) -> str:
    """판단 기록 한 줄(JSON) — 나중에 거부 규칙 임계를 다듬는 근거."""
    return json.dumps({"at": datetime.now(KST).isoformat(timespec="seconds"), "requested_by": who, "utt_id": t.utt_id, "speaker_id": t.speaker_id,
                       "batch_id": t.batch_id, "text_id": t.text_id, "error_kind": t.error_kind, "error": t.error, "retry_state_before": t.retry_state,
                       "requested_by_before": t.requested_by, "judged": t.measured.judged(t.est, t.token_cap, t.n_tokens),
                       "rule_now": t.measured.rule_now, "cheap_ok": t.measured.cheap_ok, "reason": reason, "recovered": recovered}, ensure_ascii=False)


def post_check(creds: DbCreds, plan: Plan, retry_max_sec: float) -> list[str]:
    """사후 원장 대조 — 새 읽기 전용 스냅샷에서 건드린 키 전부(`purge_trial.ledger_mismatches`). 비면 일치."""
    ro = make_readonly_db(creds, retry_max_sec)
    try:
        return ro.call_with_retry(lambda cur: ledger_mismatches(cur, plan.infra_id, plan.sb_keys, plan.hourly_keys()))
    finally:
        ro.close()



# ---------------------------------------------------------------- planner: 모니터의 채택 요청 처리 (스키마 v7 — 계약 §3-10)


@dataclass
class RequestResult:
    """planner 한 tick 의 채택 요청 처리 결과(dry-run 이면 「그렇게 될」 결과 — 아무것도 바꾸지 않는다)."""

    seen: int = 0                                                 # 이번 tick 에 읽은 accept_requested 행 수(≤ 상한)
    accepted: list[int] = field(default_factory=list)            # 채택으로 닫은 utt_id(커밋 결과를 모르는 재시도에서 「이미 채택됨」으로 끝난 것 포함)
    reverted: dict[int, str] = field(default_factory=dict)       # 원래 상태로 되돌린 utt_id → 사유
    waiting: int = 0                                              # 다른 채택 실행(CLI)이 잠금을 쥐고 있어 다음 tick 으로 미룬 행 수(그대로 accept_requested)
    restored: int = 0                                             # 정식 위치 → 보관 위치로 되돌린 파일 수
    orphans: list[int] = field(default_factory=list)              # 실패 발화인데 정식 위치에 파일이 있고 되돌릴 수 없다(사람 확인 — 건드리지 않는다)
    ledger_mismatches: list[str] = field(default_factory=list)    # 사후 원장 대조(채택한 키) — 비어야 한다
    log_errors: int = 0                                           # 판단 기록 쓰기 실패(채택은 커밋됨)

    def reasons(self) -> dict[str, int]:
        """되돌린 사유별 건수(tick 로그용)."""
        return dict(sorted(Counter(self.reverted.values()).items()))


LEDGER_BLOCK = "사전 원장 대조 불일치"   # 되돌림 사유 — 건드릴 집계 키가 이미 원장과 다르다(CLI 는 exit 4 로 전체를 멈추는 경우)


def pending_requests(db: Db, infra_id: str, limit: int) -> list[int]:
    """처리를 기다리는 채택 요청(accept_requested)의 utt_id — 요청 시각·utt_id 순으로 limit 개(idx_retry_state). v6 DB(ENUM 에 그 값이 없다)에서는 늘 빈 목록."""
    return db.call_with_retry(lambda cur: (cur.execute(
        "SELECT utt_id FROM utt_failures WHERE infra_id=%s AND retry_state=%s ORDER BY requested_at, utt_id LIMIT %s",
        (infra_id, ACCEPT_REQUESTED, int(limit))), [int(r["utt_id"]) for r in cur.fetchall()])[1])


def plan_requests(cur: Any, cfg: AppConfig, utt_ids: Sequence[int]) -> tuple[Plan, dict[int, str]]:
    '읽기 전용 스냅샷 하나에서 요청 행 전부의 계획(CLI 와 같은 `build_plan`'
    plan = build_plan(cur, cfg, utt_ids, PLANNER_STATES, ledger=False)
    out: dict[int, str] = {}
    for uid in plan.requested:
        if uid in plan.blocked_of:
            out[uid] = plan.blocked_of[uid]
        elif uid in plan.skip_of:
            out[uid] = plan.skip_of[uid]
    plan.targets = [t for t in plan.targets if t.utt_id not in out]
    if plan.targets and ledger_mismatches(cur, plan.infra_id, plan.sb_keys, plan.hourly_keys()):
        for t in list(plan.targets):
            bad = ledger_mismatches(cur, plan.infra_id, sorted(t.sb_keys), [(t.hour, t.worker_id)])
            if bad:
                log.error("채택 요청 utt %d: %s %s", t.utt_id, LEDGER_BLOCK, bad[:3])
                out[t.utt_id] = LEDGER_BLOCK
        plan.targets = [t for t in plan.targets if t.utt_id not in out]
    return plan, out


def _revert(db: Db, res: RequestResult, utt_id: int, why: str) -> None:
    """원래 상태로 되돌리고(이미 accept_requested 가 아니면 아무것도 안 한다 — 세지 않는다) 사유를 남긴다."""
    if db.call_with_retry(lambda cur: revert_accept_request(cur, utt_id)):
        res.reverted[utt_id] = why[:160]
        log.info("채택 요청 되돌림 utt %d: %s", utt_id, why)


def _write_log(logf: TextIO, res: RequestResult, t: Target, reason: str, who: str) -> None:
    """판단 기록 한 줄(CLI 와 같은 `log_line`). 실패해도 채택은 이미 커밋됐다 — 세고 알린다."""
    try:
        logf.write(log_line(t, reason, who, recovered=t.file_at == "final") + "\n")
        logf.flush()
        os.fsync(logf.fileno())
    except OSError as e:
        log.error("판단 기록 쓰기 실패(utt %d): %s", t.utt_id, e)
        res.log_errors += 1


def _apply_target(db: Db, cfg: AppConfig, plan: Plan, t: Target, res: RequestResult, logf: TextIO) -> bool:
    """대상 하나를 CLI 와 같은 `apply_one`(한 트랜잭션)으로 채택한다. 채택했으면 True. 중단(AcceptAbort — 롤백 확정)이면 옮겨 둔 파일을 보관 위치로 되돌리고 요청을 되돌린다."""
    who = (t.requested_by or "").strip() or ACCEPT_MONITOR_WHO
    try:
        d = db.call_with_retry(lambda cur: apply_one(cur, plan, t, cfg.thresholds.provisional, ACCEPT_MONITOR_REASON, who))
    except AcceptAbort as e:   # CLI 는 파일 단계 뒤의 중단이면 거기서 멈추지만 planner 는 그 행만 되돌리고 다음 행으로
        res.restored += int(move_back(os.path.realpath(plan.storage_root), t.audio_path, t.final_rel))
        if e.after_move:
            log.error("채택 중단 utt %d(파일 단계 뒤 — 예상 밖): %s", t.utt_id, e)
        _revert(db, res, t.utt_id, str(e))
        return False
    if d["already"]:
        log.info("채택 utt %d: 앞선 시도가 이미 커밋했다(이 tick 의 채택으로 센다)", t.utt_id)
    res.accepted.append(t.utt_id)
    _write_log(logf, res, t, ACCEPT_MONITOR_REASON, who)
    return True


def process_requests(db: Db, cfg: AppConfig, limit: int, dry_run: bool = False) -> RequestResult:
    """모니터의 채택 요청(accept_requested)을 최대 limit 행 처리한다 — planner 가 tick 마다 부른다(계약 §3-10 · LLD §8-6).

    ① 읽기 전용 스냅샷 하나에서 요청 행 전부를 CLI 와 같이 판정·파일 검사·측정하고 사전 원장 대조(`plan_requests`) ② 정식 위치로 옮겼다가 조건이 깨진 파일은 보관 위치로
    (`restore_files` — 다시 확인한 뒤) ③ 채택하지 못하는 행(그 사이 조건이 바뀜 — 파일 없음·재시도됨·배치 불일치 등)은 **원래 상태로 되돌린다**(`revert_accept_request` —
    error 보존, accept_requested 로 남기지 않는다) ④ 대상마다 `apply_one`(CLI 와 같은 발화 단위 트랜잭션 — 파일 이동·재측정 값·배치·agg_worker_hourly·agg_daily·
    agg_speaker_bin, 실패 행 done · retry_utt_id=자기 · 「채택: <ACCEPT_MONITOR_REASON> | 원래: …」, 채택자 = 요청 행의 requested_by) → 판단 기록 한 줄(`LOG_PATH`)
    ⑤ 채택한 키 전부의 사후 원장 대조(한 번). 한 행이 실패해도(중단·예외) 그 행만 되돌리고 다음 행을 계속한다.
    잠금: CLI 와 같은 advisory lock(`LOCK`)을 처리 동안 쥔다 — CLI 가 쥐고 있으면 이번 tick 은 건드리지 않는다(waiting — 다음 tick).
    판단 기록 파일을 열 수 없으면 기록 없는 채택을 만들지 않는다(CLI 와 같은 규칙) — 읽은 요청을 그 사유로 되돌린다.
    dry_run: 계획만 세운다(잠금·되돌림·파일·DB·판단 기록 무변화 — accepted·reverted 는 「그렇게 될」 것).
    Raises: DBUnavailable(그대로 — 처리 중인 행은 accept_requested 로 남아 다음 실행이 이어 받는다: 파일을 옮긴 뒤 끊겼으면 다음 계획이 「이미 정식 위치」로 끝낸다).
    """
    res = RequestResult()
    infra = cfg.infra.infra_id
    ids = pending_requests(db, infra, limit)   # 요청이 없는 tick(대부분)은 이 SELECT 하나로 끝난다 — 잠금·읽기 전용 연결을 열지 않는다
    if not ids:
        return res
    lockdb: Db | None = None
    ro = make_readonly_db(db.creds, cfg.db.retry_max_sec)
    try:
        if not dry_run:
            lockdb = Db(db.creds, 1, cfg.db.retry_max_sec)
            if not lockdb.advisory_lock(LOCK.format(infra=infra)):
                res.waiting = len(ids)
                log.info("채택 요청 %d 건 대기 — 다른 accept_failed_audio 가 실행 중(%s), 다음 tick 에 처리", res.waiting, LOCK.format(infra=infra))
                return res
            ids = pending_requests(db, infra, limit)   # 잠근 뒤 다시 읽는다(그 사이 CLI 가 처리했을 수 있다)
        res.seen = len(ids)
        if not ids:
            return res
        plan, why = ro.call_with_retry(lambda cur: plan_requests(cur, cfg, ids))
        res.orphans = list(plan.orphans)
        if res.orphans:
            log.warning("고아 파일 %d 건(실패 발화인데 정식 위치에 파일이 있고 되돌릴 수 없다 — 건드리지 않는다): utt %s", len(res.orphans), res.orphans[:10])
        if dry_run:
            res.accepted = [t.utt_id for t in plan.targets]
            res.reverted = {u: w[:160] for u, w in why.items()}
            return res
        if plan.restore:   # 이전 시도가 정식 위치로 옮겼는데 이제 조건이 깨졌다 — 파일을 보관 위치로(새 스냅샷에서 다시 확인한 뒤)
            res.restored += restore_files(db.creds, plan, cfg.db.retry_max_sec)["restored"]
        for uid, w in why.items():
            _revert(db, res, uid, w)
        if not plan.targets:
            return res
        path = LOG_PATH
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            logf = path.open("a", encoding="utf-8")
        except OSError as e:
            log.error("판단 기록 파일에 쓸 수 없다(%s: %s) — 채택 요청 %d 건을 되돌린다", path, e, len(plan.targets))
            for t in plan.targets:
                _revert(db, res, t.utt_id, "판단 기록 파일에 쓸 수 없다")
            return res
        done: list[Target] = []
        try:
            for t in plan.targets:
                try:
                    if _apply_target(db, cfg, plan, t, res, logf):
                        done.append(t)
                except DBUnavailable:
                    raise
                except Exception as e:   # noqa: BLE001 — 예상 밖(버그·1062 등): 그 행만 되돌리고 다음 행으로(planner 를 멈추지 않는다)
                    log.exception("채택 처리 오류 utt %d — 되돌린다", t.utt_id)
                    one = Plan(infra, plan.storage_root, plan.audio_subdir, [t.utt_id], restore=[(t.utt_id, t.audio_path, t.final_rel)])
                    res.restored += restore_files(db.creds, one, cfg.db.retry_max_sec)["restored"]   # 커밋 여부를 모르는 오류일 수 있다 — 새 스냅샷에서 실패 발화인지 본 뒤에만 옮긴다
                    _revert(db, res, t.utt_id, f"처리 오류({type(e).__name__})")
        finally:
            logf.close()
        if done:
            p = Plan(infra, plan.storage_root, plan.audio_subdir, [t.utt_id for t in done], targets=done, states=PLANNER_STATES)
            res.ledger_mismatches = post_check(db.creds, p, cfg.db.retry_max_sec)[:20]
            if res.ledger_mismatches:
                log.error("채택 뒤 원장 대조 불일치 %d 건(예: %s) — 사람 확인", len(res.ledger_mismatches), res.ledger_mismatches[:3])
        return res
    finally:
        ro.close()
        if lockdb is not None:
            lockdb.close()
