"""이미 synthesized 로 들어간 쓸 수 없는 소리(무음·잘림·상한 폭주)를 실패로 돌린다 — 작업자 판정(LLD §7-3a)이 생기기 전에 쌓인 몫.

    python -m scripts.mark_bad_audio --config config.yaml [--env-file .env] [--confirm] [--json] [--chunk-speakers 10] [--limit N]

기본은 **dry-run**: 읽기 전용 세션(`transaction_read_only=1`, 스냅샷 1개)으로 대상·건너뜀·파일·집계 변화만 출력하고 아무것도 바꾸지 않는다.
실제 처리는 `--confirm` 때만. `--limit N` 은 배치 단위로 잘라 대상 N건 안팎만 처리한다(처음 한 번 작게 돌려 보는 용도).

대상: `utterances.status='synthesized'` 이면서 **DB 에 저장된 측정값**이 `lib.scoring.reject_reason`(작업자와 같은 함수 — 임계값은
`synth_worker.audio_reject`)에 걸리는 발화. 측정값이 비어 판정할 수 없는 발화는 건드리지 않고 건수만 센다.

발화마다 하는 일 (작업자가 처음부터 그 발화를 실패로 확정했을 때와 같은 상태로 만든다):
  a. utterances: status='failed', error=<판정 문자열>, filepath·file_bytes·duration_sec·sample_rate = NULL(실패 행 모양). 다른 측정값(피크·무음 …)은 근거로 남긴다.
  b. utt_failures 새 행: retry_state='requested'(planner 가 다음 tick 에 재시도 배치를 만든다), requested_by='mark_bad_audio',
     error_kind = `failures.classify_error`(silent_audio·truncated_audio·runaway_tail), node·gpu·worker_id = 그 배치의 확정 기록, failed_at = 발화의 synth_at.
     그 발화가 다른 실패의 **재시도 결과**였으면 원래 행 done → failed_again(재시도 계약 §3-3 「또 실패」와 같은 모양 — 요청은 새 행이 받는다).
  c. 집계 역연산 — 작업자(`repo.commit_synth`)가 성공 때 올린 것만 정확히 되돌린다(차감):
     agg_speaker_bin  발화의 구간: synth_sec −dur · synth_utts −1 · synth_syllables −음절 / 배치 적립 구간(batches.bin_id): file_bytes −파일 크기 · cheap_pass_unqc_sec −(싼 점수 합격이었다면 dur)
     agg_worker_hourly (확정 시각의 시, 확정 작업자): utt_ok −k · utt_fail +k · audio_sec −Σdur · file_bytes −Σ크기 (batches·busy_sec 은 그대로 — 배치는 남는다)
     agg_daily        건드린 날짜를 agg_worker_hourly 에서 다시 계산(같은 트랜잭션)
     batches          n_ok·n_failed·audio_sec·file_bytes·cheap_pass_sec = 남은 성공 발화로 다시 계산한 값(작업자가 같은 순서로 더한 값과 같다)
     planned_sec·planner_stats·planner_reuse·텍스트 커서는 성공 때 바뀌지 않으므로 건드리지 않는다.
  d. 오디오 파일 삭제 — DB 에 적힌 경로만(`purge_trial.inspect_file` 과 같은 검사: 형식·storage_root 안·심볼릭 링크 거부). 폴더는 지우지 않는다(배치에 다른 발화가 남는다).
  e. speaker_text_used 는 지우지 않는다 — 재시도 발화가 원래 발화의 (화자, text_id) 키를 이어받는다(계약 §3-2).

생산 중에 돌릴 수 있다 (작업자·planner 를 멈추지 않는다):
- 차감은 작업자·planner 의 증분 갱신과 순서가 바뀌어도 결과가 같다(덧셈은 교환된다). 재계산(purge_trial 방식)은 원장이 멈춰 있어야 해서 쓰지 않는다.
- 대상 배치는 이미 synthesized 라 작업자가 잡지 않는다(점유는 pending 만, 회수는 *_running 만). 트랜잭션은 **화자 몇 명 단위(chunk)**로 짧게 끊고,
  그 안에서 대상 배치·발화·집계 행만 잠근다 — 다른 배치(진행 중 포함)는 읽지도 잠그지도 않는다. 같은 화자를 확정하는 작업자는 그 짧은 동안만 기다린다.
- 동시에 두 번 돌지 않게 advisory lock `mark_bad_audio:<infra>` 를 잡는다.
- 옛 작업자(판정 없는 코드)가 아직 돌면 이 도구의 스냅샷 뒤에 확정된 나쁜 소리는 다음 실행에서 잡힌다 — 작업자를 새 코드로 재시작한 뒤 돌리는 것이 순서다.

순서 (purge_trial 과 같은 안전 패턴 — 재실행으로 이어서 끝난다):
  ① 읽기 전용 스냅샷에서 계획: 대상 판정 → 배치 정합 확인(배치 합계 = 그 발화들의 합 · 싼 점수 재계산 = 저장값) → **사전 원장 대조**(건드릴 집계 키가 이미
     원장과 어긋나 있으면 그 키의 대상은 건너뛴다 — 파일을 지우기 전에) → 파일 검사(위험 경로가 하나라도 있으면 아무것도 하지 않고 exit 4)
  ② chunk 마다: 파일 삭제 → DB 한 트랜잭션(잠금 → 계획 시점과 같은지 재확인 → 적용 → 음수 집계 없음 확인 → 커밋).
     파일 삭제 뒤 DB 가 실패하면 그 chunk 는 롤백되고 거기서 멈춘다(exit 5). DB 는 여전히 synthesized 라 **다시 실행하면** 같은 대상이 다시 잡히고
     파일은 「이미 없음」으로 넘어가 이어서 끝난다. 반대 순서(DB 먼저)는 죽으면 지울 파일의 경로를 잃는다.
  ③ **사후 원장 대조**: 새 읽기 전용 스냅샷에서 건드린 키 전부를 `purge_trial.ledger_mismatches`(독립 구현)로 대조 — 0 이 아니면 exit 5.
  멱등: 처리된 발화는 failed 라 두 번째 실행의 대상이 아니다(대상 0 → 아무것도 안 한다).

건너뜀(사유별 건수를 출력한다 — 조용히 빼지 않는다): 배치가 synthesized 가 아님 · 배치 합계가 발화 합과 안 맞음(역연산을 정확히 할 수 없다) ·
  확정 시각/작업자 없음 · 이미 실패 행이 있음 · 사전 원장 대조에서 어긋난 키 ·
  사람이 채택한 소리(`scripts.accept_failed_audio` — 실패 행이 `failures.is_accepted`: done + error 「채택: 」. 다시 잰 측정값이 같은 규칙에 걸려도 사람의 판단을 되돌리지 않는다).
종료 코드: 0 정상(dry-run·대상 없음 포함) · 2 설정 오류 · 3 DB 불가 · 4 거부(위험 경로·다른 실행 중) · 5 파일 삭제 오류·DB 적용 중단·사후 원장 대조 실패.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

_SRC = str(Path(__file__).resolve().parents[1])
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from lib import repo  # noqa: E402
from lib.config import AudioRejectCfg, DbCreds, ProvisionalThresholds, load_config, load_db_creds  # noqa: E402
from lib.db import Db  # noqa: E402
from lib.errors import ConfigError, DBUnavailable  # noqa: E402
from lib.failures import ACCEPT_PREFIX, ERR_RUNAWAY, ERR_SILENT, classify_error, is_accepted  # noqa: E402
from lib.repo import f32  # noqa: E402
from lib.scoring import cheap_pass, reject_reason  # noqa: E402
from scripts.purge_trial import (  # noqa: E402
    TOL,
    FileEntry,
    chunks,
    hour_of,
    inspect_file,
    ledger_mismatches,
    ledger_speaker_bins,
    make_readonly_db,
)

log = logging.getLogger("mark_bad_audio")

EXIT_OK, EXIT_CONFIG, EXIT_DB, EXIT_REFUSED, EXIT_FAILED = 0, 2, 3, 4, 5
REQUESTED_BY = "mark_bad_audio"
DEFAULT_CHUNK_SPEAKERS = 10
ACCEPTED_SKIP = "사람이 채택한 소리(utt_failures 「채택: 」 — accept_failed_audio) — 다시 실패로 돌리지 않는다"


class MarkAbort(RuntimeError):
    """계획 이후 상태가 바뀌었거나 적용 결과가 맞지 않아 그 chunk 를 중단(DB 롤백)."""


# ---------------------------------------------------------------- 자료형


@dataclass
class Target:
    """실패로 돌릴 발화 하나(DB 저장값)."""

    utt_id: int
    batch_id: int
    speaker_id: str
    bin_id: int
    filepath: str | None
    file_bytes: int
    n_syllables: int
    dur: float          # duration_sec 의 저장값(float32 를 DOUBLE 로 읽은 값 — 작업자가 더한 f32(dur) 와 같다)
    error: str          # reject_reason 문자열
    requested_by: str = REQUESTED_BY
    audio_path: str | None = None      # utt_failures.audio_path — 이 도구는 파일을 지우므로 늘 None, `qc_mark_retry` 는 보관(_failed_audio)한 경로

    @property
    def kind(self) -> str:
        """utt_failures.error_kind."""
        return classify_error(self.error)

    @property
    def rule(self) -> str:
        """출력용 세부 규칙."""
        e = self.error
        if e.startswith(ERR_SILENT):
            return "R1 무음(유성 없음)" if "no voiced" in e else "R1 무음(피크)"
        if e.startswith(ERR_RUNAWAY):
            return "R3 상한 폭주"
        return "R2 잘림(비율)" if "/ est" in e else "R2 잘림(길이)"


@dataclass
class BatchFix:
    """대상 발화가 든 배치 하나의 역연산. sig 는 계획 시점 값 — 적용 때 잠근 행이 이것과 같아야 한다."""

    batch_id: int
    speaker_id: str
    bin_id: int                  # 배치 적립 구간(file_bytes·cheap)
    worker_id: str
    hour: datetime               # agg_worker_hourly 키(확정 시각의 시)
    node: str | None
    gpu: str | None
    sig: tuple
    targets: list[Target]
    new: dict[str, Any]          # n_ok·n_failed·audio_sec·file_bytes·cheap_pass_sec(적용 후)
    cheap_removed: float         # cheap_pass_unqc_sec 에서 뺄 값(싼 점수 합격이던 대상의 f32(dur) 합)

    @property
    def sb_keys(self) -> set[tuple[str, int]]:
        """건드리는 agg_speaker_bin 키 — 대상 발화의 구간 + 배치 적립 구간."""
        return {(self.speaker_id, t.bin_id) for t in self.targets} | {(self.speaker_id, self.bin_id)}

    def sb_delta(self) -> dict[tuple[str, int], dict[str, float]]:
        """agg_speaker_bin 에서 뺄 양(키별)."""
        out: dict[tuple[str, int], dict[str, float]] = {}

        def slot(k: tuple[str, int]) -> dict[str, float]:
            return out.setdefault(k, {"synth_sec": 0.0, "synth_utts": 0, "synth_syllables": 0, "file_bytes": 0, "cheap_pass_unqc_sec": 0.0})

        for t in self.targets:
            d = slot((self.speaker_id, t.bin_id))
            d["synth_sec"] += t.dur
            d["synth_utts"] += 1
            d["synth_syllables"] += t.n_syllables
        b = slot((self.speaker_id, self.bin_id))
        b["file_bytes"] += sum(t.file_bytes for t in self.targets)
        b["cheap_pass_unqc_sec"] += self.cheap_removed
        return out

    def hourly_delta(self) -> dict[str, float]:
        """agg_worker_hourly 에서 뺄 양(utt_fail 은 더한다)."""
        return {"utt_ok": len(self.targets), "utt_fail": len(self.targets), "audio_sec": float(sum(t.dur for t in self.targets)),
                "file_bytes": sum(t.file_bytes for t in self.targets)}


@dataclass
class Plan:
    """처리 계획. build_plan 이 읽기 전용 스냅샷에서 만든다."""

    infra_id: str
    storage_root: str
    blockers: list[str] = field(default_factory=list)
    fixes: dict[int, BatchFix] = field(default_factory=dict)        # batch_id → 역연산
    skipped: Counter = field(default_factory=Counter)                # 사유 → 발화 수
    skip_examples: dict[str, list[int]] = field(default_factory=dict)
    unjudged: int = 0                                                # 측정값이 비어 판정 못 한 synthesized 발화
    files: dict[int, FileEntry] = field(default_factory=dict)        # utt_id → 파일 검사
    retry_links: dict[int, list[int]] = field(default_factory=dict)  # 대상 utt_id → 그 발화를 재시도 결과로 가리키는 원래 실패 행(done·queued)
    limited: int = 0                                                 # --limit 로 이번에 미룬 대상 수

    @property
    def targets(self) -> list[Target]:
        """처리할 발화(utt_id 순)."""
        return sorted((t for f in self.fixes.values() for t in f.targets), key=lambda t: t.utt_id)

    @property
    def empty(self) -> bool:
        """처리할 것이 없다(멱등 — 두 번째 실행)."""
        return not self.fixes

    def skip(self, reason: str, utt_ids: Sequence[int]) -> None:
        """건너뜀 기록(사유별 건수 + 예시)."""
        self.skipped[reason] += len(utt_ids)
        ex = self.skip_examples.setdefault(reason, [])
        ex.extend(list(utt_ids)[: max(0, 5 - len(ex))])

    def sb_delta(self) -> dict[tuple[str, int], dict[str, float]]:
        """전체 agg_speaker_bin 차감량."""
        out: dict[tuple[str, int], dict[str, float]] = {}
        for f in self.fixes.values():
            for k, d in f.sb_delta().items():
                acc = out.setdefault(k, dict.fromkeys(d, 0))
                for c, v in d.items():
                    acc[c] += v
        return out

    def hourly_keys(self) -> list[tuple[datetime, str]]:
        """건드리는 agg_worker_hourly 키."""
        return sorted({(f.hour, f.worker_id) for f in self.fixes.values()})


# ---------------------------------------------------------------- 계획 (읽기 전용)


def scan_targets(cur: Any, infra_id: str, rj: AudioRejectCfg) -> tuple[list[Target], int]:
    """synthesized 발화 중 거부 판정에 걸리는 것. SQL 은 같은 임계값에 여유를 둔 **상위 집합**만 거르고, 최종 판정은 `reject_reason`(작업자와 같은 함수)이 한다.

    반환 (대상, 판정 불가 수). 판정 불가 = 판정에 쓰는 측정값(길이·피크·앞 무음·상한 도달)이 비었거나 상한에 닿았는데 끝 무음이 빈 발화.
    utterances 전체를 한 번 훑는다(상태 인덱스가 없다 — 읽기 전용 스냅샷 안에서 1회).
    """
    cur.execute(
        "SELECT utt_id, batch_id, speaker_id, bin_id, filepath, file_bytes, n_syllables, CAST(duration_sec AS DOUBLE) AS dur,"
        " CAST(est_sec AS DOUBLE) AS est, CAST(peak_dbfs AS DOUBLE) AS peak, lead_sil_ms, trail_sil_ms, hit_token_limit"
        " FROM utterances WHERE infra_id=%s AND status='synthesized' AND ("
        " duration_sec IS NULL OR peak_dbfs IS NULL OR lead_sil_ms IS NULL OR hit_token_limit IS NULL"
        " OR (hit_token_limit=1 AND trail_sil_ms IS NULL)"
        " OR peak_dbfs < %s OR lead_sil_ms >= ROUND(duration_sec * 1000) - 2 OR duration_sec < %s"
        " OR duration_sec < %s * est_sec OR (hit_token_limit=1 AND trail_sil_ms > %s))"
        " ORDER BY utt_id",
        (infra_id, rj.silent_peak_dbfs + 1e-3, rj.min_duration_sec + 1e-6, rj.min_est_ratio + 1e-6, rj.runaway_trail_ms - 1),
    )
    out: list[Target] = []
    unjudged = 0
    for r in cur.fetchall():
        hit = None if r["hit_token_limit"] is None else bool(r["hit_token_limit"])
        if r["dur"] is None or r["peak"] is None or r["lead_sil_ms"] is None or hit is None or (hit and r["trail_sil_ms"] is None):
            unjudged += 1
            continue
        err = reject_reason(float(r["dur"]), float(r["est"]), float(r["peak"]), int(r["lead_sil_ms"]),
                            None if r["trail_sil_ms"] is None else int(r["trail_sil_ms"]), hit, rj)
        if err is None:
            continue
        out.append(Target(int(r["utt_id"]), int(r["batch_id"]), r["speaker_id"], int(r["bin_id"]), r["filepath"],
                          int(r["file_bytes"] or 0), int(r["n_syllables"]), float(r["dur"]), err))
    return out, unjudged


BATCH_COLS = ("batch_id, speaker_id, bin_id, status, n_utts, first_utt_id, last_utt_id, worker_id, synth_done_at, node, gpu_index, n_ok, n_failed,"
              " CAST(audio_sec AS DOUBLE) AS audio_sec, file_bytes, CAST(cheap_pass_sec AS DOUBLE) AS cheap_pass_sec, threshold_version")


def batch_sig(b: dict) -> tuple:
    """잠금 재확인용 배치 서명(상태·발화 범위·합계·확정 기록)."""
    return (b["status"], int(b["first_utt_id"]), int(b["last_utt_id"]), b["n_ok"], b["n_failed"], b["audio_sec"], b["file_bytes"],
            b["cheap_pass_sec"], b["worker_id"], b["synth_done_at"])


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= TOL * max(1.0, abs(a), abs(b))


def _cheap_ok(u: dict, th: ProvisionalThresholds) -> bool | None:
    """저장된 측정값으로 다시 낸 싼 점수 합격(작업자는 저장하지 않는다 — D1). 값이 비면 None(판정 불가)."""
    need = ("sps", "hit_token_limit", "lead_sil_ms", "trail_sil_ms", "mid", "max_mid_sil_ms", "clip")
    if any(u[k] is None for k in need):
        return None
    return cheap_pass(SimpleNamespace(syl_per_sec=float(u["sps"]), hit_token_limit=bool(u["hit_token_limit"]), lead_sil_ms=int(u["lead_sil_ms"]),
                                      trail_sil_ms=int(u["trail_sil_ms"]), mid_sil_ratio=float(u["mid"]), max_mid_sil_ms=int(u["max_mid_sil_ms"]),
                                      clip_ratio=float(u["clip"])), th)


def make_fix(b: dict, utts: Sequence[dict], targets: Sequence[Target], th: ProvisionalThresholds) -> BatchFix | str:
    """배치 하나의 역연산 계산. 배치 합계가 그 발화들로 다시 낸 값과 다르면 사유 문자열(역연산을 정확히 할 수 없다 — 건너뜀).

    작업자(`repo.commit_synth`)는 성공 발화를 utt_id 순으로 f32(dur) 를 더해 audio_sec·cheap_pass_sec 을 만들었다 — 같은 순서로 다시 더해 대조하고,
    대상을 뺀 나머지로 새 값을 만든다(작업자가 처음부터 그 발화를 실패로 확정했을 때의 값).
    """
    ok = [u for u in utts if u["status"] == "synthesized"]
    n_failed = sum(1 for u in utts if u["status"] == "failed")
    if len(utts) != int(b["n_utts"]) or len(ok) != int(b["n_ok"] or 0) or n_failed != int(b["n_failed"] or 0):
        return "배치 발화 수가 n_ok·n_failed 와 안 맞음"
    if b["threshold_version"] is not None and int(b["threshold_version"]) != th.version:
        return f"싼 점수 판정 판(threshold_version {b['threshold_version']} ≠ config {th.version})"
    cheap = {int(u["utt_id"]): _cheap_ok(u, th) for u in ok}
    if any(v is None for v in cheap.values()):
        return "성공 발화의 측정값이 비어 싼 점수를 다시 낼 수 없음"
    audio = float(sum(f32(float(u["dur"])) for u in ok))
    cheap_sec = float(sum(f32(float(u["dur"])) for u in ok if cheap[int(u["utt_id"])]))
    fb = sum(int(u["file_bytes"] or 0) for u in ok)
    if not _close(f32(audio), float(b["audio_sec"] or 0.0)):
        return "배치 audio_sec ≠ 성공 발화 길이 합"
    if fb != int(b["file_bytes"] or 0):
        return "배치 file_bytes ≠ 성공 발화 파일 크기 합"
    if not _close(f32(cheap_sec), float(b["cheap_pass_sec"] or 0.0)):
        return "배치 cheap_pass_sec ≠ 저장 측정값으로 다시 낸 싼 점수 합"
    gone = {t.utt_id for t in targets}
    rest = [u for u in ok if int(u["utt_id"]) not in gone]
    new = {"n_ok": len(rest), "n_failed": n_failed + len(gone),
           "audio_sec": float(sum(f32(float(u["dur"])) for u in rest)),
           "file_bytes": sum(int(u["file_bytes"] or 0) for u in rest),
           "cheap_pass_sec": float(sum(f32(float(u["dur"])) for u in rest if cheap[int(u["utt_id"])]))}
    removed = float(sum(t.dur for t in targets if cheap[t.utt_id]))
    return BatchFix(int(b["batch_id"]), b["speaker_id"], int(b["bin_id"]), b["worker_id"], hour_of(b["synth_done_at"]), b["node"], b["gpu_index"],
                    batch_sig(b), sorted(targets, key=lambda t: t.utt_id), new, removed)


def drift_keys(cur: Any, infra_id: str, sb_keys: Sequence[tuple[str, int]],
               hourly_keys: Sequence[tuple[datetime, str]]) -> tuple[set[tuple[str, int]], set[tuple[datetime, str]]]:
    """건드릴 집계 키 중 **지금 이미** 원장과 어긋난 키(사전 대조 — 대조 규칙은 purge_trial.ledger_mismatches 와 같다: 실수열 상대 TOL, 정수열 일치).

    agg_speaker_bin 6열 ↔ `purge_trial.ledger_speaker_bins` · agg_worker_hourly 의 batches·utt_ok·utt_fail·file_bytes·audio_sec ↔ 그 시·작업자의 synthesized 배치 합.
    """
    bad_sb: set[tuple[str, int]] = set()
    led = ledger_speaker_bins(cur, infra_id, list(sb_keys))
    for part in chunks(sorted({k[0] for k in sb_keys})):
        cur.execute("SELECT speaker_id, bin_id, planned_sec, synth_sec, synth_utts, synth_syllables, file_bytes, cheap_pass_unqc_sec FROM agg_speaker_bin"
                    f" WHERE infra_id=%s AND speaker_id IN ({','.join(['%s'] * len(part))})", (infra_id, *part))
        agg = {(r["speaker_id"], int(r["bin_id"])): r for r in cur.fetchall()}
        ps = set(part)
        for k in (k for k in sb_keys if k[0] in ps):
            a, v = agg.get(k), led[k]
            if a is None:
                bad_sb.add(k)
                continue
            if any(not _close(float(a[c]), float(v[c])) for c in ("synth_sec", "planned_sec", "cheap_pass_unqc_sec")) \
                    or any(int(a[c]) != int(v[c]) for c in ("synth_utts", "synth_syllables", "file_bytes")):
                bad_sb.add(k)
    bad_h: set[tuple[datetime, str]] = set()
    for h, w in hourly_keys:
        cur.execute("SELECT batches, utt_ok, utt_fail, audio_sec, file_bytes FROM agg_worker_hourly WHERE hour=%s AND worker_id=%s AND role='synth'", (h, w))
        a = cur.fetchone()
        cur.execute("SELECT COUNT(*) AS n, COALESCE(SUM(n_ok), 0) AS ok, COALESCE(SUM(n_failed), 0) AS fail, COALESCE(SUM(audio_sec), 0) AS sec,"
                    " COALESCE(SUM(file_bytes), 0) AS fb FROM batches WHERE infra_id=%s AND status='synthesized' AND worker_id=%s"
                    " AND synth_done_at >= %s AND synth_done_at < %s", (infra_id, w, h, h + timedelta(hours=1)))
        v = cur.fetchone()
        if a is None or (int(a["batches"]), int(a["utt_ok"]), int(a["utt_fail"]), int(a["file_bytes"])) != \
                (int(v["n"]), int(v["ok"]), int(v["fail"]), int(v["fb"])) or not _close(float(a["audio_sec"]), float(v["sec"])):
            bad_h.add((h, w))
    return bad_sb, bad_h


UTT_COLS = ("utt_id, status, CAST(duration_sec AS DOUBLE) AS dur, file_bytes, CAST(syl_per_sec AS DOUBLE) AS sps, hit_token_limit, lead_sil_ms,"
            " trail_sil_ms, CAST(mid_sil_ratio AS DOUBLE) AS mid, max_mid_sil_ms, CAST(clip_ratio AS DOUBLE) AS clip")


def build_plan(cur: Any, infra_id: str, storage_root: str, rj: AudioRejectCfg, th: ProvisionalThresholds, limit: int | None = None) -> Plan:
    """읽기만 한다. cur 는 읽기 전용 스냅샷 트랜잭션의 커서여야 한다(make_readonly_db). 순서는 모듈 docstring ①."""
    plan = Plan(infra_id, storage_root)
    targets, plan.unjudged = scan_targets(cur, infra_id, rj)
    return plan_targets(cur, plan, targets, th, limit)


def plan_targets(cur: Any, plan: Plan, targets: Sequence[Target], th: ProvisionalThresholds, limit: int | None = None) -> Plan:
    '고른 대상(targets)으로 계획을 채운다'
    infra_id, storage_root = plan.infra_id, plan.storage_root
    cur.execute(f"SELECT utt_id, retry_utt_id, retry_state, LEFT(error, {len(ACCEPT_PREFIX)}) AS head FROM utt_failures")   # 실패 건수만큼의 작은 표
    have: set[int] = set()
    accepted: set[int] = set()
    links: dict[int, list[tuple[int, str]]] = {}
    for r in cur.fetchall():
        have.add(int(r["utt_id"]))
        if is_accepted(r["head"], r["retry_state"]):
            accepted.add(int(r["utt_id"]))
        if r["retry_utt_id"] is not None:
            links.setdefault(int(r["retry_utt_id"]), []).append((int(r["utt_id"]), r["retry_state"]))
    by_batch: dict[int, list[Target]] = {}
    for t in targets:
        if t.utt_id in accepted:   # 사람이 들어 보고 채택한 소리(accept_failed_audio) — 같은 규칙에 다시 걸려도 실패로 돌리지 않는다
            plan.skip(ACCEPTED_SKIP, [t.utt_id])
        elif t.utt_id in have:
            plan.skip("이미 실패 행(utt_failures)이 있음", [t.utt_id])
        else:
            by_batch.setdefault(t.batch_id, []).append(t)
    ids = sorted(by_batch)
    batches: dict[int, dict] = {}
    for part in chunks(ids):
        cur.execute(f"SELECT {BATCH_COLS} FROM batches WHERE infra_id=%s AND batch_id IN ({','.join(['%s'] * len(part))})", (infra_id, *part))
        batches.update({int(r["batch_id"]): r for r in cur.fetchall()})
    for bid in ids:
        ts = by_batch[bid]
        b = batches.get(bid)
        if b is None:
            plan.skip("배치 행 없음", [t.utt_id for t in ts])
            continue
        if b["status"] != "synthesized":
            plan.skip(f"배치 상태 {b['status']}", [t.utt_id for t in ts])
            continue
        if b["synth_done_at"] is None or not b["worker_id"]:
            plan.skip("배치 확정 시각·작업자 없음(시간 집계 키를 알 수 없다)", [t.utt_id for t in ts])
            continue
        cur.execute(f"SELECT {UTT_COLS} FROM utterances WHERE utt_id BETWEEN %s AND %s AND batch_id=%s ORDER BY utt_id",
                    (b["first_utt_id"], b["last_utt_id"], bid))
        fix = make_fix(b, cur.fetchall(), ts, th)
        if isinstance(fix, str):
            plan.skip(fix, [t.utt_id for t in ts])
        else:
            plan.fixes[bid] = fix
    if limit is not None:   # 배치 단위로 자른다 — 배치의 새 합계는 그 배치의 대상 전부를 전제로 계산했다
        n = 0
        for bid in sorted(plan.fixes):
            if n >= limit:
                plan.limited += len(plan.fixes.pop(bid).targets)
            else:
                n += len(plan.fixes[bid].targets)
    sb_keys = sorted({k for f in plan.fixes.values() for k in f.sb_keys})
    bad_sb, bad_h = drift_keys(cur, infra_id, sb_keys, plan.hourly_keys())
    for bid in sorted(plan.fixes):
        f = plan.fixes[bid]
        if f.sb_keys & bad_sb or (f.hour, f.worker_id) in bad_h:
            plan.skip("사전 원장 대조: 건드릴 집계 키가 이미 원장과 어긋남", [t.utt_id for t in plan.fixes.pop(bid).targets])
    root_real = os.path.realpath(storage_root)
    for t in plan.targets:
        plan.retry_links[t.utt_id] = [u for u, st in links.get(t.utt_id, []) if st in ("done", "queued")]
        if t.filepath:
            fe = inspect_file(root_real, t.filepath)
            plan.files[t.utt_id] = fe
            if fe.status == "refused":
                plan.blockers.append(f"위험 경로 거부: utt {t.utt_id} {fe.rel!r} — {fe.reason}")
    plan.retry_links = {k: v for k, v in plan.retry_links.items() if v}
    return plan


def run_plan(creds: DbCreds, infra_id: str, storage_root: str, rj: AudioRejectCfg, th: ProvisionalThresholds, retry_max_sec: float,
             limit: int | None = None) -> Plan:
    """읽기 전용 세션·단일 스냅샷 트랜잭션으로 계획을 만든다."""
    ro = make_readonly_db(creds, retry_max_sec)
    try:
        return ro.call_with_retry(lambda cur: build_plan(cur, infra_id, storage_root, rj, th, limit))
    finally:
        ro.close()


# ---------------------------------------------------------------- 실행


def chunk_fixes(plan: Plan, n_speakers: int) -> list[list[BatchFix]]:
    """화자 n 명씩 묶은 역연산 목록(트랜잭션 단위). 한 화자의 배치는 한 chunk 에 — 그 화자의 집계 행을 한 번에 잠근다."""
    by_spk: dict[str, list[BatchFix]] = {}
    for f in sorted(plan.fixes.values(), key=lambda f: f.batch_id):
        by_spk.setdefault(f.speaker_id, []).append(f)
    spk = sorted(by_spk)
    return [[f for s in spk[i:i + n_speakers] for f in by_spk[s]] for i in range(0, len(spk), max(1, n_speakers))]


def delete_files(plan: Plan, fixes: Sequence[BatchFix]) -> dict[str, int]:
    """이 chunk 대상의 파일만(DB 에 적힌 경로) 지운다 — 지우기 직전에 다시 검사한다(계획 뒤 링크로 바뀐 경우를 막는다). 비게 된 배치 폴더만 rmdir.

    오류가 있으면 errors>0 (DB 는 건드리지 않는다)."""
    root_real = os.path.realpath(plan.storage_root)
    out = {"deleted": 0, "already_gone": 0, "errors": 0, "bytes": 0, "dirs_removed": 0}
    dirs: set[str] = set()
    for f in fixes:
        for t in f.targets:
            if not t.filepath:
                continue
            fe = inspect_file(root_real, t.filepath)
            if fe.status == "refused":
                log.error("삭제 직전 재검사에서 거부: %s (%s)", t.filepath, fe.reason)
                out["errors"] += 1
                continue
            if fe.status == "missing":
                out["already_gone"] += 1
                continue
            path = os.path.join(root_real, t.filepath)
            try:
                os.unlink(path)
                out["deleted"] += 1
                out["bytes"] += fe.size
                dirs.add(os.path.dirname(path))
            except FileNotFoundError:
                out["already_gone"] += 1
            except OSError as e:
                log.error("삭제 실패 %s: %s", path, e)
                out["errors"] += 1
    for d in sorted(dirs):
        if d != root_real and d.startswith(root_real + os.sep):
            try:
                os.rmdir(d)     # 비어 있을 때만 성공한다(배치의 다른 발화가 남아 있으면 그대로)
                out["dirs_removed"] += 1
            except OSError:
                pass
    return out


def _in(n: int) -> str:
    return ",".join(["%s"] * n)


def apply_chunk(cur: Any, plan: Plan, fixes: Sequence[BatchFix]) -> dict[str, int]:
    """한 트랜잭션: 잠금 → 계획 시점과 같은지 재확인 → 발화·실패 행·재시도 연결·배치·집계 → 음수 집계 없음 확인. 어긋나면 MarkAbort(호출 측 ROLLBACK).

    잠금 순서는 작업자 확정(`repo.commit_synth`)과 같게 둔다 — 배치 → 발화 → agg_worker_hourly → agg_speaker_bin(교착을 줄인다. 생기면 1213 재시도).
    """
    infra = plan.infra_id
    ids = [f.batch_id for f in fixes]
    cur.execute(f"SELECT {BATCH_COLS} FROM batches WHERE infra_id=%s AND batch_id IN ({_in(len(ids))}) FOR UPDATE", (infra, *ids))
    got = {int(r["batch_id"]): batch_sig(r) for r in cur.fetchall()}
    diff = [f.batch_id for f in fixes if got.get(f.batch_id) != f.sig]
    if diff:
        raise MarkAbort(f"계획 이후 배치가 바뀜 {len(diff)}개 (예: {diff[:5]}) — 다시 실행하면 새로 계획한다")
    targets = [t for f in fixes for t in f.targets]
    uids = [t.utt_id for t in targets]
    cur.execute(f"SELECT utt_id, status FROM utterances WHERE utt_id IN ({_in(len(uids))}) FOR UPDATE", uids)
    st = {int(r["utt_id"]): r["status"] for r in cur.fetchall()}
    if any(st.get(u) != "synthesized" for u in uids):
        raise MarkAbort(f"계획 이후 발화 상태가 바뀜 (예: {[u for u in uids if st.get(u) != 'synthesized'][:5]})")
    hourly: dict[tuple[datetime, str], dict[str, float]] = {}
    for f in fixes:
        acc = hourly.setdefault((f.hour, f.worker_id), {"utt_ok": 0, "utt_fail": 0, "audio_sec": 0.0, "file_bytes": 0})
        for c, v in f.hourly_delta().items():
            acc[c] += v
    sb: dict[tuple[str, int], dict[str, float]] = {}
    for f in fixes:
        for k, d in f.sb_delta().items():
            acc = sb.setdefault(k, dict.fromkeys(d, 0))
            for c, v in d.items():
                acc[c] += v
    for h, w in sorted(hourly):
        cur.execute("SELECT 1 AS x FROM agg_worker_hourly WHERE hour=%s AND worker_id=%s FOR UPDATE", (h, w))
        if cur.fetchone() is None:
            raise MarkAbort(f"agg_worker_hourly ({h}, {w}) 행이 없다")
    for spk, b in sorted(sb):
        cur.execute("SELECT 1 AS x FROM agg_speaker_bin WHERE speaker_id=%s AND bin_id=%s FOR UPDATE", (spk, b))
        if cur.fetchone() is None:
            raise MarkAbort(f"agg_speaker_bin ({spk}, {b}) 행이 없다")
    done: dict[str, int] = {}
    # a. 발화 → failed (실패 행 모양: 파일·길이 열을 비운다)
    cur.executemany("UPDATE utterances SET status='failed', error=%s, filepath=NULL, file_bytes=NULL, duration_sec=NULL, sample_rate=NULL"
                    " WHERE utt_id=%s AND status='synthesized'", [(t.error[:512], t.utt_id) for t in targets])
    if cur.rowcount != len(uids):
        raise MarkAbort(f"utterances 갱신 {cur.rowcount}행 ≠ 대상 {len(uids)}행")
    done["utterances"] = len(uids)
    # b. 실패 행 — 요청까지(planner 가 다음 tick 에 재시도 배치를 만든다). 이미 있으면 1062 → 롤백(계획에서 걸렀으므로 생기면 상태가 바뀐 것)
    fx = {t.utt_id: f for f in fixes for t in f.targets}
    cur.executemany(
        "INSERT INTO utt_failures (utt_id, infra_id, batch_id, speaker_id, text_id, node, gpu, worker_id, error, error_kind, est_sec, n_syllables,"
        " token_cap, failed_at, retry_state, requested_at, requested_by, audio_path) SELECT u.utt_id, u.infra_id, u.batch_id, u.speaker_id, u.text_id, %s, %s, %s,"
        " u.error, %s, u.est_sec, u.n_syllables, u.token_cap, COALESCE(u.synth_at, NOW()), 'requested', NOW(), %s, %s FROM utterances u WHERE u.utt_id=%s",
        [(fx[t.utt_id].node, fx[t.utt_id].gpu, fx[t.utt_id].worker_id, t.kind, t.requested_by[:64], t.audio_path, t.utt_id) for t in targets])
    if cur.rowcount != len(uids):
        raise MarkAbort(f"utt_failures 삽입 {cur.rowcount}행 ≠ 대상 {len(uids)}행")
    done["utt_failures"] = len(uids)
    # 재시도 결과였던 발화 — 원래 행 done/queued → failed_again(재시도 발화가 또 실패한 것과 같은 모양, retry_utt_id 유지)
    links = sorted({o for u in uids for o in plan.retry_links.get(u, [])})
    if links:
        cur.execute(f"UPDATE utt_failures SET retry_state='failed_again' WHERE utt_id IN ({_in(len(links))}) AND retry_state IN ('done','queued')", links)
        if cur.rowcount != len(links):
            raise MarkAbort(f"재시도 연결 닫기 {cur.rowcount}행 ≠ 계획 {len(links)}행")
    done["retry_links_closed"] = len(links)
    # c. 배치 합계 = 남은 성공 발화로 다시 낸 값
    cur.executemany("UPDATE batches SET n_ok=%s, n_failed=%s, audio_sec=%s, file_bytes=%s, cheap_pass_sec=%s WHERE batch_id=%s",
                    [(f.new["n_ok"], f.new["n_failed"], f.new["audio_sec"], f.new["file_bytes"], f.new["cheap_pass_sec"], f.batch_id) for f in fixes])
    done["batches"] = len(fixes)
    for (h, w), d in sorted(hourly.items()):
        cur.execute("UPDATE agg_worker_hourly SET utt_ok=utt_ok-%s, utt_fail=utt_fail+%s, audio_sec=audio_sec-%s, file_bytes=file_bytes-%s"
                    " WHERE hour=%s AND worker_id=%s", (int(d["utt_ok"]), int(d["utt_fail"]), d["audio_sec"], int(d["file_bytes"]), h, w))
    for (spk, b), d in sorted(sb.items()):
        cur.execute("UPDATE agg_speaker_bin SET synth_sec=synth_sec-%s, synth_utts=synth_utts-%s, synth_syllables=synth_syllables-%s,"
                    " file_bytes=file_bytes-%s, cheap_pass_unqc_sec=cheap_pass_unqc_sec-%s WHERE speaker_id=%s AND bin_id=%s",
                    (d["synth_sec"], int(d["synth_utts"]), int(d["synth_syllables"]), int(d["file_bytes"]), d["cheap_pass_unqc_sec"], spk, b))
    days: list[date] = sorted({h.date() for h, _w in hourly})
    repo.refresh_agg_daily_cur(cur, infra, days)
    done["agg_speaker_bin"], done["agg_worker_hourly"], done["agg_daily_days"] = len(sb), len(hourly), len(days)
    # 음수 집계가 생기면 역연산이 원래 더한 값보다 많이 뺀 것이다 — 롤백
    eps = 1e-6
    for spk, b in sorted(sb):
        cur.execute("SELECT synth_sec, synth_utts, synth_syllables, file_bytes, cheap_pass_unqc_sec FROM agg_speaker_bin WHERE speaker_id=%s AND bin_id=%s",
                    (spk, b))
        r = cur.fetchone()
        if r["synth_sec"] < -eps or r["synth_utts"] < 0 or r["synth_syllables"] < 0 or r["file_bytes"] < 0 or r["cheap_pass_unqc_sec"] < -eps:
            raise MarkAbort(f"agg_speaker_bin ({spk}, {b}) 가 음수가 됨: {dict(r)}")
    for h, w in sorted(hourly):
        cur.execute("SELECT utt_ok, audio_sec, file_bytes FROM agg_worker_hourly WHERE hour=%s AND worker_id=%s", (h, w))
        r = cur.fetchone()
        if r["utt_ok"] < 0 or r["audio_sec"] < -eps or r["file_bytes"] < 0:
            raise MarkAbort(f"agg_worker_hourly ({h}, {w}) 가 음수가 됨: {dict(r)}")
    return done


def post_check(creds: DbCreds, plan: Plan, retry_max_sec: float) -> list[str]:
    """사후 원장 대조 — 새 읽기 전용 스냅샷(작업자 확정과 섞이지 않는 일관된 시점)에서 건드린 키 전부를 `purge_trial.ledger_mismatches` 로. 비면 일치."""
    sb_keys = sorted({k for f in plan.fixes.values() for k in f.sb_keys})
    ro = make_readonly_db(creds, retry_max_sec)
    try:
        return ro.call_with_retry(lambda cur: ledger_mismatches(cur, plan.infra_id, sb_keys, plan.hourly_keys()))
    finally:
        ro.close()


def confirm(creds: DbCreds, plan: Plan, retry_max_sec: float, chunk_speakers: int = DEFAULT_CHUNK_SPEAKERS) -> tuple[int, dict[str, Any]]:
    """실제 처리. chunk 마다 파일 삭제 → DB 한 트랜잭션. 어느 chunk 든 실패하면 거기서 멈춘다(그 chunk 는 롤백 — 다시 실행하면 이어서 끝난다). 반환 (exit code, 결과)."""
    db = Db(creds, 2, retry_max_sec)
    res: dict[str, Any] = {"chunks_done": 0, "files": Counter(), "db": Counter(), "chunk_tx_sec_max": 0.0}
    try:
        if not db.advisory_lock(f"mark_bad_audio:{plan.infra_id}"):
            plan.blockers.append(f"다른 mark_bad_audio 가 실행 중(advisory lock mark_bad_audio:{plan.infra_id})")
            return EXIT_REFUSED, res
        for fixes in chunk_fixes(plan, chunk_speakers):
            fr = delete_files(plan, fixes)
            res["files"].update(fr)
            if fr["errors"]:
                res["aborted"] = f"파일 삭제 오류 {fr['errors']}건 — 이 chunk 의 DB 는 바꾸지 않았다"
                return EXIT_FAILED, res
            t0 = time.monotonic()
            try:
                d = db.call_with_retry(lambda cur, fixes=fixes: apply_chunk(cur, plan, fixes))
            except MarkAbort as e:
                res["aborted"] = str(e)
                return EXIT_FAILED, res
            except Exception as e:   # 1062 등 — 그 chunk 는 롤백됐다(파일은 이미 지웠다 → 다시 실행하면 「이미 없음」으로 이어진다)
                if isinstance(e, DBUnavailable):
                    raise
                res["aborted"] = f"{type(e).__name__}: {e}"
                return EXIT_FAILED, res
            res["chunk_tx_sec_max"] = max(res["chunk_tx_sec_max"], round(time.monotonic() - t0, 3))
            res["db"].update(d)
            res["chunks_done"] += 1
        bad = post_check(creds, plan, retry_max_sec)
        res["ledger_mismatches"] = bad[:20]
        return (EXIT_FAILED if bad else EXIT_OK), res
    finally:
        db.close()


# ---------------------------------------------------------------- 출력


def _fmt_bytes(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024 or unit == "TiB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024
    return f"{n} B"  # pragma: no cover


def summary(plan: Plan) -> dict[str, Any]:
    """사람·JSON 출력이 같이 쓰는 숫자."""
    ts = plan.targets
    sb = plan.sb_delta()
    tot = {c: sum(d[c] for d in sb.values()) for c in ("synth_sec", "synth_utts", "synth_syllables", "file_bytes", "cheap_pass_unqc_sec")}
    files = Counter(fe.status for fe in plan.files.values())
    return {
        "targets": len(ts), "batches": len(plan.fixes), "speakers": len({t.speaker_id for t in ts}),
        "by_rule": dict(sorted(Counter(t.rule for t in ts).items())), "by_kind": dict(sorted(Counter(t.kind for t in ts).items())),
        "top_speakers": Counter(t.speaker_id for t in ts).most_common(10),
        "skipped": dict(plan.skipped), "skip_examples": plan.skip_examples, "unjudged": plan.unjudged, "limited": plan.limited,
        "files": {"delete": files.get("ok", 0), "bytes": sum(fe.size for fe in plan.files.values() if fe.status == "ok"),
                  "already_gone": files.get("missing", 0), "refused": files.get("refused", 0), "no_path": sum(1 for t in ts if not t.filepath)},
        "agg_speaker_bin": {"keys": len(sb), **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in tot.items()}},
        "agg_worker_hourly_rows": len(plan.hourly_keys()), "agg_daily_days": sorted({str(h.date()) for h, _w in plan.hourly_keys()}),
        "retry_links_to_close": sum(len(v) for v in plan.retry_links.values()), "blockers": plan.blockers,
    }


def render(plan: Plan, rj: AudioRejectCfg, mode: str, chunk_speakers: int, result: dict | None = None) -> str:
    """사람이 읽는 요약."""
    s = summary(plan)
    L = [f"[쓸 수 없는 소리 정리 · {mode}] infra={plan.infra_id} · 저장소 {plan.storage_root}",
         f"규칙(synth_worker.audio_reject): R1 무음 = 유성 프레임 없음 또는 피크 < {rj.silent_peak_dbfs} dBFS · R2 잘림 = 길이 < {rj.min_duration_sec} s 또는"
         f" 길이/추정 < {rj.min_est_ratio} · R3 상한 폭주 = 상한 도달 & 끝 무음 > {rj.runaway_trail_ms} ms"]
    if plan.blockers:
        L.append(f"거부 사유 {len(plan.blockers)}건 (아무것도 하지 않는다):")
        L += [f"  - {b}" for b in plan.blockers[:20]]
    L.append(f"대상 {s['targets']}건 (배치 {s['batches']}개 · 화자 {s['speakers']}명): "
             + (" · ".join(f"{k} {v}" for k, v in s["by_rule"].items()) or "없음"))
    if s["targets"]:
        L.append("  분류(utt_failures.error_kind): " + " · ".join(f"{k} {v}" for k, v in s["by_kind"].items()))
        L.append("  화자 상위: " + ", ".join(f"{k} {v}" for k, v in s["top_speakers"]))
    if plan.skipped:
        L.append(f"건너뜀 {sum(plan.skipped.values())}건 (처리하지 않는다 — 사유를 먼저 확인):")
        L += [f"  - {k}: {v}건 (예: utt {plan.skip_examples.get(k, [])})" for k, v in sorted(plan.skipped.items())]
    if plan.limited:
        L.append(f"--limit 로 이번에 미룬 대상 {plan.limited}건(다음 실행에서 처리)")
    L.append(f"판정 불가(측정값이 빈 synthesized 발화) {plan.unjudged}건 — 건드리지 않는다")
    f = s["files"]
    L.append(f"파일: 지울 것 {f['delete']}개 ({_fmt_bytes(f['bytes'])}) / 이미 없음 {f['already_gone']} / 위험 거부 {f['refused']} / DB 경로 없음 {f['no_path']}")
    a = s["agg_speaker_bin"]
    L.append(f"집계 차감: agg_speaker_bin {a['keys']}키 — 합성 시간 −{a['synth_sec'] / 3600:.4f} h · 합성 발화 −{a['synth_utts']} · 음절 −{a['synth_syllables']}"
             f" · 파일 용량 −{_fmt_bytes(a['file_bytes'])} · 싼 점수 합격 −{a['cheap_pass_unqc_sec']:.2f} s"
             f" / agg_worker_hourly {s['agg_worker_hourly_rows']}행(utt_ok −k · utt_fail +k) / agg_daily {len(s['agg_daily_days'])}일 재계산 / batches {s['batches']}행 재계산")
    L.append(f"utt_failures 새 행 {s['targets']}개(retry_state=requested, requested_by={REQUESTED_BY}) — planner 가 tick 마다 재시도 배치로 만든다"
             + (f" · 재시도 결과였던 발화의 원래 행 {s['retry_links_to_close']}개 done → failed_again" if s["retry_links_to_close"] else ""))
    L.append(f"유지: speaker_text_used(재시도가 키를 이어받는다) · 텍스트 장부 · planned_sec · 화자 · 다른 배치 / 트랜잭션 {len(chunk_fixes(plan, chunk_speakers))}개(화자 {chunk_speakers}명씩)")
    if result:
        L.append("실행 결과: " + json.dumps(result, ensure_ascii=False, default=str))
    elif mode.startswith("DRY") and not plan.empty:
        L.append("→ 실제로 처리하려면 같은 명령에 --confirm")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    """CLI. 기본 dry-run, --confirm 이면 처리."""
    ap = argparse.ArgumentParser(prog="mark_bad_audio", description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--env-file", default=".env")
    ap.add_argument("--confirm", action="store_true", help="실제로 처리한다 (없으면 dry-run — 읽기 전용)")
    ap.add_argument("--json", action="store_true", help="요약을 JSON 으로 출력")
    ap.add_argument("--chunk-speakers", type=int, default=DEFAULT_CHUNK_SPEAKERS, help="트랜잭션 하나에 묶는 화자 수(작게 = 잠금이 짧다)")
    ap.add_argument("--limit", type=int, default=None, help="대상 N건 안팎만(배치 단위로 자른다) — 처음 한 번 작게 돌려 보는 용도")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        cfg = load_config(args.config, env_path=args.env_file)
        creds = load_db_creds(cfg.db.env_prefix)
        if args.chunk_speakers < 1 or (args.limit is not None and args.limit < 1):
            raise ConfigError("--chunk-speakers/--limit", "1 이상이어야 한다")
    except ConfigError as e:
        log.error("설정 오류: %s", e)
        return EXIT_CONFIG
    rj, th = cfg.synth_worker.audio_reject, cfg.thresholds.provisional
    try:
        plan = run_plan(creds, cfg.infra.infra_id, cfg.infra.storage_root, rj, th, cfg.db.retry_max_sec, args.limit)
    except DBUnavailable as e:
        log.error("DB 불가: %s", e)
        return EXIT_DB
    mode = "CONFIRM" if args.confirm else "DRY-RUN (읽기 전용 — 아무것도 바꾸지 않음)"

    def show(result: dict | None = None) -> None:
        print(json.dumps({**summary(plan), "mode": mode, **({"result": result} if result else {})}, ensure_ascii=False, default=str) if args.json
              else render(plan, rj, mode, args.chunk_speakers, result))

    if plan.blockers or plan.empty or not args.confirm:
        show()
        return EXIT_REFUSED if plan.blockers else EXIT_OK
    try:
        code, res = confirm(creds, plan, cfg.db.retry_max_sec, args.chunk_speakers)
    except DBUnavailable as e:
        log.error("DB 불가: %s", e)
        return EXIT_DB
    show(res)
    return code


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
