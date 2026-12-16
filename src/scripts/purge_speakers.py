'화자 지정 합성음 정리'

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, TypeVar

import pymysql
import pymysql.cursors

_SRC = str(Path(__file__).resolve().parents[1])
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from lib import failures, repo  # noqa: E402
from lib.config import AppConfig, DbCreds, load_config, load_db_creds  # noqa: E402
from lib.db import RUNTIME_MIN_SCHEMA_VERSION, Db, is_connection_error  # noqa: E402
from lib.errors import ConfigError, DBUnavailable  # noqa: E402
from lib.storage import FAILED_DIR, SPEAKER_ID_RE, failed_relpath, utt_relpath  # noqa: E402
from scripts import purge_trial as pt  # noqa: E402

log = logging.getLogger("purge_speakers")
T = TypeVar("T")

EXIT_OK, EXIT_CONFIG, EXIT_DB, EXIT_REFUSED, EXIT_FAILED = 0, 2, 3, 4, 5
PHASES = ("deactivate", "cancel", "wait", "delete", "check", "activate", "run", "repair", "drop")
LIVE_STATUS = ("synth_running", "qc_running")       # 점유 중 — 끝날 때까지 기다린다(C)
UNSUPPORTED_STATUS = ("qc_done", "qc_failed")       # QC 단계(미구현) — 역연산 규칙이 없다
LOCK_ERRNOS = (1205, 1213)                          # 잠금 대기 초과 · 교착 — 트랜잭션이 이미 롤백됐다
CANCEL_REASON = "화자 정리(purge_speakers) — 재시도 배치 취소"
CHUNK = pt.CHUNK
TOL = pt.TOL
SB_COLS = pt.SB_COLS
HR_COLS = ("batches", "utt_ok", "utt_fail", "audio_sec", "file_bytes")
DEFAULT_JOURNAL = "output/purge_speakers/journal.jsonl"


class Refused(RuntimeError):
    """거부 — 트랜잭션은 롤백되고 아무것도 바뀌지 않는다(exit 4)."""


class PlanChanged(RuntimeError):
    """계획 이후 DB 가 바뀌었다 — 롤백하고 다시 계획한다."""


class GuardFailed(RuntimeError):
    """커밋 직전 원장 대조 실패 — 롤백(exit 5)."""


class LockTimeout(RuntimeError):
    """잠금 대기 초과·교착이 재시도 뒤에도 계속됐다 — 롤백(exit 4)."""


# ---------------------------------------------------------------- 시험용 주입 지점


POINTS: dict[str, Callable[[], None]] = {}


def _point(name: str) -> None:
    """시험용 주입 지점(경합·중간 실패 재현). 운영에서는 비어 있어 아무것도 하지 않는다."""
    fn = POINTS.get(name)
    if fn is not None:
        fn()


# ---------------------------------------------------------------- 공통 도구


def chunks(seq: Sequence[Any], n: int = CHUNK) -> Iterator[Sequence[Any]]:
    """seq 를 n 개씩."""
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def marks(n: int) -> str:
    """IN (…) 자리표시자 n 개."""
    return ",".join(["%s"] * n)


def _f(x: Any) -> float:
    return float(x) if x is not None else 0.0


def read_speaker_file(path: str | Path) -> list[str]:
    """화자 목록 파일 → id 목록(파일 순서). Raises: ConfigError(없음·형식 위반·중복·빈 목록)."""
    p = Path(path)
    if not p.is_file():
        raise ConfigError("--speaker-file", f"파일 없음: {p}")
    out: list[str] = []
    seen: set[str] = set()
    for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        s = line.split("#", 1)[0].strip()
        if not s:
            continue
        if not SPEAKER_ID_RE.match(s):
            raise ConfigError("--speaker-file", f"{i}행 화자 id 형식 위반: {s!r}")
        if s in seen:
            raise ConfigError("--speaker-file", f"{i}행 중복 화자 id: {s}")
        seen.add(s)
        out.append(s)
    if not out:
        raise ConfigError("--speaker-file", "화자 id 가 하나도 없다")
    return out


def file_sha256(path: str | Path) -> str:
    """파일 sha256(hex)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_rw_db(creds: DbCreds, lock_wait_sec: int, retry_max_sec: float) -> Db:
    """쓰기 세션 풀 — READ COMMITTED(경합 모델 — 모듈 docstring) · 짧은 잠금 대기(작업자 확정을 오래 막지 않게, 넘으면 1205 → 다시 한다)."""
    init = (f"SET SESSION transaction_isolation='READ-COMMITTED', time_zone='+09:00',"
            f" innodb_lock_wait_timeout={max(1, int(lock_wait_sec))}")

    def connect() -> Any:
        return pymysql.connect(host=creds.host, port=creds.port, user=creds.user, password=creds.password,
                               database=creds.database, charset="utf8mb4", autocommit=False,
                               cursorclass=pymysql.cursors.DictCursor, connect_timeout=10, init_command=init)

    return Db(creds, 2, retry_max_sec, connect=connect)


def run_tx(db: Db, fn: Callable[[Any], T], retries: int, backoff_sec: float = 0.5) -> T:
    """fn(cur) 를 한 트랜잭션으로. 잠금 대기 초과·교착(1205·1213)은 롤백된 상태라 처음부터 다시 한다(retries 회 — 넘으면 LockTimeout).

    연결 오류는 `db.retry_max_sec` 동안 다시 한다(넘으면 DBUnavailable). 그 밖의 오류(PlanChanged·Refused·GuardFailed·계정 잠금 등)는 그대로 올린다(롤백은 `db.tx`).
    """
    deadline = time.monotonic() + db.retry_max_sec
    attempt = 0
    while True:
        try:
            with db.tx() as cur:
                return fn(cur)
        except pymysql.err.OperationalError as e:
            code = e.args[0] if e.args else None
            if code in LOCK_ERRNOS:
                attempt += 1
                if attempt > retries:
                    raise LockTimeout(f"잠금 대기 초과·교착 {attempt}회: {e}") from e
                log.warning("잠금 대기 초과·교착(%s) — 롤백, %.1fs 뒤 다시(%d/%d)", code, backoff_sec * attempt, attempt, retries)
                time.sleep(backoff_sec * attempt)
                continue
            if not is_connection_error(e):
                raise
            if time.monotonic() + 1.0 > deadline:
                raise DBUnavailable(f"DB 연결 불가: {e}") from e
            log.warning("DB 연결 오류 — 1s 뒤 다시: %s", e)
            time.sleep(1.0)
        except pymysql.err.InterfaceError as e:
            if time.monotonic() + 1.0 > deadline:
                raise DBUnavailable(f"DB 연결 불가: {e}") from e
            time.sleep(1.0)


def read_only(creds: DbCreds, retry_max_sec: float, fn: Callable[[Any], T]) -> T:
    """읽기 전용 스냅샷 트랜잭션 하나로 fn(cur). 쓰기를 시도하면 MySQL 이 거부한다(1792)."""
    ro = pt.make_readonly_db(creds, retry_max_sec)
    try:
        return ro.call_with_retry(fn)
    finally:
        ro.close()


def schema_version(cur: Any) -> int:
    """schema_meta.schema_version(없으면 0)."""
    cur.execute("SELECT v FROM schema_meta WHERE k='schema_version'")
    r = cur.fetchone()
    return int(r["v"]) if r else 0


# ---------------------------------------------------------------- 원장 대조 (건드린 키만 — 전체를 훑지 않는다)


def sb_rows(cur: Any, speakers: Sequence[str], lock: bool = False) -> dict[tuple[str, int], dict]:
    """그 화자들의 agg_speaker_bin 행. lock 이면 PK 순서로 FOR UPDATE."""
    out: dict[tuple[str, int], dict] = {}
    for part in chunks(sorted(speakers)):
        cur.execute("SELECT speaker_id, bin_id, planned_sec, synth_sec, synth_utts, synth_syllables, file_bytes, cheap_pass_unqc_sec,"
                    f" qc_sec, pass_sec FROM agg_speaker_bin WHERE speaker_id IN ({marks(len(part))}) ORDER BY speaker_id, bin_id"
                    + (" FOR UPDATE" if lock else ""), tuple(part))
        for r in cur.fetchall():
            out[(r["speaker_id"], int(r["bin_id"]))] = r
    return out


def sb_compare(agg: dict[tuple[str, int], dict], led: dict[tuple[str, int], dict[str, float]],
               keys: Sequence[tuple[str, int]], expect: dict[tuple[str, int], dict[str, float]] | None = None) -> list[str]:
    """집계 행 vs 원장(+expect 몫). FLOAT 3열은 상대 TOL, 정수 3열은 정확히. 행이 없는데 원장에 값이 있으면 어긋남."""
    bad: list[str] = []
    for k in keys:
        a, v = agg.get(k), dict(led.get(k) or {c: 0 for c in SB_COLS})
        if expect is not None:
            for c, x in (expect.get(k) or {}).items():
                v[c] = v.get(c, 0) + x
        if a is None:
            if any(v[c] for c in SB_COLS):
                bad.append(f"agg_speaker_bin {k}: 행이 없는데 원장에 값이 있다")
            continue
        for c in ("synth_sec", "planned_sec", "cheap_pass_unqc_sec"):
            av, lv = _f(a[c]), float(v[c])
            if abs(av - lv) > TOL * max(1.0, abs(av), abs(lv)):
                bad.append(f"agg_speaker_bin {k} {c}: 집계 {av} ≠ 원장 {lv}")
        for c in ("synth_utts", "synth_syllables", "file_bytes"):
            if int(a[c]) != int(v[c]):
                bad.append(f"agg_speaker_bin {k} {c}: 집계 {int(a[c])} ≠ 원장 {int(v[c])}")
    return bad


def hourly_ledger(cur: Any, infra: str, keys: Sequence[tuple[datetime, str]]) -> dict[tuple[datetime, str], dict[str, float]]:
    """(시, 작업자)별 synthesized 배치 합(batches·utt_ok·utt_fail·audio_sec·file_bytes) — idx_synth_done 범위로 그 시간만 읽는다."""
    out: dict[tuple[datetime, str], dict[str, float]] = {}
    for hour, worker in keys:
        cur.execute("SELECT COUNT(*) AS n, COALESCE(SUM(n_ok),0) AS ok, COALESCE(SUM(n_failed),0) AS fail, COALESCE(SUM(audio_sec),0) AS sec,"
                    " COALESCE(SUM(file_bytes),0) AS fb FROM batches WHERE infra_id=%s AND status='synthesized' AND worker_id=%s"
                    " AND synth_done_at >= %s AND synth_done_at < %s", (infra, worker, hour, hour + timedelta(hours=1)))
        r = cur.fetchone()
        out[(hour, worker)] = {"batches": int(r["n"]), "utt_ok": int(r["ok"]), "utt_fail": int(r["fail"]), "audio_sec": _f(r["sec"]),
                               "file_bytes": int(r["fb"])}
    return out


def hourly_rows(cur: Any, keys: Sequence[tuple[datetime, str]], lock: bool = False) -> dict[tuple[datetime, str], dict]:
    """agg_worker_hourly 행(키 순서대로 하나씩 — lock 이면 FOR UPDATE)."""
    out: dict[tuple[datetime, str], dict] = {}
    for hour, worker in keys:
        cur.execute("SELECT batches, utt_ok, utt_fail, audio_sec, busy_sec, file_bytes, role FROM agg_worker_hourly WHERE hour=%s AND worker_id=%s"
                    + (" FOR UPDATE" if lock else ""), (hour, worker))
        r = cur.fetchone()
        if r is not None:
            out[(hour, worker)] = r
    return out


def hourly_compare(agg: dict[tuple[datetime, str], dict], led: dict[tuple[datetime, str], dict[str, float]],
                   keys: Sequence[tuple[datetime, str]], expect: dict[tuple[datetime, str], dict[str, float]] | None = None) -> list[str]:
    """시간 행 vs 원장(+expect 몫). 원장에 배치가 없으면 행도 없어야 한다."""
    bad: list[str] = []
    for k in keys:
        a, v = agg.get(k), dict(led[k])
        if expect is not None:
            for c in HR_COLS:
                v[c] = v[c] + (expect.get(k) or {}).get(c, 0)
        tag = f"agg_worker_hourly {k[0]:%Y-%m-%d %H}시 {k[1]}"
        if v["batches"] == 0:
            if a is not None:
                bad.append(f"{tag}: 원장에 배치가 없는데 집계 행이 있다")
            continue
        if a is None:
            bad.append(f"{tag}: 원장에 배치가 있는데 집계 행이 없다")
            continue
        for c in ("batches", "utt_ok", "utt_fail", "file_bytes"):
            if int(a[c]) != int(v[c]):
                bad.append(f"{tag} {c}: 집계 {int(a[c])} ≠ 원장 {int(v[c])}")
        if abs(_f(a["audio_sec"]) - v["audio_sec"]) > TOL * max(1.0, abs(_f(a["audio_sec"])), abs(v["audio_sec"])):
            bad.append(f"{tag} audio_sec: 집계 {a['audio_sec']} ≠ 원장 {v['audio_sec']}")
    return bad


def mismatches(cur: Any, infra: str, sb_keys: Sequence[tuple[str, int]], hr_keys: Sequence[tuple[datetime, str]]) -> list[str]:
    """건드린 키의 집계 == 원장(잠금 없이 읽는다 — 호출자가 스냅샷이나 잠금으로 일관성을 보장한다)."""
    spk = sorted({k[0] for k in sb_keys})
    bad = sb_compare(sb_rows(cur, spk), pt.ledger_speaker_bins(cur, infra, list(sb_keys)), sb_keys) if sb_keys else []
    if hr_keys:
        bad += hourly_compare(hourly_rows(cur, hr_keys), hourly_ledger(cur, infra, hr_keys), hr_keys)
    return bad


# ---------------------------------------------------------------- 경로 규칙 (PS-01 — 행 자신의 표준 경로만 지운다)


def canonical_utt_paths(speaker_id: str, batch_id: int, utt_id: int, audio_subdir: str) -> set[str]:
    """그 발화(화자, 배치, 발화)의 합성 파일이 있을 수 있는 표준 경로 — 지금 위치 `<audio_subdir>/화자/배치/발화.flac` 와 옛 위치(접두 없음). 화자 id 형식 위반이면 빈 집합."""
    try:
        out = {utt_relpath(speaker_id, batch_id, utt_id, "")}
        if audio_subdir:
            out.add(utt_relpath(speaker_id, batch_id, utt_id, audio_subdir))
    except ValueError:
        return set()
    return out


def path_problems(utts: Sequence[tuple[int, str, int, str | None]], fails: Sequence[tuple[int, str, int, str | None]],
                  audio_subdir: str) -> list[str]:
    """DB 에 적힌 경로가 그 행 자신의 표준 경로인지 — utts·fails = [(utt_id, speaker_id, batch_id, 경로)].

    발화 filepath 는 `canonical_utt_paths`, 실패 행 audio_path 는 `storage.failed_relpath(화자, 배치, 발화)` 와 **정확히 같아야** 한다. 형식만 맞는 경로(`inspect_file`)는
    다른 화자의 실제 파일을 가리킬 수 있다 — 그러면 비대상 파일을 지운다(판정 PS-01 g1·g1b 재현). 같은 경로를 두 행 이상이 가리켜도 거부한다.
    """
    bad: list[str] = []
    seen: Counter = Counter()
    for uid, spk, bid, fp in utts:
        if not fp:
            continue
        seen[fp] += 1
        if fp not in canonical_utt_paths(spk, int(bid), int(uid), audio_subdir):
            bad.append(f"utt {uid}: filepath {fp!r} 가 그 발화({spk}/{bid}/{uid})의 표준 경로가 아니다 — 다른 화자 파일일 수 있어 지우지 않는다")
    for uid, spk, bid, ap in fails:
        if not ap:
            continue
        seen[ap] += 1
        try:
            want = failed_relpath(spk, int(bid), int(uid))
        except ValueError:
            want = None
        if ap != want:
            bad.append(f"utt_failures {uid}: audio_path {ap!r} 가 그 행({spk}/{bid}/{uid})의 보관 경로가 아니다 — 다른 화자 파일일 수 있어 지우지 않는다")
    dup = sorted(p for p, n in seen.items() if n > 1)
    if dup:
        bad.append(f"같은 경로를 두 행 이상이 가리킨다 {len(dup)}개 (예: {dup[:3]})")
    return bad


# ---------------------------------------------------------------- 계획 (읽기 전용)


@dataclass
class Plan:
    """대상 화자 묶음의 현재 상태와 지울 것 전체. `build_plan` 이 읽기 전용 스냅샷에서 만든다."""

    infra_id: str
    storage_root: str
    speakers: list[str]
    audio_subdir: str = ""                                           # 표준 경로 판정용(config infra.audio_subdir)
    missing: list[str] = field(default_factory=list)
    other_infra: list[str] = field(default_factory=list)
    active: list[str] = field(default_factory=list)                  # active=1 인 대상
    sha: dict[str, str] = field(default_factory=dict)                # 화자 → 현재 참조 음성 sha256
    batches: dict[int, dict] = field(default_factory=dict)           # 대상 배치 행
    sigs: dict[int, tuple] = field(default_factory=dict)             # batch_id → (상태, 발화 수, 처음, 끝, n_ok, n_failed) — 잠금 뒤 재확인
    batch_status: Counter = field(default_factory=Counter)
    live: list[dict] = field(default_factory=list)                   # 점유 중(synth_running·qc_running)
    n_utts: int = 0
    utt_status: Counter = field(default_factory=Counter)
    synth_sec: float = 0.0                                           # 지울 합성 발화 길이 합
    planned_sec: float = 0.0                                         # 지울 예정(pending·synth_running) 추정 길이 합
    files: list[pt.FileEntry] = field(default_factory=list)
    file_paths: set[str] = field(default_factory=set)
    failure_ids: list[int] = field(default_factory=list)             # 지울 utt_failures 행
    failure_states: Counter = field(default_factory=Counter)
    failure_outside: int = 0                                         # 대상 화자의 실패 행 중 대상 배치 범위 밖(원래 발화가 이미 없는 행)
    used: dict[str, tuple[int, int]] = field(default_factory=dict)   # 화자 → (speaker_no, speaker_text_used 행 수)
    exh: int = 0                                                     # 소진 표시가 있는 대상 수
    sb: dict[tuple[str, int], dict] = field(default_factory=dict)    # 대상 agg_speaker_bin 행
    hourly: dict[tuple[datetime, str], dict[str, float]] = field(default_factory=dict)   # 지울 synthesized 배치의 (시, 작업자) 몫
    hourly_delete: int = 0
    hourly_update: int = 0
    days: list[date] = field(default_factory=list)
    agg_before: dict[str, float] = field(default_factory=dict)       # 인프라 전체 agg_speaker_bin 합
    workers_ref: int = 0
    problems: dict[str, list[str]] = field(default_factory=dict)     # 분류 → 사유 목록(단계별 거부 판단은 blockers_for)

    def add(self, kind: str, msg: str) -> None:
        """문제 하나를 분류별로 적는다."""
        self.problems.setdefault(kind, []).append(msg)

    @property
    def pending_ids(self) -> list[int]:
        """미점유 pending 배치(B 대상)."""
        return sorted(b for b, r in self.batches.items() if r["status"] == "pending")

    @property
    def empty(self) -> bool:
        """지울 것이 없다(D 멱등 — 두 번째 실행). 구간 행이 0 이 아니면 비어 있지 않다(다시 계산할 것이 있다)."""
        zero = all(not any(_f(r[c]) for c in SB_COLS) for r in self.sb.values())
        return (not self.batches and not self.n_utts and not self.failure_ids and not any(n for _no, n in self.used.values())
                and not self.exh and zero)

    def target_agg(self) -> dict[str, float]:
        """대상 화자 agg_speaker_bin 합(6열)."""
        return {c: sum(_f(r[c]) for r in self.sb.values()) for c in SB_COLS}

    def agg_after(self) -> dict[str, float]:
        """정리 뒤 인프라 합 미리보기(대상 몫이 0 이 된다)."""
        t = self.target_agg()
        return {c: max(self.agg_before.get(c, 0.0) - t[c], 0.0) for c in SB_COLS}


def _new_hr() -> dict[str, float]:
    return {"batches": 0, "utt_ok": 0, "utt_fail": 0, "audio_sec": 0.0, "file_bytes": 0}


def build_plan(cur: Any, infra: str, speakers: Sequence[str], storage_root: str, inspect_files: bool = True,
               known: dict[str, pt.FileEntry] | None = None, *, audio_subdir: str) -> Plan:
    """읽기만 한다(호출자가 읽기 전용 스냅샷 트랜잭션의 커서를 준다). known: 이미 검사한 파일(같은 경로는 다시 lstat 하지 않는다).
    audio_subdir: 표준 경로 판정(`path_problems`)에 쓰는 config infra.audio_subdir."""
    plan = Plan(infra, storage_root, list(speakers), audio_subdir)
    spk = list(speakers)
    tset = set(spk)
    # 1) 화자
    seen: dict[str, dict] = {}
    for part in chunks(spk):
        cur.execute(f"SELECT speaker_id, infra_id, active, ref_audio_sha256 FROM speakers WHERE speaker_id IN ({marks(len(part))})", tuple(part))
        for r in cur.fetchall():
            seen[r["speaker_id"]] = r
    plan.missing = [s for s in spk if s not in seen]
    plan.other_infra = [s for s in spk if s in seen and seen[s]["infra_id"] != infra]
    plan.active = [s for s in spk if s in seen and int(seen[s]["active"]) != 0]
    plan.sha = {s: r["ref_audio_sha256"] for s, r in seen.items()}
    if plan.missing:
        plan.add("ids", f"DB 에 없는 화자 {len(plan.missing)}명 (예: {plan.missing[:5]}) — 목록을 확인")
    if plan.other_infra:
        plan.add("ids", f"다른 인프라 화자 {len(plan.other_infra)}명 (예: {plan.other_infra[:5]}) — 이 인프라({infra})에서 지울 수 없다")
    if plan.active:
        plan.add("active", f"active=1 인 대상 {len(plan.active)}명 (예: {plan.active[:5]}) — deactivate 를 먼저(planner 가 다시 배치를 만든다)")
    # 2) 배치
    for part in chunks(spk):
        cur.execute("SELECT batch_id, infra_id, speaker_id, bin_id, status, CAST(est_audio_sec AS DOUBLE) AS est, n_utts, first_utt_id, last_utt_id,"
                    " worker_id, node, gpu_index, attempt, TIMESTAMPDIFF(SECOND, heartbeat_at, NOW()) AS hb_age, synth_done_at,"
                    " CAST(audio_sec AS DOUBLE) AS audio_sec, file_bytes, n_ok, n_failed, CAST(cheap_pass_sec AS DOUBLE) AS cheap_pass_sec"
                    f" FROM batches WHERE speaker_id IN ({marks(len(part))}) ORDER BY batch_id", tuple(part))
        for r in cur.fetchall():
            plan.batches[int(r["batch_id"])] = r
    for bid, b in sorted(plan.batches.items()):
        st = b["status"]
        plan.batch_status[st] += 1
        plan.sigs[bid] = (st, int(b["n_utts"]), int(b["first_utt_id"]), int(b["last_utt_id"]), b["n_ok"], b["n_failed"])
        if b["infra_id"] != infra:
            plan.add("ledger", f"batch {bid}: 다른 인프라({b['infra_id']}) 배치")
        if st in LIVE_STATUS:
            plan.live.append(b)
        elif st in UNSUPPORTED_STATUS:
            plan.add("unsupported", f"batch {bid}: QC 단계({st}) — 이 도구는 합성 단계까지만 역연산한다")
        elif st == "synthesized" and (b["synth_done_at"] is None or not b["worker_id"]):
            plan.add("ledger", f"batch {bid}: synthesized 인데 synth_done_at/worker_id 가 없다 — 시간 집계 키를 알 수 없다")
        if st in ("pending", "synth_running"):
            plan.planned_sec += _f(b["est"])
    # 3) 배치별 발화(PK 범위) — 섞인 발화·파일·합성 시간
    root_real = os.path.realpath(storage_root)
    known = known if known is not None else {}
    per_spk: Counter = Counter()
    ranges: list[tuple[int, int]] = []
    utt_paths: list[tuple[int, str, int, str | None]] = []
    fail_paths: list[tuple[int, str, int, str | None]] = []
    for bid, b in sorted(plan.batches.items()):
        first, last = int(b["first_utt_id"]), int(b["last_utt_id"])
        ranges.append((first, last))
        cur.execute("SELECT utt_id, speaker_id, status, filepath, CAST(duration_sec AS DOUBLE) AS dur FROM utterances"
                    " WHERE utt_id BETWEEN %s AND %s AND batch_id=%s", (first, last, bid))
        us = cur.fetchall()
        if len(us) != int(b["n_utts"]):
            plan.add("ledger", f"batch {bid}: 발화 {len(us)}행 ≠ n_utts {b['n_utts']} — 원장 불일치")
        others = [u for u in us if u["speaker_id"] != b["speaker_id"]]
        if others:
            plan.add("mixed", f"batch {bid}: 대상이 아닌 화자의 발화 {len(others)}개가 섞임 (예: {others[0]['speaker_id']}) — 배치째 지울 수 없다")
        for u in us:
            plan.n_utts += 1
            plan.utt_status[u["status"]] += 1
            if u["speaker_id"] == b["speaker_id"]:
                per_spk[u["speaker_id"]] += 1
            if u["status"] == "synthesized":
                plan.synth_sec += _f(u["dur"])
                if not u["filepath"]:
                    plan.add("ledger", f"utt {u['utt_id']}: synthesized 인데 filepath 가 없다")
            if u["filepath"]:
                plan.file_paths.add(u["filepath"])
                utt_paths.append((int(u["utt_id"]), u["speaker_id"], bid, u["filepath"]))
        if b["status"] == "synthesized" and b["synth_done_at"] is not None and b["worker_id"]:
            h = plan.hourly.setdefault((pt.hour_of(b["synth_done_at"]), b["worker_id"]), _new_hr())
            h["batches"] += 1
            h["utt_ok"] += int(b["n_ok"] or 0)
            h["utt_fail"] += int(b["n_failed"] or 0)
            h["audio_sec"] += _f(b["audio_sec"])
            h["file_bytes"] += int(b["file_bytes"] or 0)
    # 배치 밖 발화(대상 화자인데 대상 배치에 없는 발화) — 인덱스(idx_speaker_bin)만 센다
    for part in chunks(spk):
        cur.execute(f"SELECT speaker_id, COUNT(*) AS n FROM utterances WHERE speaker_id IN ({marks(len(part))}) GROUP BY speaker_id", tuple(part))
        for r in cur.fetchall():
            if int(r["n"]) != per_spk.get(r["speaker_id"], 0):
                plan.add("ledger", f"화자 {r['speaker_id']}: 발화 {int(r['n'])}행 중 대상 배치에 든 것 {per_spk.get(r['speaker_id'], 0)}행 — 배치 밖 발화(원장 불일치)")
    # 4) 실패 행(작은 표 — 잠금 없이 읽어 메모리에서 대조)
    starts = sorted(ranges)
    rev: list[tuple[int, int]] = []                     # 대상 실패 행 → 대상 배치 밖 발화(재시도 연결)
    for part in chunks(spk):
        cur.execute("SELECT utt_id, batch_id, speaker_id, retry_state, retry_utt_id, audio_path FROM utt_failures"
                    f" WHERE speaker_id IN ({marks(len(part))})", tuple(part))
        for r in cur.fetchall():
            plan.failure_ids.append(int(r["utt_id"]))
            plan.failure_states[r["retry_state"]] += 1
            if not any(a <= int(r["utt_id"]) <= z for a, z in starts):
                plan.failure_outside += 1
            if r["audio_path"]:
                plan.file_paths.add(r["audio_path"])
                fail_paths.append((int(r["utt_id"]), r["speaker_id"], int(r["batch_id"]), r["audio_path"]))
            if r["retry_utt_id"] is not None and not any(a <= int(r["retry_utt_id"]) <= z for a, z in starts):
                rev.append((int(r["utt_id"]), int(r["retry_utt_id"])))
    plan.failure_ids.sort()
    for m in path_problems(utt_paths, fail_paths, audio_subdir):        # PS-01: 형식이 아니라 「그 행 자신의 경로」인가
        plan.add("path", m)
    cur.execute("SELECT utt_id, speaker_id, retry_utt_id FROM utt_failures WHERE retry_utt_id IS NOT NULL")
    dangling = [int(r["utt_id"]) for r in cur.fetchall() if r["speaker_id"] not in tset
                and any(a <= int(r["retry_utt_id"]) <= z for a, z in starts)]
    if dangling:
        plan.add("dangling", f"대상이 아닌 화자의 실패 행 {len(dangling)}건이 지울 발화를 재시도 발화로 가리킨다 (utt_id 예: {dangling[:5]}) — 먼저 확인")
    if rev:                                             # PS-03: 반대 방향 — 대상 실패 행이 대상이 아닌 화자의 발화를 가리킨다
        owner: dict[int, str] = {}
        for part in chunks(sorted({x for _f1, x in rev})):
            cur.execute(f"SELECT utt_id, speaker_id FROM utterances WHERE utt_id IN ({marks(len(part))})", tuple(part))
            owner.update({int(r["utt_id"]): r["speaker_id"] for r in cur.fetchall()})
        foreign = [f for f, x in rev if x in owner and owner[x] not in tset]
        if foreign:
            plan.add("dangling_rev", f"대상 실패 행 {len(foreign)}건이 대상이 아닌 화자의 발화를 재시도 발화로 가리킨다 (utt_id 예: {foreign[:5]}) — 먼저 확인")
    # 5) 파일 검사(지울 목록 — DB 에 적힌 경로만)
    if inspect_files:
        for rel in sorted(plan.file_paths):
            e = known.get(rel) or pt.inspect_file(root_real, rel)
            known[rel] = e
            plan.files.append(e)
            if e.status == "refused":
                plan.add("path", f"위험 경로 거부: {rel!r} — {e.reason}")
    # 6) 읽은 기록 · 소진 표시
    for part in chunks(spk):
        cur.execute(f"SELECT speaker_id, speaker_no, exh_lines FROM speaker_keys WHERE speaker_id IN ({marks(len(part))})", tuple(part))
        for r in cur.fetchall():
            cur.execute("SELECT COUNT(*) AS n FROM speaker_text_used WHERE speaker_no=%s", (int(r["speaker_no"]),))
            plan.used[r["speaker_id"]] = (int(r["speaker_no"]), int(cur.fetchone()["n"]))
            plan.exh += r["exh_lines"] is not None
    # 7) 집계
    plan.sb = sb_rows(cur, spk)
    qc = [k for k, r in plan.sb.items() if _f(r["qc_sec"]) or _f(r["pass_sec"])]
    if qc:
        plan.add("unsupported", f"agg_speaker_bin 의 qc_sec·pass_sec 에 값이 있는 대상 키 {len(qc)}개 (예: {qc[:3]}) — QC 단계 역연산 규칙이 없다")
    hagg = hourly_rows(cur, sorted(plan.hourly))
    for k, d in plan.hourly.items():
        a = hagg.get(k)
        if a is None or int(a["batches"]) < int(d["batches"]):
            plan.add("premismatch_hourly", f"agg_worker_hourly ({k[0]:%Y-%m-%d %H}시, {k[1]}) 행이 없거나 batches 가 모자란다 — 원장 불일치 → repair")
        elif int(a["batches"]) == int(d["batches"]):
            plan.hourly_delete += 1
        else:
            plan.hourly_update += 1
    plan.days = sorted({h.date() for h, _w in plan.hourly})
    pre = mismatches(cur, infra, sorted(plan.sb), [])
    if pre:
        plan.add("premismatch", f"정리 전부터 집계가 원장과 어긋난 키 {len(pre)}건 (예: {' | '.join(pre[:3])}) — 원인을 먼저 확인(자동 복구 없음)")
    pre_h = mismatches(cur, infra, [], sorted(plan.hourly))
    if pre_h:
        plan.add("premismatch_hourly", f"정리 전부터 시간 집계가 원장과 어긋난 키 {len(pre_h)}건 (예: {' | '.join(pre_h[:3])})"
                                       " — 작업자 확정이 정각 경계에서 갈린 것이면 `repair` 로 원장에 맞춘 뒤 다시")
    cur.execute("SELECT COALESCE(SUM(planned_sec),0) AS planned_sec, COALESCE(SUM(synth_sec),0) AS synth_sec,"
                " COALESCE(SUM(synth_utts),0) AS synth_utts, COALESCE(SUM(synth_syllables),0) AS synth_syllables,"
                " COALESCE(SUM(file_bytes),0) AS file_bytes, COALESCE(SUM(cheap_pass_unqc_sec),0) AS cheap_pass_unqc_sec"
                " FROM agg_speaker_bin WHERE infra_id=%s", (infra,))
    plan.agg_before = {k: float(v) for k, v in cur.fetchone().items()}
    ids = sorted(plan.batches)
    for part in chunks(ids):
        cur.execute(f"SELECT COUNT(*) AS n FROM workers WHERE current_batch_id IN ({marks(len(part))})", tuple(part))
        plan.workers_ref += int(cur.fetchone()["n"])
    return plan


PHASE_PROBLEMS = {
    "deactivate": ("ids",),
    "cancel": ("ids", "active", "mixed", "dangling"),
    "wait": ("ids", "active"),
    "delete": ("ids", "active", "mixed", "ledger", "unsupported", "path", "dangling", "dangling_rev", "premismatch", "premismatch_hourly", "live"),
    "repair": ("ids",),
}


def blockers_for(plan: Plan, phase: str) -> list[str]:
    """그 단계를 거부할 사유. 점유 배치는 D 에서만 거부 사유다(B 는 건너뛰고 C 는 기다린다)."""
    out: list[str] = []
    for kind in PHASE_PROBLEMS.get(phase, ("ids",)):
        if kind == "live":
            if plan.live:
                out.append(f"점유 중인 배치 {len(plan.live)}개가 남은 채 삭제 단계 — wait 로 끝날 때까지 기다린 뒤 다시"
                           f" (예: {', '.join(str(b['batch_id']) + '(' + str(b['status']) + ')' for b in plan.live[:5])})")
            continue
        out += plan.problems.get(kind, [])
    return out


def run_plan(creds: DbCreds, infra: str, speakers: Sequence[str], storage_root: str, retry_max_sec: float,
             inspect_files: bool = True, known: dict[str, pt.FileEntry] | None = None, *, audio_subdir: str) -> Plan:
    """읽기 전용 세션·스냅샷 1개로 계획."""
    return read_only(creds, retry_max_sec,
                     lambda cur: build_plan(cur, infra, speakers, storage_root, inspect_files, known, audio_subdir=audio_subdir))


# ---------------------------------------------------------------- A · F (활성)


def apply_active(cur: Any, infra: str, speakers: Sequence[str], value: int) -> int:
    """speakers.active 를 value 로(이미 그 값인 행은 그대로 — 멱등). 바뀐 행 수."""
    n = 0
    for part in chunks(list(speakers)):
        cur.execute(f"UPDATE speakers SET active=%s WHERE infra_id=%s AND speaker_id IN ({marks(len(part))}) AND active<>%s",
                    (int(value), infra, *part, int(value)))
        n += cur.rowcount
    return n


def expected_refs(path: str, cfg: AppConfig, speakers: Sequence[str]) -> tuple[dict[str, str], list[str]]:
    """refs.jsonl(E 에 쓴 파일) → {화자: 그 줄이 가리키는 파일의 sha256}. 경로 해석은 등록과 같다(`register_speakers.parse_ref` — audio 상대경로는 파일 위치 기준).

    대상 화자만 본다. 반환 (sha, 문제 목록 — 없는 화자·읽기 실패).
    """
    from scripts import register_speakers as rs  # soundfile 을 쓰는 모듈 — 이 단계에서만 읽는다

    base = os.path.dirname(os.path.abspath(path))
    want = set(speakers)
    sha: dict[str, str] = {}
    probs: list[str] = []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            ref, _dur, _via = rs.parse_ref(json.loads(line), cfg.tts.prompt_mode, True, base, [])
        except (ValueError, TypeError, json.JSONDecodeError) as e:
            probs.append(f"refs {i}행: {e}")
            continue
        if ref.speaker_id in want:
            sha[ref.speaker_id] = rs.read_audio(ref.ref_audio_path or "").sha256
    missing = [s for s in speakers if s not in sha]
    if missing:
        probs.append(f"refs 에 없는 대상 {len(missing)}명 (예: {missing[:5]})")
    return sha, probs


def apply_activate(cur: Any, infra: str, speakers: Sequence[str], want_sha: dict[str, str], bin_ids: Sequence[int]) -> int:
    """F: 화자 행 잠금 → sha256 = 새 파일 · 배치 0 · 구간 행 다 있음 → active=1. 하나라도 아니면 Refused(롤백)."""
    rows: dict[str, dict] = {}
    for part in chunks(sorted(speakers)):
        cur.execute(f"SELECT speaker_id, infra_id, ref_audio_sha256 FROM speakers WHERE speaker_id IN ({marks(len(part))}) FOR UPDATE", tuple(part))
        rows.update({r["speaker_id"]: r for r in cur.fetchall()})
    bad = [s for s in speakers if s not in rows or rows[s]["infra_id"] != infra or rows[s]["ref_audio_sha256"] != want_sha.get(s)]
    if bad:
        raise Refused(f"참조 음성이 refs 파일과 다른(교체 등록 전) 대상 {len(bad)}명 (예: {bad[:5]}) — register_speakers --replace 를 먼저")
    n_b = 0
    for part in chunks(list(speakers)):
        cur.execute(f"SELECT COUNT(*) AS n FROM batches WHERE speaker_id IN ({marks(len(part))})", tuple(part))
        n_b += int(cur.fetchone()["n"])
    if n_b:
        raise Refused(f"대상 화자에 배치 {n_b}개가 남아 있다 — cancel/wait/delete 를 다시")
    n_used = n_exh = 0
    for part in chunks(list(speakers)):
        cur.execute("SELECT COUNT(*) AS n FROM speaker_text_used t JOIN speaker_keys k ON k.speaker_no=t.speaker_no"
                    f" WHERE k.speaker_id IN ({marks(len(part))})", tuple(part))
        n_used += int(cur.fetchone()["n"])
        cur.execute(f"SELECT COUNT(*) AS n FROM speaker_keys WHERE speaker_id IN ({marks(len(part))}) AND exh_lines IS NOT NULL", tuple(part))
        n_exh += int(cur.fetchone()["n"])
    if n_used or n_exh:
        raise Refused(f"대상 화자에 읽은 기록 {n_used}행·소진 표시 {n_exh}개가 남아 있다 — delete 를 다시(B 만 하고 멈춘 상태)")
    have = set(sb_rows(cur, speakers))
    lack = [(s, b) for s in speakers for b in bin_ids if (s, b) not in have]
    if lack:
        raise Refused(f"구간 행(agg_speaker_bin)이 없는 대상 키 {len(lack)}개 (예: {lack[:3]}) — planner 가 그 화자를 못 본다")
    return apply_active(cur, infra, speakers, 1)


# ---------------------------------------------------------------- drop (재등록하지 않는 화자 — 화자 행까지 지운다)

# speakers 를 화자 id 로 가리키는 표(스키마 v7 — 외래 키 제약은 없다. 시험 `test_drop_reference_map_is_complete` 가 information_schema 로 이 목록을 고정한다).
# drop 은 앞 넷에 행이 남아 있으면 거부하고, 뒤 셋(화자 자신의 행)만 지운다. speaker_text_used 는 speaker_keys.speaker_no 로 이어진다(행이 남으면 거부).
DROP_REFUSE_TABLES = ("batches", "utterances", "utt_failures", "speaker_text_used")
DROP_DELETE_TABLES = ("agg_speaker_bin", "speaker_keys", "speakers")
# (v8, LLD v1.36) 품질 평가 측정 기록 — 화자가 지워져도 이력으로 남긴다(읽지도 지우지도 않는다. 발화는 delete 단계에서 지워져 qc_samples 는 JOIN 에서 빠질 뿐 — `qc_report` 가 orphans 로 센다).
# 시험 `test_drop_reference_map_is_complete` 가 셋을 합쳐 information_schema 와 대조한다.
DROP_KEEP_TABLES = ("qc_samples", "qc_speaker_roll")


def drop_facts(cur: Any, infra: str, speakers: Sequence[str], lock: bool = False) -> dict[str, Any]:
    """drop 의 계획·재확인(lock 이면 화자 행·구간 행을 FOR UPDATE). 없는 화자는 「이미 없음」(멱등) — 거부 사유가 아니다."""
    info: dict[str, dict] = {}
    for part in chunks(sorted(speakers)):
        cur.execute("SELECT speaker_id, infra_id, active, ref_audio_sha256, LENGTH(ref_audio_blob) AS blob_bytes, ref_audio_format, ref_audio_path"
                    f" FROM speakers WHERE speaker_id IN ({marks(len(part))}) ORDER BY speaker_id" + (" FOR UPDATE" if lock else ""), tuple(part))
        info.update({r["speaker_id"]: r for r in cur.fetchall()})
    present = [x for x in speakers if x in info]
    probs: list[str] = []
    other = [x for x in present if info[x]["infra_id"] != infra]
    if other:
        probs.append(f"다른 인프라 화자 {len(other)}명 (예: {other[:5]}) — 이 인프라({infra})에서 지울 수 없다")
    act = [x for x in present if int(info[x]["active"]) != 0]
    if act:
        probs.append(f"active=1 인 대상 {len(act)}명 (예: {act[:5]}) — deactivate·delete 를 먼저")
    res = residual(cur, present) if present else {}
    left = {t: res.get(t, 0) for t in DROP_REFUSE_TABLES}
    left["speaker_keys_exhausted"] = res.get("speaker_keys_exhausted", 0)
    if any(left.values()):
        probs.append(f"대상에 합성 기록이 남아 있다 {dict((k, v) for k, v in left.items() if v)} — delete 를 먼저(점유 배치면 wait)")
    agg = sb_rows(cur, present, lock=lock) if present else {}
    nz = sorted(k for k, r in agg.items() if any(_f(r[c]) for c in (*SB_COLS, "qc_sec", "pass_sec")))
    if nz:
        probs.append(f"0 이 아닌 구간 행 {len(nz)}개 (예: {nz[:3]}) — delete 를 먼저")
    return {"present": [{k: info[x][k] for k in ("speaker_id", "active", "ref_audio_sha256", "blob_bytes", "ref_audio_format", "ref_audio_path")}
                        for x in present],
            "absent": [x for x in speakers if x not in info], "agg_rows": len(agg), "problems": probs}


def apply_drop(cur: Any, infra: str, speakers: Sequence[str]) -> dict[str, Any]:
    """한 트랜잭션: 화자 행·구간 행 FOR UPDATE + 재확인(비활성·합성 기록 0·구간 행 0) → 구간 행 → speaker_keys → speakers 삭제(모두 화자 id 로만 — PK·유일 키)."""
    f = drop_facts(cur, infra, speakers, lock=True)
    if f["problems"]:
        raise Refused(" | ".join(f["problems"]))
    _point("drop_after_check")
    ids = [x["speaker_id"] for x in f["present"]]
    if not ids:
        return {"dropped": [], "absent": f["absent"], "agg_rows_deleted": 0, "key_rows_deleted": 0}
    n_agg = n_key = n_spk = 0
    for part in chunks(ids):
        ph = marks(len(part))
        cur.execute(f"DELETE FROM agg_speaker_bin WHERE speaker_id IN ({ph})", tuple(part))
        n_agg += cur.rowcount
        cur.execute(f"DELETE FROM speaker_keys WHERE speaker_id IN ({ph})", tuple(part))
        n_key += cur.rowcount
        cur.execute(f"DELETE FROM speakers WHERE speaker_id IN ({ph}) AND infra_id=%s AND active=0", (*part, infra))
        n_spk += cur.rowcount
    if n_spk != len(ids) or n_agg != f["agg_rows"]:
        raise PlanChanged(f"삭제 행 수가 잠근 행과 다르다(speakers {n_spk}/{len(ids)} · agg_speaker_bin {n_agg}/{f['agg_rows']})")
    return {"dropped": f["present"], "absent": f["absent"], "agg_rows_deleted": n_agg, "key_rows_deleted": n_key}


# ---------------------------------------------------------------- B (pending 취소)


def lock_sb(cur: Any, speakers: Sequence[str]) -> list[tuple[str, int]]:
    """그 화자들의 agg_speaker_bin 행을 PK 순서로 잠근다. 잠근 키 목록."""
    return sorted(sb_rows(cur, speakers, lock=True))


def recompute_sb(cur: Any, infra: str, keys: Sequence[tuple[str, int]]) -> None:
    """잠근 agg_speaker_bin 키의 6열을 원장 합으로 덮어쓴다(차감하지 않는다 — PT-01). 원장 읽기는 RC 현재 읽기(경합 모델)."""
    led = pt.ledger_speaker_bins(cur, infra, list(keys))
    _point("sb_after_ledger")
    for spk, b in keys:
        v = led[(spk, b)]
        cur.execute("UPDATE agg_speaker_bin SET planned_sec=%s, synth_sec=%s, synth_utts=%s, synth_syllables=%s, file_bytes=%s,"
                    " cheap_pass_unqc_sec=%s WHERE speaker_id=%s AND bin_id=%s",
                    (v["planned_sec"], v["synth_sec"], v["synth_utts"], v["synth_syllables"], v["file_bytes"], v["cheap_pass_unqc_sec"], spk, b))


def apply_cancel(cur: Any, infra: str, speakers: Sequence[str]) -> dict[str, int]:
    """B 한 트랜잭션: 미점유 pending 배치 잠금(SKIP LOCKED) → 비활성·원장 확인 → 재시도 연결 닫기 → 발화·배치 삭제 → agg_speaker_bin 재계산 → 대조."""
    spk = list(speakers)
    cur.execute("SELECT batch_id, speaker_id, n_utts, first_utt_id, last_utt_id FROM batches FORCE INDEX (idx_speaker_bin)"
                f" WHERE speaker_id IN ({marks(len(spk))}) AND infra_id=%s AND status='pending' FOR UPDATE SKIP LOCKED",
                (*spk, infra))
    bs = cur.fetchall()
    if not bs:
        return {"cancelled_batches": 0, "cancelled_utts": 0, "retry_links_closed": 0}
    cur.execute(f"SELECT speaker_id FROM speakers WHERE speaker_id IN ({marks(len(spk))}) AND active<>0", tuple(spk))
    act = [r["speaker_id"] for r in cur.fetchall()]
    if act:
        raise Refused(f"active=1 인 대상 {len(act)}명 (예: {act[:5]}) — deactivate 를 먼저")
    keys = lock_sb(cur, sorted({b["speaker_id"] for b in bs}))
    pre = sb_compare(sb_rows(cur, [k[0] for k in keys]), pt.ledger_speaker_bins(cur, infra, keys), keys)
    if pre:
        raise Refused("정리 전부터 집계가 원장과 어긋난 키: " + " | ".join(pre[:3]))
    for b in bs:
        cur.execute("SELECT speaker_id, status, COUNT(*) AS n FROM utterances WHERE utt_id BETWEEN %s AND %s AND batch_id=%s GROUP BY speaker_id, status",
                    (b["first_utt_id"], b["last_utt_id"], b["batch_id"]))
        g = cur.fetchall()
        if sum(int(r["n"]) for r in g) != int(b["n_utts"]) or any(r["speaker_id"] != b["speaker_id"] or r["status"] != "planned" for r in g):
            raise Refused(f"batch {b['batch_id']}: pending 인데 발화가 planned 가 아니거나 다른 화자가 섞였거나 수가 다르다 — 원장 불일치")
    # 재시도 배치였다면 원래 실패 행(queued)이 지울 발화를 가리킨다 → 닫는다(PK 로만 갱신 — 잠그며 훑지 않는다)
    cur.execute("SELECT utt_id, speaker_id, retry_utt_id FROM utt_failures WHERE retry_state='queued' AND retry_utt_id IS NOT NULL")
    links: list[int] = []
    foreign: list[int] = []
    for r in cur.fetchall():
        b = next((b for b in bs if int(b["first_utt_id"]) <= int(r["retry_utt_id"]) <= int(b["last_utt_id"])), None)
        if b is None:
            continue
        (links if r["speaker_id"] == b["speaker_id"] else foreign).append(int(r["utt_id"]))
    if foreign:                                          # PS-02: 비대상 화자 행은 바꾸지 않는다(D 의 dangling 거부와 같은 규칙)
        raise Refused(f"대상이 아닌 화자의 실패 행 {len(foreign)}건이 취소할 발화를 재시도 발화로 가리킨다 (utt_id 예: {foreign[:5]}) — 먼저 확인")
    closed = 0
    for part in chunks(links):
        cur.execute(f"UPDATE utt_failures SET retry_utt_id=NULL, {failures.REFUSE_SQL} WHERE retry_state='queued' AND utt_id IN ({marks(len(part))})",
                    (failures.REFUSE_PREFIX, CANCEL_REASON, failures.ORIGIN_SEP, failures.ORIGIN_SEP, *part))
        closed += cur.rowcount
    n_u = 0
    for b in bs:
        cur.execute("DELETE FROM utterances WHERE utt_id BETWEEN %s AND %s AND batch_id=%s", (b["first_utt_id"], b["last_utt_id"], b["batch_id"]))
        n_u += cur.rowcount
    ids = [int(b["batch_id"]) for b in bs]
    n_b = 0
    for part in chunks(ids):
        cur.execute(f"DELETE FROM batches WHERE batch_id IN ({marks(len(part))}) AND status='pending'", tuple(part))
        n_b += cur.rowcount
    if n_b != len(ids):
        raise PlanChanged(f"batches 삭제 {n_b}행 ≠ 잠근 {len(ids)}행")
    recompute_sb(cur, infra, keys)
    bad = mismatches(cur, infra, keys, [])
    if bad:
        raise GuardFailed("원장 대조 실패 — 롤백: " + " | ".join(bad[:5]))
    return {"cancelled_batches": n_b, "cancelled_utts": n_u, "retry_links_closed": closed}


def do_cancel(db: Db, infra: str, speakers: Sequence[str], group_size: int, retries: int) -> dict[str, int]:
    """B 를 화자 묶음마다 한 트랜잭션으로."""
    tot: Counter = Counter()
    for g in chunks(list(speakers), max(1, group_size)):
        tot.update(run_tx(db, lambda cur, g=g: apply_cancel(cur, infra, g), retries))
    return dict(tot) or {"cancelled_batches": 0, "cancelled_utts": 0, "retry_links_closed": 0}


# ---------------------------------------------------------------- C (대기)


def live_batches(cur: Any, speakers: Sequence[str]) -> list[dict]:
    """대상 화자의 점유 배치(synth_running·qc_running)와 heartbeat 나이."""
    out: list[dict] = []
    for part in chunks(list(speakers)):
        cur.execute("SELECT batch_id, speaker_id, status, worker_id, TIMESTAMPDIFF(SECOND, heartbeat_at, NOW()) AS hb_age FROM batches"
                    f" WHERE speaker_id IN ({marks(len(part))}) AND status IN ({marks(len(LIVE_STATUS))}) ORDER BY batch_id", (*part, *LIVE_STATUS))
        out += list(cur.fetchall())
    return out


def do_wait(creds: DbCreds, db: Db | None, cfg: AppConfig, speakers: Sequence[str], wait_sec: float, poll_sec: float,
            group_size: int, retries: int, clock: Callable[[], float] = time.monotonic,
            sleep: Callable[[float], None] = time.sleep) -> tuple[int, dict[str, Any]]:
    """C: 점유 배치가 0 이 될 때까지. db 가 있으면(--confirm) 매 회 B. (exit, 결과)."""
    t0 = clock()
    polls = 0
    cancelled: Counter = Counter()
    while True:
        if db is not None:
            cancelled.update(do_cancel(db, cfg.infra.infra_id, speakers, group_size, retries))
        live = read_only(creds, cfg.db.retry_max_sec, lambda cur: live_batches(cur, speakers))
        polls += 1
        waited = clock() - t0
        res = {"polls": polls, "waited_sec": round(waited, 1), "live": len(live), "cancelled": dict(cancelled),
               "live_sample": [{k: (str(v) if k == "batch_id" else v) for k, v in b.items()} for b in live[:10]]}
        if not live:
            return EXIT_OK, res
        log.info("점유 배치 %d개 대기 중(%.0fs 경과, 예: %s)", len(live), waited,
                 ", ".join(f"{b['batch_id']}({b['status']}, hb {b['hb_age']}s 전)" for b in live[:5]))
        if waited + poll_sec > wait_sec:
            res["timeout"] = True
            return EXIT_REFUSED, res
        sleep(poll_sec)


# ---------------------------------------------------------------- D (삭제)


def apply_delete(cur: Any, gp: Plan) -> dict[str, int]:
    """D 한 트랜잭션(화자 묶음 하나) — 순서·잠금은 모듈 docstring. 어긋나면 PlanChanged(다시 계획)·Refused(거부)·GuardFailed(대조 실패)."""
    infra, spk = gp.infra_id, list(gp.speakers)
    done: dict[str, int] = {}
    # 1) 대상 배치 전부 잠금 + 계획과 같은지
    got: dict[int, tuple] = {}
    for part in chunks(spk):
        cur.execute("SELECT batch_id, status, n_utts, first_utt_id, last_utt_id, n_ok, n_failed FROM batches FORCE INDEX (idx_speaker_bin)"
                    f" WHERE speaker_id IN ({marks(len(part))}) FOR UPDATE", tuple(part))   # 인덱스로 대상 행만 잠근다(PK 로 훑으며 남의 행에서 기다리지 않게)
        for r in cur.fetchall():
            got[int(r["batch_id"])] = (r["status"], int(r["n_utts"]), int(r["first_utt_id"]), int(r["last_utt_id"]), r["n_ok"], r["n_failed"])
    if got != gp.sigs:
        diff = sorted(b for b in set(got) | set(gp.sigs) if got.get(b) != gp.sigs.get(b))
        raise PlanChanged(f"계획 이후 배치가 바뀜 {len(diff)}개 (예: {diff[:5]})")
    cur.execute(f"SELECT speaker_id FROM speakers WHERE speaker_id IN ({marks(len(spk))}) AND active<>0", tuple(spk))
    act = [r["speaker_id"] for r in cur.fetchall()]
    if act:
        raise Refused(f"active=1 인 대상 {len(act)}명 (예: {act[:5]}) — 삭제 단계 거부")
    live = [b for b, s in got.items() if s[0] in LIVE_STATUS or s[0] in UNSUPPORTED_STATUS]
    if live:
        raise Refused(f"점유·QC 단계 배치 {len(live)}개 (예: {live[:5]}) — 삭제 단계 거부")
    _point("after_batch_lock")
    # 2) 파일 목록 재확인(잠금 뒤) — 그 행 자신의 표준 경로인지(PS-01) · 채택 처리가 그 사이 소리를 옮겼으면 새 경로가 계획 밖이다
    utt_paths: list[tuple[int, str, int, str | None]] = []
    for bid, (_st, _n, first, last, _ok, _nf) in got.items():
        cur.execute("SELECT utt_id, speaker_id, filepath FROM utterances WHERE utt_id BETWEEN %s AND %s AND batch_id=%s AND filepath IS NOT NULL",
                    (first, last, bid))
        utt_paths += [(int(r["utt_id"]), r["speaker_id"], bid, r["filepath"]) for r in cur.fetchall()]
    cur.execute(f"SELECT utt_id, batch_id, speaker_id, audio_path FROM utt_failures WHERE speaker_id IN ({marks(len(spk))})", tuple(spk))
    frows = cur.fetchall()
    fail_paths = [(int(r["utt_id"]), r["speaker_id"], int(r["batch_id"]), r["audio_path"]) for r in frows if r["audio_path"]]
    bad_paths = path_problems(utt_paths, fail_paths, gp.audio_subdir)
    if bad_paths:
        raise Refused("위험 경로(잠근 뒤 재확인): " + " | ".join(bad_paths[:3]))
    paths = {t[3] for t in utt_paths} | {t[3] for t in fail_paths}
    fids = sorted(int(r["utt_id"]) for r in frows)
    if not paths <= gp.file_paths:
        raise PlanChanged(f"계획 이후 파일 목록이 바뀜 (예: {sorted(paths - gp.file_paths)[:3]})")
    if fids != gp.failure_ids:
        raise PlanChanged("계획 이후 실패 행이 바뀜")
    # 3) 대상 agg_speaker_bin 잠금 + 정리 전 대조
    keys = lock_sb(cur, spk)
    pre = sb_compare(sb_rows(cur, spk), pt.ledger_speaker_bins(cur, infra, keys), keys)
    if pre:
        raise Refused("정리 전부터 집계가 원장과 어긋난 키: " + " | ".join(pre[:3]))
    # 4) 원장 행 삭제 — 모두 PK·PK 앞부분 범위(대상 행만 잠근다)
    n_utt = 0
    for bid, (_st, _n, first, last, _ok, _nf) in sorted(got.items()):
        cur.execute("DELETE FROM utterances WHERE utt_id BETWEEN %s AND %s AND batch_id=%s", (first, last, bid))
        n_utt += cur.rowcount
    if n_utt != gp.n_utts:
        raise PlanChanged(f"utterances 삭제 {n_utt}행 ≠ 계획 {gp.n_utts}행")
    done["utterances"] = n_utt
    n_f = 0
    for part in chunks(fids):
        cur.execute(f"DELETE FROM utt_failures WHERE utt_id IN ({marks(len(part))})", tuple(part))
        n_f += cur.rowcount
    if n_f != len(fids):
        raise PlanChanged(f"utt_failures 삭제 {n_f}행 ≠ 계획 {len(fids)}행")
    done["utt_failures"] = n_f
    n_used = 0
    for s, (no, cnt) in sorted(gp.used.items()):
        cur.execute("DELETE FROM speaker_text_used WHERE speaker_no=%s", (no,))
        if cur.rowcount != cnt:
            raise PlanChanged(f"speaker_text_used({s}) 삭제 {cur.rowcount}행 ≠ 계획 {cnt}행")
        n_used += cur.rowcount
    done["speaker_text_used"] = n_used
    cur.execute(f"UPDATE speaker_keys SET exh_lines=NULL WHERE speaker_id IN ({marks(len(spk))}) AND exh_lines IS NOT NULL", tuple(spk))
    done["speaker_keys_exhausted_cleared"] = cur.rowcount
    ids = sorted(got)
    n_b = 0
    for part in chunks(ids):
        cur.execute(f"DELETE FROM batches WHERE batch_id IN ({marks(len(part))})", tuple(part))
        n_b += cur.rowcount
        cur.execute(f"UPDATE workers SET current_batch_id=NULL WHERE current_batch_id IN ({marks(len(part))})", tuple(part))
    if n_b != len(ids):
        raise PlanChanged(f"batches 삭제 {n_b}행 ≠ 계획 {len(ids)}행")
    done["batches"] = n_b
    # 5) agg_speaker_bin 재계산(행 유지 — 교체 경로가 다시 만들지 않는다)
    recompute_sb(cur, infra, keys)
    done["agg_speaker_bin_keys"] = len(keys)
    # 6) 시간 행 — 마지막에 잠근다(작업자 확정이 기다리는 시간을 짧게)
    hkeys = sorted(gp.hourly)
    _point("before_hourly_lock")
    hrows = hourly_rows(cur, hkeys, lock=True)
    led = hourly_ledger(cur, infra, hkeys)      # RC 현재 읽기 — 우리 삭제는 보이고, 진행 중인 남의 확정은 안 보인다(그쪽은 우리 잠금을 기다린다)
    pre_h = hourly_compare(hrows, led, hkeys, expect=gp.hourly)
    if pre_h:
        raise Refused("정리 전부터 시간 집계가 원장과 어긋난 키(정각 경계 갈림이면 repair 뒤 다시): " + " | ".join(pre_h[:3]))
    _point("after_hourly_ledger")
    n_hdel = 0
    for k in hkeys:
        hour, worker = k
        v = led[k]
        if v["batches"] == 0:
            cur.execute("DELETE FROM agg_worker_hourly WHERE hour=%s AND worker_id=%s", (hour, worker))
            n_hdel += cur.rowcount
            continue
        rem, gone, old = v["audio_sec"], float(gp.hourly[k]["audio_sec"]), _f(hrows[k]["busy_sec"])
        busy = old * rem / (rem + gone) if rem + gone > 0 else old
        cur.execute("UPDATE agg_worker_hourly SET batches=%s, utt_ok=%s, utt_fail=%s, audio_sec=%s, busy_sec=%s, file_bytes=%s"
                    " WHERE hour=%s AND worker_id=%s",
                    (int(v["batches"]), int(v["utt_ok"]), int(v["utt_fail"]), v["audio_sec"], busy, int(v["file_bytes"]), hour, worker))
    done["agg_worker_hourly_deleted"] = n_hdel
    done["agg_worker_hourly_updated"] = len(hkeys) - n_hdel
    # 7) 일별 — hourly 다음 순서(채택 처리와 같다)
    if gp.days:
        cur.execute(f"SELECT day FROM agg_daily WHERE infra_id=%s AND day IN ({marks(len(gp.days))}) ORDER BY day FOR UPDATE", (infra, *gp.days))
        cur.fetchall()
        repo.refresh_agg_daily_cur(cur, infra, gp.days)
    done["agg_daily_days"] = len(gp.days)
    # 8) 커밋 전 원장 대조(건드린 키)
    bad = mismatches(cur, infra, keys, hkeys)
    if bad:
        raise GuardFailed("원장 대조 실패 — 롤백(시간 행이면 그 사이 작업자 확정이 정각 경계에서 갈린 것 — repair 뒤 같은 명령): "
                          + " | ".join(bad[:5]) + (f" … 외 {len(bad) - 5}건" if len(bad) > 5 else ""))
    return done


def do_delete(creds: DbCreds, db: Db, cfg: AppConfig, speakers: Sequence[str], group_size: int, retries: int,
              known: dict[str, pt.FileEntry] | None = None) -> tuple[int, dict[str, Any]]:
    """D: 화자 묶음마다 ① 계획 ② 파일 ③ DB 트랜잭션. (exit, 결과)."""
    infra, root = cfg.infra.infra_id, cfg.infra.storage_root
    tot: Counter = Counter()
    files: Counter = Counter()
    groups = 0
    known = known if known is not None else {}
    for g in chunks(list(speakers), max(1, group_size)):
        for attempt in range(retries + 1):
            gp = run_plan(creds, infra, g, root, cfg.db.retry_max_sec, True, known, audio_subdir=cfg.infra.audio_subdir)
            bl = blockers_for(gp, "delete")
            if bl:
                return EXIT_REFUSED, {"refused": bl, "groups_done": groups, "db": dict(tot), "files": dict(files)}
            if gp.empty:
                break
            fr = pt.delete_files(SimpleNamespace(files=gp.files, storage_root=root))
            files.update(fr)
            if fr["errors"]:
                return EXIT_FAILED, {"file_errors": fr["errors"], "groups_done": groups, "db": dict(tot), "files": dict(files)}
            _point("after_files")
            try:
                tot.update(run_tx(db, lambda cur, gp=gp: apply_delete(cur, gp), retries))
            except PlanChanged as e:
                log.warning("묶음 %s: %s — 다시 계획(%d/%d)", list(g)[:3], e, attempt + 1, retries)
                for rel in gp.file_paths:      # 다시 검사(지운 파일은 이제 「이미 없음」)
                    known.pop(rel, None)
                continue
            except Refused as e:
                return EXIT_REFUSED, {"refused": [str(e)], "groups_done": groups, "db": dict(tot), "files": dict(files)}
            except GuardFailed as e:
                return EXIT_FAILED, {"aborted": str(e), "groups_done": groups, "db": dict(tot), "files": dict(files)}
            except LockTimeout as e:
                return EXIT_REFUSED, {"refused": [f"잠금 대기 초과 — 이 묶음 DB 는 롤백(같은 명령으로 이어간다): {e}"], "groups_done": groups,
                                      "db": dict(tot), "files": dict(files)}
            for rel in gp.file_paths:
                known.pop(rel, None)
            groups += 1
            break
        else:
            return EXIT_FAILED, {"aborted": f"묶음 {list(g)[:3]}: 계획이 {retries + 1}번 연속 바뀜", "groups_done": groups,
                                 "db": dict(tot), "files": dict(files)}
    return EXIT_OK, {"groups_done": groups, "db": dict(tot), "files": dict(files)}


# ---------------------------------------------------------------- repair (PS-04 — 정각 경계에서 갈린 시간 집계를 원장에 맞춘다)

DAILY_COLS = ("synth_sec", "synth_utts", "synth_fail", "file_bytes", "busy_sec", "batches")


def repair_keys(plan: Plan) -> list[tuple[datetime, str]]:
    """복구 후보 = 대상 synthesized 배치의 (시, 작업자)와 같은 작업자의 앞·뒤 시. 정각 갈림은 확정 하나의 몫을 이웃 시로 옮긴다
    (`commit_synth` 가 `synth_done_at=NOW()` 와 시간 행 `DATE_FORMAT(NOW())` 를 다른 문장에서 쓴다 — 작업자 쪽 기존 성질)."""
    return sorted({(h + timedelta(hours=d), w) for h, w in plan.hourly for d in (-1, 0, 1)})


def daily_mismatch_days(cur: Any, infra: str, days: Sequence[date]) -> list[date]:
    """agg_daily 가 agg_worker_hourly 롤업(`repo.refresh_agg_daily_cur` 와 같은 식)과 다른 날 — 참고용(잠그지 않은 다른 시간 행이 계속 바뀌므로 대조 가드에는 넣지 않는다)."""
    out: list[date] = []
    for d in days:
        cur.execute("SELECT COALESCE(SUM(CASE WHEN role='synth' THEN audio_sec ELSE 0 END),0) AS synth_sec,"
                    " COALESCE(SUM(CASE WHEN role='synth' THEN utt_ok ELSE 0 END),0) AS synth_utts,"
                    " COALESCE(SUM(CASE WHEN role='synth' THEN utt_fail ELSE 0 END),0) AS synth_fail, COALESCE(SUM(file_bytes),0) AS file_bytes,"
                    " COALESCE(SUM(busy_sec),0) AS busy_sec, COALESCE(SUM(CASE WHEN role='synth' THEN batches ELSE 0 END),0) AS batches, COUNT(*) AS n"
                    " FROM agg_worker_hourly WHERE infra_id=%s AND hour >= %s AND hour < %s", (infra, d, d + timedelta(days=1)))
        roll = cur.fetchone()
        cur.execute("SELECT synth_sec, synth_utts, synth_fail, file_bytes, busy_sec, batches FROM agg_daily WHERE day=%s AND infra_id=%s", (d, infra))
        row = cur.fetchone()
        if row is None:
            if int(roll["n"]):
                out.append(d)
            continue
        if any(abs(_f(row[c]) - _f(roll[c])) > TOL * max(1.0, abs(_f(row[c])), abs(_f(roll[c]))) for c in DAILY_COLS):
            out.append(d)
    return out


def preview_repair(cur: Any, infra: str, keys: Sequence[tuple[datetime, str]]) -> dict[str, Any]:
    """읽기 전용: 어긋난 시간 키(집계 → 원장)와 롤업이 다른 날."""
    agg, led = hourly_rows(cur, keys), hourly_ledger(cur, infra, keys)
    bad = [k for k in keys if hourly_compare(agg, led, [k])]
    return {"candidates": len(keys), "hourly_bad": [{"hour": str(k[0]), "worker_id": k[1],
                                                       "agg": None if k not in agg else {c: agg[k][c] for c in (*HR_COLS, "busy_sec")},
                                                       "ledger": led[k]} for k in bad],
            "days_bad": [str(d) for d in daily_mismatch_days(cur, infra, sorted({k[0].date() for k in keys}))]}


def apply_repair(cur: Any, infra: str, keys: Sequence[tuple[datetime, str]]) -> dict[str, Any]:
    """한 트랜잭션: 후보 시간 행 FOR UPDATE(정렬) → RC 현재 읽기로 원장 → **어긋난 키만** 원장 값으로(행이 없으면 만들고, 원장이 0 이면 지운다) →
    고친 날과 롤업이 다른 날의 agg_daily FOR UPDATE + 재롤업 → 후보 키 원장 대조(어긋나면 GuardFailed — 롤백).

    잠금·읽기는 D 의 시간 행 단계와 같은 경합 모델이다(진행 중인 확정은 우리 잠금을 기다린 뒤 증분한다). busy_sec 은 원장에 없어 그대로 두고, 원장이 0 이라 지운 행의
    busy_sec 은 같은 작업자의 고친 다른 키에 옮긴다(갈린 확정 하나의 몫 — 없으면 버리고 `busy_lost` 로 센다). 바꾸는 것은 이 시간 행·일별 행뿐이다.
    """
    hrows = hourly_rows(cur, keys, lock=True)
    led = hourly_ledger(cur, infra, keys)
    _point("repair_after_ledger")
    bad = [k for k in keys if hourly_compare(hrows, led, [k])]
    changes: list[dict[str, Any]] = []
    carry: Counter = Counter()
    for k in bad:                                         # 먼저 지울 행(원장 0) — 그 busy 를 옮길 몫으로
        if led[k]["batches"] == 0 and k in hrows:
            cur.execute("DELETE FROM agg_worker_hourly WHERE hour=%s AND worker_id=%s", k)
            carry[k[1]] += _f(hrows[k]["busy_sec"])
            changes.append({"hour": str(k[0]), "worker_id": k[1], "action": "delete", "before": {c: hrows[k][c] for c in (*HR_COLS, "busy_sec")}})
    moved = 0.0
    for k in bad:
        v = led[k]
        if v["batches"] == 0:
            continue
        add = carry.pop(k[1], 0.0)
        moved += add
        busy = (_f(hrows[k]["busy_sec"]) if k in hrows else 0.0) + add
        if k in hrows:
            cur.execute("UPDATE agg_worker_hourly SET batches=%s, utt_ok=%s, utt_fail=%s, audio_sec=%s, busy_sec=%s, file_bytes=%s"
                        " WHERE hour=%s AND worker_id=%s",
                        (int(v["batches"]), int(v["utt_ok"]), int(v["utt_fail"]), v["audio_sec"], busy, int(v["file_bytes"]), *k))
        else:
            cur.execute("INSERT INTO agg_worker_hourly (hour, worker_id, infra_id, role, batches, utt_ok, utt_fail, audio_sec, busy_sec, file_bytes)"
                        " VALUES (%s, %s, %s, 'synth', %s, %s, %s, %s, %s, %s)",
                        (*k, infra, int(v["batches"]), int(v["utt_ok"]), int(v["utt_fail"]), v["audio_sec"], busy, int(v["file_bytes"])))
        changes.append({"hour": str(k[0]), "worker_id": k[1], "action": "update" if k in hrows else "insert",
                        "before": None if k not in hrows else {c: hrows[k][c] for c in (*HR_COLS, "busy_sec")}, "after": {**v, "busy_sec": busy}})
    days = sorted({k[0].date() for k in bad} | set(daily_mismatch_days(cur, infra, sorted({k[0].date() for k in keys}))))
    if days:
        cur.execute(f"SELECT day FROM agg_daily WHERE infra_id=%s AND day IN ({marks(len(days))}) ORDER BY day FOR UPDATE", (infra, *days))
        cur.fetchall()
        repo.refresh_agg_daily_cur(cur, infra, days)
    after = mismatches(cur, infra, [], keys)
    if after:
        raise GuardFailed("repair 뒤에도 원장과 어긋남 — 롤백: " + " | ".join(after[:5]))
    return {"candidates": len(keys), "hourly_fixed": len(bad), "changes": changes, "days_refreshed": [str(d) for d in days],
            "busy_moved": moved, "busy_lost": float(sum(carry.values()))}


# ---------------------------------------------------------------- check


def speaker_dirs(cfg: AppConfig, s: str) -> list[Path]:
    """화자 파일이 놓일 수 있는 폴더(새 위치·옛 위치·실패한 소리 보관)."""
    root = Path(cfg.infra.storage_root)
    dirs = [root / s, root / FAILED_DIR / s]
    if cfg.infra.audio_subdir:
        dirs.insert(0, root / cfg.infra.audio_subdir / s)
    return dirs


def leftover_files(cfg: AppConfig, speakers: Sequence[str]) -> list[str]:
    """대상 화자 폴더에 남은 파일(심볼릭 링크는 따라가지 않는다 — 세기만, 지우지 않는다)."""
    out: list[str] = []
    root = Path(cfg.infra.storage_root)
    for s in speakers:
        for d in speaker_dirs(cfg, s):
            if d.is_symlink() or not d.is_dir():
                continue
            for dp, _dns, fns in os.walk(d, followlinks=False):
                out += [str((Path(dp) / n).relative_to(root)) for n in fns]
    return sorted(out)


def residual(cur: Any, speakers: Sequence[str]) -> dict[str, int]:
    """대상 화자에 남은 행(표별)."""
    spk = list(speakers)
    out: Counter = Counter()
    for part in chunks(spk):
        ph = marks(len(part))
        for name, sql in (("batches", f"SELECT COUNT(*) AS n FROM batches WHERE speaker_id IN ({ph})"),
                          ("utterances", f"SELECT COUNT(*) AS n FROM utterances WHERE speaker_id IN ({ph})"),
                          ("utt_failures", f"SELECT COUNT(*) AS n FROM utt_failures WHERE speaker_id IN ({ph})"),
                          ("speaker_text_used", "SELECT COUNT(*) AS n FROM speaker_text_used t JOIN speaker_keys k ON k.speaker_no=t.speaker_no"
                                                f" WHERE k.speaker_id IN ({ph})"),
                          ("speaker_keys_exhausted", f"SELECT COUNT(*) AS n FROM speaker_keys WHERE speaker_id IN ({ph}) AND exh_lines IS NOT NULL"),
                          ("agg_speaker_bin_nonzero", "SELECT COUNT(*) AS n FROM agg_speaker_bin WHERE speaker_id IN"
                                                      f" ({ph}) AND (planned_sec<>0 OR synth_sec<>0 OR synth_utts<>0 OR synth_syllables<>0"
                                                      " OR file_bytes<>0 OR cheap_pass_unqc_sec<>0 OR qc_sec<>0 OR pass_sec<>0)"),
                          ("active", f"SELECT COUNT(*) AS n FROM speakers WHERE speaker_id IN ({ph}) AND active<>0")):
            cur.execute(sql, tuple(part))
            out[name] += int(cur.fetchone()["n"])
    return {k: out.get(k, 0) for k in ("active", "batches", "utterances", "utt_failures", "speaker_text_used", "speaker_keys_exhausted",
                                       "agg_speaker_bin_nonzero")}


def do_check(creds: DbCreds, cfg: AppConfig, speakers: Sequence[str], refs: str | None) -> tuple[int, dict[str, Any]]:
    """check: 남은 행·파일·활성, (refs) sha256 대조. 남은 것이 있으면 exit 4."""
    plan = run_plan(creds, cfg.infra.infra_id, speakers, cfg.infra.storage_root, cfg.db.retry_max_sec, inspect_files=False,
                    audio_subdir=cfg.infra.audio_subdir)
    res: dict[str, Any] = {"ids_problems": plan.problems.get("ids", [])}
    res["residual"] = read_only(creds, cfg.db.retry_max_sec, lambda cur: residual(cur, speakers))
    left = leftover_files(cfg, speakers)
    untracked = [f for f in left if f not in plan.file_paths]
    res["files_on_disk"] = len(left)            # 대상 화자 폴더의 파일 전부(D 뒤에는 0 이어야 한다)
    res["untracked_files"] = len(untracked)     # 그중 DB 에 없는 파일(작업자가 죽어 남은 tmp·보관 파일 등) — D 는 DB 경로만 지우므로 세기만 한다(사람 확인 — 종료 코드에 넣지 않는다)
    res["untracked_sample"] = untracked[:10]
    if untracked:
        log.warning("대상 화자 폴더에 DB 에 없는 파일 %d개(지우지 않음 — 사람 확인): %s", len(untracked), untracked[:5])
    code = EXIT_REFUSED if (res["ids_problems"] or any(res["residual"].values())) else EXIT_OK
    if refs:
        want, probs = expected_refs(refs, cfg, speakers)
        bad = [s for s in speakers if plan.sha.get(s) != want.get(s)]
        res["refs"] = {"file": refs, "problems": probs, "sha_match": len(speakers) - len(bad), "sha_mismatch": len(bad), "mismatch_sample": bad[:10]}
        if probs or bad:
            code = EXIT_REFUSED
    return code, res


# ---------------------------------------------------------------- 출력


def _h(sec: float) -> str:
    return f"{sec / 3600:.3f} h"


def render(plan: Plan, phase: str, mode: str, blockers: Sequence[str], result: dict | None = None) -> str:
    """사람이 읽는 요약."""
    ok = [f for f in plan.files if f.status == "ok"]
    gone = [f for f in plan.files if f.status == "missing"]
    kept = sum(1 for f in ok if f.rel.startswith(FAILED_DIR + "/"))
    a0, a1 = plan.agg_before, plan.agg_after()
    n_act = len(plan.active)
    L = [f"[화자 정리 · {phase} · {mode}] infra={plan.infra_id} · 대상 화자 {len(plan.speakers)}명 · 저장소 {plan.storage_root}",
         f"화자 상태: 활성 {n_act} · 비활성 {len(plan.speakers) - n_act - len(plan.missing) - len(plan.other_infra)}"
         f" · DB 에 없음 {len(plan.missing)} · 다른 인프라 {len(plan.other_infra)}"]
    if blockers:
        L.append(f"거부 사유 {len(blockers)}건 (이 단계는 아무것도 바꾸지 않는다):")
        L += [f"  - {b}" for b in blockers[:20]]
        if len(blockers) > 20:
            L.append(f"  … 외 {len(blockers) - 20}건")
    L.append(f"배치 {len(plan.batches)}개 (" + ", ".join(f"{k} {v}" for k, v in sorted(plan.batch_status.items())) + f") · 발화 {plan.n_utts}개 ("
             + ", ".join(f"{k} {v}" for k, v in sorted(plan.utt_status.items())) + ")")
    L.append(f"살아 있는 배치(점유) {len(plan.live)}개" + (": " + ", ".join(
        f"{b['batch_id']} {b['speaker_id']} {b['status']} {b['worker_id']} hb {b['hb_age']}s 전" for b in plan.live[:10]) if plan.live else "")
        + (" …" if len(plan.live) > 10 else ""))
    L.append(f"지울 합성 시간 {_h(plan.synth_sec)} · 예정(pending·synth_running) {_h(plan.planned_sec)}")
    L.append(f"파일: 지울 것 {len(ok)}개 ({pt._fmt_bytes(sum(f.size for f in ok))}) — 합성 파일 {len(ok) - kept} · 실패한 소리 보관 {kept}"
             f" / 이미 없음 {len(gone)} / 위험 거부 {sum(1 for f in plan.files if f.status == 'refused')}"
             + ("" if plan.files or not plan.file_paths else f" (이 단계는 파일을 검사하지 않음 — DB 경로 {len(plan.file_paths)}개)"))
    used = sum(n for _no, n in plan.used.values())
    L.append(f"지울 DB 행: utterances {plan.n_utts} · batches {len(plan.batches)} (pending {len(plan.pending_ids)} — cancel 대상)"
             f" · utt_failures {len(plan.failure_ids)} (" + ", ".join(f"{k} {v}" for k, v in sorted(plan.failure_states.items()))
             + f"{'' if not plan.failure_outside else f'; 배치 범위 밖 {plan.failure_outside}'})"
             f" · speaker_text_used {used} · 소진 표시 {plan.exh}")
    L.append(f"집계: agg_speaker_bin {len(plan.sb)}키 원장으로 재계산(행 유지 → 0) · agg_worker_hourly {plan.hourly_delete}행 삭제 / {plan.hourly_update}행 재계산"
             f" · agg_daily {len(plan.days)}일 재계산 · workers.current_batch_id 참조 {plan.workers_ref}")
    L.append(f"인프라 전체 agg_speaker_bin: 합성 시간 {_h(a0.get('synth_sec', 0))} → {_h(a1['synth_sec'])} · 합성 발화 {int(a0.get('synth_utts', 0))}"
             f" → {int(a1['synth_utts'])} · 파일 용량 {pt._fmt_bytes(a0.get('file_bytes', 0))} → {pt._fmt_bytes(a1['file_bytes'])}"
             f" · 예정 시간 {_h(a0.get('planned_sec', 0))} → {_h(a1['planned_sec'])}")
    L.append("유지: speakers(참조 음성 — 교체는 register_speakers --replace) · speaker_keys 번호 · text_shards · planner_stats · planner_reuse · gen_configs")
    if result is not None:
        L.append("실행 결과: " + json.dumps(result, ensure_ascii=False, default=str))
    elif mode.startswith("DRY"):
        L.append("→ 실제로 하려면 같은 명령에 --confirm")
    return "\n".join(L)


def to_dict(plan: Plan, blockers: Sequence[str]) -> dict[str, Any]:
    """--json 출력."""
    return {"infra_id": plan.infra_id, "speakers": len(plan.speakers), "missing": plan.missing, "other_infra": plan.other_infra,
            "active": len(plan.active), "blockers": list(blockers), "batches": len(plan.batches), "batch_status": dict(plan.batch_status),
            "pending": len(plan.pending_ids), "live": [{"batch_id": b["batch_id"], "speaker_id": b["speaker_id"], "status": b["status"],
                                                        "worker_id": b["worker_id"], "hb_age": b["hb_age"]} for b in plan.live],
            "utterances": plan.n_utts, "utt_status": dict(plan.utt_status), "synth_hours": plan.synth_sec / 3600,
            "planned_hours": plan.planned_sec / 3600, "files": dict(Counter(f.status for f in plan.files)),
            "file_paths": len(plan.file_paths), "bytes": sum(f.size for f in plan.files if f.status == "ok"),
            "utt_failures": len(plan.failure_ids), "failure_states": dict(plan.failure_states),
            "speaker_text_used": sum(n for _no, n in plan.used.values()), "exhausted": plan.exh, "agg_speaker_bin_keys": len(plan.sb),
            "agg_worker_hourly": {"delete": plan.hourly_delete, "update": plan.hourly_update}, "days": [str(d) for d in plan.days],
            "agg_before": plan.agg_before, "agg_after": plan.agg_after(), "workers_ref": plan.workers_ref}


def journal(path: str, phase: str, speaker_file: str, speakers: Sequence[str], code: int, result: dict) -> None:
    """--confirm 실행 기록 한 줄(감사용). 못 쓰면 경고만."""
    if not path:
        return
    rec = {"at": datetime.now().isoformat(timespec="seconds"), "phase": phase, "speaker_file": speaker_file,
           "speakers_sha256": hashlib.sha256("\n".join(speakers).encode()).hexdigest(), "speakers": len(speakers), "exit": code,
           "result": result}
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    except OSError as e:
        log.warning("기록(--journal) 실패 %s: %s", path, e)


# ---------------------------------------------------------------- CLI


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """CLI 인자."""
    ap = argparse.ArgumentParser(prog="purge_speakers", description=__doc__.split("\n")[0])
    ap.add_argument("phase", choices=PHASES)
    ap.add_argument("--config", required=True)
    ap.add_argument("--env-file", default=".env")
    ap.add_argument("--speaker-file", required=True, help="화자 id 목록(한 줄에 하나)")
    ap.add_argument("--confirm", action="store_true", help="실제로 바꾼다 (없으면 dry-run)")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--settle-sec", type=float, default=None, help="deactivate 뒤 대기(기본 max(120, 4×planner.tick_sec))")
    ap.add_argument("--wait-sec", type=float, default=3600.0, help="wait 상한(넘으면 exit 4)")
    ap.add_argument("--poll-sec", type=float, default=15.0)
    ap.add_argument("--group-size", type=int, default=1, help="한 트랜잭션에 묶을 화자 수(cancel·delete)")
    ap.add_argument("--lock-wait-sec", type=int, default=5, help="innodb_lock_wait_timeout(초)")
    ap.add_argument("--tx-retries", type=int, default=5, help="잠금 대기 초과·교착·계획 변경 때 다시 하는 횟수")
    ap.add_argument("--refs", default=None, help="check·activate: E(교체 등록)에 쓴 refs.jsonl")
    ap.add_argument("--journal", default=DEFAULT_JOURNAL, help="--confirm 실행 기록(JSONL, 빈 문자열이면 끔)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI. 단계별 dry-run(기본)·--confirm."""
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        cfg = load_config(args.config, env_path=args.env_file)
        creds = load_db_creds(cfg.db.env_prefix)
        speakers = read_speaker_file(args.speaker_file)
        if args.phase == "activate" and not args.refs:
            raise ConfigError("--refs", "activate 는 --refs(교체 등록에 쓴 refs.jsonl)가 필요하다")
        if args.refs and not Path(args.refs).is_file():
            raise ConfigError("--refs", f"파일 없음: {args.refs}")
        if args.group_size < 1 or args.tx_retries < 0 or args.lock_wait_sec < 1:
            raise ConfigError("--group-size/--tx-retries/--lock-wait-sec", "group-size ≥ 1 · tx-retries ≥ 0 · lock-wait-sec ≥ 1")
    except ConfigError as e:
        log.error("설정 오류: %s", e)
        return EXIT_CONFIG
    try:
        return _run(args, cfg, creds, speakers)
    except DBUnavailable as e:
        log.error("DB 불가: %s", e)
        return EXIT_DB
    except pymysql.err.MySQLError as e:      # 계정 잠금(3118)·권한 등 — 연결 재시도로 풀리지 않는 오류
        log.error("DB 오류: %s", e)
        return EXIT_DB


def _run(args: argparse.Namespace, cfg: AppConfig, creds: DbCreds, speakers: list[str]) -> int:
    infra, root, phase = cfg.infra.infra_id, cfg.infra.storage_root, args.phase
    ver = read_only(creds, cfg.db.retry_max_sec, schema_version)
    if ver < RUNTIME_MIN_SCHEMA_VERSION:
        log.error("스키마 v%d — v%d 이상이 필요하다(make db-schema)", ver, RUNTIME_MIN_SCHEMA_VERSION)
        return EXIT_CONFIG
    if phase == "check":
        code, res = do_check(creds, cfg, speakers, args.refs)
        print(json.dumps(res, ensure_ascii=False, default=str) if args.json else
              f"[화자 정리 · check] 대상 {len(speakers)}명 · " + json.dumps(res, ensure_ascii=False, default=str))
        return code
    if phase == "repair":
        return _run_repair(args, cfg, creds, speakers)
    if phase == "drop":
        return _run_drop(args, cfg, creds, speakers)
    known: dict[str, pt.FileEntry] = {}
    plan = run_plan(creds, infra, speakers, root, cfg.db.retry_max_sec, inspect_files=phase in ("delete", "run"), known=known,
                    audio_subdir=cfg.infra.audio_subdir)
    first = "deactivate" if phase in ("run", "activate") else phase
    bl = blockers_for(plan, first)
    mode = "CONFIRM" if args.confirm else "DRY-RUN (읽기 전용 — 아무것도 바꾸지 않음)"
    if bl or not args.confirm:
        extra = [] if phase != "run" or bl else [f"(참고 — 지금 상태에서 delete 를 하면) {b}" for b in blockers_for(plan, "delete")]
        print(json.dumps(to_dict(plan, bl + extra), ensure_ascii=False, default=str) if args.json else render(plan, phase, mode, bl + extra))
        if phase == "activate" and not bl:
            want, probs = expected_refs(args.refs, cfg, speakers)
            bad = [s for s in speakers if plan.sha.get(s) != want.get(s)]
            print(f"activate 미리보기: refs sha256 일치 {len(speakers) - len(bad)} · 불일치 {len(bad)} {bad[:5]} · 문제 {probs[:3]}")
        return EXIT_REFUSED if bl else EXIT_OK
    db = make_rw_db(creds, args.lock_wait_sec, cfg.db.retry_max_sec)
    res: dict[str, Any] = {}
    code = EXIT_OK
    try:
        if phase in ("deactivate", "run"):
            res["deactivated"] = run_tx(db, lambda cur: apply_active(cur, infra, speakers, 0), args.tx_retries)
            settle = args.settle_sec if args.settle_sec is not None else max(120.0, 4.0 * cfg.planner.tick_sec)
            log.info("active=0 %d명 — planner 의 진행 중 tick 이 끝나도록 %.0fs 대기", res["deactivated"], settle)
            time.sleep(max(0.0, settle))
            res["settle_sec"] = settle
        if phase == "cancel":
            res["cancel"] = do_cancel(db, infra, speakers, args.group_size, args.tx_retries)
        if phase in ("wait", "run"):
            code, res["wait"] = do_wait(creds, db, cfg, speakers, args.wait_sec, args.poll_sec, args.group_size, args.tx_retries)
        if phase == "delete" or (phase == "run" and code == EXIT_OK):
            code, res["delete"] = do_delete(creds, db, cfg, speakers, args.group_size, args.tx_retries, known)
        if phase == "activate":
            want, probs = expected_refs(args.refs, cfg, speakers)
            if probs:
                res["refused"] = probs
                code = EXIT_REFUSED
            else:
                bins = [b.id for b in cfg.planner.length_bins]
                res["activated"] = run_tx(db, lambda cur: apply_activate(cur, infra, speakers, want, bins), args.tx_retries)
    except Refused as e:
        res["refused"] = [str(e)]
        code = EXIT_REFUSED
    except LockTimeout as e:
        res["refused"] = [f"잠금 대기 초과: {e}"]
        code = EXIT_REFUSED
    except (GuardFailed, PlanChanged) as e:
        res["aborted"] = str(e)
        code = EXIT_FAILED
    finally:
        db.close()
        journal(args.journal, phase, args.speaker_file, speakers, code, res)
    after = run_plan(creds, infra, speakers, root, cfg.db.retry_max_sec, inspect_files=False, audio_subdir=cfg.infra.audio_subdir)
    print(json.dumps({**to_dict(after, []), "result": res, "exit": code}, ensure_ascii=False, default=str) if args.json
          else render(after, phase, mode + " — 실행 뒤 상태", [], res))
    return code


def _run_repair(args: argparse.Namespace, cfg: AppConfig, creds: DbCreds, speakers: list[str]) -> int:
    """repair: 대상과 겹치는 (시, 작업자) 후보 중 원장과 어긋난 키만 다시 계산(기본 dry-run)."""
    infra = cfg.infra.infra_id
    plan = run_plan(creds, infra, speakers, cfg.infra.storage_root, cfg.db.retry_max_sec, inspect_files=False, audio_subdir=cfg.infra.audio_subdir)
    bl = blockers_for(plan, "repair")
    keys = repair_keys(plan)
    if bl or not args.confirm:
        prev = read_only(creds, cfg.db.retry_max_sec, lambda cur: preview_repair(cur, infra, keys))
        out = {"phase": "repair", "mode": "DRY-RUN" if not bl else "REFUSED", "blockers": bl, **prev}
        print(json.dumps(out, ensure_ascii=False, default=str) if args.json else
              f"[화자 정리 · repair · {'DRY-RUN (읽기 전용 — 아무것도 바꾸지 않음)' if not bl else '거부'}] 후보 시간 키 {prev['candidates']}개 중 원장과 어긋난 키"
              f" {len(prev['hourly_bad'])}개 · 롤업이 다른 날 {prev['days_bad']}\n" + "\n".join(
                  f"  - {x['hour']} {x['worker_id']}: 집계 {x['agg']} → 원장 {x['ledger']}" for x in prev["hourly_bad"][:20])
              + ("\n거부 사유: " + " | ".join(bl) if bl else "\n→ 고치려면 같은 명령에 --confirm (바꾸는 것은 이 시간 행·일별 행뿐)"))
        return EXIT_REFUSED if bl else EXIT_OK
    db = make_rw_db(creds, args.lock_wait_sec, cfg.db.retry_max_sec)
    res: dict[str, Any] = {}
    code = EXIT_OK
    try:
        res = run_tx(db, lambda cur: apply_repair(cur, infra, keys), args.tx_retries)
    except LockTimeout as e:
        res, code = {"refused": [f"잠금 대기 초과: {e}"]}, EXIT_REFUSED
    except GuardFailed as e:
        res, code = {"aborted": str(e)}, EXIT_FAILED
    finally:
        db.close()
        journal(args.journal, "repair", args.speaker_file, speakers, code, res)
    print(json.dumps({"phase": "repair", "mode": "CONFIRM", "result": res, "exit": code}, ensure_ascii=False, default=str))
    return code


def _run_drop(args: argparse.Namespace, cfg: AppConfig, creds: DbCreds, speakers: list[str]) -> int:
    """drop: 재등록하지 않는 화자의 화자 행(참조 음성 BLOB 포함)·구간 행·번호 행 삭제(기본 dry-run). 참조 음성은 되돌릴 수 없으므로 sha256·용량·경로를 출력·journal 에 남긴다."""
    infra = cfg.infra.infra_id
    facts = read_only(creds, cfg.db.retry_max_sec, lambda cur: drop_facts(cur, infra, speakers))
    left = leftover_files(cfg, speakers)
    head = {"phase": "drop", "speakers": len(speakers), "present": facts["present"], "absent": facts["absent"], "agg_rows": facts["agg_rows"],
            "files_on_disk": len(left), "files_sample": left[:10], "blockers": facts["problems"]}
    if left:
        log.warning("대상 화자 폴더에 파일 %d개(DB 에 없는 파일 — 지우지 않음, 사람 확인): %s", len(left), left[:5])
    if facts["problems"] or not args.confirm:
        mode = "거부" if facts["problems"] else "DRY-RUN (읽기 전용 — 아무것도 바꾸지 않음)"
        print(json.dumps({**head, "mode": mode}, ensure_ascii=False, default=str) if args.json else
              f"[화자 정리 · drop · {mode}] 지울 화자 {len(facts['present'])}명 · 이미 없음 {len(facts['absent'])}명 {facts['absent'][:5]} · 구간 행 {facts['agg_rows']}"
              f" · 대상 폴더 파일 {len(left)}(세기만)\n" + "\n".join(
                  f"  - {x['speaker_id']}: 참조 음성 {x['blob_bytes']} B sha256 {x['ref_audio_sha256']} ({x['ref_audio_path']}) — 지우면 되돌릴 수 없다" for x in facts["present"])
              + ("\n거부 사유: " + " | ".join(facts["problems"]) if facts["problems"] else "\n→ 지우려면 같은 명령에 --confirm"))
        return EXIT_REFUSED if facts["problems"] else EXIT_OK
    db = make_rw_db(creds, args.lock_wait_sec, cfg.db.retry_max_sec)
    res: dict[str, Any] = {}
    code = EXIT_OK
    try:
        res = run_tx(db, lambda cur: apply_drop(cur, infra, speakers), args.tx_retries)
    except Refused as e:
        res, code = {"refused": [str(e)]}, EXIT_REFUSED
    except LockTimeout as e:
        res, code = {"refused": [f"잠금 대기 초과: {e}"]}, EXIT_REFUSED
    except PlanChanged as e:
        res, code = {"aborted": str(e)}, EXIT_FAILED
    finally:
        db.close()
    if code == EXIT_OK and res.get("dropped"):        # 커밋 뒤 확인 — 그 사이 늦게 들어온 행(지난 tick 의 배치 등)이 없는가
        after = read_only(creds, cfg.db.retry_max_sec, lambda cur: drop_facts(cur, infra, speakers))
        late = read_only(creds, cfg.db.retry_max_sec, lambda cur: residual(cur, speakers))
        late = {k: v for k, v in late.items() if v and k != "active"}
        if after["present"] or after["agg_rows"] or late:
            res["after_commit_residual"] = {"present": [x["speaker_id"] for x in after["present"]], "agg_rows": after["agg_rows"], **late}
            code = EXIT_FAILED
    journal(args.journal, "drop", args.speaker_file, speakers, code, res)
    print(json.dumps({**head, "mode": "CONFIRM", "result": res, "exit": code}, ensure_ascii=False, default=str))
    return code


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
