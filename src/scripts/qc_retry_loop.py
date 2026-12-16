'실시간 재시도 연결'

from __future__ import annotations

import argparse
import copy
import fcntl
import json
import logging
import os
import signal
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import pymysql

_SRC = str(Path(__file__).resolve().parents[1])
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from lib import notify, qc_sampler  # noqa: E402
from lib.config import AppConfig, DbCreds, load_config, load_db_creds  # noqa: E402
from lib.errors import ConfigError, DBUnavailable  # noqa: E402
from lib.qc_metrics import THRESHOLDS, make_all_refs, measure_versions, syl  # noqa: E402
from scripts import qc_mark_retry as qm  # noqa: E402
from scripts.mark_bad_audio import Plan  # noqa: E402
from scripts.purge_trial import make_readonly_db  # noqa: E402
from scripts.qc_recompute import STRICT  # noqa: E402

log = logging.getLogger("qc_retry_loop")

EXIT_OK, EXIT_CONFIG, EXIT_DB, EXIT_REFUSED, EXIT_HALTED = 0, 2, 3, 4, 5
LOOP_KINDS = ("tail", "repeat", "collapse")
TARGET_TH = 2
NOTIFY_MIN_TARGETS = 50                           # 정상 주기라도 이 건수 이상 확정(dry-run 은 예정)하면 알린다(QRL-06)
NORMAL_STATUSES = ("confirmed", "empty", "dry-run")
SUMMARY_KEEP = 7                                  # 요약을 보낸 날짜별 누적은 이만큼(일)만 state 에 남긴다
STOP_NAME, HALT_NAME = "STOP", "HALT"
EPOCH = "1970-01-01 00:00:00"
COLS = ("q.run_id, q.utt_id, q.speaker_id, q.threshold_version, q.asr_text, q.n_tok, q.repeat_unit, q.bad_flag, q.leak_flag, q.tail_flag, q.repeat_flag,"
        " q.collapse_flag, q.empty_flag, CAST(q.len_ratio AS DOUBLE) AS len_ratio, q.tail_missing_syl, CAST(q.cer AS DOUBLE) AS cer, q.read_error,"
        " DATE_FORMAT(q.measured_at, '%%Y-%%m-%%d %%H:%%i:%%s') AS mt, u.utt_id AS u_utt, u.text, u.pron")
WINDOW_SQL = (f"SELECT {COLS} FROM qc_samples q LEFT JOIN utterances u ON u.utt_id = q.utt_id AND q.asr_text IS NOT NULL"
              " WHERE q.run_id = %s AND (q.measured_at > %s OR (q.measured_at = %s AND q.utt_id > %s)) AND q.measured_at <= %s"
              " ORDER BY q.measured_at, q.utt_id LIMIT %s")
ALL_SQL = (f"SELECT {COLS} FROM qc_samples q LEFT JOIN utterances u ON u.utt_id = q.utt_id AND q.asr_text IS NOT NULL"
           " WHERE q.run_id = %s AND q.utt_id > %s ORDER BY q.utt_id LIMIT %s")
_G: dict[str, Any] = {}


@dataclass
class Limits:
    """안전장치 값(인자)."""

    max_per_cycle: int = 500
    daily_cap: int = 10000
    spike_rate: float = 0.005
    spike_min_rows: int = 5000
    max_fails: int = 3
    max_pending: int = 20000
    max_rows: int = 200000


# ---------------------------------------------------------------- 파일(상태·마커·감사 기록)


def write_json(path: Path, obj: Any) -> None:
    """원자적으로 쓴다(같은 폴더의 임시 파일 → fsync → rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, indent=1, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def read_json(path: Path) -> dict[str, Any] | None:
    """JSON 파일 → dict(없으면 None). 깨진 파일은 ConfigError(상태를 조용히 새로 시작하지 않는다 — 워터마크·오늘 확정 수를 잃는다)."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except ValueError as e:
        raise ConfigError("state", f"상태 파일을 읽을 수 없다 {path}: {e} — 원인을 확인한 뒤 고치거나 옮기고 다시 시작") from e


class Files:
    """state-dir 안의 경로. dry-run 은 상태·감사 기록·자동 정지 마커·잠금을 따로 쓴다(사람 STOP 은 둘 다 멈춘다)."""

    def __init__(self, state_dir: Path, confirm: bool) -> None:
        sfx = "" if confirm else ".dryrun"
        self.dir = state_dir
        self.state = state_dir / f"state{sfx}.json"
        self.events = state_dir / f"events{sfx}.jsonl"
        self.stop = state_dir / STOP_NAME
        self.halt = state_dir / f"{HALT_NAME}{sfx}"
        self.lock = state_dir / f"loop{sfx}.lock"

    def marker(self) -> Path | None:
        """있는 정지 마커(사람 STOP 먼저)."""
        return next((p for p in (self.stop, self.halt) if p.exists()), None)

    def event(self, kind: str, **kw: Any) -> None:
        """감사 기록 한 줄(JSONL)."""
        self.dir.mkdir(parents=True, exist_ok=True)
        with self.events.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"at": time.strftime("%Y-%m-%d %H:%M:%S"), "event": kind, **kw}, ensure_ascii=False, default=str) + "\n")


def hold_lock(path: Path) -> Any | None:
    """flock(배타·비차단) — 같은 모드의 루프가 둘 돌지 않게. 잡으면 파일 객체(프로세스가 끝날 때까지 쥔다), 못 잡으면 None."""
    path.parent.mkdir(parents=True, exist_ok=True)
    f = path.open("a+")
    try:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    return f


# ---------------------------------------------------------------- 다시 재기 (임계판 2)


def _init(th: int, ref_syl: dict[str, str], all_refs: list[tuple[str, str]]) -> None:
    _G.update(th=th, ref_syl=ref_syl, all_refs=all_refs)


def judge_row(row: dict[str, Any], th: int, ref_syl: dict[str, str], all_refs: Sequence[tuple[str, str]]) -> dict[str, Any]:
    """측정 행 하나 → {m: 임계판 th 측정값(qc_samples 열 이름) | None, self_bad: [자기 검사 어긋난 항목], why: m 이 None 인 사유}.

    글(asr_text)이 있으면 measure_versions(저장 판, th) — 저장 판으로 다시 잰 값이 저장값과 다르면 self_bad(누출 제외 — qc_recompute 와 같다).
    글이 없으면 저장 판 = th 일 때만 저장 플래그를 쓴다. 읽기 오류·발화 없음(정리됨)은 m=None.
    """
    if row.get("read_error") is not None:
        return {"m": None, "self_bad": [], "why": "read_error"}
    v_old = int(row["threshold_version"])
    if row.get("asr_text") is None:
        if v_old != th:
            return {"m": None, "self_bad": [], "why": "no_text"}
        return {"m": {**{k: row[k] for k in ("len_ratio", "tail_missing_syl", "n_tok", "cer")}, "repeat_unit": row["repeat_unit"] or "",
                      **{f"{k}_flag": int(row[f"{k}_flag"] or 0) for k in ("bad", "leak", "tail", "repeat", "collapse", "empty")}},
                "self_bad": [], "why": "stored"}
    if row.get("u_utt") is None:          # 글이 있는 행만 발화를 JOIN 한다(발화 표 무작위 읽기가 비용의 대부분 — 글 없는 행은 문장이 필요 없다)
        return {"m": None, "self_bad": [], "why": "orphan"}
    got = measure_versions(utt_id=int(row["utt_id"]), speaker_id=row["speaker_id"], text=row["text"] or "", pron=row["pron"], hyp=row["asr_text"],
                           n_tok=None if row["n_tok"] is None else int(row["n_tok"]), ref_syl=ref_syl.get(row["speaker_id"], ""), all_refs=all_refs,
                           versions=tuple(dict.fromkeys((v_old, th))))
    me = got[v_old]
    bad = [f for f in STRICT if int(me[f + "_flag"]) != int(row[f + "_flag"] or 0)]
    if (me["repeat_unit"] or "") != (row["repeat_unit"] or ""):
        bad.append("repeat_unit")
    return {"m": got[th], "self_bad": bad, "why": "recomputed"}


def _one(row: dict[str, Any]) -> dict[str, Any]:
    return judge_row(row, _G["th"], _G["ref_syl"], _G["all_refs"])


@dataclass
class Scan:
    """한 번 읽은 행들의 결과."""

    counts: Counter = field(default_factory=Counter)                    # rows · measured(읽기 오류 제외) · recomputed · stored · no_text · orphan · read_error
    flagged: dict[int, qm.Flagged] = field(default_factory=dict)        # utt_id → 고른 종류가 켜진 발화
    by_kind: Counter = field(default_factory=Counter)                   # 종류 → 켜진 발화 수(겹침 포함)
    self_bad: list[dict[str, Any]] = field(default_factory=list)        # 자기 검사 어긋난 행(예 20건까지)
    self_bad_n: int = 0


class Judge:
    """행 묶음을 임계판 th 로 다시 잰다(procs > 1 이면 프로세스 풀)."""

    def __init__(self, ref_texts: dict[str, str | None], th: int, procs: int = 1) -> None:
        self.th = th
        self.ref_syl = {s: syl(t or "") for s, t in ref_texts.items()}
        self.all_refs = make_all_refs(ref_texts)
        self.pool = Pool(procs, initializer=_init, initargs=(th, self.ref_syl, self.all_refs)) if procs > 1 else None
        if self.pool is None:
            _init(th, self.ref_syl, self.all_refs)

    def close(self) -> None:
        """풀을 닫는다."""
        if self.pool is not None:
            self.pool.close()
            self.pool.join()

    def add(self, scan: Scan, rows: Sequence[dict[str, Any]], kinds: Sequence[str], note: str) -> None:
        """rows 를 재고 scan 에 더한다."""
        res = self.pool.map(_one, rows, chunksize=50) if self.pool is not None else [_one(r) for r in rows]
        c = scan.counts
        for r, x in zip(rows, res, strict=True):
            c["rows"] += 1
            c[x["why"]] += 1
            if x["why"] != "read_error":
                c["measured"] += 1
            if x["self_bad"]:
                scan.self_bad_n += 1
                if len(scan.self_bad) < 20:
                    scan.self_bad.append({"run_id": int(r["run_id"]), "utt_id": int(r["utt_id"]), "items": x["self_bad"]})
            m = x["m"]
            if m is None:
                continue
            on = [k for k in kinds if m[f"{k}_flag"]]
            if not on:
                continue
            uid, run = int(r["utt_id"]), int(r["run_id"])
            f = scan.flagged.setdefault(uid, qm.Flagged(uid, r["speaker_id"], note=note))
            for k in on:
                if k not in f.runs:
                    scan.by_kind[k] += 1
                if run >= f.runs.get(k, -1):
                    f.runs[k] = run
                    f.detail[k] = {"len_ratio": m["len_ratio"], "tail_missing_syl": m["tail_missing_syl"], "repeat_unit": m["repeat_unit"],
                                   "n_tok": m["n_tok"], "cer": m["cer"]}


# ---------------------------------------------------------------- 계획·확정 (qc_mark_retry 의 길)


def flagged_to_json(f: qm.Flagged, since: str) -> dict[str, Any]:
    """미룸(pending) 한 건 → JSON."""
    return {"speaker_id": f.speaker_id, "runs": f.runs, "detail": f.detail, "note": f.note, "since": since}


def flagged_from_json(uid: int, d: dict[str, Any]) -> qm.Flagged:
    """JSON → Flagged."""
    return qm.Flagged(int(uid), d["speaker_id"], {k: int(v) for k, v in d["runs"].items()}, dict(d["detail"]), True, d.get("note", ""))


def trim_to_cap(qp: qm.QcPlan, cap: int) -> list[int]:
    """계획을 배치 단위로 잘라 대상 ≤ cap 으로 만든다(엄격 — `plan_targets` 의 --limit 은 한 배치만큼 넘을 수 있다). 미룬 utt_id 를 돌려준다.

    배치 id 순으로 담다가 넘치는 배치는 빼고 다음 배치를 본다(작은 배치는 들어갈 수 있다). 계획의 파생 표(qc_kind·hit_limit·pron_changes·archive·will_close)도 맞춘다.
    """
    plan = qp.plan
    n, deferred = 0, []
    for bid in sorted(plan.fixes):
        k = len(plan.fixes[bid].targets)
        if n + k > cap:
            deferred += [t.utt_id for t in plan.fixes.pop(bid).targets]
        else:
            n += k
    if deferred:
        plan.limited += len(deferred)
        kept = {t.utt_id for t in plan.targets}
        for d in (qp.qc_kind, qp.hit_limit, qp.pron_changes, qp.archive):
            for u in [u for u in d if u not in kept]:
                del d[u]
        qp.will_close = [u for u in qp.will_close if u in kept]
    return sorted(deferred)


def make_plan(read_creds: DbCreds, cfg: AppConfig, cands: dict[int, qm.Flagged], kinds: Sequence[str], th: int, keep_file: bool = False) -> qm.QcPlan:
    """읽기 전용 스냅샷에서 `qc_mark_retry.plan_from_flagged`. 재시도(일시 오류)마다 계획을 새로 만든다. keep_file 이면 파일을 옮기지 않는 계획(보관 위치 검사 없음)."""
    ro = make_readonly_db(read_creds, cfg.db.retry_max_sec)

    def go(cur: Any) -> qm.QcPlan:
        qp = qm.QcPlan(Plan(cfg.infra.infra_id, cfg.infra.storage_root), tuple(kinds), threshold_version=th, keep_file=keep_file)
        return qm.plan_from_flagged(cur, cfg, qp, cands)

    try:
        return ro.call_with_retry(go)
    finally:
        ro.close()


@dataclass
class Outcome:
    """계획·확정 한 번의 결과."""

    status: str                    # dry-run · confirmed · empty · cap0 · busy · blocked · failed · ledger · stopped
    targets: list[int] = field(default_factory=list)
    deferred: list[int] = field(default_factory=list)
    confirmed: int = 0
    summary: dict[str, Any] = field(default_factory=dict)
    result: dict[str, Any] = field(default_factory=dict)


def plan_and_apply(read_creds: DbCreds, write_creds: DbCreds | None, cfg: AppConfig, cands: dict[int, qm.Flagged], kinds: Sequence[str], th: int, cap: int,
                   chunk_speakers: int, marker: Callable[[], Path | None], keep_file: bool = False, keep_ledger: Path | None = None) -> Outcome:
    """계획 → 상한으로 자르기 → (write_creds 가 있으면) 마커 재확인 → 확정. 예외: DBUnavailable·QcInputError 는 올린다.
    keep_file 이면 파일을 옮기지 않는 계획 + 확정에 저널 keep_ledger(None = `qc_mark_retry.default_keep_ledger()`)."""
    if cap <= 0:
        return Outcome("cap0", deferred=sorted(cands))
    if not cands:
        return Outcome("empty")
    qp = make_plan(read_creds, cfg, cands, kinds, th, keep_file)
    deferred = trim_to_cap(qp, cap)
    out = Outcome("dry-run", [t.utt_id for t in qp.plan.targets], deferred, summary=qm.summary(qp))
    if qp.plan.blockers:
        out.status = "blocked"
        return out
    if write_creds is None:
        return out
    if qp.plan.empty:
        out.status = "empty"
        return out
    if marker() is not None:                      # 확정 직전에 한 번 더 — 사람이 막 만든 STOP 도 쓰기 전에 반영된다
        out.status = "stopped"
        return out
    code, res = qm.confirm(write_creds, qp, cfg.db.retry_max_sec, chunk_speakers, keep_ledger=keep_ledger)
    out.confirmed = int(res.get("db", {}).get("utterances", 0))
    out.result = {k: (dict(v) if isinstance(v, Counter) else v) for k, v in res.items()}
    if code == qm.EXIT_OK:
        out.status = "confirmed"
    elif code == qm.EXIT_REFUSED and not res.get("chunks_done") and any("advisory lock" in b for b in qp.plan.blockers):
        out.status = "busy"
    elif code == qm.EXIT_FAILED and res.get("ledger_mismatches"):
        out.status = "ledger"
    else:
        out.status = "failed"
    out.summary["blockers"] = qp.plan.blockers
    return out


# ---------------------------------------------------------------- 루프


def cred_target(c: DbCreds) -> tuple[str, int, str]:
    """계정이 가리키는 DB(비밀 없음)."""
    return (c.host, int(c.port), c.database)


class Loop:
    """주기 반복. 상태·마커·감사 기록은 Files, DB 는 read_creds(읽기 전용 세션)·write_creds(확정 때만)."""

    def __init__(self, cfg: AppConfig, read_creds: DbCreds, write_creds: DbCreds | None, files: Files, kinds: Sequence[str], th: int, lim: Limits,
                 eval_versions: Sequence[str] | None = None, min_run_id: int = 0, lag_sec: int = 120, page: int = 5000, procs: int = 1,
                 chunk_speakers: int = qm.DEFAULT_CHUNK_SPEAKERS, env_file: str | None = None, notify_on: bool = True,
                 start_at: str | None = None, notify_min_targets: int = NOTIFY_MIN_TARGETS, notify_every_cycle: bool = False,
                 keep_file: bool = False, keep_ledger: Path | None = None) -> None:
        self.cfg, self.read_creds, self.write_creds, self.files = cfg, read_creds, write_creds, files
        self.keep_file, self.keep_ledger = keep_file, keep_ledger
        self.kinds, self.th, self.lim = tuple(kinds), th, lim
        self.eval_versions, self.min_run_id, self.lag_sec, self.page, self.procs = list(eval_versions or ()), min_run_id, lag_sec, page, procs
        self.chunk_speakers, self.env_file, self.notify_on = chunk_speakers, env_file, notify_on
        self.notify_min_targets, self.notify_every_cycle = notify_min_targets, notify_every_cycle
        self.mode = "CONFIRM" if write_creds is not None else "DRY-RUN"
        self.state: dict[str, Any] = read_json(files.state) or {"mode": self.mode, "start_at": start_at, "runs": {}, "pending": {},
                                                                 "daily": {"date": None, "confirmed": 0}, "consecutive_failures": 0, "cycles": 0,
                                                                 "totals": {}}
        self.term = False

    # ---- 기록
    def save(self) -> None:
        """상태 파일(원자적)."""
        self.state["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        write_json(self.files.state, self.state)

    def send(self, title: str, lines: list[str]) -> None:
        """Teams 한 줄(실패해도 계속 — 결과는 감사 기록에)."""
        if not self.notify_on:
            self.files.event("notify", sent=False, why="꺼짐(--no-notify·NOTIFY_TEAMS=0)", title=title, lines=lines)
            return
        sent, why = notify.send_teams(self.env_file, title, lines)
        self.files.event("notify", sent=sent, why=why, title=title, lines=lines)

    def is_routine(self, rec: dict[str, Any]) -> bool:
        """정상 주기(알리지 않는다): 상태가 확정·대상 0·dry-run 이고, 오류·거부 사유가 없고, 확정(또는 예정) 건수가 `--notify-min-targets` 미만(QRL-06)."""
        return (rec["status"] in NORMAL_STATUSES and not rec.get("error") and not rec.get("blockers")
                and max(int(rec.get("confirmed") or 0), int(rec.get("targets") or 0)) < self.notify_min_targets)

    def notify_cycle(self, rec: dict[str, Any]) -> None:
        """주기 알림(QRL-06). 정상 주기는 보내지 않고 감사 기록에 「정상 — 생략」으로 남긴다(`--notify-every-cycle` 이면 매번). 날짜가 바뀐 뒤 첫 주기에 지난 날 요약을 한 번."""
        st = self.state
        d = st.setdefault("daily_summary", {}).setdefault(rec["now"][:10], {"cycles": 0, "rows": 0, "new_flagged": 0, "by_kind": {}, "confirmed": 0,
                                                                         "dry_targets": 0, "max_rate": 0.0})
        d["cycles"] += 1
        d["rows"] += int(rec["rows"].get("rows", 0))
        d["new_flagged"] += int(rec["new_flagged"])
        d["confirmed"] += int(rec["confirmed"])
        d["dry_targets"] += int(rec["targets"]) if rec["status"] == "dry-run" else 0
        d["max_rate"] = max(float(d["max_rate"]), float(rec["rate"]))
        for k, v in rec["by_kind"].items():
            d["by_kind"][k] = int(d["by_kind"].get(k, 0)) + int(v)
        title, line = f"qc 재시도 루프 [{self.mode}]", one_line(rec, self.lim)
        if self.notify_every_cycle or not self.is_routine(rec):
            self.send(title, [line])
        else:
            self.files.event("notify", sent=False, why="정상 — 생략", title=title, lines=[line])
        self.daily_summary(rec["now"][:10])

    def daily_summary(self, today: str) -> None:
        """오늘보다 앞선 날짜 중 아직 안 보낸 날의 요약을 한 번씩(오래된 순) 보낸다. 보낸 날짜는 state["summary_sent"] — 재시작해도 다시 보내지 않는다
        (보내기 실패·꺼짐도 한 번 시도한 것으로 친다 — 결과는 감사 기록에). 구버전 state(키 없음)도 그대로 읽힌다."""
        st = self.state
        ds, sent_through = st.setdefault("daily_summary", {}), st.get("summary_sent") or ""
        for day in sorted(k for k in ds if sent_through < k < today):
            v = ds[day]
            kinds = " · ".join(f"{k} {n:,}" for k, n in v["by_kind"].items()) or "없음"
            line = (f"{day} 요약: 주기 {v['cycles']:,} · 읽은 행 {v['rows']:,} · 새 불량 {v['new_flagged']:,}({kinds}) · 재시도 확정 {v['confirmed']:,}"
                    + (f" · dry-run 예정 {v['dry_targets']:,}" if v["dry_targets"] else "") + f" · 최대 비율 {v['max_rate']:.3%}")
            st["summary_sent"] = day                 # 보내기 전에 표시 — 이 주기의 save() 가 같이 남긴다
            self.send(f"qc 재시도 루프 [{self.mode}] 일일 요약", [line])
        for day in sorted(k for k in ds if k <= str(st.get("summary_sent") or ""))[:-SUMMARY_KEEP]:
            del ds[day]

    def halt(self, reason: str, **kw: Any) -> int:
        """자동 정지: 마커를 만들고(사람이 지운다) 알린다."""
        write_json(self.files.halt, {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "reason": reason, "mode": self.mode, **kw})
        self.files.event("halt", reason=reason, **kw)
        self.save()
        self.send(f"qc 재시도 루프 자동 정지 [{self.mode}]",
                  [reason, f"마커 {self.files.halt} — 원인을 확인한 뒤 사람이 지우고 다시 시작한다(LLD §13-5)"])
        return EXIT_HALTED

    def fail(self, why: str) -> int | None:
        """실패 1회(연속 실패 수는 재시작을 넘어 센다). 상한이면 HALT 코드."""
        self.state["consecutive_failures"] = int(self.state.get("consecutive_failures", 0)) + 1
        self.files.event("cycle_failed", why=why, consecutive=self.state["consecutive_failures"])
        log.error("주기 실패(%d번째 연속): %s", self.state["consecutive_failures"], why)
        if self.state["consecutive_failures"] >= self.lim.max_fails:
            return self.halt(f"연속 실패 {self.state['consecutive_failures']}번 — 마지막: {why}")
        self.save()
        return None

    # ---- 읽기
    def read_window(self, judge: Judge) -> tuple[Scan, dict[str, Any], str]:
        """라운드마다 워터마크 다음 행 ~ cutoff 를 읽어 잰다. 반환 (scan, 새 runs 상태, DB 시각). 상태는 호출자가 성공 뒤에 반영한다."""
        ro = make_readonly_db(self.read_creds, self.cfg.db.retry_max_sec)
        scan = Scan()
        runs_state = json.loads(json.dumps(self.state["runs"]))
        try:
            def head(cur: Any) -> tuple[str, str, list[dict[str, Any]]]:
                cur.execute("SELECT DATE_FORMAT(NOW(), '%%Y-%%m-%%d %%H:%%i:%%s') AS now,"
                            " DATE_FORMAT(NOW() - INTERVAL %s SECOND, '%%Y-%%m-%%d %%H:%%i:%%s') AS cutoff", (self.lag_sec,))
                t = cur.fetchone()
                sql = ("SELECT run_id, status, DATE_FORMAT(finished_at, '%%Y-%%m-%%d %%H:%%i:%%s') AS fin FROM qc_runs WHERE status <> 'planned' AND run_id >= %s"
                       + (f" AND eval_version IN ({','.join(['%s'] * len(self.eval_versions))})" if self.eval_versions else "") + " ORDER BY run_id")
                cur.execute(sql, (self.min_run_id, *self.eval_versions))
                return t["now"], t["cutoff"], list(cur.fetchall())

            now, cutoff, runs = ro.call_with_retry(head)
            if not self.state.get("start_at"):
                self.state["start_at"] = cutoff
            start = self.state["start_at"]
            budget = self.lim.max_rows
            for r in runs:
                rs = runs_state.setdefault(str(r["run_id"]), {"wm": [start, 0], "rows": 0, "retired": False, "swept": False})
                if rs["retired"]:
                    continue
                full = True
                while budget > 0:
                    n = min(self.page, budget)
                    t, u = rs["wm"]
                    rows = ro.call_with_retry(lambda cur, a=(int(r["run_id"]), t, t, int(u), cutoff, n): (cur.execute(WINDOW_SQL, a), list(cur.fetchall()))[1])
                    if not rows:
                        break
                    judge.add(scan, rows, self.kinds, "v2 loop")
                    rs["wm"] = [rows[-1]["mt"], int(rows[-1]["utt_id"])]
                    rs["rows"] += len(rows)
                    budget -= len(rows)
                    if len(rows) < n:
                        break
                else:
                    full = False
                if full and r["status"] == "done" and r["fin"] is not None and r["fin"] <= cutoff:
                    self._retire(ro, int(r["run_id"]), rs, start)
        finally:
            ro.close()
        return scan, runs_state, now

    def _retire(self, ro: Any, run_id: int, rs: dict[str, Any], start: str) -> None:
        """done 라운드를 다 읽었으면 행 수를 대조해 그만 읽는다. 다르면(늦게 보인 행 — 추정) 시작 지점부터 한 번 다시 읽게 되돌린다."""
        n = ro.call_with_retry(lambda cur: (cur.execute("SELECT COUNT(*) AS n FROM qc_samples WHERE run_id=%s AND measured_at >= %s", (run_id, start)),
                                            int(cur.fetchone()["n"]))[1])
        if n == rs["rows"] or rs["swept"]:
            rs["retired"] = True
            self.files.event("run_retired", run_id=run_id, rows_db=n, rows_read=rs["rows"], swept=rs["swept"])
        else:
            self.files.event("run_resweep", run_id=run_id, rows_db=n, rows_read=rs["rows"])
            rs.update(wm=[start, 0], rows=0, swept=True)

    # ---- 한 주기
    def cycle(self) -> int | None:
        """한 주기. HALT 면 EXIT_HALTED, 아니면 None."""
        st, lim = self.state, self.lim
        t0 = time.monotonic()
        ro = make_readonly_db(self.read_creds, self.cfg.db.retry_max_sec)
        try:
            judge = Judge(qc_sampler.load_ref_texts(ro), self.th, self.procs)
        except (DBUnavailable, pymysql.err.MySQLError, ValueError) as e:
            return self.fail(f"화자 참조 문장 읽기 실패: {type(e).__name__}: {e}")
        finally:
            ro.close()
        try:
            scan, runs_state, now = self.read_window(judge)
        except (DBUnavailable, pymysql.err.MySQLError) as e:
            return self.fail(f"측정 행 읽기 실패: {type(e).__name__}: {e}")
        finally:
            judge.close()
        if scan.self_bad_n:
            return self.halt(f"자기 검사 불일치 {scan.self_bad_n}행 — 저장 판으로 다시 잰 플래그가 저장값과 다르다(지표 코드·받아쓰기 글이 저장 당시와 다름). "
                             "워터마크는 그대로 — 고친 뒤 같은 행을 다시 읽는다", examples=scan.self_bad)
        today = now[:10]
        if st["daily"].get("date") != today:
            st["daily"] = {"date": today, "confirmed": 0}
        pending = {int(u): flagged_from_json(u, d) for u, d in st["pending"].items()}
        since = {int(u): d.get("since", now) for u, d in st["pending"].items()}
        new_ids = [u for u in scan.flagged if u not in pending]
        cands = {**pending}
        for u, f in scan.flagged.items():
            if u in cands:            # 미룸에 있던 발화가 새 라운드에서 또 잡힘 — 종류·run 을 합친다
                for k, run in f.runs.items():
                    if run >= cands[u].runs.get(k, -1):
                        cands[u].runs[k], cands[u].detail[k] = run, f.detail[k]
            else:
                cands[u] = f
                since[u] = now
        measured = scan.counts["measured"]
        rate = len(new_ids) / measured if measured else 0.0
        st["runs"] = runs_state                      # 읽은 행은 미룸에 담기므로 워터마크를 넘겨도 잃지 않는다
        rec: dict[str, Any] = {"now": now, "rows": dict(scan.counts), "new_flagged": len(new_ids), "by_kind": dict(scan.by_kind), "rate": round(rate, 6),
                               "pending_before": len(pending)}
        spike = measured >= lim.spike_min_rows and rate > lim.spike_rate
        remaining = max(0, lim.daily_cap - int(st["daily"]["confirmed"]))
        cap = 0 if spike else min(lim.max_per_cycle, remaining)
        order = sorted(cands, key=lambda u: (since.get(u, now), u))
        window = order[:max(cap * 4, 200)] if cap else []      # 계획에 넣는 몫(미룸이 많아도 한 주기의 읽기를 묶어 둔다) — 나머지는 미룸에 남는다
        if spike:
            out = Outcome("spike")
        else:
            try:
                out = plan_and_apply(self.read_creds, self.write_creds, self.cfg, {u: cands[u] for u in window}, self.kinds, self.th, cap,
                                     self.chunk_speakers, self.stop_marker, self.keep_file, self.keep_ledger)
            except (DBUnavailable, pymysql.err.MySQLError, qm.QcInputError) as e:
                out = Outcome("failed", summary={"error": f"{type(e).__name__}: {e}"})
        if out.status in ("spike", "cap0", "empty"):
            keep = set(order) if out.status != "empty" else set(order) - set(window)
        elif out.status in ("confirmed", "dry-run"):
            keep = (set(order) - set(window)) | set(out.deferred)
        else:                                        # 확정하지 못함(잠금·거부·실패·원장·마커) — 계획에 넣은 것을 그대로 다시 미룬다(건너뛴 것은 다음 계획이 다시 거른다)
            keep = set(order)
        if out.status == "dry-run":                  # dry-run 은 확정한 셈 치고 이어 간다(같은 대상을 주기마다 다시 세지 않게)
            st["daily"]["confirmed"] += len(out.targets)
        st["daily"]["confirmed"] += out.confirmed
        st["pending"] = {str(u): flagged_to_json(cands[u], since.get(u, now)) for u in sorted(keep)}
        st["cycles"] = int(st.get("cycles", 0)) + 1
        tot = Counter(st.get("totals") or {})
        tot.update({"rows": scan.counts["rows"], "new_flagged": len(new_ids), "confirmed": out.confirmed,
                    "dry_targets": len(out.targets) if out.status == "dry-run" else 0})
        st["totals"] = dict(tot)
        s = out.summary
        rec.update(status=out.status, cap=cap, targets=len(out.targets), confirmed=out.confirmed, deferred=len(out.deferred), pending=len(st["pending"]),
                   skipped=s.get("skipped", {}), will_close=s.get("will_close_now", 0), blockers=s.get("blockers", [])[:10], error=s.get("error"),
                   result=out.result or None, confirmed_utt_ids=out.targets if out.status == "confirmed" else [],
                   attempted_utt_ids=out.targets if out.status in ("failed", "ledger") and out.confirmed else [],   # 일부 chunk 만 커밋된 확정(감사용 — 어느 것이 커밋됐는지는 DB 상태)
                   daily=dict(st["daily"]), sec=round(time.monotonic() - t0, 1))
        self.files.event("cycle", **rec)
        st["last"] = {k: v for k, v in rec.items() if k not in ("confirmed_utt_ids", "attempted_utt_ids")}
        print(json.dumps(rec, ensure_ascii=False, default=str), flush=True)
        self.notify_cycle(rec)
        if spike:
            return self.halt(f"불량 비율 급등: 새 측정 {measured:,}행 중 {len(new_ids):,}발화({rate:.3%}) > 기준 {lim.spike_rate:.3%} — 이번 대상은 미룸에 남겼다"
                             f"(확인 뒤 버리려면 --drop-pending)", rate=rate, measured=measured)
        if out.status == "ledger":
            return self.halt("확정 뒤 원장 대조 어긋남(exit 5 · ledger_mismatches) — DB 변경은 이미 커밋됐다. 원장과 대조해 원인을 확인·복구한 뒤 재개(LLD §13-3 QMR-05)",
                             ledger_mismatches=out.result.get("ledger_mismatches"))
        if len(st["pending"]) > lim.max_pending:
            return self.halt(f"미룸 {len(st['pending']):,}건 > 상한 {lim.max_pending:,} — 상한·처리량을 확인")
        if out.status in ("failed", "blocked"):
            return self.fail(f"{out.status}: {s.get('error') or out.result.get('aborted') or s.get('blockers')}")
        if out.status not in ("stopped", "busy"):    # 잠금 대기·마커는 성공도 실패도 아니다
            st["consecutive_failures"] = 0
        self.save()
        return None

    def stop_marker(self) -> Path | None:
        """확정 직전 확인용: 정지 마커, 없으면 TERM 수신 여부(가짜 경로 `TERM`). TERM 뒤에는 새 확정을 시작하지 않는다(QRL-01 — `docker stop` 50 s 뒤 SIGKILL)."""
        return self.files.marker() or (Path("TERM") if self.term else None)

    # ---- 반복
    def wait(self, sec: float, sleep: Callable[[float], None] = time.sleep) -> None:
        """sec 동안 기다리되 마커·TERM 이 생기면 바로 깬다(1초마다 본다). 남은 시간은 sleep 에 넘긴 양으로 센다 — 주입한 sleep(시험)이 시간을 쓰지 않아도
        ⌈sec⌉ 번 안에 반드시 끝난다(벽시계로 세면 빈 sleep 이 sec 초 동안 CPU 를 태운다)."""
        left = float(sec)
        while left > 0 and not self.term and self.files.marker() is None:
            d = min(1.0, left)
            sleep(d)
            left -= d

    def run(self, interval: float, max_cycles: int | None = None, sleep: Callable[[float], None] = time.sleep) -> int:
        """마커·TERM·HALT·max_cycles 까지 주기를 반복한다."""
        n = 0
        while True:
            m = self.files.marker()
            if m is not None:
                self.files.event("stopped", marker=str(m))
                self.send(f"qc 재시도 루프 멈춤 [{self.mode}]", [f"정지 마커 {m.name} — 다시 시작하려면 마커를 지우고 같은 명령"])
                return EXIT_OK if m == self.files.stop else EXIT_HALTED
            if self.term:
                self.files.event("stopped", why="TERM")
                return EXIT_OK
            t0 = time.monotonic()
            snap = copy.deepcopy(self.state)
            try:
                rc = self.cycle()
            except Exception as e:                   # 예상 밖 오류(QRL-02) — 알리고 멈춘다. 주기 도중 바뀐 상태(워터마크 등)는 버린다(읽은 행을 잃지 않게)
                log.exception("주기 중 예상 밖 오류")
                self.state = snap
                return self.halt(f"예상 밖 오류 {type(e).__name__} — 주기 상태는 시작 전으로 되돌렸다. 로그의 traceback 을 보고 고친 뒤 재개")
            if rc is not None:
                return rc
            n += 1
            if max_cycles is not None and n >= max_cycles:
                return EXIT_OK
            self.wait(max(0.0, interval - (time.monotonic() - t0)), sleep)


def one_line(rec: dict[str, Any], lim: Limits) -> str:
    """Teams 한 줄."""
    r = rec["rows"]
    kinds = " · ".join(f"{k} {v}" for k, v in rec["by_kind"].items()) or "없음"
    act = {"confirmed": f"재시도 {rec['confirmed']:,}", "dry-run": f"재시도 예정 {rec['targets']:,}(dry-run)", "cap0": "일일 상한 도달 — 확정 안 함",
           "empty": "대상 0", "busy": "다른 실행이 잠금 — 다음 주기", "stopped": "마커 — 확정 안 함", "blocked": "거부 사유 — 확정 안 함",
           "failed": "실패", "ledger": "원장 어긋남", "spike": "불량 비율 급등 — 확정 안 함(자동 정지)"}.get(rec["status"], rec["status"])
    return (f"{rec['now']} 새 측정 {r.get('rows', 0):,}행(v2 다시 잼 {r.get('recomputed', 0):,} · 다시 잴 수 없음 {r.get('no_text', 0):,}) · 새 불량 "
            f"{rec['new_flagged']:,}({kinds} · {rec['rate']:.3%}) → {act} · 건너뜀 {sum(rec['skipped'].values()):,} · 미룸 {rec['pending']:,}"
            f" · 오늘 {rec['daily']['confirmed']:,}/{lim.daily_cap:,}")


# ---------------------------------------------------------------- backfill (기존 행 한 번에)


def backfill(cfg: AppConfig, read_creds: DbCreds, write_creds: DbCreds | None, files: Files, run_ids: Sequence[int] | None, eval_version: str | None,
             kinds: Sequence[str], th: int, cap: int, page: int, procs: int, chunk_speakers: int, keep_file: bool = False,
             keep_ledger: Path | None = None) -> tuple[int, dict[str, Any]]:
    """고른 라운드의 **모든** 측정 행을 임계판 th 로 다시 재서 한 번 계획·(확정). 반환 (exit code, 요약). 남은 대상은 같은 명령을 다시 — 이미 확정된 발화는 건너뛴다."""
    ro = make_readonly_db(read_creds, cfg.db.retry_max_sec)
    t0 = time.monotonic()
    scan = Scan()
    try:
        sql, a = (f"SELECT run_id, eval_version, status FROM qc_runs WHERE run_id IN ({','.join(['%s'] * len(run_ids))}) ORDER BY run_id", list(run_ids)) if run_ids \
            else ("SELECT run_id, eval_version, status FROM qc_runs WHERE eval_version=%s ORDER BY run_id", [eval_version])
        try:
            runs = ro.call_with_retry(lambda cur: (cur.execute(sql, a), list(cur.fetchall()))[1])
        except pymysql.err.MySQLError as e:
            err = qm.qc_input_error(e)
            if err is not None:
                raise err from e
            raise
        missing = sorted(set(run_ids or ()) - {int(r["run_id"]) for r in runs})
        if missing or not runs:
            raise ConfigError("--run-id/--eval-version", f"라운드가 없다: {missing or eval_version!r}")
        judge = Judge(qc_sampler.load_ref_texts(ro), th, procs)
        try:
            for r in runs:
                last = 0
                while True:
                    rows = ro.call_with_retry(lambda cur, a=(int(r["run_id"]), last, page): (cur.execute(ALL_SQL, a), list(cur.fetchall()))[1])
                    if not rows:
                        break
                    judge.add(scan, rows, kinds, "v2 backfill")
                    last = int(rows[-1]["utt_id"])
                    log.info("backfill run %s: %d 행 (%.0f s)", r["run_id"], scan.counts["rows"], time.monotonic() - t0)
        finally:
            judge.close()
    finally:
        ro.close()
    rec: dict[str, Any] = {"mode": "CONFIRM" if write_creds else "DRY-RUN", "runs": [{k: r[k] for k in ("run_id", "eval_version", "status")} for r in runs],
                           "threshold_version": th, "kinds": list(kinds), "rows": dict(scan.counts), "flagged": len(scan.flagged), "by_kind": dict(scan.by_kind),
                           "self_bad": scan.self_bad_n, "self_bad_examples": scan.self_bad, "cap": cap}
    if scan.self_bad_n:
        rec.update(status="selfcheck", sec=round(time.monotonic() - t0, 1))
        files.event("backfill", **rec)
        return EXIT_HALTED, rec
    if write_creds is not None and files.marker() is not None:
        rec.update(status="marker", marker=str(files.marker()))
        files.event("backfill", **rec)
        return EXIT_REFUSED, rec
    out = plan_and_apply(read_creds, write_creds, cfg, scan.flagged, kinds, th, cap, chunk_speakers, files.marker, keep_file, keep_ledger)
    rec.update(status=out.status, targets=len(out.targets), confirmed=out.confirmed, deferred=len(out.deferred), plan=out.summary, result=out.result or None,
               confirmed_utt_ids=out.targets if out.status == "confirmed" else [], sec=round(time.monotonic() - t0, 1))
    files.event("backfill", **rec)
    code = {"confirmed": EXIT_OK, "dry-run": EXIT_OK, "empty": EXIT_OK, "cap0": EXIT_OK, "busy": EXIT_REFUSED, "blocked": EXIT_REFUSED,
            "stopped": EXIT_REFUSED}.get(out.status, EXIT_HALTED)
    return code, rec


def render_backfill(rec: dict[str, Any]) -> str:
    """사람이 읽는 backfill 요약."""
    r = rec["rows"]
    p = rec.get("plan") or {}
    L = [f"[qc 재시도 backfill · {rec['mode']}] 임계판 {rec['threshold_version']} · 종류 {','.join(rec['kinds'])} · 라운드 {[x['run_id'] for x in rec['runs']]}",
         f"  측정 행 {r.get('rows', 0):,} · 다시 잼 {r.get('recomputed', 0):,} · 저장 판 그대로 {r.get('stored', 0):,} · 다시 잴 수 없음(글 없음) {r.get('no_text', 0):,}"
         f" · 읽기 오류 {r.get('read_error', 0):,} · 정리된 발화 {r.get('orphan', 0):,}",
         f"  임계판 {rec['threshold_version']} 으로 잡힌 발화 {rec['flagged']:,}: " + (" · ".join(f"{k} {v}" for k, v in rec["by_kind"].items()) or "없음")]
    if rec.get("self_bad"):
        L.append(f"  자기 검사 불일치 {rec['self_bad']}행 — 아무것도 하지 않았다(예: {rec['self_bad_examples'][:5]})")
        return "\n".join(L)
    if rec.get("status") == "marker":
        L.append(f"  정지 마커가 있어 확정하지 않았다: {rec['marker']}")
        return "\n".join(L)
    L.append(f"  결과 {rec['status']} · 대상 {rec.get('targets', 0):,}(상한 {rec['cap']:,}) · 확정 {rec.get('confirmed', 0):,} · 상한으로 미룸 {rec.get('deferred', 0):,}"
             + (" — 같은 명령을 다시 실행하면 이어서(확정된 발화는 건너뛴다)" if rec.get("deferred") else ""))
    if p.get("skipped"):
        L.append("  건너뜀: " + " · ".join(f"{k} {v}" for k, v in sorted(p["skipped"].items())))
    if p.get("will_close_now"):
        L.append(f"  planner 가 바로 「반복 실패」로 닫을 것 {p['will_close_now']}건(max_repeats)")
    if p.get("blockers"):
        L.append("  거부 사유: " + " / ".join(p["blockers"][:10]))
    if rec["mode"].startswith("DRY") and rec.get("targets"):
        L.append("→ 실제로 처리하려면 같은 명령에 --confirm")
    return "\n".join(L)


# ---------------------------------------------------------------- CLI


def main(argv: list[str] | None = None, sleep: Callable[[float], None] = time.sleep) -> int:
    """CLI."""
    ap = argparse.ArgumentParser(prog="qc_retry_loop", description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--env-file", default=".env")
    ap.add_argument("--read-prefix", default="DB_RO_", help="읽기 계정 env 접두(세션 READ ONLY). 쓰기는 config db.env_prefix(qc_mark_retry --confirm 과 같은 계정)")
    ap.add_argument("--kinds", default=",".join(LOOP_KINDS), help="tail·repeat·collapse 중(쉼표) — 누출·빈 소리는 고를 수 없다")
    ap.add_argument("--threshold-version", type=int, choices=sorted(v for v in THRESHOLDS if v >= 2), default=TARGET_TH, help="판정 임계판(기본 2)")
    ap.add_argument("--eval-version", nargs="+", default=None, help="이 eval_version 의 라운드만(루프) · backfill 은 하나")
    ap.add_argument("--run-id", type=int, nargs="+", default=None, help="backfill 대상 라운드")
    ap.add_argument("--min-run-id", type=int, default=0, help="이 run_id 이상만 본다(루프)")
    ap.add_argument("--interval-sec", type=float, default=600)
    ap.add_argument("--max-per-cycle", type=int, default=Limits.max_per_cycle, help="주기당(backfill 은 실행당) 확정 상한 — 엄격")
    ap.add_argument("--daily-cap", type=int, default=Limits.daily_cap, help="하루 확정 상한(날짜 = DB 시각, 재시작해도 이어 센다)")
    ap.add_argument("--spike-rate", type=float, default=Limits.spike_rate, help="새 측정 행 중 새로 잡힌 발화 비율이 이것을 넘으면 자동 정지")
    ap.add_argument("--spike-min-rows", type=int, default=Limits.spike_min_rows, help="급등 판정에 필요한 최소 새 측정 행 수")
    ap.add_argument("--max-fails", type=int, default=Limits.max_fails, help="연속 실패 이 횟수면 자동 정지")
    ap.add_argument("--max-pending", type=int, default=Limits.max_pending, help="미룸이 이것을 넘으면 자동 정지")
    ap.add_argument("--max-rows", type=int, default=Limits.max_rows, help="한 주기에 읽는 측정 행 상한(밀린 뒤 따라잡기 — 나머지는 다음 주기)")
    ap.add_argument("--lag-sec", type=int, default=120, help="DB 시각에서 이만큼 전까지만 읽는다(커밋 지연)")
    ap.add_argument("--page", type=int, default=5000)
    ap.add_argument("--procs", type=int, default=1, help="다시 재기 프로세스 수")
    ap.add_argument("--chunk-speakers", type=int, default=qm.DEFAULT_CHUNK_SPEAKERS)
    ap.add_argument("--state-dir", default="output/qc_eval/retry_loop")
    ap.add_argument("--start-at", default=None, help="상태가 새로 만들어질 때의 시작 시각(기본 = 첫 주기의 DB 시각 − lag). 이미 있으면 무시")
    ap.add_argument("--drop-pending", action="store_true", help="시작할 때 미룸을 비운다(사람 결정 — 급등 정지 뒤 그 대상을 버릴 때)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--once", action="store_true", help="한 주기만")
    g.add_argument("--max-cycles", type=int, default=None)
    g.add_argument("--backfill", action="store_true", help="고른 라운드(--run-id · --eval-version)의 모든 행을 한 번(상한 적용)")
    ap.add_argument("--no-notify", action="store_true", help="Teams 알림 끔(NOTIFY_TEAMS=0 과 같다)")
    ap.add_argument("--notify-min-targets", type=int, default=NOTIFY_MIN_TARGETS,
                    help="정상 주기도 확정(dry-run 은 예정)이 이 건수 이상이면 알린다(기본 50 · 정상 주기는 하루 한 번 요약으로 갈음 — QRL-06)")
    ap.add_argument("--notify-every-cycle", action="store_true", help="정상 주기도 매번 한 줄 알린다(구버전 동작)")
    ap.add_argument("--keep-file", action="store_true",
                    help="소리를 _failed_audio 로 옮기지 않고 원래 자리에 둔다(qc_mark_retry --keep-file 과 같은 길 — audio_path=NULL, 원래 경로는 저널). 기본 꺼짐")
    ap.add_argument("--keep-ledger", default=None, help="--keep-file 저널 경로(기본 qc_mark_retry 와 같은 <프로젝트>/output/qc_keep_file_ledger.jsonl)")
    ap.add_argument("--confirm", action="store_true", help="실제로 재시도 대기열에 넣는다(없으면 dry-run — 읽기 전용)")
    ap.add_argument("--json", action="store_true", help="backfill 요약을 JSON 으로")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        kinds = qm.parse_kinds(args.kinds)
        if any(k not in LOOP_KINDS for k in kinds):      # qc_mark_retry 의 empty·bad_cer 는 문장·글 규칙이 필요하다(이 루프의 다시 재기는 플래그만 본다) — 순환 러너·CLI 의 몫
            raise ConfigError("--kinds", f"루프는 {LOOP_KINDS} 중(쉼표) — 받음 {args.kinds!r}")
        if args.keep_ledger and not args.keep_file:
            raise ConfigError("--keep-ledger", "--keep-file 과 함께만 쓴다")
        ints = (args.max_per_cycle, args.daily_cap, args.spike_min_rows, args.max_fails, args.max_pending, args.max_rows, args.page, args.procs, args.chunk_speakers, args.notify_min_targets)
        if min(ints) < 1 or args.interval_sec < 0 or args.lag_sec < 0 or not (0 < args.spike_rate <= 1) or (args.max_cycles is not None and args.max_cycles < 1):
            raise ConfigError("상한 인자", "상한·page·procs 는 1 이상, interval·lag 는 0 이상, spike-rate 는 (0, 1]")
        if args.backfill and bool(args.run_id) == bool(args.eval_version):
            raise ConfigError("--backfill", "--run-id 또는 --eval-version(하나) 중 하나가 필요하다")
        if args.backfill and args.eval_version and len(args.eval_version) != 1:
            raise ConfigError("--eval-version", "backfill 은 eval_version 하나")
        if not args.backfill and args.run_id:
            raise ConfigError("--run-id", "루프는 --eval-version·--min-run-id 로 고른다(--run-id 는 --backfill 전용)")
        if args.start_at is not None:
            time.strptime(args.start_at, "%Y-%m-%d %H:%M:%S")
        cfg = load_config(args.config, env_path=None if args.env_file == "none" else args.env_file)
        read_creds = load_db_creds(args.read_prefix)
        write_creds = load_db_creds(cfg.db.env_prefix) if args.confirm else None
    except (ConfigError, OSError, ValueError) as e:
        log.error("설정 오류: %s", e)
        return EXIT_CONFIG
    if write_creds is not None and cred_target(read_creds) != cred_target(write_creds):
        log.error("읽기 계정(%s)과 쓰기 계정(%s)이 가리키는 DB(호스트·포트·이름)가 다르다 — 시작하지 않는다", args.read_prefix, cfg.db.env_prefix)
        return EXIT_REFUSED
    files = Files(Path(args.state_dir), args.confirm)
    keep_ledger = Path(args.keep_ledger) if args.keep_ledger else None
    if args.backfill:
        try:
            code, rec = backfill(cfg, read_creds, write_creds, files, args.run_id, (args.eval_version or [None])[0], kinds, args.threshold_version,
                                 args.max_per_cycle, args.page, args.procs, args.chunk_speakers, args.keep_file, keep_ledger)
        except ConfigError as e:
            log.error("설정 오류: %s", e)
            return EXIT_CONFIG
        except qm.QcInputError as e:
            log.error("%s", e)
            return EXIT_REFUSED
        except DBUnavailable as e:
            log.error("DB 불가: %s", e)
            return EXIT_DB
        print(json.dumps(rec, ensure_ascii=False, default=str) if args.json else render_backfill(rec))
        return code
    lock = hold_lock(files.lock)
    if lock is None:
        log.error("같은 모드의 루프가 이미 돈다(잠금 %s)", files.lock)
        return EXIT_REFUSED
    try:
        m = files.marker()
        if m is not None:
            log.error("정지 마커가 있다 — 시작하지 않는다: %s (원인을 확인한 뒤 사람이 지운다)", m)
            return EXIT_REFUSED
        try:
            loop = Loop(cfg, read_creds, write_creds, files, kinds, args.threshold_version,
                        Limits(args.max_per_cycle, args.daily_cap, args.spike_rate, args.spike_min_rows, args.max_fails, args.max_pending, args.max_rows),
                        args.eval_version, args.min_run_id, args.lag_sec, args.page, args.procs, args.chunk_speakers,
                        None if args.env_file == "none" else args.env_file, not args.no_notify and os.environ.get("NOTIFY_TEAMS", "1") != "0", args.start_at,
                        args.notify_min_targets, args.notify_every_cycle, args.keep_file, keep_ledger)
        except ConfigError as e:
            log.error("설정 오류: %s", e)
            return EXIT_CONFIG
        if args.drop_pending and loop.state.get("pending"):
            files.event("drop_pending", n=len(loop.state["pending"]), utt_ids=sorted(int(u) for u in loop.state["pending"])[:50])
            loop.state["pending"] = {}
            loop.save()

        def on_term(signum: int, frame: Any) -> None:  # noqa: ARG001
            loop.term = True

        signal.signal(signal.SIGTERM, on_term)
        files.event("start", mode=loop.mode, kinds=list(kinds), threshold_version=args.threshold_version, limits=vars(loop.lim), interval_sec=args.interval_sec,
                    eval_versions=args.eval_version, min_run_id=args.min_run_id, read_prefix=args.read_prefix,
                    write_prefix=cfg.db.env_prefix if args.confirm else None, pid=os.getpid(), keep_file=args.keep_file,
                    keep_ledger=str(keep_ledger or qm.default_keep_ledger()) if args.keep_file else None)
        return loop.run(args.interval_sec, 1 if args.once else args.max_cycles, sleep)
    finally:
        lock.close()


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
