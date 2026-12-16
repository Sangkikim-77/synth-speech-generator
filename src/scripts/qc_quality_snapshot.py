'품질 순환의 「매일 같은 기준 스냅샷」'

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import sys
import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_SRC = str(Path(__file__).resolve().parents[1])
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from lib.config import DbCreds, load_config, load_db_creds  # noqa: E402
from lib.db import Db  # noqa: E402
from lib.errors import ConfigError, DBUnavailable  # noqa: E402
from lib.failures import REFUSE_PREFIX, like_escape  # noqa: E402
from lib.qc_judge import CER_EPS, RETEST_EVAL_VERSION, UNION_FLAGS  # noqa: E402
from scripts.qc_cycle_stage0 import INDEX_HINTS, assert_read_only_sql, to_tsv, write_atomic  # noqa: E402

log = logging.getLogger("qc_quality_snapshot")

EXIT_OK, EXIT_CONFIG, EXIT_DB, EXIT_PARTIAL = 0, 2, 3, 4
PROJECT = Path(__file__).resolve().parents[2]
EVAL_BASE = "w3gpu-2"                       # 전수검사 라운드
EVAL_RETEST = RETEST_EVAL_VERSION           # 재검사 라운드(w3gpu-retest — w3gpu-retest-1 은 다른 판이라 세지 않는다)
EVAL_VERSIONS = (EVAL_BASE, EVAL_RETEST)
CER_BAD = 0.2                               # THRESHOLDS[1·2]["bad_cer"] — 시험이 대조한다
TV_KEYS = (1, 2)                            # 임계판(lib.qc_metrics.THRESHOLDS 의 키 — 시험이 대조한다)
BIN_ZERO = -1                               # CER 이 정확히 0 인 구간
BIN_CAP = 5000                              # cer ≥ 5 는 한 구간(0.001 폭 × 5000)
LEAK_COL = "leak_flag"
ANOMALY_COLS = tuple(col for kind, col in UNION_FLAGS if kind != "leak")        # bad_flag·tail_flag·repeat_flag·collapse_flag·empty_flag
KIND_OF = {col: kind for kind, col in UNION_FLAGS}
FLAG_COLS = tuple(col for _, col in UNION_FLAGS)                                   # 여섯 플래그 — 하나라도 NULL 이면 「불완전」
GRADES = ("good", "caution", "bad", "hold")
ALIVE_JOIN = "JOIN utterances u ON u.utt_id = q.utt_id AND u.status = 'synthesized'"
DEFAULT_EDGES = (0.0, 0.0025, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1)
QUANTILES = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)
GROUP_FIELDS = ("n", "leak", "tail", "repeat", "collapse", "empty", "bad", "anom", "incomplete", "cer_n", "bad_eps", "tv1", "tv2")
GROUP_FLOATS = ("cer_sum", "cer_sum_clip")


class SnapshotError(RuntimeError):
    """설정·입력 오류(exit 2)."""


# ---------------------------------------------------------------- 파라미터


@dataclass(frozen=True)
class Params:
    """등급·누출 경계(인자로 받는다)."""

    min_n: int = 100
    caution_rate: float = 0.01
    bad_rate: float = 0.03
    leak_rate: float = 0.01
    hist_edges: tuple[float, ...] = DEFAULT_EDGES

    def validate(self) -> None:
        """값 범위. Raises: SnapshotError."""
        if self.min_n < 1:
            raise SnapshotError("--min-n ≥ 1")
        if not (0 < self.caution_rate <= self.bad_rate <= 1) or not (0 < self.leak_rate <= 1):
            raise SnapshotError("0 < --caution-rate ≤ --bad-rate ≤ 1 · 0 < --leak-rate ≤ 1 이어야 한다")
        e = self.hist_edges
        if len(e) < 2 or any(b <= a for a, b in zip(e, e[1:], strict=False)) or e[0] != 0:
            raise SnapshotError("--hist-edges 는 0 에서 시작하는 오름차순 2개 이상")

    def fingerprint(self, alive: bool, hint: str) -> dict[str, Any]:
        """체크포인트를 다시 쓸 수 있는 조건 — 원자료에 영향 주는 값만(등급 경계는 후처리라 빠진다)."""
        return {"eval_versions": list(EVAL_VERSIONS), "cer_bad": CER_BAD, "alive": alive, "hint": hint, "bin_cap": BIN_CAP}


# ---------------------------------------------------------------- 구간 · 합(순수)


def cer_bin(cer: float | None) -> int | None:
    """CER → 구간 번호. NULL → None · 정확히 0 → -1 · 그 밖 `floor(cer×1000)`(상한 5000). SQL `IF(cer=0,-1,LEAST(FLOOR(cer*1000),5000))` 과 같은 식이다."""
    if cer is None:
        return None
    c = float(cer)
    if c == 0:
        return BIN_ZERO
    return min(math.floor(c * 1000), BIN_CAP)


def bin_value(b: int) -> float:
    """구간 → 대표값(구간의 아래 끝 — 근사 오차 < 0.001)."""
    return 0.0 if b == BIN_ZERO else b / 1000


def group_of_row(row: Mapping[str, Any], cer_bad: float = CER_BAD) -> dict[str, Any]:
    """측정 행 하나 → SQL 의 한 묶음(화자·구간) 행과 같은 모양(n=1). 플래그는 `=1` 로만 켜진 것으로 본다(NULL 은 꺼짐 + incomplete)."""
    on = {c: row.get(c) == 1 or row.get(c) is True for c in FLAG_COLS}
    cer = row.get("cer")
    tv = row.get("threshold_version")
    return {
        "speaker_id": row["speaker_id"], "b": cer_bin(cer), "n": 1, "leak": int(on[LEAK_COL]), "tail": int(on["tail_flag"]), "repeat": int(on["repeat_flag"]),
        "collapse": int(on["collapse_flag"]), "empty": int(on["empty_flag"]), "bad": int(on["bad_flag"]), "anom": int(any(on[c] for c in ANOMALY_COLS)),
        "incomplete": int(any(row.get(c) is None for c in FLAG_COLS)), "cer_n": int(cer is not None),
        "cer_sum": 0.0 if cer is None else float(cer), "cer_sum_clip": 0.0 if cer is None else min(1.0, float(cer)),
        "bad_eps": int(cer is not None and float(cer) > cer_bad + CER_EPS), "tv1": int(tv == 1), "tv2": int(tv == 2),
    }


@dataclass
class Acc:
    """화자 하나(또는 전체)의 합 + CER 구간 히스토그램. 더하고 뺄 수 있다(재검사 보정)."""

    n: int = 0
    leak: int = 0
    tail: int = 0
    repeat: int = 0
    collapse: int = 0
    empty: int = 0
    bad: int = 0
    anom: int = 0
    incomplete: int = 0
    cer_n: int = 0
    bad_eps: int = 0
    tv1: int = 0
    tv2: int = 0
    cer_sum: float = 0.0
    cer_sum_clip: float = 0.0
    hist: dict[int, int] = field(default_factory=dict)

    def add_group(self, g: Mapping[str, Any], sign: int = 1) -> None:
        """묶음 행 하나를 더한다(sign=-1 이면 뺀다). 없는 열·None 은 0."""
        for k in GROUP_FIELDS:
            setattr(self, k, getattr(self, k) + sign * int(g.get(k) or 0))
        for k in GROUP_FLOATS:
            setattr(self, k, getattr(self, k) + sign * float(g.get(k) or 0.0))
        b = g.get("b")
        if b is not None:
            b = int(b)
            self.hist[b] = self.hist.get(b, 0) + sign * int(g.get("n") or 0)

    def merge(self, o: Acc) -> None:
        """다른 합을 더한다(화자들 → 전체)."""
        for k in GROUP_FIELDS + GROUP_FLOATS:
            setattr(self, k, getattr(self, k) + getattr(o, k))
        for b, c in o.hist.items():
            self.hist[b] = self.hist.get(b, 0) + c

    def negatives(self) -> list[str]:
        """음수가 된 항목(보정이 어긋났다는 신호) 이름."""
        bad = [k for k in GROUP_FIELDS if getattr(self, k) < 0]
        return bad + [f"hist[{b}]" for b, c in self.hist.items() if c < 0]

    def to_json(self) -> dict[str, Any]:
        """체크포인트용(히스토그램 키는 글자)."""
        d: dict[str, Any] = {k: getattr(self, k) for k in GROUP_FIELDS + GROUP_FLOATS}
        d["hist"] = {str(b): c for b, c in self.hist.items() if c}
        return d

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> Acc:
        """`to_json` 의 역."""
        a = cls()
        for k in GROUP_FIELDS:
            setattr(a, k, int(d.get(k) or 0))
        for k in GROUP_FLOATS:
            setattr(a, k, float(d.get(k) or 0.0))
        a.hist = {int(b): int(c) for b, c in (d.get("hist") or {}).items()}
        return a


def hist_quantile(hist: Mapping[int, int], q: float) -> float | None:
    """구간 히스토그램의 q 분위수(nearest-rank — 순위 ⌈q·N⌉ 번째가 든 구간의 대표값). 비어 있으면 None."""
    total = sum(hist.values())
    if total <= 0:
        return None
    rank = max(1, math.ceil(q * total))
    run = 0
    for b in sorted(hist):
        run += hist[b]
        if run >= rank:
            return bin_value(b)
    return bin_value(max(hist))      # pragma: no cover — 음수 구간이 섞인 비정상 입력에서만


def cer_stats(a: Acc) -> dict[str, Any]:
    """CER 통계(근사 분위수 + 정확한 평균). cer 가 없는 행은 평균·분위수에서 빠진다."""
    if a.cer_n <= 0:
        return {"cer_n": 0, "cer_median": None, "cer_mean": None, "cer_mean_clip": None, "cer_p90": None, "cer_p99": None}
    return {"cer_n": a.cer_n, "cer_median": hist_quantile(a.hist, 0.5), "cer_mean": a.cer_sum / a.cer_n, "cer_mean_clip": a.cer_sum_clip / a.cer_n,
            "cer_p90": hist_quantile(a.hist, 0.9), "cer_p99": hist_quantile(a.hist, 0.99)}


def rate(num: int | float, den: int | float) -> float | None:
    """비율(분모 0 이면 None)."""
    return (num / den) if den else None


def grade_of(a: Acc, p: Params) -> str:
    """화자 등급 — hold(n < min_n) · good(< caution) · caution(< bad) · bad. 경계는 위 등급(`>=`)."""
    if a.n < p.min_n:
        return "hold"
    r = a.anom / a.n
    if r >= p.bad_rate:
        return "bad"
    if r >= p.caution_rate:
        return "caution"
    return "good"


def is_leak_speaker(a: Acc, p: Params) -> bool:
    """누출 화자 — n ≥ min_n 이고 누출률 ≥ leak_rate."""
    return a.n >= p.min_n and a.leak / a.n >= p.leak_rate


def stage0_leak_class(a: Acc, min_n: int = 1000, theta: float = 0.01, watch: float = 0.0015) -> str:
    """stage0 의 누출 화자 분류(`qc_cycle_stage0.classify_speaker` 와 같은 규칙: LOW_N · SUSPECT_REF · WATCH · OK)."""
    if a.n < min_n:
        return "LOW_N"
    r = a.leak / a.n
    return "SUSPECT_REF" if r >= theta else "WATCH" if r >= watch else "OK"


def nearest_rank(sorted_vals: Sequence[float], q: float) -> float | None:
    """정렬된 값의 q 분위수(nearest-rank)."""
    if not sorted_vals:
        return None
    return sorted_vals[max(1, math.ceil(q * len(sorted_vals))) - 1]


def rate_histogram(rates: Sequence[float], edges: Sequence[float]) -> list[dict[str, Any]]:
    """화자 이상 비율의 구간 분포 — 구간 [edges[i], edges[i+1]) 과 마지막 [edges[-1], ∞). 경계값은 위 구간."""
    out = []
    for i, lo in enumerate(edges):
        hi = edges[i + 1] if i + 1 < len(edges) else None
        out.append({"lo": lo, "hi": hi, "speakers": sum(1 for r in rates if r >= lo and (hi is None or r < hi))})
    return out


# ---------------------------------------------------------------- SQL (읽기 전용 · run 단위)


def _flag_on(col: str) -> str:
    return f"q.{col} = 1"


def group_sql(hint: str, max_ms: int, alive: bool = True) -> str:
    """라운드 하나의 (화자, CER 구간) 묶음 합 쿼리. 파라미터 순서: (cer_bad + CER_EPS, run_id)."""
    anom = " OR ".join(_flag_on(c) for c in ANOMALY_COLS)
    incomplete = " OR ".join(f"q.{c} IS NULL" for c in FLAG_COLS)
    cols = ", ".join([
        "q.speaker_id", f"IF(q.cer IS NULL, NULL, IF(q.cer = 0, {BIN_ZERO}, LEAST(FLOOR(q.cer * 1000), {BIN_CAP}))) b", "COUNT(*) n",
        f"SUM({_flag_on(LEAK_COL)}) leak", f"SUM({_flag_on('tail_flag')}) `tail`", f"SUM({_flag_on('repeat_flag')}) `repeat`",
        f"SUM({_flag_on('collapse_flag')}) `collapse`", f"SUM({_flag_on('empty_flag')}) `empty`", f"SUM({_flag_on('bad_flag')}) bad",
        f"SUM({anom}) anom", f"SUM({incomplete}) incomplete", "COUNT(q.cer) cer_n", "SUM(q.cer) cer_sum", "SUM(LEAST(q.cer, 1)) cer_sum_clip",
        "SUM(q.cer > %s) bad_eps", "SUM(q.threshold_version = 1) tv1", "SUM(q.threshold_version = 2) tv2",
    ])
    frm = f"FROM qc_samples q{' ' + hint if hint else ''}{' ' + ALIVE_JOIN if alive else ''}"
    return assert_read_only_sql(f"SELECT /*+ MAX_EXECUTION_TIME({int(max_ms)}) */ {cols} {frm} WHERE q.run_id = %s AND q.read_error IS NULL GROUP BY q.speaker_id, b")


def runs_sql() -> str:
    """대상 라운드(done · eval_version 이 EVAL_VERSIONS). 파라미터: EVAL_VERSIONS."""
    ph = ",".join(["%s"] * len(EVAL_VERSIONS))
    return assert_read_only_sql(f"SELECT run_id, eval_version, n_measured FROM qc_runs WHERE status = 'done' AND eval_version IN ({ph}) ORDER BY run_id")


def skipped_runs_sql() -> str:
    """세지 않은 라운드(running 인 대상 판) 요약 — 기록용."""
    ph = ",".join(["%s"] * len(EVAL_VERSIONS))
    return assert_read_only_sql(f"SELECT eval_version, status, COUNT(*) runs FROM qc_runs WHERE status <> 'done' AND eval_version IN ({ph}) GROUP BY eval_version, status")


RETEST_IDS_SQL = ("SELECT DISTINCT q.utt_id FROM qc_runs r JOIN qc_samples q ON q.run_id = r.run_id "
                  "WHERE r.eval_version = %s AND r.status = 'done' AND q.read_error IS NULL ORDER BY q.utt_id")


def retest_ids_sql() -> str:
    """재검사 행이 있는 발화 id 목록 쿼리. 파라미터: (EVAL_RETEST,)."""
    return assert_read_only_sql(RETEST_IDS_SQL)


def candidate_rows_sql(n_ids: int) -> str:
    """발화 id 들의 모든 측정 행(idx_utt — 조인 없음: eval_version·done 거름은 호출자가 라운드 표로, 지금 살아 있는지는 `alive_ids_sql` 로). 파라미터: utt_id n_ids 개."""
    if n_ids < 1:
        raise ValueError("n_ids ≥ 1")
    flags = ", ".join(f"q.{c}" for c in FLAG_COLS)
    return assert_read_only_sql(
        f"SELECT q.utt_id, q.speaker_id, q.run_id, q.measured_at, q.read_error, q.threshold_version, {flags}, CAST(q.cer AS DOUBLE) AS cer"
        f" FROM qc_samples q FORCE INDEX (idx_utt) WHERE q.utt_id IN ({','.join(['%s'] * n_ids)})")


def alive_ids_sql(n_ids: int) -> str:
    """발화 id 들 중 지금 합성 성공 상태인 것(PK 조회). 파라미터: utt_id n_ids 개."""
    if n_ids < 1:
        raise ValueError("n_ids ≥ 1")
    return assert_read_only_sql(f"SELECT utt_id FROM utterances WHERE status = 'synthesized' AND utt_id IN ({','.join(['%s'] * n_ids)})")


def run_utt_sample_sql(limit: int) -> str:
    """겹침 점검용 — 한 라운드의 발화 id 앞 limit 개. 파라미터: (run_id,)."""
    return assert_read_only_sql(f"SELECT utt_id FROM qc_samples WHERE run_id = %s ORDER BY utt_id LIMIT {int(limit)}")


def dup_rows_sql(n_ids: int) -> str:
    """겹침 점검용 — 발화 id 들의 측정 행(run_id 만, idx_utt — 전수검사 라운드만 세는 것은 호출자). 파라미터: utt_id n_ids 개."""
    if n_ids < 1:
        raise ValueError("n_ids ≥ 1")
    return assert_read_only_sql(f"SELECT q.utt_id, q.run_id FROM qc_samples q FORCE INDEX (idx_utt) WHERE q.utt_id IN ({','.join(['%s'] * n_ids)}) AND q.read_error IS NULL")


QC_FAIL_SQL = ("SELECT speaker_id, COUNT(*) requested, SUM(retry_state = 'failed_again') failed_again, "
               "SUM(retry_state = 'failed_again' AND error LIKE %s ESCAPE '!') exhausted FROM utt_failures WHERE LEFT(requested_by, 3) = 'qc:' GROUP BY speaker_id")


def qc_fail_sql() -> str:
    """qc 재시도 기록 화자별 합 쿼리. 파라미터: (REFUSED_LIKE,)."""
    return assert_read_only_sql(QC_FAIL_SQL)


REFUSED_LIKE = like_escape(REFUSE_PREFIX) + "%"


def _fetch(db: Db, sql: str, args: Sequence[Any] = ()) -> list[dict[str, Any]]:
    """읽기 전용 세션에서 SELECT 한 번(재시도는 Db.call_with_retry)."""
    assert_read_only_sql(sql)

    def go(cur: Any) -> list[dict[str, Any]]:
        cur.execute(sql, tuple(args) or None)
        return list(cur.fetchall())

    return db.call_with_retry(go)


def chunked(seq: Sequence[Any], n: int) -> Iterable[Sequence[Any]]:
    """seq 를 n 개씩."""
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def _plain(r: Mapping[str, Any]) -> dict[str, Any]:
    """Decimal 등을 JSON 으로 쓸 수 있는 수로."""
    return {k: (v if (v is None or isinstance(v, str | int)) else float(v)) for k, v in r.items()}


# ---------------------------------------------------------------- 수집


def collect_run(db: Db, run_id: int, hint: str, max_ms: int, alive: bool) -> list[dict[str, Any]]:
    """라운드 하나의 묶음 행들."""
    return [_plain(r) for r in _fetch(db, group_sql(hint, max_ms, alive), (CER_BAD + CER_EPS, run_id))]


def fold_groups(acc: dict[str, Acc], groups: Iterable[Mapping[str, Any]]) -> None:
    """묶음 행들을 화자별 합에 더한다."""
    for g in groups:
        acc.setdefault(g["speaker_id"], Acc()).add_group(g)


def save_checkpoint(path: Path, fingerprint: Mapping[str, Any], done: Sequence[int], acc: Mapping[str, Acc]) -> None:
    """체크포인트(원자 쓰기)."""
    write_atomic(path, json.dumps({"fingerprint": dict(fingerprint), "done_runs": sorted(done), "speakers": {s: a.to_json() for s, a in acc.items()}}, ensure_ascii=False))


def load_checkpoint(path: Path, fingerprint: Mapping[str, Any]) -> tuple[set[int], dict[str, Acc]]:
    """같은 지문의 체크포인트면 (끝낸 라운드, 화자 합). 없거나 지문이 다르거나 깨졌으면 ({}, {})."""
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set(), {}
    if d.get("fingerprint") != dict(fingerprint):
        return set(), {}
    return {int(r) for r in d.get("done_runs", [])}, {s: Acc.from_json(a) for s, a in (d.get("speakers") or {}).items()}


def collect_base(db: Db, runs: Sequence[Mapping[str, Any]], out_work: Path, p: Params, hint: str, max_ms: int, alive: bool, sleep_sec: float,
                 checkpoint_every: int) -> tuple[dict[str, Acc], list[dict[str, Any]], list[int]]:
    """모든 대상 라운드를 순차로 모은다(이어 받기). 반환 (화자 합, 실패 라운드, 이번에 쿼리한 라운드 id)."""
    fp = p.fingerprint(alive, hint)
    ck = out_work / "checkpoint.json"
    done, acc = load_checkpoint(ck, fp)
    todo = [int(r["run_id"]) for r in runs if int(r["run_id"]) not in done]
    wanted = {int(r["run_id"]) for r in runs}
    if done - wanted:     # 체크포인트에 있는데 이번 대상에 없는 라운드가 있으면 합이 섞인다 — 처음부터
        done, acc, todo = set(), {}, [int(r["run_id"]) for r in runs]
    failed: list[dict[str, Any]] = []
    queried: list[int] = []
    t0 = time.monotonic()
    for i, rid in enumerate(todo):
        try:
            groups = collect_run(db, rid, hint, max_ms, alive)
        except DBUnavailable:
            save_checkpoint(ck, fp, done, acc)
            raise
        except Exception as e:   # 시간 초과·일시 오류 — 이 라운드만 실패로 기록(다시 실행하면 이어 받는다)
            log.error("run %d 실패: %s", rid, f"{type(e).__name__}: {e}"[:200])
            failed.append({"run_id": rid, "error": type(e).__name__})
            continue
        fold_groups(acc, groups)
        done.add(rid)
        queried.append(rid)
        if checkpoint_every and len(queried) % checkpoint_every == 0:
            save_checkpoint(ck, fp, done, acc)
            log.info("진행 %d/%d (run %d, 경과 %.0fs)", i + 1, len(todo), rid, time.monotonic() - t0)
        if sleep_sec > 0:
            time.sleep(sleep_sec)
    save_checkpoint(ck, fp, done, acc)
    return acc, failed, queried


def pick_latest(rows: Iterable[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    """읽기 오류 없는 행 중 최신 1행 — `(measured_at, run_id)` 가 가장 큰 것. 없으면 None."""
    ok = [r for r in rows if r.get("read_error") is None]
    if not ok:
        return None
    return max(ok, key=lambda r: (str(r.get("measured_at") or ""), int(r["run_id"])))


def apply_retest_override(acc: dict[str, Acc], rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """재검사 행이 있는 발화를 「최신 1행」으로 고친다 — 전수검사 행(SQL 합에 이미 들어 있다)을 빼고 최신 행을 더한다. 지금 살아 있지 않은 발화는 SQL 합에도 없었으므로 건드리지 않는다.
    rows = `candidate_rows_sql` 의 행(두 eval_version). 반환 통계."""
    by: dict[int, list[Mapping[str, Any]]] = {}
    for r in rows:
        by.setdefault(int(r["utt_id"]), []).append(r)
    st: Counter[str] = Counter()
    for _utt, rs in by.items():
        ok = [r for r in rs if r.get("read_error") is None]
        if not ok:
            st["no_valid_row"] += 1
            continue
        if not any(bool(r.get("alive")) for r in rs):
            st["not_alive"] += 1
            continue
        base = [r for r in ok if r["eval_version"] == EVAL_BASE]
        latest = pick_latest(ok)
        assert latest is not None
        for r in base:
            acc.setdefault(r["speaker_id"], Acc()).add_group(group_of_row(r), -1)
        acc.setdefault(latest["speaker_id"], Acc()).add_group(group_of_row(latest), +1)
        st["utts"] += 1
        st["overridden_by_retest"] += int(latest["eval_version"] != EVAL_BASE)
        st["retest_only"] += int(not base)
        st["base_duplicate"] += int(len(base) > 1)
    return {k: st.get(k, 0) for k in ("utts", "overridden_by_retest", "retest_only", "base_duplicate", "not_alive", "no_valid_row")}


def collect_retest_override(db: Db, acc: dict[str, Acc], run_eval: Mapping[int, str], chunk: int = 2000) -> dict[str, Any]:
    """재검사 발화 id → 그 발화의 모든 행(idx_utt, 조인 없음) → 대상 라운드(run_eval: done 라운드 → eval_version)만 남기고 살아 있는지를 붙여 `apply_retest_override`. 반환 통계(+ 재검사 발화 수)."""
    ids = [int(r["utt_id"]) for r in _fetch(db, retest_ids_sql(), (EVAL_RETEST,))]
    rows: list[dict[str, Any]] = []
    for part in chunked(ids, chunk):
        alive = {int(r["utt_id"]) for r in _fetch(db, alive_ids_sql(len(part)), list(part))}
        for r in _fetch(db, candidate_rows_sql(len(part)), list(part)):
            ev = run_eval.get(int(r["run_id"]))
            if ev is not None:
                rows.append({**r, "eval_version": ev, "alive": int(r["utt_id"]) in alive})
    st = apply_retest_override(acc, rows)
    st["retest_utts"] = len(ids)
    return st


def check_base_duplicates(db: Db, base_run_ids: Sequence[int], sample_runs: Sequence[int], limit: int = 5000, chunk: int = 2000) -> dict[str, Any]:
    """전수검사 라운드 간 발화 겹침 표본 점검 — 고른 라운드마다 발화 id 앞 limit 개가 전수검사 라운드 전체에 2행 이상인지. (겹침이 없다는 증명이 아니라 표본 점검)"""
    base = set(base_run_ids)
    out: dict[str, Any] = {"sampled_runs": list(sample_runs), "limit_per_run": limit, "sampled_utts": 0, "duplicate_utts": 0}
    for rid in sample_runs:
        ids = [int(r["utt_id"]) for r in _fetch(db, run_utt_sample_sql(limit), (rid,))]
        out["sampled_utts"] += len(ids)
        for part in chunked(ids, chunk):
            cnt = Counter(int(r["utt_id"]) for r in _fetch(db, dup_rows_sql(len(part)), list(part)) if int(r["run_id"]) in base)
            out["duplicate_utts"] += sum(1 for c in cnt.values() if c > 1)
    return out


def sample_run_ids(run_ids: Sequence[int], k: int = 3) -> list[int]:
    """처음·가운데·마지막 라운드(최대 k 개, 중복 제거)."""
    if not run_ids:
        return []
    picks = [run_ids[0], run_ids[len(run_ids) // 2], run_ids[-1]][:max(k, 1)]
    return sorted(set(picks))


# ---------------------------------------------------------------- 스냅샷 조립


def build_speaker_rows(acc: Mapping[str, Acc], all_speakers: Iterable[str], qcf: Mapping[str, Mapping[str, Any]], p: Params,
                       base: Mapping[str, Mapping[str, Any]] | None = None) -> list[dict[str, Any]]:
    """화자별 한 줄(전체 화자 — 측정이 없는 화자도 n=0 · hold). base = stage0 에서 다시 계산한 화자 기준값."""
    rows = []
    for s in sorted(set(all_speakers) | set(acc)):
        a = acc.get(s, Acc())
        cs = cer_stats(a)
        qf = qcf.get(s, {})
        r = {"speaker_id": s, "n": a.n, "grade": grade_of(a, p), "anomaly_n": a.anom, "anomaly_rate": rate(a.anom, a.n), "cer_median": cs["cer_median"], "cer_mean": cs["cer_mean"],
             "leak_n": a.leak, "leak_rate": rate(a.leak, a.n), "bad_cer": a.bad, "tail": a.tail, "repeat": a.repeat, "collapse": a.collapse, "empty": a.empty,
             "qc_requested": int(qf.get("requested") or 0), "qc_failed_again": int(qf.get("failed_again") or 0), "qc_exhausted": int(qf.get("exhausted") or 0)}
        r["unfixed"] = int(r["grade"] in ("caution", "bad") and r["qc_failed_again"] > 0)
        if base is not None:
            b = base.get(s)
            r.update({"base_n": b["n"] if b else "", "base_anomaly_rate": b["anomaly_rate"] if b else "", "base_grade": b["grade"] if b else ""})
        rows.append(r)
    return rows


def overall_block(total: Acc) -> dict[str, Any]:
    """전체 요약 수치."""
    cs = cer_stats(total)
    return {"measured": total.n, **cs, "cer_gt_0_2": total.bad, "cer_gt_0_2_rate": rate(total.bad, total.n), "cer_gt_eps": total.bad_eps,
            "cer_flag_vs_eps_mismatch": total.bad - total.bad_eps, "anomaly": total.anom, "anomaly_rate": rate(total.anom, total.n),
            "kinds": {"leak": total.leak, "tail": total.tail, "repeat": total.repeat, "collapse": total.collapse, "empty": total.empty, "bad_cer": total.bad},
            "leak_rate": rate(total.leak, total.n), "incomplete_rows": total.incomplete,
            "threshold_versions": {"1": total.tv1, "2": total.tv2, "other": total.n - total.tv1 - total.tv2}}


def speaker_distribution(rows: Sequence[Mapping[str, Any]], p: Params) -> dict[str, Any]:
    """판단 가능한 화자(hold 제외)의 이상 비율 분위수·구간 분포 + 등급 수 — 경계가 맞는지 보라고 낸다."""
    judged = sorted(float(r["anomaly_rate"]) for r in rows if r["grade"] != "hold")
    counts = Counter(r["grade"] for r in rows)
    return {"judged_speakers": len(judged), "grade_counts": {g: counts.get(g, 0) for g in GRADES},
            "quantiles": {f"p{int(q * 100):02d}": nearest_rank(judged, q) for q in QUANTILES} | {"max": judged[-1] if judged else None, "mean": (sum(judged) / len(judged)) if judged else None},
            "histogram": rate_histogram(judged, p.hist_edges),
            "bounds": {"caution_rate": p.caution_rate, "bad_rate": p.bad_rate, "min_n": p.min_n}}


def daily_numbers(rows: Sequence[Mapping[str, Any]], total: Acc, p: Params, acc: Mapping[str, Acc]) -> dict[str, Any]:
    """매일 보는 5개 숫자 + 근거가 되는 보조 수치."""
    counts = Counter(r["grade"] for r in rows)
    leak_spk = sum(1 for s, a in acc.items() if is_leak_speaker(a, p))
    return {"bad_speakers": counts.get("bad", 0), "caution_speakers": counts.get("caution", 0), "overall_anomaly_rate": rate(total.anom, total.n),
            "leak_speakers": leak_spk, "unfixed_speakers": sum(int(r["unfixed"]) for r in rows)}


UNFIXED_DEFINITION = ("현재 등급이 caution 또는 bad 이면서 qc 재시도 기록(utt_failures.requested_by 가 'qc:' 로 시작)에 failed_again 이 1건 이상 있는 화자 "
                      "(요청에 정의가 없어 정한 값). qc_exhausted = failed_again 중 planner 가 반복 실패로 닫은 것(error 가 '재시도 불가: ' 로 시작)")


def change_block(cur: Mapping[str, Any], prev: Mapping[str, Any]) -> dict[str, Any]:
    """어제 대비 변화(숫자마다 {전, 후, 변화}). 값이 없으면 변화는 None."""
    out = {}
    for k, v in cur.items():
        pv = prev.get(k)
        out[k] = {"prev": pv, "now": v, "change": (v - pv) if (isinstance(v, int | float) and isinstance(pv, int | float)) else None}
    return out


def find_previous(out_dir: Path, explicit: Path | None = None) -> Path | None:
    """이전 스냅샷 폴더 — 명시했으면 그것, 아니면 같은 부모에서 이름이 `out_dir` 보다 앞서고 `summary.json`(complete=true)이 있는 가장 늦은 폴더."""
    if explicit is not None:
        return explicit if (explicit / "summary.json").is_file() else None
    if not out_dir.parent.is_dir():
        return None
    cands = []
    for d in sorted(out_dir.parent.iterdir()):
        if d.is_dir() and d.name < out_dir.name and (d / "summary.json").is_file():
            try:
                if json.loads((d / "summary.json").read_text(encoding="utf-8")).get("complete") is True:
                    cands.append(d)
            except (OSError, ValueError):
                continue
    return cands[-1] if cands else None


def comparable_reasons(cur: Mapping[str, Any], prev: Mapping[str, Any]) -> list[str]:
    """어제와 같은 기준이 아니면 그 이유(경계·정의가 다르면 변화가 기준 차이다)."""
    why = []
    for k in ("bounds", "definition_version"):
        if cur.get(k) != prev.get(k):
            why.append(f"{k} 다름")
    return why


# ---------------------------------------------------------------- stage0 기준 비교


def load_stage0(d: Path, p: Params) -> dict[str, Any] | None:
    """stage0 표 → 같은 정의로 다시 계산한 기준값. 파일이 없으면 None. 반환 {overall, speakers{화자: {n, anomaly_rate, grade, leak}}, stage0_classes}."""
    spk_f, utt_f, sum_f = d / "speaker_candidates.tsv", d / "utterance_candidates.tsv", d / "summary.json"
    if not (spk_f.is_file() and utt_f.is_file()):
        return None
    anom_by: Counter[str] = Counter()
    with utt_f.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            kinds = set((r.get("kinds") or "").split(","))
            if kinds & {"bad_cer", "tail", "repeat", "collapse", "empty"}:
                anom_by[r["speaker_id"]] += 1
    speakers: dict[str, dict[str, Any]] = {}
    tot = Counter()
    with spk_f.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            n = int(r["n"])
            a = Acc(n=n, anom=anom_by.get(r["speaker_id"], 0), leak=int(r["leak"]))
            speakers[r["speaker_id"]] = {"n": n, "anomaly_rate": rate(a.anom, n) or 0.0, "grade": grade_of(a, p), "leak": a.leak, "leak_speaker": is_leak_speaker(a, p)}
            tot.update({"n": n, "leak": a.leak, "anom": a.anom, "bad_cer": int(r["bad_cer"]), "tail": int(r["tail"]), "repeat": int(r["repeat"]),
                        "collapse": int(r["collapse"]), "empty": int(r["empty"])})
    cnt = Counter(v["grade"] for v in speakers.values())
    info: dict[str, Any] = {}
    if sum_f.is_file():
        try:
            s0 = json.loads(sum_f.read_text(encoding="utf-8"))
            info = {"runs": s0.get("runs"), "measured": s0.get("measured"), "speaker_class_counts": s0.get("speaker_class_counts"), "params": s0.get("params")}
        except (OSError, ValueError):
            info = {}
    return {"dir": str(d), "info": info, "speakers": speakers,
            "overall": {"measured": tot["n"], "leak": tot["leak"], "leak_rate": rate(tot["leak"], tot["n"]), "anomaly": tot["anom"], "anomaly_rate": rate(tot["anom"], tot["n"]),
                        "kinds": {k: tot[k] for k in ("bad_cer", "tail", "repeat", "collapse", "empty")},
                        "grade_counts": {g: cnt.get(g, 0) for g in GRADES}, "leak_speakers": sum(1 for v in speakers.values() if v["leak_speaker"])}}


def vs_stage0_block(base: Mapping[str, Any], overall: Mapping[str, Any], dist: Mapping[str, Any], daily: Mapping[str, Any], leak_classes: Mapping[str, int]) -> dict[str, Any]:
    """순환 전 기준(stage0)과 지금의 나란히 보기 + 변화."""
    b = base["overall"]
    now = {"measured": overall["measured"], "leak": overall["kinds"]["leak"], "leak_rate": overall["leak_rate"], "anomaly": overall["anomaly"], "anomaly_rate": overall["anomaly_rate"],
           "kinds": {k: overall["kinds"][k] for k in ("bad_cer", "tail", "repeat", "collapse", "empty")}, "grade_counts": dist["grade_counts"], "leak_speakers": daily["leak_speakers"]}
    return {"baseline_dir": base["dir"], "baseline_info": base["info"], "baseline": b, "now": now, "leak_class_stage0_params": dict(leak_classes),
            "change": {"anomaly_rate": _chg(now["anomaly_rate"], b["anomaly_rate"]), "leak_rate": _chg(now["leak_rate"], b["leak_rate"]),
                       "bad_speakers": now["grade_counts"]["bad"] - b["grade_counts"]["bad"], "caution_speakers": now["grade_counts"]["caution"] - b["grade_counts"]["caution"],
                       "leak_speakers": now["leak_speakers"] - b["leak_speakers"]},
            "note": "기준 집계와 현재 집계는 재검사 반영 범위가 다릅니다."}


def _chg(now: float | None, then: float | None) -> float | None:
    return (now - then) if (now is not None and then is not None) else None


# ---------------------------------------------------------------- 출력


SPEAKER_COLS = ("speaker_id", "n", "grade", "anomaly_n", "anomaly_rate", "cer_median", "cer_mean", "leak_n", "leak_rate", "bad_cer", "tail", "repeat", "collapse", "empty",
                "qc_requested", "qc_failed_again", "qc_exhausted", "unfixed")
BASE_COLS = ("base_n", "base_anomaly_rate", "base_grade")


def _fmt(v: Any) -> Any:
    return f"{v:.6f}" if isinstance(v, float) else ("" if v is None else v)


def speakers_tsv(rows: Sequence[Mapping[str, Any]], with_base: bool) -> str:
    """화자표 TSV(이상 비율 큰 순 — hold 는 뒤)."""
    order = sorted(rows, key=lambda r: (r["grade"] == "hold", -(r["anomaly_rate"] or 0.0), r["speaker_id"]))
    cols = SPEAKER_COLS + (BASE_COLS if with_base else ())
    return to_tsv(cols, [{c: _fmt(r.get(c)) for c in cols} for r in order])


def pct(v: float | None, nd: int = 3) -> str:
    """비율 → 백분율 글(None 은 -)."""
    return "-" if v is None else f"{v * 100:.{nd}f}%"


def render_report(s: Mapping[str, Any]) -> str:
    """사람이 읽는 요약 글(summary 에서 만든다 — 숫자는 summary 와 같다)."""
    o, d, dist = s["overall"], s["daily"], s["speaker_anomaly_rate"]
    L = [f"품질 스냅샷 {s['snapshot_date']} (complete={s['complete']})",
         f"측정 발화 {o['measured']:,} · 대상 라운드 {s['runs']['base_done']}+{s['runs']['retest_done']}",
         f"CER 중앙값 {o['cer_median']} · 평균 {o['cer_mean']:.5f} · p90 {o['cer_p90']} · p99 {o['cer_p99']}  (분위수는 0.001 구간 근사, 평균은 정확)" if o["cer_mean"] is not None else "CER 없음",
         f"CER>0.2 {o['cer_gt_0_2']:,} ({pct(o['cer_gt_0_2_rate'])}) · 이상 {o['anomaly']:,} ({pct(o['anomaly_rate'])}) · 누출 {o['kinds']['leak']:,} ({pct(o['leak_rate'], 4)})",
         "", "매일 보는 5개: " + " · ".join(f"{k}={_fmt(v)}" for k, v in d.items()),
         f"화자 등급 {dist['grade_counts']} (경계 caution≥{pct(dist['bounds']['caution_rate'], 1)} · bad≥{pct(dist['bounds']['bad_rate'], 1)} · 보류 n<{dist['bounds']['min_n']})",
         "화자 이상 비율 분위수 " + " ".join(f"{k}={pct(v)}" for k, v in dist["quantiles"].items()), "구간 분포:"]
    for h in dist["histogram"]:
        L.append(f"  [{pct(h['lo'], 2)}, {pct(h['hi'], 2) if h['hi'] is not None else '∞'}) {h['speakers']:>5} 명")
    ch = s.get("daily_change")
    if ch:
        L += ["", f"어제({s['previous_snapshot']['date']}) 대비: " + " · ".join(f"{k} {_fmt(v['now'])} ({'+' if (v['change'] or 0) >= 0 else ''}{_fmt(v['change'])})" for k, v in ch.items())]
    v0 = s.get("vs_stage0")
    if v0:
        L += ["", f"순환 전(stage0) 대비: 이상 {pct(v0['baseline']['anomaly_rate'])} → {pct(v0['now']['anomaly_rate'])} · 누출 {pct(v0['baseline']['leak_rate'], 4)} → {pct(v0['now']['leak_rate'], 4)}",
              f"  등급 {v0['baseline']['grade_counts']} → {v0['now']['grade_counts']} · 누출 화자 {v0['baseline']['leak_speakers']} → {v0['now']['leak_speakers']}", f"  ({v0['note']})"]
    return "\n".join(L) + "\n"


def assemble(acc: dict[str, Acc], all_speakers: Iterable[str], qcf: Mapping[str, Mapping[str, Any]], p: Params, base: Mapping[str, Any] | None,
             meta: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """(화자표, summary). 화자표·분포·5개 숫자·stage0 비교를 한 곳에서 만든다."""
    rows = build_speaker_rows(acc, all_speakers, qcf, p, base["speakers"] if base else None)
    total = Acc()
    for a in acc.values():
        total.merge(a)
    ov = overall_block(total)
    dist = speaker_distribution(rows, p)
    daily = daily_numbers(rows, total, p, acc)
    unfixed_def = {"definition": UNFIXED_DEFINITION,
                   "caution_or_bad_never_requested": sum(1 for r in rows if r["grade"] in ("caution", "bad") and r["qc_requested"] == 0),
                   "caution_or_bad_total": dist["grade_counts"]["caution"] + dist["grade_counts"]["bad"],
                   "qc_failed_again_total": sum(r["qc_failed_again"] for r in rows), "qc_exhausted_total": sum(r["qc_exhausted"] for r in rows)}
    leak_cls = Counter(stage0_leak_class(acc.get(r["speaker_id"], Acc())) for r in rows)
    summary: dict[str, Any] = {**meta, "overall": ov, "speakers": len(rows), "speaker_anomaly_rate": dist, "daily": daily, "unfixed": unfixed_def,
                               "leak_class_stage0_params": {k: leak_cls.get(k, 0) for k in ("SUSPECT_REF", "WATCH", "OK", "LOW_N")}, "leak_speaker_rule": f"n≥{p.min_n} 이고 누출률≥{p.leak_rate}"}
    if base:
        summary["vs_stage0"] = vs_stage0_block(base, ov, dist, daily, summary["leak_class_stage0_params"])
    return rows, summary


def run_snapshot(db: Db, out: Path, p: Params, *, hint: str, max_ms: int, alive: bool, sleep_sec: float, checkpoint_every: int, run_filter: Sequence[int] | None,
                 max_runs: int | None, stage0_dir: Path | None, prev_dir: Path | None, today: str) -> tuple[int, dict[str, Any]]:
    """한 번의 스냅샷(수집 → 재검사 보정 → 표·요약·보고 쓰기). 반환 (exit code, summary)."""
    t0 = time.monotonic()
    runs = _fetch(db, runs_sql(), EVAL_VERSIONS)
    smoke = bool(run_filter) or max_runs is not None
    if run_filter:
        runs = [r for r in runs if int(r["run_id"]) in set(run_filter)]
    if max_runs is not None:
        runs = runs[:max_runs]
    if not any(r["eval_version"] == EVAL_BASE for r in runs):
        raise SnapshotError(f"대상 라운드 없음(eval_version {EVAL_VERSIONS} · status=done)")
    skipped = [{"eval_version": r["eval_version"], "status": r["status"], "runs": int(r["runs"])} for r in _fetch(db, skipped_runs_sql(), EVAL_VERSIONS)]
    base_runs = [r for r in runs if r["eval_version"] == EVAL_BASE]       # SQL 합은 전수검사 라운드만 — 재검사 행은 아래 보정(최신 1행)이 더한다(여기서 세면 두 번 센다)
    acc, failed, queried = collect_base(db, base_runs, out / "work", p, hint, max_ms, alive, sleep_sec, checkpoint_every)
    run_eval = {int(r["run_id"]): r["eval_version"] for r in runs}
    override = collect_retest_override(db, acc, run_eval) if alive and not smoke else {"skipped": "smoke/alive off — 재검사 보정 안 함"}
    neg = sorted({f"{s}:{n}" for s, a in acc.items() for n in a.negatives()})
    all_speakers = [r["speaker_id"] for r in _fetch(db, "SELECT speaker_id FROM speakers ORDER BY speaker_id")]
    qcf = {r["speaker_id"]: _plain(r) for r in _fetch(db, qc_fail_sql(), (REFUSED_LIKE,))}
    base_ids = [int(r["run_id"]) for r in runs if r["eval_version"] == EVAL_BASE]
    dup = check_base_duplicates(db, base_ids, sample_run_ids(base_ids))
    base = load_stage0(stage0_dir, p) if stage0_dir else None
    complete = not failed and not smoke and alive and not neg
    meta = {"snapshot_date": today, "complete": complete, "smoke": smoke, "alive_filter": alive, "definition_version": 1,
            "eval_versions": list(EVAL_VERSIONS), "index_hint": hint or "auto",
            "bounds": {"caution_rate": p.caution_rate, "bad_rate": p.bad_rate, "min_n": p.min_n, "leak_rate": p.leak_rate},
            "runs": {"base_done": sum(1 for r in runs if r["eval_version"] == EVAL_BASE), "retest_done": sum(1 for r in runs if r["eval_version"] == EVAL_RETEST),
                     "first": int(runs[0]["run_id"]), "last": int(runs[-1]["run_id"]), "queried_now": len(queried), "failed": failed, "not_counted": skipped},
            "retest_override": override, "base_duplicate_check": dup, "negative_after_correction": neg}
    rows, summary = assemble(acc, all_speakers, qcf, p, base, meta)
    prev = find_previous(out, prev_dir)
    if prev is not None:
        ps = json.loads((prev / "summary.json").read_text(encoding="utf-8"))
        summary["previous_snapshot"] = {"dir": str(prev), "date": ps.get("snapshot_date"), "comparable_issues": comparable_reasons(summary, ps)}
        summary["daily_change"] = change_block(summary["daily"], ps.get("daily") or {})
    summary["elapsed_sec"] = round(time.monotonic() - t0, 1)
    write_atomic(out / "speakers.tsv", speakers_tsv(rows, base is not None))
    write_atomic(out / "summary.json", json.dumps(summary, ensure_ascii=False, indent=1))
    write_atomic(out / "report.txt", render_report(summary))
    return (EXIT_OK if complete else EXIT_PARTIAL), summary


def parse_edges(text: str) -> tuple[float, ...]:
    """`0,0.01,0.03` → 튜플. Raises: SnapshotError."""
    try:
        return tuple(float(x) for x in text.split(",") if x.strip() != "")
    except ValueError as e:
        raise SnapshotError(f"--hist-edges 를 읽지 못했다: {text!r}") from e


def main(argv: list[str] | None = None) -> int:
    """CLI."""
    ap = argparse.ArgumentParser(prog="qc_quality_snapshot", description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--env-file", default=".env")
    ap.add_argument("--read-prefix", default="DB_RO_", help="읽기 전용 DB 계정 env 접두(기본 DB_RO_)")
    ap.add_argument("--out-dir", default=None, help="기본 output/qc_quality/<오늘 날짜>")
    ap.add_argument("--date", default=None, help="스냅샷 날짜 이름(기본 오늘 YYYY-MM-DD)")
    ap.add_argument("--min-n", type=int, default=Params.min_n)
    ap.add_argument("--caution-rate", type=float, default=Params.caution_rate)
    ap.add_argument("--bad-rate", type=float, default=Params.bad_rate)
    ap.add_argument("--leak-rate", type=float, default=Params.leak_rate)
    ap.add_argument("--hist-edges", default=",".join(str(e) for e in DEFAULT_EDGES))
    ap.add_argument("--stage0-dir", default=str(PROJECT / "output/qc_cycle_stage0/baseline"), help="순환 전 기준 폴더('' 이면 비교 안 함)")
    ap.add_argument("--prev-dir", default=None, help="어제 스냅샷 폴더(기본 같은 부모의 가장 가까운 이전 폴더)")
    ap.add_argument("--alive", choices=("on", "off"), default="on", help="off = 낡은 행까지(검증·비교용 — 스냅샷으로 쓰지 않는다)")
    ap.add_argument("--force-index", choices=tuple(INDEX_HINTS), default="auto")
    ap.add_argument("--max-exec-sec", type=int, default=600)
    ap.add_argument("--sleep-sec", type=float, default=0.5, help="라운드 사이 쉼(DB 부하 완화)")
    ap.add_argument("--checkpoint-every", type=int, default=20)
    ap.add_argument("--run-id", type=int, nargs="+", default=None, help="이 라운드들만(스모크 — complete=false)")
    ap.add_argument("--max-runs", type=int, default=None, help="앞에서 N 개 라운드만(스모크 — complete=false)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        cfg = load_config(args.config, env_path=args.env_file)
        creds: DbCreds = load_db_creds(args.read_prefix)
        p = Params(args.min_n, args.caution_rate, args.bad_rate, args.leak_rate, parse_edges(args.hist_edges))
        p.validate()
        if args.max_exec_sec < 1 or args.sleep_sec < 0 or args.checkpoint_every < 0 or (args.max_runs is not None and args.max_runs < 1):
            raise SnapshotError("--max-exec-sec ≥ 1 · --sleep-sec ≥ 0 · --checkpoint-every ≥ 0 · --max-runs ≥ 1")
    except (ConfigError, SnapshotError) as e:
        log.error("설정 오류: %s", e)
        return EXIT_CONFIG
    from scripts.purge_trial import make_readonly_db  # 지연 import — 순수 로직 시험이 DB 계층을 끌어오지 않게

    today = args.date or time.strftime("%Y-%m-%d")
    out = Path(args.out_dir) if args.out_dir else PROJECT / "output" / "qc_quality" / today
    db = make_readonly_db(creds, cfg.db.retry_max_sec)
    try:
        code, summary = run_snapshot(db, out, p, hint=INDEX_HINTS[args.force_index], max_ms=args.max_exec_sec * 1000, alive=args.alive == "on", sleep_sec=args.sleep_sec,
                                     checkpoint_every=args.checkpoint_every, run_filter=args.run_id, max_runs=args.max_runs,
                                     stage0_dir=Path(args.stage0_dir) if args.stage0_dir else None, prev_dir=Path(args.prev_dir) if args.prev_dir else None, today=today)
    except SnapshotError as e:
        log.error("설정 오류: %s", e)
        return EXIT_CONFIG
    except DBUnavailable as e:
        log.error("DB 불가: %s", e)
        return EXIT_DB
    finally:
        db.close()
    print((out / "report.txt").read_text(encoding="utf-8"))
    log.info("출력: %s (complete=%s)", out, summary["complete"])
    return code


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
