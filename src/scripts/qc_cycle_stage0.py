'품질 순환 단계 0'

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import sys
import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_SRC = str(Path(__file__).resolve().parents[1])
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from lib.config import DbCreds, load_config, load_db_creds  # noqa: E402
from lib.db import Db  # noqa: E402
from lib.errors import ConfigError, DBUnavailable  # noqa: E402

log = logging.getLogger("qc_cycle_stage0")

EXIT_OK, EXIT_CONFIG, EXIT_DB, EXIT_PARTIAL = 0, 2, 3, 4
CER_EPS = 1e-6
PROJECT = Path(__file__).resolve().parents[2]
KIND_ORDER = ("leak", "tail", "repeat", "collapse", "empty", "bad_cer")      # 한 발화에 여럿이면 이 순서로 적는다
UTT_KINDS = tuple(k for k in KIND_ORDER if k != "leak")                          # 항상 발화 단위인 종류
INDEX_HINTS = {"auto": "", "none": "", "primary": "FORCE INDEX (PRIMARY)", "speaker_run": "FORCE INDEX (idx_speaker_run)"}
QWEN_COLS = ("qwen_head_status", "qwen_leak_flag")                               # 있어야 Qwen 합집합을 낼 수 있다(DDL: README.md)
READ_ONLY_HEAD = re.compile(r"^\s*(SELECT|EXPLAIN|SHOW)\b", re.IGNORECASE)
SPEAKER_FIELDS = ("n", "leak", "tail", "repeat", "collapse", "empty", "bad_cer", "leak_chance", "qn", "qleak", "uleak", "n_all", "leak_all")
ALIVE_JOIN = "JOIN utterances u ON u.utt_id = q.utt_id AND u.status = 'synthesized'"   # 지금 합성 성공 상태인 발화만


class Stage0Error(RuntimeError):
    """설정·입력 오류(exit 2)."""


# ---------------------------------------------------------------- 파라미터 · 순수 로직


@dataclass(frozen=True)
class Params:
    """분류 파라미터(설계 §8 의 제안값이 기본 — 확정은 D-4)."""

    theta_spk: float = 0.01        # 누출률 ≥ 이 값 → SUSPECT_REF (§8-2 제안 θ_spk = 1 %)
    watch_rate: float = 0.0015     # ≥ 이 값 · < θ → WATCH (KPI-QE-01 상한 0.15 %)
    min_n: int = 1000              # 측정 수가 이보다 적으면 LOW_N(판정 보류)
    cer_bad: float = 0.2           # 발화 단위 큰 CER 문턱(`cer > 값`) — 설계 §8-1
    chance_mult: float = 3.0       # 누출 수 ÷ Σleak_chance ≥ 값 → chance_ratio_flag

    @property
    def cer_sql(self) -> float:
        """SQL·파이썬에서 CER 문턱으로 쓰는 값 = cer_bad + CER_EPS(FLOAT 저장 오차 보정)."""
        return self.cer_bad + CER_EPS

    def validate(self) -> None:
        """값 범위 검사. Raises: Stage0Error."""
        if not (0 < self.watch_rate <= self.theta_spk <= 1):
            raise Stage0Error("0 < --watch-rate ≤ --theta-spk ≤ 1 이어야 한다")
        if self.min_n < 1 or not (0 <= self.cer_bad <= 1) or self.chance_mult <= 0:
            raise Stage0Error("--min-n ≥ 1 · 0 ≤ --cer-bad ≤ 1 · --chance-mult > 0 이어야 한다")


@dataclass
class SpeakerAgg:
    """화자 하나의 합(여러 run 의 합). qn·qleak·uleak 은 Qwen 열이 있을 때만 채운다."""

    n: int = 0
    leak: int = 0
    tail: int = 0
    repeat: int = 0
    collapse: int = 0
    empty: int = 0
    bad_cer: int = 0
    leak_chance: float = 0.0
    qn: int = 0          # Qwen 열이 채워진 측정 수(qwen_head_status IS NOT NULL)
    qleak: int = 0       # qwen_leak_flag = 1
    uleak: int = 0       # leak_flag = 1 OR qwen_leak_flag = 1 (합집합)
    n_all: int = 0       # 살아 있지 않은 발화까지 센 측정 수(--alive on 일 때만 채운다)
    leak_all: int = 0    # 같은 범위의 누출 수

    def add(self, row: Mapping[str, Any]) -> None:
        """per_run 의 화자 행 하나를 더한다(없는 열은 0)."""
        for k in SPEAKER_FIELDS:
            v = row.get(k) or 0
            setattr(self, k, getattr(self, k) + (float(v) if k == "leak_chance" else int(v)))


def parse_name_list(text: str) -> list[str]:
    """화자 id 목록 글 → 이름(한 줄 하나 · `#` 이후는 주석 · 빈 줄 무시 · 중복 제거, 순서 유지). Raises: Stage0Error(공백이 든 이름)."""
    out: list[str] = []
    for ln in text.splitlines():
        s = ln.split("#", 1)[0].strip()
        if not s:
            continue
        if re.search(r"\s", s):
            raise Stage0Error(f"화자 id 에 공백이 있다: {s!r}")
        if s not in out:
            out.append(s)
    return out


def merge_speaker_rows(per_run: Iterable[Sequence[Mapping[str, Any]]]) -> dict[str, SpeakerAgg]:
    """run 별 화자 행들 → 화자별 합."""
    agg: dict[str, SpeakerAgg] = {}
    for rows in per_run:
        for r in rows:
            agg.setdefault(r["speaker_id"], SpeakerAgg()).add(r)
    return agg


def leak_count(a: SpeakerAgg, use_qwen: bool) -> int:
    """누출 수 — Qwen 열을 쓰면 Whisper ∨ Qwen 합집합."""
    return a.uleak if use_qwen else a.leak


def leak_rate(a: SpeakerAgg, use_qwen: bool) -> float:
    """누출률 = 누출 수 ÷ 측정 수(측정 수 0 이면 0)."""
    return leak_count(a, use_qwen) / a.n if a.n else 0.0


def speaker_status(spk: str, purged: set[str], excluded: set[str], inactive: set[str]) -> str:
    """표시용 상태 — purged(이미 purge·교체) > excluded(제외) > inactive(DB active=0) > active."""
    if spk in purged:
        return "purged"
    if spk in excluded:
        return "excluded"
    if spk in inactive:
        return "inactive"
    return "active"


def classify_speaker(a: SpeakerAgg, p: Params, use_qwen: bool = False) -> str:
    """SUSPECT_REF · WATCH · OK · LOW_N — 경계는 `>=`(누출률 = θ 이면 후보). 측정 수가 min_n 미만이면 LOW_N."""
    if a.n < p.min_n:
        return "LOW_N"
    r = leak_rate(a, use_qwen)
    if r >= p.theta_spk:
        return "SUSPECT_REF"
    if r >= p.watch_rate:
        return "WATCH"
    return "OK"


def chance_ratio(a: SpeakerAgg, use_qwen: bool) -> float | None:
    """누출 수 ÷ Σleak_chance. 우연 기대치가 0 이면 None(누출이 있어도 우연 대비를 못 잰다)."""
    return leak_count(a, use_qwen) / a.leak_chance if a.leak_chance > 0 else None


def speaker_row(spk: str, a: SpeakerAgg, p: Params, status: str, use_qwen: bool, alive: bool = True) -> dict[str, Any]:
    """화자 후보표의 한 줄. alive 이면 낡은 행까지 센 참고 열(n_all·leak_all·dead_rows·class_all)을 채운다."""
    cls = classify_speaker(a, p, use_qwen)
    raw = SpeakerAgg(n=a.n_all, leak=a.leak_all)
    cr = chance_ratio(a, use_qwen)
    lk = leak_count(a, use_qwen)
    return {
        "speaker_id": spk, "status": status, "class": cls, "candidate": int(cls == "SUSPECT_REF" and status == "active"),
        "watch": int(cls == "WATCH" and status == "active"), "n": a.n, "leak": lk, "leak_rate": f"{leak_rate(a, use_qwen):.6f}",
        "leak_whisper": a.leak, "leak_qwen": a.qleak if use_qwen else "", "qwen_n": a.qn if use_qwen else "",
        "tail": a.tail, "repeat": a.repeat, "collapse": a.collapse, "empty": a.empty, "bad_cer": a.bad_cer,
        "bad_cer_rate": f"{a.bad_cer / a.n:.6f}" if a.n else "0.000000",
        "chance_ratio": "" if cr is None else f"{cr:.2f}", "chance_ratio_flag": int(cr is not None and lk >= 3 and cr >= p.chance_mult),
        "cause_check": "not_measured",
        "n_all": a.n_all if alive else "", "leak_all": a.leak_all if alive else "", "dead_rows": a.n_all - a.n if alive else "",
        "leak_rate_all": f"{leak_rate(raw, False):.6f}" if alive else "", "class_all": classify_speaker(raw, p, False) if alive else "",
    }


def utt_kinds_of(row: Mapping[str, Any], cer_bad: float) -> list[str]:
    """측정 행 하나가 걸린 종류(KIND_ORDER 순). leak 는 Whisper leak_flag ∨ Qwen qwen_leak_flag. cer 는 `> cer_bad`(NULL 이면 아님)."""
    cer = row.get("cer")
    flags = {
        "leak": bool(row.get("leak_flag")) or bool(row.get("qwen_leak_flag")),
        "tail": bool(row.get("tail_flag")), "repeat": bool(row.get("repeat_flag")), "collapse": bool(row.get("collapse_flag")),
        "empty": bool(row.get("empty_flag")), "bad_cer": cer is not None and float(cer) > cer_bad + CER_EPS,
    }
    return [k for k in KIND_ORDER if flags[k]]


def classify_utt(kinds: Sequence[str], spk_class: str) -> tuple[str, list[str]]:
    """(unit, 발화 단위로 남는 종류). 누출은 화자가 SUSPECT_REF 이면 화자 단위로 흡수한다. 남는 종류가 없으면 unit=speaker_absorbed(= 화자 경로가 맡는다)."""
    rest = [k for k in kinds if k in UTT_KINDS or (k == "leak" and spk_class != "SUSPECT_REF")]
    return ("utt" if rest else "speaker_absorbed"), rest


def utterance_row(run_id: int, r: Mapping[str, Any], p: Params, spk_class: str, status: str) -> dict[str, Any] | None:
    """발화 후보표의 한 줄(걸린 종류가 없으면 None)."""
    kinds = utt_kinds_of(r, p.cer_bad)
    if not kinds:
        return None
    unit, rest = classify_utt(kinds, spk_class)
    cer = r.get("cer")
    return {"run_id": run_id, "utt_id": int(r["utt_id"]), "speaker_id": r["speaker_id"], "kinds": ",".join(kinds), "unit": unit,
            "utt_kinds": ",".join(rest), "cer": "" if cer is None else f"{float(cer):.4f}", "speaker_class": spk_class, "speaker_status": status,
            "candidate": int(unit == "utt" and status == "active")}


def assert_read_only_sql(sql: str) -> str:
    """읽기 전용 문장(SELECT·EXPLAIN·SHOW)만 통과 — 이 스크립트가 만드는 모든 SQL 이 거친다. Raises: Stage0Error."""
    if not READ_ONLY_HEAD.match(sql):
        raise Stage0Error(f"읽기 전용이 아닌 SQL 거부: {sql[:40]!r}")
    return sql


# ---------------------------------------------------------------- SQL (run 단위)


def _from(hint: str, alive: bool) -> str:
    """FROM 절 — 별칭 q, 인덱스 힌트는 별칭 바로 뒤, alive 이면 utterances 조인."""
    return f"FROM qc_samples q{' ' + hint if hint else ''}{' ' + ALIVE_JOIN if alive else ''}"


def speaker_sql(hint: str, max_ms: int, qwen: bool, alive: bool = True) -> str:
    """run 하나의 화자 합 쿼리. 파라미터 순서: (cer_bad, run_id). Qwen 열이 있으면 합집합 열을 더한다. alive 이면 지금 합성 성공인 발화만."""
    q = (", SUM(q.qwen_head_status IS NOT NULL) qn, SUM(q.qwen_leak_flag = 1) qleak, SUM(q.leak_flag = 1 OR q.qwen_leak_flag = 1) uleak" if qwen else "")
    return assert_read_only_sql(
        f"SELECT /*+ MAX_EXECUTION_TIME({int(max_ms)}) */ q.speaker_id, COUNT(*) n, SUM(q.leak_flag) leak, SUM(q.tail_flag) `tail`, SUM(q.repeat_flag) `repeat`,"
        f" SUM(q.collapse_flag) `collapse`, SUM(q.empty_flag) `empty`, SUM(q.cer > %s) bad_cer, SUM(q.leak_chance) leak_chance,"
        f" MIN(q.threshold_version) tv_min, MAX(q.threshold_version) tv_max{q}"
        f" {_from(hint, alive)} WHERE q.run_id=%s AND q.read_error IS NULL GROUP BY q.speaker_id")


def raw_sql(hint: str, max_ms: int) -> str:
    """run 하나의 **낡은 행까지 센** 화자별 (측정 수, 누출 수) — 참고 열용(n_all·leak_all). 파라미터: (run_id,)."""
    return assert_read_only_sql(
        f"SELECT /*+ MAX_EXECUTION_TIME({int(max_ms)}) */ q.speaker_id, COUNT(*) n_all, SUM(q.leak_flag) leak_all"
        f" {_from(hint, False)} WHERE q.run_id=%s AND q.read_error IS NULL GROUP BY q.speaker_id")


def utt_sql(hint: str, max_ms: int, qwen: bool, alive: bool = True) -> str:
    """run 하나의 이상 발화 목록 쿼리. 파라미터 순서: (run_id, cer_bad). alive 이면 지금 합성 성공인 발화만."""
    qc, qw = (", q.qwen_leak_flag", " OR q.qwen_leak_flag = 1") if qwen else ("", "")
    return assert_read_only_sql(
        f"SELECT /*+ MAX_EXECUTION_TIME({int(max_ms)}) */ q.utt_id, q.speaker_id, q.cer, q.leak_flag, q.tail_flag, q.repeat_flag, q.collapse_flag, q.empty_flag{qc}"
        f" {_from(hint, alive)} WHERE q.run_id=%s AND q.read_error IS NULL"
        f" AND (q.leak_flag = 1 OR q.tail_flag = 1 OR q.repeat_flag = 1 OR q.collapse_flag = 1 OR q.empty_flag = 1 OR q.cer > %s{qw})")


def _fetch(db: Db, sql: str, args: Sequence[Any] = ()) -> list[dict[str, Any]]:
    """읽기 전용 세션에서 SELECT 한 번(재시도·스냅샷은 Db.call_with_retry)."""
    assert_read_only_sql(sql)

    def go(cur: Any) -> list[dict[str, Any]]:
        cur.execute(sql, tuple(args) or None)
        return list(cur.fetchall())

    return db.call_with_retry(go)


def has_qwen_columns(db: Db) -> bool:
    """qc_samples 에 Qwen 부가 열(QWEN_COLS)이 다 있는가 — DDL 미적용이면 False."""
    got = {r["Field"] for r in _fetch(db, "SHOW COLUMNS FROM qc_samples LIKE 'qwen%'")}
    return all(c in got for c in QWEN_COLS)


def list_runs(db: Db, eval_version: str, arm: str) -> list[dict[str, Any]]:
    """대상 라운드 — status=done · eval_version · arm 일치(run_id 순)."""
    return _fetch(db, "SELECT run_id, n_measured FROM qc_runs WHERE eval_version=%s AND arm=%s AND status='done' ORDER BY run_id", (eval_version, arm))


def inactive_speakers(db: Db) -> set[str]:
    """DB `speakers.active=0` 인 화자(표시용)."""
    return {r["speaker_id"] for r in _fetch(db, "SELECT speaker_id FROM speakers WHERE active=0")}


def explain_run(db: Db, run_id: int, p: Params, max_ms: int, qwen: bool, alive: bool = True) -> dict[str, Any]:
    """run 하나에 대해 쿼리 3개(화자 합 · 이상 발화 목록 · 낡은 행 포함 화자 합)의 EXPLAIN(실행 안 함) — 힌트 3종(없음·PRIMARY·idx_speaker_run)."""
    out: dict[str, Any] = {}
    sums = (("speaker_sum", lambda h, m, w: speaker_sql(h, m, w, alive), (p.cer_sql, run_id)),
            ("utt_list", lambda h, m, w: utt_sql(h, m, w, alive), (run_id, p.cer_sql)),
            ("raw_sum", lambda h, m, w: raw_sql(h, m), (run_id,)))
    for name, build, args in sums:
        for hint_name in ("auto", "primary", "speaker_run"):
            plan = _fetch(db, "EXPLAIN " + build(INDEX_HINTS[hint_name], max_ms, qwen), args)
            out[f"{name}/{hint_name}"] = [{k: (None if p_.get(k) is None else str(p_.get(k))) for k in ("table", "type", "key", "rows", "filtered", "Extra")} for p_ in plan]
    return out


def collect_run(db: Db, run_id: int, p: Params, hint_name: str, max_ms: int, qwen: bool, alive: bool = True) -> dict[str, Any]:
    """run 하나의 원자료({speakers, speakers_all, utts, sec, params}) — 쿼리 2개(alive 이면 낡은 행 포함 합계가 하나 더). hint_name 은 INDEX_HINTS 의 이름(지문에는 이름이 들어간다)."""
    hint = INDEX_HINTS[hint_name]
    t0 = time.monotonic()
    spk = _fetch(db, speaker_sql(hint, max_ms, qwen, alive), (p.cer_sql, run_id))
    t1 = time.monotonic()
    utts = _fetch(db, utt_sql(hint, max_ms, qwen, alive), (run_id, p.cer_sql))
    t2 = time.monotonic()
    raw = _fetch(db, raw_sql(hint, max_ms), (run_id,)) if alive else []
    t3 = time.monotonic()
    return {"run_id": run_id, "params": run_fingerprint(p, hint_name, qwen, alive), "sec_speakers": round(t1 - t0, 2), "sec_utts": round(t2 - t1, 2),
            "sec_raw": round(t3 - t2, 2), "tv": sorted({int(v) for r in spk for v in (r.get("tv_min"), r.get("tv_max")) if v is not None}),
            "speakers": [_plain(r) for r in spk], "speakers_all": [_plain(r) for r in raw], "utts": [_plain(r) for r in utts]}


def _plain(r: Mapping[str, Any]) -> dict[str, Any]:
    """Decimal 등을 JSON 으로 쓸 수 있는 수로."""
    out: dict[str, Any] = {}
    for k, v in r.items():
        out[k] = v if (v is None or isinstance(v, str | int)) else float(v)
    return out


def run_fingerprint(p: Params, hint: str, qwen: bool, alive: bool = True) -> dict[str, Any]:
    """per_run 캐시를 다시 쓸 수 있는 조건 — 원자료에 영향 주는 값만(θ 등 분류값은 후처리라 빠진다)."""
    return {"cer_bad": p.cer_bad, "qwen": qwen, "hint": hint, "alive": alive}


def load_cached_run(path: Path, fingerprint: Mapping[str, Any]) -> dict[str, Any] | None:
    """같은 지문의 per_run 파일이면 읽고, 없거나 지문이 다르거나 깨졌으면 None."""
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return d if d.get("params") == dict(fingerprint) else None


def write_atomic(path: Path, text: str) -> None:
    """임시 파일에 쓰고 mv(os.replace) — 중간에 끊겨도 반쪽 파일이 남지 않는다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------- 조립 · 출력


SPEAKER_COLS = ("speaker_id", "status", "class", "candidate", "watch", "n", "leak", "leak_rate", "leak_whisper", "leak_qwen", "qwen_n", "tail", "repeat",
                "collapse", "empty", "bad_cer", "bad_cer_rate", "chance_ratio", "chance_ratio_flag", "cause_check", "n_all", "leak_all", "dead_rows", "leak_rate_all", "class_all")
UTT_COLS = ("run_id", "utt_id", "speaker_id", "kinds", "unit", "utt_kinds", "cer", "speaker_class", "speaker_status", "candidate")


def to_tsv(cols: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> str:
    """TSV 글(머리줄 포함) — 탭·줄바꿈이 든 값은 없다(우리가 만든 값만)."""
    import io

    buf = io.StringIO()
    w = csv.writer(buf, delimiter="\t", lineterminator="\n")
    w.writerow(cols)
    for r in rows:
        w.writerow([r.get(c, "") for c in cols])
    return buf.getvalue()


def build_outputs(runs: Sequence[Mapping[str, Any]], p: Params, purged: set[str], excluded: set[str], inactive: set[str], use_qwen: bool,
                  alive: bool = True) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """원자료(run 별 dict) → (화자 후보표, 발화 후보표, 요약). 화자표는 누출률 큰 순."""
    agg = merge_speaker_rows([*r["speakers"], *(r.get("speakers_all") or [])] for r in runs)
    spk_rows: list[dict[str, Any]] = []
    cls_of: dict[str, str] = {}
    status_of: dict[str, str] = {}
    for s, a in agg.items():
        st = speaker_status(s, purged, excluded, inactive)
        row = speaker_row(s, a, p, st, use_qwen, alive)
        spk_rows.append(row)
        cls_of[s], status_of[s] = row["class"], st
    spk_rows.sort(key=lambda r: (-float(r["leak_rate"]), r["speaker_id"]))
    utt_rows: list[dict[str, Any]] = []
    for run in runs:
        for r in run["utts"]:
            s = r["speaker_id"]
            row = utterance_row(int(run["run_id"]), r, p, cls_of.get(s, "OK"), status_of.get(s, speaker_status(s, purged, excluded, inactive)))
            if row is not None:
                utt_rows.append(row)
    summary = summarize(runs, spk_rows, utt_rows, p, purged, excluded, use_qwen, alive)
    return spk_rows, utt_rows, summary


def summarize(runs: Sequence[Mapping[str, Any]], spk_rows: Sequence[Mapping[str, Any]], utt_rows: Sequence[Mapping[str, Any]], p: Params,
              purged: set[str], excluded: set[str], use_qwen: bool, alive: bool = True) -> dict[str, Any]:
    """요약 JSON — 건수는 모두 표에서 다시 센 값."""
    by_cls = Counter((r["class"], r["status"]) for r in spk_rows)
    n_total = sum(int(r["n"]) for r in spk_rows)
    leak_total = sum(int(r["leak"]) for r in spk_rows)
    suspect = [r for r in spk_rows if r["class"] == "SUSPECT_REF"]
    changed = [r for r in spk_rows if alive and r["class_all"] != r["class"]]
    changed.sort(key=lambda r: -int(r["dead_rows"]))
    return {
        "alive_filter": alive,
        "params": {"theta_spk": p.theta_spk, "watch_rate": p.watch_rate, "min_n": p.min_n, "cer_bad": p.cer_bad, "chance_mult": p.chance_mult, "qwen_union": use_qwen},
        "runs": {"n": len(runs), "first": min((int(r["run_id"]) for r in runs), default=None), "last": max((int(r["run_id"]) for r in runs), default=None)},
        "measured": n_total, "leak": leak_total, "speakers": len(spk_rows),
        **({"measured_all": sum(int(r["n_all"]) for r in spk_rows), "leak_all": sum(int(r["leak_all"]) for r in spk_rows),
            "dead_rows_total": sum(int(r["dead_rows"]) for r in spk_rows), "speakers_with_dead_rows": sum(1 for r in spk_rows if int(r["dead_rows"]) > 0),
            "speaker_class_all_counts": dict(Counter(r["class_all"] for r in spk_rows)), "speaker_class_counts": dict(Counter(r["class"] for r in spk_rows)),
            "class_changed_by_alive": len(changed),
            "class_changed_top": [{"speaker_id": r["speaker_id"], "status": r["status"], "class_all": r["class_all"], "class": r["class"], "n_all": r["n_all"], "n": r["n"],
                                   "leak_rate_all": r["leak_rate_all"], "leak_rate": r["leak_rate"]} for r in changed[:25]]} if alive else {}),
        "speaker_class_by_status": {f"{c}/{s}": n for (c, s), n in sorted(by_cls.items())},
        "speaker_candidates": sum(int(r["candidate"]) for r in spk_rows), "speaker_watch": sum(int(r["watch"]) for r in spk_rows),
        "suspect_leak_share": round(sum(int(r["leak"]) for r in suspect) / leak_total, 4) if leak_total else None,
        "purged_listed": len(purged), "purged_seen_in_data": sum(1 for r in spk_rows if r["status"] == "purged"),
        "excluded_listed": len(excluded), "excluded_seen_in_data": sum(1 for r in spk_rows if r["status"] == "excluded"),
        "utterance_rows": len(utt_rows), "utterance_candidates": sum(int(r["candidate"]) for r in utt_rows),
        "utterance_by_unit": dict(Counter(r["unit"] for r in utt_rows)),
        "utterance_kind_counts": dict(Counter(k for r in utt_rows for k in r["kinds"].split(","))),
        "threshold_versions": dict(Counter(",".join(str(v) for v in (r.get("tv") or [])) or "unknown" for r in runs)),   # 저장된 플래그의 임계판별 run 수 — 판 1 의 tail·repeat·collapse 는 판 2 보다 넓다(상한으로 읽는다)
        "cause_check": "not_measured — §6-2 의 참조 끝 음절 대조는 이 스크립트가 하지 않는다(앞머리 글 asr_text 가 필요 — base 라운드는 저장돼 있어 후속으로 가능)",
        "sec_per_run": {"speakers_total": round(sum(float(r.get("sec_speakers") or 0) for r in runs), 1), "utts_total": round(sum(float(r.get("sec_utts") or 0) for r in runs), 1),
                        "raw_total": round(sum(float(r.get("sec_raw") or 0) for r in runs), 1)},
    }


# ---------------------------------------------------------------- 실행


def read_list_file(path: str | None) -> set[str]:
    """`--purged-file`·`--excluded-file` → 집합. Raises: Stage0Error(읽기 실패·빈 목록)."""
    if not path:
        return set()
    try:
        names = parse_name_list(Path(path).read_text(encoding="utf-8"))
    except OSError as e:
        raise Stage0Error(f"목록 파일을 읽지 못했다: {path} ({e.__class__.__name__})") from e
    if not names:
        raise Stage0Error(f"빈 목록: {path}")
    return set(names)


def run_all(db: Db, out: Path, p: Params, eval_version: str, arm: str, hint: str, max_ms: int, qwen_mode: str, run_filter: Sequence[int] | None,
            max_runs: int | None, purged: set[str], excluded: set[str], alive: bool = True) -> tuple[int, dict[str, Any]]:
    """run 단위로 모으고(이어 받기) 표·요약을 쓴다. 반환 (exit code, 요약)."""
    qwen_avail = has_qwen_columns(db)
    if qwen_mode == "on" and not qwen_avail:
        raise Stage0Error("--qwen on 인데 qc_samples 에 Qwen 열(qwen_head_status·qwen_leak_flag)이 없다(DDL 미적용)")
    use_qwen = qwen_avail if qwen_mode == "auto" else qwen_mode == "on"
    runs = list_runs(db, eval_version, arm)
    if run_filter:
        runs = [r for r in runs if int(r["run_id"]) in set(run_filter)]
    if max_runs is not None:
        runs = runs[:max_runs]
    if not runs:
        raise Stage0Error(f"대상 라운드 없음(eval_version={eval_version} arm={arm} status=done)")
    fp = run_fingerprint(p, hint, use_qwen, alive)
    got: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    t0 = time.monotonic()
    for i, r in enumerate(runs):
        rid = int(r["run_id"])
        f = out / "per_run" / f"{rid}.json"
        d = load_cached_run(f, fp)
        if d is None:
            try:
                d = collect_run(db, rid, p, hint, max_ms, use_qwen, alive)
            except DBUnavailable:
                raise
            except Exception as e:   # 시간 초과(3024)·일시 오류 — 이 run 만 실패로 기록하고 다음으로(다시 실행하면 이어 받는다)
                log.error("run %d 실패: %s", rid, f"{type(e).__name__}: {e}"[:200])
                failed.append({"run_id": rid, "error": f"{type(e).__name__}"})
                continue
            write_atomic(f, json.dumps(d, ensure_ascii=False))
        got.append(d)
        if i % 10 == 0:
            log.info("진행 %d/%d (run %d, 경과 %.0fs)", i + 1, len(runs), rid, time.monotonic() - t0)
    inactive = inactive_speakers(db)
    spk_rows, utt_rows, summary = build_outputs(got, p, purged, excluded, inactive, use_qwen, alive)
    summary.update({"eval_version": eval_version, "arm": arm, "index_hint": hint, "runs_failed": failed, "runs_planned": len(runs),
                    "inactive_in_db": len(inactive), "elapsed_sec": round(time.monotonic() - t0, 1)})
    write_atomic(out / "speaker_candidates.tsv", to_tsv(SPEAKER_COLS, spk_rows))
    write_atomic(out / "utterance_candidates.tsv", to_tsv(UTT_COLS, utt_rows))
    write_atomic(out / "summary.json", json.dumps(summary, ensure_ascii=False, indent=1))
    return (EXIT_PARTIAL if failed else EXIT_OK), summary


def main(argv: list[str] | None = None) -> int:
    """CLI."""
    ap = argparse.ArgumentParser(prog="qc_cycle_stage0", description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--env-file", default=".env")
    ap.add_argument("--read-prefix", default="DB_RO_", help="읽기 전용 DB 계정 env 접두(기본 DB_RO_)")
    ap.add_argument("--eval-version", required=True)
    ap.add_argument("--arm", default="base")
    ap.add_argument("--out-dir", default=None, help="기본 output/qc_cycle_stage0/<eval_version>_<시각>")
    ap.add_argument("--theta-spk", type=float, default=Params.theta_spk)
    ap.add_argument("--watch-rate", type=float, default=Params.watch_rate)
    ap.add_argument("--min-n", type=int, default=Params.min_n)
    ap.add_argument("--cer-bad", type=float, default=Params.cer_bad)
    ap.add_argument("--chance-mult", type=float, default=Params.chance_mult)
    ap.add_argument("--qwen", choices=("auto", "on", "off"), default="auto", help="Qwen 부가 열(합집합) 사용 — auto 는 열이 있을 때만")
    ap.add_argument("--alive", choices=("on", "off"), default="on",
                    help="on(기본) = 지금 utterances.status='synthesized' 인 발화만 센다(지워지거나 실패로 바뀐 발화의 낡은 측정 행 제외). off = 낡은 행까지(비교용 — 후보로 쓰지 않는다)")
    ap.add_argument("--purged-file", default=None, help="이미 purge·교체한 화자 목록(표시만)")
    ap.add_argument("--excluded-file", default=None, help="참조 후보가 없어 제외한 화자 목록(표시만)")
    ap.add_argument("--force-index", choices=tuple(INDEX_HINTS), default="auto")
    ap.add_argument("--max-exec-sec", type=int, default=600, help="쿼리 하나의 서버 쪽 실행 상한(MAX_EXECUTION_TIME)")
    ap.add_argument("--run-id", type=int, nargs="+", default=None, help="이 run 들만(스모크)")
    ap.add_argument("--max-runs", type=int, default=None, help="앞에서 N 개 run 만(스모크)")
    ap.add_argument("--explain", type=int, default=None, metavar="RUN_ID", help="그 run 의 두 쿼리를 힌트 3종으로 EXPLAIN 만 출력(실행 안 함)하고 끝낸다")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        cfg = load_config(args.config, env_path=args.env_file)
        creds: DbCreds = load_db_creds(args.read_prefix)
        p = Params(args.theta_spk, args.watch_rate, args.min_n, args.cer_bad, args.chance_mult)
        p.validate()
        if args.max_exec_sec < 1 or (args.max_runs is not None and args.max_runs < 1):
            raise Stage0Error("--max-exec-sec ≥ 1 · --max-runs ≥ 1")
        purged, excluded = read_list_file(args.purged_file), read_list_file(args.excluded_file)
    except (ConfigError, Stage0Error) as e:
        log.error("설정 오류: %s", e)
        return EXIT_CONFIG

    from scripts.purge_trial import make_readonly_db  # 지연 import — 순수 로직 시험이 DB 계층을 끌어오지 않게

    db = make_readonly_db(creds, cfg.db.retry_max_sec)
    max_ms = args.max_exec_sec * 1000
    try:
        if args.explain is not None:
            use_qwen = has_qwen_columns(db) if args.qwen == "auto" else args.qwen == "on"
            print(json.dumps(explain_run(db, args.explain, p, max_ms, use_qwen, args.alive == "on"), ensure_ascii=False, indent=1))
            return EXIT_OK
        out = Path(args.out_dir) if args.out_dir else PROJECT / "output" / "qc_cycle_stage0" / f"{args.eval_version}_{time.strftime('%Y%m%d_%H%M%S')}"
        code, summary = run_all(db, out, p, args.eval_version, args.arm, args.force_index, max_ms, args.qwen, args.run_id, args.max_runs, purged, excluded, args.alive == "on")
    except Stage0Error as e:
        log.error("설정 오류: %s", e)
        return EXIT_CONFIG
    except DBUnavailable as e:
        log.error("DB 불가: %s", e)
        return EXIT_DB
    finally:
        db.close()
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    log.info("출력: %s", out)
    return code


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
