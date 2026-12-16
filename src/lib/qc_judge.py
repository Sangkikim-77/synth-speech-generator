'품질 순환 판정 규칙'

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

CER_BAD_MIN = 0.5
EMPTY_MAX_CHARS = 2               # empty: 받아쓰기 글 문자 수 ≤ 이 값
CER_EPS = 1e-6                    # FLOAT 열의 cer 를 불량 문턱(0.2)과 SQL 로 비교할 때 더한다(정확히 0.2 가 0.2000000029 로 저장된다 — qc_cycle_stage0.CER_EPS 와 같은 값)
RETEST_EVAL_VERSION = "w3gpu-retest"   # 재검사 라운드의 eval_version(= scripts.qc_retest.EVAL_VERSION_DEFAULT — 시험이 대조). 임계판 1 고정은 qc_retest 의 규칙
RE_ALNUM = re.compile(r"[0-9A-Za-z]")

# 재검사 합집합의 항목(설계 §10 KPI-CY-01 순서) — (이상 이름, qc_samples 열)
UNION_FLAGS: tuple[tuple[str, str], ...] = (("leak", "leak_flag"), ("tail", "tail_flag"), ("repeat", "repeat_flag"), ("collapse", "collapse_flag"),
                                            ("empty", "empty_flag"), ("bad_cer", "bad_flag"))
PASS, FAIL, INCOMPLETE, READ_ERROR, UNMEASURED = "pass", "fail", "incomplete", "read_error", "unmeasured"
STATUSES = (PASS, FAIL, INCOMPLETE, READ_ERROR, UNMEASURED)


# ---------------------------------------------------------------- 글자 판정 (순수)


def _nfc(text: str | None) -> str:
    return unicodedata.normalize("NFC", text or "")


def hangul_only(text: str | None) -> bool:
    """문자·숫자가 모두 한글 음절(가-힣)이고 하나 이상 있다(공백·문장부호는 보지 않는다). 숫자·영문·자모·가나·한자가 하나라도 있으면 False."""
    has = False
    for ch in _nfc(text):
        if "가" <= ch <= "힣":
            has = True
        elif ch.isalnum():
            return False
    return has


def letters(text: str | None) -> int:
    """문자·숫자(유니코드 — 한글·자모·가나·한자·영문·숫자) 개수. 공백·문장부호는 세지 않는다."""
    return sum(1 for ch in _nfc(text) if ch.isalnum())


def has_alnum(text: str | None) -> bool:
    """숫자·영문(전각 포함 — NFKC)이 있다."""
    return bool(RE_ALNUM.search(unicodedata.normalize("NFKC", text or "")))


# ---------------------------------------------------------------- 재시도 종류 규칙 (순수)


def bad_cer_reason(cer: float | None, text: str | None, cer_bad_min: float = CER_BAD_MIN) -> str | None:
    """bad_cer 로 고르면 None, 아니면 사유 키: `cer_below`(CER 없음·문턱 미만 — 대상이 아니다) · `cer_no_text`(문장 없음) · `cer_alnum`(숫자·영문 — 부풀림 가능)."""
    if cer is None or float(cer) < cer_bad_min:
        return "cer_below"
    if text is None:
        return "cer_no_text"
    if has_alnum(text):
        return "cer_alnum"
    return None


def empty_reason(empty_flag: Any, text: str | None, asr_text: str | None, max_chars: int = EMPTY_MAX_CHARS) -> str | None:
    """empty 로 고르면 None, 아니면 사유 키: `empty_off`(플래그 꺼짐 — 대상이 아니다) · `empty_no_text`(문장·받아쓰기 글 없음) · `empty_not_hangul` · `empty_long_asr`."""
    if not empty_flag:
        return "empty_off"
    if text is None or asr_text is None:
        return "empty_no_text"
    if not hangul_only(text):
        return "empty_not_hangul"
    if letters(asr_text) > max_chars:
        return "empty_long_asr"
    return None


# ---------------------------------------------------------------- 재검사 합집합 판정 (순수)


@dataclass(frozen=True)
class RetestVerdict:
    """재검사 발화 하나의 판정. status: pass · fail(kinds 에 켜진 이상) · incomplete(플래그 값이 빈 행만 있고 켜진 이상은 없음 — 통과로 치지 않는다) ·
    read_error(읽기 실패 행뿐) · unmeasured(행 없음). run_ids = 판정에 본 행의 라운드."""

    utt_id: int
    status: str
    kinds: tuple[str, ...] = ()
    run_ids: tuple[int, ...] = ()


def union_kinds(m: Mapping[str, Any]) -> list[str]:
    """측정값 하나 → 켜진 이상(UNION_FLAGS 순서)."""
    return [k for k, col in UNION_FLAGS if m.get(col)]


def _complete(m: Mapping[str, Any]) -> bool:
    return all(m.get(col) is not None for _, col in UNION_FLAGS)


def judge_retest_pass(utt_ids: Iterable[int], rows: Iterable[Mapping[str, Any]]) -> dict[int, RetestVerdict]:
    """utt_ids 마다 합집합 판정 → {utt_id: RetestVerdict}. rows 중 utt_ids 에 없는 발화의 행은 무시한다.

    읽기 오류 행(read_error 있음)은 판정에 쓰지 않는다. 쓸 수 있는 행 중 하나라도 이상이 켜지면 fail(켜진 이상의 합집합) ·
    켜진 것이 없는데 플래그 값이 빈(None) 행이 있으면 incomplete · 모두 값이 있고 꺼져 있으면 pass.
    """
    by: dict[int, list[Mapping[str, Any]]] = {int(u): [] for u in utt_ids}
    for r in rows:
        u = int(r["utt_id"])
        if u in by:
            by[u].append(r)
    out: dict[int, RetestVerdict] = {}
    for u, rs in by.items():
        runs = tuple(sorted({int(r["run_id"]) for r in rs if r.get("run_id") is not None}))
        ok = [r for r in rs if r.get("read_error") is None]
        if not rs:
            out[u] = RetestVerdict(u, UNMEASURED)
        elif not ok:
            out[u] = RetestVerdict(u, READ_ERROR, (), runs)
        else:
            on = {k for r in ok for k in union_kinds(r)}
            kinds = tuple(k for k, _ in UNION_FLAGS if k in on)
            status = FAIL if kinds else (PASS if all(_complete(r) for r in ok) else INCOMPLETE)
            out[u] = RetestVerdict(u, status, kinds, runs)
    return out


def tally(verdicts: Mapping[int, RetestVerdict]) -> dict[str, Any]:
    """판정 집계 — {n, pass, fail, incomplete, read_error, unmeasured, fail_kinds{이상: 발화 수(겹침 포함)}}."""
    c = Counter(v.status for v in verdicts.values())
    kinds = Counter(k for v in verdicts.values() if v.status == FAIL for k in v.kinds)
    return {"n": len(verdicts), **{s: c.get(s, 0) for s in STATUSES}, "fail_kinds": {k: kinds[k] for k, _ in UNION_FLAGS if kinds.get(k)}}


# ---------------------------------------------------------------- SQL 조각 (읽기 전용)

RETEST_COLS = ("q.run_id, q.utt_id, q.threshold_version, q.read_error, q.bad_flag, q.leak_flag, q.tail_flag, q.repeat_flag, q.collapse_flag, q.empty_flag,"
               " CAST(q.cer AS DOUBLE) AS cer, r.eval_version")


def retest_rows_sql(n_ids: int, n_evs: int = 0) -> str:
    """재검사 판정에 쓰는 측정 행 SELECT — 자리표시자 n_ids 개(utt_id) 뒤에 n_evs 개(eval_version, 0 이면 판 제한 없음). 인자 순서 = [*utt_ids, *eval_versions]."""
    if n_ids < 1:
        raise ValueError("n_ids ≥ 1")
    sql = (f"SELECT {RETEST_COLS} FROM qc_samples q JOIN qc_runs r ON r.run_id = q.run_id"
           f" WHERE q.utt_id IN ({','.join(['%s'] * n_ids)})")
    if n_evs:
        sql += f" AND r.eval_version IN ({','.join(['%s'] * n_evs)})"
    return sql + " ORDER BY q.utt_id, q.run_id"


def fetch_retest_rows(cur: Any, utt_ids: Iterable[int], eval_versions: Sequence[str] | None = (RETEST_EVAL_VERSION,),
                      chunk: int = 5000) -> list[dict[str, Any]]:
    """utt_ids 의 측정 행(eval_versions 의 라운드만 — None·빈 값이면 모든 라운드). cur = DictCursor(읽기 전용 세션 권장)."""
    ids = sorted({int(u) for u in utt_ids})
    evs = list(eval_versions or ())
    out: list[dict[str, Any]] = []
    for i in range(0, len(ids), chunk):
        part = ids[i:i + chunk]
        cur.execute(retest_rows_sql(len(part), len(evs)), [*part, *evs])
        out += list(cur.fetchall())
    return out


def retest_verdicts(cur: Any, utt_ids: Iterable[int], eval_versions: Sequence[str] | None = (RETEST_EVAL_VERSION,)) -> dict[int, RetestVerdict]:
    """조회 + 판정: `fetch_retest_rows` → `judge_retest_pass`. 예: `db.call_with_retry(lambda cur: retest_verdicts(cur, ids))`."""
    ids = sorted({int(u) for u in utt_ids})
    return judge_retest_pass(ids, fetch_retest_rows(cur, ids, eval_versions) if ids else [])
