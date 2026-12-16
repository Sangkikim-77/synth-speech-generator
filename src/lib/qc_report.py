"""품질 평가 보고 — qc_samples 를 utterances(utt_id)·speakers 에 JOIN 해 화자·구간·설정판별 통계를 낸다 (LLD §12-3·§13). **읽기 전용**(읽기 연결로만 부른다).

발화 표에는 평가 열이 없다(스키마 v8) — 「검사한 발화만」 새 표에 쌓이고 `utt_id` 로 이어 붙인다. 비율의 95 % 구간은 Wilson(`lib.qc_metrics.wilson` — 0/1,400 → 상한 0.27 %).
KPI 비율은 **기본 암(base) 라운드**에서만 낸다 — 위험 암(risk)은 위험 신호로 고른 표본이라 편향이다(제안서 §4-1). 이 모듈은 암을 막지 않고 보고에 `arm` 을 싣는다(호출자가 구분).
측정 임계판(`qc_samples.threshold_version` — v1·v2 는 반복·붕괴·빈 소리 정의가 다르다)이 **섞인 묶음은 세지 않고 ValueError** 로 거부한다(라운드 하나 · 합쳐 보기의 eval_version 하나). 보고에는 그 판을 싣는다.
"""

from __future__ import annotations

from typing import Any

from lib.db import Db
from lib.qc_metrics import wilson

# 묶는 기준(화이트리스트 — SQL 조각이 사용자 입력에서 오지 않는다). bin·config 는 발화 표에서, platform 은 화자 표에서 온다.
GROUPS: dict[str, str] = {
    "speaker": "q.speaker_id",
    "bin": "u.bin_id",
    "config": "u.config_version",
    "platform": "s.platform",
}
FLAGS = ("bad", "leak", "tail", "repeat", "collapse", "empty")

# 화자별 JOIN 통계의 SQL 정본(문서 §12-3 에 그대로 실린다). {key} 는 GROUPS 의 값.
JOIN_SQL = (
    "SELECT {key} AS grp, COUNT(*) AS n_rows, SUM(q.read_error IS NOT NULL) AS n_error, SUM(q.read_error IS NULL) AS n,"
    " SUM(q.bad_flag) AS bad_n, SUM(q.leak_flag) AS leak_n, SUM(q.tail_flag) AS tail_n, SUM(q.repeat_flag) AS repeat_n,"
    " SUM(q.collapse_flag) AS collapse_n, SUM(q.empty_flag) AS empty_n,"
    " AVG(LEAST(1, q.cer)) AS cer_mean, AVG(u.duration_sec) AS dur_mean, AVG(u.hit_token_limit) AS hit_rate,"
    " SUM(IF(q.read_error IS NULL, q.weight, 0)) AS weight_sum,"
    " SUM(q.leak_chance) AS leak_chance_exp, COUNT(DISTINCT q.speaker_id) AS n_speakers"
    " FROM qc_samples q JOIN utterances u ON u.utt_id = q.utt_id"
    " LEFT JOIN speakers s ON s.speaker_id = q.speaker_id"
    " WHERE q.run_id = %s GROUP BY {key}"
)


MIXED_HINT = "판마다 반복·붕괴·빈 소리 정의가 달라 합쳐 셀 수 없다 — 판별로 나눈 라운드를 보거나 scripts.qc_recompute 로 한 판으로 다시 계산한 표를 볼 것"


def _one_version(rdb: Db, sql: str, args: tuple[Any, ...], what: str) -> int | None:
    """sql(lo·hi = 임계판 MIN·MAX)의 판이 하나면 그 판(행이 없으면 None), 둘 이상이면 ValueError."""
    r = rdb.call_with_retry(lambda cur: (cur.execute(sql, args), cur.fetchone())[1])
    lo, hi = r["lo"], r["hi"]
    if lo is not None and lo != hi:
        raise ValueError(f"{what} 에 측정 임계판이 섞였다(판 {lo}~{hi}) — {MIXED_HINT}")
    return None if hi is None else int(hi)


def run_threshold_version(rdb: Db, run_id: int) -> int | None:
    """라운드 측정 행의 임계판(하나). 섞였으면 ValueError, 행이 없으면 None."""
    return _one_version(rdb, "SELECT MIN(threshold_version) AS lo, MAX(threshold_version) AS hi FROM qc_samples WHERE run_id=%s",
                        (run_id,), f"라운드 {run_id}")


def eval_threshold_version(rdb: Db, eval_version: str) -> int | None:
    """한 eval_version 의 모든 라운드(읽기 실패 제외) 측정 행의 임계판(하나). 섞였으면 ValueError, 행이 없으면 None."""
    return _one_version(rdb, "SELECT MIN(q.threshold_version) AS lo, MAX(q.threshold_version) AS hi FROM qc_samples q JOIN qc_runs r ON r.run_id = q.run_id"
                        " WHERE r.eval_version = %s AND q.read_error IS NULL", (eval_version,), f"eval_version {eval_version!r}")


def _with_rates(r: dict[str, Any]) -> dict[str, Any]:
    """집계 행에 비율과 Wilson 95 % 구간을 붙인다(분모 = 측정된 n)."""
    n = int(r["n"] or 0)
    out: dict[str, Any] = {"group": r["grp"], "n": n, "n_error": int(r["n_error"] or 0), "n_speakers": int(r["n_speakers"] or 0),
                           "cer_mean": None if r["cer_mean"] is None else round(float(r["cer_mean"]), 4),
                           "dur_mean": None if r["dur_mean"] is None else round(float(r["dur_mean"]), 2),
                           "hit_rate": None if r["hit_rate"] is None else round(float(r["hit_rate"]), 4),
                           "leak_chance_exp": round(float(r["leak_chance_exp"] or 0), 2), "weight_sum": round(float(r["weight_sum"] or 0), 1)}
    for f in FLAGS:
        k = int(r[f + "_n"] or 0)
        lo, hi = wilson(k, n)
        out[f] = k
        out[f"{f}_rate"] = round(k / n, 4) if n else None
        out[f"{f}_ci95"] = [lo, hi]
    return out



# 움직이면 안 되므로 라운드(`by_group`·`overall`)는 암별로 따로 두고, 위험 암 전수 결과가 화자별로 누적된 모습은 여기서 따로 합쳐 본다. 같은 측정기라면 한 발화의 두 측정값은 같다(MAX 로 접는다).
COMBINED_SQL = (
    "SELECT speaker_id AS grp, COUNT(*) AS n, 0 AS n_error, SUM(bad_flag) AS bad_n, SUM(leak_flag) AS leak_n, SUM(tail_flag) AS tail_n,"
    " SUM(repeat_flag) AS repeat_n, SUM(collapse_flag) AS collapse_n, SUM(empty_flag) AS empty_n, AVG(LEAST(1, cer)) AS cer_mean,"
    " SUM(leak_chance) AS leak_chance_exp, 1 AS n_speakers FROM ("
    " SELECT q.utt_id, q.speaker_id, MAX(q.bad_flag) AS bad_flag, MAX(q.leak_flag) AS leak_flag, MAX(q.tail_flag) AS tail_flag,"
    " MAX(q.repeat_flag) AS repeat_flag, MAX(q.collapse_flag) AS collapse_flag, MAX(q.empty_flag) AS empty_flag, MAX(q.cer) AS cer,"
    " MAX(q.leak_chance) AS leak_chance"
    " FROM qc_samples q JOIN qc_runs r ON r.run_id = q.run_id WHERE r.eval_version = %s AND q.read_error IS NULL GROUP BY q.utt_id, q.speaker_id) u"
    " GROUP BY speaker_id"
)


def combined_by_speaker(rdb: Db, eval_version: str, min_n: int = 1, limit: int | None = None) -> list[dict[str, Any]]:
    """한 eval_version 의 모든 암(기본·확인·위험)을 합친 화자별 통계 — 발화 중복 제거. 행의 `arms` 는 그 화자의 발화가 측정된 암 목록. KPI 비율의 근거가 아니다(위험 암은 편향 표본).

    행의 `threshold_version` 은 그 eval_version 의 임계판. Raises: ValueError(라운드마다 판이 다르다 — 섞어 세지 않는다).
    """
    tv = eval_threshold_version(rdb, eval_version)
    rows = rdb.call_with_retry(lambda cur: (cur.execute(COMBINED_SQL, (eval_version,)), list(cur.fetchall()))[1])
    arms = rdb.call_with_retry(lambda cur: (cur.execute(
        "SELECT q.speaker_id AS s, GROUP_CONCAT(DISTINCT q.arm ORDER BY q.arm) AS arms FROM qc_samples q JOIN qc_runs r ON r.run_id = q.run_id"
        " WHERE r.eval_version = %s AND q.read_error IS NULL GROUP BY q.speaker_id", (eval_version,)), {x["s"]: x["arms"] for x in cur.fetchall()})[1])
    out = []
    for r in rows:
        if int(r["n"] or 0) < min_n:
            continue
        d = _with_rates({**r, "dur_mean": None, "hit_rate": None, "weight_sum": None})
        d["arms"] = arms.get(r["grp"])
        d["threshold_version"] = tv
        out.append(d)
    out.sort(key=lambda d: (-(d["bad_rate"] or 0), -(d["cer_mean"] or 0), str(d["group"])))
    return out[:limit] if limit else out


def by_group(rdb: Db, run_id: int, group: str = "speaker", min_n: int = 1, limit: int | None = None) -> list[dict[str, Any]]:
    """한 라운드를 group(speaker|bin|config|platform)별로 — qc_samples ⨝ utterances ⨝ speakers. 불량률 내림차순. Raises: ValueError(알 수 없는 group · 임계판이 섞인 라운드)."""
    if group not in GROUPS:
        raise ValueError(f"group 은 {tuple(GROUPS)} 중 하나(받음: {group!r})")
    run_threshold_version(rdb, run_id)
    sql = JOIN_SQL.format(key=GROUPS[group])
    rows = rdb.call_with_retry(lambda cur: (cur.execute(sql, (run_id,)), list(cur.fetchall()))[1])
    out = [_with_rates(r) for r in rows if int(r["n"] or 0) >= min_n]
    out.sort(key=lambda d: (-(d["bad_rate"] or 0), -(d["cer_mean"] or 0), str(d["group"])))
    return out[:limit] if limit else out


def overall(rdb: Db, run_id: int) -> dict[str, Any]:
    """한 라운드 전체 요약 — 비율 + Wilson 구간 + 가중 비율(가중치 = 표본이 대표하는 발화 수) + 라운드 메타(arm·eval_version·상태·임계판). Raises: ValueError(라운드 없음 · 임계판이 섞임)."""
    meta = rdb.call_with_retry(lambda cur: (cur.execute(
        "SELECT run_id, eval_version, kind, arm, status, n_planned, n_measured, n_error FROM qc_runs WHERE run_id=%s", (run_id,)), cur.fetchone())[1])
    if meta is None:
        raise ValueError(f"라운드 {run_id} 가 없다")
    agg = rdb.call_with_retry(lambda cur: (cur.execute(
        "SELECT COUNT(*) AS n, SUM(bad_flag) AS bad_n, SUM(leak_flag) AS leak_n, SUM(tail_flag) AS tail_n, SUM(repeat_flag) AS repeat_n,"
        " SUM(collapse_flag) AS collapse_n, SUM(empty_flag) AS empty_n, AVG(LEAST(1, cer)) AS cer_mean, SUM(weight) AS w,"
        " SUM(weight * bad_flag) AS wbad, SUM(weight * leak_flag) AS wleak, SUM(weight * tail_flag) AS wtail,"
        " SUM(weight * collapse_flag) AS wcollapse, SUM(weight * LEAST(1, cer)) AS wcer,"
        " SUM(leak_chance) AS leak_chance_exp, COUNT(DISTINCT speaker_id) AS n_speakers, MAX(threshold_version) AS threshold_version,"
        " MIN(threshold_version) AS threshold_version_min"
        " FROM qc_samples WHERE run_id=%s AND read_error IS NULL", (run_id,)), cur.fetchone())[1])
    if agg["threshold_version_min"] is not None and agg["threshold_version_min"] != agg["threshold_version"]:
        raise ValueError(f"라운드 {run_id} 에 측정 임계판이 섞였다(판 {agg['threshold_version_min']}~{agg['threshold_version']}) — {MIXED_HINT}")
    n = int(agg["n"] or 0)
    w = float(agg["w"] or 0)
    out: dict[str, Any] = {**{k: meta[k] for k in ("run_id", "eval_version", "kind", "arm", "status", "n_planned", "n_measured", "n_error")},
                           "n": n, "n_speakers": int(agg["n_speakers"] or 0), "threshold_version": agg["threshold_version"],
                           "cer_mean": None if agg["cer_mean"] is None else round(float(agg["cer_mean"]), 4),
                           "cer_mean_weighted": round(float(agg["wcer"]) / w, 4) if w else None,
                           "leak_chance_exp": round(float(agg["leak_chance_exp"] or 0), 2)}
    for f in FLAGS:
        k = int(agg[f + "_n"] or 0)
        lo, hi = wilson(k, n)
        out[f] = k
        out[f"{f}_rate"] = round(k / n, 4) if n else None
        out[f"{f}_ci95"] = [lo, hi]
    for f, col in (("bad", "wbad"), ("leak", "wleak"), ("tail", "wtail"), ("collapse", "wcollapse")):
        out[f"{f}_rate_weighted"] = round(float(agg[col] or 0) / w, 5) if w else None
    out["note"] = ("KPI 비율은 arm=base 라운드에서만 의미가 있다(risk 는 편향 표본)" if meta["arm"] != "base" else "구간은 표본 크기 기준 Wilson(화자 군집 효과 미반영 — 층화로 완화, 추정)")
    return out


def latest_run_id(rdb: Db, arm: str | None = None, status: str = "done") -> int | None:
    """가장 최근 라운드(기본: 상태 done · 암 지정 가능). 없으면 None."""
    sql = "SELECT run_id FROM qc_runs WHERE status=%s" + (" AND arm=%s" if arm else "") + " ORDER BY run_id DESC LIMIT 1"
    args = (status, arm) if arm else (status,)
    r = rdb.call_with_retry(lambda cur: (cur.execute(sql, args), cur.fetchone())[1])
    return None if r is None else int(r["run_id"])


def orphan_count(rdb: Db, run_id: int) -> int:
    """qc_samples 중 utterances 에 없는(정리로 지워진) 발화 수 — JOIN 통계에서 조용히 빠지는 만큼이다."""
    return rdb.call_with_retry(lambda cur: (cur.execute(
        "SELECT COUNT(*) AS n FROM qc_samples q LEFT JOIN utterances u ON u.utt_id=q.utt_id WHERE q.run_id=%s AND u.utt_id IS NULL", (run_id,)),
        int(cur.fetchone()["n"]))[1])
