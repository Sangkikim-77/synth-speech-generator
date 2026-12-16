"""모니터링 페이지가 DB 에서 읽는 모든 쿼리와 계산 (LLD §10).

원칙 (R5, KPI-MO-03):
- 화면의 숫자는 **집계 테이블(`agg_*`)·`workers`·`batches`** 에서만 읽는다. 3.6억 행 `utterances` 는
  **들어보기에서 PK 범위(`utt_id BETWEEN 첫값 AND 끝값`)로, 실패 탭에서 PK 점조회(`utt_id IN (…)` ≤ 200개)로만** 읽고,
  그 밖의 `utterances` 쿼리는 `MonitorDb` 가 실행 전에 거부한다(테스트가 아니라 코드가 강제).
- DB 연결은 세션 자체를 읽기 전용(`transaction_read_only=1`)으로 연다 — 쓰기 권한이 있는 계정으로 잘못
  접속해도 이 모듈로는 쓸 수 없다.
- 시각은 전부 DB 의 `NOW()`(KST) 기준 — 모니터 컨테이너 시계에 의존하지 않는다.
"""

from __future__ import annotations

import math
import random
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Any

import pymysql
import pymysql.cursors

from lib.blob_check import verified_ref_audio
from lib.config import DbCreds
from lib.db import Db

MONITOR_INIT_SQL = "SET SESSION transaction_isolation='READ-COMMITTED', time_zone='+09:00', transaction_read_only=1"
_UTT_RE = re.compile(r"\butterances\b", re.IGNORECASE)
# utterances 를 읽는 문장은 **문장 전체가** 아래 두 모양 중 하나와 일치해야 한다(fullmatch). 열 목록은 쉼표로만 이은 식별자라서
# DISTINCT·함수 호출·`*`·UNION·GROUP BY·JOIN(쉼표·NATURAL 포함)·하위쿼리가 끼어들 자리가 없다.
_COLS = r"\w+(?:\s*,\s*\w+)*"
# 들어보기: PK 범위(`utt_id BETWEEN %s AND %s`) + 고정된 점수 조건들 + (무작위 정렬) + 개수 제한
_UTT_OK_RE = re.compile(
    rf"\s*SELECT\s+{_COLS}\s+FROM\s+utterances\s+WHERE\s+utt_id\s+BETWEEN\s+%s\s+AND\s+%s"
    r"(?:\s+AND\s+(?:status\s*=\s*'synthesized'|bin_id\s*=\s*%s|hit_token_limit\s*=\s*1"
    r"|(?:syl_per_sec|cer|spk_sim|lufs|duration_sec)\s*(?:>=|<=)\s*%s))*"
    r"(?:\s+ORDER\s+BY\s+RAND\(\))?(?:\s+LIMIT\s+\d+)?\s*", re.IGNORECASE)
# 실패 탭: PK 점조회(`utt_id IN (%s, …)`) — 다른 조건·정렬·제한 없음
_UTT_IN_RE = re.compile(rf"\s*SELECT\s+{_COLS}\s+FROM\s+utterances\s+WHERE\s+utt_id\s+IN\s*\(\s*%s(?:\s*,\s*%s)*\s*\)\s*",
                        re.IGNORECASE)
UTT_IN_MAX = 200
_WRITE_GRANT_RE = re.compile(r"\b(ALL PRIVILEGES|INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE|GRANT OPTION)\b",
                             re.IGNORECASE)

BATCH_GROUPS = (  # (그룹 키, 화면 이름, 해당 DB 상태들)
    ("pending", "대기", ("pending",)),
    ("running", "합성 중", ("synth_running",)),
    ("done", "완료", ("synthesized", "qc_running", "qc_done")),
    ("failed", "실패", ("failed", "qc_failed")),
)
WORKER_VISIBLE_HOURS = 24  # 마지막 신호가 이보다 오래된 작업자 행은 화면에서 뺀다(지난 job 의 잔재)
LISTEN_SCORE_FILTERS = ("syl_per_sec", "cer", "spk_sim", "lufs", "duration_sec")


# ---------------------------------------------------------------- DB 도우미


class UtteranceScanError(RuntimeError):
    """`utterances` 를 PK 범위 점조회가 아닌 방식으로 읽으려 했다 (R5 위반)."""


def clean(v: Any) -> Any:
    """JSON 직렬화용: Decimal→float, datetime→'YYYY-MM-DD HH:MM:SS', date→'YYYY-MM-DD', NaN→None."""
    if isinstance(v, Decimal):
        return float(v)
    if isinstance(v, float):
        return None if math.isnan(v) or math.isinf(v) else v
    if isinstance(v, datetime):
        return v.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(v, date):
        return v.isoformat()
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [clean(x) for x in v]
    return v


def make_readonly_db(creds: DbCreds, pool_size: int = 4, retry_max_sec: float = 5.0) -> Db:
    """읽기 전용 세션의 커넥션 풀. 웹 요청이 오래 막히지 않도록 재시도 상한을 짧게(기본 5초) 둔다."""

    def connect() -> Any:
        return pymysql.connect(host=creds.host, port=creds.port, user=creds.user, password=creds.password,
                               database=creds.database, charset="utf8mb4", autocommit=False,
                               cursorclass=pymysql.cursors.DictCursor, connect_timeout=5, read_timeout=60,
                               init_command=MONITOR_INIT_SQL)

    return Db(creds, pool_size, retry_max_sec, connect=connect)


@dataclass
class MonitorDb:
    """한 소스(= 한 DB)에 대한 읽기 도구. 실행한 SQL 을 `sql_log` 에 남긴다(테스트·감사용)."""

    name: str
    db: Db
    infra_ids: tuple = ()
    audio_root: str | None = None
    sql_log: deque = field(default_factory=lambda: deque(maxlen=500))
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _cache: dict = field(default_factory=dict, repr=False)

    def rows(self, sql: str, params: tuple | list | None = None) -> list[dict[str, Any]]:
        """SELECT 실행 → 행 목록(dict, 값은 clean 이전 원본). `utterances` 규칙 위반이면 실행 전에 거부."""
        if _UTT_RE.search(sql) and not (_UTT_OK_RE.fullmatch(sql) or _UTT_IN_RE.fullmatch(sql)):
            raise UtteranceScanError(f"utterances 는 PK 범위(utt_id BETWEEN)·PK 점조회(utt_id IN) 만 허용: {sql[:120]}")
        if _UTT_IN_RE.fullmatch(sql) and sql.count("%s") > UTT_IN_MAX:
            raise UtteranceScanError(f"utterances PK 점조회는 한 번에 {UTT_IN_MAX}개까지: {sql.count('%s')}개")
        with self._lock:
            self.sql_log.append(sql)

        def run(cur: Any) -> list[dict[str, Any]]:
            cur.execute(sql, params if params else None)
            return list(cur.fetchall())

        return self.db.call_with_retry(run)

    def now(self) -> datetime:
        """DB 의 현재 시각(KST, naive)."""
        return self.rows("SELECT NOW() AS now")[0]["now"]

    def infra_clause(self, col: str = "infra_id") -> tuple[str, list]:
        """소스에 묶인 인프라만 보도록 거는 조건 (비어 있으면 DB 의 전부)."""
        if not self.infra_ids:
            return "", []
        return f" AND {col} IN ({','.join(['%s'] * len(self.infra_ids))})", list(self.infra_ids)


def _f(x: Any) -> float:
    return float(x) if x is not None else 0.0


# ---------------------------------------------------------------- 일별 (agg_daily + 최근 2일은 시간별에서 직접)


def daily_rows(m: MonitorDb, days: int | None) -> list[dict[str, Any]]:
    """일별 (day, infra) 합성량. days=None 이면 전체 기간.

    기본은 agg_daily 이고, **오늘·어제는 agg_worker_hourly 에서 직접 합산해 덮어쓴다** — agg_daily 는 planner
    가 갱신하므로 planner 가 멈추면 낡는데, 모니터는 바로 그런 상황을 잡아야 하기 때문이다.
    """
    ic, ip = m.infra_clause()
    where = "" if days is None else " AND day >= CURDATE() - INTERVAL %s DAY"
    params = ip + ([] if days is None else [int(days)])
    base = m.rows("SELECT day, infra_id, synth_sec, synth_utts, synth_fail, file_bytes, batches FROM agg_daily"
                  f" WHERE 1=1{ic}{where}", params)
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for r in base:
        out[(str(r["day"]), r["infra_id"])] = {
            "day": str(r["day"]), "infra_id": r["infra_id"], "synth_sec": _f(r["synth_sec"]),
            "utt_ok": int(r["synth_utts"]), "utt_fail": int(r["synth_fail"]),
            "file_bytes": int(r["file_bytes"]), "batches": int(r["batches"])}
    fresh = m.rows("SELECT DATE(hour) AS day, infra_id, SUM(audio_sec) AS synth_sec, SUM(utt_ok) AS utt_ok,"
                   " SUM(utt_fail) AS utt_fail, SUM(file_bytes) AS file_bytes, SUM(batches) AS batches"
                   f" FROM agg_worker_hourly WHERE role='synth' AND hour >= CURDATE() - INTERVAL 1 DAY{ic}"
                   " GROUP BY DATE(hour), infra_id", ip)
    for r in fresh:
        out[(str(r["day"]), r["infra_id"])] = {
            "day": str(r["day"]), "infra_id": r["infra_id"], "synth_sec": _f(r["synth_sec"]),
            "utt_ok": int(r["utt_ok"] or 0), "utt_fail": int(r["utt_fail"] or 0),
            "file_bytes": int(r["file_bytes"] or 0), "batches": int(r["batches"] or 0)}
    return sorted(out.values(), key=lambda x: (x["day"], x["infra_id"]))


def daily_view(rows: list[dict[str, Any]], today: date, days: int) -> dict[str, Any]:
    """(day, infra) 행들 → 최근 N일 (빠진 날은 0) 일별 시간·실패율·인프라별."""
    by_day: dict[str, dict[str, Any]] = {}
    for r in rows:
        d = by_day.setdefault(r["day"], {"synth_sec": 0.0, "utt_ok": 0, "utt_fail": 0, "by_infra": {}})
        d["synth_sec"] += r["synth_sec"]
        d["utt_ok"] += r["utt_ok"]
        d["utt_fail"] += r["utt_fail"]
        d["by_infra"][r["infra_id"]] = d["by_infra"].get(r["infra_id"], 0.0) + r["synth_sec"] / 3600.0
    out = []
    for i in range(days - 1, -1, -1):
        day = today - timedelta(days=i)
        d = by_day.get(day.isoformat(), {"synth_sec": 0.0, "utt_ok": 0, "utt_fail": 0, "by_infra": {}})
        tot = d["utt_ok"] + d["utt_fail"]
        out.append({"date": day.isoformat(), "label": day.strftime("%m/%d"), "today": i == 0,
                    "synth_h": d["synth_sec"] / 3600.0, "utt_ok": d["utt_ok"], "utt_fail": d["utt_fail"],
                    "fail_rate": (d["utt_fail"] / tot) if tot else None, "by_infra": d["by_infra"]})
    return {"days": out}


# ---------------------------------------------------------------- 상태(스냅샷)


def text_facts(m: MonitorDb) -> dict[str, int]:
    """텍스트 사용 사실(KPI-SYS-10·KPI-PL-10·12·13, R17) — text_shards(수십 행)·planner_*·speaker_keys 만 읽는다(utterances 는 읽지 않는다).

    값의 의미·SQL 은 `repo.reuse_facts` 와 같아야 한다(모니터 이미지에는 numpy 가 없어 repo 를 import 할 수 없어 여기 따로 둔다 — 어긋남은
    test_monitor.py 의 `test_text_facts_match_repo_reuse_facts` 가 같은 시드 DB 에서 두 값을 대조해 막는다).
    consumed = 지나간 줄 = SUM(cursor_line) — 바퀴 포함 절대값(n_lines 를 넘을 수 있다).
    discarded(버림) = 지나간 줄 − 이행 전 소비분 − 배치에 담은 줄 − 무효(지나간 횟수) − 건너뜀 → 항상 0 (0 이 아니면 불변식이 깨진 것).
    planner_stats 가 없는 인프라(구조 이전 판 또는 새 planner 가 아직 한 번도 안 돈 곳)의 소비분은 untracked 로 따로 센다.
    unconsumed(미소비) = 사용 0회인 줄 = SUM(GREATEST(n_lines − cursor_line, 0)) — 바퀴를 돌아도 음수가 되지 않는다.
    dup_skipped = 같은 화자가 이미 읽어 건너뛴 줄. passes_done = MIN(cursor_line DIV n_lines), passes_max = 가장 많이 돈 샤드의 바퀴 수(올림 —
    읽고 있는 바퀴 포함이라 문장당 사용 최대의 「상한」). exhausted_speakers = speaker_keys.exh_lines 가 현재 줄 수 합과 같은 화자 수.
    스키마 v3(planner_reuse·speaker_keys 없음)이면 dup_skipped·exhausted_speakers 는 0, no_reuse_table 은 1.
    """
    ic, ip = m.infra_clause()
    out = {"total_lines": 0, "consumed": 0, "unconsumed": 0, "baseline": 0, "assigned": 0, "invalid": 0,
           "discarded": 0, "untracked": 0, "no_stats_table": 0, "dup_skipped": 0, "passes_done": 0, "passes_max": 0,
           "exhausted_speakers": 0, "no_reuse_table": 0}
    shards = m.rows("SELECT infra_id, SUM(n_lines) AS n_lines, SUM(cursor_line) AS cursor_lines,"
                    " SUM(GREATEST(n_lines - cursor_line, 0)) AS unconsumed,"
                    " MIN(CASE WHEN n_lines > 0 THEN cursor_line DIV n_lines END) AS passes_done,"
                    " MAX(CASE WHEN n_lines > 0 THEN (cursor_line + n_lines - 1) DIV n_lines END) AS passes_max"
                    f" FROM text_shards WHERE 1=1{ic} GROUP BY infra_id", ip)
    try:
        stats = {r["infra_id"]: r for r in m.rows(
            f"SELECT infra_id, cursor_baseline, texts_assigned, texts_invalid FROM planner_stats WHERE 1=1{ic}", ip)}
    except pymysql.MySQLError:   # 구조 이전 판(표 없음) — 읽을 수 있는 것만 보여 준다
        stats = {}
        out["no_stats_table"] = 1
    dups: dict[str, int] = {}
    try:
        dups = {r["infra_id"]: int(r["texts_dup_skipped"] or 0) for r in m.rows(
            f"SELECT infra_id, texts_dup_skipped FROM planner_reuse WHERE 1=1{ic}", ip)}
        keys_ok = True
    except pymysql.MySQLError:   # v3(재사용 표 없음) — 새 값은 0, 오류 없음
        keys_ok = False
        out["no_reuse_table"] = 1
    pd: list[int] = []
    for r in shards:
        total, consumed = int(r["n_lines"] or 0), int(r["cursor_lines"] or 0)
        out["total_lines"] += total
        out["consumed"] += consumed
        out["unconsumed"] += int(r["unconsumed"] or 0)
        if r["passes_done"] is not None:
            pd.append(int(r["passes_done"]))
            out["passes_max"] = max(out["passes_max"], int(r["passes_max"]))
        dup = dups.get(r["infra_id"], 0)
        out["dup_skipped"] += dup
        st = stats.get(r["infra_id"])
        if st is None:
            out["untracked"] += consumed
            continue
        base, asg, inv = int(st["cursor_baseline"]), int(st["texts_assigned"]), int(st["texts_invalid"])
        out["baseline"] += base
        out["assigned"] += asg
        out["invalid"] += inv
        out["discarded"] += consumed - base - asg - inv - dup
    out["passes_done"] = min(pd, default=0)
    if keys_ok:
        try:
            out["exhausted_speakers"] = int(m.rows("SELECT COUNT(*) AS n FROM speaker_keys WHERE exh_lines IS NOT NULL"
                                                   " AND exh_lines=%s", (out["total_lines"],))[0]["n"])
        except pymysql.MySQLError:
            out["no_reuse_table"] = 1
    return out


def text_view(t: dict[str, Any]) -> dict[str, Any]:
    """텍스트 사실 → 화면용: 문장당 사용 평균(= 배치에 담은 줄 ÷ 받은 고유 줄 수, 정확)·최대 상한(= passes_max, 정확값 아님)을 더한다."""
    out = dict(t)
    total = out.get("total_lines", 0)
    out["reuse_mean"] = (out.get("assigned", 0) / total) if total else None
    out["reuse_max_bound"] = out.get("passes_max", 0) if total else None
    return out


def open_fail_facts(m: MonitorDb, now: datetime, all_fail: int, today_fail: int) -> dict[str, int]:
    """상태 탭 칩의 「해결 안 된 실패」 수(실패 탭 기본 보기와 같은 분류 — monitor_failures.open_failure_facts).

    utt_failures 가 없는 v4 DB(또는 읽기 오류)에서는 오류 없이 집계표의 누적 시도 값(all_fail·today_fail)으로 대신하고 open_fail_legacy=1 로 알린다.
    monitor_failures 는 이 모듈을 import 하므로 순환을 피하려고 함수 안에서 import 한다.
    """
    from lib import monitor_failures as mf
    try:
        out = mf.open_failure_facts(m, now)
    except pymysql.MySQLError:
        out = {"open_fail": 0, "today_open_fail": 0, "open_fail_srcs": 1, "open_fail_legacy": 1, "open_fail_truncated": 0}
    if out["open_fail_legacy"]:
        out["open_fail"], out["today_open_fail"] = all_fail, today_fail
    return out


def snapshot_facts(m: MonitorDb) -> dict[str, Any]:
    """누적·오늘·어제·작업 묶음 상태 개수 — 집계 테이블과 batches 상태 카운트, 그리고 실패 목록 표(utt_failures)의 가벼운 열만 읽는다."""
    ic, ip = m.infra_clause()
    now = m.now()
    agg = m.rows("SELECT infra_id, SUM(synth_sec) AS synth_sec, SUM(synth_utts) AS utt_ok,"
                 " SUM(file_bytes) AS file_bytes, SUM(cheap_pass_unqc_sec) AS cheap_unqc_sec,"
                 " SUM(qc_sec) AS qc_sec, SUM(pass_sec) AS pass_sec, SUM(planned_sec) AS planned_sec"
                 f" FROM agg_speaker_bin WHERE 1=1{ic} GROUP BY infra_id", ip)
    bst = m.rows(f"SELECT infra_id, status, COUNT(*) AS n FROM batches WHERE 1=1{ic} GROUP BY infra_id, status", ip)
    drows = daily_rows(m, None)
    today, yday = now.date().isoformat(), (now.date() - timedelta(days=1)).isoformat()

    def day_sum(day: str | None) -> dict[str, Any]:
        sel = [r for r in drows if day is None or r["day"] == day]
        return {"synth_sec": sum(r["synth_sec"] for r in sel), "utt_ok": sum(r["utt_ok"] for r in sel),
                "utt_fail": sum(r["utt_fail"] for r in sel), "file_bytes": sum(r["file_bytes"] for r in sel),
                "batches": sum(r["batches"] for r in sel)}

    by_infra: dict[str, dict[str, Any]] = {}
    for r in agg:
        by_infra[r["infra_id"]] = {"infra_id": r["infra_id"], "source": m.name, "synth_sec": _f(r["synth_sec"]),
                                   "utt_ok": int(r["utt_ok"] or 0), "file_bytes": int(r["file_bytes"] or 0),
                                   "batch_status": {}}
    status: dict[str, int] = {}
    for r in bst:
        status[r["status"]] = status.get(r["status"], 0) + int(r["n"])
        by_infra.setdefault(r["infra_id"], {"infra_id": r["infra_id"], "source": m.name, "synth_sec": 0.0,
                                            "utt_ok": 0, "file_bytes": 0, "batch_status": {}}
                            )["batch_status"][r["status"]] = int(r["n"])
    all_days, today_day = day_sum(None), day_sum(today)
    return {
        **open_fail_facts(m, now, all_days["utt_fail"], today_day["utt_fail"]),
        "synth_sec": sum(_f(r["synth_sec"]) for r in agg), "utt_ok": sum(int(r["utt_ok"] or 0) for r in agg),
        "file_bytes": sum(int(r["file_bytes"] or 0) for r in agg),
        "cheap_unqc_sec": sum(_f(r["cheap_unqc_sec"]) for r in agg), "qc_sec": sum(_f(r["qc_sec"]) for r in agg),
        "pass_sec": sum(_f(r["pass_sec"]) for r in agg), "planned_sec": sum(_f(r["planned_sec"]) for r in agg),
        "batch_status": status, "today": today_day, "yesterday": day_sum(yday), "all_days": all_days,
        "by_infra": list(by_infra.values()), "server_time": now, "text": text_facts(m),
    }


def _merge_text(out: dict[str, Any], v: dict[str, Any]) -> None:
    """텍스트 사실 합치기 — 줄·건수는 더하고, 바퀴 수는 소스 간에 더할 수 없어 passes_max 는 최댓값, passes_done 은 줄이 있는 소스의 최솟값."""
    cur = out.setdefault("text", {})
    had, has = cur.get("total_lines", 0) > 0, v.get("total_lines", 0) > 0
    for kk, vv in v.items():
        if kk == "passes_max":
            cur[kk] = max(cur.get(kk, 0), vv)
        elif kk == "passes_done":
            cur[kk] = (min(cur[kk], vv) if had else vv) if has else cur.get(kk, 0)
        else:
            cur[kk] = cur.get(kk, 0) + vv


def merge_facts(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """소스별 사실(숫자)을 합친다: 숫자는 더하고, dict 는 키별로 더하고, by_infra 는 이어 붙인다."""
    if not parts:
        return {}
    out: dict[str, Any] = {}
    for p in parts:
        for k, v in p.items():
            if k == "by_infra":
                out.setdefault(k, []).extend(v)
            elif k == "server_time":
                out[k] = max(out.get(k, v), v)
            elif k == "text" and isinstance(v, dict):
                _merge_text(out, v)
            elif isinstance(v, dict):
                cur = out.setdefault(k, {})
                for kk, vv in v.items():
                    cur[kk] = cur.get(kk, 0) + vv
            elif isinstance(v, int | float):
                out[k] = out.get(k, 0) + v
            else:
                out.setdefault(k, v)
    return out


def group_batches(status: dict[str, int]) -> list[dict[str, Any]]:
    """DB 작업 묶음 상태 → 화면 4그룹(대기/합성 중/완료/실패) + 세부."""
    out = []
    for key, label, members in BATCH_GROUPS:
        detail = {s: status.get(s, 0) for s in members}
        out.append({"key": key, "label": label, "n": sum(detail.values()), "detail": detail})
    return out


def snapshot_view(f: dict[str, Any], target_h: float) -> dict[str, Any]:
    """사실 → 화면용 숫자 (시간 단위, 퍼센트, 실패율 …)."""
    synth_h = f.get("synth_sec", 0.0) / 3600.0
    all_utt = f["all_days"]["utt_ok"] + f["all_days"]["utt_fail"]
    t_utt = f["today"]["utt_ok"] + f["today"]["utt_fail"]
    nb = f.get("file_bytes", 0)
    # 칩의 「실패」 = 아직 해결 안 된 실패(실패 탭 기본 보기와 같은 수). 실패율 = 그 수 ÷ (성공 문장 + 그 수) — 재시도로 성공하면 빠진다.
    # 소스가 모두 utt_failures 를 가지면 basis='open', 모두 없으면 'legacy'(집계표의 누적 시도 값 그대로 — utt_fail·fail_rate), 섞이면 'mixed'(없는 소스는 누적 시도 값을 더한다).
    srcs, leg = f.get("open_fail_srcs", 0), f.get("open_fail_legacy", 0)
    basis = "open" if srcs and not leg else "legacy" if leg >= srcs else "mixed"
    if basis == "legacy":
        o_all, o_today = f["all_days"]["utt_fail"], f["today"]["utt_fail"]
        o_rate, o_trate = (f["all_days"]["utt_fail"] / all_utt) if all_utt else None, (f["today"]["utt_fail"] / t_utt) if t_utt else None
    else:
        o_all, o_today = f["open_fail"], f["today_open_fail"]
        o_den, o_tden = f["utt_ok"] + o_all, f["today"]["utt_ok"] + o_today
        o_rate, o_trate = (o_all / o_den) if o_den else None, (o_today / o_tden) if o_tden else None
    return {
        "target_h": target_h, "synth_h": synth_h, "synth_pct": (synth_h / target_h * 100.0) if target_h else None,
        "credit_h": (f["pass_sec"] + f["cheap_unqc_sec"]) / 3600.0, "qc_h": f["qc_sec"] / 3600.0,
        "planned_h": f["planned_sec"] / 3600.0,
        "today_h": f["today"]["synth_sec"] / 3600.0, "yesterday_h": f["yesterday"]["synth_sec"] / 3600.0,
        "utt_ok": f["utt_ok"], "utt_fail": f["all_days"]["utt_fail"],
        "fail_rate": (f["all_days"]["utt_fail"] / all_utt) if all_utt else None,
        "today_utt_ok": f["today"]["utt_ok"], "today_utt_fail": f["today"]["utt_fail"],
        "today_fail_rate": (f["today"]["utt_fail"] / t_utt) if t_utt else None,
        "open_fail": o_all, "today_open_fail": o_today, "open_fail_rate": o_rate, "today_open_fail_rate": o_trate,
        "open_fail_basis": basis, "open_fail_truncated": bool(f.get("open_fail_truncated", 0)),
        "today_batches": f["today"]["batches"],
        "batch_groups": group_batches(f["batch_status"]), "batch_status": f["batch_status"],
        "file_bytes": nb, "today_bytes": f["today"]["file_bytes"], "bytes_per_h": (nb / synth_h) if synth_h > 0 else None,
        "est_final_bytes": (nb / synth_h * target_h) if synth_h > 0 else None,
        "by_infra": [dict(b, synth_h=b["synth_sec"] / 3600.0) for b in f["by_infra"]],
        "texts": text_view(f.get("text") or {}),
        "server_time": f["server_time"],
    }


# ---------------------------------------------------------------- 작업자


def daemon_status(state: str, hb_age: float, progress_age: float | None, dead_after: float, stall_after: float,
                  role: str = "synth") -> str:
    """작업자 상태 한 단어 (LLD §10-1): stopped · dead · stall · idle · green (+ starting · stopping).

    우선순위: 멈춤 표시 → 신호 끊김(dead) → 일하는데 진행 없음(stall) → 나머지는 state 그대로.
    planner 는 할 일이 충분하면 쉬는 것이 정상이라 진행 신호(last_progress_at)가 없다 — stall 을 판정하지 않고
    heartbeat(dead)만으로 판정한다. 합성·검사 작업자는 종전대로다.
    """
    if state == "stopped":
        return "stopped"
    if hb_age > dead_after:
        return "dead"
    if state == "working":
        if role == "planner":
            return "green"
        return "stall" if (progress_age is not None and progress_age > stall_after) else "green"
    if state in ("idle", "starting", "stopping"):
        return state
    return "idle"


def _window_throughput(m: MonitorDb, now: datetime, sec: int) -> dict[str, dict[str, Any]]:
    """최근 sec 초에 합성이 끝난 작업 묶음을 작업자별로 합산 (idx_synth_done 범위 조회)."""
    ic, ip = m.infra_clause()
    rows = m.rows("SELECT worker_id, node, gpu_index, COUNT(*) AS n, SUM(audio_sec) AS audio_sec,"
                  " SUM(TIMESTAMPDIFF(SECOND, claimed_at, synth_done_at)) AS busy_sec, SUM(n_ok) AS utt_ok,"
                  " SUM(n_failed) AS utt_fail FROM batches"
                  f" WHERE synth_done_at >= %s AND audio_sec IS NOT NULL{ic} GROUP BY worker_id, node, gpu_index",
                  [now - timedelta(seconds=sec)] + ip)
    return {r["worker_id"] or "": {"node": r["node"], "gpu": r["gpu_index"], "batches": int(r["n"]),
                                   "audio_sec": _f(r["audio_sec"]), "busy_sec": _f(r["busy_sec"]),
                                   "utt_ok": int(r["utt_ok"] or 0), "utt_fail": int(r["utt_fail"] or 0)}
            for r in rows}


def _last_done(m: MonitorDb, now: datetime, hours: int) -> dict[str, datetime]:
    """작업자별 마지막 합성 완료 시각 — 최근 hours 시간(idx_synth_done 범위 조회)에서만 찾는다. utterances 는 읽지 않는다."""
    ic, ip = m.infra_clause()
    rows = m.rows(f"SELECT worker_id, MAX(synth_done_at) AS last_done FROM batches WHERE synth_done_at >= %s{ic} GROUP BY worker_id",
                  [now - timedelta(hours=hours)] + ip)
    return {r["worker_id"] or "": r["last_done"] for r in rows if r["last_done"] is not None}


def _speed(t: dict[str, Any] | None, window_sec: int) -> dict[str, Any]:
    """처리량 → 실시간 배율(작업 시간 기준·벽시계 기준)과 시간당 분량."""
    if not t:
        return {"speed_x": None, "wall_x": None, "audio_h": 0.0, "batches": 0, "fail_rate": None}
    tot = t["utt_ok"] + t["utt_fail"]
    return {"speed_x": (t["audio_sec"] / t["busy_sec"]) if t["busy_sec"] > 0 else None,
            "wall_x": t["audio_sec"] / window_sec, "audio_h": t["audio_sec"] / 3600.0, "batches": t["batches"],
            "fail_rate": (t["utt_fail"] / tot) if tot else None}


def daemons_view(m: MonitorDb, dead_after: float, stall_after: float) -> dict[str, Any]:
    """노드 > GPU > 작업자(프로세스) 계층. 각 작업자·GPU 에 최근 10분·1시간 처리량을 붙인다."""
    ic, ip = m.infra_clause()
    now = m.now()
    ws = m.rows("SELECT worker_id, infra_id, role, node, gpu_index, proc_index, slurm_job_id, state,"
                " current_batch_id, started_at, last_heartbeat, last_progress_at, tts_model, config_version,"
                f" stop_reason FROM workers WHERE last_heartbeat >= %s{ic}",
                [now - timedelta(hours=WORKER_VISIBLE_HOURS)] + ip)
    t10 = _window_throughput(m, now, 600)
    t60 = _window_throughput(m, now, 3600)
    last_done = _last_done(m, now, WORKER_VISIBLE_HOURS)
    nodes: dict[str, dict[str, Any]] = {}
    totals = {"green": 0, "stall": 0, "dead": 0, "idle": 0, "stopped": 0, "starting": 0, "stopping": 0}
    for w in ws:
        hb_age = max(0.0, (now - w["last_heartbeat"]).total_seconds())
        prog_ref = w["last_progress_at"] or w["started_at"]
        prog_age = max(0.0, (now - prog_ref).total_seconds()) if prog_ref else None
        st = daemon_status(w["state"], hb_age, prog_age, dead_after, stall_after, w["role"])
        totals[st] = totals.get(st, 0) + 1
        gpu = w["gpu_index"] if w["gpu_index"] not in (None, "") else None
        proc = {
            "worker_id": w["worker_id"], "role": w["role"], "proc_index": w["proc_index"], "state": w["state"],
            "status": st, "age_sec": hb_age, "progress_age_sec": prog_age,
            "current_batch_id": w["current_batch_id"],
            "processing_sec": ((now - w["started_at"]).total_seconds() if w["started_at"] else None),
            "slurm_job_id": w["slurm_job_id"], "tts_model": w["tts_model"], "stop_reason": w["stop_reason"],
            "started_at": w["started_at"], "last_heartbeat": w["last_heartbeat"],
            "w10": _speed(t10.get(w["worker_id"]), 600), "w60": _speed(t60.get(w["worker_id"]), 3600),
            "last_done_at": last_done.get(w["worker_id"]), "infra_id": w["infra_id"], "source": m.name,
        }
        n = nodes.setdefault(w["node"], {"node": w["node"], "infra_ids": set(), "gpus": {}})
        n["infra_ids"].add(w["infra_id"])
        g = n["gpus"].setdefault(gpu, {"gpu": gpu, "procs": []})
        g["procs"].append(proc)
    out_nodes = []
    for node in sorted(nodes):
        n = nodes[node]
        gpus = []
        for gpu in sorted(n["gpus"], key=lambda x: (x is None, int(x) if str(x).isdigit() else 0, str(x))):
            g = n["gpus"][gpu]
            g["procs"].sort(key=lambda p: (p["proc_index"] is None, p["proc_index"] or 0, p["worker_id"]))
            ids = {p["worker_id"] for p in g["procs"]}
            g["w10"] = _speed(_sum_throughput([t10[i] for i in ids if i in t10]), 600)
            g["w60"] = _speed(_sum_throughput([t60[i] for i in ids if i in t60]), 3600)
            g["label"] = f"GPU {gpu}" if gpu is not None else "GPU 없음 (CPU 작업)"
            g["n_alive"] = sum(1 for p in g["procs"] if p["status"] in ("green", "idle", "starting", "stall"))
            g["n_dead"] = sum(1 for p in g["procs"] if p["status"] == "dead")
            gpus.append(g)
        out_nodes.append({"node": node, "infra_ids": sorted(n["infra_ids"]), "gpus": gpus})
    all10, all60 = _sum_throughput(list(t10.values())), _sum_throughput(list(t60.values()))
    return {"nodes": out_nodes, "totals": totals, "w10": _speed(all10, 600), "w60": _speed(all60, 3600),
            "dead_after_sec": dead_after, "stall_after_sec": stall_after, "visible_hours": WORKER_VISIBLE_HOURS,
            "server_time": now}


def _sum_throughput(items: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not items:
        return None
    return {k: sum(i[k] for i in items) for k in ("batches", "audio_sec", "busy_sec", "utt_ok", "utt_fail")}


def merge_daemons(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """소스별 작업자 화면을 하나로 (노드 이름이 겹치면 GPU 목록을 합친다)."""
    if len(parts) == 1:
        return parts[0]
    nodes: dict[str, dict[str, Any]] = {}
    totals: dict[str, int] = {}
    audio10 = audio60 = 0.0
    for p in parts:
        for k, v in p["totals"].items():
            totals[k] = totals.get(k, 0) + v
        audio10 += p["w10"]["audio_h"]
        audio60 += p["w60"]["audio_h"]
        for n in p["nodes"]:
            cur = nodes.setdefault(n["node"], {"node": n["node"], "infra_ids": [], "gpus": []})
            cur["infra_ids"] = sorted(set(cur["infra_ids"]) | set(n["infra_ids"]))
            cur["gpus"].extend(n["gpus"])
    base = parts[0]
    return {"nodes": [nodes[k] for k in sorted(nodes)], "totals": totals,
            "w10": {"audio_h": audio10, "wall_x": audio10 * 3600 / 600, "speed_x": None, "batches": 0, "fail_rate": None},
            "w60": {"audio_h": audio60, "wall_x": audio60 * 3600 / 3600, "speed_x": None, "batches": 0, "fail_rate": None},
            "dead_after_sec": base["dead_after_sec"], "stall_after_sec": base["stall_after_sec"],
            "visible_hours": base["visible_hours"], "server_time": max(p["server_time"] for p in parts)}


# ---------------------------------------------------------------- 마감 추적 (R12)


def deadline_facts(m: MonitorDb) -> dict[str, Any]:
    """현재 속도(최근 24시간·최근 7일)와 구간별 합성량, 첫 합성일 — 집계 테이블만(utterances 는 읽지 않는다).

    first_synth_day = agg_daily 에서 synth_sec > 0 인 가장 이른 날(ISO 문자열, 없으면 None — 정리 직후·정식 시작 전). deadline 계산과 같은 캐시 주기로 다시 읽는다
    (따로 오래 캐시하지 않는다 — 시운전 기록을 지워 첫 합성일이 바뀌면 다음 갱신에 새 값).
    """
    ic, ip = m.infra_clause()
    now = m.now()
    first_synth = m.rows(f"SELECT MIN(day) AS d FROM agg_daily WHERE synth_sec > 0{ic}", ip)[0]["d"]
    win_start = (now - timedelta(hours=23)).replace(minute=0, second=0, microsecond=0)
    r = m.rows("SELECT SUM(audio_sec) AS s, MIN(hour) AS first_hour FROM agg_worker_hourly"
               f" WHERE role='synth' AND hour >= %s{ic}", [win_start] + ip)[0]
    sec24 = _f(r["s"])
    first = r["first_hour"] or now
    hours24 = max((now - max(first, win_start)).total_seconds() / 3600.0, 0.0)
    drows = daily_rows(m, 8)
    today = now.date()
    full = [x for x in drows if date.fromisoformat(x["day"]) < today
            and date.fromisoformat(x["day"]) >= today - timedelta(days=7)]
    d7_sec = sum(x["synth_sec"] for x in full)
    days_span = 0
    if full and d7_sec > 0:
        first_day = min(date.fromisoformat(x["day"]) for x in full if x["synth_sec"] > 0)
        days_span = max((today - first_day).days, 1)
    per_bin = m.rows("SELECT bin_id, SUM(synth_sec) AS synth_sec, SUM(pass_sec) AS pass_sec,"
                     f" SUM(cheap_pass_unqc_sec) AS cheap_sec FROM agg_speaker_bin WHERE 1=1{ic} GROUP BY bin_id", ip)
    spk = m.rows("SELECT COUNT(*) AS n, MIN(t.s) AS lo, MAX(t.s) AS hi, AVG(t.s) AS mean FROM"
                 " (SELECT sp.speaker_id, COALESCE(SUM(a.synth_sec), 0) AS s FROM speakers sp"
                 " LEFT JOIN agg_speaker_bin a ON a.speaker_id=sp.speaker_id"
                 f" WHERE sp.active=1{m.infra_clause('sp.infra_id')[0]} GROUP BY sp.speaker_id) t", ip)[0]
    return {"sec24": sec24, "hours24": hours24, "d7_sec": d7_sec, "d7_days": days_span, "server_time": now,
            "first_synth_day": str(first_synth) if first_synth else None,
            "bin_sec": {int(b["bin_id"]): _f(b["synth_sec"]) for b in per_bin},
            "spk": {"n": int(spk["n"] or 0), "lo": _f(spk["lo"]), "hi": _f(spk["hi"]), "mean": _f(spk["mean"])}}


def merge_deadline_facts(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """소스 합산 — 속도는 더하고(두 곳이 같은 시간에 만든다), 관측 시간은 가장 긴 쪽."""
    bin_sec: dict[int, float] = {}
    for p in parts:
        for k, v in p["bin_sec"].items():
            bin_sec[k] = bin_sec.get(k, 0.0) + v
    return {
        "rate24_sec_per_h": sum(p["sec24"] / p["hours24"] for p in parts if p["hours24"] > 0),
        "hours24": max(p["hours24"] for p in parts),
        "rate7_sec_per_day": sum(p["d7_sec"] / p["d7_days"] for p in parts if p["d7_days"] > 0),
        "d7_days": max(p["d7_days"] for p in parts), "bin_sec": bin_sec,
        "spk": _merge_spk([p.get("spk") or {"n": 0, "lo": 0.0, "hi": 0.0, "mean": 0.0} for p in parts]),
        "server_time": max(p["server_time"] for p in parts),
        "first_synth_day": min((p["first_synth_day"] for p in parts if p.get("first_synth_day")), default=None),    # 소스 중 가장 이른 날
    }


def _merge_spk(parts: list[dict[str, float]]) -> dict[str, float]:
    """소스별 화자 적립 시간 요약(n·최소·최대·평균 초)을 합친다 — 화자는 소스를 가로질러 겹치지 않는다고 본다."""
    live = [p for p in parts if p["n"] > 0]
    if not live:
        return {"n": 0, "lo": 0.0, "hi": 0.0, "mean": 0.0}
    n = sum(p["n"] for p in live)
    return {"n": n, "lo": min(p["lo"] for p in live), "hi": max(p["hi"] for p in live),
            "mean": sum(p["mean"] * p["n"] for p in live) / n}


def _eta(now: datetime, remaining_h: float, rate_h_per_day: float | None) -> datetime | None:
    if remaining_h <= 0:
        return now
    if not rate_h_per_day or rate_h_per_day <= 0:
        return None
    days = remaining_h / rate_h_per_day
    if days > 365 * 50:  # datetime 범위·의미 없는 값 방지
        return None
    return now + timedelta(days=days)


def deadline_view(df: dict[str, Any], snap: dict[str, Any], target_h: float, deadline: str | None,
                  bins: list[dict[str, Any]], speaker_quota_h: float | None = None, start_date: str | None = None) -> dict[str, Any]:
    '마감 계산 (R12): 예상 도달일·필요 속도·현재 속도 비교.'
    now: datetime = df["server_time"]
    synth_h = snap["synth_h"]
    remaining = max(target_h - synth_h, 0.0)
    cur_day = df["rate24_sec_per_h"] * 24.0 / 3600.0
    cur_day_7 = df["rate7_sec_per_day"] / 3600.0 if df["d7_days"] else None
    dl = date.fromisoformat(deadline) if deadline else None
    days_left = (dl - now.date()).days if dl else None
    required = None
    if dl is not None:
        required = 0.0 if remaining <= 0 else (remaining / days_left if days_left and days_left > 0 else None)
    eta = _eta(now, remaining, cur_day)
    eta7 = _eta(now, remaining, cur_day_7)
    start, start_basis = None, None
    if start_date:
        try:
            start, start_basis = date.fromisoformat(str(start_date)), "config"
        except ValueError:                                  # 설정이 날짜가 아니면 없는 것으로 보고 첫 합성일로
            start = None
    if start is None and df.get("first_synth_day"):
        start, start_basis = date.fromisoformat(df["first_synth_day"]), "first_synth"
    days_elapsed = ((now.date() - start).days + 1) if start is not None and start <= now.date() else None
    credit_h, yield_ = snap["credit_h"], None
    eta_credit = None
    if credit_h > 0 and synth_h > 0:
        yield_ = credit_h / synth_h
        eta_credit = _eta(now, max(target_h - credit_h, 0.0), cur_day * yield_)
    if remaining <= 0:
        verdict = "done"
    elif cur_day <= 0:
        verdict = "no_rate"
    elif dl is None:
        verdict = "no_deadline"
    elif eta is None or eta.date() > dl:        # 속도가 너무 느려 50년 넘게 걸리는 경우(eta 없음)도 '늦음'
        verdict = "behind"
    else:
        verdict = "on_track"
    tot_bin = sum(df["bin_sec"].values())
    per_bin = []
    for b in bins:   # 길이 구간은 기록용 표시 — 분포만 보여 주고 목표선은 없다(R14 철회)
        h = df["bin_sec"].get(b["id"], 0.0) / 3600.0
        per_bin.append({"bin": b["id"], "lo_sec": b["lo_sec"], "hi_sec": b["hi_sec"], "synth_h": h,
                        "share": (df["bin_sec"].get(b["id"], 0.0) / tot_bin) if tot_bin > 0 else None})
    sp = df.get("spk") or {"n": 0, "lo": 0.0, "hi": 0.0, "mean": 0.0}
    spread_h = (sp["hi"] - sp["lo"]) / 3600.0
    speaker_spread = {
        "n": sp["n"], "min_h": sp["lo"] / 3600.0, "max_h": sp["hi"] / 3600.0, "mean_h": sp["mean"] / 3600.0,
        "spread_h": spread_h, "quota_h": speaker_quota_h,
        "limit_h": (0.10 * speaker_quota_h) if speaker_quota_h else None,   # KPI-SYS-11: 최대−최소 ≤ 0.10 × 화자 목표
        "within_limit": (spread_h <= 0.10 * speaker_quota_h) if speaker_quota_h and sp["n"] else None,
    }
    return {
        "target_h": target_h, "synth_h": synth_h, "remaining_h": remaining,
        "deadline": deadline, "days_left": days_left, "today": now.date().isoformat(),
        "rate_h_per_day": cur_day, "rate_basis_h": df["hours24"],
        "rate7_h_per_day": cur_day_7, "rate7_days": df["d7_days"],
        "required_h_per_day": required,
        "rate_vs_required": (cur_day / required) if required else None,
        "eta_date": eta.date().isoformat() if eta else None,
        "eta7_date": eta7.date().isoformat() if eta7 else None,
        "eta_vs_deadline_days": ((eta.date() - dl).days if eta and dl else None),
        "eta_days_left": ((eta.date() - now.date()).days if eta else None),
        "start_date": start.isoformat() if start is not None else None, "start_date_basis": start_basis, "days_elapsed": days_elapsed,
        "credit_h": credit_h, "yield": yield_, "eta_credit_date": eta_credit.date().isoformat() if eta_credit else None,
        "verdict": verdict, "per_bin": per_bin, "speaker_spread": speaker_spread,
    }


# ---------------------------------------------------------------- 화자 (R16)


SPEAKER_BASE_COLS = ("speaker_id", "infra_id", "ref_text", "ref_duration_sec", "active", "created_at")
SPEAKER_EXTRA_COLS = ("platform", "gender_est", "phone_like", "dnsmos_ovrl", "select_batch")   # 스키마 v2 에서 추가된 열
_COLS_TTL_SEC = 60.0


def speaker_columns(m: MonitorDb) -> set[str]:
    """speakers 테이블의 열 이름 (60초 캐시). DB 구조가 이전 판인지 가려내는 데 쓴다."""
    hit = m._cache.get("spk_cols")
    if hit and time.monotonic() - hit[0] < _COLS_TTL_SEC:
        return hit[1]
    cols = {str(r["Field"]) for r in m.rows("SHOW COLUMNS FROM speakers")}
    m._cache["spk_cols"] = (time.monotonic(), cols)
    return cols


def speakers_facts(m: MonitorDb, bins: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """등록 화자 전체 + 화자별 누적 합성 시간·구간별 시간 (speakers ⨝ agg_speaker_bin, 화자 수만큼의 행).

    ⚠️ 참조 음성 BLOB(`ref_audio_blob`, 화자당 ≈0.5 MB)은 목록에서 읽지 않는다 — 5,000명이면 2.5 GB 라서,
    재생할 때 한 명씩 `ref_audio_of` 로만 읽는다. DB 구조가 이전 판(v1)이면 없는 열(출처·성별·전화음 …)은 빈 값으로 둔다.
    """
    ic, ip = m.infra_clause()
    cols = speaker_columns(m)
    sel = [c for c in SPEAKER_BASE_COLS + SPEAKER_EXTRA_COLS if c in cols]
    legacy = "ref_audio_blob" not in cols
    sp = m.rows(f"SELECT {', '.join(sel)} FROM speakers WHERE 1=1{ic} ORDER BY speaker_id", ip)
    agg = m.rows(f"SELECT speaker_id, bin_id, synth_sec, synth_utts, planned_sec FROM agg_speaker_bin WHERE 1=1{ic}", ip)
    by_spk: dict[str, dict[int, tuple[float, int]]] = {}
    planned: dict[str, float] = {}
    for a in agg:
        by_spk.setdefault(a["speaker_id"], {})[int(a["bin_id"])] = (_f(a["synth_sec"]), int(a["synth_utts"]))
        planned[a["speaker_id"]] = planned.get(a["speaker_id"], 0.0) + _f(a["planned_sec"])
    out = []
    bin_ids = [b["id"] for b in bins]
    for s in sp:
        per = by_spk.get(s["speaker_id"], {})
        total = sum(v[0] for v in per.values())
        pl = s.get("phone_like")
        out.append({
            "speaker_id": s["speaker_id"], "infra_id": s["infra_id"], "source": m.name,
            "ref_text": s["ref_text"] or "", "ref_duration_sec": s["ref_duration_sec"], "active": bool(s["active"]),
            "created_at": s["created_at"], "platform": s.get("platform") or "", "gender": s.get("gender_est") or "",
            "phone_like": None if pl is None else bool(pl), "dnsmos": s.get("dnsmos_ovrl"),
            "select_batch": s.get("select_batch") or "", "legacy_schema": legacy,
            "synth_h": total / 3600.0, "utt_ok": sum(v[1] for v in per.values()),
            "planned_h": planned.get(s["speaker_id"], 0.0) / 3600.0,
            "bin_h": {str(b): per.get(b, (0.0, 0))[0] / 3600.0 for b in bin_ids},
            "bin_ratio": {str(b): (per.get(b, (0.0, 0))[0] / total if total > 0 else 0.0) for b in bin_ids},
        })
    return out


@dataclass
class RefAudio:
    """참조 음성 한 명분: blob 이 있으면 DB 의 바이트, 없으면(이전 판 DB) 파일 경로."""

    blob: bytes | None
    fmt: str
    path: str | None


def ref_audio_of(m: MonitorDb, speaker_id: str) -> RefAudio | None:
    """DB 에 등록된 화자 한 명의 참조 음성. 요청 경로가 아니라 PK(화자 ID)로만 읽는다.

    BLOB 은 sha256 을 검증한다(작업자와 같은 `blob_check.verified_ref_audio`). Raises: SpeakerAudioError(빈 BLOB·sha256 불일치).
    """
    ic, ip = m.infra_clause()
    if "ref_audio_blob" in speaker_columns(m):
        r = m.rows(f"SELECT ref_audio_blob, ref_audio_sha256, ref_audio_format FROM speakers WHERE speaker_id=%s{ic}",
                   [speaker_id] + ip)
        if not r or r[0]["ref_audio_blob"] is None:
            return None
        data, _ = verified_ref_audio(speaker_id, r[0]["ref_audio_blob"], r[0]["ref_audio_sha256"])   # 작업자와 같은 검증(MON-02)
        return RefAudio(data, r[0]["ref_audio_format"] or "flac", None)
    r = m.rows(f"SELECT ref_audio_path FROM speakers WHERE speaker_id=%s{ic}", [speaker_id] + ip)
    return RefAudio(None, "flac", r[0]["ref_audio_path"]) if r and r[0]["ref_audio_path"] else None


def filter_speakers(rows: list[dict[str, Any]], q: str = "", active: str = "", sort: str = "synth_desc",
                    platform: str = "", gender: str = "", phone_like: str = "") -> list[dict[str, Any]]:
    """검색어(ID·참조 문장 부분일치)·활성 여부('1'/'0')·출처·성별·전화음 여부('1'/'0')로 거르고 정렬한다."""
    ql = q.strip().lower()
    out = [r for r in rows
           if (active not in ("1", "0") or r["active"] == (active == "1"))
           and (not platform or r.get("platform") == platform) and (not gender or r.get("gender") == gender)
           and (phone_like not in ("1", "0") or r.get("phone_like") == (phone_like == "1"))
           and (not ql or ql in r["speaker_id"].lower() or ql in r["ref_text"].lower())]
    keys = {
        "synth_desc": (lambda r: -r["synth_h"]), "synth_asc": (lambda r: r["synth_h"]),
        "id": (lambda r: r["speaker_id"]), "newest": (lambda r: str(r["created_at"])),
    }
    out.sort(key=keys.get(sort, keys["synth_desc"]), reverse=(sort == "newest"))
    return out


# ---------------------------------------------------------------- Speaker 현황 (요약 통계)

STAT_COLS = ("speaker_id", "platform", "gender_est", "phone_like", "dnsmos_ovrl", "ref_duration_sec", "meta")   # BLOB·참조 문장은 읽지 않는다. meta 는 통째로 읽지 않고 age_bucket 키 하나만 SQL 로 뽑는다
AGE_META_SQL = "JSON_UNQUOTE(JSON_EXTRACT(meta, '$.age_bucket')) AS age_bucket"       # speakers.meta(JSON, 크다)에서 나이 칸 키 하나만 — 화자 전수 SELECT 에서 meta 전체를 읽지 않는다
AGE_BUCKETS = ("어린이", "10대", "20대", "30대", "40대", "50대", "60대 이상", "모름")      # 나이 칸 8개(어린이 = 10세 이하), 모름이 맨 끝. 8개 밖의 값·키 없음·NULL·meta 열 없음은 전부 모름 — 확인 못 하면 억지로 칸에 넣지 않는다
# 나이 분포를 보일 때는 모름 비율을 반드시 함께 보인다(모름이 대다수면 분포만 보이는 것은 오해를 부른다).


def age_bucket(row: dict[str, Any]) -> str:
    """화자 행의 나이 칸(AGE_BUCKETS 중 하나) — 읽는 곳은 여기 한 곳. 키가 없거나 NULL 이거나 8개 밖의 값이면 「모름」."""
    v = row.get("age_bucket")
    return v if v in AGE_BUCKETS else "모름"

DNSMOS_BINS = [(1.0 + 0.25 * i, 1.0 + 0.25 * (i + 1)) for i in range(16)]       # 1~5 점, 0.25 점 간격(범위 밖 값은 양 끝 막대에 넣는다)
REF_SEC_BINS = [(float(i), float(i + 1)) for i in range(15)]                    # 0~15 초, 1 초 간격(15 초 이상은 마지막 막대)


PLATFORM_CHIPS = ("youtube", "podcast", "radio", "nia")     # 고정 출처 칩(화면 순서·색). DB 에 있는 그 밖의 platform 값은 platform_counts 가 추가 칩(중립 색)으로 늘린다 — 값 목록·화자 수를 고정하지 않는다
PLATFORM_ALIASES = {"yt": "youtube"}                         # 소문자·앞뒤 공백 제거 뒤 적용되는 별칭
NIA_PREFIX = "nia_"                                          # 이 접두사로 시작하는 platform 값(nia_539 · nia_96 …)은 nia 칩 하나에 묶는다 — 출처 이름 규칙은 여기 한 곳(값 이름이 확정되면 바뀔 수 있다)
PLATFORM_TOKEN_RE = re.compile(r"[a-z0-9_.-]{1,40}")         # platform 인자로 받는 이름 모양(정규화 뒤)
SPEAKER_FAIL_TOP = 10


def gender_key(g: Any) -> str:
    """'M'·'F' 외(없음·U·그 밖의 값)는 모름('U')."""
    return g if g in ("M", "F") else "U"


def norm_platform(p: Any) -> str:
    """DB platform 값 → 칩 이름: 소문자·공백 제거 + 별칭(yt→youtube) + NIA_PREFIX 로 시작하면 nia. 비면 빈 문자열."""
    s = PLATFORM_ALIASES.get(str(p or "").strip().lower(), str(p or "").strip().lower())
    return "nia" if s.startswith(NIA_PREFIX) else s


def platform_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    """칩별 화자 수(DB 값 기준): 고정 칩(PLATFORM_CHIPS — 0명이어도 항상) 뒤에 DB 에 실제로 있는 그 밖의 값을 많은 순으로 추가한다. 순서가 곧 칩 순서다(빈 값 = 미상은 칩이 아니다)."""
    out = {c: 0 for c in PLATFORM_CHIPS}
    extra: dict[str, int] = {}
    for r in rows:
        k = norm_platform(r["platform"])
        if not k:
            continue
        if k in out:
            out[k] += 1
        else:
            extra[k] = extra.get(k, 0) + 1
    out.update(dict(sorted(extra.items(), key=lambda kv: (-kv[1], kv[0]))))
    return out


def speaker_fail_facts(m: MonitorDb, ok_utts: dict[str, int]) -> dict[str, Any]:
    """(현재 화면·API 에서 쓰지 않음 — 들어보기 화자 세부 통계에서 재사용할 수 있게 남겨 둔 함수. ok_utts = {화자: agg_speaker_bin.synth_utts 합} 은 부르는 쪽이 만든다.)
    화자별 실패 사실: utt_failures 가벼운 열(+speaker_id)을 기존 monitor_failures.read_light(같은 분류 규칙)로 읽어 센다 — utterances 는 읽지 않는다.

    처음 실패(first) = 재시도 사슬의 첫 행(다른 행의 retry_utt_id 가 아닌 행) — 나중에 재시도로 성공해도 센다. 해결 안 됨(open) = monitor_failures.is_open(기존 정의 그대로).
    ok = 그 화자의 성공 발화 수(agg_speaker_bin.synth_utts 합). 표나 speaker_id 열이 없으면 has_table=False.
    """
    from lib import monitor_failures as mf
    try:
        d = mf.read_light(m, extra=("speaker_id",))
    except pymysql.MySQLError:
        d = None
    if d is None or "speaker_id" not in d["cols"]:
        return {"has_table": False, "speakers": [], "ok_total": 0, "truncated": False}
    light = d["light"]
    later = {int(r["retry_utt_id"]) for r in light if r.get("retry_utt_id") is not None}
    per: dict[str, dict[str, Any]] = {}
    for r in light:
        sid = r.get("speaker_id")
        if sid is None:
            continue
        p = per.setdefault(sid, {"speaker_id": sid, "first": 0, "open": 0, "kinds": {}})
        if int(r["utt_id"]) not in later:
            p["first"] += 1
            p["kinds"][r["error_kind"]] = p["kinds"].get(r["error_kind"], 0) + 1
        if mf.is_open(r):
            p["open"] += 1
    for sid, p in per.items():
        p["ok"] = ok_utts.get(sid, 0)
    return {"has_table": True, "speakers": list(per.values()), "ok_total": sum(ok_utts.values()), "truncated": bool(d["truncated"])}


def speaker_stats_facts(m: MonitorDb) -> dict[str, Any]:
    """{"rows": 화자 한 명당 작은 행 하나, "cols": 이 DB 에 있는 열, "bin_sec": {구간 id: 전체 화자 합성 초}}. speakers 표(BLOB 제외 열만) + agg_speaker_bin 의 화자별 합성 시간 합.
    utterances 는 읽지 않는다. DB 구조가 이전 판이라 없는 열(출처·성별·전화음·음질)은 빈 값(None)으로 둔다.
    """
    ic, ip = m.infra_clause()
    cols = speaker_columns(m)
    sel = [c for c in STAT_COLS if c in cols]
    sp = m.rows(f"SELECT {', '.join(AGE_META_SQL if c == 'meta' else c for c in sel)} FROM speakers WHERE 1=1{ic}", ip)
    agg = m.rows(f"SELECT speaker_id, SUM(synth_sec) AS s FROM agg_speaker_bin WHERE 1=1{ic} GROUP BY speaker_id", ip)
    sec = {a["speaker_id"]: _f(a["s"]) for a in agg}
    by_bin = m.rows(f"SELECT bin_id, SUM(synth_sec) AS s FROM agg_speaker_bin WHERE 1=1{ic} GROUP BY bin_id", ip)     # 길이 구간별 합(구간 수만큼의 행)
    out = []
    for s in sp:
        pl = s.get("phone_like")
        out.append({"platform": s.get("platform") or "", "gender": s.get("gender_est") or "",
                    "phone_like": None if pl is None else bool(pl), "dnsmos": _num(s.get("dnsmos_ovrl")),
                    "ref_sec": _num(s.get("ref_duration_sec")), "synth_h": sec.get(s["speaker_id"], 0.0) / 3600.0,
                    "age_bucket": s.get("age_bucket"), "speaker_id": s["speaker_id"], "source": m.name})
    return {"rows": out, "cols": sel, "bin_sec": {int(b["bin_id"]): _f(b["s"]) for b in by_bin}}


def _median(xs: list[float]) -> float:
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def _nice_step(top: float, parts: int = 10) -> float:
    """0 ~ top 을 대략 parts 칸으로 나누는 보기 좋은 칸 너비(1·2·5 × 10^k)."""
    raw = top / parts
    base = 10 ** math.floor(math.log10(raw))
    return next(base * k for k in (1, 2, 5, 10) if base * k >= raw)


def _dist(vals: list[float], bins: list[tuple[float, float]] | None, n_all: int) -> dict[str, Any]:
    """값 목록 → 개수·값 없음·최소·중간·최대 + 구간 막대. bins=None 이면 최소~최대를 보기 좋은 너비(1·2·5×10^k)의 칸으로 나눈다(화자당 합성 시간처럼 범위가 바뀌는 값).
    고정 구간이면 첫 구간 아래·마지막 구간 위 값은 양 끝 막대에 넣는다(값이 사라지지 않는다)."""
    n = len(vals)
    out: dict[str, Any] = {"n": n, "missing": n_all - n, "min": None, "median": None, "max": None, "bins": []}
    if not vals:
        return out
    out.update(min=min(vals), median=_median(vals), max=max(vals))
    if bins is None:
        lo_v, hi_v = min(vals), max(vals)
        step = _nice_step(hi_v - lo_v) if hi_v > lo_v else (_nice_step(hi_v) if hi_v > 0 else 1.0)
        start = math.floor(round(lo_v / step, 9)) * step               # 최소값이 첫 칸 안에, 최대값이 마지막 칸 안에 들어오게(값이 몰려 있어도 보이도록 0 부터 시작하지 않는다)
        bins = [(start + i * step, start + (i + 1) * step) for i in range(math.floor(round((hi_v - start) / step, 9)) + 1)]
    counts = [0] * len(bins)
    for v in vals:
        idx = next((i for i, (lo, hi) in enumerate(bins) if lo <= v < hi), len(bins) - 1 if v >= bins[-1][1] else 0)
        counts[idx] += 1
    out["bins"] = [{"lo": lo, "hi": hi, "n": c} for (lo, hi), c in zip(bins, counts, strict=True)]
    return out


def length_bin_share(parts: list[dict[str, Any]], bins: list[dict[str, Any]] | None) -> dict[str, Any]:
    """(현재 화면·API 에서 쓰지 않음 — 들어보기/상태 탭에서 재사용할 수 있게 남겨 둔 함수. facts 의 bin_sec 도 같은 이유로 계속 채운다.)
    전체 화자 합산 길이 구간별 합성 시간과 비율(분포만 — 목표·목표 비율 없음, R14 철회). bins = `_bins_of` 모양(마지막이 「범위 밖」).
    구간 표에 없는 id 는 「범위 밖」 으로 합쳐 비율 합이 100% 가 되게 한다. 「범위 밖」 은 값이 있을 때만 싣는다."""
    bins = bins or []
    over = next((b["id"] for b in bins if b.get("out_of_range")), None)
    acc = {b["id"]: 0.0 for b in bins}
    for p in parts:
        for k, v in p.get("bin_sec", {}).items():
            if k in acc:
                acc[k] += v
            elif over is not None:
                acc[over] += v
    total = sum(acc.values())
    items = [{"bin": b["id"], "lo_sec": b["lo_sec"], "hi_sec": b["hi_sec"], "out_of_range": bool(b.get("out_of_range")),
              "hours": acc[b["id"]] / 3600.0, "share": (acc[b["id"]] / total) if total > 0 else 0.0}
             for b in bins if not b.get("out_of_range") or acc[b["id"]] > 0]
    return {"total_h": total / 3600.0, "bins": items}


def speaker_fail_view(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """(현재 쓰지 않음 — 위 speaker_fail_facts 와 짝으로 남겨 둔 함수.) 화자별 실패 화면 값(출처 필터와 무관 — 전체 화자 기준): 처음 실패 합·그중 해결 안 됨·비율 + 처음 실패 많은 화자 상위 SPEAKER_FAIL_TOP.
    실패율 = 처음 실패 ÷ (성공 발화 수 + 처음 실패). 주요 실패 분류 = 처음 실패의 분류 최다 2개."""
    fps = [p["fail"] for p in parts if p.get("fail") and p["fail"]["has_table"]]
    if not fps:
        return {"has_table": False, "first_total": 0, "open_total": 0, "open_share": None, "rate": None, "n_speakers": 0, "top": [], "truncated": False}
    sp = [s for f in fps for s in f["speakers"]]
    first, open_, ok = sum(s["first"] for s in sp), sum(s["open"] for s in sp), sum(f["ok_total"] for f in fps)
    rows = [{"speaker_id": s["speaker_id"], "first": s["first"], "open": s["open"], "ok": s["ok"], "rate": s["first"] / (s["ok"] + s["first"]),
             "kinds": [{"kind": k, "n": n} for k, n in sorted(s["kinds"].items(), key=lambda kv: (-kv[1], kv[0]))[:2]]}
            for s in sp if s["first"] > 0]
    rows.sort(key=lambda r: (-r["first"], -r["rate"], r["speaker_id"]))
    return {"has_table": True, "first_total": first, "open_total": open_, "open_share": (open_ / first) if first else None,
            "rate": (first / (ok + first)) if ok + first > 0 else None, "n_speakers": len(rows), "top": rows[:SPEAKER_FAIL_TOP],
            "truncated": any(f["truncated"] for f in fps)}


def speaker_stats_view(parts: list[dict[str, Any]], platforms: list[str] | tuple[str, ...] | None = None) -> dict[str, Any]:
    """화자 요약 통계 화면 값(소스별 speaker_stats_facts 를 합친다). 화자 수·분포가 바뀌어도(구간은 고정 또는 최대값 기준 자동) 같은 모양으로 나온다.

    gender 는 분류기 추정치(한국어 정확도 미확인) — 'M'·'F' 외(없음·U)는 모름. platform 이 비면 '(미상)'.
    """
    rows = [r for p in parts for r in p["rows"]]            # 등록된 화자 전체(활성 여부로 거르지 않는다)
    n = len(rows)
    sel = set(platforms or ())                               # 출처 필터(칩 이름, 합집합) — 품질 3개 통계(음질·참조 음성 길이·전화음)만 거른다. 비면 전체
    qrows = [r for r in rows if norm_platform(r["platform"]) in sel] if sel else rows
    nq = len(qrows)
    counts = platform_counts(rows)
    gender = {"M": 0, "F": 0, "U": 0}
    for r in qrows:                                          # 맨 위 박스(화자 수·성별·나이)도 출처 선택을 따른다 — 칩별 화자 수(platform_counts)만 전체 기준
        gender[gender_key(r["gender"])] += 1
    ages = {b: 0 for b in AGE_BUCKETS}
    for r in qrows:
        ages[age_bucket(r)] += 1
    n_label = sum(1 for r in qrows if norm_platform(r["platform"]) == "nia")       # NIA(nia_ 접두 출처)의 성별은 사람이 붙인 라벨, 그 밖은 분류기 추정 — 화면이 제목·범례를 가른다
    pl = [r["phone_like"] for r in qrows]
    have = set.intersection(*(set(p["cols"]) for p in parts)) if parts else set()
    return {
        "total": nq, "all": n,
        "gender": gender, "gender_src": {"label": n_label, "est": nq - n_label},
        "age": [{"bucket": b, "n": ages[b]} for b in AGE_BUCKETS],
        "dnsmos": _dist([r["dnsmos"] for r in qrows if r["dnsmos"] is not None], DNSMOS_BINS, nq),
        "ref_sec": _dist([r["ref_sec"] for r in qrows if r["ref_sec"] is not None], REF_SEC_BINS, nq),
        "phone": {"yes": sum(1 for x in pl if x is True), "no": sum(1 for x in pl if x is False),
                  "unknown": sum(1 for x in pl if x is None)},
        "synth_h": _dist([r["synth_h"] for r in rows], None, n),
        "missing_cols": [c for c in STAT_COLS if c not in have],
        "platform_counts": counts, "filter": {"platforms": [c for c in counts if c in sel] + sorted(x for x in sel if x not in counts), "n": nq},
    }


# ---------------------------------------------------------------- 들어보기 개편: 화자 목록·세부·문장 쪽 나누기

LISTEN_SORTS = ("dnsmos_desc", "dnsmos_asc", "ref_desc", "ref_asc")      # 품질 정렬(한 번에 하나) — 기본(빈 값) = 화자 ID 순
LISTEN_SPEAKER_MAX_LIMIT = 50
UTT_PAGE_MAX = 100                                                          # 한 쪽 문장 수 상한
UTT_OFFSET_MAX = 200_000                                                    # offset 상한(화자 한 명의 문장은 수만 개 규모)
_SORT_FIELD = {"dnsmos_desc": ("dnsmos", True), "dnsmos_asc": ("dnsmos", False), "ref_desc": ("ref_sec", True), "ref_asc": ("ref_sec", False)}


REF_TEXT_MAX = 200                                                          # 화자 목록 행의 참조 문장 길이 상한(넘으면 잘렸다고 표시)


def listen_row_extras(m: MonitorDb, speaker_ids: list[str]) -> dict[str, dict[str, Any]]:
    """목록 한 쪽(≤50명)의 행마다 붙는 값: 참조 문장(PK 점조회 `speaker_id IN (…)`, 200자까지) + 집계표의 (화자, 구간) 합성 초(PK 앞 열 조회).
    화자 전수 SELECT(speaker_stats_facts)에는 참조 문장을 넣지 않는다 — 이 함수가 한 쪽 화자만큼만 읽는다. BLOB·utterances 는 읽지 않는다."""
    ids = list(dict.fromkeys(speaker_ids))
    if not ids:
        return {}
    if len(ids) > LISTEN_SPEAKER_MAX_LIMIT:
        raise ValueError(f"한 번에 {LISTEN_SPEAKER_MAX_LIMIT}명까지: {len(ids)}명")
    ic, ip = m.infra_clause()
    marks = ",".join(["%s"] * len(ids))
    rt = m.rows(f"SELECT speaker_id, LEFT(ref_text, {REF_TEXT_MAX + 1}) AS t FROM speakers WHERE speaker_id IN ({marks}){ic}", ids + list(ip))
    ag = m.rows(f"SELECT speaker_id, bin_id, synth_sec FROM agg_speaker_bin WHERE speaker_id IN ({marks}){ic}", ids + list(ip))
    out: dict[str, dict[str, Any]] = {i: {"ref_text": "", "ref_cut": False, "bin_sec": {}} for i in ids}
    for r in rt:
        t = r["t"] or ""
        out[r["speaker_id"]]["ref_text"], out[r["speaker_id"]]["ref_cut"] = t[:REF_TEXT_MAX], len(t) > REF_TEXT_MAX
    for a in ag:
        d = out[a["speaker_id"]]["bin_sec"]
        d[int(a["bin_id"])] = d.get(int(a["bin_id"]), 0.0) + _f(a["synth_sec"])
    return out


def bin_hours(bin_sec: dict[int, float], bins: list[dict[str, Any]]) -> list[float]:
    """구간 표(`_bins_of` 모양, 마지막이 「범위 밖」)와 같은 순서·길이의 구간별 합성 시간(시간). 표에 없는 구간 id 는 「범위 밖」 에 합친다."""
    over = next((b["id"] for b in bins if b.get("out_of_range")), None)
    acc = {b["id"]: 0.0 for b in bins}
    for k, v in bin_sec.items():
        if k in acc:
            acc[k] += v
        elif over is not None:
            acc[over] += v
    return [acc[b["id"]] / 3600.0 for b in bins]


def filter_listen_speakers(rows: list[dict[str, Any]], platform: str = "", gender: str = "", sort: str = "", phone: bool = False, age: str = "") -> list[dict[str, Any]]:
    """화자 선정: 출처 칩(하나) · 성별(M·F·U 하나) · 나이 칸(하나, age_bucket) · 전화음만 · 품질 정렬(값이 없는 화자는 항상 뒤, 같은 값은 화자 ID 순). 정렬이 없으면 화자 ID 순."""
    out = [r for r in rows if (not platform or norm_platform(r["platform"]) == platform) and (not gender or gender_key(r["gender"]) == gender)
           and (not age or age_bucket(r) == age) and (not phone or r["phone_like"] is True)]
    out.sort(key=lambda r: r["speaker_id"])
    if sort in _SORT_FIELD:
        field, desc = _SORT_FIELD[sort]
        have = [r for r in out if r[field] is not None]
        have.sort(key=lambda r: r[field], reverse=desc)               # 안정 정렬 — 같은 값은 위의 화자 ID 순을 유지
        out = have + [r for r in out if r[field] is None]
    return out


def speaker_batches(m: MonitorDb, speaker: str) -> list[dict[str, Any]]:
    """한 화자의 합성이 끝난 작업 묶음(batches.idx_speaker_bin 으로 찾는다 — 화자당 약 1,000행). utterances 는 읽지 않는다."""
    ic, ip = m.infra_clause()
    return m.rows("SELECT batch_id, first_utt_id, last_utt_id, n_ok, synth_done_at, node, gpu_index FROM batches"
                  f" WHERE synth_done_at IS NOT NULL AND n_ok > 0{ic} AND speaker_id=%s LIMIT 20000", list(ip) + [speaker])


def speaker_utterance_page(m: MonitorDb, speaker: str, mode: str, seed: str, offset: int, limit: int) -> tuple[list[dict[str, Any]], int]:
    """화자 한 명의 합성 문장 한 쪽(전체 순서의 offset 부터 limit 개)과 전체 문장 수(작업 묶음 n_ok 의 합).

    전체 순서: latest = 묶음을 합성 끝난 순(최신 먼저)으로, 묶음 안은 utt_id 큰 쪽 먼저 / random = seed 로 고정한 순열(묶음 순서와 묶음 안 순서를 같은 seed 로 섞음) —
    seed 가 같으면 쪽이 달라져도 순서가 같아 쪽 사이에 겹침이 없다. 각 묶음은 n_ok 칸을 차지하고(실제 행이 더 많으면 넘치는 행은 숨기고, 모자라면 그 칸은 빈다) 쪽은 칸 위치로
    정해지므로 n_ok 가 실제와 어긋나도 중복은 없다. 읽는 곳은 PK 범위(`utt_id BETWEEN`)뿐이고 한 쪽에 필요한 묶음(약 5개)만 읽는다.
    """
    bs = speaker_batches(m, speaker)
    total = sum(int(b["n_ok"]) for b in bs)
    if mode == "random":
        bs.sort(key=lambda b: b["batch_id"])
        random.Random(f"{speaker}|{seed}").shuffle(bs)
    else:
        bs.sort(key=lambda b: (b["synth_done_at"], b["batch_id"]), reverse=True)
    cols = UTT_COLS + (", pron" if bs and utterance_has_pron(m) else "")
    out: list[dict[str, Any]] = []
    pos, end = 0, offset + limit
    for b in bs:
        n = int(b["n_ok"])
        lo, hi = max(offset - pos, 0), min(end - pos, n)
        if lo < hi:
            rows = m.rows(f"SELECT {cols} FROM utterances WHERE utt_id BETWEEN %s AND %s AND status='synthesized'", [b["first_utt_id"], b["last_utt_id"]])
            rows.sort(key=lambda r: r["utt_id"], reverse=(mode != "random"))
            if mode == "random":
                random.Random(f"{speaker}|{seed}|{b['batch_id']}").shuffle(rows)
            for r in rows[:n][lo:hi]:
                r["synth_done_at"], r["node"], r["gpu_index"] = b["synth_done_at"], b["node"], b["gpu_index"]
                out.append(r)
        pos += n
        if pos >= end:
            break
    return out, total


def speaker_detail_facts(m: MonitorDb, speaker: str) -> dict[str, Any]:
    """선택한 화자의 세부 사실: 참조 문장(PK 점조회) + 집계표의 구간별 합성 초·발화 수. BLOB·utterances 는 읽지 않는다."""
    ic, ip = m.infra_clause()
    sp = m.rows(f"SELECT ref_text FROM speakers WHERE speaker_id=%s{ic}", [speaker] + ip)
    agg = m.rows(f"SELECT bin_id, synth_sec, synth_utts FROM agg_speaker_bin WHERE speaker_id=%s{ic}", [speaker] + ip)
    return {"ref_text": (sp[0]["ref_text"] or "") if sp else None, "bin_sec": {int(a["bin_id"]): _f(a["synth_sec"]) for a in agg},
            "synth_utts": sum(int(a["synth_utts"] or 0) for a in agg), "synth_h": sum(_f(a["synth_sec"]) for a in agg) / 3600.0}


def speaker_fail_all_facts(m: MonitorDb) -> dict[str, Any]:
    """전체 화자의 실패 사실(speaker_fail_facts) — 화자 세부가 60초 캐시해 두고 한 화자씩 꺼내 쓴다(utt_failures 를 매번 읽지 않도록)."""
    ic, ip = m.infra_clause()
    agg = m.rows(f"SELECT speaker_id, SUM(synth_utts) AS u FROM agg_speaker_bin WHERE 1=1{ic} GROUP BY speaker_id", ip)
    return speaker_fail_facts(m, {a["speaker_id"]: int(a["u"] or 0) for a in agg})


# ---------------------------------------------------------------- 들어보기 (R11)

UTT_COLS = ("utt_id, batch_id, seq, speaker_id, bin_id, text_id, text, type, n_syllables, est_sec, filepath,"
            " file_bytes, duration_sec, sample_rate, syl_per_sec, hit_token_limit, token_cap, n_tokens,"
            " lead_sil_ms, trail_sil_ms, mid_sil_ratio, max_mid_sil_ms, lufs, peak_dbfs, clip_ratio, cer, asr_text,"
            " spk_sim, synth_at")


def utterance_has_pron(m: MonitorDb) -> bool:
    """utterances 에 `pron`(v5, TTS 에 실제로 넣은 발음열) 열이 있는가 — information_schema 로 판정하고 60초 캐시한다(v4 DB 는 False).
    열 목록을 SELECT 에 더할지 가르는 데만 쓴다. 이 쿼리 문장에는 utterances 라는 이름이 없고(표 이름은 파라미터) 행을 읽지 않는다."""
    hit = m._cache.get("utt_pron")
    if hit and time.monotonic() - hit[0] < _COLS_TTL_SEC:
        return hit[1]
    has = bool(m.rows("SELECT COLUMN_NAME AS c FROM information_schema.COLUMNS WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME=%s"
                      " AND COLUMN_NAME='pron'", ("utterances",)))
    m._cache["utt_pron"] = (time.monotonic(), has)
    return has


def shown_pron(text: Any, pron: Any) -> str | None:
    """화면에 「읽은 말」로 보일 발음열: pron 이 NULL·빈 값이거나 text 와 같으면 None(숨김)."""
    return pron if pron and pron != text else None


def _num(v: Any) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) or math.isinf(x) else x


def listen_query(m: MonitorDb, speaker: str = "", bin_id: int | None = None, batch_id: int | None = None,
                 limit: int = 30, shuffle: bool = False, token_limit: bool = False,
                 filters: dict[str, float | None] | None = None) -> list[dict[str, Any]]:
    """최근 합성된 작업 묶음을 고른 뒤, 그 묶음의 발화를 PK 범위로만 읽는다.

    1) batches(idx_synth_done / idx_speaker_bin)에서 조건에 맞는 최근 묶음 ≤ 200 개 → 최신순 10개
       (shuffle 이면 그 200 개에서 무작위 10개)
    2) 묶음마다 `utterances WHERE utt_id BETWEEN 첫 AND 끝` (파티션 프루닝·PK 범위)
    filters: {"min_syl_per_sec": x, "max_cer": y …} — LISTEN_SCORE_FILTERS 의 min_/max_ 만 받는다.
    """
    limit = max(1, min(int(limit), 50))
    ic, ip = m.infra_clause()
    cond, params = "", list(ip)
    if speaker:
        cond += " AND speaker_id=%s"
        params.append(speaker)
    if batch_id is not None:
        cond += " AND batch_id=%s"
        params.append(int(batch_id))
    bs = m.rows("SELECT batch_id, speaker_id, bin_id, first_utt_id, last_utt_id, synth_done_at, node, gpu_index"
                f" FROM batches WHERE synth_done_at IS NOT NULL AND n_ok > 0{ic}{cond}"
                " ORDER BY synth_done_at DESC LIMIT 200", params)
    n_pick = 1 if batch_id is not None else min(10, limit)
    if shuffle and len(bs) > n_pick:
        bs = random.sample(bs, n_pick)
    else:
        bs = bs[:n_pick]
    per_batch = max(1, math.ceil(limit / max(len(bs), 1)))
    ucond = " AND status='synthesized'"
    uparams: list[Any] = []
    if bin_id is not None:   # 한 배치가 구간을 섞으므로 구간은 배치가 아니라 발화로 거른다(batches.bin_id 는 적립 위치일 뿐)
        ucond += " AND bin_id=%s"
        uparams.append(int(bin_id))
    if token_limit:
        ucond += " AND hit_token_limit=1"
    for key, val in (filters or {}).items():
        mm = re.fullmatch(r"(min|max)_(\w+)", key)
        if val is None or not mm or mm.group(2) not in LISTEN_SCORE_FILTERS:
            continue
        ucond += f" AND {mm.group(2)} {'>=' if mm.group(1) == 'min' else '<='} %s"
        uparams.append(float(val))
    out: list[dict[str, Any]] = []
    cols = UTT_COLS + (", pron" if bs and utterance_has_pron(m) else "")      # v5 열 — v4 DB 에는 없으므로 있을 때만 더한다(가드의 열 목록 형태 그대로)
    for b in bs:
        rows = m.rows(f"SELECT {cols} FROM utterances WHERE utt_id BETWEEN %s AND %s{ucond}"
                      f" ORDER BY RAND() LIMIT {int(per_batch)}", [b["first_utt_id"], b["last_utt_id"]] + uparams)
        for r in rows:
            r["synth_done_at"] = b["synth_done_at"]
            r["node"], r["gpu_index"] = b["node"], b["gpu_index"]
            out.append(r)
    out.sort(key=lambda r: (str(r["synth_done_at"]), r["utt_id"]), reverse=True)
    return out[:limit]


def audio_url(source: str, audio_root: str | None, filepath: Any, url_quote: Any) -> str | None:
    """음성 주소 `/audio/<소스>/<상대경로>` (음성 폴더가 없거나 경로가 비면 None). 들어보기·실패 탭이 같이 쓴다."""
    if audio_root and filepath:
        return f"/audio/{url_quote(source)}/{'/'.join(url_quote(p) for p in str(filepath).split('/'))}"
    return None


def listen_item(r: dict[str, Any], source: str, audio_root: str | None, url_quote: Any) -> dict[str, Any]:
    """DB 행 → 화면용 항목 (점수는 scores 로 묶고, 음성 주소는 /audio/<소스>/<상대경로>)."""
    dur = _num(r["duration_sec"])
    est = _num(r["est_sec"])
    url = audio_url(source, audio_root, r["filepath"], url_quote)
    return clean({
        "utt_id": r["utt_id"], "batch_id": r["batch_id"], "seq": r["seq"], "speaker_id": r["speaker_id"],
        "bin": r["bin_id"], "text_id": r["text_id"], "text": r["text"], "pron": shown_pron(r["text"], r.get("pron")), "asr_text": r["asr_text"],
        "audio_url": url, "synth_at": r["synth_at"], "synth_done_at": r["synth_done_at"],
        "node": r["node"], "gpu": r["gpu_index"], "source": source,
        "scores": {
            "duration_sec": dur, "est_sec": est, "length_ratio": (dur / est) if dur and est else None,
            "n_syllables": r["n_syllables"], "syl_per_sec": _num(r["syl_per_sec"]),
            "hit_token_limit": None if r["hit_token_limit"] is None else bool(r["hit_token_limit"]),
            "token_cap": r["token_cap"], "n_tokens": r["n_tokens"],
            "lead_sil_ms": r["lead_sil_ms"], "trail_sil_ms": r["trail_sil_ms"], "mid_sil_ratio": _num(r["mid_sil_ratio"]),
            "max_mid_sil_ms": r["max_mid_sil_ms"], "lufs": _num(r["lufs"]), "peak_dbfs": _num(r["peak_dbfs"]),
            "clip_ratio": _num(r["clip_ratio"]), "cer": _num(r["cer"]), "spk_sim": _num(r["spk_sim"]),
        },
    })


# ---------------------------------------------------------------- 점검


def health(m: MonitorDb) -> dict[str, Any]:
    """소스 하나의 DB 연결·응답 시간·읽기 전용 여부."""
    t0 = time.monotonic()
    try:
        m.rows("SELECT 1 AS ok")
        latency = (time.monotonic() - t0) * 1000.0
    except Exception as e:  # noqa: BLE001 - 어떤 오류든 '연결 불가'로 보고한다
        return {"name": m.name, "db_ok": False, "latency_ms": None, "read_only": None, "schema_version": None,
                "error": str(e)[:200]}
    try:
        grants = [str(list(r.values())[0]) for r in m.rows("SHOW GRANTS FOR CURRENT_USER()")]
        read_only = not any(_WRITE_GRANT_RE.search(g.split(" ON ")[0]) for g in grants)
    except Exception:  # noqa: BLE001
        read_only = None
    try:
        sv = m.rows("SELECT v FROM schema_meta WHERE k='schema_version'")
        schema_version = int(sv[0]["v"]) if sv else None
    except Exception:  # noqa: BLE001 - 표가 없거나 숫자가 아니면 모른다(None)
        schema_version = None
    return {"name": m.name, "db_ok": True, "latency_ms": round(latency, 1), "read_only": read_only,
            "schema_version": schema_version, "error": None}
