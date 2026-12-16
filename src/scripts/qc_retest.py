'재검사 연결'

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_SRC = str(Path(__file__).resolve().parents[1])
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from lib import notify  # noqa: E402
from scripts import qc_chain as C  # noqa: E402  (표준 라이브러리만 — 상태 파일·JSON·squeue 헬퍼 재사용)

PROJECT_DEFAULT = Path(__file__).resolve().parents[2]
EXIT_OK, EXIT_CONFIG, EXIT_REFUSED, EXIT_HALTED, EXIT_TERM = 0, 2, 4, 5, 143
RC_GPU_BUSY = 6
EVAL_VERSION_DEFAULT = "w3gpu-retest"
STOP_NAME, HALT_NAME = "STOP", "HALT"
SUMMARY_KEEP = 7
# 라운드 스크립트에 상속하지 않는 키 — 이 도구가 정하거나(모드·암·발화 지정·임계판·받아쓰기 글 저장), 발화 지정 라운드의 의미를 바꾼다(표집 옵션과는 함께 줄 수 없다 — exit 2)
ROUND_DENY = C.ROUND_DENY | {"UTT_IDS_FILE", "STORE_ASR_TEXT", "SEED", "ORDER", "RESUME_RUN_ID"}

# 여기 없는 키는 넘어가지 않는다: 우회·예외(ALLOW_DIRTY_SRC — 후속은 src/ 를 다시 검사한다 · ALLOW_BUSY_GPU) · 시간 제한(CHAIN_TIME·SBATCH_TIMELIMIT — 사용자 규칙: 시간 제한 없음) ·
# Slurm·GPU 변수(SLURM_* · CUDA_VISIBLE_DEVICES — 후속 할당이 정한다) · TMPDIR(job 마다 다를 수 있다 — 없으면 /tmp) · 비밀·프록시 등 그 밖의 셸 환경.
# 잇는 것: 셸 기본 · docker 접속 · qc_retest.sbatch·이 제어기의 설정 · 라운드 스크립트(qc_eval_gpu.sbatch)의 운영 손잡이(ROUND_DENY 는 이 제어기가 어차피 정한다).
# CONFIRM 은 목록이 아니라 이 제어기의 모드로 정한다(`successor_env`).
SUCCESSOR_ENV_KEEP = frozenset({
    "PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "SHELL", "DOCKER_HOST", "DOCKER_CONFIG",
    "PROJECT", "RETEST_ARGS", "RETEST_EVAL_VERSION", "COLLECT_IMAGE", "IMAGE", "NOTIFY_TEAMS", "RUN_CPUS",
    "HF_CACHE", "SYNTH", "DEPS", "WAIT_IDLE_SEC", "BATCH_SIZE", "CHUNK_SIZE", "THREADS", "IO_WORKERS", "MEM_GB", "DTYPE", "HEAD_SEC", "MAX_NEW_TOKENS", "MODEL",
})

# ---------------------------------------------------------------- DB (컨테이너 — collect)

ELIGIBLE_SQL = ("SELECT f.retry_utt_id AS utt_id FROM utt_failures f JOIN utterances u ON u.utt_id = f.retry_utt_id"
                " WHERE LEFT(f.requested_by, 3) = 'qc:' AND f.retry_utt_id IS NOT NULL AND u.status = 'synthesized' AND f.retry_utt_id > %s"
                " AND NOT EXISTS (SELECT 1 FROM qc_samples q WHERE q.utt_id = f.retry_utt_id) ORDER BY f.retry_utt_id LIMIT %s")
STATS_SQL = ("SELECT COUNT(*) AS total,"
             " COALESCE(SUM(u.status = 'planned'), 0) AS planned, COALESCE(SUM(u.status = 'failed'), 0) AS failed,"
             " COALESCE(SUM(u.status = 'synthesized'), 0) AS synthesized,"
             " COALESCE(SUM(u.status = 'synthesized' AND EXISTS (SELECT 1 FROM qc_samples q WHERE q.utt_id = f.retry_utt_id)), 0) AS measured,"
             " COALESCE(SUM(EXISTS (SELECT 1 FROM utt_failures g WHERE g.utt_id = f.retry_utt_id AND LEFT(g.requested_by, 3) = 'qc:')), 0) AS bad_again"
             " FROM utt_failures f JOIN utterances u ON u.utt_id = f.retry_utt_id WHERE LEFT(f.requested_by, 3) = 'qc:' AND f.retry_utt_id IS NOT NULL")
MEASURED_AMONG_SQL = "SELECT DISTINCT utt_id FROM qc_samples WHERE utt_id IN ({})"

# qc: 실패 행에서 멈춘다 — 그 행은 그 자체로 ELIGIBLE_SQL 의 시작점이다. 채택 행(retry_utt_id = 자기)은 고리가 아니다(retry_utt_id > utt_id 만 — utt_id 는 늘 커진다).
CHAIN_MAX_HOPS = 16       # qc: 요청 뒤 qc: 가 아닌 고리를 이만큼까지 — 넘는 고리는 chain_cut 으로 센다(조용히 버리지 않는다)
NON_QC = "(requested_by IS NULL OR LEFT(requested_by, 3) <> 'qc:')"
CHAIN_START_SQL = ("SELECT g.utt_id, g.retry_utt_id FROM utt_failures f JOIN utt_failures g ON g.utt_id = f.retry_utt_id"
                   " WHERE LEFT(f.requested_by, 3) = 'qc:' AND g.retry_utt_id > g.utt_id AND (g.requested_by IS NULL OR LEFT(g.requested_by, 3) <> 'qc:')")
CHAIN_NEXT_SQL = "SELECT utt_id, retry_utt_id FROM utt_failures WHERE utt_id IN ({}) AND retry_utt_id > utt_id AND " + NON_QC
CHAIN_TAIL_SQL = ("SELECT u.utt_id FROM utterances u WHERE u.utt_id IN ({}) AND u.status = 'synthesized'"
                  " AND NOT EXISTS (SELECT 1 FROM qc_samples q WHERE q.utt_id = u.utt_id)")


def _rows_in(db: Any, sql_tpl: str, ids: list[int], size: int = 5000) -> list[dict[str, Any]]:
    """`IN ({})` 자리에 ids 를 size 개씩 넣어 돌린 행(읽기 전용 SELECT)."""
    out: list[dict[str, Any]] = []
    for i in range(0, len(ids), size):
        part = ids[i:i + size]
        sql = sql_tpl.format(",".join(["%s"] * len(part)))
        out += db.call_with_retry(lambda cur, s=sql, c=part: (cur.execute(s, c), list(cur.fetchall()))[1])
    return out


def chain_descendants(db: Any, max_hops: int = CHAIN_MAX_HOPS) -> dict[str, Any]:
    """qc: 재시도 요청에서 **qc: 가 아닌 실패 행**(작업자 거부 뒤 planner 자동 재시도 `auto:` · 사람 요청 등)을 거쳐 이어진 사슬의 끝 발화 중 재검사할 것.

    사슬 = 실패 행의 retry_utt_id → 그 발화의 실패 행 → …. 끝 = 더 이어지는 qc: 아닌 고리가 없는 발화(= 그 사슬의 가장 최근 발화 — 앞 고리는 모두 실패 발화다).
    끝 발화가 synthesized 이고 qc_samples 에 없으면 대상. 반환 {ids: 대상(정렬), tails: 끝 발화 수, cut: max_hops 를 넘어 더 따라가지 않은 고리 수}.
    """
    nxt = {int(r["utt_id"]): int(r["retry_utt_id"]) for r in db.call_with_retry(lambda cur: (cur.execute(CHAIN_START_SQL), list(cur.fetchall()))[1])}
    frontier = sorted(set(nxt.values()))
    tails: set[int] = set()
    hops, cut = 1, 0
    while frontier:
        hops += 1
        if hops > max_hops:
            cut = len(frontier)
            break
        links = {int(r["utt_id"]): int(r["retry_utt_id"]) for r in _rows_in(db, CHAIN_NEXT_SQL, frontier)}
        tails.update(u for u in frontier if u not in links)
        frontier = sorted(set(links.values()))
    ids = sorted(int(r["utt_id"]) for r in _rows_in(db, CHAIN_TAIL_SQL, sorted(tails))) if tails else []
    return {"ids": ids, "tails": len(tails), "cut": cut}


def retest_stats(db: Any, chain: Mapping[str, Any] | None = None) -> dict[str, int]:
    '재시도 발화 현황'
    r = db.call_with_retry(lambda cur: (cur.execute(STATS_SQL), cur.fetchone())[1])
    out = {k: int(r[k] or 0) for k in ("total", "planned", "failed", "synthesized", "measured", "bad_again")}
    ch = chain if chain is not None else chain_descendants(db)
    out["waiting_direct"] = out["synthesized"] - out["measured"]
    out["waiting_chain"] = len(ch["ids"])
    out["chain_cut"] = int(ch["cut"])
    out["waiting_retest"] = out["waiting_direct"] + out["waiting_chain"]
    return out


def collect_ids(db: Any, limit: int, exclude: Iterable[int] = (), page: int = 20000) -> dict[str, Any]:
    """재검사할 발화 — 합성이 끝났고(synthesized) qc_samples 에 아직 없는 재시도 발화 중 exclude(이미 넣은 id)가 아닌 것을 utt_id 순으로 limit 개.
    재시도 발화 = qc: 요청의 retry_utt_id(ELIGIBLE_SQL) + 그 사슬의 qc: 아닌 고리 뒤 끝 발화(`chain_descendants`).

    반환 {ids, overflow(limit 을 넘는 대상이 더 있음), excluded(건너뛴 이미-넣은 id 수), via_chain(ids 중 사슬 뒷고리로 모은 수), chain_cut(고리 상한으로 못 따라간 수),
    cleared(exclude 중 이제 qc_samples 에 있는 id — 호스트가 기억에서 지운다), stats}. limit=0 이면 현황만(ids 비어 있음 — 사슬은 대기 수를 세려고 따라가지만 ids 에 넣지 않는다).
    stats(`retest_stats`)의 waiting_retest 는 바로 고리 + 사슬 뒷고리 대기다(같은 사슬 결과를 넘긴다 — 두 번 따라가지 않는다)."""
    ex = {int(u) for u in exclude}
    ids: list[int] = []
    overflow, skipped, last = False, 0, 0
    while limit > 0 and not overflow:
        rows = db.call_with_retry(lambda cur, a=(last, page): (cur.execute(ELIGIBLE_SQL, a), list(cur.fetchall()))[1])
        for r in rows:
            uid = int(r["utt_id"])
            last = uid
            if uid in ex:
                skipped += 1
            elif len(ids) >= limit:
                overflow = True
                break
            else:
                ids.append(uid)
        if len(rows) < page:
            break
    chain = chain_descendants(db)
    have = set(ids)
    extra = [u for u in chain["ids"] if u not in ex and u not in have] if limit > 0 else []
    skipped += sum(1 for u in chain["ids"] if u in ex) if limit > 0 else 0
    merged = sorted(have | set(extra))          # 바로 고리 ids 는 limit 안의 가장 작은 것들이므로 합친 뒤 앞 limit 개가 전체의 앞 limit 개다
    if len(merged) > limit:
        overflow, merged = True, merged[:limit]
    via = len(set(extra) & set(merged))
    ids = merged
    cleared: list[int] = []
    pool = sorted(ex)
    for i in range(0, len(pool), 5000):
        chunk = pool[i:i + 5000]
        sql = MEASURED_AMONG_SQL.format(",".join(["%s"] * len(chunk)))
        cleared += [int(r["utt_id"]) for r in db.call_with_retry(lambda cur, s=sql, c=chunk: (cur.execute(s, c), list(cur.fetchall()))[1])]
    return {"ids": ids, "overflow": overflow, "excluded": skipped, "via_chain": via, "chain_cut": int(chain["cut"]), "cleared": sorted(cleared),
            "stats": retest_stats(db, chain)}


REQ = "FROM utt_failures r WHERE LEFT(r.requested_by, 3) = 'qc:'"
MEAS = ("FROM utt_failures r JOIN qc_samples s ON s.utt_id = r.retry_utt_id AND s.read_error IS NULL"
        " WHERE LEFT(r.requested_by, 3) = 'qc:'")
BAD = "(s.tail_flag = 1 OR s.repeat_flag = 1 OR s.collapse_flag = 1)"
KIND = "SUBSTRING_INDEX(r.requested_by, ':', -1)"


def _one(db: Any, sql: str, args: tuple = ()) -> dict[str, Any]:
    return db.call_with_retry(lambda cur: (cur.execute(sql, args or None), cur.fetchone())[1]) or {}


def _all(db: Any, sql: str) -> list[dict[str, Any]]:
    return db.call_with_retry(lambda cur: (cur.execute(sql), list(cur.fetchall()))[1])


def _num(v: Any) -> float | int:
    """DB 집계값(None·Decimal) → 수."""
    if v is None:
        return 0
    f = float(v)
    return int(f) if f == int(f) else f


def resynth_metrics(db: Any) -> dict[str, Any]:
    """재합성 지표(읽기 전용 SELECT 만) — `qc:` 재시도 요청 행(requested_by `qc:<run>:<종류>`)을 기준으로.

    requests(총·종류별=원 불량 종류·날짜별) · resynth_done(retry_utt_id 있음) · retested(고유 재합성본 수 · 측정 행 수 — 같은 발화를 두 라운드가 재면 행이 더 많다 · 대기 = qc_samples 에 행이 전혀 없는 재합성본 ·
    읽기 오류 행) · recheck(측정 행 기준 재불량 = tail·repeat·collapse 저장 플래그 중 하나 — 전체·원 불량 종류별 · bad_flag · 누출 · cer>0.3 · 평균 cer) · baseline(최신 base 암 라운드의 평균 cer) ·
    again(재불량 뒤 그 재합성본이 또 `qc:` 재요청된 수 · 그 재합성 완료 · 재검사 완료) · closed(반복 실패로 닫힌 qc 요청 행).
    측정 행은 `read_error IS NULL` 만 센다. spk_sim 은 qc_samples 에 저장되지 않아 없다."""
    t = _one(db, f"SELECT COUNT(*) AS n, COUNT(r.retry_utt_id) AS done {REQ}")
    kinds = {r["k"]: int(r["n"]) for r in _all(db, f"SELECT {KIND} AS k, COUNT(*) AS n {REQ} GROUP BY k ORDER BY k")}
    dates = {str(r["d"]): int(r["n"]) for r in _all(db, f"SELECT DATE(r.requested_at) AS d, COUNT(*) AS n {REQ} GROUP BY d ORDER BY d")}
    m = _one(db, f"SELECT COUNT(*) AS rows_, COUNT(DISTINCT r.retry_utt_id) AS uniq, COALESCE(SUM({BAD}), 0) AS bad, COALESCE(SUM(s.bad_flag = 1), 0) AS bad_flag,"
                 f" COALESCE(SUM(s.leak_flag = 1), 0) AS leak, COALESCE(SUM(s.cer > 0.3), 0) AS cer_hi, AVG(s.cer) AS cer {MEAS}")
    by_kind = {r["k"]: {"rows": int(r["n"]), "bad": _num(r["bad"])} for r in _all(db, f"SELECT {KIND} AS k, COUNT(*) AS n, SUM({BAD}) AS bad {MEAS} GROUP BY k ORDER BY k")}
    w = _one(db, "SELECT COUNT(*) AS n FROM utt_failures r LEFT JOIN qc_samples s ON s.utt_id = r.retry_utt_id"
                 " WHERE LEFT(r.requested_by, 3) = 'qc:' AND r.retry_utt_id IS NOT NULL AND s.utt_id IS NULL")
    e = _one(db, "SELECT COUNT(*) AS n FROM utt_failures r JOIN qc_samples s ON s.utt_id = r.retry_utt_id WHERE LEFT(r.requested_by, 3) = 'qc:' AND s.read_error IS NOT NULL")
    run = _one(db, "SELECT run_id FROM qc_runs WHERE arm = 'base' ORDER BY run_id DESC LIMIT 1")
    base = {"run_id": None, "n": 0, "avg_cer": None}
    if run:
        b = _one(db, "SELECT COUNT(*) AS n, AVG(cer) AS cer FROM qc_samples WHERE run_id = %s AND read_error IS NULL", (int(run["run_id"]),))
        base = {"run_id": int(run["run_id"]), "n": int(b["n"]), "avg_cer": None if b["cer"] is None else round(float(b["cer"]), 4)}
    g2 = "FROM utt_failures r JOIN utt_failures g ON g.utt_id = r.retry_utt_id AND LEFT(g.requested_by, 3) = 'qc:' WHERE LEFT(r.requested_by, 3) = 'qc:'"
    a = _one(db, f"SELECT COUNT(*) AS n, COUNT(g.retry_utt_id) AS done {g2}")
    a2 = _one(db, "SELECT COUNT(DISTINCT g.retry_utt_id) AS n FROM utt_failures r JOIN utt_failures g ON g.utt_id = r.retry_utt_id AND LEFT(g.requested_by, 3) = 'qc:'"
                  " JOIN qc_samples s ON s.utt_id = g.retry_utt_id AND s.read_error IS NULL WHERE LEFT(r.requested_by, 3) = 'qc:'")
    c = _one(db, "SELECT COUNT(*) AS n FROM utt_failures r WHERE LEFT(r.requested_by, 3) = 'qc:' AND r.retry_state = 'failed_again' AND r.error LIKE '재시도 불가: 반복 실패%'")
    rows_, bad = int(m.get("rows_") or 0), int(_num(m.get("bad")))
    return {"requests": {"total": int(t["n"]), "by_kind": kinds, "by_date": dates}, "resynth_done": int(t["done"]),
            "retested": {"unique": int(m.get("uniq") or 0), "rows": rows_, "waiting": int(w["n"]), "read_error_rows": int(e["n"])},
            "recheck": {"rows": rows_, "bad": bad, "rate": round(bad / rows_, 4) if rows_ else None, "by_kind": by_kind, "bad_flag": int(_num(m.get("bad_flag"))),
                        "leak": int(_num(m.get("leak"))), "cer_gt_0_3": int(_num(m.get("cer_hi"))), "avg_cer": None if m.get("cer") is None else round(float(m["cer"]), 4)},
            "baseline": base, "again": {"requested": int(a["n"]), "resynth_done": int(a["done"]), "retested": int(a2["n"])}, "closed": int(c["n"])}


def render_metrics(m: dict[str, Any]) -> list[str]:
    """재합성 지표 → 사람이 읽는 표(줄들)."""
    rq, rt, rc, ag, bs = m["requests"], m["retested"], m["recheck"], m["again"], m["baseline"]
    pct = lambda a, b: f"{100.0 * a / b:.1f}%" if b else "-"   # noqa: E731
    out = ["  재합성 지표(읽기 전용 DB — `qc:` 재시도 요청 기준 · 측정 행은 read_error 제외 · 재불량 = tail/repeat/collapse 저장 플래그 중 하나 · spk_sim 은 저장 안 돼 없음)",
           f"    재시도 요청 {rq['total']:,} · 재합성 완료(새 발화 있음) {m['resynth_done']:,} · 재검사 완료(고유 재합성본) {rt['unique']:,}(측정 행 {rt['rows']:,}) · 재검사 대기 {rt['waiting']:,}"
           f" · 읽기 오류 행 {rt['read_error_rows']:,}",
           "    요청 종류별(원 불량): " + (" · ".join(f"{k} {v:,}" for k, v in rq["by_kind"].items()) or "없음"),
           "    요청 날짜별: " + (" · ".join(f"{k} {v:,}" for k, v in rq["by_date"].items()) or "없음"),
           f"    재불량 {rc['bad']:,}/{rc['rows']:,} = {pct(rc['bad'], rc['rows'])}",
           "      원 불량 종류별: " + (" · ".join(f"{k} {v['bad']:,}/{v['rows']:,} ({pct(v['bad'], v['rows'])})" for k, v in rc["by_kind"].items()) or "없음"),
           f"    bad_flag {rc['bad_flag']:,} · 누출 {rc['leak']:,} · cer>0.3 {rc['cer_gt_0_3']:,} · 평균 cer {rc['avg_cer'] if rc['avg_cer'] is not None else '-'}"
           f" (기준: 최신 base 라운드 {bs['run_id'] if bs['run_id'] is not None else '-'} 평균 cer {bs['avg_cer'] if bs['avg_cer'] is not None else '-'}, 측정 {bs['n']:,})",
           f"    재불량 뒤 다시 재요청(2단) {ag['requested']:,} · 그 재합성 완료 {ag['resynth_done']:,} · 재검사 완료 {ag['retested']:,} · 사슬이 닫힌(반복 실패) {m['closed']:,}"]
    return out


def read_id_file(path: str | Path) -> list[int]:
    """한 줄 하나의 utt_id(# 주석·빈 줄 무시). 파일이 없으면 빈 목록(기억이 비어 있다)."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    out: list[int] = []
    for line in text.splitlines():
        s = line.split("#", 1)[0].strip()
        if s.isascii() and s.isdigit():
            out.append(int(s))
    return out


def cmd_collect(args: argparse.Namespace) -> int:
    """컨테이너 안 — 읽기 전용 세션으로 대상(`collect`) 또는 재합성 지표(`metrics`)를 찾아 JSON 한 줄을 출력한다. 종료 코드: 0 · 2 설정 · 3 DB 불가."""
    from lib.config import load_config, load_db_creds
    from lib.errors import ConfigError, DBUnavailable
    from scripts.purge_trial import make_readonly_db

    try:
        cfg = load_config(args.config, env_path=args.env_file)
        creds = load_db_creds(args.read_prefix)
        exclude = read_id_file(args.exclude_file) if getattr(args, "exclude_file", None) else []
    except (ConfigError, OSError, ValueError) as e:
        print(f"설정 오류: {type(e).__name__}", file=sys.stderr)
        return EXIT_CONFIG
    db = make_readonly_db(creds, cfg.db.retry_max_sec)
    try:
        out = {"metrics": resynth_metrics(db)} if args.cmd == "metrics" else collect_ids(db, args.limit, exclude)
    except DBUnavailable as e:
        print(f"DB 불가: {type(e).__name__}", file=sys.stderr)
        return 3
    finally:
        db.close()
    print(json.dumps(out, ensure_ascii=False), flush=True)
    return EXIT_OK


# ---------------------------------------------------------------- 호스트 (표준 라이브러리만)


class CollectError(Exception):
    """수집 컨테이너를 못 돌렸거나 결과를 못 읽었다(실패 1회로 센다)."""


def successor_env(base: Mapping[str, str], confirm: bool) -> dict[str, str]:
    """후속 job 에 넘길 환경 — `SUCCESSOR_ENV_KEEP` 의 키만(값은 base 에서) + CONFIRM = 이 제어기의 모드(빠지면 후속이 조용히 dry-run 이 된다 —
    확정 후속은 qc_retest.sbatch 의 src/ 검사를 다시 거친다)."""
    env = {k: v for k, v in base.items() if k in SUCCESSOR_ENV_KEEP}
    env["CONFIRM"] = "1" if confirm else "0"
    return env


def now_str() -> str:
    """지금 시각(노드 지역 시간)."""
    return time.strftime("%Y-%m-%d %H:%M:%S")


def write_atomic(path: Path, text: str, mode: int | None = None) -> None:
    """같은 폴더의 임시 파일 → rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    if mode is not None:
        tmp.chmod(mode)
    tmp.replace(path)


def hold_lock(path: Path) -> Any | None:
    """flock(배타·비차단) — 같은 노드에서 같은 모드의 도구가 둘 돌지 않게. 잡으면 파일 객체, 못 잡으면 None. (노드 사이는 owner_job + squeue 가 막는다.)"""
    path.parent.mkdir(parents=True, exist_ok=True)
    f = path.open("a+")
    try:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    return f


@dataclass
class Cfg:
    """`run` 설정(인자·환경에서)."""

    project: Path
    state_dir: Path
    eval_version: str
    threshold_version: int
    interval_sec: float
    max_per_cycle: int
    max_fails: int
    fail_sleep_sec: float
    round_timeout_sec: int
    term_grace_sec: int
    collect_timeout_sec: int
    collect_image: str
    read_prefix: str
    env_file: Path
    config: Path
    round_script: Path
    successor_script: Path
    out_dir: Path
    run_cpus: int
    confirm: bool
    notify_on: bool
    resubmit: bool
    job: str
    node: str
    job_name: str
    chain_time: str = ""
    extra: dict[str, str] = field(default_factory=dict)


class Files:
    """state-dir 안의 경로. dry-run 은 상태·감사 기록·자동 정지 마커·잠금·기억을 따로 쓴다(사람 STOP 은 둘 다 멈춘다)."""

    def __init__(self, state_dir: Path, confirm: bool) -> None:
        sfx = "" if confirm else ".dryrun"
        self.dir = state_dir
        self.state = state_dir / f"state{sfx}.json"
        self.events = state_dir / f"events{sfx}.jsonl"
        self.stop = state_dir / STOP_NAME
        self.halt = state_dir / f"{HALT_NAME}{sfx}"
        self.lock = state_dir / f"retest{sfx}.lock"
        self.submitted = state_dir / f"submitted{sfx}.txt"

    def marker(self) -> Path | None:
        """있는 정지 마커(사람 STOP 먼저)."""
        return next((p for p in (self.stop, self.halt) if p.exists()), None)


@dataclass
class RoundResult:
    """라운드 스크립트 한 번의 결과(출력에서 읽은 것)."""

    rc: int = -1
    run_id: int | None = None
    plan: dict[str, Any] | None = None
    run: dict[str, Any] | None = None
    dry: dict[str, Any] | None = None
    timed_out: bool = False
    terminated: bool = False
    abort: str | None = None


class Retest:
    """주기 반복 제어기. 상태·마커·감사 기록은 Files, 수집은 docker(dev 이미지), 라운드는 bash 로 `qc_eval_gpu.sbatch`."""

    def __init__(self, cfg: Cfg) -> None:
        self.cfg = cfg
        self.files = Files(cfg.state_dir, cfg.confirm)
        self.mode = "CONFIRM" if cfg.confirm else "DRY-RUN"
        self.state: dict[str, Any] = C.read_json(self.files.state) or {}
        for k, v in (("mode", self.mode), ("eval_version", cfg.eval_version), ("threshold_version", cfg.threshold_version), ("cycles", 0), ("consecutive_failures", 0),
                     ("round", None), ("rounds_done", 0), ("totals", {}), ("daily_summary", {})):
            self.state.setdefault(k, v)        # 구 state(키가 적던 판)도 그대로 읽힌다
        self.term = False
        self._lock = threading.Lock()

    # ---- 기록
    def save(self) -> None:
        """상태 파일(원자적)."""
        with self._lock:
            self.state["updated_at"] = now_str()
            C.write_json(self.files.state, self.state)

    def event(self, kind: str, **kw: Any) -> None:
        """감사 기록 한 줄(JSONL) + 로그 한 줄(시크릿 없음 — 인자로 넘어온 값만)."""
        self.files.dir.mkdir(parents=True, exist_ok=True)
        rec = {"at": now_str(), "job": self.cfg.job, "event": kind, **kw}
        with self.files.events.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        print(f"[qc_retest {self.mode}] {kind} {json.dumps(kw, ensure_ascii=False, default=str)[:400]}", flush=True)

    def send(self, title: str, lines: list[str]) -> None:
        """Teams 한 줄(실패해도 계속 — 결과는 감사 기록에). 주소는 출력하지 않는다."""
        if not self.cfg.notify_on:
            self.event("notify", sent=False, why="꺼짐(--no-notify·NOTIFY_TEAMS=0)", title=title, lines=lines)
            return
        sent, why = notify.send_teams(self.cfg.env_file, title, lines)
        self.event("notify", sent=sent, why=why, title=title, lines=lines)

    def daily(self, today: str) -> dict[str, Any]:
        """오늘 요약 누적."""
        return self.state.setdefault("daily_summary", {}).setdefault(today, {"cycles": 0, "collected": 0, "rounds": 0, "measured": 0, "errors": 0, "dropped": 0,
                                                                              "failures": 0, "overflow": 0, "dry_targets": 0})

    def daily_summary(self, today: str) -> None:
        """오늘보다 앞선 날 중 아직 안 보낸 날의 요약을 한 번씩(오래된 순) 보낸다 — 보낸 날짜는 state["summary_sent"](재시작해도 다시 안 보낸다)."""
        st = self.state
        ds, through = st.setdefault("daily_summary", {}), st.get("summary_sent") or ""
        for day in sorted(k for k in ds if through < k < today):
            v = ds[day]
            line = (f"{day} 요약: 주기 {v['cycles']:,} · 모은 재시도 발화 {v['collected']:,} · 재검사 라운드 {v['rounds']:,}(측정 {v['measured']:,} · 읽기 오류 {v['errors']:,})"
                    f" · plan 에서 빠진 {v['dropped']:,} · 실패 {v['failures']:,} · 상한 초과 주기 {v['overflow']:,}"
                    + (f" · dry-run 예정 {v['dry_targets']:,}" if v["dry_targets"] else ""))
            st["summary_sent"] = day
            self.send(f"qc 재검사 [{self.mode}] 일일 요약", [line])
        for day in sorted(k for k in ds if k <= str(st.get("summary_sent") or ""))[:-SUMMARY_KEEP]:
            del ds[day]

    # ---- 정지
    def stop_marker(self) -> Path | None:
        """정지 마커, 없으면 TERM 수신 여부(가짜 경로 `TERM`)."""
        return self.files.marker() or (Path("TERM") if self.term else None)

    def halt(self, reason: str, **kw: Any) -> int:
        """자동 정지: 마커를 만들고(사람이 지운다) 알린다. 대기 중 후속 job 도 취소한다(HALT 를 후속이 이어 받지 않게)."""
        C.write_json(self.files.halt, {"at": now_str(), "reason": reason, "mode": self.mode, **kw})
        self.event("halt", reason=reason, **kw)
        self.state["status"] = "halted"
        self.save()
        self.cancel_successor()
        self.send(f"qc 재검사 자동 정지 [{self.mode}]", [reason, f"마커 {self.files.halt} — 원인을 확인한 뒤 사람이 지우고 다시 시작한다(LLD §13-6)"])
        return EXIT_HALTED

    def fail(self, why: str) -> int | None:
        """실패 1회(재시작을 넘어 센다). 상한이면 HALT 코드."""
        st = self.state
        st["consecutive_failures"] = int(st.get("consecutive_failures", 0)) + 1
        self.daily(now_str()[:10])["failures"] += 1
        self.event("cycle_failed", why=why, consecutive=st["consecutive_failures"])
        if st["consecutive_failures"] >= self.cfg.max_fails:
            return self.halt(f"연속 실패 {st['consecutive_failures']}번 — 마지막: {why}")
        self.save()
        return None

    # ---- 후속 job (qc_chain 방식)
    def ensure_successor(self) -> None:
        """후속 job(afterany:<나>)이 대기 중이 아니면 제출한다(재큐로 다시 시작해도 하나만)."""
        c, st = self.cfg, self.state
        sj = st.get("successor_job")
        if sj and sj != c.job and C.job_state(sj) == "PENDING":
            self.event("successor_kept", successor=sj)
            return
        env = successor_env(os.environ, c.confirm)        # 허용 목록만(SUCCESSOR_ENV_KEEP) — 예외·우회 환경변수는 다음 job 에 넘기지 않는다
        args = ["sbatch", "--parsable", f"--dependency=afterany:{c.job}", f"--job-name={c.job_name}"]
        if c.node:
            args.append(f"--nodelist={c.node}")
        if c.chain_time:
            args.append(f"--time={c.chain_time}")
        args += ["--export=ALL", str(c.successor_script)]
        try:
            r = subprocess.run(args, env=env, capture_output=True, text=True, timeout=120, cwd=c.project)
            jid = r.stdout.strip().split(";")[0]
            ok = r.returncode == 0 and jid.isdigit()
        except (OSError, subprocess.TimeoutExpired):
            ok, jid = False, ""
        st["successor_job"] = jid if ok else None
        self.save()
        self.event("successor_submitted" if ok else "successor_submit_failed", successor=jid if ok else None, args=args[1:], env_keys=sorted(env))
        if not ok:
            self.send("qc 재검사 후속 job 제출 실패", [f"job {c.job} 의 시간 상한에서 멈춘다 — 라운드는 계속 돈다(이 job 안). 필요하면 같은 설정으로 다시 제출"])

    def cancel_successor(self) -> None:
        """대기 중인 후속 job 을 취소한다(정지·HALT 일 때)."""
        sj = self.state.get("successor_job")
        if sj and sj != self.cfg.job and C.job_state(sj) == "PENDING":
            self.event("successor_cancelled", successor=sj, ok=C.scancel(sj))

    def remove_containers(self, job: str) -> None:
        """비정상 종료한 앞 시도의 컨테이너를 지운다(그 job 의 GPU 는 Slurm 이 거뒀으므로 남은 컨테이너는 남의 GPU 를 쓴다)."""
        names = [f"qc_plan_{job}", f"qc_run_{job}", f"qc_retest_collect_{job}"]
        try:
            rc = subprocess.run(["docker", "rm", "-f", *names], capture_output=True, text=True, timeout=120).returncode
        except (OSError, subprocess.TimeoutExpired):
            rc = None
        self.event("orphan_cleanup", job=job, names=names, rc=rc)

    # ---- 수집 (읽기 전용 DB — 컨테이너)
    def run_polled(self, cmd: list[str], timeout: int, tmp: Path) -> tuple[int | None, str, str, str]:
        """명령을 돌리되 TERM·시간 초과면 끊는다. 반환 (rc, stdout, stderr, 끊은 사유 또는 '')."""
        with (tmp / "out").open("w+", encoding="utf-8") as fo, (tmp / "err").open("w+", encoding="utf-8") as fe:
            proc = subprocess.Popen(cmd, stdout=fo, stderr=fe, text=True)
            t0, why = time.monotonic(), ""
            while proc.poll() is None:
                if self.term:
                    why = "TERM 으로 중단"
                elif time.monotonic() - t0 > timeout:
                    why = f"시간 초과({timeout}s)"
                if why:
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    break
                time.sleep(0.2)
            fo.seek(0)
            fe.seek(0)
            return proc.returncode, fo.read(), fe.read(), why

    def collect(self, limit: int, exclude: list[int]) -> dict[str, Any]:
        """dev 이미지 컨테이너에서 `collect` 를 돌려 결과 JSON 을 받는다. Raises: CollectError."""
        return self.container("collect", "ids", ["--limit", str(limit), "--exclude-file", "/work/exclude.txt"], exclude)

    def metrics(self) -> dict[str, Any]:
        """dev 이미지 컨테이너에서 `metrics`(재합성 지표 — 읽기 전용)를 돌려 지표 dict 를 받는다. Raises: CollectError."""
        return self.container("metrics", "metrics", [], [])["metrics"]

    def container(self, sub: str, need: str, extra: list[str], exclude: list[int]) -> dict[str, Any]:
        """dev 이미지 컨테이너에서 `python -m scripts.qc_retest <sub>` 를 돌려 마지막 JSON 을 받는다(키 `need` 가 있어야 한다). 비밀은 0400 파일 마운트(환경·인자에 없음). Raises: CollectError."""
        c = self.cfg
        vals = C.env_values(c.env_file)
        keys = {f"{c.read_prefix}{k}": vals.get(f"{c.read_prefix}{k}", "") for k in C.DB_KEYS}
        n = sum(1 for v in keys.values() if v)
        if n != len(C.DB_KEYS):
            raise CollectError(f"{c.env_file.name} 에 {c.read_prefix}HOST/PORT/USER/PASSWORD/NAME 5키가 다 있어야 한다(값 있는 키 {n}개)")
        if keys[f"{c.read_prefix}HOST"] in C.LOOPBACK:
            raise CollectError(f"{c.read_prefix}HOST 가 loopback 이다 — 컨테이너(bridge)에서 DB 에 닿지 않는다")
        secrets = {"DB_PASSWORD": keys[f"{c.read_prefix}PASSWORD"], "DB_USER": keys[f"{c.read_prefix}USER"]}
        tmp = Path(tempfile.mkdtemp(prefix=f"qc-retest-{c.job}.", dir=os.environ.get("TMPDIR") or None))
        name = f"qc_retest_collect_{c.job}"       # 이름 하나로 정리한다(비정상 종료한 앞 job 의 컨테이너 — remove_containers)
        try:
            envf = tmp / "ro.env"
            fd = os.open(envf, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write("".join(f"{k}={v}\n" for k, v in keys.items()))
            envf.chmod(0o400)
            exf = tmp / "exclude.txt"
            exf.write_text("".join(f"{u}\n" for u in exclude), encoding="utf-8")
            cmd = ["docker", "run", "--rm", "--init", "--name", name, "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp", "-e", "PYTHONDONTWRITEBYTECODE=1",
                   "--cpus=1", "--memory=2g", "-v", f"{c.project}/src:/app/src:ro", "-v", f"{c.config}:/app/config.yaml:ro", "-v", f"{envf}:/secrets/ro.env:ro",
                   "-v", f"{exf}:/work/exclude.txt:ro", "-w", "/app/src", c.collect_image, "python", "-m", "scripts.qc_retest", sub, "--config", "/app/config.yaml",
                   "--env-file", "/secrets/ro.env", "--read-prefix", c.read_prefix, *extra]
            rc, out_s, err_s, why = self.run_polled(cmd, c.collect_timeout_sec, tmp)
        except OSError as e:
            raise CollectError(f"collect 를 시작하지 못했다: {type(e).__name__}") from e
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        if why:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True)
            raise CollectError(f"{sub} {why}")
        obj = C.last_json(C.redact(out_s, secrets))
        if rc != 0 or not obj or need not in obj:
            raise CollectError(f"{sub} 실패 rc={rc}: {C.redact(err_s, secrets).strip()[-300:]}")
        return obj

    # ---- 넣은 id 의 기억
    def submitted(self) -> list[int]:
        """이미 라운드에 넣은 id(기억)."""
        return read_id_file(self.files.submitted)

    def remember(self, ids: Iterable[int]) -> None:
        """넣은 id 를 기억에 더한다(dry-run 은 부르지 않는다 — 별도 파일이라 해도 의미가 없다)."""
        have = set(self.submitted())
        new = sorted(set(ids) - have)
        if new:
            with self.files.submitted.open("a", encoding="utf-8") as f:
                f.write("".join(f"{u}\n" for u in new))

    def forget(self, cleared: Iterable[int]) -> None:
        """qc_samples 에 나타난 id 는 기억에서 지운다(DB 가 근거다)."""
        gone = set(cleared)
        if not gone:
            return
        keep = [u for u in self.submitted() if u not in gone]
        write_atomic(self.files.submitted, "".join(f"{u}\n" for u in keep))

    # ---- 라운드 (qc_eval_gpu.sbatch)
    def round_env(self, rnd: dict[str, Any], dry: bool = False) -> dict[str, str]:
        """라운드 스크립트 환경: 지금 환경 − ROUND_DENY + 이 도구가 정하는 값. 열린 라운드(run_id 있음)는 RUN_ID 만(plan 옵션과 함께 줄 수 없다)."""
        c = self.cfg
        env = {k: v for k, v in os.environ.items() if k not in ROUND_DENY}
        env.update(PROJECT=str(c.project), STORE_ASR_TEXT="all", DRY_RUN="1" if dry else "0", OUT_DIR=str(c.out_dir), ENV_SRC=str(c.env_file), RUN_CPUS=str(c.run_cpus),
                   NOTE=f"qc_retest job {c.job}", CREATED_BY="qc_retest")
        if rnd.get("run_id") and not dry:
            env["RUN_ID"] = str(rnd["run_id"])
        else:
            env.update(EVAL_VERSION=c.eval_version, ARM="confirm", UTT_IDS_FILE=rnd["ids_file"], THRESHOLD_VERSION=str(c.threshold_version))
        env.update(c.extra)
        return env

    def parse(self, line: str, res: RoundResult) -> None:
        """라운드 출력 한 줄에서 run_id·plan·run·dry-run JSON·진행 줄을 읽는다(읽기 전용 — 저장은 메인 스레드)."""
        s = line.strip()
        m = C.RUN_ID_RE.search(s)
        if m:
            res.run_id = int(m.group(1))
        m = C.PROGRESS_RE.search(s)
        if m:
            with self._lock:
                self.state["progress"] = {"run_id": int(m.group(1)), "done": int(m.group(2)), "total": int(m.group(3)), "rate": float(m.group(4)), "at": now_str()}
        if s.startswith("{"):
            try:
                obj = json.loads(s)
            except ValueError:
                return
            if not isinstance(obj, dict):
                return
            if "measured_now" in obj:
                res.run = obj
            elif obj.get("dry_run") is True:
                res.dry = obj
            elif "n_planned" in obj and "run_id" in obj:
                res.plan = obj
                res.run_id = int(obj["run_id"])
            got = obj.get("threshold_version")
            if got is not None and int(got) != self.cfg.threshold_version and ("measured_now" in obj or "n_planned" in obj):
                res.abort = f"라운드가 기록한 측정 임계판 {got} ≠ 고정값 {self.cfg.threshold_version}"

    def pump(self, stream: Any, res: RoundResult) -> None:
        """라운드 출력을 이 job 로그로 옮기며 읽는다(별도 스레드)."""
        for line in stream:
            try:
                sys.stdout.write(line)
                sys.stdout.flush()
                self.parse(line, res)
            except Exception as e:  # noqa: BLE001 — 이 스레드가 죽으면 파이프가 차서 라운드가 멈춘다. 읽기만 건너뛰고 계속 비운다
                print(f"[qc_retest] 출력 줄 읽기 오류(계속): {type(e).__name__}", flush=True)

    def kill(self, proc: subprocess.Popen) -> int:
        """라운드 프로세스 묶음에 TERM(스크립트 trap 이 컨테이너를 멈춘다) → 유예 뒤 KILL → 남은 컨테이너 rm -f."""
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=self.cfg.term_grace_sec)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            subprocess.run(["docker", "rm", "-f", f"qc_plan_{self.cfg.job}", f"qc_run_{self.cfg.job}"], capture_output=True)
        return proc.returncode

    def run_script(self, rnd: dict[str, Any], dry: bool = False) -> RoundResult:
        """`bash <ROUND_SCRIPT 사본>` 한 번 — 출력은 그대로 이 job 로그로. `plan 끝: RUN_ID` 를 읽는 즉시 라운드 기록·넣은 id 기억을 저장한다(TERM 이 와도 같은 RUN_ID 로 잇는다)."""
        res = RoundResult()
        snap = Path(tempfile.mkdtemp(prefix=f"qc-retest-round-{self.cfg.job}.", dir=os.environ.get("TMPDIR") or None))
        script = snap / self.cfg.round_script.name   # bash 는 스크립트를 실행하면서 읽는다 — 도중에 저장소 파일이 고쳐져도 이 라운드는 시작 때 사본으로 돈다
        try:
            shutil.copyfile(self.cfg.round_script, script)
            proc = subprocess.Popen(["bash", str(script)], env=self.round_env(rnd, dry), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                    start_new_session=True, cwd=self.cfg.project)
            pump = threading.Thread(target=self.pump, args=(proc.stdout, res), daemon=True)
            pump.start()
            t0 = time.monotonic()
            while True:
                try:
                    rc = proc.wait(timeout=1)
                    break
                except subprocess.TimeoutExpired:
                    pass
                if res.run_id and not rnd.get("run_id") and not dry:
                    self.adopt_run_id(rnd, res.run_id)
                if self.term:
                    res.terminated = True
                    rc = self.kill(proc)
                    break
                if res.abort:
                    rc = self.kill(proc)
                    break
                if time.monotonic() - t0 > self.cfg.round_timeout_sec:
                    res.timed_out = True
                    rc = self.kill(proc)
                    break
            pump.join(timeout=10)
            res.rc = rc
            return res
        finally:
            shutil.rmtree(snap, ignore_errors=True)

    def adopt_run_id(self, rnd: dict[str, Any], run_id: int) -> None:
        """plan 이 만든 run_id 를 라운드 기록에 즉시 저장하고 그 라운드의 id 를 「넣음」으로 기억한다(plan 에서 빠진 id 도 — 매 주기 다시 모으지 않는다)."""
        rnd["run_id"] = run_id
        self.remember(read_id_file(rnd["ids_file"]))
        self.save()
        self.event("round_planned", run_id=run_id, ids=rnd["n"])

    # ---- 한 주기
    def cycle(self) -> int | None:
        """한 주기. 종료해야 하면 종료 코드, 아니면 None."""
        st, c = self.state, self.cfg
        t0 = time.monotonic()
        today = now_str()[:10]
        d = self.daily(today)
        d["cycles"] += 1
        rnd = st.get("round")
        rec: dict[str, Any] = {"now": now_str(), "mode": self.mode}
        if rnd is None:
            try:
                got = self.collect(c.max_per_cycle, self.submitted())
            except CollectError as e:
                if self.term:
                    return None                                        # TERM 으로 끊긴 수집은 실패가 아니다
                code = self.fail(str(e))
                if code is not None:
                    return code
                rec.update(status="failed", error=str(e)[:300])        # 실패한 주기도 기록한다 — status 의 「마지막 주기」·주기 수·요약이 낡지 않게
                return self.finish_cycle(rec, t0, today)
            if c.confirm:
                self.forget(got.get("cleared") or [])
            ids, stats = [int(u) for u in got["ids"]], got.get("stats") or {}
            st["last_stats"] = {**stats, "at": now_str(), "stuck": len(self.submitted())}   # stuck = 라운드에 넣었으나 아직 측정에 안 나타난 id(plan 에서 빠졌거나 측정 대기)
            d["collected"] += len(ids)
            if got.get("overflow"):
                d["overflow"] += 1
                if st.get("overflow_notified") != today:
                    st["overflow_notified"] = today
                    self.send(f"qc 재검사 상한 초과 [{self.mode}]", [f"재검사 대기가 주기당 상한 {c.max_per_cycle:,} 건을 넘는다 — 이번 주기 {len(ids):,}건만 넣고 나머지는 다음 주기(현황 {stats})"])
            rec.update(collected=len(ids), overflow=bool(got.get("overflow")), excluded=got.get("excluded", 0), via_chain=got.get("via_chain", 0),
                       chain_cut=got.get("chain_cut", 0), stats=stats)
            if not ids:
                rec["status"] = "empty"
                return self.finish_cycle(rec, t0, today)
            if not c.confirm:
                d["dry_targets"] += len(ids)
                rec.update(status="dry-run", targets=len(ids), sample=ids[:10])
                return self.finish_cycle(rec, t0, today)
            ts = time.strftime("%Y%m%d-%H%M%S")
            path = c.state_dir / f"ids_{ts}.txt"
            write_atomic(path, f"# qc_retest {now_str()} n={len(ids)} eval_version={c.eval_version}\n" + "".join(f"{u}\n" for u in ids))
            rnd = {"ids_file": str(path), "n": len(ids), "run_id": None, "attempts": 0, "started_at": now_str()}
            st["round"] = rnd
            self.save()
        rnd["attempts"] = int(rnd.get("attempts", 0)) + 1
        self.save()
        self.event("round_start", ids_file=rnd["ids_file"], n=rnd["n"], run_id=rnd.get("run_id"), attempt=rnd["attempts"])
        res = self.run_script(rnd)
        code = self.after_round(rnd, res, rec)
        if code is not None:
            return code
        rec.setdefault("status", "failed")
        return self.finish_cycle(rec, t0, today)

    def finish_cycle(self, rec: dict[str, Any], t0: float, today: str) -> int | None:
        """주기 기록(상태·감사 기록·요약). 마지막 주기가 성공(수집·라운드)이면 연속 실패를 0 으로."""
        st = self.state
        if rec.get("status") in ("empty", "dry-run", "done", "unplannable"):
            st["consecutive_failures"] = 0
        st["cycles"] = int(st.get("cycles", 0)) + 1
        rec["sec"] = round(time.monotonic() - t0, 1)
        st["last"] = rec
        self.event("cycle", **rec)            # 정상 주기는 Teams 로 보내지 않는다 — 감사 기록에만
        self.daily_summary(today)
        self.save()
        return None

    def after_round(self, rnd: dict[str, Any], res: RoundResult, rec: dict[str, Any]) -> int | None:
        """라운드 결과 판정. 반환: 종료 코드 또는 None(계속)."""
        st, d = self.state, self.daily(now_str()[:10])
        if res.run_id and not rnd.get("run_id"):
            self.adopt_run_id(rnd, res.run_id)
        if res.abort:
            self.save()
            return self.halt(f"{res.abort} (run {rnd.get('run_id')}) — 한 eval_version 은 한 판. 설정을 확인")
        if res.terminated:
            self.save()
            return self.interrupted()
        run = res.run or {}
        if res.rc == 0 and run.get("status") == "done":
            drop = ((res.plan or {}).get("utt_ids") or {})
            dropped = sum(int(v) for k, v in drop.items() if k != "requested")
            nm, ne = int(run.get("n_measured") or 0), int(run.get("n_error") or 0)
            tot = st.setdefault("totals", {})
            for k, v in (("rounds", 1), ("planned", int((res.plan or {}).get("n_planned") or 0)), ("measured", nm), ("errors", ne), ("dropped", dropped)):
                tot[k] = int(tot.get(k, 0)) + v
            d["rounds"] += 1
            d["measured"] += nm
            d["errors"] += ne
            d["dropped"] += dropped
            st["rounds_done"] = int(st.get("rounds_done", 0)) + 1
            st["round"] = None
            rec.update(status="done", run_id=rnd["run_id"], n_measured=nm, n_error=ne, dropped=dropped)
            return None
        if res.rc == 0 and run:
            if int(run.get("measured_now") or 0) > 0:
                rec.update(status="continue", run_id=rnd.get("run_id"))     # 남은 발화가 있다 — 같은 RUN_ID 로 이어서(열린 라운드가 먼저)
                return None
            return self.fail(f"run {rnd.get('run_id')} 이 진척 없이 끝났다(남은 {run.get('remaining')})")
        if res.rc == 2 and not rnd.get("run_id"):
            return self.after_plan_failure(rnd, rec)
        if res.rc == RC_GPU_BUSY:
            return self.fail("배정된 GPU 가 비어 있지 않았다(합성 작업자·다른 job 과 같은 장을 쓰지 않는다)")
        return self.fail(f"시간 초과({self.cfg.round_timeout_sec}s)" if res.timed_out else f"라운드 스크립트 rc={res.rc}")

    def after_plan_failure(self, rnd: dict[str, Any], rec: dict[str, Any]) -> int | None:
        """plan 이 rc 2 — 지정한 id 가 전부 plan 에서 빠진(음원 없음·없는 id·이미 잼) 경우는 실패가 아니라 「건너뜀」이다. 세기(DRY_RUN=1 — GPU 안 씀)로 가리고, 0 이 아니거나 못 세면 실패."""
        res = self.run_script(rnd, dry=True)
        if res.terminated or self.term:
            self.save()
            return self.interrupted()                          # 세기 도중 TERM 도 실패가 아니다
        n = (res.dry or {}).get("n_planned")
        if res.rc == 0 and n == 0:
            stats = (res.dry or {}).get("utt_ids") or {}
            self.remember(read_id_file(rnd["ids_file"]))
            self.state["round"] = None
            self.daily(now_str()[:10])["dropped"] += rnd["n"]
            tot = self.state.setdefault("totals", {})
            tot["dropped"] = int(tot.get("dropped", 0)) + rnd["n"]
            rec.update(status="unplannable", dropped=rnd["n"], plan_stats=stats)
            self.event("unplannable", ids=rnd["n"], plan_stats=stats)
            return None
        return self.fail(f"plan 실패(rc=2 · 세기 rc={res.rc} n_planned={n}) — 설정·DB 확인")

    def interrupted(self) -> int:
        """TERM: 정지 마커가 있으면 정지(후속 취소), 없으면 시간 상한 등으로 보고 후속 job 이 잇게 둔다(열린 라운드는 그대로 — 같은 RUN_ID 로 이어 간다)."""
        mk = self.files.marker()
        self.state["status"] = "stopped" if mk else "interrupted"
        self.save()
        if mk is not None:
            self.cancel_successor()
            self.event("stopped", why="TERM + 마커", marker=str(mk))
            return EXIT_OK
        self.event("interrupted", successor=self.state.get("successor_job"), round=self.state.get("round"))
        return EXIT_TERM

    # ---- 반복
    def wait(self, sec: float, sleep: Callable[[float], None] = time.sleep) -> None:
        """sec 동안 기다리되 마커·TERM 이 생기면 바로 깬다(1초마다 본다). 남은 시간은 sleep 에 넘긴 양으로 센다(시험이 시간을 안 써도 ⌈sec⌉ 번에 끝난다)."""
        left = float(sec)
        while left > 0 and not self.term and self.files.marker() is None:
            d = min(1.0, left)
            sleep(d)
            left -= d

    def start(self) -> int:
        """시작 검사(마커·다른 소유자·비정상 종료) 뒤 주기를 시작할 수 있는지. 반환: 종료 코드(시작 안 함) 또는 -1(진행)."""
        st, me = self.state, self.cfg.job
        mk = self.files.marker()
        if mk is not None:
            self.event("refused", why=f"정지 마커 {mk.name}")
            if mk == self.files.stop:
                self.cancel_successor()
                return EXIT_OK
            return EXIT_REFUSED
        if st.get("status") == "halted":      # 사람이 HALT 마커를 지우고 다시 시작했다(위에서 마커가 없음을 확인) — 연속 실패를 0 으로(원인은 사람이 고쳤다). qc_chain 의 재시작 분기와 같다
            self.event("restart", previous="halted", consecutive_failures_was=int(st.get("consecutive_failures", 0)))
            st["consecutive_failures"] = 0
        owner = st.get("owner_job")
        if st.get("status") == "running" and owner and owner != me:
            s = C.job_state(owner)
            if s in C.ALIVE:
                self.event("refused", why=f"job {owner}({s})가 돌리고 있다 — 시작하지 않는다")
                return EXIT_REFUSED
            st["consecutive_failures"] = int(st.get("consecutive_failures", 0)) + 1    # 앞 시도가 상태를 정리하지 못하고 끝났다(죽음·재큐)
            self.event("abnormal_end", owner=owner, consecutive_failures=st["consecutive_failures"])
            self.remove_containers(owner)
        if st["consecutive_failures"] >= self.cfg.max_fails:
            return self.halt(f"연속 실패 {st['consecutive_failures']}번(앞 job 비정상 종료 포함) — 원인 확인 뒤 다시 시작")
        st.update(status="running", owner_job=me, node=self.cfg.node, started_at=now_str(), mode=self.mode)
        self.save()
        self.event("start", mode=self.mode, eval_version=self.cfg.eval_version, threshold_version=self.cfg.threshold_version, interval_sec=self.cfg.interval_sec,
                   max_per_cycle=self.cfg.max_per_cycle, max_fails=self.cfg.max_fails, confirm=self.cfg.confirm, round=st.get("round"))
        if self.cfg.resubmit and self.cfg.confirm:
            self.ensure_successor()
        return -1

    def run(self, max_cycles: int | None = None, sleep: Callable[[float], None] = time.sleep) -> int:
        """마커·TERM·HALT·max_cycles 까지 주기를 반복한다."""
        rc = self.start()
        if rc != -1:
            return rc
        n = 0
        while True:
            m = self.files.marker()
            if m is not None:
                self.event("stopped", marker=str(m))
                self.state["status"] = "stopped"
                self.save()
                if m == self.files.stop:
                    self.cancel_successor()
                    return EXIT_OK
                return EXIT_HALTED
            if self.term:
                return self.interrupted()
            t0 = time.monotonic()
            try:
                rc2 = self.cycle()
            except Exception as e:                   # 예상 밖 오류 — 알리고 멈춘다
                import traceback
                traceback.print_exc()
                return self.halt(f"예상 밖 오류 {type(e).__name__} — 로그의 traceback 을 보고 고친 뒤 재개")
            if rc2 is not None:
                return rc2
            n += 1
            if self.term:
                return self.interrupted()
            if max_cycles is not None and n >= max_cycles:
                self.state["status"] = "idle"
                self.save()
                return EXIT_OK
            sleeping = self.cfg.fail_sleep_sec if int(self.state.get("consecutive_failures", 0)) > 0 else self.cfg.interval_sec
            self.wait(max(0.0, sleeping - (time.monotonic() - t0)), sleep)


# ---------------------------------------------------------------- status


def summarize(st: dict[str, Any], sq: str = "") -> list[str]:
    """상태 파일 → 사람이 읽는 줄들."""
    last = st.get("last") or {}
    stats = st.get("last_stats") or {}
    tot = st.get("totals") or {}
    rnd = st.get("round")
    owner = f"job {st.get('owner_job')}" + (f"({sq})" if sq else "") if st.get("owner_job") else "job 없음"
    out = [f"qc_retest [{st.get('mode')}] {st.get('status', 'new')} · {owner} · 주기 {st.get('cycles', 0):,} · 연속 실패 {st.get('consecutive_failures', 0)} · 갱신 {st.get('updated_at', '-')}",
           f"  마지막 주기 {last.get('now', '-')}: {last.get('status', '-')} · 모은 재시도 발화 {int(last.get('collected') or 0):,}"
           + ("(상한 초과 — 나머지는 다음 주기)" if last.get("overflow") else "")
           + (f" · 측정 {last['n_measured']:,}" if last.get("n_measured") is not None else ""),
           ("  열린 라운드: " + f"run {rnd.get('run_id') or '(plan 전)'} · {rnd['n']:,}건 · 시도 {rnd.get('attempts', 0)}") if rnd else "  열린 라운드: 없음",
           f"  누계: 라운드 {int(tot.get('rounds', 0)):,} · 측정 {int(tot.get('measured', 0)):,} · 읽기 오류 {int(tot.get('errors', 0)):,} · plan 에서 빠진 {int(tot.get('dropped', 0)):,}"]
    if stats:
        out.append(f"  재시도 발화 현황({stats.get('at')}): 전체 {stats.get('total', 0):,} · 합성 대기 {stats.get('planned', 0):,} · 재합성 실패 {stats.get('failed', 0):,}"
                   f" · 재검사 대기 {stats.get('waiting_retest', 0):,}"
                   + (f"(사슬 뒷고리 {stats['waiting_chain']:,} 포함)" if "waiting_chain" in stats else "")
                   + f" · 측정 완료 {stats.get('measured', 0):,} · 재불량(다시 재시도 요청됨) {stats.get('bad_again', 0):,}")
    else:
        out.append("  재시도 발화 현황: 아직 없음(첫 수집 전)")
    return out


def cmd_status(args: argparse.Namespace) -> int:
    """상태 파일을 보인다. `--live` 면 읽기 전용 DB(컨테이너)로 재시도 발화 현황을 새로 읽고 **재합성 지표 표**를 더한다. DB 를 쓰지 않는다."""
    files = Files(Path(args.state_dir), not args.dry_run)
    try:
        st = C.read_json(files.state)
    except ValueError as e:
        print(f"상태 파일을 읽을 수 없다 {files.state}: {e}")
        return EXIT_CONFIG
    if st is None and not args.live:
        print(f"상태 없음: {files.state}")
        return EXIT_OK
    st = st or {"mode": "DRY-RUN" if args.dry_run else "CONFIRM", "status": "new"}
    metrics, err = None, None
    if args.live:
        try:
            rt = Retest(build_cfg(args, confirm=not args.dry_run))
            st["last_stats"] = {**rt.collect(0, [])["stats"], "at": now_str()}
            metrics = rt.metrics()
        except (CollectError, C.ChainError, ValueError) as e:
            err = f"--live 실패: {e}"
    sq = "" if args.no_squeue or not st.get("owner_job") else C.job_state(str(st["owner_job"]), tries=1)
    mk = files.marker()
    if args.json:
        print(json.dumps({**st, "squeue": sq, "marker": str(mk) if mk else None, "metrics": metrics, "live_error": err}, ensure_ascii=False, default=str))
        return EXIT_OK
    print("\n".join(summarize(st, sq)))
    if metrics is not None:
        print("\n".join(render_metrics(metrics)))
    if err:
        print(f"  {err}")
    if mk:
        print(f"  정지 마커: {mk} — 원인을 확인한 뒤 사람이 지운다")
    return EXIT_OK


# ---------------------------------------------------------------- CLI


def add_common(ap: argparse.ArgumentParser) -> None:
    """run·status 공통 인자."""
    ap.add_argument("--project", default=os.environ.get("PROJECT") or str(PROJECT_DEFAULT))
    ap.add_argument("--state-dir", default=None, help="기본 <project>/output/qc_eval/retest")
    ap.add_argument("--env-file", default=None, help="기본 <project>/.env")
    ap.add_argument("--read-prefix", default="DB_RO_")
    ap.add_argument("--collect-image", default=os.environ.get("COLLECT_IMAGE", "synth-speech-dev:0.1"))
    ap.add_argument("--collect-timeout-sec", type=int, default=900)


def build_cfg(args: argparse.Namespace, confirm: bool) -> Cfg:
    """인자·환경 → Cfg. Raises: C.ChainError(값 오류)."""
    project = Path(args.project)
    env = os.environ
    job = env.get("SLURM_JOB_ID", "")
    run_cpus = int(env.get("RUN_CPUS") or env.get("SLURM_CPUS_PER_TASK") or 6)
    g = lambda k, d: getattr(args, k, d)   # noqa: E731 — status 는 run 전용 인자가 없다
    cfg = Cfg(
        project=project, state_dir=Path(args.state_dir or project / "output" / "qc_eval" / "retest"), eval_version=g("eval_version", EVAL_VERSION_DEFAULT),
        threshold_version=int(g("threshold_version", 1)), interval_sec=float(g("interval_sec", 600)), max_per_cycle=int(g("max_per_cycle", 5000)),
        max_fails=int(g("max_fails", 3)), fail_sleep_sec=float(g("fail_sleep_sec", 120)), round_timeout_sec=int(g("round_timeout_sec", 7200)),
        term_grace_sec=int(g("term_grace_sec", 90)), collect_timeout_sec=int(args.collect_timeout_sec), collect_image=args.collect_image, read_prefix=args.read_prefix,
        env_file=Path(args.env_file or project / ".env"), config=Path(g("config", None) or project / "config.yaml"),
        round_script=Path(g("round_script", None) or project / "slurm" / "qc_eval_gpu.sbatch"),
        successor_script=Path(g("successor_script", None) or project / "slurm" / "qc_retest.sbatch"), out_dir=Path(g("out_dir", None) or project / "output" / "qc"),
        run_cpus=run_cpus, confirm=confirm, notify_on=not g("no_notify", False) and env.get("NOTIFY_TEAMS", "1") != "0",
        resubmit=not g("no_resubmit", False) and bool(job), job=job or f"manual{os.getpid()}",
        node=env.get("SLURMD_NODENAME") or (os.uname().nodename.split(".")[0] if job else ""), job_name=env.get("SLURM_JOB_NAME", "qc-retest"),
        chain_time=env.get("CHAIN_TIME", ""))
    if not C.EV_RE.fullmatch(cfg.eval_version):
        raise C.ChainError(f"eval_version 은 1~32자 [A-Za-z0-9._-] 여야 한다: {cfg.eval_version!r}")
    if not C.PREFIX_RE.fullmatch(cfg.read_prefix):
        raise C.ChainError(f"read-prefix 형식: {cfg.read_prefix!r}")
    if min(cfg.max_per_cycle, cfg.max_fails, cfg.round_timeout_sec, cfg.term_grace_sec, cfg.collect_timeout_sec, cfg.run_cpus) < 1 or cfg.interval_sec < 0 or cfg.fail_sleep_sec < 0:
        raise C.ChainError("상한·시간 인자는 1 이상(interval·fail-sleep 은 0 이상)")
    return cfg


def cmd_run(args: argparse.Namespace) -> int:
    """`run` — 제어기를 시작한다."""
    try:
        cfg = build_cfg(args, confirm=args.confirm)
    except (C.ChainError, ValueError) as e:
        print(f"[qc_retest] 설정 오류: {e}", flush=True)
        return EXIT_CONFIG
    files = Files(cfg.state_dir, cfg.confirm)
    lock = hold_lock(files.lock)
    if lock is None:
        print(f"[qc_retest] 같은 모드의 도구가 이미 돈다(잠금 {files.lock})", flush=True)
        return EXIT_REFUSED
    try:
        try:
            rt = Retest(cfg)
        except ValueError as e:
            print(f"[qc_retest] 상태 파일을 읽을 수 없다: {e}", flush=True)
            return EXIT_CONFIG

        def on_term(signum: int, frame: Any) -> None:  # noqa: ARG001
            rt.term = True
            print(f"[qc_retest] 신호 {signum} — 도는 라운드를 멈추고 기록한다", flush=True)

        old = {sig: signal.signal(sig, on_term) for sig in (signal.SIGTERM, signal.SIGINT)}
        try:
            return rt.run(1 if args.once else args.max_cycles)
        finally:
            for sig, h in old.items():
                signal.signal(sig, h)
    finally:
        lock.close()


def main(argv: list[str] | None = None) -> int:
    """CLI."""
    ap = argparse.ArgumentParser(prog="qc_retest", description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="재검사 제어기(slurm/qc_retest.sbatch 안에서)")
    add_common(r)
    r.add_argument("--eval-version", default=os.environ.get("RETEST_EVAL_VERSION", EVAL_VERSION_DEFAULT))
    r.add_argument("--threshold-version", type=int, default=1, help="측정 임계판(한 eval_version = 한 판 — qc_eval plan 이 섞음을 거부한다)")
    r.add_argument("--interval-sec", type=float, default=600)
    r.add_argument("--max-per-cycle", type=int, default=5000, help="주기당 재검사에 넣는 발화 상한(넘치면 다음 주기 + 하루 한 번 Teams)")
    r.add_argument("--max-fails", type=int, default=3, help="연속 실패 이 횟수면 HALT")
    r.add_argument("--fail-sleep-sec", type=float, default=120)
    r.add_argument("--round-timeout-sec", type=int, default=7200)
    r.add_argument("--term-grace-sec", type=int, default=90)
    r.add_argument("--config", default=None, help="기본 <project>/config.yaml")
    r.add_argument("--round-script", default=None, help="기본 <project>/slurm/qc_eval_gpu.sbatch")
    r.add_argument("--successor-script", default=None, help="기본 <project>/slurm/qc_retest.sbatch")
    r.add_argument("--out-dir", default=None, help="qc_eval plan 산출물 폴더(기본 <project>/output/qc)")
    r.add_argument("--no-notify", action="store_true")
    r.add_argument("--no-resubmit", action="store_true", help="후속 job(afterany)을 내지 않는다")
    g = r.add_mutually_exclusive_group()
    g.add_argument("--once", action="store_true", help="한 주기만")
    g.add_argument("--max-cycles", type=int, default=None)
    r.add_argument("--confirm", action="store_true", help="실제로 plan/run 한다(없으면 dry-run — 읽기 전용 수집만)")
    s = sub.add_parser("status", help="마지막 주기·건수·재검사 대기·측정 완료·재불량")
    add_common(s)
    s.add_argument("--live", action="store_true", help="읽기 전용 DB(컨테이너)로 현황을 새로 읽고 재합성 지표 표를 더한다")
    s.add_argument("--dry-run", action="store_true", help="dry-run 상태 파일을 본다")
    s.add_argument("--json", action="store_true")
    s.add_argument("--no-squeue", action="store_true")
    mt = sub.add_parser("metrics", help="(컨테이너 안) 재합성 지표 — status --live 가 부른다")
    mt.add_argument("--config", required=True)
    mt.add_argument("--env-file", required=True)
    mt.add_argument("--read-prefix", default="DB_RO_")
    k = sub.add_parser("collect", help="(컨테이너 안) 재검사 대상 수집 — run 이 부른다")
    k.add_argument("--config", required=True)
    k.add_argument("--env-file", required=True)
    k.add_argument("--read-prefix", default="DB_RO_")
    k.add_argument("--limit", type=int, default=5000)
    k.add_argument("--exclude-file", default=None)
    args = ap.parse_args(argv)
    if args.cmd in ("collect", "metrics"):
        return cmd_collect(args)
    if args.cmd == "status":
        return cmd_status(args)
    return cmd_run(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
