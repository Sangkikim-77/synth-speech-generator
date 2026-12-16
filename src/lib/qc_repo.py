"""품질 평가 표(qc_runs·qc_samples·qc_speaker_roll — 스키마 v8, LLD §3·§12-3)의 SQL 정본. 함수 = 1 트랜잭션 단위.

**쓰기는 qc_* 표뿐이다**(`QC_TABLES`) — utterances·batches·agg_speaker_bin 등 운영 합성 표에는 INSERT/UPDATE/DELETE 를 하지 않는다(구조: 읽기 연결은 세션 READ ONLY · 시험: 운영 표 지문 불변 + 쓰기 문장의 대상 표 검사 — LLD §12-3 「시험이 증명하는 범위」).
읽기(utterances·batches·speakers)는 `lib.qc_sampler` 가 읽기 전용 연결로 한다. 판정 열은 없다(D1) — 측정값과 측정 플래그만.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Sequence
from typing import Any

import pymysql

from lib.db import INIT_SQL, Db
from lib.qc_metrics import THRESHOLD_VERSION, THRESHOLDS

log = logging.getLogger(__name__)

QC_TABLES = ("qc_runs", "qc_samples", "qc_speaker_roll")
RUN_STATUSES = ("planned", "running", "done", "failed")
ARMS = ("base", "risk", "confirm")
BASE_ARMS = ("base", "confirm")   # 표본 비율(KPI)을 내는 암 — 기본 암의 비복원 제외는 이 암들의 기록만 본다(위험 암은 별도, QE1-01)
# qc_samples 의 측정 열(순서 = INSERT 순서). 키가 없는 행은 NULL.
MEASURE_COLS = ("cer", "cer_a", "cer_b", "cer_c", "len_ratio", "lead_extra_syl", "leak_sim", "leak_chance", "tail_missing_syl", "n_tok",
                "repeat_unit", "bad_flag", "leak_flag", "tail_flag", "repeat_flag", "collapse_flag", "empty_flag", "spk_sim", "asr_text",
                "read_error")
SAMPLE_COLS = ("run_id", "utt_id", "speaker_id", "arm", "stratum", "weight", *MEASURE_COLS, "threshold_version")
# Qwen3-ASR 앞머리(head-crop) 부가 열 — `qc_eval run --qwen-head` 일 때만 쓴다(DDL: README.md — 적용 전에는 켜지 않는다).
# MEASURE_COLS·SAMPLE_COLS 에 넣지 않는다: 넣으면 DDL 이 없는 DB 에서 기본(꺼짐) 경로의 INSERT 가 깨진다. 기존 Whisper 열·플래그와 의미가 섞이지 않는 별도 열이다.
QWEN_COLS = ("qwen_head_text", "qwen_head_status", "qwen_trunc", "qwen_lead_extra_syl", "qwen_leak_sim", "qwen_leak_chance", "qwen_dup", "qwen_leak_flag")
ER_NO_SUCH_TABLE = 1146


def open_reader(creds: Any, pool_size: int = 2, retry_max_sec: float = 120) -> Db:
    """읽기 전용 연결 풀 — 세션을 `transaction_read_only=1` 로 연다(MySQL 이 쓰기를 1792 로 거부 — root 도 마찬가지)."""

    def connect() -> Any:
        return pymysql.connect(host=creds.host, port=creds.port, user=creds.user, password=creds.password, database=creds.database,
                               charset="utf8mb4", autocommit=False, cursorclass=pymysql.cursors.DictCursor, connect_timeout=10,
                               read_timeout=900, init_command=INIT_SQL + ", transaction_read_only=1")

    return Db(creds, pool_size, retry_max_sec, connect=connect)


# ---------------------------------------------------------------- 라운드(qc_runs)


def create_run(db: Db, *, eval_version: str, kind: str, arm: str, design: dict[str, Any], n_planned: int,
               created_by: str | None = None, note: str | None = None) -> int:
    """qc_runs 에 `planned` 행을 만든다. 반환 run_id. Raises: ValueError(arm 이 ARMS 밖)."""
    if arm not in ARMS:
        raise ValueError(f"arm 은 {ARMS} 중 하나(받음: {arm!r})")

    def run(cur: Any) -> int:
        cur.execute("INSERT INTO qc_runs (eval_version, kind, arm, status, design, n_planned, created_by, note)"
                    " VALUES (%s, %s, %s, 'planned', %s, %s, %s, %s)",
                    (eval_version, kind, arm, json.dumps(design, ensure_ascii=False, default=str), int(n_planned), created_by, note))
        return int(cur.lastrowid)

    return db.call_with_retry(run)


def get_run(db: Db, run_id: int) -> dict[str, Any] | None:
    """qc_runs 한 행(design 은 dict 로). 없으면 None."""

    def run(cur: Any) -> dict[str, Any] | None:
        cur.execute("SELECT * FROM qc_runs WHERE run_id=%s", (run_id,))
        r = cur.fetchone()
        if r is None:
            return None
        d = r["design"]
        r["design"] = json.loads(d) if isinstance(d, str | bytes) else (d or {})
        return r

    return db.call_with_retry(run)


def run_threshold_versions(db: Db, eval_version: str) -> set[int]:
    """이 eval_version 의 라운드들에 못 박힌 측정 임계판(`design.threshold_version` — 키가 없는 라운드는 1). 라운드가 없으면 빈 집합.

    `qc_samples.threshold_version` 은 run 이 design 의 판으로만 쌓으므로 design 만 본다(표본 행 수백만을 훑지 않는다).
    """

    def run(cur: Any) -> set[int]:
        cur.execute("SELECT design FROM qc_runs WHERE eval_version=%s", (eval_version,))
        out: set[int] = set()
        for r in cur.fetchall():
            d = r["design"]
            d = (json.loads(d) if isinstance(d, str | bytes) else d) or {}
            out.add(int(d.get("threshold_version", THRESHOLD_VERSION)))
        return out

    return db.call_with_retry(run)


def set_run_status(db: Db, run_id: int, status: str, error: str | None = None, design_patch: dict[str, Any] | None = None) -> None:
    """상태 전이. running 이면 started_at(처음 한 번), done·failed 면 finished_at. design_patch 는 JSON_MERGE_PATCH 로 합친다. Raises: ValueError(status)."""
    if status not in RUN_STATUSES:
        raise ValueError(f"status 는 {RUN_STATUSES} 중 하나(받음: {status!r})")

    def run(cur: Any) -> None:
        cur.execute("UPDATE qc_runs SET status=%s, error=%s,"
                    " started_at=IF(%s='running', COALESCE(started_at, NOW()), started_at),"
                    " finished_at=IF(%s IN ('done','failed'), NOW(), NULL) WHERE run_id=%s", (status, error, status, status, run_id))
        if design_patch:
            cur.execute("UPDATE qc_runs SET design=JSON_MERGE_PATCH(COALESCE(design, JSON_OBJECT()), CAST(%s AS JSON)) WHERE run_id=%s",
                        (json.dumps(design_patch, ensure_ascii=False, default=str), run_id))

    db.call_with_retry(run)


def refresh_run_counts(db: Db, run_id: int) -> dict[str, int]:
    """qc_runs.n_measured·n_error 를 qc_samples 에서 다시 센다(멱등). 반환 {n_measured, n_error}."""

    def run(cur: Any) -> dict[str, int]:
        cur.execute("SELECT COUNT(*) AS n, COALESCE(SUM(read_error IS NOT NULL), 0) AS e FROM qc_samples WHERE run_id=%s", (run_id,))
        r = cur.fetchone()
        n, e = int(r["n"]), int(r["e"])
        cur.execute("UPDATE qc_runs SET n_measured=%s, n_error=%s WHERE run_id=%s", (n, e, run_id))
        return {"n_measured": n, "n_error": e}

    return db.call_with_retry(run)


# ---------------------------------------------------------------- 표본(qc_samples)


def insert_samples(db: Db, run_id: int, arm: str, rows: Sequence[dict[str, Any]], th_version: int = THRESHOLD_VERSION, qwen: bool = False) -> int:
    """측정 행을 한 트랜잭션에 멱등으로 쌓는다(PK (run_id, utt_id) — 같은 발화를 다시 넣으면 측정값만 갱신). 반환 넣은 행 수.

    rows 각 원소: utt_id·speaker_id·stratum·weight 필수 + MEASURE_COLS 중 있는 것(없으면 NULL). 판정 열은 없다.
    qwen=True 면 QWEN_COLS 8열도 함께 쓴다(행에 없는 것은 NULL). 기본 False 의 SQL·인자는 이 인자가 생기기 전과 한 글자도 다르지 않다(DDL 미적용 DB 에서도 돈다).
    """
    if not rows:
        return 0
    if th_version not in THRESHOLDS:
        raise ValueError(f"알 수 없는 threshold_version {th_version}")
    extra = QWEN_COLS if qwen else ()
    names = ", ".join((*SAMPLE_COLS, *extra))
    ph = ", ".join(["%s"] * (len(SAMPLE_COLS) + len(extra)))
    upd = ", ".join(f"{c}=VALUES({c})" for c in ("speaker_id", "arm", "stratum", "weight", *MEASURE_COLS, "threshold_version", *extra))
    args = [(run_id, int(r["utt_id"]), r["speaker_id"], arm, int(r.get("stratum", 0)), float(r.get("weight", 1.0)),
             *[r.get(c) for c in MEASURE_COLS], th_version, *[r.get(c) for c in extra]) for r in rows]

    def run(cur: Any) -> int:
        cur.executemany(f"INSERT INTO qc_samples ({names}) VALUES ({ph}) ON DUPLICATE KEY UPDATE {upd}, measured_at=NOW()", args)
        return len(args)

    return db.call_with_retry(run)


def missing_qwen_columns(db: Db) -> list[str]:
    """qc_samples 에 아직 없는 QWEN_COLS(DDL `README.md` 적용 확인 — `--qwen-head` 는 GPU 를 잡기 전에 이것이 빈 목록이어야 시작한다)."""
    have = db.call_with_retry(lambda cur: (cur.execute("SHOW COLUMNS FROM qc_samples"), {str(r["Field"]) for r in cur.fetchall()})[1])
    return [c for c in QWEN_COLS if c not in have]


def measured_in_run(db: Db, run_id: int) -> set[int]:
    """이 라운드에서 이미 쌓인 utt_id(읽기 실패 행도 — 재시도는 새 라운드로)."""
    return db.call_with_retry(lambda cur: (cur.execute("SELECT utt_id FROM qc_samples WHERE run_id=%s", (run_id,)),
                                           {int(r["utt_id"]) for r in cur.fetchall()})[1])


def measured_utts(db: Db, eval_version: str, speaker_id: str, arms: Sequence[str] | None = None) -> set[int]:
    """같은 eval_version 으로 이미 **성공적으로 잰**(read_error 없음) 이 화자의 utt_id — 표본 추출에서 비복원으로 제외한다.

    arms: 이 암들의 기록만 센다(None = 모든 암). **기본·확인 암 계획은 `BASE_ARMS` 만 넘긴다** — 위험 암 전수가 같은 eval_version 의 기본 암 풀을 비워 헤드라인 비율을 바꾸지 않게(QE1-01 · 제안서 §4-1).
    """
    sql = ("SELECT q.utt_id FROM qc_samples q FORCE INDEX (idx_speaker_run) JOIN qc_runs r ON r.run_id=q.run_id WHERE r.eval_version=%s AND q.speaker_id=%s AND q.read_error IS NULL")
    args: list[Any] = [eval_version, speaker_id]
    if arms is not None:
        if not arms:
            return set()
        sql += " AND q.arm IN (" + ", ".join(["%s"] * len(arms)) + ")"
        args += list(arms)
    return db.call_with_retry(lambda cur: (cur.execute(sql, args), {int(r["utt_id"]) for r in cur.fetchall()})[1])


def measured_among(db: Db, eval_version: str, utt_ids: Sequence[int], chunk: int = 500) -> set[int]:
    """주어진 utt_id 중 같은 eval_version 으로 이미 **성공적으로 잰**(read_error 없음) 것 — 어느 암이든(발화 지정 plan 의 비복원 제외: 같은 소리를 두 번 받아쓰지 않는다)."""
    out: set[int] = set()
    for i in range(0, len(utt_ids), chunk):
        part = [int(u) for u in utt_ids[i:i + chunk]]
        sql = ("SELECT DISTINCT q.utt_id FROM qc_samples q JOIN qc_runs r ON r.run_id=q.run_id WHERE r.eval_version=%s AND q.read_error IS NULL"
               f" AND q.utt_id IN ({', '.join(['%s'] * len(part))})")
        out |= db.call_with_retry(lambda cur, sql=sql, part=part: (cur.execute(sql, [eval_version, *part]), {int(r["utt_id"]) for r in cur.fetchall()})[1])
    return out


def last_measured_by_speaker(db: Db, eval_version: str) -> dict[str, Any]:
    """화자별 마지막 측정 시각(이 eval_version) — 오래 안 본 화자부터 도는 순서(`--order stale`)의 근거."""
    return db.call_with_retry(lambda cur: (cur.execute(
        "SELECT q.speaker_id AS s, MAX(q.measured_at) AS t FROM qc_samples q JOIN qc_runs r ON r.run_id=q.run_id"
        " WHERE r.eval_version=%s GROUP BY q.speaker_id", (eval_version,)), {r["s"]: r["t"] for r in cur.fetchall()})[1])


# ---------------------------------------------------------------- 화자 롤업(qc_speaker_roll)


def build_roll(db: Db, run_id: int, th_version: int = THRESHOLD_VERSION) -> int:
    """qc_samples → qc_speaker_roll (화자·암별 집계, 멱등 — 이미 있으면 갱신). 반환 화자 행 수.

    의심 표시(판정 아님): suspect_leak = 누출 ≥ 3 이고 우연 기대치(Σ leak_chance)의 3배 초과 · suspect_bad = n ≥ 10 이고 불량 발화율 ≥ 0.20. 임계는 THRESHOLDS[th_version].
    cer_mean 은 발화별 min(1, cer) 의 평균. 읽기 실패 행은 n 이 아니라 n_error 로 센다.
    """
    th = THRESHOLDS[th_version]

    def run(cur: Any) -> int:
        cur.execute(
            "INSERT INTO qc_speaker_roll (run_id, speaker_id, arm, n, n_error, weight_sum, n_bad, n_leak, n_tail, n_repeat, n_collapse, n_empty,"
            " cer_mean, spk_sim_mean, leak_chance_exp, suspect_leak, suspect_bad, threshold_version)"
            " SELECT run_id, speaker_id, MIN(arm), SUM(read_error IS NULL), SUM(read_error IS NOT NULL),"
            " COALESCE(SUM(IF(read_error IS NULL, weight, 0)), 0),"
            " COALESCE(SUM(bad_flag), 0), COALESCE(SUM(leak_flag), 0), COALESCE(SUM(tail_flag), 0), COALESCE(SUM(repeat_flag), 0),"
            " COALESCE(SUM(collapse_flag), 0), COALESCE(SUM(empty_flag), 0), AVG(LEAST(1, cer)), AVG(spk_sim),"
            " COALESCE(SUM(leak_chance), 0),"
            " (COALESCE(SUM(leak_flag), 0) >= %s AND COALESCE(SUM(leak_flag), 0) > %s * COALESCE(SUM(leak_chance), 0)),"
            " (SUM(read_error IS NULL) >= %s AND COALESCE(SUM(bad_flag), 0) / NULLIF(SUM(read_error IS NULL), 0) >= %s), %s"
            " FROM qc_samples WHERE run_id=%s GROUP BY run_id, speaker_id"
            " ON DUPLICATE KEY UPDATE n=VALUES(n), n_error=VALUES(n_error), weight_sum=VALUES(weight_sum), n_bad=VALUES(n_bad),"
            " n_leak=VALUES(n_leak), n_tail=VALUES(n_tail), n_repeat=VALUES(n_repeat), n_collapse=VALUES(n_collapse), n_empty=VALUES(n_empty),"
            " cer_mean=VALUES(cer_mean), spk_sim_mean=VALUES(spk_sim_mean), leak_chance_exp=VALUES(leak_chance_exp),"
            " suspect_leak=VALUES(suspect_leak), suspect_bad=VALUES(suspect_bad), threshold_version=VALUES(threshold_version), built_at=NOW()",
            (th["suspect_leak_min"], th["suspect_leak_ratio"], th["suspect_bad_min"], th["suspect_bad_rate"], th_version, run_id))
        return int(cur.rowcount)

    db.call_with_retry(run)
    return db.call_with_retry(lambda cur: (cur.execute("SELECT COUNT(*) AS n FROM qc_speaker_roll WHERE run_id=%s", (run_id,)),
                                           int(cur.fetchone()["n"]))[1])


def suspect_speakers(db: Db, run_id: int) -> list[str]:
    """이 라운드 롤업에서 의심(누출·불량 화자)으로 표시된 화자 — 다음 라운드 위험 화자 명단의 한 출처(`--risk-from-run`)."""
    return db.call_with_retry(lambda cur: (cur.execute(
        "SELECT DISTINCT speaker_id FROM qc_speaker_roll WHERE run_id=%s AND (suspect_leak=1 OR suspect_bad=1) ORDER BY speaker_id", (run_id,)),
        [r["speaker_id"] for r in cur.fetchall()])[1])


def table_counts(db: Db) -> dict[str, int]:
    """qc_* 표 행 수(롤백 dry-run 보고용). 표가 없으면 -1."""
    out: dict[str, int] = {}
    for t in QC_TABLES:
        try:
            out[t] = db.call_with_retry(lambda cur, t=t: (cur.execute(f"SELECT COUNT(*) AS n FROM {t}"), int(cur.fetchone()["n"]))[1])
        except pymysql.err.ProgrammingError as e:
            if e.args and e.args[0] == ER_NO_SUCH_TABLE:
                out[t] = -1
            else:
                raise
    return out


def chunked(seq: Sequence[Any], n: int) -> Iterable[Sequence[Any]]:
    """seq 를 n 개씩."""
    for i in range(0, len(seq), n):
        yield seq[i:i + n]
