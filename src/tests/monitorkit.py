'모니터링 테스트 도구'

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from lib import failures as canon_mod
from lib import monitor_queries as mq
from lib.config import parse_config
from lib.db import Db
from tests.conftest import write_ref_audio
from tests.dbkit import ENV_PREFIX, SCHEMA, mk_config_dict, write_config  # noqa: F401
from workflows import monitor_app

INFRA = "test-infra"
BINS = (0, 1, 2, 3, 4)

# 화자별 구간별 합성 초 (agg_speaker_bin.synth_sec)
SPK_BIN_SEC = {
    "spk_a": {0: 3600.0, 1: 7200.0, 2: 14400.0, 3: 7200.0, 4: 3600.0},   # 합 36000 s = 10 h
    "spk_b": {0: 1800.0, 1: 3600.0, 2: 7200.0, 3: 3600.0, 4: 1800.0},    # 합 18000 s = 5 h
    "spk_c": {},                                                         # 0 h (등록만)
}
SPK_UTTS = {"spk_a": 500, "spk_b": 250, "spk_c": 0}
SPK_BYTES = {"spk_a": 3_000_000_000, "spk_b": 1_500_000_000, "spk_c": 0}
CHEAP_UNQC_SEC = 3600.0          # spk_a bin 2 에 넣은 값
PASS_SEC = 1800.0
HOUR_ROWS = 4                    # agg_worker_hourly: 현재 시각 포함 최근 4개 시간대
HOUR_AUDIO_SEC = 7200.0
HOUR_OK, HOUR_FAIL, HOUR_BATCHES, HOUR_BYTES = 1000, 10, 20, 200_000_000
OLD_DAILY_SEC = 86400.0          # agg_daily 의 지난 날(오늘·어제 제외) 하루 24 시간
OLD_DAILY_OK, OLD_DAILY_FAIL = 30000, 300

# 작업 묶음 (batch_id → status)
SPK_META = {"spk_a": ("radio", "F", 0), "spk_b": ("podcast", "M", 0), "spk_c": ("radio", "F", 1)}   # 출처·성별·전화음
BATCH_STATUS = {200: "pending", 201: "pending", 202: "synth_running", 100: "synthesized", 101: "synthesized",
                102: "synthesized", 103: "qc_running", 104: "qc_done", 105: "failed", 106: "qc_failed"}


def run(db: Db, fn: Any) -> Any:
    """한 트랜잭션."""
    return db.call_with_retry(fn)


# 텍스트 재사용(R17, v4) 시드 — 샤드 (줄 수, 지나간 줄): 둘째·셋째는 한 바퀴를 넘었다(cursor > n_lines)
TEXT_SHARDS = ((1000, 2350), (500, 620), (200, 260))
TEXT_BASELINE, TEXT_INVALID, TEXT_DUP = 100, 70, 300
TEXT_TOTAL = sum(n for n, _ in TEXT_SHARDS)                      # 1700
TEXT_CONSUMED = sum(c for _, c in TEXT_SHARDS)                   # 3230
TEXT_ASSIGNED = TEXT_CONSUMED - TEXT_BASELINE - TEXT_INVALID - TEXT_DUP   # 장부가 맞는 값(버림 0)
TEXT_EXHAUSTED = 1               # spk_a 만 소진(exh_lines == 현재 줄 수 합) — spk_c 는 옛 값이라 해제된 상태, spk_b 는 NULL


def seed_texts(cur: Any, infra: str) -> None:
    """text_shards·planner_stats·planner_reuse·speaker_keys 를 장부가 맞게(버림 0) 넣는다."""
    for i, (n, c) in enumerate(TEXT_SHARDS):
        cur.execute("INSERT INTO text_shards (infra_id, uri, uri_hash, n_lines, cursor_line) VALUES (%s,%s,SHA1(%s),%s,%s)",
                    (infra, f"/t/{i}", f"/t/{i}", n, c))
    cur.execute("INSERT INTO planner_stats (infra_id, cursor_baseline, texts_assigned, texts_invalid) VALUES (%s,%s,%s,%s)",
                (infra, TEXT_BASELINE, TEXT_ASSIGNED, TEXT_INVALID))
    cur.execute("INSERT INTO planner_reuse (infra_id, texts_dup_skipped) VALUES (%s,%s)", (infra, TEXT_DUP))
    for spk, exh in (("spk_a", TEXT_TOTAL), ("spk_b", None), ("spk_c", TEXT_TOTAL - 200)):
        cur.execute("INSERT INTO speaker_keys (speaker_id, exh_lines) VALUES (%s,%s)", (spk, exh))


def seed_all(db: Db, storage_root: Path, infra: str = INFRA, with_files: bool = True) -> dict[str, Any]:
    """운영 중인 모습의 가짜 데이터를 넣는다. 반환: 테스트가 쓰는 보조 정보(now 등)."""
    storage_root.mkdir(parents=True, exist_ok=True)
    now: datetime = run(db, lambda cur: (cur.execute("SELECT NOW() AS n"), cur.fetchone()["n"])[1])
    hour0 = now.replace(minute=0, second=0, microsecond=0)
    blobs: dict[str, bytes] = {}
    for i, spk in enumerate(("spk_a", "spk_b", "spk_c")):          # 화자마다 길이가 달라 바이트도 다르다
        tmp = storage_root / f"_{spk}.flac"
        write_ref_audio(tmp, 0.2 + 0.1 * i)
        blobs[spk] = tmp.read_bytes()
        tmp.unlink()

    def go(cur: Any) -> None:
        # ---- 화자 + 구간별 집계
        for spk in ("spk_a", "spk_b", "spk_c"):
            blob = blobs[spk]
            cur.execute("INSERT INTO speakers (speaker_id, infra_id, ref_audio_path, ref_text, ref_duration_sec, active,"
                        " ref_audio_blob, ref_audio_sha256, ref_audio_format, ref_sample_rate, platform, gender_est,"
                        " phone_like, dnsmos_ovrl, select_batch) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,'flac',24000,%s,%s,%s,%s,%s)",
                        (spk, infra, f"/app/output/{spk}.flac", f"{spk} 의 참조 문장입니다.", 3.5,
                         0 if spk == "spk_c" else 1, blob, hashlib.sha256(blob).hexdigest(),
                         SPK_META[spk][0], SPK_META[spk][1], SPK_META[spk][2], 3.5, "example"))
            per = SPK_BIN_SEC[spk]
            n_ok = SPK_UTTS[spk]
            for b in BINS:
                sec = per.get(b, 0.0)
                cheap = CHEAP_UNQC_SEC if (spk == "spk_a" and b == 2) else 0.0
                passed = PASS_SEC if (spk == "spk_a" and b == 3) else 0.0
                cur.execute("INSERT INTO agg_speaker_bin (speaker_id, bin_id, infra_id, planned_sec, synth_sec,"
                            " synth_utts, file_bytes, cheap_pass_unqc_sec, qc_sec, pass_sec) VALUES"
                            " (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                            (spk, b, infra, 100.0 if spk == "spk_a" else 0.0, sec, n_ok // 5 if sec else 0,
                             SPK_BYTES[spk] // 5 if sec else 0, cheap, passed * 2, passed))
        # ---- 시간별 (오늘의 현재 시각 포함 최근 4개 시간대, 작업자 w1)
        for k in range(HOUR_ROWS):
            cur.execute("INSERT INTO agg_worker_hourly (hour, worker_id, infra_id, role, batches, utt_ok, utt_fail,"
                        " audio_sec, busy_sec, file_bytes) VALUES (%s,'w1',%s,'synth',%s,%s,%s,%s,%s,%s)",
                        (hour0 - timedelta(hours=k), infra, HOUR_BATCHES, HOUR_OK, HOUR_FAIL, HOUR_AUDIO_SEC, 100.0,
                         HOUR_BYTES))
        # ---- 일별: 오늘·어제의 '낡은' 값(planner 정지 상황) + 3~12일 전 정상값
        for d in range(0, 13):
            stale = d <= 1
            cur.execute("INSERT INTO agg_daily (day, infra_id, synth_sec, synth_utts, synth_fail, file_bytes, batches,"
                        " refreshed_at) VALUES (CURDATE() - INTERVAL %s DAY, %s, %s, %s, %s, %s, %s, NOW())",
                        (d, infra, 1.0 if stale else OLD_DAILY_SEC, 1 if stale else OLD_DAILY_OK,
                         0 if stale else OLD_DAILY_FAIL, 1000, 5))
        # ---- 작업 묶음
        for bid, st in BATCH_STATUS.items():
            done = st in ("synthesized", "qc_running", "qc_done")
            first = {100: 1001, 101: 2001}.get(bid, 9000 + bid * 10)
            last = {100: 1006, 101: 2003}.get(bid, first + 4)
            done_sql = {100: "NOW() - INTERVAL 5 MINUTE", 101: "NOW() - INTERVAL 30 MINUTE",
                        102: "NOW() - INTERVAL 3 HOUR"}.get(bid, "NOW() - INTERVAL 5 HOUR")
            cur.execute(
                "INSERT INTO batches (batch_id, infra_id, speaker_id, bin_id, n_utts, est_audio_sec, status, attempt,"
                " worker_id, node, gpu_index, first_utt_id, last_utt_id, claimed_at, heartbeat_at, synth_done_at,"
                " audio_sec, file_bytes, n_ok, n_failed, config_version) VALUES"
                f" (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,{'NOW()' if st == 'synth_running' else 'NULL'},NULL,"
                f"{done_sql if done else 'NULL'},%s,%s,%s,%s,%s)",
                (bid, infra, "spk_b" if bid == 101 else "spk_a", {100: 2, 101: 0, 102: 1}.get(bid, 3), last - first + 1,
                 600.0, st, 1, {100: "w1", 101: "w2"}.get(bid), "node-a", {100: "0", 101: "0"}.get(bid, "1"),
                 first, last, 600.0 if done else None, 5000 if done else None, last - first + 1 if done else None,
                 0 if done else None, "cfg"))
        # 처리량 계산용: 묶음 100(w1, 600 s 분량을 10 s 에) · 101(w2, 300 s 분량을 10 s 에)
        cur.execute("UPDATE batches SET claimed_at = synth_done_at - INTERVAL 10 SECOND, audio_sec=600, n_ok=5, n_failed=1"
                    " WHERE batch_id=100")
        cur.execute("UPDATE batches SET claimed_at = synth_done_at - INTERVAL 10 SECOND, audio_sec=300, n_ok=3, n_failed=0"
                    " WHERE batch_id=101")
        # ---- 발화 (묶음 100: 6개, 101: 3개)
        rows = [
            (1001, 100, 0, "spk_a", 2, "t1", "첫 번째 문장입니다.", 10, 2.0, "spk_a/100/1001.flac", 2.0, 5.5, 0, 700, -23.0),
            (1002, 100, 1, "spk_a", 2, "t2", "두 번째 문장입니다.", 10, 2.0, "spk_a/100/1002.flac", 2.5, 6.0, 0, 800, -22.0),
            (1003, 100, 2, "spk_a", 2, "t3", "세 번째 문장은 토큰 상한에 닿았습니다.", 20, 3.0, "spk_a/100/1003.flac", 3.0, 4.0, 1, 900, -24.0),
            (1004, 100, 3, "spk_a", 2, "t4", "네 번째 문장입니다.", 10, 2.0, "spk_a/100/1004.flac", 1.5, 7.0, 0, 600, -21.0),
            (2001, 101, 0, "spk_b", 0, "u1", "비 문장 하나.", 6, 1.0, "spk_b/101/2001.flac", 1.0, 6.0, 0, 500, -23.5),
            (2002, 101, 1, "spk_b", 0, "u2", "비 문장 둘.", 6, 1.0, "spk_b/101/2002.flac", 1.2, 6.2, 0, 500, -23.5),
        ]
        for (uid, bid, seq, spk, b, tid, text, nsyl, est, fp, dur, sps, hit, midsil, lufs) in rows:
            cur.execute("INSERT INTO utterances (utt_id, batch_id, seq, infra_id, speaker_id, bin_id, text_id, text,"
                        " n_syllables, est_sec, status, filepath, file_bytes, duration_sec, sample_rate, syl_per_sec,"
                        " hit_token_limit, token_cap, max_mid_sil_ms, lufs, synth_at) VALUES"
                        " (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'synthesized',%s,%s,%s,24000,%s,%s,300,%s,%s,NOW())",
                        (uid, bid, seq, infra, spk, b, tid, text, nsyl, est, fp, 5000, dur, sps, hit, midsil, lufs))
        cur.execute("INSERT INTO utterances (utt_id, batch_id, seq, infra_id, speaker_id, bin_id, text_id, text,"
                    " n_syllables, est_sec, status, error) VALUES (1005, 100, 4, %s,'spk_a',2,'t5','실패한 문장',10,2.0,"
                    "'failed','boom')", (infra,))
        cur.execute("INSERT INTO utterances (utt_id, batch_id, seq, infra_id, speaker_id, bin_id, text_id, text,"
                    " n_syllables, est_sec, status) VALUES (1006, 100, 5, %s,'spk_a',2,'t6','아직 계획만',10,2.0,'planned')",
                    (infra,))
        # 읽은 말(pron, v5): 1002 는 문장과 다른 발음열, 1003 은 문장과 같음(숨김), 1004 는 HTML 모양 글(escape 시험), 나머지는 NULL
        cur.execute("UPDATE utterances SET pron='두 번째 문장입니다 (읽은 말)' WHERE utt_id=1002")
        cur.execute("UPDATE utterances SET pron=text WHERE utt_id=1003")
        cur.execute("UPDATE utterances SET pron='<b>네 번째</b>' WHERE utt_id=1004")
        # ---- 작업자
        def worker(wid: str, role: str, node: str, gpu: str | None, proc: int | None, state: str, hb: int,
                   prog: int | None, batch: int | None = None, reason: str | None = None, started: int = 3600) -> None:
            cur.execute("INSERT INTO workers (worker_id, infra_id, role, node, gpu_index, proc_index, slurm_job_id, state,"
                        " current_batch_id, started_at, last_heartbeat, last_progress_at, stop_reason) VALUES"
                        " (%s,%s,%s,%s,%s,%s,'777',%s,%s,NOW() - INTERVAL %s SECOND,NOW() - INTERVAL %s SECOND,"
                        + ("NULL" if prog is None else "NOW() - INTERVAL %s SECOND") + ",%s)",
                        (wid, infra, role, node, gpu, proc, state, batch, started, hb)
                        + (() if prog is None else (prog,)) + (reason,))

        worker("w1", "synth", "node-a", "0", 1, "working", 5, 20, 202)
        worker("w2", "synth", "node-a", "0", 2, "working", 5, 2000)           # 멈춘 듯함(stall)
        worker("w3", "synth", "node-a", "1", 1, "working", 1000, 1000)        # 끊김(dead)
        worker("w4", "synth", "node-a", "1", 2, "idle", 3, None)              # 쉬는 중
        worker("w5", "synth", "node-a", "2", 1, "stopped", 100, 100, reason="sigterm")
        worker("wp", "planner", "node-cpu", None, None, "working", 2, None)   # planner: 진행 신호 없음(할 일이 충분해 쉬는 중) — 시작한 지 1시간이어도 멈춤이 아니다
        worker("w_old", "synth", "node-a", "3", 1, "stopped", 3 * 86400, None)  # 3일 전 — 화면에서 빠져야 함
        seed_texts(cur, infra)
    run(db, go)
    if with_files:
        for uid, spk, bid in ((1001, "spk_a", 100), (1002, "spk_a", 100), (1003, "spk_a", 100), (1004, "spk_a", 100),
                              (2001, "spk_b", 101), (2002, "spk_b", 101)):
            p = storage_root / spk / str(bid) / f"{uid}.flac"
            p.parent.mkdir(parents=True, exist_ok=True)
            write_ref_audio(p, 0.3)
    return {"now": now, "hour0": hour0, "storage_root": storage_root, "blobs": blobs}


# ---- 실패 탭(utt_failures) — 표는 원본 schema(v6, schema/synth_speech.sql)의 것을 그대로 쓴다. 시드만 INSERT 한다(est_sec·n_syllables 는 NOT NULL).
OTHER_INFRA = "other-infra"
# (utt_id, 분류, 에러, 재시도 상태, failed_at SQL, 노드, gpu, 작업자, 문장, 재시도 발화) — 오늘 칸은 자정 + n초라 언제 돌려도 「오늘」이다
FAILURE_ROWS = (
    (1005, "server_error", "boom", "none", "CURDATE() + INTERVAL 30 SECOND", "node-a", "0", "w1", "실패한 문장", None),
    (3001, "empty_audio", "empty audio", "none", "CURDATE() + INTERVAL 20 SECOND", "node-a", "1", "w3", "빈 소리가 난 문장입니다.", None),
    (3002, "empty_audio", "empty audio", "requested", "CURDATE() + INTERVAL 10 SECOND", "node-b", "0", "w6", "이미 요청한 문장입니다.", None),
    (3003, "timeout", "read timed out", "queued", "NOW() - INTERVAL 3 DAY", "node-b", "0", "w6", "합성 대기 중인 문장입니다.", None),
    (3004, "other", "<script>alert(1)</script>", "failed_again", "NOW() - INTERVAL 10 DAY", "node-a", "1", "w3",
     "<img src=x onerror=alert(1)>", None),
    (3005, "sample_rate", "sr 16000", "done", "NOW() - INTERVAL 5 DAY", "node-b", "0", "w6", "재시도에 성공한 문장입니다.", 1001),
    (3006, "server_error", "500 Internal", "none", "NOW() - INTERVAL 40 DAY", "node-b", "1", "w6", "아주 오래전에 실패한 문장입니다.", None),
)
# 읽은 말(pron, v5): 실패 탭 — 3001 은 문장과 다른 발음열, 3002 는 문장과 같음(숨김), 3004 는 HTML 모양 글(escape 시험), 나머지는 NULL
FAIL_PRON = {3001: "빈 소리가 난 문장입니다 (읽은 말)", 3002: "이미 요청한 문장입니다.", 3004: "<b>발음</b> & 'x'"}
FAIL_ORDER = [1005, 3001, 3002, 3003, 3005, 3004, 3006]          # 최신순(숨긴 행 3005 포함 — all=1 보기)
FAIL_VISIBLE = [1005, 3001, 3002, 3003, 3004, 3006]               # 기본 보기(처리할 일 목록): done(3005)은 숨긴다
FAIL_TODAY = {1005, 3001, 3002}
FAIL_7D = {1005, 3001, 3002, 3003}                                # 기본 보기 기준(3005 done 은 숨김)
FAIL_RETRYABLE = {1005, 3001, 3004, 3006}                       # retry_state 가 none·failed_again


def create_failures_table(db: Db) -> None:
    """utt_failures 를 **원본 schema 의 정의 그대로** 새로 만든다(이미 있으면 지우고) — v4 경로 시험·열 변경 시험 뒤 복원용."""
    from lib.db import split_sql
    ddl = [x for x in split_sql(SCHEMA.read_text(encoding="utf-8")) if re.match(r"CREATE TABLE IF NOT EXISTS utt_failures\b", x)]
    assert len(ddl) == 1, "schema 에서 utt_failures 정의를 찾지 못했다"
    run(db, lambda cur: cur.execute("DROP TABLE IF EXISTS utt_failures"))
    run(db, lambda cur: cur.execute(ddl[0]))


# 재시도 사슬·재시도 불가 시드(seed_failures 뒤에 더한다): (utt_id, 에러, 재시도 상태, failed_at SQL, 이어진 행) — 분류 키는 other, 노드 node-a
CHAIN_ROWS = (
    (4001, "boom", "failed_again", "NOW() - INTERVAL 1 HOUR", 4002),       # 숨김(이어진 행 4002 가 대표)
    (4002, "boom", "none", "NOW() - INTERVAL 50 MINUTE", None),            # 재시도 실패 1회째(위치 2)
    (4101, "boom", "failed_again", "NOW() - INTERVAL 2 HOUR", 4102),       # 숨김
    (4102, "boom", "failed_again", "NOW() - INTERVAL 110 MINUTE", 4103),   # 숨김
    (4103, "boom", "none", "NOW() - INTERVAL 100 MINUTE", None),           # 재시도 실패 2회째(위치 3)
    (4201, "boom", "failed_again", "NOW() - INTERVAL 3 HOUR", 4202),       # 숨김
    (4202, "boom", "requested", "NOW() - INTERVAL 170 MINUTE", None),      # 재시도 중(재시도로 생긴 행이 다시 요청됨)
    (4301, "boom", "done", "NOW() - INTERVAL 4 HOUR", 1002),               # 숨김(done) — 새 발화 1002 는 utt_failures 에 없다
    (3007, "재시도 불가: 화자 spk_x 비활성 | 원래: boom", "failed_again", "NOW() - INTERVAL 5 HOUR", None),   # 재시도 불가(retry_utt_id 없음)
    (5001, "boom", "failed_again", "NOW() - INTERVAL 6 HOUR", 5002),       # 서로를 가리키는 순환 — 둘 다 이어진 행이 있어 숨김, 무한 반복 없음
    (5002, "boom", "failed_again", "NOW() - INTERVAL 7 HOUR", 5001),
)
CHAIN_VISIBLE = {4002: ("failed", 2), 4103: ("failed", 3), 4202: ("running", 2), 3007: ("refused", 1)}
CHAIN_HIDDEN = {4001, 4101, 4102, 4201, 4301, 5001, 5002}


def seed_chains(db: Db, infra: str = INFRA) -> None:
    """seed_failures 뒤에 재시도 사슬·재시도 불가·순환 행을 더한다(utt_failures 만 — 문장은 없어도 목록에는 나온다)."""
    def go(cur: Any) -> None:
        for (uid, err, state, at_sql, succ) in CHAIN_ROWS:
            cur.execute("INSERT INTO utt_failures (utt_id, infra_id, batch_id, speaker_id, text_id, node, gpu, worker_id, error,"
                        " error_kind, est_sec, n_syllables, token_cap, failed_at, retry_state, retry_utt_id)"
                        f" VALUES (%s,%s,100,'spk_a',%s,'node-a','0','w1',%s,'other',2.0,5,300,{at_sql},%s,%s)",
                        (uid, infra, f"c{uid}", err, state, succ))
    run(db, go)


# 재시도 성공 사슬(seed_chains 뒤에 더한다): (utt_id, 재시도 상태, 이어진 행/새 발화) — 새 발화 1003·1004 는 seed_all 의 합성 성공 발화(파일 있음), 99998 은 없는 발화
SUCCESS_CHAIN_ROWS = (
    (4401, "failed_again", 4402), (4402, "done", 1003),                                  # 재시도 성공 2회째(앞행 4401 은 숨김)
    (4501, "failed_again", 4502), (4502, "failed_again", 4503), (4503, "done", 1004),    # 재시도 성공 3회째
    (4601, "done", 99998),                                                              # 성공이라 했지만 새 발화 행이 없다 — 소리를 찾을 수 없음
)
SUCCEEDED_LINES = {3005: 1, 4301: 1, 4402: 2, 4503: 3, 4601: 1}                          # 「재시도 성공」 필터의 줄 → N회째 (3005 는 seed_failures, 4301 은 seed_chains 의 done)


def seed_success_chains(db: Db, infra: str = INFRA) -> None:
    """seed_chains 뒤에 재시도 성공 사슬을 더한다(utt_failures 만). 기본 보기의 「처리할 실패」 건수는 변하지 않는다(전부 숨김·성공)."""
    def go(cur: Any) -> None:
        for (uid, state, succ) in SUCCESS_CHAIN_ROWS:
            cur.execute("INSERT INTO utt_failures (utt_id, infra_id, batch_id, speaker_id, text_id, node, gpu, worker_id, error,"
                        " error_kind, est_sec, n_syllables, token_cap, failed_at, retry_state, retry_utt_id)"
                        " VALUES (%s,%s,100,'spk_a',%s,'node-a','0','w1','boom','other',2.0,5,300,NOW() - INTERVAL %s MINUTE,%s,%s)",
                        (uid, infra, f"s{uid}", uid - 4000, state, succ))
    run(db, go)


def seed_failures(db: Db, infra: str = INFRA) -> None:
    """seed_all 뒤에 실패 행을 넣는다: 문장(utterances 의 failed 행)과 utt_failures 7행 + 다른 인프라 1행(9999, 문장 없음)."""
    def go(cur: Any) -> None:
        cur.execute("DELETE FROM utt_failures")
        cur.execute("DELETE FROM utterances WHERE utt_id BETWEEN 3001 AND 3006")             # 다시 넣어도 되도록(복원용)
        for (uid, kind, err, state, at_sql, node, gpu, wid, text, retry_utt) in FAILURE_ROWS:
            if uid != 1005:                                      # 1005 는 seed_all 이 이미 넣었다(문장 '실패한 문장')
                cur.execute("INSERT INTO utterances (utt_id, batch_id, seq, infra_id, speaker_id, bin_id, text_id, text,"
                            " n_syllables, est_sec, status, error) VALUES (%s,100,%s,%s,'spk_a',2,%s,%s,12,2.5,'failed',%s)",
                            (uid, uid - 3000 + 10, infra, f"f{uid}", text, err))
            cur.execute("INSERT INTO utt_failures (utt_id, infra_id, batch_id, speaker_id, text_id, node, gpu, worker_id, error,"
                        " error_kind, est_sec, n_syllables, token_cap, failed_at, retry_state, retry_utt_id)"
                        f" VALUES (%s,%s,100,'spk_a',%s,%s,%s,%s,%s,%s,2.5,12,300,{at_sql},%s,%s)",
                        (uid, infra, f"f{uid}", node, gpu, wid, err, kind, state, retry_utt))
        for uid, pron in FAIL_PRON.items():
            cur.execute("UPDATE utterances SET pron=%s WHERE utt_id=%s", (pron, uid))
        cur.execute("INSERT INTO utt_failures (utt_id, infra_id, batch_id, speaker_id, text_id, node, gpu, worker_id, error,"
                    " error_kind, est_sec, n_syllables, token_cap, failed_at, retry_state) VALUES"
                    " (9999,%s,900,'alien','x','node-x','0','wx','남의 인프라','other',1,1,1,NOW(),'none')", (OTHER_INFRA,))
    run(db, go)


# 실패한 소리(스키마 v6 `utt_failures.audio_path`) — 시드는 3001 과 3006 만 소리 파일을 갖고, 나머지(1005 · 3002 · 3003 · 3004 · 재시도 성공 3005 …)는 NULL 이다
FAIL_AUDIO = {3001: "_failed_audio/spk_a/100/3001.flac", 3006: "_failed_audio/spk_a/100/3006.flac"}


def has_audio_path_column(db: Db) -> bool:
    """시험 DB 의 utt_failures 에 audio_path 열이 있는가(원본 schema 가 v6 이면 있다)."""
    got = run(db, lambda cur: (cur.execute("SELECT COUNT(*) AS n FROM information_schema.COLUMNS WHERE TABLE_SCHEMA=DATABASE()"
                                           " AND TABLE_NAME='utt_failures' AND COLUMN_NAME='audio_path'"), cur.fetchone())[1])
    return int(got["n"]) > 0


def ensure_audio_path_column(db: Db) -> None:
    """v6 시험 DB — 원본 schema 에 audio_path 열이 없을 때만 계약 그대로(VARCHAR(255) NULL)로 ALTER 한다. 이미 있으면 원본 그대로 둔다."""
    if not has_audio_path_column(db):
        run(db, lambda cur: cur.execute("ALTER TABLE utt_failures ADD COLUMN audio_path VARCHAR(255) NULL"))


def drop_audio_path_column(db: Db) -> None:
    """v5 이하 시험 DB — audio_path 열이 있으면 지운다(원본 schema 가 v6 인 뒤에도 「열 없음」을 만들 수 있게)."""
    if has_audio_path_column(db):
        run(db, lambda cur: cur.execute("ALTER TABLE utt_failures DROP COLUMN audio_path"))


def seed_fail_audio(db: Db, storage_root: Path, paths: dict[int, str] | None = None, write_files: bool = True) -> dict[int, str]:
    """seed_failures 뒤에 v6 열을 보장하고 utt_failures.audio_path 를 채운다. 소리 파일은 storage_root 아래에 실제로 만든다(write_files).

    paths 기본값은 FAIL_AUDIO. 반환: 채운 {utt_id: 상대경로}."""
    ensure_audio_path_column(db)
    paths = dict(FAIL_AUDIO if paths is None else paths)
    for uid, rel in paths.items():
        run(db, lambda cur, rel=rel, uid=uid: cur.execute("UPDATE utt_failures SET audio_path=%s WHERE utt_id=%s", (rel, uid)))
        if write_files:
            f = storage_root / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            write_ref_audio(f, 0.3)
    return paths


def make_cfg(deadline: str | None = None, ttl: float = 0.0, **over: Any):
    """테스트용 AppConfig (monitoring.cache_refresh_sec=0 → 항상 새로 계산)."""
    d = mk_config_dict(Path("/tmp/unused"))
    d["monitoring"] = {"port": 8080, "cache_refresh_sec": ttl, "stall_after_sec": 600, "dead_after_sec": 180,
                       "sources": []}
    if deadline is not None:
        d["project"]["deadline"] = deadline
    for k, v in over.items():
        sec, _, key = k.partition("__")
        d[sec][key] = v
    import yaml
    return parse_config(yaml.safe_dump(d, allow_unicode=True, sort_keys=False))


def make_source(creds: Any, name: str = "test", infra_ids: tuple = (INFRA,), audio_root: str | None = None) -> monitor_app.Source:
    """읽기 전용 세션 DB 의 소스."""
    return monitor_app.Source(name, mq.MonitorDb(name, mq.make_readonly_db(creds, 2, 5.0), infra_ids, audio_root))


def make_app(cfg: Any, sources: list[monitor_app.Source], **kw: Any):
    """Flask 앱 (테스트 클라이언트로 호출)."""
    return monitor_app.create_app(cfg, sources, **kw)




MISSING = object()
CANON_NAMES = ("ACCEPT_REQUESTED", "ACCEPTABLE_SQL", "acceptable_params")
ACCEPT_STATE = "accept_requested"
ACCEPT_SQL_PARAM = ("error_kind IN (%s,%s,%s) AND audio_path IS NOT NULL AND audio_path <> '' AND retry_utt_id IS NULL AND retry_state IN ('none','failed_again')"
                    " AND (error IS NULL OR error NOT LIKE %s ESCAPE '!')")
ACCEPT_SQL_LITERAL = ("error_kind IN ('silent_audio','truncated_audio','runaway_tail') AND audio_path IS NOT NULL AND audio_path <> '' AND retry_utt_id IS NULL"
                      " AND retry_state IN ('none','failed_again') AND (error IS NULL OR LEFT(error, 4) <> '채택: ')")
ACCEPT_CONTRACT: dict[str, Any] = {"ACCEPT_REQUESTED": ACCEPT_STATE, "ACCEPTABLE_SQL": ACCEPT_SQL_PARAM,
                                   "acceptable_params": lambda: (*canon_mod.BAD_AUDIO_KINDS, canon_mod.like_escape(canon_mod.ACCEPT_PREFIX) + "%")}
ENUM_V6 = ("none", "requested", "queued", "done", "failed_again")


@contextmanager
def canon_patch(mode: str = "contract", **over: Any) -> Iterator[None]:
    """lib.failures 의 채택 정본 세 이름을 시험 동안 바꿔 끼운다. mode: 'contract'(계약 고정값) · 'absent'(셋 다 없음 = 파이프라인 반영 전). over: 이름별 덮어쓰기(MISSING 이면 그 이름만 없앤다).
    끝나면 원래대로(원래 없던 이름은 다시 없앤다)."""
    vals: dict[str, Any] = dict(ACCEPT_CONTRACT) if mode == "contract" else {}
    vals.update(over)
    saved = {n: getattr(canon_mod, n, MISSING) for n in CANON_NAMES}
    try:
        for n in CANON_NAMES:
            v = vals.get(n, MISSING)
            if v is MISSING:
                if hasattr(canon_mod, n):
                    delattr(canon_mod, n)
            else:
                setattr(canon_mod, n, v)
        yield
    finally:
        for n, v in saved.items():
            if v is MISSING:
                if hasattr(canon_mod, n):
                    delattr(canon_mod, n)
            else:
                setattr(canon_mod, n, v)


def set_accept_enum(db: Db, on: bool = True, state: str = ACCEPT_STATE) -> None:
    """시험 DB 의 utt_failures.retry_state ENUM 을 v7 모양(채택 요청 상태 포함, on=True) 또는 v6 모양(on=False)으로 바꾼다. 끌 때는 그 상태의 행이 없어야 한다."""
    vals = ENUM_V6 + ((state,) if on else ())
    run(db, lambda cur: cur.execute("ALTER TABLE utt_failures MODIFY retry_state ENUM(" + ",".join(f"'{v}'" for v in vals) + ") NOT NULL DEFAULT 'none'"))
