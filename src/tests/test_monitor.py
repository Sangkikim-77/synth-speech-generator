'모니터링 API·페이지 통합 테스트'

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pymysql
import pytest

from lib import monitor_queries as mq
from lib.config import DbCreds
from lib.db import Db
from tests import monitorkit as kit
from tests.conftest import write_ref_audio
from tests.dbkit import ENV_PREFIX, create_database, drop_database, export_env, server_creds, write_config
from workflows import monitor_app

DEADLINE_DAYS = 91


@dataclass
class Env:
    """한 테스트의 앱·소스·시드 정보."""

    app: Any
    client: Any
    src: monitor_app.Source
    info: dict[str, Any]
    storage: Path
    tmp: Path

    def get(self, path: str, status: int = 200, **params: Any) -> Any:
        """GET → JSON (상태 코드 검사)."""
        r = self.client.get(path, query_string=params)
        assert r.status_code == status, (path, params, r.status_code, r.get_data(as_text=True)[:300])
        return r.get_json()


def _build(db: Db, tmp: Path, name: str = "storage", **kw: Any) -> Env:
    storage = tmp / name
    info = kit.seed_all(db, storage, **kw)
    deadline = (info["now"].date() + timedelta(days=DEADLINE_DAYS)).isoformat()
    cfg = kit.make_cfg(deadline=deadline)
    src = kit.make_source(db.creds, audio_root=str(storage))
    app = kit.make_app(cfg, [src], ref_roots=[storage])
    return Env(app, app.test_client(), src, info, storage, tmp)


@pytest.fixture
def env(mdb, tmp_path):
    """시드된 DB + 앱 (소스 1개)."""
    e = _build(mdb, tmp_path)
    yield e
    e.src.mdb.db.close()


def expected_daily(info: dict[str, Any]) -> dict[str, dict[str, float]]:
    """시드 상수에서 계산한 일별 기대값 — agg_daily 를 깔고, 오늘·어제는 시간별 합으로 덮어쓴다 (파이썬 계산)."""
    today: date = info["now"].date()
    out: dict[str, dict[str, float]] = {}
    for d in range(0, 13):
        stale = d <= 1
        out[(today - timedelta(days=d)).isoformat()] = {
            "sec": 1.0 if stale else kit.OLD_DAILY_SEC, "ok": 1 if stale else kit.OLD_DAILY_OK,
            "fail": 0 if stale else kit.OLD_DAILY_FAIL}
    fresh: dict[str, dict[str, float]] = {}
    for k in range(kit.HOUR_ROWS):
        day = (info["hour0"] - timedelta(hours=k)).date().isoformat()
        f = fresh.setdefault(day, {"sec": 0.0, "ok": 0, "fail": 0})
        f["sec"] += kit.HOUR_AUDIO_SEC
        f["ok"] += kit.HOUR_OK
        f["fail"] += kit.HOUR_FAIL
    out.update(fresh)
    return out


# ---------------------------------------------------------------- 상태 (R3)


def test_snapshot_values(env):
    """누적 합성 시간·목표 대비 %·작업 묶음 4그룹·저장 용량·실패율·오늘/어제가 시드와 일치 (KPI-MO-01 스키마 포함)."""
    d = env.get("/api/monitoring/snapshot")
    assert d["errors"] == [] and d["cached_at"]
    assert d["synth_h"] == pytest.approx(15.0)                                  # (36000 + 18000) s
    assert d["target_h"] == 1_000_000 and d["synth_pct"] == pytest.approx(15.0 / 1_000_000 * 100)
    assert d["credit_h"] == pytest.approx((kit.PASS_SEC + kit.CHEAP_UNQC_SEC) / 3600)
    assert d["file_bytes"] == 4_500_000_000 and d["utt_ok"] == 750
    assert d["bytes_per_h"] == pytest.approx(4.5e9 / 15.0)
    assert d["est_final_bytes"] == pytest.approx(4.5e9 / 15.0 * 1_000_000)      # 100만 시간이면 약 300 TB
    groups = {g["key"]: g for g in d["batch_groups"]}
    assert [(g["label"], g["n"]) for g in d["batch_groups"]] == [("대기", 2), ("합성 중", 1), ("완료", 5), ("실패", 2)]
    assert groups["done"]["detail"] == {"synthesized": 3, "qc_running": 1, "qc_done": 1}
    assert d["batch_status"]["pending"] == 2 and d["batch_status"]["qc_failed"] == 1
    exp = expected_daily(env.info)
    today, yday = env.info["now"].date(), env.info["now"].date() - timedelta(days=1)
    assert d["today_h"] == pytest.approx(exp[today.isoformat()]["sec"] / 3600)            # 낡은 agg_daily(1 s)가 아니라 시간별 합
    assert d["yesterday_h"] == pytest.approx(exp[yday.isoformat()]["sec"] / 3600)
    tot_ok = sum(v["ok"] for v in exp.values())
    tot_fail = sum(v["fail"] for v in exp.values())
    assert d["utt_fail"] == tot_fail and d["fail_rate"] == pytest.approx(tot_fail / (tot_ok + tot_fail))
    assert d["today_utt_ok"] == exp[today.isoformat()]["ok"]
    assert [b["infra_id"] for b in d["by_infra"]] == [kit.INFRA] and d["by_infra"][0]["synth_h"] == pytest.approx(15.0)
    assert d["by_infra"][0]["batch_status"]["synth_running"] == 1


def test_daily_values_and_params(env):
    """14일 연속(빠진 날 0)·오늘 표시·시간별로 덮어쓴 오늘 값·days 범위 검사."""
    d = env.get("/api/monitoring/daily", days=14)["days"]
    assert len(d) == 14 and d[-1]["today"] and d[-1]["date"] == env.info["now"].date().isoformat()
    exp = expected_daily(env.info)
    for row in d:
        e = exp.get(row["date"])
        if e is None:                                   # 13일 전: 시드에 없음 → 0
            assert row["synth_h"] == 0 and row["fail_rate"] is None
            continue
        assert row["synth_h"] == pytest.approx(e["sec"] / 3600) and row["utt_ok"] == e["ok"] and row["utt_fail"] == e["fail"]
        assert row["fail_rate"] == pytest.approx(e["fail"] / (e["ok"] + e["fail"]))
        assert row["by_infra"] == {kit.INFRA: pytest.approx(e["sec"] / 3600)}
    assert len(env.get("/api/monitoring/daily", days=3)["days"]) == 3
    for bad in ("0", "91", "abc", "-1"):
        assert "error" in env.get("/api/monitoring/daily", 400, days=bad)


# ---------------------------------------------------------------- 작업자 (R3)


def _procs(d: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {p["worker_id"]: p for n in d["nodes"] for g in n["gpus"] for p in g["procs"]}


def test_daemons_values(env):
    """노드 > GPU > 작업자, 상태, 마지막 신호 나이, 10분·1시간 처리량(실시간 배율), 실패율."""
    d = env.get("/api/monitoring/daemons")
    assert [n["node"] for n in d["nodes"]] == ["node-a", "node-cpu"]
    na, ncpu = d["nodes"]
    assert [g["gpu"] for g in na["gpus"]] == ["0", "1", "2"]                      # 3일 전 w_old(GPU 3)는 빠진다
    assert na["infra_ids"] == [kit.INFRA]
    assert ncpu["gpus"][0]["gpu"] is None and "CPU" in ncpu["gpus"][0]["label"]
    p = _procs(d)
    assert {k: v["status"] for k, v in p.items()} == {"w1": "green", "w2": "stall", "w3": "dead", "w4": "idle",
                                                    "w5": "stopped", "wp": "green"}
    assert "w_old" not in p
    assert 5 <= p["w1"]["age_sec"] < 30 and p["w1"]["current_batch_id"] == 202
    assert 1000 <= p["w3"]["age_sec"] < 1030                                      # 끊김 — 마지막 신호 1000초 전
    assert p["w2"]["progress_age_sec"] >= 2000 and p["w5"]["stop_reason"] == "sigterm"
    assert d["totals"] == {"green": 2, "stall": 1, "dead": 1, "idle": 1, "stopped": 1, "starting": 0, "stopping": 0}
    # 처리량: 묶음 100(w1) = 600 s 분량을 10 s 에 → ×60 (10분·1시간 모두), 묶음 101(w2) = 300 s 분량을 10 s → ×30 (1시간만)
    assert p["w1"]["w10"]["speed_x"] == pytest.approx(60.0) and p["w1"]["w60"]["speed_x"] == pytest.approx(60.0)
    assert p["w2"]["w10"]["speed_x"] is None and p["w2"]["w10"]["batches"] == 0
    assert p["w2"]["w60"]["speed_x"] == pytest.approx(30.0)
    assert p["w1"]["w60"]["fail_rate"] == pytest.approx(1 / 6)                    # 성공 5 · 실패 1
    assert p["w2"]["w60"]["fail_rate"] == 0.0
    g0 = na["gpus"][0]
    assert g0["w10"]["audio_h"] == pytest.approx(600 / 3600) and g0["w10"]["speed_x"] == pytest.approx(60.0)
    assert g0["w10"]["wall_x"] == pytest.approx(1.0)                              # 600 s 분량 / 600 s 벽시계
    assert g0["w60"]["audio_h"] == pytest.approx(900 / 3600) and g0["w60"]["speed_x"] == pytest.approx(900 / 20)
    assert g0["n_dead"] == 0 and na["gpus"][1]["n_dead"] == 1
    assert d["w60"]["audio_h"] == pytest.approx(900 / 3600) and d["dead_after_sec"] == 180 and d["stall_after_sec"] == 600
    assert d["visible_hours"] == mq.WORKER_VISIBLE_HOURS
    # 마지막 합성 완료 시각(데몬 카드 「마지막 완료」): 묶음 100(w1)은 5분 전, 101(w2)은 30분 전에 끝났다. 끝낸 묶음이 없으면 None
    from datetime import datetime
    now = datetime.strptime(d["server_time"], "%Y-%m-%d %H:%M:%S")
    done = {k: v["last_done_at"] for k, v in p.items()}
    assert done["w3"] is None and done["w4"] is None and done["wp"] is None
    assert 4 * 60 <= (now - datetime.strptime(done["w1"], "%Y-%m-%d %H:%M:%S")).total_seconds() <= 6 * 60 + 5
    assert 29 * 60 <= (now - datetime.strptime(done["w2"], "%Y-%m-%d %H:%M:%S")).total_seconds() <= 31 * 60 + 5


def test_listen_pron_shown_only_when_different_and_v4_has_no_error(env, mdb):
    """들어보기 「읽은 말」: v5 에서 pron 이 문장과 다르면 값이 오고(HTML 모양 글도 가공 없이 — escape 는 화면 몫), NULL·문장과 같으면 None.
    pron 열이 없는 v4 DB 에서는 오류 없이 None 이고 SQL 에 pron 이 들어가지 않는다. 실행한 utterances 쿼리는 모두 가드의 BETWEEN 꼴."""
    env.src.mdb.sql_log.clear()
    items = {i["utt_id"]: i for i in env.get("/api/monitoring/listen", limit=50)["items"]}
    assert items[1002]["pron"] == "두 번째 문장입니다 (읽은 말)" and items[1004]["pron"] == "<b>네 번째</b>"
    assert items[1003]["pron"] is None and items[1001]["pron"] is None and items[2001]["pron"] is None        # 같음·NULL → 숨김
    utt = [s for s in env.src.mdb.sql_log if re.search(r"\butterances\b", s, re.I)]
    assert utt and all(", pron FROM utterances WHERE utt_id BETWEEN %s AND %s" in s for s in utt)
    assert all(mq._UTT_OK_RE.fullmatch(s) for s in utt)
    mdb.call_with_retry(lambda cur: cur.execute("ALTER TABLE utterances DROP COLUMN pron"))
    try:
        env.src.mdb._cache.clear()
        env.src.mdb.sql_log.clear()
        old = {i["utt_id"]: i for i in env.get("/api/monitoring/listen", limit=50)["items"]}
        assert old and all(i["pron"] is None for i in old.values()) and old[1002]["text"]
        assert not [s for s in env.src.mdb.sql_log if "pron" in s.lower() and "information_schema" not in s.lower()]
    finally:
        mdb.call_with_retry(lambda cur: cur.execute("ALTER TABLE utterances ADD COLUMN pron TEXT NULL"))
        env.src.mdb._cache.clear()


def test_daemons_last_done_is_limited_to_the_visible_window(env, mdb):
    """「마지막 완료」는 최근 24시간(idx_synth_done 범위)에서만 찾는다: 25시간 전에 끝낸 묶음은 보이지 않고(None), 23시간 전은 보이며,
    더 오래된 묶음이 최신 값을 덮지 않는다. 범위를 없애면(전 기간 MAX) 이 시험이 깨진다."""
    from datetime import datetime

    def add(cur: Any) -> None:
        for bid, wid, hours in ((300, "w3", 25), (301, "w4", 23), (302, "w1", 26)):
            cur.execute("INSERT INTO batches (batch_id, infra_id, speaker_id, bin_id, n_utts, est_audio_sec, status, attempt, worker_id,"
                        " node, gpu_index, first_utt_id, last_utt_id, synth_done_at, audio_sec, n_ok, n_failed, config_version)"
                        " VALUES (%s,%s,'spk_a',2,1,1,'synthesized',1,%s,'node-a','1',%s,%s,NOW() - INTERVAL %s HOUR,1,1,0,'cfg')",
                        (bid, kit.INFRA, wid, 50000 + bid, 50000 + bid, hours))
    mdb.call_with_retry(add)
    d = env.get("/api/monitoring/daemons")
    p = _procs(d)
    now = datetime.strptime(d["server_time"], "%Y-%m-%d %H:%M:%S")
    ago = lambda s: (now - datetime.strptime(s, "%Y-%m-%d %H:%M:%S")).total_seconds() / 3600  # noqa: E731
    assert p["w3"]["last_done_at"] is None                                   # 25시간 전 완료뿐 → 「—」
    assert 22.9 <= ago(p["w4"]["last_done_at"]) <= 23.1
    assert ago(p["w1"]["last_done_at"]) < 0.2                                # 26시간 전 묶음이 5분 전 값을 덮지 않는다
    assert [s for s in env.src.mdb.sql_log if "MAX(synth_done_at)" in s and "synth_done_at >= %s" in s]


# ---------------------------------------------------------------- 마감 (R12)


def test_deadline_api(env):
    """마감 계산이 시드와 일치 (KPI-MO-06): 속도·필요 속도·도달일·구간별 부족. 목표 100만 시간(너무 느림)과 100시간 두 경우."""
    now = env.info["now"]
    hours24 = (now - env.info["hour0"]).total_seconds() / 3600 + (kit.HOUR_ROWS - 1)
    rate_day = kit.HOUR_ROWS * kit.HOUR_AUDIO_SEC / 3600 / hours24 * 24
    exp = expected_daily(env.info)
    days7 = [now.date() - timedelta(days=i) for i in range(1, 8)]
    sec7 = sum(exp[x.isoformat()]["sec"] for x in days7 if x.isoformat() in exp)

    d = env.get("/api/monitoring/deadline")                                  # 기본 목표 100만 시간
    assert d["rate_h_per_day"] == pytest.approx(rate_day, rel=0.02) and d["rate_basis_h"] == pytest.approx(hours24, rel=0.02)
    assert d["synth_h"] == pytest.approx(15.0) and d["remaining_h"] == pytest.approx(1_000_000 - 15.0)
    assert d["days_left"] == DEADLINE_DAYS and d["deadline"] == (now.date() + timedelta(days=DEADLINE_DAYS)).isoformat()
    assert d["required_h_per_day"] == pytest.approx((1_000_000 - 15.0) / DEADLINE_DAYS, rel=1e-9)
    assert d["rate_vs_required"] == pytest.approx(d["rate_h_per_day"] / d["required_h_per_day"], rel=1e-9)
    assert d["verdict"] == "behind"                                          # 하루 수십 시간으로는 마감 안에 못 끝남
    # 기대 도달일은 이 테스트가 따로 추정한 속도(rate_day)가 아니라 **API 가 돌려준 속도(rate_h_per_day)와 남은 시간(remaining_h)** 으로 계산한다 —
    # 수십 년 뒤 날짜를 ±1일로 맞추는 단언이라 속도 추정 오차(부하·시각)가 그대로 날짜 오차가 돼 간헐 실패했다(MR4-01). 단언의 의미(ETA = 남은 ÷ 속도)는 같다.
    api_rate = d["rate_h_per_day"]
    too_far = d["remaining_h"] / api_rate > 365 * 50                         # 50년이 넘으면 날짜 없이 '늦음'만 (시각에 따라 갈려 둘 다 허용)
    assert (d["eta_date"] is None) == too_far
    if not too_far:
        assert abs((date.fromisoformat(d["eta_date"]) - (now + timedelta(days=d["remaining_h"] / api_rate)).date()).days) <= 1
    assert d["rate7_days"] == 7 and d["rate7_h_per_day"] == pytest.approx(sec7 / 3600 / 7)
    assert d["credit_h"] == pytest.approx(1.5) and d["yield"] == pytest.approx(1.5 / 15.0)
    pb = {b["bin"]: b for b in d["per_bin"]}
    assert len(pb) == 6                                                    # 구간 5개 + 「범위 밖」(마지막 id + 1)
    total_h = sum(sum(v.values()) for v in kit.SPK_BIN_SEC.values()) / 3600
    for b in range(5):                                                     # 구간은 분포 표시 — 목표선(ratio·quota·deficit·pct)이 없다
        want = sum(v.get(b, 0.0) for v in kit.SPK_BIN_SEC.values()) / 3600
        assert pb[b]["synth_h"] == pytest.approx(want) and pb[b]["share"] == pytest.approx(want / total_h)
        assert not ({"ratio", "quota_h", "deficit_h", "pct"} & set(pb[b]))
    assert pb[5]["synth_h"] == 0.0 and pb[5]["hi_sec"] is None
    assert "deficit_h_total" not in d
    sp = d["speaker_spread"]                                              # KPI-SYS-11: 활성 화자(spk_a 10 h, spk_b 5 h; spk_c 는 비활성)
    assert (sp["n"], sp["min_h"], sp["max_h"], sp["spread_h"]) == (2, pytest.approx(5.0), pytest.approx(10.0), pytest.approx(5.0))
    assert sp["quota_h"] == kit.make_cfg().planner.target_hours_per_speaker and sp["within_limit"] is False
    bins = env.get("/api/monitoring/bins")["bins"]
    assert [b["id"] for b in bins] == [0, 1, 2, 3, 4, 5] and all("ratio" not in b for b in bins)
    assert bins[5] == {"id": 5, "lo_sec": 20.0, "hi_sec": None, "out_of_range": True}
    assert env.get("/api/monitoring/bins")["bins"][0]["id"] == 0

    cfg = kit.make_cfg(deadline=d["deadline"], project__target_hours=100)    # 목표 100시간 → 며칠 안에 도달
    c = kit.make_app(cfg, [env.src]).test_client()
    d2 = c.get("/api/monitoring/deadline").get_json()
    assert d2["target_h"] == 100 and d2["remaining_h"] == pytest.approx(85.0) and d2["verdict"] == "on_track"
    eta = now + timedelta(days=d2["remaining_h"] / d2["rate_h_per_day"])      # 서버가 돌려준 속도로(위 MR4-01 주석)
    assert abs((date.fromisoformat(d2["eta_date"]) - eta.date()).days) <= 1
    assert d2["eta_vs_deadline_days"] == (date.fromisoformat(d2["eta_date"]) - date.fromisoformat(d2["deadline"])).days < 0
    assert d2["required_h_per_day"] == pytest.approx(85.0 / DEADLINE_DAYS)
    assert d2["eta7_date"] == (now + timedelta(days=85.0 / (sec7 / 3600 / 7))).date().isoformat()
    assert d2["eta_credit_date"] is not None
    assert d2["speaker_spread"]["quota_h"] == kit.make_cfg().planner.target_hours_per_speaker and "quota_h" not in d2["per_bin"][0]
    assert "deficit_h_total" not in d2                                      # 구간 목표가 없다 — 목표 100시간은 전체 진행(remaining_h)으로만 본다


def _eta_app(env: Env, ttl: float = 0.0, **over: Any):
    """목표 100시간(며칠 안에 도달)·마감 있는 앱 — 같은 읽기 소스."""
    cfg = kit.make_cfg(deadline=(env.info["now"].date() + timedelta(days=DEADLINE_DAYS)).isoformat(), ttl=ttl, project__target_hours=100, **over)
    return kit.make_app(cfg, [env.src]).test_client()


def test_deadline_progress_fields_first_synth_day_config_priority_and_empty_tables(env, mdb):
    """deadline 응답의 새 필드: start_date·start_date_basis·days_elapsed·eta_days_left. 시작일 = 설정(config) 우선, 없으면 agg_daily 의 첫 합성일(first_synth) — 시드는 12일 전부터
    synth_sec>0 이라 13일째. agg_daily 가 비었거나 합성이 하루도 없으면(정리 직후) 오류 없이 None. 옛 필드(rate7_*·eta7_date·days_left)는 그대로."""
    today = env.info["now"].date()
    c = _eta_app(env)
    d = c.get("/api/monitoring/deadline").get_json()
    first = today - timedelta(days=12)
    assert (d["start_date"], d["start_date_basis"], d["days_elapsed"]) == (first.isoformat(), "first_synth", 13)
    assert d["eta_days_left"] == (date.fromisoformat(d["eta_date"]) - date.fromisoformat(d["today"])).days >= 0
    assert d["days_left"] == DEADLINE_DAYS and d["rate7_days"] == 7 and d["eta7_date"] and d["errors"] == []
    cfgd = _eta_app(env, project__start_date=(today - timedelta(days=3)).isoformat()).get("/api/monitoring/deadline").get_json()
    assert (cfgd["start_date"], cfgd["start_date_basis"], cfgd["days_elapsed"]) == ((today - timedelta(days=3)).isoformat(), "config", 4)
    sql = [q for q in env.src.mdb.sql_log if "MIN(day)" in q]
    assert sql and all(re.fullmatch(r"SELECT MIN\(day\) AS d FROM agg_daily WHERE synth_sec > 0 AND infra_id IN \(%s\)", q) for q in sql)      # 작은 집계표 한 번 — utterances 아님
    mdb.call_with_retry(lambda cur: cur.execute("UPDATE agg_daily SET synth_sec=0"))                       # 합성한 날이 하루도 없다
    z = c.get("/api/monitoring/deadline").get_json()
    assert z["start_date"] is None and z["start_date_basis"] is None and z["days_elapsed"] is None and z["errors"] == []
    mdb.call_with_retry(lambda cur: cur.execute("DELETE FROM agg_daily"))                                  # 집계표가 비었다
    e = c.get("/api/monitoring/deadline").get_json()
    assert e["start_date"] is None and e["days_elapsed"] is None and e["errors"] == []
    assert _eta_app(env, project__start_date=today.isoformat()).get("/api/monitoring/deadline").get_json()["days_elapsed"] == 1


def test_deadline_first_synth_day_is_reread_with_the_deadline_cache_cycle(env, mdb, monkeypatch):
    """시운전 기록을 지워 첫 합성일이 바뀌면 다음 캐시 갱신(deadline 캐시 TTL) 안에 새 값: 같은 주기 안에서는 낡은 값, TTL 이 지나면 새 값. 따로 오래 캐시하지 않는다."""
    c = _eta_app(env, ttl=60.0)
    first = c.get("/api/monitoring/deadline").get_json()
    assert first["days_elapsed"] == 13
    mdb.call_with_retry(lambda cur: cur.execute("DELETE FROM agg_daily WHERE day < CURDATE() - INTERVAL 5 DAY"))
    assert c.get("/api/monitoring/deadline").get_json()["days_elapsed"] == 13                              # 아직 같은 캐시 주기 — 낡은 값
    real = time.time
    monkeypatch.setattr(monitor_app.time, "time", lambda: real() + 61.0)                                    # TTL(60초) 경과
    assert c.get("/api/monitoring/deadline").get_json()["days_elapsed"] == 6                                # 새 첫 합성일(5일 전) 기준 6일째
    assert _eta_app(env).get("/api/monitoring/deadline").get_json()["days_elapsed"] == 6                    # 캐시 없는 앱은 바로 새 값


# ---------------------------------------------------------------- 들어보기 (R11)


def _ids(d: dict[str, Any]) -> list[int]:
    return [i["utt_id"] for i in d["items"]]


def test_listen_basic_shape_and_filters(env):
    """합성 성공 발화만, 최신 묶음 순, 화자·구간·묶음·토큰상한·점수 필터, 점수 필드."""
    d = env.get("/api/monitoring/listen")
    assert sorted(_ids(d)) == [1001, 1002, 1003, 1004, 2001, 2002]               # 실패(1005)·계획(1006) 제외
    assert [i["batch_id"] for i in d["items"]][:4] == [100] * 4                  # 최신 묶음(5분 전) 먼저
    it = next(i for i in d["items"] if i["utt_id"] == 1003)
    assert it["text"] == "세 번째 문장은 토큰 상한에 닿았습니다." and it["speaker_id"] == "spk_a" and it["bin"] == 2
    assert it["audio_url"] == "/audio/test/spk_a/100/1003.flac" and it["node"] == "node-a" and it["gpu"] == "0"
    sc = it["scores"]
    assert sc["duration_sec"] == 3.0 and sc["est_sec"] == 3.0 and sc["syl_per_sec"] == 4.0 and sc["hit_token_limit"] is True
    assert sc["token_cap"] == 300 and sc["lufs"] == -24.0 and sc["max_mid_sil_ms"] == 900 and sc["length_ratio"] == 1.0
    assert sorted(_ids(env.get("/api/monitoring/listen", speaker="spk_b"))) == [2001, 2002]
    assert sorted(_ids(env.get("/api/monitoring/listen", bin=2))) == [1001, 1002, 1003, 1004]
    assert sorted(_ids(env.get("/api/monitoring/listen", bin=0))) == [2001, 2002]
    assert sorted(_ids(env.get("/api/monitoring/listen", batch_id=101))) == [2001, 2002]
    assert _ids(env.get("/api/monitoring/listen", token_limit=1)) == [1003]
    assert sorted(_ids(env.get("/api/monitoring/listen", min_syl_per_sec=6))) == [1002, 1004, 2001, 2002]
    assert _ids(env.get("/api/monitoring/listen", max_syl_per_sec=5)) == [1003]
    assert sorted(_ids(env.get("/api/monitoring/listen", min_syl_per_sec=6, max_syl_per_sec=6.1))) == [1002, 2001]
    assert sorted(_ids(env.get("/api/monitoring/listen", min_duration_sec=2.5, max_duration_sec=3.0))) == [1002, 1003]
    assert len(env.get("/api/monitoring/listen", limit=2)["items"]) == 2
    assert env.get("/api/monitoring/listen", speaker="nobody")["items"] == []
    assert len(env.get("/api/monitoring/listen", shuffle=1)["items"]) == 6
    for k, v in (("limit", 51), ("limit", 0), ("speaker", "a/b"), ("min_syl_per_sec", "abc"), ("bin", "x"), ("batch_id", "-1")):
        assert "error" in env.get("/api/monitoring/listen", 400, **{k: v})


def test_listen_audio_roundtrip(env):
    """목록의 audio_url 을 그대로 요청하면 그 FLAC 이 온다 (오디오 + 대응 텍스트 pair)."""
    it = env.get("/api/monitoring/listen", batch_id=101)["items"][0]
    r = env.client.get(it["audio_url"])
    assert r.status_code == 200 and r.mimetype == "audio/flac"
    assert r.data == (env.storage / "spk_b" / "101" / f"{it['utt_id']}.flac").read_bytes()
    part = env.client.get(it["audio_url"], headers={"Range": "bytes=0-9"})            # 재생 중 이동(Range) 지원
    assert part.status_code == 206 and len(part.data) == 10


# ---------------------------------------------------------------- utterances 스캔 금지 (KPI-MO-03)


def _hit_all(env: Env) -> None:
    for path in ("snapshot", "daily", "daemons", "deadline", "bins", "speakers", "speaker_stats", "health", "failures"):
        env.get(f"/api/monitoring/{path}")


def test_no_utterance_scans(env):
    """집계 화면 쿼리는 utterances 를 건드리지 않고, 들어보기는 PK 범위(BETWEEN)만 쓴다 — 코드가 거부까지 한다."""
    log = env.src.mdb.sql_log
    log.clear()
    _hit_all(env)
    assert log and not [s for s in log if "utterances" in s.lower()]
    log.clear()
    env.get("/api/monitoring/listen", bin=2)
    utt_sqls = [s for s in log if re.search(r"\butterances\b", s, re.I)]
    assert utt_sqls and all(re.search(r"FROM utterances WHERE utt_id BETWEEN %s AND %s", s) for s in utt_sqls)
    assert not [s for s in utt_sqls if re.search(r"\b(COUNT|SUM|AVG|GROUP BY)\b", s, re.I)]
    m = env.src.mdb
    for bad in ("SELECT COUNT(*) FROM utterances", "SELECT * FROM utterances WHERE speaker_id=%s",
                "SELECT SUM(duration_sec) FROM utterances WHERE utt_id BETWEEN 1 AND 9",
                "SELECT * FROM batches b JOIN utterances u ON u.batch_id=b.batch_id",
                # 가드 우회 시도: 문장 어딘가에만 PK 범위가 있고 앞이나 뒤에 전체 스캔이 붙는 형태(UNION·GROUP BY·쉼표/NATURAL JOIN·DISTINCT)
                "SELECT text FROM utterances UNION ALL SELECT text FROM utterances WHERE utt_id BETWEEN %s AND %s",
                "SELECT text FROM utterances WHERE utt_id BETWEEN %s AND %s UNION ALL SELECT text FROM utterances",
                "SELECT text FROM utterances GROUP BY text UNION SELECT text FROM utterances WHERE utt_id BETWEEN %s AND %s",
                "SELECT a.text FROM utterances a, utterances b WHERE a.utt_id BETWEEN %s AND %s",
                "SELECT text FROM utterances NATURAL JOIN batches WHERE utt_id BETWEEN %s AND %s",
                "SELECT DISTINCT text FROM utterances WHERE utt_id BETWEEN %s AND %s",
                "SELECT text FROM utterances WHERE utt_id BETWEEN %s AND %s OR speaker_id='x'",
                "SELECT text FROM utterances WHERE utt_id BETWEEN %s AND %s GROUP BY text"):
        with pytest.raises(mq.UtteranceScanError):
            m.rows(bad, ["x"] * bad.count("%s") if "%s" in bad else None)
    assert m.rows("SELECT utt_id FROM utterances WHERE utt_id BETWEEN %s AND %s", [1001, 1006])
    # 들어보기가 실제로 내는 모양(점수 조건·무작위 정렬·개수 제한)은 계속 통과한다 — 위 listen 호출이 이미 실행했다


def test_listen_utterance_query_uses_pk_range(env):
    """들어보기가 보내는 utterances 쿼리의 실행 계획: 풀스캔(ALL)이 아니라 PK 범위(range)."""
    from tests import monitorkit  # noqa: F401
    sql = (f"EXPLAIN SELECT {mq.UTT_COLS} FROM utterances WHERE utt_id BETWEEN 1001 AND 1006 AND status='synthesized'"
           " ORDER BY RAND() LIMIT 6")
    plan = env.src.mdb.db.call_with_retry(lambda cur: (cur.execute(sql), cur.fetchall())[1])
    assert plan[0]["type"] == "range" and plan[0]["key"] == "PRIMARY"


# ---------------------------------------------------------------- /audio 경로 탈출 (KPI-MO-04)


def test_audio_path_traversal(env):
    """다양한 탈출 시도 12종은 전부 403/404 로 막히고, 비밀 내용은 한 글자도 나가지 않는다. 대조군(정상)은 200."""
    (env.tmp / "secret.flac").write_bytes(b"TOP-SECRET")
    (env.tmp / "storage2").mkdir()
    (env.tmp / "storage2" / "x.flac").write_bytes(b"TOP-SECRET")
    (env.storage / ".env").write_text("TOP-SECRET")
    (env.storage / "notes.txt").write_text("TOP-SECRET")
    (env.storage / "link.flac").symlink_to(env.tmp / "secret.flac")
    attempts = [
        "/audio/test/../secret.flac", "/audio/test/../../etc/passwd", "/audio/test/spk_a/../../secret.flac",
        "/audio/test/%2e%2e/secret.flac", "/audio/test/..%2fsecret.flac", "/audio/test/%2Fetc%2Fpasswd",
        "/audio/test/..%2Fstorage2%2Fx.flac", "/audio/test/link.flac", "/audio/test/.env", "/audio/test/notes.txt",
        "/audio/test/spk_a/100/1001.flac%00.txt", "/audio/test/..%5Csecret.flac", "/audio/test//etc/passwd",
        "/audio/test/spk_a",                                                       # 폴더
    ]
    for url in attempts:
        r = env.client.get(url)
        assert r.status_code in (301, 308, 400, 403, 404), (url, r.status_code)
        assert b"TOP-SECRET" not in r.data and b"root:" not in r.data, url
    assert sum(env.client.get(u).status_code == 403 for u in attempts) >= 10          # 대부분은 403 으로 명시 차단
    assert env.client.get("/audio/test/spk_a/100/1001.flac").status_code == 200       # 대조군: 정상 파일은 통과
    assert env.client.get("/audio/test/spk_a/100/9999.flac").status_code == 404
    assert env.client.get("/audio/nosuch/spk_a/100/1001.flac").status_code == 404
    assert env.client.post("/audio/test/spk_a/100/1001.flac").status_code == 405


def test_audio_disabled_when_no_audio_root(mdb, tmp_path):
    """audio_root 가 null 인 소스는 재생 비활성: 목록에 audio_url 없음, /audio 는 404."""
    kit.seed_all(mdb, tmp_path / "s")
    src = kit.make_source(mdb.creds, audio_root=None)
    app = kit.make_app(kit.make_cfg(), [src])
    c = app.test_client()
    assert all(i["audio_url"] is None for i in c.get("/api/monitoring/listen").get_json()["items"])
    assert c.get("/audio/test/spk_a/100/1001.flac").status_code == 404


# ---------------------------------------------------------------- 화자 (R16)


def test_speakers_api(env):
    """등록 화자 목록: 누적 합성 시간·구간별 비율·출처/성별/전화음·검색·정렬·쪽 나누기. 참조 음성 BLOB 은 목록에 싣지 않는다."""
    d = env.get("/api/monitoring/speakers")
    assert d["total"] == d["total_all"] == 3 and [i["speaker_id"] for i in d["items"]] == ["spk_a", "spk_b", "spk_c"]
    assert d["platforms"] == ["podcast", "radio"]
    a = d["items"][0]
    assert a["synth_h"] == pytest.approx(10.0) and a["ref_text"] == "spk_a 의 참조 문장입니다." and a["active"] is True
    assert a["bin_ratio"] == {"0": pytest.approx(0.1), "1": pytest.approx(0.2), "2": pytest.approx(0.4),
                              "3": pytest.approx(0.2), "4": pytest.approx(0.1), "5": 0.0}      # 이 화자의 구간 분포(목표 아님) + 범위 밖
    assert a["bin_h"]["2"] == pytest.approx(4.0) and a["planned_h"] == pytest.approx(500 / 3600)
    assert (a["platform"], a["gender"], a["phone_like"], a["dnsmos"], a["select_batch"]) == (
        "radio", "F", False, 3.5, "example")
    assert all(v == 0 for v in d["items"][2]["bin_ratio"].values()) and d["items"][2]["active"] is False
    assert not any("blob" in k or "ref_audio" in k for k in a)
    assert not [q for q in env.src.mdb.sql_log if "FROM speakers" in q and "ref_audio_blob" in q]
    ids = lambda **q: [i["speaker_id"] for i in env.get("/api/monitoring/speakers", **q)["items"]]  # noqa: E731
    assert ids(sort="synth_asc") == ["spk_c", "spk_b", "spk_a"]
    assert ids(q="SPK_B") == ["spk_b"] and ids(active=0) == ["spk_c"]
    assert ids(platform="podcast") == ["spk_b"] and ids(gender="F") == ["spk_a", "spk_c"] and ids(phone_like=1) == ["spk_c"]
    assert ids(phone_like=0) == ["spk_a", "spk_b"]
    pg = env.get("/api/monitoring/speakers", offset=1, limit=1)
    assert pg["total"] == 3 and [i["speaker_id"] for i in pg["items"]] == ["spk_b"]
    assert "error" in env.get("/api/monitoring/speakers", 400, limit=0)


def test_ref_audio_from_db(env, mdb):
    """DB 에 저장된 참조 음성(BLOB)을 화자 ID 로 한 명씩 읽어 재생 — 파일 경로를 쓰지 않는다. Range 지원."""
    for spk in ("spk_a", "spk_b", "spk_c"):
        r = env.client.get(f"/refaudio/db/test/{spk}")
        assert r.status_code == 200 and r.mimetype == "audio/flac" and r.data == env.info["blobs"][spk], spk
    assert len({env.info["blobs"][k] for k in env.info["blobs"]}) == 3                # 화자마다 다른 음성(대조군)
    part = env.client.get("/refaudio/db/test/spk_a", headers={"Range": "bytes=0-9"})
    assert part.status_code == 206 and part.data == env.info["blobs"]["spk_a"][:10]
    log = env.src.mdb.sql_log
    assert [q for q in log if "ref_audio_blob" in q and "WHERE speaker_id=%s" in q]       # PK 점조회
    assert env.client.get("/refaudio/db/test/nobody").status_code == 404
    assert env.client.get("/refaudio/db/test/..%2F..%2Fx").status_code == 404
    assert env.client.get("/refaudio/db/test/a%00b").status_code in (400, 404)
    assert env.client.get("/refaudio/db/nosuch/spk_a").status_code == 404
    # 인프라 범위 밖의 화자는 이 소스로는 보이지 않는다
    mdb.call_with_retry(lambda cur: cur.execute("UPDATE speakers SET infra_id='other' WHERE speaker_id='spk_b'"))
    assert env.client.get("/refaudio/db/test/spk_b").status_code == 404


def test_ref_audio_corrupt_blob_is_refused_like_the_worker(env, mdb):
    """MON-02: 모니터도 작업자와 같은 sha256 검증을 한다 — 손상된 BLOB 은 재생하지 않고 502(대조군: 멀쩡한 화자는 200)."""
    from lib.errors import SpeakerAudioError
    mdb.call_with_retry(lambda cur: cur.execute("UPDATE speakers SET ref_audio_sha256=%s WHERE speaker_id='spk_a'", ("0" * 64,)))
    r = env.client.get("/refaudio/db/test/spk_a")
    assert r.status_code == 502 and "손상" in r.get_data(as_text=True)
    assert r.data != env.info["blobs"]["spk_a"]
    assert env.client.get("/refaudio/db/test/spk_b").status_code == 200                      # 대조군
    with pytest.raises(SpeakerAudioError, match="sha256 불일치"):
        mq.ref_audio_of(env.src.mdb, "spk_a")


def test_legacy_schema_still_works(tmp_path, monkeypatch):
    """DB 구조가 이전 판(v1: 출처·성별·BLOB 열 없음)이어도 화자 화면이 죽지 않고, 참조 음성은 파일 경로로 폴백한다."""
    if server_creds() is None:
        pytest.skip("DB_TEST_HOST 미설정")
    db, creds = create_database()
    try:
        def v1(cur: Any) -> None:
            for col in ("ref_audio_blob", "ref_audio_sha256", "ref_audio_format", "ref_sample_rate", "platform", "gender_est",
                        "phone_like", "dnsmos_ovrl", "source_ref", "select_batch", "meta"):
                cur.execute(f"ALTER TABLE speakers DROP COLUMN {col}")
            cur.execute("UPDATE schema_meta SET v='1' WHERE k='schema_version'")
            cur.execute("INSERT INTO speakers (speaker_id, infra_id, ref_audio_path, ref_text, ref_duration_sec) VALUES"
                        " ('old1', %s, %s, '옛 참조 문장', 2.0), ('old2', %s, %s, '밖에 있는 음성', 2.0)",
                        (kit.INFRA, str(tmp_path / "refs" / "old1.flac"), kit.INFRA, str(tmp_path / "outside.flac")))
            cur.execute("INSERT INTO agg_speaker_bin (speaker_id, bin_id, infra_id, synth_sec) VALUES ('old1', 0, %s, 7200)", (kit.INFRA,))
        db.call_with_retry(v1)
        (tmp_path / "refs").mkdir()
        write_ref_audio(tmp_path / "refs" / "old1.flac", 0.2)
        write_ref_audio(tmp_path / "outside.flac", 0.2)
        app = kit.make_app(kit.make_cfg(), [kit.make_source(creds)], ref_roots=[tmp_path / "refs"])
        c = app.test_client()
        d = c.get("/api/monitoring/speakers").get_json()
        assert d["legacy_schema"] is True and [i["speaker_id"] for i in d["items"]] == ["old1", "old2"]
        old1 = d["items"][0]
        assert old1["platform"] == "" and old1["phone_like"] is None and old1["dnsmos"] is None and old1["synth_h"] == pytest.approx(2.0)
        ss = c.get("/api/monitoring/speaker_stats").get_json()                   # 요약 통계도 이전 판에서 죽지 않는다 — 없는 열은 비어 있고 안내
        assert ss["total"] == 2 and ss["gender"] == {"M": 0, "F": 0, "U": 2} and list(ss["platform_counts"].values()) == [0, 0, 0, 0]
        assert [(a["bucket"], a["n"]) for a in ss["age"] if a["n"]] == [("모름", 2)] and "meta" in ss["missing_cols"]               # meta 열이 없는 이전 판 DB 는 나이 전원 모름
        assert ss["phone"]["unknown"] == 2 and ss["dnsmos"]["n"] == 0 and ss["dnsmos"]["missing"] == 2
        assert {"platform", "gender_est", "phone_like", "dnsmos_ovrl"} <= set(ss["missing_cols"]) and ss["synth_h"]["max"] == pytest.approx(2.0)
        assert c.get("/refaudio/db/test/old1").status_code == 200                 # 파일 경로 폴백
        assert c.get("/refaudio/db/test/old2").status_code == 403                 # 허용 폴더 밖
        assert c.get("/api/monitoring/health").get_json()["sources"][0]["schema_version"] == 1
        assert all(c.get(f"/api/monitoring/{p}").status_code == 200 for p in ("snapshot", "daily", "daemons", "deadline", "listen"))
    finally:
        drop_database(db, creds)


def test_speaker_stats_values(env):
    """Speaker 현황: DB speakers 표(+ agg_speaker_bin 합)만으로 센 요약(등록된 화자 전체 — 활성 여부로 거르지 않는다). 시드 = 3명 · 남 1(spk_b)·여 2 · radio 2·podcast 1 ·
    전화음 1(spk_c) · 음질 3.5 · 길이 3.5초 · 합성 10h/5h/0h."""
    d = env.get("/api/monitoring/speaker_stats")
    assert d["total"] == 3 and not {"active", "inactive", "shown", "active_only"} & set(d)
    assert d["gender"] == {"M": 1, "F": 2, "U": 0}
    assert d["platform_counts"] == {"youtube": 0, "podcast": 1, "radio": 2, "nia": 0} and d["all"] == 3 and "platform" not in d
    assert [a["bucket"] for a in d["age"]] == list(mq.AGE_BUCKETS) and [(a["bucket"], a["n"]) for a in d["age"] if a["n"]] == [("모름", 3)]      # 시드는 meta 없음 → 전원 모름, 8칸·모름 맨 끝
    assert d["gender_src"] == {"label": 0, "est": 3}
    assert d["phone"] == {"yes": 1, "no": 2, "unknown": 0}
    for k, v in (("dnsmos", 3.5), ("ref_sec", 3.5)):
        assert (d[k]["n"], d[k]["missing"], d[k]["min"], d[k]["median"], d[k]["max"]) == (3, 0, v, v, v)
        assert sum(b["n"] for b in d[k]["bins"]) == 3
    assert d["dnsmos"]["bins"][9] == {"lo": 3.25, "hi": 3.5, "n": 0} and d["dnsmos"]["bins"][10]["n"] == 3   # 3.5 는 [3.5, 3.75) 구간
    assert (d["synth_h"]["min"], d["synth_h"]["median"], d["synth_h"]["max"]) == (0.0, pytest.approx(5.0), pytest.approx(10.0))
    assert sum(b["n"] for b in d["synth_h"]["bins"]) == 3 and d["missing_cols"] == []
    for q in ({"active": 1}, {"active": 0}):                                    # 옛 active 인자를 줘도 거르지 않는다(인자는 없어졌다)
        a = env.get("/api/monitoring/speaker_stats", **q)
        assert a["total"] == 3 and a["gender"] == d["gender"] and a["phone"] == d["phone"] and a["synth_h"]["min"] == 0.0


def _len_bins(env: Env) -> dict[str, Any]:
    """length_bin_share 를 직접 부른다(화면·API 는 지금 쓰지 않는다 — 재사용을 위해 남긴 함수와 쿼리의 시험)."""
    return mq.length_bin_share([mq.speaker_stats_facts(env.src.mdb)], monitor_app._bins_of(kit.make_cfg()))


def test_speaker_stats_length_bin_share_values(env, mdb):
    """길이 구간별 합성 비율: 구간별 합(시드 = 1.5·3·6·3·1.5 시간, 합 15h → 10·20·40·20·10%) · 구간 경계는 /bins 와 같다 ·
    비율 합 100% · 「범위 밖」 은 값이 있을 때만 · 구간 하나가 비어도(0h·0%) 합 100% · 목표 필드 없음."""
    lb = _len_bins(env)
    bins = env.get("/api/monitoring/bins")["bins"]
    assert lb["total_h"] == pytest.approx(15.0) and [b["bin"] for b in lb["bins"]] == [0, 1, 2, 3, 4]       # 범위 밖(5)은 값이 없어 싣지 않는다
    assert [(b["lo_sec"], b["hi_sec"]) for b in lb["bins"]] == [(x["lo_sec"], x["hi_sec"]) for x in bins[:5]]
    assert [b["hours"] for b in lb["bins"]] == [pytest.approx(x) for x in (1.5, 3.0, 6.0, 3.0, 1.5)]
    assert [b["share"] for b in lb["bins"]] == [pytest.approx(x) for x in (0.1, 0.2, 0.4, 0.2, 0.1)]
    assert sum(b["share"] for b in lb["bins"]) == pytest.approx(1.0) and all(set(b) == {"bin", "lo_sec", "hi_sec", "out_of_range", "hours", "share"} for b in lb["bins"])
    mdb.call_with_retry(lambda cur: cur.execute("UPDATE agg_speaker_bin SET synth_sec=0 WHERE bin_id=2"))      # 한 구간이 비었다
    lb = _len_bins(env)
    assert [b["bin"] for b in lb["bins"]] == [0, 1, 2, 3, 4] and lb["bins"][2]["hours"] == 0.0 and lb["bins"][2]["share"] == 0.0
    assert lb["total_h"] == pytest.approx(9.0) and sum(b["share"] for b in lb["bins"]) == pytest.approx(1.0)
    assert lb["bins"][1]["share"] == pytest.approx(3.0 / 9.0)
    mdb.call_with_retry(lambda cur: cur.execute("INSERT INTO agg_speaker_bin (speaker_id, bin_id, infra_id, synth_sec) VALUES ('spk_c', 5, %s, 3600)", (kit.INFRA,)))
    lb = _len_bins(env)                                                                                       # 범위 밖(25초 넘는 것) 에 1시간
    assert [b["bin"] for b in lb["bins"]] == [0, 1, 2, 3, 4, 5] and lb["bins"][5]["out_of_range"] is True and lb["bins"][5]["hi_sec"] is None
    assert lb["bins"][5]["hours"] == pytest.approx(1.0) and lb["total_h"] == pytest.approx(10.0) and sum(b["share"] for b in lb["bins"]) == pytest.approx(1.0)


def test_speaker_stats_length_bin_share_empty_db_and_query_shape(env, mdb):
    """합성이 하나도 없어도(집계표가 비어도) 오류 없이 합 0·비율 0. 구간 합은 집계표 GROUP BY bin_id 한 문장(utterances 안 읽음)."""
    mdb.call_with_retry(lambda cur: cur.execute("DELETE FROM agg_speaker_bin"))
    lb = _len_bins(env)
    assert lb["total_h"] == 0.0 and [b["bin"] for b in lb["bins"]] == [0, 1, 2, 3, 4] and all(b["hours"] == 0.0 and b["share"] == 0.0 for b in lb["bins"])
    log = env.src.mdb.sql_log
    log.clear()
    env.get("/api/monitoring/speaker_stats")          # 쿼리는 API 호출 때도 계속 실행된다(응답에는 싣지 않는다)
    assert [q for q in log if re.search(r"FROM agg_speaker_bin .*GROUP BY bin_id", q)] and not [q for q in log if re.search(r"\butterances\b", q, re.I)]


def test_speaker_stats_fail_block_values_and_definitions(env, mdb):
    """화자별 실패(DB): 처음 실패 = 재시도 사슬의 첫 행(나중에 성공해도 센다) · 해결 안 됨 = 실패 탭 기본 보기와 같은 정의(open) · 실패율 = 처음 실패 ÷ (성공 + 처음 실패,
    성공 = agg_speaker_bin.synth_utts 합 500) · 다른 인프라 행(alien)은 빠진다 · 분류 최다."""
    kit.seed_failures(mdb)
    kit.seed_chains(mdb)
    kit.seed_success_chains(mdb)
    f = mq.speaker_fail_view([{"fail": mq.speaker_fail_facts(env.src.mdb, dict(kit.SPK_UTTS))}])      # 화면·API 는 지금 쓰지 않는다 — 남겨 둔 함수를 직접 시험한다
    rows = mdb.call_with_retry(lambda cur: (cur.execute("SELECT utt_id, retry_utt_id, error_kind FROM utt_failures WHERE infra_id=%s", (kit.INFRA,)), cur.fetchall())[1])
    later = {r["retry_utt_id"] for r in rows if r["retry_utt_id"] is not None}
    heads = [r for r in rows if r["utt_id"] not in later]                                       # 시험 쪽 독립 계산
    assert f["has_table"] is True and f["first_total"] == len(heads) and 0 < len(heads) < len(rows)
    assert f["open_total"] == env.get("/api/monitoring/failures")["total_all"]                  # 해결 안 됨 = 실패 탭 기본 보기 건수(같은 정의)
    assert f["n_speakers"] == 1 and [r["speaker_id"] for r in f["top"]] == ["spk_a"]            # alien(다른 인프라)은 없다
    t = f["top"][0]
    assert t["first"] == len(heads) and t["open"] == f["open_total"] and t["ok"] == kit.SPK_UTTS["spk_a"]
    assert t["rate"] == pytest.approx(len(heads) / (kit.SPK_UTTS["spk_a"] + len(heads))) and f["rate"] == pytest.approx(len(heads) / (kit.SPK_UTTS["spk_a"] + kit.SPK_UTTS["spk_b"] + len(heads)))
    want: dict[str, int] = {}
    for r in heads:
        want[r["error_kind"]] = want.get(r["error_kind"], 0) + 1
    assert t["kinds"] == [{"kind": k, "n": n} for k, n in sorted(want.items(), key=lambda kv: (-kv[1], kv[0]))[:2]]
    assert "fail" not in env.get("/api/monitoring/speaker_stats")                                  # API 응답에는 싣지 않는다


def test_speaker_stats_fail_block_empty_and_no_table(env, monkeypatch):
    """실패 0건이면 합 0·빈 표, 표가 없는 DB(v4)면 has_table=False 로 알린다(오류 없음). utterances 는 읽지 않는다."""
    ok = dict(kit.SPK_UTTS)
    log = env.src.mdb.sql_log
    log.clear()
    d = mq.speaker_fail_view([{"fail": mq.speaker_fail_facts(env.src.mdb, ok)}])
    assert d["has_table"] is True and d["first_total"] == 0 and d["top"] == [] and d["open_share"] is None
    assert not [q for q in log if re.search(r"\butterances\b", q, re.I)] and [q for q in log if "FROM utt_failures" in q]
    from lib import monitor_failures as mf
    monkeypatch.setattr(mf, "failure_columns", lambda m: set())                                # 표가 없는 DB(v4)처럼 보이게 한다 — 공유 시험 DB 의 표는 지우지 않는다
    assert mq.speaker_fail_view([{"fail": mq.speaker_fail_facts(env.src.mdb, ok)}])["has_table"] is False


def test_speaker_stats_api_runs_no_failure_queries_and_has_no_fail_field(env):
    """③ 화자별 실패는 화면에서 뺐고 호출도 끊었다: speaker_stats 호출은 utt_failures 를 읽지 않고 응답에 fail 필드가 없다."""
    log = env.src.mdb.sql_log
    log.clear()
    d = env.get("/api/monitoring/speaker_stats")
    assert "fail" not in d and not [q for q in log if "utt_failures" in q]
    assert not [q for q in log if "synth_utts" in q]                                            # 실패율용 합도 더 읽지 않는다


def test_speaker_stats_platform_filter_api(env, mdb):
    """출처 필터 인자 platform=radio,nia: 품질 3개 통계만 그 출처 화자(합집합)로 다시 센다 · 맨 위(화자 수·성별·출처)와 화자별 실패는 전체 · 칩별 화자 수 ·
    소문자 그대로/별칭 처리 · 모르는 값은 400 · 화자 0명 출처는 n=0."""
    def setv(cur: Any) -> None:
        for sid, dn, ref in (("spk_a", 3.0, 4.0), ("spk_b", 4.0, 5.0), ("spk_c", 2.0, 6.0)):
            cur.execute("UPDATE speakers SET dnsmos_ovrl=%s, ref_duration_sec=%s WHERE speaker_id=%s", (dn, ref, sid))
    mdb.call_with_retry(setv)                                                                   # spk_a·spk_c = radio(spk_c 전화음), spk_b = podcast
    all_ = env.get("/api/monitoring/speaker_stats")
    assert all_["platform_counts"] == {"youtube": 0, "podcast": 1, "radio": 2, "nia": 0} and all_["filter"] == {"platforms": [], "n": 3}
    r = env.get("/api/monitoring/speaker_stats", platform="radio")
    assert r["filter"] == {"platforms": ["radio"], "n": 2} and r["phone"] == {"yes": 1, "no": 1, "unknown": 0}
    assert (r["dnsmos"]["min"], r["dnsmos"]["median"], r["dnsmos"]["max"]) == (2.0, pytest.approx(2.5), 3.0) and (r["ref_sec"]["min"], r["ref_sec"]["median"], r["ref_sec"]["max"]) == (4.0, pytest.approx(5.0), 6.0)
    assert r["platform_counts"] == all_["platform_counts"] and r["all"] == all_["all"] == 3         # 칩별 화자 수·전체 수는 필터와 무관(전체 기준)
    assert r["total"] == 2 and r["gender"] == {"M": 0, "F": 2, "U": 0} and r["gender_src"] == {"label": 0, "est": 2}      # 맨 위 박스(화자 수·성별)는 선택을 따른다
    assert [(a["bucket"], a["n"]) for a in r["age"] if a["n"]] == [("모름", 2)] and sum(a["n"] for a in r["age"]) == 2
    u = env.get("/api/monitoring/speaker_stats", platform="radio,nia")                           # nia 는 화자 0명 — 합집합이라 radio 와 같다
    assert u["filter"] == {"platforms": ["radio", "nia"], "n": 2} and u["dnsmos"] == r["dnsmos"]
    p = env.get("/api/monitoring/speaker_stats", platform="Podcast, RADIO")                      # 대소문자·공백 허용
    assert p["filter"] == {"platforms": ["podcast", "radio"], "n": 3} and p["dnsmos"]["max"] == 4.0
    e = env.get("/api/monitoring/speaker_stats", platform="nia")
    assert e["filter"] == {"platforms": ["nia"], "n": 0} and e["dnsmos"]["n"] == 0 and e["total"] == 0 and e["all"] == 3 and e["gender"] == {"M": 0, "F": 0, "U": 0} and sum(a["n"] for a in e["age"]) == 0
    assert env.get("/api/monitoring/speaker_stats", platform="yt")["filter"] == {"platforms": ["youtube"], "n": 0}      # 별칭
    assert env.client.get("/api/monitoring/speaker_stats?platform=a%20b!").status_code == 400                  # 이름 모양이 아니면 400
    assert env.get("/api/monitoring/speaker_stats", platform="no_such_src")["filter"] == {"platforms": ["no_such_src"], "n": 0}      # 모르는 출처 이름은 0명(DB 값이 늘 수 있어 이름 목록으로 막지 않는다)
    assert env.get("/api/monitoring/speaker_stats", platform=",")["filter"]["platforms"] == []


def n_label(env: Env, plat: str) -> dict[str, int]:
    """선택(출처)에 든 화자 중 NIA 라벨(label)과 분류기 추정(est) 수."""
    return env.get("/api/monitoring/speaker_stats", platform=plat)["gender_src"]


def test_speaker_stats_age_buckets_from_meta_key_only(env, mdb):
    """나이 8칸: speakers.meta 의 age_bucket 키 하나만 SQL 로 뽑는다(meta 전체를 읽지 않는다). 키 있음·키 없음·8개 밖의 값·JSON null·meta NULL → 값이 8개 안이면 그 칸, 아니면 모름.
    0명 칸도 응답에 있고, 모름이 맨 끝이며, 출처 선택은 나이 칸에도 적용된다."""
    def setm(cur: Any) -> None:
        cur.execute("UPDATE speakers SET meta=%s WHERE speaker_id='spk_a'", ('{"age_bucket": "20대", "age_raw": "27", "big": "' + "x" * 2000 + '"}',))   # radio
        cur.execute("UPDATE speakers SET meta=%s WHERE speaker_id='spk_b'", ('{"other": 1}',))                                                          # podcast: 키 없음
        cur.execute("UPDATE speakers SET meta=%s WHERE speaker_id='spk_c'", ('{"age_bucket": "외계인"}',))                                              # radio: 8개 밖의 값
        for sid, meta in (("spk_d", None), ("spk_e", '{"age_bucket": null}'), ("spk_f", '{"age_bucket": "60대 이상"}')):
            cur.execute("INSERT INTO speakers (speaker_id, infra_id, ref_audio_blob, ref_audio_sha256, platform, meta) VALUES (%s, %s, 'x', %s, 'radio', %s)",
                        (sid, kit.INFRA, "0" * 64, meta))
    mdb.call_with_retry(setm)
    log = env.src.mdb.sql_log
    log.clear()
    d = env.get("/api/monitoring/speaker_stats")
    sel = [q for q in log if re.search(r"FROM speakers\b", q) and "SHOW" not in q]
    assert sel and all("JSON_UNQUOTE(JSON_EXTRACT(meta, '$.age_bucket')) AS age_bucket" in q for q in sel)
    assert not [q for q in sel if re.search(r"\bmeta\b", q.replace("JSON_EXTRACT(meta, '$.age_bucket')", ""))]                  # meta 열 자체는 따로 읽지 않는다
    assert [(a["bucket"], a["n"]) for a in d["age"]] == [("어린이", 0), ("10대", 0), ("20대", 1), ("30대", 0), ("40대", 0), ("50대", 0), ("60대 이상", 1), ("모름", 4)]
    assert d["total"] == sum(a["n"] for a in d["age"]) == 6
    r = env.get("/api/monitoring/speaker_stats", platform="radio")                                    # radio = a(20대) c(모름) d(모름) e(모름) f(60대 이상)
    assert [(a["bucket"], a["n"]) for a in r["age"] if a["n"]] == [("20대", 1), ("60대 이상", 1), ("모름", 3)] and r["total"] == 5
    assert [(a["bucket"], a["n"]) for a in env.get("/api/monitoring/speaker_stats", platform="podcast")["age"] if a["n"]] == [("모름", 1)]


def test_speaker_stats_dynamic_platform_chips_with_nia_prefix(env, mdb):
    """DB 에 nia_539·nia_96·처음 보는 값이 들어오면: 칩(platform_counts)이 DB 값에서 늘어나고 nia_ 는 nia 하나로 묶이며 필터가 같은 규칙으로 센다(맨 위 박스는 전체)."""
    def setp(cur: Any) -> None:
        for sid, pl in (("spk_a", "nia_539"), ("spk_b", "nia_96"), ("spk_c", "Extra-Src")):
            cur.execute("UPDATE speakers SET platform=%s WHERE speaker_id=%s", (pl, sid))
    mdb.call_with_retry(setp)
    d = env.get("/api/monitoring/speaker_stats")
    assert list(d["platform_counts"].items()) == [("youtube", 0), ("podcast", 0), ("radio", 0), ("nia", 2), ("extra-src", 1)]
    assert d["total"] == d["all"] == 3
    assert n_label(env, "nia") == {"label": 2, "est": 0} and n_label(env, "extra-src") == {"label": 0, "est": 1}                # NIA(nia_ 접두)는 라벨, 그 밖은 추정
    n = env.get("/api/monitoring/speaker_stats", platform="nia")
    assert n["filter"] == {"platforms": ["nia"], "n": 2} and n["dnsmos"]["n"] == 2
    e = env.get("/api/monitoring/speaker_stats", platform="Extra-Src")                                                 # 대소문자 무관
    assert e["filter"] == {"platforms": ["extra-src"], "n": 1}
    assert env.get("/api/monitoring/speaker_stats", platform="radio")["filter"]["n"] == 0                              # 고정 칩이 0명이어도 칩은 남는다


# ---------------------------------------------------------------- 들어보기 개편: 화자 목록·세부·문장 쪽 나누기


def _set_quality(mdb: Any) -> None:
    """시드 화자 3명의 음질·참조 길이를 서로 다르게: a(radio·F) 3.0/4.0 · b(podcast·M) 4.0/5.0 · c(radio·F·전화음) 2.0/6.0."""
    def go(cur: Any) -> None:
        for sid, dn, ref in (("spk_a", 3.0, 4.0), ("spk_b", 4.0, 5.0), ("spk_c", 2.0, 6.0)):
            cur.execute("UPDATE speakers SET dnsmos_ovrl=%s, ref_duration_sec=%s WHERE speaker_id=%s", (dn, ref, sid))
    mdb.call_with_retry(go)


def _ls(env: Env, **q: Any) -> dict[str, Any]:
    return env.get("/api/monitoring/listen_speakers", **q)


def test_listen_speakers_filters_sort_and_pages(env, mdb):
    """화자 선정: 출처(단일)·성별(M·F·U)·전화음만·품질 정렬(값 없는 화자는 항상 뒤, 같은 값은 ID 순) · 20명씩 쪽 나누기(offset·limit≤50) · 칩별 화자 수(전체 기준) · 잘못된 인자 400."""
    _set_quality(mdb)
    ids = lambda **q: [i["speaker_id"] for i in _ls(env, **q)["items"]]  # noqa: E731
    d = _ls(env)
    assert [i["speaker_id"] for i in d["items"]] == ["spk_a", "spk_b", "spk_c"] and d["total"] == d["all"] == 3 and d["limit"] == 20 and d["offset"] == 0      # 기본 = 화자 ID 순
    a = d["items"][0]
    assert (a["source"], a["platform"], a["gender"], a["dnsmos"], a["ref_sec"], a["phone_like"]) == ("test", "radio", "F", 3.0, 4.0, False) and a["ref_text"] == "spk_a 의 참조 문장입니다." and a["ref_cut"] is False and a["age"] == "모름"      # 목록은 BLOB 을 싣지 않고, 참조 문장은 이 쪽 화자만 PK 로 읽어 싣는다
    bins = env.get("/api/monitoring/bins")["bins"]
    assert d["bins"] == bins and a["bin_h"] == [pytest.approx(x) for x in (1.0, 2.0, 4.0, 2.0, 1.0, 0.0)] and d["items"][2]["bin_h"] == [0.0] * 6      # 구간 막대 값(시간) = 집계표, 합성 없는 화자는 전부 0
    assert d["age_counts"] == {"어린이": 0, "10대": 0, "20대": 0, "30대": 0, "40대": 0, "50대": 0, "60대 이상": 0, "모름": 3}
    assert d["platform_counts"] == {"youtube": 0, "podcast": 1, "radio": 2, "nia": 0} and d["gender_counts"] == {"M": 1, "F": 2, "U": 0}
    assert ids(platform="radio") == ["spk_a", "spk_c"] and ids(platform="podcast") == ["spk_b"] and ids(platform="nia") == [] and ids(platform="RADIO") == ["spk_a", "spk_c"]
    assert ids(gender="F") == ["spk_a", "spk_c"] and ids(gender="M") == ["spk_b"] and ids(gender="U") == []
    assert ids(phone=1) == ["spk_c"] and ids(phone=1, platform="podcast") == [] and ids(platform="radio", gender="F", phone=1) == ["spk_c"]
    assert ids(sort="dnsmos_desc") == ["spk_b", "spk_a", "spk_c"] and ids(sort="dnsmos_asc") == ["spk_c", "spk_a", "spk_b"]
    assert ids(sort="ref_desc") == ["spk_c", "spk_b", "spk_a"] and ids(sort="ref_asc") == ["spk_a", "spk_b", "spk_c"]
    assert ids(platform="radio", sort="dnsmos_desc") == ["spk_a", "spk_c"] and ids(gender="F", sort="ref_desc") == ["spk_c", "spk_a"]       # 조합
    mdb.call_with_retry(lambda cur: cur.execute("UPDATE speakers SET dnsmos_ovrl=NULL WHERE speaker_id='spk_a'"))
    assert ids(sort="dnsmos_desc") == ["spk_b", "spk_c", "spk_a"] and ids(sort="dnsmos_asc") == ["spk_c", "spk_b", "spk_a"]               # 값 없는 화자는 정렬 방향과 무관하게 뒤
    p1, p2, p3 = _ls(env, limit=2), _ls(env, limit=2, offset=2), _ls(env, limit=2, offset=3)                                      # 쪽 나누기 경계
    assert [i["speaker_id"] for i in p1["items"]] == ["spk_a", "spk_b"] and p1["total"] == 3 and [i["speaker_id"] for i in p2["items"]] == ["spk_c"] and p3["items"] == [] and p3["total"] == 3
    assert [i["speaker_id"] for i in _ls(env, limit=50)["items"]] == ["spk_a", "spk_b", "spk_c"]
    for bad in ({"limit": 51}, {"limit": 0}, {"offset": -1}, {"offset": 100001}, {"platform": "a b"}, {"gender": "X"}, {"sort": "bad"}, {"phone": 2}, {"limit": "x"}):
        assert env.client.get("/api/monitoring/listen_speakers", query_string=bad).status_code == 400, bad


def test_listen_speakers_dynamic_chips_and_nia_prefix(env, mdb):
    """DB 값이 늘어도(nia_539 · nia_96 · 처음 보는 값) 칩이 DB 값에서 생기고 nia_ 는 nia 에 묶이며, 성별 U 는 DB 값 기준으로 센다."""
    def go(cur: Any) -> None:
        for sid, pl, g in (("spk_a", "nia_539", "M"), ("spk_b", "nia_96", "weird"), ("spk_c", "Extra-Src", "F")):
            cur.execute("UPDATE speakers SET platform=%s, gender_est=%s WHERE speaker_id=%s", (pl, g, sid))
    mdb.call_with_retry(go)
    d = _ls(env)
    assert list(d["platform_counts"].items()) == [("youtube", 0), ("podcast", 0), ("radio", 0), ("nia", 2), ("extra-src", 1)] and d["gender_counts"] == {"M": 1, "F": 1, "U": 1}
    assert [i["speaker_id"] for i in _ls(env, platform="nia")["items"]] == ["spk_a", "spk_b"] and [i["platform"] for i in _ls(env, platform="nia")["items"]] == ["nia", "nia"]
    assert [i["speaker_id"] for i in _ls(env, platform="extra-src")["items"]] == ["spk_c"] and [i["speaker_id"] for i in _ls(env, gender="U")["items"]] == ["spk_b"]


def test_speaker_detail_values_and_errors(env, mdb):
    """선택한 화자 세부: 참조 문장(PK 점조회) · 출처·성별·음질·길이·전화음 · 누적 합성 시간·발화 수(집계표) · 길이 구간별 합성 비율(이 화자만, 합 100%) ·
    처음 실패(이 화자만 — 실패 0건이면 0) · 없는 화자 404 · 잘못된 ID 400 · BLOB·utterances 안 읽음."""
    _set_quality(mdb)
    kit.seed_failures(mdb)
    kit.seed_chains(mdb)
    kit.seed_success_chains(mdb)
    log = env.src.mdb.sql_log
    log.clear()
    d = env.get("/api/monitoring/speaker_detail", speaker="spk_a")
    assert not [q for q in log if re.search(r"\butterances\b", q, re.I) or "ref_audio_blob" in q]
    assert (d["speaker_id"], d["source"], d["platform"], d["gender"], d["dnsmos"], d["ref_sec"], d["phone_like"]) == ("spk_a", "test", "radio", "F", 3.0, 4.0, False)
    assert d["ref_text"] == "spk_a 의 참조 문장입니다." and d["synth_h"] == pytest.approx(10.0) and d["synth_utts"] == kit.SPK_UTTS["spk_a"]
    lb = d["length_bins"]
    assert lb["total_h"] == pytest.approx(10.0) and [b["bin"] for b in lb["bins"]] == [0, 1, 2, 3, 4] and [b["hours"] for b in lb["bins"]] == [pytest.approx(x) for x in (1.0, 2.0, 4.0, 2.0, 1.0)]
    assert [b["share"] for b in lb["bins"]] == [pytest.approx(x) for x in (0.1, 0.2, 0.4, 0.2, 0.1)] and sum(b["share"] for b in lb["bins"]) == pytest.approx(1.0)
    rows = mdb.call_with_retry(lambda cur: (cur.execute("SELECT utt_id, retry_utt_id FROM utt_failures WHERE infra_id=%s AND speaker_id='spk_a'", (kit.INFRA,)), cur.fetchall())[1])
    later = {r["retry_utt_id"] for r in rows if r["retry_utt_id"] is not None}
    heads = [r for r in rows if r["utt_id"] not in later]
    f = d["fail"]
    assert f["has_table"] is True and f["first_total"] == len(heads) > 0 and f["rate"] == pytest.approx(len(heads) / (kit.SPK_UTTS["spk_a"] + len(heads)))
    assert f["open_total"] == env.get("/api/monitoring/failures")["total_all"] and "top" not in f and len(f["kinds"]) <= 2          # 해결 안 됨 = 실패 탭 기본 보기와 같은 정의
    b = env.get("/api/monitoring/speaker_detail", speaker="spk_b")                                  # 실패 없는 화자
    assert b["fail"]["first_total"] == 0 and b["fail"]["open_total"] == 0 and b["fail"]["kinds"] == [] and b["synth_utts"] == kit.SPK_UTTS["spk_b"]
    c = env.get("/api/monitoring/speaker_detail", speaker="spk_c")                                  # 합성이 없는 화자
    assert c["synth_utts"] == 0 and c["synth_h"] == 0.0 and c["length_bins"]["total_h"] == 0.0 and all(x["share"] == 0.0 for x in c["length_bins"]["bins"])
    assert env.client.get("/api/monitoring/speaker_detail?speaker=nobody").status_code == 404 and env.client.get("/api/monitoring/speaker_detail?speaker=alien").status_code == 404
    for bad in ("", "../x", "a b", "x" * 200):
        assert env.client.get("/api/monitoring/speaker_detail", query_string={"speaker": bad}).status_code == 400, bad


def _seed_speaker_utts(mdb: Any, speaker: str = "spk_p", n_batches: int = 7, per: int = 5, base: int = 50000, platform: str = "radio") -> list[list[int]]:
    """화자 하나에 작업 묶음 n_batches 개 × 합성 문장 per 개를 넣는다(묶음 k 는 k 가 클수록 최근). 반환: 묶음별 utt_id 목록(오래된 묶음부터)."""
    out: list[list[int]] = []

    def go(cur: Any) -> None:
        cur.execute("INSERT INTO speakers (speaker_id, infra_id, ref_text, ref_audio_blob, ref_audio_sha256, platform, gender_est) VALUES (%s,%s,'참조','x',%s,%s,'F')",
                    (speaker, kit.INFRA, "0" * 64, platform))
        for k in range(n_batches):
            first = base + k * 100
            ids = [first + i for i in range(per)]
            out.append(ids)
            cur.execute("INSERT INTO batches (batch_id, infra_id, speaker_id, bin_id, n_utts, est_audio_sec, status, attempt, node, gpu_index, first_utt_id, last_utt_id,"
                        " synth_done_at, audio_sec, file_bytes, n_ok, n_failed, config_version) VALUES"
                        " (%s,%s,%s,1,%s,10,'synthesized',1,'node-p','0',%s,%s,NOW() - INTERVAL %s HOUR,10,100,%s,0,'cfg')",
                        (700 + k, kit.INFRA, speaker, per, ids[0], ids[-1], n_batches - k, per))
            for i, uid in enumerate(ids):
                cur.execute("INSERT INTO utterances (utt_id, batch_id, seq, infra_id, speaker_id, bin_id, text_id, text, n_syllables, est_sec, status, filepath, file_bytes,"
                            " duration_sec, sample_rate, syl_per_sec, hit_token_limit, token_cap, max_mid_sil_ms, lufs, synth_at) VALUES"
                            " (%s,%s,%s,%s,%s,1,%s,%s,10,2.0,'synthesized',%s,100,2.0,24000,5.0,0,300,0,-23.0,NOW())",
                            (uid, 700 + k, i, kit.INFRA, speaker, f"p{uid}", f"문장 {uid}", f"{speaker}/{700 + k}/{uid}.flac"))
    mdb.call_with_retry(go)
    return out


def _page(env: Env, speaker: str = "spk_p", **q: Any) -> dict[str, Any]:
    return env.get("/api/monitoring/speaker_utterances", speaker=speaker, **q)


def test_speaker_utterances_latest_paging_boundaries(env, mdb):
    """최신순 100개 쪽 나누기: 묶음을 합성 끝난 순(최신 먼저), 묶음 안은 utt_id 큰 쪽 먼저 · 쪽 경계(묶음 경계를 가로지르는 쪽 포함)에서 겹침·빠짐 없음 · total · 빈 쪽 · 기본 limit 100."""
    batches = _seed_speaker_utts(mdb)
    want = [uid for ids in reversed(batches) for uid in reversed(ids)]                                          # 최신 묶음(k=6)부터, 묶음 안은 utt_id 큰 쪽부터
    assert len(want) == 35
    full = _page(env)
    assert [i["utt_id"] for i in full["items"]] == want and full["total"] == 35 and full["limit"] == 100 and full["offset"] == 0 and full["mode"] == "latest"
    got: list[int] = []
    for off in (0, 10, 20, 30, 40):
        pg = _page(env, offset=off, limit=10)
        assert pg["total"] == 35 and pg["offset"] == off
        got += [i["utt_id"] for i in pg["items"]]
    assert got == want and len(set(got)) == 35                                                                  # 쪽을 이어 붙이면 전체와 같다(겹침·빠짐 0), 40 쪽은 비어 있다
    assert [i["utt_id"] for i in _page(env, offset=3, limit=4)["items"]] == want[3:7]                            # 묶음 경계(5개씩)를 가로지르는 쪽
    assert [i["utt_id"] for i in _page(env, offset=34, limit=100)["items"]] == want[34:] and _page(env, offset=35)["items"] == []
    it = full["items"][0]
    assert it["audio_url"] == f"/audio/test/spk_p/706/{want[0]}.flac" and it["node"] == "node-p" and it["speaker_id"] == "spk_p" and "source_id" not in it and "scores" in it
    log = env.src.mdb.sql_log
    log.clear()
    _page(env, offset=10, limit=10)
    utt = [q for q in log if re.search(r"\butterances\b", q, re.I)]
    assert 1 <= len(utt) <= 3 and all(re.search(r"FROM utterances WHERE utt_id BETWEEN %s AND %s AND status='synthesized'$", q) for q in utt)      # 한 쪽에 필요한 묶음(≤3개)만, PK 범위로만
    bq = [q for q in log if "FROM batches" in q]
    assert len(bq) == 1 and "speaker_id=%s" in bq[0] and "LIMIT 20000" in bq[0]


def test_speaker_utterances_random_same_seed_no_overlap_between_pages(env, mdb):
    """무작위 100개 쪽 나누기: seed 로 순서를 고정(묶음 순서·묶음 안 순서 모두) → 같은 seed 면 쪽을 넘겨도 겹침이 없고 쪽을 이으면 전체와 같다 · 다른 seed 는 다른 순서 · offset 쪽 = 전체의 같은 구간."""
    _seed_speaker_utts(mdb)
    full = [i["utt_id"] for i in _page(env, mode="random", seed="abc")["items"]]
    assert len(full) == 35 and len(set(full)) == 35 and full != [i["utt_id"] for i in _page(env)["items"]]
    assert full == [i["utt_id"] for i in _page(env, mode="random", seed="abc")["items"]]                         # 같은 seed = 같은 순서
    got: list[int] = []
    for off in (0, 10, 20, 30):
        pg = _page(env, mode="random", seed="abc", offset=off, limit=10)
        assert pg["seed"] == "abc" and pg["mode"] == "random" and pg["total"] == 35
        got += [i["utt_id"] for i in pg["items"]]
    assert got == full and len(set(got)) == 35                                                                  # 쪽 사이 겹침 없음
    assert [i["utt_id"] for i in _page(env, mode="random", seed="abc", offset=7, limit=9)["items"]] == full[7:16]
    other = [i["utt_id"] for i in _page(env, mode="random", seed="xyz")["items"]]
    assert sorted(other) == sorted(full) and other != full                                                       # 다른 seed = 다른 순서(같은 문장 집합)
    assert [i["utt_id"] for i in _page(env, mode="random", seed="")["items"]] == [i["utt_id"] for i in _page(env, mode="random", seed="")["items"]]


def test_speaker_utterances_batch_count_mismatch_never_duplicates(env, mdb):
    """묶음 n_ok 가 실제 합성 행 수와 어긋나도(더 작으면 넘치는 행은 숨김, 더 크면 그 칸이 빈다) 쪽 사이 중복이 없고 total 은 n_ok 의 합이다."""
    batches = _seed_speaker_utts(mdb)
    mdb.call_with_retry(lambda cur: (cur.execute("UPDATE batches SET n_ok=3 WHERE batch_id=706"), cur.execute("UPDATE batches SET n_ok=8 WHERE batch_id=704")))
    full = _page(env)
    ids = [i["utt_id"] for i in full["items"]]
    assert full["total"] == 35 - 2 + 3 and len(ids) == len(set(ids)) == 3 + 5 + 5 + 5 + 5 + 5 + 5 - 0 and ids[:3] == [batches[6][4], batches[6][3], batches[6][2]]      # 최신 묶음은 3칸(utt_id 큰 3개)만
    got: list[int] = []
    for off in range(0, 40, 6):
        got += [i["utt_id"] for i in _page(env, offset=off, limit=6)["items"]]
    assert len(got) == len(set(got)) and sorted(got) == sorted(ids)                                             # 6개씩 이어도 중복·빠짐 없음(모자란 칸은 빈 채)


def test_speaker_utterances_bad_arguments_and_unknown_speaker(env, mdb):
    """잘못된 인자 400(limit·offset 상한, mode, seed 문자, 화자 ID 모양), 없는 화자 404, 문장이 없는 화자는 빈 쪽."""
    _seed_speaker_utts(mdb, n_batches=1)
    for bad in ({"limit": 101}, {"limit": 0}, {"offset": -1}, {"offset": 200001}, {"mode": "bad"}, {"seed": "a b"}, {"seed": "x" * 33}, {"limit": "x"}):
        assert env.client.get("/api/monitoring/speaker_utterances", query_string={"speaker": "spk_p", **bad}).status_code == 400, bad
    for bad in ("", "../etc", "a b", "x" * 200):
        assert env.client.get("/api/monitoring/speaker_utterances", query_string={"speaker": bad}).status_code == 400, bad
    assert env.client.get("/api/monitoring/speaker_utterances?speaker=nobody").status_code == 404 and env.client.get("/api/monitoring/speaker_utterances?speaker=alien").status_code == 404
    e = _page(env, speaker="spk_c")                                                                             # 등록은 됐지만 합성 묶음이 없다
    assert e["items"] == [] and e["total"] == 0
    assert _page(env, offset=200000)["items"] == []


def _set_ages(mdb: Any) -> None:
    """a(radio)=20대 · b(podcast)=키 없음 · c(radio)=8개 밖의 값 · d(radio)=meta NULL · e(radio)=JSON null · f(radio)=60대 이상 — 키 하나만 SQL 로 뽑는 경로의 모든 경우."""
    def go(cur: Any) -> None:
        cur.execute("UPDATE speakers SET meta=%s WHERE speaker_id='spk_a'", ('{"age_bucket": "20대", "big": "' + "x" * 2000 + '"}',))
        cur.execute("UPDATE speakers SET meta=%s WHERE speaker_id='spk_b'", ('{"other": 1}',))
        cur.execute("UPDATE speakers SET meta=%s WHERE speaker_id='spk_c'", ('{"age_bucket": "외계인"}',))
        for sid, meta in (("spk_d", None), ("spk_e", '{"age_bucket": null}'), ("spk_f", '{"age_bucket": "60대 이상"}')):
            cur.execute("INSERT INTO speakers (speaker_id, infra_id, ref_audio_blob, ref_audio_sha256, platform, meta) VALUES (%s, %s, 'x', %s, 'radio', %s)",
                        (sid, kit.INFRA, "0" * 64, meta))
    mdb.call_with_retry(go)


def test_listen_speakers_age_filter(env, mdb):
    """나이 필터: 8칸 중 하나(그 밖의 값은 400) · 모름 = 키 없음·NULL·JSON null·8개 밖의 값 · 0건이면 빈 목록 · 출처 등 다른 조건과 조합 · age_counts(전체 기준, 칸 순서 고정)."""
    _set_ages(mdb)
    ids = lambda **q: [i["speaker_id"] for i in _ls(env, **q)["items"]]  # noqa: E731
    assert ids(age="20대") == ["spk_a"] and ids(age="60대 이상") == ["spk_f"] and ids(age="모름") == ["spk_b", "spk_c", "spk_d", "spk_e"]
    assert ids(age="어린이") == [] and _ls(env, age="10대")["total"] == 0 and _ls(env, age="10대")["items"] == []
    assert ids(age="모름", platform="radio") == ["spk_c", "spk_d", "spk_e"] and ids(age="20대", platform="podcast") == [] and ids(age="20대", gender="F") == ["spk_a"]
    assert ids() == ["spk_a", "spk_b", "spk_c", "spk_d", "spk_e", "spk_f"] and ids(age="") == ids()
    d = _ls(env)
    assert list(d["age_counts"].items()) == [("어린이", 0), ("10대", 0), ("20대", 1), ("30대", 0), ("40대", 0), ("50대", 0), ("60대 이상", 1), ("모름", 4)]
    assert d["age_counts"] == _ls(env, age="20대")["age_counts"]                                           # 칩 명수는 필터와 무관(전체 기준)
    assert [i["age"] for i in _ls(env, age="모름")["items"]] == ["모름"] * 4
    for bad in ("외계인", "20", "all", "%", "20대,30대"):
        assert env.client.get("/api/monitoring/listen_speakers", query_string={"age": bad}).status_code == 400, bad


def test_listen_speakers_row_extras_use_page_only_pk_lookups(env, mdb):
    """행 부가 정보(참조 문장·구간 막대): 이 쪽 화자만 `speaker_id IN (…)` 로 읽는다 — 화자 전수 SELECT 에는 참조 문장이 없다 · utterances·BLOB 미조회 · 200자 상한과 잘림 표시 ·
    구간 막대 값의 합(시간)·비율 합 100% · 합성 없는 화자는 빈 막대(전부 0)."""
    def go(cur: Any) -> None:
        cur.execute("UPDATE speakers SET ref_text=%s WHERE speaker_id='spk_a'", ("가" * 250,))
        cur.execute("UPDATE speakers SET ref_text=%s WHERE speaker_id='spk_b'", ("나" * 200,))
        cur.execute("UPDATE speakers SET ref_text=%s WHERE speaker_id='spk_c'", ("다" * 199,))
    mdb.call_with_retry(go)
    log = env.src.mdb.sql_log
    log.clear()
    d = _ls(env, limit=2)                                                                                     # spk_a, spk_b 만
    assert [i["speaker_id"] for i in d["items"]] == ["spk_a", "spk_b"]
    a, b = d["items"]
    assert a["ref_text"] == "가" * 200 and a["ref_cut"] is True and b["ref_text"] == "나" * 200 and b["ref_cut"] is False      # 200자 넘으면 자르고 표시, 딱 200자는 그대로
    assert not [q for q in log if re.search(r"\butterances\b", q, re.I) or "ref_audio_blob" in q]
    facts = [q for q in log if q.startswith("SELECT speaker_id, platform") and "FROM speakers" in q]
    assert facts and not [q for q in facts if "ref_text" in q]                                                # 화자 전수 SELECT 에는 ref_text 없음
    rt = [q for q in log if "ref_text" in q]
    assert len(rt) == 1 and re.search(r"FROM speakers WHERE speaker_id IN \(%s,%s\)", rt[0]) and "LEFT(ref_text, 201)" in rt[0]                 # 쪽의 2명만 PK 점조회
    ag = [q for q in log if "FROM agg_speaker_bin WHERE speaker_id IN (" in q]
    assert len(ag) == 1 and "GROUP BY" not in ag[0]
    assert _ls(env, limit=3)["items"][2]["ref_text"] == "다" * 199
    assert sum(a["bin_h"]) == pytest.approx(10.0) and sum(b["bin_h"]) == pytest.approx(5.0) and len(a["bin_h"]) == len(d["bins"]) == 6
    assert [x / sum(a["bin_h"]) for x in a["bin_h"]] == [pytest.approx(x) for x in (0.1, 0.2, 0.4, 0.2, 0.1, 0.0)] and sum(x / sum(a["bin_h"]) for x in a["bin_h"]) == pytest.approx(1.0)
    c = _ls(env)["items"][2]
    assert c["bin_h"] == [0.0] * 6                                                                            # 합성 없음 = 빈 막대
    mdb.call_with_retry(lambda cur: cur.execute("INSERT INTO agg_speaker_bin (speaker_id, bin_id, infra_id, synth_sec) VALUES ('spk_c', 5, %s, 7200)", (kit.INFRA,)))
    assert _ls(env)["items"][2]["bin_h"] == [0.0] * 5 + [pytest.approx(2.0)]                                  # 「범위 밖」 구간 칸도 같은 자리


def test_listen_flow_with_nia_style_ids_and_stable_id_order(env, mdb):
    """spk 접두가 아닌 id(nia000001 형식)도 목록·세부·문장 API 가 같게 동작하고, 기본 정렬(ID 순)은 spk·nia 가 섞여도 안정이다(여러 번·쪽을 나눠 불러도 같은 순서)."""
    _seed_speaker_utts(mdb, speaker="nia000001", base=60000, platform="nia_539")
    mdb.call_with_retry(lambda cur: cur.execute("INSERT INTO speakers (speaker_id, infra_id, ref_audio_blob, ref_audio_sha256, platform, gender_est) VALUES ('nia000002', %s, 'x', %s, 'nia_96', 'M')", (kit.INFRA, "0" * 64)))
    want = ["nia000001", "nia000002", "spk_a", "spk_b", "spk_c"]
    d = _ls(env)
    assert [i["speaker_id"] for i in d["items"]] == want == sorted(want) and d["total"] == 5
    assert [i["speaker_id"] for i in _ls(env)["items"]] == want                                                # 반복해도 같다
    assert [i["speaker_id"] for p in (_ls(env, limit=2), _ls(env, limit=2, offset=2), _ls(env, limit=2, offset=4)) for i in p["items"]] == want         # 쪽으로 나눠도 이어 붙이면 같다
    n = d["items"][0]
    assert (n["platform"], n["gender"], n["ref_text"]) == ("nia", "F", "참조") and len(n["bin_h"]) == 6
    assert [i["speaker_id"] for i in _ls(env, platform="nia")["items"]] == ["nia000001", "nia000002"]
    det = env.get("/api/monitoring/speaker_detail", speaker="nia000001")
    assert det["speaker_id"] == "nia000001" and det["platform"] == "nia" and det["ref_text"] == "참조" and det["fail"]["first_total"] == 0
    full = _page(env, speaker="nia000001")
    assert full["total"] == 35 and len(full["items"]) == 35 and full["items"][0]["audio_url"].startswith("/audio/test/nia000001/") and full["items"][0]["speaker_id"] == "nia000001"
    r1 = _page(env, speaker="nia000001", mode="random", seed="s1", limit=10)
    r2 = _page(env, speaker="nia000001", mode="random", seed="s1", limit=10, offset=10)
    assert not {i["utt_id"] for i in r1["items"]} & {i["utt_id"] for i in r2["items"]}
    assert _page(env, speaker="nia000002")["items"] == [] and env.client.get("/api/monitoring/speaker_detail?speaker=nia999999").status_code == 404


def test_speaker_stats_reads_no_blob_no_utterances_and_no_refs_file(env, mdb):
    """Speaker 현황 쿼리: BLOB 열·utterances 를 읽지 않고, 합성 시간은 집계표 GROUP BY 합. 선별 결과 파일 API 는 없다(404)."""
    log = env.src.mdb.sql_log
    env.src.mdb._cache.clear()
    log.clear()
    env.get("/api/monitoring/speaker_stats")
    sel = [q for q in log if "speakers" in q.lower() and "show columns" not in q.lower()]
    assert sel and not [q for q in log if re.search(r"\butterances\b", q, re.I)]
    assert not [q for q in sel if re.search(r"ref_audio_blob|ref_audio_sha256|ref_text|\*", q)]
    assert any(re.search(r"FROM agg_speaker_bin .*GROUP BY speaker_id", q) for q in log)
    for gone in ("refs", "ref_pairs"):
        assert env.client.get(f"/api/monitoring/{gone}").status_code == 404
    assert env.client.get("/refaudio/file/spk_a").status_code == 404


def test_speaker_stats_scales_to_5000_speakers(mdb, tmp_path):
    """화자 5,000명·분포가 달라도(합성 시간 0~수백 시간) 같은 모양으로 나오고 합이 맞는다 (DB 에서 직접 대량 삽입)."""
    kit.seed_all(mdb, tmp_path / "s")

    def bulk(cur: Any) -> None:
        cur.execute("DELETE FROM agg_speaker_bin")
        cur.execute("DELETE FROM speakers")
        rows = [(f"big{i:05d}", kit.INFRA, 1, "radio" if i % 10 else "podcast", "M" if i % 3 == 0 else ("F" if i % 3 == 1 else "U"),
                 1 if i % 20 == 0 else 0, 2.0 + (i % 29) * 0.1, 4.0 + (i % 80) * 0.1, b"x", "0" * 64) for i in range(5000)]
        cur.executemany("INSERT INTO speakers (speaker_id, infra_id, active, platform, gender_est, phone_like, dnsmos_ovrl, ref_duration_sec,"
                        " ref_audio_blob, ref_audio_sha256) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)", rows)
        cur.executemany("INSERT INTO agg_speaker_bin (speaker_id, bin_id, infra_id, synth_sec) VALUES (%s,0,%s,%s)",
                        [(f"big{i:05d}", kit.INFRA, 3600.0 * (i % 400)) for i in range(5000)])
    mdb.call_with_retry(bulk)
    c = kit.make_app(kit.make_cfg(), [kit.make_source(mdb.creds)]).test_client()
    d = c.get("/api/monitoring/speaker_stats").get_json()
    assert d["total"] == 5000
    assert sum(d["gender"].values()) == 5000 and d["gender"]["M"] == 1667 and d["gender"]["U"] == 1666
    assert d["platform_counts"] == {"youtube": 0, "podcast": 500, "radio": 4500, "nia": 0}
    assert d["phone"]["yes"] == 250
    for k in ("dnsmos", "ref_sec", "synth_h"):
        assert sum(b["n"] for b in d[k]["bins"]) == 5000, k
    assert d["synth_h"]["max"] == pytest.approx(399.0) and d["synth_h"]["median"] == pytest.approx(192.0)
    assert 2 <= len(d["synth_h"]["bins"]) <= 11 and d["synth_h"]["bins"][-1]["hi"] > 399.0


# ---------------------------------------------------------------- 여러 소스 (KPI-MO-07)


def test_multi_source_merge(env, tmp_path):
    """소스 둘(DB 둘)을 합친 값 == 개별 값의 합. source 로 하나만 볼 수도 있다."""
    if server_creds() is None:
        pytest.skip("DB_TEST_HOST 미설정")
    db2, creds2 = create_database()
    try:
        info2 = kit.seed_all(db2, tmp_path / "storage_b", infra="infra-b")
        src2 = kit.make_source(creds2, name="b", infra_ids=("infra-b",), audio_root=str(tmp_path / "storage_b"))
        cfg = kit.make_cfg(deadline=(info2["now"].date() + timedelta(days=DEADLINE_DAYS)).isoformat())
        c = kit.make_app(cfg, [env.src, src2]).test_client()
        j = lambda url, **q: c.get(url, query_string=q).get_json()  # noqa: E731
        one, two, both = j("/api/monitoring/snapshot", source="test"), j("/api/monitoring/snapshot", source="b"), j("/api/monitoring/snapshot")
        assert one["synth_h"] == two["synth_h"] == pytest.approx(15.0) and both["synth_h"] == pytest.approx(30.0)
        assert both["file_bytes"] == one["file_bytes"] + two["file_bytes"] and both["utt_ok"] == one["utt_ok"] + two["utt_ok"]
        assert both["today_h"] == pytest.approx(one["today_h"] + two["today_h"])
        assert [g["n"] for g in both["batch_groups"]] == [2 * g["n"] for g in one["batch_groups"]]
        assert sorted(b["infra_id"] for b in both["by_infra"]) == ["infra-b", kit.INFRA]
        dd = {k: j("/api/monitoring/daily", source=k)["days"] for k in ("test", "b")}
        alld = j("/api/monitoring/daily")["days"]
        assert [d["synth_h"] for d in alld] == pytest.approx(
            [a["synth_h"] + b["synth_h"] for a, b in zip(dd["test"], dd["b"], strict=True)])
        dm = j("/api/monitoring/daemons")
        assert dm["totals"]["green"] == 4 and dm["totals"]["dead"] == 2 and dm["totals"]["stopped"] == 2
        assert sum(len(g["procs"]) for n in dm["nodes"] for g in n["gpus"]) == 12      # 노드 이름이 같아도 작업자는 전부 보인다
        dl1, dl2, dlall = j("/api/monitoring/deadline", source="test"), j("/api/monitoring/deadline", source="b"), j("/api/monitoring/deadline")
        assert dlall["rate_h_per_day"] == pytest.approx(dl1["rate_h_per_day"] + dl2["rate_h_per_day"], rel=0.02)
        assert dlall["synth_h"] == pytest.approx(30.0)
        assert j("/api/monitoring/speakers")["total"] == 6 and j("/api/monitoring/speakers", source="b")["total"] == 3
        assert c.get("/api/monitoring/snapshot?source=nosuch").status_code == 404
        hs = j("/api/monitoring/health")
        assert hs["ok"] and [s["name"] for s in hs["sources"]] == ["test", "b"]
        assert sorted(i["source"] for i in j("/api/monitoring/listen")["items"]) == ["b"] * 6 + ["test"] * 6
        assert c.get("/audio/b/spk_a/100/1001.flac").status_code == 200 and c.get("/audio/test/spk_a/100/1001.flac").status_code == 200
    finally:
        drop_database(db2, creds2)


# ---------------------------------------------------------------- 빈 DB·장애


def test_empty_db_everything_works(mdb, tmp_path):
    """아직 아무것도 없는 DB: 모든 API 가 오류 없이 0/빈 값, 페이지도 뜬다 (생산 시작 직전 상태)."""
    cfg = kit.make_cfg(deadline="2099-01-01")
    app = kit.make_app(cfg, [kit.make_source(mdb.creds, audio_root=str(tmp_path))])
    c = app.test_client()
    j = lambda url, **q: c.get(url, query_string=q).get_json()  # noqa: E731
    s = j("/api/monitoring/snapshot")
    assert s["synth_h"] == 0 and s["synth_pct"] == 0 and s["fail_rate"] is None and s["file_bytes"] == 0
    assert s["est_final_bytes"] is None and [g["n"] for g in s["batch_groups"]] == [0, 0, 0, 0] and s["by_infra"] == []
    days = j("/api/monitoring/daily")["days"]
    assert len(days) == 14 and all(d["synth_h"] == 0 for d in days)
    dm = j("/api/monitoring/daemons")
    assert dm["nodes"] == [] and dm["w10"]["speed_x"] is None and sum(dm["totals"].values()) == 0
    dl = j("/api/monitoring/deadline")
    assert dl["verdict"] == "no_rate" and dl["eta_date"] is None and dl["rate_h_per_day"] == 0 and len(dl["per_bin"]) == 6 and dl["speaker_spread"]["n"] == 0
    assert j("/api/monitoring/speakers")["total"] == 0 and j("/api/monitoring/listen")["items"] == []
    assert j("/api/monitoring/health")["ok"]
    r = c.get("/monitoring")
    assert r.status_code == 200 and r.mimetype == "text/html" and "합성 모니터링".encode() in r.data


def test_page_and_routes(env):
    """/monitoring 은 HTML, / 는 그리로 이동, 없는 주소는 JSON 404, 잘못된 메서드는 405."""
    r = env.client.get("/monitoring")
    assert r.status_code == 200 and "text/html" in r.content_type and b'id="eta-root"' in r.data and b'id="page-deadline"' not in r.data
    assert env.client.get("/").status_code == 302 and env.client.get("/").headers["Location"].endswith("/monitoring")
    nf = env.client.get("/api/monitoring/nope")
    assert nf.status_code == 404 and "error" in nf.get_json()
    assert env.client.post("/api/monitoring/snapshot").status_code == 405


def test_api_schemas(env):
    """KPI-MO-01: 모든 엔드포인트의 필수 필드가 빠짐없이 있다 (응답 스키마 100%)."""
    def has(obj: dict, *keys: str) -> None:
        missing = [k for k in keys if k not in obj]
        assert not missing, (missing, sorted(obj))

    s = env.get("/api/monitoring/snapshot")
    has(s, "target_h", "synth_h", "synth_pct", "credit_h", "qc_h", "planned_h", "today_h", "yesterday_h", "utt_ok", "utt_fail",
        "fail_rate", "today_utt_ok", "today_utt_fail", "today_fail_rate", "today_batches", "batch_groups", "batch_status",
        "file_bytes", "bytes_per_h", "est_final_bytes", "by_infra", "texts", "server_time", "cached_at", "errors")
    has(s["texts"], "total_lines", "consumed", "unconsumed", "baseline", "assigned", "invalid", "discarded", "untracked", "no_stats_table",
        "dup_skipped", "passes_done", "passes_max", "reuse_mean", "reuse_max_bound", "exhausted_speakers", "no_reuse_table")
    has(s["batch_groups"][0], "key", "label", "n", "detail")
    has(s["by_infra"][0], "infra_id", "source", "synth_h", "utt_ok", "file_bytes", "batch_status")
    d = env.get("/api/monitoring/daily")
    has(d["days"][0], "date", "label", "today", "synth_h", "utt_ok", "utt_fail", "fail_rate", "by_infra")
    w = env.get("/api/monitoring/daemons")
    has(w, "nodes", "totals", "w10", "w60", "dead_after_sec", "stall_after_sec", "visible_hours", "server_time", "errors")
    has(w["nodes"][0], "node", "infra_ids", "gpus")
    has(w["nodes"][0]["gpus"][0], "gpu", "label", "procs", "w10", "w60", "n_alive", "n_dead")
    has(w["nodes"][0]["gpus"][0]["procs"][0], "worker_id", "role", "proc_index", "state", "status", "age_sec", "progress_age_sec",
        "current_batch_id", "processing_sec", "slurm_job_id", "stop_reason", "started_at", "last_heartbeat", "w10", "w60", "last_done_at", "infra_id")
    has(w["w10"], "speed_x", "wall_x", "audio_h", "batches", "fail_rate")
    dl = env.get("/api/monitoring/deadline")
    has(dl, "target_h", "synth_h", "remaining_h", "deadline", "days_left", "today", "rate_h_per_day", "rate_basis_h",
        "rate7_h_per_day", "required_h_per_day", "rate_vs_required", "eta_date", "eta7_date", "eta_vs_deadline_days",
        "credit_h", "yield", "eta_credit_date", "verdict", "per_bin", "speaker_spread")
    has(dl["per_bin"][0], "bin", "lo_sec", "hi_sec", "synth_h", "share")
    has(dl["speaker_spread"], "n", "min_h", "max_h", "mean_h", "spread_h", "quota_h", "limit_h", "within_limit")
    sp = env.get("/api/monitoring/speakers")
    has(sp, "total", "total_all", "items", "bins", "platforms", "legacy_schema")
    assert sp["legacy_schema"] is False
    has(sp["items"][0], "speaker_id", "infra_id", "source", "ref_text", "ref_duration_sec", "active", "platform", "gender",
        "phone_like", "dnsmos", "select_batch", "legacy_schema", "synth_h", "utt_ok", "planned_h", "bin_h", "bin_ratio", "created_at")
    ss = env.get("/api/monitoring/speaker_stats")
    has(ss, "total", "all", "gender", "gender_src", "age", "platform_counts", "filter", "dnsmos", "ref_sec", "phone", "synth_h",
        "missing_cols", "errors", "cached_at")
    has(ss["dnsmos"], "n", "missing", "min", "median", "max", "bins")
    assert "fail" not in ss                                                        # 화자별 실패는 화면에서 뺐다(계산 함수만 남김)
    assert "length_bins" not in ss                                                 # 길이 구간별 합성 비율은 화면에서 뺐다
    has(ss["synth_h"]["bins"][0], "lo", "hi", "n")
    li = env.get("/api/monitoring/listen")["items"][0]
    has(li, "utt_id", "batch_id", "seq", "speaker_id", "bin", "text_id", "text", "asr_text", "audio_url", "synth_at", "node", "gpu", "source", "scores")
    has(li["scores"], "duration_sec", "est_sec", "length_ratio", "n_syllables", "syl_per_sec", "hit_token_limit", "token_cap",
        "n_tokens", "lead_sil_ms", "trail_sil_ms", "mid_sil_ratio", "max_mid_sil_ms", "lufs", "peak_dbfs", "clip_ratio", "cer", "spk_sim")
    h = env.get("/api/monitoring/health")
    has(h, "ok", "sources")
    has(h["sources"][0], "name", "db_ok", "latency_ms", "read_only", "schema_version", "error")
    assert h["sources"][0]["schema_version"] == 6
    f = env.get("/api/monitoring/failures")                                        # 이 DB 는 v6 — 표는 있고 실패 행은 없다(재시도 계정은 설정 안 함)
    has(f, "has_table", "retry_configured", "retry_enabled", "total", "total_all", "kinds", "nodes", "items", "offset", "limit", "errors")
    assert f["has_table"] is True and f["retry_enabled"] is False and f["retry_configured"] is False and f["items"] == []


def test_infra_scoping(env, mdb):
    """같은 DB 에 다른 인프라 행이 섞여 있어도 이 소스(infra_ids)의 값만 보인다 — 화자·집계·작업자·묶음 모두."""
    def other(cur: Any) -> None:
        cur.execute("INSERT INTO speakers (speaker_id, infra_id, ref_text, ref_audio_blob, ref_audio_sha256) VALUES ('alien', 'other-infra', 'x', 'b', 'h')")
        cur.execute("INSERT INTO agg_speaker_bin (speaker_id, bin_id, infra_id, synth_sec, synth_utts, file_bytes) VALUES ('alien', 0, 'other-infra', 360000, 5, 99)")
        cur.execute("INSERT INTO agg_daily (day, infra_id, synth_sec, synth_utts, synth_fail, file_bytes, batches, refreshed_at) VALUES (CURDATE() - INTERVAL 5 DAY, 'other-infra', 360000, 5, 5, 9, 1, NOW())")
        cur.execute("INSERT INTO agg_worker_hourly (hour, worker_id, infra_id, role, audio_sec) VALUES (NOW() - INTERVAL 1 HOUR, 'wx', 'other-infra', 'synth', 360000)")
        cur.execute("INSERT INTO workers (worker_id, infra_id, role, node, gpu_index, state, last_heartbeat) VALUES ('wx', 'other-infra', 'synth', 'node-x', '0', 'working', NOW())")
        cur.execute("INSERT INTO batches (batch_id, infra_id, speaker_id, bin_id, n_utts, est_audio_sec, status, first_utt_id, last_utt_id, config_version) VALUES (900, 'other-infra', 'alien', 0, 1, 1, 'pending', 1, 1, 'c')")
    mdb.call_with_retry(other)
    s = env.get("/api/monitoring/snapshot")
    assert s["synth_h"] == pytest.approx(15.0) and s["file_bytes"] == 4_500_000_000 and s["batch_status"]["pending"] == 2
    assert [b["infra_id"] for b in s["by_infra"]] == [kit.INFRA]
    assert env.get("/api/monitoring/speakers")["total"] == 3 and env.get("/api/monitoring/speaker_stats")["total"] == 3
    assert "node-x" not in json.dumps(env.get("/api/monitoring/daemons"))
    exp = expected_daily(env.info)
    assert [d["synth_h"] for d in env.get("/api/monitoring/daily")["days"] if d["date"] in exp][0] == pytest.approx(exp[min(exp)]["sec"] / 3600)
    assert env.get("/api/monitoring/deadline")["synth_h"] == pytest.approx(15.0)


def test_every_api_json_roundtrip(env):
    """전 API 한 번씩: 200, JSON 직렬화 가능, errors 목록 존재 (E2E 형태의 호출)."""
    paths = ["snapshot", "daily", "daemons", "deadline", "bins", "speakers", "speaker_stats", "listen", "failures", "health"]
    for p in paths:
        r = env.client.get(f"/api/monitoring/{p}")
        assert r.status_code == 200, p
        body = r.get_json()
        json.dumps(body)
        if p not in ("bins", "health"):
            assert body["errors"] == [], p
    assert env.client.get("/monitoring").status_code == 200


def test_db_down_returns_503_and_partial(mdb, tmp_path):
    """DB 가 안 되는 소스: 단독이면 503 + 한국어 메시지, 다른 소스와 같이면 정상 소스 값 + errors 에 표시."""
    kit.seed_all(mdb, tmp_path / "s")
    bad = kit.make_source(DbCreds("127.0.0.1", 1, "x", "y", "z"), name="down")
    bad.mdb.db.retry_max_sec = 1.0
    good = kit.make_source(mdb.creds, name="up", audio_root=str(tmp_path / "s"))
    c1 = kit.make_app(kit.make_cfg(), [bad]).test_client()
    r = c1.get("/api/monitoring/snapshot")
    assert r.status_code == 503 and "DB 를 읽지 못했습니다" in r.get_json()["error"]
    c2 = kit.make_app(kit.make_cfg(), [good, bad]).test_client()
    d = c2.get("/api/monitoring/snapshot").get_json()
    assert d["synth_h"] == pytest.approx(15.0) and [e["source"] for e in d["errors"]] == ["down"]
    hs = c2.get("/api/monitoring/health").get_json()
    assert hs["ok"] is False and {s["name"]: s["db_ok"] for s in hs["sources"]} == {"up": True, "down": False}
    assert hs["sources"][1]["error"]
    assert c2.get("/api/monitoring/listen").get_json()["items"] and c2.get("/api/monitoring/listen").get_json()["errors"]


# ---------------------------------------------------------------- 읽기 전용·fail-closed·캐시


def test_session_is_read_only_and_health_reports_it(mdb):
    """모니터의 DB 세션은 읽기 전용: 쓰기 권한이 있는 계정이어도 INSERT/UPDATE 가 거부된다. 권한 점검(health)도 구분."""
    m = mq.MonitorDb("t", mq.make_readonly_db(mdb.creds, 1, 2.0))
    with pytest.raises(pymysql.err.OperationalError) as ei:
        m.db.call_with_retry(lambda cur: cur.execute("INSERT INTO id_alloc (name, next_id) VALUES ('x', 1)"))
    assert ei.value.args[0] == 1792                                               # READ ONLY 트랜잭션
    h = mq.health(m)
    assert h["db_ok"] and h["read_only"] is False and h["latency_ms"] is not None   # root 는 쓰기 권한 보유 → 경고 대상
    admin = Db(mdb.creds, 1, 5)
    user = "ro_" + mdb.creds.database[-8:]
    try:
        admin.call_with_retry(lambda cur: cur.execute(f"CREATE USER '{user}'@'%' IDENTIFIED BY 'pw-{user}'"))
        admin.call_with_retry(lambda cur: cur.execute(f"GRANT SELECT ON `{mdb.creds.database}`.* TO '{user}'@'%'"))
        ro = mq.MonitorDb("ro", mq.make_readonly_db(DbCreds(mdb.creds.host, mdb.creds.port, user, f"pw-{user}", mdb.creds.database), 1, 2.0))
        assert mq.health(ro)["read_only"] is True                                 # SELECT 만 → 정상(대조군)
        assert ro.rows("SELECT COUNT(*) AS n FROM batches")[0]["n"] == 0
        with pytest.raises(pymysql.err.OperationalError):
            ro.db.call_with_retry(lambda cur: cur.execute("DELETE FROM batches"))
    finally:
        admin.call_with_retry(lambda cur: cur.execute(f"DROP USER IF EXISTS '{user}'@'%'"))
        admin.close()


def test_cache_with_warmer_serves_cached_values(env, mdb):
    """TTL 안에서는 DB 가 바뀌어도 캐시 값을 쓰고, 갱신 스레드(warm_once)가 새 값을 채운다."""
    cfg = kit.make_cfg(ttl=300.0)
    app = kit.make_app(cfg, [env.src])
    c = app.test_client()
    first = c.get("/api/monitoring/snapshot").get_json()
    mdb.call_with_retry(lambda cur: cur.execute("UPDATE agg_speaker_bin SET synth_sec=synth_sec+3600 WHERE speaker_id='spk_a' AND bin_id=0"))
    assert c.get("/api/monitoring/snapshot").get_json()["synth_h"] == first["synth_h"]        # 캐시
    app.warm_once()
    assert c.get("/api/monitoring/snapshot").get_json()["synth_h"] == pytest.approx(first["synth_h"] + 1.0)
    n = len(env.src.mdb.sql_log)
    c.get("/api/monitoring/snapshot")
    assert len(env.src.mdb.sql_log) == n                                                      # 캐시 적중 — 쿼리 0


def test_background_thread_fills_cache(env):
    """start_background 가 daemon 스레드로 돌며 캐시를 채운다 (응답이 DB 를 기다리지 않게)."""
    app = kit.make_app(kit.make_cfg(ttl=300.0), [env.src])
    t = app.start_background()
    assert t.daemon
    for _ in range(100):
        if all(app.cache.peek((k, "test")) for k in ("snapshot", "deadline", "speakers", "speaker_stats")):
            break
        time.sleep(0.1)
    assert app.cache.peek(("snapshot", "test")) and app.cache.peek(("speakers", "test")) and app.cache.peek(("speaker_stats", "test"))
    assert app.cache.has_warmer


def _cfg_file(tmp_path: Path, prefix: str | None, sources: bool = True, audio_root: str | None = None,
              name: str = "config.yaml") -> Path:
    d = kit.mk_config_dict(tmp_path)
    d["monitoring"] = {"port": 8080, "cache_refresh_sec": 60, "stall_after_sec": 600, "dead_after_sec": 180,
                       "sources": ([{"name": "test", "env_prefix": prefix, "infra_ids": [kit.INFRA], "audio_root": audio_root}]
                                   if sources else [])}
    path, _ = write_config(tmp_path / name, d)
    return path


def test_main_check_and_fail_closed(mdb, tmp_path, monkeypatch, caplog):
    """--check: 접속 키가 다 있으면 0. 키가 하나라도 없거나 소스가 비면 2(폴백 없음), DB 가 안 되면 3."""
    caplog.set_level(logging.INFO)
    cfgp = _cfg_file(tmp_path, ENV_PREFIX)
    argv = ["--config", str(cfgp), "--env-file", str(tmp_path / "no.env"), "--check"]
    assert monitor_app.main(argv) == 0
    assert any("read_only=False" in r.message for r in caplog.records)             # root 계정이라 쓰기 권한 경고 대상
    monkeypatch.delenv(f"{ENV_PREFIX}PASSWORD")
    assert monitor_app.main(argv) == 2                                            # 키 누락 → 시작 안 함
    export_env(mdb.creds, monkeypatch)
    assert monitor_app.main(["--config", str(_cfg_file(tmp_path, "DB_RO_NOPE_", name="c2.yaml")), *argv[2:]]) == 2   # 다른 접두어로 폴백하지 않는다
    assert monitor_app.main(["--config", str(_cfg_file(tmp_path, ENV_PREFIX, sources=False, name="c3.yaml")), *argv[2:]]) == 2
    monkeypatch.setenv(f"{ENV_PREFIX}PORT", "1")
    assert monitor_app.main(argv) == 3
    assert monitor_app.main(["--config", str(tmp_path / "missing.yaml")]) == 2


def test_build_sources_uses_prefix_and_infra(mdb, tmp_path):
    """build_sources: 설정의 접두어·인프라·음성 폴더가 그대로 소스에 실린다."""
    from lib.config import load_config
    cfg = load_config(_cfg_file(tmp_path, ENV_PREFIX, audio_root="/x/y"), env_path=None)
    (s,) = monitor_app.build_sources(cfg)
    assert (s.name, s.mdb.infra_ids, s.mdb.audio_root) == ("test", (kit.INFRA,), "/x/y")
    assert s.mdb.rows("SELECT 1 AS one") == [{"one": 1}]


def test_snapshot_text_ledger(mdb, tmp_path):
    """KPI-SYS-10: 상태 탭의 텍스트 건수 — 폐기 = 커서 − 이행 전 소비 − 배치 − 무효 (새 planner 에서는 0 이어야 하고, 어긋나면 그대로 드러난다).
    통계 행이 없는 인프라의 소비분은 폐기로 오인하지 않고 untracked 로 따로 센다."""
    def seed(cur):
        cur.execute("INSERT INTO text_shards (infra_id, uri, uri_hash, n_lines, cursor_line) VALUES"
                    " (%s,'/a',SHA1('/a'),1000,600), (%s,'/b',SHA1('/b'),500,200)", (kit.INFRA, kit.INFRA))
        cur.execute("INSERT INTO planner_stats (infra_id, cursor_baseline, texts_assigned, texts_invalid) VALUES (%s,100,400,50)",
                    (kit.INFRA,))
    mdb.call_with_retry(seed)
    c = kit.make_app(kit.make_cfg(), [kit.make_source(mdb.creds, audio_root=str(tmp_path))]).test_client()
    t = c.get("/api/monitoring/snapshot").get_json()["texts"]
    assert (t["total_lines"], t["consumed"], t["unconsumed"], t["baseline"], t["assigned"], t["invalid"]) == (1500, 800, 700, 100, 400, 50)
    assert t["discarded"] == 800 - 100 - 400 - 50 == 250 and t["untracked"] == 0       # 어긋남은 숨지 않는다
    mdb.call_with_retry(lambda cur: cur.execute("UPDATE planner_stats SET texts_assigned=650"))
    c2 = kit.make_app(kit.make_cfg(), [kit.make_source(mdb.creds, audio_root=str(tmp_path))]).test_client()
    assert c2.get("/api/monitoring/snapshot").get_json()["texts"]["discarded"] == 0     # 맞으면 0
    mdb.call_with_retry(lambda cur: cur.execute("DELETE FROM planner_stats"))
    c3 = kit.make_app(kit.make_cfg(), [kit.make_source(mdb.creds, audio_root=str(tmp_path))]).test_client()
    t3 = c3.get("/api/monitoring/snapshot").get_json()["texts"]
    assert t3["discarded"] == 0 and t3["untracked"] == 800 and t3["consumed"] == 800    # 새 planner 가 안 돈 곳: 폐기로 세지 않는다


def _text_api(mdb, tmp_path, **kw):
    """같은 DB 를 새 앱으로 읽은 snapshot.texts (캐시 없음)."""
    app = kit.make_app(kit.make_cfg(), [kit.make_source(mdb.creds, audio_root=str(tmp_path))], **kw)
    return app.test_client().get("/api/monitoring/snapshot").get_json()["texts"]


def test_snapshot_text_reuse_values(env):
    """R17(KPI-PL-10·12·13 노출): 시드(바퀴를 넘은 샤드 포함)에서 새 값·정의가 그대로 나온다 — 버림 0(건너뜀 포함 산식)·미소비는 음수가 아니다."""
    t = env.get("/api/monitoring/snapshot")["texts"]
    assert (t["total_lines"], t["consumed"]) == (kit.TEXT_TOTAL, kit.TEXT_CONSUMED) and kit.TEXT_CONSUMED > kit.TEXT_TOTAL
    assert (t["baseline"], t["assigned"], t["invalid"], t["dup_skipped"]) == (kit.TEXT_BASELINE, kit.TEXT_ASSIGNED, kit.TEXT_INVALID, kit.TEXT_DUP)
    assert t["discarded"] == kit.TEXT_CONSUMED - kit.TEXT_BASELINE - kit.TEXT_ASSIGNED - kit.TEXT_INVALID - kit.TEXT_DUP == 0
    assert t["unconsumed"] == 0                                    # 종전 식(total − consumed)이면 −1530
    assert t["untracked"] == 0 and t["no_stats_table"] == 0 and t["no_reuse_table"] == 0
    assert (t["passes_done"], t["passes_max"]) == (1, 3)           # 샤드 (1000,2350)(500,620)(200,260): 바퀴 수 2·1·1 / 올림 3·2·2
    assert t["reuse_mean"] == pytest.approx(kit.TEXT_ASSIGNED / kit.TEXT_TOTAL) and t["reuse_max_bound"] == 3
    assert t["exhausted_speakers"] == kit.TEXT_EXHAUSTED           # spk_a(합과 같음)만 — spk_c 는 옛 값, spk_b 는 NULL


def test_snapshot_text_ledger_with_dup_and_unconsumed(mdb, tmp_path):
    """버림 = 지나간 − baseline − 배정 − 무효 − 건너뜀: 건너뜀이 빠지면 그만큼 버림으로 드러나고, 맞으면 0. 미소비는 첫 바퀴가 안 닿은 줄만(바퀴 돈 샤드는 0 으로 바닥)."""
    def seed(cur):
        cur.execute("INSERT INTO text_shards (infra_id, uri, uri_hash, n_lines, cursor_line) VALUES"
                    " (%s,'/a',SHA1('/a'),100,250), (%s,'/b',SHA1('/b'),100,30)", (kit.INFRA, kit.INFRA))
        cur.execute("INSERT INTO planner_stats (infra_id, cursor_baseline, texts_assigned, texts_invalid) VALUES (%s,0,200,20)", (kit.INFRA,))
    mdb.call_with_retry(seed)
    t = _text_api(mdb, tmp_path)
    assert (t["consumed"], t["unconsumed"], t["dup_skipped"]) == (280, 70, 0)       # (100 − 250)→0 으로 바닥 + (100 − 30)
    assert t["discarded"] == 280 - 200 - 20 == 60                                    # planner_reuse 행이 없으면 건너뜀 0 → 어긋남이 드러난다
    mdb.call_with_retry(lambda cur: cur.execute("INSERT INTO planner_reuse (infra_id, texts_dup_skipped) VALUES (%s,60)", (kit.INFRA,)))
    t = _text_api(mdb, tmp_path)
    assert t["dup_skipped"] == 60 and t["discarded"] == 0


def test_snapshot_text_v3_schema_still_works(fresh_db, tmp_path):   # 표를 지우므로 격리된 DB
    """스키마 v3(planner_reuse·speaker_keys 없음)에서도 오류 없이 지금처럼 — 새 값은 0, no_reuse_table 로 표시한다(카드는 받은 문장 수만)."""
    kit.run(fresh_db, lambda cur: kit.seed_texts(cur, kit.INFRA))
    def to_v3(cur):
        cur.execute("DROP TABLE planner_reuse")
        cur.execute("DROP TABLE speaker_keys")
    fresh_db.call_with_retry(to_v3)
    t = _text_api(fresh_db, tmp_path)
    assert t["no_reuse_table"] == 1 and t["dup_skipped"] == 0 and t["exhausted_speakers"] == 0 and t["no_stats_table"] == 0
    assert t["total_lines"] == kit.TEXT_TOTAL and t["assigned"] == kit.TEXT_ASSIGNED and t["consumed"] == kit.TEXT_CONSUMED
    fresh_db.call_with_retry(lambda cur: cur.execute("DROP TABLE planner_stats"))          # v2 이하: 통계 표도 없다
    t = _text_api(fresh_db, tmp_path)
    assert t["no_stats_table"] == 1 and t["no_reuse_table"] == 1 and t["discarded"] == 0 and t["untracked"] == kit.TEXT_CONSUMED


def test_snapshot_text_no_shards(mdb, tmp_path):
    """텍스트를 아직 못 받은 DB: 전부 0/None, 0 나눔 없음."""
    t = _text_api(mdb, tmp_path)
    assert t["total_lines"] == 0 and t["reuse_mean"] is None and t["reuse_max_bound"] is None
    assert (t["passes_done"], t["passes_max"], t["unconsumed"], t["discarded"]) == (0, 0, 0, 0)


def test_text_facts_never_touch_utterances(env):
    """텍스트 값 계산은 utterances 를 읽지 않는다(집계·작은 표만) — 실행된 SQL 에 그 이름이 없다."""
    env.src.mdb.sql_log.clear()
    mq.text_facts(env.src.mdb)
    log = list(env.src.mdb.sql_log)
    assert log and not [q for q in log if "utterances" in q]
    assert not [q for q in log if q.lstrip().upper().split()[0] != "SELECT"]          # 읽기 전용


def test_text_facts_match_repo_reuse_facts(env, mdb):
    """모니터의 SQL 은 repo.reuse_facts 와 다른 파일(numpy 없는 이미지용)에 있다 — 같은 시드 DB 에서 두 값이 같아야 어긋남이 고정된다.
    바퀴를 넘은 샤드·건너뜀·소진 화자가 있는 시드와, 장부가 어긋난 변형 두 경우 모두."""
    from lib import repo

    def same() -> None:
        f = repo.reuse_facts(mdb, kit.INFRA)
        t = mq.snapshot_view(mq.merge_facts([mq.snapshot_facts(env.src.mdb)]), 100.0)["texts"]
        assert (t["total_lines"], t["consumed"], t["baseline"], t["assigned"], t["invalid"], t["dup_skipped"]) == (
            f["total_lines"], f["consumed"], f["baseline"], f["assigned"], f["invalid"], f["dup_skipped"])
        assert t["discarded"] == f["unaccounted"]
        assert (t["passes_done"], t["passes_max"], t["exhausted_speakers"]) == (f["passes_done"], f["passes_max"], f["speakers_exhausted"])
        assert t["reuse_mean"] == pytest.approx(f["reuse_mean"]) and t["reuse_max_bound"] == f["reuse_max"]

    same()
    assert mq.text_facts(env.src.mdb)["exhausted_speakers"] == kit.TEXT_EXHAUSTED
    def perturb(cur):
        cur.execute("UPDATE text_shards SET cursor_line=cursor_line + 1000 WHERE n_lines=200")      # 더 돌았지만 장부는 그대로 → 버림 1000
        cur.execute("UPDATE planner_reuse SET texts_dup_skipped=texts_dup_skipped + 5")
        cur.execute("UPDATE speaker_keys SET exh_lines=1700")                                          # 전원 소진
    mdb.call_with_retry(perturb)
    same()
    t = mq.text_facts(env.src.mdb)
    assert t["discarded"] == 1000 - 5 and t["exhausted_speakers"] == 3
