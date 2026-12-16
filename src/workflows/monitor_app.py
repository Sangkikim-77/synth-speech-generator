"""모니터링 웹 페이지 (LLD §10, R3·R11·R12·R16).

    python -m workflows.monitor_app --config /app/config.yaml --env-file /app/.env [--port 8080] [--check]

- 구조는 크롤러 모니터링 페이지(audio-source `monitor/app.py`)를 따른다: Flask 단일 앱,
  `/api/monitoring/*` JSON + 프런트 폴링, 느린 집계는 **백그라운드 스레드가 미리 계산한 캐시**.
  (크롤러 키워드·채널 탭은 없고, DB 스키마·쿼리는 이 프로젝트 것 — `lib/monitor_queries.py`.)
- DB 는 `monitoring.sources[].env_prefix` 의 5키(`<PREFIX>HOST/PORT/USER/PASSWORD/NAME`)로 접속하며 하나라도 없으면
  시작하지 않는다(fail-closed, 폴백 없음). 세션은 읽기 전용으로 연다. 운영에서는 SELECT 만 가진 계정(`DB_RO_*`)을 쓴다.
- 3.6억 행 `utterances` 는 훑지 않는다 — 집계 테이블·`workers`·`batches` 만 읽고, 들어보기는 최근 작업 묶음의
  발화를 PK 범위로, 실패 탭은 PK 점조회(`utt_id IN`)로만 읽는다(`MonitorDb.rows` 가 그 밖의 `utterances` 쿼리를 거부).
- 쓰기는 **재시도 요청과 채택 요청 둘뿐**이다(`POST /api/monitoring/retry` · `POST /api/monitoring/accept`): 별도 계정 `DB_RETRY_*`(5키가 다 있을 때만 켜짐, 읽기 계정으로 폴백하지
  않음)로 요청 때만 연결해 UPDATE 한 문장만 낸다(`lib/monitor_retry.py`). 읽기 계정 세션은 계속 읽기 전용이다. 채택 요청은 「실패한 소리」를 사람이 들어 보고 문제 없다고 한 행을
  `accept_requested` 로 올리는 요청만 기록하고, 실제 채택은 planner 가 한다 — 파이프라인 정본(`lib.failures`)이 없거나 DB 가 v7 이전이면 이 기능이 꺼진다(버튼 숨김·POST 409).
- 인증이 없다 — 신뢰할 수 있는 네트워크 안에서만 노출한다(재시도 요청은 확인 창 + 요청자 이름/접속 IP 기록).
"""

from __future__ import annotations

import argparse
import io
import logging
import os
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pymysql
from flask import Flask, Response, abort, jsonify, redirect, request, send_file

from lib import monitor_failures as mf
from lib import monitor_queries as mq
from lib.bins import overflow_bin_id
from lib.config import AppConfig, load_config, load_db_creds
from lib.errors import ConfigError, SpeakerAudioError
from lib.monitor_page import PAGE_HTML
from lib.monitor_paths import SPEAKER_ID_RE, PathDenied, PathMissing, resolve_in_roots, resolve_under
from lib.monitor_retry import (
    AcceptUnavailable,
    RetryRequestError,
    RetryWriter,
    accept_canon,
    clean_requester,
    same_db,
    validate_utt_ids,
)

log = logging.getLogger("monitor_app")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXIT_OK, EXIT_CONFIG, EXIT_DB = 0, 2, 3
DAEMON_TTL_SEC = 10.0       # 작업자 화면은 '마지막 신호 N초 전'이 핵심이라 캐시를 짧게
FACT_KINDS = ("snapshot", "deadline", "speakers", "speaker_stats")


class SourceError(Exception):
    """소스 하나를 읽지 못했다."""


@dataclass
class Source:
    """모니터링 대상 하나 (= DB 하나 + 그 안의 인프라 + 음성 폴더)."""

    name: str
    mdb: mq.MonitorDb


class Cache:
    """(종류, 소스) → (계산 시각, 값). 오래돼도 마지막 값을 돌려주고, 새로 계산하다 실패하면 낡은 값을 쓴다."""

    def __init__(self) -> None:
        """빈 캐시."""
        self._d: dict[tuple, tuple[float, Any]] = {}
        self._locks: dict[tuple, threading.Lock] = {}
        self._guard = threading.Lock()
        self.has_warmer = False  # 백그라운드 갱신 스레드가 돌고 있을 때만 '낡은 값 먼저 반환'을 허용한다

    def _lock(self, key: tuple) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault(key, threading.Lock())

    def peek(self, key: tuple) -> tuple[float, Any] | None:
        """계산 없이 현재 항목."""
        return self._d.get(key)

    def get(self, key: tuple, fn: Callable[[], Any], ttl: float, stale_ok: bool = True) -> tuple[float, Any]:
        """ttl 안이면 캐시, 아니면 계산(키별 잠금으로 동시 중복 계산 방지).

        stale_ok=True 이고 갱신 스레드가 돌고 있으면 낡은 값(ttl 의 10배 이내)을 **먼저 돌려준다** — 느린 집계 때문에
        화면이 멈추지 않게. 값이 없거나 너무 낡았으면 동기로 계산한다. 계산 실패 시 낡은 값이 있으면 그것을 쓴다.
        """
        hit = self._d.get(key)
        age = (time.time() - hit[0]) if hit else None
        if hit and age < ttl:
            return hit
        if hit and stale_ok and self.has_warmer and age < max(ttl * 10, 30.0):
            return hit
        with self._lock(key):
            hit = self._d.get(key)
            if hit and time.time() - hit[0] < ttl:
                return hit
            try:
                val = fn()
            except Exception:
                if hit:
                    log.warning("캐시 갱신 실패 — 낡은 값 사용: %s", key, exc_info=True)
                    return hit
                raise
            self._d[key] = (time.time(), val)
            return self._d[key]

    def refresh(self, key: tuple, fn: Callable[[], Any]) -> None:
        """무조건 다시 계산해 저장 (백그라운드 스레드용). 실패하면 기존 값을 그대로 둔다."""
        with self._lock(key):
            self._d[key] = (time.time(), fn())


def _bins_of(cfg: AppConfig) -> list[dict[str, Any]]:
    """길이 구간 표시 경계 + 「범위 밖」(마지막 구간 id + 1, hi_sec=None). 목표 비율은 없다(R14 철회) — 분포 표시용이다."""
    bins = [{"id": b.id, "lo_sec": b.lo_sec, "hi_sec": b.hi_sec} for b in cfg.planner.length_bins]
    bins.append({"id": overflow_bin_id(cfg.planner.length_bins), "lo_sec": cfg.planner.length_bins[-1].hi_sec,
                 "hi_sec": None, "out_of_range": True})
    return bins


def _int_arg(name: str, default: int | None = None, lo: int | None = None, hi: int | None = None) -> int | None:
    """쿼리 파라미터 정수 (잘못되면 400)."""
    raw = request.args.get(name, "").strip()
    if raw == "":
        return default
    try:
        v = int(raw)
    except ValueError:
        abort(400, description=f"{name} 는 정수여야 합니다")
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        abort(400, description=f"{name} 범위 오류")
    return v


def _float_arg(name: str) -> float | None:
    raw = request.args.get(name, "").strip()
    if raw == "":
        return None
    try:
        v = float(raw)
    except ValueError:
        abort(400, description=f"{name} 는 숫자여야 합니다")
    if v != v or v in (float("inf"), float("-inf")):
        abort(400, description=f"{name} 범위 오류")
    return v


def create_app(cfg: AppConfig, sources: list[Source],
               ref_roots: list[Path] | None = None, path_map: dict[str, str] | None = None,
               retry: RetryWriter | None = None) -> Flask:
    """Flask 앱 조립. (백그라운드 갱신 스레드는 `app.start_background()` 로 따로 시작한다.)

    retry: 재시도 요청(실패 탭의 유일한 쓰기)용 별도 계정 도구. None 이면 기능이 꺼진다 — 읽기 계정으로 폴백하지 않는다.
    """
    app = Flask(__name__)
    app.json.ensure_ascii = False  # type: ignore[attr-defined]
    app.json.sort_keys = False  # type: ignore[attr-defined]
    mon = cfg.monitoring
    by_name = {s.name: s for s in sources}
    cache = Cache()
    bins = _bins_of(cfg)
    target_h = float(cfg.project.target_hours)
    roots = [Path(r) for r in (ref_roots or [])]
    ttl = float(mon.cache_refresh_sec)

    def pick(name: str | None) -> list[Source]:
        """source 파라미터 → 대상 소스들 (없으면 전부, 모르는 이름이면 404)."""
        if not name:
            return list(sources)
        if name not in by_name:
            abort(404, description=f"알 수 없는 소스: {name}")
        return [by_name[name]]

    def collect(kind: str, srcs: list[Source], fn: Callable[[Source], Any], ttl_: float | None = None,
                extra: tuple = ()) -> tuple[list[Any], list[dict[str, str]], float]:
        """소스마다 캐시를 거쳐 값을 모은다. 일부 소스가 실패해도 나머지로 계속하고 errors 에 남긴다."""
        parts, errs, ts = [], [], []
        for s in srcs:
            try:
                t, v = cache.get((kind, s.name) + extra, lambda s=s: fn(s), ttl if ttl_ is None else ttl_,
                                 kind in FACT_KINDS)
                parts.append(v)
                ts.append(t)
            except Exception as e:  # noqa: BLE001 - 소스 하나의 어떤 오류든 화면에는 '오류 소스'로 보여 준다
                log.warning("소스 %s 읽기 실패(%s): %s", s.name, kind, e)
                errs.append({"source": s.name, "error": f"{type(e).__name__}: {str(e)[:200]}"})
        if not parts:
            raise SourceError("; ".join(f"{e['source']}: {e['error']}" for e in errs) or "소스가 없습니다")
        return parts, errs, min(ts)

    def out(payload: dict[str, Any], errs: list[dict[str, str]], cached_at: float | None = None) -> Response:
        payload["errors"] = errs
        if cached_at is not None:
            payload["cached_at"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(cached_at))
        return jsonify(mq.clean(payload))

    @app.errorhandler(SourceError)
    def _source_error(e: SourceError) -> tuple[Response, int]:
        return jsonify({"error": f"DB 를 읽지 못했습니다 — {e}"}), 503

    @app.errorhandler(400)
    @app.errorhandler(404)
    def _http_error(e: Any) -> tuple[Response, int]:
        return jsonify({"error": getattr(e, "description", str(e))}), e.code

    # ---------------------------------------------------------------- 페이지
    @app.get("/")
    def index() -> Response:
        return redirect("/monitoring")

    @app.get("/monitoring")
    def monitoring() -> Response:
        return Response(PAGE_HTML, mimetype="text/html")

    # ---------------------------------------------------------------- API
    @app.get("/api/monitoring/snapshot")
    def api_snapshot() -> Response:
        parts, errs, at = collect("snapshot", pick(request.args.get("source")), lambda s: mq.snapshot_facts(s.mdb))
        return out(mq.snapshot_view(mq.merge_facts(parts), target_h), errs, at)

    @app.get("/api/monitoring/daily")
    def api_daily() -> Response:
        days = _int_arg("days", 14, 1, 90) or 14

        def facts(s: Source) -> dict[str, Any]:
            return {"rows": mq.daily_rows(s.mdb, days + 1), "today": s.mdb.now().date()}

        parts, errs, at = collect("daily", pick(request.args.get("source")), facts, extra=(days,))
        rows = [r for p in parts for r in p["rows"]]
        return out(mq.daily_view(rows, max(p["today"] for p in parts), days), errs, at)

    @app.get("/api/monitoring/daemons")
    def api_daemons() -> Response:
        def view(s: Source) -> dict[str, Any]:
            return mq.daemons_view(s.mdb, mon.dead_after_sec, mon.stall_after_sec)

        parts, errs, at = collect("daemons", pick(request.args.get("source")), view, ttl_=DAEMON_TTL_SEC)
        return out(mq.merge_daemons(parts), errs, at)

    @app.get("/api/monitoring/deadline")
    def api_deadline() -> Response:
        srcs = pick(request.args.get("source"))
        sparts, errs, at = collect("snapshot", srcs, lambda s: mq.snapshot_facts(s.mdb))
        dparts, derrs, _ = collect("deadline", srcs, lambda s: mq.deadline_facts(s.mdb))
        snap = mq.snapshot_view(mq.merge_facts(sparts), target_h)
        view = mq.deadline_view(mq.merge_deadline_facts(dparts), snap, target_h, cfg.project.deadline, bins,
                                 cfg.planner.target_hours_per_speaker, cfg.project.start_date)
        return out(view, errs + [e for e in derrs if e not in errs], at)

    @app.get("/api/monitoring/bins")
    def api_bins() -> Response:
        return jsonify({"bins": bins})

    @app.get("/api/monitoring/speakers")
    def api_speakers() -> Response:
        parts, errs, at = collect("speakers", pick(request.args.get("source")), lambda s: mq.speakers_facts(s.mdb, bins))
        allrows = [r for p in parts for r in p]
        rows = mq.filter_speakers(allrows, request.args.get("q", ""), request.args.get("active", ""),
                                  request.args.get("sort", "synth_desc"), request.args.get("platform", ""),
                                  request.args.get("gender", ""), request.args.get("phone_like", ""))
        off = _int_arg("offset", 0, 0) or 0
        lim = _int_arg("limit", 50, 1, 200) or 50
        return out({"total": len(rows), "total_all": len(allrows), "items": rows[off:off + lim], "bins": bins,
                    "platforms": sorted({r["platform"] for r in allrows if r["platform"]}),
                    "legacy_schema": any(r["legacy_schema"] for r in allrows)}, errs, at)

    @app.get("/api/monitoring/speaker_stats")
    def api_speaker_stats() -> Response:
        """Speaker 현황 탭: DB speakers 표(BLOB 제외 열)와 agg_speaker_bin 합만으로 만든 요약 통계. 등록된 화자 전체 기준. platform=radio,nia(칩 이름 쉼표 구분, 합집합)이면 품질 3개 통계만 그 출처 화자로 다시 센다(맨 위 화자 수·성별·출처와 화자별 실패는 전체 기준)."""
        parts, errs, at = collect("speaker_stats", pick(request.args.get("source")), lambda s: mq.speaker_stats_facts(s.mdb))
        plats: list[str] = []
        for tok in request.args.get("platform", "").split(","):
            if tok.strip():
                k = mq.norm_platform(tok)
                if not mq.PLATFORM_TOKEN_RE.fullmatch(k):
                    abort(400, description="platform 은 영문 소문자·숫자·_.- 로 된 출처 이름(쉼표로 여러 개)이어야 합니다")
                plats.append(k)
        return out(mq.speaker_stats_view(parts, plats), errs, at)

    def find_speaker(speaker: str, source_arg: str | None) -> tuple[Source | None, dict[str, Any] | None]:
        """캐시된 화자 행(speaker_stats)에서 화자 ID 로 소스와 행을 찾는다 — 화자 ID 정규식은 부르는 쪽이 이미 검증했다."""
        for s in pick(source_arg):
            _, facts = cache.get(("speaker_stats", s.name), lambda s=s: mq.speaker_stats_facts(s.mdb), ttl, True)
            for r in facts["rows"]:
                if r["speaker_id"] == speaker:
                    return s, r
        return None, None

    @app.get("/api/monitoring/listen_speakers")
    def api_listen_speakers() -> Response:
        """들어보기 화자 목록: 출처 칩(하나)·성별(M·F·U 하나)·전화음만(phone=1)·품질 정렬(sort)로 거른 화자를 offset 부터 limit(≤50)명. 캐시된 speakers 사실만 쓴다."""
        plat = mq.norm_platform(request.args.get("platform", ""))
        if plat and not mq.PLATFORM_TOKEN_RE.fullmatch(plat):
            abort(400, description="platform 은 영문 소문자·숫자·_.- 로 된 출처 이름 하나여야 합니다")
        gender = request.args.get("gender", "").strip()
        if gender and gender not in ("M", "F", "U"):
            abort(400, description="gender 는 M·F·U 중 하나여야 합니다")
        sort = request.args.get("sort", "").strip()
        if sort and sort not in mq.LISTEN_SORTS:
            abort(400, description=f"sort 는 {', '.join(mq.LISTEN_SORTS)} 중 하나여야 합니다")
        phone = request.args.get("phone", "").strip()
        if phone not in ("", "0", "1"):
            abort(400, description="phone 은 1 이거나 비워야 합니다")
        age = request.args.get("age", "").strip()
        if age and age not in mq.AGE_BUCKETS:
            abort(400, description=f"age 는 {', '.join(mq.AGE_BUCKETS)} 중 하나여야 합니다")
        off = _int_arg("offset", 0, 0, 100_000) or 0
        lim = _int_arg("limit", 20, 1, mq.LISTEN_SPEAKER_MAX_LIMIT) or 20
        parts, errs, at = collect("speaker_stats", pick(request.args.get("source")), lambda s: mq.speaker_stats_facts(s.mdb))
        rows = [r for p in parts for r in p["rows"]]
        got = mq.filter_listen_speakers(rows, plat, gender, sort, phone == "1", age)
        pc = mq.platform_counts(rows)                                     # 칩 목록·명수 = DB 값 기준(고정 4 + DB 의 그 밖의 값, nia_ 는 nia 에 묶음)
        gc = {"M": 0, "F": 0, "U": 0}
        ac = {b: 0 for b in mq.AGE_BUCKETS}                               # 칩별 화자 수(전체 기준 — 성별·출처와 같은 규칙), 칸 순서 고정(모름 맨 끝)
        for r in rows:
            gc[mq.gender_key(r["gender"])] += 1
            ac[mq.age_bucket(r)] += 1
        page = got[off:off + lim]
        extras: dict[tuple[str, str], dict[str, Any]] = {}                # 이 쪽 화자만: 참조 문장(PK 점조회)·구간별 합성 초(집계표) — 소스마다 쿼리 2개
        for s in pick(request.args.get("source")):
            ids = [r["speaker_id"] for r in page if r["source"] == s.name]
            try:
                for sid, ex in mq.listen_row_extras(s.mdb, ids).items():
                    extras[(s.name, sid)] = ex
            except Exception as e:  # noqa: BLE001 - 행 부가 정보(참조 문장·구간 막대)가 안 읽혀도 목록은 보여 준다
                log.warning("목록 부가 정보 읽기 실패(%s): %s", s.name, e)
                errs.append({"source": s.name, "error": f"{type(e).__name__}: {str(e)[:200]}"})
        items = []
        for r in page:
            ex = extras.get((r["source"], r["speaker_id"]), {"ref_text": "", "ref_cut": False, "bin_sec": {}})
            items.append({"speaker_id": r["speaker_id"], "source": r["source"], "platform": mq.norm_platform(r["platform"]), "gender": mq.gender_key(r["gender"]),
                          "dnsmos": r["dnsmos"], "ref_sec": r["ref_sec"], "phone_like": r["phone_like"], "age": mq.age_bucket(r),
                          "ref_text": ex["ref_text"], "ref_cut": ex["ref_cut"], "bin_h": mq.bin_hours(ex["bin_sec"], bins)})
        return out({"total": len(got), "offset": off, "limit": lim, "items": items, "platform_counts": pc, "gender_counts": gc, "age_counts": ac, "all": len(rows),
                    "bins": bins}, errs, at)

    def speaker_arg() -> str:
        speaker = request.args.get("speaker", "").strip()
        if not SPEAKER_ID_RE.match(speaker):
            abort(400, description="화자 ID 형식이 올바르지 않습니다")
        return speaker

    @app.get("/api/monitoring/speaker_detail")
    def api_speaker_detail() -> Response:
        """선택한 화자의 세부: 참조 문장·출처·성별(추정)·음질·길이·전화음 + 누적 합성 시간·발화 수 + 길이 구간별 합성 비율(이 화자만) + 처음 실패(이 화자만)."""
        speaker = speaker_arg()
        s, row = find_speaker(speaker, request.args.get("source"))
        if s is None or row is None:
            abort(404, description="없는 화자")
        d = mq.speaker_detail_facts(s.mdb, speaker)
        _, ff = cache.get(("speaker_fail", s.name), lambda: mq.speaker_fail_all_facts(s.mdb), ttl, False)
        ent = next((x for x in ff["speakers"] if x["speaker_id"] == speaker), None)
        sub = {"has_table": ff["has_table"], "speakers": [ent] if ent else [], "ok_total": ent["ok"] if ent else d["synth_utts"], "truncated": ff["truncated"]}
        fail = mq.speaker_fail_view([{"fail": sub}])
        fail.pop("top", None)
        fail["kinds"] = [{"kind": k, "n": n} for k, n in sorted((ent or {"kinds": {}})["kinds"].items(), key=lambda kv: (-kv[1], kv[0]))[:2]]
        return out({"speaker_id": speaker, "source": s.name, "platform": mq.norm_platform(row["platform"]), "gender": mq.gender_key(row["gender"]),
                    "dnsmos": row["dnsmos"], "ref_sec": row["ref_sec"], "phone_like": row["phone_like"], "ref_text": d["ref_text"] or "",
                    "synth_h": d["synth_h"], "synth_utts": d["synth_utts"], "length_bins": mq.length_bin_share([d], bins), "fail": fail}, [])

    @app.get("/api/monitoring/speaker_utterances")
    def api_speaker_utterances() -> Response:
        """화자 한 명의 합성 문장을 쪽으로: mode=latest(최신순) | random(seed 로 고정한 무작위 순서 — 쪽 사이 겹침 없음), offset(≤200,000)·limit(≤100). PK 범위만 읽는다."""
        speaker = speaker_arg()
        mode = request.args.get("mode", "latest").strip() or "latest"
        if mode not in ("latest", "random"):
            abort(400, description="mode 는 latest·random 중 하나여야 합니다")
        seed = request.args.get("seed", "").strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]{0,32}", seed):
            abort(400, description="seed 는 영문·숫자·_- 32자 이하여야 합니다")
        off = _int_arg("offset", 0, 0, mq.UTT_OFFSET_MAX) or 0
        lim = _int_arg("limit", mq.UTT_PAGE_MAX, 1, mq.UTT_PAGE_MAX) or mq.UTT_PAGE_MAX
        s, row = find_speaker(speaker, request.args.get("source"))
        if s is None or row is None:
            abort(404, description="없는 화자")
        rows, total = mq.speaker_utterance_page(s.mdb, speaker, mode, seed, off, lim)
        items = [mq.listen_item(r, s.name, s.mdb.audio_root, lambda x: quote(str(x), safe="")) for r in rows]
        return out({"speaker_id": speaker, "mode": mode, "seed": seed, "offset": off, "limit": lim, "total": total, "items": items}, [])

    @app.get("/api/monitoring/listen")
    def api_listen() -> Response:
        speaker = request.args.get("speaker", "").strip()
        if speaker and not SPEAKER_ID_RE.match(speaker):
            abort(400, description="화자 ID 형식이 올바르지 않습니다")
        limit = _int_arg("limit", 30, 1, 50) or 30
        filters = {f"{p}_{c}": _float_arg(f"{p}_{c}") for c in mq.LISTEN_SCORE_FILTERS for p in ("min", "max")}
        bin_id, batch_id = _int_arg("bin", None, 0, 127), _int_arg("batch_id", None, 0)   # 잘못된 값은 여기서 400
        shuffle, token_limit = request.args.get("shuffle") == "1", request.args.get("token_limit") == "1"
        items, errs = [], []
        for s in pick(request.args.get("source")):
            try:
                rows = mq.listen_query(s.mdb, speaker, bin_id, batch_id, limit, shuffle, token_limit, filters)
                items += [mq.listen_item(r, s.name, s.mdb.audio_root, lambda x: quote(str(x), safe="")) for r in rows]
            except Exception as e:  # noqa: BLE001
                log.warning("들어보기 실패(%s): %s", s.name, e)
                errs.append({"source": s.name, "error": f"{type(e).__name__}: {str(e)[:200]}"})
        if not items and errs and len(errs) == len(pick(request.args.get("source"))):
            raise SourceError("; ".join(f"{e['source']}: {e['error']}" for e in errs))
        items.sort(key=lambda r: (r["synth_done_at"] or "", r["utt_id"]), reverse=True)
        return out({"items": items[:limit]}, errs)

    def retry_ok(s: Source) -> bool:
        """이 소스에 재시도 요청을 쓸 수 있는가: 재시도 계정이 설정돼 있고, 그 계정이 가리키는 DB(host·port·database)가 이 소스의 읽기 DB 와
        같을 때만 (소스 수와 상관없이 — 다른 DB 의 utt_id 를 엉뚱한 DB 에 쓰지 않도록)."""
        return retry is not None and same_db(s.mdb.db.creds, retry.creds)

    def accept_ok(s: Source) -> bool:
        """이 소스에서 채택 요청을 쓸 수 있는가: 재시도와 같은 계정·같은 DB(`retry_ok`) + 파이프라인 정본이 있고(`accept_canon`) + DB 가 v7 이상(retry_state ENUM 에 정본 상태 값).
        DB 를 못 읽으면 False(목록은 그대로 보인다 — 오류로 만들지 않는다)."""
        if not retry_ok(s) or accept_canon() is None:
            return False
        try:
            return mf.accept_schema_ok(s.mdb)
        except Exception as e:  # noqa: BLE001 - 읽기 실패는 기능 끔으로 처리한다
            log.warning("채택 기능 판정 실패(%s): %s", s.name, type(e).__name__)
            return False

    @app.get("/api/monitoring/failures")
    def api_failures() -> Response:
        """실패 탭: 「처리할 일 목록」 — utt_failures 에서 재시도로 대체된 행을 뺀 기본 보기를 최신순 쪽 나누기 + 분류별 건수.
        파라미터: kind·node·retry_state(DB 상태)·view_state(need|running|failed|refused|accepting=채택 중|succeeded=재시도 성공 이력|accepted=채택됨 이력)·period·offset·limit·all=1(숨긴 행까지).
        응답의 accept_enabled·행의 can_accept 는 채택 버튼 여부(서버 조건 = `acceptable`(정본 SQL 점조회, 꺼져 있으면 False) + 기능 켜짐). 읽기 전용 계정만 쓴다(재시도 계정은 쓰지 않는다)."""
        kind = request.args.get("kind", "").strip()[:32]
        node = request.args.get("node", "").strip()[:64]
        state = request.args.get("retry_state", "").strip()
        period = request.args.get("period", "all").strip() or "all"
        view_state = request.args.get("view_state", "").strip()
        show_all = request.args.get("all", "") == "1"          # 재시도로 대체돼 숨긴 행(done·이어진 failed_again)까지 보는 테스트·감사용 보기
        if state and state not in mf.RETRY_STATES:
            abort(400, description="retry_state 값이 올바르지 않습니다")
        if view_state and view_state not in mf.FILTER_VIEWS:
            abort(400, description="view_state 는 need·running·failed·refused·accepting·succeeded·accepted 중 하나여야 합니다")
        if period not in mf.PERIODS:
            abort(400, description="period 는 all·today·7d 중 하나여야 합니다")
        off = _int_arg("offset", 0, 0) or 0
        lim = _int_arg("limit", 50, 1, mf.PAGE_MAX) or 50
        srcs = pick(request.args.get("source"))
        parts: list[tuple[Source, dict[str, Any]]] = []
        errs: list[dict[str, str]] = []
        for s in srcs:
            try:
                parts.append((s, mf.failures_facts(s.mdb, kind, node, state, period, off + lim, view_state, show_all)))
            except Exception as e:  # noqa: BLE001 - 소스 하나의 어떤 오류든 '오류 소스'로 보여 준다
                log.warning("실패 목록 읽기 실패(%s): %s", s.name, e)
                errs.append({"source": s.name, "error": f"{type(e).__name__}: {str(e)[:200]}"})
        if not parts:
            raise SourceError("; ".join(f"{e['source']}: {e['error']}" for e in errs) or "소스가 없습니다")
        tables = [(s, f) for s, f in parts if f["has_table"]]
        merged = sorted(((r["failed_at"], int(r["utt_id"]), s, r) for s, f in tables for r in f["rows"]),
                        key=lambda x: (x[0], x[1]), reverse=True)[off:off + lim]
        items: list[dict[str, Any]] = []
        for s, f in tables:
            mine = [r for _, _, ss, r in merged if ss is s]
            if not mine:
                continue
            try:
                got = mf.failure_items(s.mdb, s.name, mine, f["cols"], lambda x: quote(str(x), safe=""))
            except Exception as e:  # noqa: BLE001
                log.warning("실패 문장 읽기 실패(%s): %s", s.name, e)
                errs.append({"source": s.name, "error": f"{type(e).__name__}: {str(e)[:200]}"})
                continue
            acc = accept_ok(s)
            ok_ids: set[int] = set()
            if acc:
                try:        # 서버 조건 그대로: 읽기 계정으로 정본 ACCEPTABLE_SQL 점조회(화면 판정을 따로 쓰지 않는다)
                    ok_ids = mf.acceptable_ids(s.mdb, [int(it["utt_id"]) for it in got])
                except Exception as e:  # noqa: BLE001 - 점조회 실패는 이 소스의 채택 단추만 끈다(목록은 그대로)
                    log.warning("채택 대상 점조회 실패(%s): %s", s.name, type(e).__name__)
                    acc = False
            for it in got:
                it["acceptable"] = int(it["utt_id"]) in ok_ids
                it["can_retry"] = retry_ok(s) and it["view_state"] in mf.CLICKABLE_VIEWS and bool(it["retryable"])    # 서버 UPDATE 조건과 같은 판정
                it["can_accept"] = acc and it["acceptable"] and it["view_state"] in mf.ACCEPT_VIEWS and bool(it["fail_audio_url"])   # 서버 조건(acceptable) + 기능 켜짐 + 소리 주소
            items += got
        items.sort(key=lambda it: (it["failed_at"], int(it["utt_id"])), reverse=True)
        kinds: dict[str, int] = {}
        for _, f in tables:
            for k in f["kinds"]:
                kinds[k["kind"]] = kinds.get(k["kind"], 0) + k["n"]
        return out({
            "has_table": bool(tables), "retry_configured": retry is not None,
            "retry_enabled": any(retry_ok(s) for s, _ in tables),
            "accept_enabled": any(accept_ok(s) for s, _ in tables),
            "retry_note": ("재시도용 DB 계정이 가리키는 DB 가 이 화면의 DB 와 달라 재시도를 끄고 목록만 보여 줍니다"
                           if retry is not None and tables and not any(retry_ok(s) for s, _ in tables) else None),
            "total": sum(f["total"] for _, f in tables), "total_all": sum(f["total_all"] for _, f in tables),
            "truncated": any(f["truncated"] for _, f in tables), "total_rows": sum(f["total_rows"] for _, f in tables),
            "calculated_rows": sum(f["calculated_rows"] for _, f in tables),
            "kinds": [{"kind": k, "n": n} for k, n in sorted(kinds.items(), key=lambda kv: (-kv[1], kv[0]))],
            "nodes": sorted({n for _, f in tables for n in f["nodes"]}), "items": items,
            "offset": off, "limit": lim}, errs)

    @app.post("/api/monitoring/retry")
    def api_retry() -> tuple[Response, int] | Response:
        """재시도 요청: `retry_state IN ('none','failed_again')` 인 행만 requested 로 바꾼다(계약 §3-1). 별도 계정으로 UPDATE 한 문장만 쓴다.

        본문(JSON): {utt_ids: [정수 ≤ 200개], requested_by: "이름"(≤ 64자, 없으면 접속 IP), source: "소스 이름"(소스가 여럿일 때 필수)}.
        응답: {changed: 바뀐 건수, asked: 요청 건수, requested_by, source}. 비밀(계정 정보)은 응답·로그에 없다.
        """
        if retry is None:
            return jsonify({"error": "재시도 기능이 꺼져 있습니다 (재시도용 DB 계정이 설정되지 않았습니다)"}), 403
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({"error": "JSON 본문(application/json)이 필요합니다"}), 415
        try:
            ids = validate_utt_ids(body.get("utt_ids"))
            who = clean_requester(body.get("requested_by"), request.remote_addr or "unknown")
        except RetryRequestError as e:
            return jsonify({"error": str(e)}), 400
        name = body.get("source")
        if name is not None and not isinstance(name, str):
            return jsonify({"error": "source 는 문자열이어야 합니다"}), 400
        if not name and len(sources) > 1:
            return jsonify({"error": "소스가 여럿이라 source 가 필요합니다"}), 400
        s = by_name.get(name) if name else sources[0]
        if s is None:
            return jsonify({"error": f"알 수 없는 소스: {name}"}), 404
        if not retry_ok(s):
            return jsonify({"error": "이 소스에는 재시도를 쓸 수 없습니다 (재시도 계정이 가리키는 DB 가 다릅니다)"}), 403
        try:
            table_ok = mf.has_table(s.mdb)         # 읽기 계정으로 확인(재시도 계정은 UPDATE 외 SQL 을 내지 않는다)
        except Exception as e:  # noqa: BLE001 - 읽기 DB 가 안 되면 요청도 받지 않는다
            log.warning("재시도 전 표 확인 실패(%s): %s", s.name, type(e).__name__)
            return jsonify({"error": "DB 를 읽지 못해 재시도 요청을 받지 않았습니다"}), 503
        if not table_ok:
            return jsonify({"error": "이 DB 에는 실패 목록 표가 없습니다"}), 409
        try:
            changed = retry.request(ids, who, s.mdb.infra_ids)
        except pymysql.MySQLError as e:       # 연결·권한·SQL 오류 — 오류 번호만 알린다(메시지에 접속 정보가 섞일 수 있다)
            code = e.args[0] if e.args and isinstance(e.args[0], int) else None
            log.warning("재시도 요청 저장 실패(%s): %s 오류 번호 %s", s.name, type(e).__name__, code)
            return jsonify({"error": f"재시도 요청을 저장하지 못했습니다 (DB 오류 번호 {code})"}), 503
        log.info("재시도 요청: 소스=%s 요청 %d건 → 바뀐 %d건 (요청자 %s)", s.name, len(ids), changed, who)
        return jsonify({"changed": changed, "asked": len(ids), "requested_by": who, "source": s.name})

    @app.post("/api/monitoring/accept")
    def api_accept() -> tuple[Response, int] | Response:
        """채택 요청: 사람이 「실패한 소리」를 들어 보고 문제 없다고 한 행을 `accept_requested` 로 바꾼다(정본 ACCEPTABLE_SQL 에 맞는 행만). 별도 계정으로 UPDATE 한 문장만 쓴다.
        실제 채택(소리 이동·재측정·집계)은 planner 가 한다 — 이 요청은 기록만 한다.

        본문·응답은 /retry 와 같다: {utt_ids: [정수 ≤ 200개], requested_by: "이름"(≤ 64자, 없으면 접속 IP), source: "소스 이름"(소스가 여럿일 때 필수)} → {changed, asked, requested_by, source}.
        꺼짐: 재시도 계정 없음·다른 DB → 403, 파이프라인 정본이 없거나(반영 전) DB 가 v7 이전이면 409.
        """
        if retry is None:
            return jsonify({"error": "채택 기능이 꺼져 있습니다 (재시도용 DB 계정이 설정되지 않았습니다)"}), 403
        if accept_canon() is None:
            return jsonify({"error": "채택 기능을 아직 쓸 수 없습니다 (파이프라인 쪽 채택 정의가 반영되지 않았습니다)"}), 409
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({"error": "JSON 본문(application/json)이 필요합니다"}), 415
        try:
            ids = validate_utt_ids(body.get("utt_ids"))
            who = clean_requester(body.get("requested_by"), request.remote_addr or "unknown")
        except RetryRequestError as e:
            return jsonify({"error": str(e)}), 400
        name = body.get("source")
        if name is not None and not isinstance(name, str):
            return jsonify({"error": "source 는 문자열이어야 합니다"}), 400
        if not name and len(sources) > 1:
            return jsonify({"error": "소스가 여럿이라 source 가 필요합니다"}), 400
        s = by_name.get(name) if name else sources[0]
        if s is None:
            return jsonify({"error": f"알 수 없는 소스: {name}"}), 404
        if not retry_ok(s):
            return jsonify({"error": "이 소스에는 채택을 쓸 수 없습니다 (재시도 계정이 가리키는 DB 가 다릅니다)"}), 403
        try:
            table_ok = mf.has_table(s.mdb)
            enum_ok = table_ok and mf.accept_schema_ok(s.mdb)      # 읽기 계정으로 확인(재시도 계정은 UPDATE 외 SQL 을 내지 않는다)
        except Exception as e:  # noqa: BLE001 - 읽기 DB 가 안 되면 요청도 받지 않는다
            log.warning("채택 전 표 확인 실패(%s): %s", s.name, type(e).__name__)
            return jsonify({"error": "DB 를 읽지 못해 채택 요청을 받지 않았습니다"}), 503
        if not table_ok:
            return jsonify({"error": "이 DB 에는 실패 목록 표가 없습니다"}), 409
        if not enum_ok:
            return jsonify({"error": "이 DB 는 아직 채택 요청을 받을 수 없습니다 (스키마 업그레이드 전입니다)"}), 409
        try:
            changed = retry.accept(ids, who, s.mdb.infra_ids)
        except AcceptUnavailable as e:        # 정본 SQL 의 자리표시자 수와 정본 파라미터 수가 다름 — 파이프라인 정의 문제라 켜지 않는다
            log.warning("채택 요청 거부(%s): %s", s.name, e)
            return jsonify({"error": "채택 기능을 아직 쓸 수 없습니다 (파이프라인 쪽 채택 정의가 맞지 않습니다)"}), 409
        except pymysql.MySQLError as e:
            code = e.args[0] if e.args and isinstance(e.args[0], int) else None
            log.warning("채택 요청 저장 실패(%s): %s 오류 번호 %s", s.name, type(e).__name__, code)
            return jsonify({"error": f"채택 요청을 저장하지 못했습니다 (DB 오류 번호 {code})"}), 503
        log.info("채택 요청: 소스=%s 요청 %d건 → 바뀐 %d건 (요청자 %s)", s.name, len(ids), changed, who)
        return jsonify({"changed": changed, "asked": len(ids), "requested_by": who, "source": s.name})

    @app.get("/api/monitoring/health")
    def api_health() -> Response:
        hs = [mq.health(s.mdb) for s in sources]
        return jsonify({"ok": all(h["db_ok"] for h in hs), "sources": hs})

    # ---------------------------------------------------------------- 음성 파일
    @app.get("/audio/<source>/<path:rel>")
    def serve_audio(source: str, rel: str) -> Response:
        s = by_name.get(source)
        if s is None or not s.mdb.audio_root:
            abort(404, description="재생할 수 없는 소스")
        try:
            target = resolve_under(s.mdb.audio_root, rel)
        except PathDenied:
            abort(403, description="허용되지 않은 경로")
        except PathMissing:
            abort(404, description="파일 없음")
        return send_file(target, mimetype="audio/flac" if target.suffix.lower() == ".flac" else None, max_age=3600)

    def _send_ref(path: str | None) -> Response:
        if not path:
            abort(404, description="참조 음성 경로가 없습니다")
        try:
            target = resolve_in_roots(path, roots, path_map)
        except PathDenied:
            abort(403, description="허용되지 않은 경로")
        except PathMissing:
            abort(404, description="파일 없음")
        return send_file(target, mimetype="audio/flac" if target.suffix.lower() == ".flac" else None, max_age=3600)

    @app.get("/refaudio/db/<source>/<speaker_id>")
    def serve_ref_db(source: str, speaker_id: str) -> Response:
        """DB 에 저장된 참조 음성(BLOB)을 한 명분만 읽어 돌려준다 — 파일 경로를 쓰지 않으므로 경로 탈출 여지가 없다."""
        s = by_name.get(source)
        if s is None or not SPEAKER_ID_RE.match(speaker_id):
            abort(404, description="없는 화자")
        try:
            got = mq.ref_audio_of(s.mdb, speaker_id)
        except SpeakerAudioError as e:            # sha256 불일치·빈 BLOB = 손상 — 재생하지 않는다(작업자도 같은 검증으로 거부한다)
            log.warning("참조 음성 손상 %s/%s: %s", source, speaker_id, e)
            abort(502, description="참조 음성이 손상되어 재생할 수 없습니다(sha256 불일치)")
        if got is None:
            abort(404, description="없는 화자")
        if got.blob is None:                      # 이전 판 DB(BLOB 열 없음): 등록된 파일 경로를 허용 폴더 안에서만 연다
            return _send_ref(got.path)
        mime = {"flac": "audio/flac", "wav": "audio/wav", "mp3": "audio/mpeg", "ogg": "audio/ogg"}.get(got.fmt, "application/octet-stream")
        return send_file(io.BytesIO(got.blob), mimetype=mime, max_age=3600, etag=False)

    # ---------------------------------------------------------------- 백그라운드 캐시
    def warm_once() -> None:
        """느린 집계(작업 묶음 상태 카운트 등)를 미리 계산해 캐시에 채운다."""
        for s in sources:
            for kind, fn in (("snapshot", lambda s=s: mq.snapshot_facts(s.mdb)),
                             ("deadline", lambda s=s: mq.deadline_facts(s.mdb)),
                             ("speakers", lambda s=s: mq.speakers_facts(s.mdb, bins)),
                             ("speaker_stats", lambda s=s: mq.speaker_stats_facts(s.mdb))):
                try:
                    cache.refresh((kind, s.name), fn)
                except Exception as e:  # noqa: BLE001
                    log.warning("미리 계산 실패 %s/%s: %s", kind, s.name, e)

    def start_background() -> threading.Thread:
        """갱신 스레드 시작 — 모든 함수·DB 정의가 끝난 뒤에 호출한다(자매 프로젝트의 '정의 전 참조' 레이스 방지)."""
        def loop() -> None:
            while True:
                warm_once()
                time.sleep(max(ttl, 5.0))

        cache.has_warmer = True
        t = threading.Thread(target=loop, name="monitor-warm", daemon=True)
        t.start()
        return t

    app.cache = cache  # type: ignore[attr-defined]
    app.warm_once = warm_once  # type: ignore[attr-defined]
    app.start_background = start_background  # type: ignore[attr-defined]
    return app


def build_sources(cfg: AppConfig) -> list[Source]:
    """config 의 monitoring.sources → 읽기 전용 DB 연결. 접속 키가 하나라도 없으면 ConfigError(폴백 없음)."""
    if not cfg.monitoring.sources:
        raise ConfigError("monitoring.sources", "모니터링 대상이 비어 있다")
    out = []
    for s in cfg.monitoring.sources:
        creds = load_db_creds(s.env_prefix)
        db = mq.make_readonly_db(creds, cfg.db.pool_size)
        out.append(Source(s.name, mq.MonitorDb(s.name, db, tuple(s.infra_ids), s.audio_root)))
    return out


def env_ref_roots() -> list[Path]:
    """이전 판 DB(BLOB 열 없음)의 참조 음성 파일 경로를 읽어도 되는 폴더들: 프로젝트 output + 환경변수 MONITOR_REF_ROOTS(콜론 구분).

    (DB 에 등록된 화자의 참조 음성은 BLOB 으로 읽으므로 여기 해당하지 않는다.)
    """
    roots = [PROJECT_ROOT / "output"]
    roots += [Path(p) for p in os.environ.get("MONITOR_REF_ROOTS", "").split(":") if p]
    return roots


def env_path_map() -> dict[str, str]:
    """선별 결과·DB 에 적힌 컨테이너 경로 → 모니터가 보는 경로. 기본: `/app/` → 프로젝트 루트. MONITOR_PATH_MAP='앞=바꿈,…'."""
    m = {"/app/": str(PROJECT_ROOT).rstrip("/") + "/"}
    for pair in os.environ.get("MONITOR_PATH_MAP", "").split(","):
        if "=" in pair:
            a, b = pair.split("=", 1)
            m[a] = b
    return m


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI 인자."""
    ap = argparse.ArgumentParser(prog="monitor_app")
    ap.add_argument("--config", required=True)
    ap.add_argument("--env-file", default=".env")
    ap.add_argument("--host", default="0.0.0.0")  # noqa: S104 - 컨테이너 안에서 포트 매핑으로 노출
    ap.add_argument("--port", type=int, default=None, help="기본: config monitoring.port")
    ap.add_argument("--check", action="store_true", help="설정·DB 연결만 확인하고 종료")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """모니터 실행. 종료 코드 0 · 2 설정 오류(접속 키 없음 포함) · 3 DB 불가(--check)."""
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        cfg = load_config(args.config, env_path=args.env_file)
        sources = build_sources(cfg)
    except ConfigError as e:
        log.error("설정 오류: %s", e)
        return EXIT_CONFIG
    retry = RetryWriter.from_env()       # DB_RETRY_* 5키가 다 있을 때만 켠다(--env-file 이 위 load_config 에서 환경에 들어왔다). 없으면 None — 폴백 없음
    log.info("재시도 기능: %s", "켜짐 (별도 계정, 요청 때만 연결)" if retry else "꺼짐")
    for s in sources:
        if retry and not same_db(s.mdb.db.creds, retry.creds):
            log.warning("소스 %s: 재시도 계정이 가리키는 DB 가 읽기 DB 와 달라 이 소스의 재시도를 끈다 (DB_RETRY_HOST/PORT/NAME 확인)", s.name)
    app = create_app(cfg, sources, env_ref_roots(), env_path_map(), retry)
    if args.check:
        hs = [mq.health(s.mdb) for s in sources]
        for h in hs:
            log.info("소스 %s: db_ok=%s read_only=%s latency=%sms %s", h["name"], h["db_ok"], h["read_only"],
                     h["latency_ms"], h["error"] or "")
        return EXIT_OK if all(h["db_ok"] for h in hs) else EXIT_DB
    for s in sources:
        h = mq.health(s.mdb)
        if h["db_ok"] and h["read_only"] is False:
            log.warning("소스 %s: 쓰기 권한이 있는 계정입니다 — 읽기 전용(DB_RO_*) 계정을 쓰세요(세션은 읽기 전용으로 열려 있음)", s.name)
    app.start_background()  # type: ignore[attr-defined]
    port = args.port or cfg.monitoring.port
    log.info("모니터링 시작: http://%s:%d/monitoring (소스 %s)", args.host, port, [s.name for s in sources])
    app.run(host=args.host, port=port, threaded=True)
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
