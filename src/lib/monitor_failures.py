'monitor failures'

from __future__ import annotations

import re
import time
from datetime import timedelta
from typing import Any

from lib import failures as canon_mod
from lib.failures import ACCEPT_PREFIX, ORIGIN_SEP, REFUSE_PREFIX, is_accepted
from lib.monitor_queries import MonitorDb, audio_url, shown_pron, utterance_has_pron

FAIL_TABLE = "utt_failures"
RETRY_STATES = ("none", "requested", "queued", "done", "failed_again")
RETRYABLE_STATES = ("none", "failed_again")          # 이 상태일 때만 「재시도」를 누를 수 있다(계약 §3-1 의 WHERE 와 같다)
VIEW_STATES = ("need", "running", "failed", "refused", "accepting")   # 화면 분류(DB 상태 값은 그대로): 재시도 필요 · 재시도 중 · 재시도 실패 · 재시도 불가 · 채택 중
CLICKABLE_VIEWS = ("need", "failed")                    # 재시도 버튼·체크박스가 켜지는 분류
FILTER_VIEWS = VIEW_STATES + ("succeeded", "accepted")  # 「재시도 상태」 필터가 받는 값 — 기본 보기 5종 + 재시도 성공 · 채택됨(이력, 기본 보기에는 없다)
ACCEPT_VIEWS = ("need", "failed", "refused")            # 「실패 아님」 버튼이 켜지는 분류 — 재시도 불가(닫힌 행)도 채택 대상이다(계약 §3-9 「닫힌 행·재열기 행 포함」)
HEAD_LEN = max(len(REFUSE_PREFIX), len(ACCEPT_PREFIX))  # error 머리를 읽는 글자 수(분류에 쓰는 두 접두 중 긴 쪽)
PERIODS = ("all", "today", "7d")
LIGHT_ROW_CAP = 20_000                                # 분류 계산에 읽는 utt_failures 가벼운 열 행의 상한(최신순). 넘으면 응답에 truncated=true — 설정 값이 아니라 모듈 상수. 기본 보기는 읽을 행이 미해결(done 아님) 행뿐이라 보통 넘지 않는다
PAGE_MAX = 100                                        # 한 쪽 최대 행 — 문장 조회 ≤ 2 × 100 = 200개(UTT_IN_MAX)
REQUIRED_COLS = frozenset({"utt_id", "failed_at", "retry_state", "error_kind"})
FAIL_COLS = ("utt_id", "infra_id", "batch_id", "speaker_id", "text_id", "node", "gpu", "worker_id", "error", "error_kind",
             "est_sec", "n_syllables", "token_cap", "failed_at", "retry_state", "requested_at", "requested_by",
             "retry_utt_id", "text", "audio_path")    # 마지막 `text`·`audio_path`(v6)는 선택 열이다 — 표에 있을 때만 읽는다(없으면 조용히 빠진다)
_COLS_TTL_SEC = 60.0


def failure_columns(m: MonitorDb) -> set[str]:
    """utt_failures 의 열 이름 (60초 캐시). 표가 없으면 빈 집합 — 스키마 v4 이하 DB 를 가려내는 데 쓴다."""
    hit = m._cache.get("fail_cols")
    if hit and time.monotonic() - hit[0] < _COLS_TTL_SEC:
        return hit[1]
    cols = {str(r["c"]) for r in m.rows("SELECT COLUMN_NAME AS c FROM information_schema.COLUMNS"
                                        " WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME=%s", (FAIL_TABLE,))}
    m._cache["fail_cols"] = (time.monotonic(), cols)
    return cols


def accept_schema_ok(m: MonitorDb) -> bool:
    """DB 가 채택 요청 상태를 받을 수 있는가 — `utt_failures.retry_state` ENUM 에 정본 상태 값(`ACCEPT_REQUESTED`)이 있다(스키마 v7 이상). 정본 이름이 없거나 audio_path 열(v6)이 없으면 False.

    information_schema.COLUMNS.COLUMN_TYPE 으로 판정하고 60초 캐시한다(v7 이행 뒤 모니터를 다시 띄우지 않아도 켜진다). 읽기 오류는 그대로 올린다(호출 쪽이 정한다).
    """
    state = getattr(canon_mod, "ACCEPT_REQUESTED", None)
    if not isinstance(state, str) or not state:
        return False
    hit = m._cache.get("accept_enum")
    if hit and time.monotonic() - hit[0] < _COLS_TTL_SEC and hit[1][0] == state:
        return hit[1][1]
    rows = m.rows("SELECT COLUMN_TYPE AS t FROM information_schema.COLUMNS WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME=%s AND COLUMN_NAME='retry_state'", (FAIL_TABLE,))
    values = re.findall(r"'((?:[^']|'')*)'", str(rows[0]["t"])) if rows else []
    ok = state in [v.replace("''", "'") for v in values] and "audio_path" in failure_columns(m)    # 채택 조건이 읽는 audio_path(v6)도 있어야 한다
    m._cache["accept_enum"] = (time.monotonic(), (state, ok))
    return ok


def acceptable_ids(m: MonitorDb, utt_ids: list[int]) -> set[int]:
    """utt_ids 중 서버가 채택 요청을 받는 행 — **읽기 계정으로 정본 ACCEPTABLE_SQL 을 그대로 점조회**한다(`SELECT utt_id FROM utt_failures WHERE utt_id IN (…) AND (<정본 SQL>)`, 파라미터는
    정본 `acceptable_params()` 그대로). 모니터가 조건을 파이썬으로 다시 쓰지 않으므로 화면(acceptable)과 서버 UPDATE 가 구조적으로 같은 조건을 본다.
    정본이 없거나(채택 꺼짐) utt_ids 가 비면 DB 에 묻지 않고 빈 집합이다. 한 번에 UTT_IN_MAX 이하(쪽 크기)여야 한다."""
    # monitor_retry 는 pymysql 을 끌어오므로 쓸 때만 import 한다
    from lib.monitor_retry import accept_canon

    c = accept_canon()
    if c is None or not utt_ids:
        return set()
    rows = m.rows(f"SELECT utt_id FROM {FAIL_TABLE} WHERE utt_id IN ({','.join(['%s'] * len(utt_ids))}) AND (" + c.sql + ")", [*utt_ids, *c.params()])
    return {int(r["utt_id"]) for r in rows}


def has_table(m: MonitorDb) -> bool:
    """실패 목록 표가 있고 화면에 필요한 열이 다 있는가."""
    return REQUIRED_COLS <= failure_columns(m)


def classify_failures(light: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    'monitor failures'
    ids = {int(r["utt_id"]) for r in light}
    # light 가 상한(LIGHT_ROW_CAP)으로 잘린 최근 행들이면: 사슬의 이어진 행은 요청한 행보다 늦게 생기므로(failed_at 이 더 새롭다) 남은 행이 이어진 행을
    # 잃는 일은 없다 — 잘리는 쪽은 사슬의 오래된 앞부분뿐이라, 잘린 앞행을 둔 새 행은 「재시도 필요」(1회째 아님·N회째 미표시)로 보일 뿐 숨김이 틀리지는 않는다.
    pred: dict[int, int] = {}                       # 재시도로 생긴 행 → 그 재시도를 요청한 행
    for r in light:
        succ = r.get("retry_utt_id")
        if succ is not None and int(succ) in ids and int(succ) != int(r["utt_id"]):     # 자기를 가리키는 행(채택됨 — retry_utt_id = 자기 utt_id)은 사슬의 앞 행이 아니다
            pred.setdefault(int(succ), int(r["utt_id"]))
    out: dict[int, dict[str, Any]] = {}
    accept_state = getattr(canon_mod, "ACCEPT_REQUESTED", None)       # 정본 이름 — 호출 때마다 읽는다(파이프라인 반영 전에는 None)
    for r in light:
        uid, st = int(r["utt_id"]), r["retry_state"]
        succ = r.get("retry_utt_id")
        has_succ = succ is not None and (int(succ) in ids or bool(r.get("succ_in_table")))     # succ_in_table: 읽지 않은 done 행이 이어진 행일 때 DB 가 알려 준 값(read_light 기본 보기)
        accepted = is_accepted(r.get("err_head"), st)
        if st == "done" or (st == "failed_again" and has_succ):
            view = "hidden"
        elif st in ("requested", "queued"):
            view = "running"
        elif isinstance(accept_state, str) and st == accept_state:
            view = "accepting"
        elif str(r.get("err_head") or "").startswith(REFUSE_PREFIX):
            view = "refused"                         # failed_again 이든 none 이든(재시도 사슬의 새 행 포함) 사유가 「재시도 불가: 」면 재시도 불가
        elif st == "failed_again":
            view = "failed"
        else:
            view = "failed" if uid in pred else "need"
        n, cur, seen = 1, uid, {uid}
        while cur in pred and pred[cur] not in seen:
            cur = pred[cur]
            seen.add(cur)
            n += 1
        # 재시도 요청을 서버가 받는 행인가 — lib/monitor_retry.py 의 UPDATE 조건(none·failed_again, retry_utt_id 없음, 「재시도 불가」 아님)과 같은 판정.
        # 이어진 행이 표에서 지워졌어도(retry_utt_id 만 남음) 서버는 받지 않으므로 화면 단추도 끈다.
        # 「재시도 불가」 접두 검사는 상태와 무관하다(서버의 `error NOT LIKE '재시도 불가: %'` 와 같다 — none 이어도 접두가 있으면 받지 않는다)
        prefixed = str(r.get("err_head") or "").startswith(REFUSE_PREFIX)
        retryable = st in ("none", "failed_again") and succ is None and not prefixed
        out[uid] = {"view_state": view, "attempt": n, "retries": n if st in ("failed_again", "done") else n - 1, "retryable": retryable,
                    "succeeded": st == "done", "accepted": accepted}
    return out


def refuse_reason(error: Any) -> str | None:
    """「재시도 불가: <사유> | 원래: <원래 에러>」 에서 사유만(마지막 구분자 앞까지). 그 형식이 아니면 None."""
    e = str(error or "")
    if not e.startswith(REFUSE_PREFIX):
        return None
    body = e[len(REFUSE_PREFIX):]
    return body.rsplit(ORIGIN_SEP, 1)[0] if ORIGIN_SEP in body else body


def _chunks(seq: list[int], n: int = 500) -> list[list[int]]:
    return [seq[i:i + n] for i in range(0, len(seq), n)]


def is_open(r: dict[str, Any]) -> bool:
    """「아직 해결 안 된 실패」 — 실패 탭 기본 보기에 보이는 행(need·running·failed·refused). hidden(done · 이어진 행이 있는 failed_again)은 해결됐거나 대체된 행이다.
    상태 탭 칩의 숫자와 실패 탭의 total_all 이 같은 이 판정을 쓴다."""
    return r["view_state"] != "hidden"


def read_light(m: MonitorDb, extra: tuple[str, ...] = (), include_resolved: bool = True) -> dict[str, Any] | None:
    """utt_failures 의 가벼운 열을 읽어(상한 LIGHT_ROW_CAP, 최신순) 분류를 붙인 행 목록. 표가 없으면(스키마 v4 이하) None.

    실패 탭(failures_facts)과 상태 탭 칩(open_failure_facts)이 같이 쓴다 — 같은 질의·같은 classify_failures 라 같은 숫자가 나온다.
    반환: cols(열 집합) · light(행 + view_state·attempt·retries·retryable·succeeded) · truncated · total_rows(= 이번 계산이 읽어야 할 행 수).
    extra: 가벼운 열에 더 읽을 열 이름(표에 있을 때만) — 기본(없음)이면 질의가 이전과 같다. Speaker 현황의 화자별 실패 요약이 speaker_id 를 더한다.
    include_resolved: True(기본)면 표 전체를 상한까지 읽는다(재시도 성공·채택됨 이력·all=1·화자별 요약 — done 행이 필요하다).
    False(기본 보기)면 **해결된 행을 DB 쿼리가 걸러** `retry_state <> 'done'` 행만 읽는다 — 읽는 행 수가 미해결 행 수(+ 시도 횟수 계산에 필요한 이어진 행이 있는
    failed_again)로 제한되므로, done 이 한도를 채워도 오래된 미해결 행이 밀려나지 않는다. done 행이 어떤 failed_again 의 이어진 행이면(재시도로 성공한 사슬)
    그 행은 읽지 않고 `succ_in_table`(EXISTS)로 알려 같은 「숨김」 판정이 나온다 — 분류 정의(classify_failures·is_open)는 그대로다.
    truncated 는 읽을 행(이 모드에서는 미해결)이 한도를 넘을 때만 true 다.
    """
    cols = failure_columns(m)
    if not REQUIRED_COLS <= cols:
        return None
    ic, ip = m.infra_clause()
    sel_light = ["utt_id", "retry_state", "error_kind", "failed_at"] + [c for c in ("retry_utt_id", "node", *extra) if c in cols]
    if "error" in cols:
        sel_light.append(f"LEFT(error, {HEAD_LEN}) AS err_head")
    # utt_failures 만 센다(utterances 는 읽지 않는다) — 한 질의로 전체 행 수와 미해결(done 아님) 행 수
    cnt = m.rows(f"SELECT COUNT(*) AS n, COALESCE(SUM(retry_state <> 'done'), 0) AS n_unresolved FROM {FAIL_TABLE} WHERE 1=1{ic}", ip)[0]
    total_rows = int(cnt["n"] if include_resolved else cnt["n_unresolved"])
    truncated = total_rows > LIGHT_ROW_CAP
    tail = f" ORDER BY failed_at DESC, utt_id DESC LIMIT {LIGHT_ROW_CAP}" if truncated else ""      # 상한 안에서는 정렬·LIMIT 없는 이전 질의 그대로, 넘으면 최신순 상한만큼
    if include_resolved:
        light = m.rows(f"SELECT {', '.join(sel_light)} FROM {FAIL_TABLE} WHERE 1=1{ic}" + tail, ip)
    else:
        params = list(ip)
        if "retry_utt_id" in cols:        # 이어진 행이 표에 있는가(infra 조건은 바깥과 같다 — 예전 ids 판정과 같은 범위): 읽지 않은 done 행이 이어진 행인 경우를 살린다
            sc, sp = m.infra_clause("s.infra_id")
            sel_light.append(f"EXISTS(SELECT 1 FROM {FAIL_TABLE} s WHERE s.utt_id = f.retry_utt_id{sc}) AS succ_in_table")
            params = [*sp, *ip]
        light = m.rows(f"SELECT {', '.join(sel_light)} FROM {FAIL_TABLE} f WHERE retry_state <> 'done'{ic}" + tail, params)
    info = classify_failures(light)
    for r in light:
        r.update(info[int(r["utt_id"])])
    return {"cols": cols, "light": light, "truncated": truncated, "total_rows": total_rows}


def open_failure_facts(m: MonitorDb, now: Any = None) -> dict[str, int]:
    """상태 탭 칩용 「해결 안 된 실패」 수 — 전체 · 오늘(failed_at 이 오늘 자정 이후). 같은 classify_failures 의 기본 보기 행을 센다(문장당 한 줄).

    소스 하나의 사실이라 숫자는 더해도 된다(merge_facts): open_fail · today_open_fail · open_fail_srcs(1) · open_fail_legacy(표가 없으면 1 — 이때 두 수는 0 이고
    호출하는 쪽이 집계표 값으로 바꿔 넣는다) · open_fail_truncated(**미해결 행이 한도를 넘어** 잘렸을 때만 1 — 숫자는 계산한 범위 기준. 해결된 행은 읽지 않으므로 보통 0).
    """
    d = read_light(m, include_resolved=False)
    if d is None:
        return {"open_fail": 0, "today_open_fail": 0, "open_fail_srcs": 1, "open_fail_legacy": 1, "open_fail_truncated": 0}
    since = (now or m.now()).replace(hour=0, minute=0, second=0, microsecond=0)
    rows = [r for r in d["light"] if is_open(r)]
    return {"open_fail": len(rows), "today_open_fail": sum(1 for r in rows if r["failed_at"] >= since),
            "open_fail_srcs": 1, "open_fail_legacy": 0, "open_fail_truncated": int(d["truncated"])}


def failures_facts(m: MonitorDb, kind: str = "", node: str = "", state: str = "", period: str = "all",
                   want: int = PAGE_MAX, view_state: str = "", show_all: bool = False) -> dict[str, Any]:
    """한 소스의 실패 목록 사실: 최신순 앞쪽 `want` 행(raw + view_state·attempt·retries·succeeded) · 필터에 맞는 전체 건수 · 분류별 건수 · 노드 목록.

    **기본 보기**는 처리할 일 목록이다 — 재시도로 대체된 행(done · 이어진 행이 있는 failed_again)은 숨기고(`show_all=True` 면 모두 본다),
    건수·분류별 건수·total_all 도 그 보기 기준이다. 재시도 사슬(이어진 행·시도 횟수)은 표의 가벼운 열을 한 번 읽어 파이썬에서 계산한다
    (실패는 드문 작은 표 — 계약 §2; 읽을 행이 LIGHT_ROW_CAP 를 넘으면 최신순 그만큼만 계산하고 truncated=true·total_rows(읽어야 할 행 수)·calculated_rows(읽은 행 수)를 싣는다).
    **기본 보기가 읽는 행은 미해결(done 아님) 행뿐**이다(DB 쿼리가 해결된 행을 먼저 거른다 — `read_light`) — done 이 한도를 채워도 오래된 미해결 행이 밀려나지 않고, 미해결 행 수가 한도를 넘을 때만 truncated 다.
    표 전체가 필요한 보기(`all=1` · 재시도 성공 · 채택됨)만 표 전체를 한도까지 읽으므로 그 보기에서는 행이 많으면 truncated 일 수 있다(total_all 은 그때도 기본 보기 읽기로 정확히 센다).
    분류별 건수는 **분류 필터를 뺀** 나머지 필터 기준이다. 표가 없으면 has_table=False.
    view_state='succeeded'(재시도 성공 이력)면 목록·total·분류별 건수·노드가 재시도 성공(done) 행 기준이다 — 문장당 사슬 끝 한 줄. 단 total_all 은
    언제나 기본 보기(처리할 실패) 건수다(show_all 이면 모든 행).
    view_state='accepted'(채택됨 이력)는 그 부분집합이다 — 사람이 채택한 행(done + 「채택: 」)만, 문장당 한 줄(「재시도 성공」 필터에도 같은 행이 보인다). 「채택 중」(accepting)은 기본 보기의 열린 실패다.
    state(DB 재시도 상태)는 RETRY_STATES, view_state 는 FILTER_VIEWS, period 는 PERIODS 에 있어야 한다(호출하는 쪽이 검증).
    """
    history = show_all or view_state in ("succeeded", "accepted")        # 해결된(done) 행이 필요한 보기 — 이때만 표 전체를 한도까지 읽는다
    d = read_light(m, include_resolved=history)
    if d is None:
        return {"has_table": False, "rows": [], "total": 0, "total_all": 0, "kinds": [], "nodes": [], "cols": [],
                "truncated": False, "total_rows": 0, "calculated_rows": 0}
    cols, light, truncated, total_rows = d["cols"], d["light"], d["truncated"], d["total_rows"]
    info = {int(r["utt_id"]): r for r in light}
    open_rows = [r for r in light if is_open(r)]
    if history and truncated and not show_all:      # 이력 보기가 한도로 잘렸어도 total_all(처리할 실패 건수)은 잘리지 않은 기본 보기 읽기로 정확히 센다
        d_open = read_light(m, include_resolved=False)
        open_rows = [r for r in d_open["light"] if is_open(r)] if d_open else open_rows
    pool = (light if show_all else [r for r in light if r["succeeded"]] if view_state == "succeeded"
            else [r for r in light if r["accepted"]] if view_state == "accepted" else open_rows)
    since = None
    if period != "all":
        now = m.now()
        since = now.replace(hour=0, minute=0, second=0, microsecond=0) if period == "today" else now - timedelta(days=7)

    def ok(r: dict[str, Any], with_kind: bool) -> bool:
        return ((not with_kind or not kind or r["error_kind"] == kind) and (not node or r.get("node") == node)
                and (not state or r["retry_state"] == state)
                and (not view_state or (r["succeeded"] if view_state == "succeeded" else r["accepted"] if view_state == "accepted" else r["view_state"] == view_state))
                and (since is None or r["failed_at"] >= since))

    matched = sorted((r for r in pool if ok(r, True)), key=lambda r: (r["failed_at"], int(r["utt_id"])), reverse=True)
    counts: dict[str, int] = {}
    for r in pool:
        if ok(r, False):
            counts[r["error_kind"]] = counts.get(r["error_kind"], 0) + 1
    ids = [int(r["utt_id"]) for r in matched[:max(1, int(want))]]
    sel = [c for c in FAIL_COLS if c in cols]
    got: dict[int, dict[str, Any]] = {}
    for ch in _chunks(ids):
        for r in m.rows(f"SELECT {', '.join(sel)} FROM {FAIL_TABLE} WHERE utt_id IN ({','.join(['%s'] * len(ch))})", ch):
            got[int(r["utt_id"])] = r
    rows = []
    for i in ids:
        if i in got:
            rows.append({**got[i], "view_state": info[i]["view_state"], "attempt": info[i]["attempt"], "retries": info[i]["retries"], "retryable": info[i]["retryable"],
                         "succeeded": info[i]["succeeded"], "accepted": info[i]["accepted"],
                         "refuse_reason": refuse_reason(got[i].get("error")) if info[i]["view_state"] == "refused" else None})
    nodes = sorted({str(r["node"]) for r in pool if r.get("node") is not None})
    return {"has_table": True, "rows": rows, "total": len(matched), "total_all": len(light) if show_all else len(open_rows), "cols": sorted(cols), "nodes": nodes,
            "truncated": truncated, "total_rows": total_rows, "calculated_rows": len(light),
            "kinds": [{"kind": k, "n": n} for k, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]}


def failure_items(m: MonitorDb, source: str, rows: list[dict[str, Any]], cols: list[str], url_quote: Any) -> list[dict[str, Any]]:
    """실패 행 → 화면용 항목. 문장은 utt_failures.text 가 없으면 utterances PK 점조회로 채우고, 재시도 성공(done)이면
    새 발화의 음성 주소를 붙인다(기존 `/audio/<소스>/…` 경로 재사용). 점조회 한 번(≤ 2 × 쪽 크기 = 200개 이하)이다.
    채택됨(done + 「채택: 」)도 같은 `retry` 로 정식 위치의 소리를 낸다(retry_utt_id = 자기 utt_id 의 filepath). `acceptable` 은 여기서 채우지 않는다(app 이 `acceptable_ids` 로 정본 SQL 을 점조회해 넣는다 — 기능이 꺼져 있으면 False).
    `fail_audio_url` 은 버려진 소리(스키마 v6 `audio_path`, storage_root 기준 상대 경로)의 같은 형식 주소다 — 열이 없거나(v5 이하) 값이 NULL 이면 None.
    경로 안전 검사는 여기서 하지 않는다: 주소만 만들고, `/audio` 가 열 때마다 같은 검사(root 밖·소리 확장자 아님·링크 거부)를 한다."""
    has_text = "text" in cols
    has_pron = bool(rows) and utterance_has_pron(m)                       # v5 열 — 읽은 말(발음열)은 utterances 에만 있다
    want = {int(r["utt_id"]) for r in rows if not has_text or has_pron}
    want |= {int(r["retry_utt_id"]) for r in rows if r.get("retry_state") == "done" and r.get("retry_utt_id") is not None}
    utt: dict[int, dict[str, Any]] = {}
    if want:
        ids = sorted(want)
        for u in m.rows("SELECT utt_id, text, filepath, duration_sec, status" + (", pron" if has_pron else "") + " FROM utterances WHERE utt_id IN ("
                        + ",".join(["%s"] * len(ids)) + ")", ids):
            utt[int(u["utt_id"])] = u
    out = []
    for r in rows:
        retry = None
        if r.get("retry_state") == "done" and r.get("retry_utt_id") is not None:
            u = utt.get(int(r["retry_utt_id"]))
            retry = {"utt_id": r["retry_utt_id"], "audio_url": audio_url(source, m.audio_root, u["filepath"], url_quote) if u else None,
                     "duration_sec": u["duration_sec"] if u else None}
        text = r.get("text") if has_text else (utt[int(r["utt_id"])]["text"] if int(r["utt_id"]) in utt else None)
        mine = utt.get(int(r["utt_id"]))
        pron = shown_pron(text, mine.get("pron")) if mine else None
        out.append({
            "utt_id": r["utt_id"], "source": source, "failed_at": r["failed_at"], "text": text, "pron": pron, "text_id": r.get("text_id"),
            "speaker_id": r.get("speaker_id"), "batch_id": r.get("batch_id"), "error": r.get("error"),
            "error_kind": r["error_kind"], "est_sec": r.get("est_sec"), "n_syllables": r.get("n_syllables"),
            "token_cap": r.get("token_cap"), "node": r.get("node"), "gpu": r.get("gpu"), "worker_id": r.get("worker_id"),
            "retry_state": r["retry_state"], "requested_at": r.get("requested_at"), "requested_by": r.get("requested_by"),
            "retry_utt_id": r.get("retry_utt_id"), "retry": retry,
            "fail_audio_url": audio_url(source, m.audio_root, r.get("audio_path"), url_quote),
            "view_state": r.get("view_state"), "attempt": r.get("attempt"), "retries": r.get("retries"), "retryable": r.get("retryable"), "refuse_reason": r.get("refuse_reason"),
            "succeeded": bool(r.get("succeeded")), "accepted": bool(r.get("accepted")), "acceptable": False,
        })
    return out
