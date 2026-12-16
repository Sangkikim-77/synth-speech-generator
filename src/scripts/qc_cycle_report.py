"""품질 자동 순환 통계 페이지 — `qc_cycle_runner` 의 감사 기록(`events.jsonl`)과 바퀴별 자료(`rounds/<n>/detail.json`)로 HTML 한 장을 만든다.

    python -m scripts.qc_cycle_report [--state-dir output/qc_cycle] [--dry-run] [--db --config config.yaml --env-file .env --read-prefix DB_RO_]

만드는 것(확정 모드 기준 · dry-run 은 `report.dryrun.html` · `rounds.dryrun/` · `changes_all.dryrun.tsv`):
  `<state-dir>/report.html`              바퀴별 표 · 종류별 누적 · 바퀴마다 걸린 화자 상위 · 수정 내역(최근) · 자원 상태 시계열 · 화자 단위 후보 현황 · 누출 화자(대장 `leak_ledger.jsonl` — 누적 목록과 상태)
  `<state-dir>/rounds/<n>/changes.tsv`   그 바퀴의 요청(발화 id·종류·CER·시도)과 그 바퀴에 나온 판정(옛/새 utt_id·CER 전후·결과)
  `<state-dir>/rounds/<n>/speakers.tsv`  그 바퀴에 걸린 화자 전체(종류별 건수)
  `<state-dir>/changes_all.tsv`          요청 한 건당 한 줄 — 가장 최근 결과
파일만 읽고 쓴다. `--db` 를 주면 **읽기 전용 계정**으로 아직 판정이 없는 요청의 지금 상태를 한 번 조회해 「지금 상태」 열을 채운다(러너의 회수 함수를 그대로 쓴다).
러너가 바퀴마다 `build()` 를 부른다(실패해도 러너는 계속). 페이지는 5분마다 스스로 새로 고친다.
종료 코드: 0 정상 · 2 설정 오류 · 3 DB 불가(--db).
"""

from __future__ import annotations

import argparse
import csv
import html
import io
import json
import logging
import os
import sys
import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

_SRC = str(Path(__file__).resolve().parents[1])
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

log = logging.getLogger("qc_cycle_report")

PROJECT = Path(__file__).resolve().parents[2]
KIND_KO = {"tail": "끝 잘림", "repeat": "반복", "collapse": "붕괴", "empty": "빈 소리", "bad_cer": "큰 CER(≥ 0.5)"}
KIND_ORDER = tuple(KIND_KO)
RESULT_KO = {"pass": "통과", "fail": "실패(다시 요청)", "exhausted": "소진(시도 다 씀)", "accepted": "채택(실패 아님)", "waiting": "대기",
             "missing": "기록 없음", "not_applied": "반영 안 됨", "requested": "요청함", "would_request": "요청 예정(시험)"}
EXCL_KO = {"cer_border": "CER 경계(0.2 초과 · 0.5 미만)", "cer_alnum": "CER ≥ 0.5 이지만 문장에 숫자·영문(표기 부풀림 가능)", "cer_no_text": "CER ≥ 0.5 이지만 받아쓰기 글 없음",
           "empty_not_hangul": "빈 소리 — 문장이 한글만이 아님", "empty_long_asr": "빈 소리 — 받아쓰기 3자 이상", "empty_no_text": "빈 소리 — 받아쓰기 글 없음"}
SKIP_KO = {"not_alive": "이미 살아 있지 않은 발화(실패·정리됨)", "speaker_unit": "화자 단위 후보·제외 화자(참조 탐색 트랙 몫)", "attempts_exhausted": "재시도 2회를 이미 다 씀"}
STATUS_KO = {"confirmed": "요청함", "dry-run": "시험(요청 안 함)", "empty": "대상 없음", "hold": "보류", "spike": "급등 정지", "cap0": "상한 도달",
             "busy": "잠금 대기", "stopped": "정지 마커", "blocked": "거부 사유", "failed": "실패", "ledger": "원장 어긋남"}
CHANGE_COLS = ("구분", "요청 바퀴", "판정 바퀴", "utt_id(옛)", "utt_id(새)", "speaker_id", "종류", "걸린 종류", "시도", "CER 전", "CER 후", "결과", "사유")
SPEAKER_COLS = ("speaker_id", "새 후보 발화", *KIND_ORDER)
ALL_COLS = ("utt_id(옛)", "utt_id(새)", "speaker_id", "종류", "걸린 종류", "시도", "요청 바퀴", "판정 바퀴", "CER 전", "CER 후", "결과", "사유", "지금 상태(DB)")


# ---------------------------------------------------------------- 읽기


def sfx(confirm: bool) -> str:
    """dry-run 파일 접미."""
    return "" if confirm else ".dryrun"


def load_events(path: Path) -> tuple[list[dict[str, Any]], int]:
    """JSONL → (기록, 깨진 줄 수). 없으면 ([], 0)."""
    out, bad = [], 0
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return [], 0
    for ln in lines:
        if not ln.strip():
            continue
        try:
            out.append(json.loads(ln))
        except ValueError:
            bad += 1
    return out, bad


def round_events(events: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """바퀴 기록(event=round)만 바퀴 번호 순 — 같은 번호가 둘이면(재시작 경계) 뒤의 것."""
    by: dict[int, dict[str, Any]] = {}
    for e in events:
        if e.get("event") == "round" and e.get("round") is not None:
            by[int(e["round"])] = dict(e)
    return [by[k] for k in sorted(by)]


def load_detail(state_dir: Path, ev: Mapping[str, Any]) -> dict[str, Any]:
    """그 바퀴의 detail.json(없거나 깨졌으면 빈 dict)."""
    rel = ev.get("detail")
    if not rel:
        return {}
    try:
        return json.loads((state_dir / rel).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _num(v: Any, nd: int = 4) -> str:
    """수 → 글(소수는 nd 자리까지, 끝의 0 은 뗀다 — 0.3000 → 0.3 · 0.0 → 0)."""
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.{nd}f}".rstrip("0").rstrip(".") or "0"
    return str(v)


def tsv(cols: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    """TSV 글(머리줄 포함)."""
    buf = io.StringIO()
    w = csv.writer(buf, delimiter="\t", lineterminator="\n")
    w.writerow(cols)
    for r in rows:
        w.writerow(["" if x is None else x for x in r])
    return buf.getvalue()


def write_atomic(path: Path, text: str) -> None:
    """임시 파일 → rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------- 바퀴별 TSV


def change_rows(n: int, detail: Mapping[str, Any], confirm: bool) -> list[list[Any]]:
    """그 바퀴의 요청 + 판정 → changes.tsv 줄."""
    out: list[list[Any]] = []
    for r in detail.get("requests") or []:
        out.append(["요청", n, "", r.get("utt_id"), "", r.get("speaker_id"), KIND_KO.get(r.get("kind"), r.get("kind")),
                    "+".join(KIND_KO.get(k, k) for k in r.get("kinds") or []), r.get("attempt"), _num(r.get("cer")), "",
                    RESULT_KO["requested" if confirm else "would_request"], ""])
    for v in detail.get("verdicts") or []:
        out.append(["판정", v.get("req_round"), n, v.get("utt_id"), v.get("new_utt_id"), v.get("speaker_id"), KIND_KO.get(v.get("kind"), v.get("kind")),
                    "+".join(KIND_KO.get(k, k) for k in v.get("kinds") or []), v.get("attempt"), _num(v.get("cer_before")), _num(v.get("cer_after")),
                    RESULT_KO.get(v.get("result"), v.get("result")), v.get("why") or ""])
    return out


def speaker_rows(detail: Mapping[str, Any]) -> list[list[Any]]:
    """그 바퀴에 걸린 화자 전체(새 후보 발화 수 큰 순). 종류 열은 그 종류가 걸린 발화 수(한 발화에 여러 종류면 각각)."""
    sp = detail.get("speakers") or {}
    rows = [[s, int(d.get("utts", sum(int(d.get(k, 0)) for k in KIND_ORDER))), *[int(d.get(k, 0)) for k in KIND_ORDER]] for s, d in sp.items()]
    rows.sort(key=lambda r: (-r[1], r[0]))
    return rows


def all_changes(details: Sequence[tuple[int, Mapping[str, Any]]], db_status: Mapping[int, Mapping[str, Any]] | None = None) -> list[list[Any]]:
    """요청 한 건당 한 줄 — 요청 바퀴 순으로 쌓고, 뒤 바퀴의 판정이 결과를 덮는다(같은 판정이 두 번 기록돼도 한 줄). 판정 없는 요청은 「대기」."""
    rec: dict[int, dict[str, Any]] = {}
    for n, d in details:
        for r in d.get("requests") or []:
            u = int(r["utt_id"])
            if u not in rec:
                rec[u] = {"req": r, "round": n, "verdict": None, "vround": None}
        for v in d.get("verdicts") or []:
            u = int(v["utt_id"])
            x = rec.setdefault(u, {"req": {"utt_id": u, "speaker_id": v.get("speaker_id"), "kind": v.get("kind"), "kinds": v.get("kinds"),
                                           "attempt": v.get("attempt"), "cer": v.get("cer_before")}, "round": v.get("req_round"), "verdict": None, "vround": None})
            x["verdict"], x["vround"] = v, n
    out = []
    for u in sorted(rec, key=lambda k: (rec[k]["round"] or 0, k)):
        x = rec[u]
        r, v = x["req"], x["verdict"] or {}
        now = (db_status or {}).get(u)
        out.append([u, v.get("new_utt_id"), r.get("speaker_id"), KIND_KO.get(r.get("kind"), r.get("kind")), "+".join(KIND_KO.get(k, k) for k in r.get("kinds") or []),
                    r.get("attempt"), x["round"], x["vround"] or "", _num(r.get("cer")), _num(v.get("cer_after")),
                    RESULT_KO.get(v.get("result"), v.get("result")) if v else RESULT_KO["waiting"], v.get("why") or ("아직 판정 없음" if not v else ""),
                    (RESULT_KO.get(now["result"], now["result"]) + f" — {now.get('why', '')}") if now else ""])
    return out


# ---------------------------------------------------------------- 집계


def totals(rounds: Sequence[Mapping[str, Any]], details: Sequence[tuple[int, Mapping[str, Any]]]) -> dict[str, Any]:
    """누적 숫자(바퀴 기록 + detail 에서 다시 센다)."""
    t: Counter = Counter()
    kinds: Counter = Counter()
    excl: Counter = Counter()
    skip: Counter = Counter()
    req_kind: Counter = Counter()
    ver_kind: dict[str, Counter] = {k: Counter() for k in KIND_ORDER}
    seen_verdict: set[tuple[int, str]] = set()
    for e in rounds:
        t["rounds"] += 1
        t["rows"] += int((e.get("rows") or {}).get("rows", 0))
        t["candidates"] += int(e.get("candidates_new") or 0)
        t["requested"] += int(e.get("requested") or 0)
        t["targets"] += int(e.get("targets") or 0)
        kinds.update(e.get("kinds") or {})
        excl.update(e.get("excluded") or {})
        skip.update(e.get("skipped") or {})
    for _, d in details:
        for r in d.get("requests") or []:
            req_kind[r.get("kind")] += 1
        for v in d.get("verdicts") or []:
            key = (int(v["utt_id"]), str(v.get("result")))
            if key in seen_verdict:
                continue
            seen_verdict.add(key)
            if v.get("result") != "waiting":
                t[v["result"]] += 1
                if v.get("kind") in ver_kind:
                    ver_kind[v["kind"]][v["result"]] += 1
    return {"t": t, "kinds": kinds, "excl": excl, "skip": skip, "req_kind": req_kind, "ver_kind": ver_kind}


# ---------------------------------------------------------------- 누출 화자 대장 절


LEAK_COLS = ("speaker_id", "상태", "누출", "측정", "누출률", "참조 끝 문장부호", "처음 걸림", "마지막 갱신", "마지막 누출", "알림", "출처", "메모")
PUNCT_KO = {True: "있음", False: "없음", None: "모름"}


def leak_section(state_dir: Path, confirm: bool) -> str:
    """「누출 화자」 절 — 대장(`lib.leak_ledger`)의 누적 목록과 상태. 대장이 없으면 안내만, 깨졌으면 사유만(페이지는 계속 만든다)."""
    from lib import leak_ledger as LL

    head = '<h2 id="leak">누출 화자 — 누적 목록과 상태</h2>'
    path = LL.ledger_path(state_dir, confirm)
    try:
        entries = LL.load(path)
    except LL.LedgerError as ex:
        return head + f'<div class="bad">누출 화자 대장을 읽을 수 없다 — {e(ex)}. 대장은 덮어쓰지 않았다(원인을 확인한 뒤 고친다).</div>'
    if not entries:
        return head + f'<p class="muted">아직 대장이 없다({e(path.name)}). 러너가 다음 바퀴를 마치면 생긴다.</p>'
    cnt = LL.by_state(entries)
    order = {k: i for i, k in enumerate(LL.STATES)}
    rows = []
    for d in sorted(entries.values(), key=lambda d: (order[d["state"]], -float(d.get("leak_rate") or 0), d["speaker_id"])):
        rows.append([e(d["speaker_id"]), e(d["state"]) + ("" if d.get("suspect_now") else " <span class=\"muted\">(지금은 기준 미만)</span>"), fmt(d.get("leak")), fmt(d.get("n")),
                     f"{float(d.get('leak_rate') or 0):.1%}", e(PUNCT_KO.get(d.get("ref_end_punct"), "모름")), e(d.get("first_seen")), e(d.get("last_updated")),
                     e(d.get("last_leak_at") or ""), e(d.get("notified_at") or ""), e(d.get("source")), e(d.get("note") or "")])
    tiles = "".join(f'<div class="tile"><span class="muted">{e(k)}</span><b>{fmt(cnt[k])}</b></div>' for k in LL.STATES)
    return (head + "<p>누출(참조 음성의 끝말이 합성음 앞에 붙는 현상)이 한 화자에게 몰려 있으면 발화를 다시 합성해도 같은 참조라 또 샌다. 그래서 자동 재합성 없이 화자 단위로 모아 사람에게 알린다. "
            "새로걸림이 기준 수 이상 모이면 Teams 로 한 번 알리고 「알림보냄」으로 바꾼다(같은 화자는 다시 알리지 않는다). 그 뒤 상태(참조교체대기·교체완료·제외)는 사람이 정한다.</p>"
            f'<div class="tiles">{tiles}</div>'
            + table(LEAK_COLS, rows, left=(0, 1, 5, 10, 11))
            + f'<p class="muted">원본: <a href="{e(path.name)}">{e(path.name)}</a> — 누출률은 기준표(stage0) + 러너 누적 전수검사 행으로 계산한다. '
              "</p>")


# ---------------------------------------------------------------- HTML


CSS = """
:root{--bg:#ffffff;--fg:#1d1f23;--muted:#5b6270;--line:#d7dbe2;--head:#f1f3f6;--accent:#1f5fbf;--warn-bg:#fff4e0;--warn-fg:#7a4b00;--bad-bg:#fde8e8;--bad-fg:#8a1c1c;--ok-fg:#1d6b2f}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#15171b;--fg:#e6e8ec;--muted:#a3aab6;--line:#363b44;--head:#20242a;--accent:#7fb0ff;--warn-bg:#3a2c10;--warn-fg:#ffd58a;--bad-bg:#3c1c1c;--bad-fg:#ffb3b3;--ok-fg:#8fe0a2}}
:root[data-theme="dark"]{--bg:#15171b;--fg:#e6e8ec;--muted:#a3aab6;--line:#363b44;--head:#20242a;--accent:#7fb0ff;--warn-bg:#3a2c10;--warn-fg:#ffd58a;--bad-bg:#3c1c1c;--bad-fg:#ffb3b3;--ok-fg:#8fe0a2}
html,body{background:var(--bg);color:var(--fg)}
body{font-family:system-ui,-apple-system,"Apple SD Gothic Neo","Malgun Gothic","Noto Sans KR",sans-serif;margin:0;padding:16px;line-height:1.5;font-size:15px}
main{max-width:1280px;margin:0 auto}
h1{font-size:1.4rem;margin:.2rem 0 .4rem}h2{font-size:1.1rem;margin:1.6rem 0 .5rem;border-bottom:1px solid var(--line);padding-bottom:.2rem}
p,li{max-width:70em}.muted{color:var(--muted)}a{color:var(--accent)}
.wrap{overflow-x:auto;-webkit-overflow-scrolling:touch}
table{border-collapse:collapse;font-size:.86rem;margin:.3rem 0 .8rem}
th,td{border:1px solid var(--line);padding:4px 7px;text-align:right;vertical-align:top;white-space:nowrap}
th{background:var(--head);font-weight:600}td.l,th.l{text-align:left;white-space:normal}
.note{background:var(--warn-bg);color:var(--warn-fg);padding:8px 12px;border-radius:6px;margin:.6rem 0}
.bad{background:var(--bad-bg);color:var(--bad-fg);padding:8px 12px;border-radius:6px;margin:.6rem 0}
.ok{color:var(--ok-fg)}.tiles{display:flex;flex-wrap:wrap;gap:10px;margin:.5rem 0}
.tile{border:1px solid var(--line);border-radius:8px;padding:8px 12px;min-width:120px}.tile b{display:block;font-size:1.25rem}
"""


def e(x: Any) -> str:
    """HTML 이스케이프."""
    return html.escape("" if x is None else str(x))


def table(cols: Sequence[str], rows: Iterable[Sequence[Any]], left: Sequence[int] = ()) -> str:
    """표 하나(left = 왼쪽 정렬 열 번호)."""
    h = "".join(f'<th class="l">{e(c)}</th>' if i in left else f"<th>{e(c)}</th>" for i, c in enumerate(cols))
    body = []
    for r in rows:
        body.append("<tr>" + "".join(f'<td class="l">{c}</td>' if i in left else f"<td>{c}</td>" for i, c in enumerate(r)) + "</tr>")
    return f'<div class="wrap"><table><thead><tr>{h}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def fmt(n: Any) -> str:
    """천 단위 쉼표."""
    try:
        return f"{int(n):,}"
    except (TypeError, ValueError):
        return e(n)


def marker_note(state_dir: Path, confirm: bool) -> str:
    """정지 마커 안내(있으면)."""
    out = []
    stop = state_dir / "STOP"
    halt = state_dir / f"HALT{sfx(confirm)}"
    if stop.exists():
        out.append('<div class="note">사람이 세운 정지 마커(STOP)가 있다 — 러너는 다음 바퀴를 돌지 않는다.</div>')
    if halt.exists():
        try:
            why = json.loads(halt.read_text(encoding="utf-8")).get("reason", "")
        except (OSError, ValueError):
            why = ""
        out.append(f'<div class="bad"><b>자동 정지(HALT)</b> — {e(why)}<br>원인을 확인한 뒤 사람이 마커 파일 <code>{e(halt.name)}</code> 을 지워야 다시 돈다.</div>')
    return "".join(out)


def render(state_dir: Path, confirm: bool, rounds: Sequence[Mapping[str, Any]], details: Sequence[tuple[int, Mapping[str, Any]]], changes: Sequence[Sequence[Any]],
           bad_lines: int, db_note: str = "") -> str:
    """페이지 HTML."""
    s = sfx(confirm)
    tt = totals(rounds, details)
    t = tt["t"]
    last = rounds[-1] if rounds else {}
    mode = "확정(실제로 재합성을 요청한다)" if confirm else "시험(dry-run — 아무것도 요청하지 않았다. 「요청」 숫자는 요청했을 건수다)"
    parts = ["<h1>합성음 품질 자동 순환 — 바퀴별 통계</h1>",
             f'<p class="muted">만든 시각 {e(time.strftime("%Y-%m-%d %H:%M:%S"))} · 모드: {e(mode)} · 기록 {e(state_dir.name)}/events{e(s)}.jsonl'
             + (f" · 깨진 기록 줄 {bad_lines}" if bad_lines else "") + (f" · {e(db_note)}" if db_note else "") + "</p>",
             marker_note(state_dir, confirm), '<p class="muted"><a href="#leak">누출 화자 ↓</a></p>']
    if not rounds:
        parts.append('<p class="note">아직 끝난 바퀴가 없다. 러너가 첫 바퀴를 마치면 이 페이지가 채워진다.</p>')
    pend = int(last.get("open_tracked") or 0)
    parts.append('<div class="tiles">' + "".join(
        f'<div class="tile"><span class="muted">{e(k)}</span><b>{fmt(v)}</b></div>' for k, v in (
            ("돈 바퀴", t["rounds"]), ("읽은 측정 행", t["rows"]), ("새 후보 발화", t["candidates"]), ("재합성 요청" if confirm else "요청 예정(시험)", t["requested"] if confirm else t["targets"]),
            ("통과", t["pass"]), ("실패(다시 요청)", t["fail"]), ("소진", t["exhausted"]), ("결과 기다리는 요청", pend))) + "</div>")
    parts.append("<p>한 바퀴는 ① 새로 잰 행에서 이상한 발화를 고르고 ② 상한 안에서 재합성을 요청하고(원래 파일은 그 자리에 둔다) ③ 앞 바퀴에서 요청한 발화의 재검사 결과를 거둔다. "
                 "「통과」는 재합성본이 재검사에서 이상 없이 나온 것, 「실패」는 또 걸려 다음 시도로 다시 요청된 것, 「소진」은 재시도 2회를 다 쓰고도 걸린 것(학습 제외 후보)이다.</p>")

    # 바퀴별 표
    rows = []
    for ev in reversed(rounds):
        n = int(ev["round"])
        vc = ev.get("verdicts") or {}
        top = ", ".join(f"{e(a)} {b}" for a, b in (ev.get("speakers") or {}).get("top", [])[:3])
        why = "; ".join(e(x) for x in (ev.get("hold") or [])) or (e(ev.get("error")) if ev.get("error") else "")
        if ev.get("spike"):
            why = f"급등: 비율 {float(ev.get('rate') or 0):.3%}" + ("; " + why if why else "")
        su = ev.get("speaker_unit") or {}
        link = f'<a href="rounds{s}/{n}/changes.tsv">수정</a> · <a href="rounds{s}/{n}/speakers.tsv">화자</a>'
        rows.append([n, e(ev.get("now")), e(STATUS_KO.get(ev.get("status"), ev.get("status"))), fmt((ev.get("rows") or {}).get("rows", 0)), fmt(ev.get("candidates_new")),
                     fmt(ev.get("requested") if confirm else ev.get("targets")), fmt(vc.get("pass", 0)), fmt(vc.get("fail", 0)), fmt(vc.get("exhausted", 0)),
                     fmt(vc.get("waiting", 0)), fmt(ev.get("pending")), fmt((ev.get("speakers") or {}).get("hit", 0)), top, fmt(su.get("current")), why, link])
    parts.append("<h2>바퀴별 표 (최근 바퀴가 위)</h2>")
    parts.append(table(("바퀴", "시각(DB)", "상태", "새 측정 행", "새 후보", "요청" if confirm else "요청 예정", "통과", "실패", "소진", "대기", "미룸",
                        "걸린 화자 수", "많이 걸린 화자(상위 3)", "화자 단위 후보 수", "보류·정지 사유", "자료"), rows, left=(12, 14, 15)))

    # 종류별 누적
    kr = []
    for k in KIND_ORDER:
        vk = tt["ver_kind"][k]
        kr.append([e(KIND_KO[k]), fmt(tt["kinds"].get(k, 0)), fmt(tt["req_kind"].get(k, 0)), fmt(vk["pass"]), fmt(vk["fail"]), fmt(vk["exhausted"])])
    parts.append("<h2>종류별 누적</h2><p class=\"muted\">새 후보는 그 종류가 걸린 발화 수(한 발화에 여러 종류면 각각 센다). 요청·판정은 그 발화의 대표 종류(끝 잘림 → 반복 → 붕괴 → 빈 소리 → 큰 CER 순 첫째)로 센다.</p>")
    parts.append(table(("종류", "새 후보", "요청" if confirm else "요청 예정", "통과", "실패", "소진"), kr, left=(0,)))
    er = [[e(EXCL_KO.get(k, k)), fmt(v)] for k, v in sorted(tt["excl"].items(), key=lambda x: -x[1])]
    sr = [[e(SKIP_KO.get(k, k)), fmt(v)] for k, v in sorted(tt["skip"].items(), key=lambda x: -x[1])]
    parts.append("<h2>이번엔 고치지 않고 세기만 한 것</h2>")
    parts.append(table(("사유", "행 수(누적)"), er or [["없음", "0"]], left=(0,)) + table(("건너뛴 사유", "건수(누적)"), sr or [["없음", "0"]], left=(0,)))
    fs_ = sum(int((ev.get("info") or {}).get("bad_cer_asr_foreign_script", 0)) for ev in rounds)
    parts.append(f'<p class="muted">참고: 고른 큰 CER 가운데 받아쓰기가 가나·한자 같은 외국 문자로 나온 행 {fmt(fs_)}건 — 규칙대로 요청했지만 받아쓰기 표기 탓일 수 있어 따로 센다.</p>')

    # 바퀴마다 걸린 화자 상위
    sp_rows = []
    for n, d in list(reversed(details))[:12]:
        top = speaker_rows(d)[:10]
        sp_rows.append([n, ", ".join(f"{e(r[0])} {r[1]}" for r in top) or "없음", f'<a href="rounds{s}/{n}/speakers.tsv">전체 목록</a>'])
    parts.append("<h2>바퀴마다 걸린 화자 상위 10 (최근 12바퀴)</h2>")
    parts.append(table(("바퀴", "화자(새 후보 수)", "TSV"), sp_rows, left=(1,)))

    # 수정 내역
    recent = list(reversed(changes))[:50]
    parts.append(f'<h2>수정 내역 — 최근 50건</h2><p class="muted">요청 한 건당 한 줄, 가장 최근 결과. 전체: <a href="changes_all{s}.tsv">changes_all{s}.tsv</a>'
                 " (CER 은 받아쓰기 기준 — 낮을수록 좋다).</p>")
    parts.append(table(ALL_COLS, [[e(x) for x in r] for r in recent], left=(2, 3, 4, 10, 11, 12)))

    # 자원 상태
    rr = []
    for ev in reversed(rounds):
        res = ev.get("resources") or {}
        w, sq, op = res.get("workers") or {}, res.get("squeue") or {}, res.get("open_requests") or {}
        rr.append([int(ev["round"]), e(ev.get("now")), fmt(w.get("synth", "")), fmt(w.get("planner", "")),
                   fmt(sq.get("synth_jobs")) if sq else "모름", ("있음" if sq.get("retest_job") else "없음") if sq else "모름",
                   fmt(sq.get("chain_jobs")) if sq else "모름", fmt(sum(op.values())) if op else "", e(res.get("retest_state_age_sec")), e(ev.get("sec"))])
    parts.append("<h2>자원 상태 (바퀴마다)</h2><p class=\"muted\">합성 워커·planner 는 DB 심장박동(3분 안), job 수는 Slurm 스냅숏. 재검사 job 이 없으면 요청분의 결과가 「대기」로 남는다.</p>")
    parts.append(table(("바퀴", "시각(DB)", "합성 워커(DB)", "planner(DB)", "합성 job(Slurm)", "재검사 job", "체인 job", "열린 재시도 요청", "재검사 상태 파일 나이(초)", "바퀴 소요(초)"), rr))

    # 화자 단위 후보
    su = last.get("speaker_unit") or {}
    parts.append("<h2>화자 단위 후보(참조 의심 SUSPECT_REF) 현황</h2>")
    if su:
        parts.append(f"<p>기준(stage0 전수검사 집계)은 <b>{fmt(su.get('baseline'))}명</b>, 이번 바퀴까지 새 측정을 더한 지금은 <b>{fmt(su.get('current'))}명</b>이다. "
                     f"새로 늘어난 화자 {len(su.get('added') or [])}명 · 빠진 화자 {len(su.get('removed') or [])}명. 이 화자들의 발화는 자동으로 재합성하지 않는다(참조 교체 트랙의 몫 — 목록만).</p>")
        parts.append(table(("구분", "화자"), [["늘어남", e(", ".join(su.get("added") or [])) or "없음"], ["빠짐", e(", ".join(su.get("removed") or [])) or "없음"]], left=(1,)))
        parts.append(f'<p class="muted">기준 파일: {e(last.get("baseline_path"))}</p>')
    else:
        parts.append("<p class=\"muted\">아직 기록이 없다.</p>")
    try:
        parts.append(leak_section(state_dir, confirm))
    except Exception as ex:  # noqa: BLE001 — 부가 절이 페이지 전체를 막지 않는다
        parts.append(f'<div class="note">누출 화자 절을 만들지 못했다 — {e(type(ex).__name__)}</div>')
    parts.append("<h2>읽는 법</h2><ul>"
                 "<li>고치는 것: 끝 잘림 · 반복 · 붕괴(임계판 2) · 빈 소리(문장이 한글만이고 받아쓰기가 2자 이하) · 큰 CER(0.5 이상이고 문장에 숫자·영문 없음).</li>"
                 "<li>세기만 하는 것: CER 0.2~0.5 경계 · 숫자·영문이 든 문장의 큰 CER(받아쓰기 표기 차이일 수 있다) · 누출(화자 단위 문제).</li>"
                 "<li>파일은 지우지도 옮기지도 않는다. 재합성본은 새 utt_id · 새 경로로 생긴다. 옛 파일 정리는 학습 쪽과 합의한 뒤 릴리스에서만 한다.</li>"
                 "<li>같은 문장은 재시도 2회까지만. 그 뒤에도 걸리면 「소진」으로 남겨 학습 제외 후보 목록에 올린다.</li></ul>")
    return ("<!doctype html><html lang=\"ko\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
            "<meta http-equiv=\"refresh\" content=\"300\"><title>품질 순환 통계</title>"
            f"<style>{CSS}</style></head><body><main>{''.join(parts)}</main></body></html>\n")


# ---------------------------------------------------------------- 만들기


def build(state_dir: Path | str, confirm: bool = True, db_status: Mapping[int, Mapping[str, Any]] | None = None, db_note: str = "") -> Path:
    """페이지·TSV 를 만든다. 반환 = report.html 경로."""
    state_dir = Path(state_dir)
    s = sfx(confirm)
    evs, bad = load_events(state_dir / f"events{s}.jsonl")
    rounds = round_events(evs)
    details: list[tuple[int, dict[str, Any]]] = []
    for ev in rounds:
        n = int(ev["round"])
        d = load_detail(state_dir, ev)
        details.append((n, d))
        rdir = state_dir / f"rounds{s}" / str(n)
        write_atomic(rdir / "changes.tsv", tsv(CHANGE_COLS, change_rows(n, d, confirm)))
        write_atomic(rdir / "speakers.tsv", tsv(SPEAKER_COLS, speaker_rows(d)))
    changes = all_changes(details, db_status)
    write_atomic(state_dir / f"changes_all{s}.tsv", tsv(ALL_COLS, changes))
    out = state_dir / f"report{s}.html"
    write_atomic(out, render(state_dir, confirm, rounds, details, changes, bad, db_note))
    return out


def main(argv: list[str] | None = None) -> int:
    """CLI."""
    ap = argparse.ArgumentParser(prog="qc_cycle_report", description=__doc__.split("\n")[0])
    ap.add_argument("--state-dir", default=str(PROJECT / "output" / "qc_cycle"))
    ap.add_argument("--dry-run", action="store_true", help="dry-run 기록(events.dryrun.jsonl)으로 report.dryrun.html 을 만든다")
    ap.add_argument("--db", action="store_true", help="읽기 전용 DB 로 판정 없는 요청의 지금 상태를 조회한다")
    ap.add_argument("--config", default=str(PROJECT / "config.yaml"))
    ap.add_argument("--env-file", default=str(PROJECT / ".env"))
    ap.add_argument("--read-prefix", default="DB_RO_")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    state_dir, confirm = Path(args.state_dir), not args.dry_run
    db_status, note = None, ""
    if args.db:
        from lib.config import load_config, load_db_creds
        from lib.errors import ConfigError, DBUnavailable
        from scripts import qc_cycle_runner as R

        try:
            cfg = load_config(args.config, env_path=None if args.env_file == "none" else args.env_file)
            creds = load_db_creds(args.read_prefix)
            st = json.loads((state_dir / f"state{sfx(confirm)}.json").read_text(encoding="utf-8"))
        except (ConfigError, OSError, ValueError) as ex:
            log.error("설정 오류: %s", ex)
            return 2
        try:
            db_status = R.refresh_status(cfg, creds, st.get("requests") or {})
        except DBUnavailable as ex:
            log.error("DB 불가: %s", ex)
            return 3
        note = f"지금 상태(DB 읽기 전용) 조회 {time.strftime('%H:%M:%S')}"
    print(build(state_dir, confirm, db_status, note))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
