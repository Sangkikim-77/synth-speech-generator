"""누출 화자 대장 — 품질 순환 러너가 매 바퀴 반영하는 「화자 단위 누출」 목록(JSONL, 화자당 1줄) + 사람에게 알리는 규칙.

배경: 누출(참조 음성의 끝말이 합성음 앞에 붙음)은 **발화를 다시 합성해도 낫지 않는다**(같은 참조를 쓰면 또 샌다). 그래서 러너는 누출 화자의 발화를 재합성 요청하지 않고
(`qc_cycle_runner` 가 화자 단위 후보를 건너뛰는 것 그대로) **화자 단위로 모아 사람에게 알린다.** 이 모듈은 그 모음(대장)과 알림 판단만 맡는다 — DB·네트워크를 직접 만지지 않는다
(보내기는 호출자가 넘긴 `send` 함수, 읽기·쓰기는 대장 파일 하나).

파일: `<state-dir>/leak_ledger.jsonl`(dry-run 은 `leak_ledger.dryrun.jsonl`) — 화자당 한 줄. 원자적 쓰기(임시 파일 → rename) · flock(`<파일>.lock`)으로 러너와 사람(CLI)이 겹쳐 쓰지 않게 한다.
읽을 수 없는(깨진) 파일은 **덮어쓰지 않는다**(`LedgerError`) — 새로 시작하면 사람이 바꾼 상태가 지워지고 모두를 다시 알리게 된다.

한 줄(화자)의 필드:
  speaker_id · state · first_seen · notified_at · source(`stage0` = 기준표에서 · `cycle r<n>` = 그 바퀴에서 새로 걸림) · state_changed_at · history[{at, from, to, by}]   ← 저장되는 것(러너·사람이 쓴다)
  n · leak · leak_rate · last_leak_at · ref_end_punct · suspect_now · last_updated                                                                          ← 바퀴마다 다시 계산하는 것
  ref_candidates([]) · replaced_at(None) · note("")                                                                                                          ← 참조 후보 찾기(후속)를 위해 열어 둔 자리 — 이 모듈은 값을 채우지 않는다
n·leak 은 stage0 기준표 + 러너가 이번까지 누적한 전수검사 행(`state["spk"]`)에서 **매번 다시 계산**한다(더하지 않는다 — 바퀴가 되돌려져 다시 읽혀도 두 번 세지 않는다).

상태(`STATES`): 새로걸림 → 알림보냄 → (참조후보있음) → 참조교체대기 → 교체완료 · 제외.
  러너(이 모듈의 `step`)가 만드는 것은 `새로걸림`(또는 기준표에서 이미 제외된 화자는 `제외`)과 `새로걸림 → 알림보냄`(전송이 성공했을 때만)뿐이다.
  나머지(참조후보있음·참조교체대기·교체완료·제외)는 사람·후속 도구가 `set_state` 로 바꾼다 — 러너는 사람이 정한 상태를 덮어쓰지 않고, 알리지도 않는다. `참조후보있음` 은 후속(참조 후보 찾기)용으로 이름만 열어 둔 상태다.
알림: `새로걸림` 이면서 지금도 SUSPECT_REF 인 화자가 `notify_min`(기본 10)명 이상 모이면 **한 번**, 그 화자 전원을 한 통에 담아 보낸다. 보낸 뒤 `알림보냄`. 보내기가 실패했거나 꺼져 있으면 상태를 그대로 둔다(다음 바퀴에 다시).
같은 화자는 두 번 알리지 않는다(`알림보냄` 이후는 대상이 아니다).
"""

from __future__ import annotations

import fcntl
import json
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

NEW, NOTIFIED, CANDIDATE, WAIT_SWAP, SWAPPED, EXCLUDED = "새로걸림", "알림보냄", "참조후보있음", "참조교체대기", "교체완료", "제외"
STATES: tuple[str, ...] = (NEW, NOTIFIED, CANDIDATE, WAIT_SWAP, SWAPPED, EXCLUDED)
DEFAULT_NOTIFY_MIN = 10
END_PUNCT = ".?!。？！"
CLOSERS = "\"'”’」』)]）】"                    # 문장부호 뒤에 붙은 닫는 따옴표·괄호는 건너뛰고 본다
MAX_LISTED = 25                              # 알림 본문에 이름을 적는 화자 수(나머지는 「외 N명」)


class LedgerError(RuntimeError):
    """대장 파일을 읽을 수 없다(깨진 줄·잘못된 상태) — 덮어쓰지 않는다."""


def ledger_path(state_dir: Path | str, confirm: bool) -> Path:
    """`leak_ledger.jsonl`(dry-run 은 `.dryrun`)."""
    return Path(state_dir) / f"leak_ledger{'' if confirm else '.dryrun'}.jsonl"


def ref_end_punct(ref_text: str | None) -> bool | None:
    """참조 문장이 끝 문장부호(`END_PUNCT`)로 끝나는가. 글이 없거나 공백뿐이면 None(모름)."""
    if ref_text is None or not ref_text.strip():
        return None
    t = ref_text.rstrip()
    while t and t[-1] in CLOSERS:
        t = t[:-1].rstrip()
    return bool(t) and t[-1] in END_PUNCT


# ---------------------------------------------------------------- 파일


@contextmanager
def locked(path: Path) -> Iterator[None]:
    """대장 파일 하나에 대한 배타 잠금(flock — 같은 호스트의 러너·CLI 가 겹쳐 쓰지 않게). 블로킹."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(path.name + ".lock").open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def load(path: Path) -> dict[str, dict[str, Any]]:
    """대장 → {화자: 줄}. 파일이 없으면 {}. Raises: LedgerError(깨진 줄 · 화자 id 없음 · 모르는 상태 · 같은 화자 두 줄)."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return {}
    except OSError as e:
        raise LedgerError(f"읽기 실패 {path}: {type(e).__name__}") from e
    out: dict[str, dict[str, Any]] = {}
    for i, ln in enumerate(lines, 1):
        if not ln.strip():
            continue
        try:
            d = json.loads(ln)
        except ValueError as e:
            raise LedgerError(f"{path.name} {i}번째 줄이 JSON 이 아니다") from e
        if not isinstance(d, dict) or not isinstance(d.get("speaker_id"), str) or d.get("state") not in STATES:
            raise LedgerError(f"{path.name} {i}번째 줄: speaker_id 가 없거나 상태가 {STATES} 중 하나가 아니다")
        if d["speaker_id"] in out:
            raise LedgerError(f"{path.name} {i}번째 줄: 화자 {d['speaker_id']} 가 두 번 나온다")
        out[d["speaker_id"]] = d
    return out


def save(path: Path, entries: Mapping[str, Mapping[str, Any]]) -> None:
    """원자적 쓰기(같은 폴더 임시 파일 → fsync → rename). 화자 id 순 한 줄씩."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for s in sorted(entries):
            f.write(json.dumps(entries[s], ensure_ascii=False, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


# ---------------------------------------------------------------- 갱신 (순수)


def _new_entry(spk: str, state: str, now: str, source: str, note: str = "") -> dict[str, Any]:
    """새 줄(저장 필드 + 후속용 빈 필드). 바퀴마다 다시 계산하는 필드는 `refresh` 가 채운다."""
    return {"speaker_id": spk, "state": state, "first_seen": now, "notified_at": None, "source": source, "state_changed_at": now,
            "history": [{"at": now, "from": None, "to": state, "by": "runner"}],
            "n": 0, "leak": 0, "leak_rate": 0.0, "last_leak_at": None, "ref_end_punct": None, "suspect_now": False, "last_updated": now,
            "ref_candidates": [], "replaced_at": None, "note": note}


def update(entries: dict[str, dict[str, Any]], *, now: str, round_no: int, suspects: set[str], baseline: Mapping[str, Mapping[str, Any]],
           acc: Mapping[str, Sequence[int]], round_leak: Mapping[str, int], refs: Mapping[str, str | None], seed_state: str = NEW) -> dict[str, list[str]]:
    """바퀴 하나를 대장에 반영한다(entries 를 제자리에서 바꾼다).

    ① 기준표에서 SUSPECT_REF 인데 이미 제외·정리된 화자 → `제외`(없을 때만 만든다 · 사유는 note) ② 기준표의 활성 SUSPECT_REF 이거나 지금 SUSPECT_REF(`suspects` — 러너 `rollup` 의 것 그대로)인데 대장에 없는 화자 → 새로 만든다
    (기준표의 활성 SUSPECT_REF 면 source=`stage0` 이고 상태는 `seed_state`, 아니면 `cycle r<n>` · `새로걸림`) ③ 대장의 모든 화자의 n·leak·비율·참조 끝 부호·마지막 갱신을 다시 계산한다.
    이미 있는 화자의 상태는 여기서 바꾸지 않는다. 반환 = {"added": 새로 만든 화자, "excluded_seeded": 제외로 만든 화자}.
    """
    if seed_state not in (NEW, NOTIFIED):
        raise ValueError(f"seed_state 는 {NEW}·{NOTIFIED} 중 하나 — 받음 {seed_state!r}")
    added: list[str] = []
    excl: list[str] = []
    for s in sorted(baseline):
        b = baseline[s]
        if b.get("class") == "SUSPECT_REF" and b.get("status") in ("excluded", "purged") and s not in entries:
            entries[s] = _new_entry(s, EXCLUDED, now, "stage0", note=f"기준표에서 이미 {b.get('status')}")
            excl.append(s)
    base_active = {s for s, b in baseline.items() if b.get("class") == "SUSPECT_REF" and b.get("status", "active") == "active"}
    for s in sorted(suspects | base_active):                 # 기준표의 활성 SUSPECT_REF 는 지금 기준 아래로 내려가 있어도 올린다(시작 데이터 — suspect_now=False 로 표시)
        if s in entries:
            continue
        entries[s] = _new_entry(s, seed_state if s in base_active else NEW, now, "stage0" if s in base_active else f"cycle r{round_no}")
        added.append(s)
    for s, d in entries.items():
        b = baseline.get(s, {})
        dn, dl = acc.get(s, (0, 0))
        d["n"], d["leak"] = int(b.get("n") or 0) + int(dn), int(b.get("leak") or 0) + int(dl)
        d["leak_rate"] = round(d["leak"] / d["n"], 6) if d["n"] else 0.0
        if s in refs:
            d["ref_end_punct"] = ref_end_punct(refs[s])
        d["suspect_now"] = s in suspects
        if round_leak.get(s, 0) > 0:
            d["last_leak_at"] = now
        d["last_updated"] = now
    return {"added": added, "excluded_seeded": excl}


def by_state(entries: Mapping[str, Mapping[str, Any]]) -> dict[str, int]:
    """상태별 화자 수(모든 상태 키를 낸다)."""
    return {k: sum(1 for d in entries.values() if d["state"] == k) for k in STATES}


def to_notify(entries: Mapping[str, Mapping[str, Any]], notify_min: int = DEFAULT_NOTIFY_MIN) -> list[str]:
    """알릴 화자 — `새로걸림` 이면서 지금도 SUSPECT_REF 인 화자가 `notify_min` 명 이상이면 그 전원(누출률 큰 순), 아니면 []."""
    got = [d for d in entries.values() if d["state"] == NEW and d.get("suspect_now")]
    if len(got) < max(1, notify_min):
        return []
    got.sort(key=lambda d: (-float(d.get("leak_rate") or 0), d["speaker_id"]))
    return [d["speaker_id"] for d in got]


def message(entries: Mapping[str, Mapping[str, Any]], spks: Sequence[str], path: Path) -> tuple[str, list[str]]:
    """Teams 알림 (제목, 본문 줄들) — 평이한 한국어. 이름은 `MAX_LISTED` 명까지, 나머지는 「외 N명」."""
    punct = {True: "있음", False: "없음", None: "모름"}
    lines = [f"참조 음성 때문에 누출이 반복되는 화자가 {len(spks)}명 새로 모였습니다. 발화를 다시 합성해도 낫지 않아 자동 재합성은 하지 않았고, 참조 교체가 필요합니다.",
             f"대장: {path} (상태가 「알림보냄」으로 바뀝니다 — 같은 화자는 다시 알리지 않습니다)"]
    for s in spks[:MAX_LISTED]:
        d = entries[s]
        lines.append(f"{s} · 누출 {int(d['leak']):,}/{int(d['n']):,}건({float(d['leak_rate']):.1%}) · 참조 끝 문장부호 {punct[d.get('ref_end_punct')]}")
    if len(spks) > MAX_LISTED:
        lines.append(f"…외 {len(spks) - MAX_LISTED}명(전체는 대장 파일과 통계 페이지의 「누출 화자」 절)")
    return f"누출 화자 {len(spks)}명 — 참조 교체 필요", lines


def mark_notified(entries: dict[str, dict[str, Any]], spks: Sequence[str], now: str) -> list[str]:
    """`새로걸림` 인 화자만 `알림보냄` 으로(보내는 동안 사람이 상태를 바꿨으면 건드리지 않는다). 반환 = 바꾼 화자."""
    done = []
    for s in spks:
        d = entries.get(s)
        if d is not None and d["state"] == NEW:
            _transition(d, NOTIFIED, now, "runner")
            d["notified_at"] = now
            done.append(s)
    return done


def _transition(d: dict[str, Any], to: str, now: str, by: str) -> None:
    """상태를 바꾸고 이력에 남긴다."""
    d["history"].append({"at": now, "from": d["state"], "to": to, "by": by})
    d["state"], d["state_changed_at"] = to, now


def set_state(entries: dict[str, dict[str, Any]], spk: str, state: str, now: str, by: str, note: str | None = None) -> None:
    """사람·후속 도구가 상태를 바꾼다. Raises: ValueError(모르는 상태 · 대장에 없는 화자). 같은 상태로 바꾸면 이력만 늘리지 않고 note 만 갱신한다."""
    if state not in STATES:
        raise ValueError(f"상태는 {STATES} 중 하나 — 받음 {state!r}")
    if spk not in entries:
        raise ValueError(f"대장에 없는 화자: {spk}")
    d = entries[spk]
    if d["state"] != state:
        _transition(d, state, now, by)
        if state == SWAPPED:
            d["replaced_at"] = now
    if note is not None:
        d["note"] = note


# ---------------------------------------------------------------- 한 바퀴 (파일 + 알림)


def step(path: Path, *, now: str, round_no: int, suspects: set[str], baseline: Mapping[str, Mapping[str, Any]], acc: Mapping[str, Sequence[int]],
         round_leak: Mapping[str, int], refs: Mapping[str, str | None], notify_min: int = DEFAULT_NOTIFY_MIN, seed_state: str = NEW,
         send: Callable[[str, list[str]], bool] | None = None) -> dict[str, Any]:
    """대장 한 바퀴: 읽기 → `update` → 저장 → (알릴 화자가 모였고 `send` 가 있으면) 한 번 보내기 → 성공했을 때만 `알림보냄` 저장.

    `send(title, lines) -> 보냄 여부` — None 이면 보내지 않는다(dry-run). 보내는 동안에는 잠금을 놓는다(사람이 CLI 로 상태를 바꿀 수 있게).
    반환 = 감사 기록용 요약(건수·알림 결과). Raises: LedgerError(깨진 대장 — 아무것도 쓰지 않았다).
    """
    with locked(path):
        entries = load(path)
        first = not path.exists()
        got = update(entries, now=now, round_no=round_no, suspects=suspects, baseline=baseline, acc=acc, round_leak=round_leak, refs=refs, seed_state=seed_state)
        save(path, entries)
        spks = to_notify(entries, notify_min)
        title, lines = message(entries, spks, path) if spks else ("", [])
    info: dict[str, Any] = {"path": str(path), "created": first, "total": len(entries), "added": got["added"][:50], "added_n": len(got["added"]),
                            "excluded_seeded_n": len(got["excluded_seeded"]), "by_state": by_state(entries), "notify": None}
    if spks:
        sent = bool(send(title, lines)) if send is not None else False
        marked: list[str] = []
        if sent:
            with locked(path):
                entries = load(path)
                marked = mark_notified(entries, spks, now)
                save(path, entries)
        info["notify"] = {"candidates": len(spks), "sent": sent, "marked": len(marked), "speakers": spks[:50]}
        info["by_state"] = by_state(entries)
    return info
