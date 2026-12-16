"""누출 화자 대장(`lib.leak_ledger` · `scripts.qc_leak_ledger` · 통계 페이지 「누출 화자」 절) — 파일만(DB 없음).

KPI(이 기능의 합격선 — 숫자는 시험이 직접 센다):
  LL-1 같은 화자를 두 번 알리는 일 0건(알림보냄 이후 · 같은 입력을 다시 먹여도 · 사람이 정한 상태도 알리지 않는다)
  LL-2 알림은 새로걸림이 기준(N)명 이상일 때만 · 한 통에 전원 · 보내기가 실패하면 상태 불변(다음 바퀴에 다시)
  LL-3 같은 입력을 두 번 먹여도 n·누출 수가 두 배가 되지 않는다(되돌려진 바퀴의 재실행 — 더하지 않고 다시 계산)
  LL-4 시작 데이터: 기준표의 활성 SUSPECT_REF 전원이 새로걸림, 이미 제외된 화자는 제외로 올라간다(72 + 10 의 축소판)
  LL-5 깨진 대장은 덮어쓰지 않는다 · 사람이 정한 상태는 러너가 덮어쓰지 않는다
고정하는 성질: 참조 끝 문장부호 판정(부호 뒤 닫는 따옴표·괄호, 글 없음 = 모름) · 대장에서 빠져도(기준 미만) 줄은 남는다 · dry-run 파일 분리 · CLI(list·set) · 후속용 빈 필드 ·
통계 페이지 절(없음·깨짐·정상·HTML 이스케이프).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lib import leak_ledger as LL
from scripts import qc_cycle_report as P
from scripts import qc_leak_ledger as CLI

NOW = "2026-11-25 15:00:00"
LATER = "2026-11-25 16:00:00"


def baseline_of(n_active: int = 3, n_excluded: int = 2) -> dict:
    """기준표 축소판: 활성 SUSPECT_REF n_active 명(a0..) · 제외된 SUSPECT_REF n_excluded 명(x0..) · 정상 1 명(ok)."""
    b = {f"a{i}": {"status": "active", "class": "SUSPECT_REF", "n": 1000, "leak": 100 + i} for i in range(n_active)}
    b.update({f"x{i}": {"status": "excluded", "class": "SUSPECT_REF", "n": 2000, "leak": 700} for i in range(n_excluded)})
    b["ok"] = {"status": "active", "class": "OK", "n": 5000, "leak": 1}
    return b


def run_step(path: Path, base: dict, *, now: str = NOW, rnd: int = 1, suspects: set[str] | None = None, acc: dict | None = None, round_leak: dict | None = None,
             refs: dict | None = None, notify_min: int = 3, send=None, seed_state: str = LL.NEW) -> dict:
    """대장 한 바퀴(suspects 기본 = 기준표의 활성 SUSPECT_REF)."""
    sus = {s for s, d in base.items() if d["class"] == "SUSPECT_REF" and d["status"] == "active"} if suspects is None else suspects
    return LL.step(path, now=now, round_no=rnd, suspects=sus, baseline=base, acc=acc or {}, round_leak=round_leak or {}, refs=refs or {},
                   notify_min=notify_min, seed_state=seed_state, send=send)


class Sender:
    """전송 대역 — 보낸 (제목, 줄들)을 모은다. ok=False 면 실패를 흉내."""

    def __init__(self, ok: bool = True) -> None:
        self.ok, self.sent = ok, []

    def __call__(self, title: str, lines: list[str]) -> bool:
        self.sent.append((title, lines))
        return self.ok


# ---------------------------------------------------------------- 참조 끝 문장부호


@pytest.mark.parametrize(("text", "want"), [
    ("안녕하세요.", True), ("그래요?", True), ("좋아!", True), ("끝났어요。", True), ("정말요？", True),
    ("안녕하세요. ", True), ("안녕하세요.\n", True),                    # 뒤 공백
    ("그가 말했다. \"가자.\"", True), ("그가 말했다.\"", True), ("(가자.)", True),     # 닫는 따옴표·괄호는 건너뛴다
    ("그래서 뭐", False), ("그래서, ", False), ("그래서 뭐…", False), ("가자\"", False),
    ("", None), ("   ", None), (None, None),
])
def test_ref_end_punct(text, want):
    """참조 문장이 . ? ! 로 끝나는가 — 닫는 따옴표·괄호·공백은 건너뛴다 · 글 없음은 모름(None) · 중간에 끊긴 참조는 False."""
    assert LL.ref_end_punct(text) is want


# ---------------------------------------------------------------- 시작 데이터 (LL-4)


def test_seed_from_baseline_new_and_excluded(tmp_path):
    """LL-4: 기준표의 활성 SUSPECT_REF → 새로걸림(source stage0) · 이미 제외된 SUSPECT_REF → 제외(알림 대상 아님) · 정상 화자는 올리지 않는다."""
    path = tmp_path / "led.jsonl"
    info = run_step(path, baseline_of(3, 2), notify_min=99)
    e = LL.load(path)
    assert sorted(e) == ["a0", "a1", "a2", "x0", "x1"] and info["total"] == 5 and info["created"] is True
    assert {s: e[s]["state"] for s in e} == {"a0": LL.NEW, "a1": LL.NEW, "a2": LL.NEW, "x0": LL.EXCLUDED, "x1": LL.EXCLUDED}
    assert e["a0"]["source"] == "stage0" and e["x0"]["source"] == "stage0" and "excluded" in e["x0"]["note"]
    assert info["by_state"] == {LL.NEW: 3, LL.NOTIFIED: 0, LL.CANDIDATE: 0, LL.WAIT_SWAP: 0, LL.SWAPPED: 0, LL.EXCLUDED: 2}
    assert info["excluded_seeded_n"] == 2 and info["added_n"] == 3
    assert e["a1"]["n"] == 1000 and e["a1"]["leak"] == 101 and e["a1"]["leak_rate"] == 0.101 and e["a1"]["suspect_now"] is True
    assert e["a0"]["history"] == [{"at": NOW, "from": None, "to": LL.NEW, "by": "runner"}]


def test_seed_state_param_notified_never_alerts_seeds(tmp_path):
    """seed_state=알림보냄 이면 시작 데이터는 알리지 않고(알림 0), 이후 새로 걸린 화자만 알림 대상이 된다."""
    path, send = tmp_path / "led.jsonl", Sender()
    base = baseline_of(3, 0)
    run_step(path, base, notify_min=1, send=send, seed_state=LL.NOTIFIED)
    assert send.sent == [] and {d["state"] for d in LL.load(path).values()} == {LL.NOTIFIED}
    with pytest.raises(ValueError):
        run_step(tmp_path / "x.jsonl", base, seed_state=LL.EXCLUDED)


def test_seed_baseline_suspect_below_threshold_still_listed(tmp_path):
    """시작 데이터는 지금 기준 아래로 내려가 있어도 올린다(suspect_now=False) — 대신 알림 후보가 아니다."""
    path, send = tmp_path / "led.jsonl", Sender()
    run_step(path, baseline_of(3, 0), suspects={"a0"}, notify_min=3, send=send)
    e = LL.load(path)
    assert sorted(e) == ["a0", "a1", "a2"] and [e[s]["suspect_now"] for s in sorted(e)] == [True, False, False]
    assert send.sent == []                                   # 알림 후보 1명 < 3


# ---------------------------------------------------------------- 새로 걸린 화자 · 계산 (LL-3)


def test_new_speaker_from_cycle_and_counts_are_recomputed_not_added(tmp_path):
    """바퀴에서 새로 SUSPECT_REF 가 된 화자는 source=cycle r<n> · 새로걸림. LL-3: 같은 acc 를 두 번 먹여도 n·누출은 baseline+acc 그대로(두 배가 되지 않는다)."""
    path = tmp_path / "led.jsonl"
    base = baseline_of(1, 0)
    base["low"] = {"status": "active", "class": "LOW_N", "n": 998, "leak": 9}
    acc = {"a0": [10, 2], "low": [2, 1]}
    sus = {"a0", "low"}
    run_step(path, base, rnd=7, suspects=sus, acc=acc, round_leak={"low": 1})
    first = LL.load(path)
    run_step(path, base, rnd=7, suspects=sus, acc=acc, round_leak={"low": 1}, now=LATER)
    again = LL.load(path)
    for s in ("a0", "low"):
        assert (again[s]["n"], again[s]["leak"]) == (first[s]["n"], first[s]["leak"])
    assert (again["a0"]["n"], again["a0"]["leak"]) == (1010, 102) and (again["low"]["n"], again["low"]["leak"]) == (1000, 10) and again["low"]["leak_rate"] == 0.01
    assert again["low"]["source"] == "cycle r7" and again["low"]["state"] == LL.NEW and again["a0"]["source"] == "stage0"
    assert again["low"]["first_seen"] == NOW and again["low"]["last_updated"] == LATER           # 처음 걸린 시각은 유지 · 마지막 갱신은 바퀴마다
    assert again["low"]["last_leak_at"] == LATER and again["a0"]["last_leak_at"] is None          # 이번 바퀴에 누출이 있었던 화자만
    assert len(again["low"]["history"]) == 1                                                       # 같은 상태를 두 번 적지 않는다


def test_row_stays_when_speaker_drops_below_threshold_but_not_alerted(tmp_path):
    """한 번 올라온 화자는 기준 아래로 내려가도 줄이 남고(suspect_now=False) 알림 후보에서 빠진다."""
    path, send = tmp_path / "led.jsonl", Sender()
    base = baseline_of(3, 0)
    run_step(path, base, notify_min=99)
    run_step(path, base, suspects={"a0", "a1"}, notify_min=3, send=send, now=LATER)
    e = LL.load(path)
    assert sorted(e) == ["a0", "a1", "a2"] and e["a2"]["suspect_now"] is False and e["a2"]["state"] == LL.NEW and send.sent == []


def test_ref_end_punct_recomputed_each_round_and_unknown_kept(tmp_path):
    """참조 끝 부호는 바퀴마다 refs 로 다시 계산(참조를 바꾸면 따라간다) · refs 에 화자가 없으면 이전 값 유지 · 글이 없으면 None."""
    path = tmp_path / "led.jsonl"
    base = baseline_of(3, 0)
    run_step(path, base, refs={"a0": "끝났다.", "a1": "그래서 뭐", "a2": None}, notify_min=99)
    e = LL.load(path)
    assert (e["a0"]["ref_end_punct"], e["a1"]["ref_end_punct"], e["a2"]["ref_end_punct"]) == (True, False, None)
    run_step(path, base, refs={"a0": "끊긴 참조"}, notify_min=99, now=LATER)                        # a1·a2 는 refs 에 없다 — 이전 값 유지(False · None)
    e = LL.load(path)
    assert (e["a0"]["ref_end_punct"], e["a1"]["ref_end_punct"], e["a2"]["ref_end_punct"]) == (False, False, None)
    run_step(path, base, refs={"a1": "고쳤다."}, notify_min=99, now=LATER)
    assert LL.load(path)["a1"]["ref_end_punct"] is True


def test_reserved_fields_open_for_reference_search(tmp_path):
    """6: 참조 후보 찾기를 위해 비워 둔 자리 — ref_candidates·replaced_at·note · 참조후보있음 상태 · 이 모듈은 채우지 않는다."""
    path = tmp_path / "led.jsonl"
    run_step(path, baseline_of(1, 0), notify_min=99)
    d = LL.load(path)["a0"]
    assert d["ref_candidates"] == [] and d["replaced_at"] is None and d["note"] == "" and LL.CANDIDATE in LL.STATES
    ent = LL.load(path)
    LL.set_state(ent, "a0", LL.CANDIDATE, NOW, "tester")
    assert ent["a0"]["state"] == LL.CANDIDATE


# ---------------------------------------------------------------- 알림 (LL-1·LL-2)


def test_notify_threshold_9_vs_10(tmp_path):
    """LL-2: 새로걸림 9명이면 보내지 않고, 10명이면 한 통에 전원(10)을 보낸다 — 경계값."""
    for k, want in ((9, 0), (10, 1)):
        path, send = tmp_path / f"led{k}.jsonl", Sender()
        info = run_step(path, baseline_of(k, 0), notify_min=10, send=send)
        assert len(send.sent) == want
        if want:
            title, lines = send.sent[0]
            assert "10명" in title and info["notify"] == {"candidates": 10, "sent": True, "marked": 10, "speakers": info["notify"]["speakers"]}
            assert sum(1 for ln in lines if ln.startswith("a")) == 10          # 한 통에 전원
        else:
            assert info["notify"] is None


def test_notify_once_then_never_again_same_speakers(tmp_path):
    """LL-1: 알림 뒤 상태=알림보냄 · notified_at 기록 · 같은 입력으로 몇 바퀴를 더 돌려도 다시 보내지 않는다."""
    path, send = tmp_path / "led.jsonl", Sender()
    base = baseline_of(3, 0)
    run_step(path, base, notify_min=3, send=send)
    e = LL.load(path)
    assert {d["state"] for d in e.values()} == {LL.NOTIFIED} and all(d["notified_at"] == NOW for d in e.values())
    assert e["a0"]["history"][-1] == {"at": NOW, "from": LL.NEW, "to": LL.NOTIFIED, "by": "runner"}
    for i in range(3):
        run_step(path, base, notify_min=3, send=send, now=f"2026-11-25 1{7 + i}:00:00", rnd=2 + i)
    assert len(send.sent) == 1


def test_second_alert_only_for_newly_arrived_speakers(tmp_path):
    """알림 뒤 새로 걸린 화자가 N명 모이면 그 새 화자만 다시 알린다(옛 화자는 제외) · N 미만이면 모일 때까지 새로걸림으로 둔다."""
    path, send = tmp_path / "led.jsonl", Sender()
    base = baseline_of(3, 0)
    run_step(path, base, notify_min=3, send=send)
    base2 = {**base, "n0": {"status": "active", "class": "LOW_N", "n": 990, "leak": 8}, "n1": {"status": "active", "class": "LOW_N", "n": 990, "leak": 8}}
    all_s = {"a0", "a1", "a2", "n0", "n1"}
    run_step(path, base2, rnd=2, suspects=all_s, notify_min=3, send=send, now=LATER)
    assert len(send.sent) == 1 and LL.load(path)["n0"]["state"] == LL.NEW                    # 새 2명 < 3
    base3 = {**base2, "n2": {"status": "active", "class": "LOW_N", "n": 990, "leak": 8}}
    run_step(path, base3, rnd=3, suspects=all_s | {"n2"}, notify_min=3, send=send, now="2026-11-25 17:00:00")
    assert len(send.sent) == 2
    names = [ln.split(" ")[0] for ln in send.sent[1][1] if ln.startswith(("a", "n"))]
    assert sorted(names) == ["n0", "n1", "n2"]


def test_failed_or_disabled_send_keeps_state_and_retries_next_round(tmp_path):
    """LL-2: 보내기 실패(False) · 꺼짐(send=None) 이면 새로걸림 그대로(notified_at 없음) → 다음 바퀴에 성공하면 그때 알림보냄 · 한 번만."""
    path = tmp_path / "led.jsonl"
    base = baseline_of(3, 0)
    bad = Sender(ok=False)
    info = run_step(path, base, notify_min=3, send=bad)
    assert info["notify"]["sent"] is False and info["notify"]["marked"] == 0 and {d["state"] for d in LL.load(path).values()} == {LL.NEW}
    run_step(path, base, notify_min=3, send=None, now=LATER)                                  # dry-run·알림 꺼짐 — 보내지 않는다
    assert {d["state"] for d in LL.load(path).values()} == {LL.NEW} and len(bad.sent) == 1
    ok = Sender()
    run_step(path, base, notify_min=3, send=ok, now="2026-11-25 17:00:00")
    e = LL.load(path)
    assert len(ok.sent) == 1 and {d["state"] for d in e.values()} == {LL.NOTIFIED} and e["a0"]["notified_at"] == "2026-11-25 17:00:00"


def test_message_is_plain_korean_with_list_cap(tmp_path):
    """본문: 제목에 인원 · 이름 줄에 누출 수/측정 수(비율)와 참조 끝 부호 · MAX_LISTED 넘으면 「외 N명」."""
    path, send = tmp_path / "led.jsonl", Sender()
    n = LL.MAX_LISTED + 4
    top = f"a{n - 1}"                                                     # 누출률이 가장 큰 화자부터 적는다
    refs = {top: "끝났다.", f"a{n - 2}": "끊긴 참조"}
    run_step(path, baseline_of(n, 0), notify_min=1, send=send, refs=refs)
    title, lines = send.sent[0]
    assert title == f"누출 화자 {n}명 — 참조 교체 필요"
    named = [ln for ln in lines if ln.startswith("a")]
    assert len(named) == LL.MAX_LISTED and lines[-1].startswith("…외 4명")
    first = next(ln for ln in lines if ln.startswith(f"{top} "))
    assert f"누출 {100 + n - 1:,}/1,000건({(100 + n - 1) / 1000:.1%})" in first and "참조 끝 문장부호 있음" in first
    assert "참조 끝 문장부호 없음" in next(ln for ln in lines if ln.startswith(f"a{n - 2} ")) and "모름" in next(ln for ln in lines if ln.startswith(f"a{n - 3} "))
    assert str(path) in lines[1]


def test_message_cap_boundary_exact_max_listed_has_no_tail_line(tmp_path):
    """명단이 정확히 MAX_LISTED 명이면 「외 N명」 줄이 없다(경계)."""
    path, send = tmp_path / "led.jsonl", Sender()
    run_step(path, baseline_of(LL.MAX_LISTED, 0), notify_min=1, send=send)
    lines = send.sent[0][1]
    assert len([ln for ln in lines if ln.startswith("a")]) == LL.MAX_LISTED and not any(ln.startswith("…외") for ln in lines)


def test_notify_order_is_leak_rate_desc(tmp_path):
    """알림 명단은 누출률 큰 순(같으면 id 순)."""
    path, send = tmp_path / "led.jsonl", Sender()
    run_step(path, baseline_of(3, 0), notify_min=3, send=send)
    names = [ln.split(" ")[0] for ln in send.sent[0][1] if ln.startswith("a")]
    assert names == ["a2", "a1", "a0"]


# ---------------------------------------------------------------- 사람 상태 (LL-1·LL-5)


@pytest.mark.parametrize("human", [LL.WAIT_SWAP, LL.SWAPPED, LL.EXCLUDED, LL.CANDIDATE])
def test_human_states_are_never_overwritten_or_alerted(tmp_path, human):
    """LL-5·LL-1: 사람이 정한 상태는 다음 바퀴가 덮어쓰지 않고, 알림 후보에도 넣지 않는다."""
    path, send = tmp_path / "led.jsonl", Sender()
    base = baseline_of(3, 0)
    run_step(path, base, notify_min=99)
    ent = LL.load(path)
    LL.set_state(ent, "a0", human, NOW, "사람", note="교체 중")
    LL.save(path, ent)
    run_step(path, base, notify_min=2, send=send, now=LATER, round_leak={"a0": 5})
    e = LL.load(path)
    assert e["a0"]["state"] == human and e["a0"]["note"] == "교체 중" and e["a0"]["notified_at"] is None
    assert [e[s]["state"] for s in ("a1", "a2")] == [LL.NOTIFIED] * 2 and sum(ln.startswith("a0 ") for ln in send.sent[0][1]) == 0
    assert e["a0"]["last_leak_at"] == LATER                       # 사람이 정한 상태라도 숫자는 계속 갱신된다(교체 뒤 재누출을 보려고)


def test_state_changed_by_human_while_sending_is_not_marked(tmp_path):
    """보내는 동안(잠금을 놓은 사이) 사람이 상태를 바꿨으면 알림보냄으로 덮어쓰지 않는다."""
    path = tmp_path / "led.jsonl"
    base = baseline_of(3, 0)

    def send_and_human_edit(title: str, lines: list[str]) -> bool:
        ent = LL.load(path)
        LL.set_state(ent, "a1", LL.WAIT_SWAP, NOW, "사람")
        LL.save(path, ent)
        return True

    info = run_step(path, base, notify_min=3, send=send_and_human_edit)
    e = LL.load(path)
    assert e["a1"]["state"] == LL.WAIT_SWAP and e["a0"]["state"] == LL.NOTIFIED and info["notify"]["marked"] == 2


def test_set_state_rules():
    """set_state: 모르는 상태·없는 화자는 ValueError · 같은 상태는 이력을 늘리지 않고 note 만 · 교체완료는 replaced_at."""
    e = {}
    LL.update(e, now=NOW, round_no=1, suspects={"s"}, baseline={}, acc={}, round_leak={}, refs={})
    with pytest.raises(ValueError):
        LL.set_state(e, "s", "없는상태", NOW, "x")
    with pytest.raises(ValueError):
        LL.set_state(e, "nope", LL.EXCLUDED, NOW, "x")
    LL.set_state(e, "s", LL.NEW, LATER, "x", note="메모")
    assert len(e["s"]["history"]) == 1 and e["s"]["note"] == "메모" and e["s"]["state_changed_at"] == NOW
    LL.set_state(e, "s", LL.SWAPPED, LATER, "홍길동")
    assert e["s"]["replaced_at"] == LATER and e["s"]["history"][-1] == {"at": LATER, "from": LL.NEW, "to": LL.SWAPPED, "by": "홍길동"} and e["s"]["state_changed_at"] == LATER


# ---------------------------------------------------------------- 파일 (LL-5)


def test_corrupt_ledger_is_not_overwritten_and_nothing_sent(tmp_path):
    """LL-5: 깨진 줄 · 모르는 상태 · 같은 화자 두 줄 · speaker_id 없음 → LedgerError, 파일 바이트 불변, 전송 0."""
    good = json.dumps({"speaker_id": "a0", "state": LL.NEW})
    for body in ("{broken\n", good + "\n" + json.dumps({"speaker_id": "a1", "state": "엉뚱"}) + "\n", good + "\n" + good + "\n", json.dumps({"state": LL.NEW}) + "\n", "[1]\n"):
        path, send = tmp_path / "led.jsonl", Sender()
        path.write_text(body, encoding="utf-8")
        with pytest.raises(LL.LedgerError):
            run_step(path, baseline_of(3, 0), notify_min=1, send=send)
        assert path.read_text(encoding="utf-8") == body and send.sent == []
    assert LL.load(tmp_path / "missing.jsonl") == {}


def test_save_is_atomic_sorted_jsonl_one_line_per_speaker(tmp_path):
    """화자당 한 줄(JSONL) · id 순 · 한글 그대로 · 임시 파일을 남기지 않는다."""
    path = tmp_path / "d" / "led.jsonl"
    run_step(path, baseline_of(3, 1), notify_min=99)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4 and [json.loads(x)["speaker_id"] for x in lines] == ["a0", "a1", "a2", "x0"] and "새로걸림" in lines[0] and "\\u" not in lines[0]
    assert [p.name for p in path.parent.iterdir() if p.name.startswith(".")] == [] and (path.parent / "led.jsonl.lock").exists()


def test_ledger_path_dryrun_suffix(tmp_path):
    """dry-run 은 leak_ledger.dryrun.jsonl."""
    assert LL.ledger_path(tmp_path, True).name == "leak_ledger.jsonl" and LL.ledger_path(tmp_path, False).name == "leak_ledger.dryrun.jsonl"


# ---------------------------------------------------------------- CLI


def test_cli_list_and_set(tmp_path, capsys):
    """CLI: list(상태 필터) · set(여러 화자 · 이력 by · 메모) · 대장에 없는 화자는 아무것도 바꾸지 않고 exit 2 · 깨진 대장도 exit 2(파일 불변) · --dry-run 은 다른 파일."""
    d = tmp_path / "cy"
    run_step(LL.ledger_path(d, True), baseline_of(3, 1), notify_min=99)
    assert CLI.main(["--state-dir", str(d), "list", "--state", LL.EXCLUDED]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("speaker_id\t") and [ln.split("\t")[0] for ln in out[1:]] == ["x0"]
    assert CLI.main(["--state-dir", str(d), "set", LL.WAIT_SWAP, "a0", "a1", "--by", "시험자", "--note", "교체 요청"]) == 0
    e = LL.load(LL.ledger_path(d, True))
    assert e["a0"]["state"] == e["a1"]["state"] == LL.WAIT_SWAP and e["a1"]["note"] == "교체 요청" and e["a0"]["history"][-1]["by"] == "시험자" and e["a2"]["state"] == LL.NEW
    before = LL.ledger_path(d, True).read_text(encoding="utf-8")
    capsys.readouterr()
    assert CLI.main(["--state-dir", str(d), "set", LL.SWAPPED, "a2", "ghost"]) == 2
    assert "ghost" in capsys.readouterr().err and LL.ledger_path(d, True).read_text(encoding="utf-8") == before        # a2 도 바뀌지 않았다
    assert CLI.main(["--state-dir", str(d), "--dry-run", "list"]) == 0 and capsys.readouterr().out.strip().count("\n") == 0   # dry-run 파일은 없다 → 머리줄만
    LL.ledger_path(d, True).write_text("{broken\n", encoding="utf-8")
    assert CLI.main(["--state-dir", str(d), "set", LL.EXCLUDED, "a0"]) == 2 and LL.ledger_path(d, True).read_text(encoding="utf-8") == "{broken\n"


# ---------------------------------------------------------------- 통계 페이지 절


def test_report_leak_section_states(tmp_path):
    """절: 대장 없음 → 안내 · 깨짐 → 사유(덮어쓰지 않음) · 정상 → 상태 타일 + 표(상태순 → 누출률 큰 순) · 지금은 기준 미만 표시 · 이스케이프."""
    html = P.leak_section(tmp_path, True)
    assert 'id="leak"' in html and "아직 대장이 없다" in html
    p = LL.ledger_path(tmp_path, True)
    p.write_text("{broken\n", encoding="utf-8")
    assert "읽을 수 없다" in P.leak_section(tmp_path, True) and p.read_text(encoding="utf-8") == "{broken\n"
    p.unlink()
    base = baseline_of(3, 1)
    base["<b>x</b>"] = {"status": "active", "class": "SUSPECT_REF", "n": 10, "leak": 5}
    run_step(p, base, suspects={"a0", "a1", "<b>x</b>"}, notify_min=99, refs={"a0": "끝.", "a1": "뭐"})
    ent = LL.load(p)
    LL.set_state(ent, "a1", LL.WAIT_SWAP, NOW, "사람", note="<i>메모</i>")
    LL.save(p, ent)
    html = P.leak_section(tmp_path, True)
    assert "&lt;b&gt;x&lt;/b&gt;" in html and "<b>x</b>" not in html and "&lt;i&gt;메모&lt;/i&gt;" in html and "<i>메모</i>" not in html
    assert "(지금은 기준 미만)" in html                                                 # a2 는 suspects 에서 빠졌다
    for k in LL.STATES:
        assert f'<span class="muted">{k}</span>' in html
    pos = {s: html.index(f"<td class=\"l\">{s}</td>") for s in ("a2", "a0", "a1", "x0")}
    assert pos["a2"] < pos["a0"] < pos["a1"] < pos["x0"]                                 # 새로걸림(누출률 큰 순: a2 0.102 > a0 0.100) → 참조교체대기 → 제외
    assert 'href="leak_ledger.jsonl"' in html and "있음" in html and "없음" in html and "모름" in html


def test_report_build_includes_leak_section_and_link(tmp_path):
    """build(): report.html 에 「누출 화자」 절과 머리 링크 · dry-run 은 leak_ledger.dryrun.jsonl 을 읽는다 · 절이 터져도 페이지는 만든다."""
    run_step(LL.ledger_path(tmp_path, True), baseline_of(2, 0), notify_min=99)
    run_step(LL.ledger_path(tmp_path, False), baseline_of(1, 0), notify_min=99)
    html = P.build(tmp_path, True).read_text(encoding="utf-8")
    assert 'href="#leak"' in html and 'id="leak"' in html and ">a1<" in html
    dry = P.build(tmp_path, False).read_text(encoding="utf-8")
    assert 'href="leak_ledger.dryrun.jsonl"' in dry and ">a1<" not in dry


def test_report_section_failure_does_not_break_page(tmp_path, monkeypatch):
    """절 함수가 예외를 내도 페이지는 만들어지고 안내 한 줄만 남는다."""
    def boom(*a, **k):
        raise RuntimeError("시험")

    monkeypatch.setattr(P, "leak_section", boom)
    html = P.build(tmp_path, True).read_text(encoding="utf-8")
    assert "누출 화자 절을 만들지 못했다 — RuntimeError" in html and "바퀴별 표" in html


def test_cli_login_name_fallback_when_passwd_has_no_uid(tmp_path, monkeypatch):
    """컨테이너(passwd 에 uid 없음)에서 getpass 가 KeyError 여도 --by 없이 set 이 되고 이력 by 는 unknown."""
    def no_user():
        raise KeyError("getpwuid(): uid not found")

    monkeypatch.setattr(CLI.getpass, "getuser", no_user)
    assert CLI.login_name() == "unknown"
    d = tmp_path / "cy"
    run_step(LL.ledger_path(d, True), baseline_of(2, 0), notify_min=99)
    assert CLI.main(["--state-dir", str(d), "set", LL.EXCLUDED, "a0"]) == 0
    assert LL.load(LL.ledger_path(d, True))["a0"]["history"][-1]["by"] == "unknown"


def test_lock_serializes_cli_and_runner_writes(tmp_path):
    """같은 대장에 대한 잠금: 잠금을 쥔 동안 CLI(set)는 기다리고, 놓으면 진행한다(러너·사람이 겹쳐 쓰지 않는다)."""
    import threading
    import time

    d = tmp_path / "cy"
    path = LL.ledger_path(d, True)
    run_step(path, baseline_of(2, 0), notify_min=99)
    done = threading.Event()
    t = threading.Thread(target=lambda: (CLI.main(["--state-dir", str(d), "set", LL.EXCLUDED, "a0", "--by", "t"]), done.set()))
    with LL.locked(path):
        t.start()
        time.sleep(0.4)
        assert not done.is_set() and LL.load(path)["a0"]["state"] == LL.NEW
    t.join(timeout=10)
    assert done.is_set() and LL.load(path)["a0"]["state"] == LL.EXCLUDED
