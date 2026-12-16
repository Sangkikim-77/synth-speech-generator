"""품질 순환 러너 ↔ 누출 화자 대장 연결(`Runner.leak_ledger_step`) — 일회성 MySQL(DB 쓰기는 시험 DB 뿐) · Teams 전송은 대역(실제 전송 0).

고정하는 성질: 바퀴마다 대장 반영(시작 데이터 + 새로 걸린 화자 + 참조 끝 부호) · 알림은 한 번(보낸 뒤 알림보냄 · 다음 바퀴 재전송 0) · 꺼짐(--no-notify)·dry-run 이면 전송 0 ·
**대장이 터지거나 깨져도 바퀴·요청·상태·종료 코드는 그대로**(회귀 0 — 기존 러너 시험 전체가 같은 코드를 지난다) · `--no-leak-ledger` 는 흔적 없음 · round 이벤트·state 에 새 키가 없다 · 통계 페이지에 절.
"""

from __future__ import annotations

import json

import pytest

from lib import leak_ledger as LL
from lib import notify
from scripts import qc_cycle_runner as R
from tests.test_bad_audio import rows
from tests.test_qc_cycle_runner import CLEAN, TAIL, detail, evs, failed_ids, live_workers, put, qc_run, st_of
from tests.test_qc_retry_loop import env

BASE_TSV = "speaker_id\tstatus\tclass\tn\tleak\ns1\tactive\tSUSPECT_REF\t1000\t10\ns2\tactive\tLOW_N\t998\t9\nsx\texcluded\tSUSPECT_REF\t3000\t900\n"
ROUND_KEYS_BEFORE = {"round", "mode", "now", "status", "rows", "candidates_new", "pending_before", "kinds", "excluded", "info", "leak_rows", "rate", "spike", "skipped", "eligible",
                     "per_speaker_deferred", "cap_deferred", "cap", "targets", "requested", "confirmed_rows", "plan_skipped", "will_close", "blockers", "error", "hold",
                     "hold_dryrun", "verdicts", "open_tracked", "pending", "speakers", "speaker_unit", "baseline_path", "resources", "daily", "warnings", "detail", "sec"}


def run_cycle(path, tmp_path, *extra, notify=False, base_tsv=BASE_TSV):
    """러너 한 바퀴(--once). notify=False 면 --no-notify. 기준표는 tmp_path/s0(BASE_TSV)."""
    s0 = tmp_path / "s0"
    s0.mkdir(exist_ok=True)
    (s0 / "speaker_candidates.tsv").write_text(base_tsv, encoding="utf-8")
    argv = ["--config", str(path), "--env-file", "none", "--read-prefix", "SSGT_", "--state-dir", str(tmp_path / "cy"), "--lag-sec", "0", "--spike-min-rows", "100000",
            "--interval-sec", "0", "--stage0-dir", str(s0), "--retest-state", str(tmp_path / "no_retest.json"), "--min-run-id", "1", "--start-at", "2000-01-01 00:00:00",
            "--once", *([] if notify else ["--no-notify"]), *extra]
    return R.main(argv, sleep=lambda s: None)


def scenario_rows(mdb):
    """s1(utt 2·3)·s2(utt 10·11): 2 끝 잘림(요청 대상) · 3 정상 · 10 정상+누출 → s2 가 1.0 % 가 되어 화자 단위 후보로 늘어난다 · 11 끝 잘림(s2 — 건너뜀)."""
    live_workers(mdb)
    rid = qc_run(mdb)
    put(mdb, rid, 2, TAIL)
    put(mdb, rid, 3, CLEAN)
    put(mdb, rid, 10, CLEAN, override={"leak_flag": 1})
    put(mdb, rid, 11, TAIL)


def ledger(tmp_path, confirm=True):
    """대장 파일 → {화자: 줄}."""
    return LL.load(LL.ledger_path(tmp_path / "cy", confirm))


class Teams:
    """Teams 전송 대역 — 호출을 모은다(네트워크 0)."""

    def __init__(self, ok=True):
        self.ok, self.calls = ok, []

    def __call__(self, env_file, title, lines, **kw):
        self.calls.append((env_file, title, list(lines)))
        return (True, "HTTP 200") if self.ok else (False, "URLError")


@pytest.fixture
def teams(monkeypatch):
    """lib.notify.send_teams 대역 + NOTIFY_TEAMS 환경 제거(알림 켜짐)."""
    monkeypatch.delenv("NOTIFY_TEAMS", raising=False)
    t = Teams()
    monkeypatch.setattr(notify, "send_teams", t)
    return t


# ---------------------------------------------------------------- 반영


def test_round_writes_ledger_seed_new_and_refs(tmp_path, mdb):
    """바퀴 끝에 대장: 기준표의 활성 SUSPECT_REF(s1 — 지금은 기준 아래) · 새로 걸린 s2(cycle r1 · n 1000 · 누출 10) · 이미 제외(sx) · 참조 끝 부호는 DB 의 ref_text 로 · 요청은 평소대로 utt 2 만."""
    path, cfg, root = env(tmp_path, mdb)
    scenario_rows(mdb)
    assert run_cycle(path, tmp_path, "--confirm") == 0
    e = ledger(tmp_path)
    assert sorted(e) == ["s1", "s2", "sx"] and e["s1"]["state"] == LL.NEW and e["s1"]["source"] == "stage0" and e["s1"]["suspect_now"] is False
    assert e["s2"]["source"] == "cycle r1" and e["s2"]["state"] == LL.NEW and (e["s2"]["n"], e["s2"]["leak"]) == (1000, 10) and e["s2"]["suspect_now"] is True
    assert e["sx"]["state"] == LL.EXCLUDED and e["s2"]["last_leak_at"] == st_of(tmp_path)["last"]["now"] and e["s1"]["last_leak_at"] is None
    ref = {r["speaker_id"]: r["ref_text"] for r in rows(mdb, "SELECT speaker_id, ref_text FROM speakers")}
    assert e["s2"]["ref_end_punct"] is LL.ref_end_punct(ref["s2"]) and e["s2"]["ref_end_punct"] is not None
    assert failed_ids(mdb) == {2} and st_of(tmp_path)["spk"] == {"s1": [2, 0], "s2": [2, 1]}
    ev = evs(tmp_path, "leak_ledger")[-1]
    assert ev["round"] == 1 and ev["total"] == 3 and ev["by_state"][LL.NEW] == 2 and ev["notify"] is None and ev["added_n"] == 2 and ev["excluded_seeded_n"] == 1


def test_round_event_and_state_unchanged_shape(tmp_path, mdb):
    """회귀 0: round 이벤트의 키 집합·state 의 키 집합은 종전 그대로(대장은 별도 감사 기록 `leak_ledger`)."""
    path, cfg, root = env(tmp_path, mdb)
    scenario_rows(mdb)
    assert run_cycle(path, tmp_path, "--confirm") == 0
    assert set(evs(tmp_path, "round")[-1]) - {"at", "event"} == ROUND_KEYS_BEFORE
    assert not any("leak_ledger" in k for k in st_of(tmp_path)) and not any("leak_ledger" in k for k in detail(tmp_path, 1))
    assert len(evs(tmp_path, "leak_ledger")) == 1 and evs(tmp_path, "leak_ledger_failed") == []


def test_dry_run_writes_dryrun_ledger_and_never_sends(tmp_path, mdb, teams):
    """dry-run: leak_ledger.dryrun.jsonl 만 쓴다(운영 파일 없음) · 알림 기준을 넘어도 전송 0 · 상태 새로걸림 그대로."""
    path, cfg, root = env(tmp_path, mdb)
    scenario_rows(mdb)
    assert run_cycle(path, tmp_path, "--leak-notify-min", "1", notify=True) == 0
    assert not LL.ledger_path(tmp_path / "cy", True).exists() and teams.calls == []
    e = ledger(tmp_path, confirm=False)
    assert e["s2"]["state"] == LL.NEW and failed_ids(mdb) == set()


# ---------------------------------------------------------------- 알림

def test_notify_once_then_marked_and_no_resend(tmp_path, mdb, teams):
    """확정 모드 + 알림 켜짐 + 기준 1명: 새로걸림 s2(알릴 사람) → 한 통 → 알림보냄 · 같은 러너를 한 번 더 돌려도 재전송 0 · 알림은 감사 기록에 남는다."""
    path, cfg, root = env(tmp_path, mdb)
    scenario_rows(mdb)
    assert run_cycle(path, tmp_path, "--confirm", "--leak-notify-min", "1", notify=True) == 0
    assert len(teams.calls) == 1
    _, title, lines = teams.calls[0]
    assert title == "누출 화자 1명 — 참조 교체 필요" and any(ln.startswith("s2 · 누출 10/1,000건(1.0%)") for ln in lines)
    e = ledger(tmp_path)
    assert e["s2"]["state"] == LL.NOTIFIED and e["s2"]["notified_at"] and e["s1"]["state"] == LL.NEW        # s1 은 기준 아래 — 알림 후보가 아니다
    assert [n for n in evs(tmp_path, "notify") if n["title"].startswith("누출 화자")][0]["sent"] is True
    assert run_cycle(path, tmp_path, "--confirm", "--leak-notify-min", "1", notify=True) == 0 and len(teams.calls) == 1


def test_notify_failure_keeps_new_and_retries(tmp_path, mdb, teams):
    """전송 실패 → 상태 새로걸림 그대로(감사 기록 sent=False) → 다음 바퀴에 성공하면 그때 알림보냄."""
    path, cfg, root = env(tmp_path, mdb)
    scenario_rows(mdb)
    teams.ok = False
    assert run_cycle(path, tmp_path, "--confirm", "--leak-notify-min", "1", notify=True) == 0
    assert ledger(tmp_path)["s2"]["state"] == LL.NEW and len(teams.calls) == 1
    teams.ok = True
    assert run_cycle(path, tmp_path, "--confirm", "--leak-notify-min", "1", notify=True) == 0
    assert ledger(tmp_path)["s2"]["state"] == LL.NOTIFIED and len(teams.calls) == 2


def test_no_notify_flag_never_sends_and_keeps_new(tmp_path, mdb, teams):
    """--no-notify(= 알림 꺼짐): 대장은 갱신하되 전송 0 · 감사 기록에 「꺼짐」."""
    path, cfg, root = env(tmp_path, mdb)
    scenario_rows(mdb)
    assert run_cycle(path, tmp_path, "--confirm", "--leak-notify-min", "1") == 0
    assert teams.calls == [] and ledger(tmp_path)["s2"]["state"] == LL.NEW
    assert any("꺼짐" in n["why"] and n["title"].startswith("누출 화자") for n in evs(tmp_path, "notify"))


def test_below_threshold_no_send_default_10(tmp_path, mdb, teams):
    """기본 기준은 10명 — 새로걸림 1명이면 보내지 않는다."""
    path, cfg, root = env(tmp_path, mdb)
    scenario_rows(mdb)
    assert run_cycle(path, tmp_path, "--confirm", notify=True) == 0
    assert teams.calls == [] and ledger(tmp_path)["s2"]["state"] == LL.NEW


def test_baseline_suspect_still_above_threshold_is_alerted_with_new_one(tmp_path, mdb, teams):
    """기준표의 SUSPECT_REF(s1: 누출 60/1000)는 이번 바퀴 뒤에도 기준 이상(suspect_now) → 새로 걸린 s2 와 함께 한 통(2명)으로 알린다 · 제외된 sx 는 알리지 않는다."""
    path, cfg, root = env(tmp_path, mdb)
    scenario_rows(mdb)
    tsv = BASE_TSV.replace("s1\tactive\tSUSPECT_REF\t1000\t10", "s1\tactive\tSUSPECT_REF\t1000\t60")
    assert run_cycle(path, tmp_path, "--confirm", "--leak-notify-min", "2", notify=True, base_tsv=tsv) == 0
    assert len(teams.calls) == 1 and teams.calls[0][1] == "누출 화자 2명 — 참조 교체 필요"
    e = ledger(tmp_path)
    assert e["s1"]["state"] == e["s2"]["state"] == LL.NOTIFIED and e["s1"]["suspect_now"] is True and e["sx"]["state"] == LL.EXCLUDED
    assert not any(ln.startswith("sx ") for ln in teams.calls[0][2])


def test_seed_state_notified_cli_option(tmp_path, mdb, teams):
    """--leak-seed-state 알림보냄: 기준표의 시작 데이터(s1)는 알림보냄으로 올라가 알리지 않는다 · 새로 걸린 s2 는 새로걸림."""
    path, cfg, root = env(tmp_path, mdb)
    scenario_rows(mdb)
    assert run_cycle(path, tmp_path, "--confirm", "--leak-seed-state", "알림보냄", "--leak-notify-min", "2", notify=True) == 0
    e = ledger(tmp_path)
    assert e["s1"]["state"] == LL.NOTIFIED and e["s2"]["state"] == LL.NEW and teams.calls == []


# ---------------------------------------------------------------- 격리 (회귀 0)


def test_ledger_exception_never_changes_round(tmp_path, mdb, monkeypatch):
    """대장 단계가 예외를 내도: 종료 코드 0 · 요청(utt 2)·상태(워터마크·바퀴 번호·실패 연속 0)는 그대로 · leak_ledger_failed 한 줄 · 통계 페이지도 만들어진다."""
    path, cfg, root = env(tmp_path, mdb)
    scenario_rows(mdb)

    def boom(*a, **k):
        raise RuntimeError("시험 — 대장 오류")

    monkeypatch.setattr(LL, "step", boom)
    assert run_cycle(path, tmp_path, "--confirm") == 0
    st = st_of(tmp_path)
    assert failed_ids(mdb) == {2} and st["round"] == 1 and st["consecutive_failures"] == 0 and st["spk"] == {"s1": [2, 0], "s2": [2, 1]}
    assert evs(tmp_path, "round")[-1]["requested"] == 1 and evs(tmp_path, "leak_ledger") == []
    f = evs(tmp_path, "leak_ledger_failed")
    assert len(f) == 1 and "RuntimeError" in f[0]["error"] and not LL.ledger_path(tmp_path / "cy", True).exists()
    assert (tmp_path / "cy" / "report.html").is_file()


def test_corrupt_ledger_file_is_kept_round_continues(tmp_path, mdb, teams):
    """깨진 대장 파일: 덮어쓰지 않고(바이트 불변) 알리지 않고, 바퀴는 정상(요청 평소대로) · 실패 기록 한 줄."""
    path, cfg, root = env(tmp_path, mdb)
    scenario_rows(mdb)
    p = LL.ledger_path(tmp_path / "cy", True)
    p.parent.mkdir(parents=True)
    p.write_text("{broken\n", encoding="utf-8")
    assert run_cycle(path, tmp_path, "--confirm", "--leak-notify-min", "1", notify=True) == 0
    assert p.read_text(encoding="utf-8") == "{broken\n" and teams.calls == [] and failed_ids(mdb) == {2}
    assert "LedgerError" in evs(tmp_path, "leak_ledger_failed")[-1]["error"] and st_of(tmp_path)["consecutive_failures"] == 0


def test_no_leak_ledger_flag_leaves_no_trace(tmp_path, mdb, teams):
    """--no-leak-ledger: 대장 파일·잠금·감사 기록 모두 없다 · 요청은 평소대로."""
    path, cfg, root = env(tmp_path, mdb)
    scenario_rows(mdb)
    assert run_cycle(path, tmp_path, "--confirm", "--no-leak-ledger", "--leak-notify-min", "1", notify=True) == 0
    assert not list((tmp_path / "cy").glob("leak_ledger*")) and evs(tmp_path, "leak_ledger") == [] and teams.calls == [] and failed_ids(mdb) == {2}


def test_report_page_has_leak_section_after_round(tmp_path, mdb):
    """러너가 바퀴 끝에 만드는 report.html 에 「누출 화자」 절(누적 목록과 상태)이 있고, 방금 반영한 화자가 보인다."""
    path, cfg, root = env(tmp_path, mdb)
    scenario_rows(mdb)
    assert run_cycle(path, tmp_path, "--confirm") == 0
    html = (tmp_path / "cy" / "report.html").read_text(encoding="utf-8")
    assert 'id="leak"' in html and "누출 화자 — 누적 목록과 상태" in html and ">s2<" in html and ">sx<" in html


def test_cli_args_validation(tmp_path, mdb):
    """--leak-notify-min 0 은 설정 오류(2) · 알 수 없는 --leak-seed-state 는 argparse 오류."""
    path, cfg, root = env(tmp_path, mdb)
    assert run_cycle(path, tmp_path, "--leak-notify-min", "0") == 2
    with pytest.raises(SystemExit):
        run_cycle(path, tmp_path, "--leak-seed-state", "제외")


def test_send_ok_audit_and_return(tmp_path, mdb, teams):
    """Runner.send_ok: 켜짐이면 send_teams 결과(보냄 여부)를 돌려주고 감사 기록 · 꺼짐이면 False + 「꺼짐」."""
    path, cfg, root = env(tmp_path, mdb)
    from lib.config import load_config, load_db_creds

    cfg2 = load_config(str(path), env_path=None)
    creds = load_db_creds("SSGT_")
    files = R.L.Files(tmp_path / "cy2", False)
    for on, ok in ((True, True), (True, False), (False, True)):
        teams.ok = ok
        r = R.Runner(cfg2, creds, None, files, R.L.Limits(), R.Opts(), notify_on=on)
        n0 = len(teams.calls)
        assert r.send_ok("제목", ["줄"]) is (on and ok) and len(teams.calls) - n0 == (1 if on else 0)
    log = [json.loads(x) for x in files.events.read_text(encoding="utf-8").splitlines() if '"notify"' in x]
    assert [(x["sent"], x["why"]) for x in log] == [(True, "HTTP 200"), (False, "URLError"), (False, "꺼짐(--no-notify·NOTIFY_TEAMS=0)")]
