"""실시간 재시도 연결 루프(`scripts.qc_retry_loop`, LLD §13-5 v1.44) — 일회성 MySQL + 가짜 TTS. 모든 루프는 `--once`·`--max-cycles` 와 주입한 sleep 으로 **반드시 끝난다**.

고정하는 성질: 임계판 2 로 다시 재서 고른다(v1 오탐 제외 — 합성 예시) · 누출·빈 소리 제외 · 진행 중 라운드도 읽되 qc_* 는 바뀌지 않는다 ·
dry-run 무변화(쓰기 문장 0) · 확정은 qc_mark_retry 의 길(요청자 `qc:<run>:<종류>` · 에러 「· v2 loop」 · 원장 0) · 워터마크(재시작 안전·새 행만·시작 전 행은 backfill) ·
중복 방지(확정된 발화는 다시 넣지 않음 · 열린 요청·다른 성공 발화 건너뜀) · 주기 상한(엄격 — 배치 단위로 넘지 않음) · 미룸 → 다음 주기 · 일일 상한(재시작해도 이어 셈) ·
급등 자동 정지(마커 + 알림 · 대상은 미룸) · 정지 마커(시작 전·확정 직전·대기 중) · 연속 실패 정지(재시작을 넘어 셈) · 원장 어긋남 즉시 정지 · 잠금 대기는 실패 아님 ·
자기 검사 불일치 정지(워터마크 그대로) · max_repeats 사슬 닫힘 · done 라운드 은퇴·재대조 · backfill(모든 행·상한·이어서) · Teams 한 줄(주소 비노출) ·
QRL-06 알림 축소(정상 주기 생략 · 이상·≥50 발송 · 하루 한 번 요약 · 구 state 호환 · --notify-every-cycle) · sbatch 가드.
"""

from __future__ import annotations

import json
import signal
import subprocess
import urllib.error
from collections import Counter
from pathlib import Path

import pytest

from lib import notify
from lib.db import Db
from lib.qc_metrics import make_all_refs, measure_versions, syl
from scripts import qc_mark_retry as qm
from scripts import qc_retry_loop as L
from tests.conftest import PROJECT
from tests.qckit import SqlSpy
from tests.test_bad_audio import fs, ledger_ok, planner_of, rows, run
from tests.test_qc_mark_retry import every_print, frow, qc_prints, scenario, utt
from tests.test_synth_worker import INFRA, make_worker

TAIL, FP_REP, TRUE_REP, NEW_REP, FP_COL, EMPTY, CLEAN, FP_REP2, FP_REP3 = range(1, 10)
_SENTENCE = "오늘은 아침부터 따뜻한 햇살이 비치는 날입니다"
CASES = {
    TAIL: (_SENTENCE, _SENTENCE[:9], 20, "tail", "tail"),
    TRUE_REP: (_SENTENCE, _SENTENCE + "그" * 30, 256, "repeat collapse", "repeat collapse"),
    NEW_REP: (_SENTENCE, _SENTENCE + " test" * 30, 256, "collapse", "repeat collapse"),
    FP_COL: (_SENTENCE, _SENTENCE, 256, "collapse", ""),
    EMPTY: (_SENTENCE, "흠", 2, "", "empty"),
    CLEAN: (_SENTENCE, _SENTENCE, 20, "", ""),
}
for key, unit in zip((FP_REP, FP_REP2, FP_REP3), "가나다", strict=True):
    sample = _SENTENCE + unit * 5
    CASES[key] = (sample, sample + unit, 50, "repeat collapse", "")

FLAGS = ("bad", "leak", "tail", "repeat", "collapse", "empty")
KINDS4 = ("tail", "repeat", "collapse", "empty")


@pytest.fixture(autouse=True)
def _deadline():
    """시험 하나가 120 s 를 넘으면 실패로 끝낸다(무한 루프 하네스 방지 — 컨테이너 폭주 선례). pytest-timeout 이 이미지에 없어 SIGALRM 으로."""
    def boom(signum, frame):
        raise TimeoutError("시험 120 s 초과 — 루프가 끝나지 않는다")

    old = signal.signal(signal.SIGALRM, boom)
    signal.alarm(120)
    yield
    signal.alarm(0)
    signal.signal(signal.SIGALRM, old)


def test_wait_ends_even_with_a_sleep_that_takes_no_time(tmp_path):
    """대기는 sleep 에 넘긴 양으로 센다 — 시간을 쓰지 않는 sleep(시험 주입)이어도 ⌈sec⌉ 번에 끝난다(벽시계로 세면 sec 초 동안 바쁜 대기)."""
    lp = L.Loop.__new__(L.Loop)
    lp.term, lp.files = False, L.Files(tmp_path, True)
    naps = []
    lp.wait(600, naps.append)
    assert len(naps) == 600 and sum(naps) == 600
    naps.clear()
    lp.wait(2.5, naps.append)
    assert naps == [1.0, 1.0, 0.5]


def dummy_speakers(db, n: int = 21) -> None:
    """누출 우연 기대치(화자 21명 이상)용 비활성 화자."""
    def go(cur):
        for i in range(n):
            cur.execute("INSERT INTO speakers (speaker_id, infra_id, ref_text, ref_audio_blob, ref_audio_sha256, active) VALUES (%s, %s, %s, %s, %s, 0)",
                        (f"zz{i:03d}", INFRA, f"더미 참조 문장 {i}번 끝말 가나다{chr(0xAC00 + i * 37)}", b"x", "0" * 64))
    db.call_with_retry(go)


def env(tmp_path, mdb, **over):
    """scenario(화자 s1 = utt 1~8, s2 = 9~16 전부 합성) + 더미 화자. (cfg_path, cfg, root)."""
    path, cfg, root = scenario(tmp_path, mdb, **over)
    dummy_speakers(mdb)
    return path, cfg, root


def qc_run(db, status: str = "running", ev: str = "w3gpu-2", th: int = 1, finished_ago: int | None = None) -> int:
    """qc_runs 한 행(design.threshold_version). run_id."""
    def go(cur):
        cur.execute("INSERT INTO qc_runs (eval_version, kind, arm, status, design, finished_at) VALUES (%s, 'baseline', 'base', %s, %s,"
                    " IF(%s IS NULL, NULL, NOW() - INTERVAL %s SECOND))", (ev, status, json.dumps({"threshold_version": th}), finished_ago, finished_ago or 0))
        return int(cur.lastrowid)
    return db.call_with_retry(go)


def refs(db):
    """루프와 같은 누출 입력(ref_syl, all_refs)."""
    rt = {r["speaker_id"]: r["ref_text"] for r in rows(db, "SELECT speaker_id, ref_text FROM speakers")}
    return {s: syl(t or "") for s, t in rt.items()}, make_all_refs(rt)


def put(db, rid: int, uid: int, case: int | None = None, *, text: str | None = None, pron: str | None = None, hyp: str | None = None, n_tok: int | None = 40,
        ago: int = 60, store_text: bool = True, tv: int = 1, override: dict | None = None, read_error: str | None = None) -> dict:
    """발화 uid 의 text·pron 을 사례(case) 또는 주어진 문장으로 바꾸고, 그 받아쓰기로 qc_eval 이 쓴 것과 같은 측정 행(판 tv)을 넣는다. 반환 = 판 tv 측정값."""
    if case is not None:
        text, hyp, n_tok, *_ = CASES[case]
        pron = None
    run(db, "UPDATE utterances SET text=%s, pron=%s WHERE utt_id=%s", (text, pron, uid))
    spk = utt(db, uid)["speaker_id"]
    ref_syl, all_refs = refs(db)
    m = measure_versions(utt_id=uid, speaker_id=spk, text=text, pron=pron, hyp=hyp, n_tok=n_tok, ref_syl=ref_syl.get(spk, ""), all_refs=all_refs,
                         versions=(tv,))[tv]
    if case is not None:
        assert {k for k in KINDS4 if m[f"{k}_flag"]} == set(CASES[case][tv + 2].split())
    v = {**m, **(override or {})}
    run(db, "INSERT INTO qc_samples (run_id, utt_id, speaker_id, arm, threshold_version, cer, len_ratio, tail_missing_syl, n_tok, repeat_unit, bad_flag, leak_flag,"
            " tail_flag, repeat_flag, collapse_flag, empty_flag, asr_text, read_error, measured_at) VALUES (%s, %s, %s, 'base', %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,"
            " %s, %s, %s, %s, NOW() - INTERVAL %s SECOND)",
        (rid, uid, spk, tv, None if read_error else v["cer"], None if read_error else v["len_ratio"], v["tail_missing_syl"], n_tok, v["repeat_unit"],
         *[None if read_error else v[f"{k}_flag"] for k in FLAGS], hyp if store_text else None, read_error, ago))
    return m


def put_mix(db, rid: int, ago: int = 60) -> None:
    """utt 2 끝 잘림 · 3 v1 반복 오탐 · 4 진짜 반복 · 5 v1 붕괴만 → v2 반복 · 10 붕괴 오탐 · 11 빈 소리(v2) · 12 누출만 · 13 정상 · 14 읽기 오류 · 15 v1 반복 오탐(2)."""
    put(db, rid, 2, TAIL, ago=ago)
    put(db, rid, 3, FP_REP, ago=ago)
    put(db, rid, 4, TRUE_REP, ago=ago)
    put(db, rid, 5, NEW_REP, ago=ago)
    put(db, rid, 10, FP_COL, ago=ago)
    put(db, rid, 11, EMPTY, ago=ago, tv=1)
    text = "오늘은 날씨가 정말 좋아서 산책을 했습니다"
    m = put(db, rid, 12, text=text, pron=None, hyp="문장입니다 " + text, ago=ago)
    assert m["leak_flag"] == 1 and not (m["tail_flag"] or m["repeat_flag"] or m["collapse_flag"])   # 전제: 누출만 켜진다
    put(db, rid, 13, CLEAN, ago=ago)
    put(db, rid, 14, TAIL, ago=ago, read_error="읽기 실패")
    put(db, rid, 15, FP_REP2, ago=ago)


def loop(path, tmp_path, *extra, sleep=None, start="2000-01-01 00:00:00"):
    """scripts.qc_retry_loop 진입점(알림 끔 · 지연 0 · 급등 판정 사실상 끔 — 시험마다 덮어쓴다)."""
    argv = ["--config", str(path), "--env-file", "none", "--read-prefix", "SSGT_", "--state-dir", str(tmp_path / "st"), "--lag-sec", "0", "--no-notify",
            "--spike-min-rows", "100000", "--interval-sec", "0", *(["--start-at", start] if start else []), *extra]
    return L.main(argv, sleep=sleep or (lambda s: None))


def state(tmp_path, confirm: bool = True) -> dict:
    """상태 파일."""
    return json.loads((tmp_path / "st" / ("state.json" if confirm else "state.dryrun.json")).read_text(encoding="utf-8"))


def events(tmp_path, kind: str, confirm: bool = True) -> list[dict]:
    """감사 기록 중 kind."""
    p = tmp_path / "st" / ("events.jsonl" if confirm else "events.dryrun.jsonl")
    return [e for e in (json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()) if e["event"] == kind] if p.exists() else []


def failed_ids(db) -> set[int]:
    """failed 발화."""
    return {int(r["utt_id"]) for r in rows(db, "SELECT utt_id FROM utterances WHERE status='failed'")}


# ---------------------------------------------------------------- 판정·dry-run


def test_dry_run_judges_with_v2_and_changes_nothing(tmp_path, mdb, monkeypatch, capsys):
    """dry-run(기본): 진행 중(running) v1 라운드를 읽어 v2 로 다시 잰다 — 끝 잘림·진짜 반복·v1 붕괴만이던 v2 반복만 대상. v1 반복·붕괴 오탐 · 빈 소리 · 누출 · 정상 · 읽기 오류는
    대상이 아니다. DB(운영 표·qc_*)·파일 무변화 · 실행된 쓰기 문장 0 · 상태는 dry-run 파일에만(확정 상태 파일 없음)."""
    path, cfg, root = env(tmp_path, mdb)
    rid = qc_run(mdb)
    put_mix(mdb, rid)
    db0, fs0 = every_print(mdb), fs(root)
    spy = SqlSpy(monkeypatch)
    capsys.readouterr()
    assert loop(path, tmp_path, "--once") == 0
    rec = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert spy.writes() == [] and spy.stmts
    assert every_print(mdb) == db0 and fs(root) == fs0
    assert rec["status"] == "dry-run" and rec["targets"] == 3 and rec["new_flagged"] == 3
    assert rec["by_kind"] == {"tail": 1, "repeat": 2, "collapse": 2}
    assert rec["rows"] == {"rows": 10, "measured": 9, "recomputed": 9, "read_error": 1}
    assert not (tmp_path / "st" / "state.json").exists() and state(tmp_path, False)["daily"]["confirmed"] == 3
    assert events(tmp_path, "cycle", False)[0]["targets"] == 3


def test_kinds_cannot_include_leak_or_empty(tmp_path, mdb):
    """--kinds 에 누출·빈 소리는 없다(exit 2) — 고를 수 있는 것은 tail·repeat·collapse 뿐."""
    path, cfg, root = env(tmp_path, mdb)
    assert loop(path, tmp_path, "--once", "--kinds", "tail,leak") == 2
    assert loop(path, tmp_path, "--once", "--kinds", "empty") == 2
    assert L.LOOP_KINDS == ("tail", "repeat", "collapse") and L.TARGET_TH == 2


def test_stored_v2_rows_without_text_use_stored_flags(tmp_path, mdb, capsys):
    """글이 없는 행: 저장 판이 2 면 저장 플래그를 쓰고(대상), 1 이면 「다시 잴 수 없음」(대상 아님 — v1 플래그를 믿지 않는다)."""
    path, cfg, root = env(tmp_path, mdb)
    r1, r2 = qc_run(mdb), qc_run(mdb, th=2, ev="w3gpu-3")
    put(mdb, r1, 2, TAIL, store_text=False)
    put(mdb, r2, 3, TAIL, store_text=False, tv=2)
    run(mdb, "INSERT INTO qc_samples (run_id, utt_id, speaker_id, arm, threshold_version, tail_flag, asr_text, measured_at) VALUES (%s, 9999, 's1', 'base', 1, 1,"
             " '정리된 발화', NOW() - INTERVAL 60 SECOND)", (r1,))             # 발화가 정리로 지워진 행(글 있음) — 다시 잴 문장이 없다
    capsys.readouterr()
    assert loop(path, tmp_path, "--once") == 0
    rec = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rec["rows"] == {"rows": 3, "measured": 3, "no_text": 1, "stored": 1, "orphan": 1} and rec["targets"] == 1


# ---------------------------------------------------------------- 확정 (qc_mark_retry 의 길)


def test_confirm_uses_mark_retry_path_and_never_touches_qc_tables(tmp_path, mdb, monkeypatch):
    """--confirm: 대상 발화 failed · 실패 행 requested(qc:<run>:<종류>) · 에러 「· v2 loop」(qc 표식 유지 — --status 가 센다) · 소리 보관 · 원장 0 ·
    qc_* 3표 불변(진행 중 라운드의 판·행) · 쓰기 문장의 대상 표에 qc_* 없음 · 감사 기록에 확정 utt_id."""
    path, cfg, root = env(tmp_path, mdb)
    rid = qc_run(mdb)
    put_mix(mdb, rid)
    q0 = qc_prints(mdb)
    spy = SqlSpy(monkeypatch)
    assert loop(path, tmp_path, "--once", "--confirm") == 0
    assert not [s for s in spy.writes() if SqlSpy.target_of(s) in ("qc_runs", "qc_samples", "qc_speaker_roll")]
    assert failed_ids(mdb) == {2, 4, 5}
    want = {2: ("tail", "truncated_audio"), 4: ("repeat", "runaway_tail"), 5: ("repeat", "runaway_tail")}
    for u, (k, ek) in want.items():
        f = frow(mdb, u)
        assert (f["retry_state"], f["error_kind"], f["requested_by"]) == ("requested", ek, f"qc:{rid}:{k}")
        assert f["error"].endswith("· v2 loop") and qm.QC_MARK_RE.search(f["error"]) and (root / f["audio_path"]).is_file()
    assert ledger_ok(mdb) == [] and qc_prints(mdb) == q0
    ev = events(tmp_path, "cycle")[0]
    assert ev["status"] == "confirmed" and sorted(ev["confirmed_utt_ids"]) == [2, 4, 5] and state(tmp_path)["daily"]["confirmed"] == 3
    st = qm.status(mdb.creds, cfg, [rid], None)
    assert st["by_kind"] == {"repeat": {"requested": 2}, "tail": {"requested": 1}}


def test_watermark_reads_only_new_rows_and_survives_restart(tmp_path, mdb, capsys):
    """워터마크: 시작 전 행은 읽지 않는다(backfill 몫) · 두 번째 실행(재시작 — 새 프로세스)은 새 행만 · 같은 행을 다시 넣지 않는다."""
    path, cfg, root = env(tmp_path, mdb)
    rid = qc_run(mdb)
    put(mdb, rid, 3, TAIL, ago=500)                                  # 시작 전
    start = rows(mdb, "SELECT DATE_FORMAT(NOW() - INTERVAL 300 SECOND, '%%Y-%%m-%%d %%H:%%i:%%s') AS t")[0]["t"]
    put(mdb, rid, 2, TAIL, ago=200)
    capsys.readouterr()
    assert loop(path, tmp_path, "--once", "--confirm", start=start) == 0
    assert failed_ids(mdb) == {2}
    wm = state(tmp_path)["runs"][str(rid)]["wm"]
    assert wm[1] == 2 and state(tmp_path)["start_at"] == start
    assert loop(path, tmp_path, "--once", "--confirm", start="2000-01-01 00:00:00") == 0     # 이미 있는 상태 — --start-at 무시
    rec = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rec["rows"] == {} and rec["targets"] == 0 and failed_ids(mdb) == {2}
    put(mdb, rid, 4, TRUE_REP, ago=100)
    put(mdb, rid, 10, TAIL, ago=100)
    assert loop(path, tmp_path, "--once", "--confirm") == 0
    rec = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rec["rows"]["rows"] == 2 and failed_ids(mdb) == {2, 4, 10} and state(tmp_path)["daily"]["confirmed"] == 3


def test_lag_leaves_recent_rows_for_next_cycle(tmp_path, mdb, capsys):
    """DB 시각 − lag 보다 최근 행은 이번 주기에 읽지 않는다(커밋 지연 틈) — 워터마크가 그 앞에 머물러 다음 주기(lag 0)에 읽힌다."""
    path, cfg, root = env(tmp_path, mdb)
    rid = qc_run(mdb)
    put(mdb, rid, 2, TAIL, ago=600)
    put(mdb, rid, 3, TAIL, ago=30)
    capsys.readouterr()
    assert loop(path, tmp_path, "--once", "--lag-sec", "300") == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["rows"]["rows"] == 1
    assert loop(path, tmp_path, "--once") == 0
    rec = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rec["rows"]["rows"] == 1 and rec["targets"] == 1


def test_duplicates_are_prevented_by_db_state_and_mark_retry_skip_rules(tmp_path, mdb, capsys):
    """같은 발화가 다른 라운드에서 또 잡혀도 다시 넣지 않는다(이미 failed) · 같은 문장의 열린 요청이 있으면 건너뛴다(qc_mark_retry 규칙 그대로)."""
    path, cfg, root = env(tmp_path, mdb)
    r1 = qc_run(mdb)
    put(mdb, r1, 2, TAIL, ago=200)
    assert loop(path, tmp_path, "--once", "--confirm") == 0
    r2 = qc_run(mdb, ev="w3gpu-3")
    put(mdb, r2, 2, TAIL, ago=100)                                    # 같은 발화 · 다른 라운드
    run(mdb, "UPDATE utterances SET text_id=%s WHERE utt_id=3", (utt(mdb, 2)["text_id"],))
    put(mdb, r2, 3, TAIL, ago=100)                                    # 2 와 같은 문장 — 2 의 재시도 요청이 열려 있다
    capsys.readouterr()
    assert loop(path, tmp_path, "--once", "--confirm") == 0
    rec = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rec["targets"] == 0 and failed_ids(mdb) == {2}
    assert rec["skipped"] == {"발화 상태 failed(합성 성공이 아님 — 이미 실패·재시도 중·계획 중)": 1,
                              "같은 문장의 재시도·채택 요청이 진행 중(requested·queued·accept_requested)": 1}
    assert len(rows(mdb, "SELECT 1 FROM utt_failures WHERE utt_id=2")) == 1


# ---------------------------------------------------------------- 상한


def test_per_cycle_cap_is_hard_and_defers_to_next_cycle(tmp_path, mdb, capsys):
    """주기 상한은 엄격하다: s1 배치에 3건 · s2 배치에 2건, 상한 4 → 첫 배치 3건만(qc_mark_retry --limit 4 는 5건을 낸다) · 나머지 2건은 미룸(상태 파일) →
    다음 주기(새 행 없음)에 먼저 계획해 확정."""
    path, cfg, root = env(tmp_path, mdb)
    rid = qc_run(mdb)
    for u in (2, 3, 4, 10, 11):
        put(mdb, rid, u, TAIL)
    capsys.readouterr()
    assert loop(path, tmp_path, "--once", "--confirm", "--max-per-cycle", "4") == 0
    rec = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rec["confirmed"] == 3 <= 4 and rec["deferred"] == 2 and failed_ids(mdb) == {2, 3, 4}
    assert sorted(state(tmp_path)["pending"]) == ["10", "11"]
    assert loop(path, tmp_path, "--once", "--confirm", "--max-per-cycle", "4") == 0
    rec = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rec["rows"] == {} and rec["pending_before"] == 2 and rec["confirmed"] == 2 and failed_ids(mdb) == {2, 3, 4, 10, 11}
    assert state(tmp_path)["pending"] == {} and ledger_ok(mdb) == []


def test_daily_cap_survives_restart_and_resets_next_day(tmp_path, mdb, capsys):
    """일일 상한 3: 첫 실행 3건 → 재시작해도 오늘 확정 수 3 이 남아 더 넣지 않는다(대상은 미룸) → 날짜가 바뀌면 다시 넣는다."""
    path, cfg, root = env(tmp_path, mdb)
    rid = qc_run(mdb)
    for u in (2, 3, 4):
        put(mdb, rid, u, TAIL, ago=200)
    assert loop(path, tmp_path, "--once", "--confirm", "--daily-cap", "3") == 0
    for u in (10, 11):
        put(mdb, rid, u, TAIL, ago=100)
    capsys.readouterr()
    assert loop(path, tmp_path, "--once", "--confirm", "--daily-cap", "3") == 0           # 새 프로세스
    rec = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rec["status"] == "cap0" and rec["confirmed"] == 0 and failed_ids(mdb) == {2, 3, 4}
    st = state(tmp_path)
    assert st["daily"]["confirmed"] == 3 and sorted(st["pending"]) == ["10", "11"]
    st["daily"]["date"] = "2000-01-01"
    (tmp_path / "st" / "state.json").write_text(json.dumps(st), encoding="utf-8")
    assert loop(path, tmp_path, "--once", "--confirm", "--daily-cap", "3") == 0
    assert failed_ids(mdb) == {2, 3, 4, 10, 11} and state(tmp_path)["daily"]["confirmed"] == 2


def test_spike_halts_notifies_and_keeps_targets_pending(tmp_path, mdb, monkeypatch, capsys):
    """급등: 새 측정 5행 중 3발화(60 %) > 기준 10 % → 확정하지 않고 HALT 마커 + Teams · 대상은 미룸. 마커가 있으면 다시 시작하지 않는다(exit 4) ·
    사람이 지우고 --drop-pending 이면 미룸을 버리고(감사 기록) 시작. 대조군: 같은 행에 최소 행 수가 크면 급등으로 보지 않는다."""
    path, cfg, root = env(tmp_path, mdb)
    sent = []
    monkeypatch.setattr(L.notify, "send_teams", lambda env_file, title, lines, **kw: (sent.append((title, lines)), (True, "HTTP 200"))[1])
    rid = qc_run(mdb)
    for u, c in ((2, TAIL), (3, TAIL), (4, TRUE_REP), (12, CLEAN), (13, CLEAN)):
        put(mdb, rid, u, c)
    db0 = every_print(mdb)
    argv = ["--once", "--confirm", "--spike-rate", "0.1"]
    assert L.main(["--config", str(path), "--env-file", "none", "--read-prefix", "SSGT_", "--state-dir", str(tmp_path / "st"), "--lag-sec", "0",
                   "--start-at", "2000-01-01 00:00:00", "--spike-min-rows", "5", *argv]) == 5
    assert every_print(mdb) == db0
    halt = json.loads((tmp_path / "st" / "HALT").read_text(encoding="utf-8"))
    assert "불량 비율 급등" in halt["reason"] and halt["measured"] == 5
    assert any("자동 정지" in t for t, _ in sent) and any("불량 비율 급등" in ln for _, lines in sent for ln in lines)
    assert sorted(state(tmp_path)["pending"]) == ["2", "3", "4"]
    assert loop(path, tmp_path, "--once", "--confirm") == 4                                # 마커 — 시작 안 함
    (tmp_path / "st" / "HALT").unlink()
    assert loop(path, tmp_path, "--once", "--confirm", "--drop-pending") == 0
    assert events(tmp_path, "drop_pending")[0]["n"] == 3 and failed_ids(mdb) == set()
    # 대조군: 최소 행 수 미만이면 같은 비율이라도 확정한다
    rid2 = qc_run(mdb, ev="w3gpu-3")
    put(mdb, rid2, 2, TAIL, ago=5)
    assert loop(path, tmp_path, "--once", "--confirm", "--spike-rate", "0.1") == 0 and failed_ids(mdb) == {2}


def test_max_pending_overflow_halts(tmp_path, mdb):
    """미룸이 상한을 넘으면 HALT(일일 상한에 막혀 쌓이기만 할 때)."""
    path, cfg, root = env(tmp_path, mdb)
    rid = qc_run(mdb)
    for u in (2, 3, 10):
        put(mdb, rid, u, TAIL)
    assert loop(path, tmp_path, "--once", "--confirm", "--max-per-cycle", "1", "--max-pending", "1") == 5
    assert "미룸" in json.loads((tmp_path / "st" / "HALT").read_text(encoding="utf-8"))["reason"]


# ---------------------------------------------------------------- 정지·실패


def test_stop_marker_before_start_before_confirm_and_while_waiting(tmp_path, mdb, monkeypatch):
    """STOP: ① 시작 전에 있으면 시작 안 함(exit 4, DB 를 읽지 않는다) ② 계획 뒤·확정 직전에 생기면 쓰지 않는다 ③ 대기 중에 생기면 1초 단위로 깬다(긴 간격도 즉시)."""
    path, cfg, root = env(tmp_path, mdb)
    rid = qc_run(mdb)
    put(mdb, rid, 2, TAIL)
    stop = tmp_path / "st" / "STOP"
    stop.parent.mkdir(parents=True)
    stop.touch()
    spy = SqlSpy(monkeypatch)
    assert loop(path, tmp_path, "--once", "--confirm") == 4 and spy.stmts == []
    stop.unlink()
    orig = qm.plan_from_flagged

    def plan_then_stop(*a, **k):
        out = orig(*a, **k)
        stop.touch()
        return out

    monkeypatch.setattr(L.qm, "plan_from_flagged", plan_then_stop)
    db0 = every_print(mdb)
    assert loop(path, tmp_path, "--max-cycles", "3", "--confirm") == 0
    assert every_print(mdb) == db0 and events(tmp_path, "cycle")[-1]["status"] == "stopped"
    assert sorted(state(tmp_path)["pending"]) == ["2"] and events(tmp_path, "stopped")
    monkeypatch.setattr(L.qm, "plan_from_flagged", orig)
    stop.unlink()
    naps = []

    def sleep(s):
        naps.append(s)
        stop.touch()

    assert loop(path, tmp_path, "--max-cycles", "5", "--interval-sec", "3600", "--confirm", sleep=sleep) == 0
    assert naps == [1.0] and failed_ids(mdb) == {2} and len(events(tmp_path, "cycle")) == 2


def test_consecutive_failures_halt_and_count_across_restarts(tmp_path, mdb, monkeypatch):
    """읽기 실패가 연속 3번이면 HALT — 두 번 실패한 뒤 재시작해도 이어 센다(크래시 루프 방지). 성공하면 0 으로."""
    path, cfg, root = env(tmp_path, mdb)
    from lib.errors import DBUnavailable

    def boom(rdb):
        raise DBUnavailable("시험: DB 없음")

    orig = L.qc_sampler.load_ref_texts
    monkeypatch.setattr(L.qc_sampler, "load_ref_texts", boom)
    assert loop(path, tmp_path, "--max-cycles", "2", "--confirm") == 0
    assert state(tmp_path)["consecutive_failures"] == 2 and not (tmp_path / "st" / "HALT").exists()
    assert loop(path, tmp_path, "--max-cycles", "2", "--confirm") == 5
    assert "연속 실패 3번" in json.loads((tmp_path / "st" / "HALT").read_text(encoding="utf-8"))["reason"]
    (tmp_path / "st" / "HALT").unlink()
    monkeypatch.setattr(L.qc_sampler, "load_ref_texts", orig)
    assert loop(path, tmp_path, "--once", "--confirm") == 0 and state(tmp_path)["consecutive_failures"] == 0


def test_ledger_mismatch_halts_immediately(tmp_path, mdb, monkeypatch):
    """확정이 exit 5 + 원장 어긋남이면 첫 번째에 바로 HALT(실패 횟수와 무관 — QMR-05). 어긋남 없는 exit 5(적용 중단)는 실패 1회 · 대상은 미룸."""
    path, cfg, root = env(tmp_path, mdb)
    rid = qc_run(mdb)
    put(mdb, rid, 2, TAIL)
    monkeypatch.setattr(L.qm, "confirm", lambda *a, **k: (qm.EXIT_FAILED, {"chunks_done": 0, "db": Counter(), "aborted": "시험: 배치가 바뀜"}))
    assert loop(path, tmp_path, "--once", "--confirm") == 0
    assert state(tmp_path)["consecutive_failures"] == 1 and sorted(state(tmp_path)["pending"]) == ["2"]
    monkeypatch.setattr(L.qm, "confirm", lambda *a, **k: (qm.EXIT_FAILED, {"chunks_done": 1, "db": Counter(utterances=1), "ledger_mismatches": ["시험 키"]}))
    assert loop(path, tmp_path, "--once", "--confirm", "--max-fails", "9") == 5
    h = json.loads((tmp_path / "st" / "HALT").read_text(encoding="utf-8"))
    assert "원장 대조 어긋남" in h["reason"] and h["ledger_mismatches"] == ["시험 키"] and state(tmp_path)["daily"]["confirmed"] == 1
    assert events(tmp_path, "cycle")[-1]["attempted_utt_ids"] == [2]           # 일부라도 커밋된 확정은 감사 기록에 남는다


def test_lock_held_elsewhere_is_busy_not_failure(tmp_path, mdb):
    """다른 mark_bad_audio·qc_mark_retry 가 잠금을 쥐면 그 주기는 확정하지 않고(미룸) 실패로 세지 않는다 → 잠금이 풀린 다음 주기에 확정."""
    path, cfg, root = env(tmp_path, mdb)
    rid = qc_run(mdb)
    put(mdb, rid, 2, TAIL)
    other = Db(mdb.creds, 1, 5)
    assert other.advisory_lock(qm.LOCK.format(infra=INFRA))
    try:
        assert loop(path, tmp_path, "--once", "--confirm") == 0
    finally:
        other.close()
    st = state(tmp_path)
    assert events(tmp_path, "cycle")[-1]["status"] == "busy" and st["consecutive_failures"] == 0 and list(st["pending"]) == ["2"] and failed_ids(mdb) == set()
    assert loop(path, tmp_path, "--once", "--confirm") == 0 and failed_ids(mdb) == {2}


def test_busy_does_not_reset_consecutive_failures(tmp_path, mdb, monkeypatch):
    """실패 → 잠금 대기(busy) → 실패 → 실패(--max-fails 3) 이면 HALT — busy 는 연속 실패 수를 0 으로 되돌리지 않는다(QRL-03 · 변이 M22)."""
    path, cfg, root = env(tmp_path, mdb)
    from lib.errors import DBUnavailable
    rid = qc_run(mdb)
    put(mdb, rid, 2, TAIL)

    def boom(rdb):
        raise DBUnavailable("시험: DB 없음")

    orig = L.qc_sampler.load_ref_texts
    monkeypatch.setattr(L.qc_sampler, "load_ref_texts", boom)
    assert loop(path, tmp_path, "--once", "--confirm", "--max-fails", "3") == 0 and state(tmp_path)["consecutive_failures"] == 1
    monkeypatch.setattr(L.qc_sampler, "load_ref_texts", orig)
    other = Db(mdb.creds, 1, 5)
    assert other.advisory_lock(qm.LOCK.format(infra=INFRA))
    try:
        assert loop(path, tmp_path, "--once", "--confirm", "--max-fails", "3") == 0
    finally:
        other.close()
    assert events(tmp_path, "cycle")[-1]["status"] == "busy" and state(tmp_path)["consecutive_failures"] == 1
    monkeypatch.setattr(L.qc_sampler, "load_ref_texts", boom)
    assert loop(path, tmp_path, "--max-cycles", "2", "--confirm", "--max-fails", "3") == 5
    assert "연속 실패 3번" in json.loads((tmp_path / "st" / "HALT").read_text(encoding="utf-8"))["reason"] and failed_ids(mdb) == set()


def test_term_during_cycle_starts_no_new_confirm(tmp_path, mdb, monkeypatch):
    """TERM(scancel·--time 만료)이 계획 뒤 확정 직전에 오면 STOP 과 같은 길로 새 확정을 시작하지 않는다(QRL-01) — 대상은 미룸 · 다음 주기 없이 exit 0."""
    path, cfg, root = env(tmp_path, mdb)
    rid = qc_run(mdb)
    put(mdb, rid, 2, TAIL)
    orig = qm.plan_from_flagged
    calls = []

    def plan_then_term(*a, **k):
        out = orig(*a, **k)
        signal.raise_signal(signal.SIGTERM)          # main 이 건 on_term 이 받는다(실제 신호 경로)
        return out

    monkeypatch.setattr(L.qm, "plan_from_flagged", plan_then_term)
    monkeypatch.setattr(L.qm, "confirm", lambda *a, **k: calls.append(1) or (qm.EXIT_OK, {"db": Counter()}))
    old = signal.getsignal(signal.SIGTERM)
    db0 = every_print(mdb)
    try:
        assert loop(path, tmp_path, "--max-cycles", "3", "--confirm") == 0
    finally:
        signal.signal(signal.SIGTERM, old)
    assert calls == [] and every_print(mdb) == db0 and not (tmp_path / "st" / "STOP").exists()
    assert [e["status"] for e in events(tmp_path, "cycle")] == ["stopped"] and events(tmp_path, "stopped")[-1]["why"] == "TERM"
    assert sorted(state(tmp_path)["pending"]) == ["2"]


def test_unexpected_error_halts_notifies_and_keeps_state(tmp_path, mdb, monkeypatch):
    """주기 중 예상 밖 예외 → HALT 마커 + Teams(예외 종류만 — 문면은 싣지 않는다) + exit 5. 주기 도중 바뀐 상태(워터마크)는 버려 읽은 행을 잃지 않는다 →
    사람이 마커를 지우고 고치면 같은 행을 다시 읽어 확정한다(QRL-02)."""
    path, cfg, root = env(tmp_path, mdb)
    sent = []
    monkeypatch.setattr(L.notify, "send_teams", lambda env_file, title, lines, **kw: (sent.append((title, lines)), (True, "HTTP 200"))[1])
    rid = qc_run(mdb)
    put(mdb, rid, 2, TAIL)
    orig = L.plan_and_apply

    def boom(*a, **k):
        raise TypeError("시험: pw=hunter2")

    monkeypatch.setattr(L, "plan_and_apply", boom)
    db0 = every_print(mdb)
    assert L.main(["--config", str(path), "--env-file", "none", "--read-prefix", "SSGT_", "--state-dir", str(tmp_path / "st"), "--lag-sec", "0",
                   "--start-at", "2000-01-01 00:00:00", "--spike-min-rows", "100000", "--max-cycles", "3", "--confirm"], sleep=lambda s: None) == 5
    assert every_print(mdb) == db0
    halt = json.loads((tmp_path / "st" / "HALT").read_text(encoding="utf-8"))
    assert "예상 밖 오류 TypeError" in halt["reason"] and "hunter2" not in json.dumps(halt, ensure_ascii=False)
    assert any("자동 정지" in t for t, _ in sent) and not any("hunter2" in ln for _, lines in sent for ln in lines)
    assert events(tmp_path, "halt") and state(tmp_path)["runs"] == {} and state(tmp_path)["pending"] == {}
    (tmp_path / "st" / "HALT").unlink()
    monkeypatch.setattr(L, "plan_and_apply", orig)
    assert loop(path, tmp_path, "--once", "--confirm") == 0 and failed_ids(mdb) == {2}


def test_selfcheck_mismatch_halts_and_keeps_watermark(tmp_path, mdb):
    """저장 판으로 다시 잰 플래그가 저장값과 다르면(지표 코드·글이 저장 당시와 다름) HALT · 아무것도 바꾸지 않고 워터마크를 넘기지 않는다 → 고치고 마커를 지우면 같은 행을 읽는다."""
    path, cfg, root = env(tmp_path, mdb)
    rid = qc_run(mdb)
    put(mdb, rid, 2, TAIL, override={"tail_flag": 0})
    db0 = every_print(mdb)
    assert loop(path, tmp_path, "--once", "--confirm") == 5
    h = json.loads((tmp_path / "st" / "HALT").read_text(encoding="utf-8"))
    assert "자기 검사 불일치 1행" in h["reason"] and h["examples"] == [{"run_id": rid, "utt_id": 2, "items": ["tail"]}]
    assert every_print(mdb) == db0 and state(tmp_path)["runs"] == {}
    run(mdb, "UPDATE qc_samples SET tail_flag=1 WHERE run_id=%s AND utt_id=2", (rid,))
    (tmp_path / "st" / "HALT").unlink()
    assert loop(path, tmp_path, "--once", "--confirm") == 0 and failed_ids(mdb) == {2}


def test_refuses_mismatched_accounts_and_second_loop(tmp_path, mdb, monkeypatch):
    """읽기 계정과 쓰기 계정이 다른 DB 를 가리키면 시작 안 함(exit 4) · 같은 모드 루프가 이미 돌면(잠금) exit 4 · dry-run 은 따로 돈다. 인자 오류는 exit 2."""
    path, cfg, root = env(tmp_path, mdb)
    for k in ("HOST", "PORT", "USER", "PASSWORD"):
        monkeypatch.setenv(f"RO2_{k}", __import__("os").environ[f"SSGT_{k}"])
    monkeypatch.setenv("RO2_NAME", "other_db")
    assert L.main(["--config", str(path), "--env-file", "none", "--read-prefix", "RO2_", "--state-dir", str(tmp_path / "st"), "--once", "--confirm", "--no-notify"]) == 4
    held = L.hold_lock(tmp_path / "st" / "loop.lock")
    try:
        assert loop(path, tmp_path, "--once", "--confirm") == 4
        assert loop(path, tmp_path, "--once") == 0                         # dry-run 잠금은 다르다
    finally:
        held.close()
    for bad in (["--backfill"], ["--run-id", "1"], ["--spike-rate", "0"], ["--max-per-cycle", "0"], ["--start-at", "어제"],
                ["--backfill", "--eval-version", "a", "b"]):
        assert loop(path, tmp_path, *bad) == 2, bad
    with pytest.raises(SystemExit):                                         # 서로 배타(argparse)
        loop(path, tmp_path, "--once", "--backfill", "--run-id", "1")
    (tmp_path / "st" / "state.json").write_text("{깨짐", encoding="utf-8")
    assert loop(path, tmp_path, "--once", "--confirm") == 2                # 깨진 상태 파일로 조용히 새로 시작하지 않는다


# ---------------------------------------------------------------- 사슬·라운드 은퇴


def test_max_repeats_chain_still_closes(tmp_path, mdb):
    """루프가 넣은 재시도가 또 끝 잘림으로 측정되기를 반복하면 원래 1 + 재시도 2 = 3번째에 planner 가 「반복 실패」로 닫는다(max_repeats 규칙 그대로)."""
    path, cfg, root = env(tmp_path, mdb)
    rid = qc_run(mdb)
    cur, ago = 2, 300
    for _ in range(2):
        put(mdb, rid, cur, TAIL, ago=ago)
        assert loop(path, tmp_path, "--once", "--confirm") == 0
        assert planner_of(cfg, mdb).tick().retry_batches == 1
        assert make_worker(cfg, mdb).run(once=True) == 0
        prev, cur, ago = cur, frow(mdb, cur)["retry_utt_id"], ago - 100
        assert utt(mdb, cur)["status"] == "synthesized"
    put(mdb, rid, cur, TAIL, ago=ago)
    assert loop(path, tmp_path, "--once", "--confirm") == 0
    assert events(tmp_path, "cycle")[-1]["will_close"] == 1 and frow(mdb, prev)["retry_state"] == "failed_again"
    rep = planner_of(cfg, mdb).tick()
    assert (rep.retry_batches, rep.retry_refused) == (0, 1)
    f = frow(mdb, cur)
    assert f["retry_state"] == "failed_again" and f["error"].startswith("재시도 불가: 반복 실패(truncated_audio) | 원래: truncated audio: qc tail (run ")
    assert ledger_ok(mdb) == []


def test_done_round_is_retired_after_count_check_or_reswept_once(tmp_path, mdb, capsys):
    """done 라운드를 다 읽으면 행 수(시작 뒤) 대조 — 같으면 그만 읽는다. 다르면(늦게 보인 행) 시작 지점부터 한 번 다시 읽어 그 행을 잡고 은퇴."""
    path, cfg, root = env(tmp_path, mdb)
    rid = qc_run(mdb, status="done", finished_ago=10)
    put(mdb, rid, 2, TAIL, ago=100)
    assert loop(path, tmp_path, "--once") == 0
    assert state(tmp_path, False)["runs"][str(rid)]["retired"] is True and events(tmp_path, "run_retired", False)[0]["rows_db"] == 1
    rid2 = qc_run(mdb, status="done", finished_ago=10, ev="w3gpu-3")
    put(mdb, rid2, 3, TAIL, ago=100)
    put(mdb, rid2, 4, TRUE_REP, ago=100)
    # 늦게 보인 행 흉내: 워터마크를 이미 4 다음으로 옮겨 두고 읽은 수를 1 로
    st = state(tmp_path, False)
    t = rows(mdb, "SELECT DATE_FORMAT(measured_at, '%%Y-%%m-%%d %%H:%%i:%%s') AS t FROM qc_samples WHERE run_id=%s AND utt_id=4", (rid2,))[0]["t"]
    st["runs"][str(rid2)] = {"wm": [t, 4], "rows": 1, "retired": False, "swept": False}
    (tmp_path / "st" / "state.dryrun.json").write_text(json.dumps(st), encoding="utf-8")
    capsys.readouterr()
    assert loop(path, tmp_path, "--once") == 0
    assert events(tmp_path, "run_resweep", False)[0]["rows_db"] == 2 and state(tmp_path, False)["runs"][str(rid2)]["swept"] is True
    assert loop(path, tmp_path, "--once") == 0
    rec = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rec["targets"] == 2 and state(tmp_path, False)["runs"][str(rid2)]["retired"] is True


def test_eval_version_and_min_run_id_filters(tmp_path, mdb, capsys):
    """--eval-version · --min-run-id 로 읽을 라운드를 고른다(planned 라운드는 읽지 않는다)."""
    path, cfg, root = env(tmp_path, mdb)
    r1, r2, r3 = qc_run(mdb, ev="a"), qc_run(mdb, ev="b"), qc_run(mdb, status="planned", ev="a")
    put(mdb, r1, 2, TAIL)
    put(mdb, r2, 10, TAIL)
    put(mdb, r3, 11, TAIL)
    capsys.readouterr()
    assert loop(path, tmp_path, "--once", "--eval-version", "a") == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["rows"]["rows"] == 1
    (tmp_path / "st" / "state.dryrun.json").unlink()
    assert loop(path, tmp_path, "--once", "--min-run-id", str(r2)) == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["rows"]["rows"] == 1


# ---------------------------------------------------------------- backfill


def test_backfill_reads_all_rows_caps_and_continues(tmp_path, mdb, capsys):
    """backfill: 고른 라운드의 **모든** 행(시작 전 행 포함 · done·running 무관)을 v2 로 — 오탐 제외 · dry-run 무변화 · 상한 2 로 확정하면 나머지는 「다시 실행」 →
    다시 실행하면 이어서(확정된 발화는 건너뜀). 정지 마커가 있으면 확정 거부(exit 4)."""
    path, cfg, root = env(tmp_path, mdb)
    r1, r2 = qc_run(mdb, status="done", ev="w3gpu-1"), qc_run(mdb)
    put(mdb, r1, 2, TAIL, ago=100000)
    put(mdb, r1, 3, FP_REP, ago=100000)
    put(mdb, r1, 4, FP_REP3, ago=100000)
    put(mdb, r2, 10, TRUE_REP, ago=50000)
    put(mdb, r2, 11, TAIL, ago=50000)
    db0 = every_print(mdb)
    capsys.readouterr()
    bf = ["--config", str(path), "--env-file", "none", "--read-prefix", "SSGT_", "--state-dir", str(tmp_path / "st"), "--backfill", "--run-id", str(r1), str(r2)]
    assert L.main([*bf, "--json"]) == 0
    rec = json.loads(capsys.readouterr().out)
    assert rec["mode"] == "DRY-RUN" and rec["targets"] == 3 and rec["flagged"] == 3 and every_print(mdb) == db0
    assert L.main(bf) == 0 and "→ 실제로 처리하려면 같은 명령에 --confirm" in capsys.readouterr().out
    (tmp_path / "st").mkdir(exist_ok=True)
    (tmp_path / "st" / "STOP").touch()
    assert L.main([*bf, "--confirm"]) == 4 and every_print(mdb) == db0
    (tmp_path / "st" / "STOP").unlink()
    assert "정지 마커가 있어 확정하지 않았다" in capsys.readouterr().out
    assert L.main([*bf, "--confirm", "--max-per-cycle", "2", "--json"]) == 0
    rec = json.loads(capsys.readouterr().out)
    assert rec["confirmed"] == 1 and rec["deferred"] == 2 and failed_ids(mdb) == {2}          # s1 배치 1건(2) + s2 배치 2건(10·11) = 3 > 2 → s2 배치는 다음 실행
    assert L.main([*bf, "--confirm", "--max-per-cycle", "2"]) == 0
    out = capsys.readouterr().out
    assert failed_ids(mdb) == {2, 10, 11} and "발화 상태 failed" in out
    assert all(frow(mdb, u)["error"].endswith("· v2 backfill") for u in (2, 10, 11)) and ledger_ok(mdb) == []
    assert [e["status"] for e in events(tmp_path, "backfill")] == ["marker", "confirmed", "confirmed"]


def test_backfill_errors(tmp_path, mdb, capsys):
    """backfill: 없는 라운드 exit 2 · 자기 검사 불일치 exit 5(아무것도 안 함) · qc 표가 없으면 exit 4 · DB 불가 exit 3."""
    path, cfg, root = env(tmp_path, mdb)
    bf = ["--config", str(path), "--env-file", "none", "--read-prefix", "SSGT_", "--state-dir", str(tmp_path / "st"), "--backfill"]
    assert L.main([*bf, "--run-id", "999"]) == 2
    rid = qc_run(mdb)
    put(mdb, rid, 2, TAIL, override={"tail_flag": 0})
    assert L.main([*bf, "--eval-version", "w3gpu-2", "--confirm"]) == 5 and failed_ids(mdb) == set()
    assert "자기 검사 불일치 1행" in capsys.readouterr().out
    from lib.errors import DBUnavailable

    def boom(*a, **k):
        raise DBUnavailable("시험")

    orig = L.make_readonly_db
    L.make_readonly_db = boom
    try:
        assert L.main([*bf, "--run-id", str(rid)]) == 3
    finally:
        L.make_readonly_db = orig
    run(mdb, "RENAME TABLE qc_runs TO qc_runs_x")
    try:
        assert L.main([*bf, "--run-id", str(rid)]) == 4
    finally:
        run(mdb, "RENAME TABLE qc_runs_x TO qc_runs")


# ---------------------------------------------------------------- 알림·sbatch


def test_teams_one_line_per_cycle(tmp_path, mdb, monkeypatch):
    """`--notify-every-cycle`(구버전 동작)이면 주기마다 Teams 한 줄(새 측정 · 새 불량 · 결과 · 미룸 · 오늘/상한). NOTIFY_TEAMS=0 이면 보내지 않고 기록만."""
    path, cfg, root = env(tmp_path, mdb)
    sent = []
    monkeypatch.setattr(L.notify, "send_teams", lambda env_file, title, lines, **kw: (sent.append((title, lines)), (True, "HTTP 200"))[1])
    rid = qc_run(mdb)
    put(mdb, rid, 2, TAIL)
    base = ["--config", str(path), "--env-file", "none", "--read-prefix", "SSGT_", "--state-dir", str(tmp_path / "st"), "--lag-sec", "0",
            "--start-at", "2000-01-01 00:00:00", "--interval-sec", "0", "--max-cycles", "2", "--confirm", "--daily-cap", "50", "--notify-every-cycle"]
    assert L.main(base, sleep=lambda s: None) == 0
    assert [t for t, _ in sent] == ["qc 재시도 루프 [CONFIRM]"] * 2
    line = sent[0][1][0]
    assert "새 측정 1행" in line and "새 불량 1(tail 1" in line and "→ 재시도 1" in line and "오늘 1/50" in line and len(sent[0][1]) == 1
    assert "대상 0" in sent[1][1][0]
    monkeypatch.setenv("NOTIFY_TEAMS", "0")
    sent.clear()
    assert L.main(base, sleep=lambda s: None) == 0 and sent == []
    assert any(e["why"].startswith("꺼짐") for e in events(tmp_path, "notify"))


# ---- QRL-06: 정상 주기 알림 축소(DB 없이 도는 단위 시험 — Loop 만 만들고 send_teams 는 가짜)


def bare_loop(tmp_path, monkeypatch, st: dict | None = None, **kw) -> tuple[L.Loop, list]:
    """DB·설정 없이 알림 경로만 시험하는 Loop(감사 기록은 tmp_path/st). 실제 Teams 전송 함수는 가짜로 바꾼다. 반환 (loop, 보낸 (title, lines) 목록)."""
    sent: list = []
    monkeypatch.setattr(L.notify, "send_teams", lambda env_file, title, lines, **k: (sent.append((title, lines)), (True, "HTTP 200"))[1])
    lp = L.Loop.__new__(L.Loop)
    lp.files, lp.lim, lp.mode, lp.env_file = L.Files(tmp_path / "st", True), L.Limits(), "CONFIRM", None
    lp.notify_on, lp.notify_min_targets, lp.notify_every_cycle = kw.get("notify_on", True), kw.get("min_targets", 50), kw.get("every", False)
    lp.state = st if st is not None else {"mode": "CONFIRM"}
    return lp, sent


def cyc(now: str = "2026-11-05 10:00:00", **kw) -> dict:
    """주기 기록(rec) 한 건 — 기본은 정상(확정 1건)."""
    rec = {"now": now, "rows": {"rows": 100}, "new_flagged": 1, "by_kind": {"tail": 1}, "rate": 0.01, "pending_before": 0, "status": "confirmed", "cap": 500,
           "targets": 1, "confirmed": 1, "deferred": 0, "pending": 0, "skipped": {}, "will_close": 0, "blockers": [], "error": None, "daily": {"confirmed": 1}}
    return {**rec, **kw}


def notify_events(tmp_path) -> list[dict]:
    """감사 기록의 notify 이벤트."""
    return events(tmp_path, "notify")


@pytest.mark.parametrize("rec", [cyc(), cyc(status="empty", confirmed=0, targets=0, new_flagged=0, by_kind={}),
                                 cyc(status="dry-run", confirmed=0, targets=49), cyc(confirmed=49, targets=49)])
def test_routine_cycle_is_not_sent_but_recorded(tmp_path, monkeypatch, rec):
    """정상 주기(확정·대상 0·dry-run, 50 건 미만, 오류·거부 사유 없음)는 보내지 않고 notify 이벤트에 sent=False·「정상 — 생략」과 본문을 남긴다."""
    lp, sent = bare_loop(tmp_path, monkeypatch)
    lp.notify_cycle(rec)
    assert sent == []
    ev = notify_events(tmp_path)
    assert len(ev) == 1 and ev[0]["sent"] is False and ev[0]["why"] == "정상 — 생략" and "새 측정 100행" in ev[0]["lines"][0]


@pytest.mark.parametrize("rec", [cyc(status=s, confirmed=0, targets=0) for s in ("cap0", "busy", "stopped", "blocked", "failed", "ledger", "spike")]
                         + [cyc(confirmed=50, targets=50), cyc(confirmed=0, status="dry-run", targets=50), cyc(confirmed=500, targets=500),
                            cyc(error="DBUnavailable: x"), cyc(status="empty", confirmed=0, targets=0, blockers=["보관 위치에 이미 파일이 있음"])])
def test_notable_cycle_is_sent(tmp_path, monkeypatch, rec):
    """정상이 아닌 주기(그 밖의 상태 · 오류 · 거부 사유) 또는 확정(예정) ≥ 50 은 그대로 한 줄 보낸다."""
    lp, sent = bare_loop(tmp_path, monkeypatch)
    lp.notify_cycle(rec)
    assert [t for t, _ in sent] == ["qc 재시도 루프 [CONFIRM]"] and len(sent[0][1]) == 1
    assert [e["sent"] for e in notify_events(tmp_path)] == [True]


def test_notify_min_targets_is_configurable_and_boundary(tmp_path, monkeypatch):
    """기준은 `--notify-min-targets`(경계 포함): 기준 값이면 보내고 하나 모자라면 생략."""
    lp, sent = bare_loop(tmp_path, monkeypatch, min_targets=3)
    lp.notify_cycle(cyc(confirmed=2, targets=2))
    assert sent == []
    lp.notify_cycle(cyc(confirmed=3, targets=3))
    assert len(sent) == 1


def test_notify_every_cycle_restores_old_behavior(tmp_path, monkeypatch):
    """`--notify-every-cycle` 이면 정상 주기도 매번 한 줄(구버전 동작)."""
    lp, sent = bare_loop(tmp_path, monkeypatch, every=True)
    lp.notify_cycle(cyc())
    lp.notify_cycle(cyc(status="empty", confirmed=0, targets=0))
    assert len(sent) == 2 and [e["sent"] for e in notify_events(tmp_path)] == [True, True]


def test_daily_summary_once_after_date_change_and_not_duplicated_on_restart(tmp_path, monkeypatch):
    """날짜가 바뀐 뒤 첫 주기에 어제 요약을 한 번(주기 수·읽은 행·새 불량·종류별·재시도 확정·최대 비율) — 같은 날 다음 주기·재시작(상태 파일 왕복)에도 다시 보내지 않고,
    다음 날에는 그 전날 것만 보낸다. 요약은 정상 주기 알림을 생략해도 나간다."""
    lp, sent = bare_loop(tmp_path, monkeypatch)
    lp.notify_cycle(cyc("2026-11-04 09:00:00", rows={"rows": 100}, new_flagged=2, by_kind={"tail": 1, "repeat": 1}, rate=0.02, confirmed=2, targets=2))
    lp.notify_cycle(cyc("2026-11-04 23:50:00", rows={"rows": 250}, new_flagged=1, by_kind={"tail": 1}, rate=0.004, confirmed=1, targets=1))
    assert sent == []                                                               # 같은 날 — 정상 주기도 요약도 없음
    lp.notify_cycle(cyc("2026-11-05 00:05:00"))
    assert len(sent) == 1 and sent[0][0] == "qc 재시도 루프 [CONFIRM] 일일 요약"
    line = sent[0][1][0]
    assert line.startswith("2026-11-04 요약") and "주기 2" in line and "읽은 행 350" in line and "새 불량 3(tail 2 · repeat 1)" in line
    assert "재시도 확정 3" in line and "최대 비율 2.000%" in line
    assert lp.state["summary_sent"] == "2026-11-04"
    lp.notify_cycle(cyc("2026-11-05 00:15:00"))
    assert len(sent) == 1
    again, sent2 = bare_loop(tmp_path, monkeypatch, st=json.loads(json.dumps(lp.state)))           # 재시작 = 저장된 상태로 새 Loop
    again.notify_cycle(cyc("2026-11-05 00:25:00"))
    assert sent2 == []
    again.notify_cycle(cyc("2026-11-06 00:05:00"))
    assert len(sent2) == 1 and sent2[0][1][0].startswith("2026-11-05 요약") and "주기 3" in sent2[0][1][0]
    assert [e["why"] for e in notify_events(tmp_path)].count("정상 — 생략") == 6


def test_daily_summary_dry_run_targets_and_missing_days(tmp_path, monkeypatch):
    """dry-run 은 예정 건수를 따로 적고, 주기가 없던 날(루프가 멈춘 날)은 요약하지 않으며, 보낸 날의 오래된 누적은 SUMMARY_KEEP 일만 남긴다."""
    lp, sent = bare_loop(tmp_path, monkeypatch)
    lp.mode = "DRY-RUN"
    lp.notify_cycle(cyc("2026-10-20 10:00:00", status="dry-run", confirmed=0, targets=7))
    lp.notify_cycle(cyc("2026-11-05 10:00:00", status="dry-run", confirmed=0, targets=1))      # 사이 날짜에는 주기가 없다
    assert len(sent) == 1 and "dry-run 예정 7" in sent[0][1][0] and "재시도 확정 0" in sent[0][1][0] and sent[0][0].startswith("qc 재시도 루프 [DRY-RUN]")
    lp2, sent2 = bare_loop(tmp_path, monkeypatch, st={"daily_summary": {f"2026-10-{d:02d}": {"cycles": 1, "rows": 0, "new_flagged": 0, "by_kind": {}, "confirmed": 0,
                                                                                         "dry_targets": 0, "max_rate": 0.0} for d in range(1, 16)}})
    lp2.daily_summary("2026-11-05")
    assert len(sent2) == 15 and sorted(lp2.state["daily_summary"]) == [f"2026-10-{d:02d}" for d in range(9, 16)]


def test_old_state_without_summary_keys_works(tmp_path, monkeypatch):
    """구버전 state(daily_summary·summary_sent 없음)로 시작해도 오류 없이 동작하고 첫 주기에는 요약을 보내지 않는다 — 키는 그때 생긴다."""
    old = {"mode": "CONFIRM", "start_at": "2000-01-01 00:00:00", "runs": {}, "pending": {}, "daily": {"date": "2026-11-05", "confirmed": 3}, "consecutive_failures": 0,
           "cycles": 12, "totals": {}}
    lp, sent = bare_loop(tmp_path, monkeypatch, st=old)
    lp.notify_cycle(cyc())
    assert sent == [] and list(lp.state["daily_summary"]) == ["2026-11-05"] and not lp.state.get("summary_sent")
    lp.notify_cycle(cyc("2026-11-06 00:05:00"))
    assert len(sent) == 1 and "주기 1" in sent[0][1][0]


def test_summary_when_notifications_off_is_marked_not_retried(tmp_path, monkeypatch):
    """알림이 꺼져 있으면(--no-notify) 요약도 보내지 않지만 한 번 시도한 것으로 표시해 주기마다 기록이 쌓이지 않는다."""
    lp, sent = bare_loop(tmp_path, monkeypatch, notify_on=False)
    lp.notify_cycle(cyc("2026-11-04 10:00:00"))
    lp.notify_cycle(cyc("2026-11-05 10:00:00"))
    lp.notify_cycle(cyc("2026-11-05 10:10:00"))
    assert sent == [] and lp.state["summary_sent"] == "2026-11-04"
    assert sum(1 for e in notify_events(tmp_path) if e["why"].startswith("꺼짐")) == 1


def test_confirm_mode_summary_has_no_dry_run_targets(tmp_path, monkeypatch):
    """확정 모드(status confirmed)의 주기는 targets 가 있어도 하루 요약의 「dry-run 예정」에 섞이지 않는다 — 그 칸은 dry-run 주기의 예정 건수만(QRN-03 · 뮤턴트 M06)."""
    lp, sent = bare_loop(tmp_path, monkeypatch)
    lp.notify_cycle(cyc("2026-11-04 09:00:00", confirmed=3, targets=3))
    lp.notify_cycle(cyc("2026-11-05 00:05:00"))
    assert len(sent) == 1 and "재시도 확정 3" in sent[0][1][0] and "dry-run 예정" not in sent[0][1][0]
    assert lp.state["daily_summary"]["2026-11-04"]["dry_targets"] == 0


def test_notify_min_targets_zero_is_a_config_error(tmp_path, monkeypatch):
    """`--notify-min-targets 0` 은 인자 오류 exit 2 — 기준 0 이면 모든 주기가 「대량」이 되어 알림 축소가 무력해진다(QRN-03 · 뮤턴트 M10). 설정 파일을 읽기 전에 거부한다:
    설정 읽기를 부르면 실패(AssertionError)하게 막아 두어, exit 2 가 설정 파일 부재가 아니라 이 인자 검사에서 나온 것임을 못박는다. 대조군: 1 은 그 검사를 지나 설정 읽기에 닿는다."""
    reached: list[str] = []

    def load(*a, **k):
        reached.append("load_config")
        raise L.ConfigError("config", "검사를 지나 설정 읽기에 닿았다")

    monkeypatch.setattr(L, "load_config", load)
    assert L.main(["--config", str(tmp_path / "none.yaml"), "--notify-min-targets", "0"], sleep=lambda s: None) == 2 and reached == []
    assert L.main(["--config", str(tmp_path / "none.yaml"), "--notify-min-targets", "1"], sleep=lambda s: None) == 2 and reached == ["load_config"]


def test_halt_and_stop_notices_unchanged(tmp_path, monkeypatch):
    """HALT 와 멈춤 알림은 이번 변경과 무관하게 항상 나간다(send 직통)."""
    lp, sent = bare_loop(tmp_path, monkeypatch)
    lp.save = lambda: None
    assert lp.halt("원인") == L.EXIT_HALTED
    assert [t for t, _ in sent] == ["qc 재시도 루프 자동 정지 [CONFIRM]"]
    lp.term = False
    (tmp_path / "st" / "STOP").write_text("", encoding="utf-8")
    assert lp.run(0, 1) == L.EXIT_OK
    assert sent[-1][0] == "qc 재시도 루프 멈춤 [CONFIRM]"


def test_main_routine_cycles_are_skipped_and_summary_sent_once_via_cli(tmp_path, mdb, monkeypatch):
    """진입점(main): 기본값에서 정상 주기 2 번은 보내지 않고(감사 기록 「정상 — 생략」), state 의 날짜를 어제로 돌린 뒤 다음 주기에 요약 한 번 · 그다음에는 없음.
    `--notify-min-targets 1` 이면 확정 1건 주기도 보낸다."""
    path, cfg, root = env(tmp_path, mdb)
    sent = []
    monkeypatch.setattr(L.notify, "send_teams", lambda env_file, title, lines, **kw: (sent.append((title, lines)), (True, "HTTP 200"))[1])
    rid = qc_run(mdb)
    put(mdb, rid, 2, TAIL)
    base = ["--config", str(path), "--env-file", "none", "--read-prefix", "SSGT_", "--state-dir", str(tmp_path / "st"), "--lag-sec", "0",
            "--start-at", "2000-01-01 00:00:00", "--interval-sec", "0", "--confirm", "--daily-cap", "50", "--once"]
    assert L.main(base, sleep=lambda s: None) == 0 and L.main(base, sleep=lambda s: None) == 0
    assert sent == [] and [e["why"] for e in notify_events(tmp_path)] == ["정상 — 생략"] * 2
    st = state(tmp_path)
    assert list(st["daily_summary"]) == [st["daily"]["date"]]
    st["daily_summary"] = {"2000-01-01": next(iter(st["daily_summary"].values()))}
    (tmp_path / "st" / "state.json").write_text(json.dumps(st), encoding="utf-8")
    assert L.main(base, sleep=lambda s: None) == 0
    assert len(sent) == 1 and sent[0][1][0].startswith("2000-01-01 요약") and "재시도 확정 1" in sent[0][1][0]
    assert L.main(base, sleep=lambda s: None) == 0 and len(sent) == 1
    put(mdb, rid, 3, TAIL)
    assert L.main([*base, "--notify-min-targets", "1"], sleep=lambda s: None) == 0
    assert len(sent) == 2 and "→ 재시도 1" in sent[1][1][0]


def test_notify_helper_never_exposes_url(tmp_path, monkeypatch):
    """lib.notify: 주소는 env 파일에서만 읽고, 실패 사유에 주소·예외 문면을 싣지 않는다(종류·HTTP 코드만) · 주소 없으면 보내지 않음 · 카드+text 두 형식."""
    url = "https://example.invalid/hook/SECRET-TOKEN-123"
    envf = tmp_path / ".env"
    envf.write_text(f"A=1\n{notify.URL_KEY}={url}\n", encoding="utf-8")
    got = []

    class Resp:
        status = 202

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def ok(req, timeout):
        got.append((req.full_url, json.loads(req.data), timeout))
        return Resp()

    monkeypatch.setattr(notify.urllib.request, "urlopen", ok)
    assert notify.send_teams(envf, "제목", ["줄 1"]) == (True, "HTTP 202")
    assert got[0][0] == url and got[0][1]["text"] == "**제목**\n\n줄 1" and got[0][1]["attachments"][0]["content"]["body"][1]["text"] == "줄 1"

    def bad(req, timeout):
        raise urllib.error.HTTPError(url, 403, f"forbidden {url}", {}, None)

    monkeypatch.setattr(notify.urllib.request, "urlopen", bad)
    naps = []
    sent, why = notify.send_teams(envf, "제목", ["줄"], sleep=naps.append)
    assert (sent, why) == (False, "HTTPError 403") and url not in why and naps == [2, 4]
    monkeypatch.setattr(notify.urllib.request, "urlopen", lambda req, timeout: (_ for _ in ()).throw(urllib.error.URLError(f"no route {url}")))
    assert notify.send_teams(envf, "t", [], tries=1) == (False, "URLError")
    assert notify.send_teams(tmp_path / "없음", "t", []) == (False, f"{notify.URL_KEY} 없음") and notify.send_teams(None, "t", [])[0] is False


def test_sbatch_is_cpu_only_dry_run_by_default_and_guards_confirm():
    """sbatch: GPU 를 잡지 않는다 · 기본 dry-run(CONFIRM=0 — 저장소 :ro) · CONFIRM=1 은 src/ 에 커밋 안 된 변경이 있으면 시작 안 함 · TERM → 컨테이너 정지 · 문법 검사."""
    sb = PROJECT / "slurm" / "qc_retry_loop.sbatch"
    text = sb.read_text(encoding="utf-8")
    assert subprocess.run(["bash", "-n", str(sb)], capture_output=True).returncode == 0
    assert "--gres" not in text and 'CONFIRM="${CONFIRM:-0}"' in text and "/data:/data:ro" in text
    assert "status --porcelain -- src" in text and "MODE=(--confirm)" in text and "trap stop TERM INT" in text and "--init" in text
    assert "python -u -m scripts.qc_retry_loop" in text and "--env-file \"$PROJECT/.env\"" in text


def test_sbatch_confirm_gate_fails_closed_when_git_cannot_answer(tmp_path):
    """CONFIRM=1 인데 git 이 src/ 상태를 답하지 못하면(저장소 아님 — git 없음·권한도 같은 길) docker 를 부르지 않고 exit 4. 대조군: ALLOW_DIRTY_SRC=1 은 경고 한 줄을 남기고 진행 ·
    CONFIRM=0(dry-run)은 검사 없이 진행 · 확정 때만 --confirm 과 쓰기 마운트."""
    sb = PROJECT / "slurm" / "qc_retry_loop.sbatch"
    fake = tmp_path / "bin"
    fake.mkdir()
    calls = tmp_path / "docker_calls"
    (fake / "docker").write_text(f'#!/bin/bash\necho "$@" >> {calls}\nexit 0\n', encoding="utf-8")
    (fake / "docker").chmod(0o755)
    proj = tmp_path / "proj"                                                  # git 저장소가 아니다
    proj.mkdir()
    env = {"PATH": f"{fake}:/usr/local/bin:/usr/bin:/bin", "PROJECT": str(proj), "HOME": str(tmp_path)}

    def go(**kw):
        return subprocess.run(["bash", str(sb)], env={**env, **kw}, capture_output=True, text=True, timeout=60)

    p = go(CONFIRM="1")
    assert p.returncode == 4 and "시작하지 않는다" in p.stdout and not calls.exists()
    p = go(CONFIRM="1", ALLOW_DIRTY_SRC="1")
    assert p.returncode == 0 and "ALLOW_DIRTY_SRC=1" in p.stdout
    run_args = [ln for ln in calls.read_text(encoding="utf-8").splitlines() if ln.startswith("run ")][-1]
    assert "--confirm" in run_args and "--memory=8g -v /data:/data -w " in run_args
    calls.unlink()
    p = go(CONFIRM="0")
    run_args = [ln for ln in calls.read_text(encoding="utf-8").splitlines() if ln.startswith("run ")][-1]
    assert p.returncode == 0 and "--confirm" not in run_args and f"--memory=8g -v /data:/data:ro -v {proj}/output/qc_eval/retry_loop:" in run_args


def test_error_text_note_is_appended_and_classifies(tmp_path):
    """Flagged.note 는 에러 본문 끝에 붙고(빈 값이면 종전 그대로) qc 표식·분류 머리는 유지된다."""
    f = qm.Flagged(1, "s", {"tail": 7}, {"tail": {"len_ratio": 0.5, "tail_missing_syl": 4, "repeat_unit": "", "n_tok": 9, "cer": 0.4}})
    base = qm.error_text("tail", f, ("tail",), 0)
    f.note = "v2 loop"
    assert qm.error_text("tail", f, ("tail",), 0) == base + " · v2 loop" and qm.QC_MARK_RE.search(base + " · v2 loop").group(3) == "7"


@pytest.mark.parametrize("cap,want", [(1, 0), (2, 2), (3, 3), (4, 3), (5, 5)])
def test_trim_to_cap_never_exceeds(tmp_path, mdb, cap, want):
    """trim_to_cap: 배치(s1: 3건 · s2: 2건 · 배치 id 순)를 넘치지 않게 담는다 — 넘치는 배치는 빼고 다음 배치를 본다(상한 2 면 s1 은 빠지고 s2 가 들어간다)."""
    path, cfg, root = env(tmp_path, mdb)
    cands = {u: qm.Flagged(u, utt(mdb, u)["speaker_id"], {"tail": 1}, {"tail": {"len_ratio": 0.5, "tail_missing_syl": 4, "repeat_unit": "", "n_tok": 9, "cer": 0.4}})
             for u in (2, 3, 4, 10, 11)}
    qp = L.make_plan(mdb.creds, cfg, cands, ("tail",), 2)
    deferred = L.trim_to_cap(qp, cap)
    n = len(qp.plan.targets)
    assert n == want <= cap and n + len(deferred) == 5 and qp.plan.limited == len(deferred)
    assert set(qp.qc_kind) == set(qp.archive) == {t.utt_id for t in qp.plan.targets}






def _ledger_lines(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def test_keep_file_loop_confirm_keeps_sound_and_journals(tmp_path, mdb):
    """--keep-file: 루프가 qc_mark_retry 의 keep-file 길로 확정한다 — 대상(2·4·5)은 failed·requested 로 같지만 소리를 옮기지도 지우지도 않는다(파일 집합 불변 ·
    _failed_audio 없음 · audio_path NULL) · 저널에 원래 경로(before_db)와 확인 줄(applied) · 시작 감사 기록에 keep_file · 원장 0.
    (재시도가 성공해도 옛 파일이 남는 것은 같은 길의 시험 test_qc_mark_retry::test_keep_file_mode_no_move 가 고정한다.)"""
    path, cfg, root = env(tmp_path, mdb)
    rid = qc_run(mdb)
    put_mix(mdb, rid)
    old = {u: utt(mdb, u)["filepath"] for u in (2, 4, 5)}
    fs0 = fs(root)
    ledger = tmp_path / "keep.jsonl"
    assert loop(path, tmp_path, "--once", "--confirm", "--keep-file", "--keep-ledger", str(ledger)) == 0
    assert failed_ids(mdb) == {2, 4, 5} and fs(root) == fs0 and not (root / "_failed_audio").exists()
    for u in (2, 4, 5):
        f = frow(mdb, u)
        assert f["retry_state"] == "requested" and f["audio_path"] is None and f["error"].endswith("· v2 loop") and (root / old[u]).is_file()
    lines = _ledger_lines(ledger)
    before = {ln["utt_id"]: ln["filepath"] for ln in lines if ln["phase"] == "before_db"}
    assert before == old and sorted(u for ln in lines if ln["phase"] == "applied" for u in ln["utt_ids"]) == [2, 4, 5]
    st = events(tmp_path, "start")[0]
    assert st["keep_file"] is True and st["keep_ledger"] == str(ledger)
    assert events(tmp_path, "cycle")[0]["status"] == "confirmed" and ledger_ok(mdb) == []


def test_keep_file_off_by_default_moves_like_before(tmp_path, mdb):
    """기본(--keep-file 없음): 종전처럼 _failed_audio 로 옮기고 audio_path 를 적는다 · 저널 없음 · 시작 감사 기록 keep_file False."""
    path, cfg, root = env(tmp_path, mdb)
    rid = qc_run(mdb)
    put(mdb, rid, 2, TAIL)
    assert loop(path, tmp_path, "--once", "--confirm") == 0
    f = frow(mdb, 2)
    assert f["audio_path"] and (root / f["audio_path"]).is_file()
    st = events(tmp_path, "start")[0]
    assert st["keep_file"] is False and st["keep_ledger"] is None


def test_keep_file_backfill_and_default_ledger_and_cli_errors(tmp_path, mdb, monkeypatch):
    """backfill 도 --keep-file 을 따른다(파일 무접촉) · 저널을 안 주면 qc_mark_retry 와 같은 기본 저널 · --keep-ledger 만 주면 exit 2 · 루프 --kinds 에 bad_cer 도 exit 2."""
    path, cfg, root = env(tmp_path, mdb)
    r1 = qc_run(mdb, status="done", ev="w3gpu-1")
    put(mdb, r1, 2, TAIL, ago=100000)
    put(mdb, r1, 10, TRUE_REP, ago=100000)
    default = tmp_path / "default_keep.jsonl"
    monkeypatch.setattr(L.qm, "default_keep_ledger", lambda: default)
    fs0 = fs(root)
    bf = ["--config", str(path), "--env-file", "none", "--read-prefix", "SSGT_", "--state-dir", str(tmp_path / "st"), "--backfill", "--run-id", str(r1)]
    assert L.main([*bf, "--confirm", "--keep-file", "--json"]) == 0
    assert failed_ids(mdb) == {2, 10} and fs(root) == fs0 and all(frow(mdb, u)["audio_path"] is None for u in (2, 10))
    assert {ln["utt_id"] for ln in _ledger_lines(default) if ln["phase"] == "before_db"} == {2, 10}
    assert loop(path, tmp_path, "--once", "--keep-ledger", str(tmp_path / "x.jsonl")) == 2
    assert loop(path, tmp_path, "--once", "--kinds", "tail,bad_cer") == 2
    assert loop(path, tmp_path, "--once", "--kinds", "empty") == 2
