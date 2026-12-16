"""품질 자동 순환 러너(`scripts.qc_cycle_runner`) — 순수 로직 + 일회성 MySQL·가짜 TTS. 모든 실행은 `--once`·`--max-cycles` 와 주입한 sleep 으로 반드시 끝난다.

고정하는 성질: 고르기 규칙(끝 잘림·반복·붕괴 v2 · 빈 소리 = 한글만 + 받아쓰기 ≤ 2자 · 큰 CER = ≥ 0.5 + 숫자·영문 없음 · 경계·부풀림은 건수만) ·
새 종류도 CLI(qc_mark_retry)와 같은 종류 이름으로 싣는다(requested_by `qc:<run>:<종류>` · 표식 · 분류는 runaway_tail — D-6 ⓐ · QB-01) · 기본 종류의 에러 문자열 불변 · dry-run 무변화(쓰기 0) · 확정은 qc_mark_retry keep-file 길(**파일 접촉 0** · audio_path NULL ·
저널 before_db) · 살아 있는 발화만 · 재시도 2회 상한 · 회수(통과·실패 → 다시 요청 · 소진) · 바퀴·일·화자 상한 · 급등 정지 · 보류(워커 없음) · 화자 단위 후보 건너뜀·늘/줄 ·
실패 뒤 다음 바퀴가 이어 감(멱등) · 정지 마커 · 사전 점검 · sbatch 제안(CPU 전용 · 시간 제한 없음 · 저장소 읽기 전용).
"""

from __future__ import annotations

import json
import os
import re
import signal

import pymysql
import pytest

from lib.db import Db
from lib.errors import DBUnavailable
from lib.failures import classify_error
from lib.qc_metrics import make_all_refs, measure_versions, syl
from scripts import qc_cycle_runner as R
from scripts import qc_cycle_stage0 as S0
from scripts import qc_mark_retry as qm
from scripts import qc_retry_loop as L
from tests.conftest import PROJECT
from tests.qckit import SqlSpy
from tests.test_bad_audio import fs, ledger_ok, planner_of, rows, run
from tests.test_qc_mark_retry import every_print, frow, qc_prints
from tests.test_qc_retry_loop import CLEAN, EMPTY, TAIL, TRUE_REP, env, put, qc_run
from tests.test_synth_worker import INFRA, make_worker

BADCER = ("오늘은 날씨가 정말 좋아서 산책을 했습니다", "어제는 비가 많이 와서 집에만 있었어요")              # CER 0.889 · 다른 플래그 없음
ALNUM = ("2024년 3월에 열린 회의 자료를 정리했습니다", "어제는 비가 많이 와서 집에만 있었어요 정말로")      # CER 0.955 · 숫자 → 건수만
BORDER = ("오늘은 날씨가 정말 좋아서 산책을 했습니다", "오늘은 날씨가 정말 나빠서 운동을 했어요")          # CER 0.389 → 경계(건수만)
EMPTY_DIGIT = ("3번 출구에서 만나기로 했습니다", "흠")                                               # 빈 소리지만 문장에 숫자 → 건수만


@pytest.fixture(autouse=True)
def _deadline():
    """시험 하나가 120 s 를 넘으면 실패(무한 루프 방지)."""
    def boom(signum, frame):
        raise TimeoutError("시험 120 s 초과")

    old = signal.signal(signal.SIGALRM, boom)
    signal.alarm(120)
    yield
    signal.alarm(0)
    signal.signal(signal.SIGALRM, old)


# ---------------------------------------------------------------- 도우미


def cyc(path, tmp_path, *extra, sleep=None, start="2000-01-01 00:00:00"):
    """scripts.qc_cycle_runner 진입점(알림 끔 · 지연 0 · 급등 판정 사실상 끔 · 기준 없음 · 시험마다 덮어쓴다)."""
    argv = ["--config", str(path), "--env-file", "none", "--read-prefix", "SSGT_", "--state-dir", str(tmp_path / "cy"), "--lag-sec", "0", "--no-notify",
            "--spike-min-rows", "100000", "--interval-sec", "0", "--stage0-dir", "none", "--retest-state", str(tmp_path / "no_retest.json"), "--min-run-id", "1",
            *(["--start-at", start] if start else []), *extra]
    return R.main(argv, sleep=sleep or (lambda s: None))


def st_of(tmp_path, confirm=True) -> dict:
    """상태 파일."""
    return json.loads((tmp_path / "cy" / ("state.json" if confirm else "state.dryrun.json")).read_text(encoding="utf-8"))


def evs(tmp_path, kind, confirm=True) -> list[dict]:
    """감사 기록 중 kind."""
    p = tmp_path / "cy" / ("events.jsonl" if confirm else "events.dryrun.jsonl")
    return [e for e in (json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()) if e["event"] == kind] if p.exists() else []


def detail(tmp_path, n, confirm=True) -> dict:
    """바퀴 n 의 detail.json."""
    return json.loads((tmp_path / "cy" / f"rounds{'' if confirm else '.dryrun'}" / str(n) / "detail.json").read_text(encoding="utf-8"))


def live_workers(db, synth=True, planner=True) -> None:
    """심장박동이 지금인 작업자 행(합성·planner)."""
    for role, on in (("synth", synth), ("planner", planner)):
        if on:
            run(db, "INSERT INTO workers (worker_id, infra_id, role, node, state, last_heartbeat) VALUES (%s, %s, %s, 'n', 'working', NOW())"
                    " ON DUPLICATE KEY UPDATE last_heartbeat=NOW(), state='working'", (f"{INFRA}/n/live/{role}", INFRA, role))


def failed_ids(db) -> set[int]:
    """failed 발화."""
    return {int(r["utt_id"]) for r in rows(db, "SELECT utt_id FROM utterances WHERE status='failed'")}


def retest_run(db, status="running") -> int:
    """재검사 라운드(eval_version w3gpu-retest · arm confirm)."""
    def go(cur):
        cur.execute("INSERT INTO qc_runs (eval_version, kind, arm, status, design) VALUES ('w3gpu-retest', 'confirm', 'confirm', %s, %s)",
                    (status, json.dumps({"threshold_version": 1})))
        return int(cur.lastrowid)
    return db.call_with_retry(go)


def put_text(db, rid, uid, pair, **kw):
    """(문장, 받아쓰기) 로 측정 행."""
    return put(db, rid, uid, text=pair[0], pron=None, hyp=pair[1], **kw)


def mix(db, rid):
    """2 끝 잘림 · 4 진짜 반복(+붕괴+큰 CER) · 11 빈 소리(+큰 CER) · 12 큰 CER 만 · 13 정상 · 5 숫자 부풀림 · 6 경계 · 7 숫자 든 빈 소리 · 14 읽기 오류."""
    put(db, rid, 2, TAIL)
    put(db, rid, 4, TRUE_REP)
    put(db, rid, 11, EMPTY)
    put_text(db, rid, 12, BADCER)
    put(db, rid, 13, CLEAN)
    put_text(db, rid, 5, ALNUM)
    put_text(db, rid, 6, BORDER)
    put_text(db, rid, 7, EMPTY_DIGIT)
    put(db, rid, 14, TAIL, read_error="읽기 실패")


# ---------------------------------------------------------------- 순수 로직


def m_of(text, hyp, n_tok=40):
    """임계판 2 측정값."""
    refs = {"s1": "참조 문장입니다.", **{f"zz{i:03d}": f"더미 참조 문장 {i}번 끝말 가나다{chr(0xAC00 + i * 37)}" for i in range(21)}}
    return measure_versions(utt_id=1, speaker_id="s1", text=text, pron=None, hyp=hyp, n_tok=n_tok, ref_syl=syl(refs["s1"]), all_refs=make_all_refs(refs),
                            versions=(2,))[2]


@pytest.mark.parametrize(("pair", "sel", "excl"), [
    (BADCER, ["bad_cer"], None),
    (ALNUM, [], "cer_alnum"),
    (BORDER, [], "cer_border"),
    (EMPTY_DIGIT, [], "empty_not_hangul"),
    (("지역 구분을 위해서 색상을 사용하였습니다", "흠"), ["empty", "bad_cer"], None),
    (("컴퓨터 프로그램을 설치했습니다", "コンピュータ"), ["bad_cer"], None),              # 받아쓰기가 가나 6자 → 빈 소리 아님(규칙 밖) · 큰 CER 은 규칙대로 고른다
    (("오늘은 날씨가 정말 좋아서 산책을 했습니다",) * 2, [], None),
    (("유왕이 총애한 여인 중에 포사가 있었다 그런데 이 여인은 웃지 않았다", "유왕이 총애한 여인 중에 포사가 있었다"), ["tail"], None),
])
def test_classify_row_rules(pair, sel, excl):
    """고르기 규칙: 큰 CER 은 ≥ 0.5 이고 문장에 숫자·영문 없을 때만 · 경계·부풀림·숫자 든 빈 소리는 건수만 · 빈 소리는 받아쓰기 글자 ≤ 2."""
    assert R.classify_row(m_of(*pair), pair[0], pair[1], R.Rules()) == (sel, excl)


def test_classify_row_boundaries_and_kind_filter():
    """CER 0.5 는 포함(≥) · 0.2 는 경계 아님(> 0.2 + 보정) · 고르지 않은 종류는 세지도 않는다 · 글 없는 행은 「글 없음」."""
    base = {"tail_flag": 0, "repeat_flag": 0, "collapse_flag": 0, "empty_flag": 0}
    assert R.classify_row({**base, "cer": 0.5}, "가나다", "라마", R.Rules()) == (["bad_cer"], None)
    assert R.classify_row({**base, "cer": 0.4999}, "가나다", "라마", R.Rules()) == ([], "cer_border")
    assert R.classify_row({**base, "cer": 0.2000000029}, "가나다", "라마", R.Rules()) == ([], None)      # FLOAT 저장 오차(0.2)는 경계가 아니다
    assert R.classify_row({**base, "cer": 0.9}, None, None, R.Rules()) == ([], "cer_no_text")
    assert R.classify_row({**base, "empty_flag": 1, "cer": 0.1}, None, None, R.Rules()) == ([], "empty_no_text")
    assert R.classify_row({**base, "tail_flag": 1, "cer": 0.9}, "가나다", "가", R.Rules(kinds=("tail",))) == (["tail"], None)
    assert R.classify_row({**base, "cer": 0.9}, "가나다", "가", R.Rules(kinds=("tail",))) == ([], None)
    assert R.classify_row({**base, "empty_flag": 1, "cer": 1.0}, "가나다", "흠흠흠", R.Rules(empty_max_chars=3)) == (["empty", "bad_cer"], None)
    tight = R.Rules(cer_bad_min=0.7)                                      # 문턱 인자를 qc_judge 에 그대로 넘긴다(기본값 0.5 로 접히지 않는다)
    assert R.classify_row({**base, "cer": 0.6}, "가나다", "라마", tight) == ([], "cer_border")
    assert R.classify_row({**base, "cer": 0.7}, "가나다", "라마", tight) == (["bad_cer"], None)


def test_text_helpers():
    """한글만 · 글자 수 · 숫자·영문(전각 포함)."""
    assert R.hangul_only("오늘은, 맑음!") and not R.hangul_only("3번 출구") and not R.hangul_only("ㅋㅋ 웃김") and not R.hangul_only("...")
    assert not R.hangul_only("漢字 섞임") and R.letters("흠.") == 1 and R.letters("コンピュータ") == 6 and R.letters(" ,. ") == 0
    assert R.has_alnum("ＡＢ 전각") and R.has_alnum("2년") and not R.has_alnum("이 년")


def test_rules_are_the_qc_judge_functions_not_copies():
    """QB-01·QB-04: 러너의 빈 소리·큰 CER 규칙과 글자 도우미는 `lib.qc_judge` 의 그 함수다(사본이 아니다 — CLI `qc_mark_retry` 와 같은 정의 한 곳)."""
    from lib import qc_judge as J

    assert (R.empty_reason, R.bad_cer_reason, R.hangul_only, R.letters, R.has_alnum) == (J.empty_reason, J.bad_cer_reason, J.hangul_only, J.letters, J.has_alnum)
    assert R.CER_EPS == J.CER_EPS == S0.CER_EPS


def test_to_flagged_uses_true_kind_names_like_cli():
    """QB-01 수리: 종류 이름은 CLI(`qc_mark_retry`)와 같다 — requested_by `qc:<run>:<종류>` · 표식 `qc <종류>` · error_kind(빈 소리·큰 CER 은 runaway_tail — D-6 ⓐ) ·
    겹친 종류는 에러 본문 끝(「· cycle r<n> …」)에만 · 「· also」 없음 · 빈 소리의 asr_chars = 받아쓰기 글자 수(0 이 아니다)."""
    det = {"len_ratio": 0.5, "tail_missing_syl": 6, "repeat_unit": "", "n_tok": 40, "cer": 0.889}
    cases = {"bad_cer": "runaway_tail", "empty": "runaway_tail", "tail": "truncated_audio", "repeat": "runaway_tail", "collapse": "runaway_tail"}
    assert R.CYCLE_KINDS == qm.QC_KINDS                                  # 종류 이름·우선순위가 한 곳(qc_mark_retry)
    for k, ek in cases.items():
        d = {**det, **({"asr_text": "흠 흠."} if k == "empty" else {})}
        c = R.Cand(7, "s1", {k: 3, **({"bad_cer": 3} if k == "empty" else {})}, d, 0.889, "w3gpu-2", "base")
        f = R.to_flagged(c, 5)
        assert f.runs == {k: 3} and f.kind(qm.QC_KINDS) == k
        txt = qm.error_text(k, f, qm.QC_KINDS, 0)
        m = qm.QC_MARK_RE.search(txt)
        assert classify_error(txt) == ek and m and m.group(2) == k and txt.endswith(f"· cycle r5 {'+'.join(c.kind_list())}") and "· also" not in txt
        assert f"{qm.REQUESTER}{f.runs[k]}:{k}" == f"qc:3:{k}"
    f = R.to_flagged(R.Cand(7, "s1", {"empty": 3}, {**det, "asr_text": "흠 흠."}, 0.889), 5)
    assert "asr_chars 2," in qm.error_text("empty", f, qm.QC_KINDS, 0)              # letters("흠 흠.") = 2 — 종전엔 asr_text 를 안 넘겨 늘 0 이었다
    assert "asr_text" not in R.to_flagged(R.Cand(7, "s1", {"tail": 3}, det, 0.889), 5).detail["tail"]     # 다른 종류의 detail 모양은 종전 그대로


def test_to_flagged_default_kinds_error_strings_are_unchanged():
    """기본 종류(끝 잘림·반복·붕괴)의 에러 문자열·요청자는 QB-01 수리 전과 한 글자도 같다(운영 확정 러너가 이 종류로 돈다 — 수리 전 코드로 만든 문자열을 고정).
    겹쳐도 대표 종류 하나만 싣고(「· also」 없음) 나머지는 끝의 「· cycle …」 에만."""
    det = {"len_ratio": 0.5, "tail_missing_syl": 6, "repeat_unit": "그 ", "n_tok": 256, "cer": 0.889}
    want = {
        ("tail",): ("qc:7:tail", "truncated audio: qc tail (run 7, len_ratio 0.50, tail_missing 6, hit_token_limit 0) · cycle r3 tail"),
        ("repeat",): ("qc:7:repeat", "runaway tail: qc repeat (run 7, unit '그 ', hit_token_limit 1) · cycle r3 repeat"),
        ("collapse",): ("qc:7:collapse", "runaway tail: qc collapse (run 7, n_tok 256, cer 0.89, hit_token_limit None) · cycle r3 collapse"),
        ("repeat", "collapse"): ("qc:7:repeat", "runaway tail: qc repeat (run 7, unit '그 ', hit_token_limit 1) · cycle r3 repeat+collapse"),
        ("tail", "repeat", "collapse"): ("qc:7:tail", "truncated audio: qc tail (run 7, len_ratio 0.50, tail_missing 6, hit_token_limit 0) · cycle r3 tail+repeat+collapse"),
    }
    hits = {"tail": 0, "repeat": 1, "collapse": None}
    for kinds, (by, err) in want.items():
        f = R.to_flagged(R.Cand(11, "s1", {k: 7 for k in kinds}, dict(det), 0.889, "w3gpu-2", "base"), 3)
        k = f.kind(qm.QC_KINDS)
        assert (f"{qm.REQUESTER}{f.runs[k]}:{k}", qm.error_text(k, f, qm.QC_KINDS, hits[k])) == (by, err)


def test_merge_keeps_asr_text_of_the_row_that_found_empty():
    """빈 소리의 asr_text 는 빈 소리를 낸 가장 최근 행의 것 — 더 최근 행이 큰 CER 만이어도(그 행 detail 에는 글이 없다) 지킨다. 순서를 바꿔 합쳐도 같다.
    더 최근의 빈 소리 행이 오면 그 글로 바뀐다. 빈 소리가 없으면 asr_text 키 자체가 없다(종전 모양)."""
    e3 = R.Cand(1, "s", {"empty": 3, "bad_cer": 3}, {"cer": 1.0, "asr_text": "흠"}, 1.0)
    b5 = R.Cand(1, "s", {"bad_cer": 5}, {"cer": 0.7}, 0.7)
    a = R.Cand(1, "s", dict(e3.kinds), dict(e3.detail), 1.0)
    a.merge(R.Cand(1, "s", dict(b5.kinds), dict(b5.detail), 0.7))
    assert a.kinds == {"empty": 3, "bad_cer": 5} and a.primary() == "empty" and a.detail == {"cer": 0.7, "asr_text": "흠"}
    b = R.Cand(1, "s", dict(b5.kinds), dict(b5.detail), 0.7)
    b.merge(R.Cand(1, "s", dict(e3.kinds), dict(e3.detail), 1.0))
    assert b.kinds == {"empty": 3, "bad_cer": 5} and b.detail == {"cer": 0.7, "asr_text": "흠"}
    b.merge(R.Cand(1, "s", {"empty": 9}, {"cer": 1.0, "asr_text": "어 음"}, 1.0))
    assert b.detail == {"cer": 1.0, "asr_text": "어 음"}
    b.merge(R.Cand(1, "s", {"empty": 4}, {"cer": 1.0, "asr_text": "옛 글"}, 1.0))     # 더 오래된 빈 소리 행은 글을 바꾸지 않는다
    assert b.detail["asr_text"] == "어 음"
    assert "asr_chars 2," in qm.error_text("empty", R.to_flagged(b, 1), qm.QC_KINDS, 0)
    t = R.Cand(1, "s", {"tail": 3}, {"cer": 0.1}, 0.1)
    t.merge(R.Cand(1, "s", {"repeat": 5}, {"cer": 0.2}, 0.2))
    assert t.detail == {"cer": 0.2}                                     # 빈 소리 없음 — asr_text 키 없음


def test_attempts_cap_per_speaker_spike_holds():
    """시도 수(요청자 qc: · 에러 표식 — 요청자를 덮어써도) · 화자 상한(순서 유지) · 급등 경계 · 보류 사유."""
    chain = [{"requested_by": "qc:5:tail", "error": "x"}, {"requested_by": "monitor", "error": "truncated audio: qc tail (run 9, …)"},
             {"requested_by": "cli:me", "error": "empty audio"}]
    assert R.attempts_in_chain(chain) == 2 and R.attempts_in_chain([]) == 0
    cands = {u: R.Cand(u, "a" if u < 10 else "b", {"tail": 1}) for u in (1, 2, 3, 11, 12)}
    assert R.cap_per_speaker([3, 1, 11, 2, 12], cands, 2) == ([3, 1, 11, 12], [2])
    lim = L.Limits(spike_rate=0.005, spike_min_rows=5000)
    assert not R.is_spike(25, 5000, lim) and R.is_spike(26, 5000, lim) and not R.is_spike(4999, 4999, lim) and not R.is_spike(0, 0, lim)
    ok = {"workers": {"synth": 2, "planner": 1}, "open_requests": {"requested": 1, "queued": 2}, "squeue": {"retry_loop_job": 0}}
    assert R.holds(ok, 10) == []
    assert len(R.holds({**ok, "workers": {"synth": 0, "planner": 0}}, 10)) == 2
    assert "상한" in R.holds(ok, 3)[0] and "qc_retry_loop" in R.holds({**ok, "squeue": {"retry_loop_job": 1}}, 10)[0]


@pytest.mark.parametrize(("f", "final", "ff", "sel", "att", "want"), [
    (None, None, None, None, 1, "missing"),
    ({"retry_state": "requested", "retry_utt_id": None}, None, None, None, 1, "waiting"),
    ({"retry_state": "done", "retry_utt_id": 9, "error": "채택: x"}, None, None, None, 1, "accepted"),
    ({"retry_state": "failed_again", "retry_utt_id": 9, "error": "재시도 불가: 반복 실패(x) | 원래: y"}, None, None, None, 1, "exhausted"),
    ({"retry_state": "done", "retry_utt_id": 9}, {"status": "planned"}, None, None, 1, "waiting"),
    ({"retry_state": "done", "retry_utt_id": 9}, {"status": "synthesized"}, None, None, 1, "waiting"),
    ({"retry_state": "done", "retry_utt_id": 9}, {"status": "synthesized"}, None, [], 1, "pass"),
    ({"retry_state": "done", "retry_utt_id": 9}, {"status": "synthesized"}, None, ["tail"], 1, "fail"),
    ({"retry_state": "done", "retry_utt_id": 9}, {"status": "synthesized"}, None, ["tail"], 2, "exhausted"),
    ({"retry_state": "failed_again", "retry_utt_id": 9}, {"status": "failed"}, {"requested_by": "qc:3:tail"}, ["tail"], 1, "fail"),
    ({"retry_state": "done", "retry_utt_id": 9}, {"status": "failed"}, {"requested_by": None, "error": "재시도 불가: 반복 실패 | 원래: empty"}, None, 1, "exhausted"),
    ({"retry_state": "done", "retry_utt_id": 9}, {"status": "failed"}, {"requested_by": None, "error": "empty audio"}, None, 1, "waiting"),
])
def test_decide_outcomes(f, final, ff, sel, att, want):
    """요청 한 건의 결과 — 통과 · 실패(시도 남음) · 소진(시도 다 씀 · planner 닫음) · 채택 · 대기(합성·재검사) · 기록 없음."""
    assert R.decide({"attempt": att}, f, final, ff, sel, 2)[0] == want


def test_decide_not_applied_when_uncertain():
    """일부만 반영된 확정의 요청인데 실패 행이 없으면 「반영 안 됨」."""
    assert R.decide({"attempt": 1, "uncertain": True}, None, None, None, None, 2)[0] == "not_applied"


def test_rollup_added_removed_and_skip():
    """기준 + 누적으로 SUSPECT_REF 를 다시 낸다(stage0 classify_speaker) — 늘어남·빠짐 · 제외·정리 화자는 건너뜀 목록에."""
    base = {"a": {"status": "active", "class": "SUSPECT_REF", "n": 1000, "leak": 10}, "b": {"status": "active", "class": "LOW_N", "n": 999, "leak": 9},
            "c": {"status": "excluded", "class": "SUSPECT_REF", "n": 5000, "leak": 900}, "d": {"status": "purged", "class": "LOW_N", "n": 0, "leak": 0}}
    ru = R.rollup(base, {"a": [3, 0], "b": [1, 1]}, S0.Params())
    assert (ru["baseline"], ru["current"], ru["added"], ru["removed"]) == (1, 1, ["b"], ["a"])
    assert ru["skip"] == {"b", "c", "d"}
    assert R.rollup({}, {"z": [1000, 20]}, S0.Params())["current"] == 1


def test_read_squeue_and_staleness(tmp_path):
    """squeue 스냅숏 → job 수(내 job 만 쓴 파일) · 낡으면(max_age 초과) None · 없으면 None · 조정기 JSON 은 그대로."""
    p = tmp_path / "sq.txt"
    p.write_text("1|synth-worker|RUNNING|me\n2|synth-worker|PENDING|me\n3|qc-retest|RUNNING|me\n4|qc-chain-s0|RUNNING|me\n5|qc-chain-s1|PENDING|me\nbad\n",
                 encoding="utf-8")
    got = R.read_squeue(p, 600)
    assert {k: got[k] for k in ("synth_jobs", "synth_pending", "retest_job", "retry_loop_job", "chain_jobs")} == \
        {"synth_jobs": 1, "synth_pending": 1, "retest_job": 1, "retry_loop_job": 0, "chain_jobs": 1}
    assert R.read_squeue(p, 600, now=p.stat().st_mtime + 601) is None and R.read_squeue(tmp_path / "no", 600) is None and R.read_squeue(None, 600) is None
    (tmp_path / "r.json").write_text('{"status": "ok", "inflight": {"kind": "to_retest"}, "watch": {"1": {}, "2": {}}, "submitted": [1, 2, 3]}', encoding="utf-8")
    assert R.read_resource_file(tmp_path / "r.json") == {"status": "ok", "inflight": {"kind": "to_retest"}, "watch_n": 2, "submitted_n": 3}
    (tmp_path / "list.json").write_text("[1]", encoding="utf-8")
    assert R.read_resource_file(tmp_path / "list.json") is None
    (tmp_path / "bad.json").write_text("{", encoding="utf-8")
    assert R.read_resource_file(tmp_path / "bad.json") is None and R.read_resource_file(None) is None


def test_baseline_loader_and_latest(tmp_path):
    """stage0 화자표 읽기 · 가장 최근 폴더."""
    for i, name in enumerate(("old", "new")):
        d = tmp_path / name
        d.mkdir()
        (d / "speaker_candidates.tsv").write_text("speaker_id\tstatus\tclass\tn\tleak\nspkA\tactive\tSUSPECT_REF\t2000\t50\n", encoding="utf-8")
        os.utime(d / "speaker_candidates.tsv", (1000 + i, 1000 + i))
    assert R.latest_stage0(tmp_path) == tmp_path / "new" / "speaker_candidates.tsv" and R.latest_stage0(tmp_path / "none") is None
    assert R.load_baseline(tmp_path / "new" / "speaker_candidates.tsv") == {"spkA": {"status": "active", "class": "SUSPECT_REF", "n": 2000, "leak": 50}}
    assert R.load_baseline(None) == {} and R.load_baseline(tmp_path / "missing.tsv") == {}


def test_cli_argument_errors(tmp_path):
    """종류·문턱·상한 인자 오류는 exit 2(DB 에 가지 않는다)."""
    cfg = tmp_path / "c.yaml"
    cfg.write_text("x: 1\n", encoding="utf-8")
    for extra in (["--kinds", "leak"], ["--cer-bad-min", "0.1", "--cer-border-min", "0.2"], ["--per-speaker-cap", "0"], ["--spike-rate", "0"],
                  ["--stage0-dir", str(tmp_path / "nope")], ["--start-at", "어제"]):
        assert R.main(["--config", str(cfg), "--env-file", "none", *extra]) == 2


# ---------------------------------------------------------------- dry-run


def test_dry_run_selects_by_rules_counts_exclusions_and_changes_nothing(tmp_path, mdb, monkeypatch):
    """dry-run(기본): 대상 = 끝 잘림·진짜 반복·빈 소리·큰 CER(4) · 경계·숫자 부풀림·숫자 든 빈 소리는 건수만 · DB·파일 무변화 · 쓰기 문장 0 ·
    확정 상태 파일 없음 · 워커가 없어도 dry-run 은 계획까지(보류 사유는 기록만) · 통계 페이지(dry-run 판)."""
    path, cfg, root = env(tmp_path, mdb)
    rid = qc_run(mdb)
    mix(mdb, rid)
    db0, fs0 = every_print(mdb), fs(root)
    spy = SqlSpy(monkeypatch)
    assert cyc(path, tmp_path, "--once") == 0
    assert spy.writes() == [] and spy.stmts
    assert every_print(mdb) == db0 and fs(root) == fs0
    ev = evs(tmp_path, "round", False)[-1]
    assert ev["status"] == "dry-run" and ev["targets"] == 4 and ev["requested"] == 0 and ev["candidates_new"] == 4
    assert ev["kinds"] == {"tail": 1, "repeat": 1, "collapse": 1, "empty": 1, "bad_cer": 3}
    assert ev["excluded"] == {"cer_alnum": 1, "cer_border": 1, "empty_not_hangul": 1}
    assert ev["rows"]["rows"] == 9 and ev["rows"]["read_error"] == 1 and ev["rows"]["measured_base"] == 8
    assert ev["hold_dryrun"] and not ev["hold"]
    d = detail(tmp_path, 1, False)
    assert {r["utt_id"]: r["kind"] for r in d["requests"]} == {2: "tail", 4: "repeat", 11: "empty", 12: "bad_cer"}
    assert d["speakers"] == {"s1": {"utts": 2, "tail": 1, "repeat": 1, "collapse": 1, "bad_cer": 1}, "s2": {"utts": 2, "empty": 1, "bad_cer": 2}}
    sp = (tmp_path / "cy" / "rounds.dryrun" / "1" / "speakers.tsv").read_text(encoding="utf-8").splitlines()
    assert sp[0].split("\t")[:2] == ["speaker_id", "새 후보 발화"] and [x.split("\t")[:2] for x in sp[1:]] == [["s1", "2"], ["s2", "2"]]
    assert not (tmp_path / "cy" / "state.json").exists() and st_of(tmp_path, False)["daily"]["confirmed"] == 4
    html = (tmp_path / "cy" / "report.dryrun.html").read_text(encoding="utf-8")
    assert "바퀴별 표" in html and "시험(dry-run" in html
    ch = (tmp_path / "cy" / "rounds.dryrun" / "1" / "changes.tsv").read_text(encoding="utf-8").splitlines()
    assert len(ch) == 5 and all("요청 예정(시험)" in x for x in ch[1:])


# ---------------------------------------------------------------- 확정 (keep-file)


def test_confirm_requests_via_mark_retry_keep_file_and_touches_no_file(tmp_path, mdb, monkeypatch):
    """--confirm: 대상 failed · 실패 행 requested · audio_path NULL(작업자가 지울 보관 파일 없음) · **저장소 파일 그대로**(이동·삭제 0) · 저널 before_db/applied ·
    요청자 qc:<run>:<칸> · 참 종류는 에러 끝 · 원장 0 · qc_* 불변 · 상태에 요청 추적(시도 1) · 감사 기록 「requests」 · 같은 행을 다시 읽어도 다시 넣지 않는다(멱등)."""
    path, cfg, root = env(tmp_path, mdb)
    live_workers(mdb)
    rid = qc_run(mdb)
    mix(mdb, rid)
    paths = {u: rows(mdb, "SELECT filepath FROM utterances WHERE utt_id=%s", (u,))[0]["filepath"] for u in (2, 4, 11, 12)}
    fs0, q0 = fs(root), qc_prints(mdb)
    spy = SqlSpy(monkeypatch)
    assert cyc(path, tmp_path, "--once", "--confirm") == 0
    assert not [s for s in spy.writes() if SqlSpy.target_of(s) in ("qc_runs", "qc_samples", "qc_speaker_roll")]
    assert failed_ids(mdb) == {2, 4, 11, 12}
    assert fs(root) == fs0                                            # 파일 접촉 0 — 원래 자리 그대로, _failed_audio 없음
    assert not list(root.rglob("_failed_audio*"))
    want = {2: ("tail", "truncated_audio", "tail"), 4: ("repeat", "runaway_tail", "repeat+collapse+bad_cer"), 11: ("empty", "runaway_tail", "empty+bad_cer"),
            12: ("bad_cer", "runaway_tail", "bad_cer")}
    for u, (kind, ek, kinds) in want.items():
        f = frow(mdb, u)
        assert (f["retry_state"], f["error_kind"], f["requested_by"], f["audio_path"]) == ("requested", ek, f"qc:{rid}:{kind}", None)
        assert f["error"].endswith(f"· cycle r1 {kinds}") and qm.QC_MARK_RE.search(f["error"]).group(2) == kind
    led = [json.loads(x) for x in (tmp_path / "cy" / "keep_ledger.jsonl").read_text(encoding="utf-8").splitlines()]
    before = {r["utt_id"]: r["filepath"] for r in led if r["phase"] == "before_db"}
    assert before == paths and any(r["phase"] == "applied" for r in led)
    assert ledger_ok(mdb) == [] and qc_prints(mdb) == q0
    st = st_of(tmp_path)
    assert {int(u): (r["attempt"], r["round"], r["kind"]) for u, r in st["requests"].items()} == \
        {2: (1, 1, "tail"), 4: (1, 1, "repeat"), 11: (1, 1, "empty"), 12: (1, 1, "bad_cer")}
    assert sorted(evs(tmp_path, "requests")[0]["utt_ids"]) == [2, 4, 11, 12]
    ev = evs(tmp_path, "round")[-1]
    assert ev["status"] == "confirmed" and ev["requested"] == 4 and ev["resources"]["workers"]["synth"] == 1
    assert (tmp_path / "cy" / "report.html").is_file()
    # 멱등: 상태를 버리고 같은 행을 처음부터 다시 읽어도(재시작·워터마크 유실) 요청된 발화는 「살아 있지 않음」 — 다시 넣지 않는다
    for p in ("state.json",):
        (tmp_path / "cy" / p).unlink()
    assert cyc(path, tmp_path, "--once", "--confirm") == 0
    ev = evs(tmp_path, "round")[-1]
    assert ev["requested"] == 0 and ev["skipped"]["not_alive"] == 4 and failed_ids(mdb) == {2, 4, 11, 12} and ledger_ok(mdb) == []


def test_confirm_kind_names_are_one_name_for_cli_status_and_retest_metrics(tmp_path, mdb):
    """QB-01 재현·수리: 같은 측정 행(큰 CER 만 — utt 12)을 CLI 길(`qc_mark_retry.scan_flagged` → `plan_from_flagged`, --kinds bad_cer)로 계획한 요청자·에러 본문과
    러너가 확정한 것이 같다(러너는 끝에 「· cycle …」 만 더한다). 소비자도 한 이름으로 센다: `qc_retest` 재합성 지표 `requests.by_kind`(requested_by 접미사) ·
    `qc_mark_retry --status` 의 `by_kind`(에러 표식) · 러너 상태의 kind 가 모두 참 종류다(종전엔 빈 소리·큰 CER 이 collapse 로 집계됐다)."""
    from scripts import qc_retest as RT
    from scripts.mark_bad_audio import Plan

    path, cfg, root = env(tmp_path, mdb)
    live_workers(mdb)
    rid = qc_run(mdb)
    mix(mdb, rid)

    def cli_plan(cur):
        qp = qm.QcPlan(Plan(cfg.infra.infra_id, cfg.infra.storage_root), ("bad_cer",), threshold_version=1, keep_file=True)
        return qm.plan_from_flagged(cur, cfg, qp, qm.scan_flagged(cur, [rid], ("bad_cer",), 1), utt_ids=[12])

    cli = {t.utt_id: t for t in mdb.call_with_retry(cli_plan).plan.targets}
    assert set(cli) == {12}
    assert cyc(path, tmp_path, "--once", "--confirm") == 0
    f = frow(mdb, 12)
    assert f["requested_by"] == cli[12].requested_by == f"qc:{rid}:bad_cer" and f["error_kind"] == cli[12].kind == "runaway_tail"
    assert f["error"] == f"{cli[12].error} · cycle r1 bad_cer"
    reqs = st_of(tmp_path)["requests"]
    for u in (2, 4, 11, 12):                                            # 요청자 접미사 = 에러 표식의 종류 = 러너가 기록한 대표 종류
        r = frow(mdb, u)
        assert r["requested_by"].rsplit(":", 1)[1] == qm.QC_MARK_RE.search(r["error"]).group(2) == reqs[str(u)]["kind"]
    asr11 = rows(mdb, "SELECT asr_text FROM qc_samples WHERE utt_id=11")[0]["asr_text"]
    assert R.letters(asr11) >= 1 and f"asr_chars {R.letters(asr11)}," in frow(mdb, 11)["error"]
    assert RT.resynth_metrics(mdb)["requests"]["by_kind"] == {"bad_cer": 1, "empty": 1, "repeat": 1, "tail": 1}
    assert set(qm.status(mdb.creds, cfg, [rid], None)["by_kind"]) == {"bad_cer", "empty", "repeat", "tail"}


def test_harvest_pass_fail_reask_then_exhausted(tmp_path, mdb):
    """회수: 재합성 → 재검사(w3gpu-retest) 통과면 「통과」, 또 걸리면 「실패」이고 같은 바퀴에서 시도 2로 다시 요청 · 그것도 걸리면 「소진」이고 세 번째는 요청하지 않는다.
    원래 파일은 끝까지 그 자리 · 원장 0 · 통계 TSV 에 CER 전후."""
    path, cfg, root = env(tmp_path, mdb)
    live_workers(mdb)
    rid = qc_run(mdb)
    put(mdb, rid, 2, TAIL, ago=600)
    put_text(mdb, rid, 12, BADCER, ago=600)
    orig = {u: rows(mdb, "SELECT filepath FROM utterances WHERE utt_id=%s", (u,))[0]["filepath"] for u in (2, 12)}
    assert cyc(path, tmp_path, "--once", "--confirm") == 0
    assert planner_of(cfg, mdb).tick().retry_batches == 2
    assert make_worker(cfg, mdb).run(once=True) == 0
    u2, u12 = frow(mdb, 2)["retry_utt_id"], frow(mdb, 12)["retry_utt_id"]
    rt = retest_run(mdb)
    put(mdb, rt, u2, TAIL, ago=300)                                   # 재합성본이 또 끝 잘림
    put_text(mdb, rt, u12, (BADCER[0], BADCER[0]), ago=300)          # 재합성본은 깨끗하다
    live_workers(mdb)
    assert cyc(path, tmp_path, "--once", "--confirm") == 0
    ev = evs(tmp_path, "round")[-1]
    assert ev["verdicts"] == {"pass": 1, "fail": 1} and ev["requested"] == 1
    v = {x["utt_id"]: x for x in detail(tmp_path, 2)["verdicts"]}
    assert (v[12]["result"], v[12]["new_utt_id"], v[12]["cer_before"], v[12]["cer_after"]) == ("pass", u12, 0.8889, 0.0)
    assert (v[2]["result"], v[2]["new_utt_id"]) == ("fail", u2)
    st = st_of(tmp_path)
    assert set(st["requests"]) == {str(u2)} and st["requests"][str(u2)]["attempt"] == 2
    assert planner_of(cfg, mdb).tick().retry_batches == 1
    assert make_worker(cfg, mdb).run(once=True) == 0
    u2b = frow(mdb, u2)["retry_utt_id"]
    put(mdb, rt, u2b, TAIL, ago=100)                                  # 세 번째 합성본도 끝 잘림
    live_workers(mdb)
    assert cyc(path, tmp_path, "--once", "--confirm") == 0
    ev = evs(tmp_path, "round")[-1]
    assert ev["verdicts"] == {"exhausted": 1} and ev["requested"] == 0 and ev["skipped"] == {"attempts_exhausted": 1}
    assert u2b not in failed_ids(mdb) and st_of(tmp_path)["requests"] == {}
    assert detail(tmp_path, 3)["attempts_exhausted"][0]["utt_id"] == u2b
    for u, p in orig.items():
        assert (root / p).is_file(), u                               # 원래 파일은 그 자리(릴리스 전 삭제 0)
    assert ledger_ok(mdb) == []
    allc = (tmp_path / "cy" / "changes_all.tsv").read_text(encoding="utf-8")
    assert "통과" in allc and "실패(다시 요청)" in allc and "소진(시도 다 씀)" in allc


# ---------------------------------------------------------------- 상한·급등·보류


def test_round_cap_is_strict_per_speaker_cap_defers(tmp_path, mdb):
    """화자당 상한 2 · 바퀴 상한 3(배치 단위로 자르되 넘지 않는다) — 넘친 것은 미룸 → 다음 바퀴가 먼저 · 결국 모두 요청."""
    path, cfg, root = env(tmp_path, mdb)
    live_workers(mdb)
    rid = qc_run(mdb)
    for u in (2, 3, 4, 5, 10, 11):
        put(mdb, rid, u, TAIL)
    got = []
    for i in range(3):
        assert cyc(path, tmp_path, "--once", "--confirm", "--per-speaker-cap", "2", "--max-per-round", "3") == 0
        ev = evs(tmp_path, "round")[-1]
        assert ev["requested"] <= 3
        got.append(ev["requested"])
        if i == 0:                                                       # 미룸의 detail 모양은 종전 그대로(빈 소리가 아니면 asr_text 를 싣지 않는다 — 상태 파일 불변)
            pend = st_of(tmp_path)["pending"]
            assert pend and all(set(d["detail"]) == set(R.DETAIL_KEYS) for d in pend.values())
        live_workers(mdb)
    assert evs(tmp_path, "round")[0]["per_speaker_deferred"] == 2
    assert sum(got) == 6 and failed_ids(mdb) == {2, 3, 4, 5, 10, 11} and st_of(tmp_path)["pending"] == {}


def test_daily_cap_survives_restart(tmp_path, mdb):
    """일 상한(날짜 = DB 시각)은 재시작해도 이어 센다 — 남은 몫이 0 이면 상한 도달로 미룬다."""
    path, cfg, root = env(tmp_path, mdb)
    live_workers(mdb)
    rid = qc_run(mdb)
    for u in (2, 3, 10):
        put(mdb, rid, u, TAIL)
    assert cyc(path, tmp_path, "--once", "--confirm", "--daily-cap", "2", "--per-speaker-cap", "1") == 0
    assert evs(tmp_path, "round")[-1]["requested"] == 2 and st_of(tmp_path)["daily"]["confirmed"] == 2
    assert cyc(path, tmp_path, "--once", "--confirm", "--daily-cap", "2", "--per-speaker-cap", "1") == 0
    ev = evs(tmp_path, "round")[-1]
    assert ev["status"] == "cap0" and ev["requested"] == 0 and len(st_of(tmp_path)["pending"]) == 1


def test_spike_halts_keeps_pending_and_refuses_restart(tmp_path, mdb, monkeypatch):
    """급등(설계 §8-4): 전수검사 새 행 ≥ 기준이고 새 후보 비율 > 기준 → 이번엔 아무것도 요청하지 않고 미룸 · HALT 마커 · exit 5 · 마커가 있으면 다시 시작하지 않는다(exit 4)."""
    path, cfg, root = env(tmp_path, mdb)
    live_workers(mdb)
    rid = qc_run(mdb)
    mix(mdb, rid)
    spy = SqlSpy(monkeypatch)
    assert cyc(path, tmp_path, "--once", "--confirm", "--spike-min-rows", "5", "--spike-rate", "0.1") == 5
    assert spy.writes() == [] and failed_ids(mdb) == set()
    assert (tmp_path / "cy" / "HALT").is_file() and len(st_of(tmp_path)["pending"]) == 4 and evs(tmp_path, "round")[-1]["spike"]
    assert cyc(path, tmp_path, "--once", "--confirm") == 4
    (tmp_path / "cy" / "HALT").unlink()
    assert cyc(path, tmp_path, "--once", "--confirm") == 0               # 사람이 마커를 지우면 미룸부터 처리
    assert failed_ids(mdb) == {2, 4, 11, 12}


def test_hold_without_workers_keeps_pending_then_proceeds(tmp_path, mdb):
    """확정 모드에서 합성 워커·planner 심장박동이 없으면 보류(요청 0 · 미룸 유지 · 실패 아님) — 워커가 살아나면 다음 바퀴가 미룸을 요청한다."""
    path, cfg, root = env(tmp_path, mdb)
    rid = qc_run(mdb)
    put(mdb, rid, 2, TAIL)
    assert cyc(path, tmp_path, "--once", "--confirm") == 0
    ev = evs(tmp_path, "round")[-1]
    assert ev["status"] == "hold" and len(ev["hold"]) == 2 and failed_ids(mdb) == set() and st_of(tmp_path)["consecutive_failures"] == 0
    live_workers(mdb)
    assert cyc(path, tmp_path, "--once", "--confirm") == 0
    assert failed_ids(mdb) == {2} and st_of(tmp_path)["pending"] == {}


def test_max_open_requests_hold(tmp_path, mdb):
    """열린 qc 재시도 요청이 상한이면 보류."""
    path, cfg, root = env(tmp_path, mdb)
    live_workers(mdb)
    rid = qc_run(mdb)
    put(mdb, rid, 2, TAIL)
    put(mdb, rid, 3, TAIL)
    assert cyc(path, tmp_path, "--once", "--confirm", "--per-speaker-cap", "1") == 0
    assert evs(tmp_path, "round")[-1]["requested"] == 1
    assert cyc(path, tmp_path, "--once", "--confirm", "--max-open-requests", "1") == 0
    ev = evs(tmp_path, "round")[-1]
    assert ev["status"] == "hold" and "열린 재시도 요청" in ev["hold"][0] and failed_ids(mdb) == {2}


# ---------------------------------------------------------------- 화자 단위 후보


def test_speaker_unit_candidates_are_skipped_listed_and_reclassified(tmp_path, mdb):
    """stage0 기준 + 이번 측정 누적으로 SUSPECT_REF 를 다시 낸다: s1(기준 1.0 %)은 깨끗한 행이 늘어 빠지고(발화 요청 대상), s2(측정 부족)는 누출 1행으로 1.0 % 가 되어
    늘어난다(그 화자의 발화는 건너뛰고 목록만)."""
    path, cfg, root = env(tmp_path, mdb)
    live_workers(mdb)
    s0 = tmp_path / "s0"
    s0.mkdir()
    (s0 / "speaker_candidates.tsv").write_text("speaker_id\tstatus\tclass\tn\tleak\ns1\tactive\tSUSPECT_REF\t1000\t10\ns2\tactive\tLOW_N\t998\t9\n", encoding="utf-8")
    rid = qc_run(mdb)
    put(mdb, rid, 2, TAIL)
    put(mdb, rid, 3, CLEAN)
    put(mdb, rid, 10, CLEAN, override={"leak_flag": 1})              # 누출은 자기 검사 대상이 아니다(qc_recompute.STRICT)
    put(mdb, rid, 11, TAIL)
    assert R.main(["--config", str(path), "--env-file", "none", "--read-prefix", "SSGT_", "--state-dir", str(tmp_path / "cy"), "--lag-sec", "0", "--no-notify",
                   "--spike-min-rows", "100000", "--interval-sec", "0", "--stage0-dir", str(s0), "--retest-state", str(tmp_path / "x"), "--min-run-id", "1",
                   "--start-at", "2000-01-01 00:00:00", "--once", "--confirm"], sleep=lambda s: None) == 0
    ev = evs(tmp_path, "round")[-1]
    assert ev["speaker_unit"] == {"baseline": 1, "current": 1, "added": ["s2"], "removed": ["s1"]}
    assert failed_ids(mdb) == {2} and ev["skipped"] == {"speaker_unit": 1}
    assert detail(tmp_path, 1)["speaker_unit_skipped"][0]["utt_id"] == 11
    assert st_of(tmp_path)["spk"] == {"s1": [2, 0], "s2": [2, 1]}


# ---------------------------------------------------------------- 실패·정지·멱등


def test_db_error_round_fails_then_next_round_continues(tmp_path, mdb, monkeypatch):
    """후보 확인 중 DB 오류 → 그 바퀴는 실패 1회(워터마크·바퀴 번호 그대로) → 다음 바퀴가 같은 행부터 다시 읽어 요청한다."""
    path, cfg, root = env(tmp_path, mdb)
    live_workers(mdb)
    rid = qc_run(mdb)
    put(mdb, rid, 2, TAIL)
    real = R.alive_and_chains
    calls = {"n": 0}

    def flaky(cur, ids):
        calls["n"] += 1
        if calls["n"] == 1:
            raise DBUnavailable("시험 — 재시도 한도 초과")           # 일시 오류(2013 등)는 Db.call_with_retry 가 먼저 다시 한다 — 한도를 넘긴 경우
        if calls["n"] == 2:
            raise pymysql.err.ProgrammingError(1064, "시험 — 재시도하지 않는 MySQL 오류")
        return real(cur, ids)

    monkeypatch.setattr(R, "alive_and_chains", flaky)
    assert cyc(path, tmp_path, "--once", "--confirm") == 0
    assert st_of(tmp_path)["consecutive_failures"] == 1
    assert cyc(path, tmp_path, "--once", "--confirm") == 0
    st = st_of(tmp_path)
    assert st["consecutive_failures"] == 2 and st["round"] == 0 and st["runs"] == {} and failed_ids(mdb) == set() and len(evs(tmp_path, "cycle_failed")) == 2
    assert cyc(path, tmp_path, "--once", "--confirm") == 0
    assert failed_ids(mdb) == {2} and st_of(tmp_path)["round"] == 1 and st_of(tmp_path)["consecutive_failures"] == 0


def test_unexpected_error_restores_saved_state_counts_failure_and_halts_at_max(tmp_path, mdb, monkeypatch):
    """예상 밖 오류는 바로 멈추지 않는다 — 마지막으로 저장한 상태로 되돌리고 실패 1회 · 연속 --max-fails 번이면 HALT."""
    path, cfg, root = env(tmp_path, mdb)
    live_workers(mdb)
    rid = qc_run(mdb)
    put(mdb, rid, 2, TAIL)

    def boom(*a, **k):
        raise RuntimeError("시험용 오류")

    monkeypatch.setattr(R, "cap_per_speaker", boom)
    assert cyc(path, tmp_path, "--once", "--confirm") == 0
    assert st_of(tmp_path)["consecutive_failures"] == 1 and st_of(tmp_path)["runs"] == {} and not (tmp_path / "cy" / "HALT").exists()
    assert cyc(path, tmp_path, "--once", "--confirm") == 0
    assert cyc(path, tmp_path, "--once", "--confirm") == 5 and (tmp_path / "cy" / "HALT").is_file()
    assert failed_ids(mdb) == set()


def test_stop_marker_before_start_before_confirm_and_while_waiting(tmp_path, mdb, monkeypatch):
    """STOP: 있으면 시작하지 않는다(exit 4) · 확정 직전에 생기면 확정하지 않는다(미룸) · 기다리는 중 생기면 1초 안에 끝(exit 0)."""
    path, cfg, root = env(tmp_path, mdb)
    live_workers(mdb)
    rid = qc_run(mdb)
    put(mdb, rid, 2, TAIL)
    stop = tmp_path / "cy" / "STOP"
    stop.parent.mkdir(parents=True, exist_ok=True)
    stop.touch()
    assert cyc(path, tmp_path, "--once", "--confirm") == 4
    stop.unlink()
    real = R.plan_and_confirm

    def touch_then(*a, **k):
        stop.touch()
        return real(*a, **k)

    monkeypatch.setattr(R, "plan_and_confirm", touch_then)
    assert cyc(path, tmp_path, "--once", "--confirm") == 0
    assert evs(tmp_path, "round")[-1]["status"] == "stopped" and failed_ids(mdb) == set() and len(st_of(tmp_path)["pending"]) == 1
    stop.unlink()
    monkeypatch.setattr(R, "plan_and_confirm", real)
    naps = []

    def nap(s):
        naps.append(s)
        if len(naps) == 3:
            stop.touch()

    assert cyc(path, tmp_path, "--max-cycles", "5", "--interval-sec", "100", "--confirm", sleep=nap) == 0
    assert len(naps) == 3 and failed_ids(mdb) == {2}


def test_second_runner_and_account_mismatch_refused(tmp_path, mdb, monkeypatch):
    """같은 모드 러너 둘은 못 돈다(잠금) · 읽기·쓰기 계정이 다른 DB 면 시작하지 않는다."""
    path, cfg, root = env(tmp_path, mdb)
    lock = L.hold_lock(tmp_path / "cy" / "loop.lock")
    assert lock is not None
    try:
        assert cyc(path, tmp_path, "--once", "--confirm") == 4
    finally:
        lock.close()
    monkeypatch.setenv("RO2_HOST", "elsewhere")
    for k in ("PORT", "USER", "PASSWORD", "NAME"):
        monkeypatch.setenv(f"RO2_{k}", "3306" if k == "PORT" else "x")
    assert R.main(["--config", str(path), "--env-file", "none", "--read-prefix", "RO2_", "--state-dir", str(tmp_path / "cy"), "--once", "--confirm"]) == 4


def test_precheck_reports_blocking_and_warnings(tmp_path, mdb, capsys):
    """--precheck: 읽기 전용 · 워커 없음은 「막는 것」, squeue·재검사·기준 없음은 「경고」."""
    path, cfg, root = env(tmp_path, mdb)
    capsys.readouterr()
    assert cyc(path, tmp_path, "--precheck") == 0
    got = json.loads(capsys.readouterr().out)
    assert len(got["blocking"]) == 2 and any("squeue" in w for w in got["warnings"]) and got["markers"] == []
    live_workers(mdb)
    sq = tmp_path / "sq.txt"
    sq.write_text("1|synth-worker|RUNNING|me\n2|qc-retest|RUNNING|me\n", encoding="utf-8")
    assert cyc(path, tmp_path, "--precheck", "--squeue-file", str(sq)) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["blocking"] == [] and got["resources"]["squeue"]["retest_job"] == 1 and not any("eval_version" in w for w in got["warnings"])
    qc_run(mdb, ev="w3gpu-retest-2")                                 # 재검사가 다른 이름으로 돌면 판정이 조용히 「대기」 — 경고로 드러낸다
    assert cyc(path, tmp_path, "--precheck", "--squeue-file", str(sq)) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["resources"]["recent_eval_versions"] == ["w3gpu-retest-2"] and any("w3gpu-retest-2" in w for w in got["warnings"])
    put(mdb, qc_run(mdb), 2, TAIL)
    assert cyc(path, tmp_path, "--once") == 0
    assert any("w3gpu-retest-2" in w for w in evs(tmp_path, "round", False)[-1]["warnings"])


def test_first_open_run_and_min_run_id_default(tmp_path, mdb):
    """기본 최소 run_id = 고른 eval_version 의 열린 라운드 최소 id(끝난 옛 라운드는 은퇴 대조조차 하지 않는다) · 없으면 MAX+1."""
    path, cfg, root = env(tmp_path, mdb)
    done = qc_run(mdb, status="done", finished_ago=10)
    db = mdb
    assert db.call_with_retry(lambda cur: R.first_open_run(cur, ["w3gpu-2"])) == done + 1
    running = qc_run(mdb)
    assert db.call_with_retry(lambda cur: R.first_open_run(cur, ["w3gpu-2"])) == running
    put(mdb, done, 2, TAIL)
    put(mdb, running, 3, TAIL)
    assert R.main(["--config", str(path), "--env-file", "none", "--read-prefix", "SSGT_", "--state-dir", str(tmp_path / "cy"), "--lag-sec", "0", "--no-notify",
                   "--interval-sec", "0", "--stage0-dir", "none", "--start-at", "2000-01-01 00:00:00", "--once"], sleep=lambda s: None) == 0
    assert st_of(tmp_path, False)["min_run_id"] == running and [r["utt_id"] for r in detail(tmp_path, 1, False)["requests"]] == [3]


def test_lock_busy_is_not_failure_and_max_pending_halts(tmp_path, mdb):
    """다른 mark_bad_audio·qc_mark_retry 가 잠금을 쥐면 「잠금 대기」(미룸 · 실패 아님) → 풀리면 다음 바퀴가 요청 · 미룸이 상한을 넘으면 HALT."""
    path, cfg, root = env(tmp_path, mdb)
    live_workers(mdb)
    rid = qc_run(mdb)
    put(mdb, rid, 2, TAIL)
    other = Db(mdb.creds, 1, 5)
    assert other.advisory_lock(qm.LOCK.format(infra=INFRA))
    try:
        assert cyc(path, tmp_path, "--once", "--confirm") == 0
    finally:
        other.close()
    st = st_of(tmp_path)
    assert evs(tmp_path, "round")[-1]["status"] == "busy" and st["consecutive_failures"] == 0 and list(st["pending"]) == ["2"] and failed_ids(mdb) == set()
    assert cyc(path, tmp_path, "--once", "--confirm") == 0 and failed_ids(mdb) == {2}
    put(mdb, rid, 3, TAIL)
    put(mdb, rid, 4, TAIL)
    run(mdb, "UPDATE workers SET state='stopped'")
    assert cyc(path, tmp_path, "--once", "--confirm", "--max-pending", "1") == 5 and (tmp_path / "cy" / "HALT").is_file()


def test_selfcheck_mismatch_halts_and_keeps_watermark(tmp_path, mdb):
    """저장 판(1)으로 다시 잰 플래그가 저장값과 다르면 HALT — 워터마크는 그대로(고친 뒤 같은 행을 다시 읽는다) · 아무것도 요청하지 않는다."""
    path, cfg, root = env(tmp_path, mdb)
    live_workers(mdb)
    rid = qc_run(mdb)
    put(mdb, rid, 2, TAIL, override={"tail_flag": 0})
    assert cyc(path, tmp_path, "--once", "--confirm") == 5
    assert st_of(tmp_path)["runs"] == {} and failed_ids(mdb) == set() and evs(tmp_path, "halt")


def test_harvest_follows_worker_rejection_chain(tmp_path, mdb):
    """재합성본이 작업자 단계에서 거부(무음)되면 회수는 「합성 단계 실패 — 작업자 재시도 중」(대기) → planner 가 다시 만든 발화를 따라가 재검사 통과면 「통과」(새 utt_id = 사슬 끝)."""
    from tests.test_bad_audio import shaped_worker

    path, cfg, root = env(tmp_path, mdb)
    live_workers(mdb)
    rid = qc_run(mdb)
    put(mdb, rid, 2, TAIL, ago=600)
    assert cyc(path, tmp_path, "--once", "--confirm") == 0
    assert planner_of(cfg, mdb).tick().retry_batches == 1
    u1 = frow(mdb, 2)["retry_utt_id"]
    assert shaped_worker(cfg, mdb, {u1: "silent"}).run(once=True) == 0
    assert frow(mdb, u1)["error_kind"] == "silent_audio" and not R.is_qc_row(frow(mdb, u1))
    live_workers(mdb)
    assert cyc(path, tmp_path, "--once", "--confirm") == 0
    v = detail(tmp_path, 2)["verdicts"][0]
    assert (v["result"], v["new_utt_id"]) == ("waiting", u1) and "작업자" in v["why"] and "2" in st_of(tmp_path)["requests"]
    run(mdb, "UPDATE utt_failures SET retry_state='requested', requested_by='cli:test', requested_at=NOW() WHERE utt_id=%s", (u1,))   # 사람(또는 auto_retry)의 재시도 요청
    assert planner_of(cfg, mdb).tick().retry_batches == 1
    assert make_worker(cfg, mdb).run(once=True) == 0
    u2 = frow(mdb, u1)["retry_utt_id"]
    rt = retest_run(mdb)
    put(mdb, rt, u2, CLEAN, ago=100)
    live_workers(mdb)
    assert cyc(path, tmp_path, "--once", "--confirm") == 0
    v = detail(tmp_path, 3)["verdicts"][0]
    assert (v["result"], v["new_utt_id"]) == ("pass", u2) and st_of(tmp_path)["requests"] == {}
    got = R.refresh_status(cfg, mdb.creds, {"2": {"round": 1, "attempt": 1, "speaker_id": "s1", "kind": "tail"}})
    assert got[2]["result"] == "pass" and R.refresh_status(cfg, mdb.creds, {}) == {}


def test_ledger_mismatch_halts_and_report_failure_is_recorded(tmp_path, mdb, monkeypatch):
    """확정 뒤 원장 대조가 어긋나면 즉시 HALT(요청은 추적에 남는다) · 통계 페이지 실패는 바퀴를 막지 않고 기록만."""
    path, cfg, root = env(tmp_path, mdb)
    live_workers(mdb)
    rid = qc_run(mdb)
    put(mdb, rid, 2, TAIL)
    monkeypatch.setattr(qm, "post_check", lambda *a, **k: ["시험용 어긋남"])
    from scripts import qc_cycle_report

    def bad_build(*a, **k):
        raise OSError("시험 — 디스크")

    monkeypatch.setattr(qc_cycle_report, "build", bad_build)
    assert cyc(path, tmp_path, "--once", "--confirm") == 5
    assert (tmp_path / "cy" / "HALT").is_file() and "2" in st_of(tmp_path)["requests"] and evs(tmp_path, "report_failed")


# ---------------------------------------------------------------- sbatch 제안


SBATCH = PROJECT / "slurm" / "qc_cycle_runner.sbatch"


def test_sbatch_is_cpu_only_without_time_limit_and_mounts_storage_read_only():
    """제안 sbatch: GPU 요청 없음 · 시간 제한 없음 · 두 모드 모두 저장소 읽기 전용(쓰기는 상태 폴더만) · 확정은 깨끗한 src 만 · 바퀴마다 --once · squeue 스냅숏은 내 job 만."""
    text = SBATCH.read_text(encoding="utf-8")
    directives = [x for x in text.splitlines() if x.startswith("#SBATCH")]
    assert not [d for d in directives if "--gres" in d or "--time" in d or "-t " in d]
    assert "/data:/data:ro" in text and not re.search(r"-v /data:/data(?!:ro)", text)
    assert 'MOUNT=(-v /data:/data:ro -v "$STATE:$STATE")' in text and text.count("MOUNT=(") == 1
    assert 'status --porcelain -- src' in text and "exit 4" in text and "--once" in text and 'squeue -h -u "$(id -un)"' in text
    assert "docker image inspect" in text and "CONFIRM=\"${CONFIRM:-0}\"" in text
    assert 'EXTRA=(--stage0-dir "$STAGE0_DIR")' in text and '"${EXTRA[@]}"' in text     # 기준표는 고정 경로(「가장 최근」 자동 선택 아님)


def test_sbatch_syntax():
    """bash -n."""
    import subprocess

    assert subprocess.run(["bash", "-n", str(SBATCH)], capture_output=True).returncode == 0
