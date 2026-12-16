"""품질 평가 → 합성 재시도 연결 도구(`scripts.qc_mark_retry`, LLD §13·§8-6 v1.40) — 일회성 MySQL + 가짜 TTS.

고정하는 성질: 플래그별 선택·우선순위 · 분류 매핑(tail→truncated_audio, repeat·collapse→runaway_tail) · requested_by `qc:<run>:<종류>` ·
dry-run 무변화 · 멱등 · 건너뜀 사유(정리됨·실패·계획 중·진행 중 사슬·채택·비활성·임계판·미완료 라운드·read_error) · 한계(화자·utt 목록·--limit) ·
소리 보관(_failed_audio + audio_path) → 재시도 성공 시 작업자가 지움(v1.11) · credit·집계 정확(원장 0) · 끝 잘림 재시도 pron 치환 ·
반복 qc 플래그 사슬이 max_repeats 에서 닫힘 · 닫힌 행 채택으로 되돌림 · qc_* 표 불변 · 파일 이동 뒤 DB 실패 시 되돌림·재실행.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pymysql
import pytest

from lib import accept, repo, storage
from lib.config import AudioRejectCfg
from lib.db import Db
from lib.qc_repo import QC_TABLES
from lib.text import synth_pron
from scripts import accept_failed_audio, e2e_smoke
from scripts import qc_mark_retry as qm
from tests.conftest import PROJECT
from tests.dbkit import mk_config_dict, write_config
from tests.qckit import snapshot as table_prints
from tests.test_bad_audio import fs, ledger_ok, planner_of, rows, run, stored_files
from tests.test_synth_worker import INFRA, make_worker, setup

T = {"tail_flag": 1, "len_ratio": 0.55, "tail_missing_syl": 6}
R = {"repeat_flag": 1, "collapse_flag": 1, "repeat_unit": "가가"}        # repeat ⊂ collapse(qc_metrics)
C = {"collapse_flag": 1, "n_tok": 260, "cer": 1.4}


SUBDIRS = pytest.mark.parametrize("sub", ["", "audio"])   # 운영 config.yaml 은 infra.audio_subdir="audio"(파일 = <root>/audio/<화자>/…) — 두 배치 모두에서 고정


def sub_over(sub: str) -> dict:
    """audio_subdir 를 주는 config 덮어쓰기(빈 값 = 시험 기본 — 하위 폴더 없음)."""
    return {"infra__audio_subdir": sub} if sub else {}


def scenario(tmp_path, db, n_batches=2, n_utts=8, **over):
    """두 화자(s1 = utt 1~8, s2 = utt 9~16)의 배치를 가짜 TTS 로 전부 합성한 상태. (cfg_path, cfg, root)."""
    path, cfg, root = setup(tmp_path, db, n_batches=n_batches, n_utts=n_utts, **over)
    assert make_worker(cfg, db).run(once=True) == 0
    run(db, "UPDATE workers SET state='stopped'")
    repo.refresh_agg_daily(db, INFRA)
    assert rows(db, "SELECT COUNT(*) AS n FROM utterances WHERE status='synthesized'")[0]["n"] == n_batches * n_utts
    return path, cfg, root


def qc_round(db: Db, flags: dict[int, dict], status: str = "done", eval_version: str = "ev1", arm: str = "base", th: int = 1) -> int:
    """qc_runs 1행 + qc_samples(발화마다 측정 플래그) — qc_eval 이 쓴 것과 같은 모양을 직접 넣는다. run_id."""

    def go(cur):
        cur.execute("INSERT INTO qc_runs (eval_version, kind, arm, status) VALUES (%s, 'baseline', %s, %s)", (eval_version, arm, status))
        rid = int(cur.lastrowid)
        for uid, fl in flags.items():
            cur.execute("SELECT speaker_id FROM utterances WHERE utt_id=%s", (uid,))
            r = cur.fetchone()
            v = {"tail_flag": 0, "repeat_flag": 0, "collapse_flag": 0, "len_ratio": 0.95, "tail_missing_syl": 0, "n_tok": 40, "repeat_unit": "",
                 "cer": 0.3, "read_error": None, **fl}
            cur.execute("INSERT INTO qc_samples (run_id, utt_id, speaker_id, arm, threshold_version, tail_flag, repeat_flag, collapse_flag, len_ratio,"
                        " tail_missing_syl, n_tok, repeat_unit, cer, read_error) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                        (rid, uid, r["speaker_id"] if r else "gone", arm, th, v["tail_flag"], v["repeat_flag"], v["collapse_flag"], v["len_ratio"],
                         v["tail_missing_syl"], v["n_tok"], v["repeat_unit"], v["cer"], v["read_error"]))
        return rid

    return db.call_with_retry(go)


def cli(path, *extra):
    """scripts.qc_mark_retry 진입점."""
    return qm.main(["--config", str(path), "--env-file", "none", *extra])


def qc_prints(db: Db) -> dict:
    """qc_* 3표의 (CHECKSUM, 행 수)."""

    def q(cur, t):
        cur.execute(f"CHECKSUM TABLE `{t}`")
        ck = cur.fetchone()["Checksum"]
        cur.execute(f"SELECT COUNT(*) AS n FROM `{t}`")
        return ck, int(cur.fetchone()["n"])

    return {t: db.call_with_retry(lambda cur, t=t: q(cur, t)) for t in QC_TABLES}


def every_print(db: Db) -> dict:
    """모든 표의 지문(운영 합성 표 + qc_*)."""
    return {**table_prints(db), **qc_prints(db)}


def frow(db, uid):
    """utt_failures 한 행."""
    got = rows(db, "SELECT * FROM utt_failures WHERE utt_id=%s", (uid,))
    return got[0] if got else None


def utt(db, uid):
    """utterances 한 행."""
    return rows(db, "SELECT utt_id, batch_id, speaker_id, text_id, status, filepath, error, pron, CAST(duration_sec AS DOUBLE) AS dur"
                    " FROM utterances WHERE utt_id=%s", (uid,))[0]


def spk_agg(db) -> dict:
    """화자별 agg_speaker_bin 합(credit 성분)."""
    return {r["speaker_id"]: (round(float(r["synth_sec"]), 4), int(r["synth_utts"]), int(r["syl"]), round(float(r["cheap"]), 4), round(float(r["planned"]), 4))
            for r in rows(db, "SELECT speaker_id, SUM(synth_sec) AS synth_sec, SUM(synth_utts) AS synth_utts, SUM(synth_syllables) AS syl,"
                              " SUM(cheap_pass_unqc_sec) AS cheap, SUM(planned_sec) AS planned FROM agg_speaker_bin GROUP BY speaker_id")}


# ---------------------------------------------------------------- 선택·dry-run


def test_dry_run_changes_nothing_and_reports_by_kind(tmp_path, mdb, capsys):
    """dry-run(기본): DB(운영 표·qc_* 전부)·파일 무변화. 플래그별 선택·우선순위(tail → repeat → collapse)·분류 매핑·read_error 무시·정리된 발화 건너뜀을 출력한다.
    기본 --kinds 는 tail,repeat(QMR-04 — collapse 는 명시할 때만) — 고르지 않은 collapse 는 건수만 참고로 보인다."""
    path, cfg, root = scenario(tmp_path, mdb)
    rid = qc_round(mdb, {2: T, 3: R, 4: C, 5: {**T, **R}, 10: C, 11: {"read_error": "읽기 실패", "tail_flag": 1}, 9999: T})
    db0, fs0 = every_print(mdb), fs(root)
    assert cli(path, "--run-id", str(rid), "--json") == 0                       # 기본 = tail,repeat
    s = json.loads(capsys.readouterr().out)
    assert s["kinds"] == ["tail", "repeat"] and s["targets"] == 3 and s["by_qc_kind"] == {"repeat": 1, "tail": 2}
    assert s["unselected"] == {"collapse": {"flagged": 4, "only": 2}}             # 3·4·5·10 중 4·10 은 collapse 로만 잡혔다
    assert cli(path, "--run-id", str(rid)) == 0
    assert "고르지 않은 종류(참고 — 처리하지 않음, 고르려면 --kinds 에 명시): collapse 4건(그중 고른 종류에 안 걸려 빠지는 2건)" in capsys.readouterr().out
    assert cli(path, "--run-id", str(rid), "--kinds", "tail,repeat,collapse") == 0
    out = capsys.readouterr().out
    assert "DRY-RUN" in out and "대상 5건 (배치 2개 · 화자 2명)" in out and "--confirm" in out
    assert "collapse 2 · repeat 1 · tail 2" in out and "runaway_tail 3 · truncated_audio 2" in out
    assert "발화 없음(정리됨): 1건" in out
    assert every_print(mdb) == db0 and fs(root) == fs0
    assert cli(path, "--run-id", str(rid), "--json", "--kinds", "tail,repeat,collapse") == 0
    s = json.loads(capsys.readouterr().out)
    assert s["unselected"] == {} and s["targets"] == 5 and s["by_qc_kind"] == {"collapse": 2, "repeat": 1, "tail": 2} and s["flagged"] == {"tail": 3, "repeat": 2, "collapse": 4}
    assert s["files"]["move"] == 5 and s["files"]["bytes"] == sum(r["file_bytes"] for r in rows(mdb, "SELECT file_bytes FROM utterances WHERE utt_id IN (2,3,4,5,10)"))
    assert s["skipped"] == {"발화 없음(정리됨)": 1} and s["agg_speaker_bin"]["synth_utts"] == 5 and s["mode"].startswith("DRY")
    assert s["tail_hit_token_limit"]["0"] + s["tail_hit_token_limit"]["1"] + s["tail_hit_token_limit"]["null"] == 2
    assert every_print(mdb) == db0


@SUBDIRS
def test_confirm_marks_failed_archives_sound_and_requests_retry(tmp_path, mdb, sub):
    """--confirm: 발화 failed(실패 행 모양) · utt_failures requested + requested_by qc:<run>:<종류> + 분류 매핑 · 소리는 _failed_audio 로 옮겨 audio_path 에 기록 ·
    집계 원장 0 · 실패 고리 불변식 ⑪ · qc_* 3표 불변 · speaker_text_used 그대로."""
    path, cfg, root = scenario(tmp_path, mdb, **sub_over(sub))
    assert all(utt(mdb, u)["filepath"].startswith(f"{sub}/" if sub else "s") for u in (2, 10))
    rid = qc_round(mdb, {2: T, 3: R, 4: C, 5: {**T, **R}, 10: C})
    old = {u: utt(mdb, u) for u in (2, 3, 4, 5, 10)}
    q0 = qc_prints(mdb)
    used0 = rows(mdb, "SELECT COUNT(*) AS n FROM speaker_text_used")[0]["n"]
    assert cli(path, "--run-id", str(rid), "--confirm", "--chunk-speakers", "1", "--kinds", "tail,repeat,collapse") == 0
    want = {2: ("tail", "truncated_audio"), 3: ("repeat", "runaway_tail"), 4: ("collapse", "runaway_tail"), 5: ("tail", "truncated_audio"),
            10: ("collapse", "runaway_tail")}
    for u, (k, kind) in want.items():
        r, f = utt(mdb, u), frow(mdb, u)
        assert r["status"] == "failed" and r["filepath"] is None and r["dur"] is None
        assert (f["retry_state"], f["error_kind"], f["requested_by"]) == ("requested", kind, f"qc:{rid}:{k}")
        assert f["error"] == r["error"] and f["error"].startswith(f"{qm.ERR_HEAD[kind]}: qc {k} (run {rid}, ") and qm.QC_MARK_RE.search(f["error"])
        rel = storage.failed_relpath(old[u]["speaker_id"], old[u]["batch_id"], u)
        assert f["audio_path"] == rel and (root / rel).is_file() and not (root / old[u]["filepath"]).exists()
    assert "· also repeat+collapse" in frow(mdb, 5)["error"] and "unit '가가'" in frow(mdb, 3)["error"] and "n_tok 260, cer 1.40" in frow(mdb, 4)["error"]
    assert ledger_ok(mdb) == [] and qc_prints(mdb) == q0
    assert rows(mdb, "SELECT COUNT(*) AS n FROM speaker_text_used")[0]["n"] == used0
    inv = e2e_smoke.check_failure_invariants(mdb, expect_failed=5)
    assert inv["11_every_failure_recorded"][0], inv
    assert stored_files(root) == {r["filepath"] for r in rows(mdb, "SELECT filepath FROM utterances WHERE status='synthesized'")}
    # qc 측정 행은 그대로 발화에 JOIN 된다(발화 행은 남는다 — 상태만 failed)
    assert rows(mdb, "SELECT COUNT(*) AS n FROM qc_samples q JOIN utterances u ON u.utt_id=q.utt_id WHERE q.run_id=%s", (rid,))[0]["n"] == 5


def test_kinds_filter_and_precedence(tmp_path, mdb, capsys):
    """--kinds 로 고른 플래그만 — repeat 만 고르면 tail+repeat 발화도 repeat 로, collapse 만 고르면 repeat 발화도 collapse 로 분류한다."""
    path, cfg, root = scenario(tmp_path, mdb)
    rid = qc_round(mdb, {2: T, 3: R, 4: C, 5: {**T, **R}})
    assert cli(path, "--run-id", str(rid), "--kinds", "repeat", "--json") == 0
    s = json.loads(capsys.readouterr().out)
    assert s["targets"] == 2 and s["by_qc_kind"] == {"repeat": 2}
    assert cli(path, "--run-id", str(rid), "--kinds", "collapse,tail", "--json") == 0
    s = json.loads(capsys.readouterr().out)
    assert s["by_qc_kind"] == {"collapse": 2, "tail": 2}            # 3 = repeat 플래그지만 collapse 로, 5 = tail 이 먼저
    assert cli(path, "--run-id", str(rid), "--kinds", "collapse", "--confirm") == 0
    assert frow(mdb, 3)["requested_by"] == f"qc:{rid}:collapse" and frow(mdb, 2) is None and frow(mdb, 5)["error_kind"] == "runaway_tail"
    assert qm.parse_kinds("collapse,tail") == ("tail", "collapse") and qm.DEFAULT_KINDS == ("tail", "repeat")


def test_is_idempotent(tmp_path, mdb, capsys):
    """두 번째 실행: 대상 0(이미 failed) → 아무것도 바꾸지 않는다."""
    path, cfg, root = scenario(tmp_path, mdb)
    rid = qc_round(mdb, {2: T, 10: R})
    assert cli(path, "--run-id", str(rid), "--confirm") == 0
    db1, fs1 = every_print(mdb), fs(root)
    capsys.readouterr()
    assert cli(path, "--run-id", str(rid), "--confirm") == 0
    out = capsys.readouterr().out
    assert "대상 0건" in out and "합성 성공이 아님" in out
    assert every_print(mdb) == db1 and fs(root) == fs1


def test_skips_with_reasons(tmp_path, mdb, capsys):
    """건너뜀은 사유별로 센다: 실패 발화 · 계획 중(진행 중 배치) · 같은 문장의 재시도 진행 중 · 채택한 소리 · 비활성 화자 · 임계판 불일치.
    진행 중(status ≠ done) 라운드는 통째로 뺀다. 건너뛴 발화는 바뀌지 않는다."""
    path, cfg, root = setup(tmp_path, mdb, n_batches=2, n_utts=8)
    assert make_worker(cfg, mdb, fail_utt_ids=[6, 7]).run(once=True) == 0           # 6·7 = 작업자 실패(utt_failures none)
    items = tuple(repo.PlannedUtt(f"p{j}", "가나다라마바사아자차카타파하가나다라.", None, 18, 3.0) for j in range(2))
    repo.insert_planned_batch(mdb, repo.BatchPlan(INFRA, "s2", 1, items), cfg.config_version)   # 17·18 = 계획 중(pending 배치)
    t2 = utt(mdb, 2)["text_id"]
    run(mdb, "UPDATE utt_failures SET text_id=%s, retry_state='requested', requested_by='x' WHERE utt_id=7", (t2,))   # 2 와 같은 문장의 재시도 요청이 열림
    run(mdb, "UPDATE utt_failures SET text_id=%s, retry_state='done', retry_utt_id=1 WHERE utt_id=6", (utt(mdb, 8)["text_id"],))   # 8 과 같은 문장에 다른 성공(어긋난 상태)
    run(mdb, "INSERT INTO utt_failures (utt_id, infra_id, batch_id, speaker_id, text_id, error, error_kind, est_sec, n_syllables, failed_at, retry_state,"
             " retry_utt_id) SELECT utt_id, infra_id, batch_id, speaker_id, text_id, '채택: 들어 보니 괜찮음 | 원래: truncated audio: x', 'truncated_audio',"
             " est_sec, n_syllables, NOW(), 'done', utt_id FROM utterances WHERE utt_id=4")                  # 4 = 사람이 채택한 소리
    run(mdb, "UPDATE speakers SET active=0 WHERE speaker_id='s2'")
    rid = qc_round(mdb, {2: T, 3: T, 4: T, 7: T, 8: R, 10: R, 17: T})
    rid_th = qc_round(mdb, {5: T}, th=2)
    rid_run = qc_round(mdb, {6: T}, status="running")
    db0 = every_print(mdb)
    assert cli(path, "--run-id", str(rid), str(rid_th), str(rid_run), "--json") == 0
    s = json.loads(capsys.readouterr().out)
    assert s["targets"] == 1 and s["top_speakers"] == [["s1", 1]]                  # 3 만
    sk = s["skipped"]
    assert sk == {"발화 상태 failed(합성 성공이 아님 — 이미 실패·재시도 중·계획 중)": 1, "발화 상태 planned(합성 성공이 아님 — 이미 실패·재시도 중·계획 중)": 1,
                  "같은 문장의 재시도·채택 요청이 진행 중(requested·queued·accept_requested)": 1,
                  "사람이 채택한 소리(utt_failures 「채택: 」 — accept_failed_audio) — 다시 실패로 돌리지 않는다": 1,
                  "화자 비활성(planner 가 재시도를 거부한다)": 1, "측정 임계판 불일치(qc threshold_version ≠ 1)": 1,
                  "같은 문장에 다른 성공 발화가 있음(재시도 done)": 1}, sk
    assert [r["run_id"] for r in s["runs_excluded"]] == [rid_run] and {r["run_id"] for r in s["runs"]} == {rid, rid_th}
    assert cli(path, "--run-id", str(rid), str(rid_th), str(rid_run), "--confirm") == 0
    db1 = every_print(mdb)
    assert utt(mdb, 3)["status"] == "failed" and all(utt(mdb, u)["status"] in ("synthesized", "planned") for u in (2, 4, 5, 8, 10, 17))
    assert db1 != db0 and frow(mdb, 7)["retry_state"] == "requested" and frow(mdb, 4)["retry_state"] == "done"
    assert ledger_ok(mdb) == []


def test_eval_version_speaker_utt_file_and_limit(tmp_path, mdb, capsys):
    """--eval-version 은 그 판의 done 라운드 전부(여러 라운드의 같은 발화는 하나 — 요청자는 가장 큰 run_id) · --speaker · --utt-file(교집합) · --limit(배치 단위)."""
    path, cfg, root = scenario(tmp_path, mdb)
    r1 = qc_round(mdb, {2: T, 3: R, 10: R})
    r2 = qc_round(mdb, {2: T, 11: T}, arm="risk")
    qc_round(mdb, {12: T}, eval_version="other")
    assert cli(path, "--eval-version", "ev1", "--json") == 0
    s = json.loads(capsys.readouterr().out)
    assert s["targets"] == 4 and {r["run_id"] for r in s["runs"]} == {r1, r2}
    assert cli(path, "--eval-version", "ev1", "--speaker", "s2", "--json") == 0
    assert json.loads(capsys.readouterr().out)["top_speakers"] == [["s2", 2]]
    uf = tmp_path / "utts.txt"
    uf.write_text("# 고른 발화\n3\n10  # 주석\n\n4\n", encoding="utf-8")          # 4 는 플래그가 없어 교집합에서 빠진다
    assert cli(path, "--eval-version", "ev1", "--utt-file", str(uf), "--json") == 0
    assert json.loads(capsys.readouterr().out)["targets"] == 2
    assert cli(path, "--eval-version", "ev1", "--limit", "1", "--json") == 0
    s = json.loads(capsys.readouterr().out)
    assert s["targets"] == 2 and s["limited"] == 2 and s["top_speakers"] == [["s1", 2]]   # 첫 배치(s1: 2·3) 전부 + 나머지는 다음 실행
    capsys.readouterr()
    assert cli(path, "--eval-version", "ev1", "--limit", "1") == 0
    assert "--limit 로 이번에 미룬 대상 2건" in capsys.readouterr().out
    assert cli(path, "--eval-version", "ev1", "--confirm") == 0
    assert frow(mdb, 2)["requested_by"] == f"qc:{r2}:tail" and frow(mdb, 3)["requested_by"] == f"qc:{r1}:repeat"
    assert frow(mdb, 12) is None


# ---------------------------------------------------------------- 재시도까지 (planner + 가짜 TTS)


@SUBDIRS
def test_retry_success_restores_credit_cleans_archive_and_substitutes_pron(tmp_path, mdb, sub):
    """confirm → planner tick(재시도 배치) → 작업자 성공: 원래 행 done·audio_path NULL·보관 소리 삭제(v1.11) · 새 발화 synthesized ·
    끝 잘림 재시도 pron 은 `synth_pron(pron, periods_qe)`(반복은 그대로) · 집계 원장 0 · 화자 credit 이 처음과 같다(같은 길이로 다시 합성) · qc_* 불변."""
    path, cfg, root = scenario(tmp_path, mdb, planner__pron_punct="periods_qe", **sub_over(sub))
    pron_old = {}
    for u in (2, 3):
        text = rows(mdb, "SELECT text FROM utterances WHERE utt_id=%s", (u,))[0]["text"]
        pron_old[u] = text[:6] + ". " + text[6:12] + "? " + text[12:]                # 옛 pron(치환 전) — 음절 수는 그 발화의 text 와 같다
        run(mdb, "UPDATE utterances SET pron=%s WHERE utt_id=%s", (pron_old[u], u))
    agg0 = spk_agg(mdb)
    rid = qc_round(mdb, {2: T, 3: R})
    q0 = qc_prints(mdb)
    assert cli(path, "--run-id", str(rid), "--json") == 0                        # dry-run 이 치환 여부를 미리 보인다
    assert cli(path, "--run-id", str(rid), "--confirm") == 0
    arch = {u: frow(mdb, u)["audio_path"] for u in (2, 3)}
    assert all((root / p).is_file() for p in arch.values())
    mid = spk_agg(mdb)
    assert mid["s1"][1] == agg0["s1"][1] - 2 and mid["s1"][0] < agg0["s1"][0]   # 재시도 성공 전: 옛 발화는 합성 집합·credit 에서 빠져 있다
    assert all(utt(mdb, u)["status"] == "failed" for u in (2, 3))
    rep = planner_of(cfg, mdb).tick()
    assert (rep.retry_requested, rep.retry_batches, rep.retry_utts, rep.retry_refused, rep.retry_pron_commas) == (2, 1, 2, 0, 1)
    new = {u: frow(mdb, u)["retry_utt_id"] for u in (2, 3)}
    assert utt(mdb, new[2])["pron"] == synth_pron(pron_old[2], "periods_qe") != pron_old[2]
    assert utt(mdb, new[3])["pron"] == pron_old[3]                                # 반복·붕괴(runaway_tail)는 같은 입력 · 새 seed
    assert make_worker(cfg, mdb).run(once=True) == 0
    for u in (2, 3):
        f = frow(mdb, u)
        assert (f["retry_state"], f["audio_path"]) == ("done", None) and not (root / arch[u]).exists()
        assert utt(mdb, new[u])["status"] == "synthesized" and (root / utt(mdb, new[u])["filepath"]).is_file()
    assert ledger_ok(mdb) == [] and spk_agg(mdb) == agg0 and qc_prints(mdb) == q0
    inv = e2e_smoke.check_failure_invariants(mdb, expect_failed=2, expect_retried=2)
    assert all(v[0] for v in inv.values()), inv
    st = qm.status(mdb.creds, cfg, [rid], None)
    assert st["by_kind"] == {"repeat": {"retry_ok": 1}, "tail": {"retry_ok": 1}} and sorted(st["retry_ok_utt_ids"]) == sorted(new.values())


def test_repeated_qc_flags_close_chain_and_keep_sound(tmp_path, mdb, capsys):
    """같은 문장이 재시도 뒤에도 매번 끝 잘림으로 측정되면(재측정 → 다시 이 도구) 원래 1 + 재시도 2 = 3번째에 planner 가 「재시도 불가: 반복 실패」로 닫는다.
    재시도 결과였던 발화는 건너뛰지 않는다(원래 행 done → failed_again). 닫힌 행의 보관 소리는 남아 실패 탭에서 들을 수 있다. dry-run 이 닫힘을 미리 센다."""
    path, cfg, root = scenario(tmp_path, mdb)
    cur = 2
    for _round in range(2):
        rid = qc_round(mdb, {cur: T})
        assert cli(path, "--run-id", str(rid), "--confirm") == 0
        assert planner_of(cfg, mdb).tick().retry_batches == 1
        assert make_worker(cfg, mdb).run(once=True) == 0
        prev, cur = cur, frow(mdb, cur)["retry_utt_id"]
        assert frow(mdb, prev)["retry_state"] == "done" and utt(mdb, cur)["status"] == "synthesized"
    rid = qc_round(mdb, {cur: T})
    capsys.readouterr()
    assert cli(path, "--run-id", str(rid), "--json") == 0
    s = json.loads(capsys.readouterr().out)
    assert s["will_close_now"] == 1 and s["retry_links_to_close"] == 1
    assert cli(path, "--run-id", str(rid), "--confirm") == 0
    assert frow(mdb, prev)["retry_state"] == "failed_again"
    rep = planner_of(cfg, mdb).tick()
    assert (rep.retry_batches, rep.retry_refused) == (0, 1)
    f = frow(mdb, cur)
    assert f["retry_state"] == "failed_again" and f["retry_utt_id"] is None
    assert f["error"].startswith("재시도 불가: 반복 실패(truncated_audio) | 원래: truncated audio: qc tail (run ")
    assert (root / f["audio_path"]).is_file()
    assert ledger_ok(mdb) == []
    inv = e2e_smoke.check_failure_invariants(mdb)
    assert all(v[0] for v in inv.values()), inv
    st = qm.status(mdb.creds, cfg, None, "ev1")
    assert st["by_kind"]["tail"] == {"closed": 1, "retry_bad": 2} and st["closed_reasons"] == {"반복 실패(truncated_audio)": 1}


@SUBDIRS
@pytest.mark.parametrize("flags,kind", [(T, "truncated_audio"), (R, "runaway_tail")])
def test_closed_row_can_be_accepted_back(tmp_path, mdb, monkeypatch, flags, kind, sub):
    """측정 오탐(받아쓰기 탓)으로 닫힌 행은 `accept_failed_audio` 로 되돌릴 수 있다 — 보관 소리가 정식 위치로 돌아가 synthesized,
    배치·화자 집계가 처음과 같고 원장 0. (max_repeats=1 로 첫 요청에서 바로 닫히게 한다.)"""
    monkeypatch.setattr(accept, "LOG_PATH", tmp_path / "accept.log")             # 판단 기록은 시험 폴더에(저장소 output/ 를 건드리지 않는다)
    monkeypatch.setattr(accept_failed_audio, "LOG_PATH", tmp_path / "accept.log")
    over = {"synth_worker__audio_reject": {**vars(AudioRejectCfg()), "max_repeats": 1}, **sub_over(sub)}
    path, cfg, root = scenario(tmp_path, mdb, **over)
    before = utt(mdb, 3)
    agg0 = spk_agg(mdb)
    b0 = rows(mdb, "SELECT n_ok, n_failed, file_bytes FROM batches WHERE batch_id=%s", (before["batch_id"],))[0]
    rid = qc_round(mdb, {3: flags})
    assert cli(path, "--run-id", str(rid), "--confirm") == 0
    assert planner_of(cfg, mdb).tick().retry_refused == 1
    f = frow(mdb, 3)
    assert f["retry_state"] == "failed_again" and f["error_kind"] == kind and f["error"].startswith("재시도 불가: 반복 실패(")
    code = accept_failed_audio.main(["--config", str(path), "--env-file", "none", "--utt-id", "3", "--reason", "qc 받아쓰기 오탐", "--confirm"])
    assert code == 0
    after = utt(mdb, 3)
    assert after["status"] == "synthesized" and after["filepath"] == before["filepath"] and (root / after["filepath"]).is_file()
    assert frow(mdb, 3)["error"].startswith("채택: qc 받아쓰기 오탐 | 원래: ")
    assert rows(mdb, "SELECT n_ok, n_failed, file_bytes FROM batches WHERE batch_id=%s", (before["batch_id"],))[0] == b0
    assert spk_agg(mdb) == agg0 and ledger_ok(mdb) == []
    k = "tail" if kind == "truncated_audio" else "repeat"
    assert qm.status(mdb.creds, cfg, [rid], None)["by_kind"] == {k: {"accepted": 1}}     # 채택 뒤에도 에러 본문 표식으로 이 도구의 행을 찾는다


# ---------------------------------------------------------------- 실패·재실행·거부


def test_db_failure_moves_sound_back_then_rerun_finishes(tmp_path, mdb, monkeypatch):
    """chunk 의 소리를 옮긴 뒤 DB 트랜잭션이 깨지면 그 chunk 는 롤백되고 옮긴 소리는 제자리로 돌아온다(exit 5 · DB·파일 무변화).
    고친 뒤 다시 실행하면 끝난다 — 원장 0."""
    path, cfg, root = scenario(tmp_path, mdb)
    rid = qc_round(mdb, {2: T, 10: R})
    db0, fs0 = every_print(mdb), fs(root)
    with monkeypatch.context() as m:
        def boom(cur, infra, days=None):
            raise RuntimeError("적용 도중 사고")
        m.setattr(repo, "refresh_agg_daily_cur", boom)
        assert cli(path, "--run-id", str(rid), "--confirm") == 5
    assert every_print(mdb) == db0 and fs(root) == fs0
    assert cli(path, "--run-id", str(rid), "--confirm") == 0
    assert ledger_ok(mdb) == [] and all(frow(mdb, u)["audio_path"] for u in (2, 10))


def test_rerun_after_move_without_db_uses_archived_sound(tmp_path, mdb, capsys):
    """이전 실행이 소리를 옮기고 DB 전에 죽었으면(되돌림도 못 함) 원래 자리는 비고 보관 위치에 있다 — 다시 실행하면 「이미 옮김」으로 그 경로를 기록한다."""
    path, cfg, root = scenario(tmp_path, mdb)
    u2 = utt(mdb, 2)
    rel = storage.failed_relpath(u2["speaker_id"], u2["batch_id"], 2)
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    os.replace(root / u2["filepath"], root / rel)
    rid = qc_round(mdb, {2: T})
    assert cli(path, "--run-id", str(rid), "--json") == 0
    assert json.loads(capsys.readouterr().out)["files"] == {"move": 0, "bytes": 0, "already_archived": 1, "missing": 0}
    assert cli(path, "--run-id", str(rid), "--confirm", "--json") == 0
    s = json.loads(capsys.readouterr().out)
    assert s["result"]["files"]["already_archived"] == 1 and frow(mdb, 2)["audio_path"] == rel and ledger_ok(mdb) == []


def test_refuses_when_archive_slot_taken_or_lock_held(tmp_path, mdb, capsys):
    """보관 위치에 이미 다른 파일이 있으면(원래 소리도 있음) 덮어쓰지 않고 아무것도 안 한다(exit 4). mark_bad_audio 잠금이 잡혀 있어도 exit 4."""
    path, cfg, root = scenario(tmp_path, mdb)
    u2 = utt(mdb, 2)
    slot = root / storage.failed_relpath(u2["speaker_id"], u2["batch_id"], 2)
    slot.parent.mkdir(parents=True, exist_ok=True)
    slot.write_bytes(b"other")
    rid = qc_round(mdb, {2: T})
    db0 = every_print(mdb)
    assert cli(path, "--run-id", str(rid), "--confirm") == 4
    assert "보관 위치에 이미 파일이 있음" in capsys.readouterr().out and every_print(mdb) == db0
    slot.unlink()
    holder = Db(mdb.creds, 1, 5)
    try:
        assert holder.advisory_lock(f"mark_bad_audio:{INFRA}")
        assert cli(path, "--run-id", str(rid), "--confirm") == 4
        assert every_print(mdb) == db0 and (root / u2["filepath"]).is_file()
    finally:
        holder.close()


def test_cli_errors_and_missing_qc_tables(tmp_path, mdb, monkeypatch):
    """설정·인자 오류는 exit 2(잘못된 --kinds · 0 이하 한계 · --status+--confirm · 빈/잘못된 목록 파일). qc 표를 읽을 수 없으면 exit 4."""
    path, cfg, root = scenario(tmp_path, mdb, n_batches=1, n_utts=4)
    assert cli(path, "--run-id", "1", "--kinds", "leak") == 2
    assert cli(path, "--run-id", "1", "--limit", "0") == 2 and cli(path, "--run-id", "1", "--chunk-speakers", "0") == 2
    assert cli(path, "--run-id", "1", "--status", "--confirm") == 2
    empty = tmp_path / "empty.txt"
    empty.write_text("# 없음\n", encoding="utf-8")
    bad = tmp_path / "bad.txt"
    bad.write_text("12\nabc\n", encoding="utf-8")
    assert cli(path, "--run-id", "1", "--utt-file", str(empty)) == 2 and cli(path, "--run-id", "1", "--utt-file", str(bad)) == 2
    assert cli(path, "--run-id", "1", "--speakers-file", str(empty)) == 2
    assert cli(path, "--run-id", "1", "--utt-file", str(tmp_path / "nope.txt")) == 2

    def no_table(cur, *a):
        raise pymysql.err.ProgrammingError(1146, "Table 'qc_runs' doesn't exist")

    assert cli(path, "--run-id", "999") == 0                                       # 없는 라운드 — 입력 0, 아무것도 안 한다
    monkeypatch.setattr(qm, "select_runs", no_table)
    assert cli(path, "--run-id", "1") == 4


def test_status_and_plan_exit_4_without_qc_tables_or_grant(tmp_path, fresh_db, monkeypatch, caplog):
    """qc 표를 읽을 수 없으면 계획(dry-run)과 `--status` 모두 exit 4(traceback 없이 — QMR-01): ① 읽기 권한 없음(1142 — qc_* 만 뺀 표 단위 SELECT 계정)
    ② 표 없음(1146 — 스키마 v8 이행 전처럼 qc_* 를 지운 DB). 대조군: 같은 계정이 qc_* 권한을 받으면 둘 다 exit 0."""
    import uuid

    root = tmp_path / "store"
    root.mkdir()
    path, _cfg = write_config(tmp_path / "c.yaml", mk_config_dict(root, INFRA))
    db = fresh_db
    name = db.creds.database
    user, pw = f"qmr_{uuid.uuid4().hex[:8]}", uuid.uuid4().hex
    tables = [r["t"] for r in rows(db, "SELECT TABLE_NAME AS t FROM information_schema.TABLES WHERE TABLE_SCHEMA=%s", (name,))]
    run(db, f"CREATE USER '{user}'@'%' IDENTIFIED BY '{pw}'")
    try:
        for t in tables:
            if t not in QC_TABLES:
                run(db, f"GRANT SELECT ON `{name}`.`{t}` TO '{user}'@'%'")
        with monkeypatch.context() as m:
            m.setenv("SSGT_USER", user)
            m.setenv("SSGT_PASSWORD", pw)
            caplog.clear()
            assert cli(path, "--run-id", "1", "--status") == 4 and cli(path, "--run-id", "1") == 4
            assert caplog.text.count("qc 표를 읽을 수 없다") == 2 and "1142" in caplog.text
            for t in QC_TABLES:
                run(db, f"GRANT SELECT ON `{name}`.`{t}` TO '{user}'@'%'")
            assert cli(path, "--run-id", "1", "--status") == 0 and cli(path, "--run-id", "1") == 0   # 대조군 — 권한이 있으면 통과
    finally:
        run(db, f"DROP USER '{user}'@'%'")
    for t in ("qc_speaker_roll", "qc_samples", "qc_runs"):
        run(db, f"DROP TABLE {t}")
    caplog.clear()
    assert cli(path, "--run-id", "1", "--status") == 4 and cli(path, "--eval-version", "ev1") == 4
    assert caplog.text.count("qc 표를 읽을 수 없다") == 2 and "1146" in caplog.text


def test_db_unavailable_is_exit_3(tmp_path, mdb, monkeypatch):
    """DB 불가(DBUnavailable)는 계획·진행 확인·처리 어디서 나도 exit 3(traceback 없이)."""
    from lib.errors import DBUnavailable

    path, cfg, root = scenario(tmp_path, mdb, n_batches=1, n_utts=4)
    rid = qc_round(mdb, {2: T})

    def down(*a, **k):
        raise DBUnavailable("연결 불가")

    with monkeypatch.context() as m:
        m.setattr(qm, "run_qc_plan", down)
        assert cli(path, "--run-id", str(rid)) == 3
    with monkeypatch.context() as m:
        m.setattr(qm, "status", down)
        assert cli(path, "--run-id", str(rid), "--status") == 3
    with monkeypatch.context() as m:
        m.setattr(qm, "confirm", down)
        assert cli(path, "--run-id", str(rid), "--confirm") == 3
    assert utt(mdb, 2)["status"] == "synthesized"


def test_more_skip_reasons(tmp_path, mdb, capsys):
    """건너뜀 사유(나머지): 다른 인프라 · 길이 없음 · 화자 행 없음 · 빈 문장 — planner 가 거부하거나 역연산을 할 수 없는 발화는 바꾸지 않는다."""
    path, cfg, root = scenario(tmp_path, mdb)
    run(mdb, "UPDATE utterances SET infra_id='other-infra' WHERE utt_id=2")
    run(mdb, "UPDATE utterances SET text='' WHERE utt_id=4")                       # s1 배치 — 같은 배치에 길이 없는 발화를 두지 않는다(역연산 계산이 깨진다)
    run(mdb, "UPDATE utterances SET duration_sec=NULL WHERE utt_id=12")             # s2 배치
    run(mdb, "DELETE FROM speakers WHERE speaker_id='s2'")
    rid = qc_round(mdb, {2: T, 4: R, 10: R, 12: T})
    db0 = every_print(mdb)
    assert cli(path, "--run-id", str(rid), "--confirm", "--json") == 0
    s = json.loads(capsys.readouterr().out)
    assert s["targets"] == 0 and s["skipped"] == {"다른 인프라의 발화": 1, "발화 길이(duration_sec) 없음": 1,
                                                  "문장이 비었다(planner 가 재시도를 거부한다)": 1, "화자 정보 없음(planner 가 재시도를 거부한다)": 1}
    assert every_print(mdb) == db0


def test_move_error_moves_back_and_stops_before_db(tmp_path, mdb, monkeypatch):
    """chunk 안에서 소리 하나를 옮기지 못하면 이미 옮긴 소리를 제자리로 되돌리고 DB 는 건드리지 않는다(exit 5)."""
    path, cfg, root = scenario(tmp_path, mdb)
    rid = qc_round(mdb, {2: T, 3: T})
    db0, fs0 = every_print(mdb), fs(root)
    real = os.replace

    def flaky(a, b):
        if str(b).endswith("/3.flac") and "_failed_audio" in str(b):
            raise OSError("디스크 오류(시험)")
        return real(a, b)

    with monkeypatch.context() as m:
        m.setattr(qm.os, "replace", flaky)
        assert cli(path, "--run-id", str(rid), "--confirm") == 5
    assert every_print(mdb) == db0 and fs(root) == fs0


def test_move_back_failure_then_rerun_recovers(tmp_path, mdb, monkeypatch, capsys):
    """DB 가 실패했는데 옮긴 소리를 되돌리지도 못하면 exit 5(`moved_back_failed`) — DB 는 롤백, 소리는 보관 위치에 남는다.
    고친 뒤 다시 실행하면 「이미 옮김」으로 이어서 끝난다(원장 0, audio_path 기록)."""
    path, cfg, root = scenario(tmp_path, mdb)
    rid = qc_round(mdb, {2: T})
    db0 = every_print(mdb)
    real = os.replace

    def no_back(a, b):
        if "_failed_audio" in str(a):
            raise OSError("되돌림 실패(시험)")
        return real(a, b)

    def boom(cur, infra, days=None):
        raise RuntimeError("적용 도중 사고")

    with monkeypatch.context() as m:
        m.setattr(qm.os, "replace", no_back)
        m.setattr(repo, "refresh_agg_daily_cur", boom)
        assert cli(path, "--run-id", str(rid), "--confirm", "--json") == 5
    s = json.loads(capsys.readouterr().out)
    assert s["result"]["files"]["moved_back_failed"] == 1 and every_print(mdb) == db0
    u2 = utt(mdb, 2)
    rel = storage.failed_relpath(u2["speaker_id"], u2["batch_id"], 2)
    assert (root / rel).is_file() and not (root / u2["filepath"]).exists()
    assert cli(path, "--run-id", str(rid), "--confirm", "--json") == 0
    assert json.loads(capsys.readouterr().out)["result"]["files"]["already_archived"] == 1
    assert frow(mdb, 2)["audio_path"] == rel and ledger_ok(mdb) == []


def test_refuses_linked_or_non_file_archive_slot(tmp_path, mdb, capsys):
    """보관 경로에 심볼릭 링크가 있거나(`_failed_audio` 자체가 링크) 그 자리가 일반 파일이 아니면(폴더) 거부(exit 4) — 아무것도 바꾸지 않는다."""
    path, cfg, root = scenario(tmp_path, mdb)
    rid = qc_round(mdb, {2: T})
    db0, fs0 = every_print(mdb), fs(root)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (root / "_failed_audio").symlink_to(elsewhere, target_is_directory=True)
    assert cli(path, "--run-id", str(rid), "--confirm") == 4
    assert "보관 경로 거부" in capsys.readouterr().out and every_print(mdb) == db0
    (root / "_failed_audio").unlink()
    u2 = utt(mdb, 2)
    (root / storage.failed_relpath(u2["speaker_id"], u2["batch_id"], 2)).mkdir(parents=True)
    assert cli(path, "--run-id", str(rid), "--confirm") == 4
    assert "보관 경로가 일반 파일이 아님" in capsys.readouterr().out and every_print(mdb) == db0 and fs(root) == fs0


def test_status_reports_progress(tmp_path, mdb, capsys):
    """--status: 이 도구가 만든 행만(에러 표식) 라운드·종류·상태별로 센다 — 요청 직후는 requested, 다른 도구의 행은 세지 않는다. 읽기만 한다."""
    path, cfg, root = scenario(tmp_path, mdb)
    rid = qc_round(mdb, {2: T, 10: R})
    assert cli(path, "--run-id", str(rid), "--confirm") == 0
    db1 = every_print(mdb)
    capsys.readouterr()
    assert cli(path, "--run-id", str(rid), "--status", "--json") == 0
    st = json.loads(capsys.readouterr().out)
    assert st["by_kind"] == {"repeat": {"requested": 1}, "tail": {"requested": 1}} and st["retry_ok_utts"] == 0
    assert cli(path, "--run-id", str(rid + 1), "--status", "--json") == 0      # 다른 라운드 — 0
    assert json.loads(capsys.readouterr().out)["by_kind"] == {}
    assert cli(path, "--run-id", str(rid), "--status") == 0
    assert "재시도 성공 발화 0건" in capsys.readouterr().out
    assert every_print(mdb) == db1


def test_entrypoint_subprocess_dry_run(tmp_path, mdb):
    """실제 진입점(`python -m scripts.qc_mark_retry`)을 서브프로세스로 — dry-run JSON, DB·파일 무변화."""
    path, cfg, root = scenario(tmp_path, mdb, n_batches=1, n_utts=4)
    rid = qc_round(mdb, {2: T, 3: R})
    db0, fs0 = every_print(mdb), fs(root)
    out = subprocess.run([sys.executable, "-m", "scripts.qc_mark_retry", "--config", str(path), "--env-file", "none", "--run-id", str(rid), "--json"],
                         cwd=PROJECT / "src", capture_output=True, text=True, timeout=120, env={**os.environ, "PYTHONPATH": str(PROJECT / "src")})
    assert out.returncode == 0, out.stderr
    s = json.loads(out.stdout)
    assert s["targets"] == 2 and s["by_error_kind"] == {"runaway_tail": 1, "truncated_audio": 1}
    assert every_print(mdb) == db0 and fs(root) == fs0


def test_error_text_classifies_back_to_mapped_kind():
    """에러 문자열의 머리가 `failures.classify_error` 로 매핑한 분류로 되돌아오고, 본문 표식(QC_MARK_RE)이 원래 에러 뒤에서도 읽힌다."""
    from lib.failures import classify_error

    for k, kind in qm.ERROR_KIND.items():
        f = qm.Flagged(1, "s", {k: 7}, {k: {"len_ratio": None, "tail_missing_syl": 3, "repeat_unit": "아", "n_tok": 300, "cer": None}})
        e = qm.error_text(k, f, qm.QC_KINDS, None)
        assert classify_error(e) == kind and qm.QC_MARK_RE.search("재시도 불가: 반복 실패(x) | 원래: " + e).group(2, 3) == (k, "7")


# ---------------------------------------------------------------- --keep-file (품질 순환 설계 D-2 ⓐ · KPI-CY-04) · 작업자 삭제 억제 옵션


def _ledger(p) -> list[dict]:
    """저널(JSON Lines) 줄."""
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


@SUBDIRS
def test_keep_file_mode_no_move(tmp_path, mdb, capsys, sub):
    """--keep-file: dry-run 은 무변화·저널 없음. confirm 은 소리를 **옮기지도 지우지도 않고**(파일 집합 불변 · `_failed_audio` 없음) utt_failures.audio_path=NULL ·
    DB 쪽 효과(failed·requested·원장 0)는 종전과 같다 · 저널에 원래 경로(before_db)와 확인 줄(applied). 재시도가 **성공해도** 작업자가 옛 파일을 지우지 않는다(audio_path NULL 이라 고를 행이 없다)."""
    path, cfg, root = scenario(tmp_path, mdb, **sub_over(sub))
    rid = qc_round(mdb, {2: T, 3: R, 10: T})
    old = {u: utt(mdb, u) for u in (2, 3, 10)}
    ledger = tmp_path / "keep.jsonl"
    db0, fs0 = every_print(mdb), fs(root)
    assert cli(path, "--run-id", str(rid), "--keep-file", "--keep-ledger", str(ledger), "--json") == 0       # dry-run
    s = json.loads(capsys.readouterr().out)
    assert s["keep_file"] is True and s["files"]["keep"] == 3 and s["files"]["move"] == 0 and s["files"]["keep_bytes"] > 0 and s["blockers"] == []
    assert every_print(mdb) == db0 and fs(root) == fs0 and not ledger.exists()
    assert cli(path, "--run-id", str(rid), "--keep-file", "--keep-ledger", str(ledger)) == 0
    assert "--keep-file — 옮기지 않고 원래 자리에 둔다" in capsys.readouterr().out and every_print(mdb) == db0
    assert cli(path, "--run-id", str(rid), "--keep-file", "--keep-ledger", str(ledger), "--confirm", "--chunk-speakers", "1", "--json") == 0
    res = json.loads(capsys.readouterr().out)["result"]
    assert res["files"].get("moved", 0) == 0 and res["files"]["kept"] == 3 and res["ledger_mismatches"] == []
    assert fs(root) == fs0 and not (root / "_failed_audio").exists()                    # 파일 삭제·이동·덮어쓰기 0 (KPI-CY-04)
    for u in (2, 3, 10):
        r, f = utt(mdb, u), frow(mdb, u)
        assert r["status"] == "failed" and r["filepath"] is None                        # DB 효과는 종전과 같다
        assert f["retry_state"] == "requested" and f["audio_path"] is None and f["requested_by"].startswith(f"qc:{rid}:")
        assert (root / old[u]["filepath"]).is_file()
    assert ledger_ok(mdb) == []
    lines = _ledger(ledger)
    before = {ln["utt_id"]: ln for ln in lines if ln["phase"] == "before_db"}
    assert set(before) == {2, 3, 10} and all(before[u]["filepath"] == old[u]["filepath"] and before[u]["file_state"] == "ok" for u in before)
    assert sorted(u for ln in lines if ln["phase"] == "applied" for u in ln["utt_ids"]) == [2, 3, 10] and len(lines) == 3 + 2    # 화자 2명 = chunk 2개 → 확인 줄 2
    # 재시도 → 성공: 옛 파일은 그대로 남는다
    rep = planner_of(cfg, mdb).tick()
    assert (rep.retry_requested, rep.retry_utts) == (3, 3)
    assert make_worker(cfg, mdb).run(once=True) == 0
    for u in (2, 3, 10):
        f = frow(mdb, u)
        assert (f["retry_state"], f["audio_path"]) == ("done", None) and (root / old[u]["filepath"]).is_file()
        assert utt(mdb, f["retry_utt_id"])["status"] == "synthesized"
    assert ledger_ok(mdb) == [] and {p for p, _ in fs(root)} >= {p for p, _ in fs0}      # 원래 파일 전부 남아 있다


def test_keep_file_default_off_output_unchanged(tmp_path, mdb, capsys):
    """--keep-file 을 안 주면 요약 JSON 에 keep_file·keep 키가 없다(종전 모양 그대로)."""
    path, cfg, root = scenario(tmp_path, mdb, n_batches=1, n_utts=4)
    rid = qc_round(mdb, {2: T})
    assert cli(path, "--run-id", str(rid), "--json") == 0
    s = json.loads(capsys.readouterr().out)
    assert "keep_file" not in s and s["files"] == {"move": 1, "bytes": s["files"]["bytes"], "already_archived": 0, "missing": 0}


def test_keep_file_cli_errors_and_ledger_failure_aborts_before_db(tmp_path, mdb):
    """--keep-ledger 만 · --status 와 --keep-file 은 exit 2. 저널을 쓸 수 없으면(경로가 폴더) DB·파일을 바꾸기 전에 exit 5."""
    path, cfg, root = scenario(tmp_path, mdb, n_batches=1, n_utts=4)
    rid = qc_round(mdb, {2: T})
    assert cli(path, "--run-id", str(rid), "--keep-ledger", str(tmp_path / "x.jsonl")) == 2
    assert cli(path, "--run-id", str(rid), "--status", "--keep-file") == 2
    db0, fs0 = every_print(mdb), fs(root)
    bad = tmp_path / "isdir"
    bad.mkdir()
    assert cli(path, "--run-id", str(rid), "--keep-file", "--keep-ledger", str(bad), "--confirm") == 5
    assert every_print(mdb) == db0 and fs(root) == fs0


def test_keep_file_missing_source_and_no_archive_slot_check(tmp_path, mdb):
    """원래 자리에 소리가 없으면 keep 이 아니라 missing 으로 센다(저널에 file_state=missing). 보관 위치에 이미 파일이 있어도 --keep-file 은 거부하지 않는다(옮기지 않으므로)."""
    path, cfg, root = scenario(tmp_path, mdb, n_batches=1, n_utts=4)
    u2, u3 = utt(mdb, 2), utt(mdb, 3)
    (root / u2["filepath"]).unlink()
    slot = root / storage.failed_relpath(u3["speaker_id"], u3["batch_id"], 3)
    slot.parent.mkdir(parents=True, exist_ok=True)
    slot.write_bytes(b"x")
    rid = qc_round(mdb, {2: T, 3: T})
    ledger = tmp_path / "k.jsonl"
    assert cli(path, "--run-id", str(rid), "--keep-file", "--keep-ledger", str(ledger), "--confirm") == 0
    got = {ln["utt_id"]: ln["file_state"] for ln in _ledger(ledger) if ln["phase"] == "before_db"}
    assert got == {2: "missing", 3: "ok"} and slot.read_bytes() == b"x" and (root / u3["filepath"]).is_file()
    assert ledger_ok(mdb) == []


@pytest.mark.parametrize("keep", [False, True])
def test_synth_worker_keep_retired_audio_option(tmp_path, mdb, caplog, keep):
    """작업자 옵션 `synth_worker.keep_retired_audio`: 켜면(true) 이동 모드로 보관된 옛 소리를 재시도가 성공해도 지우지 않는다(DB audio_path 는 종전대로 NULL · 로그에 경로).
    기본(꺼짐)은 종전대로 지운다."""
    import logging

    path, cfg, root = scenario(tmp_path, mdb, **({"synth_worker__keep_retired_audio": True} if keep else {}))
    assert cfg.synth_worker.keep_retired_audio is keep
    rid = qc_round(mdb, {2: T})
    assert cli(path, "--run-id", str(rid), "--confirm") == 0
    arch = frow(mdb, 2)["audio_path"]
    assert (root / arch).is_file()
    assert planner_of(cfg, mdb).tick().retry_utts == 1
    with caplog.at_level(logging.INFO):
        caplog.clear()
        assert make_worker(cfg, mdb).run(once=True) == 0
    f = frow(mdb, 2)
    assert (f["retry_state"], f["audio_path"]) == ("done", None)
    assert (root / arch).exists() is keep
    assert any("[keep_retired_audio]" in r.getMessage() and arch in r.getMessage() for r in caplog.records) is keep
    assert ledger_ok(mdb) == []






def qc_round_x(db: Db, rows_: dict[int, dict], th: int = 1, eval_version: str = "ev1") -> int:
    """qc_runs 1행(done) + qc_samples — 플래그 6개·cer·asr_text 를 모두 정한다(기본: 다 꺼짐 · cer 0.05 · 글 없음). run_id."""

    def go(cur):
        cur.execute("INSERT INTO qc_runs (eval_version, kind, arm, status, design) VALUES (%s, 'baseline', 'base', 'done', %s)",
                    (eval_version, json.dumps({"threshold_version": th})))
        rid = int(cur.lastrowid)
        for uid, fl in rows_.items():
            cur.execute("SELECT speaker_id FROM utterances WHERE utt_id=%s", (uid,))
            r = cur.fetchone()
            v = {"tail_flag": 0, "repeat_flag": 0, "collapse_flag": 0, "empty_flag": 0, "bad_flag": 0, "leak_flag": 0, "len_ratio": 0.95, "tail_missing_syl": 0,
                 "n_tok": 40, "repeat_unit": "", "cer": 0.05, "asr_text": None, **fl}
            v["bad_flag"] = fl.get("bad_flag", int(v["cer"] is not None and v["cer"] > 0.2))
            cur.execute("INSERT INTO qc_samples (run_id, utt_id, speaker_id, arm, threshold_version, tail_flag, repeat_flag, collapse_flag, empty_flag, bad_flag, leak_flag,"
                        " len_ratio, tail_missing_syl, n_tok, repeat_unit, cer, asr_text) VALUES (%s, %s, %s, 'base', %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                        (rid, uid, r["speaker_id"] if r else "gone", th, v["tail_flag"], v["repeat_flag"], v["collapse_flag"], v["empty_flag"], v["bad_flag"],
                         v["leak_flag"], v["len_ratio"], v["tail_missing_syl"], v["n_tok"], v["repeat_unit"], v["cer"], v["asr_text"]))
        return rid

    return db.call_with_retry(go)


def utt_text(db, uid: int) -> str:
    """발화 문장."""
    return rows(db, "SELECT text FROM utterances WHERE utt_id=%s", (uid,))[0]["text"]


def rule_world(tmp_path, mdb):
    """규칙 종류 판정용 측정(utt 1~16 — 문장은 기본 한글만). 반환 (path, cfg, root, rid).
    bad_cer 대상 2(0.8) · 10(정확히 0.5) · 경계 4(0.35)·11(0.49) · 숫자 문장 3(0.8) · empty 대상 5(「흠」) · 글자 많음 6(가나 5자) · 글 없음 7 · 영문 문장 8 ·
    끝 잘림 + 큰 CER 12(우선순위 tail · also bad_cer) · 정상 13."""
    path, cfg, root = scenario(tmp_path, mdb)
    run(mdb, "UPDATE utterances SET text='제3조 가나다라마바사' WHERE utt_id=3")
    run(mdb, "UPDATE utterances SET text='Hello 가나다라마바사' WHERE utt_id=8")
    rid = qc_round_x(mdb, {2: {"cer": 0.8}, 3: {"cer": 0.8}, 4: {"cer": 0.35}, 10: {"cer": 0.5}, 11: {"cer": 0.49},
                           5: {"empty_flag": 1, "asr_text": "흠", "cer": 1.0}, 6: {"empty_flag": 1, "asr_text": "あいうえお", "cer": 0.1},
                           7: {"empty_flag": 1, "asr_text": None, "cer": 0.1}, 8: {"empty_flag": 1, "asr_text": "흠"},
                           12: {**T, "cer": 0.9}, 13: {}})
    return path, cfg, root, rid


def test_rule_kinds_select_by_text_and_asr_and_count_exclusions(tmp_path, mdb, capsys):
    """--kinds tail,empty,bad_cer(dry-run): bad_cer = CER ≥ 0.5(경계값 0.5 포함) ∧ 문장 숫자·영문 없음 · empty = empty_flag ∧ 한글만 ∧ 받아쓰기 ≤ 2자.
    걸러진 것은 「종류:사유」 건수만(경계 0.2~0.5 · 숫자 · 가나 5자 · 글 없음 · 영문). 분류는 둘 다 runaway_tail · 우선순위 tail 먼저. DB·파일 무변화."""
    path, cfg, root, rid = rule_world(tmp_path, mdb)
    db0, fs0 = every_print(mdb), fs(root)
    assert cli(path, "--run-id", str(rid), "--kinds", "bad_cer,tail,empty", "--json") == 0
    s = json.loads(capsys.readouterr().out)
    assert s["kinds"] == ["tail", "empty", "bad_cer"] and s["targets"] == 4
    assert s["by_qc_kind"] == {"bad_cer": 2, "empty": 1, "tail": 1} and s["by_error_kind"] == {"runaway_tail": 3, "truncated_audio": 1}
    assert s["rule_excluded"] == {"bad_cer:cer_alnum": 1, "bad_cer:cer_border": 2, "empty:empty_long_asr": 1, "empty:empty_no_text": 1, "empty:empty_not_hangul": 1}
    assert s["flagged"] == {"tail": 1, "empty": 1, "bad_cer": 4} and set(s["unselected"]) == {"repeat", "collapse"}      # 5(cer 1.0)·12(cer 0.9)는 bad_cer 에도 걸린다 — 우선순위로 empty·tail
    assert every_print(mdb) == db0 and fs(root) == fs0
    assert cli(path, "--run-id", str(rid), "--kinds", "tail,empty,bad_cer") == 0
    out = capsys.readouterr().out
    assert "규칙 종류(empty·bad_cer)에서 고르지 않은 발화(건수만 — 처리하지 않음): " in out and "bad_cer 문장에 숫자·영문(표기 부풀림 가능) 1건" in out
    assert cli(path, "--run-id", str(rid), "--kinds", "empty", "--json") == 0
    s = json.loads(capsys.readouterr().out)
    assert s["targets"] == 1 and s["rule_excluded"] == {"empty:empty_long_asr": 1, "empty:empty_no_text": 1, "empty:empty_not_hangul": 1}


def test_rule_kinds_default_off_output_unchanged(tmp_path, mdb, capsys):
    """기본(--kinds 없음 = tail,repeat): 규칙 종류는 고르지도 세지도 않는다 — 요약에 rule_excluded 없음 · 참고 「고르지 않은 종류」는 종전처럼 collapse 만."""
    path, cfg, root, rid = rule_world(tmp_path, mdb)
    assert cli(path, "--run-id", str(rid), "--json") == 0
    s = json.loads(capsys.readouterr().out)
    assert s["targets"] == 1 and s["by_qc_kind"] == {"tail": 1} and "rule_excluded" not in s and set(s["unselected"]) == {"collapse"}
    assert cli(path, "--run-id", str(rid), "--kinds", "tail,repeat,collapse", "--json") == 0
    s = json.loads(capsys.readouterr().out)
    assert s["unselected"] == {} and "rule_excluded" not in s


def test_rule_kinds_confirm_maps_to_runaway_tail_keeps_pron_and_is_counted(tmp_path, mdb):
    """--confirm: bad_cer·empty 발화는 failed · utt_failures(requested · runaway_tail · requested_by qc:<run>:<종류>) · 에러 머리 「runaway tail: qc <종류> (run N, …)」
    (QC_MARK_RE 로 읽힘) · 재시도 pron 은 그대로(쉼표 치환 없음 — truncated_audio 가 아님) · --status 가 종류별로 센다 · 원장 0."""
    path, cfg, root, rid = rule_world(tmp_path, mdb)
    pron = {}
    for u in (2, 5):
        text = utt_text(mdb, u)
        pron[u] = text[:6] + ". " + text[6:12] + "? " + text[12:]           # 음절 수는 문장과 같게
        run(mdb, "UPDATE utterances SET pron=%s WHERE utt_id=%s", (pron[u], u))
    assert cli(path, "--run-id", str(rid), "--kinds", "empty,bad_cer", "--confirm") == 0
    for u, k in ((2, "bad_cer"), (10, "bad_cer"), (5, "empty")):
        f = frow(mdb, u)
        assert utt(mdb, u)["status"] == "failed" and (f["retry_state"], f["error_kind"], f["requested_by"]) == ("requested", "runaway_tail", f"qc:{rid}:{k}")
        assert f["error"].startswith(f"runaway tail: qc {k} (run {rid}, ") and qm.QC_MARK_RE.search(f["error"]).group(2) == k
    assert "cer 0.80" in frow(mdb, 2)["error"] and "asr_chars 1" in frow(mdb, 5)["error"]
    assert frow(mdb, 12)["requested_by"] == f"qc:{rid}:bad_cer"                          # tail 을 고르지 않았으므로 큰 CER 로
    assert all(frow(mdb, u) is None for u in (3, 4, 6, 7, 8, 11, 13))
    assert ledger_ok(mdb) == []
    assert planner_of(cfg, mdb).tick().retry_utts == 4
    for u in (2, 5):
        assert utt(mdb, frow(mdb, u)["retry_utt_id"])["pron"] == pron[u]
    st = qm.status(mdb.creds, cfg, [rid], None)
    assert st["by_kind"] == {"bad_cer": {"queued": 3}, "empty": {"queued": 1}}


def test_rule_kind_chain_closes_at_max_repeats(tmp_path, mdb, capsys):
    """bad_cer 도 사슬이 max_repeats 에서 닫힌다(runaway_tail 이 BAD_AUDIO_KINDS 라 연속 거부로 센다): 원래 1 + 재시도 2 뒤 3번째에 「재시도 불가: 반복 실패(runaway_tail)」."""
    path, cfg, root = scenario(tmp_path, mdb)
    cur = 2
    for _round in range(2):
        rid = qc_round_x(mdb, {cur: {"cer": 0.9}})
        assert cli(path, "--run-id", str(rid), "--kinds", "bad_cer", "--confirm") == 0
        assert planner_of(cfg, mdb).tick().retry_batches == 1
        assert make_worker(cfg, mdb).run(once=True) == 0
        cur = frow(mdb, cur)["retry_utt_id"]
        assert utt(mdb, cur)["status"] == "synthesized"
    rid = qc_round_x(mdb, {cur: {"cer": 0.9}})
    capsys.readouterr()
    assert cli(path, "--run-id", str(rid), "--kinds", "bad_cer", "--json") == 0
    assert json.loads(capsys.readouterr().out)["will_close_now"] == 1
    assert cli(path, "--run-id", str(rid), "--kinds", "bad_cer", "--confirm") == 0
    rep = planner_of(cfg, mdb).tick()
    assert (rep.retry_batches, rep.retry_refused) == (0, 1)
    f = frow(mdb, cur)
    assert f["retry_state"] == "failed_again" and f["error"].startswith("재시도 불가: 반복 실패(runaway_tail) | 원래: runaway tail: qc bad_cer (run ")
    assert ledger_ok(mdb) == []


def test_rule_kinds_mapping_and_parse():
    """분류 매핑(D-6): empty·bad_cer → runaway_tail(BAD_AUDIO_KINDS 안 · 쉼표 치환 분류 아님 · 자동 재시도 분류 아님 · 합성 단계 무음과 섞지 않음). 우선순위·기본값."""
    from lib.config import load_config
    from lib.errors import ConfigError
    from lib.failures import BAD_AUDIO_KINDS, KIND_SILENT, PRON_COMMA_KINDS

    for k in qm.RULE_KINDS:
        ek = qm.ERROR_KIND[k]
        assert ek in BAD_AUDIO_KINDS and ek not in PRON_COMMA_KINDS and ek != KIND_SILENT
        assert ek not in load_config(str(PROJECT / "config.yaml"), env_path=None).planner.auto_retry.kinds
    assert qm.QC_KINDS == ("tail", "repeat", "collapse", "empty", "bad_cer") and qm.DEFAULT_KINDS == ("tail", "repeat")
    assert qm.parse_kinds("bad_cer,empty,tail") == ("tail", "empty", "bad_cer")
    with pytest.raises(ConfigError):
        qm.parse_kinds("leak")



def test_rule_exclusion_counts_per_utterance_and_border_skips_exact_0_2(tmp_path, mdb, capsys):
    """「건수만」은 발화 단위다: 한 라운드에서 걸러졌어도 다른 라운드 행으로 그 종류가 골라진 발화는 세지 않는다(6). 경계 건수는 FLOAT 로 저장된 정확히 0.2 를
    넣지 않는다(불량은 CER > 0.2 — 4 는 경계 아님, 11 의 0.3 만 경계)."""
    path, cfg, root = scenario(tmp_path, mdb)
    qc_round_x(mdb, {6: {"empty_flag": 1, "asr_text": "あいうえお"}, 4: {"cer": 0.2, "bad_flag": 0}, 11: {"cer": 0.3}})
    qc_round_x(mdb, {6: {"empty_flag": 1, "asr_text": "흠"}})
    assert cli(path, "--eval-version", "ev1", "--kinds", "empty,bad_cer", "--json") == 0
    s = json.loads(capsys.readouterr().out)
    assert s["targets"] == 1 and s["by_qc_kind"] == {"empty": 1} and s["rule_excluded"] == {"bad_cer:cer_border": 1}
