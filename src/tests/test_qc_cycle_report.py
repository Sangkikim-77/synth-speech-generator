"""품질 순환 통계 페이지(`scripts.qc_cycle_report`) — 파일만(DB 없음).

고정하는 성질: 바퀴 기록·detail → report.html · rounds/<n>/changes.tsv(요청·판정 · 옛/새 utt_id · CER 전후 · 결과) · speakers.tsv(전체, 많은 순) · changes_all.tsv(요청 한 건당 한 줄 · 최근 결과) ·
같은 바퀴 번호가 두 번이면 뒤의 것 · 같은 판정이 두 번 기록돼도 한 번 센다 · 깨진 줄은 건너뛰고 센다 · dry-run 파일 이름 분리 · 마커 안내 · HTML 이스케이프 · 두 테마 색 토큰 ·
지금 상태(DB) 열.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from scripts import qc_cycle_report as P


def ev_line(**kw) -> str:
    """감사 기록 한 줄."""
    return json.dumps({"at": "2026-11-25 01:00:00", **kw}, ensure_ascii=False)


def round_ev(n: int, sfx: str = "", **kw) -> dict:
    """바퀴 기록(러너가 쓰는 모양의 부분)."""
    return {"event": "round", "round": n, "mode": "CONFIRM", "now": f"2026-11-25 0{n}:00:00", "status": "confirmed", "rows": {"rows": 1000 * n},
            "candidates_new": 3, "requested": 2, "targets": 2, "kinds": {"tail": 1, "bad_cer": 2}, "excluded": {"cer_border": 5}, "skipped": {"speaker_unit": 1},
            "verdicts": {}, "pending": 0, "open_tracked": 2, "speakers": {"hit": 2, "top": [["spkA", 2], ["spkB", 1]]},
            "speaker_unit": {"baseline": 72, "current": 73, "added": ["spkN"], "removed": []}, "baseline_path": "output/qc_cycle_stage0/x/speaker_candidates.tsv",
            "resources": {"workers": {"synth": 2, "planner": 1}, "squeue": {"synth_jobs": 2, "retest_job": 1, "chain_jobs": 6}, "open_requests": {"requested": 2, "queued": 0},
                          "retest_state_age_sec": 30}, "detail": f"rounds{sfx}/{n}/detail.json", "sec": 12.5, **kw}


def setup_dir(d: Path, sfx: str = "") -> None:
    """바퀴 2개(2 번은 두 번 기록 — 뒤의 것이 이긴다) + 깨진 줄 + 다른 기록."""
    det1 = {"requests": [{"utt_id": 10, "speaker_id": "spkA", "kind": "tail", "kinds": ["tail"], "cer": 0.3, "attempt": 1},
                         {"utt_id": 11, "speaker_id": "spkB", "kind": "bad_cer", "kinds": ["bad_cer"], "cer": 0.9, "attempt": 1}],
            "verdicts": [], "speakers": {"spkA": {"tail": 1, "bad_cer": 1}, "spkB": {"bad_cer": 1}}}
    v = [{"utt_id": 10, "new_utt_id": 100, "speaker_id": "spkA", "kind": "tail", "kinds": ["tail"], "attempt": 1, "req_round": 1, "cer_before": 0.3,
          "cer_after": 0.0, "result": "pass", "why": "재검사 통과"},
         {"utt_id": 11, "new_utt_id": 101, "speaker_id": "spkB", "kind": "bad_cer", "kinds": ["bad_cer"], "attempt": 1, "req_round": 1, "cer_before": 0.9,
          "cer_after": 0.7, "result": "fail", "why": "재검사에서 또 걸림(bad_cer)"}]
    det2 = {"requests": [{"utt_id": 101, "speaker_id": "spkB", "kind": "bad_cer", "kinds": ["bad_cer"], "cer": 0.7, "attempt": 2}], "verdicts": v,
            "speakers": {"spkB": {"bad_cer": 1}}}
    for n, det in ((1, det1), (2, det2)):
        p = d / f"rounds{sfx}" / str(n) / "detail.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(det, ensure_ascii=False), encoding="utf-8")
    lines = [ev_line(event="start"), ev_line(**round_ev(1, sfx)), "{broken", ev_line(**round_ev(2, sfx, verdicts={"pass": 1})),
             ev_line(**round_ev(2, sfx, verdicts={"pass": 1, "fail": 1}, requested=1, targets=1)), ev_line(event="notify")]
    (d / f"events{sfx}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_tsv(p: Path) -> list[list[str]]:
    """TSV → 줄."""
    return list(csv.reader(p.read_text(encoding="utf-8").splitlines(), delimiter="\t"))


def test_build_writes_page_and_tsvs(tmp_path):
    """report.html · 바퀴별 changes.tsv(요청·판정) · speakers.tsv(많은 순) · changes_all.tsv(요청 한 건당 한 줄 — 판정이 결과를 덮는다)."""
    setup_dir(tmp_path)
    out = P.build(tmp_path, True)
    assert out == tmp_path / "report.html"
    html = out.read_text(encoding="utf-8")
    assert "바퀴별 표" in html and "종류별 누적" in html and "자원 상태" in html and "화자 단위 후보" in html and "깨진 기록 줄 1" in html
    assert 'href="rounds/1/changes.tsv"' in html and 'href="rounds/2/speakers.tsv"' in html and 'href="changes_all.tsv"' in html
    assert "기준(stage0 전수검사 집계)은 <b>72명</b>" in html and "<b>73명</b>" in html and "spkN" in html
    c1 = read_tsv(tmp_path / "rounds" / "1" / "changes.tsv")
    assert c1[0] == list(P.CHANGE_COLS) and [r[0] for r in c1[1:]] == ["요청", "요청"] and c1[1][3] == "10" and c1[1][11] == "요청함"
    c2 = read_tsv(tmp_path / "rounds" / "2" / "changes.tsv")
    pv = [r for r in c2 if r[0] == "판정"]
    assert [(r[3], r[4], r[9], r[10], r[11]) for r in pv] == [("10", "100", "0.3", "0", "통과"), ("11", "101", "0.9", "0.7", "실패(다시 요청)")]
    sp = read_tsv(tmp_path / "rounds" / "1" / "speakers.tsv")
    assert sp[0] == list(P.SPEAKER_COLS) and [r[0] for r in sp[1:]] == ["spkA", "spkB"] and sp[1][1] == "2"
    allc = {r[0]: r for r in read_tsv(tmp_path / "changes_all.tsv")[1:]}
    assert set(allc) == {"10", "11", "101"}
    assert (allc["10"][10], allc["11"][10], allc["101"][10]) == ("통과", "실패(다시 요청)", "대기") and allc["101"][11] == "아직 판정 없음"


def test_totals_dedupe_rounds_and_verdicts(tmp_path):
    """같은 바퀴 번호가 둘이면 뒤의 것 · 같은 (발화, 결과) 판정이 두 바퀴에 있으면 한 번 센다."""
    setup_dir(tmp_path)
    evs, bad = P.load_events(tmp_path / "events.jsonl")
    rounds = P.round_events(evs)
    assert bad == 1 and [r["round"] for r in rounds] == [1, 2] and rounds[1]["verdicts"] == {"pass": 1, "fail": 1}
    d = [(int(r["round"]), P.load_detail(tmp_path, r)) for r in rounds]
    d.append((3, {"verdicts": [d[1][1]["verdicts"][0]]}))         # 같은 통과 판정이 한 번 더 기록됨(재시작 경계)
    t = P.totals(rounds, d)
    assert (t["t"]["pass"], t["t"]["fail"], t["t"]["requested"], t["t"]["rounds"]) == (1, 1, 3, 2)
    assert t["req_kind"] == {"tail": 1, "bad_cer": 2} and t["ver_kind"]["bad_cer"]["fail"] == 1 and t["excl"] == {"cer_border": 10}


def test_dry_run_files_and_empty_page(tmp_path):
    """dry-run 은 이름이 다르다(.dryrun) · 바퀴가 없으면 안내 문장만."""
    out = P.build(tmp_path, False)
    assert out.name == "report.dryrun.html" and "아직 끝난 바퀴가 없다" in out.read_text(encoding="utf-8")
    assert (tmp_path / "changes_all.dryrun.tsv").is_file() and not (tmp_path / "report.html").exists()
    setup_dir(tmp_path, ".dryrun")
    html = P.build(tmp_path, False).read_text(encoding="utf-8")
    assert "시험(dry-run" in html and 'href="rounds.dryrun/1/changes.tsv"' in html
    assert "요청 예정(시험)" in (tmp_path / "rounds.dryrun" / "1" / "changes.tsv").read_text(encoding="utf-8")


def test_marker_banner_escape_and_theme(tmp_path):
    """HALT 사유·STOP 안내 · 값은 이스케이프 · 밝은/어두운 테마 색 토큰과 명시 배경."""
    setup_dir(tmp_path)
    (tmp_path / "HALT").write_text(json.dumps({"reason": "급등 <b>0.6%</b>"}, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "STOP").touch()
    p = tmp_path / "rounds" / "1" / "detail.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    d["speakers"]["<script>x</script>"] = {"tail": 9}
    p.write_text(json.dumps(d), encoding="utf-8")
    html = P.build(tmp_path, True).read_text(encoding="utf-8")
    assert "자동 정지(HALT)" in html and "급등 &lt;b&gt;0.6%&lt;/b&gt;" in html and "정지 마커(STOP)" in html
    assert "<script>x</script>" not in html and "&lt;script&gt;" in html
    assert "prefers-color-scheme: dark" in html and "html,body{background:var(--bg)" in html and 'http-equiv="refresh"' in html


def test_db_status_column_and_cli(tmp_path, capsys):
    """지금 상태(DB) 열 · CLI(파일만) 는 경로를 출력하고 0 · --db 인데 상태 파일이 없으면 exit 2."""
    setup_dir(tmp_path)
    P.build(tmp_path, True, db_status={101: {"result": "waiting", "why": "재검사 대기"}}, db_note="지금 상태 조회")
    allc = {r[0]: r for r in read_tsv(tmp_path / "changes_all.tsv")[1:]}
    assert allc["101"][12] == "대기 — 재검사 대기" and allc["10"][12] == ""
    assert P.main(["--state-dir", str(tmp_path)]) == 0 and capsys.readouterr().out.strip().endswith("report.html")
    assert P.main(["--state-dir", str(tmp_path / "empty"), "--db", "--config", str(tmp_path / "nope.yaml"), "--env-file", "none"]) == 2
