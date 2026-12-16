"""모니터링 — DB 없이 도는 순수 로직 테스트: 경로 안전·참조 파일·상태 규칙·마감 계산·캐시·페이지 점검.

KPI-MO-04(경로 탈출 차단, 단위 수준) · KPI-MO-05(작업자 상태 판정 경계) · KPI-MO-06(마감 계산).
"""

from __future__ import annotations

import json
import os
import re
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest

from lib import monitor_queries as mq
from lib.monitor_page import PAGE_HTML
from lib.monitor_paths import PathDenied, PathMissing, resolve_in_roots, resolve_under
from tests.conftest import write_ref_audio
from workflows.monitor_app import Cache, env_path_map, env_ref_roots

# ---------------------------------------------------------------- 경로 안전 (KPI-MO-04, 단위)


@pytest.fixture
def tree(tmp_path: Path):
    """root/ok/a.flac · root/.env · root/note.txt · root2/secret.flac(형제, 이름이 root 로 시작) · 밖의 secret.flac · 심볼릭 링크."""
    root = tmp_path / "root"
    (root / "ok").mkdir(parents=True)
    write_ref_audio(root / "ok" / "a.flac", 0.2)
    (root / ".env").write_text("SECRET=1")
    (root / "note.txt").write_text("x")
    (tmp_path / "root2").mkdir()
    write_ref_audio(tmp_path / "root2" / "secret.flac", 0.2)
    write_ref_audio(tmp_path / "outside.flac", 0.2)
    (root / "link.flac").symlink_to(tmp_path / "outside.flac")
    (root / "linkdir").symlink_to(tmp_path / "root2", target_is_directory=True)
    return root


def test_resolve_under_allows_audio_inside_root(tree):
    """통과해야 하는 것: root 안의 소리 파일(대조군)."""
    assert resolve_under(tree, "ok/a.flac") == (tree / "ok" / "a.flac").resolve()


@pytest.mark.parametrize("rel", [
    "../outside.flac",                 # 상위 폴더
    "ok/../../outside.flac",
    "../root2/secret.flac",            # 이름만 root 로 시작하는 형제 폴더
    "/etc/passwd",                     # 절대경로
    str(Path("/etc/hostname")),
    "link.flac",                       # 심볼릭 링크로 밖의 파일
    "linkdir/secret.flac",             # 심볼릭 링크 폴더로 밖의 파일
    "ok/a.flac\x00.txt",               # NUL
    "..\\outside.flac",                # 역슬래시
    ".env",                            # 소리 파일이 아님
    "note.txt",
    "",                                # 빈 경로
])
def test_resolve_under_denies(tree, rel):
    """root 밖·소리 파일 아님·잘못된 문자는 전부 PathDenied (10종 이상)."""
    with pytest.raises(PathDenied):
        resolve_under(tree, rel)


def test_resolve_under_missing_is_404_not_403(tree):
    """안전하지만 없는 파일은 PathMissing."""
    with pytest.raises(PathMissing):
        resolve_under(tree, "ok/none.flac")


def test_resolve_in_roots_and_path_map(tmp_path):
    """컨테이너 경로(/app/…)를 모니터가 보는 경로로 바꿔 허용된 roots 안에서만 연다."""
    out = tmp_path / "output" / "refs"
    out.mkdir(parents=True)
    write_ref_audio(out / "s1.flac", 0.2)
    write_ref_audio(tmp_path / "elsewhere.flac", 0.2)
    roots = [tmp_path / "output"]
    pm = {"/app/": str(tmp_path) + "/"}
    assert resolve_in_roots("/app/output/refs/s1.flac", roots, pm) == (out / "s1.flac").resolve()
    with pytest.raises(PathDenied):
        resolve_in_roots("/app/elsewhere.flac", roots, pm)         # roots 밖
    with pytest.raises(PathDenied):
        resolve_in_roots("/app/output/../elsewhere.flac", roots, pm)
    with pytest.raises(PathDenied):
        resolve_in_roots("output/refs/s1.flac", roots, pm)          # 상대경로
    with pytest.raises(PathDenied):
        resolve_in_roots("/app/output/refs/s1.flac", [], pm)        # roots 가 비면 전부 거부
    with pytest.raises(PathMissing):
        resolve_in_roots("/app/output/refs/none.flac", roots, pm)


def test_speaker_id_regex_same_as_storage():
    """모니터 이미지에는 numpy 가 없어 정규식을 따로 두었다 — lib.storage 의 것과 같아야 한다."""
    from lib import monitor_paths, storage
    assert monitor_paths.SPEAKER_ID_RE.pattern == storage.SPEAKER_ID_RE.pattern


def test_monitor_modules_import_without_numpy():
    """모니터 모듈은 numpy·soundfile 없이 import 된다 (운영 이미지에 없다). 새 프로세스에서 numpy 를 막고 확인."""
    import subprocess
    import sys
    code = ("import sys\nclass B:\n    def find_spec(self, n, p=None, t=None):\n"
            "        if n.split('.')[0] in ('numpy', 'soundfile', 'pyloudnorm'): raise ImportError('blocked ' + n)\n"
            "sys.meta_path.insert(0, B())\nimport workflows.monitor_app, lib.monitor_queries, lib.monitor_page, lib.monitor_failures, lib.monitor_retry\n"
            # 파이프라인 정본(lib.failures)의 재시도 조건·접두를 모니터가 numpy 없이 가져다 쓴다 — 같은 객체여야 한다
            "import lib.failures as F\nassert lib.monitor_retry.REQUESTABLE_SQL is F.REQUESTABLE_SQL and lib.monitor_retry.REFUSED_LIKE is F.REFUSED_LIKE\n"
            "assert lib.monitor_failures.REFUSE_PREFIX is F.REFUSE_PREFIX and 'numpy' not in sys.modules")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])})
    assert r.returncode == 0, r.stderr


def test_env_helpers(monkeypatch):
    """MONITOR_REF_ROOTS·MONITOR_PATH_MAP 환경변수를 읽는다 (기본: 프로젝트 output, /app/→프로젝트 루트)."""
    monkeypatch.delenv("MONITOR_REF_ROOTS", raising=False)
    monkeypatch.delenv("MONITOR_PATH_MAP", raising=False)
    assert env_ref_roots()[0].name == "output"
    from workflows.monitor_app import PROJECT_ROOT
    assert env_path_map()["/app/"] == str(PROJECT_ROOT) + "/" and (PROJECT_ROOT / "config.yaml").is_file()
    monkeypatch.setenv("MONITOR_REF_ROOTS", "/x/y:/z")
    monkeypatch.setenv("MONITOR_PATH_MAP", "/a/=/b/")
    assert [str(p) for p in env_ref_roots()[1:]] == ["/x/y", "/z"]
    assert env_path_map()["/a/"] == "/b/"


# ---------------------------------------------------------------- 작업자 상태 규칙 (KPI-MO-05)

DEAD, STALL = 180.0, 600.0


@pytest.mark.parametrize("state,hb,prog,expect", [
    ("working", 5, 20, "green"),
    ("working", 5, STALL, "green"),            # 경계: 정확히 stall_after 는 아직 정상
    ("working", 5, STALL + 1, "stall"),        # 진행이 안 보임
    ("working", DEAD, 0, "green"),             # 경계: 정확히 dead_after 는 아직 정상
    ("working", DEAD + 1, 0, "dead"),          # 신호가 끊김
    ("working", DEAD + 1, STALL + 1, "dead"),  # 끊김이 stall 보다 우선
    ("working", 5, None, "green"),             # 진행 기준 시각 없음
    ("idle", 5, 99999, "idle"),                # 쉬는 중은 진행이 없어도 정상
    ("idle", DEAD + 1, None, "dead"),
    ("starting", 1, None, "starting"),
    ("stopping", 1, None, "stopping"),
    ("stopped", 99999, None, "stopped"),       # 멈춤 표시가 끊김보다 우선
    ("???", 1, None, "idle"),
])
def test_daemon_status_rules(state, hb, prog, expect):
    """상태 판정 경계 케이스 100%."""
    assert mq.daemon_status(state, hb, prog, DEAD, STALL) == expect


@pytest.mark.parametrize("state,hb,prog,role,expect", [
    ("working", 5, 99999, "planner", "green"),       # planner 는 일감이 충분하면 쉬는 것이 정상 — 진행 신호가 없어도 멈춤이 아니다
    ("working", 5, None, "planner", "green"),
    ("working", DEAD + 1, 99999, "planner", "dead"), # heartbeat 가 끊기면 planner 도 끊김
    ("working", 5, 99999, "synth", "stall"),         # 대조군: 합성 작업자는 종전대로
    ("working", 5, 99999, "qc", "stall"),
    ("idle", 5, 99999, "planner", "idle"),
    ("stopped", 5, None, "planner", "stopped"),
])
def test_daemon_status_planner_has_no_stall(state, hb, prog, role, expect):
    """KPI-MO-05: planner 는 heartbeat(dead)로만 판정한다."""
    assert mq.daemon_status(state, hb, prog, DEAD, STALL, role) == expect


# ---------------------------------------------------------------- 마감 계산 (KPI-MO-06)

NOW = datetime(2026, 10, 1, 12, 0, 0)
BINS = [{"id": 0, "lo_sec": 0.0, "hi_sec": 5.0}, {"id": 1, "lo_sec": 5.0, "hi_sec": 10.0}]


def _facts(day_h: float, d7_h_per_day: float = 0.0, d7_days: int = 0, bin_h=(0.0, 0.0), spk=None) -> dict:
    out = {"rate24_sec_per_h": day_h / 24 * 3600, "hours24": 24.0, "rate7_sec_per_day": d7_h_per_day * 3600,
           "d7_days": d7_days, "bin_sec": {0: bin_h[0] * 3600, 1: bin_h[1] * 3600}, "server_time": NOW}
    if spk is not None:
        out["spk"] = spk
    return out


def _snap(synth_h: float, credit_h: float = 0.0) -> dict:
    return {"synth_h": synth_h, "credit_h": credit_h}


def test_deadline_math_on_track():
    """남은 90만 시간 ÷ 하루 1만 시간 = 90일 → 12/30 도달, 마감(12/31)보다 1일 빠름. 필요 속도 = 90만 ÷ 91일."""
    v = mq.deadline_view(_facts(10000.0), _snap(100000.0), 1_000_000.0, "2026-12-31", BINS)
    assert v["verdict"] == "on_track"
    assert v["remaining_h"] == 900000.0
    assert v["days_left"] == 91
    assert v["rate_h_per_day"] == pytest.approx(10000.0, rel=1e-9)
    assert v["required_h_per_day"] == pytest.approx(900000.0 / 91, rel=1e-6)          # 1e-6
    assert v["eta_date"] == (NOW + timedelta(days=90)).date().isoformat() == "2026-12-30"
    assert v["eta_vs_deadline_days"] == -1
    assert v["rate_vs_required"] == pytest.approx(10000.0 / (900000.0 / 91), rel=1e-6)


def test_deadline_math_behind_and_eta_within_one_hour():
    """하루 5000 시간이면 180일 → 2027-03-30, 마감보다 늦음. 도달 시각은 ±1시간 안에서 일치."""
    v = mq.deadline_view(_facts(5000.0), _snap(100000.0), 1_000_000.0, "2026-12-31", BINS)
    assert v["verdict"] == "behind"
    exact = NOW + timedelta(hours=900000.0 / 5000.0 * 24)
    assert v["eta_date"] == exact.date().isoformat()
    assert v["eta_vs_deadline_days"] == (exact.date() - date(2026, 12, 31)).days > 0


def test_deadline_math_edge_cases():
    """달성·속도 없음·마감 없음·마감 지남·칠 일 속도·합격 비율 반영."""
    done = mq.deadline_view(_facts(0.0), _snap(1_000_001.0), 1_000_000.0, "2026-12-31", BINS)
    assert done["verdict"] == "done" and done["eta_date"] == NOW.date().isoformat() and done["required_h_per_day"] == 0.0
    norate = mq.deadline_view(_facts(0.0), _snap(10.0), 1_000_000.0, "2026-12-31", BINS)
    assert norate["verdict"] == "no_rate" and norate["eta_date"] is None and norate["rate_vs_required"] == 0.0
    nodl = mq.deadline_view(_facts(100.0), _snap(10.0), 1_000_000.0, None, BINS)
    assert nodl["verdict"] == "no_deadline" and nodl["required_h_per_day"] is None and nodl["days_left"] is None
    past = mq.deadline_view(_facts(100.0), _snap(10.0), 1_000_000.0, "2026-09-01", BINS)
    assert past["days_left"] < 0 and past["required_h_per_day"] is None and past["verdict"] == "behind"
    d7 = mq.deadline_view(_facts(10000.0, 20000.0, 5), _snap(0.0), 1_000_000.0, "2026-12-31", BINS)
    assert d7["rate7_h_per_day"] == 20000.0 and d7["rate7_days"] == 5
    assert d7["eta7_date"] == (NOW + timedelta(days=50)).date().isoformat()
    cr = mq.deadline_view(_facts(10000.0), _snap(100000.0, 50000.0), 1_000_000.0, "2026-12-31", BINS)
    assert cr["yield"] == 0.5
    assert cr["eta_credit_date"] == (NOW + timedelta(days=950000.0 / (10000.0 * 0.5))).date().isoformat()
    huge = mq.deadline_view(_facts(1e-9), _snap(0.0), 1_000_000.0, "2026-12-31", BINS)
    assert huge["eta_date"] is None and huge["verdict"] == "behind"      # 50년 넘는 값은 날짜 대신 '늦음'으로


def test_deadline_per_bin():
    """구간별 합성 시간은 분포(비중)만 보인다 — 목표·부족분·진행률은 없다(R14 철회)."""
    v = mq.deadline_view(_facts(1.0, bin_h=(100000.0, 300000.0)), _snap(400000.0), 1_000_000.0, "2026-12-31", BINS)
    b0, b1 = v["per_bin"]
    assert (b0["synth_h"], b0["share"], b1["synth_h"], b1["share"]) == (100000.0, 0.25, 300000.0, 0.75)
    for b in v["per_bin"]:
        assert not ({"ratio", "quota_h", "deficit_h", "pct"} & set(b))
    assert "deficit_h_total" not in v
    empty = mq.deadline_view(_facts(1.0), _snap(0.0), 1_000_000.0, "2026-12-31", BINS)
    assert [b["share"] for b in empty["per_bin"]] == [None, None]          # 합성 0 이면 비중 없음(0 으로 나누지 않는다)


def test_deadline_speaker_spread_kpi_sys_11():
    """KPI-SYS-11: 화자별 적립 시간 (최대 − 최소) 와 기준(0.10 × 화자 목표) 대비 판정."""
    sp = {"n": 50, "lo": 90 * 3600.0, "hi": 95 * 3600.0, "mean": 92 * 3600.0}
    v = mq.deadline_view(_facts(1.0, spk=sp), _snap(10.0), 1_000_000.0, "2026-12-31", BINS, 100.0)["speaker_spread"]
    assert v["spread_h"] == pytest.approx(5.0) and v["limit_h"] == pytest.approx(10.0) and v["within_limit"] is True
    sp["hi"] = 105 * 3600.0
    v = mq.deadline_view(_facts(1.0, spk=sp), _snap(10.0), 1_000_000.0, "2026-12-31", BINS, 100.0)["speaker_spread"]
    assert v["spread_h"] == pytest.approx(15.0) and v["within_limit"] is False
    none = mq.deadline_view(_facts(1.0), _snap(10.0), 1_000_000.0, "2026-12-31", BINS, 100.0)["speaker_spread"]
    assert none["n"] == 0 and none["within_limit"] is None                     # 화자가 없으면 판정하지 않는다


def test_merge_deadline_facts_sums_rates():
    """소스 둘의 속도는 더한다(KPI-MO-07 의 마감 버전). 관측 시간은 긴 쪽, 구간 합은 더한다."""
    a = {"sec24": 24 * 3600.0, "hours24": 24.0, "d7_sec": 7 * 3600.0, "d7_days": 7, "bin_sec": {0: 10.0}, "server_time": NOW}
    b = {"sec24": 6 * 3600.0, "hours24": 3.0, "d7_sec": 0.0, "d7_days": 0, "bin_sec": {0: 5.0, 1: 1.0}, "server_time": NOW}
    m = mq.merge_deadline_facts([a, b])
    assert m["rate24_sec_per_h"] == pytest.approx(3600.0 + 2 * 3600.0)       # 시간당 1 h + 2 h
    assert m["rate7_sec_per_day"] == pytest.approx(3600.0)                    # b 는 칠 일 기록 없음 → 0 기여
    assert m["hours24"] == 24.0 and m["d7_days"] == 7 and m["bin_sec"] == {0: 15.0, 1: 1.0}
    assert m["spk"] == {"n": 0, "lo": 0.0, "hi": 0.0, "mean": 0.0}
    a["spk"] = {"n": 2, "lo": 10.0, "hi": 30.0, "mean": 20.0}
    b["spk"] = {"n": 2, "lo": 5.0, "hi": 25.0, "mean": 15.0}
    assert mq.merge_deadline_facts([a, b])["spk"] == {"n": 4, "lo": 5.0, "hi": 30.0, "mean": 17.5}


# ---------------------------------------------------------------- 그 밖의 순수 함수


def test_clean_json_types():
    """Decimal·datetime·date·NaN 이 JSON 으로 나갈 수 있는 값으로 바뀐다."""
    from decimal import Decimal
    out = mq.clean({"a": Decimal("1.5"), "b": datetime(2026, 1, 2, 3, 4, 5), "c": date(2026, 1, 2),
                    "d": float("nan"), "e": [Decimal("2")], "f": (1, 2)})
    assert out == {"a": 1.5, "b": "2026-01-02 03:04:05", "c": "2026-01-02", "d": None, "e": [2.0], "f": [1, 2]}
    json.dumps(out)


def test_group_batches_and_merge_facts():
    """DB 상태 7종 → 화면 4그룹, 소스 합산은 숫자·dict 를 더하고 by_infra 는 이어 붙인다."""
    g = {x["key"]: x for x in mq.group_batches({"pending": 2, "synth_running": 1, "synthesized": 3, "qc_done": 1,
                                                "failed": 1, "qc_failed": 4})}
    assert (g["pending"]["n"], g["running"]["n"], g["done"]["n"], g["failed"]["n"]) == (2, 1, 4, 5)
    m = mq.merge_facts([{"synth_sec": 1.0, "batch_status": {"pending": 1}, "by_infra": [{"i": 1}], "server_time": 1},
                        {"synth_sec": 2.5, "batch_status": {"pending": 2, "failed": 1}, "by_infra": [{"i": 2}], "server_time": 5}])
    assert m == {"synth_sec": 3.5, "batch_status": {"pending": 3, "failed": 1}, "by_infra": [{"i": 1}, {"i": 2}],
                 "server_time": 5}


def test_snapshot_view_today_bytes():
    """총 생성 크기의 「오늘」 칸 = 오늘 집계(agg_worker_hourly 합)의 file_bytes — 새 SQL 없이 이미 모은 값을 싣는다."""
    day = {"synth_sec": 0.0, "utt_ok": 0, "utt_fail": 0, "file_bytes": 0, "batches": 0}
    f = {"synth_sec": 7200.0, "pass_sec": 0.0, "cheap_unqc_sec": 0.0, "qc_sec": 0.0, "planned_sec": 0.0, "utt_ok": 10,
         "file_bytes": 186_000_000, "batch_status": {}, "by_infra": [], "server_time": "2026-10-02 12:00:00",
         "today": dict(day, synth_sec=3600.0, file_bytes=93_000_000), "yesterday": day, "all_days": dict(day, utt_ok=10)}
    v = mq.snapshot_view(f, 1_000_000.0)
    assert v["today_bytes"] == 93_000_000 and v["file_bytes"] == 186_000_000
    assert v["bytes_per_h"] == pytest.approx(93_000_000) and v["est_final_bytes"] == pytest.approx(93_000_000 * 1_000_000)


def _tx(**kw):
    """텍스트 사실 한 소스분(기본 0)."""
    base = {"total_lines": 0, "consumed": 0, "unconsumed": 0, "baseline": 0, "assigned": 0, "invalid": 0, "discarded": 0,
            "untracked": 0, "no_stats_table": 0, "dup_skipped": 0, "passes_done": 0, "passes_max": 0,
            "exhausted_speakers": 0, "no_reuse_table": 0}
    return {**base, **kw}


def test_text_view_mean_and_bound():
    """문장당 평균 사용 = 배치에 담은 줄 ÷ 받은 줄(정확), 최대는 passes_max 상한. 받은 줄이 없으면 둘 다 None(0 나눔 없음)."""
    v = mq.text_view(_tx(total_lines=1700, assigned=2760, passes_max=3, passes_done=1))
    assert v["reuse_mean"] == pytest.approx(2760 / 1700) and v["reuse_max_bound"] == 3
    assert v["assigned"] == 2760 and v["passes_done"] == 1          # 사실 필드는 그대로
    e = mq.text_view(_tx())
    assert e["reuse_mean"] is None and e["reuse_max_bound"] is None
    assert mq.text_view({}) == {"reuse_mean": None, "reuse_max_bound": None}   # 옛 사실(text 키 없음)도 죽지 않는다


def test_merge_facts_text_passes_not_summed():
    """여러 소스 합산: 줄·건수는 더하고, 바퀴 수는 더하지 않는다 — passes_max 는 최댓값, passes_done 은 줄이 있는 소스의 최솟값
    (줄이 없는 소스의 0 이 최솟값을 끌어내리지 않는다)."""
    a = {"text": _tx(total_lines=1000, assigned=900, dup_skipped=5, passes_done=2, passes_max=3, exhausted_speakers=1)}
    b = {"text": _tx(total_lines=500, assigned=100, dup_skipped=7, passes_done=1, passes_max=2, no_reuse_table=0)}
    none = {"text": _tx()}                                       # 텍스트를 안 받은 소스
    v3 = {"text": _tx(total_lines=200, assigned=50, passes_done=0, passes_max=1, no_reuse_table=1)}
    t = mq.merge_facts([none, a, b])["text"]
    assert (t["total_lines"], t["assigned"], t["dup_skipped"], t["exhausted_speakers"]) == (1500, 1000, 12, 1)
    assert (t["passes_done"], t["passes_max"]) == (1, 3)
    t2 = mq.merge_facts([a, none, b])["text"]
    assert (t2["passes_done"], t2["passes_max"]) == (1, 3)         # 순서와 무관
    t3 = mq.merge_facts([a, v3])["text"]
    assert t3["no_reuse_table"] == 1 and t3["passes_done"] == 0    # v3 소스가 하나라도 있으면 새 값 표시는 숨긴다


def test_page_text_card_wording():
    """상태 탭: 「텍스트」 요약 카드는 뺐고"""

    assert 'id="text-card"' not in PAGE_HTML and "function renderTextCard(" not in PAGE_HTML
    for w in ("쓸 수 없는 줄을 지나간 횟수", "새 문장이 없어 멈춘 화자", "0 이어야 합니다(planner 확인 필요)"):
        assert w in PAGE_HTML, w
    for gone in ("배치에 담음", "아직 안 읽음", "받은 텍스트 중 쓸 수 없는 줄", "문장당 평균 사용", "한 바퀴 돈 횟수"):
        assert gone not in PAGE_HTML, gone
    assert PAGE_HTML.index('id="matrix"') < PAGE_HTML.index('id="text-warn"')


def test_page_status_tab_shows_no_infra_and_top_dot_is_worker_status():
    """상태 탭은 전체 합계만(인프라별 단추·칩·「어제」 칩 없음), 맨 위 사이렌은 DB 연결이 아니라 합성 데몬 상태로 칠한다."""
    for gone in ("legend-btn", "activeInfra", "INFRA_COLORS", "chipsInfra", "'어제'"):
        assert gone not in PAGE_HTML, gone
    assert "function workDot(" in PAGE_HTML and 'id="hc-work"' in PAGE_HTML


def test_page_siren_icon_beside_title_with_four_colours():
    """제목 옆 인라인 SVG 사이렌: 단추·테두리 없이 제목 안에, 색 4종(down 빨강·warn 노랑·ok 초록·unknown 회색), 깜빡임은 빨강만(+움직임 줄이기 설정이면 끔)."""
    head = PAGE_HTML.split('<h1>', 1)[1].split('</h1>', 1)[0]
    assert "합성 모니터링" in head and 'class="siren unknown" id="hc-work"' in head and "<svg" in head and 'aria-label="' in head and 'title="' in head
    assert "hc-dot" not in PAGE_HTML                                           # 옛 점(단추 안) 구조는 없다
    css = PAGE_HTML.split("<style>")[1].split("</style>")[0]
    rule = lambda sel: re.search(re.escape(sel) + r"\{([^}]*)\}", css).group(1)  # noqa: E731
    assert "var(--red)" in rule(".siren.down") and "animation" in rule(".siren.down")
    assert "var(--yellow)" in rule(".siren.warn") and "var(--green)" in rule(".siren.ok") and "var(--muted-dim)" in rule(".siren.unknown")
    assert all("animation" not in rule(f".siren.{c}") for c in ("warn", "ok", "unknown")) and "animation" not in rule(".siren")
    assert re.search(r"@media \(prefers-reduced-motion:reduce\)\{\.siren\.down\{animation:none\}\}", css)
    assert "el.setAttribute('aria-label', tip)" in PAGE_HTML and "'siren ' + WORK_DOT.cls" in PAGE_HTML
    assert 'id="src-seg" style="display:none"' in PAGE_HTML                       # 소스가 하나면 단추 줄(테두리)이 없다


def test_page_daemon_tab_is_synth_only_three_line_cards():
    """「데몬 상태」 탭: 요약 칩 줄·설명 문단·멈춘 것 보기가 없고, 합성 데몬만(계획 데몬·멈춘 데몬 제외), 카드 3줄, 자세한 정보는 title. 사이렌은 계획 데몬 끊김만 반영."""
    assert 'data-tab="workers">데몬 상태</button>' in PAGE_HTML and ">작업자</button>" not in PAGE_HTML
    page = PAGE_HTML.split('id="page-workers"', 1)[1].split("<!-- ─", 1)[0]
    assert 'id="daemon-grid"' in page and "hint" not in page and "workers-summary" not in PAGE_HTML and "show-stopped" not in PAGE_HTML
    assert "멈춘 작업자도 보기" not in PAGE_HTML
    for w in ("function daemonCard(", "p.role === 'synth' && p.status !== 'stopped'", "데몬 ", "처리 중 ", "정지 의심 ", " 무소식", "대기 중 ",
              "마지막 완료 ", "활동한 데몬이 없습니다", "daemon-gpu-title"):
        assert w in PAGE_HTML, w
    assert "계획 데몬" in PAGE_HTML and "계획 데몬 끊김" in PAGE_HTML and "p.role === 'planner' && p.status === 'dead'" in PAGE_HTML
    css = PAGE_HTML.split("<style>")[1].split("</style>")[0]
    assert "var(--yellow)" in re.search(r"\.dbx-dot\.idle,\.dbx-dot\.starting,\.dbx-dot\.stopping\{([^}]*)\}", css).group(1)


def test_page_daemon_gpu_grid_and_status_tab_layout():
    """사람 요청을 정의하는 레이아웃을 고정한다: GPU 2개씩 격자(간격 12px, 좁은 화면 1열) · 상태 탭 순서(텍스트 경고 < 예상 도달일 < 추세) · 세로 간격 통일."""
    css = PAGE_HTML.split("<style>")[1].split("</style>")[0]
    assert ".daemon-gpus{display:grid;grid-template-columns:repeat(2,max-content);column-gap:12px" in css
    assert "@media (max-width:760px){.daemon-gpus{grid-template-columns:max-content}}" in css
    assert '<div class="daemon-gpus">' in PAGE_HTML                                           # 격자 컨테이너를 실제로 쓴다
    assert PAGE_HTML.index('id="text-warn"') < PAGE_HTML.index('id="eta-root"') < PAGE_HTML.index("추세 — 최근 14일")
    assert PAGE_HTML.index("마감 예상 — 지금 속도가 이어진다면") < PAGE_HTML.index('id="eta-root"') and "예상 도달일 — 지금" not in PAGE_HTML    # 섹션 제목(h2)이 상자 위에
    # 간격: 스냅샷 상자 → 예상 도달일 제목 = .matrix 의 28px, 예상 도달일 상자 → 추세 제목 = #eta-root 안 상자의 28px (다른 .som-block 은 16px 그대로)
    assert re.search(r"\.matrix\{[^}]*margin-bottom:28px", css)
    assert re.search(r"\n\s*#eta-root \.som-block\{margin-bottom:28px\}", css)
    base = re.search(r"\n\s*\.som-block\{([^}]*)\}", css).group(1)
    assert "margin-bottom:16px" in base and "28px" not in base
    assert len(re.findall(r"som-block\{[^}]*margin-bottom", css)) == 2                         # 간격을 건드린 규칙은 이 둘뿐


def test_page_eta_box_escapes_db_strings():
    """상태 탭 예상 도달일 상자: 문자열 필드(날짜·오류 메시지)는 전부 esc() 를 거친다 — 서버가 준 글을 그대로 HTML 에 넣지 않는다."""
    eta = PAGE_HTML.split("function footNote(d){", 1)[1].split("function loadEta(){", 1)[0]                # footNote(설명 문단) + renderEta
    load = PAGE_HTML.split("function loadEta(){", 1)[1].split("}\n", 1)[0] + "}\n"
    for expr in ("esc(d.eta_date)", "esc(d.eta_credit_date)"):
        assert expr in eta, expr
    assert "esc(e.message)" in load
    for raw in ("+ d.eta_date +", "+ d.eta7_date +", "+ d.eta_credit_date +", "+ e.message +"):
        assert raw not in eta + load, raw


def test_page_failure_tab_wording_and_escaping():
    """실패 탭: 탭·확인 창·문구가 있고(쉬운 한국어), DB 글(문장·에러·화자·요청자)은 esc() 를 거친다. 상태 탭 실패 칩은 누르는 단추."""
    assert 'data-tab="failures">실패</button>' in PAGE_HTML and 'id="page-failures"' in PAGE_HTML
    for w in ("분류별 건수", "재시도 필요", "재시도 중", "재시도 실패", "재시도 불가", "회째", "처리할 실패 ", "선택 재시도", "요청자 이름", "다시 합성 요청",
              "실패 목록은 DB 업그레이드 뒤에 보입니다", "접속 주소(IP)", "빈 소리", "서버 오류", "시간 초과", "재시도를 할 수 없습니다"):
        assert w in PAGE_HTML, w
    assert 'data-goto-fail="all"' in PAGE_HTML and 'data-goto-fail="today"' in PAGE_HTML and "function chipBtn(" in PAGE_HTML
    for expr in ("esc(it.text)", "esc(it.error ||", "esc(it.speaker_id)", "title=\"' + esc(tip) + '\"", "esc(it.refuse_reason ||", "esc(pron)",
                 "esc('/refaudio/db/' + encodeURIComponent(it.source) + '/' + encodeURIComponent(it.speaker_id))"):
        assert expr in PAGE_HTML, expr
    for raw in ("+ it.text +", "+ it.error +", "+ it.speaker_id +", "+ it.refuse_reason +"):   # DB 글을 escape 없이 이어 붙이지 않는다
        assert raw not in PAGE_HTML, raw
    assert "d.retry_enabled" in PAGE_HTML and "can_retry" in PAGE_HTML                       # 재시도 꺼짐이면 단추 숨김 · 행별 누를 수 있는지 서버가 정한다


def test_retry_creds_need_all_five_keys():
    """DB_RETRY_* 5키가 다 있고 PORT 가 정수일 때만 접속 정보를 만든다 — 하나라도 없거나 비어 있으면 None(기능 꺼짐, 폴백 없음)."""
    from lib.monitor_retry import retry_creds_from_env
    env = {"DB_RETRY_HOST": "h", "DB_RETRY_PORT": "3306", "DB_RETRY_USER": "u", "DB_RETRY_PASSWORD": "p", "DB_RETRY_NAME": "n"}
    c = retry_creds_from_env(env)
    assert (c.host, c.port, c.user, c.password, c.database) == ("h", 3306, "u", "p", "n") and "p'" not in repr(c) and "password='***'" in repr(c)
    for k in env:
        assert retry_creds_from_env({a: b for a, b in env.items() if a != k}) is None, k
        assert retry_creds_from_env({**env, k: ""}) is None, k
    assert retry_creds_from_env({}) is None and retry_creds_from_env({**env, "DB_RETRY_PORT": "x"}) is None
    ro = {"DB_RO_HOST": "h", "DB_RO_PORT": "3306", "DB_RO_USER": "u", "DB_RO_PASSWORD": "p", "DB_RO_NAME": "n"}
    assert retry_creds_from_env(ro) is None                                                # 읽기 계정 키만 있으면 재시도는 꺼진 그대로(폴백 없음)


def test_retry_values_validation():
    """utt_ids: 양의 정수만·비어 있지 않게·200개 이하(중복 제거) / requested_by: 문자열·제어문자 제거·64자·없으면 기본값(접속 IP)."""
    from lib.monitor_retry import MAX_IDS, RetryRequestError, clean_requester, validate_utt_ids
    assert validate_utt_ids([3, 1, 3, 2]) == [3, 1, 2] and validate_utt_ids(list(range(1, MAX_IDS + 1))) == list(range(1, MAX_IDS + 1))
    for bad in (None, [], "1", 5, {"a": 1}, ["1"], [1.0], [True], [False], [None], [0], [-3], [2**63], [1, [2]], list(range(1, MAX_IDS + 2))):
        with pytest.raises(RetryRequestError):
            validate_utt_ids(bad)
    assert clean_requester(None, "10.0.0.7") == "10.0.0.7" and clean_requester("  ", "10.0.0.7") == "10.0.0.7"
    assert clean_requester("홍길동", "ip") == "홍길동" and clean_requester("a\nb\tc\x00d", "ip") == "a b c d"
    assert clean_requester("x" * 100, "ip") == "x" * 64 and clean_requester(None, "") == "unknown"
    with pytest.raises(RetryRequestError):
        clean_requester(["a"], "ip")


class _FakeCursor:
    def __init__(self, conn):
        self.conn, self.rowcount = conn, 3

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params=None):
        self.conn.executed.append((sql, params))


class _FakeConn:
    def __init__(self):
        self.executed, self.closed, self.commits = [], False, 0

    def cursor(self):
        return _FakeCursor(self)

    def commit(self):
        self.commits += 1

    def close(self):
        self.closed = True


def test_retry_writer_runs_exactly_one_update_and_closes():
    """연결 하나에서 계약 §3-1 UPDATE 한 문장만(별도 SET·COMMIT 문장 없음), 값은 파라미터로, 끝나면 닫는다. 만들 때는 연결하지 않는다."""
    from lib.config import DbCreds
    from lib.monitor_retry import RetryWriter
    conns: list[_FakeConn] = []

    def factory():
        conns.append(_FakeConn())
        return conns[-1]

    w = RetryWriter(DbCreds("h", 3306, "u", "pw-SECRET", "n"), connect=factory)
    assert conns == []                                                                    # 요청 전에는 연결 0
    assert w.request([5, 7, 5], "이름", ("infra-1",)) == 3
    assert len(conns) == 1 and conns[0].closed and conns[0].commits == 0 and len(conns[0].executed) == 1
    sql, params = conns[0].executed[0]
    assert sql.startswith("UPDATE utt_failures SET retry_state='requested', requested_at=")
    assert "requested_by=%s WHERE utt_id IN (%s,%s) AND (retry_state IN ('none','failed_again')" in sql and sql.endswith(") AND infra_id IN (%s)")
    assert "AND retry_utt_id IS NULL AND (error IS NULL OR error NOT LIKE %s ESCAPE '!')" in sql and "\\" not in sql.split("WHERE", 1)[1]   # 화면과 같은 서버 조건(백슬래시 없음)
    from lib.failures import REFUSE_PREFIX, REFUSED_LIKE
    assert params == ["이름", 5, 7, REFUSED_LIKE, "infra-1"] and "이름" not in sql and "pw-SECRET" not in sql and REFUSE_PREFIX not in sql
    assert sql.count("%s") == len(params)
    w.request([1], "x")
    assert "infra_id" not in conns[1].executed[0][0] and len(conns) == 2 and len(w.sql_log) == 2
    from lib.monitor_retry import RetryRequestError
    with pytest.raises(RetryRequestError):
        w.request([], "x")
    assert len(conns) == 2                                                                # 잘못된 값은 연결을 열지 않는다


def test_monitor_update_uses_the_pipeline_canonical_condition_verbatim():
    """SSOT: 모니터 UPDATE 의 재시도 요청 조건은 lib/failures.py 의 정본(`REQUESTABLE_SQL`, 자리표시자 1개 = `REFUSED_LIKE`)이 그대로 들어간 것이다 —
    모니터가 따로 쓴 문자열이 아니다. 모니터가 더하는 것은 `AND infra_id IN` 뿐이고, 정본의 LIKE 이스케이프(like_escape)·접두는 화면 판정(retryable)과 같은 상수다."""
    from lib import failures
    from lib import monitor_failures as mf
    from lib import monitor_retry as mr
    sql, params = mr.RetryWriter.build_update([5, 7], "이름", ("infra-1",))
    assert (") AND (" + failures.REQUESTABLE_SQL + ")") in sql and mr._UPDATE_TAIL == ") AND (" + failures.REQUESTABLE_SQL + ")"    # 정본이 괄호 안에 그대로 들어간다
    assert sql.endswith("(" + failures.REQUESTABLE_SQL + ") AND infra_id IN (%s)")
    assert params == ["이름", 5, 7, failures.REFUSED_LIKE, "infra-1"] and params[3] is failures.REFUSED_LIKE
    assert mr.REQUESTABLE_SQL is failures.REQUESTABLE_SQL and mr.REFUSED_LIKE is failures.REFUSED_LIKE
    assert "like_prefix" not in dir(mr)                                                               # 모니터 쪽 사본(옛 이스케이프 함수)이 남아 있지 않다
    import inspect
    code = "\n".join(ln for ln in inspect.getsource(mr).splitlines() if not ln.strip().startswith("#"))
    assert "REQUESTABLE_SQL" in code and "retry_state IN" not in code.replace("UPDATE utt_failures SET retry_state='requested'", "") and "NOT LIKE" not in code   # 조건 사본이 코드에 없다
    assert failures.REFUSED_LIKE == failures.like_escape(failures.REFUSE_PREFIX) + "%" and "ESCAPE '!'" in failures.REQUESTABLE_SQL
    assert mf.REFUSE_PREFIX is failures.REFUSE_PREFIX and failures.REQUESTABLE_SQL.count("%s") == 1   # 화면의 접두 판정(retryable)·err_head 길이도 같은 상수
    assert failures.like_escape("a%b_c!d") == "a!%b!_c!!d" and failures.like_escape("a\\b") == "a\\b"


def test_server_refusal_condition_matches_the_screens_retryable_flag():
    """화면의 retryable(재시도 단추가 켜질 수 있는 행)이 서버 조건과 같은 판정이다 — DB 없이 같은 입력표로 확인: 숨김·재시도 불가·done·이어진 행(끊어진 것 포함)은 false."""
    from lib import monitor_failures as mf
    c = mf.classify_failures(_light(
        (1, "none", None, ""), (2, "requested", None, ""), (3, "queued", None, ""), (4, "done", 99, ""), (5, "failed_again", None, "재시도 불가: "),
        (6, "failed_again", None, "boom"), (10, "failed_again", 11, "boom"), (11, "none", None, ""), (40, "failed_again", 777, "boom"), (50, "none", None, None),
        (60, "none", None, "재시도 불가: "), (61, "requested", None, "재시도 불가: "), (62, "none", None, "재시도 불가")))
    r = {u: x["retryable"] for u, x in c.items()}
    assert [u for u in r if r[u]] == [1, 6, 11, 50, 62]                                       # 재시도 필요 · 재시도 실패(이어진 행 없음) · 재시도로 생긴 행 · error NULL
    assert r[60] is False and c[60]["view_state"] == "refused"                            # none 이어도 「재시도 불가: 」 접두면 서버가 받지 않으므로 단추를 끄고 분류도 재시도 불가(MR6-01·MR7-01)
    assert c[61]["view_state"] == "running"                                               # requested 는 접두가 있어도 재시도 중(이어진 행·done 숨김 다음 우선순위)
    assert r[62] is True                                                                  # 콜론 없는 「재시도 불가」는 접두가 아니다
    assert r[40] is False and c[40]["view_state"] == "failed"                             # 이어진 행(777)이 표에 없어도 retry_utt_id 가 있으면 서버가 받지 않으므로 단추를 끈다


def test_refused_classification_covers_none_rows_and_new_chain_rows_with_prefix():
    """MR7-01: 「재시도 불가: 」 접두는 failed_again·none·재시도 사슬의 새 행(none)을 가리지 않고 refused 다. 이어진 행이 있는 failed_again 은 숨김, requested·queued 는 재시도 중이 먼저."""
    from lib import monitor_failures as mf
    c = mf.classify_failures(_light(
        (1, "none", None, "재시도 불가: "), (2, "failed_again", None, "재시도 불가: "),
        (10, "failed_again", 11, "boom"), (11, "none", None, "재시도 불가: "),                  # 사슬의 새 행(none)에 접두 → refused(N회째 계산은 그대로)
        (20, "failed_again", 21, "재시도 불가: "), (21, "none", None, ""),                      # 이어진 행이 있으면 접두여도 숨김
        (30, "queued", None, "재시도 불가: "), (31, "none", None, "재시도 불가")))
    v = {u: x["view_state"] for u, x in c.items()}
    assert v == {1: "refused", 2: "refused", 10: "hidden", 11: "refused", 20: "hidden", 21: "failed", 30: "running", 31: "need"}
    assert c[11]["attempt"] == 2 and c[11]["retries"] == 1 and c[11]["retryable"] is False


def test_classify_with_truncated_light_rows_is_safe():
    """상한으로 사슬의 오래된 앞부분이 잘려도 안전한 방향이다: 새 행(none)은 앞행을 잃어 「재시도 필요」로 보이지만 숨겨지지 않고 단추도 켜진다.
    (잘린 앞행은 목록에 없다. 앞행이 남고 이어진 행이 잘리는 경우는 이어진 행이 더 새롭기 때문에 생기지 않는다.)"""
    from lib import monitor_failures as mf
    full = mf.classify_failures(_light((10, "failed_again", 11, "boom"), (11, "none", None, "")))
    cut = mf.classify_failures(_light((11, "none", None, "")))
    assert full[11]["view_state"] == "failed" and full[11]["retries"] == 1
    assert cut[11]["view_state"] == "need" and cut[11]["retryable"] is True and cut[11]["retries"] == 0


def test_page_truncation_warning_and_disabled_button_titles():
    """행이 상한을 넘어 최근 N건만 계산하면 위쪽에 경고(「실패가 너무 많아 최근 N건만 계산합니다」)가 뜬다. 꺼진 단추 말풍선은 사유별(재시도 불가·재시도 중·그 밖)이다."""
    assert 'id="fl-trunc"' in PAGE_HTML and PAGE_HTML.index('id="fl-trunc"') < PAGE_HTML.index('id="fl-summary"')
    assert "'실패가 너무 많아 최근 ' + num(d.calculated_rows, 0) + '건만 계산합니다 (전체 ' + num(d.total_rows, 0) + '건)" in PAGE_HTML and "d.truncated ? " in PAGE_HTML
    row = PAGE_HTML.split("function flState(", 1)[1].split("function flRow(", 1)[0]
    for w in ("다시 합성할 수 없는 문장입니다 (사유는 위에 적혀 있습니다)", "이미 요청했거나 다시 합성 중이라 누를 수 없습니다", "이 문장은 지금 재시도를 요청할 수 없는 상태입니다"):
        assert w in row, w
    assert "vs === 'refused' ?" in row and "vs === 'running' ?" in row


def test_utterance_guard_allows_only_pk_in_point_lookup_without_db():
    """MonitorDb 가드(DB 없이): `utt_id IN (%s,…)` 점조회만 통과하고(≤ 200개) 범위 아닌 읽기·집계·정렬·JOIN·하위쿼리는 실행 전에 거부."""
    m = mq.MonitorDb("t", None)                                  # type: ignore[arg-type] - 가드는 DB 를 건드리기 전에 판정한다
    for bad in ("SELECT text FROM utterances UNION ALL SELECT text FROM utterances WHERE utt_id IN (%s)",
                "SELECT text FROM utterances GROUP BY text UNION SELECT text FROM utterances WHERE utt_id IN (%s)",
                "SELECT a.text FROM utterances a, utterances b WHERE a.utt_id IN (%s)",
                "SELECT text FROM utterances NATURAL JOIN utt_failures WHERE utt_id IN (%s)",
                "SELECT DISTINCT text FROM utterances WHERE utt_id IN (%s)", "SELECT text FROM utterances WHERE utt_id IN (%s) UNION SELECT text FROM utterances",
                "SELECT text FROM utterances WHERE utt_id BETWEEN %s AND %s UNION ALL SELECT text FROM utterances",
                "SELECT text FROM utterances UNION ALL SELECT text FROM utterances WHERE utt_id BETWEEN %s AND %s",
                "SELECT text FROM utterances GROUP BY text UNION SELECT text FROM utterances WHERE utt_id BETWEEN %s AND %s",
                "SELECT text FROM utterances WHERE utt_id BETWEEN %s AND %s OR 1=1", "SELECT DISTINCT text FROM utterances WHERE utt_id BETWEEN %s AND %s",
                "SELECT a.text FROM utterances a, utterances b WHERE a.utt_id BETWEEN %s AND %s",
                "SELECT COUNT(*) FROM utterances WHERE utt_id IN (%s)", "SELECT utt_id FROM utterances WHERE utt_id IN (%s) ORDER BY RAND()",
                "SELECT utt_id FROM utterances WHERE utt_id IN (%s) LIMIT 5", "SELECT * FROM utterances WHERE utt_id IN (%s)",
                "SELECT utt_id FROM utterances WHERE utt_id IN (SELECT utt_id FROM utt_failures)", "SELECT utt_id FROM utterances WHERE utt_id IN (1,2)",
                "SELECT utt_id FROM utterances WHERE speaker_id IN (%s)", "SELECT SUM(duration_sec) FROM utterances WHERE utt_id IN (%s)",
                "SELECT f.utt_id FROM utt_failures f JOIN utterances u ON u.utt_id=f.utt_id WHERE f.utt_id IN (%s)",
                "SELECT utt_id FROM utterances WHERE utt_id IN (" + ",".join(["%s"] * (mq.UTT_IN_MAX + 1)) + ")"):
        with pytest.raises(mq.UtteranceScanError):
            m.rows(bad, [1] * bad.count("%s"))
    assert mq._UTT_IN_RE.fullmatch("SELECT utt_id, text, filepath FROM utterances WHERE utt_id IN (%s,%s,%s)")
    # 들어보기가 실제로 보내는 모양은 통과한다(대조군): 점수 조건·구간·토큰 상한·무작위 정렬·개수 제한
    real = (f"SELECT {mq.UTT_COLS} FROM utterances WHERE utt_id BETWEEN %s AND %s AND status='synthesized' AND bin_id=%s AND hit_token_limit=1"
            " AND syl_per_sec >= %s AND cer <= %s AND duration_sec >= %s ORDER BY RAND() LIMIT 7")
    assert mq._UTT_OK_RE.fullmatch(real) and mq._UTT_OK_RE.fullmatch("SELECT utt_id FROM utterances WHERE utt_id BETWEEN %s AND %s")
    assert mq.UTT_IN_MAX == 200


_BYPASS_IN = (
    "SELECT {C} FROM utterances UNION ALL SELECT {C} FROM utterances WHERE utt_id IN (%s)",
    "SELECT {C} FROM utterances WHERE utt_id IN (%s) UNION SELECT {C} FROM utterances",
    "SELECT {C} FROM utterances GROUP BY text UNION SELECT {C} FROM utterances WHERE utt_id IN (%s)",
    "SELECT a.text FROM utterances a, utterances b WHERE a.utt_id IN (%s)",
    "SELECT {C} FROM utterances NATURAL JOIN batches WHERE utt_id IN (%s)",
    "SELECT DISTINCT {C} FROM utterances WHERE utt_id IN (%s)",
    "SELECT COUNT(*) FROM utterances WHERE utt_id IN (%s)",
    "SELECT {C} FROM utterances WHERE utt_id IN (" + ",".join(["%s"] * 201) + ")",
)
_BYPASS_BETWEEN = (
    "SELECT {C} FROM utterances UNION ALL SELECT {C} FROM utterances WHERE utt_id BETWEEN %s AND %s",
    "SELECT {C} FROM utterances WHERE utt_id BETWEEN %s AND %s UNION ALL SELECT {C} FROM utterances",
    "SELECT {C} FROM utterances WHERE utt_id BETWEEN %s AND %s AND status='synthesized' ORDER BY RAND() LIMIT 5 UNION SELECT {C} FROM utterances",
    "SELECT {C} FROM utterances GROUP BY text UNION SELECT {C} FROM utterances WHERE utt_id BETWEEN %s AND %s",
    "SELECT a.text FROM utterances a, utterances b WHERE a.utt_id BETWEEN %s AND %s",
    "SELECT {C} FROM utterances NATURAL JOIN batches WHERE utt_id BETWEEN %s AND %s",
    "SELECT DISTINCT {C} FROM utterances WHERE utt_id BETWEEN %s AND %s",
    "SELECT {C} FROM utterances WHERE utt_id BETWEEN %s AND %s OR speaker_id='x'",
    "SELECT {C} FROM utterances WHERE utt_id BETWEEN %s AND %s OR 1=1",
    "SELECT {C} FROM utterances WHERE utt_id BETWEEN %s AND %s ORDER BY text",
    "SELECT {C} FROM utterances WHERE utt_id BETWEEN %s AND %s AND speaker_id='x'",
    "SELECT {C} FROM utterances WHERE utt_id BETWEEN %s AND %s -- x",
    "SELECT {C} FROM utterances WHERE utt_id BETWEEN %s AND %s; SELECT {C} FROM utterances",
    "SELECT SUM(duration_sec) FROM utterances WHERE utt_id BETWEEN %s AND %s",
    "SELECT * FROM utterances WHERE utt_id BETWEEN %s AND %s",
    "SELECT {C} FROM utterances WHERE utt_id BETWEEN 1 AND 99999999",
    "SELECT {C} FROM utterances WHERE utt_id BETWEEN %s AND (SELECT MAX(utt_id) FROM utterances)",
    "SELECT a.text FROM utterances a WHERE a.utt_id BETWEEN %s AND %s",
    "SELECT {C} FROM db.utterances WHERE utt_id BETWEEN %s AND %s",
    "SELECT {C} FROM utterances WHERE utt_id BETWEEN %s AND %s AND status='synthesized' OR status='failed'",
    "SELECT {C} FROM utterances WHERE utt_id BETWEEN %s AND %s LIMIT %s",
    "SELECT {C} FROM utterances WHERE utt_id BETWEEN %s AND %s GROUP BY text",
)


def test_utterance_guard_bypass_forms_stay_rejected_with_and_without_pron_column():
    """r2 의 우회 30종(IN 8 + BETWEEN 22)이 열 목록에 `pron` 이 더해진 뒤에도 전부 거부된다 — 새 열이 가드를 넓히지 않는다. 대조군은 통과."""
    assert len(_BYPASS_IN) + len(_BYPASS_BETWEEN) == 30
    m = mq.MonitorDb("t", None)                                  # type: ignore[arg-type] - 거부는 DB 를 건드리기 전에 판정한다
    for cols in ("utt_id, text, filepath, duration_sec, status", "utt_id, text, filepath, duration_sec, status, pron", mq.UTT_COLS + ", pron"):
        for tmpl in _BYPASS_IN + _BYPASS_BETWEEN:
            sql = tmpl.replace("{C}", cols)
            with pytest.raises(mq.UtteranceScanError):
                m.rows(sql, [1] * sql.count("%s"))
        assert mq._UTT_IN_RE.fullmatch(f"SELECT {cols} FROM utterances WHERE utt_id IN (%s,%s,%s)")
        assert mq._UTT_OK_RE.fullmatch(f"SELECT {cols} FROM utterances WHERE utt_id BETWEEN %s AND %s AND status='synthesized' ORDER BY RAND() LIMIT 9")
    assert mq._UTT_OK_RE.fullmatch(f"SELECT {mq.UTT_COLS}, pron FROM utterances WHERE utt_id BETWEEN %s AND %s")      # 대조군: 들어보기가 실제로 내는 꼴


def test_shown_pron_hides_null_empty_and_same_as_text():
    """읽은 말: NULL·빈 값·원문과 같은 값이면 숨기고(None), 다르면 그대로."""
    assert mq.shown_pron("가나다", None) is None and mq.shown_pron("가나다", "") is None and mq.shown_pron("가나다", "가나다") is None
    assert mq.shown_pron("3개", "세 개") == "세 개"


def test_page_pron_paren_is_escaped_and_hidden_when_same():
    """실패 탭 문장 아래 「(발음열)」: esc() 를 거치고, 없거나 원문과 같으면 그리지 않는다. 들어보기 합성 문장 목록에는 읽은 말·점수가 없다(재생+문장만)."""
    paren = PAGE_HTML.split("function pronParen(text, pron){", 1)[1].split("}\n", 1)[0]
    assert "pron && pron !== text" in paren and "(' + esc(pron) + ')</div>'" in paren and "읽은 말" not in paren and "+ pron +" not in paren
    assert "pronParen(it.text, it.pron)" in PAGE_HTML and "pronLine" not in PAGE_HTML and "scoreTags" not in PAGE_HTML


def test_page_listen_sentence_list_is_play_and_text_only():
    """들어보기 합성 문장 목록: 행 = [재생][문장] 둘뿐 — 읽은 말·점수 태그·길이/말 속도 열·정렬 머리글·묶음/노드/GPU/구간/토큰 상한·받아쓴 글 표시 없음(응답 필드는 그대로, 화면이 안 쓴다) ·
    문장은 줄바꿈 허용 · 소리 주소는 응답의 audio_url 그대로(esc) — 경로 검사는 서버 /audio 가 한다."""
    fn = PAGE_HTML.split("function renderListen(){", 1)[1].split("\n}\n", 1)[0]
    assert "<th>재생</th><th>문장</th>" in fn and "'<audio controls preload=\"none\" src=\"' + esc(r.audio_url)" in fn and "esc(r.text)" in fn
    for gone in ("r.pron", "r.scores", "asr_text", "r.batch_id", "r.node", "r.gpu", "r.bin", "토큰 상한", "읽은 말", "받아쓴 글", "LUFS", "sortable", "data-sort"):
        assert gone not in fn, gone
    for gone in ("th.sortable", "scoreTags", "lsAsc", "var lsSort ", "읽은 말:", "받아쓴 글:"):
        assert gone not in PAGE_HTML, gone
    css = PAGE_HTML.split("<style>")[1].split("</style>")[0]
    assert ".ls-sent-tbl td.txt{max-width:none;width:100%;white-space:normal;line-height:1.6}" in css


def test_page_failure_tab_is_a_todo_list_columns_filters_and_tab_order():
    """실패 탭 = 처리할 일 목록: 탭은 맨 끝 · 열은 시각·문장·화자(참조 음성)·실패 이유·재시도 상태뿐(길이·노드·결과 칸, text_id, 묶음 번호 없음) ·
    노드 필터 없음 · 재시도 상태 필터는 화면 분류 5종(채택 중 포함) + 재시도 성공·채택됨 · 맨 위에 「처리할 실패 N건」 · 참조 음성은 기존 /refaudio/db 경로."""
    tabs = re.findall(r'<button[^>]*data-tab="(\w+)"', PAGE_HTML)
    assert tabs == ["status", "workers", "spstat", "listen", "failures"]
    page = PAGE_HTML.split('id="page-failures"', 1)[1].split('<script>', 1)[0]
    row = PAGE_HTML.split("function flState(", 1)[1].split("function renderFailures(", 1)[0]
    assert "<th>시각</th><th>문장</th><th>화자</th><th>실패 이유 · 분류</th><th>재시도 상태</th>" in PAGE_HTML
    for gone in ("<th>길이</th>", "노드 · GPU · 작업자", "<th>결과", "fl-node", "묶음 #", "it.text_id", "it.est_sec", "it.n_syllables", "it.token_cap",
                 "새 발화 #", "화자 · 묶음"):                                                          # (it.retry.audio_url 은 「재시도 성공」 행의 소리 재생이 다시 쓴다 — 아래)
        assert gone not in page and gone not in row and gone not in PAGE_HTML.split("function loadFailures(", 1)[0].split("var VIEW_TXT", 1)[1], gone
    assert re.search(r'id="fl-state">\s*<option value="">전체</option><option value="need">재시도 필요</option><option value="running">재시도 중</option>\s*'
                     r'<option value="failed">재시도 실패</option><option value="refused">재시도 불가</option>\s*<option value="accepting">채택 중</option><option value="succeeded">재시도 성공</option>'
                         r'<option value="accepted">채택됨</option>\s*</select>', page)
    assert "view_state: $('fl-state').value" in PAGE_HTML and "node: $('fl-node')" not in PAGE_HTML
    assert "처리할 실패 ' + num(d.total_all, 0) + '건" in PAGE_HTML and 'id="fl-pending"' in PAGE_HTML
    assert 'preload="none"' in row and "/refaudio/db/" in row and "<audio controls" in row
    assert "' · ' + it.retries + '회째'" in row and "it.attempt" not in row and "vs === 'failed'" in row
    labels = PAGE_HTML.split("var VIEW_TXT", 1)[1].split("var KIND_TXT", 1)[0]
    for w in ("재시도 필요", "재시도 중", "재시도 실패", "재시도 불가"):
        assert w in labels, w
    assert "(can ? '' : ' disabled" in row                                                                      # 버튼·체크박스는 서버가 정한 can_retry 로만 켠다



def _light(*rows):
    return [{"utt_id": u, "retry_state": st, "retry_utt_id": succ, "err_head": head, "error_kind": "other", "failed_at": None}
            for (u, st, succ, head) in rows]


def test_classify_failures_states_hidden_and_attempt_chain():
    """화면 분류(DB 상태 값은 그대로): 숨김·need·running·failed·refused 와 retry_utt_id 사슬의 시도 횟수 — DB 없이."""
    from lib import monitor_failures as mf
    c = mf.classify_failures(_light(
        (1, "none", None, ""), (2, "requested", None, ""), (3, "queued", None, ""), (4, "done", 99, ""),
        (5, "failed_again", None, "재시도 불가: "), (6, "failed_again", None, "boom"),
        (10, "failed_again", 11, "boom"), (11, "failed_again", 12, "boom"), (12, "none", None, ""),            # 사슬 10→11→12
        (20, "failed_again", 21, "boom"), (21, "requested", None, ""),
        (30, "failed_again", 31, ""), (31, "failed_again", 30, ""),                                            # 순환
        (40, "failed_again", 777, "boom"),                                                                       # 이어진 행(777)이 표에 없다 → 숨기지 않는다
    ))
    v = {u: (x["view_state"], x["attempt"]) for u, x in c.items()}
    r = {u: x["retries"] for u, x in c.items()}                                                                # 사람이 읽는 「재시도한 횟수」
    assert v[1] == ("need", 1) and v[2] == ("running", 1) and v[3] == ("running", 1) and v[4][0] == "hidden"
    assert v[5] == ("refused", 1) and v[6] == ("failed", 1)
    assert v[10][0] == "hidden" and v[11][0] == "hidden" and v[12] == ("failed", 3)
    assert v[20][0] == "hidden" and v[21] == ("running", 2)
    assert v[30][0] == "hidden" and v[31][0] == "hidden" and v[30][1] <= 2 and v[31][1] <= 2                   # 순환이어도 끝난다
    assert v[40] == ("failed", 1)
    assert (r[1], r[2], r[3]) == (0, 0, 0)                                                                    # 한 번도 재시도하지 않았거나 진행 중인 첫 요청
    assert r[6] == 1 and r[40] == 1 and r[5] == 1                                                             # 이어진 행 없는 failed_again: 위치(1) 그대로
    assert r[12] == 2 and r[21] == 1                                                                           # 재시도로 생긴 none 행: 위치 − 1 (3번째 행 → 2회, 2번째 행 → 1회)
    assert mf.classify_failures([]) == {}


def test_refuse_reason_parsing_and_prefix_is_the_pipeline_constant():
    """재시도 불가 사유: 「재시도 불가: 」 뒤 ~ 마지막 「 | 원래: 」 앞. 접두·구분자는 파이프라인(lib/failures.py)의 상수와 같은 객체다(모니터 이미지에서도 import 된다 —
    numpy 없이 import 되는지는 test_monitor_modules_import_without_numpy 가 monitor_failures 로 확인)."""
    from lib import failures
    from lib import monitor_failures as mf
    assert mf.REFUSE_PREFIX is failures.REFUSE_PREFIX and mf.ORIGIN_SEP is failures.ORIGIN_SEP
    assert mf.refuse_reason("재시도 불가: 화자 s1 비활성 | 원래: boom") == "화자 s1 비활성"
    assert mf.refuse_reason("재시도 불가: 겹침 | 원래: a | 원래: boom") == "겹침 | 원래: a"                      # 마지막 구분자 뒤만 원래 에러
    assert mf.refuse_reason("재시도 불가: 잘려서 구분자 없음") == "잘려서 구분자 없음"
    assert mf.refuse_reason("boom") is None and mf.refuse_reason(None) is None
    assert mf.VIEW_STATES == ("need", "running", "failed", "refused", "accepting") and mf.CLICKABLE_VIEWS == ("need", "failed")


def test_failures_period_and_state_vocabulary_matches_contract():
    """재시도 상태 5종·누를 수 있는 상태 2종은 계약 §2·§3 그대로."""
    from lib import monitor_failures as mf
    assert mf.RETRY_STATES == ("none", "requested", "queued", "done", "failed_again") and mf.RETRYABLE_STATES == ("none", "failed_again")
    assert mf.PERIODS == ("all", "today", "7d") and mf.PAGE_MAX * 2 <= mq.UTT_IN_MAX


def test_retry_post_is_refused_when_off_without_touching_any_db(tmp_path):
    """재시도 계정이 없으면(retry=None) POST 는 본문과 무관하게 403 — 읽기 소스의 DB 는 건드리지도 않는다(DB 객체가 None 이어도 통과)."""
    from tests import monitorkit as kit
    from workflows import monitor_app
    src = monitor_app.Source("t", mq.MonitorDb("t", None))                                # type: ignore[arg-type]
    c = kit.make_app(kit.make_cfg(), [src]).test_client()
    for kw in ({"json": {"utt_ids": [1]}}, {"data": "x"}, {"json": {"utt_ids": "bad"}}):
        r = c.post("/api/monitoring/retry", **kw)
        assert r.status_code == 403 and "꺼져" in r.get_json()["error"], kw


def test_daily_view_fills_missing_days_and_fail_rate():
    """빠진 날은 0, 실패율 = 실패 ÷ (성공+실패), 인프라별 시간."""
    today = date(2026, 10, 1)
    rows = [{"day": "2026-10-01", "infra_id": "x", "synth_sec": 7200.0, "utt_ok": 90, "utt_fail": 10, "file_bytes": 0, "batches": 1},
            {"day": "2026-10-01", "infra_id": "y", "synth_sec": 3600.0, "utt_ok": 10, "utt_fail": 0, "file_bytes": 0, "batches": 1},
            {"day": "2026-09-29", "infra_id": "x", "synth_sec": 3600.0, "utt_ok": 5, "utt_fail": 0, "file_bytes": 0, "batches": 1}]
    v = mq.daily_view(rows, today, 3)["days"]
    assert [d["date"] for d in v] == ["2026-09-29", "2026-09-30", "2026-10-01"]
    assert v[1]["synth_h"] == 0.0 and v[1]["fail_rate"] is None
    assert v[2]["synth_h"] == pytest.approx(3.0) and v[2]["fail_rate"] == pytest.approx(10 / 110)
    assert v[2]["by_infra"] == {"x": 2.0, "y": 1.0} and v[2]["today"] and not v[0]["today"]


def test_listen_item_audio_url_is_quoted():
    """음성 주소는 소스·경로를 조각마다 URL 인코딩한다 (경로 안의 특수문자가 주소를 깨지 않게)."""
    from urllib.parse import quote
    base = dict.fromkeys(("utt_id", "batch_id", "seq", "speaker_id", "bin_id", "text_id", "text", "asr_text", "synth_at",
                          "synth_done_at", "node", "gpu_index", "n_syllables", "est_sec", "duration_sec", "syl_per_sec",
                          "hit_token_limit", "token_cap", "n_tokens", "lead_sil_ms", "trail_sil_ms", "mid_sil_ratio",
                          "max_mid_sil_ms", "lufs", "peak_dbfs", "clip_ratio", "cer", "spk_sim"))
    r = dict(base, filepath="a b/c#d.flac", hit_token_limit=1, duration_sec=2.0, est_sec=1.0)
    it = mq.listen_item(r, "내 소스", "/root", lambda x: quote(str(x), safe=""))
    assert it["audio_url"] == "/audio/%EB%82%B4%20%EC%86%8C%EC%8A%A4/a%20b/c%23d.flac"
    assert it["scores"]["hit_token_limit"] is True and it["scores"]["length_ratio"] == 2.0
    assert mq.listen_item(r, "s", None, str)["audio_url"] is None            # audio_root 없으면 재생 비활성


def test_filter_speakers():
    """검색(ID·참조 문장)·활성 여부·정렬."""
    rows = [{"speaker_id": "a1", "ref_text": "안녕하세요", "active": True, "synth_h": 1.0, "created_at": "2026-01-01"},
            {"speaker_id": "b2", "ref_text": "감사합니다", "active": False, "synth_h": 5.0, "created_at": "2026-02-01"},
            {"speaker_id": "c3", "ref_text": "안녕", "active": True, "synth_h": 3.0, "created_at": "2026-03-01"}]
    ids = lambda xs: [x["speaker_id"] for x in xs]  # noqa: E731
    assert ids(mq.filter_speakers(rows)) == ["b2", "c3", "a1"]
    assert ids(mq.filter_speakers(rows, sort="synth_asc")) == ["a1", "c3", "b2"]
    assert ids(mq.filter_speakers(rows, q="안녕", sort="id")) == ["a1", "c3"]
    assert ids(mq.filter_speakers(rows, active="0")) == ["b2"]
    assert ids(mq.filter_speakers(rows, sort="newest")) == ["c3", "b2", "a1"]
    assert ids(mq.filter_speakers(rows, q="B2")) == ["b2"]


# ---------------------------------------------------------------- Speaker 현황 (요약 통계)


def _sp(platform="radio", gender="F", phone=False, dnsmos=3.0, ref=7.0, h=1.0, age=None):
    return {"platform": platform, "gender": gender, "phone_like": phone, "dnsmos": dnsmos, "ref_sec": ref, "synth_h": h, "age_bucket": age}


COLS = ["speaker_id", "platform", "gender_est", "phone_like", "dnsmos_ovrl", "ref_duration_sec", "meta"]


def test_speaker_stats_view_counts_and_unknowns():
    """화자 수(등록된 전체)·성별(M·F 외는 모름)·출처(빈 값은 미상, 많은 순)·전화음(없음은 모름) — 센 값이 맞고 합이 전체와 같다."""
    rows = [_sp(), _sp(gender="M", platform="podcast", phone=True), _sp(gender="U"), _sp(gender="", platform="", phone=None),
            _sp(gender="M", platform="radio")]
    v = mq.speaker_stats_view([{"rows": rows, "cols": COLS}])
    assert v["total"] == 5 and not {"active", "inactive", "shown", "active_only"} & set(v)
    assert v["gender"] == {"M": 2, "F": 1, "U": 2} and sum(v["gender"].values()) == 5
    assert v["platform_counts"] == {"youtube": 0, "podcast": 1, "radio": 3, "nia": 0} and v["all"] == 5 and "platform" not in v          # 칩별 화자 수(미상은 칩이 아니다)
    assert v["phone"] == {"yes": 1, "no": 3, "unknown": 1} and v["missing_cols"] == []
    with pytest.raises(TypeError):                                                         # 활성만 보는 인자는 없다
        mq.speaker_stats_view([{"rows": rows, "cols": COLS}], active_only=True)
    e = mq.speaker_stats_view([{"rows": [], "cols": COLS}])
    assert e["total"] == 0 and e["dnsmos"]["n"] == 0 and e["dnsmos"]["bins"] == [] and e["synth_h"]["median"] is None
    assert mq.speaker_stats_view([])["total"] == 0                                         # 소스가 하나도 없어도 죽지 않는다


LBINS = [{"id": 0, "lo_sec": 0.0, "hi_sec": 2.0}, {"id": 1, "lo_sec": 2.0, "hi_sec": 5.0}, {"id": 2, "lo_sec": 5.0, "hi_sec": 10.0},
         {"id": 3, "lo_sec": 10.0, "hi_sec": None, "out_of_range": True}]


def test_length_bin_share_sums_sources_folds_unknown_ids_and_hides_empty_overflow():
    """소스별 구간 합을 더한다 · 표에 없는 구간 id 는 「범위 밖」 에 합쳐 비율 합이 100% · 범위 밖은 값이 있을 때만 · 빈 구간은 0% 로 남는다 · bins 가 없으면 빈 목록."""
    a, b = {"bin_sec": {0: 3600.0, 1: 7200.0}}, {"bin_sec": {1: 3600.0, 9: 3600.0}}          # 9 = 표에 없는 id
    lb = mq.length_bin_share([a, b], LBINS)
    assert [x["bin"] for x in lb["bins"]] == [0, 1, 2, 3] and lb["total_h"] == pytest.approx(5.0)
    assert [x["hours"] for x in lb["bins"]] == [pytest.approx(v) for v in (1.0, 3.0, 0.0, 1.0)]
    assert [x["share"] for x in lb["bins"]] == [pytest.approx(v) for v in (0.2, 0.6, 0.0, 0.2)]
    assert sum(x["share"] for x in lb["bins"]) == pytest.approx(1.0) and lb["bins"][3]["out_of_range"] and lb["bins"][2]["share"] == 0.0
    c = mq.length_bin_share([{"bin_sec": {0: 7200.0}}], LBINS)
    assert [x["bin"] for x in c["bins"]] == [0, 1, 2] and c["bins"][0]["share"] == 1.0           # 범위 밖은 값이 없어 숨김
    z = mq.length_bin_share([{"bin_sec": {}}], LBINS)
    assert z["total_h"] == 0.0 and [x["share"] for x in z["bins"]] == [0.0, 0.0, 0.0]
    assert mq.length_bin_share([], None) == {"total_h": 0.0, "bins": []} and "length_bins" not in mq.speaker_stats_view([])


def test_norm_platform_and_chip_filter_union_keeps_top_box_all():
    """출처 필터: 칩 이름 정규화(소문자·공백·yt 별칭) · 합집합 · 품질 3개 통계(음질·참조 음성 길이·전화음)만 다시 센다 · 맨 위(화자 수·성별·출처)는 전체 그대로 ·
    칩별 화자 수(0명 포함) · 선택에 맞는 화자가 없으면 n=0 과 빈 통계."""
    assert [mq.norm_platform(x) for x in (" YouTube ", "YT", "Radio", "podcast", None, "")] == ["youtube", "youtube", "radio", "podcast", "", ""]
    rows = [_sp(platform="radio", dnsmos=3.0, ref=4.0, phone=True), _sp(platform="radio", dnsmos=2.0, ref=6.0), _sp(platform="podcast", dnsmos=4.0, ref=9.0),
            _sp(platform="YouTube ", dnsmos=1.5, ref=2.0), _sp(platform="yt", gender="M"), _sp(platform="")]
    parts = [{"rows": rows, "cols": COLS}]
    v0 = mq.speaker_stats_view(parts)
    assert v0["platform_counts"] == {"youtube": 2, "podcast": 1, "radio": 2, "nia": 0} and v0["filter"] == {"platforms": [], "n": 6}
    r = mq.speaker_stats_view(parts, ["radio"])
    assert r["filter"] == {"platforms": ["radio"], "n": 2} and r["phone"] == {"yes": 1, "no": 1, "unknown": 0}
    assert (r["dnsmos"]["min"], r["dnsmos"]["median"], r["dnsmos"]["max"]) == (2.0, pytest.approx(2.5), 3.0) and (r["ref_sec"]["min"], r["ref_sec"]["median"], r["ref_sec"]["max"]) == (4.0, pytest.approx(5.0), 6.0)
    assert (r["total"], r["gender"], r["all"], r["platform_counts"]) == (2, {"M": 0, "F": 2, "U": 0}, v0["all"], v0["platform_counts"])      # 맨 위 박스는 선택을 따르고, 칩별 화자 수·전체 수는 전체 기준
    u = mq.speaker_stats_view(parts, ["radio", "podcast"])                                   # 합집합, 칩 순서(youtube·podcast·radio·nia)로 돌려준다
    assert u["filter"] == {"platforms": ["podcast", "radio"], "n": 3} and u["dnsmos"]["n"] == 3 and u["dnsmos"]["max"] == 4.0
    y = mq.speaker_stats_view(parts, ["youtube"])                                            # 별칭 yt 와 「YouTube 」 모두 youtube
    assert y["filter"]["n"] == 2 and y["dnsmos"]["min"] == 1.5
    e = mq.speaker_stats_view(parts, ["nia"])                                                # 화자 0명 출처
    assert e["filter"] == {"platforms": ["nia"], "n": 0} and e["dnsmos"]["n"] == 0 and e["dnsmos"]["bins"] == [] and e["phone"] == {"yes": 0, "no": 0, "unknown": 0} and e["total"] == 0 and e["all"] == 6
    assert mq.speaker_stats_view(parts, ["radio", "podcast", "youtube", "nia"])["filter"]["n"] == 5      # 칩에 없는 출처(빈 값)는 전체 선택에도 안 들어간다


def test_speaker_fail_view_totals_top_n_rates_and_kinds():
    """화자별 실패: 처음 실패 합·그중 해결 안 됨·비율 · 상위 10명(처음 실패 많은 순 → 실패율 → ID) · 실패율 = 처음 실패 ÷ (성공 + 처음 실패) · 분류 최다 2개 ·
    처음 실패 0 인 화자는 표에서 뺀다 · 실패 0건·표 없음·소스 합산."""
    fp = lambda sp, ok_total, trunc=False: {"has_table": True, "speakers": sp, "ok_total": ok_total, "truncated": trunc}  # noqa: E731
    a = {"speaker_id": "a", "first": 10, "open": 2, "ok": 90, "kinds": {"silent_audio": 6, "truncated_audio": 3, "other": 1}}
    b = {"speaker_id": "b", "first": 10, "open": 0, "ok": 10, "kinds": {"other": 10}}
    c = {"speaker_id": "c", "first": 0, "open": 1, "ok": 50, "kinds": {}}
    many = [{"speaker_id": f"s{i:02d}", "first": 1, "open": 0, "ok": 99, "kinds": {"x": 1}} for i in range(12)]
    v = mq.speaker_fail_view([{"fail": fp([a, b, c] + many, 1000)}])
    assert (v["has_table"], v["first_total"], v["open_total"], v["n_speakers"]) == (True, 32, 3, 14)
    assert v["open_share"] == pytest.approx(3 / 32) and v["rate"] == pytest.approx(32 / 1032) and v["truncated"] is False
    assert [r["speaker_id"] for r in v["top"]] == ["b", "a"] + [f"s{i:02d}" for i in range(8)] and len(v["top"]) == mq.SPEAKER_FAIL_TOP == 10
    assert v["top"][0]["rate"] == pytest.approx(0.5) and v["top"][1]["rate"] == pytest.approx(0.1) and v["top"][2]["rate"] == pytest.approx(0.01)
    assert v["top"][1]["kinds"] == [{"kind": "silent_audio", "n": 6}, {"kind": "truncated_audio", "n": 3}] and v["top"][1]["open"] == 2
    z = mq.speaker_fail_view([{"fail": fp([], 100)}])                                         # 실패가 하나도 없다
    assert z["has_table"] is True and z["first_total"] == 0 and z["top"] == [] and z["open_share"] is None and z["rate"] == 0.0
    assert mq.speaker_fail_view([{"fail": {"has_table": False, "speakers": [], "ok_total": 0, "truncated": False}}])["has_table"] is False
    assert mq.speaker_fail_view([{}])["has_table"] is False and mq.speaker_fail_view([])["has_table"] is False
    two = mq.speaker_fail_view([{"fail": fp([a], 100, True)}, {"fail": fp([b], 20)}])         # 소스 둘: 합산
    assert two["first_total"] == 20 and two["rate"] == pytest.approx(20 / 140) and two["truncated"] is True and [r["speaker_id"] for r in two["top"]] == ["b", "a"]


def test_dynamic_platform_chips_nia_prefix_and_other_values():
    """새 platform 값이 들어와도(nia_539 · nia_96 · 처음 보는 값) 칩이 DB 값에서 동적으로 만들어진다: 고정 4개(0명이어도) 뒤에 그 밖의 값(많은 순) · nia_ 접두사는 nia 에 묶음 ·
    필터는 같은 규칙 · 칩 수는 DB 값 기준(상수 없음) · 빈 값(미상)은 칩이 아니다."""
    assert mq.NIA_PREFIX == "nia_" and [mq.norm_platform(x) for x in ("nia_539", "NIA_96", " nia_1 ", "nia", "niagara")] == ["nia", "nia", "nia", "nia", "niagara"]
    rows = [_sp(platform="radio"), _sp(platform="nia_539"), _sp(platform="nia_539"), _sp(platform="nia_96"), _sp(platform="Foo-Src"), _sp(platform="foo-src"),
            _sp(platform="zzz"), _sp(platform=""), _sp(platform="podcast")]
    parts = [{"rows": rows, "cols": COLS}]
    v = mq.speaker_stats_view(parts)
    assert list(v["platform_counts"].items()) == [("youtube", 0), ("podcast", 1), ("radio", 1), ("nia", 3), ("foo-src", 2), ("zzz", 1)]
    assert v["total"] == 9 and v["filter"] == {"platforms": [], "n": 9}
    n = mq.speaker_stats_view(parts, ["nia"])                                    # nia_539·nia_96 모두
    assert n["filter"] == {"platforms": ["nia"], "n": 3}
    f = mq.speaker_stats_view(parts, ["foo-src", "zzz"])                          # 동적 값 합집합(고정 칩 순서 뒤)
    assert f["filter"] == {"platforms": ["foo-src", "zzz"], "n": 3}
    assert mq.speaker_stats_view(parts, ["nope"])["filter"] == {"platforms": ["nope"], "n": 0}      # DB 에 없는 이름 = 0명
    assert list(mq.speaker_stats_view([{"rows": [_sp(platform="radio")], "cols": COLS}])["platform_counts"].items()) == [("youtube", 0), ("podcast", 0), ("radio", 1), ("nia", 0)]
    assert mq.PLATFORM_TOKEN_RE.fullmatch("nia") and mq.PLATFORM_TOKEN_RE.fullmatch("foo-src.1") and not mq.PLATFORM_TOKEN_RE.fullmatch("a b") and not mq.PLATFORM_TOKEN_RE.fullmatch("")


def test_filter_listen_speakers_pure_rules():
    """화자 선정 규칙(순수): 출처(칩 이름 정규화)·성별 M·F·U(그 밖의 값은 U)·전화음만(NULL 은 아님)·정렬(값 없음은 뒤, 같은 값은 ID 순)."""
    def r(sid, plat="radio", g="F", ph=False, dn=3.0, ref=7.0):
        return {"speaker_id": sid, "platform": plat, "gender": g, "phone_like": ph, "dnsmos": dn, "ref_sec": ref}
    rows = [r("c", "nia_1", "M", True, 2.0, 5.0), r("a", "radio", "F", None, None, 9.0), r("b", "radio", "x", False, 2.0, None), r("d", "podcast", "", True, 4.0, 5.0)]
    f = mq.filter_listen_speakers
    ids = lambda **k: [x["speaker_id"] for x in f(rows, **k)]  # noqa: E731
    assert ids() == ["a", "b", "c", "d"] and ids(platform="nia") == ["c"] and ids(platform="radio") == ["a", "b"] and ids(gender="U") == ["b", "d"] and ids(gender="M") == ["c"]
    assert ids(phone=True) == ["c", "d"] and ids(phone=True, gender="U") == ["d"] and ids(platform="zzz") == []
    assert ids(sort="dnsmos_desc") == ["d", "b", "c", "a"] and ids(sort="dnsmos_asc") == ["b", "c", "d", "a"]        # 같은 값(2.0)은 ID 순, 값 없는 a 는 맨 뒤
    assert ids(sort="ref_desc") == ["a", "c", "d", "b"] and ids(sort="ref_asc") == ["c", "d", "a", "b"] and ids(sort="nope") == ["a", "b", "c", "d"]


def test_filter_listen_speakers_age_and_mixed_id_order():
    """나이 필터(age_bucket 규칙: 키 없음·8개 밖은 모름) · 기본 정렬은 spk·nia 접두가 섞여도 문자열 순서로 안정."""
    def r(sid, age=None):
        return {"speaker_id": sid, "platform": "radio", "gender": "F", "phone_like": False, "dnsmos": 3.0, "ref_sec": 7.0, "age_bucket": age}
    rows = [r("spk_b", "20대"), r("nia000010", "어린이"), r("spk_a"), r("nia000002", "외계인"), r("nia000001", "20대")]
    f = mq.filter_listen_speakers
    ids = lambda **k: [x["speaker_id"] for x in f(rows, **k)]  # noqa: E731
    assert ids() == ["nia000001", "nia000002", "nia000010", "spk_a", "spk_b"] == sorted(x["speaker_id"] for x in rows)
    assert ids(age="20대") == ["nia000001", "spk_b"] and ids(age="어린이") == ["nia000010"] and ids(age="모름") == ["nia000002", "spk_a"] and ids(age="30대") == []
    assert ids(age="20대", sort="dnsmos_desc") == ["nia000001", "spk_b"]                                      # 같은 값이면 ID 순


def test_page_listen_list_layout_rules_and_row_cells():
    """들어보기 화자 목록: 높이 = 머리글 + 행 5개로 고정하고 안에서 스크롤(머리글 sticky) · 행은 한 줄(높이 고정·참조 문장 말줄임+title) · 「더 보기」는 스크롤 영역 바로 아래 ·
    선택한 행은 배경+왼쪽 막대 · 세부 통계는 목록 바로 아래(DOM 순서) · 나이 칩 8개."""
    css = PAGE_HTML.split("<style>")[1].split("</style>")[0]
    assert ".ls-scroll{--ls-head:30px;--ls-row:45px;max-height:calc(var(--ls-head) + 5 * var(--ls-row));overflow-y:auto}" in css
    assert ".ls-scroll .som-seg-tbl th{position:sticky;top:0;z-index:1;height:30px;" in css and ".ls-scroll .som-seg-tbl td{height:44px;padding:0 8px;vertical-align:middle;white-space:nowrap}" in css
    assert ".ls-scroll .ls-reftxt{max-width:240px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}" in css and ".binbar{display:flex;height:8px;width:120px;" in css
    assert "tr.ls-row.is-sel td{background:var(--surface-2)}" in css and "tr.ls-row.is-sel td:first-child{box-shadow:inset 3px 0 0 var(--accent)}" in css
    js = PAGE_HTML.split("function renderLsList(", 1)[1].split("function loadLsList(", 1)[0]
    assert js.index('<div class="ls-scroll">') < js.index("<thead>") < js.index("</tbody></table></div>") < js.index('<div class="pager">') < js.index("data-ls-more")      # 「더 보기」는 스크롤 영역 바로 아래
    assert "명 중 ' + num(lsList.length, 0) + '명 표시" in js and 'class="ls-reftxt" title="' in js and "lsBinBar(r)" in js
    assert PAGE_HTML.index('id="ls-pick"') < PAGE_HTML.index('id="ls-spk-result"') < PAGE_HTML.index('id="ls-sent-head"') < PAGE_HTML.index('id="ls-result"')
    pick = PAGE_HTML.split("function renderLsPick(){", 1)[1].split("function renderLsList(", 1)[0]
    assert pick.count("var SEP = '<span class=\"ls-sep\" aria-hidden=\"true\"></span>';") == 1 and "'|'" not in pick and ">|<" not in pick    # 구분자는 요소 하나(글자 | 아님)
    assert pick.count("), true) +") == 4 and pick.count("), false) +") == 1 and "lsPhone, false), true) + '</div></div>'" in pick and pick.count("grp(") == 6    # 그룹 5개(정의 1 + 호출 5), 구분자는 첫 그룹(출처)만 없다 → 4개
    assert pick.index("grp('출처'") < pick.index("grp('성별'") < pick.index("grp('나이'") < pick.index("grp('정렬'") < pick.index("data-ls-phone")      # 순서
    assert "'<div class=\"ls-grp\">' + (sep ? SEP : '') + (label" in pick and "(sep ? SEP : '') + '</div>'" not in pick      # 구분자는 그룹 안 맨 앞(왼쪽) — 뒤가 아니다
    assert ".ls-sep{position:absolute;left:9px;top:50%;margin-top:-11px;width:2px;height:22px;background:var(--muted)}" in css
    assert ".ls-grp{position:relative;display:flex;align-items:center;gap:10px;flex-wrap:nowrap;white-space:nowrap;padding-left:20px}" in css
    assert ".ls-prow{overflow:hidden;margin-bottom:8px}" in css and ".ls-line{display:flex;align-items:center;flex-wrap:wrap;row-gap:8px;margin-left:-20px}" in css      # 잘라내는 상자 + 음수 margin(= 그룹 왼쪽 여백 20px)
    assert pick.count('class="ls-prow"') == 1 and pick.count('class="ls-line"') == 1
    assert ".ls-prow .som-flabel{min-width:44px;font-weight:700;color:var(--text)}" in css and ".ls-prow [data-ls-phone]{font-weight:700;color:var(--text)}" in css      # 라벨·전화음 토글 글씨: 굵게 + 가장 밝은 글자색(칩 글씨는 그대로)
    assert ".ss-chip{display:flex;align-items:center;gap:5px;background:none;border:1px solid transparent;border-radius:6px;padding:3px 8px;font-size:11.5px;color:var(--muted);" in css and ".ss-chip.is-empty{opacity:.45}" in css      # 칩 모양·흐린 칩 opacity 는 그대로
    for gone in ("ls-detail", "loadLsDetail", "renderLsDetail", "lsFailText", "lsLenBins", "lbrow", "speaker_detail", "선택한 화자 — <span class=\"mono\">' + esc(d.speaker_id)"):      # 세부 통계 박스는 화면에 없고 화면은 speaker_detail 을 부르지 않는다
        assert gone not in PAGE_HTML, gone
    assert 'id="ls-sent-head">화자를 선택하세요</p>' in PAGE_HTML and "'선택한 화자 — <span class=\"mono\">' + esc(lsSel.id) + '</span>' : '화자를 선택하세요'" in PAGE_HTML and "var det = $('ls-sent');" in PAGE_HTML
    assert "LS_AGES = ['어린이', '10대', '20대', '30대', '40대', '50대', '60대 이상', '모름']" in PAGE_HTML and "scrollIntoView({block: 'nearest', behavior: 'smooth'})" in PAGE_HTML and "var first = !lsSel;" in PAGE_HTML


def test_age_bucket_eight_buckets_unknown_rules_and_view():
    """나이 8칸(어린이·10대…60대 이상·모름, 모름 맨 끝): 키 없음·NULL·빈 값·8개 밖의 값은 전부 모름(억지로 칸에 넣지 않는다) · 0명 칸도 응답에 있다 · 출처 선택이 나이 칸에도 적용된다."""
    assert mq.AGE_BUCKETS == ("어린이", "10대", "20대", "30대", "40대", "50대", "60대 이상", "모름")
    assert [mq.age_bucket({"age_bucket": x}) for x in ("20대", "어린이", "60대 이상", "모름", None, "", "외계인", "20", "20대 ", "null")] == \
        ["20대", "어린이", "60대 이상", "모름", "모름", "모름", "모름", "모름", "모름", "모름"] and mq.age_bucket({}) == "모름"
    rows = [_sp(age="20대"), _sp(age="20대"), _sp(age="어린이"), _sp(age=None), _sp(age="모름"), _sp(age="이상한값"), _sp(age="60대 이상", platform="podcast")]
    v = mq.speaker_stats_view([{"rows": rows, "cols": COLS}])
    assert [(a["bucket"], a["n"]) for a in v["age"]] == [("어린이", 1), ("10대", 0), ("20대", 2), ("30대", 0), ("40대", 0), ("50대", 0), ("60대 이상", 1), ("모름", 3)]
    assert sum(a["n"] for a in v["age"]) == v["total"] == 7
    r = mq.speaker_stats_view([{"rows": rows, "cols": COLS}], ["radio"])
    assert [(a["bucket"], a["n"]) for a in r["age"] if a["n"]] == [("어린이", 1), ("20대", 2), ("모름", 3)] and r["total"] == 6
    z = mq.speaker_stats_view([{"rows": [_sp(), _sp()], "cols": COLS}])                      # 나이 정보가 전혀 없으면 모름 100%
    assert [(a["bucket"], a["n"]) for a in z["age"] if a["n"]] == [("모름", 2)] and len(z["age"]) == 8


def test_gender_source_label_for_nia_prefix_and_estimate_for_others():
    """성별 출처 구분: nia_ 접두 출처는 사람이 붙인 라벨(label), 그 밖은 분류기 추정(est) — 선택에 든 화자 기준."""
    rows = [_sp(platform="nia_539", gender="M"), _sp(platform="nia_96", gender="F"), _sp(platform="radio", gender="F"), _sp(platform="")]
    parts = [{"rows": rows, "cols": COLS}]
    assert mq.speaker_stats_view(parts)["gender_src"] == {"label": 2, "est": 2}
    assert mq.speaker_stats_view(parts, ["nia"])["gender_src"] == {"label": 2, "est": 0}
    assert mq.speaker_stats_view(parts, ["radio"])["gender_src"] == {"label": 0, "est": 1}


def test_speaker_stats_view_merges_sources_and_flags_missing_columns():
    """소스가 둘이면 화자를 합쳐 센다. 한 소스라도 열이 없으면(이전 판 DB) 그 열을 「없음」 으로 알린다."""
    new, old = {"rows": [_sp(), _sp()], "cols": COLS}, {"rows": [_sp(platform="", gender="", phone=None, dnsmos=None)], "cols": ["speaker_id"]}
    v = mq.speaker_stats_view([new, old])
    assert v["total"] == 3 and v["platform_counts"]["radio"] == 2
    assert v["dnsmos"]["n"] == 2 and v["dnsmos"]["missing"] == 1
    assert v["missing_cols"] == ["platform", "gender_est", "phone_like", "dnsmos_ovrl", "ref_duration_sec", "meta"]


def test_speaker_stats_dist_min_median_max_and_fixed_bins():
    """음질(1~5점·0.25 간격)·길이(1초 간격, 15초 이상은 마지막 칸 [14,15) 에 합친다): 최소·중간(짝수 개는 가운데 둘의 평균)·최대 + 범위 밖 값도 양 끝 칸에 들어가 합이 보존된다."""
    dn = [2.72, 3.0, 3.67, 3.5, 0.5, 5.2]                               # 0.5 와 5.2 는 범위 밖
    rf = [4.8, 7.3, 12.5, 15.0, 40.0, 7.3]
    v = mq.speaker_stats_view([{"rows": [_sp(dnsmos=d, ref=r) for d, r in zip(dn, rf, strict=True)], "cols": COLS}])
    d = v["dnsmos"]
    assert (d["min"], d["max"], d["median"]) == (0.5, 5.2, pytest.approx((3.0 + 3.5) / 2))
    assert len(d["bins"]) == 16 and sum(b["n"] for b in d["bins"]) == 6 and d["bins"][0]["n"] == 1 and d["bins"][-1]["n"] == 1
    assert [b["n"] for b in d["bins"] if b["lo"] == 2.5] == [1] and [b["n"] for b in d["bins"] if b["lo"] == 3.5] == [2]    # 2.72 → [2.5,2.75)
    r = v["ref_sec"]
    assert len(r["bins"]) == 15 and sum(b["n"] for b in r["bins"]) == 6 and r["bins"][-1]["n"] == 2 and r["bins"][7]["n"] == 2   # 15·40 초 → 마지막 칸, 7.3 두 개 → [7,8)
    assert (r["min"], r["median"], r["max"]) == (4.8, pytest.approx((7.3 + 12.5) / 2), 40.0)


def test_speaker_stats_synth_hours_bins_follow_the_range():
    """화자당 합성 시간 칸은 최소~최대를 보기 좋은 너비(1·2·5×10^k)로 나눈다 — 0 시간대에서 수백 시간대·좁게 몰린 값까지 칸 수 ≤ 12,
    최소는 첫 칸 안에·최대는 마지막 칸 안에 있고, 칸이 이어지며 합이 보존된다."""
    assert [mq._nice_step(t) for t in (0.3, 7, 10, 41, 399, 1234, 0.0042)] == [pytest.approx(x) for x in (0.05, 1, 1, 5, 50, 200, 0.0005)]
    narrow = [100.0007, 100.034, 100.05] + [100.0 + 0.001 * i for i in range(2000)] + [122.68]       # 실제 DB 모양: 거의 다 100 시간 근처, 하나만 멀리
    for hs in ([0.0, 0.0, 0.0], [0.4], [0.0, 1.0], [3.3, 7.7, 10.0], list(range(0, 400)), [0.01 * i for i in range(500)], [1e6], [100.0] * 4, narrow):
        d = mq.speaker_stats_view([{"rows": [_sp(h=h) for h in hs], "cols": COLS}])["synth_h"]
        bins = d["bins"]
        assert sum(b["n"] for b in bins) == len(hs) and 1 <= len(bins) <= 12, hs
        assert bins[0]["lo"] <= min(hs) < bins[0]["hi"] and bins[-1]["lo"] <= max(hs) < bins[-1]["hi"], hs
        assert all(x["hi"] == pytest.approx(y["lo"]) for x, y in zip(bins, bins[1:], strict=False))
    d = mq.speaker_stats_view([{"rows": [_sp(h=h) for h in narrow], "cols": COLS}])["synth_h"]
    assert d["bins"][0]["lo"] == 100 and d["bins"][0]["n"] + d["bins"][1]["n"] + d["bins"][2]["n"] == len(narrow) - 1 and d["bins"][-1]["n"] == 1
    z = mq.speaker_stats_view([{"rows": [_sp(h=0.0)] * 3, "cols": COLS}])["synth_h"]
    assert z["bins"] == [{"lo": 0.0, "hi": 1.0, "n": 3}] and (z["min"], z["median"], z["max"]) == (0.0, 0.0, 0.0)      # 합성 전: 0 시간 칸 하나


def test_page_speaker_stats_tab_and_old_speaker_tab_removed():
    """Speaker 현황 탭 = DB 요약 한 가지. 옛 「화자 참조 음성」 탭(등록된 화자·선별 결과 파일·비슷한 쌍)과 refs API 호출은 화면에 없다."""
    assert 'data-tab="spstat">Speaker 현황</button>' in PAGE_HTML and 'id="page-spstat"' in PAGE_HTML
    for gone in ("화자 참조 음성", 'data-tab="speakers"', "page-speakers", "spdb-", "spf-", "spp-", "sp-pairs", "data-sp-view", "/api/monitoring/refs",
                 "/api/monitoring/ref_pairs", "/refaudio/file", "refs.jsonl", "선별 결과 파일", "비슷한 화자", "ss-active", "ss-count", "쓰는 화자", "쓰지 않음", "활성"):
        assert gone not in PAGE_HTML, gone
    js = PAGE_HTML.split("function renderSpStat(", 1)[1].split("function loadSpStat(", 1)[0]
    for label in ("화자 수", "나이 분포 (모름 포함)", "음질 점수 (dnsmos_ovrl, 1~5점)", "참조 음성 길이 (ref_duration_sec)", "전화음(phone_like) 비율"):
        assert label in js, label
    assert "출처(platform)별 비율" not in PAGE_HTML                                                                          # 출처 막대는 나이 막대로 바뀌었다(출처별 명수는 「화자 N명」 아래)
    assert "화자당 합성 시간" not in PAGE_HTML and "synth_h" not in js and "function fh(" not in PAGE_HTML     # 화면에서 뺐다(API 응답·쿼리·시험은 남김)
    assert "/api/monitoring/speaker_stats" in PAGE_HTML and "pager(d.total, flPage" in PAGE_HTML      # 실패 탭이 쓰는 쪽 나누기는 남아 있다
    sp_region = PAGE_HTML.split("/* ───────── Speaker 현황 탭 ───────── */", 1)[1].split("/* ───────── 실패 탭 ───────── */", 1)[0]     # Speaker 현황 코드 영역(들어보기의 화자 세부는 이 구간 합성 비율·실패를 쓴다)
    for gone in ("ssFailBlock", "화자별 실패", "처음 실패", "ssLenBins", "lbrow", "길이 구간별 합성 비율", "stat-wide", "function ssStack("):                 # 구간별 합성 비율·화자별 실패 블록은 Speaker 현황 화면에 없다
        assert gone not in sp_region, gone
    assert "stat-wide" not in PAGE_HTML and "function ssStack(" not in PAGE_HTML and "ssFailBlock" not in PAGE_HTML
    # 레이아웃: 맨 위 박스 하나(왼쪽 화자 수 · 오른쪽 성별/출처 막대 위아래) → 그 아래 품질 박스 3개(음질 · 참조 음성 길이 · 전화음)
    css = PAGE_HTML.split("<style>")[1].split("</style>")[0]
    assert ".stat-top{display:grid;grid-template-columns:auto var(--ss-w, minmax(calc((100% - 178px) / 2),max-content));justify-content:space-between;" in css and ".stat-top-r{display:contents}" in css and ".sb-item{white-space:nowrap}" in css      # 막대 열 최소 폭 = 옛 1/3 의 1.5배(=1/2), 박스 오른쪽 끝에 붙고 가운데가 빈 간격
    assert js.index("stat-top-l") < js.index("stat-top-r") < js.index('class="stat-grid"') and js.count("ssBar(") == 1 and js.count("ssGenderBar(") == 1 and js.count("ssBlock(") + js.count("ssHistBlock(") == 3
    assert ".stat-top-l{min-width:150px;grid-column:1;grid-row:1;align-self:stretch;display:flex;flex-direction:column;justify-content:center}" in css and ".stackbar{display:flex;height:9px;" in css   # 화자 수 칸 = 첫 줄 높이 + 안에서 세로 가운데, 막대 두께 9px
    assert PAGE_HTML.count("var SS_BAR_FACTOR = 1.95;") == 1 and PAGE_HTML.count("SS_BAR_FACTOR") == 2                  # 폭 계수는 한 곳 상수(정의 1 + 사용 1)
    assert "ssFitBars();\n}\n$('ss-result').addEventListener('click'" in PAGE_HTML and "window.addEventListener('resize', ssFitBars)" in PAGE_HTML and "--ss-w" in PAGE_HTML
    assert ".stat-top-r .sb{grid-column:2;min-width:0}" in css and ".stat-top-r .sb:first-child{align-self:center}" in css      # 성별 묶음도 첫 줄에서 세로 가운데 → 세로 중심이 같다
    assert "padding:14px 33px" in css.split(".stat-top{", 1)[1].split("}", 1)[0] and "SS_TOP_PAD = 66," in PAGE_HTML            # 좌우 여백 33px — JS 의 패딩 합 상수(33×2)와 같다
    assert "@media (max-width:760px){.stat-top{grid-template-columns:minmax(0,1fr);padding:14px 22px}" in css                  # 좁은 화면에서는 22px 로 되돌린다
    eta_px = re.search(r'class="som-num" style="font-size:(\d+)px">\' \+\s*\(d\.eta_date', PAGE_HTML).group(1)         # 상태 탭 「예상 도달일」 날짜 글자 크기
    assert f".stat-top-l .stat-big{{font-size:{eta_px}px;line-height:1;align-self:flex-start;position:relative;transform:translate(var(--ss-dx,0px),var(--ss-dy,0px))}}" in css and f".som-headline .som-num{{font-size:{eta_px}px;" in css and eta_px == "38"      # 화자 수 숫자 = 같은 크기
    assert ".stat-top-l .stat-big{transform:none}}" in css and "function ssNumShift(" in PAGE_HTML and "ssPlaceNumber(top);\n}\n" in PAGE_HTML      # 숫자만 transform 으로 옮긴다 — 좁은 화면은 제자리
    assert '<div class="stat-top-l"><div class="sb-label">화자 수</div>' in js      # 라벨 = 성별 제목 줄과 같은 .sb-label, 큰 숫자 60px(옛 30px 의 2배)
    # 성별 제목·범례: 선택에 든 화자가 NIA 뿐이면 라벨, 그 밖뿐이면 분류기 추정, 섞이면 둘 다(+ 혼합 표기). 마우스 설명: 임계값·모델 출처 + NIA 는 라벨
    assert "성별 비율 — ECAPA-TDNN 성별 분류기 추정" in PAGE_HTML and "성별 비율 — NIA 라벨" in PAGE_HTML and "성별 비율 — NIA는 라벨, 그 외 ECAPA-TDNN 분류기 추정" in PAGE_HTML
    assert "mode === 'est' ? '(추정)' : (mode === 'label' ? '(라벨)' : '')" in PAGE_HTML and "'NIA 라벨 + 추정 혼합'" in PAGE_HTML
    assert "0.80 이상이면 여(추정), 0.20 이하이면 남(추정), 그 사이는 모름" in PAGE_HTML and "JaesungHuh/voice-gender-classifier" in PAGE_HTML and "NIA(nia_ 로 시작하는 출처)의 성별은 사람이 붙인 라벨" in PAGE_HTML
    page = PAGE_HTML.split('id="page-spstat"', 1)[1].split('id="page-listen"', 1)[0]
    assert '<div class="hint">' not in page and 'id="ss-result"' in page                                                    # 탭 맨 위 설명 단락은 통째로 뺐다
    for gone in ("한국어 정확도", "참조 음성 소리는 읽지 않습니다", "집계표(agg_speaker_bin)의 합입니다", "분류기가 추정한 값", "아직 확인하지 않았습니다"):
        assert gone not in PAGE_HTML, gone
    help_txt = PAGE_HTML.split('class="stat-help" title="', 1)[1]                                                              # 전화음 비율 박스 설명(첫 문장만 · 기준값은 마우스 설명)
    tip, body = help_txt.split('">', 1)[0], help_txt.split('">', 1)[1].split("</div>", 1)[0]
    assert "−30 dB" in tip and "4.5~7.5 kHz" in tip and "1~3 kHz" in tip and "12명" in tip
    assert body.rsplit("'", 1)[1] == "전화 통화처럼 고음역대가 잘린 참조 음성의 비율"                                              # 첫 문장만(끝 마침표 없음 — 다른 박스 보조 글씨와 같다)
    assert not any(w in body for w in ("자동으로 판정", "기록용", "빼지는", "입니다", "높은 소리", "잘려 들리는"))                                       # 뒤 문장은 화면 본문에서 뺐다
    assert ".stat-help{font-size:12px;" in css and js.index("전화음(phone_like) 비율") < js.index("stat-help")
    assert ".qbox .q-top.q-top-c{display:flex;flex-direction:column}" in css and ".qbox .q-center{flex:1;display:flex;align-items:center;justify-content:center}" in css
    assert """<div class="q-center"><div class="stat-big">""" in PAGE_HTML and "'q-top-c'" in PAGE_HTML and "(topCls ? ' ' + topCls : '')" in PAGE_HTML      # 큰 숫자는 q-center 안 · 제목은 q-top 첫 요소 그대로
    assert "전화음 의심" not in PAGE_HTML                                                                                      # 「전화음 의심 N명 · 아님 N명 · 모름 N명」 줄은 뺐다
    assert ".stat-grid>.qbox{display:grid;grid-row:span 3;grid-template-rows:subgrid;margin-bottom:14px}" in css and "gap:0 14px" in css      # 같은 행 품질 박스는 세 줄을 공유(subgrid) → 가운데 줄(최소·중간·최대 / 설명)이 같은 높이
    assert js.count("ssHistBlock(") == 2 and "q-top" in PAGE_HTML and "q-mid" in PAGE_HTML and "q-note" in PAGE_HTML
    assert ".stat-help{font-size:12px;" in css and "line-height:1.5;cursor:help}" in css                                       # 옆 박스 .stat-row(12px · 행간 1.5)와 같은 줄 높이
    # 칩 + 품질 박스 3개를 한 박스로 묶는다(바깥은 얇은 테두리·어두운 바탕만, 안쪽 박스는 기존 모양) · 칩은 단일 선택
    assert ".som-block.ss-quality{background:var(--bg);padding:12px 12px 0}" in css and js.index("ssChips(d)") < js.index("stat-top-l") < js.index('<div class="som-block ss-quality"') < js.index('class="stat-grid"')      # 칩은 탭 맨 위(맨 위 박스보다 위)
    assert "esc(k) + '</button>'" in PAGE_HTML and "class=\"muted\">' + num(c, 0) + '명</span></button>'" not in PAGE_HTML                  # 칩은 이름만(명수 없음)
    assert "출처를 누르면 아래 통계량이 해당 출처 화자만으로 바뀝니다(다시 누르면 전체)" in PAGE_HTML and ".ss-chips-note{" in css and "<span class=\"note\">출처를 누르면" not in PAGE_HTML
    assert "function ssSources(" in PAGE_HTML and "'<div class=\"stat-src\">'" in PAGE_HTML and ".stat-src{position:absolute;top:100%;" in css and "ssSources(d) + '</div></div>'" in js      # 「화자 N명」 아래 출처별 명수(absolute — 라벨 위치·숫자 위치 규칙에 영향 없음)
    assert "SS_AGE_COLORS = {" in PAGE_HTML and "'모름': '#8b93a7'" in PAGE_HTML and "ssBar('나이 분포 (모름 포함)', d.age.map(" in js
    assert "countOnly ? esc(p.label) + ' · ' + num(p.n, 0) + '명 · ' + pct(p.n / total)" in PAGE_HTML and "(countOnly ? '' : ' (' + pct(p.n / total) + ')')" in PAGE_HTML      # 나이 범례는 명수만, 비율은 막대 칸 툴팁(「20대 · 120명 · 5.4%」)
    assert "max-width:var(--ss-srcw, 260px)" in css and ".stat-src .src-item{white-space:nowrap}" in css and "'--ss-srcw'" in PAGE_HTML      # 숫자 아래 출처 글씨는 왼쪽 빈 칸 폭 안
    assert "var ssNatural = 0;" in PAGE_HTML and "if (!filtered || !(natural > 0)){" in PAGE_HTML and "if (!filtered) ssNatural = m;" in PAGE_HTML      # 막대 폭은 필터 없음 상태에서 잰 값을 캐시해 쓴다 — 칩을 눌러도 막대 길이·시작점·숫자 위치 불변
    assert ".sb-legend-age{gap:4px 12px}" in css and "min-height:62px" not in css and "n, '', 'sb-legend-age', true)" in js and "(legCls ? ' ' + legCls : '')" in PAGE_HTML      # 나이 범례 줄바꿈으로 박스 높이가 흔들리지 않게 3줄 높이를 잡는다
    assert ".stat-src .dot{display:inline-block;" in css and "function srcPct(" in PAGE_HTML and "'<span class=\"src-item\" title=\"' + esc(k) + ' · ' + num(pc[k], 0) + '명\">" in PAGE_HTML and ".filter(function(k){ return pc[k] > 0; })" not in PAGE_HTML      # 출처별 명수: 0명인 출처도 숨기지 않는다
    assert "Array.prototype.slice.call(top.querySelectorAll('.sb-legend'), 0, 1)" in PAGE_HTML                                  # 막대 폭 계산은 성별(첫) 범례 기준 — 나이 범례가 폭을 키우지 않는다
    assert ".hist .hc i{display:block;width:100%;background:var(--ss-accent, var(--blue));" in css and ".ss-quality .stat-big{color:var(--ss-accent, var(--text))}" in css      # 출처 색은 CSS 변수 한 곳(--ss-accent)
    assert "box-shadow:inset 0 0 0 1px var(--chip, transparent)" in css and "style=\"--ss-accent:' + acc + '\"" in js and "style=\"--chip:' + col" in PAGE_HTML and "SS_PLATS" not in PAGE_HTML
    assert "margin-bottom:28px;padding:14px 33px}" in css.split(".stat-top{", 1)[1].split("}", 1)[0] + "}"                     # 맨 위 박스와 아래 큰 박스 사이 28px(옛 14px 의 2배)
    assert "'<span class=\"cnt\">(' + num(d.phone.yes, 0) + '명)</span></div></div>'" in js and ".q-center .stat-big{white-space:nowrap}" in css
    assert ".ss-quality .stat-big .cnt{font-size:14px;font-weight:600;color:var(--muted);margin-left:6px}" in css                  # 큰 % 옆 작은 명수(응답의 phone.yes)
    assert "minmax(340px,1fr));gap:0 14px" in css                                                                          # 바깥 박스 안쪽이 좁아져 3열이 유지되도록 최소 폭 360 → 340
    assert "ssSel = {};\n  if (!was) ssSel[k] = true;" in PAGE_HTML and "delete ssSel" not in PAGE_HTML                       # 단일 선택: 누른 칩만 켜고 다른 칩은 끈다, 켜진 칩을 다시 누르면 해제
    assert "esc(p.label)" in PAGE_HTML and "esc(d.missing_cols.join" in PAGE_HTML                        # DB 글(출처 이름·열 이름)은 escape


# ---------------------------------------------------------------- 캐시


def test_cache_ttl_stale_and_failure():
    """ttl 안이면 재계산 없음 · 갱신 스레드가 있으면 낡은 값 먼저 · 없으면 동기 계산 · 실패하면 낡은 값."""
    c = Cache()
    calls = []

    def fn():
        calls.append(1)
        return len(calls)

    assert c.get(("k",), fn, 100)[1] == 1 and c.get(("k",), fn, 100)[1] == 1 and len(calls) == 1
    assert c.get(("k",), fn, 0, stale_ok=True)[1] == 2                 # 갱신 스레드 없음 → 낡았으면 동기 계산
    c.has_warmer = True
    assert c.get(("k",), fn, 0, stale_ok=True)[1] == 2 and len(calls) == 2    # 스레드가 있으면 낡은 값을 먼저
    assert c.get(("k",), fn, 0, stale_ok=False)[1] == 3                # 낡은 값 금지면 계산

    def boom():
        raise RuntimeError("db down")

    assert c.get(("k",), boom, 0, stale_ok=False)[1] == 3              # 실패하면 마지막 값
    with pytest.raises(RuntimeError):
        c.get(("none",), boom, 0)                                      # 값도 없으면 오류 전파
    c.refresh(("k",), lambda: 99)
    assert c.peek(("k",))[1] == 99


# ---------------------------------------------------------------- 페이지 점검


def test_page_has_tabs_and_no_jinja_markers():
    """다섯 탭이 있고, 문구는 쉬운 한국어이며, DB 글을 escape 하는 도우미가 있다."""
    for w in ("실패 목록은 DB 업그레이드 뒤에 보입니다", "집계표에서 센 숫자라 지금도 보이지만", "지금까지의 실패도 이 목록에 채워집니다"):   # 실패 탭 「표 없음」 안내(사람 요청 설명 둘)
        assert w in PAGE_HTML, w
    assert 'data-tab="deadline"' not in PAGE_HTML and "마감 추적" not in PAGE_HTML
    for tab in ("status", "workers", "spstat", "listen", "failures"):
        assert f'data-tab="{tab}"' in PAGE_HTML
    for word in ("마지막 신호", "실시간의 N배", "끊김", "예상 도달일", "Speaker 현황", "합성 문장", "데몬 상태", "실패", "재시도"):
        assert word in PAGE_HTML
    for jargon in ("heartbeat", "batch ", "RTF"):          # 화면 문구에 영어 직역·약어가 그대로 나오지 않는다
        assert jargon not in PAGE_HTML.split("<script>")[0].split("</style>")[1], jargon
    assert "function esc(" in PAGE_HTML and "{{" not in PAGE_HTML and "{%" not in PAGE_HTML
    # 크롤러 페이지와 같은 색 변수
    for tok in ("--bg:#0f1117", "--surface:#1a1d27", "--border:#2d3148", "--accent:#63b3ed", "--green:#48bb78"):
        assert tok in PAGE_HTML





def test_classify_marks_retry_success_one_line_per_sentence_with_retry_count():
    """재시도 성공(done) = 사슬의 마지막 행 한 줄. 앞쪽 failed_again 은 숨김 그대로, done 의 view_state 도 hidden 그대로(기존 분류 불변)이고 succeeded 만 얹는다.
    N회째(retries) = 그 행까지 한 재시도 횟수: 원래 실패를 한 번 재시도해 성공 = 1, 사슬 3개째에서 성공 = 3."""
    from lib import monitor_failures as mf
    c = mf.classify_failures(_light(
        (1, "done", 900, ""),                                                                                  # 원래 실패 → 재시도 1번에 성공
        (10, "failed_again", 11, "boom"), (11, "done", 901, ""),                                              # 10 → 11(성공): 2회째
        (20, "failed_again", 21, "boom"), (21, "failed_again", 22, "boom"), (22, "done", 902, ""),          # 3회째
        (30, "none", None, ""), (31, "failed_again", None, "boom"), (32, "requested", None, ""), (33, "none", None, "재시도 불가: ")))
    assert [u for u, x in c.items() if x["succeeded"]] == [1, 11, 22]
    assert (c[1]["retries"], c[11]["retries"], c[22]["retries"]) == (1, 2, 3)
    assert all(c[u]["view_state"] == "hidden" for u in (1, 10, 11, 20, 21, 22))
    assert not any(c[u]["succeeded"] for u in (10, 20, 21, 30, 31, 32, 33)) and not any(c[u]["retryable"] for u in (1, 11, 22))
    assert mf.FILTER_VIEWS == mf.VIEW_STATES + ("succeeded", "accepted") and mf.VIEW_STATES == ("need", "running", "failed", "refused", "accepting")


def _snap_facts(**over):
    day = {"synth_sec": 0.0, "utt_ok": 0, "utt_fail": 0, "file_bytes": 0, "batches": 0}
    f = {"synth_sec": 0.0, "pass_sec": 0.0, "cheap_unqc_sec": 0.0, "qc_sec": 0.0, "planned_sec": 0.0, "utt_ok": 90, "file_bytes": 0, "batch_status": {},
         "by_infra": [], "server_time": "2026-10-03 12:00:00", "today": dict(day, utt_ok=9, utt_fail=5), "yesterday": day,
         "all_days": dict(day, utt_ok=100, utt_fail=50)}
    f.update(over)
    return f


def test_snapshot_view_open_fail_chip_and_rate_use_the_unresolved_count():
    """칩 N = 해결 안 된 실패, 실패율 = N ÷ (성공 문장 + N) — 전체 칸(분모 = 성공 utt_ok), 오늘 칸(분모 = 오늘 성공 + 오늘 N). 옛 필드(utt_fail·fail_rate·today_*)는 의미 그대로."""
    v = mq.snapshot_view(_snap_facts(open_fail=10, today_open_fail=1, open_fail_srcs=1, open_fail_legacy=0, open_fail_truncated=0), 1000.0)
    assert (v["open_fail"], v["today_open_fail"], v["open_fail_basis"], v["open_fail_truncated"]) == (10, 1, "open", False)
    assert v["open_fail_rate"] == pytest.approx(10 / (90 + 10)) and v["today_open_fail_rate"] == pytest.approx(1 / (9 + 1))
    assert v["utt_fail"] == 50 and v["fail_rate"] == pytest.approx(50 / 150) and v["today_utt_fail"] == 5 and v["today_fail_rate"] == pytest.approx(5 / 14)   # 감사용 누적 시도
    z = mq.snapshot_view(_snap_facts(utt_ok=0, today=dict(_snap_facts()["today"], utt_ok=0), open_fail=0, today_open_fail=0, open_fail_srcs=1, open_fail_legacy=0), 1000.0)
    assert z["open_fail_rate"] is None and z["today_open_fail_rate"] is None                                  # 분모 0 — 0 나눗셈 없이 None
    t = mq.snapshot_view(_snap_facts(open_fail=10, today_open_fail=1, open_fail_srcs=1, open_fail_legacy=0, open_fail_truncated=1), 1000.0)
    assert t["open_fail_truncated"] is True


def test_snapshot_view_open_fail_falls_back_to_legacy_values_and_says_so():
    """utt_failures 가 없는 DB(소스 전부)는 예전 값(utt_fail·fail_rate·today_*)으로 대신하고 basis='legacy'. 일부만 없으면 'mixed'(있는 소스의 값에 없는 소스의 누적 시도 값이 더해진 수). 필드가 아예 없는 옛 사실도 legacy."""
    for facts in (_snap_facts(), _snap_facts(open_fail=50, today_open_fail=5, open_fail_srcs=1, open_fail_legacy=1, open_fail_truncated=0)):
        v = mq.snapshot_view(facts, 1000.0)
        assert v["open_fail_basis"] == "legacy" and v["open_fail"] == v["utt_fail"] == 50 and v["today_open_fail"] == v["today_utt_fail"] == 5
        assert v["open_fail_rate"] == v["fail_rate"] and v["today_open_fail_rate"] == v["today_fail_rate"] and v["open_fail_truncated"] is False
    m = mq.snapshot_view(_snap_facts(open_fail=12, today_open_fail=2, open_fail_srcs=2, open_fail_legacy=1), 1000.0)
    assert m["open_fail_basis"] == "mixed" and m["open_fail"] == 12 and m["open_fail_rate"] == pytest.approx(12 / (90 + 12))


def test_open_fail_facts_substitutes_legacy_values_per_source_when_the_table_is_missing_or_unreadable(monkeypatch):
    """소스 하나의 사실: 표가 없거나(legacy) 읽기 오류(pymysql.MySQLError)면 그 소스의 숫자는 집계표의 누적 시도 값으로 바뀌고 open_fail_legacy=1 — 소스가 여럿(mixed)일 때 합산이 맞는다.
    표가 있으면 그 값 그대로(대체 없음)."""
    import pymysql

    from lib import monitor_failures as mf
    leg = {"open_fail": 0, "today_open_fail": 0, "open_fail_srcs": 1, "open_fail_legacy": 1, "open_fail_truncated": 0}
    monkeypatch.setattr(mf, "open_failure_facts", lambda m, now=None: dict(leg))
    assert mq.open_fail_facts(None, None, 50, 5) == dict(leg, open_fail=50, today_open_fail=5)               # type: ignore[arg-type]

    def boom(m, now=None):
        raise pymysql.MySQLError("denied")
    monkeypatch.setattr(mf, "open_failure_facts", boom)
    assert mq.open_fail_facts(None, None, 50, 5) == dict(leg, open_fail=50, today_open_fail=5)               # type: ignore[arg-type]
    ok = {"open_fail": 7, "today_open_fail": 2, "open_fail_srcs": 1, "open_fail_legacy": 0, "open_fail_truncated": 1}
    monkeypatch.setattr(mf, "open_failure_facts", lambda m, now=None: dict(ok))
    assert mq.open_fail_facts(None, None, 50, 5) == ok                                                       # type: ignore[arg-type]


def test_page_status_chip_uses_open_fail_fields_with_new_tooltips_and_plus_mark():
    """상태 탭: 칩 글자는 「실패 N건」 그대로이고 N·실패율은 새 필드, 숫자 뒤 「+」(잘림)·마우스 설명은 새 정의(옛 필드는 화면에서 안 쓴다). 칩을 누르면 실패 탭으로 가는 단추는 그대로."""
    body = PAGE_HTML.split("function renderMatrix(d){", 1)[1].split("function renderTextWarn(", 1)[0]
    assert "d.open_fail_rate" in body and "d.today_open_fail_rate" in body and "num(d.open_fail, 0) + '건'" in body and "num(d.today_open_fail, 0) + '건'" in body
    assert "d.utt_fail" not in body and "d.fail_rate" not in body and "d.today_fail_rate" not in body and "d.today_utt_fail" not in body
    assert "chipBtn('var(--red)', '실패'" in body and 'data-goto-fail="all"' in body and 'data-goto-fail="today"' in body
    assert "d.open_fail_truncated ? '+' : ''" in body and body.count("d.open_fail_truncated ? '+' : ''") == 2
    tip = PAGE_HTML.split("function failTip(", 1)[1].split("function renderMatrix(", 1)[0]
    assert "아직 해결 안 된 실패" in body and "재시도로 성공" in tip and "legacy" in tip and "mixed" in tip and "최근 일부만 계산" in tip


def test_page_retry_success_row_shows_sound_instead_of_button_and_checkbox():
    """재시도 성공 행: 「재시도 성공 · N회째」, 단추·체크박스 없음(자리만 빈 칸), 새 소리는 preload=none 재생(retry.audio_url, esc), 없으면 「소리를 찾을 수 없음」."""
    row = PAGE_HTML.split("function flState(", 1)[1].split("function renderFailures(", 1)[0]
    ok = row.split("if (vs === 'succeeded' || vs === 'accepted')", 1)[1].split("\n", 2)[:2]
    ok = "".join(ok)
    assert "it.retry && it.retry.audio_url" in ok and 'preload="none"' in ok and "esc(it.retry.audio_url)" in ok and "소리를 찾을 수 없음" in ok and "data-fl-retry" not in ok
    assert "'succeeded'" in row and "(vs === 'failed' || vs === 'succeeded') && it.retries ? ' · ' + it.retries + '회째'" in row
    assert "it.succeeded || it.accepted ? '<td></td>' : '<td><input type=\"checkbox\"" in row
    assert "succeeded: '재시도 성공'" in PAGE_HTML and "succeeded: ' ok'" in PAGE_HTML





def test_deadline_progress_line_fields_start_date_priority_and_day_counts():
    """시작일 = 설정(project.start_date)이 있으면 그것(config), 없으면 DB 첫 합성일(first_synth), 둘 다 없으면 None. 생산 N일째 = 오늘 − 시작일 + 1(시작한 날이 1일째).
    도달까지 = 예상 도달일 − 오늘(DB 시계), 마감까지 = 기존 days_left. 도달일이 없으면 eta_days_left 는 None."""
    f = dict(_facts(10000.0), first_synth_day="2026-09-20")
    v = mq.deadline_view(f, _snap(100000.0), 1_000_000.0, "2026-12-31", BINS)
    assert (v["start_date"], v["start_date_basis"], v["days_elapsed"]) == ("2026-09-20", "first_synth", 12)
    assert v["eta_days_left"] == 90 == (date.fromisoformat(v["eta_date"]) - NOW.date()).days and v["days_left"] == 91
    c = mq.deadline_view(f, _snap(100000.0), 1_000_000.0, "2026-12-31", BINS, None, "2026-09-25")
    assert (c["start_date"], c["start_date_basis"], c["days_elapsed"]) == ("2026-09-25", "config", 7)          # 설정이 첫 합성일보다 우선
    same = mq.deadline_view(f, _snap(1.0), 1_000_000.0, None, BINS, None, "2026-10-01")
    assert same["days_elapsed"] == 1 and same["days_left"] is None                                              # 시작한 날 = 1일째 · 마감 없음
    fut = mq.deadline_view(f, _snap(1.0), 1_000_000.0, None, BINS, None, "2026-10-05")
    assert fut["start_date"] == "2026-10-05" and fut["days_elapsed"] is None                                    # 아직 시작 전이면 N일째를 말하지 않는다
    bad = mq.deadline_view(f, _snap(1.0), 1_000_000.0, None, BINS, None, "내일")
    assert bad["start_date_basis"] == "first_synth" and bad["days_elapsed"] == 12                               # 날짜가 아닌 설정은 없는 것으로
    none = mq.deadline_view(_facts(10000.0), _snap(1.0), 1_000_000.0, None, BINS)
    assert (none["start_date"], none["start_date_basis"], none["days_elapsed"]) == (None, None, None)          # agg_daily 비었음(정리 직후) — 오류 없이 None
    assert mq.deadline_view(dict(_facts(10000.0), first_synth_day=None), _snap(1.0), 1_000_000.0, None, BINS)["days_elapsed"] is None
    nr = mq.deadline_view(_facts(0.0), _snap(10.0), 1_000_000.0, "2026-12-31", BINS)
    assert nr["eta_date"] is None and nr["eta_days_left"] is None
    d7 = mq.deadline_view(_facts(10000.0, 20000.0, 5), _snap(0.0), 1_000_000.0, "2026-12-31", BINS)
    assert d7["rate7_h_per_day"] == 20000.0 and d7["rate7_days"] == 5 and d7["eta7_date"]                       # 삭제하지 않은 옛 필드


def test_merge_deadline_facts_takes_the_earliest_first_synth_day():
    """소스가 여럿이면 첫 합성일은 가장 이른 날, 없는 소스(None·키 없음)는 무시, 전부 없으면 None."""
    raw = {"sec24": 3600.0, "hours24": 1.0, "d7_sec": 0.0, "d7_days": 0, "bin_sec": {}, "server_time": NOW}
    a, b = dict(raw, first_synth_day="2026-09-25"), dict(raw, first_synth_day="2026-09-20")
    assert mq.merge_deadline_facts([a, b])["first_synth_day"] == "2026-09-20"
    assert mq.merge_deadline_facts([a, dict(raw, first_synth_day=None), dict(raw)])["first_synth_day"] == "2026-09-25"
    assert mq.merge_deadline_facts([dict(raw), dict(raw, first_synth_day=None)])["first_synth_day"] is None


def test_page_eta_box_has_no_last_n_days_line_gauge_replaces_bars_and_strings_are_escaped():
    """예상 도달일 상자: 「최근 N일」 속도 줄·문장이 화면 코드에 없다(rate7_*·eta7_date 는 API 에만). 가로 막대(yrow) 대신 계기판, 진행 한 줄, 「가동한 시간」 문구 유지.
    계기판 판정(색·각도·2배 상한·필요 속도 없음·속도 측정 중)의 수치는 harness.js 가 실제 SVG 를 파싱해 고정한다."""
    eta = PAGE_HTML.split("function gaugeSvg(rate, req){", 1)[1].split("function loadEta(){", 1)[0]
    assert "rate7" not in eta and "eta7" not in eta and "yrow" not in PAGE_HTML and "som-yrow" not in PAGE_HTML and "최근 ' + d" not in eta
    assert "가동한 시간(" in eta and "생성 시작 ' + num(d.days_elapsed, 0) + '일째" in eta and "생산 " not in eta and "도달까지 ' + num(d.eta_days_left, 0) + '일 남음" in eta
    assert "'까지 ' + num(d.days_left, 0) + '일'" in eta and "'일 늦음'" in eta and "'일 빠름'" in eta and "마감보다 ' + " not in eta.split("function renderEta(d){", 1)[1].split("var html", 1)[0].replace("'마감보다 늦어짐'", "")
    assert "Math.min(rate / (2 * req), 1)" in eta and "rate >= req" in eta and "ok ? 'var(--blue)' : 'var(--red)'" in eta
    assert "속도 측정 중" in eta and 'data-speed="rate-only"' in eta and "esc(d.eta_date)" in eta and "esc(d.eta_credit_date)" in eta and "esc(String(d.deadline)" in eta
    assert not re.search(r"<script[^>]*src=", PAGE_HTML.split("<script>")[0]) and "d3" not in eta and "chart.js" not in PAGE_HTML.lower()
    gauge = eta.split("function speedBox(d){", 1)[0]
    assert not re.search(r"#[0-9a-fA-F]{6}|rgb\(", gauge)                                                      # 페이지 변수만


def test_page_eta_box_two_column_layout_date_block_first_equal_columns_and_narrow_rule():
    'test monitor pure'
    css = PAGE_HTML.split("<style>", 1)[1].split("</style>", 1)[0]
    assert '<h2 class="section-title">마감 예상 — 지금 속도가 이어진다면</h2>' in PAGE_HTML
    assert ".eta-grid{display:grid;grid-template-columns:1fr 1fr;gap:12px 28px;align-items:stretch}" in css
    assert "@media (max-width:760px){.eta-grid{grid-template-columns:1fr}}" in css
    assert ".eta-dates .eta-body{flex:1;display:flex;flex-direction:column;justify-content:center;align-items:center}" in css and ".eta-dates .eta-inner{text-align:left}" in css
    eta = PAGE_HTML.split("function renderEta(d){", 1)[1].split("function loadEta(){", 1)[0]
    html = eta.split("var html = ", 1)[1]
    assert html.index('class="eta-grid"') < html.index('class="eta-dates"') < html.index("<span>예상 도달일</span>") < html.index('class="eta-body"') < html.index('class="eta-inner"') < html.index("som-headline") \
        < html.index("etaLine(d)") < html.index("etaParen(d)") < html.index('class="eta-gauge"') < html.index("speedBox(d)")                       # 날짜 블록이 계기판보다 앞
    assert html.index("속도 비교 (하루에 만드는 오디오 시간)") > html.index('class="eta-gauge"') and html.count("som-pct-pill") == 1 and "var diff" not in PAGE_HTML
    line = PAGE_HTML.split("function etaLine(d){", 1)[1].split("function etaParen(d){", 1)[0]
    paren = PAGE_HTML.split("function etaParen(d){", 1)[1].split("function renderEta(d){", 1)[0]
    assert "font-size:20px" in line and "font-size:12px" in paren and 'font-size:38px">' in eta and "마감 ' + esc(" in paren and "'까지 '" in paren and "마감은 오늘" in paren and "일 지남" in paren
    assert "(' + p.join(' · ') + ')" in paren and "마감보다" not in paren + line


def test_page_eta_paren_early_late_sign_is_pinned_without_the_browser():
    """ELY-03: 괄호의 「N일 빠름/늦음」 부호를 pytest 만으로 고정한다. API 의 eta_vs_deadline_days = 예상 도달일 − 마감일(양수 = 늦음, 음수 = 빠름)이고,
    화면은 > 0 이면 「늦음」, < 0 이면 「빠름」(음수는 절댓값), 0 이면 「마감일과 같은 날」이다 — 같은 규칙을 소스 정적 단언 + 순수 함수 대조로 닫는다."""
    # 1) API 쪽 부호 의미: 마감 안에 도달(on_track) = 음수, 늦음(behind) = 양수
    early = mq.deadline_view(_facts(10000.0), _snap(100000.0), 1_000_000.0, "2026-12-31", BINS)
    late = mq.deadline_view(_facts(5000.0), _snap(100000.0), 1_000_000.0, "2026-12-31", BINS)
    assert early["eta_vs_deadline_days"] == -1 and early["verdict"] == "on_track" and late["eta_vs_deadline_days"] > 0 and late["verdict"] == "behind"
    # 2) 화면 소스: 비교 방향과 문구·부호 처리가 정확히 이 모양이다(뒤집으면 여기서 깨진다)
    paren = PAGE_HTML.split("function etaParen(d){", 1)[1].split("function renderEta(d){", 1)[0]
    m = re.search(r"d\.eta_vs_deadline_days > 0 \? num\(d\.eta_vs_deadline_days, 0\) \+ '일 늦음' : d\.eta_vs_deadline_days < 0 \? num\(-d\.eta_vs_deadline_days, 0\) \+ '일 빠름' : '마감일과 같은 날'", paren)
    assert m, paren
    # 3) 같은 규칙의 순수 함수와 대조: 소스의 삼항식을 파이썬으로 옮긴 기대표가 API 값의 의미와 맞는다
    def label(v: int) -> str:
        return f"{v}일 늦음" if v > 0 else f"{-v}일 빠름" if v < 0 else "마감일과 같은 날"
    assert label(early["eta_vs_deadline_days"]) == "1일 빠름" and label(late["eta_vs_deadline_days"]).endswith("일 늦음") and label(0) == "마감일과 같은 날" and label(-5) == "5일 빠름" and label(4) == "4일 늦음"
    code = paren.split("var p = [];", 1)[1]                                                            # (함수 머리 주석 제외)
    assert code.count("일 늦음") == 1 and code.count("일 빠름") == 1 and code.index("일 늦음") < code.index("일 빠름")


def test_page_gauge_shape_readout_outside_svg_unit_ticks_arrow_needle_static():
    """계기판의 지금 모양(사람이 승인)을 소스로 고정(브라우저 없이): viewBox "8 0 224 142"·폭 224px · gauge-word 줄 없음(이상/미달은 aria-label 에만) · 숫자·%는 SVG 밖 .gauge-readout
    (.gauge-wrap flex·gap 56px·가운데 정렬, % 는 11px) · 단위 h/일(readout·기준선 라벨·현재 속도만 있을 때) · 눈금 「0」·「2배 값」은 text-anchor middle 이고 viewBox 안 ·
    바늘은 gaugeArrow() 화살표(<g class="gauge-needle" data-tip> + polygon 2개). 수치(각도·색·2배 상한·눈금 폭)는 harness.js 가 실제 SVG 로 고정한다."""
    css = PAGE_HTML.split("<style>", 1)[1].split("</style>", 1)[0]
    assert ".gauge-wrap{display:flex;align-items:center;justify-content:center;gap:56px;" in css
    g = PAGE_HTML.split("function gaugeSvg(rate, req){", 1)[1].split("function gaugeArrow(", 1)[0]
    assert 'viewBox="8 0 224 142"' in g and "width:224px" in g and "gauge-word" not in PAGE_HTML and "'이상'" in g and "'미달'" in g
    assert g.count("<svg") == 1 and g.count("</svg>") == 1
    svg, readout = g.split("'</svg>'", 1)                                                       # 숫자·%는 닫는 </svg> 뒤(= SVG 밖)에만 있다
    assert 'class="gauge-num"' not in svg and 'class="gauge-pct"' not in svg and 'class="gauge-readout"' in readout and 'class="gauge-num"' in readout and 'class="gauge-pct"' in readout
    assert "font-size:11px" in readout.split('class="gauge-pct"', 1)[1] and "num(rate, 0)) + 'h/일</div>'" in readout and "필요한 속도의 ' + esc(num(pct, 0))" in readout
    assert "필요한 속도 ' + esc(num(req, 0)) + 'h/일</text>" in svg and svg.count("시간/일") == 1 and "'시간/일, 필요한 속도의 '" in svg      # 「시간/일」은 aria-label 한 곳뿐
    assert len(re.findall(r'text-anchor="middle" font-size="10"', svg)) == 2 and "text-anchor=\"start\"" not in svg                    # 눈금 라벨 둘은 가운데 정렬
    assert "gaugeArrow(cx, cy, Number(nd[0]), Number(nd[1]))" in svg and "gauge-needle\" x1" not in svg
    arrow = PAGE_HTML.split("function gaugeArrow(", 1)[1].split("function speedBox(", 1)[0]
    assert '<g class="gauge-needle" data-tip="' in arrow and arrow.count("<polygon") == 2 and "</g>" in arrow
    speed = PAGE_HTML.split("function speedBox(d){", 1)[1].split("function etaLine(", 1)[0]
    assert "num(rate, 0) + 'h/일</span>" in speed and "시간/일" not in speed


def test_kind_txt_covers_every_failure_kind():
    """파이프라인(lib.failures.ERROR_KINDS)이 분류를 늘리면 화면 이름(KIND_TXT)도 늘려야 한다 — 빠지면 영문 코드가 그대로 보인다."""
    from lib import failures
    m = re.search(r"var KIND_TXT = \{(.*?)\};", PAGE_HTML, re.S)
    assert m, "KIND_TXT 를 찾지 못함"
    pairs = re.findall(r"(\w+):\s*'([^']*)'", m.group(1))
    named = {k for k, _ in pairs}
    bad = [k for k, v in pairs if not v.strip() or v == k]
    assert not bad, f"화면 이름이 비었거나 영문 코드와 같은 분류: {bad}"
    assert not (set(failures.ERROR_KINDS) - named), f"화면 이름 없는 분류: {sorted(set(failures.ERROR_KINDS) - named)}"


def test_gauge_pct_color_follows_ok_rule():
    """RLY-01: 계기판 % 글자 색 = col 변수, col = (필요 속도 이상이면 파랑 · 미달이면 빨강). 항상 파랑 같은 고정은 잡는다."""
    assert re.search(r"var col = ok \? 'var\(--blue\)' : 'var\(--red\)';", PAGE_HTML)
    assert re.search(r'class="gauge-pct" style="[^"]*color:\' \+ col \+ \'"', PAGE_HTML)
    assert re.search(r"ok = rate >= req", PAGE_HTML)


def _brace_block(src, start):
    """src[start] 가 '{' 일 때 짝이 맞는 '}' 까지의 안쪽 본문(문자열 리터럴 안의 중괄호는 무시)."""
    assert src[start] == "{"
    depth, q, k = 0, None, start
    while k < len(src):
        c = src[k]
        if q:
            if c == "\\":
                k += 1
            elif c == q:
                q = None
        elif c in "'\"":
            q = c
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return src[start + 1:k]
        k += 1
    raise AssertionError("중괄호 짝이 안 맞음")


def test_fail_audio_render_is_pinned_statically():
    """FA-01: 「실패한 소리」 화면 성질 4가지를 커밋 게이트(pytest)에서도 고정한다(js_smoke 는 node 가 있는 곳에서만 돈다) — failAudio 본문을 구조로 단언.
    ① url 이 없으면 빈 문자열(null 조건 없이 그리지 않는다) ② src 에 esc( 적용 ③ 라벨 「실패한 소리」 ④ preload="none"(열기 전에는 내려받지 않는다)."""
    head = "function failAudio(it){"
    assert PAGE_HTML.count(head) == 1
    body = _brace_block(PAGE_HTML, PAGE_HTML.index(head) + len(head) - 1)
    assert "return it.fail_audio_url ? '" in body and body.rstrip().endswith(": '';")              # ① 값이 없으면 빈 문자열
    assert body.count("esc(it.fail_audio_url)") == 1 and not re.search(r"src=\"' \+ it\.fail_audio_url", body)   # ② 주소는 esc 를 거친다
    assert body.count(">실패한 소리</div>") == 1                                                      # ③ 라벨
    assert body.count('<audio controls preload="none" src="') == 1                                  # ④ preload=none
    assert "failAudio(it)" in PAGE_HTML.split("function flRow(it, canRetry, canAccept){")[1].split("function renderFailures")[0]   # 문장 칸에서 실제로 부른다


def test_eta_foot_note_hides_rate_sentences_when_no_rate():
    """속도 0·없음이면 속도 문장을 숨기고, 합격 비율 문장은 eta_credit_date 가 있을 때만, 셋 다 없으면 상자를 안 그린다(구조로 단언)."""
    head = "function footNote(d){"
    body = _brace_block(PAGE_HTML, PAGE_HTML.index(head) + len(head) - 1)
    rh = "if (d.rate_h_per_day){"
    r_at = body.index(rh)
    rate_blk = _brace_block(body, r_at + len(rh) - 1)
    outside = body[:r_at] + body[r_at + len(rh) + len(rate_blk) + 1:]
    for w in ("가동한 시간", "필요한 속도의"):
        assert body.count(w) == 1 and rate_blk.count(w) == 1, w
    assert body.count("검사 합격 비율") == 1 and "검사 합격 비율" not in rate_blk and "검사 합격 비율" in outside
    assert body.count("if (d.eta_credit_date)") == 1 and "eta_credit_date" not in rate_blk
    assert re.search(r"if \(d\.eta_credit_date\) t \+= '검사 합격 비율[^;]*;", outside)
    assert "return t ? '<div class=\"som-foot-note\">' + t + '</div>' : '';" in body


def test_polling_refresh_skips_while_audio_plays_and_resumes_after_pause():
    """소리 재생 중에는 자동 갱신(force 아님)이 목록을 다시 그려 재생을 끊지 않는다(js_smoke 가 없는 곳에서도 구조를 고정).
    ① audioPlaying 은 paused/ended 로 재생 중을 판정 ② refresh 의 비강제 경로가 현재 탭 영역을 검사하고 보류 표시를 남기며 돌아간다
    ③ force 는 보류를 지우고 검사하지 않는다 ④ pause·ended 를 document 캡처 단계로 듣고 보류분을 한 번 실행한다."""
    ap = _brace_block(PAGE_HTML, PAGE_HTML.index("function audioPlaying(root){") + len("function audioPlaying(root){") - 1)
    assert "querySelectorAll('audio')" in ap and "!list[i].paused && !list[i].ended" in ap
    rf = _brace_block(PAGE_HTML, PAGE_HTML.index("function refresh(force){") + len("function refresh(force){") - 1)
    assert "if (force) refreshPending = false;" in rf
    assert "else if (audioPlaying($('page-' + curTab))){ refreshPending = true; return; }" in rf
    assert rf.index("audioPlaying(") < rf.index("stamp();") < rf.index("loadFailures(!force)")      # 검사는 어떤 갱신보다 앞
    rp = _brace_block(PAGE_HTML, PAGE_HTML.index("function runPendingRefresh(){") + len("function runPendingRefresh(){") - 1)
    assert "refreshPending && !audioPlaying(document)" in rp and "refreshPending = false; refresh(false);" in rp
    assert "document.addEventListener('pause', runPendingRefresh, true);" in PAGE_HTML
    assert "document.addEventListener('ended', runPendingRefresh, true);" in PAGE_HTML
    assert "document.addEventListener('play', function(e){" in PAGE_HTML                        # 기존 「하나만 재생」 리스너는 그대로

    # MAH-01: 자동 갱신(auto)의 응답은 그리기 직전에 재생 여부를 다시 본다 — 재생 중이면 그리지 않고 다시 보류. 직접 조작은 auto 없음
    lf = _brace_block(PAGE_HTML, PAGE_HTML.index("function loadFailures(auto){") + len("function loadFailures(auto){") - 1)
    assert "if (auto && audioPlaying($('page-failures'))){ refreshPending = true; return; }" in lf
    assert lf.index("audioPlaying(") < lf.index("renderFailures(d)")
    assert "else if (curTab === 'failures') loadFailures(!force);" in rf
    assert PAGE_HTML.count("loadFailures(true)") == 0 and "refreshPending = true; return; }" in PAGE_HTML


def test_pending_refresh_respects_confirm_modal_and_runs_when_it_closes():
    """MAH-02: 보류분 실행도 30초 폴링처럼 확인 창(fl-modal)이 열려 있으면 쉬고, 창이 닫힐 때(closeRetry) 한 번 실행한다."""
    rp = _brace_block(PAGE_HTML, PAGE_HTML.index("function runPendingRefresh(){") + len("function runPendingRefresh(){") - 1)
    assert "$('fl-modal').style.display === 'none'" in rp and "refreshPending = false; refresh(false);" in rp
    cr = _brace_block(PAGE_HTML, PAGE_HTML.index("function closeRetry(){") + len("function closeRetry(){") - 1)
    assert "$('fl-modal').style.display = 'none';" in cr and cr.index("style.display = 'none'") < cr.index("runPendingRefresh()")
