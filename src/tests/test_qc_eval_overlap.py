"""`qc_eval run --overlap`(측정·적재를 작업 프로세스로 넘겨 다음 chunk 받아쓰기와 겹치기 · `lib.qc_overlap`) — 일회성 MySQL + 실제 spawn 작업 프로세스.

약속(이 시험이 못박는 것)
 1. 꺼짐(기본)이면 `lib.qc_overlap` 을 import 하지 않고 prefetch 를 부르지 않는다. QC_OVERLAP 는 비었거나 0·1 만(그 밖이면 exit 2 — 아무것도 안 쓴다).
 2. 켜면 qc_samples·qc_speaker_roll·qc_runs 계수가 직렬과 **같다**(불량 주입·읽기 실패·경로 불량·chunk 크기 여럿·Qwen 부가 열 포함). 진행 줄 꼴이 직렬과 같다(qc_chain 이 읽는다).
 3. 작업 프로세스 실패(계약 위반)·메인 실패(어댑터 예외)·작업 프로세스 죽음은 exit 5 · failed 이고, 쌓인 행은 계획의 부분집합(중복 없음)이며 **행이 있으면 측정기 핀도 있다**.
    같은 run 을 다시 돌리면 직렬 기준과 같은 결과로 끝난다.
 4. SIGTERM 이면 exit 143 · 라운드는 running(failed 아님) · 이어 돌리면 직렬 기준과 같다 — 진입점(`python -m scripts.qc_eval`) 서브프로세스로도 본다(spawn 이 `__main__` 을 푸는 길).
 5. 파이프라인: 결과는 제출 순서 · 걸린 일은 max_inflight 이하 · 실패 뒤 chunk 는 건너뛴다(적재 안 함) · 작업 프로세스는 SIGTERM 을 무시하고 메인이 죽으면 함께 죽는다.
 6. 미리 읽기는 겹치기에서만, chunk k 받아쓰기 **직전에** k+1 을 그 jobs 그대로 부른다.
"""

# ruff: noqa: F811  (pytest 픽스처를 import 한 뒤 인자로 받는다)
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from lib import qc_metrics as M
from lib import qc_overlap as O
from lib import qc_repo
from tests.overlapkit import PrefetchRec, fail_on_2, init_fail, init_noop, pid, slow_echo
from tests.qckit import N_BATCH, N_PER, ref_text, snapshot, spk_id, truth_script
from tests.test_qc_eval import cli, env, plan, plan_items, rows  # noqa: F401 — env 는 픽스처
from tests.test_qc_qwen_head import PLANS, _sql, _use_fake_qwen

POP = N_BATCH * N_PER
SPK = (spk_id(2), spk_id(3), spk_id(4))
SRC = Path(__file__).resolve().parents[1]
VOLATILE = {"run_id", "measured_at", "built_at"}   # 실행마다 다른 열(시각·라운드 번호)


# ---------------------------------------------------------------- 도구


def _defects(env, items: list[dict[str, Any]]) -> Path:
    """불량 주입 script — 누출·끝 잘림·반복·빈 소리·폭주·CER 불량·불량 화자 + 나머지 정답."""
    by = {s: [i for i in items if i["speaker_id"] == s] for s in SPK}
    lead = M.syl(ref_text(2))[-6:]
    t = {i["utt_id"]: i["text"] for i in items}
    over: dict[int, Any] = {i["utt_id"]: f"{lead} {i['text']}" for i in by[SPK[0]][:4]}
    a, b, c, d, e = (i["utt_id"] for i in by[SPK[1]][:5])
    over.update({a: t[a][: int(len(t[a]) * 0.4)], b: t[b] + " " + "아" * 9, c: "", d: {"text": t[d], "n_tok": 256}, e: "전혀 다른 문장이 나왔습니다 정말로 그렇습니다"})
    for i in by[SPK[2]][:12]:
        over[i["utt_id"]] = "엉뚱한 소리 엉뚱한 소리 엉뚱한 소리"
    return truth_script(env.db, env.tmp / "defects.json", over)


def _plan(capsys, env, ev: str) -> tuple[int, list[dict[str, Any]]]:
    """세 화자 전수(같은 시드 — eval_version 이 달라도 같은 발화) + 앞 두 줄은 경로 불량(read_error, 어댑터에 안 간다)."""
    import hashlib

    out = plan(capsys, env, "--speaker", *SPK, n=POP, ev=ev)
    p = env.out / str(out["run_id"]) / "plan.jsonl"
    lines = p.read_text(encoding="utf-8").splitlines()
    for k, bad in ((0, "../../etc/passwd"), (1, "/abs/path.flac")):
        d = json.loads(lines[k])
        d["filepath"] = bad
        lines[k] = json.dumps(d, ensure_ascii=False, sort_keys=True)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    qc_repo.set_run_status(env.db, out["run_id"], "planned", design_patch={"plan_sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    return out["run_id"], plan_items(env, out["run_id"])


def _drop_audio(env, items: list[dict[str, Any]], k: int = 3) -> None:
    """뒤쪽 k 건의 소리 파일을 지운다(missing_files=true 면 read_error)."""
    for i in items[-k:]:
        (env.root / i["filepath"]).unlink(missing_ok=True)


def _run(capsys, env, rid: int, script: Path, *extra: str, adapter: str = "lib.qc_asr.FakeAsrAdapter", opts: tuple[str, ...] = ()) -> tuple[int, Any]:
    o: list[str] = []
    for kv in (f"script={script}", "missing_files=true", *opts):
        o += ["--asr-option", kv]
    return cli(capsys, env, "run", "--run-id", str(rid), "--asr-adapter", adapter, *o, *extra)


def samples(db, rid: int) -> dict[int, dict[str, Any]]:
    """qc_samples(run_id·시각 열 제외) — 직렬·겹치기 비교용."""
    return {r["utt_id"]: {k: v for k, v in r.items() if k not in VOLATILE} for r in rows(db, "SELECT * FROM qc_samples WHERE run_id=%s", (rid,))}


def roll(db, rid: int) -> dict[str, dict[str, Any]]:
    """qc_speaker_roll(run_id·시각 열 제외)."""
    return {r["speaker_id"]: {k: v for k, v in r.items() if k not in VOLATILE} for r in rows(db, "SELECT * FROM qc_speaker_roll WHERE run_id=%s", (rid,))}


def counts(db, rid: int) -> dict[str, Any]:
    r = qc_repo.get_run(db, rid)
    return {"status": r["status"], "n_measured": r["n_measured"], "n_error": r["n_error"]}


def reference(capsys, env, script: Path, chunk: str = "4") -> tuple[int, dict[int, dict[str, Any]]]:
    """직렬 기준 라운드(eval_version 'ser')."""
    rid, _ = _plan(capsys, env, "ser")
    rc, res = _run(capsys, env, rid, script, "--chunk-size", chunk)
    assert rc == 0 and res["status"] == "done" and "overlap" not in res
    return rid, samples(env.db, rid)


def assert_partial_ok(db, rid: int, plan_ids: set[int]) -> dict[int, dict[str, Any]]:
    """끊긴 라운드의 불변식 — 쌓인 행은 계획의 부분집합(PK 라 중복 없음) · 행이 있으면 측정기 핀이 있다."""
    got = samples(db, rid)
    assert set(got) <= plan_ids
    if got:
        assert qc_repo.get_run(db, rid)["design"].get("adapter_identity") is not None   # 행 ⇒ 핀(핀 없는 행이면 다른 측정기로 잇기가 거부되지 않는다)
    return got


@pytest.fixture(params=["spawn", "thread"])
def executor_kind(request, monkeypatch):
    """spawn = 실제 작업 프로세스 · thread = 같은 프로세스 실행기(작업 쪽 코드를 커버리지가 본다). 의미는 같아야 한다."""
    if request.param == "thread":
        monkeypatch.setattr(O, "make_executor", lambda fn, arg: ThreadPoolExecutor(max_workers=1, initializer=O._init_worker, initargs=(fn, arg)))
    return request.param


# ---------------------------------------------------------------- 1. 꺼짐 — 바뀐 것이 없다


def test_off_never_imports_overlap_module_nor_calls_prefetch(env, capsys, monkeypatch):
    """기본(플래그 없음 · QC_OVERLAP 없음/0)은 lib.qc_overlap 을 import 하지 않고 prefetch 를 부르지 않는다 — 출력에 overlap 키가 없다."""
    rid, items = _plan(capsys, env, "off")
    script = truth_script(env.db, env.tmp / "t.json")
    monkeypatch.delitem(sys.modules, "lib.qc_overlap", raising=False)
    monkeypatch.delenv("QC_OVERLAP", raising=False)
    PrefetchRec.LOG.clear()
    rc, res = _run(capsys, env, rid, script, "--max-utts", "10", "--chunk-size", "4", adapter="tests.overlapkit.PrefetchRec")
    assert rc == 0 and "overlap" not in res and "lib.qc_overlap" not in sys.modules
    monkeypatch.setenv("QC_OVERLAP", "0")
    rc, res = _run(capsys, env, rid, script, "--chunk-size", "4", adapter="tests.overlapkit.PrefetchRec")
    assert rc == 0 and res["status"] == "done" and "overlap" not in res and "lib.qc_overlap" not in sys.modules
    assert PrefetchRec.LOG and all(k == "T" for k, _ in PrefetchRec.LOG)
    probe = "import sys, scripts.qc_eval; print('lib.qc_overlap' in sys.modules)"   # 새 인터프리터 — 위 import 가 이미 된 이 프로세스로는 최상위 import 를 못 잡는다
    r = subprocess.run([sys.executable, "-c", probe], cwd=SRC, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(SRC)}, check=False)
    assert r.returncode == 0 and r.stdout.strip() == "False", r.stderr[-2000:]


def test_failure_records_status_only_after_worker_writes_end(env, capsys, monkeypatch):
    """실패면 작업 쪽 쓰기가 끝난 **뒤에** failed·계수를 적는다 — 그래서 적은 n_measured 가 실제 행 수와 같다(늦게 들어온 행이 계수 밖에 남지 않는다).
    같은 프로세스 실행기 + 느린 적재(0.4 s)로 「첫 chunk 를 적재하는 중에 메인이 실패」를 만든다."""
    monkeypatch.setattr(O, "make_executor", lambda fn, arg: ThreadPoolExecutor(max_workers=1, initializer=O._init_worker, initargs=(fn, arg)))
    slow = qc_repo.insert_samples
    monkeypatch.setattr(qc_repo, "insert_samples", lambda *a, **k: (time.sleep(0.4), slow(*a, **k))[1])
    rid, items = _plan(capsys, env, "late")
    script = truth_script(env.db, env.tmp / "t.json")
    rc, _ = _run(capsys, env, rid, script, "--chunk-size", "4", "--overlap", adapter="tests.overlapkit.Flaky", opts=("mode=raise", "at=3", "sleep=0.2"))
    run = qc_repo.get_run(env.db, rid)
    got = assert_partial_ok(env.db, rid, {i["utt_id"] for i in items})
    assert rc == 5 and run["status"] == "failed" and len(got) >= 4 and run["n_measured"] == len(got)


@pytest.mark.parametrize("val", ["yes", "true", "2", " 1"])
def test_bad_qc_overlap_value_is_exit_2_and_writes_nothing(env, capsys, monkeypatch, val):
    """QC_OVERLAP 가 0·1 이 아니면 exit 2 — 라운드 상태·행이 그대로다(조용히 끄거나 켜지 않는다)."""
    rid, _ = _plan(capsys, env, "bad")
    monkeypatch.setenv("QC_OVERLAP", val)
    rc, _ = _run(capsys, env, rid, truth_script(env.db, env.tmp / "t.json"))
    assert rc == 2 and qc_repo.get_run(env.db, rid)["status"] == "planned" and not samples(env.db, rid)


# ---------------------------------------------------------------- 2. 켜짐 = 직렬과 같은 값


@pytest.mark.parametrize("chunk", ["4", "7", "1000"])
def test_overlap_equals_serial(env, capsys, monkeypatch, executor_kind, chunk):
    """겹치기 결과(qc_samples 전 열 · 롤업 · 계수 · 상태)가 직렬과 같다 — 불량 주입·읽기 실패·경로 불량 포함. QC_OVERLAP=1 로도 켜진다."""
    rid_o, items = _plan(capsys, env, "ovl")
    _drop_audio(env, items)
    script = _defects(env, items)
    rid_s, ref = reference(capsys, env, script, chunk)
    snap = snapshot(env.db)
    if chunk == "7":
        monkeypatch.setenv("QC_OVERLAP", "1")
        rc, res = _run(capsys, env, rid_o, script, "--chunk-size", chunk)
    else:
        rc, res = _run(capsys, env, rid_o, script, "--chunk-size", chunk, "--overlap")
    assert rc == 0 and res["overlap"] is True and res["status"] == "done" and res["measured_now"] == len(items)
    got = samples(env.db, rid_o)
    assert got == ref and len(got) == len(items) == 3 * POP
    assert sum(1 for r in got.values() if r["read_error"]) == 5 and sum(1 for r in got.values() if r["leak_flag"]) >= 2   # 누출 주입 4 중 앞 2 는 경로 불량 행이다
    assert roll(env.db, rid_o) == roll(env.db, rid_s) and counts(env.db, rid_o) == counts(env.db, rid_s)
    d = qc_repo.get_run(env.db, rid_o)["design"]
    assert d["adapter_identity"] == qc_repo.get_run(env.db, rid_s)["design"]["adapter_identity"] and "overlap" not in d   # 측정기 핀은 같고 겹치기는 design 에 안 남는다
    assert snapshot(env.db) == snap                                                                                          # 운영 합성 표는 그대로


def test_progress_lines_keep_the_chain_format(env, capsys, caplog):
    """진행 줄은 직렬과 같은 꼴(qc_chain PROGRESS_RE) — 적재가 확인된 행 수로 센다."""
    from scripts.qc_chain import PROGRESS_RE

    rid, items = _plan(capsys, env, "prog")
    with caplog.at_level("INFO", logger="qc_eval"):
        rc, res = _run(capsys, env, rid, truth_script(env.db, env.tmp / "t.json"), "--chunk-size", "8", "--overlap")
    assert rc == 0
    prog = [PROGRESS_RE.search(r.getMessage()) for r in caplog.records if r.name == "qc_eval"]
    prog = [m for m in prog if m]
    assert prog and int(prog[-1].group(2)) == len(items) == int(prog[-1].group(3)) and [int(m.group(2)) for m in prog] == sorted(int(m.group(2)) for m in prog)


def test_overlap_with_qwen_equals_serial_with_qwen(env, capsys, monkeypatch):
    """--qwen-head 와 함께 켜도 qwen_* 부가 열까지 직렬과 같다(Qwen 도 chunk 단위 — 메인에서 받아쓰고 결과를 측정에 넘긴다). DDL 은 시험 끝에 되돌린다."""
    _sql(env.db, PLANS / "qc_samples_qwen_head.sql")
    try:
        rid_o, items = _plan(capsys, env, "qo")
        rid_s, _ = _plan(capsys, env, "qs")
        lead = M.syl(ref_text(2))[-6:]
        qscript = {str(i["utt_id"]): (f"{lead} {i['text']}" if k % 7 == 0 else i["text"][:12]) for k, i in enumerate(items)}
        made = _use_fake_qwen(monkeypatch, qscript)
        script = _defects(env, items)
        assert _run(capsys, env, rid_s, script, "--chunk-size", "5", "--qwen-head")[0] == 0
        rc, res = _run(capsys, env, rid_o, script, "--chunk-size", "5", "--qwen-head", "--overlap")
        assert rc == 0 and res["overlap"] is True and res["qwen_head"]["name"] == "fakeq" and len(made) == 2
        got, ref = samples(env.db, rid_o), samples(env.db, rid_s)
        assert got == ref and sum(1 for r in got.values() if r["qwen_head_status"]) >= 3 * POP - 2
        assert qc_repo.get_run(env.db, rid_o)["design"]["qwen_head"] == qc_repo.get_run(env.db, rid_s)["design"]["qwen_head"]
    finally:
        _sql(env.db, PLANS / "qc_samples_qwen_head_rollback.sql")


# ---------------------------------------------------------------- 3. 실패 — failed · 부분집합 · 행 ⇒ 핀 · 재개하면 같다


@pytest.mark.parametrize("mode,at", [("badkey", 1), ("badkey", 3), ("raise", 1), ("raise", 4), ("killworker", 4)])
def test_failures_mark_failed_keep_invariants_and_resume_to_reference(env, capsys, executor_kind, mode, at):
    """작업 프로세스 계약 위반(badkey — 측정에서 ValueError)·메인 예외(raise)·작업 프로세스 죽음(killworker) → exit 5 · failed.
    쌓인 행 ⊆ 계획 · 행 ⇒ 핀 · 첫 chunk 가 실패하면 아무것도 안 쌓이고 핀도 없다. 같은 run 을 (겹치기로) 다시 돌리면 직렬 기준과 같다."""
    if executor_kind == "thread" and mode == "killworker":
        pytest.skip("같은 프로세스 실행기에는 죽일 작업 프로세스가 없다")
    rid, items = _plan(capsys, env, "f")
    script = _defects(env, items)
    _, ref = reference(capsys, env, script)
    rc, _ = _run(capsys, env, rid, script, "--chunk-size", "4", "--overlap", adapter="tests.overlapkit.Flaky", opts=(f"mode={mode}", f"at={at}", "sleep=3"))
    run = qc_repo.get_run(env.db, rid)
    assert rc == 5 and run["status"] == "failed"
    assert {"badkey": "ValueError", "raise": "RuntimeError", "killworker": "BrokenProcessPool"}[mode] in run["error"]
    got = assert_partial_ok(env.db, rid, {i["utt_id"] for i in items})
    if at == 1 and mode == "badkey":
        assert not got and "adapter" not in run["design"]          # 첫 chunk 가 실패하면 뒤 chunk 는 건너뛴다 — 핀 없는 행이 생기지 않는다
    if mode == "badkey" and at == 3:
        first8 = {i["utt_id"] for i in items[:8]}
        assert first8 <= set(got) and len(got) == 8                  # 앞 두 chunk 는 쌓이고, 실패 chunk 뒤(4번째)는 적재하지 않았다
    rc, res = _run(capsys, env, rid, script, "--chunk-size", "4", "--overlap")
    assert rc == 0 and res["status"] == "done" and samples(env.db, rid) == ref


def test_sigterm_in_process_exits_143_leaves_running_and_resumes(env, capsys, executor_kind):
    """SIGTERM(메인) → 넘긴 chunk 를 마저 쌓고 SystemExit(143) · 라운드 running(error 없음) · 처리기는 원래대로 돌아온다. 이어 돌리면 직렬 기준과 같다.
    행이 있으면 핀이 있다 — 그래서 다른 측정기로 잇기는 거부된다(exit 2)."""
    rid, items = _plan(capsys, env, "term")
    script = _defects(env, items)
    _, ref = reference(capsys, env, script)
    before = signal.getsignal(signal.SIGTERM)
    with pytest.raises(SystemExit) as ei:
        _run(capsys, env, rid, script, "--chunk-size", "4", "--overlap", adapter="tests.overlapkit.Flaky", opts=("mode=term", "at=4"))
    assert ei.value.code == 143 and signal.getsignal(signal.SIGTERM) is before
    run = qc_repo.get_run(env.db, rid)
    assert run["status"] == "running" and run["error"] is None and run["finished_at"] is None
    got = assert_partial_ok(env.db, rid, {i["utt_id"] for i in items})
    assert len(got) < len(items) and (executor_kind == "thread" or len(got) >= 4)   # spawn: 작업 프로세스에 넘어간 chunk 는 취소되지 않는다(마저 쌓인다)
    if got:
        rc, _ = _run(capsys, env, rid, script, "--overlap", adapter="tests.test_qc_eval.FakeV2")
        assert rc == 2
    rc, res = _run(capsys, env, rid, script, "--chunk-size", "4")      # 직렬로 이어도 된다(겹치기는 측정기 identity 가 아니다)
    assert rc == 0 and res["status"] == "done" and samples(env.db, rid) == ref


# ---------------------------------------------------------------- 4. 진입점(python -m scripts.qc_eval) — spawn 이 __main__ 을 푸는 길


def _cli_proc(env, rid: int, script: Path, *extra: str, opts: tuple[str, ...] = ()) -> subprocess.Popen:
    o: list[str] = []
    for kv in (f"script={script}", "missing_files=true", *opts):
        o += ["--asr-option", kv]
    cmd = [sys.executable, "-m", "scripts.qc_eval", *env.common, "run", "--run-id", str(rid), "--asr-adapter", "tests.overlapkit.Flaky", *o, *extra]
    return subprocess.Popen(cmd, cwd=SRC, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env={**os.environ, "PYTHONPATH": str(SRC)})


def _wait_file(p: Path, timeout: float = 60) -> str:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if p.exists() and p.read_text(encoding="utf-8").strip():
            return p.read_text(encoding="utf-8")
        time.sleep(0.05)
    raise AssertionError(f"{p} 가 생기지 않았다")


def _dead(pid: int) -> bool:
    """없거나 좀비면 죽은 것(컨테이너 PID 1 이 고아를 거두지 않으면 좀비로 남는다)."""
    try:
        st = Path(f"/proc/{pid}/status").read_text()
    except FileNotFoundError:
        return True
    return "State:\tZ" in st or "State:\tX" in st


def test_entry_point_overlap_matches_serial_and_sigterm_resumes(env, capsys):
    """실제 진입점으로: ① 겹치기 결과가 직렬 기준과 같다 ② 받아쓰는 도중 SIGTERM → exit 143 · running · 작업 프로세스도 끝난다 → 이어 돌리면 기준과 같다."""
    rid, items = _plan(capsys, env, "ep")
    rid2, _ = _plan(capsys, env, "ep2")
    script = _defects(env, items)
    _, ref = reference(capsys, env, script)
    p = _cli_proc(env, rid, script, "--chunk-size", "4", "--overlap")
    out, err = p.communicate(timeout=180)
    assert p.returncode == 0, err[-3000:]
    assert json.loads(out.strip().splitlines()[-1])["overlap"] is True and samples(env.db, rid) == ref
    marker = env.tmp / "m.txt"
    p = _cli_proc(env, rid2, script, "--chunk-size", "4", "--overlap", opts=("mode=marker", "at=5", f"marker={marker}", "sleep=30"))
    workers = [int(x) for x in _wait_file(marker).split()]
    p.send_signal(signal.SIGTERM)
    _, err = p.communicate(timeout=60)
    assert p.returncode == 143, err[-3000:]
    assert "SIGTERM" in err and workers and all(_dead(w) for w in workers)
    assert qc_repo.get_run(env.db, rid2)["status"] == "running"
    got = assert_partial_ok(env.db, rid2, {i["utt_id"] for i in items})
    assert len(got) >= 12                                          # 받아쓰기를 끝내 넘긴 chunk(1~4 중 거둔 것 + 마저 쌓은 것)
    rc, res = _run(capsys, env, rid2, script, "--chunk-size", "4", "--overlap")
    assert rc == 0 and res["status"] == "done" and samples(env.db, rid2) == ref


def test_entry_point_sigkill_main_takes_worker_down_and_resumes(env, capsys):
    """메인이 SIGKILL 로 죽으면 작업 프로세스도 PDEATHSIG 로 죽는다(고아가 DB 연결을 쥐고 남지 않는다) · 라운드는 running · 이어 돌리면 기준과 같다."""
    rid, items = _plan(capsys, env, "kill")
    script = _defects(env, items)
    _, ref = reference(capsys, env, script)
    marker = env.tmp / "k.txt"
    p = _cli_proc(env, rid, script, "--chunk-size", "4", "--overlap", opts=("mode=marker", "at=5", f"marker={marker}", "sleep=30"))
    workers = [int(x) for x in _wait_file(marker).split()]
    p.kill()
    p.communicate(timeout=30)
    t0 = time.time()
    while not all(_dead(w) for w in workers) and time.time() - t0 < 10:
        time.sleep(0.1)
    assert workers and all(_dead(w) for w in workers)
    assert qc_repo.get_run(env.db, rid)["status"] == "running"
    assert_partial_ok(env.db, rid, {i["utt_id"] for i in items})
    rc, res = _run(capsys, env, rid, script, "--chunk-size", "4", "--overlap")
    assert rc == 0 and res["status"] == "done" and samples(env.db, rid) == ref


# ---------------------------------------------------------------- 5. 미리 읽기 호출 순서


def test_prefetch_is_called_for_next_chunk_right_before_current_transcribe(env, capsys):
    """겹치기에서 순서는 T(c0) 앞에 P(c1), T(c1) 앞에 P(c2) … · 마지막 chunk 뒤에는 P 가 없다 · P 의 jobs 는 그다음 T 와 같다(경로 불량 행은 빠진다)."""
    rid, items = _plan(capsys, env, "pf")
    PrefetchRec.LOG.clear()
    rc, _ = _run(capsys, env, rid, truth_script(env.db, env.tmp / "t.json"), "--chunk-size", "10", "--overlap", adapter="tests.overlapkit.PrefetchRec")
    assert rc == 0
    log = PrefetchRec.LOG
    ts = [k for op, k in log if op == "T"]
    ps = [k for op, k in log if op == "P"]
    assert len(ts) == 9 and ps == ts[1:]
    assert [op for op, _ in log] == ["P", "T"] * 8 + ["T"]
    assert len(ts[0]) == 8 and str(items[0]["utt_id"]) not in ts[0]          # 경로 불량 2건은 어댑터에 안 간다


# ---------------------------------------------------------------- 6. 파이프라인 단위(작업 함수는 모듈 최상위 — spawn 이 이름으로 넘긴다)


@pytest.mark.parametrize("kind", ["spawn", "thread"])
def test_pipeline_order_depth_and_poison(monkeypatch, kind):
    """결과는 제출 순서 · 걸린 일은 max_inflight 이하 · 실패한 chunk 뒤는 fn 을 부르지 않고 건너뛴다(ChunkFailed 문장에 원래 예외 이름)."""
    if kind == "thread":
        monkeypatch.setattr(O, "make_executor", lambda fn, arg: ThreadPoolExecutor(max_workers=1, initializer=O._init_worker, initargs=(fn, arg)))
    pipe = O.ChunkPipeline(slow_echo, init_noop, None, max_inflight=2)
    pipe.warm()
    got: list[Any] = []
    for i in range(7):
        got += pipe.submit(i)
        assert pipe.inflight <= 2
        got += pipe.poll()
    got += pipe.drain()
    pipe.close()
    pipe.close()                                   # 두 번 닫아도 된다
    assert got == list(range(7)) and pipe.max_seen <= 2
    with pytest.raises(RuntimeError, match="닫힌"):
        pipe.submit(9)
    pipe = O.ChunkPipeline(fail_on_2, init_noop, None, max_inflight=3)
    for i in range(1, 4):
        assert pipe.submit(i) == []
    assert pipe._take() == 1
    with pytest.raises(O.ChunkFailed, match="ValueError: 둘은 싫다"):
        pipe._take()
    with pytest.raises(O.ChunkFailed, match="앞 chunk 실패"):
        pipe._take()
    pipe.close()


def test_pipeline_worker_ignores_sigterm_andinit_failure_breaks_pool():
    """작업 프로세스는 SIGTERM 을 무시한다(멈춤은 메인이 정한다) · 초기화가 실패하면 첫 결과에서 BrokenProcessPool(조용히 넘어가지 않는다)."""
    from concurrent.futures.process import BrokenProcessPool

    pipe = O.ChunkPipeline(pid, init_noop, None)
    pipe.submit(0)
    (wpid,) = pipe.drain()
    assert wpid != os.getpid()
    os.kill(wpid, signal.SIGTERM)
    time.sleep(0.3)
    pipe.submit(0)
    assert pipe.drain() == [wpid]
    pipe.close()
    bad = O.ChunkPipeline(pid, init_fail, None)
    bad.submit(0)
    with pytest.raises(BrokenProcessPool):
        bad.drain()
    bad.close()


def test_worker_side_init_and_call_in_process(monkeypatch):
    """(같은 프로세스에서 — spawn 자식의 커버리지는 늘 합쳐지지는 않는다) 주 스레드면 SIGINT·SIGTERM 무시 + PDEATHSIG 를 걸고 실패 기록을 비운 뒤 init_fn ·
    _call 은 ok·err(원래 예외 이름: 내용)·skip(앞 실패 뒤 fn 을 부르지 않는다) · prctl 은 (PR_SET_PDEATHSIG, SIGKILL) 로 부르고, libc 가 없으면 조용히 넘어간다."""
    calls: list[Any] = []
    monkeypatch.setattr(O.signal, "signal", lambda s, h: calls.append((s, h)))
    monkeypatch.setattr(O, "_die_with_parent", lambda: calls.append("pdeath"))
    O._FAILED.append("old")
    seen: list[Any] = []
    O._init_worker(seen.append, 7)
    assert seen == [7] and not O._FAILED and calls == [(signal.SIGINT, signal.SIG_IGN), (signal.SIGTERM, signal.SIG_IGN), "pdeath"]
    ran: list[int] = []
    assert O._call(lambda x: (ran.append(x), x + 1)[1], 1) == ("ok", 2)
    assert O._call(fail_on_2, 2) == ("err", "ValueError: 둘은 싫다")
    st, why = O._call(lambda x: ran.append(x), 3)
    assert st == "skip" and "ValueError" in why and ran == [1]
    O._FAILED.clear()
    monkeypatch.undo()
    got: list[Any] = []
    monkeypatch.setattr(O.ctypes, "CDLL", lambda *a, **k: type("C", (), {"prctl": staticmethod(lambda *x: got.append(x))})())
    O._die_with_parent()
    assert got == [(O.PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)]
    monkeypatch.setattr(O.ctypes, "CDLL", lambda *a, **k: (_ for _ in ()).throw(OSError("no libc")))
    O._die_with_parent()                                  # 예외 없이 넘어간다


def test_sigterm_raises_once_and_restores_handler():
    """블록 안 첫 SIGTERM 만 Terminated 로 · 두 번째는 무시 · 블록을 나가면 이전 처리기 · 주 스레드가 아니면 아무것도 바꾸지 않는다."""
    before = signal.getsignal(signal.SIGTERM)
    hit = []
    with O.sigterm_raises():
        try:
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(2)
        except O.Terminated:
            hit.append(1)
        os.kill(os.getpid(), signal.SIGTERM)            # 두 번째 — 올리지 않는다
        time.sleep(0.05)
    assert hit == [1] and signal.getsignal(signal.SIGTERM) is before and not isinstance(O.Terminated(15), Exception)
    seen = []

    def other() -> None:
        with O.sigterm_raises():
            seen.append(signal.getsignal(signal.SIGTERM))
    t = threading.Thread(target=other)
    t.start()
    t.join()
    assert seen == [before]


# ---------------------------------------------------------------- 7. slurm/qc_eval_gpu.sbatch 제안 패치(QC_OVERLAP=1 → --overlap) — 가짜 docker 로


def _apply_udiff(text: str, diff: str) -> str:
    """통합 diff 를 엄격하게 적용한다(dev 이미지에 `patch` 가 없다) — 각 hunk 의 옛 블록(문맥 + 지운 줄)이 지금 글에 **정확히 한 번** 있어야 하고 새 블록으로 바꾼다(퍼지 없음)."""
    lines = text.splitlines(keepends=True)
    hunks: list[list[str]] = []
    for ln in diff.splitlines(keepends=True):
        if ln.startswith("@@"):
            hunks.append([])
        elif hunks and ln[:1] in (" ", "-", "+"):
            hunks[-1].append(ln)
    for h in hunks:
        old = [ln[1:] for ln in h if ln[0] in " -"]
        new = [ln[1:] for ln in h if ln[0] in " +"]
        at = [k for k in range(len(lines) - len(old) + 1) if lines[k:k + len(old)] == old]
        assert len(at) == 1, f"hunk 위치 {len(at)} 곳: {old[:2]}"
        lines[at[0]:at[0] + len(old)] = new
    return "".join(lines)


def _sbatch_patched(tmp: Path, *patches: str) -> Path:
    """live sbatch 에 제안 패치를 순서대로 적용한 임시 사본(이미 반영된 패치는 건너뛴다 — 운영 파일에 반영된 뒤에도 이 시험이 선다)."""
    marks = {"qc_eval_gpu_overlap.sbatch.patch": "QC_OVERLAP", "qc_eval_gpu_qwen_head.sbatch.patch": "QWEN_HEAD"}
    text = (SRC.parent / "slurm" / "qc_eval_gpu.sbatch").read_text(encoding="utf-8")
    for name in patches:
        if marks[name] not in text:
            text = _apply_udiff(text, (SRC / "tests/data" / name).read_text(encoding="utf-8"))
    out = tmp / "qc_eval_gpu.patched.sbatch"
    out.write_text(text, encoding="utf-8")
    return out


@pytest.mark.parametrize("order", [("qc_eval_gpu_overlap.sbatch.patch",), ("qc_eval_gpu_qwen_head.sbatch.patch", "qc_eval_gpu_overlap.sbatch.patch")])
def test_sbatch_overlap_env_maps_to_flag_default_off_and_bad_value_exit_2(tmp_path, order):
    """QC_OVERLAP=1 → run 컨테이너 인자에 --overlap(plan 컨테이너에는 없다) · 안 주거나 0 이면 어디에도 없다 · 0·1 밖이면 GPU·컨테이너 전에 exit 2.
    Qwen 제안 패치와 함께(먼저 적용돼 있어도) 줄이 겹치지 않고 적용된다."""
    from tests.test_qc_whisper_gpu import Sb

    path = _sbatch_patched(tmp_path, *order)
    (tmp_path / "w").mkdir()
    sb = Sb(tmp_path / "w")
    for ov in ({}, {"QC_OVERLAP": "0"}, {"QC_OVERLAP": "1"}):
        sb.log.write_text("", encoding="utf-8")
        r = subprocess.run(["bash", str(path)], env=sb.env(EVAL_VERSION="ev-o", **ov), capture_output=True, text=True, timeout=60, cwd=sb.tmp, check=False)
        assert r.returncode == 0, r.stdout + r.stderr
        calls = sb.calls()
        run_c = next(c for c in calls if c.startswith("run ") and "--name qc_run_4242" in c)
        plan_c = next(c for c in calls if c.startswith("run ") and "--name qc_plan_4242" in c)
        assert "--overlap" not in plan_c and ("--overlap" in run_c) == (ov.get("QC_OVERLAP") == "1")
        assert f"overlap={ov.get('QC_OVERLAP', '0')}" in r.stdout
    sb.log.write_text("", encoding="utf-8")
    r = subprocess.run(["bash", str(path)], env=sb.env(EVAL_VERSION="ev-o", QC_OVERLAP="yes"), capture_output=True, text=True, timeout=60, cwd=sb.tmp, check=False)
    assert r.returncode == 2 and "QC_OVERLAP" in r.stdout and not [c for c in sb.calls() if c.startswith("run ")]
