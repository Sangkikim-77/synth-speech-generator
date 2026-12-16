"""합성 작업자 (LLD §7) — KPI-SW-01~06·08, TT-05. 가짜 TTS + 일회성 MySQL."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from lib import repo
from lib.errors import TTSError
from lib.lifecycle import GracefulStop
from lib.tts.base import SpeakerRef, SynthOutput, SynthRequest
from lib.tts.fake import FakeTTSAdapter
from tests.conftest import PROJECT, make_text
from tests.dbkit import mk_config_dict, write_config, write_ref_audio
from workflows import synth_worker as sw

INFRA = "test-infra"


def setup(tmp_path, db, n_batches=3, n_utts=12, n_syl=18, speakers=("s1", "s2"), **over):
    """config 파일 + 화자 등록 + pending 배치. (cfg_path, cfg, storage_root) 반환."""
    root = tmp_path / "store"
    root.mkdir(exist_ok=True)
    path, cfg = write_config(tmp_path / "config.yaml", mk_config_dict(root, INFRA, **over))
    for s in speakers:
        audio = write_ref_audio(tmp_path / f"{s}.flac")
        repo.register_speaker(db, INFRA, SpeakerRef(s, str(audio), "참조 문장입니다."), cfg.planner.length_bins)
    k = 0
    for i in range(n_batches):
        items = tuple(repo.PlannedUtt(f"t{k + j}", make_text(n_syl + j % 3), None, n_syl + j % 3, (n_syl + j % 3) / 6)
                      for j in range(n_utts))
        k += n_utts
        repo.insert_planned_batch(db, repo.BatchPlan(INFRA, speakers[i % len(speakers)], 1, items), cfg.config_version)
    return path, cfg, root


def make_worker(cfg, db, stop=None, **fake_opts):
    """in-process 작업자(FakeTTSAdapter)."""
    tts = sw.resolve_tts_cfg(replace(cfg.tts, backend_options={"fake": {"rate": 6.0, **fake_opts}}))
    adapter = FakeTTSAdapter(tts)
    adapter.load()
    info = repo.WorkerInfo(f"{INFRA}/n/g0/p1/test", INFRA, "synth", "n", gpu_index="0", proc_index=1,
                           tts_model=tts.tts_model, config_version=cfg.config_version)
    repo.upsert_worker(db, info)
    gid = repo.get_or_create_gen_config(db, tts.tts_model, cfg.config_version, sw.gen_params(cfg, tts, adapter, None))
    return sw.SynthWorker(cfg, db, adapter, info, stop or GracefulStop(), gid, tts)


def rows(db, sql, args=()):
    """조회."""
    return db.call_with_retry(lambda cur: (cur.execute(sql, args), cur.fetchall())[1])


def final_files(root: Path) -> set[str]:
    """최종 경로 FLAC 집합(tmp 제외)."""
    return {p.relative_to(root).as_posix() for p in root.glob("*/*/*.flac")}


def tmp_dirs(root: Path) -> list[Path]:
    """.tmp-* 잔존."""
    return list(root.glob("*/*/.tmp-*"))


def assert_consistent(db, root: Path) -> None:
    """파일 집합 == DB synthesized 집합, 전부 24 kHz 디코딩 가능, 배치 전부 synthesized, tmp 0."""
    st = rows(db, "SELECT status, COUNT(*) AS n FROM batches GROUP BY status")
    assert {r["status"] for r in st} == {"synthesized"}, st
    db_set = {r["filepath"] for r in rows(db, "SELECT filepath FROM utterances WHERE status='synthesized'")}
    assert final_files(root) == db_set
    assert rows(db, "SELECT COUNT(*) AS n FROM utterances WHERE status='planned'")[0]["n"] == 0
    for rel in db_set:
        info = sf.info(str(root / rel))
        assert info.samplerate == 24000 and info.frames > 0
    assert tmp_dirs(root) == []


# ---------------------------------------------------------------- in-process


def test_full_run_and_repro_metadata(tmp_path, mdb):
    """planner 없이 넣은 배치를 끝까지 합성·확정 — KPI-SW-06(재현성 메타 NULL 0)."""
    _, cfg, root = setup(tmp_path, mdb)
    w = make_worker(cfg, mdb)
    assert w.run(once=True) == sw.EXIT_OK
    assert w.outcomes == ["committed"] * 3
    assert_consistent(mdb, root)
    bad = rows(mdb, "SELECT COUNT(*) AS n FROM utterances WHERE status='synthesized' AND (seed IS NULL OR"
                    " gen_config_id IS NULL OR tts_model IS NULL OR config_version IS NULL OR token_cap IS NULL OR"
                    " syl_per_sec IS NULL OR lead_sil_ms IS NULL OR file_bytes IS NULL OR duration_sec IS NULL)")
    assert bad[0]["n"] == 0
    tm = rows(mdb, "SELECT DISTINCT tts_model FROM utterances")
    assert len(tm) == 1 and "{" not in tm[0]["tts_model"]
    seeds = rows(mdb, "SELECT batch_id, sub_idx, COUNT(DISTINCT seed) AS n FROM utterances GROUP BY batch_id, sub_idx")
    assert all(r["n"] == 1 for r in seeds)
    b = rows(mdb, "SELECT n_ok, n_failed, audio_sec, file_bytes, cheap_pass_sec FROM batches")
    assert all(r["n_ok"] == 12 and r["n_failed"] == 0 and r["file_bytes"] > 0 for r in b)
    assert all(r["cheap_pass_sec"] == pytest.approx(r["audio_sec"], rel=1e-5) for r in b)  # 가짜 음성은 잠정 합격
    wk = rows(mdb, "SELECT state, last_progress_at FROM workers")
    assert wk[0]["last_progress_at"] is not None


def test_audio_subdir_files_and_db_paths(tmp_path, mdb):
    """infra.audio_subdir="audio": 파일은 <storage_root>/audio/<화자>/<배치>/ 아래, DB filepath 는 storage_root 상대("audio/…")라
    <storage_root>/<filepath> 로 열린다(모니터 audio_root = storage_root). storage_root 바로 아래에는 화자 폴더가 생기지 않는다."""
    root = tmp_path / "store"
    d = mk_config_dict(root, INFRA)
    d["infra"]["audio_subdir"] = "audio"
    root.mkdir()
    _, cfg = write_config(tmp_path / "config.yaml", d)
    for s_ in ("s1", "s2"):
        repo.register_speaker(mdb, INFRA, SpeakerRef(s_, str(write_ref_audio(tmp_path / f"{s_}.flac")), "참조."), cfg.planner.length_bins)
    items = tuple(repo.PlannedUtt(f"a{j}", make_text(18), None, 18, 3.0) for j in range(4))
    repo.insert_planned_batch(mdb, repo.BatchPlan(INFRA, "s1", 1, items), cfg.config_version)
    assert make_worker(cfg, mdb).run(once=True) == 0
    fps = [r["filepath"] for r in rows(mdb, "SELECT filepath FROM utterances WHERE status='synthesized'")]
    assert len(fps) == 4 and all(f.startswith("audio/s1/") for f in fps)
    assert all((root / f).is_file() and sf.info(str(root / f)).samplerate == 24000 for f in fps)
    assert {p.name for p in root.iterdir()} == {"audio"} and not tmp_dirs(root / "audio")
    assert {p.relative_to(root).as_posix() for p in root.rglob("*.flac")} == set(fps)


def test_utterance_failure_isolated(tmp_path, mdb):
    """KPI-SW-05: 실패 주입 발화만 failed, 나머지 synthesized, 실패 발화 파일 없음."""
    _, cfg, root = setup(tmp_path, mdb, n_batches=1)
    fail = [5, 9]
    w = make_worker(cfg, mdb, fail_utt_ids=fail)
    assert w.run(once=True) == 0
    st = {r["utt_id"]: r for r in rows(mdb, "SELECT utt_id, status, filepath, error FROM utterances")}
    assert {u for u, r in st.items() if r["status"] == "failed"} == set(fail)
    assert all(st[u]["error"] == "fake failure" and st[u]["filepath"] is None for u in fail)
    assert sum(r["status"] == "synthesized" for r in st.values()) == 10
    assert final_files(root) == {r["filepath"] for r in st.values() if r["status"] == "synthesized"}
    assert rows(mdb, "SELECT n_ok, n_failed FROM batches")[0] == {"n_ok": 10, "n_failed": 2}


def test_stops_on_lease_lost(tmp_path, mdb):
    """KPI-SW-08: 서브배치 뒤 touch_progress False → 추가 서브배치 0, tmp 삭제, 확정 없음."""
    _, cfg, root = setup(tmp_path, mdb, n_batches=1)
    w = make_worker(cfg, mdb)
    calls = []
    orig = w.adapter.synthesize

    def stealing(prompt, reqs, seed):
        calls.append(len(reqs))
        mdb.call_with_retry(lambda cur: cur.execute("UPDATE batches SET claim_token='someone-else'"))
        return orig(prompt, reqs, seed)

    w.adapter.synthesize = stealing
    assert w.run(max_batches=1) == 0
    assert w.outcomes == ["lease_lost"] and calls == [4]
    assert tmp_dirs(root) == [] and final_files(root) == set()
    assert rows(mdb, "SELECT COUNT(*) AS n FROM utterances WHERE status='planned'")[0]["n"] == 12


def test_release_keeps_attempt(tmp_path, mdb):
    """KPI-SW-02: SIGTERM 후 grace 예산 부족 → 반납, attempt 불변, tmp 0."""
    _, cfg, root = setup(tmp_path, mdb, n_batches=1, synth_worker__grace_budget_sec=30)
    stop = GracefulStop()
    w = make_worker(cfg, mdb, stop=stop)
    orig = w.adapter.synthesize

    calls = []

    def stop_after_first(prompt, reqs, seed):
        calls.append(len(reqs))
        if not stop.stop_event.is_set():
            stop.trigger("sigterm")  # 1회만 — hard 가 아니라 grace 예산 판단(_should_finish)만으로 반납돼야 한다(BM-09)
        return orig(prompt, reqs, seed)

    w.adapter.synthesize = stop_after_first
    assert w.run() == 0
    assert not stop.hard_event.is_set()
    assert w.outcomes == ["released"] and calls == [4]  # 마무리 여유 0 s → 첫 서브배치 뒤 즉시 반납
    r = rows(mdb, "SELECT status, attempt, claim_token FROM batches")[0]
    assert (r["status"], r["attempt"], r["claim_token"]) == ("pending", 0, None)
    assert tmp_dirs(root) == []


def test_sigterm_finishes_when_budget_allows(tmp_path, mdb):
    """§7-5: 남은 추정 시간이 grace 예산 안이면 마무리 후 확정하고 다음 배치는 잡지 않는다."""
    _, cfg, root = setup(tmp_path, mdb, n_batches=2, synth_worker__grace_budget_sec=100,
                        slurm__signal_grace_sec=200)
    stop = GracefulStop()
    w = make_worker(cfg, mdb, stop=stop)
    orig = w.adapter.synthesize

    def once(p, r, s):
        if not stop.stop_event.is_set():
            stop.trigger("sigterm")  # 1회만 — 2회째는 hard(즉시 반납)
        return orig(p, r, s)

    w.adapter.synthesize = once
    assert w.run() == 0
    assert w.outcomes == ["committed"]
    assert sorted(r["status"] for r in rows(mdb, "SELECT status FROM batches")) == ["pending", "synthesized"]


def test_batch_fatal_errors_fail_batch(tmp_path, mdb):
    """§7-3 ⑤: ref_audio 없음(프롬프트 실패)·화자 없음 → failed + planned_sec 역연산."""
    _, cfg, _ = setup(tmp_path, mdb, n_batches=2)
    w = make_worker(cfg, mdb)
    w.adapter.build_prompt = lambda ref: (_ for _ in ()).throw(FileNotFoundError("no ref"))
    mdb.call_with_retry(lambda cur: cur.execute("DELETE FROM speakers WHERE speaker_id='s2'"))
    assert w.run(once=True) == 0
    assert w.outcomes == ["failed", "failed"]
    errs = sorted(r["error"] for r in rows(mdb, "SELECT error FROM batches"))
    assert errs[0].startswith("prompt:") and "없음" in errs[1]
    assert rows(mdb, "SELECT SUM(planned_sec) AS s FROM agg_speaker_bin")[0]["s"] == pytest.approx(0.0, abs=1e-6)


def test_tts_errors_release_then_exit(tmp_path, mdb):
    """TTS 전체 실패 3연속 → 반납(attempt 불변) 후 exit 5."""
    _, cfg, _ = setup(tmp_path, mdb, n_batches=1, synth_worker__poll_interval_sec=0.01)
    w = make_worker(cfg, mdb)
    w.adapter.synthesize = lambda p, r, s: (_ for _ in ()).throw(TTSError("server down"))
    assert w.run() == sw.EXIT_TTS
    assert w.outcomes == ["released"] * 3
    assert rows(mdb, "SELECT status, attempt FROM batches")[0] == {"status": "pending", "attempt": 0}


def test_storage_errors_exit(tmp_path, mdb, monkeypatch):
    """저장소 연속 3회 실패 → exit 4, 배치는 pending."""
    _, cfg, _ = setup(tmp_path, mdb, n_batches=1, synth_worker__poll_interval_sec=0.01)
    w = make_worker(cfg, mdb)
    from lib.errors import StorageError

    def boom(*a, **k):
        raise StorageError("disk full")

    monkeypatch.setattr(sw.storage, "write_tmp", boom)
    assert w.run() == sw.EXIT_STORAGE
    assert rows(mdb, "SELECT status FROM batches")[0]["status"] == "pending"


def test_finalize_error_releases(tmp_path, mdb, monkeypatch):
    """finalize(rename) 실패 → ROLLBACK·반납, DB 는 planned 유지."""
    _, cfg, _ = setup(tmp_path, mdb, n_batches=1)
    w = make_worker(cfg, mdb)
    from lib.errors import StorageError

    monkeypatch.setattr(sw.storage, "finalize_batch", lambda *a, **k: (_ for _ in ()).throw(StorageError("EXDEV")))
    assert w.run(max_batches=1) == 0
    assert w.outcomes == ["released"] and w.storage_failures == 1
    assert rows(mdb, "SELECT status FROM batches")[0]["status"] == "pending"
    assert rows(mdb, "SELECT COUNT(*) AS n FROM utterances WHERE status='planned'")[0]["n"] == 12


# ---------------------------------------------------------------- 단위(DB 불필요)


def test_oom_split_retry(app_cfg):
    """KPI-SW-04: OOM → 절반 분할 재시도로 성공, 최소 크기에서도 OOM 이면 해당 발화만 failed."""
    reqs = [SynthRequest(i, make_text(12), 40) for i in range(1, 5)]
    tts = replace(app_cfg.tts, adapter="lib.tts.fake.FakeTTSAdapter", backend_options={"fake": {"oom_when_k_gt": 1}})
    a = FakeTTSAdapter(tts)
    w = sw.SynthWorker(app_cfg, None, a, None, GracefulStop(), 0, tts)
    outs = w.synth({"speaker_id": "s"}, reqs, 1)
    assert [o.utt_id for o in outs] == [1, 2, 3, 4] and all(o.error is None for o in outs)
    a2 = FakeTTSAdapter(replace(tts, backend_options={"fake": {"oom_when_k_gt": 0}}))
    w2 = sw.SynthWorker(app_cfg, None, a2, None, GracefulStop(), 0, tts)
    outs2 = w2.synth({"speaker_id": "s"}, reqs, 1)
    assert [o.error for o in outs2] == ["oom"] * 4


def test_server_kind_concurrency(app_cfg):
    """서버형 어댑터: 발화별 동시 요청, 부분 실패는 발화 실패, 전부 실패면 TTSError."""
    tts = replace(app_cfg.tts, backend_options={"fake": {"kind": "server", "concurrency": 3}})
    a = FakeTTSAdapter(tts)
    w = sw.SynthWorker(app_cfg, None, a, None, GracefulStop(), 0, tts)
    assert w.server and w.concurrency == 3
    reqs = [SynthRequest(i, make_text(12), 40) for i in range(6)]
    assert all(o.error is None for o in w.synth({}, reqs, 3))
    orig = a.synthesize

    def flaky(p, r, s):
        if r[0].utt_id % 2:
            raise TTSError("conn")
        return orig(p, r, s)

    a.synthesize = flaky
    outs = w.synth({}, reqs, 3)
    assert [o.error is None for o in outs] == [True, False] * 3
    a.synthesize = lambda p, r, s: (_ for _ in ()).throw(TTSError("down"))
    with pytest.raises(TTSError):
        w.synth({}, reqs, 3)
    w.close()


def test_result_rejects_wrong_sample_rate(app_cfg):
    """24 kHz 가 아닌 응답·빈 오디오는 발화 실패(리샘플하지 않는다 — D2)."""
    tts = sw.resolve_tts_cfg(app_cfg.tts)
    w = sw.SynthWorker(app_cfg, None, FakeTTSAdapter(replace(tts, backend_options={})), None, GracefulStop(), 0, tts)
    b = repo.ClaimedBatch(1, "i", "s", 0, 1, 1, 1, 1.0, "tok", 0)
    u = repo.UttRow(1, 0, "가나다.", 3, 0.5)
    req = SynthRequest(1, "가나다.", 40)
    r = w._result(b, u, req, SynthOutput(1, np.zeros(16000, np.float32), 16000, None, None), 1, 0)
    assert not r.ok and "sample_rate" in r.error
    r = w._result(b, u, req, SynthOutput(1, np.zeros(0, np.float32), 24000, None, None), 1, 0)
    assert not r.ok and r.error == "empty audio"


def test_prompt_built_once_per_speaker(app_cfg):
    """KPI-TT-05: 같은 화자 연속 배치 → build_prompt 1회, LRU 초과 시 축출."""
    cache = sw.PromptCache(sw.resolve_tts_cfg(app_cfg.tts), maxsize=2)
    calls = []

    def build(ref):
        calls.append(ref.speaker_id)
        return ref.speaker_id

    for s in ("a", "a", "a", "b", "a", "c", "b"):
        cache.get(SpeakerRef(s, "/x", "t"), build)
    assert calls == ["a", "b", "c", "b"]


def test_cache_key_separates_modes(app_cfg):
    """KPI-TT-05: 캐시 키에 tts_model·model_size·prompt_mode 포함."""
    t = sw.resolve_tts_cfg(app_cfg.tts)
    k1 = sw.PromptCache(t).key("s")
    k2 = sw.PromptCache(replace(t, prompt_mode="x_vector_only")).key("s")
    other_size = "0.6B" if t.model_size == "1.7B" else "1.7B"   # config 의 크기와 반드시 다른 값(config 가 바뀌어도 깨지지 않게)
    assert other_size != t.model_size
    k3 = sw.PromptCache(replace(t, model_size=other_size)).key("s")
    k4 = sw.PromptCache(replace(t, tts_model="other")).key("s")
    assert len({k1, k2, k3, k4}) == 4 and t.tts_model in k1 and "icl" in k1


def test_make_worker_id():
    """worker_id 형식."""
    assert sw.make_worker_id("inf", "node1", "3", 2, "999") == "inf/node1/g3/p2/999"
    assert sw.make_worker_id("inf", "node1", None, 1, None) == "inf/node1/gx/p1/local"


# ---------------------------------------------------------------- 진입점(in-process)


def test_main_once_in_process(tmp_path, mdb):
    """CLI main --once: 전 배치 확정 후 exit 0, workers.state=stopped."""
    path, _, root = setup(tmp_path, mdb, n_batches=2)
    assert sw.main(["--config", str(path), "--once", "--env-file", str(tmp_path / "none.env")]) == 0
    assert_consistent(mdb, root)
    wk = rows(mdb, "SELECT state, stop_reason FROM workers")
    assert wk[0]["state"] == "stopped"


def test_main_config_and_load_errors(tmp_path, mdb, monkeypatch):
    """설정 오류·DB 키 누락·어댑터 로드 실패 → exit 2."""
    bad = tmp_path / "bad.yaml"
    bad.write_text("config_version: x\n", encoding="utf-8")
    assert sw.main(["--config", str(bad), "--env-file", "none"]) == sw.EXIT_CONFIG
    path, _, _ = setup(tmp_path, mdb, n_batches=0, tts__adapter="lib.tts.nope.Nope")
    assert sw.main(["--config", str(path), "--once", "--env-file", "none"]) == sw.EXIT_CONFIG
    assert rows(mdb, "SELECT stop_reason FROM workers")[0]["stop_reason"].startswith("error:")
    monkeypatch.delenv("SSGT_PASSWORD")
    assert sw.main(["--config", str(path), "--once", "--env-file", "none"]) == sw.EXIT_CONFIG


# ---------------------------------------------------------------- 진입점(실제 프로세스·신호)


def spawn(path: Path, *extra: str) -> subprocess.Popen:
    """작업자 서브프로세스."""
    env = {**os.environ, "PYTHONPATH": str(PROJECT / "src")}
    return subprocess.Popen([sys.executable, "-m", "workflows.synth_worker", "--config", str(path),
                             "--env-file", "none", *extra], env=env, cwd=str(PROJECT),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def wait_for(db, sql, timeout=20.0):
    """조회가 참이 될 때까지 대기."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if rows(db, sql)[0]["n"]:
            return True
        time.sleep(0.05)
    return False


def test_sigterm_finishes_or_releases(tmp_path, mdb):
    """KPI-SW-01: 작업 중 SIGTERM → exit 0 ≤ grace+10 s, 고아 synth_running 0, tmp 0. 재시작 후 중복·누락 0."""
    grace = 30  # 마무리 여유 = grace − 30 = 0 s → 진행 중 배치는 반납된다
    path, cfg, root = setup(tmp_path, mdb, n_batches=4, n_utts=16, synth_worker__grace_budget_sec=grace,
                            tts__backend_options={"fake": {"rate": 6.0, "delay_sec_per_utt": 0.03}})
    p = spawn(path)
    try:
        assert wait_for(mdb, "SELECT COUNT(*) AS n FROM batches WHERE status='synthesized'")
        assert wait_for(mdb, "SELECT COUNT(*) AS n FROM batches WHERE status='synth_running' AND heartbeat_at IS NOT"
                             " NULL AND claimed_at IS NOT NULL")
        t0 = time.monotonic()
        p.send_signal(signal.SIGTERM)
        code = p.wait(timeout=grace + 10)
        assert time.monotonic() - t0 <= grace + 10
    finally:
        if p.poll() is None:
            p.kill()
    out = p.stdout.read().decode()
    assert code == 0, out
    assert "sigterm" in out
    st = rows(mdb, "SELECT status, attempt FROM batches")
    assert all(r["status"] in ("synthesized", "pending") for r in st)
    assert all(r["attempt"] == 0 for r in st)
    assert tmp_dirs(root) == []
    assert rows(mdb, "SELECT stop_reason FROM workers")[0]["stop_reason"] == "sigterm"
    # 재시작 → 이어하기
    p2 = spawn(path, "--once")
    assert p2.wait(timeout=60) == 0
    assert_consistent(mdb, root)
    ids = rows(mdb, "SELECT COUNT(*) AS n, COUNT(DISTINCT text_id) AS d FROM utterances")[0]
    assert ids["n"] == ids["d"] == 64


def test_sigkill_recovered_consistent(tmp_path, mdb):
    """KPI-SW-03: SIGKILL(그레이스풀 불가) 후 reclaim_after_sec 안에 회수, 재합성 완료 후 파일 집합 == DB 집합."""
    after = 2
    path, cfg, root = setup(tmp_path, mdb, n_batches=3, n_utts=16, planner__reclaim_after_sec=after,
                            tts__backend_options={"fake": {"rate": 6.0, "delay_sec_per_utt": 0.03}})
    p = spawn(path)
    try:
        assert wait_for(mdb, "SELECT COUNT(*) AS n FROM batches WHERE status='synth_running'")
        time.sleep(0.3)
        p.kill()
        p.wait(timeout=10)
    finally:
        if p.poll() is None:
            p.kill()
    running = rows(mdb, "SELECT batch_id FROM batches WHERE status='synth_running'")
    assert len(running) == 1
    t0 = time.monotonic()
    rep = repo.ReclaimReport()
    while not rep.requeued and time.monotonic() - t0 < after + cfg.planner.tick_sec + 2:
        rep = repo.reclaim_stale(mdb, INFRA, after, cfg.planner.max_attempts)
        time.sleep(0.2)
    assert rep.requeued == [running[0]["batch_id"]]
    assert time.monotonic() - t0 <= after + cfg.planner.tick_sec + 2
    p2 = spawn(path, "--once")
    assert p2.wait(timeout=60) == 0
    # 죽은 작업자의 tmp 는 janitor 대상으로 남을 수 있다 — 최종 경로 집합만 비교한다
    from lib.storage import janitor
    assert len(janitor(root, set(), 0, dry_run=False)) <= 1
    assert_consistent(mdb, root)
    assert rows(mdb, "SELECT attempt FROM batches WHERE batch_id=%s", (running[0]["batch_id"],))[0]["attempt"] == 1


def test_print_launch_env(tmp_path, capsys):
    """sbatch 용 서버 기동 변수는 config 에서 해석(모델 id {model_size} 치환·커밋·포트) — DB 불필요."""
    import shlex

    from tests.conftest import config_dict
    d = config_dict()
    path, cfg = write_config(tmp_path / "c.yaml", d)
    assert sw.main(["--config", str(path), "--env-file", "none", "--print-launch-env"]) == 0
    env = dict(line.split("=", 1) for line in capsys.readouterr().out.strip().splitlines())
    env = {k: shlex.split(v)[0] if v else "" for k, v in env.items()}
    opts = d["tts"]["backend_options"]["sglang_omni"]
    assert env["SSG_BACKEND"] == "sglang_omni" and env["SSG_SERVER_PORT"] == "8000"
    assert env["SSG_MODEL_ID"] == opts["model_id"].replace("{model_size}", cfg.tts.model_size)
    assert env["SSG_SERVER_COMMIT"] == opts["commit"] and env["SSG_STORAGE_ROOT"] == cfg.infra.storage_root
    assert env["SSG_STOP_MARKER_DIR"] == cfg.slurm.stop_marker_dir



# ---------------------------------------------------------------- BM-03: 서버 수용 한도(503/429)


def busy_adapter(app_cfg, fail_times, retry_max=3):
    """서버형 가짜 백엔드: 발화마다 처음 fail_times 번은 'http 503: queue full' 을 돌려준다."""
    tts = replace(app_cfg.tts, adapter="lib.tts.fake.FakeTTSAdapter",
                  backend_options={"fake": {"kind": "server", "concurrency": 4, "retry_max": retry_max,
                                            "retry_backoff_sec": 0.0}})
    a = FakeTTSAdapter(tts)
    orig = a.synthesize
    seen: dict[int, int] = {}

    def synth(p, reqs, seed):
        out = []
        for r in reqs:
            seen[r.utt_id] = seen.get(r.utt_id, 0) + 1
            if seen[r.utt_id] <= fail_times:
                out.append(SynthOutput(r.utt_id, None, 0, None, 'http 503: {"detail":"queue full"}'))
            else:
                out.extend(orig(p, [r], seed))
        return out

    a.synthesize = synth
    return tts, a, seen


def test_server_busy_retried_then_succeeds(app_cfg):
    """BM-03: 503 을 2번 받은 뒤 성공 → 발화 성공(실패로 확정하지 않는다), 재요청은 503 받은 발화만."""
    tts, a, seen = busy_adapter(app_cfg, fail_times=2)
    w = sw.SynthWorker(app_cfg, None, a, None, GracefulStop(), 0, tts)
    reqs = [SynthRequest(i, make_text(12), 40) for i in range(4)]
    outs = w.synth({}, reqs, 1)
    assert all(o.error is None and o.audio is not None for o in outs)
    assert seen == {0: 3, 1: 3, 2: 3, 3: 3}
    w.close()


def test_server_busy_exhausted_raises(app_cfg):
    """BM-03: 재시도 소진 → TTSError(호출부가 배치 반납). 429 도 같은 취급, 다른 오류는 재시도하지 않는다."""
    tts, a, _ = busy_adapter(app_cfg, fail_times=99, retry_max=2)
    w = sw.SynthWorker(app_cfg, None, a, None, GracefulStop(), 0, tts)
    with pytest.raises(TTSError, match="재시도 소진"):
        w.synth({}, [SynthRequest(1, make_text(12), 40)], 1)
    w.close()
    assert sw.is_retriable(SynthOutput(1, None, 0, None, "http 429: slow down"))
    assert not sw.is_retriable(SynthOutput(1, None, 0, None, "http 500: boom"))
    assert not sw.is_retriable(SynthOutput(1, None, 0, None, None)) and not sw.is_retriable(None)


def test_server_busy_releases_batch_without_consuming_texts(tmp_path, mdb):
    """BM-03: 영구 503 → 배치 반납(pending, attempt 0), 발화는 planned 그대로(텍스트 미소각), 파일 0."""
    _, cfg, root = setup(tmp_path, mdb, n_batches=1, synth_worker__poll_interval_sec=0.01)
    tts, a, _ = busy_adapter(cfg, fail_times=99, retry_max=1)
    tts = sw.resolve_tts_cfg(tts)
    info = repo.WorkerInfo(f"{INFRA}/n/g0/p1/busy", INFRA, "synth", "n")
    repo.upsert_worker(mdb, info)
    w = sw.SynthWorker(cfg, mdb, a, info, GracefulStop(), 1, tts)
    assert w.run() == sw.EXIT_TTS
    assert w.outcomes == ["released"] * 3
    assert rows(mdb, "SELECT status, attempt FROM batches")[0] == {"status": "pending", "attempt": 0}
    assert rows(mdb, "SELECT COUNT(*) AS n FROM utterances WHERE status='planned'")[0]["n"] == 12
    assert final_files(root) == set() and tmp_dirs(root) == []
    w.close()


def sglang_cfg(tmp_path, **opts):
    """sglang_omni 어댑터 config(서버 없음 — 한도 검사가 서버 접속 전에 끝나야 한다)."""
    from tests.conftest import config_dict
    d = config_dict()
    d["tts"]["adapter"] = "lib.tts.sglang_omni.SglangOmniAdapter"
    d["tts"]["backend_options"]["sglang_omni"].update(opts)
    return d


def test_worker_refuses_over_capacity(tmp_path, mdb, monkeypatch):
    """BM-03: procs × concurrency > running + queued → exit 2(ConfigError), 서버 접속 전. 한도 키 누락도 exit 2."""
    root = tmp_path / "store"
    d = sglang_cfg(tmp_path, concurrency=48, max_running_requests=16, max_queued_requests=16)
    d.update({k: v for k, v in mk_config_dict(root, INFRA).items() if k in ("infra", "db")})
    path, _ = write_config(tmp_path / "c.yaml", d)
    assert sw.main(["--config", str(path), "--once", "--env-file", "none"]) == sw.EXIT_CONFIG
    assert rows(mdb, "SELECT stop_reason FROM workers")[0]["stop_reason"] == "error:ConfigError"
    monkeypatch.setenv("SSG_PROCS", "2")  # 2 × 20 = 40 > 32
    d["tts"]["backend_options"]["sglang_omni"].update(concurrency=20, max_running_requests=16, max_queued_requests=16)
    write_config(path, d)
    assert sw.main(["--config", str(path), "--once", "--env-file", "none"]) == sw.EXIT_CONFIG
    del d["tts"]["backend_options"]["sglang_omni"]["max_queued_requests"]
    write_config(path, d)
    assert sw.main(["--config", str(path), "--once", "--env-file", "none"]) == sw.EXIT_CONFIG
