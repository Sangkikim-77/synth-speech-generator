"""저장소 (LLD §6-5) — KPI-ST-01~03."""

from __future__ import annotations

import multiprocessing as mp
import os
import signal
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from lib import storage
from lib.errors import StorageError


def tone(sec=0.5):
    """24 kHz 사인파."""
    t = np.arange(int(sec * 24000)) / 24000
    return (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def test_utt_relpath():
    """KPI-ST-01: <speaker>/<batch>/<utt>.flac, 경로 주입 거부."""
    assert storage.utt_relpath("spk_01-A", 12, 345) == "spk_01-A/12/345.flac"
    for bad in ("../x", "a/b", "", "x" * 65, "공백 있음"):
        with pytest.raises(ValueError):
            storage.utt_relpath(bad, 1, 1)


def test_utt_relpath_audio_subdir_and_root():
    """audio_subdir 가 있으면 DB filepath 에 접두로 붙고(storage_root 상대), 쓰는 루트는 storage_root/audio_subdir."""
    assert storage.utt_relpath("spk_01", 12, 345, "audio") == "audio/spk_01/12/345.flac"
    assert storage.utt_relpath("spk_01", 12, 345, "") == "spk_01/12/345.flac"
    assert storage.audio_root("/r", "audio") == Path("/r/audio") and storage.audio_root("/r") == Path("/r")


def test_write_finalize_roundtrip(tmp_path):
    """tmp 쓰기 → finalize(rename) → tmp 삭제, byte 합 = 최종 파일 크기, 재확정 멱등, 실패 발화 잔재 삭제."""
    root = tmp_path
    n1 = storage.write_tmp(root, "s", 7, "tok", 1, tone(), 24000)
    n2 = storage.write_tmp(root, "s", 7, "tok", 2, tone(0.3), 24000)
    stale = storage.batch_dir(root, "s", 7) / "3.flac"
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_bytes(b"old")
    total = storage.finalize_batch(root, "s", 7, "tok", [1, 2, 9], remove_ids=[3, 4])
    assert total == n1 + n2
    assert sorted(p.name for p in storage.batch_dir(root, "s", 7).iterdir()) == ["1.flac", "2.flac"]
    assert storage.finalize_batch(root, "s", 7, "tok", [1, 2]) == n1 + n2  # 확정 재시도 멱등
    assert sf.info(str(root / "s/7/1.flac")).samplerate == 24000
    with pytest.raises(StorageError):
        storage.write_tmp(root, "s", 7, "tok", 5, tone(), 16000) if False else _raise_oserror(root)


def _raise_oserror(root: Path):
    """쓰기 불가 경로 → StorageError."""
    ro = root / "ro"
    ro.mkdir()
    (ro / "s").write_text("파일이라 디렉토리를 만들 수 없다")
    storage.write_tmp(ro, "s", 1, "t", 1, tone(), 24000)


def _writer(root: str, n: int) -> None:
    """자식: 발화를 계속 tmp 에 쓰고 finalize 한다(도중에 SIGKILL 된다)."""
    i = 0
    while True:
        tok = f"t{i}"
        for u in range(n):
            storage.write_tmp(Path(root), "s", i % 3, tok, u, tone(1.0), 24000)
        storage.finalize_batch(Path(root), "s", i % 3, tok, list(range(n)))
        i += 1


def test_kill_during_write_leaves_no_partial(tmp_path):
    """KPI-ST-02: 쓰기 중 SIGKILL 100회 — 최종 경로 손상 파일 0."""
    ctx = mp.get_context("fork")
    rng = np.random.default_rng(0)
    for _ in range(100):
        p = ctx.Process(target=_writer, args=(str(tmp_path), 4))
        p.start()
        time.sleep(float(rng.uniform(0.005, 0.06)))
        os.kill(p.pid, signal.SIGKILL)
        p.join()
    finals = list(tmp_path.glob("s/*/*.flac"))
    assert finals, "최종 파일이 하나도 없으면 검사가 공허하다"
    for f in finals:
        data, sr = sf.read(str(f))
        assert sr == 24000 and len(data) == 24000


def test_janitor_dry_run_and_live_tokens(tmp_path):
    """KPI-ST-03: 기본 dry-run 삭제 0, live token 삭제 0, 오래된 비-live 만 삭제."""
    for tok in ("live", "dead", "young"):
        storage.write_tmp(tmp_path, "s", 1, tok, 1, tone(0.1), 24000)
    old = time.time() - 7200
    for tok in ("live", "dead"):
        os.utime(storage.tmp_dir(tmp_path, "s", 1, tok), (old, old))
    v = storage.janitor(tmp_path, {"live"}, 3600)
    assert [p.name for p in v] == [".tmp-dead"]
    assert storage.tmp_dir(tmp_path, "s", 1, "dead").exists()  # dry-run
    storage.janitor(tmp_path, {"live"}, 3600, dry_run=False)
    assert not storage.tmp_dir(tmp_path, "s", 1, "dead").exists()
    assert storage.tmp_dir(tmp_path, "s", 1, "live").exists()
    assert storage.tmp_dir(tmp_path, "s", 1, "young").exists()
    storage.cleanup_tmp(tmp_path, "s", 1, "nope")  # 없으면 무시
