"""화자 선별 — MinIO tar 공급자(가짜 rclone · 로컬 픽스처 tar · 가짜 DB 행) (LLD §16-7).

실제 MinIO·크롤 DB 에는 접근하지 않는다. 가짜 rclone(FakeRemote)은 로컬 디렉터리를 버킷처럼 보여 주고,
받은 명령을 전부 기록한다 — 읽기 전용(허용 하위 명령·로컬 목적지)을 그 기록으로 단언한다.
"""

from __future__ import annotations

import ast
import io
import json
import shutil
import subprocess
import tarfile
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from lib.speaker_select import config as C
from lib.speaker_select.providers import Funnel, get_provider
from lib.speaker_select.providers import minio_tar as M
from lib.speaker_select.providers.crawl_db import CrawlDBProvider

GOOD = "오늘 아침 회의에서 새로운 계획을 발표했습니다."
LROOT = "/crawl/"
REMOTE, BUCKET = "example-store", "example-audio"
PREFIX = f"{REMOTE}:{BUCKET}/"
WRITE_VERBS = {"copy", "sync", "bisync", "move", "moveto", "delete", "deletefile", "purge", "rmdir", "rmdirs",
               "mkdir", "rcat", "touch", "settier", "cleanup", "dedupe", "link", "backend", "mount", "serve",
               "copyurl", "obscure", "config"}


def flac_bytes(seed: int, sec: float = 0.2, x: np.ndarray | None = None, sr: int = 24000) -> bytes:
    if x is None:
        rng = np.random.default_rng(seed)
        x = (0.1 * rng.standard_normal(int(sec * sr))).astype(np.float32)
    b = io.BytesIO()
    sf.write(b, x, sr, format="FLAC")
    return b.getvalue()


def row(sid, ch, job, seg, spk="SPEAKER_00", text=GOOD, dur=8.0):
    return {"segment_id": sid, "job_id": job, "seg_index": seg, "channel_id": ch, "speaker_id": f"ch{ch}_{spk}",
            "audio_path": f"{LROOT}dataset/radio/{ch}/{job}/{ch}_{job}_{seg:06d}.flac", "duration": dur,
            "start_time": 10.0 * seg, "end_time": 10.0 * seg + dur, "source_url": "", "transcript": text,
            "text_whisper": text, "text_nemotron": text, "text_qwen3_asr": text}


def build_remote(root: Path, rows: list[dict], missing=(), not_flac=(), skip_tars=(), corrupt=(), audio=None,
                 as_dir=(), dot_prefix=False) -> dict:
    """rows 의 (채널, 회차) 마다 버킷 모양 tar 를 만든다. 반환 {tar 키: {tar 안 이름: 바이트}}."""
    by: dict = {}
    for r in rows:
        by.setdefault((r["channel_id"], r["job_id"]), []).append(r)
    out = {}
    for (ch, job), rs in sorted(by.items()):
        key = f"dataset/radio/{ch}/{job}.tar"
        if key in skip_tars:
            continue
        p = root / key
        p.parent.mkdir(parents=True, exist_ok=True)
        if key in corrupt:
            p.write_bytes(b"not a tar" * 100)
            continue
        members = {f"{job}/{ch}_{job}.json": b"{}", f"{job}/manifest.jsonl": b"{}\n",
                   f"{job}/{ch}_{job}_{999999:06d}.flac": flac_bytes(999999)}         # 계획에 없는 세그먼트
        for r in rs:
            name = f"{job}/{ch}_{job}_{r['seg_index']:06d}.flac"
            if name in missing:
                continue
            members[name] = (b"RIFFxxxx" if name in not_flac else
                             (audio(r) if audio else flac_bytes(r["segment_id"])))
        with tarfile.open(p, "w") as tf:
            for name, data in members.items():
                ti = tarfile.TarInfo("./" + name if dot_prefix else name)
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
            for name in as_dir:                                                       # 같은 이름의 디렉터리 항목
                if name.startswith(f"{job}/"):
                    ti = tarfile.TarInfo(name)
                    ti.type = tarfile.DIRTYPE
                    tf.addfile(ti)
        out[key] = members
    return out


class FakeRemote:
    """로컬 디렉터리를 버킷처럼 보여 주는 가짜 rclone(runner). 모든 명령을 기록한다."""

    def __init__(self, root: Path):
        self.root = root
        self.cmds: list[list[str]] = []
        self.timeouts: list[tuple[str, float]] = []
        self.fail: dict[str, int] = {}          # tar 키 → 남은 실패 횟수(-1 = 항상)
        self.delay = 0.0
        self.active = 0
        self.max_active = 0
        self.watch: Path | None = None           # 임시 디렉터리 — 받는 동안 그 안 파일 합계 최대를 잰다
        self.watch_peak = 0
        self.lock = threading.Lock()

    def __call__(self, cmd, timeout):
        self.cmds.append(list(cmd))
        self.timeouts.append((cmd[1], timeout))
        verb = cmd[1]
        if verb in ("lsjson", "lsf"):
            assert cmd[2].startswith(PREFIX)
            d = self.root / cmd[2][len(PREFIX):]
            if not d.is_dir():
                return 3, "", "directory not found"
            items = sorted(d.iterdir())
            if verb == "lsjson":
                return 0, json.dumps([{"Path": p.name, "Name": p.name, "Size": p.stat().st_size,
                                       "IsDir": p.is_dir()} for p in items]), ""
            return 0, "\n".join(p.name + ("/" if p.is_dir() else "") for p in items) + "\n", ""
        if verb == "copyto":
            key, dst = cmd[2][len(PREFIX):], cmd[3]
            with self.lock:
                self.active += 1
                self.max_active = max(self.max_active, self.active)
            try:
                time.sleep(self.delay)
                n = self.fail.get(key, 0)
                if n:
                    if n > 0:
                        self.fail[key] = n - 1
                    return 1, "", "simulated failure"
                shutil.copyfile(self.root / key, dst)
                if self.watch is not None:
                    with self.lock:
                        self.watch_peak = max(self.watch_peak,
                                              sum(p.stat().st_size for p in self.watch.glob("*") if p.is_file()))
                return 0, "", ""
            finally:
                with self.lock:
                    self.active -= 1
        return 99, "", f"unexpected verb {verb}"

    def copyto_keys(self) -> list[str]:
        return [c[2][len(PREFIX):] for c in self.cmds if c[1] == "copyto"]


def make_provider(tmp_path, rows, remote, run=None, over=None, crawl=None, fetch_calls=None):
    mt = {"local_root": LROOT, "segment_id_min": 1, "tmp_dir": str(tmp_path / "tmp"), "tmp_min_free_gb": 0,
          "retry_backoff_sec": 0, "retries": 1}
    for k, v in (over or {}).items():
        mt[k] = {**mt.get(k, {}), **v} if isinstance(v, dict) else v
    cfg = C.load(overrides={"run": {"seed": 1},
                            "provider": {"name": "minio_tar",
                                         "crawl_db": {"raw_root": "/should/be/ignored", "sleep_sec": 0, **(crawl or {})},
                                         "minio_tar": mt}})
    seen: dict = {}

    def fetch():
        if fetch_calls is not None:
            fetch_calls.append(1)
        return iter([dict(r) for r in rows])

    def inner(cd):
        seen["cd"] = cd
        return CrawlDBProvider(cd, seed=1, fetch=fetch, totals=lambda: {"clips": len(rows), "speakers": 9},
                               platforms=lambda: {1: "radio", 2: "podcast", 3: "radio"})

    prov = M.MinioTarProvider(cfg, run or tmp_path / "run", inner_factory=inner, max_segment_id=lambda: 999,
                              rclone=M.RcloneReader("rclone", None, REMOTE, BUCKET, runner=remote), log=lambda m: None)
    return prov, seen, cfg


def two_label_rows():
    rows = [row(10 + i, 1, 100 + i % 2, i) for i in range(10)]                    # 라벨 A: 회차 100·101
    rows += [row(40 + i, 2, 200, i, spk="SPEAKER_01") for i in range(3)]            # 라벨 B: 회차 200
    rows += [row(60, 3, 300, 0, text="음 그러니까 그렇죠.")]                          # 전사 탈락(후보 없음)
    return rows


# ---------------------------------------------------------------- 경로·읽기 전용
def test_tar_location():
    p = f"{LROOT}dataset/radio/6839/110788/6839_110788_000012.flac"
    assert M.tar_location(p, LROOT, 6839, 110788) == ("dataset/radio/6839/110788.tar", "110788/6839_110788_000012.flac")
    assert M.tar_location(p, "/crawl", 6839, 110788) is not None                      # 끝 / 없어도 같다
    assert M.tar_location(p, "/other/", 6839, 110788) is None                         # 다른 뿌리
    assert M.tar_location(p, LROOT, 6840, 110788) is None                             # 채널 불일치
    assert M.tar_location(p, LROOT, 6839, 110789) is None                             # 회차 불일치
    assert M.tar_location(f"{LROOT}dataset/radio/6946/21482/6946_21482/00013_SPEAKER_02.mp3", LROOT, 6946,
                          21482) is None                                              # 옛 배치(mp3)
    assert M.tar_location(f"{LROOT}dataset/radio/6839/110788/6839_110788_12.flac", LROOT, 6839, 110788) is None
    assert M.tar_location(f"{LROOT}dataset/r a/6839/110788/6839_110788_000012.flac", LROOT, 6839, 110788) is None
    assert M.tar_location(f"{LROOT}other/radio/6839/110788/6839_110788_000012.flac", LROOT, 6839, 110788) is None
    assert M.tar_location("", LROOT, 1, 1) is None


def test_rclone_reader_refuses_writes():
    calls = []
    r = M.RcloneReader("rclone", "/cfg/rclone.conf", REMOTE, BUCKET,
                       runner=lambda cmd, t: calls.append(cmd) or (0, "[]", ""))
    for verb in sorted(WRITE_VERBS) + ["cat", "lsd"]:
        with pytest.raises(M.ReadOnlyViolation):
            r._run(verb, ["x"], 1.0)
    assert calls == []                                                                # 실행 전에 막는다
    for dest in (f"{REMOTE}:{BUCKET}/dataset/x.tar", "relative/x.tar", "/tmp/a:b.tar"):
        with pytest.raises(M.ReadOnlyViolation):
            r.copyto("dataset/x.tar", Path(dest) if not dest.startswith(REMOTE) else dest, 1.0)
    assert calls == []
    for bad in ("../x", "/abs", "a:b", "", "a/../b", "a b"):
        with pytest.raises(ValueError):
            r.remote_path(bad)
    r.copyto("dataset/radio/1/2.tar", Path("/tmp/x/2.tar"), 9.0)
    assert calls[-1] == ["rclone", "copyto", f"{PREFIX}dataset/radio/1/2.tar", "/tmp/x/2.tar",
                         "--config", "/cfg/rclone.conf"]
    assert M.READ_VERBS == frozenset({"lsf", "lsjson", "copyto"})


def test_rclone_reader_errors_and_parsing():
    out = json.dumps([{"Name": "1.tar", "Size": 10, "IsDir": False}, {"Name": "sub", "Size": -1, "IsDir": True}])
    r = M.RcloneReader("rclone", None, REMOTE, BUCKET, runner=lambda cmd, t: (0, out, ""))
    assert r.lsjson("dataset/radio/1") == {"1.tar": 10}
    r2 = M.RcloneReader("rclone", None, REMOTE, BUCKET, runner=lambda cmd, t: (0, "a/\nb.tar\n\n", ""))
    assert r2.lsf("dataset") == ["a/", "b.tar"]
    assert M.RcloneReader("rclone", None, REMOTE, BUCKET,
                          runner=lambda cmd, t: (3, "", "directory not found")).lsjson("dataset/x") == {}
    with pytest.raises(M.RcloneError, match="종료 코드 3"):                             # lsf 는 없음을 숨기지 않는다
        M.RcloneReader("rclone", None, REMOTE, BUCKET, runner=lambda cmd, t: (3, "", "boom")).lsf("dataset")
    with pytest.raises(M.RcloneError, match="종료 코드 1") as ei:
        M.RcloneReader("rclone", None, REMOTE, BUCKET, runner=lambda cmd, t: (1, "", "boom")).lsjson("dataset")
    assert ei.value.code == 1

    def nf(cmd, t):
        raise FileNotFoundError(cmd[0])

    def to(cmd, t):
        raise subprocess.TimeoutExpired(cmd, t)

    with pytest.raises(M.RcloneUnavailable):
        M.RcloneReader("rclone", None, REMOTE, BUCKET, runner=nf).lsf("dataset")
    with pytest.raises(M.RcloneError, match="시간 초과"):
        M.RcloneReader("rclone", None, REMOTE, BUCKET, runner=to).lsf("dataset")
    real = M.RcloneReader("/nonexistent/rclone-bin", None, REMOTE, BUCKET)
    assert not real.available()
    with pytest.raises(M.RcloneUnavailable):
        real.lsf("dataset")                                                           # 실제 subprocess 경로


def test_module_source_has_no_write_commands():
    """minio_tar.py 의 모든 문자열 상수에 rclone 쓰기 하위 명령이 없다 + subprocess 호출은 한 곳뿐."""
    src = Path(M.__file__).read_text(encoding="utf-8")
    consts = {n.value for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    assert not (consts & WRITE_VERBS), consts & WRITE_VERBS
    assert src.count("subprocess.run(") == 1 and "shell=True" not in src and "os.system" not in src


# ---------------------------------------------------------------- 받기·추출·정리
def test_scan_fetches_only_wanted_members_and_cleans_tmp(tmp_path):
    rows = two_label_rows()
    remote_root = tmp_path / "bucket"
    tars = build_remote(remote_root, rows)
    fr = FakeRemote(remote_root)
    prov, seen, _ = make_provider(tmp_path, rows, fr)
    f = Funnel()
    out = list(prov.scan(f))
    assert seen["cd"]["raw_root"] is None and seen["cd"]["id_range"] == [1, 1000]     # 문맥 끔 · 범위 [하한, MAX+1)
    assert prov.meta["segment_id_range"] == [1, 999]
    cands = [r for r in out if r["role"] == "candidate"]
    assert len(cands) == 11 and len([r for r in out if r["role"] == "anchor"]) == 2   # A: 8+2, B: 3
    store = tmp_path / "run" / "work" / "clips"
    for r in out:
        sr = r["source_ref"]
        assert r["source"] == "crawl_speech" and r["clip_uid"] == f"crawl_speech:{sr['segment_id']}"
        assert "context" not in r and r["audio_path"] == str(store / sr["member"])
        assert Path(r["audio_path"]).read_bytes() == tars[sr["tar"]][sr["member"]]
        assert sr["db_audio_path"].startswith(LROOT) and sr["tar"].endswith(".tar")
    extracted = sorted(p.relative_to(store).as_posix() for p in store.rglob("*") if p.is_file())
    assert extracted == sorted(r["source_ref"]["member"] for r in out)                # 계획에 없는 파일은 꺼내지 않음
    tmp = tmp_path / "tmp"
    assert not tmp.exists() or not any(tmp.rglob("*"))                                 # 받은 tar 삭제
    for c in fr.cmds:                                                                  # 부른 명령 = 읽기뿐
        assert c[1] in M.READ_VERBS and c[2].startswith(PREFIX)
        if c[1] == "copyto":
            assert c[3].startswith(str(tmp)) and ":" not in c[3]
    used = sorted({r["source_ref"]["tar"] for r in out})
    assert sorted(fr.copyto_keys()) == used and "dataset/radio/3/300.tar" not in used   # 후보 없는 라벨의 tar 는 안 받음
    assert all(t >= 300 for v, t in fr.timeouts if v == "copyto")                       # 시간 상한 = max(300 s, 크기/속도)
    st = {s["stage"]: s for s in f.to_dict()["stages"]}
    assert st["MinIO tar 받기·추출 완료"]["clips"] == 13 and st["MinIO tar 받기·추출 완료"]["speakers"] == 2
    fs = prov.meta["fetch"]
    assert fs["tars_in_plan"] == 3 and fs["tars_fetched_now"] == 3 and fs["tars_failed"] == 0
    assert fs["bytes_downloaded_total"] == sum((remote_root / k).stat().st_size for k in used)
    assert 0 < fs["needed_bytes_total"] < fs["bytes_downloaded_total"]
    assert prov.meta["plan_full"]["labels"] == 2 and prov.meta["plan_full"]["tars"] == 3
    json.dumps(prov.meta)                                                              # provider_meta.json 로 쓸 수 있다


def test_checkpoint_resume_skips_done_and_refetches_lost(tmp_path):
    rows = two_label_rows()
    root = tmp_path / "bucket"
    build_remote(root, rows)
    fr = FakeRemote(root)
    calls = []
    prov, _, _ = make_provider(tmp_path, rows, fr, fetch_calls=calls)
    first = list(prov.scan(Funnel()))
    n_copy = len(fr.copyto_keys())
    prov2, _, _ = make_provider(tmp_path, rows, fr, fetch_calls=calls)
    f2 = Funnel()
    second = list(prov2.scan(f2))
    assert len(fr.copyto_keys()) == n_copy and calls == [1]                            # 다시 받지 않음 · DB 다시 안 읽음
    assert [r["clip_uid"] for r in second] == [r["clip_uid"] for r in first]
    assert prov2.meta["fetch"]["tars_skipped_done"] == 3
    assert any(s["stage"].startswith("전사 신뢰도") for s in f2.to_dict()["stages"])   # 저장된 깔때기 복원
    lost = Path(first[0]["audio_path"])
    lost.unlink()
    prov3, _, _ = make_provider(tmp_path, rows, fr, fetch_calls=calls)
    list(prov3.scan(Funnel()))
    assert fr.copyto_keys()[n_copy:] == [first[0]["source_ref"]["tar"]] and lost.exists()


def test_failed_tar_raises_then_resume(tmp_path):
    rows = two_label_rows()
    root = tmp_path / "bucket"
    tars = build_remote(root, rows)
    bad = sorted(tars)[0]
    fr = FakeRemote(root)
    fr.fail[bad] = -1
    prov, _, _ = make_provider(tmp_path, rows, fr)
    with pytest.raises(M.MinioFetchError, match="실패 1"):
        list(prov.scan(Funnel()))
    assert fr.copyto_keys().count(bad) == 2                                            # 1 + retries(1)
    done = M.read_jsonl_tolerant(tmp_path / "run" / "work" / "minio_tar" / "done.jsonl")
    assert {r["tar"] for r in done} == set(tars) - {bad, "dataset/radio/3/300.tar"}   # 300 = 후보 없는 라벨
    fs = json.loads((tmp_path / "run" / "work" / "minio_tar" / "fetch_summary.json").read_text(encoding="utf-8"))
    assert fs["tars_failed"] == 1 and "simulated failure" in fs["failed_examples"][0]["error"]
    tmp = tmp_path / "tmp"
    assert not tmp.exists() or not any(tmp.rglob("*"))
    fr.fail.clear()
    n = len(fr.copyto_keys())
    out = list(make_provider(tmp_path, rows, fr)[0].scan(Funnel()))
    assert fr.copyto_keys()[n:] == [bad] and len(out) == 13


def test_transient_failure_retried(tmp_path):
    rows = two_label_rows()
    root = tmp_path / "bucket"
    tars = build_remote(root, rows)
    fr = FakeRemote(root)
    fr.fail[sorted(tars)[1]] = 1                                                       # 한 번만 실패
    out = list(make_provider(tmp_path, rows, fr)[0].scan(Funnel()))
    assert len(out) == 13


def test_corrupt_tar_cleaned_and_tolerated(tmp_path):
    rows = two_label_rows()
    root = tmp_path / "bucket"
    key = "dataset/radio/2/200.tar"
    build_remote(root, rows, corrupt={key})
    fr = FakeRemote(root)
    prov, _, _ = make_provider(tmp_path, rows, fr, over={"max_failed_tars": 1})
    f = Funnel()
    out = list(prov.scan(f))
    assert {r["speaker_key"] for r in out} == {"crawl_speech:1:ch1_SPEAKER_00"}
    assert f.to_dict()["reasons"]["MinIO tar"] == {"받기실패": 3}
    tmp = tmp_path / "tmp"
    assert not tmp.exists() or not any(tmp.rglob("*"))                                 # 실패해도 받은 tar 삭제


def test_missing_tar_member_and_not_flac(tmp_path):
    rows = two_label_rows()
    root = tmp_path / "bucket"
    build_remote(root, rows, skip_tars={"dataset/radio/2/200.tar"}, missing={"100/1_100_000000.flac"},
                 not_flac={"101/1_101_000001.flac"})
    rows.append(dict(row(90, 1, 100, 5), audio_path="/elsewhere/x.flac"))               # 경로 형식 밖
    fr = FakeRemote(root)
    prov, _, _ = make_provider(tmp_path, rows, fr)
    f = Funnel()
    out = list(prov.scan(f))
    rs = f.to_dict()["reasons"]
    assert rs["MinIO tar"] == {"tar없음": 3, "tar내파일없음": 1, "FLAC아님": 1}
    assert rs["MinIO tar 위치"] == {"경로형식": 1}
    assert len(out) == 8 and prov.meta["fetch"]["tars_missing"] == 1
    assert "dataset/radio/2/200.tar" not in fr.copyto_keys()
    prov2, _, _ = make_provider(tmp_path, rows, fr)                                     # 재실행 — 영구 누락은 다시 받지 않음
    n = len(fr.copyto_keys())
    list(prov2.scan(Funnel()))
    assert len(fr.copyto_keys()) == n


def test_directory_member_is_missing(tmp_path):
    rows = two_label_rows()
    root = tmp_path / "bucket"
    build_remote(root, rows, missing={"100/1_100_000000.flac"}, as_dir={"100/1_100_000000.flac"})
    f = Funnel()
    out = list(make_provider(tmp_path, rows, FakeRemote(root))[0].scan(f))
    assert f.to_dict()["reasons"]["MinIO tar"] == {"tar내파일없음": 1} and len(out) == 12


def test_partial_write_leaves_no_clip(tmp_path, monkeypatch):
    """추출 중 쓰기가 끊기면(디스크 오류 흉내) 저장소에 반쪽 파일이 남지 않는다(.part → os.replace)."""
    rows = two_label_rows()
    root = tmp_path / "bucket"
    build_remote(root, rows)
    real = Path.write_bytes

    def half(self, data):
        real(self, data[: len(data) // 2])
        raise OSError("disk full (simulated)")

    monkeypatch.setattr(Path, "write_bytes", half)
    f = Funnel()
    out = list(make_provider(tmp_path, rows, FakeRemote(root), over={"max_failed_tars": 3})[0].scan(f))
    store = tmp_path / "run" / "work" / "clips"
    assert out == [] and f.to_dict()["reasons"]["MinIO tar"] == {"받기실패": 13}
    assert not store.exists() or not [p for p in store.rglob("*") if p.is_file()]


def test_concurrency_and_tmp_budget(tmp_path):
    rows = [row(1000 + j * 10 + i, 1, 500 + j, i, spk=f"SPEAKER_{j:02d}") for j in range(12) for i in range(2)]
    root = tmp_path / "bucket"
    tars = build_remote(root, rows)
    fr = FakeRemote(root)
    fr.delay = 0.05
    prov, _, _ = make_provider(tmp_path, rows, fr, over={"concurrency": 3})
    list(prov.scan(Funnel()))
    assert 1 < fr.max_active <= 3 and prov.meta["fetch"]["max_active_observed"] <= 3
    # 용량 상한: tar 2개 크기만 허용 → 동시에 임시 디렉터리에 있는 tar 는 2개 이하
    sizes = sorted((root / k).stat().st_size for k in tars)
    cap_gb = (sizes[-1] + sizes[-2] + 10) / 1e9
    fr2 = FakeRemote(root)
    fr2.delay = 0.05
    fr2.watch = tmp_path / "tmp2" / "speaker_select_minio_run2"
    prov2, _, _ = make_provider(tmp_path, rows, fr2, run=tmp_path / "run2",
                                over={"concurrency": 8, "tmp_max_gb": cap_gb, "tmp_dir": str(tmp_path / "tmp2")})
    list(prov2.scan(Funnel()))
    assert fr2.max_active <= 2 and 0 < fr2.watch_peak <= cap_gb * 1e9
    assert prov2.meta["fetch"]["tmp_peak_bytes"] <= cap_gb * 1e9


def test_tar_larger_than_tmp_cap_fails_without_retry(tmp_path, monkeypatch):
    rows = two_label_rows()
    root = tmp_path / "bucket"
    build_remote(root, rows)
    fr = FakeRemote(root)
    prov, _, _ = make_provider(tmp_path, rows, fr, over={"tmp_max_gb": 1e-9, "retries": 3})
    calls = []
    real = M.MinioTarProvider._fetch_one
    monkeypatch.setattr(M.MinioTarProvider, "_fetch_one", lambda self, *a: calls.append(a[0]) or real(self, *a))
    with pytest.raises(M.MinioFetchError):
        list(prov.scan(Funnel()))
    assert fr.copyto_keys() == [] and len(calls) == 3                                   # tar 마다 한 번 — 재시도 안 함
    fs = json.loads((tmp_path / "run" / "work" / "minio_tar" / "fetch_summary.json").read_text(encoding="utf-8"))
    assert fs["tars_failed"] == 3 and "tmp_max_gb" in fs["failed_examples"][0]["error"]


def test_copyto_timeout_scales_with_size(tmp_path):
    rows = two_label_rows()
    root = tmp_path / "bucket"
    build_remote(root, rows)
    fr = FakeRemote(root)
    prov, _, _ = make_provider(tmp_path, rows, fr, over={"timeout_sec_min": 1, "min_mb_per_sec": 1e-6})
    list(prov.scan(Funnel()))
    sizes = {k: (root / k).stat().st_size for k in fr.copyto_keys()}
    got = [t for v, t in fr.timeouts if v == "copyto"]
    assert sorted(got) == sorted(s / 1.0 for s in sizes.values())                       # 크기 / (1e-6 MB/s) = 크기 초


def test_tmp_free_space_guard(tmp_path, monkeypatch):
    rows = two_label_rows()
    root = tmp_path / "bucket"
    build_remote(root, rows)
    fr = FakeRemote(root)
    prov, _, _ = make_provider(tmp_path, rows, fr, over={"tmp_min_free_gb": 1})
    monkeypatch.setattr(M.shutil, "disk_usage", lambda p: shutil._ntuple_diskusage(10, 10, 100))
    with pytest.raises(M.MinioFetchError):
        list(prov.scan(Funnel()))
    assert fr.copyto_keys() == []
    # 여유 하한 0 이어도 tar 크기보다 여유가 작으면 받지 않는다(크기를 본다)
    prov2, _, _ = make_provider(tmp_path, rows, fr, run=tmp_path / "run2", over={"tmp_min_free_gb": 0})
    with pytest.raises(M.MinioFetchError):
        list(prov2.scan(Funnel()))
    assert fr.copyto_keys() == []
    monkeypatch.setattr(M.shutil, "disk_usage", lambda p: shutil._ntuple_diskusage(10 ** 12, 0, 10 ** 12))
    assert len(list(make_provider(tmp_path, rows, fr, run=tmp_path / "run3",
                                  over={"tmp_min_free_gb": 0})[0].scan(Funnel()))) == 13   # 대조군: 여유 충분


def test_store_cap_stops_new_tars(tmp_path):
    rows = two_label_rows()
    root = tmp_path / "bucket"
    build_remote(root, rows)
    fr = FakeRemote(root)
    prov, _, _ = make_provider(tmp_path, rows, fr, over={"clip_store_max_gb": 1e-9, "concurrency": 1})
    with pytest.raises(M.MinioFetchError, match="clip_store_max_gb"):
        list(prov.scan(Funnel()))
    assert len(fr.copyto_keys()) == 1


def test_store_cap_boundary_equal_stops(tmp_path):
    """저장소 크기가 상한과 **같으면** 새 tar 를 시작하지 않는다(≥). 1 바이트 작으면 시작한다(대조군)."""
    rows = two_label_rows()
    root = tmp_path / "bucket"
    build_remote(root, rows)
    for name, size, n_expected in (("eq", 1000, 0), ("below", 999, 1)):
        run = tmp_path / name
        (run / "work" / "clips").mkdir(parents=True)
        (run / "work" / "clips" / "pre.bin").write_bytes(b"x" * size)
        fr = FakeRemote(root)
        prov, _, _ = make_provider(tmp_path, rows, fr, run=run, over={"clip_store_max_gb": 1e-6, "concurrency": 1})
        with pytest.raises(M.MinioFetchError):
            list(prov.scan(Funnel()))
        assert len(fr.copyto_keys()) == n_expected, name


def test_dot_prefixed_member_names(tmp_path):
    """tar 안 이름이 `./{job}/…` 로 저장돼 있어도 찾는다(계획서 §8 — tar 내부 이름 미확인 대비)."""
    rows = two_label_rows()
    root = tmp_path / "bucket"
    tars = build_remote(root, rows, dot_prefix=True)
    f = Funnel()
    out = list(make_provider(tmp_path, rows, FakeRemote(root))[0].scan(f))
    assert len(out) == 13 and "MinIO tar" not in f.to_dict()["reasons"]
    assert all(Path(r["audio_path"]).read_bytes() == tars[r["source_ref"]["tar"]][r["source_ref"]["member"]] for r in out)


def test_stale_tmp_files_removed(tmp_path):
    rows = two_label_rows()
    root = tmp_path / "bucket"
    build_remote(root, rows)
    stale_dir = tmp_path / "tmp" / "speaker_select_minio_run"
    stale_dir.mkdir(parents=True)
    (stale_dir / "100_dead.tar").write_bytes(b"x")
    (stale_dir / "100_dead.tar.partial").write_bytes(b"x")
    keep = stale_dir / "notes.txt"
    keep.write_text("not ours")
    prov, _, _ = make_provider(tmp_path, rows, FakeRemote(root))
    list(prov.scan(Funnel()))
    assert prov.meta["fetch"]["stale_tmp_removed"] == 2 and keep.exists()              # 이 모듈 이름만 지운다


def test_rclone_unavailable_fails_before_db(tmp_path):
    calls = []
    cfg = C.load(overrides={"provider": {"name": "minio_tar", "minio_tar": {"rclone_bin": "/nonexistent/rclone"}}})
    prov = M.MinioTarProvider(cfg, tmp_path / "run", inner_factory=lambda cd: calls.append(cd))
    with pytest.raises(M.RcloneUnavailable, match="rclone_bin"):
        list(prov.scan(Funnel()))
    assert calls == []


def test_get_provider_minio(tmp_path):
    cfg = C.load(overrides={"provider": {"name": "minio_tar"}})
    with pytest.raises(ValueError, match="run"):
        get_provider("minio_tar", cfg)
    p = get_provider("minio_tar", cfg, run=tmp_path / "r")
    assert isinstance(p, M.MinioTarProvider) and p.source == "crawl_speech"
    assert p.rclone.remote == REMOTE and p.rclone.bucket == BUCKET


def test_db_max_segment_id_select_only(monkeypatch, tmp_path):
    seen = []

    class Cur:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, args=None):
            seen.append(sql)

        def fetchone(self):
            return (777,)

    class Conn:
        closed = False

        def cursor(self):
            return Cur()

        def close(self):
            Conn.closed = True

    monkeypatch.setattr(M, "connect", lambda prefix: Conn())
    cfg = C.load(overrides={"provider": {"name": "minio_tar", "minio_tar": {"segment_id_min": 5}}})
    got = {}
    prov = M.MinioTarProvider(cfg, tmp_path / "r", inner_factory=lambda cd: got.update(cd) or "inner")
    assert prov._inner() == "inner" and got["id_range"] == [5, 778] and got["raw_root"] is None
    assert seen == ["SELECT MAX(segment_id) FROM segments"] and Conn.closed
    cfg2 = C.load(overrides={"provider": {"name": "minio_tar"}})                       # 하한 없음 → 전 범위
    got2 = {}
    M.MinioTarProvider(cfg2, tmp_path / "r2", inner_factory=lambda cd: got2.update(cd))._inner()
    assert got2.get("id_range") is None and len(seen) == 1


# ---------------------------------------------------------------- 파일럿 표본·계획
def test_pick_labels():
    by = {"a": {"t1", "t2"}, "b": {"t1"}, "c": {"t3", "t4", "t5"}, "d": {"t2"}, "e": {"t6"}}
    h = M.pick_labels(by, 3, pick="hash", seed=1)
    assert h == M.pick_labels(by, 3, pick="hash", seed=1)                              # 결정적
    assert len(set().union(*(by[k] for k in h))) <= 3
    assert M.pick_labels(by, 100, labels=2, pick="hash", seed=1) == M.pick_labels(by, 100, pick="hash", seed=1)[:2]
    f = M.pick_labels(by, 2, pick="few_tars", seed=1)
    assert set(f) == {"a", "b", "d"}                                                    # t1·t2 를 나눠 쓰는 셋
    assert M.pick_labels(by, 100, labels=1, pick="few_tars", seed=1) == f[:1]
    assert M.pick_labels(by, 0, pick="few_tars") == [] and M.pick_labels({}, 5) == []
    with pytest.raises(ValueError):
        M.pick_labels(by, 3, pick="nope")


def test_pilot_sample_and_channel_filter(tmp_path):
    rows = two_label_rows()
    root = tmp_path / "bucket"
    build_remote(root, rows)
    prior = tmp_path / "prior"
    (prior / "work").mkdir(parents=True)
    (prior / "work" / "candidates.jsonl").write_text(json.dumps({"group": "crawl_speech:1"}) + "\n", encoding="utf-8")
    fr = FakeRemote(root)
    prov, _, _ = make_provider(tmp_path, rows, fr, over={"pilot": {"max_tars": 5, "channels": "new",
                                                                  "known_from": [str(prior)]}})
    f = Funnel()
    out = list(prov.scan(f))
    assert {r["speaker_key"] for r in out} == {"crawl_speech:2:ch2_SPEAKER_01"}
    assert fr.copyto_keys() == ["dataset/radio/2/200.tar"]
    assert prov.meta["plan_full"]["labels_by_channel_kind"] == {"known": 1, "new": 1}
    assert prov.meta["plan"]["labels"] == 1 and prov.meta["pilot"]["channels"] == "new"
    assert any(s["stage"].startswith("파일럿 표본") for s in f.to_dict()["stages"])
    # tar 상한 1 → 라벨 A(회차 2개)는 들어갈 수 없다
    prov2, _, _ = make_provider(tmp_path, rows, FakeRemote(root), run=tmp_path / "run2",
                                over={"pilot": {"max_tars": 1}})
    assert {r["speaker_key"] for r in prov2.plan(Funnel())} == {"crawl_speech:2:ch2_SPEAKER_01"}
    # refs.jsonl 만 있는 이전 run 도 채널 구분에 쓴다
    p3 = tmp_path / "prior3"
    p3.mkdir()
    (p3 / "refs.jsonl").write_text(json.dumps({"group": "crawl_speech:2"}) + "\n", encoding="utf-8")
    assert M.known_groups([str(p3), str(prior)]) == {"crawl_speech:1", "crawl_speech:2"}
    (prior / "refs.jsonl").write_text(json.dumps({"group": "crawl_speech:9"}) + "\n", encoding="utf-8")
    assert M.known_groups([str(prior)]) == {"crawl_speech:1"}                           # 둘 다 있으면 candidates 우선


def test_plan_digest_mismatch_refused(tmp_path):
    rows = two_label_rows()
    prov, _, _ = make_provider(tmp_path, rows, FakeRemote(tmp_path), over={"pilot": {"max_tars": 5}})
    prov.plan(Funnel())
    prov2, _, _ = make_provider(tmp_path, rows, FakeRemote(tmp_path), over={"pilot": {"max_tars": 4}})
    with pytest.raises(M.PlanMismatch, match="설정 지문"):
        prov2.plan(Funnel())
    assert issubclass(M.PlanMismatch, ValueError)
    base = make_provider(tmp_path, rows, FakeRemote(tmp_path), over={"pilot": {"max_tars": 5}})[0].plan_digest()
    for over in ({"local_root": "/elsewhere/"}, {"segment_id_min": 2}, {"pilot": {"max_tars": 5, "pick": "few_tars"}},
                 {"pilot": {"max_tars": 5, "known_from": ["x"]}}):
        other = make_provider(tmp_path, rows, FakeRemote(tmp_path), over={"pilot": {"max_tars": 5}, **over})[0]
        assert other.plan_digest() != base, over                                        # 계획을 바꾸는 키는 지문에 든다
    same = make_provider(tmp_path, rows, FakeRemote(tmp_path), over={"pilot": {"max_tars": 5}, "concurrency": 3,
                                                                     "retries": 0, "tmp_max_gb": 5})[0]
    assert same.plan_digest() == base                                                   # 운영 키는 지문 밖


def test_read_jsonl_tolerant(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text('{"a": 1}\n{"a": 2}\n{"a": 3', encoding="utf-8")                      # 끊긴 마지막 줄
    assert M.read_jsonl_tolerant(p) == [{"a": 1}, {"a": 2}]
    assert M.read_jsonl_tolerant(tmp_path / "none.jsonl") == []


def test_byte_budget_blocks_until_release():
    b = M.ByteBudget(10)
    b.acquire(6)
    got = []
    t = threading.Thread(target=lambda: (b.acquire(6), got.append(1)))
    t.start()
    time.sleep(0.05)
    assert got == []                                                                   # 6 + 6 > 10 → 기다림
    b.release(6)
    t.join(1)
    assert got == [1] and b.peak == 6
    with pytest.raises(ValueError):
        b.acquire(11)


# ---------------------------------------------------------------- 설정 검증
@pytest.mark.parametrize("mt, ok", [
    ({}, True),
    ({"concurrency": 10}, True),
    ({"concurrency": 0}, False),
    ({"concurrency": 11}, False),
    ({"concurrency": 11, "allow_over_10": True}, True),
    ({"concurrency": 20, "allow_over_10": True}, True),
    ({"concurrency": 21, "allow_over_10": True}, False),
    ({"tmp_max_gb": 0}, False),
    ({"clip_store_max_gb": -1}, False),
    ({"retries": -1}, False),
    ({"pilot": {"pick": "random"}}, False),
    ({"pilot": {"channels": "other"}}, False),
    ({"pilot": {"channels": "new"}}, False),
    ({"pilot": {"channels": "new", "known_from": ["x"]}}, True),
    ({"pilot": {"labels": 3}}, False),
    ({"pilot": {"labels": 3, "max_tars": 10}}, True),
    ({"pilot": {"max_tars": 0}}, False),
])
def test_minio_config_validation(mt, ok):
    over = {"provider": {"minio_tar": mt}}
    if ok:
        cfg = C.load(overrides=over)
        assert cfg["provider"]["minio_tar"]["concurrency"] == mt.get("concurrency", 8)
    else:
        with pytest.raises(C.SelectConfigError):
            C.load(overrides=over)


def test_gate_checks_direction_and_shape_in_run():
    """SSM-07: 읽기 전용 판정은 관문 `_run` 이 한다 — 공개 메서드를 거치지 않은 호출도 막는다."""
    calls = []
    r = M.RcloneReader("rclone", None, REMOTE, BUCKET, runner=lambda cmd, t: calls.append(cmd) or (0, "[]", ""))
    bad = [
        ("copyto", ["/tmp/local.tar", f"{PREFIX}dataset/x.tar"]),                 # 로컬 → 원격(업로드)
        ("copyto", [f"{PREFIX}dataset/a.tar", f"{PREFIX}dataset/b.tar"]),          # 원격 → 원격
        ("copyto", [f"{PREFIX}dataset/a.tar", "/tmp/a.tar", "--delete-after"]),    # 덧붙인 플래그
        ("copyto", [f"{PREFIX}dataset/a.tar"]),                                     # 목적지 없음
        ("copyto", ["other:example-audio/dataset/a.tar", "/tmp/a.tar"]),           # 다른 원격
        ("lsjson", [f"{REMOTE}:other-bucket/dataset/", "--files-only", "--no-modtime", "--no-mimetype"]),
        ("lsjson", [f"{PREFIX}dataset/", "--files-only"]),                          # 플래그 모양이 다름
        ("lsjson", [f"{PREFIX}dataset/", "--files-only", "--no-modtime", "--no-mimetype", "--dry-run=false"]),
        ("lsf", [f"{PREFIX}dataset/"]),
        ("lsf", []),
    ]
    for verb, args in bad:
        with pytest.raises(M.ReadOnlyViolation):
            r._run(verb, args, 1.0)
    assert calls == []
    r._run("copyto", [f"{PREFIX}dataset/a.tar", "/tmp/a.tar"], 1.0)                 # 대조군: 허용 모양은 실행
    r._run("lsf", [f"{PREFIX}dataset/", "--max-depth", "1"], 1.0)
    assert len(calls) == 2


@pytest.mark.parametrize("remote, bucket", [("-example-store", BUCKET), ("--config", BUCKET), ("mini:cs", BUCKET),
                                            (REMOTE, "Crawled_Speech"), (REMOTE, "-b"), (REMOTE, "a"), ("", BUCKET)])
def test_remote_and_bucket_names_rejected(remote, bucket):
    with pytest.raises(ValueError):
        M.RcloneReader("rclone", None, remote, bucket)
    with pytest.raises(C.SelectConfigError):
        C.load(overrides={"provider": {"minio_tar": {"remote": remote, "bucket": bucket}}})
