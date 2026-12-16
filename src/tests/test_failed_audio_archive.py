'실패한 소리 보관 (스키마 v6 `utt_failures.audio_path`)'

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path

import pytest
import soundfile as sf

from lib import db as dbmod
from lib import failures, repo, storage
from lib.db import Db, apply_schema
from lib.errors import LeaseLost, StorageError
from scripts import apply_schema as apply_cli
from scripts import purge_trial
from tests.dbkit import SCHEMA
from tests.test_bad_audio import BAD1, BATCH1, planner_of, request, retry_once, shaped_worker, stored_files, tone
from tests.test_purge_trial import build_new, snapshot_db, snapshot_fs
from tests.test_purge_trial import cli as purge_cli
from tests.test_purge_trial import rows as prows
from tests.test_purge_trial import run as prun
from tests.test_synth_worker import INFRA, make_worker, setup, tmp_dirs
from tests.test_synth_worker import rows as _rows
from workflows import synth_worker as sw

SR = 24000


def rows(db, sql, args=()):
    """조회(list)."""
    return list(_rows(db, sql, args))


def run(db, sql, args=()):
    """쓰기(시나리오 조작)."""
    db.call_with_retry(lambda cur: cur.execute(sql, args or None))


def kept(root: Path) -> set[str]:
    """보관 폴더 아래 FLAC(storage_root 상대)."""
    return {p.relative_to(root).as_posix() for p in (root / "_failed_audio").rglob("*.flac")} if (root / "_failed_audio").exists() else set()


def paths(db) -> dict[int, str]:
    """utt_failures.audio_path 가 있는 행 {utt_id: 경로}."""
    return {int(r["utt_id"]): r["audio_path"] for r in rows(db, "SELECT utt_id, audio_path FROM utt_failures WHERE audio_path IS NOT NULL")}


def leftovers(root: Path) -> list[str]:
    """tmp 에 남은 거부 소리(`*.rejected.flac`) — 확정·반납 뒤에는 없어야 한다."""
    return [p.name for p in root.rglob("*.rejected.flac")]


# ---------------------------------------------------------------- 경로 규칙 (순수)


def test_failed_relpath_shape_and_injection_rejected():
    """경로는 `_failed_audio/<화자>/<배치>/<발화>.flac` — 앞에 `/` 없음. 화자 id 에 `..`·`/`·빈 값·너무 긴 값이 들어오면 만들지 않는다."""
    assert storage.failed_relpath("spk_01-A", 12, 345) == "_failed_audio/spk_01-A/12/345.flac"
    for bad in ("..", "../x", "a/b", "", "x" * 65, "공백 있음", "/abs"):
        with pytest.raises(ValueError):
            storage.failed_relpath(bad, 1, 1)
    p = storage.failed_relpath("s1", 7, 9)
    assert not p.startswith("/") and ".." not in p.split("/") and len(p) <= 255 and storage.is_failed_relpath(p)


@pytest.mark.parametrize("rel,ok", [
    ("_failed_audio/s1/7/9.flac", True), ("_failed_audio/spk_01-A/12/345.flac", True),
    ("/_failed_audio/s1/7/9.flac", False), ("/etc/passwd", False), ("../_failed_audio/s1/7/9.flac", False),
    ("_failed_audio/../s1/7/9.flac", False), ("_failed_audio/s1/../9.flac", False), ("_failed_audio/s1/7/../9.flac", False),
    ("_failed_audio/s1/7/9.flac/", False), ("_failed_audio/s1/7/9.flac\n", False), ("_failed_audio/s1/7/9.wav", False),
    ("_failed_audio//7/9.flac", False), ("_failed_audio/s1/x/9.flac", False), ("_failed_audio/s1/7/a.flac", False),
    ("audio/s1/7/9.flac", False), ("s1/7/9.flac", False), ("_failed_audio/s1/7/9.flac/x", False),
    ("_failed_audio/s 1/7/9.flac", False), ("", False), (None, False),
    ("_failed_audio/" + "s" * 65 + "/7/9.flac", False),
])
def test_is_failed_relpath(rel, ok):
    """모니터가 `/audio/<path>` 안전 검사를 재사용해도 안전한 형태만 통과한다 — `..`·절대경로·개행 꼬리·다른 폴더·확장자 위반은 거부."""
    assert storage.is_failed_relpath(rel) is ok


def test_archive_move_overwrite_and_missing_tmp(tmp_path):
    """tmp(`.rejected.flac`) → 보관 경로로 이동(tmp 는 사라진다), 이미 있으면 덮어쓴다, tmp 가 없으면 StorageError."""
    root = tmp_path / "store"
    audio_root = root / "audio"
    n = storage.write_tmp_rejected(audio_root, "s1", 7, "tok", 9, tone(0.5), SR)
    assert n > 0 and (audio_root / "s1/7/.tmp-tok/9.rejected.flac").is_file()
    rel = storage.archive_rejected(root, audio_root, "s1", 7, "tok", 9)
    assert rel == "_failed_audio/s1/7/9.flac" and (root / rel).stat().st_size == n and not (audio_root / "s1/7/.tmp-tok/9.rejected.flac").exists()
    assert sf.info(str(root / rel)).samplerate == SR
    storage.write_tmp_rejected(audio_root, "s1", 7, "tok2", 9, tone(1.0), SR)
    assert storage.archive_rejected(root, audio_root, "s1", 7, "tok2", 9) == rel and sf.info(str(root / rel)).frames == SR     # 덮어쓴다
    with pytest.raises(StorageError, match="보관 이동 실패"):
        storage.archive_rejected(root, audio_root, "s1", 7, "tok3", 9)                                                      # tmp 없음


def test_archive_and_remove_refuse_symlinks_and_bad_forms(tmp_path):
    """보관 경로의 어느 구성요소(보관 폴더·화자 폴더·배치 폴더·파일)든 심볼릭 링크면 옮기지도 지우지도 않는다 — 링크 너머(밖)는 건드리지 않는다. 형식 위반 경로는 지우지 않는다."""
    root = tmp_path / "store"
    out = tmp_path / "outside"
    out.mkdir()
    (out / "victim.flac").write_bytes(b"OUTSIDE")
    for link_at in ("_failed_audio", "_failed_audio/s1", "_failed_audio/s1/7", "_failed_audio/s1/7/9.flac"):
        d = tmp_path / ("store_" + link_at.replace("/", "_"))
        root = d
        parent = (root / link_at).parent
        parent.mkdir(parents=True, exist_ok=True)
        target = out / "victim.flac" if link_at.endswith(".flac") else out
        (root / link_at).symlink_to(target)
        storage.write_tmp_rejected(root / "audio", "s1", 7, "tok", 9, tone(0.2), SR)
        with pytest.raises(StorageError, match="심볼릭 링크"):
            storage.archive_rejected(root, root / "audio", "s1", 7, "tok", 9)
        with pytest.raises(StorageError, match="심볼릭 링크"):
            storage.remove_failed(root, "_failed_audio/s1/7/9.flac")
        assert (out / "victim.flac").read_bytes() == b"OUTSIDE" and sorted(p.name for p in out.iterdir()) == ["victim.flac"]
    with pytest.raises(StorageError, match="형식 위반"):
        storage.remove_failed(root, "../outside/victim.flac")
    with pytest.raises(StorageError, match="형식 위반"):
        storage.remove_failed(root, "/etc/passwd")
    assert (out / "victim.flac").exists()


def test_remove_failed_semantics(tmp_path):
    """있으면 지우고 True, 없으면 False(이미 없음 — 오류 아님). 폴더는 지우지 않는다."""
    root = tmp_path
    (root / "_failed_audio/s1/7").mkdir(parents=True)
    f = root / "_failed_audio/s1/7/9.flac"
    f.write_bytes(b"x")
    assert storage.remove_failed(root, "_failed_audio/s1/7/9.flac") is True and not f.exists()
    assert storage.remove_failed(root, "_failed_audio/s1/7/9.flac") is False
    assert (root / "_failed_audio/s1/7").is_dir()
    (root / "_failed_audio/s1/7/10.flac").mkdir()                                      # 일반 파일이 아닌 것 → unlink 오류는 StorageError
    with pytest.raises(StorageError, match="보관 파일 삭제 실패"):
        storage.remove_failed(root, "_failed_audio/s1/7/10.flac")


# ---------------------------------------------------------------- 작업자: 거부 → 보관 + audio_path


@pytest.mark.parametrize("sub", ["", "audio"], ids=["no_subdir", "audio_subdir"])
def test_rejected_audio_is_archived_with_relative_path(tmp_path, mdb, sub):
    """거부 판정 6종(무음·1프레임·작은 소리·짧은 소리·잘림·상한 폭주) → 보관 파일 존재 + utt_failures.audio_path(storage_root 상대, 앞 `/` 없음, `..` 없음, 링크 없음).
    다른 실패(fake failure)는 NULL. 보관 파일은 거부된 **그 소리**다(길이 확인). 보관 폴더는 audio_subdir 밖이며 합성 파일 집합·tmp 와 섞이지 않는다."""
    over = {"infra__audio_subdir": sub} if sub else {}
    _, cfg, root = setup(tmp_path, mdb, n_batches=1, n_utts=12, **over)
    assert shaped_worker(cfg, mdb, BATCH1, fail_utt_ids=[10]).run(once=True) == 0
    batch = rows(mdb, "SELECT batch_id FROM batches")[0]["batch_id"]
    got = paths(mdb)
    assert got == {uid: f"_failed_audio/s1/{batch}/{uid}.flac" for uid in BAD1}                      # 거부 6건만 — fake failure(10) 는 없음
    for rel in got.values():
        assert storage.is_failed_relpath(rel) and not os.path.isabs(rel) and ".." not in rel.split("/")
        f = root / rel
        assert f.is_file() and os.path.realpath(f) == str(f) and sf.info(str(f)).samplerate == SR
    assert sf.info(str(root / got[2])).frames == 2 * SR                                                 # silent: 0 2.0 s
    assert sf.info(str(root / got[3])).frames == round(0.08 * SR)                                       # 1 프레임 무음
    assert sf.info(str(root / got[5])).frames == round(0.3 * SR)                                        # short
    assert sf.info(str(root / got[7])).frames == round(1.5 * SR) + 2 * SR                               # runaway: 소리 1.5 s + 끝 무음 2 s
    assert rows(mdb, "SELECT audio_path FROM utt_failures WHERE utt_id=10")[0]["audio_path"] is None
    assert [r["error_kind"] for r in rows(mdb, "SELECT error_kind FROM utt_failures WHERE utt_id=10")] == ["other"]
    assert kept(root) == set(got.values())
    assert not (root / sub / "_failed_audio").exists() if sub else True                                 # audio_subdir 안이 아니다
    fp = {r["filepath"] for r in rows(mdb, "SELECT filepath FROM utterances WHERE status='synthesized'")}
    assert stored_files(root) == fp and all(not p.startswith("_failed_audio/") for p in fp)             # 합성 파일 집합은 그대로
    assert leftovers(root) == [] and tmp_dirs(root / sub if sub else root) == []
    b = rows(mdb, "SELECT n_ok, n_failed, file_bytes FROM batches")[0]
    assert (b["n_ok"], b["n_failed"]) == (5, 7)
    assert b["file_bytes"] == sum((root / p).stat().st_size for p in fp)                               # 배치 용량에는 보관 파일이 안 들어간다
    assert rows(mdb, "SELECT COUNT(*) AS n FROM utt_failures WHERE audio_path IS NOT NULL AND error_kind NOT IN"
                     " ('silent_audio','truncated_audio','runaway_tail')")[0]["n"] == 0


def test_judgement_and_aggregates_unchanged_by_archiving(tmp_path, mdb):
    """보관은 거부 판정을 바꾸지 않는다 — 실패 행 모양(filepath·측정값 NULL)·분류·재시도 상태·원장 대조가 보관 전과 같다."""
    _, cfg, _root = setup(tmp_path, mdb, n_batches=1, n_utts=12)
    assert shaped_worker(cfg, mdb, BATCH1).run(once=True) == 0
    u = {r["utt_id"]: r for r in rows(mdb, "SELECT utt_id, status, error, filepath, duration_sec, peak_dbfs FROM utterances")}
    assert {k for k, v in u.items() if v["status"] == "failed"} == set(BAD1)
    assert all(u[k]["filepath"] is None and u[k]["duration_sec"] is None and u[k]["peak_dbfs"] is None for k in BAD1)
    fr = {r["utt_id"]: r for r in rows(mdb, "SELECT utt_id, error_kind, retry_state FROM utt_failures")}
    assert {k: r["error_kind"] for k, r in fr.items()} == BAD1 and all(r["retry_state"] == "none" for r in fr.values())
    assert mdb.call_with_retry(lambda cur: purge_trial.ledger_mismatches(cur, INFRA)) == []


# ---------------------------------------------------------------- 이동 실패 → NULL


def mod_fail(monkeypatch, name, only):
    """storage.<name> 이 utt_id ∈ only 일 때만 StorageError 를 내게 한다(나머지는 원래대로). 인자 위치: utt_id 는 마지막 위치 인자 또는 6·7번째."""
    real = getattr(storage, name)

    def wrapped(*a, **k):
        uid = a[5] if name == "archive_rejected" else a[4]
        if uid in only:
            raise StorageError(f"주입한 {name} 실패 utt {uid}")
        return real(*a, **k)

    monkeypatch.setattr(storage, name, wrapped)


@pytest.mark.parametrize("name", ["archive_rejected", "write_tmp_rejected"])
def test_archive_failure_leaves_null_and_warns(tmp_path, mdb, monkeypatch, caplog, name):
    """이동(또는 tmp 쓰기)이 실패한 발화는 audio_path NULL + 경고 로그 — 실패 행은 그대로 확정된다(배치는 반납되지 않는다). 나머지 거부 발화는 정상 보관."""
    _, cfg, root = setup(tmp_path, mdb, n_batches=1, n_utts=12)
    mod_fail(monkeypatch, name, {2, 7})
    w = shaped_worker(cfg, mdb, BATCH1)
    with caplog.at_level(logging.WARNING, logger="synth_worker"):
        assert w.run(once=True) == 0
    assert w.outcomes == ["committed"]
    fr = {r["utt_id"]: r for r in rows(mdb, "SELECT utt_id, error_kind, audio_path FROM utt_failures")}
    assert {k: r["error_kind"] for k, r in fr.items()} == BAD1
    assert {k for k, r in fr.items() if r["audio_path"] is None} == {2, 7}
    assert set(paths(mdb)) == set(BAD1) - {2, 7} and kept(root) == set(paths(mdb).values())
    msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("utt 2 " in m for m in msgs) and any("utt 7 " in m for m in msgs) and not any("utt 3 " in m for m in msgs)
    assert leftovers(root) == []


@pytest.mark.parametrize("how", ["regular_file", "symlink"])
def test_unwritable_archive_folder_leaves_null_everywhere(tmp_path, mdb, caplog, how):
    """보관 폴더 자리가 일반 파일이거나 심볼릭 링크(밖을 가리킴)면 전부 이동 실패 → 거부 6건 모두 NULL + 경고, 확정은 정상(committed). 링크 너머는 한 바이트도 안 쓴다."""
    _, cfg, root = setup(tmp_path, mdb, n_batches=1, n_utts=12)
    out = tmp_path / "outside"
    out.mkdir()
    if how == "regular_file":
        (root / "_failed_audio").write_text("not a dir", encoding="utf-8")
    else:
        (root / "_failed_audio").symlink_to(out)
    w = shaped_worker(cfg, mdb, BATCH1)
    with caplog.at_level(logging.WARNING, logger="synth_worker"):
        assert w.run(once=True) == 0
    assert w.outcomes == ["committed"] and paths(mdb) == {}
    assert rows(mdb, "SELECT COUNT(*) AS n FROM utt_failures")[0]["n"] == 6
    assert sum("보관 이동 실패" in r.getMessage() for r in caplog.records) == 6
    assert list(out.iterdir()) == [] and leftovers(root) == []


# ---------------------------------------------------------------- 확정 롤백 → 옮긴 파일 제거


def test_commit_rollback_removes_archived_files(tmp_path, mdb, monkeypatch):
    """확정 트랜잭션이 깨지면(utt_failures 행도 롤백) 옮겨 둔 보관 파일도 지운다 — DB 가 가리키지 않는 파일이 남지 않는다."""
    _, cfg, root = setup(tmp_path, mdb, n_batches=1, n_utts=12)
    w = shaped_worker(cfg, mdb, BATCH1)

    def boom(cur, *a, **k):
        assert kept(root), "확정 시점에는 이미 옮겨져 있어야 한다"
        raise RuntimeError("확정 도중 사고")

    monkeypatch.setattr(failures, "sync_retry_results", boom)
    with pytest.raises(RuntimeError):
        w.run(max_batches=1)
    assert rows(mdb, "SELECT COUNT(*) AS n FROM utt_failures")[0]["n"] == 0 and kept(root) == set()
    assert rows(mdb, "SELECT status FROM batches")[0]["status"] == "synth_running"


def test_finalize_storage_error_removes_archived_files_before_release(tmp_path, mdb, monkeypatch):
    """finalize(tmp→최종 rename)가 StorageError 로 롤백되면 보관 파일을 지우고 배치를 반납한다(다른 작업자가 같은 경로를 쓰기 전에 지운다). 파일도 DB 행도 없다."""
    _, cfg, root = setup(tmp_path, mdb, n_batches=1, n_utts=12)
    w = shaped_worker(cfg, mdb, BATCH1)
    order = []
    real_release = repo.release_batch
    monkeypatch.setattr(storage, "finalize_batch", lambda *a, **k: (_ for _ in ()).throw(StorageError("주입")))
    monkeypatch.setattr(repo, "release_batch", lambda *a, **k: (order.append(sorted(kept(root))), real_release(*a, **k))[1])
    assert w.run(max_batches=1) == 0
    assert w.outcomes == ["released"] and order == [[]]                                                # 반납 시점에 이미 비어 있다
    assert kept(root) == set() and rows(mdb, "SELECT COUNT(*) AS n FROM utt_failures")[0]["n"] == 0
    assert rows(mdb, "SELECT status FROM batches")[0]["status"] == "pending"


def test_lease_lost_keeps_archived_files(tmp_path, mdb, monkeypatch):
    """점유를 잃었을 때(LeaseLost)는 보관 파일을 지우지 않는다 — 결정적 경로라 이어받은 작업자가 이미 같은 경로를 확정했을 수 있어, 지우면 그쪽의 파일을 잃는다(설계 결정 — 계약 §3-5)."""
    _, cfg, root = setup(tmp_path, mdb, n_batches=1, n_utts=12)
    w = shaped_worker(cfg, mdb, BATCH1)
    monkeypatch.setattr(repo, "commit_synth", lambda *a, **k: (_ for _ in ()).throw(LeaseLost(1)))
    assert w.run(max_batches=1) == 0 and w.outcomes == ["lease_lost"]
    assert len(kept(root)) == 6 and rows(mdb, "SELECT COUNT(*) AS n FROM utt_failures")[0]["n"] == 0 and leftovers(root) == []


# ---------------------------------------------------------------- 재시도: done 은 지우고 failed_again·재시도 불가는 남긴다


def retry_ok(path, cfg, db, uid) -> int:
    """uid 를 요청 → planner tick → 재시도 발화를 정상 합성(작업자 확정). 새 재시도 utt_id."""
    assert request(path, uid) == 0
    assert planner_of(cfg, db).tick().retry_batches == 1
    new = rows(db, "SELECT retry_utt_id FROM utt_failures WHERE utt_id=%s", (uid,))[0]["retry_utt_id"]
    assert make_worker(cfg, db).run(once=True) == 0
    return int(new)


def test_retry_done_deletes_original_archive_and_nulls_path(tmp_path, mdb):
    """재시도가 성공(done)하면 원래 실패 행의 보관 파일을 지우고 audio_path 를 NULL 로 한다. 같은 배치의 다른 실패(재시도 안 함)는 그대로 둔다."""
    path, cfg, root = setup(tmp_path, mdb, n_batches=1, n_utts=4)
    assert shaped_worker(cfg, mdb, {2: "silent", 3: "one_frame"}).run(once=True) == 0
    before = paths(mdb)
    assert set(before) == {2, 3} and kept(root) == set(before.values())
    new = retry_ok(path, cfg, mdb, 2)
    f2 = rows(mdb, "SELECT retry_state, retry_utt_id, audio_path FROM utt_failures WHERE utt_id=2")[0]
    assert (f2["retry_state"], f2["retry_utt_id"], f2["audio_path"]) == ("done", new, None)
    assert not (root / before[2]).exists() and (root / before[3]).is_file()                           # 2 의 파일은 삭제, 3 은 유지
    assert paths(mdb) == {3: before[3]} and kept(root) == {before[3]}
    assert rows(mdb, "SELECT status FROM utterances WHERE utt_id=%s", (new,))[0]["status"] == "synthesized"
    assert mdb.call_with_retry(lambda cur: purge_trial.ledger_mismatches(cur, INFRA)) == []


def test_retry_done_file_delete_happens_after_commit_only(tmp_path, mdb, monkeypatch):
    """재시도 확정이 롤백되면(원래 행은 queued 로 남고 audio_path 도 그대로) 보관 파일도 남아야 한다 — 파일 삭제는 커밋 뒤에만."""
    path, cfg, root = setup(tmp_path, mdb, n_batches=1, n_utts=4)
    assert shaped_worker(cfg, mdb, {2: "silent"}).run(once=True) == 0
    rel = paths(mdb)[2]
    assert request(path, 2) == 0 and planner_of(cfg, mdb).tick().retry_batches == 1
    w = make_worker(cfg, mdb)
    seen = []
    real = storage.remove_failed
    monkeypatch.setattr(storage, "remove_failed", lambda *a, **k: (seen.append(a[1]), real(*a, **k))[1])
    monkeypatch.setattr(failures, "sync_retry_results", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("확정 도중 사고")))
    with pytest.raises(RuntimeError):
        w.run(max_batches=1)
    f = rows(mdb, "SELECT retry_state, audio_path FROM utt_failures WHERE utt_id=2")[0]
    assert (f["retry_state"], f["audio_path"]) == ("queued", rel) and (root / rel).is_file() and seen == []


def test_retry_done_file_delete_failure_only_warns(tmp_path, mdb, monkeypatch, caplog):
    """커밋 뒤 파일 삭제가 실패해도 확정은 성공이다 — 경고만(DB 는 이미 NULL 이라 고아 파일은 해롭지 않다)."""
    path, cfg, root = setup(tmp_path, mdb, n_batches=1, n_utts=4)
    assert shaped_worker(cfg, mdb, {2: "silent"}).run(once=True) == 0
    rel = paths(mdb)[2]
    monkeypatch.setattr(storage, "remove_failed", lambda *a, **k: (_ for _ in ()).throw(StorageError("주입된 삭제 실패")))
    with caplog.at_level(logging.WARNING, logger="synth_worker"):
        retry_ok(path, cfg, mdb, 2)
    f = rows(mdb, "SELECT retry_state, audio_path FROM utt_failures WHERE utt_id=2")[0]
    assert (f["retry_state"], f["audio_path"]) == ("done", None) and (root / rel).is_file()
    assert any("보관 파일 삭제 실패" in r.getMessage() and rel in r.getMessage() for r in caplog.records)


def test_retry_done_paths_are_not_duplicated_when_the_commit_is_retried(tmp_path, mdb, monkeypatch):
    """확정 트랜잭션이 일시 오류(교착 1213)로 한 번 다시 실행돼도(`call_with_retry`) 지울 보관 경로는 한 번만 돌려준다 — 시도마다 목록을 비운다."""
    import pymysql
    path, cfg, root = setup(tmp_path, mdb, n_batches=1, n_utts=4)
    assert shaped_worker(cfg, mdb, {2: "silent"}).run(once=True) == 0
    rel = paths(mdb)[2]
    assert request(path, 2) == 0 and planner_of(cfg, mdb).tick().retry_batches == 1
    calls = []
    real_sync = failures.sync_retry_results

    def flaky(cur, *a, **k):
        calls.append(1)
        if len(calls) == 1:   # retry_done_audio 가 이미 실행된 뒤의 첫 시도를 깨뜨린다(트랜잭션은 롤백 → 재실행)
            raise pymysql.err.OperationalError(1213, "Deadlock found")
        return real_sync(cur, *a, **k)

    removed = []
    real_rm = storage.remove_failed
    monkeypatch.setattr(failures, "sync_retry_results", flaky)
    monkeypatch.setattr(storage, "remove_failed", lambda *a, **k: (removed.append(a[1]), real_rm(*a, **k))[1])
    assert make_worker(cfg, mdb).run(once=True) == 0
    assert len(calls) == 2 and removed == [rel] and not (root / rel).exists()
    assert rows(mdb, "SELECT retry_state, audio_path FROM utt_failures WHERE utt_id=2") == [{"retry_state": "done", "audio_path": None}]


def test_failed_again_and_closed_rows_keep_their_files(tmp_path, mdb):
    """재시도가 또 거부되면(failed_again) 원래 행의 파일·audio_path 가 유지되고 새 행도 자기 파일을 갖는다. 3번 연속 거부로 「재시도 불가」로 닫힌 행도 유지된다."""
    path, cfg, root = setup(tmp_path, mdb, n_batches=1, n_utts=4)
    assert shaped_worker(cfg, mdb, {2: "silent"}).run(once=True) == 0
    bad = {2: "silent"}
    r1 = retry_once(path, cfg, mdb, 2, bad)
    r2 = retry_once(path, cfg, mdb, r1, bad)
    st = {r["utt_id"]: r for r in rows(mdb, "SELECT utt_id, retry_state, audio_path FROM utt_failures")}
    assert st[2]["retry_state"] == "failed_again" and st[r1]["retry_state"] == "failed_again" and st[r2]["retry_state"] == "none"
    assert all(st[u]["audio_path"] == f"_failed_audio/s1/{rows(mdb, 'SELECT batch_id FROM utterances WHERE utt_id=%s', (u,))[0]['batch_id']}/{u}.flac"
               for u in (2, r1, r2))
    assert kept(root) == {st[u]["audio_path"] for u in (2, r1, r2)}                                    # 셋 다 파일이 있다
    assert request(path, r2) == 0
    assert planner_of(cfg, mdb).tick().retry_refused == 1                                              # 반복 실패로 닫는다
    closed = rows(mdb, "SELECT retry_state, error, audio_path FROM utt_failures WHERE utt_id=%s", (r2,))[0]
    assert closed["retry_state"] == "failed_again" and closed["error"].startswith(failures.REFUSE_PREFIX) and closed["audio_path"] == st[r2]["audio_path"]
    assert (root / closed["audio_path"]).is_file() and len(kept(root)) == 3


def test_reconcile_does_not_touch_audio_path(tmp_path, mdb):
    """이행 직후 전체 맞추기(`reconcile_failures`, 범위 없음)는 queued → done 으로만 닫고 audio_path 는 건드리지 않는다 — 저장소 경로를 모르는 자리에서 NULL 로 만들면 고아 파일이 생긴다."""
    path, cfg, root = setup(tmp_path, mdb, n_batches=1, n_utts=4)
    assert shaped_worker(cfg, mdb, {2: "silent"}).run(once=True) == 0
    rel = paths(mdb)[2]
    new = retry_ok(path, cfg, mdb, 2)
    run(mdb, "UPDATE utt_failures SET retry_state='queued', audio_path=%s WHERE utt_id=2", (rel,))   # 옛 작업자가 닫지 못한 상태를 흉내
    assert dbmod.reconcile_failures(mdb)["queued_closed"] == 1
    f = rows(mdb, "SELECT retry_state, audio_path, retry_utt_id FROM utt_failures WHERE utt_id=2")[0]
    assert (f["retry_state"], f["audio_path"], f["retry_utt_id"]) == ("done", rel, new)


def test_record_failures_rejects_audio_path_for_non_rejected_kinds(mdb):
    """보관은 거부 판정 3종만: 다른 분류(예: 합성 실패)에 audio_path 를 주면 ValueError — 그 행은 만들지 않는다."""
    with pytest.raises(ValueError, match="보관 대상이 아닌"):
        mdb.call_with_retry(lambda cur: failures.record_failures(cur, [(1, "fake failure")], "n", "0", "w", {1: "_failed_audio/s1/1/1.flac"}))
    assert rows(mdb, "SELECT COUNT(*) AS n FROM utt_failures")[0]["n"] == 0


# ---------------------------------------------------------------- 스키마 v5 → v6 이행

OLD_INSERT = ("INSERT INTO utt_failures (utt_id, infra_id, batch_id, speaker_id, text_id, node, gpu, worker_id, error, error_kind,"
              " est_sec, n_syllables, token_cap, failed_at) SELECT u.utt_id, u.infra_id, u.batch_id, u.speaker_id, u.text_id, %s, %s, %s, u.error, %s,"
              " u.est_sec, u.n_syllables, u.token_cap, NOW() FROM utterances u WHERE u.utt_id=%s ON DUPLICATE KEY UPDATE utt_failures.utt_id=utt_failures.utt_id")


def to_v5(db):
    """v5 판 DB 흉내: audio_path 열 없음 · schema_version 5."""
    run(db, "ALTER TABLE utt_failures DROP COLUMN audio_path")
    run(db, "UPDATE schema_meta SET v='5' WHERE k='schema_version'")


def col_def(db):
    """utt_failures.audio_path 열 정의(형·NULL 허용·기본값·위치)."""
    return rows(db, "SELECT COLUMN_TYPE AS t, IS_NULLABLE AS n, COLUMN_DEFAULT AS d, ORDINAL_POSITION AS pos FROM information_schema.COLUMNS"
                    " WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='utt_failures' AND COLUMN_NAME='audio_path'")


def test_migration_v5_to_v6_is_idempotent_and_matches_fresh_ddl(tmp_path, fresh_db):
    """v5 → v6: audio_path 열(VARCHAR(255) NULL)만 더하고 버전 6. 기존 행은 NULL 로 보존. dry-run 은 안 바꾼다. 두 번째는 할 일 없음. 새 DB(CREATE TABLE)의 열 정의·위치와 같다."""
    db = fresh_db
    fresh = col_def(db)
    assert fresh and fresh[0]["t"] == "varchar(255)" and fresh[0]["n"] == "YES" and fresh[0]["d"] is None
    _, cfg, _root = setup(tmp_path, db, n_batches=1, n_utts=12)
    assert make_worker(cfg, db, fail_utt_ids=[3, 7]).run(once=True) == 0
    want = rows(db, "SELECT utt_id, error, error_kind FROM utt_failures ORDER BY utt_id")
    to_v5(db)
    assert col_def(db) == []
    assert dbmod.migrate_schema(db, dry_run=True) == ["utt_failures.audio_path", "schema_version:8"]
    assert col_def(db) == [] and rows(db, "SELECT v FROM schema_meta")[0]["v"] == "5"              # dry-run: 안 바꾼다
    assert apply_schema(db, SCHEMA) > 0
    assert col_def(db) == fresh and rows(db, "SELECT v FROM schema_meta")[0]["v"] == "8"
    assert rows(db, "SELECT utt_id, error, error_kind FROM utt_failures ORDER BY utt_id") == want
    assert all(r["audio_path"] is None for r in rows(db, "SELECT audio_path FROM utt_failures"))
    assert dbmod.migrate_schema(db) == [] and dbmod.migrate_schema(db, dry_run=True) == []         # 멱등
    assert apply_schema(db, SCHEMA) > 0 and col_def(db) == fresh


def test_v5_to_v6_does_not_rescan_failures_and_uses_algorithm_instant(tmp_path, fresh_db, monkeypatch):
    """이미 v5 인 DB 는 실패 행 채우기(backfill_failures)를 다시 하지 않고, ALTER 는 ALGORITHM=INSTANT 로 나간다(실행된 SQL 로 확인)."""
    db = fresh_db
    to_v5(db)
    called = []
    monkeypatch.setattr(dbmod, "backfill_failures", lambda *a, **k: called.append(1))
    monkeypatch.setattr(dbmod, "backfill_reuse", lambda *a, **k: called.append(2))
    seen = []
    orig = Db.call_with_retry

    def spy(self, fn):
        def wrapped(cur):
            class Spy:
                def __getattr__(self, n):
                    return getattr(cur, n)

                def execute(self, q, *a):
                    seen.append(q)
                    return cur.execute(q, *a)
            return fn(Spy())
        return orig(self, wrapped)

    monkeypatch.setattr(Db, "call_with_retry", spy)
    assert dbmod.migrate_schema(db) == ["utt_failures.audio_path", "schema_version:8"]
    monkeypatch.setattr(Db, "call_with_retry", orig)
    alters = [q for q in seen if q.startswith("ALTER TABLE")]
    assert alters == ["ALTER TABLE utt_failures ADD COLUMN audio_path VARCHAR(255) NULL, ALGORITHM=INSTANT"] and called == []
    assert dict(dbmod.V6_COLUMNS) == {"utt_failures": (("audio_path", "VARCHAR(255) NULL"),)} and dbmod.SCHEMA_VERSION == 8


def test_old_worker_insert_still_works_on_v6_and_new_worker_refuses_v5(tmp_path, fresh_db):
    """호환: ① 옛 작업자의 INSERT(열 목록에 audio_path 없음)는 v6 스키마에서 그대로 돈다(audio_path NULL). ② 새 작업자는 v5 DB 에서 시작하지 않는다(exit 2 — 확정이 매번 깨진다)."""
    db = fresh_db
    path, cfg, _root = setup(tmp_path, db, n_batches=1, n_utts=12)
    assert make_worker(cfg, db, fail_utt_ids=[3]).run(once=True) == 0
    run(db, "DELETE FROM utt_failures")
    db.call_with_retry(lambda cur: cur.execute(OLD_INSERT, ("n", "0", "old-worker", "other", 3)))
    assert rows(db, "SELECT utt_id, audio_path FROM utt_failures") == [{"utt_id": 3, "audio_path": None}]
    # ②: 새 배치를 만들어 v5 로 되돌린 DB 에 새 작업자를 시작시킨다
    items = tuple(repo.PlannedUtt(f"x{j}", "가나다라마바.", None, 6, 1.0) for j in range(3))
    repo.insert_planned_batch(db, repo.BatchPlan(INFRA, "s1", 0, items), cfg.config_version)
    to_v5(db)
    assert sw.main(["--config", str(path), "--env-file", "none", "--once"]) == sw.EXIT_CONFIG == 2
    assert rows(db, "SELECT COUNT(*) AS n FROM batches WHERE status='pending'")[0]["n"] == 1
    apply_schema(db, SCHEMA)
    assert sw.main(["--config", str(path), "--env-file", "none", "--once"]) == 0


def test_apply_schema_cli_v6_only_skips_planner_guard(tmp_path, fresh_db, capsys):
    """v5 → v6 만(채우기 없음)은 planner 가 돌고 있어도(잠금 보유) 적용한다(exit 0). v4 이하는 채우기가 있어 여전히 거부(exit 5)."""
    db = fresh_db
    path, _cfg, _root = setup(tmp_path, db, n_batches=1)
    holder = Db(db.creds, 1, 5)
    try:
        assert holder.advisory_lock(f"synth_planner:{INFRA}")
        to_v5(db)
        assert apply_cli.main(["--config", str(path), "--env-file", "none"]) == 0
        out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert out["migrated"] == ["utt_failures.audio_path", "schema_version:8"] and out["pending_after"] == []
        assert rows(db, "SELECT v FROM schema_meta")[0]["v"] == "8" and col_def(db)
        run(db, "UPDATE schema_meta SET v='4' WHERE k='schema_version'")                              # 채우기가 필요한 이행은 가드가 살아 있다
        assert apply_cli.main(["--config", str(path), "--env-file", "none"]) == apply_cli.EXIT_PLANNER_ACTIVE == 5
        assert rows(db, "SELECT v FROM schema_meta")[0]["v"] == "4"
    finally:
        holder.close()


# ---------------------------------------------------------------- purge_trial


@pytest.fixture
def scn(tmp_path, mdb):
    """새 planner 꼴 purge 시나리오(시운전 tA 의 실패 1건 + 일반 nA 의 실패 1건 — 둘 다 utt_failures 행이 있다)."""
    return build_new(tmp_path, mdb)


def archive_failure_files(scn):
    """시운전 실패 행·일반 실패 행에 보관 파일을 만들고 audio_path 를 적는다. {'trial': (utt_id, rel), 'news': (utt_id, rel)}."""
    out = {}
    for kind, like in (("trial", "trial%"), ("news", "news")):
        r = prows(scn.db, "SELECT f.utt_id, f.speaker_id, f.batch_id FROM utt_failures f JOIN utterances u ON u.utt_id=f.utt_id WHERE u.type LIKE %s", (like,))
        assert len(r) == 1, (kind, r)
        rel = storage.failed_relpath(r[0]["speaker_id"], r[0]["batch_id"], r[0]["utt_id"])
        f = scn.root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"FLAC-" + kind.encode())
        prun(scn.db, "UPDATE utt_failures SET audio_path=%s WHERE utt_id=%s", (rel, r[0]["utt_id"]))
        out[kind] = (int(r[0]["utt_id"]), rel)
    return out


def test_purge_trial_deletes_archived_audio_of_deleted_utterances(scn, capsys):
    """purge_trial: dry-run 은 보관 파일을 계획에 세되 아무것도 안 바꾼다. confirm 은 지우는 발화(시운전)의 보관 파일만 지우고(일반 발화의 보관 파일은 남김),
    그 파일만 들어 있던 폴더를 정리한다(`_failed_audio` 폴더 자체는 남는다). 멱등."""
    got = archive_failure_files(scn)
    t_uid, t_rel = got["trial"]
    n_uid, n_rel = got["news"]
    db0, fs0 = snapshot_db(scn.db), snapshot_fs(scn.root)
    assert purge_cli(scn, "--json") == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["files"]["ok"] >= 1 and snapshot_db(scn.db) == db0 and snapshot_fs(scn.root) == fs0         # dry-run: 무변경
    base = purge_trial.run_plan(scn.db.creds, INFRA, "trial", str(scn.root), 180, 10)
    assert t_rel in [f.rel for f in base.files if f.status == "ok"] and n_rel not in [f.rel for f in base.files]
    assert purge_cli(scn, "--confirm", "--json") == 0
    res = json.loads(capsys.readouterr().out)["result"]
    assert res["files"]["errors"] == 0 and res["files"]["deleted"] >= 1
    assert not (scn.root / t_rel).exists() and (scn.root / n_rel).read_bytes() == b"FLAC-news"             # 시운전 것만
    assert prows(scn.db, "SELECT COUNT(*) AS n FROM utt_failures WHERE utt_id=%s", (t_uid,))[0]["n"] == 0
    assert prows(scn.db, "SELECT audio_path FROM utt_failures WHERE utt_id=%s", (n_uid,))[0]["audio_path"] == n_rel
    assert (scn.root / "_failed_audio").is_dir()
    assert purge_cli(scn, "--confirm") == 0                                                                  # 두 번째는 대상 0


def test_purge_trial_removes_empty_archive_folders_but_keeps_the_root_folder(scn, capsys):
    """보관 파일이 시운전 것뿐이면 배치 폴더 → 화자 폴더가 비어 지워지지만 `_failed_audio` 와 storage_root 는 남는다."""
    got = archive_failure_files(scn)
    n_uid, n_rel = got["news"]
    prun(scn.db, "UPDATE utt_failures SET audio_path=NULL WHERE utt_id=%s", (n_uid,))
    (scn.root / n_rel).unlink()
    assert purge_cli(scn, "--confirm") == 0
    folder = (scn.root / got["trial"][1]).parent
    assert not folder.exists() and (scn.root / "_failed_audio").is_dir() and scn.root.is_dir()


def test_purge_trial_archived_file_already_gone_is_not_an_error(scn, capsys):
    """보관 파일이 이미 없으면(앞선 실행이 지운 뒤 DB 단계에서 죽은 경우 등) 「이미 없음」으로 세고 정상 종료한다 — 계획·DB 삭제는 그대로 이어진다."""
    got = archive_failure_files(scn)
    (scn.root / got["trial"][1]).unlink()
    assert purge_cli(scn, "--confirm", "--json") == 0
    res = json.loads(capsys.readouterr().out)["result"]
    assert res["files"]["already_gone"] >= 1 and res["files"]["errors"] == 0
    assert prows(scn.db, "SELECT COUNT(*) AS n FROM utt_failures WHERE utt_id=%s", (got["trial"][0],))[0]["n"] == 0


@pytest.mark.parametrize("bad", ["dotdot", "absolute", "other_folder", "symlinked_dir"])
def test_purge_trial_refuses_dangerous_archive_paths(scn, capsys, bad):
    """DB 의 audio_path 가 위험한 값이면(`..`·절대경로·허용 밖 폴더·링크로 빠지는 경로) 아무것도 지우지 않고 거부한다(exit 4) — 링크 너머 파일은 그대로."""
    got = archive_failure_files(scn)
    t_uid, t_rel = got["trial"]
    victim = scn.outside / "x.flac"
    victim.write_bytes(b"OUTSIDE")
    spk, batch, utt = t_rel.split("/")[1:]
    if bad == "dotdot":
        evil = f"_failed_audio/../../outside/{utt}"
    elif bad == "absolute":
        evil = str(victim)
    elif bad == "other_folder":
        evil = f"_other/{spk}/{batch}/{utt}"
    else:
        (scn.root / "_failed_audio" / spk / batch).rename(scn.root / "_failed_audio" / spk / (batch + "_real"))
        (scn.root / "_failed_audio" / spk / batch).symlink_to(scn.outside)
        evil = t_rel
        (scn.outside / utt).write_bytes(b"OUTSIDE")
    prun(scn.db, "UPDATE utt_failures SET audio_path=%s WHERE utt_id=%s", (evil, t_uid))
    db0, fs0 = snapshot_db(scn.db), snapshot_fs(scn.root)
    assert purge_cli(scn) == 4 and "위험 경로 거부" in capsys.readouterr().out
    assert purge_cli(scn, "--confirm") == 4
    assert victim.read_bytes() == b"OUTSIDE" and snapshot_db(scn.db) == db0 and snapshot_fs(scn.root) == fs0
    assert prows(scn.db, "SELECT COUNT(*) AS n FROM utt_failures WHERE utt_id=%s", (t_uid,))[0]["n"] == 1


def test_purge_trial_works_on_a_v5_database_without_audio_path(scn, capsys):
    """이행 전(v5, audio_path 열 없음) DB 에서도 dry-run·confirm 이 정상이다 — 보관 파일 단계는 건너뛴다."""
    prun(scn.db, "ALTER TABLE utt_failures DROP COLUMN audio_path")
    try:   # mdb 는 세션 공용 DB 라 열을 되돌려 놓는다(다른 시험이 이어서 쓴다)
        assert purge_cli(scn, "--json") == 0
        capsys.readouterr()
        assert purge_cli(scn, "--confirm") == 0
        assert prows(scn.db, "SELECT COUNT(*) AS n FROM utterances WHERE type LIKE 'trial%'")[0]["n"] == 0
    finally:
        prun(scn.db, "ALTER TABLE utt_failures ADD COLUMN audio_path VARCHAR(255) NULL")


def test_purge_file_regex_allows_only_the_archive_folder():
    """FILE_RE: 보관 폴더 이름 하나만 더 허용한다 — 다른 `_` 시작 폴더·`..`·중첩은 계속 거부."""
    ok = ["_failed_audio/s1/7/9.flac", "audio/s1/7/9.flac", "s1/7/9.flac"]
    no = ["_other/s1/7/9.flac", "_failed_audio/_failed_audio/s1/7/9.flac", "_failed_audio/../s1/7/9.flac", "/_failed_audio/s1/7/9.flac", "_failed_audio/s1/7/9.flac "]
    assert all(purge_trial.FILE_RE.match(p) for p in ok) and not any(purge_trial.FILE_RE.match(p) for p in no)
    assert storage.FAILED_DIR == "_failed_audio" and re.escape(storage.FAILED_DIR) in purge_trial.FILE_RE.pattern

