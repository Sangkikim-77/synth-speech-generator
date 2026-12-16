'출력 경로·원자적 쓰기 (LLD §6-5, R7·R9).'

from __future__ import annotations

import errno
import os
import re
import shutil
import time
from pathlib import Path

import numpy as np

from lib.audio import write_flac
from lib.errors import StorageError

SPEAKER_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
TMP_PREFIX = ".tmp-"
# 거부된 소리(무음·잘림·끝 폭주)의 보관 위치 — **storage_root 바로 아래**(audio_subdir 밖)라 합성 파일 집합(utterances.filepath)과 섞이지 않는다.
# utt_failures.audio_path 가 이 형태 그대로(앞에 / 없음 · `..` 없음 · 절대경로 없음)를 담는다 — 모니터의 `/audio/<path>` 안전 검사가 그대로 재사용한다.
FAILED_DIR = "_failed_audio"
FAILED_RE = re.compile(rf"^{FAILED_DIR}/[A-Za-z0-9_-]{{1,64}}/[0-9]{{1,19}}/[0-9]{{1,19}}\.flac\Z")


def check_speaker_id(speaker_id: str) -> str:
    """경로 주입 방지: [A-Za-z0-9_-]{1,64} 만 허용. Raises: ValueError."""
    if not SPEAKER_ID_RE.match(speaker_id or ""):
        raise ValueError(f"speaker_id 형식 위반: {speaker_id!r}")
    return speaker_id


def utt_relpath(speaker_id: str, batch_id: int, utt_id: int, audio_subdir: str = "") -> str:
    """storage_root 상대 경로 f"[{audio_subdir}/]{speaker_id}/{batch_id}/{utt_id}.flac" (R7) — DB utterances.filepath 값."""
    rel = f"{check_speaker_id(speaker_id)}/{int(batch_id)}/{int(utt_id)}.flac"
    return f"{audio_subdir}/{rel}" if audio_subdir else rel


def failed_relpath(speaker_id: str, batch_id: int, utt_id: int) -> str:
    """storage_root 상대 경로 `_failed_audio/<speaker_id>/<batch_id>/<utt_id>.flac` — DB utt_failures.audio_path 값. Raises: ValueError(speaker_id 형식)."""
    return f"{FAILED_DIR}/{check_speaker_id(speaker_id)}/{int(batch_id)}/{int(utt_id)}.flac"


def is_failed_relpath(rel: str | None) -> bool:
    """rel 이 보관 경로 형태(FAILED_RE)인가 — `..`·절대경로·다른 폴더·확장자 위반은 False."""
    return bool(FAILED_RE.match(rel or ""))


def _refuse_links(storage_root: Path, rel: str) -> None:
    """rel 의 각 구성요소(`_failed_audio`·화자·배치 폴더·파일)가 심볼릭 링크면 거부한다(storage_root 자체는 마운트 경로일 수 있어 보지 않는다). Raises: StorageError."""
    p = Path(storage_root)
    for part in rel.split("/"):
        p = p / part
        if p.is_symlink():
            raise StorageError(f"보관 경로에 심볼릭 링크: {p}")


def failed_abspath(storage_root: str | Path, rel: str) -> Path:
    """보관 경로(storage_root 상대)의 절대 경로. 형태 위반이거나 구성요소가 심볼릭 링크면 거부한다. Raises: StorageError."""
    if not is_failed_relpath(rel):
        raise StorageError(f"보관 경로 형식 위반: {rel!r}")
    _refuse_links(Path(storage_root), rel)
    return Path(storage_root) / rel


def write_tmp_rejected(root: Path, speaker_id: str, batch_id: int, token: str, utt_id: int,
                       audio: np.ndarray, sr: int) -> int:
    """거부한 소리를 tmp 에 `{utt_id}.rejected.flac` 로 쓴다(성공 발화의 `{utt_id}.flac` 과 이름이 달라 finalize_batch 가 건드리지 않는다 — 확정·반납 때 cleanup_tmp 가 지운다). Raises: StorageError."""
    p = tmp_dir(root, speaker_id, batch_id, token) / f"{int(utt_id)}.rejected.flac"
    try:
        return write_flac(p, audio, sr)
    except OSError as e:
        raise StorageError(f"tmp 쓰기 실패 {p}: {e}") from e


def archive_rejected(storage_root: str | Path, root: Path, speaker_id: str, batch_id: int, token: str, utt_id: int) -> str:
    """tmp 의 거부된 소리를 보관 경로로 옮긴다(os.replace — 같은 파일시스템이면 원자적, 이미 있으면 덮어쓴다). 보관 경로(storage_root 상대)를 반환.

    Raises: StorageError(tmp 파일 없음·심볼릭 링크·EXDEV·기타 OSError) — 호출자는 NULL 로 두고 경고만 남긴다.
    """
    rel = failed_relpath(speaker_id, batch_id, utt_id)
    src = tmp_dir(root, speaker_id, batch_id, token) / f"{int(utt_id)}.rejected.flac"
    dst = Path(storage_root) / rel
    try:
        _refuse_links(Path(storage_root), rel)
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.replace(src, dst)
    except OSError as e:
        raise StorageError(f"보관 이동 실패 {src} -> {dst}: {e}") from e
    return rel


def remove_failed(storage_root: str | Path, rel: str) -> bool:
    """보관 파일 하나를 지운다(없으면 False — 이미 없음). 폴더는 지우지 않는다(같은 배치의 다른 파일과 겹쳐 만드는 쪽과 경합하지 않게). Raises: StorageError(형식 위반·링크·OSError)."""
    p = failed_abspath(storage_root, rel)
    try:
        p.unlink()
    except FileNotFoundError:
        return False
    except OSError as e:
        raise StorageError(f"보관 파일 삭제 실패 {p}: {e}") from e
    return True


def audio_root(storage_root: str | Path, audio_subdir: str = "") -> Path:
    """합성 파일을 쓰는 루트 = storage_root[/audio_subdir]. 이 아래에 <speaker>/<batch>/ 가 놓인다."""
    return Path(storage_root) / audio_subdir if audio_subdir else Path(storage_root)


def batch_dir(root: Path, speaker_id: str, batch_id: int) -> Path:
    """root/speaker/batch."""
    return Path(root) / check_speaker_id(speaker_id) / str(int(batch_id))


def tmp_dir(root: Path, speaker_id: str, batch_id: int, token: str) -> Path:
    """root/speaker/batch/.tmp-{token}."""
    return batch_dir(root, speaker_id, batch_id) / f"{TMP_PREFIX}{token}"


def write_tmp(root: Path, speaker_id: str, batch_id: int, token: str, utt_id: int,
              audio: np.ndarray, sr: int) -> int:
    """tmp 에 {utt_id}.flac 을 쓴다(fsync). byte 크기 반환. Raises: StorageError(OSError)."""
    p = tmp_dir(root, speaker_id, batch_id, token) / f"{int(utt_id)}.flac"
    try:
        return write_flac(p, audio, sr)
    except OSError as e:
        raise StorageError(f"tmp 쓰기 실패 {p}: {e}") from e


def finalize_batch(root: Path, speaker_id: str, batch_id: int, token: str, utt_ids: list[int],
                   remove_ids: list[int] | None = None) -> int:
    """tmp 의 {utt_id}.flac 을 최종 경로로 os.replace 하고 tmp 를 지운다. 총 byte 반환.

    - tmp 에 없는 utt_id 는 건너뛴다. 최종 경로에 이미 있으면 덮어쓴다(재합성).
    - byte 합은 **최종 경로 파일 크기**로 센다 → 같은 배치의 재확정(확정 재시도)에도 값이 같다(멱등).
    - remove_ids: 이번 시도에서 실패한 발화의 옛 최종 파일(이전 시도 잔재)을 지운다 — DB 와 파일 집합 일치.
    Raises: StorageError(EXDEV·기타 OSError).
    """
    bdir = batch_dir(root, speaker_id, batch_id)
    tdir = tmp_dir(root, speaker_id, batch_id, token)
    total = 0
    try:
        for uid in utt_ids:
            src = tdir / f"{int(uid)}.flac"
            dst = bdir / f"{int(uid)}.flac"
            if src.exists():
                os.replace(src, dst)
            if dst.exists():
                total += dst.stat().st_size
        for uid in remove_ids or ():
            try:
                (bdir / f"{int(uid)}.flac").unlink()
            except FileNotFoundError:
                pass
    except OSError as e:
        if e.errno == errno.EXDEV:
            raise StorageError(f"tmp 와 최종 경로가 다른 파일시스템: {e}") from e
        raise StorageError(f"finalize 실패 {bdir}: {e}") from e
    cleanup_tmp(root, speaker_id, batch_id, token)
    return total


def cleanup_tmp(root: Path, speaker_id: str, batch_id: int, token: str) -> None:
    """tmp 디렉토리 삭제(없으면 무시)."""
    shutil.rmtree(tmp_dir(root, speaker_id, batch_id, token), ignore_errors=True)


def janitor(root: Path, live_tokens: set[str], older_than_sec: int, dry_run: bool = True) -> list[Path]:
    """`.tmp-*` 중 token 이 live 가 아니고 mtime 이 older_than 보다 오래된 것. 기본 dry-run(원본 무접촉)."""
    now = time.time()
    victims: list[Path] = []
    for p in Path(root).glob(f"*/*/{TMP_PREFIX}*"):
        token = p.name[len(TMP_PREFIX):]
        if token in live_tokens:
            continue
        try:
            age = now - p.stat().st_mtime
        except FileNotFoundError:
            continue
        if age < older_than_sec:
            continue
        victims.append(p)
        if not dry_run:
            shutil.rmtree(p, ignore_errors=True)
    return victims
