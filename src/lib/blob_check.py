"""참조 음성 BLOB 의 sha256 검증 — 작업자(`repo.get_speaker_ref_audio`)와 모니터(`monitor_queries.ref_audio_of`)가 같은 규칙을 쓴다.

numpy 등 무거운 의존이 없다(모니터 이미지는 hashlib·pymysql 만 있다) — 그래서 repo 가 아니라 이 모듈에 둔다.
"""

from __future__ import annotations

import hashlib

from lib.errors import SpeakerAudioError


def verified_ref_audio(speaker_id: str, blob: bytes | bytearray | memoryview | None, expected_sha256: str | None) -> tuple[bytes, str]:
    """BLOB 이 비어 있지 않고 sha256 이 저장값과 같음을 확인해 (바이트, 실제 sha256) 을 돌려준다.

    Raises: SpeakerAudioError(BLOB 이 비었거나 sha256 불일치 = 손상).
    """
    data = bytes(blob or b"")
    if not data:
        raise SpeakerAudioError(f"화자 {speaker_id}: 참조 음성 BLOB 이 비었다")
    got = hashlib.sha256(data).hexdigest()
    if got != expected_sha256:
        raise SpeakerAudioError(f"화자 {speaker_id}: 참조 음성 sha256 불일치(저장 {expected_sha256} != 실제 {got}) — 손상")
    return data, got
