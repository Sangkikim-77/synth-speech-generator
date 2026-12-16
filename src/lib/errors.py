"""예외 계층 (LLD §15)."""

from __future__ import annotations


class SynthGenError(Exception):
    """프로젝트 예외의 최상위."""


class ConfigError(SynthGenError):
    """설정 오류. 어느 필드가 왜 틀렸는지를 담는다."""

    def __init__(self, field: str, reason: str) -> None:
        """field: 점 표기 경로(예: planner.length_bins), reason: 사람이 읽는 사유."""
        super().__init__(f"{field}: {reason}")
        self.field = field
        self.reason = reason


class DBUnavailable(SynthGenError):
    """DB 연결 불가(재시도 한도 초과)."""


class SchemaError(SynthGenError):
    """스키마 적용·이행 불가(예: 행이 있는 표에 NOT NULL 열을 더해야 한다)."""


class DuplicateSpeakerText(SynthGenError):
    """같은 (화자, text_id) 를 두 번 배정하려 했다(R17 ① 위반) — DB 유일 제약이 막았다. 배치 삽입은 통째로 롤백됐다."""

    def __init__(self, speaker_id: str, detail: str = "") -> None:
        """speaker_id: 중복이 난 화자."""
        super().__init__(f"(화자, text_id) 중복: {speaker_id} {detail}".strip())
        self.speaker_id = speaker_id


class RetryStateChanged(SynthGenError):
    """재시도 배치를 만드는 사이 원래 실패 행의 상태가 `requested` 가 아니게 됐다(다른 경로가 먼저 닫음) — 삽입 전체가 롤백됐고 다음 tick 에 다시 읽는다."""


class SpeakerAudioError(SynthGenError, ValueError):
    """화자 참조 음성(DB BLOB) 문제 — 없음·sha256 불일치(손상). ValueError 이기도 해서 작업자의 프롬프트 실패 경로가 잡는다."""


class LeaseLost(SynthGenError):
    """배치 점유권을 잃었다(회수당함)."""

    def __init__(self, batch_id: int) -> None:
        """batch_id: 점유를 잃은 배치."""
        super().__init__(f"lease lost: batch {batch_id}")
        self.batch_id = batch_id


class StorageError(SynthGenError):
    """저장소 오류(EXDEV 등)."""


class TTSLoadError(SynthGenError):
    """TTS 모델·서버 기동 실패."""


class TTSError(SynthGenError):
    """TTS 호출 전체 실패."""


class TTSOutOfMemory(TTSError):
    """CUDA OOM — 호출부가 서브배치를 나눠 재시도한다."""


class TextParseWarning(Warning):
    """텍스트 입력의 잘못된 줄(건너뛰고 카운트)."""
