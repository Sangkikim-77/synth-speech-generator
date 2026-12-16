"""`qc_eval run --overlap` 시험 도구 — spawn 작업 프로세스·`python -m scripts.qc_eval` 서브프로세스가 **이름으로 불러오는** 것만 둔다.

시험 모듈(test_*.py)을 거쳐 불러오면 tests 패키지의 conftest ↔ dbkit 순환 import 에 걸린다(pytest 밖에서는 풀리지 않는다) — 그래서 pytest·DB 시험 도구를 import 하지 않는다.
"""

from __future__ import annotations

import multiprocessing
import os
import signal
import time
from pathlib import Path
from typing import Any, ClassVar

from lib.qc_asr import AsrResult, FakeAsrAdapter


class Flaky(FakeAsrAdapter):
    """FakeAsrAdapter 와 identity 가 같은 가짜 — `at` 번째 transcribe 호출에서 mode 대로 사고를 낸다(badkey·raise·term·killworker·marker).

    killworker: sleep 초 기다린 뒤(앞 chunk 가 적재·핀까지 끝나게) 작업 프로세스를 SIGKILL. marker: 파일에 작업 프로세스 pid 를 쓰고 sleep 초 동안 잔다(그 사이 시험이 신호를 보낸다).
    옵션은 문자열(--asr-option)로 받는다. 사고 옵션은 PERF_KEYS 라 identity 에 안 들어간다 — 같은 run 을 FakeAsrAdapter 로 이어 돌릴 수 있다.
    """

    PERF_KEYS = frozenset({"mode", "at", "marker", "sleep"})

    def __init__(self, mode: str = "", at: int | str = 0, marker: str = "", sleep: float | str = 0.0, **kw: Any) -> None:
        """mode·at·marker·sleep 외 옵션은 FakeAsrAdapter 로."""
        super().__init__(**kw)
        self.mode, self.at, self.marker, self.sleep = mode, int(at), marker, float(sleep)
        self.n = 0

    def info(self) -> dict[str, Any]:
        """FakeAsrAdapter info + 사고 옵션(PERF_KEYS)."""
        return {**super().info(), "mode": self.mode, "at": self.at, "marker": self.marker, "sleep": self.sleep}

    def transcribe(self, jobs):  # noqa: ANN001, ANN201 — 어댑터 계약 그대로
        """at 번째 호출이면 사고, 아니면 FakeAsrAdapter 그대로."""
        self.n += 1
        if self.n == self.at:
            if self.mode == "badkey":
                return [AsrResult("x" + j.key, "가") for j in jobs]
            if self.mode == "raise":
                time.sleep(self.sleep)     # (기본 0) 앞 chunk 가 작업 쪽에서 돌기 시작할 틈
                raise RuntimeError("모델이 죽었다")
            if self.mode == "term":
                os.kill(os.getpid(), signal.SIGTERM)
                time.sleep(5)          # 처리기가 이 잠 안에서 Terminated 를 올린다
            if self.mode == "killworker":
                time.sleep(self.sleep)
                for p in multiprocessing.active_children():
                    os.kill(p.pid, signal.SIGKILL)
            if self.mode == "marker":
                Path(self.marker).write_text(" ".join(str(p.pid) for p in multiprocessing.active_children()), encoding="utf-8")
                time.sleep(self.sleep)
        return super().transcribe(jobs)


class PrefetchRec(FakeAsrAdapter):
    """prefetch·transcribe 호출 순서를 기록하는 가짜(같은 identity)."""

    LOG: ClassVar[list[tuple[str, tuple[str, ...]]]] = []

    def prefetch(self, jobs) -> None:  # noqa: ANN001
        """호출 기록만."""
        PrefetchRec.LOG.append(("P", tuple(j.key for j in jobs)))

    def transcribe(self, jobs):  # noqa: ANN001, ANN201
        """호출 기록 + FakeAsrAdapter."""
        PrefetchRec.LOG.append(("T", tuple(j.key for j in jobs)))
        return super().transcribe(jobs)


# ---------------------------------------------------------------- ChunkPipeline 단위 시험의 작업 함수(spawn 이 이름으로 넘긴다)


def init_noop(arg: Any) -> None:
    """빈 초기화."""
    return None


def init_fail(arg: Any) -> None:
    """초기화 실패."""
    raise RuntimeError("init 실패")


def slow_echo(x: Any) -> Any:
    """조금 자고 그대로."""
    time.sleep(0.05)
    return x


def fail_on_2(x: int) -> int:
    """2 면 ValueError."""
    if x == 2:
        raise ValueError("둘은 싫다")
    return x


def pid(_: Any) -> int:
    """작업 프로세스 pid."""
    return os.getpid()
