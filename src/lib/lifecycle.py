"""그레이스풀 셧다운·heartbeat (LLD §6-6, R9).

핸들러는 플래그만 세운다. DB·파일 작업은 메인 루프가 서브배치 경계에서 한다.
"""

from __future__ import annotations

import logging
import signal
import threading
from collections.abc import Callable

log = logging.getLogger(__name__)


class GracefulStop:
    """SIGTERM·SIGINT 1회: stop_event.set(), reason 기록. 2회째: hard_event.set()."""

    def __init__(self) -> None:
        """이벤트 두 개와 종료 사유."""
        self.stop_event = threading.Event()
        self.hard_event = threading.Event()
        self.reason: str | None = None
        self._prev: dict[int, object] = {}

    def trigger(self, reason: str) -> None:
        """신호 없이 정지 요청(테스트·내부 오류 경로)."""
        if self.stop_event.is_set():
            self.hard_event.set()
            return
        self.reason = reason
        self.stop_event.set()

    def _handler(self, signum: int, _frame: object) -> None:
        name = {signal.SIGTERM: "sigterm", signal.SIGINT: "sigint"}.get(signum, f"signal{signum}")
        log.warning("%s 수신 — %s", name, "즉시 정지(hard)" if self.stop_event.is_set() else "신규 작업 중단")
        self.trigger(name)

    def install(self) -> None:
        """SIGTERM·SIGINT 핸들러 설치(메인 쓰레드에서 호출)."""
        for s in (signal.SIGTERM, signal.SIGINT):
            self._prev[s] = signal.signal(s, self._handler)

    def uninstall(self) -> None:
        """이전 핸들러 복원."""
        for s, h in self._prev.items():
            signal.signal(s, h)  # type: ignore[arg-type]
        self._prev.clear()


class Heartbeat:
    """daemon 쓰레드. interval 마다 beat() 호출. 실패는 로그만 남기고 계속한다."""

    def __init__(self, beat: Callable[[], None], interval_sec: float) -> None:
        """beat: 예) lambda: repo.worker_heartbeat(db, worker_id)."""
        self._beat = beat
        self.interval = float(interval_sec)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.failures = 0
        self.beats = 0

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                self._beat()
                self.beats += 1
            except Exception as e:  # noqa: BLE001 - 타이머가 멈추면 살아 있는 작업자가 dead 로 보인다
                self.failures += 1
                log.warning("heartbeat 실패(%d): %s", self.failures, e)

    def start(self) -> None:
        """쓰레드 시작."""
        self._thread = threading.Thread(target=self._run, name="heartbeat", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """쓰레드 정지(최대 interval 대기 없이 즉시 깨운다)."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
