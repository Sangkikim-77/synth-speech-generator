"""`qc_eval run --overlap` 의 chunk 파이프라인 — chunk 측정·적재를 **별도 프로세스 1개**에서 돌려 다음 chunk 의 GPU 받아쓰기와 겹친다 (LLD §12-3).

왜 프로세스인가: 측정(`lib.qc_metrics` 의 순수 파이썬 편집 거리)은 GIL 을 놓지 않는다 — 같은 프로세스의 스레드로 돌리면 GPU 를 먹이는 메인 스레드와 GIL 을 다툰다.
그래서 `spawn` 문맥의 ProcessPoolExecutor(작업 프로세스 1개)를 쓴다. fork 를 쓰지 않는 이유: 메인에는 CUDA·torch 스레드·읽기 스레드·DB 소켓(풀)이 있다 — 복제하면 위험하다.

**의미 불변**: 작업 프로세스가 하는 일은 직렬 경로의 chunk 한 바퀴(측정 → 적재 → 첫 chunk 면 측정기 핀)와 같은 함수·같은 순서다. 적재는 PK 멱등 upsert, 재개는 `measured_in_run` —
적재되지 않은 chunk 는 다음 실행이 다시 잰다(중복·누락 없음). 이 모듈은 그 순서를 지키는 장치만 둔다:
- **깊이 상한** `max_inflight`(기본 2): 적재 확인 전 chunk 가 이만큼 쌓이면 메인이 가장 오래된 것을 기다린다(GPU 결과가 메모리에 무한히 쌓이지 않는다).
- **순서·중단**: 결과는 제출 순서로만 거둔다. 한 chunk 가 실패하면 그 작업 프로세스는 뒤 chunk 를 **적재하지 않고** 건너뛴다(`skip`) — 앞 chunk 가 없는데 뒤 chunk 만 쌓여
  측정기 핀(첫 chunk 의 몫)이 빠지는 일을 막는다. 실패는 예외 객체가 아니라 `(종류, 문장)` 으로 돌려받는다(사용자 정의 예외가 프로세스 경계에서 안 풀리는 일을 피한다).
- **종료**: 정상이면 전부 거둔 뒤(flush) 닫고, 실패·신호면 시작 안 한 것은 취소하고 도는 것만 끝까지 기다려 닫는다(닫은 뒤에는 작업 프로세스의 쓰기가 없다 — 그 뒤에 라운드 상태를 적는다).
- **작업 프로세스 신호**: SIGINT·SIGTERM 은 무시한다(멈춤은 메인이 정한다). 메인이 죽으면(SIGKILL 등) 리눅스 PDEATHSIG 로 함께 죽는다 — 고아가 DB 연결을 쥐고 남지 않게(도는 트랜잭션은 롤백된다).
`sigterm_raises()` 는 메인에서 SIGTERM 을 `Terminated` 예외로 바꾼다(한 번만) — 호출자가 도는 chunk 를 마저 쌓고 끝낼 수 있게.
**spawn 의 전제**: 작업 프로세스는 부모의 `__main__` 을 다시 읽는다 — 부르는 프로그램의 최상위 코드는 `if __name__ == "__main__":` 뒤에 있어야 한다(운영 진입점 `python -m scripts.qc_eval` 은 그렇다.
가드 없는 스크립트에서 부르면 그 스크립트 본문이 작업 프로세스에서 한 번 더 돈다). 작업 함수·초기화 함수는 이름으로 불러올 수 있는 모듈 최상위 함수여야 한다. 코드는 작업 프로세스가 뜰 때(라운드 시작) 디스크에서 읽는다.
"""

from __future__ import annotations

import ctypes
import logging
import multiprocessing
import signal
import threading
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Executor, Future, ProcessPoolExecutor
from contextlib import contextmanager
from typing import Any

log = logging.getLogger(__name__)

MAX_INFLIGHT = 2          # 적재 확인 전 chunk 수 상한(GPU 에 있는 chunk 와 미리 읽는 chunk 는 따로 — 끊기면 다시 재는 양은 최대 이 수 + 2 chunk)
PR_SET_PDEATHSIG = 1      # linux/prctl.h

_FAILED: list[str] = []   # 작업 프로세스 안 — 앞 chunk 실패 사유(있으면 뒤 chunk 는 건너뛴다)


class ChunkFailed(Exception):
    """작업 프로세스에서 chunk 측정·적재가 실패했다(문장 = `<원래 예외 이름>: <내용>`)."""


class Terminated(BaseException):
    """메인이 SIGTERM 을 받았다(`sigterm_raises` 안에서 한 번). `Exception` 이 아니다 — 라운드를 failed 로 적는 `except Exception` 에 잡히지 않는다."""


# ---------------------------------------------------------------- 작업 프로세스 쪽


def _die_with_parent() -> None:
    """부모(메인)가 죽으면 이 프로세스도 SIGKILL 로 죽게 한다(리눅스 prctl — 안 되면 조용히 넘어간다: 컨테이너 종료가 남은 프로세스를 거둔다)."""
    try:
        ctypes.CDLL(None, use_errno=True).prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)
    except Exception:  # noqa: BLE001 — 리눅스가 아니거나 libc 를 못 찾음
        pass


def _init_worker(init_fn: Callable[[Any], None], init_arg: Any) -> None:
    """작업 프로세스(또는 시험용 스레드) 시작 — 실패 기록을 비우고, 프로세스의 주 스레드이면 신호를 무시·PDEATHSIG 를 건 뒤 init_fn(init_arg)."""
    _FAILED.clear()
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        _die_with_parent()
    init_fn(init_arg)


def _noop() -> tuple[str, Any]:
    """작업 프로세스를 미리 띄우는 빈 일(모델 적재와 겹치게)."""
    return "ok", None


def _call(fn: Callable[[Any], Any], payload: Any) -> tuple[str, Any]:
    """fn(payload) → ('ok', 값) · 실패하면 ('err', '<예외 이름>: <내용>') · 앞 chunk 가 실패한 뒤면 fn 을 부르지 않고 ('skip', 사유)."""
    if _FAILED:
        return "skip", f"앞 chunk 실패({_FAILED[0][:200]}) 뒤라 측정·적재하지 않았다"
    try:
        return "ok", fn(payload)
    except Exception as e:  # noqa: BLE001 — 예외 객체 대신 문장으로 돌려준다(모든 예외가 프로세스 경계에서 풀리지는 않는다)
        msg = f"{type(e).__name__}: {e}"
        _FAILED.append(msg)
        return "err", msg


# ---------------------------------------------------------------- 메인 쪽


def make_executor(init_fn: Callable[[Any], None], init_arg: Any) -> Executor:
    """작업 프로세스 1개짜리 spawn ProcessPoolExecutor(시험은 이 함수를 같은 프로세스 실행기로 바꿔 끼운다)."""
    return ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"), initializer=_init_worker, initargs=(init_fn, init_arg))


class ChunkPipeline:
    """chunk 를 순서대로 작업 프로세스에 넘기고 순서대로 거둔다. fn·init_fn 은 모듈 최상위 함수여야 한다(spawn 은 이름으로 넘긴다)."""

    def __init__(self, fn: Callable[[Any], Any], init_fn: Callable[[Any], None], init_arg: Any, max_inflight: int = MAX_INFLIGHT) -> None:
        """실행기를 만든다(작업 프로세스는 `warm()`·첫 `submit()` 때 뜬다). max_inflight < 1 이면 1."""
        self._fn = fn
        self._max = max(1, int(max_inflight))
        self._ex = make_executor(init_fn, init_arg)
        self._pending: deque[Future] = deque()
        self._closed = False
        self.max_seen = 0          # 시험·로그용 — 동시에 걸려 있던 chunk 수의 최댓값

    def warm(self) -> None:
        """작업 프로세스를 지금 띄운다(기다리지 않는다 — 메인의 모델 적재와 겹친다). 시작 실패는 첫 결과를 거둘 때 드러난다."""
        self._pending.append(self._ex.submit(_noop))

    @property
    def inflight(self) -> int:
        """아직 거두지 않은 일 수."""
        return len(self._pending)

    def _take(self) -> Any:
        """가장 오래된 일의 결과(막힌다). 실패·건너뜀이면 ChunkFailed. 작업 프로세스가 죽었으면 BrokenProcessPool 이 그대로 올라간다."""
        status, value = self._pending.popleft().result()
        if status != "ok":
            raise ChunkFailed(value)
        return value

    def submit(self, payload: Any) -> list[Any]:
        """payload 를 넘긴다. 걸린 일이 max_inflight 이상이면 오래된 것부터 거둬 자리를 만든다 — 그때 거둔 값 목록을 돌려준다(warm 의 None 은 빼고)."""
        if self._closed:
            raise RuntimeError("닫힌 파이프라인")
        out = []
        while len(self._pending) >= self._max:
            v = self._take()
            if v is not None:
                out.append(v)
        self._pending.append(self._ex.submit(_call, self._fn, payload))
        self.max_seen = max(self.max_seen, len(self._pending))
        return out

    def poll(self) -> list[Any]:
        """끝난 일을 앞에서부터(순서를 지켜) 거둔다 — 막히지 않는다."""
        out = []
        while self._pending and self._pending[0].done():
            v = self._take()
            if v is not None:
                out.append(v)
        return out

    def drain(self) -> list[Any]:
        """남은 일을 전부 순서대로 거둔다(flush — 막힌다)."""
        out = []
        while self._pending:
            v = self._take()
            if v is not None:
                out.append(v)
        return out

    def close(self, cancel: bool = True) -> None:
        """실행기를 닫고 작업 프로세스가 끝날 때까지 기다린다. cancel=True 면 아직 시작 안 한 일은 취소한다(이미 넘겨진 1건과 도는 1건은 끝까지 간다). 두 번 불러도 된다."""
        if self._closed:
            return
        self._closed = True
        self._ex.shutdown(wait=True, cancel_futures=cancel)


@contextmanager
def sigterm_raises() -> Iterator[None]:
    """이 블록 안에서 메인 스레드가 SIGTERM 을 받으면 `Terminated` 를 한 번 올린다(두 번째부터는 무시 — 정리 중에 끊기지 않게). 블록을 나가면 이전 처리기로 되돌린다.
    메인 스레드가 아니면 아무것도 바꾸지 않는다(signal 은 주 스레드에서만 건다)."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    fired: list[int] = []

    def handler(signum: int, frame: Any) -> None:
        if not fired:
            fired.append(signum)
            raise Terminated(signum)

    old = signal.signal(signal.SIGTERM, handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, old)
