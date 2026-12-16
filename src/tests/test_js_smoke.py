'모니터 화면 JS 시험(js_smoke)을 pytest 한 개로 돌린다'

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.dbkit import server_creds

JS_SMOKE = Path(__file__).resolve().parent / "js_smoke"
DUMP_API = JS_SMOKE / "dump_api.py"
HARNESS = JS_SMOKE / "harness.js"
DEFAULT_DUMP_DIR = Path("/app/output/monitor_js_check")     # dump_api.py 의 인자 없을 때 기본 출력 폴더 — 이 시험은 건드리지 않는다
DUMP_TIMEOUT_SEC = 600
NODE_TIMEOUT_SEC = 300


def _tail(text: str, n: int = 40) -> str:
    """진단용 — 출력의 마지막 n 줄."""
    return "\n".join((text or "").splitlines()[-n:])


def _dir_state(d: Path) -> tuple | None:
    """폴더 상태 지문(폴더 mtime + 파일별 이름·mtime·크기). 폴더가 없으면 None."""
    if not d.is_dir():
        return None
    return (d.stat().st_mtime_ns, sorted((p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in d.iterdir()))


def _node_or_fail() -> str:
    """node 실행 파일 경로. 없으면 실패(ALLOW_NO_NODE=1 일 때만 skip)."""
    node = shutil.which("node")
    if node:
        return node
    if os.environ.get("ALLOW_NO_NODE") == "1":
        pytest.skip("node 없음 — ALLOW_NO_NODE=1 이라 화면 JS 시험을 건너뛴다(로컬 개발 전용, 게이트·CI 금지)")
    pytest.fail("node 없음 — 화면 JS 시험을 돌릴 수 없어 실패한다(fail-closed). dev 이미지 synth-speech-dev:0.3 에서 실행하라."
                "node 없는 로컬 개발에서만 ALLOW_NO_NODE=1 로 건너뛸 수 있다(게이트·CI 는 설정하지 않는다).")


def test_monitor_page_js_smoke(tmp_path: Path) -> None:
    """덤프(dump_api.py) → node harness.js 가 종료 코드 0 이어야 한다. 출력은 tmp_path 에만 쓴다."""
    if server_creds() is None:
        pytest.skip("DB_TEST_* 없음 — 화면 JS 시험은 일회성 MySQL 이 필요하다(src/tests/run_with_mysql.sh)")
    node = _node_or_fail()
    out = tmp_path / "dump"          # 아직 없는 폴더 — 덤프가 여기에 생겨야 출력 폴더 인자를 따른 것이다
    default_before = _dir_state(DEFAULT_DUMP_DIR)

    dump = subprocess.run([sys.executable, str(DUMP_API), str(out)], capture_output=True, text=True,
                          timeout=DUMP_TIMEOUT_SEC, env=os.environ.copy())
    assert dump.returncode == 0, (f"dump_api.py 실패(종료 코드 {dump.returncode})\n"
                                  f"--- stdout ---\n{_tail(dump.stdout)}\n--- stderr ---\n{_tail(dump.stderr)}")
    missing = [n for n in ("page.html", "health.json") if not (out / n).is_file() or (out / n).stat().st_size == 0]
    assert not missing, (
        f"dump_api.py 가 출력 폴더 인자({out})에 쓰지 않았다(없음: {missing}) — 인자를 모르는 구버전이면 고정 경로 "
        f"{DEFAULT_DUMP_DIR} 에 썼을 것이다. 다른 실행과 덮어쓰므로 고정 경로로 물러서지 않는다.\n"
        f"--- stdout ---\n{_tail(dump.stdout)}")
    assert _dir_state(DEFAULT_DUMP_DIR) == default_before, (
        f"기본 출력 폴더 {DEFAULT_DUMP_DIR} 가 시험 중에 바뀌었다 — dump_api.py 가 지정 폴더 말고 기본 폴더에도 썼다. "
        "(같은 시각 다른 실행이 수동으로 dump_api.py 를 돌렸다면 이 시험과 무관하다 — 다시 돌려 재현되는지 본다.)")

    run = subprocess.run([node, str(HARNESS), str(out)], capture_output=True, text=True, timeout=NODE_TIMEOUT_SEC)
    not_ok = "\n".join(ln for ln in run.stdout.splitlines() if not ln.startswith("OK "))   # 진단만 — 판정은 종료 코드
    assert run.returncode == 0, (f"화면 JS 시험(harness.js) 실패 — 종료 코드 {run.returncode}\n"
                                 f"--- stdout(OK 줄 뺀 끝 40줄) ---\n{_tail(not_ok)}\n--- stderr ---\n{_tail(run.stderr)}")
