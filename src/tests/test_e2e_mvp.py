"""생산 MVP 종단 스모크(scripts.e2e_smoke)를 테스트로 실행 — planner → worker → DB 확정 전 과정."""

from __future__ import annotations

import json

import pytest

from scripts import e2e_smoke
from tests.dbkit import server_creds


def test_e2e_smoke_invariants(tmp_path):
    """실제 CLI 진입점 종단: 불변식 8종 통과, 임시 DB 삭제."""
    if server_creds() is None:
        pytest.skip("DB_TEST_HOST 미설정 — src/tests/run_with_mysql.sh 로 실행")
    assert e2e_smoke.main(["--out", str(tmp_path)]) == 0
    rep = json.loads(next(tmp_path.glob("*/report.json")).read_text(encoding="utf-8"))
    assert rep["ok"] and rep["db_dropped"] and rep["n_flac"] > 0
    assert all(v["ok"] for v in rep["invariants"].values())


def test_e2e_smoke_degraded_is_loud(tmp_path, monkeypatch, capsys):
    """DB 없음 → exit 3 + DEGRADED:L2 (조용한 통과 금지)."""
    monkeypatch.delenv("DB_TEST_HOST", raising=False)
    assert e2e_smoke.main(["--out", str(tmp_path)]) == 3
    assert "DEGRADED:L2" in capsys.readouterr().out
