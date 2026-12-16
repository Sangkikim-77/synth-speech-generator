"""위생 검사 — KPI-SW-07(tts_model 하드코딩 금지)."""

from __future__ import annotations

import re

from tests.conftest import PROJECT, config_dict


def test_no_hardcoded_tts_model():
    """KPI-SW-07: src/ 의 비테스트 코드에 config 의 tts_model·model_id 값(치환 전후) 리터럴이 없다."""
    tts = config_dict()["tts"]
    values = {tts["tts_model"], tts["backend_options"]["sglang_omni"]["model_id"]}
    for size in ("0.6B", "1.7B"):
        values |= {v.replace("{model_size}", size) for v in list(values)}
    pattern = re.compile("|".join(re.escape(v) for v in values), re.IGNORECASE)
    offenders = []
    for py in (PROJECT / "src").rglob("*.py"):
        rel = py.relative_to(PROJECT / "src").as_posix()
        if rel.startswith(("tests/", "temp/")):
            continue
        if pattern.search(py.read_text(encoding="utf-8")):
            offenders.append(rel)
    assert offenders == []


def test_env_example_uses_mysql_container_port():
    kv = dict(ln.split("=", 1) for ln in (PROJECT / ".env.example").read_text(encoding="utf-8").splitlines()
              if "=" in ln and not ln.lstrip().startswith("#"))
    assert kv["DB_RO_PORT"] == kv["DB_PORT"] == "3306"
