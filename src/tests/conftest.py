"""공용 픽스처 — 저장소 config.yaml 을 기준으로 변형한 설정, 화자·텍스트 픽스처."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
import yaml

from lib.config import parse_config

PROJECT = Path(__file__).resolve().parents[2]
REPO_CONFIG = PROJECT / "config.yaml"


def config_dict() -> dict[str, Any]:
    """저장소 config.yaml 을 dict 로."""
    return yaml.safe_load(REPO_CONFIG.read_text(encoding="utf-8"))


def config_text(mutate=None) -> str:
    """config dict 를 mutate(d) 로 바꾼 YAML 원문."""
    d = config_dict()
    if mutate is not None:
        mutate(d)
    return yaml.safe_dump(d, allow_unicode=True, sort_keys=False)


@pytest.fixture
def app_cfg():
    """저장소 config.yaml 로 만든 AppConfig."""
    return parse_config(REPO_CONFIG.read_text(encoding="utf-8"))


def write_ref_audio(path: Path, sec: float = 1.0) -> Path:
    """24 kHz 사인파 참조 음성."""
    t = np.arange(int(sec * 24000)) / 24000
    sf.write(path, (0.1 * np.sin(2 * np.pi * 200 * t)).astype(np.float32), 24000, format="FLAC")
    return path


@pytest.fixture
def speakers_file(tmp_path: Path) -> Path:
    """화자 4명 JSONL(ref_text 포함)."""
    lines = []
    for i in range(4):
        audio = write_ref_audio(tmp_path / f"ref{i}.flac")
        lines.append(json.dumps({"speaker_id": f"spk{i}", "ref_audio": str(audio), "ref_text": f"참조 문장 {i} 입니다."},
                                ensure_ascii=False))
    p = tmp_path / "speakers.jsonl"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def make_text(n_hangul: int) -> str:
    """한글 음절 n 개 문장."""
    base = "가나다라마바사아자차카타파하"
    return "".join(base[i % len(base)] for i in range(n_hangul)) + "."


@pytest.fixture
def texts_file(tmp_path: Path) -> Path:
    """구간 0~4 에 고르게 걸리는 텍스트(6 음절/s 기준 길이) + 잘못된 줄 1개."""
    rows = []
    for b, n_syl in enumerate((6, 18, 45, 75, 105)):  # 1 s, 3 s, 7.5 s, 12.5 s, 17.5 s
        for j in range(4):
            rows.append(json.dumps({"text_id": f"b{b}_{j}", "text": make_text(n_syl + j), "type": None},
                                   ensure_ascii=False))
    rows.append("{not json")
    p = tmp_path / "texts.jsonl"
    p.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return p



# speaker_select 시험은 rapidfuzz 가 필요하다. 커밋 게이트(dev 이미지)에는 없으므로 import 불가일 때만 수집에서 제외한다
# (synth-speaker-select 이미지에서는 정상 수집). find_spec 은 모듈을 import 하지 않는다.
import importlib.util  # noqa: E402

from tests.dbkit import fresh_db, mdb, schema_db  # noqa: E402,F401

_NO_RAPIDFUZZ = importlib.util.find_spec("rapidfuzz") is None
collect_ignore_glob = ["test_speaker_select_*.py"] if _NO_RAPIDFUZZ else []


def pytest_report_header(config):
    if _NO_RAPIDFUZZ:
        return "speaker_select 시험 제외: rapidfuzz 없음(synth-speaker-select 이미지에서 실행)"
