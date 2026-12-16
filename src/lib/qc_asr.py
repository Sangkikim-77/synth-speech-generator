"""받아쓰기 어댑터 계약 + 로더 + 시험용 가짜 (LLD §12-3). 평가 도구(`scripts/qc_eval.py`)는 이 계약만 안다.

§12-1 의 `AsrAdapter`(`qc_worker` 용 — 보류)와 다른 계약이다: 여기서는 **파일 경로**를 받는다(어댑터가 길이 나누기·재표본·앞 N초 자르기를 스스로 한다 — 선례 asr_gpu.py·asr_cpu.py 와 같다).
어댑터는 `tts.adapter` 처럼 dotted path 로 고른다(`--asr-adapter lib.qc_whisper_cpu.WhisperCpuAdapter --asr-option threads=8`).
**계약**: `transcribe` 는 입력 순서·길이를 그대로 지킨 결과 목록을 돌려준다. 한 건의 실패(파일 없음·손상)는 예외가 아니라 그 결과의 `err` 로 알린다 — 한 건 때문에 묶음 전체가 버려지지 않는다.
어댑터는 **목표 문장을 받지 않는다**(받아쓰기가 목표에 끌리면 측정이 아니라 복사가 된다).
"""

from __future__ import annotations

import hashlib
import importlib
import json
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from lib.errors import ConfigError


@dataclass(frozen=True)
class AsrJob:
    """받아쓰기 한 건 입력. key = str(utt_id)."""

    key: str
    path: Path
    dur: float | None = None   # 알려진 길이(초) — 길이순 묶음용 힌트. 모르면 None


@dataclass(frozen=True)
class AsrResult:
    """받아쓰기 한 건 결과. 실패하면 text='' 이고 err 에 사유."""

    key: str
    text: str
    n_tok: int | None = None
    n_sec: float | None = None
    err: str | None = None


class AsrAdapter(ABC):
    """받아쓰기 어댑터. `name`·`version` 은 qc_runs.design 과 eval_version 의 근거가 된다(바뀌면 다른 측정기)."""

    name: ClassVar[str] = "asr"
    version: ClassVar[str] = "0"
    PERF_KEYS: ClassVar[frozenset[str]] = frozenset()   # info() 키 중 **측정 값을 바꾸지 않는** 성능 옵션(스레드·배치 크기 등) — 측정기 동일성(identity)에서 뺀다

    def load(self) -> None:  # noqa: B027
        """모델 적재(무거운 import 는 여기서 — 모듈 import 만으로는 torch 가 필요 없어야 한다)."""

    @abstractmethod
    def transcribe(self, jobs: Sequence[AsrJob]) -> list[AsrResult]:
        """jobs 와 같은 순서·길이로 결과를 낸다. 한 건의 실패는 AsrResult.err 로."""

    def close(self) -> None:  # noqa: B027
        """자원 해제(기본 없음)."""

    def info(self) -> dict[str, Any]:
        """qc_runs.design 에 기록할 어댑터 설명(이름·판 + 어댑터 고유 옵션 — 모델·dtype·head_sec 등 **측정 의미를 정하는 값을 전부** 싣는다)."""
        return {"name": self.name, "version": self.version}

    def identity(self) -> dict[str, Any]:
        """**측정기 동일성** — info() 에서 PERF_KEYS(성능 옵션)를 뺀 것. 한 라운드는 첫 측정이 쌓일 때 이 값을 고정하고, 다른 identity 의 어댑터로 잇기를 거부한다(QE1-03).
        GPU 어댑터는 dtype·모델·장치 같은 의미 옵션을 info() 에 싣고 성능 옵션만 PERF_KEYS 에 둔다."""
        return {k: v for k, v in self.info().items() if k not in self.PERF_KEYS}


class FakeAsrAdapter(AsrAdapter):
    """시험용 가짜 — 소리를 읽지 않고 `script`(JSON: {"<utt_id>": "받아쓰기 문장" | {"text":…, "n_tok":…, "err":…}})대로 답한다.

    script 에 없는 키는 `default` 문자열(기본 '' = 빈 받아쓰기)이다. `missing_files` 가 True 면 경로가 실제로 없을 때 err 를 낸다(파일 읽기 실패 경로 시험).
    """

    name = "fake"
    version = "1"

    def __init__(self, script: str | dict[str, Any] | None = None, default: str = "", missing_files: bool | str = False) -> None:
        """script: JSON 파일 경로 또는 dict. 문자열 옵션(--asr-option)은 그대로 받는다."""
        if isinstance(script, str):
            script = json.loads(Path(script).read_text(encoding="utf-8"))
        self.script: dict[str, Any] = dict(script or {})
        self.default = default
        self.missing_files = missing_files is True or str(missing_files).lower() in ("1", "true", "yes")
        self.calls: list[list[str]] = []   # 시험용 — 호출마다 받은 key 목록
        self._script_sha = hashlib.sha256(json.dumps(self.script, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]

    def info(self) -> dict[str, Any]:
        """이름·판 + 답을 정하는 옵션(script 내용의 해시·default·missing_files) — 옵션이 다르면 다른 측정기다."""
        return {"name": self.name, "version": self.version, "script_sha": self._script_sha, "default": self.default, "missing_files": self.missing_files}

    def transcribe(self, jobs: Sequence[AsrJob]) -> list[AsrResult]:
        """script 대로 답한다(순서·길이 보존)."""
        self.calls.append([j.key for j in jobs])
        out: list[AsrResult] = []
        for j in jobs:
            if self.missing_files and not Path(j.path).is_file():
                out.append(AsrResult(j.key, "", None, None, f"FileNotFoundError: {j.path}"))
                continue
            v = self.script.get(j.key, self.default)
            if isinstance(v, dict):
                out.append(AsrResult(j.key, str(v.get("text", "")), v.get("n_tok"), v.get("n_sec"), v.get("err")))
            else:
                out.append(AsrResult(j.key, str(v), len(str(v)) // 2 + 1, None, None))
        return out


def load_adapter(spec: str, options: dict[str, str] | None = None) -> AsrAdapter:
    """`pkg.module.ClassName` 으로 어댑터를 만든다(옵션은 문자열 그대로 생성자 키워드로). load() 는 부르지 않는다.

    Raises: ConfigError(형식 위반·import 실패·클래스 없음·AsrAdapter 가 아님·옵션이 생성자에 안 맞음).
    """
    mod_name, _, cls_name = (spec or "").rpartition(".")
    if not mod_name or not cls_name:
        raise ConfigError("--asr-adapter", f"'pkg.module.Class' 형식이어야 한다(받음: {spec!r})")
    try:
        cls = getattr(importlib.import_module(mod_name), cls_name)
    except (ImportError, AttributeError) as e:
        raise ConfigError("--asr-adapter", f"{spec} 를 불러올 수 없다: {e}") from e
    if not (isinstance(cls, type) and issubclass(cls, AsrAdapter)):
        raise ConfigError("--asr-adapter", f"{spec} 는 AsrAdapter 가 아니다")
    try:
        return cls(**(options or {}))
    except TypeError as e:
        raise ConfigError("--asr-option", f"{spec} 생성자에 맞지 않는 옵션: {e}") from e


def parse_options(pairs: Sequence[str] | None) -> dict[str, str]:
    """`k=v` 목록 → dict. Raises: ConfigError(= 없음·빈 키·중복 키)."""
    out: dict[str, str] = {}
    for p in pairs or ():
        k, eq, v = p.partition("=")
        if not eq or not k.strip():
            raise ConfigError("--asr-option", f"'키=값' 형식이어야 한다(받음: {p!r})")
        if k in out:
            raise ConfigError("--asr-option", f"키 중복: {k}")
        out[k.strip()] = v
    return out
