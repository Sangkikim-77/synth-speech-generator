"""입력 단위(파일) 발견과 문서 읽기. pyarrow 는 Arrow 읽기 함수 안에서만 불러온다(순수 함수 시험이 pyarrow 없이 돌도록).

doc_id 규칙(text_id = `<source_id>:<doc_id>:<seg 3자리>`):
 - 71898(Arrow): doc_id = 행의 id 열
 - 71894 지식: `<query_id>-q`(question) · `<query_id>-a`(answer)
 - 71895 선호: `<query_id>-p`(prompt) · `<query_id>-c`(chosen_answer) [· `<query_id>-r`(rejected_answer, 옵션)]
 - 71896 에이전트: `<query_id>-t<messages 안 번호>` — user 와 도구 호출 없는 assistant 만. `<think>` 블록은 뺀다(옵션).
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from .config import CleanConfig
from .jsonstream import iter_json_array

log = logging.getLogger(__name__)

DPM_ROOT = os.getenv("DPM_ROOT", "/data/text")
_PRETRAIN = "3.개방데이터/1.데이터/비식별화완료_05.사전학습용_데이터/라벨링데이터/data"
_KNOW = "3.개방데이터/1.데이터/비식별화완료_01.지식_지능_데이터/라벨링데이터/annotation.json"
_PREF = "3.개방데이터/1.데이터/비식별화완료_02.사용자_선호_반영_데이터/라벨링데이터/annotation.json"
_AGENT = "3.개방데이터/1.데이터/비식별화완료_03.에이전트_행위_능력_데이터/라벨링데이터/annotation.json"

# source_id → (데이터셋 번호, 종류, 하위 경로). 순서 = 중복 제거 우선순위(앞 소스가 먼저 차지한다).
SOURCES: dict[str, tuple[str, str, str]] = {
    "dpm_upstage_pretrain-ko-general": ("71898", "arrow", f"{_PRETRAIN}/한국어-일반"),
    "dpm_upstage_pretrain-ko-domain": ("71898", "arrow", f"{_PRETRAIN}/한국어-도메인"),
    "dpm_upstage_pretrain-ko-synth": ("71898", "arrow", f"{_PRETRAIN}/한국어-합성"),
    "dpm_upstage_knowledge": ("71894", "knowledge", _KNOW),
    "dpm_upstage_preference": ("71895", "preference", _PREF),
    "dpm_upstage_agent": ("71896", "agent", _AGENT),
}


@dataclass(frozen=True)
class InputUnit:
    """처리 단위 = 파일 하나."""

    index: int          # 전체 순서(중복 제거 우선순위·결정적 재현)
    source_id: str
    kind: str           # arrow | knowledge | preference | agent
    path: str
    label: str          # origin 앞머리(`71898/한국어-일반/data-00000-of-00090.arrow`)

    @property
    def key(self) -> str:
        """작업 파일 이름(파일시스템 안전)."""
        return f"{self.index:04d}"


@dataclass(frozen=True)
class Doc:
    """문서 한 편(정제 대상 본문)."""

    doc_id: str
    text: str
    origin: str


def arrow_files(base: Path) -> list[Path]:
    '폴더에서 읽을 Arrow 파일 목록. 정본은 폴더의 state.json 의 _data_files 다.'
    st = base / "state.json"
    if st.exists():
        try:
            names = [d["filename"] for d in json.loads(st.read_text(encoding="utf-8"))["_data_files"]]
        except (ValueError, KeyError, TypeError) as e:
            raise ValueError(f"state.json 을 읽을 수 없음: {st} ({e})") from e
        files = [base / n for n in sorted(names)]
        missing = [f.name for f in files if not f.exists()]
        if missing:
            raise FileNotFoundError(f"state.json 에 있으나 없는 파일 {len(missing)}개: {missing[:3]} … ({base})")
        return files
    log.warning("state.json 없음 — %s 의 *.arrow 전부를 읽는다(사본이 섞여 있을 수 있음)", base)
    return sorted(base.glob("*.arrow"))


def discover(root: str, sources: list[str], max_files: int | None = None) -> list[InputUnit]:
    """소스 이름 목록 → 입력 단위 목록(소스 순서, 파일 이름순). 없는 소스·경로는 KeyError/FileNotFoundError."""
    units: list[InputUnit] = []
    for sid in sources:
        if sid not in SOURCES:
            raise KeyError(f"알 수 없는 소스: {sid} (가능: {', '.join(SOURCES)})")
        ds, kind, sub = SOURCES[sid]
        base = Path(root) / f"dataset_{ds}" / sub
        if kind == "arrow":
            files = arrow_files(base)
            if max_files:
                files = files[:max_files]
            if not files:
                raise FileNotFoundError(f"arrow 파일 없음: {base}")
            for f in files:
                units.append(InputUnit(len(units), sid, kind, str(f), f"{ds}/{base.name}/{f.name}"))
        else:
            if not base.exists():
                raise FileNotFoundError(str(base))
            units.append(InputUnit(len(units), sid, kind, str(base), f"{ds}/{base.name}"))
    return units


_THINK = re.compile(r"<think>.*?(?:</think>|\Z)", re.S)


def strip_think(content: str) -> str:
    """assistant 내용에서 `<think>…</think>`(닫힘이 없으면 끝까지) 추론 블록을 뺀다."""
    return _THINK.sub("", content).strip()


def json_docs(kind: str, i: int, rec: dict, label: str, cfg: CleanConfig) -> Iterator[Doc]:
    """JSON 레코드 하나에서 정제 대상 본문(칸/턴)을 꺼낸다. 칸 목록은 모듈 docstring 의 규칙."""
    qid = str(rec.get("query_id", f"idx{i}"))
    base = f"{label}#rec={i}"
    if kind == "knowledge":
        for suf, field in (("q", "question"), ("a", "answer")):
            v = rec.get(field)
            if isinstance(v, str) and v.strip():
                yield Doc(f"{qid}-{suf}", v, f"{base}/{field}")
    elif kind == "preference":
        v = rec.get("prompt")
        if isinstance(v, str) and v.strip():
            yield Doc(f"{qid}-p", v, f"{base}/prompt")
        mr = rec.get("model_responses") or {}
        fields = [("c", "chosen_answer")] + ([("r", "rejected_answer")] if cfg.include_rejected else [])
        for suf, field in fields:
            v = mr.get(field)
            if isinstance(v, str) and v.strip():
                yield Doc(f"{qid}-{suf}", v, f"{base}/model_responses.{field}")
    elif kind == "agent":
        for ti, m in enumerate(rec.get("messages") or []):
            role = m.get("role")
            if role == "user":
                v = m.get("content")
            elif role == "assistant" and not m.get("tool_calls"):
                v = m.get("content")
                if isinstance(v, str) and not cfg.include_think:
                    v = strip_think(v)
            else:
                continue
            if isinstance(v, str) and v.strip():
                yield Doc(f"{qid}-t{ti}", v, f"{base}/messages[{ti}]")
    else:
        raise ValueError(kind)


def iter_docs(unit: InputUnit, cfg: CleanConfig, limit: int | None = None) -> Iterator[Doc]:
    """입력 단위의 문서를 차례로 낸다. limit 은 Arrow 는 행 수, JSON 은 레코드 수(시험 실행용)."""
    if unit.kind == "arrow":
        yield from _iter_arrow(unit, limit)
        return
    for i, rec in iter_json_array(unit.path):
        if limit is not None and i >= limit:
            return
        yield from json_docs(unit.kind, i, rec, unit.label, cfg)


def _iter_arrow(unit: InputUnit, limit: int | None) -> Iterator[Doc]:
    import pyarrow as pa  # 지연 import — 순수 함수 시험은 pyarrow 없이 돈다

    row = 0
    with pa.memory_map(unit.path) as src:
        reader = pa.ipc.open_stream(src)
        for batch in reader:
            ids = batch.column("id").to_pylist()
            texts = batch.column("text").to_pylist()
            for did, t in zip(ids, texts, strict=False):
                if limit is not None and row >= limit:
                    return
                if isinstance(t, str) and t.strip():
                    yield Doc(str(did), t, f"{unit.label}#row={row}")
                row += 1
