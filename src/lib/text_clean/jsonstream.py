"""큰 JSON 배열 파일을 레코드 단위로 스트리밍한다(표준 라이브러리만 — 순수 함수, 메모리는 청크+레코드 하나 분량)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

_WS = " \t\r\n"


def iter_json_array(path: str | Path, chunk_bytes: int = 16 << 20) -> Iterator[tuple[int, dict]]:
    """`[ {...}, {...}, ... ]` 형 JSON 파일에서 (레코드 번호 0-base, 레코드) 를 차례로 낸다.

    파일 전체를 올리지 않고 청크를 읽어 `raw_decode` 로 한 레코드씩 푼다. 최상위가 배열이 아니면 ValueError.
    """
    dec = json.JSONDecoder()
    buf = ""
    pos = 0
    idx = 0
    started = False
    eof = False
    with open(path, encoding="utf-8") as f:
        while True:
            if not started:
                while pos < len(buf) and buf[pos] in _WS:
                    pos += 1
                if pos < len(buf):
                    if buf[pos] != "[":
                        raise ValueError(f"JSON 최상위가 배열이 아님: {path}")
                    pos += 1
                    started = True
                    continue
            else:
                while pos < len(buf) and (buf[pos] in _WS or buf[pos] == ","):
                    pos += 1
                if pos < len(buf) and buf[pos] == "]":
                    return
                if pos < len(buf):
                    try:
                        obj, end = dec.raw_decode(buf, pos)
                    except json.JSONDecodeError:
                        if eof:
                            raise
                    else:
                        yield idx, obj
                        idx += 1
                        pos = end
                        continue
            if eof:
                return
            more = f.read(chunk_bytes)
            if not more:
                eof = True
                continue
            buf = buf[pos:] + more
            pos = 0
