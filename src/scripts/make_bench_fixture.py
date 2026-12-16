"""벤치 입력 픽스처 변환 — 문장 txt + 화자 json(SGLang 시험 합성 형식) → 벤치용 JSONL 2개.

    python -m scripts.make_bench_fixture --sentences src/temp/sglang_trial/sentences.txt \
        --speakers-json src/temp/sglang_trial/speakers.json --out output/bench_fixture

입력은 읽기만 한다. 출력: <out>/texts.jsonl (A-02 형식), <out>/speakers.jsonl (LLD §9-1 형식).
정식 층화 표본(구간당 ≥ 200 문장, 화자 ≥ 4명)은 WBS 0-0 조달물 — 이것은 스모크용이다.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path


def convert(sentences: Path, speakers_json: Path, out: Path) -> tuple[int, int]:
    """변환 후 (문장 수, 화자 수) 반환. 화자 항목은 {name, audio, text} 를 요구한다."""
    out.mkdir(parents=True, exist_ok=True)
    lines = [s.strip() for s in sentences.read_text(encoding="utf-8").splitlines() if s.strip()]
    with (out / "texts.jsonl").open("w", encoding="utf-8") as f:
        for i, s in enumerate(lines):
            f.write(json.dumps({"text_id": f"s{i:04d}", "text": s, "type": None}, ensure_ascii=False) + "\n")
    spk = json.loads(speakers_json.read_text(encoding="utf-8"))
    with (out / "speakers.jsonl").open("w", encoding="utf-8") as f:
        for s in spk:
            row = {"speaker_id": s["name"], "ref_audio": s["audio"], "ref_text": s.get("text")}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(lines), len(spk)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI. 0 정상, 2 입력 파일 없음·형식 오류."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sentences", default="src/temp/sglang_trial/sentences.txt")
    ap.add_argument("--speakers-json", default="src/temp/sglang_trial/speakers.json")
    ap.add_argument("--out", default="output/bench_fixture")
    ap.add_argument("--demo", action="store_true", help="Generate an artificial reference for the fake backend")
    a = ap.parse_args(argv)
    if a.demo:
        import wave

        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        audio = out / "demo.wav"
        with wave.open(str(audio), "wb") as stream:
            stream.setparams((1, 2, 24000, 0, "NONE", "NONE"))
            stream.writeframes(bytes(48000))
        a.sentences = str(Path(__file__).parent / "data/trial_sentences.txt")
        a.speakers_json = str(out / "demo.json")
        Path(a.speakers_json).write_text(json.dumps([{"name": "demo", "audio": str(audio), "text": "예시"}]), encoding="utf-8")
    try:
        n_t, n_s = convert(Path(a.sentences), Path(a.speakers_json), Path(a.out))
    except (OSError, KeyError, ValueError) as e:
        print(f"[fixture] 오류: {e}", file=sys.stderr)
        return 2
    print(f"[fixture] 문장 {n_t} · 화자 {n_s} → {a.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
