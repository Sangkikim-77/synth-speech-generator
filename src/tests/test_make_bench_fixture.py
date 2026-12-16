"""scripts.make_bench_fixture — 시험 합성 형식 → 벤치 JSONL."""

from __future__ import annotations

import json

from scripts.make_bench_fixture import main


def test_convert_and_errors(tmp_path):
    """문장·화자 변환, 입력 없음은 종료 2."""
    (tmp_path / "s.txt").write_text("네, 알겠어요.\n\n오늘 날씨 좋다.\n", encoding="utf-8")
    (tmp_path / "spk.json").write_text(json.dumps([{"name": "a", "audio": "/x.flac", "text": "참조"}]), encoding="utf-8")
    out = tmp_path / "fx"
    assert main(["--sentences", str(tmp_path / "s.txt"), "--speakers-json", str(tmp_path / "spk.json"),
                 "--out", str(out)]) == 0
    texts = [json.loads(x) for x in (out / "texts.jsonl").read_text(encoding="utf-8").splitlines()]
    spk = [json.loads(x) for x in (out / "speakers.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [t["text_id"] for t in texts] == ["s0000", "s0001"] and texts[1]["text"] == "오늘 날씨 좋다."
    assert spk == [{"speaker_id": "a", "ref_audio": "/x.flac", "ref_text": "참조"}]
    assert main(["--sentences", str(tmp_path / "none.txt"), "--out", str(out)]) == 2
