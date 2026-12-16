"""DPM 텍스트 정제 — pyarrow 가 필요한 부분(Arrow IPC stream 읽기)과 채굴 사전. textclean 이미지에서만 돈다(dev 이미지는 건너뜀)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pa = pytest.importorskip("pyarrow")

from lib.text_clean.config import CleanConfig  # noqa: E402
from lib.text_clean.inputs import SOURCES, InputUnit, discover, iter_docs  # noqa: E402
from lib.text_clean.mine import mine_from_arrow, mine_pairs, plausible, vote  # noqa: E402
from lib.text_clean.runner import RunOptions, run  # noqa: E402

GEN = "dpm_upstage_pretrain-ko-general"
DOM = "dpm_upstage_pretrain-ko-domain"


def write_arrow(path: Path, rows: list[tuple[str, str, str]]) -> None:
    """HF datasets 와 같은 Arrow IPC stream(열 id·name·text)을 쓴다. 배치 둘로 나눠 배치 경계도 시험."""
    schema = pa.schema([("id", pa.string()), ("name", pa.string()), ("text", pa.string())])
    path.parent.mkdir(parents=True, exist_ok=True)
    half = max(1, len(rows) // 2)
    with pa.OSFile(str(path), "wb") as sink, pa.ipc.new_stream(sink, schema) as w:
        for chunk in (rows[:half], rows[half:]):
            if chunk:
                w.write_batch(pa.record_batch([[r[0] for r in chunk], [r[1] for r in chunk], [r[2] for r in chunk]], schema=schema))


FRUITS = ["사과", "포도", "딸기", "복숭아", "수박"]


def doc_text(tag: str) -> str:
    return (f"{tag} 문서의 제목\n\n"
            + " ".join(f"{tag}의 {i + 1}호 문장은 한국어로 충분히 길게 쓰여 있고 내용은 서로 다릅니다." for i in range(8))
            + f"\n\n끝으로 {tag} 문서의 마지막 문단은 이렇게 한 문장으로 마무리합니다.")


def make_root(tmp: Path) -> Path:
    root = tmp / "dpm"
    for sid, name in ((GEN, "general"), (DOM, "domain")):
        d = root / "dataset_71898" / SOURCES[sid][2]
        for f in range(2):
            write_arrow(d / f"data-0000{f}-of-00002.arrow", [(f"{name}-{f}-{i}", f"upstage-{name}", doc_text(f"{FRUITS[i]}{'가나'[f]}{'일' if sid == GEN else '이'}")) for i in range(5)])
    return root


def test_iter_docs_reads_arrow_with_ids_origin_and_limit(tmp_path):
    """Arrow 읽기: id 열이 doc_id, origin 에 파일·행 번호, limit 은 행 수."""
    root = make_root(tmp_path)
    unit = discover(str(root), [GEN])[0]
    docs = list(iter_docs(unit, CleanConfig()))
    assert len(docs) == 5 and docs[0].doc_id == "general-0-0"
    assert docs[3].origin == f"71898/한국어-일반/{Path(unit.path).name}#row=3"
    assert len(list(iter_docs(unit, CleanConfig(), limit=2))) == 2


def test_empty_text_rows_are_skipped_but_row_numbers_still_count(tmp_path):
    """빈 text 행은 건너뛰되 행 번호는 센다(origin 이 원본 행과 맞는다)."""
    p = tmp_path / "x.arrow"
    write_arrow(p, [("a", "n", ""), ("b", "n", "두 번째 행의 본문입니다."), ("c", "n", "   ")])
    u = InputUnit(0, GEN, "arrow", str(p), "71898/x.arrow")
    docs = list(iter_docs(u, CleanConfig()))
    assert [(d.doc_id, d.origin) for d in docs] == [("b", "71898/x.arrow#row=1")]


def test_arrow_pipeline_end_to_end_two_sources_parallel(tmp_path):
    """Arrow 입력 2 소스 × 2 파일을 병렬로 돌려 text_id 유일·필드·재실행 안전을 확인한다."""
    root = make_root(tmp_path)
    out = tmp_path / "out"
    o = RunOptions(root=str(root), sources=[GEN, DOM], out_dir=str(out), cfg=CleanConfig(shard_lines=6), jobs=2, dict_files=["en_translit_seed.tsv"])
    s = run(o, log=lambda m: None)
    ids = []
    for sid in (GEN, DOM):
        for p in sorted((out / sid).glob("part-*.jsonl")):
            for ln in p.read_text(encoding="utf-8").splitlines():
                r = json.loads(ln)
                ids.append(r["text_id"])
                assert r["source_id"] == r["type"] == sid and r["origin"].startswith("71898/")
        st = json.loads((out / sid / "stats.json").read_text(encoding="utf-8"))
        assert st["input_files"] == 2 and st["docs_in"] == 10 and st["text_id_dups"] == 0
        assert st["sentences_in"] + st["long_split_extra_pieces"] == st["excluded_total"] + st["sentences_in_bundles"]
    assert len(ids) == len(set(ids)) > 10
    first = {str(p): p.read_bytes() for p in out.rglob("part-*") if p.is_file()}
    s2 = run(o, log=lambda m: None)
    assert all(u.get("skipped") for u in s2["phases"]["emit"]["units"])
    assert {str(p): p.read_bytes() for p in out.rglob("part-*") if p.is_file()} == first
    assert s["reports"][GEN]["bundles"] > 0


def test_title_removed_in_arrow_docs(tmp_path):
    """문서 첫 줄 제목(끝맺음 없는 짧은 줄)은 어떤 묶음에도 없다."""
    root = make_root(tmp_path)
    out = tmp_path / "out"
    run(RunOptions(root=str(root), sources=[GEN], out_dir=str(out), dict_files=["en_translit_seed.tsv"]), log=lambda m: None)
    text = " ".join(json.loads(ln)["text"] for p in (out / GEN).glob("part-*.jsonl") for ln in p.read_text(encoding="utf-8").splitlines())
    assert "문서의 제목" not in text and "마지막 문단" in text


# ------------------------------------------------------------------ 채굴 사전
@pytest.mark.parametrize("ko,en,ok", [
    ("클라우드", "cloud", True), ("프로비저닝", "provisioning", True), ("마이크로소프트", "Microsoft", True),
    ("뫁", "mot", False), ("돞", "dop", False), ("굳", "good", False), ("수랕", "surat", False),    # 외래어 표기에 없는 받침(ㅌ ㅍ ㄷ ㅋ …)
    ("교육", "education", False), ("동적", "dynamic", False),    # 번역어 — 자음 골격 비율이 0.75 라 기준(0.8)에 못 미친다
 ("컴퓨터", "computer", True), ("사과", "apple", False), ("인공지능", "intelligence", False),
])
def test_plausible_transliteration(ko, en, ok):
    """자음 골격이 비슷하면 음차, 번역어는 아님."""
    assert plausible(ko, en) is ok


def test_mine_pairs_skip_acronym_like_english():
    """영어 낱말 안에 대문자가 더 있으면(AuNPs) 약어라 음차 쌍으로 세지 않는다 — 번역어(나노입자)가 자음 골격만 같다."""
    assert not mine_pairs(["금 나노입자(AuNPs)가 쓰였다. 나노입자(AuNPs)와 비교했다."])
    assert not mine_pairs(["AuNPs(나노입자)를 썼다."])
    assert mine_pairs(["클라우드(cloud)를 썼다. 클라우드(cloud)와 비교했다."])


def test_mine_pairs_and_vote_and_write(tmp_path):
    """병기 두 방향에서 쌍을 세고 표결해 TSV 로 쓴다(번역어·약어는 제외)."""
    texts = ["클라우드(cloud) 서비스와 클라우드(Cloud)를 쓴다. cloud(클라우드) 도 있다. 교육(education) 은 번역이다. 인공지능(AI) 이다."] * 3
    cnt = mine_pairs(texts)
    rows = vote(cnt, 3, 0.6)
    assert ("cloud", "클라우드", 9) in rows
    assert all(r[0] != "education" and r[0] != "ai" for r in rows)
    p = tmp_path / "root" / "x.arrow"
    write_arrow(p, [("a", "n", t) for t in texts])
    out = tmp_path / "mined.tsv"
    n = mine_from_arrow([str(p)], str(out), 100, 3, 0.6)
    assert n == 1 and "cloud\t클라우드\t9" in out.read_text(encoding="utf-8")
