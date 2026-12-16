"""승격 재현 도구(scripts/qc_reproduce.py) — 합성 입력에서 자기 일관성 + 선례 산출물이 있으면 발화 단위 재현(없으면 사유와 함께 skip)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from lib import qc_metrics as M
from scripts import qc_reproduce as R
from tests.conftest import PROJECT


def mk_inputs(tmp_path: Path, n_spk: int = 25, per: int = 6):
    """화자 25·발화 150 + 받아쓰기 조각(일부는 2조각, 하나는 조각 부족) 파일."""
    spk = {f"s{i:02d}": {"speaker_id": f"s{i:02d}", "ref_text": f"참조 {i} 끝말 {'가나다라마바사아자차카타파하'[i % 14]}입니다"} for i in range(n_spk)}
    sample, segs = [], []
    uid = 0
    for sid in spk:
        for k in range(per):
            uid += 1
            text = f"내일 아침에 회의가 있습니다 {k}번"
            sample.append({"utt_id": uid, "speaker_id": sid, "text": text, "pron": None})
            hyp = text if k < 4 else (text[:8] if k == 4 else "엉뚱한 말 " + text)
            if k == 5:    # 두 조각으로 쪼개진 받아쓰기
                half = len(hyp) // 2
                segs += [{"key": str(uid), "seg": 0, "nseg": 2, "text": hyp[:half], "n_tok": 10}, {"key": str(uid), "seg": 1, "nseg": 2, "text": hyp[half:], "n_tok": 12}]
            else:
                segs.append({"key": str(uid), "seg": 0, "nseg": 1, "text": hyp, "n_tok": 9})
    segs.append({"key": "9999", "seg": 0, "nseg": 2, "text": "반쪽", "n_tok": 1})            # 조각이 덜 모인 key — 뺀다
    segs.append({"key": "bad", "text": "seg 없는 줄", "n_tok": 1})
    d = tmp_path / "in"
    d.mkdir()
    (d / "asr_t1.a.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in segs[:100]) + "\n", encoding="utf-8")
    (d / "asr_t2.b.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in segs[100:]) + "\n\n", encoding="utf-8")
    (d / "sample.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in sample) + "\n", encoding="utf-8")
    (d / "speakers.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in spk.values()) + "\n", encoding="utf-8")
    return d, sample, spk


def test_load_asr_joins_segments_and_drops_incomplete(tmp_path):
    """조각을 seg 순으로 공백 합치고 n_tok 은 최댓값 · 조각이 덜 모인 key·seg 없는 줄은 뺀다."""
    d, _s, _spk = mk_inputs(tmp_path)
    asr = R.load_asr([str(p) for p in d.glob("asr_t*.jsonl")])
    two = asr["6"]
    assert two["n_tok"] == 12 and " " in two["text"] and "9999" not in asr and "bad" not in asr and len(asr) == 150


def test_reproduce_matches_direct_measurement_and_detects_diffs(tmp_path):
    """재계산 요약이 발화별 measure 의 합과 같고, 그 요약을 선례 summary 로 삼으면 일치 · 한 칸이라도 바꾸면 차이를 말한다(대조군)."""
    d, sample, spk = mk_inputs(tmp_path)
    asr = R.load_asr([str(p) for p in d.glob("asr_t*.jsonl")])
    got = R.reproduce(sample, asr, spk)
    assert got["n_utts_asr"] == 150 and got["flags"]["bad"] > 0 and got["flags"]["leak"] == 0
    refs = M.make_all_refs({s: v["ref_text"] for s, v in spk.items()})
    by_hand = [M.measure(utt_id=u["utt_id"], speaker_id=u["speaker_id"], text=u["text"], pron=None, hyp=asr[str(u["utt_id"])]["text"],
                         n_tok=asr[str(u["utt_id"])]["n_tok"], ref_syl=M.syl(spk[u["speaker_id"]]["ref_text"]), all_refs=refs) for u in sample]
    assert got["flags"]["bad"] == sum(m["bad_flag"] for m in by_hand) and got["mean"] == round(sum(min(1, m["cer"]) for m in by_hand) / 150, 4)
    summary = {"n_utts_asr": got["n_utts_asr"], "overall": {"mean": got["mean"], "bad_rate": got["bad_rate"]}, "flags": dict(got["flags"])}
    assert R.compare_with_summary(got, summary) == []
    for mut in (lambda s: s["overall"].__setitem__("mean", got["mean"] + 0.0001), lambda s: s["flags"].__setitem__("leak", 1),
                lambda s: s.__setitem__("n_utts_asr", 149), lambda s: s["flags"].__setitem__("runaway", 5)):
        bad = json.loads(json.dumps(summary))
        mut(bad)
        assert R.compare_with_summary(got, bad) != []


def test_reproduce_parallel_equals_serial(tmp_path):
    """프로세스 풀로 돌려도 직렬과 같다."""
    d, sample, spk = mk_inputs(tmp_path)
    asr = R.load_asr([str(p) for p in d.glob("asr_t*.jsonl")])
    assert R.reproduce(sample, asr, spk, procs=3) == R.reproduce(sample, asr, spk)


def test_main_match_mismatch_and_limit(tmp_path, capsys):
    """main: 일치 exit 0 · 불일치 exit 1 · 입력 없음 exit 2 · --limit 은 비교하지 않고 계산값만."""
    d, sample, spk = mk_inputs(tmp_path)
    asr = R.load_asr([str(p) for p in d.glob("asr_t*.jsonl")])
    got = R.reproduce(sample, asr, spk)
    summ = {"n_utts_asr": got["n_utts_asr"], "overall": {"mean": got["mean"], "bad_rate": got["bad_rate"]}, "flags": dict(got["flags"])}
    (d / "summary.json").write_text(json.dumps(summ), encoding="utf-8")
    base = ["--asr-glob", str(d / "asr_t*.jsonl"), "--sample", str(d / "sample.jsonl"), "--speakers", str(d / "speakers.jsonl")]
    assert R.main([*base, "--summary", str(d / "summary.json")]) == 0 and json.loads(capsys.readouterr().out)["match"] is True
    summ["flags"]["bad"] += 1
    (d / "summary.json").write_text(json.dumps(summ), encoding="utf-8")
    assert R.main([*base, "--summary", str(d / "summary.json")]) == 1 and json.loads(capsys.readouterr().out)["diffs"]
    assert R.main([*base, "--summary", str(d / "summary.json"), "--limit", "10"]) == 0 and "match" not in json.loads(capsys.readouterr().out)
    assert R.main(["--asr-glob", str(d / "none*.jsonl"), "--sample", "x", "--speakers", "y"]) == 2


PRECEDENT = PROJECT / "output" / "asr_eval" / "2026-10-27"


@pytest.mark.skipif(not (PRECEDENT / "utt.tsv").is_file() or not (PRECEDENT / "work" / "sample.jsonl").is_file(),
                    reason="선례 산출물(output/asr_eval/2026-10-27 — gitignore)이 이 체크아웃에 없다 — 전수 재현은 scripts/qc_reproduce.py 로 따로 실행")
def test_precedent_per_utterance_cer_reproduces():
    """선례 utt.tsv 의 발화별 CER·누출 판정이 승격 지표와 일치(앞 600 건 — 전수는 qc_reproduce 로 200,280 건 일치 확인)."""
    work = PRECEDENT / "work"
    sample = [json.loads(line) for _, line in zip(range(600), open(work / "sample.jsonl", encoding="utf-8"), strict=False)]
    spk = {r["speaker_id"]: r for r in (json.loads(line) for line in open(work / "speakers.jsonl", encoding="utf-8") if line.strip())}
    asr = R.load_asr([str(p) for p in work.glob("asr_t[123].*.jsonl")])
    csv.field_size_limit(10 ** 8)
    want = {}
    with open(PRECEDENT / "utt.tsv", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            want[int(r["utt_id"])] = (float(r["cer"]), int(r["leak"]), float(r["leak_sim"]))
    refs = M.make_all_refs({s: v.get("ref_text") for s, v in spk.items()})
    checked = 0
    for u in sample:
        a = asr.get(str(u["utt_id"]))
        if a is None or u["utt_id"] not in want:
            continue
        m = M.measure(utt_id=u["utt_id"], speaker_id=u["speaker_id"], text=u["text"], pron=u["pron"], hyp=a["text"], n_tok=a["n_tok"],
                      ref_syl=M.syl(spk[u["speaker_id"]]["ref_text"] or ""), all_refs=refs)
        assert (m["cer"], m["leak_flag"], m["leak_sim"]) == want[u["utt_id"]], u["utt_id"]
        checked += 1
    assert checked >= 500
