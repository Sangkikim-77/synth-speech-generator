'발음열(pron) 합성'

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest

from lib import repo
from lib.bins import bin_of
from lib.errors import TextParseWarning
from lib.text import SOURCE_ID_MAX, JsonlShardSource, TextItem, TextSource, clean_source_id, count_syllables, tts_text
from lib.tts.base import SpeakerRef
from scripts import register_text_shards as rt
from tests.conftest import make_text
from tests.dbkit import mk_config_dict, write_config, write_ref_audio
from tests.test_planner import BINS, pcfg, run_ticks
from tests.test_synth_worker import make_worker, rows
from workflows import planner as pl

INFRA = "test-infra"


def jl(path, objs):
    """dict 목록 → JSONL 파일."""
    path.write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in objs), encoding="utf-8")
    return path


# ---------------------------------------------------------------- 순수: 읽기


def test_jsonl_reads_pron_and_source_id(tmp_path):
    """KPI-PR-01: pron·source_id 를 읽는다. 없거나 null 이면 None(옛 시운전 JSONL 하위 호환), 다른 키(est_sec·doc_id…)는 무시."""
    p = jl(tmp_path / "t.jsonl", [
        {"text_id": "a", "text": "GPU 2026", "type": "news", "pron": "지피유 이천이십육", "source_id": "dpm-01", "doc_id": "d", "seg": 3,
         "n_sent": 1, "est_sec": 999.0, "origin": "x"},
        {"text_id": "b", "text": "옛 형식 문장.", "type": None},
        {"text_id": "c", "text": "널 값.", "pron": None, "source_id": None},
        {"text_id": 7, "text": "숫자 출처.", "source_id": 42},
    ])
    src = JsonlShardSource()
    a, b, c, d = src.read(str(p))
    assert (a.pron, a.source_id, a.type) == ("지피유 이천이십육", "dpm-01", "news")
    assert (b.pron, b.source_id) == (None, None) and (c.pron, c.source_id) == (None, None)
    assert d.source_id == "42" and d.text_id == "7"
    assert src.skipped == 0


def test_jsonl_skips_bad_pron_and_counts(tmp_path):
    """KPI-PR-02: pron 이 있는데 문자열이 아니거나 비어 있으면 그 줄을 건너뛰고 센다 — pron 을 의도한 줄이 text 로 조용히 합성되지 않는다."""
    p = jl(tmp_path / "t.jsonl", [
        {"text_id": "ok", "text": "정상.", "pron": "정상."},
        {"text_id": "empty", "text": "123", "pron": ""},
        {"text_id": "blank", "text": "123", "pron": "   "},
        {"text_id": "num", "text": "123", "pron": 123},
        {"text_id": "lst", "text": "123", "pron": ["일이삼"]},
    ])
    src = JsonlShardSource()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        items = src.read(str(p))
    assert [i.text_id for i in items] == ["ok"] and src.skipped == 4
    assert sum(issubclass(x.category, TextParseWarning) for x in w) == 4


def test_source_id_cleaning():
    """source_id: 64 자 절단, 숫자는 문자열, 빈 값·불린·그 밖의 형식은 None(줄은 버리지 않는다)."""
    assert clean_source_id("x" * 100) == "x" * SOURCE_ID_MAX
    assert clean_source_id(5) == "5" and clean_source_id(True) is None
    assert clean_source_id("") is None and clean_source_id(None) is None and clean_source_id(["a"]) is None


def test_tts_text_prefers_pron_and_uttrow_follows():
    """KPI-PR-03(순수): 합성 입력 = pron(없으면 text). UttRow.synth_text 가 같은 규칙."""
    assert tts_text("GPU", "지피유") == "지피유" and tts_text("GPU", None) == "GPU"
    assert repo.UttRow(1, 0, "GPU", 2, 0.3, "지피유").synth_text == "지피유"
    assert repo.UttRow(1, 0, "GPU", 2, 0.3).synth_text == "GPU"


# ---------------------------------------------------------------- 순수: planner 길이 계산


class FixedSource(TextSource):
    """주어진 TextItem 목록을 한 번에 돌려주는 reader."""

    def __init__(self, items):
        self.items = items

    def read(self, uri, start, n):
        return [it for it in self.items[start:start + n]]


def test_classify_length_from_pron_not_text_nor_input_est_sec(app_cfg):
    """KPI-PR-04: 음절 수·est_sec·구간은 pron 기준. pron 이 없으면 text. 입력 est_sec 는 읽지 않는다(reader 가 아예 싣지 않는다)."""
    p = pcfg(app_cfg)
    pron = make_text(120)                                        # 120 음절 + '.' = 20 s(6 음절/s) — 구간 4
    text = "AI 2026"                                             # 영숫자 6 자 × 0.5 = 3 음절 — 텍스트 기준이면 0.5 s(구간 0)
    items = [TextItem("p", text, None, 0, pron, "src-1"), TextItem("n", text, None, 1)]
    buf = pl.TextBuffer(None, INFRA, FixedSource(items), BINS, p, np.random.default_rng(0), dry_run=True)
    buf.shards = [repo.ShardRow(1, "u", 2, 0)]
    buf._committed[1] = 0
    t = buf.take_until(1000.0)
    by = {u.text_id: u for u in t.items}
    n_pron = count_syllables(pron, p.other_char_weight)
    assert by["p"].n_syllables == n_pron == 120
    assert by["p"].est_sec == pytest.approx(n_pron / p.speaking_rate_syl_per_sec)
    assert by["p"].bin_id == bin_of(by["p"].est_sec, BINS) != by["n"].bin_id
    assert (by["p"].text, by["p"].pron, by["p"].source_id) == (text, pron, "src-1")
    assert by["n"].n_syllables == count_syllables(text, p.other_char_weight) and by["n"].pron is None and by["n"].source_id is None


def test_classify_overlong_pron_is_invalid(app_cfg):
    """text 는 짧아도 pron 이 max_est_sec 를 넘으면 합성 불가 — 무효로 센다(합성 길이는 pron 이 정한다)."""
    p = pcfg(app_cfg)
    items = [TextItem("long", "1", None, 0, make_text(2000), None), TextItem("ok", "가나다.", None, 1)]
    buf = pl.TextBuffer(None, INFRA, FixedSource(items), BINS, p, np.random.default_rng(0), dry_run=True)
    buf.shards = [repo.ShardRow(1, "u", 2, 0)]
    buf._committed[1] = 0
    t = buf.take_until(1000.0)
    assert [u.text_id for u in t.items] == ["ok"] and t.invalid_n == 1


# ---------------------------------------------------------------- 순수: 등록 스캔


def test_scan_shard(tmp_path):
    """register_text_shards.scan_shard: source_id 가 모두 같으면 그 값, 섞이거나 없으면 None, pron 줄 수를 센다. 깨진 줄은 건너뛴다."""
    one = tmp_path / "one.jsonl"
    one.write_text('{"text_id":"a","text":"가","pron":"가","source_id":"S"}\n{broken\n\n{"text_id":"b","text":"나","source_id":"S"}\n', encoding="utf-8")
    assert rt.scan_shard(str(one)) == ("S", 1, 1)
    mix = jl(tmp_path / "mix.jsonl", [{"text_id": "a", "text": "가", "source_id": "S1"}, {"text_id": "b", "text": "나", "source_id": "S2"}])
    assert rt.scan_shard(str(mix)) == (None, 2, 0)
    old = jl(tmp_path / "old.jsonl", [{"text_id": "a", "text": "가"}])
    assert rt.scan_shard(str(old)) == (None, 0, 0)


# ---------------------------------------------------------------- 통합: 등록 → planner → 작업자


def make_pron_inputs(tmp_path):
    """섞인 입력 12 줄: 짝수 줄 = 옛 형식(text 만), 홀수 줄 = pron·source_id·(믿지 않을) est_sec 가 있는 새 형식.

    홀수 줄은 text 가 짧은 영숫자(텍스트 기준 ≈ 0.5~1 s)이고 pron 은 한글 30·60 음절(5·10 s) — 어느 쪽 기준이냐에 따라 값이 크게 갈린다.
    """
    objs = []
    for i in range(12):
        if i % 2 == 0:
            objs.append({"text_id": f"old{i}", "text": make_text(18 + i), "type": "t"})
        else:
            objs.append({"text_id": f"new{i}", "source_id": "dpm-A", "doc_id": "d", "seg": i, "n_sent": 1, "text": f"AI GPU {i}번 모델.",
                         "pron": make_text(30 if i % 4 == 1 else 60), "est_sec": 0.01, "origin": "o", "type": "t"})
    return jl(tmp_path / "mix.jsonl", objs), objs


def setup_pron_db(tmp_path, db):
    """config + 화자 1명 + 섞인 샤드 등록(source_id 는 CLI 가 파일에서 읽는다) — Planner 가 12 줄을 한 번에 다 담도록 목표를 크게."""
    root = tmp_path / "store"
    root.mkdir()
    path, cfg = write_config(tmp_path / "config.yaml", mk_config_dict(
        root, INFRA, planner__target_hours_per_speaker=2.0, planner__batch_target_audio_sec=600, planner__pending_buffer_batches=100))
    repo.register_speaker(db, INFRA, SpeakerRef("s0", str(write_ref_audio(tmp_path / "r0.flac")), "참조 문장입니다."), cfg.planner.length_bins)
    p, objs = make_pron_inputs(tmp_path)
    assert rt.main(["--config", str(path), "--env-file", "none", "--glob", str(p)]) == 0
    return path, cfg, objs


def test_pipeline_pron_end_to_end(tmp_path, mdb):
    """KPI-PR-03·04·05·06·07: 섞은 입력 → 등록 → planner → 가짜 TTS 작업자.

    ① TTS 가 받은 입력 = 새 형식 줄은 pron, 옛 형식 줄은 text ② DB 에 text·pron·source_id 가 함께 남고 합성 뒤에도 그대로
    ③ n_syllables·est_sec 는 pron 기준(agg planned_sec 도 같은 합) ④ 가짜 TTS 가 만든 소리 길이가 pron 길이를 따른다 ⑤ ref_text 는 그대로.
    """
    path, cfg, objs = setup_pron_db(tmp_path, mdb)
    assert rows(mdb, "SELECT source_id FROM text_shards")[0]["source_id"] == "dpm-A"          # 샤드 요약 = 줄들이 가진 source_id 가 한 가지뿐일 때 그 값
    by_tid = {o["text_id"]: o for o in objs}
    pn = pl.Planner(cfg, mdb, pl.resolve_text_reader("lib.text.JsonlShardSource"))
    run_ticks(pn)
    got = {r["text_id"]: r for r in rows(mdb, "SELECT * FROM utterances")}
    assert set(got) == set(by_tid)
    rate = cfg.planner.speaking_rate_syl_per_sec
    for tid, o in by_tid.items():
        r = got[tid]
        assert r["text"] == o["text"] and r["pron"] == o.get("pron") and r["source_id"] == o.get("source_id")
        basis = o.get("pron") or o["text"]
        assert r["n_syllables"] == count_syllables(basis, cfg.planner.other_char_weight)
        assert r["est_sec"] == pytest.approx(r["n_syllables"] / rate, rel=1e-5) and r["est_sec"] != pytest.approx(o.get("est_sec", -1))
        assert r["bin_id"] == bin_of(r["n_syllables"] / rate, cfg.planner.length_bins)
    planned = sum(r["planned_sec"] for r in rows(mdb, "SELECT planned_sec FROM agg_speaker_bin"))
    assert planned == pytest.approx(sum(r["est_sec"] for r in got.values()), rel=1e-5)

    w = make_worker(cfg, mdb)
    seen: dict[int, str] = {}
    prompts: list[SpeakerRef] = []
    orig_synth, orig_build = w.adapter.synthesize, w.adapter.build_prompt

    def spy(prompt, reqs, seed):
        seen.update({r.utt_id: r.text for r in reqs})
        return orig_synth(prompt, reqs, seed)

    def spy_prompt(ref):
        prompts.append(ref)
        return orig_build(ref)

    w.adapter.synthesize, w.adapter.build_prompt = spy, spy_prompt
    assert w.run(once=True) == 0
    after = {r["text_id"]: r for r in rows(mdb, "SELECT * FROM utterances")}
    assert len(seen) == 12 and all(r["status"] == "synthesized" for r in after.values())
    for tid, r in after.items():
        o = by_tid[tid]
        assert seen[r["utt_id"]] == (o.get("pron") or o["text"])                           # ① TTS 입력
        assert (r["text"], r["pron"], r["source_id"]) == (o["text"], o.get("pron"), o.get("source_id"))   # ② 덮어쓰지 않았다
        assert r["duration_sec"] == pytest.approx(r["n_syllables"] / 6.0 + 0.2, abs=0.05)  # ④ 가짜 TTS 길이 = pron 음절 / 6 + 앞뒤 무음
    assert [p.ref_text for p in prompts] == ["참조 문장입니다."]                              # ⑤ 참조 문장은 text/pron 과 무관
    assert any(by_tid[t].get("pron") for t in by_tid) and any(not by_tid[t].get("pron") for t in by_tid)


def test_register_source_id_rules(tmp_path, mdb, capsys):
    """KPI-PR-05: 샤드 source_id — 파일 줄들이 가진 source_id 가 한 가지뿐이면 그 값 / 섞이면 NULL / --source-id 가 우선 / 옛 형식은 NULL."""
    root = tmp_path / "store"
    root.mkdir()
    path, _ = write_config(tmp_path / "c.yaml", mk_config_dict(root, INFRA))
    base = ["--config", str(path), "--env-file", "none"]
    jl(tmp_path / "same.jsonl", [{"text_id": f"a{i}", "text": "가나.", "source_id": "S"} for i in range(3)])
    jl(tmp_path / "mix.jsonl", [{"text_id": "b0", "text": "가.", "source_id": "S1"}, {"text_id": "b1", "text": "나.", "source_id": "S2"}])
    jl(tmp_path / "old.jsonl", [{"text_id": "c0", "text": "가."}])
    forced = jl(tmp_path / "forced.jsonl", [{"text_id": "d0", "text": "가.", "source_id": "ignored"}])
    assert rt.main([*base, "--glob", str(tmp_path / "same.jsonl")]) == 0
    assert rt.main([*base, "--glob", str(tmp_path / "mix.jsonl")]) == 0
    assert rt.main([*base, "--glob", str(tmp_path / "old.jsonl")]) == 0
    assert rt.main([*base, "--glob", str(forced), "--source-id", "FORCED"]) == 0
    got = {r["uri"].rsplit("/", 1)[1]: r["source_id"] for r in rows(mdb, "SELECT uri, source_id FROM text_shards")}
    assert got == {"same.jsonl": "S", "mix.jsonl": None, "old.jsonl": None, "forced.jsonl": "FORCED"}
    capsys.readouterr()
    pron_file = jl(tmp_path / "pron.jsonl", [{"text_id": "e0", "text": "AI", "pron": "에이아이"}, {"text_id": "e1", "text": "가."}])
    assert rt.main([*base, "--glob", str(pron_file), "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["pron_lines"] == 1      # 요약에 pron 줄 수


def test_legacy_input_unchanged_end_to_end(tmp_path, mdb):
    """KPI-PR-07 하위 호환: pron·source_id 가 전혀 없는 옛 시운전 JSONL 도 그대로 — pron·source_id NULL, TTS 입력 = text, 길이 = text 기준."""
    root = tmp_path / "store"
    root.mkdir()
    _, cfg = write_config(tmp_path / "c.yaml", mk_config_dict(root, INFRA, planner__target_hours_per_speaker=1.0,
                                                              planner__pending_buffer_batches=50))
    repo.register_speaker(mdb, INFRA, SpeakerRef("s0", str(write_ref_audio(tmp_path / "r.flac")), "참조."), cfg.planner.length_bins)
    p = jl(tmp_path / "old.jsonl", [{"text_id": f"o{i}", "text": make_text(18 + i), "type": None} for i in range(8)])
    repo.register_text_shard(mdb, INFRA, str(p), 8)
    run_ticks(pl.Planner(cfg, mdb, pl.resolve_text_reader("lib.text.JsonlShardSource")))
    got = rows(mdb, "SELECT text_id, text, pron, source_id, n_syllables FROM utterances")
    assert len(got) == 8 and all(r["pron"] is None and r["source_id"] is None for r in got)
    assert all(r["n_syllables"] == count_syllables(r["text"], cfg.planner.other_char_weight) for r in got)
    w = make_worker(cfg, mdb)
    seen: list[str] = []
    orig = w.adapter.synthesize
    w.adapter.synthesize = lambda prompt, reqs, seed: (seen.extend(r.text for r in reqs), orig(prompt, reqs, seed))[1]
    assert w.run(once=True) == 0
    assert sorted(seen) == sorted(r["text"] for r in got)
