"""DPM 텍스트 정제 — 실행기(hash→dedup→emit→merge) 종단 시험: JSON 입력 3종(71894~96)으로 pyarrow 없이 돈다.

확인: 출력 필드·text_id 유일·est_sec 식·pron 검사·소스 간 중복 제거·재실행 안전·원자적 쓰기·part 재자르기·병렬 결정성·CLI.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

from lib.text_clean import runner
from lib.text_clean.bundle import count_syllables
from lib.text_clean.config import CleanConfig
from lib.text_clean.inputs import SOURCES, discover, json_docs, strip_think
from lib.text_clean.runner import RunOptions, plan_parts, run
from scripts import clean_dpm_text

PRON_OK = re.compile(r"[가-힣 .,?!]+")
KNOW, PREF, AGENT = "dpm_upstage_knowledge", "dpm_upstage_preference", "dpm_upstage_agent"
SHARED = "공통으로 들어간 문장은 두 소스에 모두 있지만 한 번만 남아야 하는 시험용 문장입니다."


def ko(n: int, salt: str) -> str:
    """겹치지 않는 한국어 평서문 n 개를 이은 문단."""
    return " ".join(f"{salt}의 {i + 1}호 시험 문장은 한국어로 충분히 길게 쓴 평서문이며 내용은 서로 다릅니다." for i in range(n))


def make_root(tmp: Path, n: int = 6) -> Path:
    """tmp 아래에 71894·95·96 모양의 작은 JSON 트리를 만든다."""
    root = tmp / "dpm"
    for sid, recs in ((KNOW, know_records(n)), (PREF, pref_records(n)), (AGENT, agent_records(n))):
        ds, _kind, sub = SOURCES[sid]
        p = root / f"dataset_{ds}" / sub
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(recs, ensure_ascii=False), encoding="utf-8")
    return root


def know_records(n: int) -> list[dict]:
    return [{"query_id": f"k{i}", "domain": "general",
             "question": f"{ko(3, f'지문 {i}')}\n\nA) 첫째 보기는 {i}호 시험 보기입니다.\nB) 둘째 보기는 {i}호 시험 보기입니다.",
             "answer": f"**정답: B**\n\n{ko(3, f'풀이 {i}')} {SHARED}", "metadata": {"language": "korean"}} for i in range(n)]


def pref_records(n: int) -> list[dict]:
    return [{"query_id": f"p{i}", "domain": "general", "prompt": ko(2, f"질문 {i}"),
             "model_responses": {"chosen_answer": f"### 제목\n\n{ko(4, f'선택 {i}')} {SHARED}", "rejected_answer": ko(3, f"거절 {i}")},
             "metadata": {"language": "korean"}} for i in range(n)]


def agent_records(n: int) -> list[dict]:
    out = []
    for i in range(n):
        out.append({"query_id": f"a{i}", "tools": [{"type": "function", "function": {"name": "도구함수", "description": "도구 정의 설명입니다.", "parameters": "{}"}}],
                    "messages": [
                        {"role": "user", "content": ko(2, f"사용자 {i}"), "tool_calls": []},
                        {"role": "assistant", "content": f"<think>\n속마음{i}은 추론 과정이라 빠져야 합니다.\n</think>", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "도구함수", "arguments": "{}"}}]},
                        {"role": "tool", "content": '{"결과": "도구결과가 빠져야 합니다"}', "tool_calls": []},
                        {"role": "assistant", "content": f"<think>\n생각{i}\n</think>\n\n{ko(3, f'답변 {i}')}", "tool_calls": []},
                    ], "metadata": {"language": "korean"}})
    return out


def opts(root: Path, out: Path, **kw) -> RunOptions:
    cfg = kw.pop("cfg", CleanConfig())
    return RunOptions(root=str(root), sources=kw.pop("sources", [KNOW, PREF, AGENT]), out_dir=str(out), cfg=cfg, dict_files=["en_translit_seed.tsv"], **kw)


def read_lines(out: Path, sid: str) -> list[dict]:
    recs = []
    for p in sorted((out / sid).glob("part-*.jsonl")):
        recs += [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
    return recs


@pytest.fixture
def done(tmp_path):
    """한 번 돌려 둔 (root, out, summary)."""
    root = make_root(tmp_path)
    out = tmp_path / "out"
    s = run(opts(root, out), log=lambda m: None)
    return root, out, s


# ------------------------------------------------------------------ 출력 형식
def test_output_fields_and_values(done):
    """각 줄: text_id·source_id·doc_id·seg·n_sent·text·pron·est_sec·origin·type, est_sec = pron 음절 ÷ 6.2, pron 은 한글·공백·부호만."""
    _root, out, _s = done
    total = 0
    for sid in (KNOW, PREF, AGENT):
        recs = read_lines(out, sid)
        assert recs
        total += len(recs)
        for r in recs:
            assert list(r) == ["text_id", "source_id", "doc_id", "seg", "n_sent", "text", "pron", "est_sec", "origin", "type"]
            assert r["source_id"] == r["type"] == sid
            assert r["text_id"] == f"{sid}:{r['doc_id']}:{r['seg']:03d}" and len(r["text_id"]) <= 128
            assert PRON_OK.fullmatch(r["pron"])
            assert r["est_sec"] == pytest.approx(round(count_syllables(r["pron"]) / 6.2, 3), abs=1e-6)
            assert 1.5 <= r["est_sec"] <= 30.0
            assert r["n_sent"] >= 1 and r["text"] and r["origin"].startswith("718")
    assert total > 20


def test_text_id_globally_unique_and_seg_contiguous(done):
    """text_id 는 전체(6개 소스 중 시험 3개)에서 유일, doc 안 seg 는 0 부터 연속."""
    _root, out, _s = done
    ids, segs = [], {}
    for sid in (KNOW, PREF, AGENT):
        for r in read_lines(out, sid):
            ids.append(r["text_id"])
            segs.setdefault((sid, r["doc_id"]), []).append(r["seg"])
    assert len(ids) == len(set(ids))
    assert all(v == list(range(len(v))) for v in segs.values())
    assert json.loads((out / KNOW / "stats.json").read_text(encoding="utf-8"))["text_id_dups"] == 0


def test_doc_id_rules_per_source(done):
    """doc_id 규칙: 지식 q/a · 선호 p/c(rejected 제외) · 에이전트 t<번호>(user 와 도구 호출 없는 assistant 만)."""
    _root, out, _s = done
    k = {r["doc_id"].split("-")[-1] for r in read_lines(out, KNOW)}
    p = {r["doc_id"].split("-")[-1] for r in read_lines(out, PREF)}
    a = {r["doc_id"].split("-")[-1] for r in read_lines(out, AGENT)}
    assert k <= {"q", "a"} and p <= {"p", "c"} and a <= {"t0", "t3"}
    assert "q" in k and "a" in k and "p" in p and "c" in p and a == {"t0", "t3"}


def test_json_columns_not_used_are_absent(done):
    """도구 정의·tool 결과·think·거절 답변·보기 기호는 출력에 없다."""
    _root, out, _s = done
    allt = " ".join(r["text"] for sid in (KNOW, PREF, AGENT) for r in read_lines(out, sid))
    for bad in ("도구함수", "도구결과", "속마음", "생각0", "거절0", "A)", "B)", "###", "**", "정답: B"):
        assert bad not in allt
    assert "첫째 보기는" in allt     # 보기 앞머리 기호만 지우고 문장은 유지


def test_statistics_identity_and_fields(done):
    """통계: 들어온 단위 = 제외 합 + 묶음에 든 문장, 필수 항목 존재, est 분포 합 = 묶음 수."""
    _root, out, _s = done
    for sid in (KNOW, PREF, AGENT):
        st = json.loads((out / sid / "stats.json").read_text(encoding="utf-8"))
        assert st["sentences_in"] + st["long_split_extra_pieces"] == st["excluded_total"] + st["sentences_in_bundles"]
        assert sum(st["est_sec"]["hist"].values()) == st["bundles"] == st["lines"]
        for k in ("docs_in", "excluded", "unknown_english", "est_sec", "mt_suspect", "parts", "config"):
            assert k in st
        assert st["est_sec"]["total_hours"] == pytest.approx(st["est_sec"]["total_sec"] / 3600, abs=0.01)
        assert "top" in st["unknown_english"]


def test_part_stats_and_review_sample(done):
    """part 통계(줄 수·est 분포)와 review_sample(묶음·규칙별 제외·번역투 의심)."""
    _root, out, _s = done
    ps = json.loads((out / KNOW / "part-00000.stats.json").read_text(encoding="utf-8"))
    assert ps["lines"] == len(read_lines(out, KNOW)) and sum(ps["est_hist"].values()) == ps["lines"]
    rs = json.loads((out / KNOW / "review_sample.json").read_text(encoding="utf-8"))
    assert 0 < len(rs["bundles"]) <= 200 and {"text", "pron", "est_sec"} <= set(rs["bundles"][0])
    assert "dup" in rs["excluded_by_rule"] and len(rs["excluded_by_rule"]["dup"]) <= 30


def test_cross_source_dedup(done):
    """소스 전체 중복 제거: 두 소스에 공통인 문장은 정확히 한 번만 남는다(앞 소스가 차지)."""
    _root, out, _s = done
    hits = {sid: sum(r["text"].count(SHARED) for r in read_lines(out, sid)) for sid in (KNOW, PREF)}
    assert hits[KNOW] >= 1 and hits[PREF] == 0
    # 같은 소스 안에서도 한 번뿐: 지식 소스의 SHARED 는 레코드 6개에 있으나 1회
    assert hits[KNOW] == 1
    st = json.loads((out / PREF / "stats.json").read_text(encoding="utf-8"))
    assert st["excluded"]["dup"]["n"] >= 6


# ------------------------------------------------------------------ 재현성·재실행·원자성
def snapshot(out: Path) -> dict[str, bytes]:
    return {str(p.relative_to(out)): p.read_bytes() for p in out.rglob("*") if p.is_file() and "_work" not in p.parts and p.name != "run_summary.json"}


def test_parallel_equals_serial(tmp_path):
    """병렬(--jobs 2)과 직렬 결과가 바이트 단위로 같다(결정성)."""
    root = make_root(tmp_path)
    run(opts(root, tmp_path / "o1", jobs=1), log=lambda m: None)
    run(opts(root, tmp_path / "o2", jobs=2), log=lambda m: None)
    s1, s2 = snapshot(tmp_path / "o1"), snapshot(tmp_path / "o2")
    s1.pop(f"{KNOW}/stats.json"), s2.pop(f"{KNOW}/stats.json")      # 처리 시간(emit_cpu_sec)만 다르다
    for sid in (PREF, AGENT):
        s1.pop(f"{sid}/stats.json"), s2.pop(f"{sid}/stats.json")
    assert s1 == s2


def test_rerun_is_safe_and_skips_finished_work(done):
    """재실행: 완료된 단계는 건너뛰고 산출물은 그대로(바이트 동일)."""
    root, out, _s = done
    before = snapshot(out)
    s = run(opts(root, out), log=lambda m: None)
    assert all(u.get("skipped") for u in s["phases"]["hash"]["units"])
    assert all(u.get("skipped") for u in s["phases"]["emit"]["units"])
    assert snapshot(out) == before


def test_rerun_rebuilds_missing_part_only(done):
    """part 의 stats.json 이 없으면(완료 표지 없음) 그 part 만 다시 만든다."""
    root, out, _s = done
    part = out / KNOW / "part-00000.jsonl"
    want = part.read_bytes()
    (out / KNOW / "part-00000.stats.json").unlink()
    part.write_bytes(b"corrupt partial\n")
    run(opts(root, out), log=lambda m: None)
    assert part.read_bytes() == want and (out / KNOW / "part-00000.stats.json").exists()


def test_rerun_redoes_emit_shard_without_completion_marker(done):
    """emit shard 는 stats.json 이 완료 표지 — jsonl 만 있고 표지가 없으면(중간에 죽음) 그 단위를 다시 만든다."""
    root, out, _s = done
    shard = out / "_work" / "emit" / "0000.jsonl"
    want = shard.read_bytes()
    (out / "_work" / "emit" / "0000.stats.json").unlink()
    shard.write_bytes(b"partial\n")
    for p in (out / KNOW).glob("part-*"):
        p.unlink()
    run(opts(root, out), log=lambda m: None)
    assert shard.read_bytes() == want and (out / "_work" / "emit" / "0000.stats.json").exists()


def test_count_dups_detects_duplicate_text_id_hashes(tmp_path):
    """text_id 유일성 검사기: 해시가 겹치면 그 수를 센다(0 이어야 정상)."""
    import numpy as np
    d = tmp_path / "ids" / "src"
    d.mkdir(parents=True)
    np.save(d / "part-00000.npy", np.array([1, 2, 3], dtype=np.uint64))
    np.save(d / "part-00001.npy", np.array([3, 4, 1], dtype=np.uint64))
    assert runner._count_dups(str(tmp_path), "src") == 2
    assert runner._count_dups(str(tmp_path), "없는소스") == 0


def test_fingerprint_mismatch_refuses_stale_work(done, tmp_path):
    """설정이 바뀌면 이전 중간 산출물을 쓰지 않고 거부한다. --force 면 비우고 다시."""
    root, out, _s = done
    with pytest.raises(RuntimeError, match="다르다"):
        run(opts(root, out, cfg=CleanConfig(seed=2)), log=lambda m: None)
    run(opts(root, out, cfg=CleanConfig(seed=2), force=True), log=lambda m: None)


def test_atomic_part_write_leaves_no_final_file_on_failure(tmp_path, monkeypatch):
    """원자적 쓰기: 최종 rename 이 실패하면 최종 이름의 part 도 완료 표지(stats.json)도 남지 않고, 재실행이 이어 마친다."""
    root = make_root(tmp_path)
    out = tmp_path / "out"
    real = os.replace

    def boom(src, dst):
        if str(dst).endswith("part-00000.jsonl"):
            raise OSError("디스크 오류 흉내")
        return real(src, dst)

    monkeypatch.setattr(runner.os, "replace", boom)
    with pytest.raises(OSError):
        run(opts(root, out, sources=[KNOW]), log=lambda m: None)
    assert not (out / KNOW / "part-00000.jsonl").exists() and not (out / KNOW / "part-00000.stats.json").exists()
    monkeypatch.setattr(runner.os, "replace", real)
    run(opts(root, out, sources=[KNOW]), log=lambda m: None)
    assert (out / KNOW / "part-00000.jsonl").exists() and (out / KNOW / "part-00000.stats.json").exists()


@pytest.mark.parametrize("target", [
    "_work/hash/0000.npz", "_work/keep/0000.npz", "_work/emit/0000.jsonl", "_work/emit/0000.stats.json",
    f"{KNOW}/part-00000.stats.json", f"{KNOW}/stats.json", f"{KNOW}/review_sample.json",
])
def test_every_output_is_written_atomically(tmp_path, monkeypatch, target):
    """모든 산출물(hash·keep·emit·part 통계·소스 통계·표본)은 tmp→rename: rename 이 실패하면 최종 이름이 안 생기고, 재실행이 이어 마친다."""
    root = make_root(tmp_path)
    out = tmp_path / "out"
    real = os.replace

    def boom(src, dst):
        if str(dst).endswith(target):
            raise OSError("디스크 오류 흉내")
        return real(src, dst)

    monkeypatch.setattr(runner.os, "replace", boom)
    with pytest.raises(OSError):
        run(opts(root, out, sources=[KNOW]), log=lambda m: None)
    assert not (out / target).exists()
    monkeypatch.setattr(runner.os, "replace", real)
    run(opts(root, out, sources=[KNOW]), log=lambda m: None)
    assert (out / target).exists() and read_lines(out, KNOW)


def test_stale_tmp_files_from_a_crashed_run_are_removed(tmp_path):
    """이전 실행이 죽으며 남긴 임시 파일(*.tmp*)은 다음 실행이 시작할 때 지운다."""
    root = make_root(tmp_path)
    out = tmp_path / "out"
    (out / KNOW).mkdir(parents=True)
    (out / "_work" / "emit").mkdir(parents=True)
    stale = [out / KNOW / "part-00099.jsonl.tmp123", out / "_work" / "emit" / "0007.jsonl.tmp9"]
    for p in stale:
        p.write_text("찌꺼기", encoding="utf-8")
    run(opts(root, out, sources=[KNOW]), log=lambda m: None)
    assert not any(p.exists() for p in stale)
    assert not list(out.rglob("*.tmp*"))


def test_rechunk_into_parts_of_shard_lines(tmp_path):
    """shard_lines 줄씩 part 로 자른다(마지막만 짧음). 이어 붙이면 모든 줄이 순서대로."""
    root = make_root(tmp_path)
    out = tmp_path / "out"
    run(opts(root, out, sources=[KNOW], cfg=CleanConfig(shard_lines=4)), log=lambda m: None)
    sizes = [len(p.read_text(encoding="utf-8").splitlines()) for p in sorted((out / KNOW).glob("part-*.jsonl"))]
    assert len(sizes) >= 3 and all(n == 4 for n in sizes[:-1]) and 1 <= sizes[-1] <= 4
    st = json.loads((out / KNOW / "stats.json").read_text(encoding="utf-8"))
    assert st["parts"] == len(sizes) and st["lines"] == sum(sizes)
    ref = tmp_path / "ref"
    run(opts(root, ref, sources=[KNOW]), log=lambda m: None)
    assert [r["text_id"] for r in read_lines(out, KNOW)] == [r["text_id"] for r in read_lines(ref, KNOW)]


@pytest.mark.parametrize("lines,per,expected", [
    ([5], 2, [[(0, 0, 2)], [(0, 2, 4)], [(0, 4, 5)]]),
    ([3, 3], 4, [[(0, 0, 3), (1, 0, 1)], [(1, 1, 3)]]),
    ([0, 2, 0, 2], 3, [[(1, 0, 2), (3, 0, 1)], [(3, 1, 2)]]),
    ([4], 4, [[(0, 0, 4)]]),
    ([], 4, []),
])
def test_plan_parts(lines, per, expected):
    """part 계획: shard 경계를 가로질러 per 줄씩, 빈 shard 는 건너뛴다."""
    assert plan_parts(lines, per) == expected


def test_duplicate_doc_id_is_renamed_so_text_id_stays_unique(tmp_path):
    """같은 query_id 가 두 번 나오면(문서 id 중복) 두 번째 문서 id 를 바꿔 text_id 유일성을 지킨다."""
    root = make_root(tmp_path)
    ds, _k, sub = SOURCES[KNOW]
    p = root / f"dataset_{ds}" / sub
    recs = json.loads(p.read_text(encoding="utf-8"))
    recs.append({**recs[0], "question": ko(3, "복제지문"), "answer": ko(3, "복제풀이")})
    p.write_text(json.dumps(recs, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "out"
    run(opts(root, out, sources=[KNOW]), log=lambda m: None)
    ids = [r["text_id"] for r in read_lines(out, KNOW)]
    assert len(ids) == len(set(ids))
    assert any("~" in i for i in ids)
    assert json.loads((out / KNOW / "stats.json").read_text(encoding="utf-8"))["doc_id_renamed"] == 2


def test_long_sentence_is_split_at_commas_and_identity_holds(tmp_path):
    """30초 넘는 문장은 쉼표에서 쪼개져 묶음에 들어가고, 통계 항등식은 추가 조각 수만큼 보정된다."""
    root = make_root(tmp_path)
    ds, _k, sub = SOURCES[KNOW]
    p = root / f"dataset_{ds}" / sub
    recs = json.loads(p.read_text(encoding="utf-8"))
    parts = ["봄에는 농부들이 들판에 씨앗을 뿌리며 한 해 농사를 시작하고", "여름에는 장마와 무더위를 견디며 작물을 정성껏 돌보고", "가을에는 누렇게 익은 곡식을 거두어 곳간에 가득 채우고",
             "겨울에는 눈 덮인 마을에서 가족이 모여 따뜻한 국을 나누고", "아이들은 학교를 마치면 냇가에서 물고기를 잡으며 놀고", "어른들은 해가 질 때까지 밭에서 땀을 흘리며 일하고",
             "시장에서는 상인들이 큰 소리로 손님을 불러 모으고", "저녁이면 굴뚝마다 연기가 오르고 구수한 밥 냄새가 퍼지고", "밤하늘에는 별이 쏟아지고 개구리 울음소리가 들려오고",
             "마을 어귀의 오래된 느티나무는 사계절 내내 그늘을 드리우고"]
    recs[0]["answer"] = ", ".join(parts) + "."
    clause = "느티나무"
    p.write_text(json.dumps(recs, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "out"
    run(opts(root, out, sources=[KNOW]), log=lambda m: None)
    st = json.loads((out / KNOW / "stats.json").read_text(encoding="utf-8"))
    assert st["long_sentences_split"] == 1 and st["long_split_extra_pieces"] >= 1
    assert st["sentences_in"] + st["long_split_extra_pieces"] == st["excluded_total"] + st["sentences_in_bundles"]
    long_recs = [r for r in read_lines(out, KNOW) if r["doc_id"] == "k0-a" and clause in r["text"]]
    assert long_recs and all(r["est_sec"] <= 30.0 for r in long_recs)


def test_split_pieces_of_a_repeated_long_sentence_are_deduplicated(tmp_path):
    """판정 DTC-06: 쉼표로 쪼갠 조각도 중복 제거를 거친다 — 같은 긴 문장이 두 문서에 있으면 조각이 한 번만 남는다."""
    root = make_root(tmp_path)
    ds, _k, sub = SOURCES[KNOW]
    p = root / f"dataset_{ds}" / sub
    recs = json.loads(p.read_text(encoding="utf-8"))
    parts = ["봄에는 농부들이 들판에 씨앗을 뿌리며 한 해 농사를 시작하고", "여름에는 장마와 무더위를 견디며 작물을 정성껏 돌보고", "가을에는 누렇게 익은 곡식을 거두어 곳간에 가득 채우고",
             "겨울에는 눈 덮인 마을에서 가족이 모여 따뜻한 국을 나누고", "아이들은 학교를 마치면 냇가에서 물고기를 잡으며 놀고", "어른들은 해가 질 때까지 밭에서 땀을 흘리며 일하고",
             "시장에서는 상인들이 큰 소리로 손님을 불러 모으고", "저녁이면 굴뚝마다 연기가 오르고 구수한 밥 냄새가 퍼지고", "밤하늘에는 별이 쏟아지고 개구리 울음소리가 들려오고",
             "마을 어귀의 오래된 느티나무는 사계절 내내 그늘을 드리우고"]
    long_sentence = ", ".join(parts) + "."
    recs[0]["answer"] = long_sentence
    recs[1]["answer"] = long_sentence
    p.write_text(json.dumps(recs, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "out"
    run(opts(root, out, sources=[KNOW]), log=lambda m: None)
    texts = [r["text"] for r in read_lines(out, KNOW)]
    assert len(texts) == len(set(texts))
    assert sum("느티나무" in t for t in texts) == 1


def test_bundle_pron_is_the_sentence_prons_joined_by_one_space(done):
    """판정 DTC-09: 묶음의 pron = 그 묶음 문장들의 pron 을 공백 하나로 이은 것(text 의 문장 수 = n_sent, 문장마다 TN 한 값과 같다)."""
    from lib.text_clean.segment import split_paragraph
    from lib.text_clean.tn import to_pron
    from lib.text_clean.translit import Translit, load_dict
    tr = Translit(load_dict(["en_translit_seed.tsv"]))
    n = 0
    for sid in (KNOW, PREF, AGENT):
        for r in read_lines(done[1], sid)[:60]:
            sents = [u for rule, u in split_paragraph(r["text"], CleanConfig()) if rule is None]
            assert len(sents) == r["n_sent"]
            assert r["pron"] == " ".join(to_pron(x, tr).pron for x in sents)
            n += 1
    assert n >= 40


def test_limits_for_trial_runs(tmp_path):
    """시험 실행 한도: JSON 레코드 앞 N 건만."""
    root = make_root(tmp_path)
    out = tmp_path / "out"
    run(opts(root, out, sources=[KNOW], limit_json=2), log=lambda m: None)
    origins = {r["origin"].split("#rec=")[1].split("/")[0] for r in read_lines(out, KNOW)}
    assert origins == {"0", "1"}


def test_scale_trial_exercises_many_docs_without_collision(tmp_path):
    """규모 시험: 문서 수백 건에서도 text_id 유일·순서 결정적."""
    root = make_root(tmp_path, n=300)
    out = tmp_path / "out"
    run(opts(root, out, sources=[KNOW], jobs=1, cfg=CleanConfig(shard_lines=500)), log=lambda m: None)
    recs = read_lines(out, KNOW)
    assert len(recs) > 500 and len({r["text_id"] for r in recs}) == len(recs)


# ------------------------------------------------------------------ 입력 규칙 단위
def test_strip_think():
    """think 블록(닫힘 없어도 끝까지)을 뺀다."""
    assert strip_think("<think>a</think>\n본문") == "본문"
    assert strip_think("<think>닫힘 없음 본문") == ""
    assert strip_think("그냥 본문") == "그냥 본문"


def test_json_docs_options():
    """옵션: 거절 답변·think 포함 스위치."""
    rec = {"query_id": "x", "prompt": "질문", "model_responses": {"chosen_answer": "선택", "rejected_answer": "거절"}}
    assert [d.doc_id for d in json_docs("preference", 0, rec, "L", CleanConfig())] == ["x-p", "x-c"]
    assert [d.doc_id for d in json_docs("preference", 0, rec, "L", CleanConfig(include_rejected=True))] == ["x-p", "x-c", "x-r"]
    a = {"query_id": "y", "messages": [{"role": "assistant", "content": "<think>생각</think>\n답", "tool_calls": []}]}
    assert [d.text for d in json_docs("agent", 3, a, "L", CleanConfig())] == ["답"]
    assert [d.text for d in json_docs("agent", 3, a, "L", CleanConfig(include_think=True))] == ["<think>생각</think>\n답"]


def _arrow_dir(tmp_path, names, listed):
    """빈 .arrow 파일들과 state.json(_data_files = listed)을 가진 폴더."""
    d = tmp_path / "ds"
    d.mkdir()
    for n in names:
        (d / n).write_bytes(b"")
    if listed is not None:
        (d / "state.json").write_text(json.dumps({"_data_files": [{"filename": n} for n in listed]}), encoding="utf-8")
    return d


def test_arrow_files_follow_state_json_and_ignore_copies(tmp_path):
    """입력 목록의 정본은 state.json — 거기 없는 arrow(도메인 폴더에 섞인 일반 사본 of-00090)는 읽지 않는다."""
    from lib.text_clean.inputs import arrow_files
    own = [f"data-0000{i}-of-00024.arrow" for i in range(3)]
    copies = [f"data-0000{i}-of-00090.arrow" for i in range(3)]
    d = _arrow_dir(tmp_path, own + copies, own)
    assert [f.name for f in arrow_files(d)] == own


def test_arrow_files_without_state_json_reads_all_with_warning(tmp_path, caplog):
    """state.json 이 없으면 *.arrow 전부 + 경고."""
    from lib.text_clean.inputs import arrow_files
    d = _arrow_dir(tmp_path, ["data-00000-of-00002.arrow", "data-00001-of-00002.arrow"], None)
    with caplog.at_level("WARNING"):
        assert len(arrow_files(d)) == 2
    assert "state.json 없음" in caplog.text


def test_arrow_files_errors_on_missing_listed_file_or_broken_state(tmp_path):
    """state.json 에 적힌 파일이 없으면 FileNotFoundError, state.json 이 깨졌으면 ValueError(조용히 일부만 읽지 않는다)."""
    from lib.text_clean.inputs import arrow_files
    d = _arrow_dir(tmp_path, ["data-00000-of-00002.arrow"], ["data-00000-of-00002.arrow", "data-00001-of-00002.arrow"])
    with pytest.raises(FileNotFoundError, match="data-00001"):
        arrow_files(d)
    (d / "state.json").write_text("{깨짐", encoding="utf-8")
    with pytest.raises(ValueError):
        arrow_files(d)


def test_discover_uses_state_json_for_arrow_sources(tmp_path):
    """discover 가 소스 폴더의 state.json 목록만 입력 단위로 만든다."""
    root = tmp_path / "dpm"
    ds, _k, sub = SOURCES["dpm_upstage_pretrain-ko-domain"]
    d = root / f"dataset_{ds}" / sub
    d.mkdir(parents=True)
    own = [f"data-0000{i}-of-00024.arrow" for i in range(2)]
    for n in own + ["data-00000-of-00090.arrow"]:
        (d / n).write_bytes(b"")
    (d / "state.json").write_text(json.dumps({"_data_files": [{"filename": n} for n in own]}), encoding="utf-8")
    units = discover(str(root), ["dpm_upstage_pretrain-ko-domain"])
    assert [u.label.rsplit("/", 1)[1] for u in units] == own


def test_discover_errors(tmp_path):
    """알 수 없는 소스·없는 경로는 명확한 예외."""
    with pytest.raises(KeyError):
        discover(str(tmp_path), ["없는소스"])
    with pytest.raises(FileNotFoundError):
        discover(str(tmp_path), [KNOW])


# ------------------------------------------------------------------ CLI
def test_cli_run_and_errors(tmp_path, capsys):
    """CLI: 정상 실행 0, 알 수 없는 소스 2, 입력 없음 2, 설정 상수 덮어쓰기."""
    root = make_root(tmp_path)
    out = tmp_path / "out"
    rc = clean_dpm_text.main(["run", "--out", str(out), "--root", str(root), "--sources", KNOW, "--dict", "en_translit_seed.tsv", "--shard-lines", "7", "--min-sec", "2.0"])
    assert rc == 0
    st = json.loads((out / KNOW / "stats.json").read_text(encoding="utf-8"))
    assert st["config"]["shard_lines"] == 7 and st["config"]["min_sec"] == 2.0
    assert clean_dpm_text.main(["run", "--out", str(out), "--root", str(root), "--sources", "nope"]) == 2
    assert clean_dpm_text.main(["run", "--out", str(tmp_path / "o2"), "--root", str(tmp_path / "빈곳"), "--sources", KNOW]) == 2


def test_cli_help_lists_every_constant_and_docker_command(capsys):
    """도움말에 모든 정제 상수와 전체 실행 명령(docker run)이 있다."""
    with pytest.raises(SystemExit):
        clean_dpm_text.main(["run", "--help"])
    h = capsys.readouterr().out
    for flag in ("--title-max-chars", "--min-hangul-ratio", "--min-sec", "--max-sec", "--syl-per-sec", "--seed", "--shard-lines", "--mt-exclude", "--jobs"):
        assert flag in h
    with pytest.raises(SystemExit):
        clean_dpm_text.main(["--help"])
    top = capsys.readouterr().out
    assert "docker run" in top and "--jobs 48" in top and "cpu-node" in top


def test_dict_fingerprint_changes_when_the_caps_policy_changes(tmp_path, monkeypatch):
    """대문자 읽기 정책(caps_allow.tsv)도 출력을 바꾸므로 작업 지문에 들어간다 — 정책이 바뀐 채 낡은 중간 산출물을 쓰지 않는다."""
    from lib.text_clean import runner

    (tmp_path / "en_translit_seed.tsv").write_text("abc\t에이비씨\n", encoding="utf-8")
    monkeypatch.setattr(runner, "DATA_DIR", tmp_path)
    (tmp_path / "caps_allow.tsv").write_text("ABC\tspell\n", encoding="utf-8")
    a = runner.dict_fingerprint(["en_translit_seed.tsv"])
    assert a == runner.dict_fingerprint(["en_translit_seed.tsv"])
    (tmp_path / "caps_allow.tsv").write_text("ABC\tskip\n", encoding="utf-8")
    assert runner.dict_fingerprint(["en_translit_seed.tsv"]) != a



# ------------------------------------------------------------------ 5R · 묶음은 원문에서 연속한 문장만
def _gap_root(tmp_path: Path, n: int, middle) -> Path:
    """n 개 문서, 문서마다 「첫째 · 가운데 · 셋째」 한 문단. middle(i) 가 가운데 문장."""
    root = tmp_path / "dpm_gap"
    ds, _kind, sub = SOURCES[KNOW]
    p = root / f"dataset_{ds}" / sub
    p.parent.mkdir(parents=True, exist_ok=True)
    recs = []
    for i in range(n):
        ans = f"첫째 {i + 1}호 문서의 문장은 한국어로 충분히 길게 쓴 평서문이며 내용은 서로 다릅니다. {middle(i)} 셋째 {i + 1}호 문서의 문장은 한국어로 충분히 길게 쓴 평서문이며 내용은 서로 다릅니다."
        recs.append({"query_id": f"g{i}", "domain": "general", "question": "질문 문장은 한국어로 충분히 길게 쓴 평서문이며 내용은 서로 다릅니다.", "answer": ans, "metadata": {"language": "korean"}})
    p.write_text(json.dumps(recs, ensure_ascii=False), encoding="utf-8")
    return root


def _never_joins_first_and_third(out: Path, skip_doc: str = "") -> int:
    recs = [r for r in read_lines(out, KNOW) if not (skip_doc and r["doc_id"].startswith(skip_doc))]
    joined = [r for r in recs if "첫째" in r["text"] and "셋째" in r["text"]]
    assert recs and not joined, [r["text"] for r in joined][:2]
    return len(recs)


def test_bundle_never_joins_sentences_across_an_excluded_sentence(tmp_path):
    """5R DTC5-01: 「첫째 · (제외됨) · 셋째」가 한 묶음이 되지 않는다 — 제외된 문장(여기서는 미등재 영어)을 건너뛰어 앞뒤를 잇지 않는다."""
    root = _gap_root(tmp_path, 40, lambda i: f"둘째 {i + 1}호 문서에는 Zzyzx Qwertyuiop 같은 미등재 영어가 들어 있어 제외되는 문장입니다.")
    out = tmp_path / "out"
    run(opts(root, out, sources=[KNOW]), log=lambda m: None)
    _never_joins_first_and_third(out)


def test_bundle_never_joins_sentences_across_a_duplicate_removed_sentence(tmp_path):
    """5R: 중복 제거로 빠진 문장도 같은 원칙이다 — 가운데 문장이 앞 문서와 같아 빠진 문서에서 첫째·셋째가 한 묶음이 되지 않는다."""
    mid = "둘째 문장은 모든 문서에 똑같이 들어 있어 첫 문서 말고는 중복으로 빠지는 한국어 평서문이며 내용은 같습니다."
    root = _gap_root(tmp_path, 40, lambda i: mid)
    out = tmp_path / "out"
    run(opts(root, out, sources=[KNOW]), log=lambda m: None)
    st = json.loads((out / KNOW / "stats.json").read_text(encoding="utf-8"))
    assert st["excluded"]["dup"]["n"] >= 30                      # 중복으로 빠졌는지 먼저 확인
    _never_joins_first_and_third(out, skip_doc="g0-")            # g0 은 가운뎃 문장이 살아남은 첫 문서라 연속이다


def test_contiguous_sentences_are_still_joined(tmp_path):
    """대조군: 가운데 문장이 제외되지 않으면(연속이면) 첫째·둘째·셋째가 한 묶음으로 이어 붙는다 — 연속한 문장은 종전대로 묶는다."""
    root = _gap_root(tmp_path, 40, lambda i: f"둘째 {i + 1}호 문서의 문장도 한국어로 충분히 길게 쓴 평서문이며 내용은 서로 다릅니다.")
    out = tmp_path / "out"
    run(opts(root, out, sources=[KNOW]), log=lambda m: None)
    recs = read_lines(out, KNOW)
    assert any("첫째" in r["text"] and "둘째" in r["text"] and "셋째" in r["text"] for r in recs)
