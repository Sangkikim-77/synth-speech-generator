"""DPM 텍스트 정제 — 길이 묶기(경계·재현성·정렬)·est_sec·긴 문장 쉼표 분할·JSON 스트리밍·통계/표본 (순수 함수)."""

from __future__ import annotations

import json
import random

import pytest

from lib.text_clean.bundle import Sent, bundle_paragraph, count_syllables, est_sec, make_rng, split_long
from lib.text_clean.config import CleanConfig
from lib.text_clean.jsonstream import iter_json_array
from lib.text_clean.stats import Reservoir, Stats, est_bin, merge_samples
from lib.text_clean.translit import Translit, load_dict

CFG = CleanConfig()
TR = Translit(load_dict(["en_translit_seed.tsv"]))


def sent(sec: float, tag: str = "문장") -> Sent:
    """est 가 sec 인 가짜 문장(pron 음절 수 = sec × 6.2 반올림)."""
    n = round(sec * CFG.syl_per_sec)
    pron = "가" * n
    return Sent(f"{tag}{n}", pron, est_sec(pron, CFG.syl_per_sec))


def flat(bundles) -> list[str]:
    return [s.text for b in bundles for s in b]


# ------------------------------------------------------------------ est_sec
def test_est_sec_is_syllables_over_rate():
    """est_sec = pron 음절 수 ÷ 6.2 (공백·부호 제외)."""
    assert count_syllables("안녕 하세요, 반갑습니다!") == 10
    assert est_sec("가" * 62, 6.2) == pytest.approx(10.0)


# ------------------------------------------------------------------ 묶기
def test_all_bundles_within_range_and_every_sentence_accounted_for():
    """모든 묶음은 [1.5, 30]초, 입력 문장은 묶음 또는 제외 중 정확히 한 곳에(순서 보존)."""
    rng = random.Random(7)
    units = [sent(rng.uniform(0.3, 12.0), f"s{i}_") for i in range(300)]
    bundles, dropped = bundle_paragraph(units, make_rng(1, "doc", 0), CFG)
    assert bundles
    for b in bundles:
        total = sum(s.est for s in b)
        assert CFG.min_sec <= total <= CFG.max_sec + 1e-9
    assert sorted(flat(bundles) + [s.text for s in dropped]) == sorted(s.text for s in units)
    # 순서 보존: 묶음에 들어간 문장들은 입력 순서의 부분열
    texts = flat(bundles)
    order = [s.text for s in units]
    assert texts == [t for t in order if t in set(texts)]


def test_never_crosses_30_seconds_when_adding_next_sentence():
    """다음 문장을 더하면 30초를 넘는 경우 그 앞에서 끊는다."""
    units = [sent(20.0, "a"), sent(20.0, "b"), sent(20.0, "c")]
    bundles, dropped = bundle_paragraph(units, random.Random(0), CFG)
    assert not dropped
    assert all(len(b) == 1 for b in bundles)


def test_short_tail_attached_to_previous_bundle():
    """문단 끝에 남은 1.5초 미만 조각은 앞 묶음에 붙인다."""
    class FixedRng(random.Random):
        def uniform(self, a, b):   # 목표 길이를 항상 10초로
            return 10.0
    units = [sent(10.0, "a"), sent(0.8, "t")]
    bundles, dropped = bundle_paragraph(units, FixedRng(), CFG)
    assert not dropped
    assert len(bundles) == 1 and [s.text for s in bundles[0]] == [units[0].text, units[1].text]


def test_short_tail_excluded_when_attaching_would_exceed_30s():
    """붙여서 30초를 넘으면 단독으로 두되 1.5초 미만이므로 제외한다."""
    class FixedRng(random.Random):
        def uniform(self, a, b):
            return 29.5
    units = [sent(29.5, "a"), sent(1.0, "t")]
    bundles, dropped = bundle_paragraph(units, FixedRng(), CFG)
    assert [s.text for s in dropped] == [units[1].text]
    assert len(bundles) == 1 and len(bundles[0]) == 1


def test_paragraph_shorter_than_min_is_excluded():
    """문단 전체가 1.5초 미만이면 붙일 앞 묶음이 없어 제외."""
    bundles, dropped = bundle_paragraph([sent(0.5, "a"), sent(0.4, "b")], random.Random(0), CFG)
    assert bundles == [] and len(dropped) == 2


def test_tail_at_or_above_min_stands_alone():
    """남은 조각이 1.5초 이상이면 단독 묶음."""
    class FixedRng(random.Random):
        def uniform(self, a, b):
            return 10.0
    bundles, dropped = bundle_paragraph([sent(10.0, "a"), sent(2.0, "t")], FixedRng(), CFG)
    assert len(bundles) == 2 and not dropped


def test_targets_drawn_uniformly_between_min_and_max():
    """목표 길이는 [1.5, 30] 균등: 많은 묶음의 평균이 중간값 근처이고 넓게 퍼진다(문장 1초 단위로 촘촘히)."""
    units = [sent(1.0, f"s{i}_") for i in range(20000)]
    bundles, _ = bundle_paragraph(units, random.Random(3), CFG)
    secs = [sum(s.est for s in b) for b in bundles]
    assert 12 < sum(secs) / len(secs) < 20
    assert min(secs) < 4 and max(secs) > 26


def test_target_range_arguments_are_min_and_max_sec():
    """목표 길이는 정확히 uniform(min_sec, max_sec) 로 뽑는다 — 묶음 시작마다 한 번씩(상수를 바꾸면 따라간다)."""
    calls: list[tuple[float, float]] = []

    class SpyRng(random.Random):
        def uniform(self, a, b):
            calls.append((a, b))
            return 5.0
    cfg = CFG.replace(min_sec=2.0, max_sec=25.0)
    bundles, _ = bundle_paragraph([sent(5.0, f"s{i}_") for i in range(4)], SpyRng(), cfg)
    assert len(bundles) == 4 and set(calls) == {(2.0, 25.0)} and len(calls) == 5   # 처음 1회 + 묶음 닫을 때마다 1회


def test_first_occurrence_mask_keeps_earliest():
    """중복 제거 마스크: 같은 값은 입력 순서상 가장 앞의 것만 남는다."""
    import numpy as np

    from lib.text_clean.runner import _first_occurrence
    a = np.array([5, 3, 5, 3, 7, 5], dtype=np.uint64)
    assert _first_occurrence(a).tolist() == [True, True, False, False, True, False]
    assert _first_occurrence(np.zeros(0, np.uint64)).tolist() == []


def test_reproducible_with_same_seed_and_different_across_seeds():
    """같은 (시드, 문서, 문단)이면 결과 동일(재현), 시드가 다르면 달라진다."""
    units = [sent(2.0 + (i % 5), f"s{i}_") for i in range(80)]
    a, _ = bundle_paragraph(units, make_rng(1, "docA", 0), CFG)
    b, _ = bundle_paragraph(units, make_rng(1, "docA", 0), CFG)
    c, _ = bundle_paragraph(units, make_rng(2, "docA", 0), CFG)
    d, _ = bundle_paragraph(units, make_rng(1, "docB", 0), CFG)
    cut = lambda bs: [len(x) for x in bs]   # noqa: E731
    assert cut(a) == cut(b)
    assert cut(a) != cut(c) and cut(a) != cut(d)


def test_make_rng_is_process_independent():
    """난수기 시드는 해시(PYTHONHASHSEED 무관)로 정해져 값이 고정이다."""
    assert make_rng(1, "x", 0).random() == make_rng(1, "x", 0).random()
    assert make_rng(1, "x", 0).random() != make_rng(1, "x", 1).random()


def test_text_and_pron_stay_aligned_by_sentence():
    """묶음의 text 와 pron 은 같은 문장 경계 — 문장 수가 같고 순서가 같다."""
    units = [Sent(f"텍스트{i}", "가나다라마바사아" * (1 + i % 3), est_sec("가나다라마바사아" * (1 + i % 3), 6.2)) for i in range(40)]
    bundles, _ = bundle_paragraph(units, random.Random(5), CFG)
    for b in bundles:
        assert " ".join(s.text for s in b).count("텍스트") == len(b)
        assert len(" ".join(s.pron for s in b).split(" ")) == len(b)


# ------------------------------------------------------------------ 긴 문장 쉼표 분할
def test_split_long_splits_at_commas_and_aligns_text_and_pron():
    """30초 넘는 문장은 쉼표 자리에서 나누고 text/pron 을 같은 경계로 만든다."""
    clause = "이것은 상당히 길게 이어지는 한 절의 문장입니다 " * 3 + "라고 합니다"
    text = ", ".join([clause] * 6) + "."
    from lib.text_clean.tn import to_pron
    pron = to_pron(text, TR).pron
    s = Sent(text, pron, est_sec(pron, CFG.syl_per_sec))
    assert s.est > CFG.max_sec
    pieces = split_long(s, TR, CFG)
    assert pieces and len(pieces) >= 2
    for p in pieces:
        assert p.est <= CFG.max_sec
        assert not p.text.endswith(",")
        assert p.text.count(",") == p.pron.count(",")        # 정렬: 쉼표 개수(문장 경계)가 같다
    assert " ".join(p.text for p in pieces).replace(" ", "") .startswith(clause.replace(" ", ""))


def test_split_long_never_starts_a_piece_with_a_josa():
    """쉼표 자리에서 나누다 조사로 시작하는 절(「에 대해 …」)이 새 조각의 첫머리가 되면 앞이 잘린 글이 된다 — 그런 자리에서는 나누지 않고 그 문장을 too_long 으로 돌려보낸다(2R DTC2-06)."""
    unit = "가나다라마바사아자차카타파하"
    a = unit * 6 + "가나다라마바"                     # 약 14.5 초
    bad = Sent(f"{a}, {a}, 에 대해 {unit}.", "", 40.0)
    assert split_long(bad, TR, CFG) is None
    ok = Sent(f"{a}, {a}, 그 문제에 대해 {unit}.", "", 40.0)    # 대조군: 조사가 아닌 낱말로 시작하는 절은 그대로 나눈다
    pieces = split_long(ok, TR, CFG)
    assert pieces is not None and len(pieces) == 2 and pieces[1].text.startswith("그 문제에")


def test_split_long_returns_none_when_a_clause_is_still_too_long():
    """쉼표로도 못 나누면(절 하나가 30초 초과) None."""
    clause = "아주 긴 절 " * 60
    text = clause + ", 짧은 절입니다."
    from lib.text_clean.tn import to_pron
    pron = to_pron(text, TR).pron
    assert split_long(Sent(text, pron, est_sec(pron, 6.2)), TR, CFG) is None


def test_split_long_none_without_commas():
    """쉼표가 없으면 None."""
    assert split_long(Sent("가나다 " * 100, "가나다 " * 100, 99.0), TR, CFG) is None


# ------------------------------------------------------------------ JSON 스트리밍
def test_iter_json_array_across_chunk_boundaries(tmp_path):
    """청크 경계에 레코드가 걸쳐도 순서·내용이 같다(작은 청크로 강제)."""
    recs = [{"query_id": f"q{i}", "text": "한글 " * (i % 7) + '따옴표 " 와 \\ 와 ] 와 }'} for i in range(500)]
    p = tmp_path / "a.json"
    p.write_text(json.dumps(recs, ensure_ascii=False, indent=2), encoding="utf-8")
    got = list(iter_json_array(p, chunk_bytes=97))
    assert [i for i, _ in got] == list(range(500))
    assert [r for _, r in got] == recs


def test_iter_json_array_rejects_non_array(tmp_path):
    """최상위가 배열이 아니면 ValueError, 빈 배열은 0건."""
    p = tmp_path / "o.json"
    p.write_text('{"a": 1}', encoding="utf-8")
    with pytest.raises(ValueError):
        list(iter_json_array(p))
    q = tmp_path / "e.json"
    q.write_text("[ ]", encoding="utf-8")
    assert list(iter_json_array(q)) == []


# ------------------------------------------------------------------ 통계·표본
def test_est_bin_edges():
    """구간 경계: [1.5,5) [5,10) … [25,30]."""
    assert est_bin(1.49) == "<1.5" and est_bin(1.5) == "1.5-5" and est_bin(4.99) == "1.5-5" and est_bin(5.0) == "5-10"
    assert est_bin(29.99) == "25-30" and est_bin(30.0) == "25-30" and est_bin(30.01) == ">30"


def test_reservoir_is_uniform_and_mergeable():
    """저장소 표본은 상한을 지키고, 나눠 뽑아 합쳐도 전체에서 고르게 나온다(각 절반에서 비슷하게)."""
    k = 50
    r1, r2 = Reservoir(k, random.Random(1)), Reservoir(k, random.Random(2))
    for i in range(5000):
        r1.add(("a", i))
    for i in range(5000):
        r2.add(("b", i))
    merged = merge_samples([r1.to_list(), r2.to_list()], k)
    assert len(merged) == k
    n_a = sum(1 for _, it in merged if it[0] == "a")
    assert 10 <= n_a <= 40


def test_stats_roundtrip_and_merge():
    """Stats 직렬화 왕복·병합(카운터·분포·미등재 단어·표본 상한)."""
    a, b = Stats(), Stats()
    a.c["docs"] = 2
    b.c["docs"] = 3
    a.est_hist["5-10"] = 4
    b.est_hist["5-10"] = 1
    a.est_total, b.est_total = 10.0, 5.0
    a.unk["x"] = 2
    b.unk["x"] = 1
    a.samples["ex:title"] = [[0.3, {"t": 1}], [0.5, {"t": 2}]]
    b.samples["ex:title"] = [[0.1, {"t": 3}]]
    m = Stats.from_dict(a.to_dict())
    m.merge(Stats.from_dict(b.to_dict()), {"ex": 2})
    assert m.c["docs"] == 5 and m.est_hist["5-10"] == 5 and m.est_total == 15.0 and m.unk["x"] == 3
    assert [x[0] for x in m.samples["ex:title"]] == [0.1, 0.3]


# ------------------------------------------------------------------ 문서 처리기(통계 항등식·해시)
def test_sent_hash_normalizes_whitespace_only():
    """중복 제거 키: 공백 정규화만 한다(대소문자·문장부호는 다르면 다른 문장)."""
    from lib.text_clean.docproc import sent_hash
    assert sent_hash("가 나  다") == sent_hash("가 나 다") == sent_hash(" 가\t나\n다 ")
    assert sent_hash("가 나 다.") != sent_hash("가 나 다")


def test_doc_processor_accounts_for_every_unit():
    """통계 항등식: 처리기가 본 단위 수 = 제외 합 + 생존 문장 수(임의 문서에서도 깨지지 않는다)."""
    from lib.text_clean.docproc import DocProcessor
    docs = [
        "# 제목\n\n오늘은 날씨가 좋아서 산책을 했습니다. https://x.com 을 봤습니다. 가격은 1:1 입니다.\n\n| a | b |\n\nQwertyuiop 가 왔습니다.",
        "A) 보기 하나입니다.\nB) 보기 둘입니다.\n\n```\ncode\n```\n끝맺음 없는 조각",
        "",
        "한 줄짜리 정상 문장입니다.",
    ]
    st = Stats()
    p = DocProcessor(CFG, TR, st, random.Random(1))
    surv = sum(len(par) for d in docs for par in p.process(d))
    ex = sum(v for k, v in st.c.items() if k.startswith("ex."))
    assert st.c["units"] == ex + surv == ex + st.c["survivors"] and surv >= 3 and ex >= 5
    p.finish()
    assert "ex:title" in st.samples


def test_mt_suspect_is_counted_but_kept_by_default_and_excluded_on_request():
    """규칙 4: 1차는 지표만 — 번역투 의심 문장은 세고 표본에 모으되 남긴다. 옵션(mt_exclude)을 켜면 제외한다."""
    from lib.text_clean.docproc import DocProcessor
    mt = "그것은 그들에 의해 만들어졌고 이에 대해서 보여지는 것이다."
    st = Stats()
    p = DocProcessor(CFG, TR, st, random.Random(1))
    assert sum(len(par) for par in p.process(mt)) == 1
    p.finish()
    assert st.c["mt.flagged"] == 1 and st.c["mt.ind.pronoun"] == 1 and "mt" in st.samples and st.c["ex.mt_suspect"] == 0
    st2 = Stats()
    p2 = DocProcessor(CFG.replace(mt_exclude=True), TR, st2, random.Random(1))
    assert p2.process(mt) == [] and st2.c["ex.mt_suspect"] == 1 and st2.c["survivors"] == 0


def test_very_long_sentence_is_excluded_before_tn_and_long_input_is_fast():
    """방어: max_sentence_chars 를 넘는 문장은 TN 전에 too_long 으로 빠지고, 수천 문장짜리 한 덩어리도 빠르게(선형으로) 처리된다."""
    import time

    from lib.text_clean.docproc import DocProcessor
    st = Stats()
    p = DocProcessor(CFG.replace(max_sentence_chars=50), TR, st, random.Random(1))
    assert p.process("가" * 60 + "입니다. 짧은 문장입니다 정말로.") and st.c["ex.too_long"] == 1
    big = " ".join(f'그는 "문장 {i}번입니다." 라고 말했습니다. 다음 {i}번째 문장은 평범합니다.' for i in range(6000))
    t0 = time.time()
    st2 = Stats()
    DocProcessor(CFG, TR, st2, random.Random(1)).process(big)
    assert st2.c["units"] >= 10000 and time.time() - t0 < 20



def test_docproc_marks_a_survivor_after_an_excluded_unit_as_a_break():
    """5R: 제외된 문장 바로 뒤의 생존 문장은 brk=True(연속이 끊김), 연속한 생존 문장은 brk=False."""
    import random as _r

    from lib.text_clean.docproc import DocProcessor
    from lib.text_clean.stats import Stats

    text = "첫째 문장은 한국어로 충분히 길게 쓴 평서문이며 내용은 서로 다릅니다. 둘째 문장에는 Zzyzx Qwertyuiop 같은 미등재 영어가 들어 있습니다. 셋째 문장은 한국어로 충분히 길게 쓴 평서문이며 내용은 서로 다릅니다. 넷째 문장도 한국어로 충분히 길게 쓴 평서문이며 내용은 서로 다릅니다."
    out = DocProcessor(CFG, TR, Stats(), _r.Random(1)).process(text)
    flat = [s for par in out for s in par]
    assert [s.text[:2] for s in flat] == ["첫째", "셋째", "넷째"]
    assert [s.brk for s in flat] == [False, True, False]


def test_docproc_marks_only_the_first_piece_of_a_long_split_sentence_as_a_break():
    """5R: 제외 문장 뒤에 오는 긴 문장을 쉼표로 쪼갰을 때 끊김 표시는 첫 조각에만(조각끼리는 원문에서 이어져 있다)."""
    import random as _r

    from lib.text_clean.docproc import DocProcessor
    from lib.text_clean.stats import Stats

    unit = "가나다라마바사아자차카타파하"
    a = unit * 6 + "가나다라마바"
    text = f"첫째 문장은 한국어로 충분히 길게 쓴 평서문이며 내용은 서로 다릅니다. 둘째 문장에는 Zzyzx Qwertyuiop 같은 미등재 영어가 들어 있습니다. {a}, {a}, 그 문제에 대해 {unit}."
    flat = [s for par in DocProcessor(CFG, TR, Stats(), _r.Random(1)).process(text) for s in par]
    assert len(flat) == 3 and [s.brk for s in flat] == [False, True, False], [(s.text[:4], s.brk) for s in flat]
