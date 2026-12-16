"""화자 선별 — 게이트·순도·성별·중복 제거·층화 선택·사후 검증 루프·보정 통계 (LLD §16-4)."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from lib.speaker_select import config as C
from lib.speaker_select import select as S


def cfg(**over):
    return C.load(overrides=over or None)


def good_res(**kw):
    r = dict(error=None, lead_quiet=0.3, trail_quiet=0.3, lead_quiet_strict=0.3, trail_quiet_strict=0.3,
             pre_gap=0.05, post_gap=0.05, head_burst=False, tail_burst=False,
             trim_dur=7.0, max_gap=0.3, speech_ratio=0.95, clip_ratio=0.0, peak_run=0.0, lufs=-20.0,
             syl_per_sec=6.0, ovrl=3.3, sig=3.6, bak=4.0)
    r.update(kw)
    return r


def test_gate_pass_and_each_reason():
    c = cfg(audio={"edge_mode": "floor"})
    assert S.gate_clip(good_res(), c) == []
    assert S.gate_clip({"error": "load:X"}, c) == ["오류:load:X"]
    cases = {"앞잘림": dict(lead_quiet=0.02), "끝잘림": dict(trail_quiet=0.0), "앞머리소리": dict(head_burst=True),
             "꼬리소리": dict(tail_burst=True),
             "다듬은길이": dict(trim_dur=3.0), "내부무음": dict(max_gap=1.5), "발화비율": dict(speech_ratio=0.5),
             "클리핑": dict(clip_ratio=0.01), "음량": dict(lufs=-50.0), "발화속도": dict(syl_per_sec=12.0),
             "DNSMOS": dict(bak=2.0)}
    for reason, kw in cases.items():
        assert S.gate_clip(good_res(**kw), c) == [reason], reason
    assert S.gate_clip(good_res(pre_gap=0.5), c) == ["앞머리소리"]
    assert S.gate_clip(good_res(post_gap=0.9), c) == ["꼬리소리"]
    strict = cfg(audio={"edge_mode": "strict"})
    assert S.gate_clip(good_res(), cfg()) == ["오류:경계프로파일없음"]           # prof 모드인데 프로파일 없음
    assert S.gate_clip(good_res(trail_quiet_strict=0.0), strict) == ["끝잘림"]
    assert S.gate_clip(good_res(trail_quiet_strict=0.0), c) == []


def test_split_mixed():
    rng = np.random.default_rng(0)
    a = np.array([basis(0, eps=0.0)] * 6, np.float32) + rng.normal(0, 0.05, (6, 12)).astype(np.float32)
    b = np.array([basis(1, eps=0.0)] * 3, np.float32) + rng.normal(0, 0.05, (3, 12)).astype(np.float32)
    mask, between, tie = S.split_mixed(np.vstack([a, b]), 0.2, 0.55)
    assert mask is not None and mask[:6].all() and not mask[6:].any() and between < 0.3 and not tie
    m2, _, _ = S.split_mixed(a, 0.2, 0.55)                        # 한 사람 → 혼합 아님
    assert m2 is None
    m3, _, tie3 = S.split_mixed(np.vstack([a[:3], b]), 0.2, 0.55)  # 동수
    assert m3 is not None and tie3
    assert S.split_mixed(a[:3], 0.2, 0.55)[0] is None             # 표본 부족
    assert S.split_mixed(np.vstack([a, b[:1]]), 0.2, 0.55)[0] is None   # 소수 군집 너무 작음


def test_clip_score_weights():
    w = {"ovrl": 1.0, "sig": 0.0, "cer": -10.0, "purity": 1.0, "complete": 0.5}
    s = S.clip_score(good_res(ovrl=3.0), {"max_cer": 0.02, "complete": True}, 0.8, w)
    assert s == pytest.approx(3.0 - 0.2 + 0.8 + 0.5)


def unitv(*xs):
    v = np.array(xs, np.float32)
    return v / np.linalg.norm(v)


def test_purity_leave_one_out_and_outlier():
    e = np.stack([unitv(1, 0.05, 0), unitv(1, -0.05, 0), unitv(1, 0, 0.05), unitv(0, 1, 0)])
    cos, med, cen = S.purity(e)
    assert cos[3] < 0.5 < cos[0]
    assert np.linalg.norm(cen) == pytest.approx(1.0, abs=1e-5)
    ref = S.refined_centroid(e, cos, 0.5)
    assert ref[0] > 0.99
    one_cos, one_med, _ = S.purity(e[:1])
    assert np.isnan(one_cos[0]) and np.isnan(one_med)
    assert S.refined_centroid(e[:2], np.array([-1.0, -1.0]), 0.5)[0] > 0.9   # 통과 없으면 전체


def test_assign_gender_and_targets():
    assert S.assign_gender([0.9, 0.95], 0.8) == ("F", pytest.approx(0.925))
    assert S.assign_gender([0.05], 0.8)[0] == "M"
    assert S.assign_gender([0.5], 0.8)[0] == "U"
    assert S.assign_gender([], 0.8)[0] == "U"
    assert S.gender_targets(10, Counter(), 0.5) == {"F": 5, "M": 5}
    # 누적 기준: 기존 F 8, M 2 → 20명 중 여성 10 목표 → 이번 F 2, M 8
    assert S.gender_targets(10, Counter({"F": 8, "M": 2}), 0.5) == {"F": 2, "M": 8}
    assert S.gender_targets(4, Counter({"F": 0, "M": 20}), 0.5) == {"F": 4, "M": 0}


def spk(key, group, gender, score, vec, vvec=None, existing=False):
    p = unitv(*vec)
    return S.Speaker(key=key, group=group, gender=gender, score=score, emb_p=p,
                     emb_v=unitv(*(vvec or vec)), existing=existing, payload={"platform": "radio", "source": "x"})


def basis(i, n=12, eps=0.0):
    v = np.full(n, eps, np.float32)
    v[i] = 1.0
    return tuple(v)


def test_greedy_dedup_cross_and_same_group_keeps_best():
    c = cfg(dedup={"rule": "union", "thr_primary": 0.9, "thr_verify": 0.9})
    pool = [spk("a", "g1", "F", 5.0, basis(0)), spk("a2", "g2", "F", 4.0, basis(0)),   # 다른 그룹 같은 사람
            spk("a3", "g1", "F", 3.0, basis(0)),                                        # 같은 그룹 분할 ID
            spk("b", "g1", "M", 4.5, basis(1)), spk("c", "g3", "M", 1.0, basis(2))]
    chosen, st = S.greedy_select(pool, [], c, 3)
    assert [s.key for s in chosen] == ["a", "b", "c"]
    assert st["dup_dropped"] == 2 and st["dup_cross_group"] == 1 and st["dup_same_group"] == 1


def test_greedy_dup_by_verify_model_only():
    c = cfg(dedup={"rule": "union", "thr_primary": 0.95, "thr_verify": 0.9})
    pool = [spk("a", "g1", "F", 2.0, basis(0), basis(5)), spk("b", "g2", "M", 1.5, basis(1), basis(5)),
            spk("m", "g3", "M", 1.0, basis(2))]
    chosen, st = S.greedy_select(pool, [], c, 2)
    assert {s.key for s in chosen} == {"a", "m"} and st["dup_dropped"] == 1


def test_greedy_group_cap_and_gender_strata_fill():
    c = cfg(select={"group_cap": 1}, dedup={"rule": "union", "thr_primary": 0.9, "thr_verify": 0.9},
            gender={"stratify": True})
    pool = [spk(f"f{i}", "g1" if i < 2 else f"h{i}", "F", 10 - i, basis(i)) for i in range(4)]
    pool += [spk("m0", "gm", "M", 1.0, basis(8)), spk("u0", "gu", "U", 9.0, basis(9))]
    chosen, st = S.greedy_select(pool, [], c, 4)
    assert st["targets"] == {"F": 2, "M": 2}
    keys = [s.key for s in chosen]
    assert "f1" not in keys and "u0" not in keys and "m0" in keys       # 그룹 상한·U 제외
    assert st["shortfall"] == {"F": 0, "M": 1} and len(chosen) == 4     # 여성으로 채움
    c2 = cfg(gender={"fill_with_other_gender": False, "stratify": True},
             dedup={"rule": "union", "thr_primary": 0.9, "thr_verify": 0.9})
    ch2, st2 = S.greedy_select(pool, [], c2, 4)
    assert len(ch2) == 3 and st2["shortfall"]["M"] == 1


def test_greedy_allow_unknown():
    c = cfg(gender={"allow_unknown": True}, dedup={"rule": "union", "thr_primary": 0.9, "thr_verify": 0.9})
    chosen, _ = S.greedy_select([spk("u", "g", "U", 1.0, basis(0))], [], c, 1)
    assert [s.key for s in chosen] == ["u"]


def test_greedy_against_existing_set():
    c = cfg(dedup={"rule": "union", "thr_primary": 0.9, "thr_verify": 0.9}, gender={"stratify": True})
    ex = [spk("spk000001", "old", "F", 3.0, basis(0), existing=True)]
    pool = [spk("n1", "g1", "F", 5.0, basis(0)), spk("n2", "g2", "M", 1.0, basis(1))]
    chosen, st = S.greedy_select(pool, ex, c, 2)
    assert [s.key for s in chosen] == ["n2"] and st["dup_vs_existing"] == 1
    assert st["targets"] == {"F": 1, "M": 1}      # 누적 3명 중 여성 1.5→2 목표, 기존 F 1


def test_pair_violations_and_near_sorted():
    sel = [spk("a", "g", "F", 1, basis(0)), spk("b", "g", "F", 1, basis(0, eps=0.05)),
           spk("c", "g", "F", 1, (1, 1.2) + (0,) * 10), spk("d", "g", "F", 1, basis(3))]
    rule = S.DupRule({"rule": "union", "thr_primary": 0.9, "thr_verify": 0.9})
    over, near = S.pair_matrix_violations(sel, rule, 0.5)
    assert (0, 1) in {(i, j) for i, j, _, _ in over}
    assert near and all(max(cp, cv) < 0.9 for _, _, cp, cv in near)
    assert S.pair_matrix_violations(sel[:1], rule, 0.1) == ([], [])
    ex = [spk("x", "g", "F", 1, basis(0), existing=True), spk("y", "g", "F", 1, basis(0), existing=True)]
    assert S.pair_matrix_violations(ex, rule, 0.1)[0] == []               # 기존-기존 쌍 제외
    near_m = [max(float(rule.margin(cp, cv)), -9) for _, _, cp, cv in near]
    assert near_m == sorted(near_m, reverse=True)                         # 임계에 가까운 순


def test_dup_rule_fused_vs_union():
    f = S.DupRule({"rule": "fused", "thr_primary": 0.7, "thr_verify": 0.6, "thr_fused": 0.74, "fused_weights": [0.5, 0.5]})
    u = S.DupRule({"rule": "union", "thr_primary": 0.7, "thr_verify": 0.6})
    assert f.margin(0.8, 0.5) < 0 <= u.margin(0.8, 0.5)                   # 한 모델만 높음: union 은 중복, fused 는 아님
    assert f.margin(0.8, 0.7) >= 0
    with pytest.raises(ValueError):
        S.DupRule({"rule": "x", "thr_primary": 0.7, "thr_verify": 0.6})
    c = cfg(dedup={"rule": "fused", "thr_fused": 0.9})
    pool = [spk("a", "g1", "F", 2.0, basis(0), basis(5)), spk("b", "g2", "M", 1.5, basis(0), basis(6)),
            spk("m", "g3", "M", 1.0, basis(2))]
    chosen, st = S.greedy_select(pool, [], c, 2)
    assert {x.key for x in chosen} == {"a", "b"} and st["rule"] == "fused"   # primary 만 같음 → fused 0.5 < 0.9


def test_verify_loop_converges_and_replaces(monkeypatch):
    c = cfg(dedup={"rule": "union", "thr_primary": 0.9, "thr_verify": 0.9, "max_verify_iter": 5})
    pool = [spk("a", "g1", "F", 3.0, basis(0)), spk("b", "g2", "M", 2.0, basis(1)),
            spk("c", "g3", "M", 1.0, basis(2))]
    chosen, st, near = S.verify_loop(pool, [], c, 2)
    assert st["converged"] and st["verify_history"][0]["violations"] == 0
    # 검증 단계가 초과 쌍을 찾으면(선택 규칙과 다른 재계산 결과를 가정) 낮은 점수를 예비로 교체한다
    real = S.pair_matrix_violations
    calls = {"n": 0}

    def fake(sel, *a):
        calls["n"] += 1
        if calls["n"] == 1:
            return [(0, 1, 0.95, 0.95)], []
        return real(sel, *a)

    monkeypatch.setattr(S, "pair_matrix_violations", fake)
    chosen, st, _ = S.verify_loop(pool, [], c, 2)
    assert [h["violations"] for h in st["verify_history"]] == [1, 0]
    assert {s.key for s in chosen} == {"a", "c"}


def test_verify_loop_not_converged(monkeypatch):
    c = cfg(dedup={"rule": "union", "thr_primary": 0.9, "thr_verify": 0.9, "max_verify_iter": 2})
    pool = [spk("a", "g1", "F", 3.0, basis(0)), spk("b", "g2", "M", 2.0, basis(1)),
            spk("c", "g3", "M", 1.5, basis(2)), spk("d", "g4", "M", 1.0, basis(3))]
    monkeypatch.setattr(S, "pair_matrix_violations",
                        lambda sel, *a: ([(0, 1, 0.99, 0.99)], []) if len(sel) > 1 else ([], []))
    _, st, _ = S.verify_loop(pool, [], c, 2)
    assert st["converged"] is False and len(st["verify_history"]) == 2


def test_eer_threshold_and_histogram():
    rng = np.random.default_rng(0)
    same, diff = rng.normal(0.8, 0.05, 2000), rng.normal(0.2, 0.05, 2000)
    eer, thr = S.eer_threshold(same, diff)
    assert eer < 0.01 and 0.3 < thr < 0.7
    assert np.isnan(S.eer_threshold(np.array([]), diff)[0])
    h = S.histogram(np.array([0.1, 0.5, 2.0]), bins=4, lo=0, hi=1)
    assert sum(h["counts"]) == 3 and len(h["edges"]) == 5


def test_calibration_samplers():
    rng = np.random.default_rng(0)
    embs = {"a": np.stack([unitv(*basis(0, eps=0.1))] * 4), "b": np.stack([unitv(*basis(1, eps=0.1))] * 4),
            "c": np.stack([unitv(*basis(2, eps=0.1))])}
    groups = {"a": "g1", "b": "g2", "c": "g1"}
    same, diff = S.group_clip_pairs(embs, groups, rng, 500)
    assert same.size == 12 and np.all(same > 0.99) and diff.size > 0 and np.all(diff < 0.5)
    split = S.split_half_centroids(embs)
    assert split.size == 2 and np.all(split > 0.99)
    cc = S.cross_group_centroids({k: S.unit(v.sum(0)) for k, v in embs.items()}, groups, rng, 500)
    assert cc.size > 0 and np.all(cc < 0.5)
    assert S.cross_group_centroids({"a": embs["a"][0]}, groups, rng).size == 0
    assert S.group_clip_pairs({}, {}, rng)[0].size == 0


def test_summarize():
    sel = [spk("a", "g1", "F", 1, basis(0)), spk("b", "g1", "M", 1, basis(1)), spk("c", "g2", "M", 1, basis(2))]
    s = S.summarize(sel)
    assert s["n"] == 3 and s["groups"] == 2 and s["max_per_group"] == 2 and s["gender"] == {"M": 2, "F": 1}
    assert S.summarize([])["max_per_group"] == 0


def test_quiet_runs_from_prof_and_sensitivity():
    prof = {"pre": [-20, -45, -45, -45, -30, -12], "post": [-15, -42, -42, -10] + [-50] * 20}
    lead, trail = S.quiet_runs_from_prof(prof, -40)
    assert lead == pytest.approx(0.03) and trail == pytest.approx(0.02)       # 경계에 붙은 연속 조용 구간만
    assert S.quiet_runs_from_prof(prof, -25) == (pytest.approx(0.04), pytest.approx(0.02))
    c = cfg(audio={"edge_mode": "floor"})
    rows = [dict(good_res(), role="candidate", clip_uid="a", edge_prof={"pre": [-50] * 20, "post": [-50] * 20}),
            dict(good_res(), role="candidate", clip_uid="b", edge_prof={"pre": [-50] * 3, "post": [-33] * 20}),
            dict(good_res(bak=1.0), role="candidate", clip_uid="c", edge_prof={"pre": [-50] * 20, "post": [-50] * 20}),
            {"role": "anchor", "clip_uid": "x"}]
    recs = {"a": {"speaker_key": "s1"}, "b": {"speaker_key": "s2"}, "c": {"speaker_key": "s3"}}
    sens = {(x["rel_db"], x["min_quiet_sec"]): x for x in S.edge_sensitivity(rows, recs, c)}
    assert sens[(-40, 0.1)]["clips"] == 1 and sens[(-30, 0.05)]["clips"] == 1 and sens[(-30, 0.1)]["clips"] == 1
    assert sens[(-30, 0.05)]["speakers"] == 1



def test_greedy_no_stratify_takes_by_score_any_gender():
    c = cfg(dedup={"rule": "union", "thr_primary": 0.9, "thr_verify": 0.9})       # 기본 stratify=false
    pool = [spk("m1", "g1", "M", 5.0, basis(0)), spk("m2", "g2", "M", 4.0, basis(1)),
            spk("u1", "g3", "U", 3.0, basis(2)), spk("f1", "g4", "F", 1.0, basis(3))]
    chosen, st = S.greedy_select(pool, [], c, 3)
    assert [s.key for s in chosen] == ["m1", "m2", "u1"] and st["targets"] == {} and st["shortfall"] == {"total": 0}



def prof_res(pre, post, **kw):
    return good_res(sr=24000, vad_onset=1.0, vad_offset=8.0, edge_prof={"pre": pre, "post": post}, **kw)


def test_prof_edges_and_gate():
    from lib.speaker_select.analysis import prof_edges

    r = prof_res([-50] * 30 + [-15] * 5, [-12] * 3 + [-30] * 10 + [-5])
    e = prof_edges(r, -20.0, 0.15)
    assert e["pre_gap"] == pytest.approx(0.05) and e["lead_quiet"] == pytest.approx(0.30)
    assert e["post_gap"] == pytest.approx(0.03) and e["trail_quiet"] == pytest.approx(0.10)
    assert e["trim"] == [int((100 - 5 - 15) * 240), int((800 + 3 + 10) * 240)]
    c = cfg()                                         # 기본 = prof, −20 dB, 0.05 s
    assert S.gate_clip(r, c) == []
    assert S.gate_clip(prof_res([-15] * 40, [-50] * 20), c) == ["앞잘림", "앞머리소리"]
    assert S.gate_clip(prof_res([-50] * 20, [-15] * 3 + [-50] * 2 + [-15]), c) == ["끝잘림"]
    assert S.gate_clip(prof_res([-50] * 20, [-50] * 20, head_burst=True), c) == ["앞머리소리"]


def test_human_overrides_in_greedy_and_verify():
    c = cfg(dedup={"rule": "union", "thr_primary": 0.9, "thr_verify": 0.9})
    pool = [spk("a", "g1", "F", 3.0, basis(0)), spk("b", "g2", "M", 2.0, basis(1)),
            spk("c", "g3", "M", 1.0, basis(0))]                             # c 는 점수상 a 와 중복
    human = {"a": {"b": "same", "c": "diff"}, "b": {"a": "same"}, "c": {"a": "diff"}}
    chosen, st = S.greedy_select(pool, [], c, 3, human=human)
    assert [x.key for x in chosen] == ["a", "c"]                            # b 강제 합침, c 강제 분리
    assert st["human_same_applied"] == 1 and st["human_diff_applied"] == 1
    rule = S.DupRule(c["dedup"])
    over, _ = S.pair_matrix_violations(pool, rule, 0.1, human)
    assert {(i, j) for i, j, _, _ in over} == {(0, 1)}                      # a-b 초과(같음), a-c 제외(다름)
    chosen2, st2, _ = S.verify_loop(pool, [], c, 3, human)
    assert [x.key for x in chosen2] == ["a", "c"] and st2["converged"]


def test_phone_metrics():
    from scipy.signal import butter, sosfilt

    from lib.speaker_select.phone import band_metrics, is_phone_like

    rng = np.random.default_rng(0)
    wide = rng.normal(0, 0.1, 24000).astype(np.float32)
    narrow = sosfilt(butter(16, 3300, fs=24000, output="sos"), wide).astype(np.float32)
    mw, mn = band_metrics(wide, 24000), band_metrics(narrow, 24000)
    assert mw["hi_minus_mid_db"] > -5 and mn["hi_minus_mid_db"] < -30 and mn["drop_3k_vs_4k_db"] > 20
    assert is_phone_like(mn, -30) and not is_phone_like(mw, -30) and not is_phone_like({"hi_minus_mid_db": None}, -30)
    assert band_metrics(np.zeros(10, np.float32), 24000)["hi_minus_mid_db"] is None


def _spk(key, group, v, existing=False, score=1.0):
    v = np.asarray(v, np.float32)
    v = v / np.linalg.norm(v)
    return S.Speaker(key=key, group=group, gender="F", score=score, emb_p=v, emb_v=v, existing=existing)


def test_group_cap_counts_existing_speakers():
    """그룹(채널) 상한은 기존 셋 화자까지 센다 — 예시 데이터의 같은 채널에서 이어 뽑을 때 실제로 걸린다."""
    c = cfg(select={"group_cap": 2})
    existing = [_spk("spk000001", "g", [1, 0, 0, 0], True), _spk("spk000002", "g", [0, 1, 0, 0], True)]
    new = [_spk("n1", "g", [0, 0, 1, 0], score=2.0), _spk("n2", "h", [0, 0, 0, 1])]
    chosen, st = S.greedy_select(new, existing, c, 10)
    assert [s.key for s in chosen] == ["n2"] and st["cap_skipped"] == 1
    chosen2, _ = S.greedy_select(new, [], c, 10)                                       # 대조군: 기존 없으면 둘 다
    assert {s.key for s in chosen2} == {"n1", "n2"}


def test_dup_boundary_margin_zero_is_duplicate():
    """여유(margin) 가 정확히 0 이면 중복이다(≥ 0). 대조군: 임계를 조금 올리면 중복 아님."""
    a = _spk("spk000001", "g", [1.0, 0.0], True)
    b = _spk("n1", "h", [0.5, np.sqrt(0.75)])                                           # a·b = 0.5 (두 모델 같음)
    c = cfg(dedup={"thr_fused": 0.5})
    assert float(S.DupRule(c["dedup"]).margin(0.5, 0.5)) == 0.0
    chosen, st = S.greedy_select([b], [a], c, 10)
    assert chosen == [] and st["dup_vs_existing"] == 1
    chosen2, _ = S.greedy_select([b], [a], cfg(dedup={"thr_fused": 0.5001}), 10)
    assert [s.key for s in chosen2] == ["n1"]


def test_default_dedup_rule_pinned():
    """사람 결정(2026-09-30·10-01): 동일 인물 = 융합(0.5·cp + 0.5·cv) ≥ 0.74. 기본값이 몰래 바뀌지 않게 고정."""
    d = cfg()["dedup"]
    assert (d["rule"], d["fused_weights"], d["thr_fused"]) == ("fused", [0.5, 0.5], 0.74)
