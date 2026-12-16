'작업자의 앞 무음 줄이기'

from __future__ import annotations

import logging
from dataclasses import replace

import numpy as np
import pytest
import soundfile as sf

from lib.audio import measure, write_flac
from lib.config import PostprocessCfg
from lib.scoring import token_cap
from lib.tts.base import SynthOutput
from tests.test_audio import quiet, sil, tone
from tests.test_synth_worker import make_worker, rows, setup
from workflows import synth_worker as sw

SR = 24000
LEAD = [2, 3, 7]   # 앞 무음 1.2 s 를 내는 발화(fresh DB 의 utt_id)


def spy(w):
    """작업자 어댑터가 낸 원본 소리를 {utt_id: 배열} 로 모은다(줄이기 전 — 기대값 계산용)."""
    seen: dict[int, np.ndarray] = {}
    real = w.adapter.synthesize

    def synth(prompt, reqs, seed):
        outs = real(prompt, reqs, seed)
        for o in outs:
            if o.audio is not None:
                seen[o.utt_id] = o.audio.copy()
        return outs

    w.adapter.synthesize = synth
    return seen


def decoded(tmp_path, audio, name="x.flac") -> np.ndarray:
    """원본 float32 → 작업자와 같은 PCM_16 FLAC → 디코딩(저장 파일의 기대 모양)."""
    p = tmp_path / name
    write_flac(p, audio, SR)
    return sf.read(str(p), dtype="float32")[0]


def utts(db) -> dict[int, dict]:
    """synthesized 발화 행."""
    return {r["utt_id"]: r for r in rows(db, "SELECT * FROM utterances WHERE status='synthesized'")}


def run_batch(tmp_path, mdb, over=None, lead_ids=LEAD, **fake):
    """12 발화 1 배치를 돌려 (cfg, root, 원본 소리, worker) 를 돌려준다."""
    _, cfg, root = setup(tmp_path, mdb, n_batches=1, n_utts=12, **(over or {}))
    w = make_worker(cfg, mdb, lead_silence_utt_ids=lead_ids, **fake)
    seen = spy(w)
    assert w.run(once=True) == sw.EXIT_OK and w.outcomes == ["committed"]
    return cfg, root, seen, w


def test_worker_trims_long_lead_and_records_the_trimmed_audio(tmp_path, mdb, caplog):
    """KPI-SW-09: 앞 무음 1.2 s 발화 → 300 ms. 저장 파일은 원본에서 앞 900 ms 만 뺀 것과 **비트 동일**(말소리 구간 무변경), 정상 발화는 원본과 비트 동일.
    DB 의 길이·lead·trail·mid·피크는 줄인 소리 기준이고, est_sec·token_cap 은 합성 전 값 그대로, 싼 점수 합격, 배치 합계도 줄인 길이."""
    with caplog.at_level(logging.INFO, logger="synth_worker"):
        cfg, root, seen, w = run_batch(tmp_path, mdb)
    u = utts(mdb)
    assert len(u) == 12 and set(LEAD) <= set(u)
    for uid, r in u.items():
        stored = sf.read(str(root / r["filepath"]), dtype="float32")[0]
        full = decoded(tmp_path, seen[uid], f"{uid}.flac")
        if uid in LEAD:
            cut = len(full) - len(stored)
            assert cut == int(0.9 * SR)                                   # 1200 → 300 ms: 정확히 900 ms
            assert np.array_equal(stored, full[cut:])                     # 말소리·뒤 무음 전부 비트 동일
            assert r["lead_sil_ms"] == 300
            exp = measure(seen[uid][cut:], SR, cfg.audio)                 # 줄인 소리를 같은 함수로 잰 값 = DB 값
            assert (r["trail_sil_ms"], r["max_mid_sil_ms"]) == (exp.trail_sil_ms, exp.max_mid_sil_ms)
            assert r["peak_dbfs"] == pytest.approx(exp.peak_dbfs, abs=1e-4) and r["clip_ratio"] == pytest.approx(exp.clip_ratio)
            assert r["mid_sil_ratio"] == pytest.approx(exp.mid_sil_ratio, abs=1e-6)
        else:
            assert np.array_equal(stored, full) and r["lead_sil_ms"] == 100   # 정상 소리는 비트 단위로 변하지 않는다
        assert r["duration_sec"] == pytest.approx(len(stored) / SR, abs=1e-5)
        assert sf.info(str(root / r["filepath"])).frames == len(stored)
        # est_sec·token_cap 은 합성 전 값 그대로(길이 기반 계산을 줄인 길이로 다시 하지 않는다)
        assert r["token_cap"] == token_cap(r["est_sec"], w.tts.token_cap_stretch, w.tts.token_cap_min_sec, w.tts.codec_frame_rate_hz)
        assert r["syl_per_sec"] == pytest.approx(r["n_syllables"] / r["duration_sec"], rel=1e-5)   # 속도도 줄인 길이 기준
    b = rows(mdb, "SELECT n_ok, n_failed, audio_sec, cheap_pass_sec FROM batches")[0]
    assert (b["n_ok"], b["n_failed"]) == (12, 0)
    assert b["audio_sec"] == pytest.approx(sum(r["duration_sec"] for r in u.values()), rel=1e-5)
    assert b["cheap_pass_sec"] == pytest.approx(b["audio_sec"], rel=1e-5)   # 줄였으니 전부 싼 점수 합격 — credit 이 쌓인다
    assert w.lead_trimmed == len(LEAD)
    assert any(f"lead_trim={len(LEAD)} " in rec.getMessage() for rec in caplog.records) and any("앞 무음 줄이기 켜짐" in r.getMessage() for r in caplog.records)


def test_worker_with_trim_off_keeps_previous_behaviour(tmp_path, mdb):
    """설정 끔(enabled=false) → 종전 동작: 저장 파일 = 원본 그대로(앞 무음 1.2 s), lead 1200 → 싼 점수에서 떨어짐(credit 안 쌓임), gen_params 에 후처리 기록 없음."""
    cfg, root, seen, w = run_batch(tmp_path, mdb, over={"postprocess": {"lead_trim": {"enabled": False}}})
    u = utts(mdb)
    for uid, r in u.items():
        assert np.array_equal(sf.read(str(root / r["filepath"]), dtype="float32")[0], decoded(tmp_path, seen[uid], f"{uid}.flac"))
    assert {u[i]["lead_sil_ms"] for i in LEAD} == {1200} and w.lead_trimmed == 0
    b = rows(mdb, "SELECT audio_sec, cheap_pass_sec FROM batches")[0]
    assert b["cheap_pass_sec"] < b["audio_sec"] - 3 * 1.0              # 앞 무음 발화 3개(각 ≥ 3 s)가 싼 점수 불합격
    assert "postprocess" not in sw.gen_params(cfg, w.tts, w.adapter, None) and sw.lead_trim_params(cfg) == {}


def test_worker_without_postprocess_section_is_off(tmp_path, mdb):
    """절이 없는 옛 config(코드 기본값 PostprocessCfg()) = 끔 — 하위호환."""
    _, cfg, root = setup(tmp_path, mdb, n_batches=1, n_utts=6)
    w = make_worker(replace(cfg, postprocess=PostprocessCfg()), mdb, lead_silence_utt_ids=[2])
    assert w.run(once=True) == 0 and w.lead_trim.enabled is False and w.lead_trimmed == 0
    assert utts(mdb)[2]["lead_sil_ms"] == 1200


def test_gen_params_records_trim_settings_only_when_on(tmp_path, mdb):
    """켜면 gen_configs.params_json 에 trigger(실효값)·keep 을 싣는다(R10) — 끄면 키가 없어 되돌리면 옛 gen_config 행을 그대로 쓴다."""
    _, cfg, _ = setup(tmp_path, mdb, n_batches=0, n_utts=1)
    w = make_worker(cfg, mdb)
    assert sw.gen_params(cfg, w.tts, w.adapter, None)["postprocess"] == {"lead_trim": {"trigger_ms": 1000, "keep_ms": 300}}
    cfg2 = replace(cfg, postprocess=replace(cfg.postprocess, lead_trim=replace(cfg.postprocess.lead_trim, trigger_ms=700, keep_ms=200)))
    assert sw.lead_trim_params(cfg2) == {"postprocess": {"lead_trim": {"trigger_ms": 700, "keep_ms": 200}}}


TRIM_ON = {"postprocess": {"lead_trim": {"enabled": True, "trigger_ms": 700, "keep_ms": 100}}}


@pytest.mark.parametrize("lead_sec,over,want_lead,want_trimmed", [
    (1.0, None, 1000, 0),         # 경계: 정확히 trigger(1000 ms) — 「넘을 때만」이라 줄이지 않는다(싼 점수도 ≤ 1000 이라 통과)
    (1.02, None, 300, 1),         # 경계 바로 위 — 줄인다
    (0.8, TRIM_ON, 100, 1),       # config 로 trigger 700·keep 100 — 0.8 s > 700 → 100 ms
    (0.7, TRIM_ON, 700, 0),       # trigger 700 정확히 — 줄이지 않는다
])
def test_worker_trigger_boundary_and_custom_config(tmp_path, mdb, lead_sec, over, want_lead, want_trimmed):
    """앞 무음이 trigger 를 넘을 때만 keep 만 남긴다. 경계(= trigger)는 그대로, config 의 trigger_ms·keep_ms 를 따른다."""
    _, _, _, w = run_batch(tmp_path, mdb, over=over, lead_ids=[2], lead_silence_sec=lead_sec)
    assert utts(mdb)[2]["lead_sil_ms"] == want_lead and w.lead_trimmed == want_trimmed


def edit_outputs(w, shapes):
    """{utt_id: 소리} 로 해당 발화의 합성 결과만 바꾼다(나머지는 FakeTTS 그대로)."""
    real = w.adapter.synthesize

    def synth(prompt, reqs, seed):
        outs = real(prompt, reqs, seed)
        return [SynthOutput(o.utt_id, shapes[o.utt_id], SR, o.n_tokens, None) if o.utt_id in shapes else o for o in outs]

    w.adapter.synthesize = synth


def test_worker_all_silent_is_not_trimmed_and_still_rejected(tmp_path, mdb):
    """전부 무음(3 s)은 줄이지 않는다 — 무음 거부(R1)가 원본 길이 그대로 판정하고(에러 문자열의 길이 3.00 s), 보관 소리도 원본 길이."""
    _, cfg, root = setup(tmp_path, mdb, n_batches=1, n_utts=6)
    w = make_worker(cfg, mdb)
    edit_outputs(w, {2: quiet(3.0)})
    assert w.run(once=True) == 0
    f = rows(mdb, "SELECT error, audio_path FROM utt_failures")
    assert len(f) == 1 and f[0]["error"].startswith("silent audio: no voiced frame (duration 3.00s") and w.lead_trimmed == 0
    assert sf.info(str(root / f[0]["audio_path"])).frames == 3 * SR


def test_worker_judges_on_trimmed_audio_hidden_truncation_is_caught(tmp_path, mdb):
    """판정은 줄인 소리 기준이다: 앞 무음 2 s + 말소리 0.3 s(추정 3 s 중 일부만 말하고 끊김)는 줄이기 전 길이 2.4 s 라 R2 비율(0.8)을 통과하지만
    줄인 뒤 0.7 s(0.23 < 0.5)라 잘림 거부된다 — 무음이 잘림을 가리지 못한다. 보관 소리는 줄인 소리(0.7 s)."""
    _, cfg, root = setup(tmp_path, mdb, n_batches=1, n_utts=6)
    w = make_worker(cfg, mdb)
    edit_outputs(w, {2: np.concatenate([quiet(2.0), tone(0.3), sil(0.1)])})
    assert w.run(once=True) == 0
    f = rows(mdb, "SELECT error, audio_path FROM utt_failures")
    assert len(f) == 1 and f[0]["error"].startswith("truncated audio: duration 0.70s") and w.lead_trimmed == 1
    assert sf.info(str(root / f[0]["audio_path"])).frames == int(0.7 * SR)


def test_worker_token_limit_uses_generated_length_not_trimmed(tmp_path, mdb):
    """hit_token_limit(n_tokens 가 없을 때의 대체식)는 생성이 낸 길이(줄이기 전)로 본다 — 줄였다고 상한 도달이 사라지지 않는다. 토큰 상한 도달 + 끝 무음 > 1500 ms 는 R3 로 거부된다."""
    _, cfg, root = setup(tmp_path, mdb, n_batches=1, n_utts=6, synth_worker__sub_batch_size=4)
    w = make_worker(cfg, mdb)
    cap_sec = None

    real = w.adapter.synthesize

    def synth(prompt, reqs, seed):
        nonlocal cap_sec
        outs = real(prompt, reqs, seed)
        out = []
        for r, o in zip(reqs, outs, strict=True):
            if r.utt_id == 2:
                cap_sec = r.token_cap / w.tts.codec_frame_rate_hz
                # 앞 무음 1.2 s + 말소리 + 끝 무음 1.8 s, 전체 = 상한(cap) 길이 → 줄이면 상한보다 0.9 s 짧아진다
                body = max(cap_sec - 1.2 - 1.8, 0.5)
                out.append(SynthOutput(o.utt_id, np.concatenate([quiet(1.2), tone(body), sil(1.8)]), SR, None, None))
            else:
                out.append(o)
        return out

    w.adapter.synthesize = synth
    assert w.run(once=True) == 0
    f = rows(mdb, "SELECT error FROM utt_failures")
    # 줄인 뒤 길이 = 상한 − 0.9 s 이지만 판정은 생성 길이(상한) 기준이라 hit_token_limit=True → R3 (줄이지 않는 종전 코드와 같은 결과)
    assert cap_sec is not None and 1.2 + max(cap_sec - 3.0, 0.5) + 1.8 >= cap_sec - 0.25   # 시험 구성 점검: 총 길이가 상한에 닿는다
    assert len(f) == 1 and f[0]["error"].startswith("runaway tail: token cap hit, trail silence 1800ms")
