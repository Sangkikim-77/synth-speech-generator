"""화자 선별 — 단계 파이프라인 종단(가짜 공급자·합성 신호·가짜 모델) + 증분 배치 + CLI (LLD §16-4).

가짜 모델: VAD = 에너지, DNSMOS = 고정값, 임베딩 = 기본 주파수(F0) 대역 원-핫(화자 = F0),
성별 = F0 > 165 Hz 이면 여성. 실제 모델은 test_speaker_select_audio.py 의 실모델 스모크가 본다.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from lib.speaker_select import analysis, pipeline
from lib.speaker_select import config as C
from lib.speaker_select import select as S
from lib.speaker_select.providers import Funnel
from scripts import select_speakers as CLI

SR = 24000
TEXT = "오늘 아침 회의에서 새로운 계획을 발표했습니다 여러분 모두 잘 부탁드립니다."   # 34음절


def voice(f0: float, sec: float = 6.0, lead: float = 0.3, tail: float = 0.3, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(sec * SR)) / SR
    env = 0.5 + 0.5 * np.sin(2 * np.pi * 3 * t) ** 2
    x = 0.2 * env * (np.sin(2 * np.pi * f0 * t) + 0.4 * np.sin(2 * np.pi * 2 * f0 * t))
    x = np.concatenate([np.zeros(int(lead * SR)), x, np.zeros(int(tail * SR))])
    return (x + rng.normal(0, 1e-4, x.size)).astype(np.float32)


class FakeVAD:
    def probs(self, x16):
        n = int(np.ceil(x16.size / 512))
        pad = np.zeros(n * 512, np.float32)
        pad[: x16.size] = x16
        rms = np.sqrt(np.mean(pad.reshape(n, 512) ** 2, axis=1))
        return (rms > 0.01).astype(np.float32)


class FakeDNS:
    def __call__(self, x16):
        return {"sig": 3.6, "bak": 4.0, "ovrl": 3.3}


class FakeEmbed:
    """F0 대역(20 Hz)별 원-핫 + 작은 잡음 — 같은 F0 = 같은 화자."""

    def __init__(self, dim=64):
        self.dim = dim

    def __call__(self, x16):
        spec = np.abs(np.fft.rfft(x16[:16000] if x16.size >= 16000 else x16, 16000))
        f0 = float(np.argmax(spec[60:400]) + 60)
        v = np.full(self.dim, 0.01, np.float32)
        v[int(f0 // 20) % self.dim] = 1.0
        return v / np.linalg.norm(v)


class FakeGender:
    def __init__(self):
        self.e = FakeEmbed()

    def p_female(self, x16):
        spec = np.abs(np.fft.rfft(x16[:16000], 16000))
        return 0.95 if np.argmax(spec[60:400]) + 60 > 165 else 0.05


class FakeProvider:
    source = "fake_src"

    def __init__(self, spec, root):
        self.spec, self.root, self.meta = spec, root, {"db_query_started_at": "t0", "db_query_finished_at": "t1"}

    def scan(self, funnel: Funnel):
        n = 0
        for key, spec in self.spec.items():
            group, f0, n_clips = spec[:3]
            tail = spec[3] if len(spec) > 3 else 0.3            # 끝 무음(초) — 0 이면 끝잘림 후보
            f0s = f0 if isinstance(f0, list | tuple) else [f0] * n_clips   # 클립별 F0(혼합ID 흉내)
            for k in range(n_clips):
                p = self.root / f"{key}_{k}.flac"
                sf.write(p, voice(f0s[k], seed=k, tail=tail), SR)
                role = "candidate" if k < n_clips - 1 else "anchor"
                n += 1
                yield {"clip_uid": f"fake_src:{key}:{k}", "source": "fake_src", "speaker_key": f"fake_src:{key}",
                       "group": group, "platform": "podcast", "role": role, "audio_path": str(p),
                       "duration": 6.6, "ref_text": TEXT if role == "candidate" else None,
                       "text": {"max_cer": 0.0, "complete": True, "n_syllables": 34, "model_texts": {"a": TEXT}}
                       if role == "candidate" else {},
                       "source_ref": {"key": key, "k": k}}
        funnel.stage("가짜 전체", n, len(self.spec))


@pytest.fixture
def env(tmp_path, monkeypatch):
    models = tmp_path / "models"
    models.mkdir()
    for name in ("p.onnx", "v.onnx", "dns.onnx", "vad.onnx", "g.safetensors"):
        (models / name).write_bytes(name.encode())
    monkeypatch.setattr(analysis, "load_models", lambda cfg, embed_key="embed_primary":
                        analysis.Models(vad=FakeVAD(), dnsmos=FakeDNS(), embed=FakeEmbed()))
    monkeypatch.setattr(pipeline, "make_extras_models", lambda cfg: (FakeEmbed(), FakeGender()))
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()

    def make_cfg(batch, target):
        return C.load(overrides={
            "run": {"batch": batch, "target_speakers": target, "workers": 1, "part_size": 5,
                    "out_root": str(tmp_path / "out")},
            "models": {"embed_primary": str(models / "p.onnx"), "embed_verify": str(models / "v.onnx"),
                       "dnsmos": str(models / "dns.onnx"), "silero_vad": str(models / "vad.onnx"),
                       "gender": str(models / "g.safetensors")},
            "audio": {"lufs_range": [-60.0, 0.0], "syl_per_sec": [2.0, 9.0]},
            "purity": {"min_clips": 2},
            "dedup": {"thr_primary": 0.9, "thr_verify": 0.9, "near_margin": 0.95, "listen_pairs": 5},
            "select": {"group_cap": 2}, "gender": {"stratify": True}})
    return tmp_path, audio_dir, make_cfg


def run_all(cfg, run, provider, existing=None, reuse=None, logs=None):
    log = (lambda m: logs.append(m)) if logs is not None else (lambda m: None)
    pipeline.stage_scan(cfg, run, provider=provider)
    pipeline.stage_audio(cfg, run, log=log, reuse_from=reuse)
    pipeline.stage_pool(cfg, run)
    pipeline.stage_extras(cfg, run, log=log, reuse_from=reuse)
    return pipeline.stage_select(cfg, run, existing, {"run_id": run.name}, log=lambda m: None)


def test_end_to_end_then_incremental(env):
    tmp, audio_dir, make_cfg = env
    spec = {"A": ("g1", 120, 4), "A_split": ("g1", 121, 3),     # 같은 채널 분할 ID(같은 F0 대역)
            "A_guest": ("g2", 125, 3),                            # 다른 채널 같은 사람
            "B": ("g1", 210, 3), "C": ("g3", 250, 3), "D": ("g4", 150, 3), "E": ("g5", 290, 3)}
    cfg = make_cfg("b1", 4)
    run = tmp / "out" / "r1"
    s = run_all(cfg, run, FakeProvider(spec, audio_dir))
    refs = [json.loads(line) for line in (run / "refs.jsonl").read_text(encoding="utf-8").splitlines()]
    assert s["n_selected"] == 4 == len(refs)
    keys = {r["source_ref"]["key"] for r in refs}
    assert len(keys & {"A", "A_split", "A_guest"}) == 1                     # 동일 인물 1명만
    assert s["select_stats"]["dup_dropped"] >= 2
    assert s["batch_summary"]["gender"] == {"M": 2, "F": 2}                 # 50:50 층화
    r0 = refs[0]
    assert r0["ref_speaker_id"] == "spk000001" and r0["source"] == "fake_src" and r0["batch"] == "b1"
    assert set(r0) >= {"source_ref", "group", "audio", "ref_audio", "ref_text", "duration", "gender_est",
                       "p_female", "scores", "reserves", "sample_rate"}
    info = sf.info(run / r0["audio"])
    assert info.samplerate == SR and r0["sample_rate"] == SR
    assert r0["duration"] == pytest.approx(6.0 + 2 * 0.15, abs=0.1)          # 앞뒤 무음 다듬고 0.15 s 패딩
    assert all((run / e["audio"]).exists() for r in refs for e in r["reserves"])
    P = np.load(run / "embeddings_primary.npy")
    assert P.shape[0] == 4 and len((run / "embeddings_index.jsonl").read_text().splitlines()) == 4
    for f in ("selection_report.md", "run_meta.json", "calibration.json", "verify_pairs.csv",
              "listen/index.html", "listen/data.js", "listen/pairs.html"):
        assert (run / f).exists(), f
    meta = json.loads((run / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["code_hash"] and meta["config_digest"] and meta["provider"]["source"] == "fake_src"
    assert "깔때기" in (run / "selection_report.md").read_text(encoding="utf-8")

    # 재실행 = 재개(단계 산출물이 있으면 건너뜀) — 결과 동일
    s2 = run_all(cfg, run, FakeProvider(spec, audio_dir))
    assert s2["n_selected"] == 4
    # 다른 run 에서 분석 결과 재사용(입력 지문 동일) — 오디오·extras 전부 재사용, 결과 동일
    logs = []
    run_b = tmp / "out" / "r1b"
    s_b = run_all(cfg, run_b, FakeProvider(spec, audio_dir), reuse=[str(run)], logs=logs)
    ex = next(m for m in logs if m.startswith("[extras] speakers="))
    assert any("reused=22" in m for m in logs)
    assert ex.split("speakers=")[1].split()[0] == ex.split("reused=")[1]          # extras 전부 재사용
    refs_b = [json.loads(line) for line in (run_b / "refs.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["source_ref"] for r in refs_b] == [r["source_ref"] for r in refs] and s_b["n_selected"] == 4
    # 오디오 설정이 다르면 재사용하지 않는다
    logs2 = []
    cfg_c = make_cfg("b1", 4)
    cfg_c["audio"]["pad_sec"] = 0.1
    run_all(cfg_c, tmp / "out" / "r1c", FakeProvider(spec, audio_dir), reuse=[str(run)], logs=logs2)
    assert any("재사용 건너뜀" in m for m in logs2) and any("reused=0" in m for m in logs2)

    # 증분 배치: 기존 셋과 같은 사람은 제외, ID 는 이어서, 성비는 누적 기준
    spec2 = {"A_again": ("h1", 122, 3), "B_again": ("h2", 211, 3), "F": ("h3", 330, 3), "G": ("h4", 95, 3),
             "H": ("h5", 370, 3)}
    cfg2 = make_cfg("b2", 2)
    run2 = tmp / "out" / "r2"
    s3 = run_all(cfg2, run2, FakeProvider(spec2, audio_dir), existing=[str(run)])
    refs2 = [json.loads(line) for line in (run2 / "refs.jsonl").read_text(encoding="utf-8").splitlines()]
    k2 = {r["source_ref"]["key"] for r in refs2}
    assert not (k2 & {"A_again", "B_again"})
    assert s3["select_stats"]["dup_vs_existing"] >= 1
    assert [r["ref_speaker_id"] for r in refs2] == ["spk000005", "spk000006"]
    assert s3["cumulative_summary"]["n"] == 6 and s3["n_existing"] == 4
    assert s3["cumulative_summary"]["gender"] == {"M": 3, "F": 3}


def test_existing_model_mismatch_rejected(env):
    tmp, audio_dir, make_cfg = env
    cfg = make_cfg("b1", 1)
    run = tmp / "out" / "r1"
    run_all(cfg, run, FakeProvider({"A": ("g1", 120, 3), "B": ("g2", 220, 3)}, audio_dir))
    meta = json.loads((run / "embeddings_meta.json").read_text(encoding="utf-8"))
    meta["model_sha256"]["primary"] = "different"
    (run / "embeddings_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="임베딩 모델"):
        pipeline.load_existing([str(run)], cfg, pipeline.model_ids(cfg))


def test_resolve_onnx_and_sha(tmp_path):
    d = tmp_path / "models--x" / "snapshots" / "abc"
    d.mkdir(parents=True)
    (d / "m.onnx").write_bytes(b"1")
    assert analysis.resolve_onnx(str(tmp_path / "models--x")).endswith("m.onnx")
    with pytest.raises(FileNotFoundError):
        analysis.resolve_onnx(str(tmp_path))
    assert len(analysis.sha256_file(str(d / "m.onnx"))) == 64


def test_analyze_errors(tmp_path):
    cfg = C.load()
    m = analysis.Models(vad=FakeVAD(), dnsmos=FakeDNS(), embed=FakeEmbed())
    res, e = analysis.analyze({"clip_uid": "x", "role": "candidate", "audio_path": str(tmp_path / "no.flac")}, m, cfg)
    assert res["error"].startswith("load:") and e is None
    p = tmp_path / "silent.flac"
    sf.write(p, np.zeros(SR, np.float32), SR)
    res, e = analysis.analyze({"clip_uid": "x", "role": "candidate", "audio_path": str(p)}, m, cfg)
    assert res["error"] == "no_speech"


def test_cli(env, monkeypatch):
    assert CLI.main(["--run-id", "x", "--stages", "bogus"]) == 2
    calls = []
    monkeypatch.setattr(pipeline, "stage_scan", lambda cfg, run: calls.append("scan"))
    monkeypatch.setattr(pipeline, "stage_select", lambda cfg, run, ex, meta, log: {
        "n_selected": 0, "batch_summary": {"gender": {}}})
    tmp, _, _ = env
    assert CLI.main(["--run-id", "x", "--stages", "scan,select", "--workers", "1", "--out-root", str(tmp / "o")]) == 0
    assert calls == ["scan"] and (tmp / "o" / "x" / "work" / "stage_sec.json").exists()


def test_load_context_extends_aligns_and_replays(tmp_path):
    cfg = C.load()
    a = cfg["audio"]
    sr_raw = 48000
    t = np.arange(int(6.0 * sr_raw)) / sr_raw
    raw = np.zeros_like(t, dtype=np.float32)
    body = (t > 1.0) & (t < 4.5)
    raw[body] = (0.2 * np.sin(2 * np.pi * 180 * t[body]) * (1 + 0.5 * np.sin(2 * np.pi * 2 * t[body]))).astype(np.float32)
    raw += np.random.default_rng(0).normal(0, 1e-4, raw.size).astype(np.float32)
    rawp = tmp_path / "raw.wav"
    sf.write(rawp, np.stack([raw, raw], axis=1), sr_raw)
    seg = analysis.A.resample(raw, sr_raw, SR)[int(1.2 * SR): int(4.2 * SR)]      # 세그먼트 = 원본 절단
    segp = tmp_path / "seg.flac"
    sf.write(segp, seg, SR)
    rec = {"audio_path": str(segp), "context": {"path": str(rawp), "start": 1.2, "end": 4.2,
                                                "ext_before": 0.4, "ext_after": 0.5}}
    x, sr, s0, e0, src = analysis.load_context(rec, a)
    assert src["kind"] == "context" and src["corr"] > 0.99 and src["ext"] == [0.4, 0.5]
    assert sr == SR and s0 == int(0.4 * SR) and e0 - s0 == seg.size
    assert np.allclose(analysis.replay(src, sr), x)
    # 문맥 없음·늘림 0·상관 불일치·읽기 실패 → 세그먼트만
    assert analysis.load_context({"audio_path": str(segp)}, a)[4]["why"] == "no_context"
    r0 = dict(rec, context=dict(rec["context"], ext_before=0, ext_after=0))
    assert analysis.load_context(r0, a)[4]["why"] == "no_context"
    other = tmp_path / "other.flac"
    sf.write(other, np.random.default_rng(1).normal(0, 0.1, seg.size).astype(np.float32), SR)
    assert analysis.load_context(dict(rec, audio_path=str(other)), a)[4]["why"].startswith("align:")
    bad = dict(rec, context=dict(rec["context"], path=str(tmp_path / "none.mp3")))
    assert analysis.load_context(bad, a)[4]["why"].startswith("read:")


def test_energy_bounds_floor_vs_strict():
    db = np.full(100, -50.0)
    db[20:80] = -10.0                     # 발화
    db[80:100] = -45.0                    # 끝: 잡음바닥(-50)+6 이하지만 p90-40(-50) 보다 큼
    e = analysis.energy_bounds(db, 0, 100, 40.0, 6.0)
    assert e["lead_quiet"] == pytest.approx(0.2) and e["trail_quiet"] == pytest.approx(0.2)
    assert e["trail_quiet_strict"] == 0.0 and e["lead_quiet_strict"] == pytest.approx(0.2)
    s = analysis.energy_bounds(db, 0, 100, 40.0, None)
    assert s["trail_quiet"] == 0.0
    flat = analysis.energy_bounds(np.full(10, -50.0), 0, 10, 40.0, 6.0)   # 조용한 곳이 없음 → 경계 0
    assert flat["lead_quiet"] == 0.0 and flat["trail_quiet"] == 0.0
    assert analysis.energy_bounds(np.full(10, -50.0), 0, 10, -1.0, None) is None       # 임계가 p90 위


def test_energy_bounds_connected_ignores_far_background():
    db = np.full(200, -60.0)
    db[0:40] = -30.0                      # 늘린 구간 먼 쪽 배경(이전 화자 숨 등)
    db[100:160] = -10.0                   # 발화(VAD 100~160)
    e = analysis.energy_bounds(db, 90, 170, 40.0, 6.0, von=100, voff=160)
    assert e["on"] == 100 and e["off"] == 160
    assert e["lead_quiet"] == pytest.approx(0.6) and e["trail_quiet"] == pytest.approx(0.4)
    db[95:100] = -35.0                    # 발화 직전 약한 소리 → 본 발화에 붙는다
    e2 = analysis.energy_bounds(db, 90, 170, 40.0, 6.0, von=100, voff=160)
    assert e2["on"] == 95 and e2["lead_quiet"] == pytest.approx(0.55)



def test_mixed_id_split_into_two_speakers(env):
    tmp, audio_dir, make_cfg = env
    cfg = make_cfg("b1", 10)
    cfg["gender"]["stratify"] = False
    cfg["dedup"]["merged_listen_range"] = [0.0, 1.01]
    spec = {"MIX": ("g1", [120, 120, 120, 250, 250, 250, 120, 250], 8),    # 한 ID 에 두 사람(F0 다름)
            "SOLO": ("g2", 330, 4)}
    run = tmp / "out" / "mix"
    s = run_all(cfg, run, FakeProvider(spec, audio_dir))
    pool = {p["speaker_key"]: p for p in pipeline.jl_read(run / "work" / "pool.jsonl")}
    assert {"fake_src:MIX#a", "fake_src:MIX#b", "fake_src:SOLO"} <= set(pool)
    assert pool["fake_src:MIX#a"]["split_role"] == "tie" and pool["fake_src:MIX#a"]["base_speaker_key"] == "fake_src:MIX"
    refs = pipeline.jl_read(run / "refs.jsonl")
    assert s["n_selected"] == 3 and {r["split_role"] for r in refs} == {"tie", None}
    assert all(r["platform"] == "podcast" and "source_type" not in r for r in refs)
    assert s["select_stats"]["targets"] == {} and "total" in s["select_stats"]["shortfall"]
    assert all("hi_minus_mid_db" in r and isinstance(r["phone_like"], bool) for r in refs)
    assert s["phone"]["n"] == 3 and (run / "listen" / "pairs_merged.html").exists()
    assert "pair_judgements_merged.json" in (run / "listen" / "pairs_merged.html").read_text(encoding="utf-8")
    # 분리 끄면 1차 동작(동수 → 제외)
    cfg2 = make_cfg("b1", 10)
    cfg2["purity"]["split_mixed"] = False
    run2 = tmp / "out" / "mix_off"
    run_all(cfg2, run2, FakeProvider(spec, audio_dir), reuse=[str(run)])
    pool2 = {p["speaker_key"] for p in pipeline.jl_read(run2 / "work" / "pool.jsonl")}
    assert pool2 == {"fake_src:SOLO"}


def test_edge_test_lists(env):
    from lib.speaker_select import edge_test

    tmp, audio_dir, make_cfg = env
    cfg = make_cfg("b1", 10)
    cfg["gender"]["stratify"] = False
    spec = {"OK1": ("g1", 120, 3), "OK2": ("g2", 250, 3),
            "CUT1": ("g3", 130, 3, 0.0), "CUT2": ("g4", 260, 3, 0.0), "CUT3": ("g5", 300, 3, 0.05)}
    run = tmp / "out" / "edge"
    run_all(cfg, run, FakeProvider(spec, audio_dir))
    out = tmp / "out" / "edge_test"
    summ = edge_test.build_edge_test(cfg, run, out, n=2, log=lambda m: None)
    relaxed = json.loads((out / "relaxed.json").read_text(encoding="utf-8"))
    control = json.loads((out / "control.json").read_text(encoding="utf-8"))
    assert summ["n_relaxed_pool"] == 3 and len(relaxed) == 2 and len(control) == 2
    for x in relaxed + control:
        assert set(x) >= {"name", "source_speaker_id", "audio", "text", "dur", "f0_median", "trail_quiet_sec",
                          "end_rel_db"} and Path(x["audio"]).exists()
    assert all(x["fail_reasons"] == ["끝잘림"] for x in relaxed)
    assert len({x["group"] for x in relaxed}) == 2 and {x["gender_est"] for x in relaxed} == {"F", "M"}
    assert max(x["trail_quiet_sec"] for x in relaxed) < 0.1 <= min(x["trail_quiet_sec"] for x in control)


def test_spread_pick_bins_gender_groups():
    from lib.speaker_select.edge_test import f0_gender, spread_pick

    items = [{"q": i / 100, "gender": "FM"[i % 2], "group": f"g{i % 7}", "e": -i} for i in range(40)]
    out = spread_pick(items, 6, "q", n_bins=3, spread_key="e")
    assert len(out) == 6 and len({x["group"] for x in out}) == 6
    assert sorted(x["gender"] for x in out) == ["F", "F", "F", "M", "M", "M"]
    assert spread_pick([], 3, "q") == []
    assert len(spread_pick(items[:3], 5, "q")) == 3                      # 모자라면 있는 만큼
    assert (f0_gender(None), f0_gender(120.0), f0_gender(200.0)) == ("U", "M", "F")



def test_human_judgements_mapping(env, tmp_path):
    tmp, audio_dir, make_cfg = env
    cfg = make_cfg("b1", 10)
    cfg["gender"]["stratify"] = False
    spec = {"P": ("g1", 120, 3), "Q": ("g2", 250, 3), "R": ("g3", 300, 3)}
    run = tmp / "out" / "h1"
    run_all(cfg, run, FakeProvider(spec, audio_dir))
    refs = pipeline.jl_read(run / "refs.jsonl")
    rid = {r["source_ref"]["key"]: r["ref_speaker_id"] for r in refs}
    jp = tmp / "judg.json"
    jp.write_text(json.dumps([{"a": rid["P"], "b": rid["Q"], "judge": "같음"},
                              {"a": rid["P"], "b": rid["R"], "judge": "다름"},
                              {"a": rid["Q"], "b": "spk999999", "judge": "같음"},
                              {"a": rid["Q"], "b": rid["R"], "judge": "모름"}], ensure_ascii=False), encoding="utf-8")
    cfg2 = make_cfg("b1", 10)
    cfg2["gender"]["stratify"] = False
    cfg2["dedup"]["human_judgements"] = [{"judgements": str(jp), "refs": str(run / "refs.jsonl")}]
    run2 = tmp / "out" / "h2"
    s2 = run_all(cfg2, run2, FakeProvider(spec, audio_dir), reuse=[str(run)])
    hj = s2["select_stats"]["human_judgements"]
    assert hj == {"loaded": 4, "mapped_same": 1, "mapped_diff": 1, "unmapped_same": 1, "unknown_skipped": 1}
    assert s2["n_selected"] == 2 and s2["select_stats"]["human_same_applied"] == 1      # P·Q 강제 합침


def test_zero_new_speakers_all_duplicates_of_existing(env):
    """SSM-01: 새로 고른 화자가 0명(전원 기존 셋과 같은 사람)이어도 산출물 전부를 쓰고 정상으로 끝난다.
    그 run 은 다음 배치의 --existing 으로 넘겨도 된다(0명 기여)."""
    tmp, audio_dir, make_cfg = env
    cfg = make_cfg("b1", 10)
    cfg["gender"]["stratify"] = False
    ex = tmp / "out" / "ex"
    run_all(cfg, ex, FakeProvider({"A": ("g1", 120, 3), "B": ("g2", 250, 3)}, audio_dir))
    cfg2 = make_cfg("b2", 10)
    cfg2["gender"]["stratify"] = False
    run = tmp / "out" / "zero"
    s = run_all(cfg2, run, FakeProvider({"A2": ("h1", 121, 3), "B2": ("h2", 251, 3)}, audio_dir), existing=[str(ex)])
    assert s["n_selected"] == 0 and s["select_stats"]["dup_vs_existing"] == 2
    assert (run / "refs.jsonl").read_text(encoding="utf-8") == ""
    for f in ("embeddings_index.jsonl", "embeddings_meta.json", "calibration.json", "verify_pairs.csv",
              "selection_report.md", "run_meta.json", "listen/index.html", "listen/pairs.html"):
        assert (run / f).exists(), f
    P, V = np.load(run / "embeddings_primary.npy"), np.load(run / "embeddings_verify.npy")
    E = np.load(ex / "embeddings_primary.npy")
    assert P.shape == (0, E.shape[1]) and V.shape[0] == 0
    assert "선택 0명" in (run / "selection_report.md").read_text(encoding="utf-8")
    assert pipeline.load_existing([str(run)], cfg2, pipeline.model_ids(cfg2)) == []
    cfg3 = make_cfg("b3", 10)
    cfg3["gender"]["stratify"] = False
    s3 = run_all(cfg3, tmp / "out" / "after", FakeProvider({"C": ("k1", 330, 3)}, audio_dir),
                 existing=[str(ex), str(run)])
    assert s3["n_existing"] == 2 and s3["n_selected"] == 1                              # 번호는 ex 최대 다음
    assert [r["ref_speaker_id"] for r in pipeline.jl_read(tmp / "out" / "after" / "refs.jsonl")] == ["spk000003"]


def test_zero_pool_speakers(env):
    """SSM-01: 오디오 게이트에서 전원 탈락해 선택 풀이 비어도 정상 종료."""
    tmp, audio_dir, make_cfg = env
    cfg = make_cfg("b1", 10)
    cfg["gender"]["stratify"] = False
    run = tmp / "out" / "empty_pool"
    s = run_all(cfg, run, FakeProvider({"CUT": ("g1", 120, 3, 0.0), "CUT2": ("g2", 250, 3, 0.0)}, audio_dir))
    assert s["n_selected"] == 0 and pipeline.jl_read(run / "work" / "pool.jsonl") == []
    assert (run / "run_meta.json").exists() and np.load(run / "embeddings_primary.npy").shape[0] == 0


def test_next_id_uses_max_not_count():
    """ID 는 기존 셋 최댓값 + 1 — 번호에 빈칸이 있어도(개수 + 1 이 아니다). 접두가 다른 키는 무시."""
    sp = lambda k: S.Speaker(key=k, group="g", gender="F", score=0.0, emb_p=np.ones(2), existing=True)  # noqa: E731
    assert pipeline.next_id_number([sp("spk000001"), sp("spk000005")], "spk") == 6
    assert pipeline.next_id_number([sp("spk000007"), sp("other000099"), sp("spkX")], "spk") == 8
    assert pipeline.next_id_number([], "spk") == 1


def test_jl_write_removes_tmp_on_failure(tmp_path):
    """SSM-09: 행을 만드는 도중 실패하면 *.tmp 를 남기지 않는다(대상 파일도 만들지 않는다)."""
    def rows():
        yield {"a": 1}
        raise RuntimeError("boom")

    p = tmp_path / "w" / "c.jsonl"
    with pytest.raises(RuntimeError):
        pipeline.jl_write(p, rows())
    assert not p.exists() and list(p.parent.iterdir()) == []
