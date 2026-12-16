"""scripts.bench_worker — 프로세스 내에서 자식 루프·프로토콜·오류 경로 검증."""

from __future__ import annotations

import dataclasses
import io
import json
import time

import numpy as np

from lib.config import AudioCfg
from lib.tts.base import SynthOutput
from scripts import bench_worker as bw


def _spec(app_cfg, tmp_path, speakers, fake_opts=None, **kw):
    tts = dataclasses.replace(app_cfg.tts, adapter="lib.tts.fake.FakeTTSAdapter",
                              backend_options={"fake": fake_opts or {"delay_sec_per_call": 0.01}})
    texts = [bw.BenchText(f"t{i}", "가나다라마바사" * (1 + i % 3), i % 2, 7 * (1 + i % 3), 1.0 + i % 3, 60)
             for i in range(6)]
    spec = {
        "cell_id": "c", "worker_idx": 0, "exec_kind": "static", "threads_per_worker": 1, "sub_batch": 2,
        "tts_cfg": dataclasses.asdict(tts), "audio_cfg": dataclasses.asdict(app_cfg.audio),
        "texts": [dataclasses.asdict(t) for t in texts], "speakers": speakers,
        "warmup_sec": 0.1, "measure_sec": 0.4, "global_seed": 1,
        "records_path": str(tmp_path / "rec.jsonl"), "samples_dir": str(tmp_path / "samples"), "save_samples": 1,
    }
    spec.update(kw)
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    return p


SPK = [{"speaker_id": "a", "ref_audio_path": "/r.flac", "ref_text": "참조"},
       {"speaker_id": "b", "ref_audio_path": "/r.flac", "ref_text": "참조"}]


def _events(out: io.StringIO) -> list[dict]:
    return [json.loads(x) for x in out.getvalue().splitlines()]


def test_worker_protocol_and_records(app_cfg, tmp_path):
    """ready → t0 수신 → 측정 → done. 호출 레코드에 시각·발화 측정값, CPU 샘플, 샘플 FLAC."""
    # 첫 호출에서 오디오 처리 라이브러리를 불러오는 시간도 확보한다.
    spec = _spec(app_cfg, tmp_path, SPK, warmup_sec=2.0)
    out = io.StringIO()
    rc = bw.main(["--spec", str(spec)], stdin=io.StringIO(json.dumps({"t0": time.time()}) + "\n"), stdout=out)
    ev = _events(out)
    assert rc == 0 and ev[0]["event"] == "ready" and ev[0]["info"]["backend"] == "fake" and ev[-1]["event"] == "done"
    lines = [json.loads(x) for x in (tmp_path / "rec.jsonl").read_text(encoding="utf-8").splitlines()]
    calls = [x for x in lines if x.get("type") != "cpu"]
    cpu = [x for x in lines if x.get("type") == "cpu"]
    assert len(calls) == ev[-1]["n_calls"] >= 5 and len(cpu) == 1 and len(cpu[0]["samples"]) >= 2
    c = calls[0]
    assert c["k"] == 2 and c["t_end"] >= c["t_start"] and len(c["utts"]) == 2
    u = c["utts"][0]
    assert u["error"] is None and u["dur"] > 0 and {"lead", "trail", "mid", "hit", "sps", "len_ratio"} <= set(u)
    assert {x["speaker"] for x in calls} == {"a", "b"}  # 화자 순환
    assert len({x["bin"] for x in calls}) == 2  # 구간 순환(호출 안은 같은 구간)
    assert all(len({uu["bin"] for uu in x["utts"]}) == 1 for x in calls)
    assert list((tmp_path / "samples").rglob("*.flac")) and list((tmp_path / "samples").rglob("*.txt"))


def test_worker_error_paths(app_cfg, tmp_path):
    """로드 실패·프롬프트 실패(ICL ref_text 없음)·시작 신호 없음 → error 이벤트, exit 3."""
    spec = _spec(app_cfg, tmp_path, SPK)
    d = json.loads(spec.read_text(encoding="utf-8"))
    d["tts_cfg"]["adapter"] = "lib.tts.fake.Nope"
    spec.write_text(json.dumps(d), encoding="utf-8")
    out = io.StringIO()
    assert bw.main(["--spec", str(spec)], stdin=io.StringIO(""), stdout=out) == 3
    assert _events(out)[-1]["stage"] == "load"
    spec = _spec(app_cfg, tmp_path, [{"speaker_id": "a", "ref_audio_path": "/r", "ref_text": None}])
    out = io.StringIO()
    assert bw.main(["--spec", str(spec)], stdin=io.StringIO(""), stdout=out) == 3
    assert _events(out)[-1]["stage"] == "prompt"
    spec = _spec(app_cfg, tmp_path, SPK)
    out = io.StringIO()
    assert bw.main(["--spec", str(spec)], stdin=io.StringIO(""), stdout=out) == 3
    assert _events(out)[-1]["stage"] == "start"


def test_worker_records_oom_and_call_failures(app_cfg, tmp_path):
    """OOM·호출 전체 실패는 레코드로 남기고 루프는 계속된다. 서버형은 쓰레드 C 개·k=1."""
    spec = _spec(app_cfg, tmp_path, SPK, fake_opts={"oom_when_k_gt": 1, "delay_sec_per_call": 0.01},
                 samples_dir=None, save_samples=0)
    out = io.StringIO()
    assert bw.main(["--spec", str(spec)], stdin=io.StringIO(json.dumps({"t0": time.time()}) + "\n"), stdout=out) == 0
    calls = [json.loads(x) for x in (tmp_path / "rec.jsonl").read_text(encoding="utf-8").splitlines()][:-1]
    assert calls and all(c["oom"] and c["utts"] == [] for c in calls)
    spec = _spec(app_cfg, tmp_path, SPK, fake_opts={"kind": "server", "delay_sec_per_call": 0.02},
                 exec_kind="server", threads_per_worker=3, samples_dir=None)
    out = io.StringIO()
    assert bw.main(["--spec", str(spec)], stdin=io.StringIO(json.dumps({"t0": time.time()}) + "\n"), stdout=out) == 0
    calls = [json.loads(x) for x in (tmp_path / "rec.jsonl").read_text(encoding="utf-8").splitlines()][:-1]
    assert {c["th"] for c in calls} == {0, 1, 2} and all(c["k"] == 1 for c in calls)

    class Boom:
        def synthesize(self, *a):
            raise RuntimeError("server gone")

        def build_prompt(self, ref):
            return None

    class Short(Boom):
        def synthesize(self, prompt, reqs, seed):
            return []

    d = json.loads(spec.read_text(encoding="utf-8"))
    for adapter, err in ((Boom(), "RuntimeError"), (Short(), "결과 수")):
        run = bw.WorkerRun(d, adapter, io.StringIO())
        run.prepare_prompts()
        rec = run.one_call(0, 0, bw.TextCycler(run.texts), 1)
        assert err in rec["error"] and rec["utts"] == []


def test_measure_output_branches():
    """빈 오디오·샘플레이트 불일치·오류는 측정하지 않고 error 로."""
    t = bw.BenchText("x", "가나다", 0, 3, 0.5, 38)
    cfg = AudioCfg()
    assert bw.measure_output(SynthOutput(1, None, 24000, None, None), t, cfg, 12.5)["error"] == "빈 오디오"
    assert "sample_rate" in bw.measure_output(SynthOutput(1, np.ones(100, np.float32), 16000, None, None), t, cfg, 12.5)["error"]
    assert bw.measure_output(SynthOutput(1, None, 0, None, "http 500"), t, cfg, 12.5)["error"] == "http 500"
    ok = bw.measure_output(SynthOutput(1, 0.1 * np.ones(24000, np.float32), 24000, 40, None), t, cfg, 12.5)
    assert ok["hit"] is True and ok["sps"] == 3.0 and ok["n_tokens"] == 40


def test_text_cycler():
    """구간 순환·구간 안 순환·빈 입력 거부."""
    texts = [bw.BenchText(f"t{i}", "가", i % 2, 1, 1.0, 38) for i in range(4)]
    c = bw.TextCycler(texts)
    b0 = c.next_batch(0, 3)
    assert [t.text_id for t in b0] == ["t0", "t2", "t0"] and c.next_batch(1, 1)[0].bin_id == 1
    import pytest
    with pytest.raises(ValueError):
        bw.TextCycler([])
