"""시험 전용 텍스트(make_trial_texts)·GPU 시험 보조(smoke_gpu) — 구간 배정·파생 config·준비→합성→확인 흐름."""

from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

import pytest
import yaml

from lib import repo
from lib.bins import bin_of
from lib.config import parse_config
from lib.text import count_syllables
from scripts import make_trial_texts as mt
from scripts import smoke_gpu as sg
from tests.conftest import PROJECT, config_dict
from tests.dbkit import write_refs
from workflows import synth_worker as sw

SENTENCES = mt.DEFAULT_SENTENCES      # 추적되는 사본 — src/temp 는 gitignore 라 새 clone 에는 없다


def pcfg():
    return parse_config(yaml.safe_dump(config_dict(), allow_unicode=True, sort_keys=False)).planner


# ---------------------------------------------------------------- make_trial_texts


def test_default_sentences_file_is_a_tracked_location():
    """PR-04: 기본 입력 문장 파일은 gitignore 되지 않는 위치(src/temp·output 아님)에 있고 실재한다 — 새 clone 에서도 테스트·make trial-texts 가 돈다."""
    rel = mt.DEFAULT_SENTENCES.relative_to(PROJECT).parts
    assert rel[:2] != ("src", "temp") and rel[0] != "output"
    assert mt.DEFAULT_SENTENCES.is_file() and len(SENTENCES.read_text(encoding="utf-8").splitlines()) >= 60


def test_trial_texts_land_in_their_bins_with_time_proportional_counts():
    """모든 줄이 planner 와 같은 규칙(음절 ÷ 6 → bin_of)으로 5개 구간에 걸리고, 줄 수 비중은 시간 비율 ÷ 중앙 길이에 맞는다."""
    p = pcfg()
    sentences = [s for s in SENTENCES.read_text(encoding="utf-8").splitlines() if s.strip()]
    rows = mt.make_lines(sentences, p, 4000, seed=1)
    assert len(rows) > 3900 and all(r["type"] == "trial" and r["text_id"].startswith("trial-") for r in rows)
    ids = [r["text_id"] for r in rows]
    assert len(set(ids)) == len(ids)
    per_bin = {b.id: 0 for b in p.length_bins}
    for r in rows:
        per_bin[bin_of(count_syllables(r["text"], p.other_char_weight) / p.speaking_rate_syl_per_sec, p.length_bins)] += 1
    assert all(n > 0 for n in per_bin.values())
    w = mt.bin_line_weights(tuple(p.length_bins))
    for b, share in zip(p.length_bins, w, strict=True):
        assert per_bin[b.id] / len(rows) == pytest.approx(share, abs=0.03)
    assert per_bin[0] > per_bin[1] > per_bin[2] > per_bin[3] > per_bin[4]      # 짧은 구간일수록 줄이 많다(시간 기준 할당량)


def test_build_line_never_returns_text_outside_its_bin():
    """구간 b 를 요청받은 build_line 은 b 에 속하는 텍스트이거나 None — 다른 구간 텍스트를 섞어 반환하지 않는다(구간별 시험 보장)."""
    import random

    p = pcfg()
    pool = [(s, count_syllables(s, p.other_char_weight)) for s in SENTENCES.read_text(encoding="utf-8").splitlines() if s.strip()]
    rng = random.Random(3)
    for b in p.length_bins:
        got = [mt.build_line(rng, pool, b, p) for _ in range(150)]
        assert any(g is not None for g in got)
        for g in got:
            if g is not None:
                assert bin_of(count_syllables(g, p.other_char_weight) / p.speaking_rate_syl_per_sec, p.length_bins) == b.id


def test_build_line_rejects_text_that_cannot_reach_its_bin(monkeypatch):
    """문장 풀이 짧아 목표 구간에 못 미치면(여기선 시도 2회 × 3음절 = 1 s < 구간 1 의 2 s) 구간 1 텍스트가 아니므로 None."""
    import random

    p = pcfg()
    monkeypatch.setattr(mt, "MAX_TRIES", 2)
    b1 = p.length_bins[1]
    assert mt.build_line(random.Random(0), [("가나다", 3)], b1, p) is None
    assert mt.build_line(random.Random(0), [("가나다", 3)], p.length_bins[0], p) is not None   # 대조군: 구간 0 은 만들 수 있다


def test_trial_texts_deterministic_and_cli(tmp_path, capsys):
    """같은 seed → 같은 파일. CLI 는 register_text_shards 가 읽는 JSONL 을 쓰고 trial_only 를 표시, 입력 오류는 2."""
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    assert mt.main(["--out", str(a), "--lines", "300", "--seed", "7"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["trial_only"] is True and out["lines"] == sum(out["per_bin"].values())
    assert mt.main(["--out", str(b), "--lines", "300", "--seed", "7"]) == 0
    assert a.read_text(encoding="utf-8") == b.read_text(encoding="utf-8")
    assert json.loads(a.read_text(encoding="utf-8").splitlines()[0]).keys() == {"text_id", "text", "type"}
    assert mt.main(["--out", str(a), "--lines", "0"]) == 2
    assert mt.main(["--out", str(a), "--sentences", str(tmp_path / "none.txt")]) == 2


# ---------------------------------------------------------------- smoke_gpu 보조


def test_derive_config_changes_only_infra_storage_and_quota(tmp_path):
    """시험 config: 인프라·저장소·stop 마커·할당량만 바뀌고, 서버·샘플링·버전은 생산 그대로(같은 값으로 시험해야 의미가 있다)."""
    base = config_dict()
    c = sg.derive_config(base, tmp_path / "out", 0.5)
    assert c["infra"] == {"infra_id": "smoke-gpu", "storage_root": str(tmp_path / "out" / "store")}
    assert c["slurm"]["stop_marker_dir"] == str(tmp_path / "out" / "_control" / "stop")
    assert c["planner"]["target_hours_per_speaker"] == 0.5 and base["planner"]["target_hours_per_speaker"] == 100.0
    assert c["tts"] == base["tts"] and c["config_version"] == base["config_version"]
    parse_config(yaml.safe_dump(c, allow_unicode=True))      # 유효한 config


def test_main_dispatch_and_missing_config(tmp_path, capsys):
    """CLI 분기: verify 는 파생 config 가 없으면(setup 전) 입력 오류 2 — 조용히 통과하지 않는다. 하위 명령 없으면 argparse 오류."""
    assert sg.main(["verify", "--out", str(tmp_path / "none"), "--env-file", str(tmp_path / "e")]) == 2
    assert "입력 오류" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        sg.main([])


def test_gpu_peak_mib(tmp_path):
    """`epoch,used_mib` CSV 의 최고값. 없거나 비면 None, 깨진 줄은 건너뛴다."""
    assert sg.gpu_peak_mib(tmp_path / "none.csv") is None
    p = tmp_path / "gpu.csv"
    p.write_text("", encoding="utf-8")
    assert sg.gpu_peak_mib(p) is None
    p.write_text("1,100\n2,61969\ngarbage\n3,5000\n4,\n", encoding="utf-8")
    assert sg.gpu_peak_mib(p) == 61969


def test_smoke_setup_then_synthesize_then_verify(tmp_path, mdb, schema_db, monkeypatch):
    """준비(스키마·화자·텍스트·planner) → 가짜 백엔드로 작업자 실행 → verify 가 summary.json 을 쓰고 전 불변식 통과.

    일회성 DB 를 .env 대신 환경변수(DB_*)로 준다 — sbatch 의 smoke.env 와 같은 경로."""
    _, creds = schema_db
    for k, v in (("HOST", creds.host), ("PORT", str(creds.port)), ("USER", creds.user), ("PASSWORD", creds.password),
                 ("NAME", creds.database)):
        monkeypatch.setenv(f"DB_{k}", v)
    refs = write_refs(tmp_path / "refs", 3)
    out = tmp_path / "out"
    env_file = str(tmp_path / "none.env")
    ns = Namespace(out=str(out), env_file=env_file, refs=str(refs), n_speakers=2, hours=0.01, text_lines=900)
    assert sg.setup(ns) == 0
    setup_json = json.loads((out / "setup.json").read_text(encoding="utf-8"))
    assert setup_json["ok"] and setup_json["steps"]["speakers"] == 2 and setup_json["steps"]["pending_batches"] > 0
    row = mdb.call_with_retry(lambda cur: (cur.execute("SELECT COUNT(*) AS n, MIN(infra_id) AS i FROM speakers"),
                                           cur.fetchone())[1])
    assert row["n"] == 2 and row["i"] == "smoke-gpu"                       # 3명 중 앞에서 2명만 — 시험 화자 일부
    # 서버 없이 돌리기 위해 시험 config 의 백엔드만 가짜로(실제 시험에서는 sglang_omni 그대로)
    cfg_path = out / "config.yaml"
    c = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    c["tts"]["adapter"] = "lib.tts.fake.FakeTTSAdapter"
    c["tts"]["backend_options"] = {"fake": {"rate": 6.0}}
    c["synth_worker"].update({"poll_interval_sec": 0.1, "heartbeat_interval_sec": 1})
    cfg_path.write_text(yaml.safe_dump(c, allow_unicode=True, sort_keys=False), encoding="utf-8")
    assert sw.main(["--config", str(cfg_path), "--env-file", env_file, "--once", "--proc-index", "1"]) == 0
    (out / "gpu_mem.csv").write_text("1,1000\n2,64000\n", encoding="utf-8")
    assert sg.verify(Namespace(out=str(out), env_file=env_file, worker_codes="0", stop_sec=2.5)) == 0
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert s["ok"] and s["gpu_peak_gib"] == 62.5 and s["stop_to_exit_sec"] == 2.5 and s["n_flac"] > 0
    assert {"0_no_batch_left_running", "0_workers_stopped_cleanly", "9_worker_exit_codes_zero"} <= set(s["invariants"])
    assert "1_all_batches_synthesized" not in s["invariants"]                # 부분 정지 시험이라 제외
    assert s["throughput"]["utt_ok"] > 0 and s["throughput"]["fail_rate"] == 0.0


def test_setup_fails_when_fewer_speakers_than_requested(tmp_path, mdb, schema_db, monkeypatch):
    """요청한 화자 수(5)보다 목록이 짧으면(3명) setup 은 1 로 실패하고 setup.json 에 ok=false — 일부만 등록된 채 시험이 시작되지 않게."""
    _, creds = schema_db
    for k, v in (("HOST", creds.host), ("PORT", str(creds.port)), ("USER", creds.user), ("PASSWORD", creds.password),
                 ("NAME", creds.database)):
        monkeypatch.setenv(f"DB_{k}", v)
    refs = write_refs(tmp_path / "refs", 3)
    out = tmp_path / "out"
    ns = Namespace(out=str(out), env_file=str(tmp_path / "none.env"), refs=str(refs), n_speakers=5, hours=0.01, text_lines=900)
    assert sg.setup(ns) == 1
    assert json.loads((out / "setup.json").read_text(encoding="utf-8"))["ok"] is False


def test_verify_flags_nonzero_worker_exit_and_leftover_running(tmp_path, mdb, schema_db, monkeypatch):
    """작업자 종료 코드가 0 이 아니거나 점유 중 배치가 남으면 verify 는 1 (그레이스풀 종료가 안 된 것)."""
    _, creds = schema_db
    for k, v in (("HOST", creds.host), ("PORT", str(creds.port)), ("USER", creds.user), ("PASSWORD", creds.password),
                 ("NAME", creds.database)):
        monkeypatch.setenv(f"DB_{k}", v)
    refs = write_refs(tmp_path / "refs", 2)
    out = tmp_path / "out"
    env_file = str(tmp_path / "none.env")
    assert sg.setup(Namespace(out=str(out), env_file=env_file, refs=str(refs), n_speakers=2, hours=0.01, text_lines=900)) == 0
    mdb.call_with_retry(lambda cur: cur.execute("UPDATE batches SET status='synth_running' LIMIT 1"))
    assert sg.verify(Namespace(out=str(out), env_file=env_file, worker_codes="0 5", stop_sec=None)) == 1
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert not s["ok"]
    failed = {k for k, v in s["invariants"].items() if not v["ok"]}
    assert {"0_no_batch_left_running", "9_worker_exit_codes_zero", "0_workers_stopped_cleanly"} <= failed
    assert repo.count_pending(mdb, "smoke-gpu") >= 0 and Path(out / "setup.json").exists()


def _dbenv(monkeypatch, creds):
    for k, v in (("HOST", creds.host), ("PORT", str(creds.port)), ("USER", creds.user), ("PASSWORD", creds.password),
                 ("NAME", creds.database)):
        monkeypatch.setenv(f"DB_{k}", v)


def test_setup_text_file_is_copied_as_is_and_text_lines_caps(tmp_path, mdb, schema_db, monkeypatch):
    """--text-file: 그 줄이 그대로(앞에서 text_lines 줄까지) out/trial_texts.jsonl 로 복사돼 등록된다. make_trial_texts 는 부르지 않는다."""
    _dbenv(monkeypatch, schema_db[1])
    src = tmp_path / "mine.jsonl"
    rows_in = [{"text_id": f"trial-long-{i}", "text": "긴 문장 " * 30 + str(i), "type": "trial_long"} for i in range(40)]
    src.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows_in) + "\n", encoding="utf-8")
    monkeypatch.setattr(sg.make_trial_texts, "main", lambda *a, **k: pytest.fail("파일 지정 시 생성하면 안 된다"))
    out = tmp_path / "out"
    ns = Namespace(out=str(out), env_file=str(tmp_path / "none.env"), refs=str(write_refs(tmp_path / "refs", 2)),
                   n_speakers=2, hours=0.01, text_lines=25, text_file=str(src))
    sg.setup(ns)
    got = [json.loads(ln) for ln in (out / "trial_texts.jsonl").read_text(encoding="utf-8").splitlines()]
    assert got == rows_in[:25]


@pytest.mark.parametrize("bad", ['{"text_id":"a","text":"x","type":"prod"}', '{"text_id":"a","text":"x"}', "not json", ""])
def test_setup_text_file_rejects_bad_lines_with_exit_2(tmp_path, bad, capsys):
    """type 접두 위반·키 부족·JSON 아님·빈 파일·없는 파일은 exit 2 — DB 에 닿기 전에 멈춘다(미지정 기본 경로와 구분)."""
    src = tmp_path / "bad.jsonl"
    src.write_text(bad + "\n", encoding="utf-8")
    ns = Namespace(out=str(tmp_path / "out"), env_file=str(tmp_path / "e"), refs="x", n_speakers=1, hours=0.01,
                   text_lines=10, text_file=str(src))
    assert sg.setup(ns) == 2
    assert "입력 오류" in capsys.readouterr().err
    ns.text_file = str(tmp_path / "none.jsonl")
    assert sg.setup(ns) == 2


def test_setup_without_text_file_still_generates(tmp_path, monkeypatch):
    """text_file 미지정(속성 없음·None) → 기존대로 make_trial_texts 로 생성한다."""
    calls = []
    monkeypatch.setattr(sg.make_trial_texts, "main", lambda argv: calls.append(argv) or 9)
    monkeypatch.setattr(sg, "load_config", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("stop")))
    for ns in (Namespace(out=str(tmp_path / "o1"), env_file="e", refs="r", n_speakers=1, hours=0.01, text_lines=7),
               Namespace(out=str(tmp_path / "o2"), env_file="e", refs="r", n_speakers=1, hours=0.01, text_lines=7, text_file=None)):
        with pytest.raises(RuntimeError):
            sg.setup(ns)
    assert len(calls) == 2 and calls[0][calls[0].index("--lines") + 1] == "7"
