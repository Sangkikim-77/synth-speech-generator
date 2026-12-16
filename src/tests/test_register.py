"""등록 스크립트(LLD §13) — KPI-TT-06, refs.jsonl 별칭, 텍스트 샤드 등록. gen_config 메타(KPI-TT-04)."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from lib import repo
from lib.tts.fake import FakeTTSAdapter
from scripts import register_speakers as rs
from scripts import register_text_shards as rt
from tests.dbkit import mk_config_dict, write_config, write_ref_audio, write_refs, write_texts
from workflows import synth_worker as sw

INFRA = "test-infra"


def test_icl_requires_ref_text(tmp_path):
    """KPI-TT-06: prompt_mode=icl 인데 ref_text 없는 화자는 거부, x_vector_only 는 허용."""
    a = write_ref_audio(tmp_path / "a.flac")
    with pytest.raises(ValueError, match="ref_text"):
        rs.parse_ref({"ref_speaker_id": "s1", "ref_audio": str(a)}, "icl")
    ref, _, _ = rs.parse_ref({"ref_speaker_id": "s1", "ref_audio": str(a)}, "x_vector_only")
    assert ref.ref_text is None


def test_parse_ref_aliases_and_checks(tmp_path):
    """refs.jsonl 별칭(ref_speaker_id|speaker_id, ref_audio|audio, ref_text|text, dur) + 형식·파일 검사."""
    a = write_ref_audio(tmp_path / "a.flac")
    ref, dur, via = rs.parse_ref({"speaker_id": "ch1_SPK-2", "audio": str(a), "text": "안녕.", "dur": 6.7}, "icl")
    assert (ref.speaker_id, ref.ref_audio_path, ref.ref_text, dur, via) == ("ch1_SPK-2", str(a), "안녕.", 6.7, "audio_rel")
    for obj, msg in (({"ref_speaker_id": "../x", "ref_audio": str(a), "ref_text": "t"}, "형식"),
                     ({"ref_speaker_id": "s", "ref_text": "t"}, "ref_audio 없음"),
                     ({"ref_speaker_id": "s", "ref_audio": "/nope.flac", "ref_text": "t"}, "파일 없음")):
        with pytest.raises(ValueError, match=msg):
            rs.parse_ref(obj, "icl")
    rs.parse_ref({"ref_speaker_id": "s", "ref_audio": "/nope.flac", "ref_text": "t"}, "icl", check_audio=False)


def test_register_scripts_end_to_end(tmp_path, mdb):
    """register_speakers·register_text_shards CLI: 삽입·중복·거부·dry-run."""
    path, cfg = write_config(tmp_path / "c.yaml", mk_config_dict(tmp_path / "store", INFRA))
    refs = write_refs(tmp_path / "refs", 3)
    with refs.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"ref_speaker_id": "bad id", "ref_audio": "/x"}) + "\n{broken\n\n")
    base = ["--config", str(path), "--env-file", "none"]
    assert rs.main([*base, "--file", str(refs), "--dry-run"]) == 1
    assert repo.speaker_bin_state(mdb, INFRA) == []
    assert rs.main([*base, "--file", str(refs)]) == 1  # 거부 행 2개
    st = repo.speaker_bin_state(mdb, INFRA)
    assert len({s.speaker_id for s in st}) == 3 and len(st) == 3 * len(cfg.planner.length_bins)
    assert rs.main([*base, "--file", str(refs), "--infra", "other-infra"]) == 1  # 화자 전속 충돌
    good = tmp_path / "good.jsonl"
    good.write_text(refs.read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8")
    assert rs.main([*base, "--file", str(good)]) == 0  # exists 는 오류 아님
    write_texts(tmp_path / "t1.jsonl", 10)
    (tmp_path / "t2.jsonl").write_text('{"text_id": "a", "text": "가."}', encoding="utf-8")  # 개행 없는 마지막 줄
    assert rt.main([*base, "--glob", str(tmp_path / "t*.jsonl"), "--dry-run"]) == 0
    assert repo.open_shards(mdb, INFRA) == []
    assert rt.main([*base, "--glob", str(tmp_path / "t*.jsonl")]) == 0
    assert sorted(s.n_lines for s in repo.open_shards(mdb, INFRA)) == [1, 10]
    assert rt.main([*base, "--glob", str(tmp_path / "none*.jsonl")]) == 1
    bad = tmp_path / "bad.yaml"
    bad.write_text("x: 1\n", encoding="utf-8")
    assert rs.main(["--config", str(bad), "--file", str(refs)]) == 2
    assert rt.main(["--config", str(bad), "--glob", "x"]) == 2


def test_backend_recorded_in_gen_config(app_cfg, mdb):
    """KPI-TT-04: gen_configs.params_json 에 backend·library_version·model_size·prompt_mode(·commit) 기록."""
    tts = sw.resolve_tts_cfg(replace(app_cfg.tts, adapter="lib.tts.fake.FakeTTSAdapter"))
    a = FakeTTSAdapter(tts)
    gid = repo.get_or_create_gen_config(mdb, tts.tts_model, app_cfg.config_version, sw.gen_params(app_cfg, tts, a, None))
    row = mdb.call_with_retry(lambda cur: (cur.execute("SELECT tts_model, params_json FROM gen_configs WHERE"
                                                       " gen_config_id=%s", (gid,)), cur.fetchone())[1])
    params = json.loads(row["params_json"])
    for k in ("backend", "library_version", "model_size", "prompt_mode", "commit", "tts_model", "generation_kwargs"):
        assert k in params
    assert params["backend"] == "fake" and params["library_version"] == "fake-1"
    assert row["tts_model"] == tts.tts_model and "{" not in tts.tts_model


def test_non_object_lines_are_rejected_not_fatal(tmp_path, mdb):
    """BM-07: 배열·문자열·숫자 줄은 거부 행으로 세고 정상 행은 등록한다(전체 중단 없음)."""
    path, _ = write_config(tmp_path / "c.yaml", mk_config_dict(tmp_path / "store", INFRA))
    refs = write_refs(tmp_path / "refs", 2)
    with refs.open("a", encoding="utf-8") as f:
        f.write('["x", 1]\n"str"\n42\nnull\n')
    assert rs.main(["--config", str(path), "--env-file", "none", "--file", str(refs)]) == 1
    assert len({s.speaker_id for s in repo.speaker_bin_state(mdb, INFRA)}) == 2
    with pytest.raises(ValueError, match="JSON 객체"):
        rs.parse_ref(["x"], "icl")


def test_register_db_unavailable_exit_3(tmp_path, monkeypatch):
    """BM-06: DB 연결 불가 → exit 3(거부 행 코드 1 과 구분), traceback 없음."""
    for k, v in (("HOST", "127.0.0.1"), ("PORT", "1"), ("USER", "u"), ("PASSWORD", "p"), ("NAME", "x")):
        monkeypatch.setenv(f"SSGT_{k}", v)
    path, _ = write_config(tmp_path / "c.yaml", mk_config_dict(tmp_path / "store", INFRA, db__retry_max_sec=0.5))
    refs = write_refs(tmp_path / "refs", 1)
    base = ["--config", str(path), "--env-file", "none"]
    assert rs.main([*base, "--file", str(refs)]) == 3
    write_texts(tmp_path / "t.jsonl", 3)
    assert rt.main([*base, "--glob", str(tmp_path / "t.jsonl")]) == 3
