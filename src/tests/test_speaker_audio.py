'참조 음성의 정본 = DB BLOB'

from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import replace

import pytest

from lib import db as dbmod
from lib import repo
from lib.config import LengthBin
from lib.errors import SchemaError, SpeakerAudioError
from lib.tts.base import SpeakerRef
from lib.tts.sglang_omni import SglangOmniAdapter, data_uri_from_bytes
from scripts import register_speakers as rs
from tests import test_synth_worker as tsw
from tests.dbkit import SCHEMA, mk_config_dict, write_config, write_ref_audio
from workflows import synth_worker as sw

INFRA = tsw.INFRA

BINS = (LengthBin(0, 0.0, 2.0), LengthBin(1, 2.0, 5.0))


def q1(db, sql, args=()):
    return db.call_with_retry(lambda cur: (cur.execute(sql, args), cur.fetchone())[1])


def audio_of(path) -> repo.SpeakerAudio:
    return repo.make_speaker_audio(path.read_bytes(), "flac", 24000)


# ---------------------------------------------------------------- 왕복·sha256·재등록


def test_blob_roundtrip_and_sha256(mdb, tmp_path):
    """넣은 FLAC 바이트와 꺼낸 바이트가 같고(sha256 일치), 메타 열이 채워진다. 목록 쿼리용 get_speaker 는 BLOB 을 읽지 않는다."""
    wav = write_ref_audio(tmp_path / "a.flac", 2.0)
    a = audio_of(wav)
    info = repo.SpeakerInfo(platform="radio", gender_est="F", phone_like=False, dnsmos_ovrl=3.65,
                            source_ref={"channel_id": 8384, "speaker_id": "ch8384_SPEAKER_55", "segment_id": 13159785},
                            select_batch="example", meta={"scores": {"ovrl": 3.65}, "reserves": [{"a": 1}]})
    ref = SpeakerRef("spk1", str(wav), "참조 문장.")
    assert repo.register_speaker(mdb, "inf", ref, BINS, 2.0, a, info) == "inserted"
    got = repo.get_speaker_ref_audio(mdb, "spk1")
    assert got.data == wav.read_bytes() and got.sha256 == hashlib.sha256(wav.read_bytes()).hexdigest()
    assert got.fmt == "flac" and got.sample_rate == 24000 and got.mime == "audio/flac"
    row = q1(mdb, "SELECT * FROM speakers WHERE speaker_id='spk1'")
    assert row["ref_audio_sha256"] == a.sha256 and row["platform"] == "radio" and row["gender_est"] == "F"
    assert row["phone_like"] == 0 and abs(row["dnsmos_ovrl"] - 3.65) < 1e-4 and row["select_batch"] == "example"
    assert json.loads(row["source_ref"])["channel_id"] == 8384 and json.loads(row["meta"])["reserves"] == [{"a": 1}]
    meta_only = repo.get_speaker(mdb, "spk1")
    assert meta_only.ref_audio_bytes is None and meta_only.ref_audio_sha256 == a.sha256
    assert repo.get_speaker_ref_audio(mdb, "nobody") is None


def test_reregister_same_sha_skips_and_different_sha_is_refused(mdb, tmp_path):
    """같은 화자·같은 sha256 → exists(건너뜀), 다른 sha256 → mismatch(거부, DB 불변), 다른 인프라 → conflict."""
    a = audio_of(write_ref_audio(tmp_path / "a.flac", 1.0))
    b = audio_of(write_ref_audio(tmp_path / "b.flac", 2.0))
    ref = SpeakerRef("s1", None, "참조.")
    assert repo.register_speaker(mdb, "inf", ref, BINS, audio=a) == "inserted"
    assert repo.register_speaker(mdb, "inf", ref, BINS, audio=a) == "exists"
    assert repo.register_speaker(mdb, "inf", ref, BINS, audio=b) == "mismatch"
    assert repo.get_speaker_ref_audio(mdb, "s1").sha256 == a.sha256            # 덮어쓰이지 않았다
    assert repo.register_speaker(mdb, "inf2", ref, BINS, audio=a) == "conflict"
    assert q1(mdb, "SELECT COUNT(*) AS n FROM agg_speaker_bin WHERE speaker_id='s1'")["n"] == 2


def test_replace_only_with_flag_and_never_when_in_use(mdb, tmp_path):
    """--replace(replace_audio=True)로만 교체. 이미 점유·합성된 배치가 있으면 그래도 in_use 로 거부(목소리가 도중에 바뀌면 안 된다)."""
    a = audio_of(write_ref_audio(tmp_path / "a.flac", 1.0))
    b = audio_of(write_ref_audio(tmp_path / "b.flac", 2.0))
    ref = SpeakerRef("s1", None, "참조.")
    repo.register_speaker(mdb, "inf", ref, BINS, audio=a)
    assert repo.register_speaker(mdb, "inf", ref, BINS, audio=b, replace_audio=True) == "replaced"
    assert repo.get_speaker_ref_audio(mdb, "s1").sha256 == b.sha256
    plan = repo.BatchPlan("inf", "s1", 0, (repo.PlannedUtt("t0", "가나다라마바.", None, 6, 1.0),))
    repo.insert_planned_batch(mdb, plan, "v")
    assert repo.register_speaker(mdb, "inf", ref, BINS, audio=a, replace_audio=True) == "replaced"   # pending 배치는 교체 허용
    mdb.call_with_retry(lambda cur: cur.execute("UPDATE batches SET status='synth_running' WHERE speaker_id='s1'"))
    assert repo.register_speaker(mdb, "inf", ref, BINS, audio=b, replace_audio=True) == "in_use"
    assert repo.get_speaker_ref_audio(mdb, "s1").sha256 == a.sha256


def test_register_reads_file_when_audio_not_given(mdb, tmp_path):
    """audio 를 안 주면 ref_audio_path 의 파일을 읽어 넣는다(기존 호출 호환). 파일이 없으면 ValueError."""
    wav = write_ref_audio(tmp_path / "a.flac")
    assert repo.register_speaker(mdb, "inf", SpeakerRef("s1", str(wav), "t"), BINS) == "inserted"
    assert repo.get_speaker_ref_audio(mdb, "s1").data == wav.read_bytes()
    with pytest.raises(ValueError, match="읽기 실패"):
        repo.register_speaker(mdb, "inf", SpeakerRef("s2", "/nope.flac", "t"), BINS)
    with pytest.raises(ValueError, match="바이트도 경로도"):
        repo.register_speaker(mdb, "inf", SpeakerRef("s3", None, "t"), BINS)


# ---------------------------------------------------------------- 손상 감지


def test_corrupted_blob_is_detected(mdb, tmp_path):
    """BLOB 한 바이트가 바뀌면(디스크·전송 손상) sha256 불일치로 SpeakerAudioError. 비어도 마찬가지."""
    a = audio_of(write_ref_audio(tmp_path / "a.flac"))
    repo.register_speaker(mdb, "inf", SpeakerRef("s1", None, "t"), BINS, audio=a)
    mdb.call_with_retry(lambda cur: cur.execute(
        "UPDATE speakers SET ref_audio_blob = CONCAT(SUBSTRING(ref_audio_blob, 1, 10), 'X', SUBSTRING(ref_audio_blob, 12))"
        " WHERE speaker_id='s1'"))
    with pytest.raises(SpeakerAudioError, match="sha256 불일치"):
        repo.get_speaker_ref_audio(mdb, "s1")
    mdb.call_with_retry(lambda cur: cur.execute("UPDATE speakers SET ref_audio_blob = '' WHERE speaker_id='s1'"))
    with pytest.raises(SpeakerAudioError, match="비었다"):
        repo.get_speaker_ref_audio(mdb, "s1")
    with pytest.raises(SpeakerAudioError, match="없음"):
        repo.load_speaker_audio(mdb, SpeakerRef("ghost", None, "t"))


# ---------------------------------------------------------------- 작업자: DB 바이트로 요청을 만든다


def test_worker_builds_request_from_db_bytes_not_from_file(tmp_path, mdb):
    """등록 후 원본 파일을 지우고 ref_audio_path 를 NULL 로 만들어도 합성된다 — 서버로 가는 ref_audio 는 DB 바이트의 base64."""
    path, cfg, root = tsw.setup(tmp_path, mdb, n_batches=1, n_utts=4, speakers=("s1",))
    wav = tmp_path / "s1.flac"
    original = wav.read_bytes()
    wav.unlink()
    mdb.call_with_retry(lambda cur: cur.execute("UPDATE speakers SET ref_audio_path=NULL"))
    w = tsw.make_worker(cfg, mdb)
    seen = []
    orig = w.adapter.build_prompt
    w.adapter.build_prompt = lambda ref: (seen.append(ref), orig(ref))[1]
    assert w.run(once=True) == 0 and w.outcomes == ["committed"]
    assert len(seen) == 1 and seen[0].ref_audio_bytes == original and seen[0].ref_audio_path is None
    assert seen[0].ref_audio_sha256 == hashlib.sha256(original).hexdigest()


def test_worker_fails_batch_on_corrupted_speaker_audio(tmp_path, mdb):
    """DB BLOB 이 손상됐으면 서버에 보내지 않고 배치를 failed 로(사유에 sha256 불일치) — 손상 음성으로 합성하지 않는다."""
    path, cfg, root = tsw.setup(tmp_path, mdb, n_batches=1, n_utts=4, speakers=("s1",))
    mdb.call_with_retry(lambda cur: cur.execute(
        "UPDATE speakers SET ref_audio_blob = CONCAT('X', SUBSTRING(ref_audio_blob, 2)) WHERE speaker_id='s1'"))
    w = tsw.make_worker(cfg, mdb)
    assert w.run(once=True) == 0 and w.outcomes == ["failed"]
    b = q1(mdb, "SELECT status, error FROM batches")
    assert b["status"] == "failed" and "sha256 불일치" in b["error"]
    assert q1(mdb, "SELECT COUNT(*) AS n FROM utterances WHERE status='synthesized'")["n"] == 0


def test_prompt_cache_key_changes_when_audio_is_replaced(app_cfg):
    """화자 음성이 교체(sha256 변경)되면 프롬프트 캐시 키가 달라져 낡은 프롬프트를 재사용하지 않는다."""
    cache = sw.PromptCache(sw.resolve_tts_cfg(app_cfg.tts))
    calls = []
    for sha in ("aaa", "aaa", "bbb"):
        cache.get(SpeakerRef("s", None, "t", ref_audio_sha256=sha), lambda r: calls.append(r.ref_audio_sha256))
    assert calls == ["aaa", "bbb"]


# ---------------------------------------------------------------- 어댑터: 바이트 입력


def test_adapter_encodes_bytes_and_requires_some_source(app_cfg):
    """바이트가 있으면 그것을 base64 data URI 로(파일을 읽지 않는다). 바이트도 경로도 없으면 ValueError, path 전송은 경로 필수."""
    cfg = replace(app_cfg.tts, model_size="0.6B", backend_options={"sglang_omni": {
        "commit": "072753f80709d81f3af4f1a77a1c048a81fbe4bd", "model_id": "Qwen/Qwen3-TTS-12Hz-{model_size}-Base"}})
    a = SglangOmniAdapter(cfg)
    data = b"fLaC-fake-bytes"
    p = a.build_prompt(SpeakerRef("s", "/does/not/exist.flac", "참조", data, "flac"))
    assert p["ref_audio"] == data_uri_from_bytes(data, "flac") and p["ref_audio"].startswith("data:audio/flac;base64,")
    assert base64.b64decode(p["ref_audio"].split(",", 1)[1]) == data
    with pytest.raises(ValueError, match="바이트도 경로도"):
        a.build_prompt(SpeakerRef("s", None, "참조"))
    pa = SglangOmniAdapter(replace(cfg, backend_options={"sglang_omni": {**cfg.backend_options["sglang_omni"],
                                                                         "ref_audio_transport": "path"}}))
    with pytest.raises(ValueError, match="ref_audio_path"):
        pa.build_prompt(SpeakerRef("s", None, "참조", data, "flac"))


# ---------------------------------------------------------------- register_speakers CLI 의 BLOB 등록


def refs_dir(tmp_path, n=3):
    """화자 선별 산출물 형태: ref_audio 는 컨테이너 경로(/app/...), audio 는 refs.jsonl 기준 상대경로."""
    d = tmp_path / "sel"
    (d / "refs").mkdir(parents=True)
    lines = []
    for i in range(n):
        write_ref_audio(d / "refs" / f"spk{i}.flac", 1.0 + i * 0.1)
        lines.append(json.dumps({
            "ref_speaker_id": f"spk{i:06d}", "batch": "example", "platform": "radio", "audio": f"refs/spk{i}.flac",
            "ref_audio": f"/app/output/speaker_refs/x/refs/spk{i}.flac", "ref_text": f"참조 {i}.", "duration": 1.0 + i * 0.1,
            "gender_est": "F", "phone_like": False, "source_ref": {"channel_id": 1, "speaker_id": f"c{i}", "segment_id": i},
            "scores": {"ovrl": 3.5, "sig": 3.8}, "reserves": [{"audio": "refs/reserves/x.flac"}]}, ensure_ascii=False))
    (d / "refs.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return d


def test_register_cli_stores_blob_meta_and_host_path(tmp_path, mdb, capsys):
    """CLI: audio 상대경로로 호스트 실제 파일을 찾아 BLOB 으로 넣고(경로는 호스트 절대경로로 기록), 메타·나머지를 열/JSON 에 나눠 담는다."""
    d = refs_dir(tmp_path)
    path, cfg = write_config(tmp_path / "c.yaml", mk_config_dict(tmp_path / "store", INFRA))
    base = ["--config", str(path), "--env-file", "none", "--file", str(d / "refs.jsonl")]
    assert rs.main([*base, "--dry-run"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["would_insert"] == 3 and out["via"] == {"audio_rel": 3} and out["total_bytes"] > 0
    assert rs.main(base) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["inserted"] == 3
    row = q1(mdb, "SELECT * FROM speakers WHERE speaker_id='spk000001'")
    assert row["ref_audio_path"] == str(d / "refs" / "spk1.flac")             # /app/... 가 아니라 호스트 절대경로
    assert bytes(row["ref_audio_blob"]) == (d / "refs" / "spk1.flac").read_bytes()
    assert row["ref_sample_rate"] == 24000 and row["ref_audio_format"] == "flac"
    assert row["platform"] == "radio" and row["select_batch"] == "example" and abs(row["dnsmos_ovrl"] - 3.5) < 1e-4
    meta = json.loads(row["meta"])
    assert meta["scores"]["sig"] == 3.8 and meta["reserves"] and "ref_text" not in meta and "audio" not in meta
    # 재실행: 같은 sha256 → 전부 exists, 거부 없음
    assert rs.main(base) == 0 and json.loads(capsys.readouterr().out)["exists"] == 3


def test_register_cli_mismatch_replace_and_limit(tmp_path, mdb, capsys):
    """파일이 바뀌면 거부(exit 1, mismatch), --replace 면 교체. --limit 은 앞에서 N 명만."""
    d = refs_dir(tmp_path)
    path, _ = write_config(tmp_path / "c.yaml", mk_config_dict(tmp_path / "store", INFRA))
    base = ["--config", str(path), "--env-file", "none", "--file", str(d / "refs.jsonl")]
    assert rs.main([*base, "--limit", "2"]) == 0
    assert q1(mdb, "SELECT COUNT(*) AS n FROM speakers")["n"] == 2
    capsys.readouterr()
    write_ref_audio(d / "refs" / "spk0.flac", 3.0)                           # 같은 화자, 다른 음성
    assert rs.main(base) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["mismatch"] == 1 and out["exists"] == 1 and out["inserted"] == 1
    old = q1(mdb, "SELECT ref_audio_sha256 AS s FROM speakers WHERE speaker_id='spk000000'")["s"]
    assert rs.main([*base, "--replace"]) == 0
    assert q1(mdb, "SELECT ref_audio_sha256 AS s FROM speakers WHERE speaker_id='spk000000'")["s"] != old


def test_register_cli_rejects_undecodable_audio_and_no_check_needs_dry_run(tmp_path, mdb, capsys):
    """디코딩 안 되는 파일은 거부(DB 에 안 들어간다). --no-check-audio 는 --dry-run 에서만(DB 에는 실제 음성이 필요)."""
    d = refs_dir(tmp_path, 2)
    (d / "refs" / "spk1.flac").write_bytes(b"not a flac")
    path, _ = write_config(tmp_path / "c.yaml", mk_config_dict(tmp_path / "store", INFRA))
    base = ["--config", str(path), "--env-file", "none", "--file", str(d / "refs.jsonl")]
    assert rs.main(base) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["inserted"] == 1 and out["rejected"] == 1
    assert q1(mdb, "SELECT COUNT(*) AS n FROM speakers")["n"] == 1
    assert rs.main([*base, "--no-check-audio"]) == 2
    assert rs.main([*base, "--no-check-audio", "--dry-run"]) == 0


# ---------------------------------------------------------------- 경로 매핑(순수 함수)


def test_read_audio_and_empty_bytes_errors(tmp_path):
    """read_audio: 없는 파일·디코딩 불가는 ValueError(사유에 경로), 정상 FLAC 은 형식·표본률을 읽는다. 빈 바이트는 SpeakerAudio 불가."""
    with pytest.raises(ValueError, match="읽기 실패"):
        rs.read_audio(str(tmp_path / "none.flac"))
    bad = tmp_path / "bad.flac"
    bad.write_bytes(b"xx")
    with pytest.raises(ValueError, match="디코딩 실패"):
        rs.read_audio(str(bad))
    good = write_ref_audio(tmp_path / "g.flac")
    a = rs.read_audio(str(good))
    assert (a.fmt, a.sample_rate, a.data) == ("flac", 24000, good.read_bytes())
    with pytest.raises(ValueError, match="비었다"):
        repo.make_speaker_audio(b"")


def test_prefix_map_respects_component_boundary():
    """/app=/host 는 /app/x 에는 걸리고 /application/x 에는 안 걸린다. 첫 일치 우선."""
    maps = rs.parse_prefix_map(["/app=/host/proj/", "/data=/mnt/d"])
    assert rs.apply_prefix_map("/app/output/a.flac", maps) == "/host/proj/output/a.flac"
    assert rs.apply_prefix_map("/app", maps) == "/host/proj"
    assert rs.apply_prefix_map("/application/x.flac", maps) == "/application/x.flac"
    assert rs.apply_prefix_map("/data/y", maps) == "/mnt/d/y"
    for bad in ("nomap", "=/x", "/x="):
        with pytest.raises(ValueError, match="SRC=DST"):
            rs.parse_prefix_map([bad])


def test_audio_candidates_order_and_via(tmp_path):
    """후보 순서: prefix map → audio(refs.jsonl 기준 상대) → ref_audio 그대로. 컨테이너 경로가 우연히 실재해도 호스트 경로가 앞선다."""
    (tmp_path / "refs").mkdir()
    real = write_ref_audio(tmp_path / "refs" / "a.flac")
    obj = {"ref_speaker_id": "s", "ref_audio": "/app/refs/a.flac", "audio": "refs/a.flac", "ref_text": "t"}
    c = rs.audio_candidates(obj, str(tmp_path), [("/app", str(tmp_path))])
    assert [v for v, _ in c] == ["prefix_map", "as_is"]       # prefix map 결과와 audio 경로가 같으면 중복 제거
    c = rs.audio_candidates(obj, str(tmp_path), [])
    assert [v for v, _ in c] == ["audio_rel", "as_is"] and c[0][1] == str(real)
    ref, _, via = rs.parse_ref(obj, "icl", True, str(tmp_path), [])
    assert via == "audio_rel" and ref.ref_audio_path == str(real)
    with pytest.raises(ValueError, match="시험한 경로"):
        rs.parse_ref({**obj, "audio": "refs/none.flac"}, "icl", True, str(tmp_path), [])


# ---------------------------------------------------------------- 스키마 이행(v1 → v2)

V1_SPEAKERS = """CREATE TABLE speakers (
  speaker_id VARCHAR(64) NOT NULL PRIMARY KEY, infra_id VARCHAR(32) NOT NULL, ref_audio_path VARCHAR(512) NOT NULL,
  ref_text TEXT NULL, ref_duration_sec FLOAT NULL, active TINYINT(1) NOT NULL DEFAULT 1,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP, KEY idx_infra_active (infra_id, active)) ENGINE=InnoDB"""


def columns(db) -> dict[str, tuple]:
    rows = db.call_with_retry(lambda cur: (cur.execute(
        "SELECT COLUMN_NAME AS c, COLUMN_TYPE AS t, IS_NULLABLE AS n, COLUMN_DEFAULT AS d FROM information_schema.COLUMNS"
        " WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='speakers'"), cur.fetchall())[1])
    return {r["c"]: (r["t"], r["n"], r["d"]) for r in rows}


def test_migration_from_v1_is_idempotent_and_matches_fresh_ddl(fresh_db):
    """이전 판(BLOB 없음) 빈 표를 apply_schema 가 새 판과 같은 열 구성으로 이행한다. 두 번 해도 변화 없음(멱등)."""
    fresh = columns(fresh_db)
    fresh_db.call_with_retry(lambda cur: (cur.execute("DROP TABLE speakers"), cur.execute(V1_SPEAKERS)))
    fresh_db.call_with_retry(lambda cur: cur.execute("UPDATE schema_meta SET v='1' WHERE k='schema_version'"))
    assert "ref_audio_blob" not in columns(fresh_db)
    n1 = dbmod.apply_schema(fresh_db, SCHEMA)
    assert columns(fresh_db) == fresh                                              # 열·형·NULL 허용·기본값까지 같다
    assert q1(fresh_db, "SELECT v FROM schema_meta WHERE k='schema_version'")["v"] == "8"   # v1 → v2 → v3 → v4 → v5 → v6 → v7 → v8
    assert dbmod.migrate_schema(fresh_db) == []                                    # 두 번째는 할 일 없음
    assert dbmod.apply_schema(fresh_db, SCHEMA) == n1 and columns(fresh_db) == fresh


def test_migration_refuses_non_empty_v1_table(fresh_db):
    """행이 있는 v1 표에 NOT NULL BLOB 열을 더하면 빈 값이 조용히 들어가므로 SchemaError — 데이터는 그대로."""
    fresh_db.call_with_retry(lambda cur: (cur.execute("DROP TABLE speakers"), cur.execute(V1_SPEAKERS),
                                          cur.execute("INSERT INTO speakers (speaker_id, infra_id, ref_audio_path)"
                                                      " VALUES ('old', 'inf', '/x.flac')")))
    with pytest.raises(SchemaError, match="1 행"):
        dbmod.migrate_schema(fresh_db)
    assert q1(fresh_db, "SELECT COUNT(*) AS n FROM speakers")["n"] == 1


def test_blob_columns_survive_large_audio(mdb):
    """화자당 ≈0.5 MB"""

    big = repo.make_speaker_audio(bytes(range(256)) * 20_000, "flac", 24000)        # ≈5 MB
    assert repo.register_speaker(mdb, "inf", SpeakerRef("big", None, "t"), BINS, audio=big) == "inserted"
    got = repo.get_speaker_ref_audio(mdb, "big")
    assert len(got.data) == len(big.data) and got.sha256 == big.sha256


def test_apply_schema_cli_dry_run_then_apply_then_refuse(tmp_path, fresh_db, capsys):
    """scripts.apply_schema: dry-run 은 아무것도 안 바꾸고 바꿀 항목만 말한다 → 적용 → 재실행 변화 없음 → 행 있는 v1 은 exit 4."""
    from scripts import apply_schema as cli
    path, _ = write_config(tmp_path / "c.yaml", mk_config_dict(tmp_path / "store", INFRA))
    base = ["--config", str(path), "--env-file", "none"]
    fresh_db.call_with_retry(lambda cur: (cur.execute("DROP TABLE speakers"), cur.execute(V1_SPEAKERS),
                                          cur.execute("UPDATE schema_meta SET v='1' WHERE k='schema_version'")))
    assert cli.main([*base, "--dry-run"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["dry_run"] and out["schema_version"] == "1" and "ref_audio_blob" in out["pending"]
    assert "ref_audio_blob" not in columns(fresh_db)                         # dry-run 은 바꾸지 않았다
    assert cli.main(base) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["pending_after"] == [] and "ref_audio_blob" in columns(fresh_db)
    assert cli.main(base) == 0 and json.loads(capsys.readouterr().out)["pending_after"] == []
    fresh_db.call_with_retry(lambda cur: (cur.execute("DROP TABLE speakers"), cur.execute(V1_SPEAKERS),
                                          cur.execute("INSERT INTO speakers (speaker_id, infra_id, ref_audio_path)"
                                                      " VALUES ('old', 'inf', '/x.flac')")))
    assert cli.main(base) == 4                                               # 행이 있는 v1: 조용히 빈 BLOB 을 만들지 않는다
    assert cli.main(["--config", str(tmp_path / "none.yaml")]) == 2
