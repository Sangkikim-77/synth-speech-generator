'register_speakers --allow-in-use'

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lib import repo
from lib.config import LengthBin
from lib.tts.base import SpeakerRef
from scripts import register_speakers as rs
from tests.dbkit import mk_config_dict, write_config, write_ref_audio

INFRA = "test-infra"
BINS = (LengthBin(0, 0.0, 2.0), LengthBin(1, 2.0, 5.0))


def q(db, sql, args=()):
    return db.call_with_retry(lambda cur: (cur.execute(sql, args), cur.fetchall())[1])


def write_refs_sec(d: Path, ids: list[str], sec: float, text: str = "참조 문장입니다.") -> Path:
    """ids 각각에 sec 초짜리 참조 음성(길이가 다르면 sha 가 다르다)을 만든 refs.jsonl."""
    d.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({"ref_speaker_id": s, "ref_audio": str(write_ref_audio(d / f"{s}.flac", sec)), "ref_text": text,
                         "duration": sec}, ensure_ascii=False) for s in ids]
    p = d / "refs.jsonl"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def add_batch(db, spk: str, status: str) -> int:
    """화자의 배치 1개(발화 1개) — status 로 직접 전이(합성 완료면 발화도 synthesized + 경로)."""
    plan = repo.BatchPlan(INFRA, spk, 0, (repo.PlannedUtt(f"t-{spk}-{status}", "가나다라마바.", None, 6, 1.0),))
    bid = repo.insert_planned_batch(db, plan, "v")
    q(db, "UPDATE batches SET status=%s WHERE batch_id=%s", (status, bid))
    if status in ("synthesized", "qc_done"):
        q(db, "UPDATE utterances SET status='synthesized', filepath=%s, duration_sec=1.0 WHERE batch_id=%s",
          (f"audio/{spk}/{bid}/x.flac", bid))
    return bid


def synth_state(db) -> tuple:
    """batches·utterances 전 행(갱신 시각 열 제외) — 교체 전후 같아야 한다."""
    vol = {"created_at", "updated_at", "heartbeat_at"}
    return tuple(tuple(sorted((k, repr(v)) for k, v in r.items() if k not in vol))
                 for t in ("batches", "utterances") for r in q(db, f"SELECT * FROM {t} ORDER BY 1"))


def spk_row(db, s: str) -> dict:
    return q(db, "SELECT speaker_id, ref_audio_sha256, ref_audio_format, ref_sample_rate, ref_duration_sec, ref_text,"
                 " LENGTH(ref_audio_blob) AS n FROM speakers WHERE speaker_id=%s", (s,))[0]


class Env:
    """화자 sA(합성음 있음)·sB(합성음 있음)·sP(pending 만)·sR(synth_running)·sQ(qc_running) 가 sec=1 참조로 등록된 상태."""

    def __init__(self, tmp: Path, db) -> None:
        self.tmp, self.db = tmp, db
        self.cfg_path, _ = write_config(tmp / "c.yaml", mk_config_dict(tmp / "store", INFRA))
        self.ids = ["sA", "sB", "sP", "sR", "sQ"]
        old = write_refs_sec(tmp / "old", self.ids, 1.0)
        assert self.run(old) == 0
        add_batch(db, "sA", "synthesized")
        add_batch(db, "sB", "synthesized")
        add_batch(db, "sP", "pending")
        add_batch(db, "sR", "synth_running")
        add_batch(db, "sQ", "qc_running")
        self.old_sha = {s: spk_row(db, s)["ref_audio_sha256"] for s in self.ids}
        self.new = write_refs_sec(tmp / "new", self.ids, 2.0, "새 참조 문장입니다.")   # 같은 화자 · 다른 소리(sha 다름) · 다른 문장

    def run(self, refs: Path, *extra: str) -> int:
        return rs.main(["--config", str(self.cfg_path), "--env-file", "none", "--file", str(refs), *extra])


@pytest.fixture
def env(tmp_path, mdb):
    return Env(tmp_path, mdb)


def out_json(capsys) -> dict:
    return json.loads(capsys.readouterr().out.strip().splitlines()[-1])


def test_default_replace_still_refuses_in_use(env, capsys):
    """① --allow-in-use 없이는 합성 기록이 있는 화자는 --replace 여도 in_use(대조군: pending 만인 sP 는 교체) — 합성 상태·음성 불변."""
    before = synth_state(env.db)
    assert env.run(env.new, "--replace") == 1
    o = out_json(capsys)
    assert o["in_use"] == 4 and o["replaced"] == 1 and o["replaced_in_use"] == 0 and "sha256_changes" in o
    assert o["sha256_changes"] == [] and o["replaced_in_use_ids"] == []
    for s in ("sA", "sB", "sR", "sQ"):
        assert spk_row(env.db, s)["ref_audio_sha256"] == env.old_sha[s]
    assert spk_row(env.db, "sP")["ref_audio_sha256"] != env.old_sha["sP"]
    assert synth_state(env.db) == before


def test_allow_in_use_replaces_only_listed_and_keeps_synth(env, capsys):
    """② 목록(sA)만 교체 — speakers 행의 음성·sha·길이·문장이 바뀌고 batches·utterances 는 한 글자도 안 바뀐다. ③ 목록 밖(sB)은 in_use 거부."""
    before = synth_state(env.db)
    old_blob_n = spk_row(env.db, "sA")["n"]
    assert env.run(env.new, "--replace", "--allow-in-use", "sA") == 1       # sB·sR·sQ 가 거부라 종료 1
    o = out_json(capsys)
    assert o["replaced_in_use"] == 1 and o["replaced_in_use_ids"] == ["sA"] and o["allow_in_use_requested"] == ["sA"]
    assert o["in_use"] == 3 and o["busy"] == 0 and o["replaced"] == 1       # in_use = sB·sR·sQ(목록 밖), replaced = sP(pending 만)
    a = spk_row(env.db, "sA")
    assert a["ref_audio_sha256"] != env.old_sha["sA"] and a["ref_text"] == "새 참조 문장입니다."
    assert abs(a["ref_duration_sec"] - 2.0) < 1e-3 and a["n"] > old_blob_n and a["ref_audio_format"] == "flac"
    assert a["ref_sample_rate"] == 24000
    assert o["sha256_changes"] == [{"speaker_id": "sA", "before": env.old_sha["sA"], "after": a["ref_audio_sha256"]}]
    assert spk_row(env.db, "sB")["ref_audio_sha256"] == env.old_sha["sB"]   # 목록 밖 — 거부
    assert synth_state(env.db) == before                                    # 합성음·배치 불변


@pytest.mark.parametrize("spk", ["sR", "sQ"])
def test_allow_in_use_refuses_when_batch_is_live(env, capsys, spk):
    """④ 목록에 있어도 점유 중 배치(synth_running·qc_running)가 있으면 교체하지 않는다(busy) — 진행 중 배치가 목소리를 중간에 못 바꾼다."""
    before = synth_state(env.db)
    assert env.run(env.new, "--replace", "--allow-in-use", spk) == 1
    o = out_json(capsys)
    assert o["busy"] == 1 and o["replaced_in_use"] == 0 and o["replaced_in_use_ids"] == []
    assert spk_row(env.db, spk)["ref_audio_sha256"] == env.old_sha[spk]
    assert synth_state(env.db) == before
    # 점유가 끝나면(synthesized) 같은 명령이 교체한다
    q(env.db, "UPDATE batches SET status='synthesized' WHERE speaker_id=%s", (spk,))
    assert env.run(env.new, "--replace", "--allow-in-use", spk) == 1
    assert out_json(capsys)["replaced_in_use_ids"] == [spk]
    assert spk_row(env.db, spk)["ref_audio_sha256"] != env.old_sha[spk]


def test_listed_speaker_without_synth_history_counts_as_plain_replaced(env, capsys):
    """합성 기록이 없는(pending 만) 목록 화자는 allow_in_use 가 아니라 기존 replaced 로 센다(두 집계가 섞이지 않는다)."""
    assert env.run(env.new, "--replace", "--allow-in-use", "sP") == 1
    o = out_json(capsys)
    assert o["replaced"] == 1 and o["replaced_in_use"] == 0 and o["replaced_in_use_ids"] == [] and o["allow_in_use_requested"] == ["sP"]


def test_listed_speaker_missing_in_db_is_error_and_writes_nothing(env, tmp_path, capsys):
    """⑤ 목록에 있는데 DB 에 없는 화자 → exit 2, 같은 목록의 다른 화자(sA)도 교체되지 않는다(쓰기 전 중단)."""
    extra = write_refs_sec(tmp_path / "ghost", ["sA", "ghost"], 2.0)
    before = synth_state(env.db)
    assert env.run(extra, "--replace", "--allow-in-use", "sA", "ghost") == 2
    assert spk_row(env.db, "sA")["ref_audio_sha256"] == env.old_sha["sA"]
    assert synth_state(env.db) == before
    assert q(env.db, "SELECT COUNT(*) AS n FROM speakers WHERE speaker_id='ghost'")[0]["n"] == 0
    capsys.readouterr()


def test_listed_speaker_absent_from_refs_is_error(env, tmp_path):
    """목록의 화자가 이번 refs.jsonl 에 없으면(오타·누락) 쓰기 전에 exit 2 — 나머지도 교체하지 않는다."""
    sub = write_refs_sec(tmp_path / "sub", ["sA"], 2.0)
    assert env.run(sub, "--replace", "--allow-in-use", "sA", "sB") == 2
    assert spk_row(env.db, "sA")["ref_audio_sha256"] == env.old_sha["sA"]


def test_allow_in_use_requires_replace_and_rejects_wildcards(env, tmp_path):
    """⑥ --replace 없이 옵션만 → exit 2(교체 없음). 와일드카드·빈 목록·없는 파일도 exit 2. 어느 경우도 DB 불변."""
    before = synth_state(env.db)
    assert env.run(env.new, "--allow-in-use", "sA") == 2
    for bad in ("*", "all?", "s*", "../x"):
        assert env.run(env.new, "--replace", "--allow-in-use", bad) == 2
    empty = tmp_path / "empty.txt"
    empty.write_text("# 주석뿐\n\n", encoding="utf-8")
    assert env.run(env.new, "--replace", "--allow-in-use-file", str(empty)) == 2
    assert env.run(env.new, "--replace", "--allow-in-use-file", str(tmp_path / "nope.txt")) == 2
    assert env.run(env.new, "--allow-in-use-file", str(empty)) == 2
    for s in env.ids:
        assert spk_row(env.db, s)["ref_audio_sha256"] == env.old_sha[s]
    assert synth_state(env.db) == before


def test_allow_in_use_file_and_idempotent_rerun(env, tmp_path, capsys):
    """파일 목록(주석·빈 줄·옵션과 합침) + ⑦ 멱등 — 같은 명령을 다시 돌리면 sha 가 같아 exists(교체 0·종료 0 이 되는 화자만 남는다)."""
    lst = tmp_path / "allow.txt"
    lst.write_text("# 사람 결정 2026-11-04\nsA   # 12초 참조\n\nsB\n", encoding="utf-8")
    only = write_refs_sec(tmp_path / "only", ["sA", "sB"], 2.0, "새 참조 문장입니다.")
    assert env.run(only, "--replace", "--allow-in-use-file", str(lst)) == 0
    o = out_json(capsys)
    assert o["replaced_in_use"] == 2 and o["replaced_in_use_ids"] == ["sA", "sB"] and o["allow_in_use_requested"] == ["sA", "sB"]
    assert [c["speaker_id"] for c in o["sha256_changes"]] == ["sA", "sB"]
    after = {s: spk_row(env.db, s)["ref_audio_sha256"] for s in ("sA", "sB")}
    assert env.run(only, "--replace", "--allow-in-use-file", str(lst), "--allow-in-use", "sA") == 0   # 옵션과 파일 합침·중복 제거
    o2 = out_json(capsys)
    assert o2["exists"] == 2 and o2["replaced_in_use"] == 0 and o2["sha256_changes"] == [] and o2["allow_in_use_requested"] == ["sA", "sB"]
    assert {s: spk_row(env.db, s)["ref_audio_sha256"] for s in ("sA", "sB")} == after


def test_dry_run_with_allow_in_use_writes_nothing(env, capsys):
    """--dry-run 은 DB 에 접속하지 않는다 — 목록 검증(형식·refs 안)만 하고 아무것도 안 바꾼다."""
    before = synth_state(env.db)
    assert env.run(env.new, "--replace", "--allow-in-use", "sA", "--dry-run") == 0
    assert out_json(capsys)["replaced_in_use"] == 0
    assert spk_row(env.db, "sA")["ref_audio_sha256"] == env.old_sha["sA"] and synth_state(env.db) == before
    assert env.run(env.new, "--replace", "--allow-in-use", "ghost", "--dry-run") == 2     # refs 에 없는 id


def test_repo_level_contract(mdb, tmp_path):
    """repo.register_speaker: allow_in_use 는 replace_audio 없이 ValueError · 없는 화자는 'missing'(삽입하지 않음) · 이전 sha256 을 돌려준다."""
    a = repo.make_speaker_audio(write_ref_audio(tmp_path / "a.flac", 1.0).read_bytes(), "flac", 24000)
    b = repo.make_speaker_audio(write_ref_audio(tmp_path / "b.flac", 2.0).read_bytes(), "flac", 24000)
    ref = SpeakerRef("s1", None, "참조.")
    with pytest.raises(ValueError, match="replace_audio"):
        repo.register_speaker(mdb, "inf", ref, BINS, audio=a, allow_in_use=True)
    assert repo.register_speaker_detail(mdb, "inf", ref, BINS, audio=a, replace_audio=True, allow_in_use=True) == ("missing", None)
    assert q(mdb, "SELECT COUNT(*) AS n FROM speakers")[0]["n"] == 0
    assert repo.register_speaker_detail(mdb, "inf", ref, BINS, audio=a) == ("inserted", None)
    plan = repo.BatchPlan("inf", "s1", 0, (repo.PlannedUtt("t0", "가나다라마바.", None, 6, 1.0),))
    bid = repo.insert_planned_batch(mdb, plan, "v")
    q(mdb, "UPDATE batches SET status='failed' WHERE batch_id=%s", (bid,))          # 실패 배치도 「합성 기록」이다
    assert repo.register_speaker(mdb, "inf", ref, BINS, audio=b, replace_audio=True) == "in_use"
    assert repo.register_speaker_detail(mdb, "inf2", ref, BINS, audio=b, replace_audio=True, allow_in_use=True) == ("conflict", a.sha256)
    assert repo.register_speaker_detail(mdb, "inf", ref, BINS, audio=b, replace_audio=True, allow_in_use=True) == ("replaced_in_use", a.sha256)
    assert repo.register_speaker_detail(mdb, "inf", ref, BINS, audio=b, replace_audio=True, allow_in_use=True) == ("exists", b.sha256)


def test_allow_in_use_db_unavailable_exit_3(tmp_path, monkeypatch):
    """목록 사전 확인 단계에서 DB 연결 불가 → exit 3(거부 행 코드 1·설정 오류 2 와 구분), traceback 없음."""
    for k, v in (("HOST", "127.0.0.1"), ("PORT", "1"), ("USER", "u"), ("PASSWORD", "p"), ("NAME", "x")):
        monkeypatch.setenv(f"SSGT_{k}", v)
    path, _ = write_config(tmp_path / "c.yaml", mk_config_dict(tmp_path / "store", INFRA, db__retry_max_sec=0.5))
    refs = write_refs_sec(tmp_path / "r", ["sA"], 1.0)
    assert rs.main(["--config", str(path), "--env-file", "none", "--file", str(refs), "--replace", "--allow-in-use", "sA"]) == 3
