"""Qwen3-ASR 앞머리 누출 부가 열(`--qwen-head`) — DB·GPU 없이 순수 로직·가짜 어댑터·가짜 저장소로 본다.

약속(이 시험이 못박는 것)
 1. 꺼짐(기본)이면 기존 동작이 그대로다: INSERT 의 SQL·인자가 이 기능 이전과 한 글자도 다르지 않고(스냅샷), `lib.qc_qwen_head` 를 import 하지 않고, design·출력에 qwen 키가 없고, 이 기능 이전 라운드(핀 없음)를 그대로 잇는다.
 2. 켜면 Whisper 열은 그대로이고 `qwen_*` 8열만 더해진다 — Whisper 가 실패한 행에는 붙지 않고, Qwen 은 Whisper 성공 건에만 돈다.
 3. 판정 제외(empty·unanchored)·err 는 플래그가 NULL 이다(0 이 아니다). 누출 임계 0.75 경계에서 1.
 4. 핀: 켜고 시작한 라운드를 끄고 잇거나, Qwen 열 없이 쌓인 라운드에 켜고 잇거나, 측정기가 다르면 거부한다. DDL 이 없으면 GPU 를 잡기 전에 거부한다.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from lib import qc_qwen_head as Q
from lib import qc_repo
from lib.errors import ConfigError
from lib.qc_asr import AsrJob
from lib.qc_metrics import make_all_refs, syl
from lib.qc_whisper_cpu import SR, _resampler
from scripts import qc_eval

T = "그래서 제가 방송에서 좀 한 게 있거든요."
SRC = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- 판정 함수 (qs_lib 시험 이식)


def test_crop_lead_with_trunc_drops_last_word():
    """잘렸으면 마지막 어절을 버리고, 앞머리 4음절을 잡는다."""
    r = Q.crop_lead(None, T, "있거든요 그래서 제가 방송", True)
    assert r["status"] == "ok" and r["net_lead"] == 4 and r["lx"] == "있거든요" and not r["dup"] and r["hyp_used"] == "있거든요 그래서 제가"


def test_crop_no_lead_dup_empty_unanchored():
    """앞머리 없음 · 이중 읽기(dup) · 버리고 나서 빔(empty) · 닻 없음(unanchored)."""
    assert Q.crop_lead(None, T, "그래서 제가 방송에서 좀", True)["net_lead"] == 0
    d = Q.crop_lead(None, T, "그 그래서 제가 방송에서", True)
    assert d["net_lead"] == 1 and d["lx"] == "그" and d["dup"]
    assert Q.crop_lead(None, T, "그래서", True)["status"] == "empty"
    assert Q.crop_lead(None, T, "완전히 다른 말만 계속 나온다", True)["status"] == "unanchored"


def test_crop_not_trunc_keeps_last_word_and_pron():
    """잘리지 않았으면 마지막 어절을 지키고, pron 이 있으면 pron 이 목표다."""
    r = Q.crop_lead(None, "네 맞아요.", "어 네 맞아요", False)
    assert r["hyp_used"] == "어 네 맞아요" and r["net_lead"] == 1 and r["lx"] == "어"
    p = Q.crop_lead("이십사일에 갔어요", "24일에 갔어요", "또 이십사일에 갔", True)
    assert p["status"] == "ok" and p["net_lead"] == 1 and p["lx"] == "또"


def test_crop_long_lead_and_semi_prefix_and_drop_last_word():
    """앞머리가 맞은 부분보다 길어도 닻을 잡는다 · semi_prefix 는 목표 꼬리를 공짜로 버린다 · drop_last_word 경계."""
    r = Q.crop_lead(None, "오늘 날씨가 정말 좋네요.", "그런 신뢰를 보여 오늘 날씨가 정", True)
    assert r["status"] == "ok" and r["lx"] == "그런신뢰를보여" and r["net_lead"] == 7
    assert Q.semi_prefix("가나다라마바사", "가나다") == (0, 3) and Q.semi_prefix("가나다라마바사", "하가나다") == (1, 3)
    assert Q.drop_last_word("가 나 다") == "가 나" and Q.drop_last_word("가") == "" and Q.drop_last_word("") == ""


# ---------------------------------------------------------------- qwen_columns


def _refs(n: int = 25, special: dict[str, str] | None = None) -> dict[str, str]:
    """화자 n 명의 ref_text(화자마다 다른 끝말)."""
    han = "가나다라마바사아자차카타파하거너더러머버서어저처커터퍼허"
    out = {f"s{i:02d}": "참조 문장 " + "".join(han[(i * 7 + k * 3) % len(han)] for k in range(12)) for i in range(n)}
    out.update(special or {})
    return out


def _cols(res: Q.QwenResult, ref_text: str = "참조 문장입니다 그런 신뢰를 보여", th: int = 1, text: str = T, pron: str | None = None) -> dict[str, Any]:
    refs = _refs(special={"s00": ref_text})
    return Q.qwen_columns(utt_id=11, speaker_id="s00", text=text, pron=pron, res=res, ref_syl=syl(refs["s00"]), all_refs=make_all_refs(refs), th_version=th)


def test_columns_keys_are_exactly_qwen_cols():
    """돌려주는 키 = QWEN_COLS 8개 전부(qc_repo.insert_samples 가 이 키로 읽는다)."""
    for res in (Q.QwenResult("11", "그래서 제가 방송에서 좀", True, 2.5), Q.QwenResult("11", "", None, None, "boom")):
        assert tuple(_cols(res)) == qc_repo.QWEN_COLS


def test_columns_leak_ok_and_no_lead():
    """앞머리가 ref_text 끝과 같으면 leak_flag 1 · 앞머리가 없으면 sim·chance·flag 모두 0(Whisper leak_* 규칙)."""
    c = _cols(Q.QwenResult("11", "그런 신뢰를 보여 그래서 제가 방송에서 좀", True, 2.5))
    assert c["qwen_head_status"] == "ok" and c["qwen_lead_extra_syl"] == 7 and c["qwen_leak_sim"] >= 0.75 and c["qwen_leak_flag"] == 1 and c["qwen_dup"] == 0 and c["qwen_trunc"] == 1
    assert c["qwen_head_text"] == "그런 신뢰를 보여 그래서 제가 방송에서 좀"
    n = _cols(Q.QwenResult("11", "그래서 제가 방송에서 좀", True, 2.5))
    assert (n["qwen_lead_extra_syl"], n["qwen_leak_sim"], n["qwen_leak_chance"], n["qwen_leak_flag"], n["qwen_dup"]) == (0, 0.0, 0.0, 0, 0)


def test_columns_lead_not_matching_ref_tail_is_flag_zero():
    """앞머리는 있으나 화자 ref_text 끝과 닮지 않으면(sim < 0.75) 앞머리 수치는 있고 flag 는 0."""
    c = _cols(Q.QwenResult("11", "완전 딴소리 그래서 제가 방송에서 좀", True, 2.5), ref_text="참조 문장입니다 전혀 다른 끝말")
    assert c["qwen_head_status"] == "ok" and c["qwen_lead_extra_syl"] >= 1 and c["qwen_leak_sim"] < 0.75 and c["qwen_leak_flag"] == 0


def test_columns_threshold_boundary_075(monkeypatch):
    """누출 임계 경계: sim == 0.75 → 1, 0.749 → 0(THRESHOLDS 의 leak_sim 을 그대로 쓴다)."""
    res = Q.QwenResult("11", "그런 신뢰를 보여 그래서 제가 방송에서 좀", True, 2.5)
    monkeypatch.setattr(Q, "tail_match", lambda lx, ref: 0.75)
    assert _cols(res)["qwen_leak_flag"] == 1
    monkeypatch.setattr(Q, "tail_match", lambda lx, ref: 0.749)
    assert _cols(res)["qwen_leak_flag"] == 0
    assert Q.THRESHOLDS[1]["leak_sim"] == 0.75 and Q.THRESHOLDS[2]["leak_sim"] == 0.75   # v2 도 같은 임계 — 판이 달라도 같은 정의


def test_columns_excluded_and_error_are_null_not_zero():
    """판정 제외(empty·unanchored)·err 는 수치·플래그가 NULL(0 이 아니다) — 상태·글만 남는다."""
    e = _cols(Q.QwenResult("11", "그래서", True, 2.5))
    u = _cols(Q.QwenResult("11", "완전히 다른 말만 계속 나온다", True, 2.5))
    r = _cols(Q.QwenResult("11", "", None, None, "FileNotFoundError: x"))
    assert (e["qwen_head_status"], u["qwen_head_status"], r["qwen_head_status"]) == ("empty", "unanchored", "err")
    for c in (e, u, r):
        assert all(c[k] is None for k in ("qwen_lead_extra_syl", "qwen_leak_sim", "qwen_leak_chance", "qwen_dup", "qwen_leak_flag"))
    assert e["qwen_head_text"] == "그래서" and u["qwen_trunc"] == 1 and r["qwen_head_text"] is None and r["qwen_trunc"] is None


def test_columns_text_cut_to_255_and_unknown_version():
    """긴 글은 255 자로 자른다(VARCHAR(255) — 넘으면 strict INSERT 가 묶음째 실패) · 모르는 임계판은 KeyError."""
    c = _cols(Q.QwenResult("11", "가" * 400, False, 2.0))
    assert len(c["qwen_head_text"]) == 255 and c["qwen_trunc"] == 0
    with pytest.raises(KeyError):
        _cols(Q.QwenResult("11", "가", False, 1.0), th=99)


# ---------------------------------------------------------------- 어댑터 (torch 없이)


def test_module_imports_without_torch():
    """모듈 import 만으로는 torch·transformers 를 읽지 않는다(별도 프로세스에서 확인)."""
    code = f"import sys; sys.path.insert(0, {str(SRC)!r}); import lib.qc_qwen_head; assert 'torch' not in sys.modules and 'transformers' not in sys.modules"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr


def test_qc_eval_import_does_not_load_qwen_module():
    """qc_eval 을 import 하는 것만으로는(꺼짐 = 기본) lib.qc_qwen_head 가 읽히지 않는다 — 새 모듈이 깨져 있어도 운영 라운드는 시작한다(별도 프로세스)."""
    code = f"import sys; sys.path.insert(0, {str(SRC)!r}); import scripts.qc_eval; assert 'lib.qc_qwen_head' not in sys.modules"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr


def test_identity_excludes_perf_keys_and_rejects_bad_options():
    """batch_size·io_workers 는 identity 밖(속도만) · head_sec·model·max_new_tokens 는 안(측정 의미) · 숫자 아님·head_sec ≤ 0 은 ConfigError."""
    a, b = Q.QwenHeadAdapter(batch_size=8, io_workers=1), Q.QwenHeadAdapter(batch_size="64", io_workers="8")
    assert a.identity() == b.identity() and a.info() != b.info()
    for kw in ({"head_sec": 3.5}, {"model": "x/y"}, {"max_new_tokens": 32}):
        assert Q.QwenHeadAdapter(**kw).identity() != a.identity()
    assert a.identity()["head_sec"] == 2.5 and a.identity()["max_new_tokens"] == 64 and "batch_size" not in a.identity()
    for kw in ({"head_sec": "abc"}, {"head_sec": 0}, {"batch_size": "x"}):
        with pytest.raises(ConfigError):
            Q.QwenHeadAdapter(**kw)


def _wav(p: Path, sec: float, sr: int = 24000, ch: int = 1) -> Path:
    y = (0.1 * np.sin(2 * np.pi * 220 * np.arange(int(sec * sr)) / sr)).astype(np.float32)
    sf.write(str(p), y if ch == 1 else np.stack([y] * ch, axis=1), sr, format="FLAC")
    return p


def test_load_clip_crops_head_and_reports_trunc(tmp_path):
    """앞 head_sec 만 읽어 16 kHz 로 · 음원이 더 길면 trunc · 짧으면 전체·trunc 아님 · 스테레오는 모노로."""
    ad = Q.QwenHeadAdapter()
    ad._resample = _resampler()[1]
    y, tr = ad._load_clip(AsrJob("1", _wav(tmp_path / "long.flac", 5.0)))
    assert tr is True and abs(len(y) / SR - 2.5) < 0.01 and y.dtype == np.float32 and y.ndim == 1
    y2, tr2 = ad._load_clip(AsrJob("2", _wav(tmp_path / "short.flac", 1.0)))
    assert tr2 is False and abs(len(y2) / SR - 1.0) < 0.01
    y3, tr3 = ad._load_clip(AsrJob("3", _wav(tmp_path / "st.flac", 4.0, ch=2)))
    assert tr3 is True and y3.ndim == 1


def test_transcribe_order_batches_and_read_errors(tmp_path):
    """결과는 입력 순서·길이 그대로 · 읽기 실패는 그 건의 err(묶음은 버려지지 않는다) · 묶음은 batch_size 이하 · 목표 문장은 어댑터에 가지 않는다."""
    ad = Q.QwenHeadAdapter(batch_size=2, io_workers=2)
    ad._resample = _resampler()[1]
    ad._model = object()   # load() 를 거친 척 — GPU 없음
    sizes: list[int] = []

    def gen(auds):   # 가짜 모델: 소리 길이로 글을 정한다(위치가 아니라 내용이 답을 정한다)
        sizes.append(len(auds))
        return [f"len{round(len(a) / SR * 10)}" for a in auds]

    ad._generate = gen   # type: ignore[method-assign]
    jobs = [AsrJob("a", _wav(tmp_path / "a.flac", 5.0)), AsrJob("b", tmp_path / "none.flac"), AsrJob("c", _wav(tmp_path / "c.flac", 1.0)),
            AsrJob("d", _wav(tmp_path / "d.flac", 2.0)), AsrJob("e", _wav(tmp_path / "e.flac", 5.0))]
    out = ad.transcribe(jobs)
    assert [r.key for r in out] == ["a", "b", "c", "d", "e"]
    assert [r.text for r in out] == ["len25", "", "len10", "len20", "len25"] and [r.trunc for r in out] == [True, None, False, False, True]
    assert out[1].err and out[1].err.startswith(("RuntimeError", "LibsndfileError", "FileNotFoundError", "OSError")) and all(r.err is None for r in (out[0], out[2], out[3], out[4]))
    assert sizes == [2, 2] and max(sizes) <= 2
    with pytest.raises(RuntimeError):
        Q.QwenHeadAdapter().transcribe(jobs)   # load() 전


# ---------------------------------------------------------------- qc_repo.insert_samples — 꺼짐은 스냅샷과 같다


class _Cur:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    def executemany(self, sql: str, args: Any) -> None:
        self.calls.append((sql, args))


class _FakeDb:
    def __init__(self) -> None:
        self.cur = _Cur()

    def call_with_retry(self, fn):
        return fn(self.cur)



SNAP_SQL = ("INSERT INTO qc_samples (run_id, utt_id, speaker_id, arm, stratum, weight, cer, cer_a, cer_b, cer_c, len_ratio, lead_extra_syl, leak_sim, leak_chance, tail_missing_syl, n_tok, "
            "repeat_unit, bad_flag, leak_flag, tail_flag, repeat_flag, collapse_flag, empty_flag, spk_sim, asr_text, read_error, threshold_version) VALUES "
            "(%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) ON DUPLICATE KEY UPDATE speaker_id=VALUES(speaker_id), arm=VALUES(arm), "
            "stratum=VALUES(stratum), weight=VALUES(weight), cer=VALUES(cer), cer_a=VALUES(cer_a), cer_b=VALUES(cer_b), cer_c=VALUES(cer_c), len_ratio=VALUES(len_ratio), "
            "lead_extra_syl=VALUES(lead_extra_syl), leak_sim=VALUES(leak_sim), leak_chance=VALUES(leak_chance), tail_missing_syl=VALUES(tail_missing_syl), n_tok=VALUES(n_tok), "
            "repeat_unit=VALUES(repeat_unit), bad_flag=VALUES(bad_flag), leak_flag=VALUES(leak_flag), tail_flag=VALUES(tail_flag), repeat_flag=VALUES(repeat_flag), "
            "collapse_flag=VALUES(collapse_flag), empty_flag=VALUES(empty_flag), spk_sim=VALUES(spk_sim), asr_text=VALUES(asr_text), read_error=VALUES(read_error), "
            "threshold_version=VALUES(threshold_version), measured_at=NOW()")
SNAP_ARGS = [(7, 1, "s1", "base", 2, 3.0, 0.1, None, None, None, None, None, None, None, None, None, None, None, 1, None, None, None, None, None, "가나", None, 1),
             (7, 2, "s1", "base", 0, 1.0, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, "boom", 1)]
SNAP_ROWS = [{"utt_id": 1, "speaker_id": "s1", "stratum": 2, "weight": 3.0, "cer": 0.1, "leak_flag": 1, "asr_text": "가나"}, {"utt_id": 2, "speaker_id": "s1", "read_error": "boom"}]


def test_insert_samples_default_is_byte_identical_to_pre_feature_snapshot():
    """qwen 인자를 안 주면(기본) SQL·인자가 기능 이전과 같다 — DDL 이 없는 운영 DB 에서도 그대로 돈다. qwen 키가 행에 있어도 꺼져 있으면 쓰지 않는다."""
    db = _FakeDb()
    assert qc_repo.insert_samples(db, 7, "base", SNAP_ROWS, 1) == 2
    assert db.cur.calls == [(SNAP_SQL, SNAP_ARGS)]
    db2 = _FakeDb()
    qc_repo.insert_samples(db2, 7, "base", [{**SNAP_ROWS[0], "qwen_leak_flag": 1}, SNAP_ROWS[1]], 1)
    assert db2.cur.calls == [(SNAP_SQL, SNAP_ARGS)]
    assert "qwen" not in " ".join(qc_repo.SAMPLE_COLS) and not set(qc_repo.QWEN_COLS) & set(qc_repo.MEASURE_COLS)   # 기존 열 목록에 새 열을 섞지 않았다


def test_insert_samples_qwen_appends_only_qwen_columns():
    """qwen=True 면 기존 열은 같은 순서·값이고 끝에 QWEN_COLS 8열(없으면 NULL)이 붙는다 · UPDATE 절에도."""
    db = _FakeDb()
    rows = [{**SNAP_ROWS[0], "qwen_head_status": "ok", "qwen_leak_flag": 1}, SNAP_ROWS[1]]
    qc_repo.insert_samples(db, 7, "base", rows, 1, qwen=True)
    sql, args = db.cur.calls[0]
    k = len(SNAP_ARGS[0])
    assert sql.startswith(SNAP_SQL.split(") VALUES")[0].replace("threshold_version", "threshold_version, " + ", ".join(qc_repo.QWEN_COLS)))
    assert sql.count("%s") == k + 8 and sql.endswith("measured_at=NOW()") and all(f"{c}=VALUES({c})" in sql for c in qc_repo.QWEN_COLS)
    assert [a[:k] for a in args] == SNAP_ARGS
    assert dict(zip(qc_repo.QWEN_COLS, args[0][k:], strict=True)) == {**dict.fromkeys(qc_repo.QWEN_COLS), "qwen_head_status": "ok", "qwen_leak_flag": 1}
    assert args[1][k:] == (None,) * 8


def test_missing_qwen_columns():
    """DDL 적용 여부: SHOW COLUMNS 의 Field 와 QWEN_COLS 의 차집합."""
    class Cur:
        def __init__(self, have):
            self.have = have

        def execute(self, sql):
            assert sql == "SHOW COLUMNS FROM qc_samples"

        def fetchall(self):
            return [{"Field": c} for c in self.have]

    class Db:
        def __init__(self, have):
            self.have = have

        def call_with_retry(self, fn):
            return fn(Cur(self.have))

    base = list(qc_repo.SAMPLE_COLS)
    assert qc_repo.missing_qwen_columns(Db(base)) == list(qc_repo.QWEN_COLS)
    assert qc_repo.missing_qwen_columns(Db([*base, *qc_repo.QWEN_COLS])) == []
    assert qc_repo.missing_qwen_columns(Db([*base, *qc_repo.QWEN_COLS[:-1]])) == [qc_repo.QWEN_COLS[-1]]


# ---------------------------------------------------------------- qc_eval — 가짜 저장소로 cmd_run 흐름


class FakeQwen:
    """Qwen 어댑터 흉내 — script(utt_id → 글)대로 답하고 받은 key·호출을 센다."""

    def __init__(self, script: dict[str, str], **opts: Any) -> None:
        self.script, self.opts = script, opts
        self.loaded = self.closed = False
        self.seen: list[list[str]] = []

    def info(self) -> dict[str, Any]:
        return {"name": "fakeq", "version": "1", "head_sec": float(self.opts.get("head_sec", 2.5)), "batch_size": 8}

    def identity(self) -> dict[str, Any]:
        return {"name": "fakeq", "version": "1", "head_sec": float(self.opts.get("head_sec", 2.5))}

    def load(self) -> None:
        self.loaded = True

    def close(self) -> None:
        self.closed = True

    def transcribe(self, jobs):
        self.seen.append([j.key for j in jobs])
        return [Q.QwenResult(j.key, self.script.get(j.key, ""), True, 2.5, None) for j in jobs]


class Harness:
    """cmd_run 이 부르는 저장소 함수를 메모리로 바꾼다."""

    def __init__(self, monkeypatch, tmp_path: Path, design: dict[str, Any] | None = None, done: set[int] | None = None, have_cols: bool = True) -> None:
        self.refs = _refs(special={"s00": "참조 문장입니다 그런 신뢰를 보여"})
        items = [qc_eval.PlanItem(i, "s00", 0, 0, 1.0, f"audio/{i}.flac", 3.0, None, T, None) for i in (1, 2, 3)]
        self.plan = tmp_path / "plan.jsonl"
        qc_eval.write_plan(self.plan, [SimpleNamespace(items=items)])
        self.design: dict[str, Any] = {"plan_path": str(self.plan), "threshold_version": 1, **(design or {})}
        self.done = set(done or ())
        self.inserted: list[tuple[list[dict[str, Any]], dict[str, Any]]] = []
        self.patches: list[dict[str, Any]] = []
        self.statuses: list[str] = []
        self.have_cols = have_cols
        r = qc_eval.qc_repo
        monkeypatch.setattr(r, "get_run", lambda db, rid: {"run_id": rid, "arm": "base", "design": self.design})
        monkeypatch.setattr(r, "measured_in_run", lambda db, rid: set(self.done))
        monkeypatch.setattr(r, "set_run_status", self._status)
        monkeypatch.setattr(r, "insert_samples", self._insert)
        monkeypatch.setattr(r, "refresh_run_counts", lambda db, rid: {"n_measured": len(self.done) + sum(len(x[0]) for x in self.inserted), "n_error": 0})
        monkeypatch.setattr(r, "build_roll", lambda db, rid, th: 1)
        monkeypatch.setattr(r, "missing_qwen_columns", lambda db: [] if self.have_cols else list(r.QWEN_COLS))
        monkeypatch.setattr(qc_eval.qc_sampler, "load_ref_texts", lambda rdb: self.refs)
        self.tmp = tmp_path

    def _status(self, db, rid, status, error=None, design_patch=None):
        self.statuses.append(status)
        if design_patch:
            self.patches.append(design_patch)
            self.design.update(design_patch)

    def _insert(self, db, rid, arm, rows, th=1, **kw):
        self.inserted.append((list(rows), kw))
        return len(rows)

    def args(self, *extra: str) -> argparse.Namespace:
        script = self.tmp / "w.json"
        script.write_text(json.dumps({"1": "그래서 제가 방송에서 좀 한 게 있거든요", "2": {"text": "", "err": "boom"}, "3": "그래서 제가 방송에서 좀 한 게 있거든요"}), encoding="utf-8")
        a = qc_eval.build_parser().parse_args(["--config", "x", "--out-dir", str(self.tmp), "run", "--run-id", "5", "--asr-adapter", "lib.qc_asr.FakeAsrAdapter",
                                               "--asr-option", f"script={script}", "--storage-root", str(self.tmp), *extra])
        a.cfg = SimpleNamespace(infra=SimpleNamespace(storage_root=str(self.tmp)))
        return a


def _use_fake_qwen(monkeypatch, script: dict[str, str]) -> list[FakeQwen]:
    made: list[FakeQwen] = []

    def make(options):
        made.append(FakeQwen(script, **options))
        return made[-1]

    monkeypatch.setattr(qc_eval, "load_qwen_head", make)
    return made


def test_parser_default_is_off():
    """파서 기본값: --qwen-head 꺼짐 · --qwen-option 없음."""
    a = qc_eval.build_parser().parse_args(["--config", "x", "run", "--run-id", "1", "--asr-adapter", "m.C"])
    assert a.qwen_head is False and a.qwen_option is None


def test_off_path_unchanged_and_never_imports_module(monkeypatch, tmp_path):
    """꺼짐: lib.qc_qwen_head 를 import 하지 않고 · insert 는 qwen 인자 없이 · design·출력에 qwen 키가 없고 · Whisper 열만 · 에러 행은 그대로."""
    monkeypatch.delitem(sys.modules, "lib.qc_qwen_head", raising=False)
    monkeypatch.delattr(sys.modules["lib"], "qc_qwen_head", raising=False)   # 패키지 속성도 비워 「이미 읽힌 것」과 구분한다
    h = Harness(monkeypatch, tmp_path)
    out = qc_eval.cmd_run(h.args(), object(), object())
    assert "lib.qc_qwen_head" not in sys.modules
    assert out["status"] == "done" and out["measured_now"] == 3 and "qwen_head" not in out
    assert all(kw == {} for _, kw in h.inserted)
    rows = [r for rs, _ in h.inserted for r in rs]
    assert not any(k.startswith("qwen_") for r in rows for k in r) and {r["utt_id"] for r in rows} == {1, 2, 3}
    assert next(r for r in rows if r["utt_id"] == 2)["read_error"] == "boom" and "cer" in next(r for r in rows if r["utt_id"] == 1)
    assert all("qwen_head" not in p for p in h.patches) and "adapter_identity" in h.design


def test_off_path_resumes_old_round_without_pin(monkeypatch, tmp_path):
    """이 기능 이전 라운드(design 에 qwen_head 키 없음 · 이미 쌓인 행 있음)는 꺼짐으로 그대로 이어진다."""
    h = Harness(monkeypatch, tmp_path, done={1})
    a = h.args()
    # 이미 쌓인 라운드는 Whisper 측정기(adapter_identity)가 박혀 있다 — 같은 어댑터 identity 를 박아 둔다
    h.design["adapter_identity"] = json.loads(json.dumps(qc_eval.load_adapter(a.asr_adapter, qc_eval.parse_options(a.asr_option)).identity(), default=str))
    out = qc_eval.cmd_run(a, object(), object())
    assert out["measured_now"] == 2 and "qwen_head" not in out and all(kw == {} for _, kw in h.inserted)


def test_on_path_adds_qwen_columns_only_for_whisper_ok_rows(monkeypatch, tmp_path):
    """켜짐: Qwen 은 Whisper 성공 건(1·3)에만 돈다 · insert 는 qwen=True · 행에 qwen_* 가 붙고 Whisper 열은 그대로 · 에러 행(2)에는 qwen 열이 없다 · 핀이 design 에 박힌다."""
    made = _use_fake_qwen(monkeypatch, {"1": "그런 신뢰를 보여 그래서 제가 방송에서 좀", "3": "그래서 제가 방송에서 좀"})
    h = Harness(monkeypatch, tmp_path)
    out = qc_eval.cmd_run(h.args("--qwen-head", "--qwen-option", "head_sec=2.5"), object(), object())
    q = made[0]
    assert q.loaded and q.closed and q.seen == [["1", "3"]] and q.opts == {"head_sec": "2.5"}
    assert all(kw == {"qwen": True} for _, kw in h.inserted)
    rows = {r["utt_id"]: r for rs, _ in h.inserted for r in rs}
    assert rows[1]["qwen_leak_flag"] == 1 and rows[1]["qwen_lead_extra_syl"] == 7 and rows[3]["qwen_leak_flag"] == 0 and rows[3]["qwen_lead_extra_syl"] == 0
    assert "qwen_head_status" not in rows[2] and rows[2]["read_error"] == "boom"
    assert rows[1]["leak_flag"] == 0 and rows[1]["cer"] is not None   # Whisper 열은 그대로(받아쓰기가 목표와 같다 → 누출 없음)
    assert out["qwen_head"]["name"] == "fakeq" and h.design["qwen_head"] == {"adapter": q.info(), "identity": q.identity()}


def test_on_path_resume_same_identity_ok_and_pins_once(monkeypatch, tmp_path):
    """켜서 시작한 라운드를 같은 Qwen 측정기로 이으면 통과(핀은 다시 쓰지 않는다)."""
    _use_fake_qwen(monkeypatch, {})
    h = Harness(monkeypatch, tmp_path, design={"qwen_head": {"adapter": {}, "identity": {"name": "fakeq", "version": "1", "head_sec": 2.5}}}, done={9})
    out = qc_eval.cmd_run(h.args("--qwen-head"), object(), object())
    assert out["measured_now"] == 3 and not any("qwen_head" in p for p in h.patches)


@pytest.mark.parametrize("case", ["off_but_pinned", "on_but_unpinned_rows", "identity_mismatch", "columns_missing", "option_without_flag"])
def test_refusals_exit_2(monkeypatch, tmp_path, case):
    """섞임·다른 측정기·DDL 미적용·옵션 단독 — 전부 ConfigError(= exit 2)이고 그 전에 어떤 행도 쌓지 않는다."""
    made = _use_fake_qwen(monkeypatch, {})
    pin = {"qwen_head": {"adapter": {}, "identity": {"name": "fakeq", "version": "1", "head_sec": 2.5}}}
    if case == "off_but_pinned":
        h, argv = Harness(monkeypatch, tmp_path, design=pin, done={9}), ()
    elif case == "on_but_unpinned_rows":
        h, argv = Harness(monkeypatch, tmp_path, done={9}), ("--qwen-head",)
    elif case == "identity_mismatch":
        h, argv = Harness(monkeypatch, tmp_path, design=pin, done={9}), ("--qwen-head", "--qwen-option", "head_sec=3.5")
    elif case == "columns_missing":
        h, argv = Harness(monkeypatch, tmp_path, have_cols=False), ("--qwen-head",)
    else:
        h, argv = Harness(monkeypatch, tmp_path), ("--qwen-option", "head_sec=3.5")
    with pytest.raises(ConfigError):
        qc_eval.cmd_run(h.args(*argv), object(), object())
    assert h.inserted == [] and not any(m.loaded for m in made)   # GPU(load) 를 잡기 전에 막는다
    assert qc_eval.EXIT_CONFIG == 2


def test_measure_chunk_qwen_missing_key_is_value_error():
    """성공한 Whisper 행에 Qwen 결과가 없으면 조용히 넘어가지 않고 ValueError."""
    from lib.qc_asr import AsrResult

    refs = _refs()
    it = qc_eval.PlanItem(1, "s00", 0, 0, 1.0, "f", None, None, T, None)
    with pytest.raises(ValueError):
        qc_eval.measure_chunk([it], [AsrResult("1", "그래서 제가 방송에서 좀 한 게 있거든요")], {"s00": syl(refs["s00"])}, make_all_refs(refs), "none", 1, qwen={})
    rows = qc_eval.measure_chunk([it], [AsrResult("1", "그래서 제가 방송에서 좀 한 게 있거든요")], {"s00": syl(refs["s00"])}, make_all_refs(refs), "none", 1)
    assert not any(k.startswith("qwen_") for k in rows[0])   # qwen 인자 없이 = 기능 이전과 같은 행


# ---------------------------------------------------------------- 실제 MySQL(일회성 컨테이너) — DDL 파일을 적용·되돌리고 INSERT 를 해 본다 (DB_TEST_HOST 없으면 건너뜀)


PLANS = SRC.parent / "schema"


def _sql(db, path: Path) -> None:
    from lib.db import split_sql

    body = "\n".join(ln for ln in path.read_text(encoding="utf-8").splitlines() if not ln.lstrip().startswith("--"))
    for stmt in split_sql(body):
        db.call_with_retry(lambda cur, s=stmt: cur.execute(s))


def test_ddl_apply_insert_and_rollback_on_real_mysql(mdb):
    """DDL 적용 전 missing 8 → 기존 INSERT 는 그대로 돈다 → 적용 후 missing 0 → qwen=True INSERT 가 8열을 쓴다(기존 행은 NULL) → 롤백하면 다시 missing 8 이고 기본 INSERT 는 여전히 돈다."""
    rid = qc_repo.create_run(mdb, eval_version="e1", kind="weekly", arm="base", design={}, n_planned=3)
    base = {"stratum": 0, "weight": 1.0, "cer": 0.0, "bad_flag": 0, "leak_flag": 0, "tail_flag": 0, "repeat_flag": 0, "collapse_flag": 0, "empty_flag": 0, "leak_chance": 0.0}
    assert qc_repo.missing_qwen_columns(mdb) == list(qc_repo.QWEN_COLS)
    qc_repo.insert_samples(mdb, rid, "base", [{"utt_id": 1, "speaker_id": "sA", **base}])
    _sql(mdb, PLANS / "qc_samples_qwen_head.sql")
    assert qc_repo.missing_qwen_columns(mdb) == []
    new = {"utt_id": 2, "speaker_id": "sA", **base, "qwen_head_text": "그런 신뢰를 보여", "qwen_head_status": "ok", "qwen_trunc": 1, "qwen_lead_extra_syl": 7,
           "qwen_leak_sim": 1.0, "qwen_leak_chance": 0.05, "qwen_dup": 0, "qwen_leak_flag": 1}
    qc_repo.insert_samples(mdb, rid, "base", [new, {"utt_id": 3, "speaker_id": "sA", **base, "read_error": "boom"}], qwen=True)
    rows = {r["utt_id"]: r for r in mdb.call_with_retry(lambda cur: (cur.execute("SELECT * FROM qc_samples WHERE run_id=%s", (rid,)), list(cur.fetchall()))[1])}
    assert all(rows[1][c] is None for c in qc_repo.QWEN_COLS) and all(rows[3][c] is None for c in qc_repo.QWEN_COLS)   # 기존 행·에러 행은 NULL
    assert (rows[2]["qwen_head_text"], rows[2]["qwen_head_status"], rows[2]["qwen_trunc"], rows[2]["qwen_lead_extra_syl"], rows[2]["qwen_dup"], rows[2]["qwen_leak_flag"]) == ("그런 신뢰를 보여", "ok", 1, 7, 0, 1)
    assert rows[2]["leak_flag"] == 0 and rows[2]["lead_extra_syl"] is None   # Whisper 열은 그대로
    qc_repo.insert_samples(mdb, rid, "base", [{**new, "qwen_leak_flag": 0}], qwen=True)   # 멱등 갱신
    assert mdb.call_with_retry(lambda cur: (cur.execute("SELECT qwen_leak_flag AS f FROM qc_samples WHERE run_id=%s AND utt_id=2", (rid,)), cur.fetchone()["f"])[1]) == 0
    _sql(mdb, PLANS / "qc_samples_qwen_head_rollback.sql")
    assert qc_repo.missing_qwen_columns(mdb) == list(qc_repo.QWEN_COLS)
    qc_repo.insert_samples(mdb, rid, "base", [{"utt_id": 4, "speaker_id": "sA", **base}])


# ---------------------------------------------------------------- slurm/qc_eval_gpu.sbatch 제안 패치(QWEN_HEAD=1 → --qwen-head) — 가짜 docker 로


def _sbatch_with_qwen(tmp: Path) -> Path:
    """slurm/qc_eval_gpu.sbatch 가 이미 QWEN_HEAD 를 알면 그것을, 아니면 제안 패치를 임시 사본에 적용한 것을 돌려준다(패치 적용 전·후 모두 이 시험이 선다)."""
    import shutil

    live = PROJECT_DIR / "slurm" / "qc_eval_gpu.sbatch"
    if "QWEN_HEAD" in live.read_text(encoding="utf-8"):
        return live
    if shutil.which("patch") is None:
        pytest.skip("patch 없음")
    out = tmp / "qc_eval_gpu.patched.sbatch"
    r = subprocess.run(["patch", "-o", str(out), str(live), str(SRC / "tests/data/qc_eval_gpu_qwen_head.sbatch.patch")], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stdout + r.stderr
    return out


PROJECT_DIR = SRC.parent


def test_sbatch_qwen_head_env_maps_to_flag_and_default_is_off(tmp_path):
    """QWEN_HEAD=1 → run 컨테이너 인자에 --qwen-head(+ 옵션) · 안 주면(기본) qwen 이 인자 어디에도 없다 · plan 컨테이너에는 어느 쪽이든 없다."""
    from tests.test_qc_whisper_gpu import Sb

    path = _sbatch_with_qwen(tmp_path)
    (tmp_path / "w").mkdir()
    sb = Sb(tmp_path / "w")
    for qw in ({}, {"QWEN_HEAD": "1", "QWEN_HEAD_SEC": "3", "QWEN_BATCH_SIZE": "32"}):
        sb.log.write_text("", encoding="utf-8")
        r = subprocess.run(["bash", str(path)], env=sb.env(EVAL_VERSION="ev-q", **qw), capture_output=True, text=True, timeout=60, cwd=sb.tmp, check=False)
        assert r.returncode == 0, r.stdout + r.stderr
        calls = sb.calls()
        run_c = next(c for c in calls if c.startswith("run ") and "--name qc_run_4242" in c)
        plan_c = next(c for c in calls if c.startswith("run ") and "--name qc_plan_4242" in c)
        assert "--qwen" not in plan_c
        if qw:
            assert "--qwen-head" in run_c and "--qwen-option head_sec=3" in run_c and "--qwen-option batch_size=32" in run_c
        else:
            assert "--qwen" not in run_c and "QWEN" not in run_c
