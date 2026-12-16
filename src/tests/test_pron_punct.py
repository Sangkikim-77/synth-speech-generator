'합성 입력(pron)의 부호 치환을 처음 합성부터'

from __future__ import annotations

import json

import numpy as np
import pytest

from lib import failures, repo
from lib.config import parse_config
from lib.errors import ConfigError
from lib.text import (
    PUNCT_MODES,
    PUNCT_OFF,
    PUNCT_PERIODS,
    PUNCT_PERIODS_QE,
    TextItem,
    count_syllables,
    inner_qe_to_commas,
    periods_to_commas,
    synth_pron,
)
from lib.tts.base import SpeakerRef
from tests.conftest import REPO_CONFIG, config_text
from tests.dbkit import mk_config_dict, write_config, write_ref_audio
from tests.test_bad_audio import planner_of, shaped_worker
from tests.test_planner import BINS, pcfg, run_ticks
from tests.test_pron import FixedSource, jl
from tests.test_retry_pron_commas import pron_of, retry_of, rows, set_pron, utt
from tests.test_synth_worker import INFRA, make_worker, setup
from workflows import planner as pl

SAME = None   # 기대값 = 입력 그대로

# ---------------------------------------------------------------- KPI-TX-04: 문장 중간 ?·! → 쉼표 (순수)

QE_CASES = [
    # ---- 시험 arms.py 의 C 팔 자체 검사 5건(마침표 치환 뒤의 값 — synth_pron 으로 같은 입출력을 본다는 시험은 아래 SYNTH_CASES)
    ("나 이제 어쩌지? 큰 일 났어!", "나 이제 어쩌지, 큰 일 났어!"),
    ("규모 불변 양자장론이 존재하는가?라는 질문이다.", "규모 불변 양자장론이 존재하는가,라는 질문이다."),     # 공백 없는 경계
    ("그렇다,공기는 맑다?! 정말?", "그렇다,공기는 맑다, 정말?"),                                          # 「?!」 묶음은 쉼표 하나 · 끝 ? 유지
    ('"정말인가?"라고 물었다.', '"정말인가,"라고 물었다.'),                                                # 닫는 따옴표 앞
    # ---- 끝 부호는 유지
    ("어쩌지?", SAME),
    ("어쩌지!", SAME),
    ("어쩌지?!", SAME),
    ("어쩌지? ", SAME),                                                                                # 끝 + 공백
    ("“어쩌지?”", SAME),                                                                               # 끝 + 닫는 곡선 따옴표
    ("(어쩌지!)", SAME),
    ("어쩌지?)\n", SAME),                                                                              # 끝 + 닫는 괄호 + 줄바꿈
    # ---- 경계 여럿 · 닫는 부호들 · 여는 부호로 시작하는 다음 글자
    ("뭐? 정말? 그래!", "뭐, 정말, 그래!"),
    ('그가 "뭐?" 하고 물었다. (정말?) 아니', '그가 "뭐," 하고 물었다. (정말,) 아니'),
    ('무슨 소리? "그래" 라고', '무슨 소리, "그래" 라고'),                                                # 다음 글자가 여는 따옴표
    ("뭐?\t정말?", "뭐,\t정말?"),                                                                       # 탭·줄바꿈 공백도 \\s (시험 정규식 그대로)
    ("뭐?  정말?", "뭐,  정말?"),                                                                       # 공백 수는 그대로
    # ---- 바꾸지 않는 꼴
    ("물음표 없는 문장.", SAME),
    ("가다. 나다.", SAME),                                                                             # 마침표는 이 함수의 몫이 아니다
    ("뭐?…", SAME),                                                                                    # 다음 글자가 말줄임 — 문자 집합 밖
    ("뭐?-정말", SAME),
    ("", ""),
    (None, None),
]


@pytest.mark.parametrize("src,want", QE_CASES)
def test_inner_qe_to_commas(src, want):
    """KPI-TX-04: 문장 중간 ?·! 경계만 쉼표로. 끝 부호(뒤에 닫는 부호·공백뿐)는 그대로. 「?!」 묶음은 쉼표 하나."""
    assert inner_qe_to_commas(src) == (src if want is SAME else want)


@pytest.mark.parametrize("src,_want", [c for c in QE_CASES if c[0]])
def test_inner_qe_is_idempotent_and_keeps_syllables(src, _want):
    """KPI-TX-04: 멱등 · 음절 수 불변(`?`·`!`·`,` 모두 0) · 한글·영숫자 글자는 하나도 안 바뀐다 — 부호만 바뀐다."""
    once = inner_qe_to_commas(src)
    assert inner_qe_to_commas(once) == once
    assert count_syllables(once, 0.5) == count_syllables(src, 0.5)
    strip = lambda s: "".join(c for c in s if c.isalnum())   # noqa: E731
    assert strip(once) == strip(src)


def test_inner_qe_keeps_final_mark_of_every_sentence_end():
    """KPI-TX-04: 문자열 끝의 ?·! 는 어떤 꼴이어도 남는다(끝 부호 유지 — 시험의 D 팔은 이것까지 바꿨고 이득이 없어 뺐다)."""
    for tail in ("?", "!", "?!", "!!", "??"):
        assert synth_pron(f"가나다. 라마바? 사아자{tail}", PUNCT_PERIODS_QE).endswith("사아자" + tail)


# ---------------------------------------------------------------- KPI-TX-05: 영문·URL·숫자 (알려진 한계 고정)

EN_NUM_URL = [
    # (입력, 현재 동작) — 시험 정규식 그대로라 영문·숫자가 **바로 붙은** ?·! 는 경계로 본다(알려진 한계). 아래는 그 거동을 고정한다.
    ("Yahoo!Mail 가입", "Yahoo,Mail 가입"),                      # 영문 붙임 → 바뀐다
    ("what?is 이것", "what,is 이것"),
    ("접속 http://a.com/?q=1&b=2 하세요", "접속 http://a.com/,q=1&b=2 하세요"),   # URL 질의 → 바뀐다
    ("3!은 6이다. 2?3", "3,은 6이다. 2,3"),                      # 숫자 붙임 → 바뀐다(「3!」 팩토리얼·「2?3」)
    # ---- 안전: 뒤가 문자열 끝(또는 닫는 부호·공백뿐)이면 영문·숫자·URL 뒤여도 그대로
    ("가입은 Yahoo!", SAME),
    ("몇 개인지 3?", SAME),
    ("주소는 http://a.com/?", SAME),
    # ---- 안전: 뒤가 영문·숫자가 아닌 기호면 그대로(문자 집합 밖)
    ("http://a.com/?=x", SAME),
    ("3!=4", SAME),
    ("a?&b", SAME),
    # ---- 앞이 영문·숫자여도 뒤가 한글(공백 있음)이면 문장 경계라 바뀐다 — 「Yahoo! 가입」 은 진짜 느낌표 문장이다
    ("Yahoo! 가입", "Yahoo, 가입"),
    # ---- 알려진 한계 둘째: 곧은 따옴표(" ')는 시험 정규식에서 「닫는」 집합과 「여는」 집합 양쪽에 있어, 문장을 통째로 감싼 끝의 ?"·!' 도 경계로 본다(끝 부호가 쉼표가 된다)
    ('"어쩌지?"', '"어쩌지,"'),
    ("'어쩌지!'", "'어쩌지,'"),
]


@pytest.mark.parametrize("src,want", EN_NUM_URL)
def test_inner_qe_english_url_number_behaviour_is_pinned(src, want):
    'KPI-TX-05: 영문·URL·숫자 곁의 ?·!'
    assert inner_qe_to_commas(src) == (src if want is SAME else want)


# ---------------------------------------------------------------- KPI-TX-06: 모드

SYNTH_CASES = [
    # (입력, off, periods, periods_qe)
    ("가다. 나다.", "가다. 나다.", "가다, 나다.", "가다, 나다."),
    ("가다. 나니? 라다!", "가다. 나니? 라다!", "가다, 나니? 라다!", "가다, 나니, 라다!"),
    ("그렇다.공기는 맑다?! 정말?", "그렇다.공기는 맑다?! 정말?", "그렇다,공기는 맑다?! 정말?", "그렇다,공기는 맑다, 정말?"),
    ("나 이제 어쩌지? 큰 일 났어!", "나 이제 어쩌지? 큰 일 났어!", "나 이제 어쩌지? 큰 일 났어!", "나 이제 어쩌지, 큰 일 났어!"),
    ("한 문장이다.", "한 문장이다.", "한 문장이다.", "한 문장이다."),
    ("", "", "", ""),
    (None, None, None, None),
]


@pytest.mark.parametrize("src,off,periods,qe", SYNTH_CASES)
def test_synth_pron_modes(src, off, periods, qe):
    """KPI-TX-06: off = 그대로 · periods = periods_to_commas · periods_qe = 그 뒤 문장 중간 ?·! 까지. 모두 멱등."""
    assert synth_pron(src, PUNCT_OFF) == off
    assert synth_pron(src, PUNCT_PERIODS) == periods == periods_to_commas(src)
    assert synth_pron(src, PUNCT_PERIODS_QE) == qe
    for m in PUNCT_MODES:
        once = synth_pron(src, m)
        assert synth_pron(once, m) == once


@pytest.mark.parametrize("bad", ["", "on", "C", "PERIODS", "periods_qe ", None])
def test_synth_pron_rejects_unknown_mode(bad):
    """KPI-TX-06: 모르는 모드는 조용히 끄지 않고 ValueError(오타가 「치환 안 됨」 으로 숨지 않는다)."""
    with pytest.raises(ValueError, match="pron_punct"):
        synth_pron("가다. 나다.", bad)  # type: ignore[arg-type]


def test_synth_pron_does_not_touch_non_boundary_marks():
    """KPI-TX-06: B 의 바꾸지 않는 꼴(따옴표·괄호·말줄임·끝 마침표)은 C 에서도 그대로."""
    for s in ('했다." 그는 갔다.', "했다... 그래.", "(했다). 그는", "3.5 배", "www.naver.com"):
        assert synth_pron(s, PUNCT_PERIODS_QE) == s


# ---------------------------------------------------------------- KPI-TX-07: retry_pron 이 같은 함수


@pytest.mark.parametrize("kind", [*failures.ERROR_KINDS, None, "모르는_분류"])
def test_retry_pron_qe_only_for_truncated(kind):
    """KPI-TX-07: periods_qe 에서도 뒤 잘림 재시도만 바뀐다 — 그 밖의 분류는 원래 pron 그대로. 첫 합성과 같은 함수(`synth_pron`)."""
    p = "가다. 나니? 라다!"
    want = synth_pron(p, PUNCT_PERIODS_QE) if kind == "truncated_audio" else p
    assert want == ("가다, 나니, 라다!" if kind == "truncated_audio" else p)
    assert failures.retry_pron(kind, p, PUNCT_PERIODS_QE) == want
    assert failures.retry_pron(kind, None, PUNCT_PERIODS_QE) is None


def test_retry_pron_default_and_off_keep_old_behaviour():
    """KPI-TX-07: 모드를 안 주면(기본) · off · periods 는 종전(마침표만) — 롤백(off)이 옛 동작과 같다."""
    p = "가다. 나니? 라다."
    old = periods_to_commas(p)
    assert failures.retry_pron("truncated_audio", p) == old == "가다, 나니? 라다."
    assert failures.retry_pron("truncated_audio", p, PUNCT_OFF) == old
    assert failures.retry_pron("truncated_audio", p, PUNCT_PERIODS) == old
    assert failures.retry_pron("truncated_audio", p, PUNCT_PERIODS_QE) == "가다, 나니, 라다."


@pytest.mark.parametrize("kind", ["truncated_audio", "silent_audio", None])
def test_retry_pron_rejects_unknown_mode(kind):
    """KPI-TX-07: 모르는 모드는 분류와 상관없이 ValueError."""
    with pytest.raises(ValueError, match="pron_punct"):
        failures.retry_pron(kind, "가다. 나다.", "bogus")


# ---------------------------------------------------------------- KPI-CF-05: config


def test_config_pron_punct_default_off_and_repo_value_explicit(app_cfg):
    """KPI-CF-05: 코드 기본값은 off(키가 없는 옛 config = 종전 동작) · 저장소 config.yaml 은 값을 **명시**하고 config_version 이 올라 있다."""
    from lib.config import PlannerCfg
    assert PlannerCfg.__dataclass_fields__["pron_punct"].default == PUNCT_OFF
    raw = REPO_CONFIG.read_text(encoding="utf-8")
    assert "pron_punct:" in raw and app_cfg.planner.pron_punct == PUNCT_PERIODS_QE
    assert app_cfg.config_version == "2026-11-03.1"
    dropped = parse_config(config_text(lambda d: d["planner"].pop("pron_punct")))
    assert dropped.planner.pron_punct == PUNCT_OFF


@pytest.mark.parametrize("mode", PUNCT_MODES)
def test_config_pron_punct_accepts_each_mode(mode):
    """KPI-CF-05: 세 값을 모두 받는다."""
    assert parse_config(config_text(lambda d: d["planner"].update(pron_punct=mode))).planner.pron_punct == mode


@pytest.mark.parametrize("bad", ["on", "", "B", "C", "periods_qe2", True, 1, None])
def test_config_pron_punct_rejects_bad(bad):
    """KPI-CF-05: 잘못된 값(오타·불리언·숫자·null)은 ConfigError — 조용히 끄거나 켜지 않는다."""
    with pytest.raises(ConfigError) as e:
        parse_config(config_text(lambda d: d["planner"].update(pron_punct=bad)))
    assert "pron_punct" in str(e.value)


# ---------------------------------------------------------------- KPI-PL-01: TextBuffer._classify (DB 없음)


def classify_all(app_cfg, mode, items):
    """TextBuffer 에 items 를 넣고 take_until 로 전부 꺼낸 {text_id: PlannedUtt}."""
    p = pcfg(app_cfg, pron_punct=mode)
    buf = pl.TextBuffer(None, INFRA, FixedSource(items), BINS, p, np.random.default_rng(0), dry_run=True)
    buf.shards = [repo.ShardRow(1, "u", len(items), 0)]
    buf._committed[1] = 0
    return {u.text_id: u for u in buf.take_until(10_000.0).items}


ITEMS = [
    TextItem("a", "원문 하나다. 둘째다? 셋째다!", "t", 0, "원문 하나다. 둘째다? 셋째다!", "src-1"),
    TextItem("b", "붙은 경계다.공기는 맑다?라는 말.", None, 1, "붙은 경계다.공기는 맑다?라는 말.", None),
    TextItem("c", "pron 없는 옛 데이터다. 정말? 그래.", None, 2),
    TextItem("d", "끝 부호만 있다?", None, 3, "끝 부호만 있다?", None),
]


@pytest.mark.parametrize("mode", PUNCT_MODES)
def test_classify_stores_substituted_pron_and_keeps_everything_else(app_cfg, mode):
    """KPI-PL-01: 저장 pron = 모드대로 치환한 TTS 입력. text·text_id·type·source_id·음절 수·est_sec·구간은 모드와 무관하게 off 와 같다. pron 이 없으면 NULL 그대로."""
    off = classify_all(app_cfg, PUNCT_OFF, ITEMS)
    got = classify_all(app_cfg, mode, ITEMS)
    assert set(got) == set(off) == {"a", "b", "c", "d"}
    for tid, u in got.items():
        o = off[tid]
        assert (u.text, u.type, u.source_id, u.n_syllables, u.est_sec, u.bin_id) == (o.text, o.type, o.source_id, o.n_syllables, o.est_sec, o.bin_id)
        src = next(i for i in ITEMS if i.text_id == tid)
        assert u.pron == synth_pron(src.pron, mode)
    assert got["c"].pron is None                                                    # 옛 데이터 — text 로 pron 을 만들지 않는다
    assert got["d"].pron == "끝 부호만 있다?"                                       # 끝 부호는 어느 모드에서도 그대로
    want_a = {PUNCT_OFF: "원문 하나다. 둘째다? 셋째다!", PUNCT_PERIODS: "원문 하나다, 둘째다? 셋째다!", PUNCT_PERIODS_QE: "원문 하나다, 둘째다, 셋째다!"}[mode]
    assert got["a"].pron == want_a
    assert got["b"].text == "붙은 경계다.공기는 맑다?라는 말."                        # 학습 정답 text 는 어떤 모드에서도 안 바뀐다


@pytest.mark.parametrize("mode", PUNCT_MODES)
def test_classify_length_estimate_uses_unsubstituted_count(app_cfg, mode):
    """KPI-PL-01: 음절 수는 치환 전후가 같다 — 치환 pron 으로 다시 세어도 저장된 n_syllables 와 같다(`.`·`?`·`!`·`,` 는 모두 0)."""
    ocw = app_cfg.planner.other_char_weight
    for u in classify_all(app_cfg, mode, ITEMS).values():
        assert u.n_syllables == count_syllables(u.pron or u.text, ocw)


# ---------------------------------------------------------------- KPI-PL-02: planner(DB) — 첫 합성 · 재시도


def planned_input(tmp_path, db, mode, objs):
    """화자 1명 + objs 샤드를 mode 로 planner 에 태워 {text_id: 저장 행}. (cfg, 행) 반환."""
    root = tmp_path / "store"
    root.mkdir()
    _, cfg = write_config(tmp_path / "c.yaml", mk_config_dict(root, INFRA, planner__target_hours_per_speaker=1.0,
                                                              planner__batch_target_audio_sec=600, planner__pending_buffer_batches=100,
                                                              planner__pron_punct=mode))
    repo.register_speaker(db, INFRA, SpeakerRef("s0", str(write_ref_audio(tmp_path / "r.flac")), "참조 문장입니다."), cfg.planner.length_bins)
    p = jl(tmp_path / "t.jsonl", objs)
    repo.register_text_shard(db, INFRA, str(p), len(objs))
    run_ticks(pl.Planner(cfg, db, pl.resolve_text_reader("lib.text.JsonlShardSource")))
    return cfg, {r["text_id"]: r for r in rows(db, "SELECT * FROM utterances")}


OBJS = [{"text_id": f"x{i}", "text": f"{i}번 원문이다. 둘째 문장이다? 셋째다!", "pron": f"{'가나다라마바사'[i % 7] * (6 + i)}다. 둘째 문장이다? 셋째다!",
         "source_id": "S"} for i in range(6)] + [{"text_id": "old", "text": "옛 형식 문장이다. 정말? 그래."}]


@pytest.mark.parametrize("mode", PUNCT_MODES)
def test_planner_first_synthesis_uses_substituted_pron(tmp_path, mdb, mode):
    """KPI-PL-02: planner 의 첫 합성부터 저장 pron = 치환된 입력이고, 작업자가 TTS 에 보낸 문장도 그것이다(저장 pron = TTS 입력 — 감사가 쉽다).
    text·음절 수·est_sec 는 모드와 무관(off 와 같다). 옛 형식(pron 없음)은 NULL → TTS 입력 = text 그대로(치환 없음)."""
    cfg, got = planned_input(tmp_path, mdb, mode, OBJS)
    assert len(got) == 7
    ocw, rate = cfg.planner.other_char_weight, cfg.planner.speaking_rate_syl_per_sec
    for o in OBJS:
        r = got[o["text_id"]]
        assert r["text"] == o["text"] and r["pron"] == synth_pron(o.get("pron"), mode)
        assert r["n_syllables"] == count_syllables(o.get("pron") or o["text"], ocw)
        assert r["est_sec"] == pytest.approx(r["n_syllables"] / rate, rel=1e-5)
    assert got["old"]["pron"] is None
    assert got["x1"]["pron"].count(",") == {PUNCT_OFF: 0, PUNCT_PERIODS: 1, PUNCT_PERIODS_QE: 2}[mode]
    w = make_worker(cfg, mdb)
    sent: dict[int, str] = {}
    real = w.adapter.synthesize

    def spy(prompt, reqs, seed):
        sent.update({r.utt_id: r.text for r in reqs})
        return real(prompt, reqs, seed)

    w.adapter.synthesize = spy
    assert w.run(once=True) == 0
    after = {r["text_id"]: r for r in rows(mdb, "SELECT * FROM utterances")}
    for tid, r in after.items():
        assert r["status"] == "synthesized" and sent[r["utt_id"]] == (r["pron"] or r["text"])
        assert r["text"] == next(o for o in OBJS if o["text_id"] == tid)["text"]                   # text 불변


def test_planner_off_equals_legacy_first_synthesis(tmp_path, mdb):
    """KPI-PL-02 롤백: off 이면 첫 합성 pron 은 입력 그대로(종전)."""
    _, got = planned_input(tmp_path, mdb, PUNCT_OFF, OBJS)
    assert all(got[o["text_id"]]["pron"] == o.get("pron") for o in OBJS)


@pytest.mark.parametrize("mode,want_commas", [(PUNCT_OFF, 1), (PUNCT_PERIODS, 1), (PUNCT_PERIODS_QE, 2)])
def test_planner_retry_uses_same_function(tmp_path, mdb, mode, want_commas):
    """KPI-PL-02: 이미 쌓인 옛 행(치환 전 pron)의 뒤 잘림 재시도도 같은 모드 — qe 면 문장 중간 ?·! 까지, off·periods 는 종전(마침표만). 무음 재시도는 원래 pron.
    새 발화의 text·음절·est_sec·구간·token_cap 은 원래 그대로. tick 로그 retry_pron_commas = 바뀐 수(첫 합성이 이미 치환한 행은 0 — 「치환으로 합성」 정의가 첫 발화와 비교이므로)."""
    path, cfg, _root = setup(tmp_path, mdb, n_batches=1, n_utts=6, planner__pron_punct=mode)
    pron = set_pron(mdb, [2, 3, 4])
    assert shaped_worker(cfg, mdb, {2: "trunc", 3: "silent", 4: "trunc"}).run(once=True) == 0
    o2, o3 = utt(mdb, 2), utt(mdb, 3)
    assert failures.request_retry(mdb, utt_ids=[2, 3, 4], requested_by="시험")["updated"] == 3
    rep = planner_of(cfg, mdb).tick()
    assert rep.retry_utts == 3 and rep.retry_pron_commas == 2
    n2, n3 = utt(mdb, retry_of(mdb, 2)), utt(mdb, retry_of(mdb, 3))
    assert n2["pron"] == failures.retry_pron("truncated_audio", pron[2], mode) and n2["pron"].count(",") == want_commas
    assert n3["pron"] == pron[3]                                                                      # 무음 → 원래 pron
    assert (n2["text"], n2["n_syllables"], n2["est"], n2["bin_id"]) == (o2["text"], o2["n_syllables"], o2["est"], o2["bin_id"])
    assert utt(mdb, 2) == o2 and utt(mdb, 3) == o3                                                    # 원래 발화 행은 그대로(이미 저장된 소리·DB 불변)
    assert pron_of(int(o2["n_syllables"])) == pron[2]


def test_planner_first_synthesis_then_retry_is_idempotent(tmp_path, mdb):
    """KPI-PL-02: 첫 합성이 이미 치환한 발화가 뒤 잘림으로 실패해 재시도되면 pron 은 그대로(멱등 — retry_pron_commas 0) — 같은 입력이 되풀이되는 것은 request_retry 가 아닌
    별도 사유(반복 실패 닫기)가 다룬다. text 불변."""
    cfg, got = planned_input(tmp_path, mdb, PUNCT_PERIODS_QE, OBJS)
    uid = int(got["x2"]["utt_id"])
    before = got["x2"]["pron"]
    assert before == synth_pron(OBJS[2]["pron"], PUNCT_PERIODS_QE) != OBJS[2]["pron"]
    assert shaped_worker(cfg, mdb, {uid: "trunc"}).run(once=True) == 0
    assert failures.request_retry(mdb, utt_ids=[uid], requested_by="시험")["updated"] == 1
    rep = planner_of(cfg, mdb).tick()
    assert rep.retry_utts == 1 and rep.retry_pron_commas == 0
    assert utt(mdb, retry_of(mdb, uid))["pron"] == before and utt(mdb, uid)["pron"] == before


def test_reopen_closed_keeps_default_mode_signature():
    """KPI-TX-07: `reopen_closed` 는 `retry_pron(분류, pron)` 2 인자 호출을 유지한다(기본 모드 = 마침표만 — 반복 실패로 닫힌 **옛** 사슬만 다루는 일회성 도구)."""
    import inspect
    assert "mode" not in inspect.signature(failures.reopen_closed).parameters
    assert failures.retry_pron("truncated_audio", "가다. 나다.") == "가다, 나다."


def test_json_roundtrip_of_substituted_pron_is_plain_text():
    """KPI-TX-04: 치환 결과는 평범한 문자열(JSON 직렬화 가능 · 제어문자 없음)."""
    out = synth_pron("그렇다.공기는 맑다?! 정말?", PUNCT_PERIODS_QE)
    assert json.loads(json.dumps(out, ensure_ascii=False)) == out and out.isprintable()
