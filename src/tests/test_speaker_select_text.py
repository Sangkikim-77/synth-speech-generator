"""화자 선별 — 전사 신뢰도 필터·설정 검증 (LLD §16-4)."""

from __future__ import annotations

import pytest

from lib.speaker_select import config as C
from lib.speaker_select import textfilter as T


def test_normalize_strips_space_and_punct():
    assert T.normalize("안녕 하세요, 반갑습니다!") == "안녕하세요반갑습니다"


def test_cer_symmetric_and_normalized():
    assert T.cer("오늘 날씨가 좋다.", "오늘날씨가 좋다") == 0.0
    assert T.cer("가나다라", "가나다마") == pytest.approx(0.25)
    assert T.cer("", "") == 0.0
    assert T.cer("가", "") == 1.0


def test_max_pairwise_cer():
    assert T.max_pairwise_cer(["가나다라", "가나다라", "가나다마"]) == pytest.approx(0.25)
    assert T.max_pairwise_cer(["가"]) == 0.0


def test_syllables_counts_hangul_only():
    assert T.syllables("안녕 abc 123 하세요.") == 5


@pytest.mark.parametrize("text,expected", [
    ("음 그러니까 그렇죠.", True), ("그러니까, 어, 그렇죠.", True), ("음악을 좋아해요.", False),
    ("아이가 웃었다.", False), ("그 사람이 왔다.", False),
])
def test_has_filler(text, expected):
    assert T.has_filler(text) is expected


@pytest.mark.parametrize("text,reason", [
    ("2024년에 왔다.", "숫자"), ("KBS 뉴스입니다.", "영문"), ("그래서…", "말줄임"), ("그래서..", "말줄임"),
    ("(웃음) 네.", "기호"), ("좋습니다, 그렇죠? 네!", None),
])
def test_bad_chars(text, reason):
    assert T.bad_chars(text) == reason


def test_is_complete():
    assert T.is_complete("끝났다. ") and T.is_complete("정말?") and not T.is_complete("그래서")


def _texts(a, b, c):
    return {"w": a, "n": b, "q": c}


def test_judge_rejects_missing_filler_chars_cer_empty():
    assert T.judge_texts(_texts("가", None, "가"), None, max_cer_thr=0.05).reason == "전사누락"
    assert T.judge_texts(_texts("가 나", "가 나", "가 나"), "음 가 나", max_cer_thr=0.05).reason == "간투사"
    assert T.judge_texts(_texts("3시", "세시", "세시"), None, max_cer_thr=0.5).reason == "숫자"
    v = T.judge_texts(_texts("가나다라마바사", "가나다라마바사", "가나다라마바차"), None, max_cer_thr=0.05)
    assert v.reason == "CER초과" and v.max_cer == pytest.approx(1 / 7)
    assert T.judge_texts(_texts(".", ".", "."), None, max_cer_thr=0.05).reason == "빈텍스트"


def test_judge_picks_medoid_prefers_complete():
    v = T.judge_texts(_texts("오늘 회의를 시작합니다", "오늘 회의를 시작합니다.", "오늘 회의를 시작합니다"),
                      "오늘 회의를 시작합니다.", max_cer_thr=0.05)
    assert v.ok and v.ref_text == "오늘 회의를 시작합니다." and v.complete and v.n_syllables == 10
    assert v.max_cer == 0.0


def test_judge_skips_ensemble_with_bad_chars():
    v = T.judge_texts(_texts("네 알겠습니다.", "네 알겠습니다.", "네 알겠습니다."), "네 OK 알겠습니다.",
                      max_cer_thr=0.05)
    assert v.ok and v.ref_text == "네 알겠습니다."


# ---------------------------------------------------------------- config
def test_config_defaults_valid_and_digest_stable():
    a, b = C.load(), C.load()
    assert a["run"]["target_speakers"] == 5000
    assert C.digest(a) == C.digest(b)


def test_config_override_and_unknown_key(tmp_path):
    p = tmp_path / "o.yaml"
    p.write_text("run:\n  target_speakers: 10\nselect:\n  weights: {ovrl: 2.0}\n", encoding="utf-8")
    cfg = C.load(p)
    assert cfg["run"]["target_speakers"] == 10 and cfg["select"]["weights"] == {"ovrl": 2.0}
    with pytest.raises(C.SelectConfigError):
        C.load(overrides={"nope": 1})


@pytest.mark.parametrize("over", [
    {"run": {"workers": 0}}, {"provider": {"crawl_db": {"duration_sec": [10, 6]}}},
    {"provider": {"crawl_db": {"max_cer": 2}}}, {"audio": {"lufs_range": [1]}},
    {"gender": {"p_hi": 0.4}}, {"dedup": {"thr_primary": 2}}, {"select": {"group_cap": 0}},
])
def test_config_validation_errors(over):
    with pytest.raises(C.SelectConfigError):
        C.load(overrides=over)
