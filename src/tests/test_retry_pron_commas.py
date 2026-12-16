'뒤 잘림 재시도의 pron 쉼표 치환'

from __future__ import annotations

import pytest

from lib import failures, repo
from lib.text import count_syllables, periods_to_commas, text_key
from scripts import e2e_smoke
from tests.test_bad_audio import cli as mark_cli
from tests.test_bad_audio import old_scenario, planner_of, shaped_worker
from tests.test_planner import assert_reuse_consistent, dup_pairs
from tests.test_synth_worker import INFRA, make_worker, setup
from tests.test_synth_worker import rows as _rows

# ---------------------------------------------------------------- 변환 함수 (순수)

SAME = None   # 기대값 = 입력 그대로

CASES = [
    ("가다. 나다.", "가다, 나다."),                                # 경계 → 쉼표 · 끝 마침표는 그대로
    ("가다. 나다. 라다.", "가다, 나다, 라다."),                    # 경계 여럿
    ("갔어요. 그래요.", "갔어요, 그래요."),                          # 「다」 이외 음절 뒤 경계도
    ("했다.  그래.", "했다,  그래."),                              # 공백 수는 그대로
    ("가니? 나다! 라다.", SAME),                                  # ?·! 경계는 바꾸지 않는다(억양 — 사람 결정)
    ("가니? 나다. 라다!", "가니? 나다, 라다!"),                    # 섞여 있으면 마침표 경계만
    ("한 문장이다.", SAME),                                       # 한 문장
    ("마침표 없는 문장", SAME),                                    # 경계 없음
    ("했다. ", SAME),                                            # 끝의 마침표 + 공백(뒤에 문장이 없다)
    ('했다." 그는 갔다.', SAME),                                  # 따옴표 닫힘 앞 마침표 — 마침표 뒤가 공백이 아니다
    ("했다.' 그는 갔다.", SAME),
    ("했다.) 그는 갔다.", SAME),                                  # 괄호 닫힘 앞 마침표
    ('"했다". 그는 갔다.', SAME),                                 # 따옴표 닫힘 뒤 마침표 — 마침표 앞이 한글이 아니다
    ("(했다). 그는 갔다.", SAME),                                 # 괄호 닫힘 뒤 마침표
    ('했다. "그는 갔다."', SAME),                                 # 다음 문장이 따옴표로 시작 — 판단이 어려우면 바꾸지 않는다
    ("했다. (그는 갔다.)", SAME),
    ("했다... 그래.", SAME),                                     # 말줄임
    ("했다.. 그래.", SAME),
    ("했다. A 는 갔다.", SAME),                                   # 다음 문장이 한글 음절이 아니다(영문)
    ("했다. 3 은 셋.", SAME),                                     # 숫자
    ("했다. ㄱ 은 자음.", SAME),                                   # 한글 자모는 음절이 아니다
    ("ㅋ. 그래.", SAME),                                         # 마침표 앞이 자모
    ("했다.\t그래.", SAME),                                      # 탭·줄바꿈은 공백(U+0020)이 아니다
    ("했다.\n그래.", SAME),
    ("했다,그래. 좋다.", "했다,그래, 좋다."),                       # 이미 있는 쉼표는 그대로
    # ---- v1.28: 공백 0개 이상 (「다.공기」)
    ("합니다.공기", "합니다,공기"),
    ("가다.나다.라다.", "가다,나다,라다."),                           # 공백 없는 경계 여럿 · 끝 마침표는 그대로
    ("가다.나다. 라다.", "가다,나다, 라다."),                          # 공백 있는 것과 없는 것이 섞임
    ("했다.\"그래.\"", SAME),                                     # 공백 없이 따옴표 — 한글이 아니다
    ("했다.A", SAME),                                              # 공백 없이 영문
    ("했다.3", SAME),                                              # 공백 없이 숫자
    ("했다.ㄱ", SAME),                                             # 공백 없이 자모
    ("3.5 배", SAME),                                              # 소수점 — 양쪽 다 한글이 아니다
    ("A.B 사", SAME),                                              # 영문 약어
    ("3.5배", SAME),                                               # 마침표 앞이 숫자
    ("A.가", SAME),                                                # 마침표 앞이 영문 — 뒤만 한글
    ("가.B", SAME),                                                # 마침표 뒤가 영문 — 앞만 한글
    ("v1.2 버전", SAME),
    ("www.naver.com", SAME),                                       # URL(한글 없음)
    ("했다...그래", SAME),                                          # 공백 없는 말줄임
    ("했다..그래", SAME),
    ("했다.\t그래.", SAME),                                         # 공백 없는 꼴을 넓혀도 탭·줄바꿈은 그대로
    ("네이버.한국", "네이버,한국"),                                   # 한글.한글 약어·도메인 모양은 바뀐다(문서화된 거동 — LLD §6-1 v1.28)
    ("", ""),
    (None, None),
]


@pytest.mark.parametrize("src,want", CASES)
def test_periods_to_commas(src, want):
    """문장 경계(한글 음절 + `.` + 공백 + 한글 음절)의 `.` 만 `,` 로. 끝 마침표·?·!·따옴표/괄호 꼴·말줄임·한글이 아닌 다음 글자·공백 아닌 띄어쓰기는 그대로. 빈 문자열·None 은 그대로."""
    assert periods_to_commas(src) == (src if want is SAME else want)


@pytest.mark.parametrize("src", [s for s, _ in CASES])
def test_periods_to_commas_is_idempotent_and_keeps_syllables(src):
    """멱등(두 번 = 한 번) · 길이 불변(한 글자를 한 글자로) · 음절 수 불변 — 그래서 원래 발화의 n_syllables·est_sec·구간·token_cap 을 그대로 써도 맞다."""
    once = periods_to_commas(src)
    assert periods_to_commas(once) == once
    if src:
        assert len(once) == len(src)
        assert count_syllables(once, 0.5) == count_syllables(src, 0.5)
        assert [i for i, (a, b) in enumerate(zip(src, once, strict=True)) if a != b] == [i for i, (a, b) in enumerate(zip(src, once, strict=True))
                                                                                     if a == "." and b == ","]   # 바뀐 글자는 전부 「. → ,」



PROD_PRON_145142304 = ("반면에 효율적인 열 펌프는 기술적으로 삼 쩜 오의 성능 계수라고도 하는 삼백오십 퍼센트를 효과적으로 달성합니다.공기 대 물 히트 펌프집 외부의 자연 열을 흡수하여 "
                       "내부로 전달합니다.보일러와 달리 천연 가스를 사용하고 전기를 적게 사용하기 때문에 사람들이 투자를 유치하는 판매 포인트입니다.")
PROD_PRON_145142305 = ("보일러의 초기 설치 비용은 보일러보다 저렴하고 매력적입니다.공기 소스 열 펌프.히트펌프는 단열이 잘 되어 있고 열전달 기구의 표면적이 넓을 때 성능이 좋다."
                       "더 큰 라디에이터 또는 바닥 난방 설치와 단열 증가가 필요합니다.")


@pytest.mark.parametrize("src,n_changed", [(PROD_PRON_145142304, 2), (PROD_PRON_145142305, 3)])
def test_production_no_space_boundaries_are_now_commas(src, n_changed):
    """운영 재시도 불가 2건의 실제 pron — 공백 없는 경계가 전부 쉼표가 되고(끝 마침표만 남는다), 음절 수·길이는 같고, 멱등이다."""
    out = periods_to_commas(src)
    assert out.count(",") == src.count(",") + n_changed and out.count(".") == 1 and out.endswith(".")
    assert len(out) == len(src) and count_syllables(out, 0.5) == count_syllables(src, 0.5)
    assert periods_to_commas(out) == out


def test_matches_experiment_rewrite_on_its_form():
    """GPU 실험의 변환(`pron.replace("다. ", "다, ")`)이 다룬 꼴(경계가 전부 「다. 」 + 한글)에서는 결과가 같다 — 실험 근거가 이 함수에 그대로 이어진다."""
    for s in ("이 행사는 진행되었다. 그 결과를 예고했다.", "문제점이 있다. 본 연구에서는 개선했다. 결과는 좋았다.", "갔다. 왔다. 갔다."):
        assert periods_to_commas(s) == s.replace("다. ", "다, ")


@pytest.mark.parametrize("kind", [*failures.ERROR_KINDS, None, "모르는_분류"])
def test_retry_pron_only_for_truncated(kind):
    """요청 행의 분류가 truncated_audio 일 때만 바꾼다 — 무음·끝 폭주·빈 소리·서버 오류·시간 초과 등은 원래 pron 그대로. pron None(옛 데이터)은 어떤 분류든 None(text 로 대신 만들지 않는다)."""
    p = "가다. 나니? 라다."
    assert failures.retry_pron(kind, p) == ("가다, 나니? 라다." if kind == "truncated_audio" else p)
    assert failures.retry_pron(kind, None) is None
    assert failures.PRON_COMMA_KINDS == (failures.KIND_TRUNCATED,)


# ---------------------------------------------------------------- 재시도 경로 (planner → 작업자, 일회성 MySQL)


def rows(db, sql, args=()):
    """조회(list)."""
    return list(_rows(db, sql, args))


def run(db, sql, args=()):
    """쓰기(시나리오 조작)."""
    db.call_with_retry(lambda cur: cur.execute(sql, args or None))


def pron_of(n: int) -> str:
    """한글 음절 n 개(≥ 6)의 세 문장 발음열 — 「…다. …까? …다.」(마침표 경계 1 · 물음표 경계 1). text(make_text(n))와 음절 수가 같아 가짜 TTS 길이가 추정 길이와 맞는다."""
    base = "가나라마바사아자차카타파하"
    a, b = (n - 3) // 2, (n - 3) - (n - 3) // 2
    return "".join(base[i % 13] for i in range(a)) + "다. " + "".join(base[i % 13] for i in range(b)) + "까? 다."


def set_pron(db, utt_ids) -> dict[int, str]:
    """발화마다 그 음절 수의 발음열을 넣고, text 도 문장 경계가 있는 원문으로 바꾼다(text 를 바꾸는 잘못이 드러나게 — 합성은 pron 을 읽으므로 길이와 무관). {utt_id: pron}."""
    out = {}
    for r in rows(db, "SELECT utt_id, n_syllables FROM utterances WHERE utt_id IN (" + ",".join(str(int(u)) for u in utt_ids) + ")"):
        out[int(r["utt_id"])] = pron_of(int(r["n_syllables"]))
        run(db, "UPDATE utterances SET pron=%s, source_id='src-A', text=%s WHERE utt_id=%s",
            (out[int(r["utt_id"])], f"원문 {int(r['utt_id'])}번이다. 두 번째 문장이다.", r["utt_id"]))
    return out


def record_requests(w) -> dict[int, tuple[str, int]]:
    """작업자가 TTS 에 보낸 요청을 기록한다 {utt_id: (보낸 문장, token_cap)}."""
    seen: dict[int, tuple[str, int]] = {}
    real = w.adapter.synthesize

    def synth(prompt, reqs, seed):
        seen.update({r.utt_id: (r.text, r.token_cap) for r in reqs})
        return real(prompt, reqs, seed)

    w.adapter.synthesize = synth
    return seen


def utt(db, uid):
    """발화 한 행."""
    return rows(db, "SELECT utt_id, speaker_id, text_id, text, pron, source_id, type, n_syllables, CAST(est_sec AS DOUBLE) AS est, bin_id, status"
                    " FROM utterances WHERE utt_id=%s", (uid,))[0]


def retry_of(db, uid):
    """그 실패 행의 재시도 발화 id."""
    return rows(db, "SELECT retry_utt_id FROM utt_failures WHERE utt_id=%s", (uid,))[0]["retry_utt_id"]


# 배치 1(utt 1~12): 2 무음 · 3 기타 실패(fake failure) · 5 잘림(짧음) · 6 잘림(비율) · 7 끝 폭주 · 8 잘림 + pron NULL(옛 데이터)
SHAPES = {2: "silent", 5: "short", 6: "trunc", 7: "runaway", 8: "trunc"}
KINDS = {2: "silent_audio", 3: "other", 5: "truncated_audio", 6: "truncated_audio", 7: "runaway_tail", 8: "truncated_audio"}


def test_truncated_retry_gets_commas_and_other_kinds_keep_pron(tmp_path, mdb):
    """뒤 잘림 재시도만 pron 의 마침표 경계가 쉼표가 된다(물음표·끝 마침표는 그대로). 무음·기타·끝 폭주 재시도는 원래 pron, pron NULL 은 NULL(text 로 합성).
    text·text_id·음절·추정 길이·구간·source_id 는 원래 그대로이고 원래 발화 행은 바뀌지 않는다. 작업자는 바뀐 pron 을 TTS 에 보내고 token_cap 은 원래와 같다.
    (화자, text_id) 키는 이어받는다(R17 — 읽은 기록 행 수 불변, 중복 0). tick 로그 `retry_pron_commas` = 바꾼 수."""
    path, cfg, root = setup(tmp_path, mdb, n_batches=1, n_utts=12)
    pron = set_pron(mdb, [u for u in range(1, 13) if u != 8])
    w = shaped_worker(cfg, mdb, SHAPES, fail_utt_ids=[3])
    first = record_requests(w)
    assert w.run(once=True) == 0
    assert {r["utt_id"]: r["error_kind"] for r in rows(mdb, "SELECT utt_id, error_kind FROM utt_failures")} == KINDS
    before = {u: utt(mdb, u) for u in KINDS}
    used0 = rows(mdb, "SELECT COUNT(*) AS n FROM speaker_text_used")[0]["n"]
    assert failures.request_retry(mdb, utt_ids=list(KINDS), requested_by="시험")["updated"] == len(KINDS)
    rep = planner_of(cfg, mdb).tick()
    assert (rep.retry_requested, rep.retry_utts, rep.retry_refused, rep.retry_pron_commas) == (6, 6, 0, 2)
    for u, kind in KINDS.items():
        o, n = utt(mdb, u), utt(mdb, retry_of(mdb, u))
        assert o == before[u]                                                         # 원래 발화는 그대로(pron·text 포함)
        want = None if u == 8 else (periods_to_commas(pron[u]) if kind == "truncated_audio" else pron[u])
        assert n["pron"] == want, (u, kind)
        assert (n["speaker_id"], n["text_id"], n["text"], n["type"], n["n_syllables"], n["est"], n["bin_id"]) == \
            (o["speaker_id"], o["text_id"], o["text"], o["type"], o["n_syllables"], o["est"], o["bin_id"])
        assert n["source_id"] == (None if u == 8 else "src-A")
    assert utt(mdb, retry_of(mdb, 5))["pron"].count(",") == 1 and utt(mdb, retry_of(mdb, 5))["pron"].endswith("까? 다.")
    assert rows(mdb, "SELECT COUNT(*) AS n FROM speaker_text_used")[0]["n"] == used0                  # 재시도는 기록을 더하지 않는다
    w2 = make_worker(cfg, mdb)
    sent = record_requests(w2)
    assert w2.run(once=True) == 0
    for u in KINDS:
        n = utt(mdb, retry_of(mdb, u))
        assert n["status"] == "synthesized"
        assert sent[n["utt_id"]][0] == (n["pron"] or n["text"])                        # TTS 에 간 문장 = 새 발화의 pron(없으면 text)
        assert sent[n["utt_id"]][1] == first[u][1]                                    # token_cap = 원래 추정 길이 기준 그대로
    assert sent[retry_of(mdb, 6)][0] != first[6][0] and sent[retry_of(mdb, 2)][0] == first[2][0]
    assert {r["retry_state"] for r in rows(mdb, "SELECT retry_state FROM utt_failures")} == {"done"}
    assert dup_pairs(mdb) == []
    assert_reuse_consistent(mdb)
    keys = {(r["speaker_id"], text_key(r["text_id"])) for r in rows(mdb, "SELECT speaker_id, text_id FROM utterances")}
    assert len(keys) == 12                                                            # 재시도 6건이 새 키를 만들지 않았다(text_key 는 text_id 로만 정해진다)
    inv = e2e_smoke.check_invariants(mdb, root, cfg, partial=True, expect_failed=6, expect_retried=6)
    assert all(v[0] for v in inv.values()), inv


def substituted(db) -> set[int]:
    """「치환으로 합성」 발화(LLD §8-6 정의): pron 이 같은 (화자, text_id) 의 첫 발화(가장 작은 utt_id = 정상 배정분 — 재시도는 그 키를 이어받는다)의 pron 과 다른 발화."""
    return {int(r["utt_id"]) for r in rows(
        db, "SELECT u.utt_id FROM utterances u JOIN (SELECT speaker_id, text_id, MIN(utt_id) AS h FROM utterances GROUP BY speaker_id, text_id) g"
            " ON g.speaker_id=u.speaker_id AND g.text_id=u.text_id JOIN utterances o ON o.utt_id=g.h WHERE NOT (u.pron <=> o.pron)")}


def test_second_retry_follows_the_requested_rows_kind(tmp_path, mdb):
    """재시도의 재시도(재시도 발화가 또 실패해 생긴 새 행을 요청)도 같은 규칙 — **요청한 행의 분류**가 truncated_audio 이면 바꾼다.
    (a) 잘림 → 잘림: 두 번째도 쉼표(멱등 — 이미 바뀐 값 그대로, 새 치환은 0건) (b) 무음 → 잘림: 첫 재시도는 원래 pron, 두 번째에서 바뀐다
    (c) 잘림 → 기타 실패: 두 번째는 요청 행(첫 재시도 발화)의 pron 그대로 = 이미 쉼표. 「치환으로 합성」 정의(첫 발화와 pron 다름)는 사슬 끝까지 맞다."""
    path, cfg, _root = setup(tmp_path, mdb, n_batches=1, n_utts=6)
    pron = set_pron(mdb, [2, 3, 4])
    assert shaped_worker(cfg, mdb, {2: "trunc", 3: "silent", 4: "trunc"}).run(once=True) == 0
    assert failures.request_retry(mdb, utt_ids=[2, 3, 4])["updated"] == 3
    rep = planner_of(cfg, mdb).tick()
    assert rep.retry_pron_commas == 2
    a1, b1, c1 = retry_of(mdb, 2), retry_of(mdb, 3), retry_of(mdb, 4)
    assert (utt(mdb, a1)["pron"], utt(mdb, b1)["pron"], utt(mdb, c1)["pron"]) == (periods_to_commas(pron[2]), pron[3], periods_to_commas(pron[4]))
    w = shaped_worker(cfg, mdb, {a1: "trunc", b1: "trunc"}, fail_utt_ids=[c1])        # 첫 재시도들이 다시 실패: 잘림 · 잘림 · 기타
    assert w.run(once=True) == 0
    assert {u: rows(mdb, "SELECT error_kind FROM utt_failures WHERE utt_id=%s", (u,))[0]["error_kind"] for u in (a1, b1, c1)} == \
        {a1: "truncated_audio", b1: "truncated_audio", c1: "other"}
    assert failures.request_retry(mdb, utt_ids=[a1, b1, c1])["updated"] == 3
    rep = planner_of(cfg, mdb).tick()
    assert (rep.retry_utts, rep.retry_refused, rep.retry_pron_commas) == (3, 0, 1)   # 새로 바꾼 것은 (b) 하나
    a2, b2, c2 = retry_of(mdb, a1), retry_of(mdb, b1), retry_of(mdb, c1)
    assert utt(mdb, a2)["pron"] == utt(mdb, a1)["pron"] == periods_to_commas(pron[2])
    assert utt(mdb, b2)["pron"] == periods_to_commas(pron[3]) != utt(mdb, b1)["pron"]
    assert utt(mdb, c2)["pron"] == utt(mdb, c1)["pron"] == periods_to_commas(pron[4])
    assert {utt(mdb, u)["text"] for u in (2, a1, a2)} == {utt(mdb, 2)["text"]}          # text 는 사슬 내내 그대로
    assert substituted(mdb) == {a1, a2, b2, c1, c2}
    assert make_worker(cfg, mdb).run(once=True) == 0
    assert dup_pairs(mdb) == []
    assert_reuse_consistent(mdb)


def test_dry_run_shows_commas_without_writing(tmp_path, mdb):
    """planner --dry-run: 재시도 계획의 발화에 바뀐 pron 이 실리고(미리 보기) 카운터도 센다 — DB 는 그대로(requested · 원래 발화 pron 불변 · 배치 수 불변)."""
    path, cfg, _root = setup(tmp_path, mdb, n_batches=1, n_utts=4)
    pron = set_pron(mdb, [2])
    assert shaped_worker(cfg, mdb, {2: "trunc"}).run(once=True) == 0
    assert failures.request_retry(mdb, utt_ids=[2])["updated"] == 1
    from workflows import planner as pl
    p = pl.Planner(cfg, mdb, pl.resolve_text_reader("lib.text.JsonlShardSource"), dry_run=True)
    rep = p.tick()
    assert rep.retry_pron_commas == 1 and [it.pron for pl_ in p.dry_plans for it in pl_.items] == [periods_to_commas(pron[2])]
    assert rows(mdb, "SELECT retry_state FROM utt_failures")[0]["retry_state"] == "requested"
    assert utt(mdb, 2)["pron"] == pron[2] and rows(mdb, "SELECT COUNT(*) AS n FROM batches")[0]["n"] == 1


def test_insert_retry_batch_takes_given_pron_else_copies(tmp_path, mdb):
    """repo.insert_retry_batch: PlannedUtt.pron 을 주면 그 값, None 이면 원래 발화의 pron(SQL 복사 — 옛 호출자 호환). source_id 는 언제나 원래 값(SQL 복사), 원래 발화 행은 그대로."""
    _, cfg, _ = setup(tmp_path, mdb, n_batches=1, n_utts=4)
    pron = set_pron(mdb, [2, 3])
    assert make_worker(cfg, mdb, fail_utt_ids=[2, 3]).run(once=True) == 0
    run(mdb, "UPDATE utt_failures SET retry_state='requested'")
    o = {u: utt(mdb, u) for u in (2, 3)}
    items = (repo.PlannedUtt(o[2]["text_id"], o[2]["text"], None, 4, 0.7, 1, pron="바뀐, 발음열.", source_id="무시된다"),
             repo.PlannedUtt(o[3]["text_id"], o[3]["text"], None, 4, 0.7, 1))
    repo.insert_retry_batch(mdb, repo.BatchPlan(INFRA, "s1", 1, items), [2, 3], cfg.config_version)
    n2, n3 = utt(mdb, retry_of(mdb, 2)), utt(mdb, retry_of(mdb, 3))
    assert (n2["pron"], n2["source_id"], n2["text"]) == ("바뀐, 발음열.", "src-A", o[2]["text"])
    assert (n3["pron"], n3["source_id"], n3["text"]) == (pron[3], "src-A", o[3]["text"])
    assert utt(mdb, 2) == o[2] and utt(mdb, 3) == o[3]


def test_mark_bad_audio_requested_rows_take_the_same_path(tmp_path, mdb, monkeypatch):
    """mark_bad_audio 가 requested 로 만든 기존분(옛 작업자가 synthesized 로 넣은 잘림)도 같은 planner 경로라 자동으로 바뀐다 — 잘림 3건만, 무음·끝 폭주는 그대로."""
    path, cfg, _root = old_scenario(tmp_path, mdb, monkeypatch, n_batches=2)
    pron = set_pron(mdb, [2, 5, 6, 7, 14])
    assert mark_cli(path, "--confirm") == 0
    kinds = {r["utt_id"]: r["error_kind"] for r in rows(mdb, "SELECT utt_id, error_kind FROM utt_failures WHERE retry_state='requested'")}
    assert {u: kinds[u] for u in (2, 5, 6, 7, 14)} == {2: "silent_audio", 5: "truncated_audio", 6: "truncated_audio", 7: "runaway_tail", 14: "truncated_audio"}
    rep = planner_of(cfg, mdb).tick()
    assert rep.retry_pron_commas == 3
    for u in (2, 5, 6, 7, 14):
        assert utt(mdb, retry_of(mdb, u))["pron"] == (periods_to_commas(pron[u]) if kinds[u] == "truncated_audio" else pron[u])
