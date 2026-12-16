"""표본 추출(lib/qc_sampler.py) — 층화·가중·재현·비복원·읽는 양 한정. KPI-QE-02 의 위험층 추출 + 제안서 §11 「층화·가중」."""

from __future__ import annotations

import pytest

from lib import qc_repo, qc_sampler
from tests import qckit
from tests.qckit import INFRA, N_BATCH, N_PER, populate, spk_id

POP = N_BATCH * N_PER   # 화자당 성공 발화 30


# ---------------------------------------------------------------- 순수


def test_stratum_bounds_cover_population():
    """층 경계는 [0, N) 를 빈틈·겹침 없이 k 등분한다."""
    b = qc_sampler.stratum_bounds(100, 8)
    assert b[0][0] == 0 and b[-1][1] == 100 and all(x[1] == y[0] for x, y in zip(b, b[1:], strict=False)) and len(b) == 8
    for k, n in ((0, 5), (3, 0)):
        with pytest.raises(ValueError):
            qc_sampler.stratum_bounds(n, k)


def test_locate_batch():
    """누적 n_ok 에서 위치가 속한 배치(경계는 다음 배치)."""
    cum = [5, 10, 15]
    assert [qc_sampler.locate_batch(cum, p) for p in (0, 4, 5, 9, 10, 14)] == [0, 0, 1, 1, 2, 2]


def test_thin_evenly():
    """등간격 솎기: 순서 보존 · cap 없으면 전부 · cap<1 은 오류."""
    xs = list(range(10))
    assert qc_sampler.thin_evenly(xs, None) == xs and qc_sampler.thin_evenly(xs, 10) == xs and qc_sampler.thin_evenly(xs, 20) == xs
    assert qc_sampler.thin_evenly(xs, 5) == [0, 2, 4, 6, 8] and qc_sampler.thin_evenly(xs, 1) == [0]
    with pytest.raises(ValueError):
        qc_sampler.thin_evenly(xs, 0)


def test_read_id_list(tmp_path):
    """한 줄 1명 · # 주석 · 빈 줄 · 중복 제거(순서 보존)."""
    p = tmp_path / "ids.txt"
    p.write_text("a1\n# 주석\n\nb2  # 뒤 주석\na1\n  c3  \n", encoding="utf-8")
    assert qc_sampler.read_id_list(p) == ["a1", "b2", "c3"]


def test_eta_hours_uses_measured_rates():
    """환산: GPU 1장 29 utt/s, CPU 0.2 utt/s"""

    e = qc_sampler.eta_hours(100_000)
    assert e == {"gpu1_hours": round(100_000 / 29 / 3600, 2), "cpu_hours": round(100_000 / 0.2 / 3600, 1)}


# ---------------------------------------------------------------- DB


@pytest.fixture
def world(mdb, tmp_path):
    """화자 25 × 30 발화 + 소리 파일. 읽기 전용 연결을 함께 돌려준다."""
    info = populate(mdb, tmp_path / "audio", write_audio=False)
    rdb = qc_repo.open_reader(mdb.creds, 2, 10)
    yield mdb, rdb, info
    rdb.close()


def test_draw_base_stratified_and_weighted(world):
    """화자당 n 개 · 층 번호 0..n-1 이 하나씩 · 가중치 = 풀/뽑은 수(전부 같다) · 가중치 합 = 풀 · 뽑힌 발화는 그 화자의 것."""
    _db, rdb, info = world
    sid = spk_id(3)
    sp = qc_sampler.draw_base(rdb, sid, 10, seed=1, exclude=set())
    assert sp.population == POP and sp.pool == POP and len(sp.items) == 10
    assert sorted(i.stratum for i in sp.items) == list(range(10))
    assert {i.weight for i in sp.items} == {3.0} and sum(i.weight for i in sp.items) == POP
    assert {i.utt_id for i in sp.items} <= set(info["ids"][sid]) and len({i.utt_id for i in sp.items}) == 10
    assert all(i.speaker_id == sid and i.text and i.filepath for i in sp.items)


def test_draw_base_time_strata_spread_over_batches(world):
    """시간순 층화 — 층 i 의 발화는 그 층 구간의 배치에서 나온다(앞 층 ↔ 앞 배치). 6 배치를 6 층으로 나누면 층마다 서로 다른 배치."""
    _db, rdb, info = world
    sid = spk_id(0)
    sp = qc_sampler.draw_base(rdb, sid, N_BATCH, seed=7, exclude=set())
    ids = info["ids"][sid]
    batch_of = {u: k // N_PER for k, u in enumerate(ids)}
    by_stratum = {i.stratum: batch_of[i.utt_id] for i in sp.items}
    assert by_stratum == {s: s for s in range(N_BATCH)}


def test_draw_base_seed_reproducible(world):
    """같은 seed·화자 → 같은 표본(순서까지), 다른 seed → 다르다. 화자가 다르면 같은 seed 라도 독립."""
    _db, rdb, _ = world
    a = qc_sampler.draw_base(rdb, spk_id(1), 12, seed=5, exclude=set())
    assert a == qc_sampler.draw_base(rdb, spk_id(1), 12, seed=5, exclude=set())
    assert {i.utt_id for i in a.items} != {i.utt_id for i in qc_sampler.draw_base(rdb, spk_id(1), 12, seed=6, exclude=set()).items}
    assert qc_sampler.draw_base(rdb, spk_id(2), 12, seed=5, exclude=set()).items != a.items


def test_draw_base_excludes_measured_and_reweights(world):
    """이미 잰 발화는 다시 뽑지 않고(비복원) 풀이 줄어 가중치가 바뀐다. 전부 잰 화자는 빈 계획."""
    _db, rdb, info = world
    sid = spk_id(4)
    first = qc_sampler.draw_base(rdb, sid, 10, seed=1, exclude=set())
    seen = {i.utt_id for i in first.items}
    second = qc_sampler.draw_base(rdb, sid, 10, seed=1, exclude=seen)
    assert not ({i.utt_id for i in second.items} & seen) and second.pool == POP - 10
    assert sum(i.weight for i in second.items) == pytest.approx(POP - 10)
    everything = set(info["ids"][sid])
    empty = qc_sampler.draw_base(rdb, sid, 10, seed=1, exclude=everything)
    assert empty.items == () and empty.pool == 0
    assert qc_sampler.draw_base(rdb, sid, 0, seed=1, exclude=set()).items == ()


def test_draw_base_caps_at_pool(world):
    """풀보다 많이 달라 해도 풀 크기까지(전수) — 중복 없이."""
    _db, rdb, _ = world
    sp = qc_sampler.draw_base(rdb, spk_id(5), 500, seed=2, exclude=set())
    assert len(sp.items) == POP and len({i.utt_id for i in sp.items}) == POP and {i.weight for i in sp.items} == {1.0}


def test_draw_base_skips_failed_and_planned(world):
    """성공(synthesized) 발화만 뽑는다 — failed·planned 는 풀에도 표본에도 없다."""
    db, rdb, info = world
    sid = spk_id(6)
    bad = info["ids"][sid][:5]                     # 첫 배치 5개를 failed 로(그 배치의 n_ok 는 일부러 그대로 — 선례 sample_db 와 같은 가정)
    db.call_with_retry(lambda cur: cur.execute("UPDATE utterances SET status='failed' WHERE utt_id IN (%s,%s,%s,%s,%s)", bad))
    sp = qc_sampler.draw_base(rdb, sid, 500, seed=2, exclude=set())
    assert not ({i.utt_id for i in sp.items} & set(bad)) and len(sp.items) == POP - 5


def test_draw_risk_census_and_cap(world):
    """위험 암: 안 잰 성공 발화 전수(가중치 1) · 상한이면 등간격으로 솎고 가중치 = 풀/뽑은 수 · 이미 잰 것은 제외."""
    _db, rdb, info = world
    sid = spk_id(7)
    full = qc_sampler.draw_risk(rdb, sid, set(), None)
    assert [i.utt_id for i in full.items] == sorted(info["ids"][sid]) and {i.weight for i in full.items} == {1.0} and full.pool == POP
    capped = qc_sampler.draw_risk(rdb, sid, set(), 10)
    assert len(capped.items) == 10 and {i.weight for i in capped.items} == {3.0}
    part = qc_sampler.draw_risk(rdb, sid, set(info["ids"][sid][:10]), None)
    assert len(part.items) == POP - 10 and part.pool == POP - 10


def test_reads_are_bounded(world, monkeypatch):
    """읽는 양이 한정된다 — utterances 는 utt_id 범위(PK)로만 읽고, 화자·상태로 훑지 않으며, speakers 의 BLOB 열을 읽지 않는다."""
    _db, rdb, _ = world
    spy = qckit.SqlSpy(monkeypatch)
    qc_sampler.list_speakers(rdb, INFRA)
    qc_sampler.load_ref_texts(rdb)
    qc_sampler.draw_base(rdb, spk_id(8), 10, seed=1, exclude=set())
    qc_sampler.draw_risk(rdb, spk_id(9), set(), None)
    utt_q = [s for s in spy.stmts if "FROM utterances" in s]
    assert utt_q and all("utt_id BETWEEN" in s for s in utt_q)
    assert not [s for s in spy.stmts if "ref_audio_blob" in s or "SELECT *" in s]
    assert all(s.startswith(("SELECT", "SET", "START", "COMMIT", "ROLLBACK", "BEGIN")) for s in spy.stmts)


def test_list_speakers_filters_active_and_infra(world):
    """활성 화자만 · 인프라 지정 시 그 인프라 · 정렬."""
    db, rdb, _ = world
    db.call_with_retry(lambda cur: (cur.execute("UPDATE speakers SET active=0 WHERE speaker_id=%s", (spk_id(0),)),
                                    cur.execute("UPDATE speakers SET infra_id='other' WHERE speaker_id=%s", (spk_id(1),))))
    ids = qc_sampler.list_speakers(rdb, INFRA)
    assert spk_id(0) not in ids and spk_id(1) not in ids and len(ids) == qckit.N_SPK - 2 and ids == sorted(ids)
    assert spk_id(1) in qc_sampler.list_speakers(rdb) and spk_id(0) not in qc_sampler.list_speakers(rdb)
