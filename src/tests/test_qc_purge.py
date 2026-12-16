'QE1-02'

from __future__ import annotations

import json

from lib import qc_repo, qc_sampler
from scripts import qc_eval
from tests import qckit
from tests.dbkit import mdb  # noqa: F401
from tests.test_purge_speakers import T1, W1, add, cli, deactivate_and_cancel, mk_worker, rows, sc  # noqa: F401


def test_live_excluded_counts_only_ids_inside_current_batch_ranges():
    """제외 집합 중 **현재 배치 범위 안**의 id 만 센다 — 범위 밖(지워졌다 다시 합성된 화자의 옛 id)·경계 바로 밖은 세지 않는다."""
    b = [qc_sampler.BatchRef(1, 5, 100, 104), qc_sampler.BatchRef(2, 5, 200, 204)]
    assert qc_sampler.live_excluded(b, {100, 104, 200, 204, 99, 105, 199, 205, 1, 10 ** 9}) == 4
    assert qc_sampler.live_excluded(b, {101, 202}) == 2 and qc_sampler.live_excluded(b, set()) == 0 and qc_sampler.live_excluded([], {1, 2}) == 0
    assert qc_sampler.live_excluded(list(reversed(b)), {100, 300}) == 1                    # 순서와 무관


def test_draw_base_ignores_stale_excluded_ids(mdb, tmp_path):  # noqa: F811
    """제외 집합에 현재 배치 밖 id 가 섞여도 pool·가중치가 그것을 세지 않는다: 낡은 id 가 풀(30)보다 많아도 풀은 30 그대로 · 일부만 살아 있으면 그만큼만 뺀다 · 뽑힌 발화·가중치 정상."""
    info = qckit.populate(mdb, tmp_path / "a", n_spk=2, write_audio=False)
    rdb = qc_repo.open_reader(mdb.creds, 1, 5)
    try:
        sid = qckit.spk_id(0)
        stale = set(range(10 ** 9, 10 ** 9 + 100))                                         # 이 화자의 어떤 배치에도 없는 id 100 개
        sp = qc_sampler.draw_base(rdb, sid, 10, seed=1, exclude=stale)
        assert sp.pool == 30 and len(sp.items) == 10 and {i.weight for i in sp.items} == {3.0}
        live = set(info["ids"][sid][:5])
        sp2 = qc_sampler.draw_base(rdb, sid, 10, seed=1, exclude=stale | live)
        assert sp2.pool == 25 and not ({i.utt_id for i in sp2.items} & live) and {i.weight for i in sp2.items} == {2.5}
    finally:
        rdb.close()


def test_resynthesized_speaker_after_purge_is_sampled(sc, capsys):  # noqa: F811
    """측정 → purge_speakers CLI(deactivate·cancel·delete) → 새 발화로 재합성 → 같은 eval_version 기본 암 계획: 풀 = 재합성한 발화 수 · 표본이 뽑힘 · qc_eval plan CLI 도 같다.
    옛 계산(풀 = 모집단 − 제외 수)이면 풀이 0 이 되는 조건(옛 id 수 ≥ 새 발화 수)을 먼저 확인한다."""
    db = sc.db
    old = [int(r["utt_id"]) for r in rows(db, "SELECT utt_id FROM utterances WHERE speaker_id=%s AND status='synthesized'", (T1,))]
    assert len(old) >= 6
    rid = qc_repo.create_run(db, eval_version="ev-p", kind="weekly", arm="base", design={}, n_planned=len(old))
    qc_repo.insert_samples(db, rid, "base", [{"utt_id": u, "speaker_id": T1, "cer": 0.0, "bad_flag": 0, "leak_flag": 0, "tail_flag": 0, "repeat_flag": 0,
                                              "collapse_flag": 0, "empty_flag": 0, "leak_chance": 0.0} for u in old])
    deactivate_and_cancel(sc)
    assert cli(sc, "delete", "--confirm") == 0
    assert rows(db, "SELECT COUNT(*) AS n FROM utterances WHERE speaker_id=%s", (T1,))[0]["n"] == 0
    assert rows(db, "SELECT COUNT(*) AS n FROM qc_samples WHERE speaker_id=%s", (T1,))[0]["n"] == len(old)          # qc 기록은 남는다(DROP_KEEP_TABLES)
    add(db, sc.cfg, T1, 6, "resynth")
    assert mk_worker(sc.cfg, db, W1).run(once=True) == 0
    new = [int(r["utt_id"]) for r in rows(db, "SELECT utt_id FROM utterances WHERE speaker_id=%s AND status='synthesized'", (T1,))]
    assert new and not (set(new) & set(old)) and len(old) >= len(new)                       # 옛 계산이면 pool = max(0, len(new) − len(old)) = 0
    excl = qc_repo.measured_utts(db, "ev-p", T1, qc_repo.BASE_ARMS)
    assert excl == set(old)
    rdb = qc_repo.open_reader(db.creds, 1, 5)
    try:
        sp = qc_sampler.draw_base(rdb, T1, 4, seed=1, exclude=excl)
    finally:
        rdb.close()
    assert sp.population == len(new) == sp.pool and len(sp.items) == min(4, len(new)) and {i.utt_id for i in sp.items} <= set(new)
    assert sum(i.weight for i in sp.items) == sp.pool
    capsys.readouterr()
    rc = qc_eval.main(["--config", str(sc.cfg_path), "--env-file", "none", "--read-prefix", "SSGT_", "--write-prefix", "SSGT_", "--out-dir", str(sc.tmp / "qc"),
                       "plan", "--eval-version", "ev-p", "--speaker", T1, "--n-per-speaker", "4", "--dry-run"])
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc == 0 and out["n_planned"] == min(4, len(new)) and out["speakers"][0]["pool"] == len(new)
