"""`qc_eval plan --utt-ids-file`(LLD §12-3 v1.47) — 지정한 발화만 계획한다(재시도로 새로 합성된 발화만 재검사). 일회성 MySQL 통합 시험.

고정하는 성질: 지정한 id 만 plan 에 들어간다(화자·층 0·가중치 1 · 주석·빈 줄·중복 무시) · 없는 id·합성 아님·음원 없음·이미 잼은 건수를 남기고 건너뛴다 ·
다른 표집 옵션·위험 암과는 상호 배타(exit 2, DB 에 라운드가 안 생긴다) · 파일 없음·비었음·잘못된 줄은 exit 2 · 같은 eval_version 으로 잰 것은 기본 제외(`--no-exclude-measured` 로 끔) ·
dry-run 은 아무것도 쓰지 않는다 · **옵션을 안 주면 기존 동작 그대로**(기본값 해석을 파서에서 옮겼으므로 같은 입력 → 같은 plan.jsonl·같은 design 키).
"""

# ruff: noqa: F811  (pytest 픽스처를 import 한 뒤 인자로 받는다)
from __future__ import annotations

import pytest

from lib import qc_repo, qc_sampler
from scripts import qc_eval
from tests.qckit import N_SPK, SqlSpy, spk_id
from tests.test_qc_eval import POP, cli, env, plan, plan_items, rows, run_fake  # noqa: F401


def ids_of(env, speaker: int, ks=(0, 1, 2)) -> list[int]:
    """화자 speaker 의 발화 id 중 k 번째들(populate 는 화자 순서대로 연속 발급)."""
    return [env.info["ids"][spk_id(speaker)][k] for k in ks]


def write_ids(env, ids, name: str = "ids.txt", extra: str = "") -> str:
    """utt_id 목록 파일(주석·빈 줄·중복·앞뒤 공백을 섞는다)."""
    lines = ["# 재시도로 새로 합성된 발화", ""] + [f"  {u}   # 메모" if i % 2 else str(u) for i, u in enumerate(ids)] + [str(ids[0]), "", extra]
    p = env.tmp / name
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(p)


def plan_ids(capsys, env, f: str, *extra: str, ev: str = "u-1", expect: int = 0):
    """`plan --utt-ids-file`."""
    rc, out = cli(capsys, env, "plan", "--eval-version", ev, "--utt-ids-file", f, *extra)
    assert rc == expect, out
    return out


def watch_db(env) -> list[int]:
    """`open_dbs` 호출을 기록한다 — 인자 오류가 **DB 접속 전**에 나는지 가린다(호출되면 목록에 1 이 쌓인다)."""
    calls: list[int] = []
    orig = qc_eval.open_dbs
    env.mp.setattr(qc_eval, "open_dbs", lambda a: (calls.append(1), orig(a))[1])
    return calls


def n_runs(env) -> int:
    """qc_runs 행 수."""
    return rows(env.db, "SELECT COUNT(*) AS n FROM qc_runs")[0]["n"]


def test_only_listed_ids_are_planned_with_speaker_stratum_weight(env, capsys):
    """지정 id 만 plan.jsonl 에 들어가고(주석·빈 줄·중복·공백 무시), 화자·층 0·가중치 1·본문이 채워지고, qc_runs 에 planned 행(arm base · design 에 파일·건수)이 생긴다."""
    want = sorted(ids_of(env, 3) + ids_of(env, 7, (4, 5)) + ids_of(env, 20, (29,)))
    out = plan_ids(capsys, env, write_ids(env, want))
    assert out["n_planned"] == 6 and out["n_speakers"] == 3 and out["dry_run"] is False
    assert out["utt_ids"] == {"requested": 6, "missing": 0, "not_synthesized": 0, "no_audio": 0, "already_measured": 0}
    items = plan_items(env, out["run_id"])
    assert [i["utt_id"] for i in items] == want
    assert {(i["speaker_id"], i["stratum"], i["weight"]) for i in items} == {(spk_id(3), 0, 1.0), (spk_id(7), 0, 1.0), (spk_id(20), 0, 1.0)}
    assert all(i["text"] and i["filepath"] and i["bin_id"] is not None for i in items)
    assert [(s["speaker_id"], s["population"], s["pool"], s["planned"]) for s in out["speakers"]] == [(spk_id(3), POP, 3, 3), (spk_id(7), POP, 2, 2), (spk_id(20), POP, 1, 1)]
    run = qc_repo.get_run(env.db, out["run_id"])
    assert run["status"] == "planned" and run["arm"] == "base" and run["n_planned"] == 6
    assert run["design"]["utt_ids"]["requested"] == 6 and run["design"]["utt_ids_file"].endswith("ids.txt") and run["design"]["threshold_version"] == 1


def test_planned_round_runs_and_measures_only_those(env, capsys):
    """지정 라운드를 run 하면 그 발화만 qc_samples 에 쌓이고 done 이 된다(plan 형식이 기존 run 과 호환 — 가짜 받아쓰기, confirm 암)."""
    want = ids_of(env, 1, (0, 1, 2, 3))
    out = plan_ids(capsys, env, write_ids(env, want), "--arm", "confirm")
    rc, res = run_fake(capsys, env, out["run_id"])
    assert rc == 0 and res["status"] == "done" and res["n_measured"] == 4
    assert [r["utt_id"] for r in rows(env.db, "SELECT utt_id FROM qc_samples ORDER BY utt_id")] == sorted(want)
    assert rows(env.db, "SELECT kind, arm FROM qc_runs") == [{"kind": "confirm", "arm": "confirm"}]


def test_missing_not_synthesized_and_no_audio_are_skipped_and_counted(env, capsys):
    """없는 id · status≠synthesized · 음원 파일이 없는 것은 건너뛰고 종류별 건수를 요약에 남긴다(나머지는 계획된다)."""
    good = ids_of(env, 2, (0, 1))
    failed, nofile = ids_of(env, 4, (0,))[0], ids_of(env, 5, (0,))[0]
    env.db.call_with_retry(lambda cur: cur.execute("UPDATE utterances SET status='failed' WHERE utt_id=%s", (failed,)))
    fp = rows(env.db, "SELECT filepath FROM utterances WHERE utt_id=%s", (nofile,))[0]["filepath"]
    (env.root / fp).unlink()
    out = plan_ids(capsys, env, write_ids(env, [*good, failed, nofile, 9_999_001, 9_999_002]))
    assert out["utt_ids"] == {"requested": 6, "missing": 2, "not_synthesized": 1, "no_audio": 1, "already_measured": 0}
    assert [i["utt_id"] for i in plan_items(env, out["run_id"])] == sorted(good) and out["n_planned"] == 2


def test_already_measured_are_excluded_by_default_in_any_arm_and_switchable(env, capsys):
    """같은 eval_version 으로 이미 잰 발화는 기본 제외(어느 암이 잰 것이든), 다른 eval_version 이면 다시 들어가고, `--no-exclude-measured` 면 포함. 다 제외되어 0 건이면 exit 2(dry-run 은 세기만)."""
    ids = ids_of(env, 6, (0, 1, 2, 3))
    first = plan_ids(capsys, env, write_ids(env, ids[:2]), "--arm", "confirm")
    assert run_fake(capsys, env, first["run_id"])[0] == 0
    f = write_ids(env, ids)
    out = plan_ids(capsys, env, f)                                      # base 암 계획이 confirm 암이 잰 것도 건너뛴다
    assert out["utt_ids"]["already_measured"] == 2 and [i["utt_id"] for i in plan_items(env, out["run_id"])] == sorted(ids[2:])
    other = plan_ids(capsys, env, f, ev="u-other")
    assert other["n_planned"] == 4 and other["utt_ids"]["already_measured"] == 0
    inc = plan_ids(capsys, env, f, "--no-exclude-measured")
    assert inc["n_planned"] == 4 and qc_repo.get_run(env.db, inc["run_id"])["design"]["exclude_measured"] is False
    before = n_runs(env)
    only_done = write_ids(env, ids[:2], "done.txt")
    rc, dry = cli(capsys, env, "plan", "--eval-version", "u-1", "--utt-ids-file", only_done, "--dry-run")
    assert rc == 0 and dry["dry_run"] is True and dry["n_planned"] == 0 and dry["utt_ids"]["already_measured"] == 2
    assert plan_ids(capsys, env, only_done, expect=2) is None and n_runs(env) == before


def test_read_errors_do_not_count_as_measured(env, capsys):
    """읽기 실패(read_error)로 쌓인 행은 「잰 것」이 아니므로 다시 계획된다(기존 `measured_utts` 와 같은 의미)."""
    u = ids_of(env, 8, (0,))[0]
    out = plan_ids(capsys, env, write_ids(env, [u]))
    env.db.call_with_retry(lambda cur: cur.execute("INSERT INTO qc_samples (run_id, utt_id, speaker_id, arm, stratum, weight, read_error, threshold_version)"
                                                   " VALUES (%s, %s, %s, 'base', 0, 1, 'x', 1)", (out["run_id"], u, spk_id(8))))
    again = plan_ids(capsys, env, write_ids(env, [u]))
    assert again["n_planned"] == 1 and again["utt_ids"]["already_measured"] == 0


@pytest.mark.parametrize("extra", [("--speaker", "qs001"), ("--speakers-file", "SPK"), ("--n-per-speaker", "6"), ("--n-per-speaker", "20"), ("--seed", "3"), ("--order", "id"),
                                   ("--limit-speakers", "2"), ("--budget", "5"), ("--risk-speakers-file", "SPK"), ("--risk-from-run", "1"), ("--risk-max-per-speaker", "3"),
                                   ("--risk-all",), ("--arm", "risk"),
                                   # 값 0 도 「준 것」이다(QEU-01 — 0 == False 라 `not in (None, False)` 로 거르면 샌다)
                                   ("--seed", "0"), ("--budget", "0"), ("--limit-speakers", "0"), ("--risk-from-run", "0"), ("--risk-max-per-speaker", "0"),
                                   ("--n-per-speaker", "0")])
@pytest.mark.parametrize("dry", [False, True])
def test_mutually_exclusive_with_sampling_options_exit_2(env, capsys, caplog, extra, dry):
    """다른 표집 옵션(기본값과 같은 값·값 0 을 명시해도)·위험 암과 함께 주면 **DB 접속 전에** exit 2 이고(--dry-run 에도) 라운드·plan 파일이 안 생긴다.
    거부 사유가 상호 배타 검사(`--utt-ids-file` 메시지)여야 한다 — 뒤쪽의 다른 검사에 걸려 우연히 2 가 된 것이 아니다."""
    spk = env.tmp / "spk.txt"
    spk.write_text(f"{spk_id(1)}\n", encoding="utf-8")
    args = [str(spk) if a == "SPK" else a for a in extra]
    calls = watch_db(env)
    rc, out = cli(capsys, env, "plan", "--eval-version", "u-1", "--utt-ids-file", write_ids(env, ids_of(env, 1)), *args, *(["--dry-run"] if dry else []))
    assert rc == 2 and out is None and calls == [] and n_runs(env) == 0 and not env.out.exists()
    assert "--utt-ids-file" in caplog.text and ("상호 배타" in caplog.text or "위험 암" in caplog.text)


def test_bad_files_exit_2(env, capsys):
    """파일 없음 · 비었음 · 주석뿐 · 정수 아닌 줄 · 0 이하 · 디렉터리 → exit 2(DB 에 라운드가 안 생긴다)."""
    empty, comments, bad, zero = (env.tmp / n for n in ("empty.txt", "c.txt", "bad.txt", "zero.txt"))
    empty.write_text("", encoding="utf-8")
    comments.write_text("# 하나도 없다\n\n   \n", encoding="utf-8")
    bad.write_text("12\nabc\n", encoding="utf-8")
    zero.write_text("0\n", encoding="utf-8")
    calls = watch_db(env)
    for f in (env.tmp / "nope.txt", empty, comments, bad, zero, env.tmp):
        plan_ids(capsys, env, str(f), expect=2)
        plan_ids(capsys, env, str(f), "--dry-run", expect=2)       # 세기만 하는 dry-run 도 같다(빈 파일이 「0 건 plan」으로 통과하지 않는다)
    assert n_runs(env) == 0 and calls == []                         # DB 접속 전에 거부(QEU-02 ④)
    with pytest.raises(ValueError, match=r"bad\.txt:2"):
        qc_sampler.read_utt_ids(bad)


def test_dry_run_writes_nothing(env, capsys, monkeypatch):
    """--dry-run: 세기와 건너뛴 건수만 — 쓰기 문장 0, 계획 파일·qc_runs 없음."""
    spy = SqlSpy(monkeypatch)
    rc, out = cli(capsys, env, "plan", "--eval-version", "u-1", "--utt-ids-file", write_ids(env, [*ids_of(env, 0), 9_999_001]), "--dry-run")
    assert rc == 0 and out["dry_run"] is True and out["n_planned"] == 3 and out["utt_ids"]["missing"] == 1
    assert spy.writes() == [] and not env.out.exists() and n_runs(env) == 0


def test_threshold_version_keeps_existing_meaning(env, capsys):
    """`--threshold-version 2` 는 라운드에 못 박히고, 같은 eval_version 에 다른 판 라운드가 있으면 지정 plan 도 거부(exit 2) — 기존 의미 그대로."""
    f = write_ids(env, ids_of(env, 9))
    out = plan_ids(capsys, env, f, "--threshold-version", "2")
    assert out["threshold_version"] == 2 and qc_repo.get_run(env.db, out["run_id"])["design"]["threshold_version"] == 2
    plan_ids(capsys, env, f, "--threshold-version", "1", expect=2)


def test_without_the_option_sampling_is_unchanged(env, capsys):
    """옵션을 안 주면 기존 동작: 기본값(n 20 · order stale · seed)이 파서 밖(resolve_plan_args)에서 채워져도 같은 입력 → 같은 plan.jsonl, 명시한 기본값과도 같다.
    design 키는 종전 그대로(`utt_ids` 없음 · n_per_speaker·order 가 채워진 값)."""
    a = plan(capsys, env, "--limit-speakers", "4", n=20)
    rc, b = cli(capsys, env, "plan", "--eval-version", "t-1", "--seed", "11", "--limit-speakers", "4")                        # n-per-speaker 생략 → 20
    rc2, c = cli(capsys, env, "plan", "--eval-version", "t-1", "--seed", "11", "--limit-speakers", "4", "--order", "stale")   # 명시한 기본값
    assert rc == rc2 == 0 and a["plan_sha256"] == b["plan_sha256"] == c["plan_sha256"] and "utt_ids" not in b
    d = qc_repo.get_run(env.db, b["run_id"])["design"]
    assert d["n_per_speaker"] == 20 and d["order"] == "stale" and d["seed"] == 11 and "utt_ids" not in d and "utt_ids_file" not in d
    rc, e = cli(capsys, env, "plan", "--eval-version", "t-1", "--limit-speakers", "2", "--dry-run")                           # seed 생략 → 현재 시각(정수)
    assert rc == 0 and isinstance(e["seed"], int) and e["seed"] > 1_000_000_000 and e["n_planned"] == 2 * 20
    assert cli(capsys, env, "plan", "--eval-version", "t-1", "--n-per-speaker", "0")[0] == 2                                   # 기존 인자 검사 그대로


def test_unit_helpers_chunking_and_measured_among(env):
    """읽기 보조 — `fetch_utts_by_ids` 는 IDS_PER_QUERY 보다 많은 id 도 나눠 읽고(없는 id 는 결과에 없다) · `measured_among` 도 나눠 읽는다."""
    r = qc_repo.open_reader(env.db.creds, 1, 5)
    try:
        ids = list(range(1, N_SPK * POP + 40))
        got = qc_sampler.fetch_utts_by_ids(r, ids)
        assert len(got) == N_SPK * POP and got[1]["status"] == "synthesized" and 9_999_999 not in got
    finally:
        r.close()
    assert qc_repo.measured_among(env.db, "none", ids, chunk=100) == set() and qc_repo.measured_among(env.db, "none", []) == set()


def test_unsafe_or_non_file_audio_paths_are_counted_as_no_audio(env, capsys):
    """음원 경로 검사(QEU-02 ②③): filepath 가 `..` 를 품거나 절대경로면(가리키는 파일이 **실재해도**) · 디렉터리면(`is_file` 이 아니라 `exists` 로 보면 통과한다) `no_audio` 로 세고 계획하지 않는다."""
    outside = env.tmp / "outside.flac"                                    # storage_root(env.root) 밖의 실재 파일
    outside.write_bytes(b"x")
    dotdot, absolute, isdir, good = ids_of(env, 10, (0, 1, 2, 3))
    fp = {u: rows(env.db, "SELECT filepath FROM utterances WHERE utt_id=%s", (u,))[0]["filepath"] for u in (dotdot, absolute, isdir)}
    (env.root / fp[isdir]).unlink()
    (env.root / fp[isdir]).mkdir()
    env.db.call_with_retry(lambda cur: (cur.execute("UPDATE utterances SET filepath=%s WHERE utt_id=%s", ("../outside.flac", dotdot)),
                                        cur.execute("UPDATE utterances SET filepath=%s WHERE utt_id=%s", (str(outside), absolute))))
    assert (env.root / "../outside.flac").is_file()                      # 우회하면 실재하므로 통과할 입력이다
    out = plan_ids(capsys, env, write_ids(env, [dotdot, absolute, isdir, good]))
    assert out["utt_ids"]["no_audio"] == 3 and [i["utt_id"] for i in plan_items(env, out["run_id"])] == [good]


def test_measured_among_finds_ids_on_chunk_boundaries(env):
    """`measured_among` 분할 경계(QEU-02 ①): 잰 발화가 분할 끝·시작에 있어도 빠지지 않는다(chunk 100 · id 1..250 중 1·100·101·200·250)."""
    rid = qc_repo.create_run(env.db, eval_version="ev-chunk", kind="weekly", arm="base", design={}, n_planned=5)
    marks = [1, 100, 101, 200, 250]
    qc_repo.insert_samples(env.db, rid, "base", [{"utt_id": u, "speaker_id": spk_id((u - 1) // 30), "stratum": 0, "weight": 1.0} for u in marks])
    got = qc_repo.measured_among(env.db, "ev-chunk", list(range(1, 251)), chunk=100)
    assert got == set(marks) and qc_repo.measured_among(env.db, "ev-chunk", [100, 101], chunk=1) == {100, 101}
    assert qc_repo.measured_among(env.db, "other", list(range(1, 251)), chunk=100) == set()
