'생산 MVP 종단 스모크 (LLD §14'

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import yaml

# src/scripts 라 `lib` 가 안 잡힌다. PYTHONPATH 유무와 무관하게 돌도록 src 를 앞에 둔다(-m 실행에는 무해).
_SRC = str(Path(__file__).resolve().parents[1])
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from lib import failures, repo  # noqa: E402
from lib.bins import overflow_bin_id, speaker_quota_sec  # noqa: E402
from lib.config import DbCreds, parse_config  # noqa: E402
from lib.db import Db, apply_schema, split_sql  # noqa: E402
from lib.text import count_syllables  # noqa: E402
from scripts import register_speakers, register_text_shards, retry_failed  # noqa: E402
from workflows import planner, synth_worker  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
SCHEMA = PROJECT / "schema" / "synth_speech.sql"
PREFIX = "E2E_DB_"
INFRA = "e2e-smoke"
INJECT_FAIL_IDS = (2, 5)   # 가짜 백엔드가 일부러 실패시킬 utt_id(planner 가 1 부터 연속 발급 — 첫 배치 안에 든다). 재시도 발화는 새 id 라 성공한다
SYLLABLES = (6, 18, 45, 75, 105, 140)   # 140 음절 ≈ 23 s — 마지막 구간(20 s) 밖 길이도 쓰이는지 종단 확인


def _text(n: int) -> str:
    base = "가나다라마바사아자차카타파하"
    return "".join(base[i % len(base)] for i in range(n)) + "."


def write_inputs(d: Path, n_spk: int = 2, n_lines: int = 24) -> tuple[Path, Path]:
    """refs.jsonl(화자 선별 산출물 형태)·texts.jsonl(A-02) 생성."""
    d.mkdir(parents=True, exist_ok=True)
    refs = []
    for i in range(n_spk):
        wav = d / f"ref{i}.flac"
        t = np.arange(24000) / 24000
        sf.write(str(wav), (0.1 * np.sin(2 * np.pi * 180 * t)).astype(np.float32), 24000, format="FLAC")
        refs.append({"ref_speaker_id": f"e2e_spk{i}", "ref_audio": str(wav), "ref_text": f"참조 문장 {i} 입니다.",
                     "source": "e2e", "batch": 1})
    rp = d / "refs.jsonl"
    rp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in refs), encoding="utf-8")
    tp = d / "texts.jsonl"
    tp.write_text("".join(json.dumps(text_row(i), ensure_ascii=False) + "\n" for i in range(n_lines)), encoding="utf-8")
    return rp, tp


def text_row(i: int) -> dict:
    """입력 한 줄. 짝수 = 옛 형식(text 만), 홀수 = 새 형식(짧은 영숫자 text + 한글 pron·source_id — 길이는 pron 이 정한다)."""
    n_syl = SYLLABLES[i % len(SYLLABLES)] + i // len(SYLLABLES) % 3
    if i % 2 == 0:
        return {"text_id": f"e2e_t{i}", "text": _text(n_syl), "type": None}
    return {"text_id": f"e2e_t{i}", "source_id": "e2e-src", "text": f"AI {i}번 GPU.", "pron": _text(n_syl), "type": None}


def make_config(d: Path, store: Path) -> Path:
    """저장소 config.yaml → 가짜 백엔드·임시 저장소·작은 할당량."""
    c = yaml.safe_load((PROJECT / "config.yaml").read_text(encoding="utf-8"))
    c["infra"] = {"infra_id": INFRA, "storage_root": str(store), "audio_subdir": "audio"}   # 새 저장 위치(config.yaml 과 같은 구성)를 종단 검증
    c["db"] = {"env_prefix": PREFIX, "pool_size": 4, "retry_max_sec": 10}
    c["tts"]["adapter"] = "lib.tts.fake.FakeTTSAdapter"
    c["tts"]["backend_options"] = {"fake": {"rate": 6.0, "fail_utt_ids": list(INJECT_FAIL_IDS)}}
    c["planner"].update({"target_hours_per_speaker": 0.05, "batch_target_audio_sec": 60, "min_batch_audio_sec": 10})
    c["synth_worker"].update({"sub_batch_size": 8, "poll_interval_sec": 0.1, "heartbeat_interval_sec": 1})
    p = d / "config.yaml"
    p.write_text(yaml.safe_dump(c, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return p


def rows(db: Db, sql: str, args: tuple = ()) -> list[dict]:
    """조회."""
    return db.call_with_retry(lambda cur: (cur.execute(sql, args), cur.fetchall())[1])


def check_invariants(db: Db, store: Path, cfg: Any, partial: bool = False, expect_failed: int | None = None,
                     expect_retried: int | None = None) -> dict[str, Any]:
    """불변식 ①~⑬ → {이름: (ok, 세부)}. expect_failed·expect_retried: 실패 주입 시험의 기대 건수(실패 발화 수 · 재시도로 done 이 된 수 — None 이면 건수는 보지 않는다).

    partial=True: 일부만 합성하고 정지한 시험(`scripts.smoke_gpu`)용 — ①(전 배치 합성 완료)·⑦(할당량 균형)·⑨⑩(텍스트 장부)을 빼고, ②의
    `planned_sec == 0` 은 `>= 0` 으로 낮춘다(미점유 pending 배치의 예정 시간이 남는 것이 정상). 나머지는 그대로다.
    """
    inv: dict[str, Any] = {}
    st = {r["status"]: r["n"] for r in rows(db, "SELECT status, COUNT(*) AS n FROM batches GROUP BY status")}
    if not partial:
        inv["1_all_batches_synthesized"] = (set(st) == {"synthesized"}, st)
    sums = {(r["speaker_id"], r["bin_id"]): float(r["s"]) for r in rows(
        db, "SELECT speaker_id, bin_id, SUM(duration_sec) AS s FROM utterances WHERE status='synthesized'"
            " GROUP BY speaker_id, bin_id")}
    agg = rows(db, "SELECT speaker_id, bin_id, synth_sec, cheap_pass_unqc_sec, pass_sec, planned_sec"
                   " FROM agg_speaker_bin")
    mism = [(a["speaker_id"], a["bin_id"]) for a in agg
            if abs(a["synth_sec"] - sums.get((a["speaker_id"], a["bin_id"]), 0.0)) > 1e-6 * max(1.0, a["synth_sec"])
            or (a["planned_sec"] < -1e-6 if partial else abs(a["planned_sec"]) > 1e-6)]
    inv["2_agg_equals_sum"] = (not mism, mism)
    files = {p.relative_to(store).as_posix() for p in store.rglob("*.flac")}
    dbset = {r["filepath"] for r in rows(db, "SELECT filepath FROM utterances WHERE status='synthesized'")}
    inv["3_files_equal_db"] = (files == dbset and len(files) > 0, {"files": len(files), "db": len(dbset)})
    bad = [f for f in files if sf.info(str(store / f)).samplerate != 24000]
    inv["4_flac_24k"] = (not bad, bad[:5])
    tmps = list(store.rglob(".tmp-*"))
    inv["5_no_tmp"] = (not tmps, [str(t) for t in tmps[:5]])
    nulls = rows(db, "SELECT COUNT(*) AS n FROM utterances WHERE status='synthesized' AND (seed IS NULL OR"
                     " gen_config_id IS NULL OR tts_model IS NULL OR config_version IS NULL)")[0]["n"]
    inv["6_repro_meta_complete"] = (nulls == 0, nulls)
    quota = speaker_quota_sec(cfg.planner.target_hours_per_speaker)
    credit: dict[str, float] = {}
    for a in agg:
        credit[a["speaker_id"]] = credit.get(a["speaker_id"], 0.0) + a["cheap_pass_unqc_sec"] + a["pass_sec"]
    off = [(spk, round(v, 3)) for spk, v in credit.items()
           if not (quota - planner.MIN_DEFICIT_SEC <= v <= quota + cfg.planner.batch_target_audio_sec)]
    if not partial:
        inv["7_quota_balanced"] = (not off, off[:10])
    # ⑧ 실패가 아닌 발화(planned·synthesized) 기준 (화자, text_id) 중복 0 — 재시도 발화는 실패한 원래 발화의 키를 이어받는다(실패 발화는 키를 같이 쓸 수 있다).
    #    읽은 기록(speaker_text_used)은 서로 다른 (화자, text_id) 쌍마다 정확히 한 행(실패 발화 포함 — 재시도가 새 행을 만들지 않는다).
    d = rows(db, "SELECT COUNT(*) AS n, COUNT(DISTINCT speaker_id, text_id) AS d FROM utterances WHERE status <> 'failed'")[0]
    pairs = rows(db, "SELECT COUNT(DISTINCT speaker_id, text_id) AS d FROM utterances")[0]["d"]
    used = rows(db, "SELECT COUNT(*) AS n FROM speaker_text_used")[0]["n"]
    inv["8_no_speaker_text_duplicate"] = (d["n"] == d["d"] and used == pairs, {**d, "pairs": pairs, "speaker_text_used": used})
    if not partial:   # 텍스트 장부·범위 밖 표시는 planner 가 만든 종단 흐름에서만 의미가 있다(직접 시드한 시험 데이터에는 없다)
        ts = rows(db, "SELECT COALESCE(SUM(cursor_line), 0) AS cur FROM text_shards")[0]
        ps = rows(db, "SELECT cursor_baseline AS b, texts_assigned AS a, texts_invalid AS i FROM planner_stats")
        dup = sum(int(r["d"]) for r in rows(db, "SELECT texts_dup_skipped AS d FROM planner_reuse"))
        nu = pairs   # 배정(texts_assigned) = 서로 다른 (화자, text_id) 쌍 — 재시도 발화는 쌍을 이어받을 뿐 텍스트를 소비하지 않는다
        discarded = int(ts["cur"]) - sum(int(r["b"]) + int(r["a"]) + int(r["i"]) for r in ps) - dup
        inv["9_no_text_discarded"] = (bool(ps) and discarded == 0 and sum(int(r["a"]) for r in ps) == nu,
                                      {"cursor": int(ts["cur"]), "stats": [dict(r) for r in ps], "dup_skipped": dup, "utterances": nu})
        over = overflow_bin_id(cfg.planner.length_bins)
        nb = rows(db, "SELECT SUM(bin_id=%s) AS over_n, SUM(bin_id > %s) AS bad_n FROM utterances", (over, over))[0]
        inv["10_out_of_range_tagged_not_dropped"] = (int(nb["over_n"] or 0) > 0 and int(nb["bad_n"] or 0) == 0, dict(nb))
    inv.update(check_failure_invariants(db, expect_failed, expect_retried))
    if not partial:
        inv.update(check_pron_invariants(db, cfg))
    return inv


def check_failure_invariants(db: Db, expect_failed: int | None = None, expect_retried: int | None = None) -> dict[str, Any]:
    """⑪ 실패 발화마다 utt_failures 한 행(필수 열 채움) ⑫ 재시도 연결이 닫혔다(requested·queued·accept_requested 0 · done 은 같은 화자·text_id 의 합성 성공 발화를 가리킴).

    사람이 채택한 행(`failures.is_accepted` · retry_utt_id = 자기 — 계약 §3-9)은 발화가 synthesized 일 때만 ⑪ 의 「실패 발화 없는 행」에서 빼고 done 수(expect_retried)에도 넣지 않는다.
    ⑫ 에서 그 발화를 retry_utt_id 로 가리키는 failed_again 행(재시도가 당시 실패했고 그 재시도 결과를 채택)은 맞는 모양으로 본다.
    """
    inv: dict[str, Any] = {}
    failed = {int(r["utt_id"]): r for r in rows(db, "SELECT utt_id, batch_id, speaker_id, text_id, CAST(est_sec AS DOUBLE) AS est, n_syllables"
                                                   " FROM utterances WHERE status='failed'")}
    fr = {int(r["utt_id"]): r for r in rows(db, "SELECT * FROM utt_failures")}
    acc = sorted(u for u, r in fr.items() if failures.is_accepted(r["error"], r["retry_state"]) and r["retry_utt_id"] == u)
    accepted = {int(r["utt_id"]) for r in rows(db, f"SELECT utt_id FROM utterances WHERE status='synthesized' AND utt_id IN ({','.join(['%s'] * len(acc))})",
                                               tuple(acc))} if acc else set()
    bad = [u for u, r in fr.items() if u in failed and not (r["node"] and r["worker_id"] and r["error_kind"] and r["error"]
                                                           and r["batch_id"] == failed[u]["batch_id"] and r["speaker_id"] == failed[u]["speaker_id"]
                                                           and r["text_id"] == failed[u]["text_id"] and r["n_syllables"] == failed[u]["n_syllables"])]
    inv["11_every_failure_recorded"] = (set(failed) == set(fr) - accepted and not bad and (expect_failed is None or len(failed) == expect_failed),
                                        {"failed_utterances": len(failed), "utt_failures": len(fr), "missing": sorted(set(failed) - set(fr))[:5],
                                         "extra": sorted(set(fr) - set(failed) - accepted)[:5], "incomplete": bad[:5], "accepted": len(accepted)})
    open_states = [u for u, r in fr.items() if r["retry_state"] in ("requested", "queued", failures.ACCEPT_REQUESTED)]   # 처리를 기다리는 채택 요청(v7)도 열린 고리다
    synth = {int(r["utt_id"]): r for r in rows(db, "SELECT utt_id, speaker_id, text_id, status FROM utterances WHERE utt_id IN"
                                                   " (SELECT retry_utt_id FROM utt_failures WHERE retry_utt_id IS NOT NULL)")}
    wrong = []
    for u, r in fr.items():
        if r["retry_state"] == "done":
            t = synth.get(int(r["retry_utt_id"] or 0))
            if t is None or t["status"] != "synthesized" or (t["speaker_id"], t["text_id"]) != (r["speaker_id"], r["text_id"]):
                wrong.append(u)
        elif r["retry_state"] == "failed_again" and r["retry_utt_id"] is not None:
            t = synth.get(int(r["retry_utt_id"]))
            if int(r["retry_utt_id"]) in accepted:   # 또 실패한 재시도 발화를 사람이 채택했다(계약 §3-9) — 원래 행은 「당시 재시도 실패」 기록 그대로
                continue
            if t is None or t["status"] != "failed" or int(r["retry_utt_id"]) not in fr:   # 또 실패한 재시도 발화는 자기 실패 행이 따로 있어야 한다
                wrong.append(u)
    done = sum(1 for u, r in fr.items() if r["retry_state"] == "done" and u not in accepted)
    inv["12_retry_loop_closed"] = (not open_states and not wrong and (expect_retried is None or done == expect_retried),
                                   {"open": open_states[:5], "inconsistent": wrong[:5], "done": done, "accepted": len(accepted)})
    return inv


def check_pron_invariants(db: Db, cfg: Any) -> dict[str, Any]:
    """⑬ pron 경로 — planner 가 만든 종단 입력(write_inputs)에서만 의미가 있어 partial 시험에서는 부르지 않는다."""
    inv: dict[str, Any] = {}
    pr = rows(db, "SELECT text, pron, source_id, n_syllables, duration_sec FROM utterances WHERE pron IS NOT NULL AND status='synthesized'")
    old = rows(db, "SELECT COUNT(*) AS n FROM utterances WHERE pron IS NULL AND source_id IS NULL")[0]["n"]
    sh = rows(db, "SELECT source_id FROM text_shards")
    bad_pr = [r["text"] for r in pr if r["source_id"] != "e2e-src" or r["text"] == r["pron"]
              or r["n_syllables"] != count_syllables(r["pron"], cfg.planner.other_char_weight)
              or abs(float(r["duration_sec"]) - (r["n_syllables"] / 6.0 + 0.2)) > 0.05]
    inv["13_pron_path"] = (len(pr) > 0 and old > 0 and not bad_pr and [r["source_id"] for r in sh] == ["e2e-src"],
                           {"pron_rows": len(pr), "legacy_rows": old, "bad": bad_pr[:5], "shard_source_ids": [r["source_id"] for r in sh]})
    return inv


def degraded(out: Path) -> int:
    """DB 없이 할 수 있는 것만: 스키마 파싱 + planner 배정 계산. exit 3."""
    stmts = split_sql(SCHEMA.read_text(encoding="utf-8"))
    cfg = parse_config((PROJECT / "config.yaml").read_text(encoding="utf-8"))
    quota = speaker_quota_sec(cfg.planner.target_hours_per_speaker)
    deficits = {f"s{i}": quota for i in range(3)}
    rng = np.random.default_rng(0)

    def take(goal: float, speaker: str) -> planner.Taken:
        items, est = [], 0.0
        while est < goal:
            e = float(rng.uniform(0.5, 30.0))   # 구간 밖 길이도 섞는다 — 버리지 않는다
            items.append(repo.PlannedUtt(f"x{len(items)}", "x", None, 1, e))
            est += e
        return planner.Taken(items)

    alloc = planner.allocate(deficits, 20, rng, take, cfg.planner)
    print(f"DEGRADED:L2 schema_statements={len(stmts)} planned_batches={len(alloc.plans)} (DB_TEST_HOST 없음)")
    return 3


def main(argv: list[str] | None = None) -> int:
    """스모크 실행."""
    ap = argparse.ArgumentParser(prog="e2e_smoke")
    ap.add_argument("--out", default=str(PROJECT / "output" / "mvp_smoke"))
    ap.add_argument("--keep-db", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out)
    if not os.environ.get("DB_TEST_HOST"):
        return degraded(out)
    t0 = time.monotonic()
    run_dir = out / f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
    store = run_dir / "store"
    store.mkdir(parents=True)
    refs, texts = write_inputs(run_dir)
    cfg_path = make_config(run_dir, store)
    cfg = parse_config(cfg_path.read_text(encoding="utf-8"))
    e = os.environ
    base = DbCreds(e["DB_TEST_HOST"], int(e.get("DB_TEST_PORT", "3306")), e.get("DB_TEST_USER", "root"),
                   e.get("DB_TEST_PASSWORD", ""), "mysql")
    name = f"ssg_e2e_{uuid.uuid4().hex[:8]}"
    admin = Db(base, 1, 10)
    admin.call_with_retry(lambda cur: cur.execute(f"CREATE DATABASE `{name}` DEFAULT CHARACTER SET utf8mb4"))
    creds = replace(base, database=name)
    for k, v in (("HOST", creds.host), ("PORT", str(creds.port)), ("USER", creds.user),
                 ("PASSWORD", creds.password), ("NAME", name)):
        os.environ[PREFIX + k] = v
    db = Db(creds, 4, 10)
    steps: dict[str, Any] = {}
    common = ["--config", str(cfg_path), "--env-file", str(run_dir / "none.env")]
    try:
        def step(label: str, fn: Any) -> Any:
            s = time.monotonic()
            r = fn()
            steps[label] = {"result": r, "sec": round(time.monotonic() - s, 3)}
            return r

        step("apply_schema", lambda: apply_schema(db, SCHEMA))
        step("register_speakers", lambda: register_speakers.main([*common, "--file", str(refs)]))
        step("register_text_shards", lambda: register_text_shards.main([*common, "--glob", str(texts)]))
        step("planner_once_1", lambda: planner.main([*common, "--once"]))
        step("batches_after_plan", lambda: rows(db, "SELECT COUNT(*) AS n FROM batches")[0]["n"])
        step("synth_worker_once", lambda: synth_worker.main([*common, "--once", "--proc-index", "1"]))
        step("failures_recorded", lambda: rows(db, "SELECT COUNT(*) AS n FROM utt_failures")[0]["n"])
        step("retry_request", lambda: retry_failed.main([*common, "--error-kind", "other"]))   # 모니터의 재시도 버튼과 같은 요청
        step("planner_once_2", lambda: planner.main([*common, "--once"]))                      # 재시도 배치 + 보충
        step("retry_queued", lambda: rows(db, "SELECT COUNT(*) AS n FROM utt_failures WHERE retry_state='queued'")[0]["n"])
        step("synth_worker_once_2", lambda: synth_worker.main([*common, "--once", "--proc-index", "1"]))
        step("pending_after_topup", lambda: repo.count_pending(db, INFRA))
        inv = check_invariants(db, store, cfg, expect_failed=len(INJECT_FAIL_IDS), expect_retried=len(INJECT_FAIL_IDS))
    finally:
        db.close()
        if not args.keep_db:
            admin.call_with_retry(lambda cur: cur.execute(f"DROP DATABASE IF EXISTS `{name}`"))
        admin.close()
    ok = all(v[0] for v in inv.values()) and all(
        steps[k]["result"] == 0 for k in ("register_speakers", "register_text_shards", "planner_once_1",
                                          "synth_worker_once", "retry_request", "planner_once_2", "synth_worker_once_2"))
    report = {"ok": ok, "level": "L3(QC 제외)", "elapsed_sec": round(time.monotonic() - t0, 3), "db": name,
              "db_dropped": not args.keep_db, "steps": steps,
              "invariants": {k: {"ok": v[0], "detail": v[1]} for k, v in inv.items()},
              "n_flac": len(list(store.rglob("*.flac")))}
    (run_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str),
                                         encoding="utf-8")
    print(json.dumps({"ok": ok, "elapsed_sec": report["elapsed_sec"], "report": str(run_dir / "report.json"),
                      "failed": [k for k, v in inv.items() if not v[0]]}, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
