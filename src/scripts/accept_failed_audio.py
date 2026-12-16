'실패한 소리를 정상 합성 결과로 채택한다'

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, TextIO

_SRC = str(Path(__file__).resolve().parents[1])
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from lib import repo  # noqa: E402,F401 — 다시 내보냄(시험이 acc.repo 로 집계 함수를 바꿔 끼운다)
from lib.accept import (  # noqa: E402,F401
    LOCK,
    LOG_PATH,
    AcceptAbort,
    Measured,
    Plan,
    State,
    Target,
    already_accepted,
    apply_one,
    batch_check,
    build_plan,
    file_states,
    judge_db,
    log_line,
    measure_file,
    move_back,
    move_to_final,
    new_batch_totals,
    post_check,
    read_state,
    restore_files,
    run_plan,
)
from lib.config import DbCreds, ProvisionalThresholds, load_config, load_db_creds  # noqa: E402
from lib.db import Db  # noqa: E402
from lib.errors import ConfigError, DBUnavailable, StorageError  # noqa: E402,F401 — StorageError 다시 내보냄(시험)
from lib.failures import ACCEPT_PREFIX, ORIGIN_SEP  # noqa: E402
from scripts.retry_failed import cli_user  # noqa: E402

log = logging.getLogger("accept_failed_audio")

EXIT_OK, EXIT_CONFIG, EXIT_DB, EXIT_REFUSED, EXIT_FAILED = 0, 2, 3, 4, 5
MAX_UTTS = 200                 # 한 번에 넣을 수 있는 utt_id 수(사람이 들어 보고 고른 몇 건을 위한 도구 — 넘으면 거부)
MAX_REASON = 200               # 사유 글자 수 상한(error VARCHAR(512) 에 원래 에러가 잘리지 않게)


def confirm(creds: DbCreds, plan: Plan, th: ProvisionalThresholds, retry_max_sec: float, reason: str, who: str,
            logf: TextIO) -> tuple[int, dict[str, Any]]:
    """실제 처리 — 되돌림 → 발화마다 한 트랜잭션 → 판단 기록 한 줄 → 사후 원장 대조. 반환 (exit code, 결과).

    advisory lock 은 main 이 **계획 전에** 잡는다(`LOCK`) — 그래서 계획 때 채택 전이던 발화가 적용 때 「이미 채택됨」이면 이 실행의 앞선 시도가 커밋한 뒤
    연결이 끊긴 경우뿐이다(커밋 결과를 모르는 재시도). 그 발화도 채택한 것으로 세고 판단 기록을 남긴다(`already` 에도 적는다).
    """
    db = Db(creds, 2, retry_max_sec)
    res: dict[str, Any] = {"accepted": [], "already": [], "changed": {}, "moved": 0, "recovered": 0, "log_errors": 0, "tx_sec_max": 0.0}
    try:
        res["restore"] = restore_files(creds, plan, retry_max_sec)
        root_real = os.path.realpath(plan.storage_root)
        for t in plan.targets:
            t0 = time.monotonic()
            try:
                d = db.call_with_retry(lambda cur, t=t: apply_one(cur, plan, t, th, reason, who))
            except AcceptAbort as e:   # 롤백 확정(함수 안에서 던졌다) — 정식 위치에 옮겨 둔 파일이 있으면(이번 시도든 이전 실행이든) 보관 위치로 되돌린다
                back = move_back(root_real, t.audio_path, t.final_rel)
                res["moved_back"] = res.get("moved_back", 0) + int(back)
                if not e.after_move:   # 잠근 뒤 조건이 깨짐(파일 단계 전) — 이 발화만 건너뛴다
                    res["changed"][t.utt_id] = str(e)
                    continue
                res["aborted"] = f"utt {t.utt_id}: {e} — 파일을 보관 위치로 " + ("되돌렸다" if back else "되돌리지 않았다(보관 자리에 이미 있거나 정식 위치에 없다)")
                return EXIT_FAILED, res
            except DBUnavailable:
                raise
            except Exception as e:   # 1062 등 — 그 발화는 롤백됐다. 파일은 정식 위치에 있을 수 있다 → 다시 실행하면 「이미 정식 위치」로 이어지거나 되돌린다
                res["aborted"] = f"utt {t.utt_id}: {type(e).__name__}: {e} — 다시 실행하면 이어서 끝난다"
                return EXIT_FAILED, res
            res["tx_sec_max"] = max(res["tx_sec_max"], round(time.monotonic() - t0, 3))
            if d["already"]:
                res["already"].append(t.utt_id)
            res["accepted"].append(t.utt_id)
            res["moved"] += int(t.file_at == "archive")      # 계획 때 보관 소리였다 → 이번 실행이 옮겼다(교착 재시도로 두 번째 시도가 「이미 정식 위치」를 봐도 같다)
            res["recovered"] += int(t.file_at == "final")    # 이전 실행이 옮겨 둔 것을 이어서 끝냈다
            try:
                logf.write(log_line(t, reason, who, recovered=t.file_at == "final") + "\n")
                logf.flush()
                os.fsync(logf.fileno())
            except OSError as e:
                log.error("판단 기록 쓰기 실패(utt %d): %s", t.utt_id, e)
                res["log_errors"] += 1
        bad = post_check(creds, plan, retry_max_sec) if plan.targets else []
        res["ledger_mismatches"] = bad[:20]
        return (EXIT_FAILED if bad or res["log_errors"] else EXIT_OK), res
    finally:
        db.close()


# ---------------------------------------------------------------- 출력


def summary(plan: Plan) -> dict[str, Any]:
    """사람·JSON 출력이 같이 쓰는 숫자."""
    sb = plan.sb_delta()
    tot = {c: sum(d[c] for d in sb.values()) for c in ("synth_sec", "synth_utts", "synth_syllables", "file_bytes", "cheap_pass_unqc_sec")}
    return {
        "requested": len(set(plan.requested)), "targets": len(plan.targets),
        "items": [{"utt_id": t.utt_id, "speaker_id": t.speaker_id, "batch_id": t.batch_id, "error_kind": t.error_kind, "retry_state": t.retry_state,
                   "error": t.error, "file_at": t.file_at, "final": t.final_rel, "judged": t.measured.judged(t.est, t.token_cap, t.n_tokens),
                   "rule_now": t.measured.rule_now, "cheap_ok": t.measured.cheap_ok} for t in plan.targets],
        "by_kind": dict(sorted(Counter(t.error_kind for t in plan.targets).items())),
        "skipped": dict(plan.skipped), "skip_examples": plan.skip_examples, "restore": [u for u, _a, _f in plan.restore], "orphans": plan.orphans,
        "batches": len({t.batch_id for t in plan.targets}),
        "agg_speaker_bin": {"keys": len(sb), **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in tot.items()}},
        "agg_worker_hourly_rows": len(plan.hourly_keys()), "agg_daily_days": sorted({str(h.date()) for h, _w in plan.hourly_keys()}),
        "blockers": plan.blockers,
    }


def render(plan: Plan, mode: str, reason: str | None, result: dict | None = None) -> str:
    """사람이 읽는 요약."""
    s = summary(plan)
    L = [f"[실패한 소리 채택 · {mode}] infra={plan.infra_id} · 저장소 {plan.storage_root} · 요청 {s['requested']}건"]
    if plan.blockers:
        L.append(f"거부 사유 {len(plan.blockers)}건 (아무것도 하지 않는다):")
        L += [f"  - {b}" for b in plan.blockers[:20]]
    L.append(f"대상 {s['targets']}건: " + (" · ".join(f"{k} {v}" for k, v in s["by_kind"].items()) or "없음"))
    for it in s["items"]:
        j = it["judged"]
        L.append(f"  utt {it['utt_id']} · 화자 {it['speaker_id']} · 배치 {it['batch_id']} · {it['error_kind']}({it['retry_state']}) · 원래: {it['error']}")
        L.append(f"    다시 잰 값: 길이 {j['duration_sec']} s / 추정 {j['est_sec']} s = {j['ratio']} · 피크 {j['peak_dbfs']} dBFS · 앞/끝 무음 {j['lead_sil_ms']}/{j['trail_sil_ms']} ms"
                 f" · 상한 도달 {j['hit_token_limit']} · 싼 점수 {'합격' if it['cheap_ok'] else '불합격'} · 거부 규칙(지금) {it['rule_now'] or '통과'}")
        L.append(f"    파일 {'보관 소리' if it['file_at'] == 'archive' else '이미 정식 위치(이전 실행이 옮김)'} → {it['final']} ({j['file_bytes']} B)")
    if plan.skipped:
        L.append(f"건너뜀 {sum(plan.skipped.values())}건 (처리하지 않는다):")
        L += [f"  - {k}: {v}건 (예: utt {plan.skip_examples.get(k, [])})" for k, v in sorted(plan.skipped.items())]
    if plan.restore:
        L.append(f"되돌림 {len(plan.restore)}건: 정식 위치로 옮겼지만 채택되지 않은 파일을 보관 위치로 (utt {s['restore'][:10]})")
    if plan.orphans:
        L.append(f"고아 파일 {len(plan.orphans)}건: 실패 발화인데 정식 위치에 파일이 있고 실패 행이 보관 경로를 가리키지 않아 되돌릴 수 없다 — 건드리지 않는다, 사람 확인"
                 f" (utt {plan.orphans[:10]})")
    a = s["agg_speaker_bin"]
    L.append(f"집계 증가: agg_speaker_bin {a['keys']}키 — 합성 시간 +{a['synth_sec']:.3f} s · 합성 발화 +{a['synth_utts']} · 음절 +{a['synth_syllables']}"
             f" · 파일 용량 +{a['file_bytes']} B · 싼 점수 합격 +{a['cheap_pass_unqc_sec']:.3f} s / agg_worker_hourly {s['agg_worker_hourly_rows']}행(utt_ok +k · utt_fail −k)"
             f" / agg_daily {len(s['agg_daily_days'])}일 재계산 / batches {s['batches']}행 재계산")
    L.append("실패 행: retry_state=done · retry_utt_id=자기 utt_id · audio_path NULL · error 「" + ACCEPT_PREFIX + (reason or "<사유>") + ORIGIN_SEP + "<원래 에러>」")
    if result:
        L.append("실행 결과: " + json.dumps(result, ensure_ascii=False, default=str))
    elif mode.startswith("DRY") and not plan.empty:
        L.append("→ 실제로 처리하려면 같은 명령에 --confirm --reason \"<사유 한 줄>\"")
    return "\n".join(L)


def check_reason(reason: str | None) -> str:
    """사유 한 줄 검사(--confirm 때 필수). 반환: 앞뒤 공백을 뺀 사유. Raises: ConfigError."""
    r = (reason or "").strip()
    if not r:
        raise ConfigError("--reason", "--confirm 에는 사유 한 줄이 필요하다")
    if "\n" in r or "\r" in r or ORIGIN_SEP in r:
        raise ConfigError("--reason", f"한 줄이어야 하고 {ORIGIN_SEP.strip()!r} 를 담을 수 없다")
    if len(r) > MAX_REASON:
        raise ConfigError("--reason", f"{MAX_REASON}자 이하")
    return r


def main(argv: list[str] | None = None) -> int:
    """CLI. 기본 dry-run, --confirm --reason 이면 처리."""
    ap = argparse.ArgumentParser(prog="accept_failed_audio", description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--env-file", default=".env")
    ap.add_argument("--utt-id", type=int, nargs="+", required=True, help=f"채택할 실패 발화 utt_id(최대 {MAX_UTTS}개)")
    ap.add_argument("--reason", default=None, help="채택 사유 한 줄(--confirm 때 필수) — 실패 행 error 와 판단 기록에 남는다")
    ap.add_argument("--requested-by", default=None, help="채택자 기록(기본 cli:<사용자>)")
    ap.add_argument("--confirm", action="store_true", help="실제로 처리한다 (없으면 dry-run — 읽기 전용)")
    ap.add_argument("--json", action="store_true", help="요약을 JSON 으로 출력")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ids = sorted(set(args.utt_id))
    try:
        if len(ids) > MAX_UTTS:
            raise ConfigError("--utt-id", f"한 번에 {MAX_UTTS}개까지(받음 {len(ids)}개) — 나눠서 실행")
        if any(i <= 0 for i in ids):
            raise ConfigError("--utt-id", "양수여야 한다")
        reason = check_reason(args.reason) if args.confirm else ((args.reason or "").strip() or None)
        cfg = load_config(args.config, env_path=args.env_file)
        creds = load_db_creds(cfg.db.env_prefix)
    except ConfigError as e:
        log.error("설정 오류: %s", e)
        return EXIT_CONFIG
    who = args.requested_by or f"cli:{cli_user()}"
    mode = "CONFIRM" if args.confirm else "DRY-RUN (읽기 전용 — 아무것도 바꾸지 않음)"
    plan = Plan(cfg.infra.infra_id, cfg.infra.storage_root, cfg.infra.audio_subdir, ids)

    def show(result: dict | None = None) -> None:
        print(json.dumps({**summary(plan), "mode": mode, "requested_by": who, "reason": reason, **({"result": result} if result else {})},
                         ensure_ascii=False, default=str) if args.json else render(plan, mode, reason, result))

    lockdb = Db(creds, 1, cfg.db.retry_max_sec) if args.confirm else None
    try:
        if lockdb is not None and not lockdb.advisory_lock(LOCK.format(infra=cfg.infra.infra_id)):
            plan.blockers.append(f"다른 accept_failed_audio 가 실행 중(advisory lock {LOCK.format(infra=cfg.infra.infra_id)})")
            show()
            return EXIT_REFUSED
        plan = run_plan(creds, cfg, ids)
        if plan.blockers or plan.empty or not args.confirm:
            show()
            return EXIT_REFUSED if plan.blockers else EXIT_OK
        try:
            LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            logf = LOG_PATH.open("a", encoding="utf-8")
        except OSError as e:
            plan.blockers.append(f"판단 기록 파일에 쓸 수 없다({LOG_PATH}: {e})")
            show()
            return EXIT_REFUSED
        try:
            assert reason is not None
            code, res = confirm(creds, plan, cfg.thresholds.provisional, cfg.db.retry_max_sec, reason, who, logf)
        finally:
            logf.close()
    except DBUnavailable as e:
        log.error("DB 불가: %s — 다시 실행하면 이어서 끝난다(옮긴 파일은 「이미 정식 위치」로 인식)", e)
        return EXIT_DB
    finally:
        if lockdb is not None:
            lockdb.close()
    show(res)
    return code


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
