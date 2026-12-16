"""GPU 1장 실제 시험(`slurm/smoke_gpu.sbatch`)의 파이썬 쪽 — 준비(setup)와 사후 확인(verify).

    python -m scripts.smoke_gpu setup  --out DIR --env-file DIR/smoke.env --refs <호스트 절대경로 refs.jsonl>
                                       [--n-speakers 20] [--hours 0.5] [--text-lines 12000]
                                       [--text-file <만들어 둔 텍스트 jsonl>]
    python -m scripts.smoke_gpu verify --out DIR --env-file DIR/smoke.env [--worker-codes "0 0"] [--stop-sec N]

일회성 MySQL(sbatch 가 띄움)에만 쓴다 — 생산 DB(.env)는 읽지도 쓰지도 않는다(화자는 인프라 전속이라 생산 DB 에 시험 화자를
넣으면 생산에서 못 쓰게 된다).

setup : 저장소 config.yaml 에서 시험용 config(인프라 smoke-gpu·저장소 DIR/store·작은 할당량)를 파생 → 시험 텍스트 생성 →
        스키마 적용 → 화자 N명 등록(`register_speakers --limit`) → 텍스트 샤드 등록 → planner --once.
verify: 불변식(① 점유 중 배치 0 ② 작업자 전원 stopped ③ agg == SUM(utterances) ④ 최종 파일 집합 == DB filepath 집합
        ⑤ 전 FLAC 24 kHz ⑥ .tmp-* 0 ⑦ 재현성 메타 NULL 0 ⑧ (화자, text_id) 중복 0 ⑨ 작업자 종료 코드 전부 0) + 처리량·실패율 →
        DIR/summary.json. 종료 코드 0 전부 통과 · 1 위반 · 2 입력 오류.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

_SRC = str(Path(__file__).resolve().parents[1])
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from lib import repo  # noqa: E402
from lib.config import ConfigError, load_config, load_db_creds  # noqa: E402
from lib.db import Db, apply_schema  # noqa: E402
from scripts import make_trial_texts, register_speakers, register_text_shards  # noqa: E402
from scripts.e2e_smoke import check_invariants, rows  # noqa: E402
from workflows import planner  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
SCHEMA = PROJECT / "schema" / "synth_speech.sql"
INFRA = "smoke-gpu"


def derive_config(base: dict, out: Path, hours: float) -> dict:
    """저장소 config 에서 시험용 config 를 파생(인프라·저장소·할당량만 바꾼다 — 서버·샘플링 값은 생산 그대로)."""
    c = json.loads(json.dumps(base))   # 깊은 복사
    c["infra"] = {"infra_id": INFRA, "storage_root": str(out / "store")}
    c["db"] = {"env_prefix": "DB_", "pool_size": 4, "retry_max_sec": 30}
    c["slurm"]["stop_marker_dir"] = str(out / "_control" / "stop")
    c["planner"]["target_hours_per_speaker"] = hours
    return c


def copy_text_file(src: Path, dst: Path, limit: int) -> int:
    """만들어 둔 텍스트 파일의 앞 `limit` 줄을 dst 로 복사한다. 줄 형식 {"text_id","text","type"}, type 은 `trial` 로 시작해야 한다.

    위반·빈 파일·없는 파일이면 stderr 에 사유를 적고 2(입력 오류). 성공이면 0."""
    try:
        lines = [ln for ln in src.read_text(encoding="utf-8").splitlines() if ln.strip()][:limit]
    except OSError as e:
        print(f"입력 오류: 텍스트 파일을 읽을 수 없다 — {e}", file=sys.stderr)
        return 2
    for no, ln in enumerate(lines, 1):
        try:
            r = json.loads(ln)
            ok = isinstance(r, dict) and r.keys() == {"text_id", "text", "type"} and all(isinstance(v, str) for v in r.values())
        except ValueError:
            ok = False
        if not ok or not r["type"].startswith("trial"):
            print(f"입력 오류: {src} {no}번째 줄 — 형식 {{text_id,text,type}} 이고 type 은 trial 로 시작해야 한다", file=sys.stderr)
            return 2
    if not lines:
        print(f"입력 오류: {src} 에 쓸 줄이 없다", file=sys.stderr)
        return 2
    dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


def setup(args: argparse.Namespace) -> int:
    """시험 준비. 각 단계 종료 코드를 setup.json 에 남기고, 하나라도 0 이 아니면 1."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    base = yaml.safe_load((PROJECT / "config.yaml").read_text(encoding="utf-8"))
    cfg_path = out / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(derive_config(base, out, args.hours), allow_unicode=True, sort_keys=False),
                        encoding="utf-8")
    (out / "store").mkdir(exist_ok=True)
    texts = out / "trial_texts.jsonl"
    common = ["--config", str(cfg_path), "--env-file", args.env_file]
    steps: dict[str, Any] = {}
    text_file = getattr(args, "text_file", None)
    if text_file:   # 만들어 둔 텍스트를 그대로 쓴다(--text-lines 는 앞에서 N 줄 상한)
        rc = copy_text_file(Path(text_file), texts, args.text_lines)
        if rc:
            return rc
        steps["make_trial_texts"] = 0
    else:
        steps["make_trial_texts"] = make_trial_texts.main(
            ["--out", str(texts), "--lines", str(args.text_lines), "--config", str(cfg_path)])
    cfg = load_config(cfg_path, env_path=args.env_file)
    db = Db(load_db_creds(cfg.db.env_prefix), cfg.db.pool_size, cfg.db.retry_max_sec)
    try:
        steps["apply_schema"] = apply_schema(db, SCHEMA)
    finally:
        db.close()
    steps["register_speakers"] = register_speakers.main(
        [*common, "--file", args.refs, "--limit", str(args.n_speakers)])
    steps["register_text_shards"] = register_text_shards.main([*common, "--glob", str(texts)])
    steps["planner_once"] = planner.main([*common, "--once"])
    db = Db(load_db_creds(cfg.db.env_prefix), cfg.db.pool_size, cfg.db.retry_max_sec)
    try:
        steps["pending_batches"] = repo.count_pending(db, INFRA)
        steps["speakers"] = rows(db, "SELECT COUNT(*) AS n FROM speakers")[0]["n"]
    finally:
        db.close()
    ok = steps["planner_once"] == 0 and steps["register_speakers"] == 0 and steps["register_text_shards"] == 0 \
        and steps["pending_batches"] > 0 and steps["speakers"] == args.n_speakers
    (out / "setup.json").write_text(json.dumps({"ok": ok, "steps": steps}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"setup_ok": ok, **{k: v for k, v in steps.items() if k in ("pending_batches", "speakers")}}))
    return 0 if ok else 1


def gpu_peak_mib(csv_path: Path) -> int | None:
    """sbatch 가 5 s 마다 적은 `epoch,used_mib` CSV 의 최고값. 파일이 없거나 비면 None."""
    if not csv_path.is_file():
        return None
    vals = []
    for ln in csv_path.read_text(encoding="utf-8").splitlines():
        parts = ln.split(",")
        if len(parts) >= 2 and parts[1].strip().isdigit():
            vals.append(int(parts[1].strip()))
    return max(vals) if vals else None


def throughput(db: Db) -> dict[str, Any]:
    """처리량·실패율·작업자별 배치 수(DB 집계)."""
    u = rows(db, "SELECT SUM(status='synthesized') AS ok, SUM(status='failed') AS failed,"
                 " COALESCE(SUM(duration_sec),0) AS audio_sec FROM utterances")[0]
    t = rows(db, "SELECT MIN(claimed_at) AS t0, MAX(synth_done_at) AS t1 FROM batches WHERE status='synthesized'")[0]
    wall = (t["t1"] - t["t0"]).total_seconds() if t["t0"] and t["t1"] else None
    errs = rows(db, "SELECT SUBSTRING(error, 1, 80) AS e, COUNT(*) AS n FROM utterances WHERE status='failed'"
                    " GROUP BY e ORDER BY n DESC LIMIT 5")
    per_worker = rows(db, "SELECT worker_id, COUNT(*) AS batches, COALESCE(SUM(audio_sec),0) AS audio_sec"
                          " FROM batches WHERE status='synthesized' GROUP BY worker_id")
    ok, failed, audio = int(u["ok"] or 0), int(u["failed"] or 0), float(u["audio_sec"])
    return {"utt_ok": ok, "utt_failed": failed, "fail_rate": round(failed / (ok + failed), 4) if ok + failed else None,
            "audio_sec": round(audio, 1), "wall_sec": wall,
            "realtime_x": round(audio / wall, 1) if wall else None, "top_errors": errs,
            "per_worker": [{**w, "audio_sec": round(float(w["audio_sec"]), 1)} for w in per_worker]}


def verify(args: argparse.Namespace) -> int:
    """불변식 + 처리량 → summary.json."""
    out = Path(args.out)
    try:
        cfg = load_config(out / "config.yaml", env_path=args.env_file)
        db = Db(load_db_creds(cfg.db.env_prefix), cfg.db.pool_size, cfg.db.retry_max_sec)
    except ConfigError as e:
        print(f"입력 오류: {e}", file=sys.stderr)
        return 2
    store = Path(cfg.infra.storage_root)
    try:
        inv = check_invariants(db, store, cfg, partial=True)   # 정지 시점엔 미완이 정상 — ①·⑦ 제외
        st = {r["status"]: r["n"] for r in rows(db, "SELECT status, COUNT(*) AS n FROM batches GROUP BY status")}
        inv["0_no_batch_left_running"] = (st.get("synth_running", 0) == 0, st)
        wk = rows(db, "SELECT worker_id, state, stop_reason FROM workers WHERE role='synth'")
        bad = [w for w in wk if w["state"] != "stopped" or str(w["stop_reason"] or "").startswith("error")]
        inv["0_workers_stopped_cleanly"] = (bool(wk) and not bad, wk)
        codes = [int(c) for c in args.worker_codes.split()] if args.worker_codes else []
        inv["9_worker_exit_codes_zero"] = (bool(codes) and all(c == 0 for c in codes), codes)
        tp = throughput(db)
    finally:
        db.close()
    peak = gpu_peak_mib(out / "gpu_mem.csv")
    summary = {
        "ok": all(v[0] for v in inv.values()),
        "invariants": {k: {"ok": v[0], "detail": v[1]} for k, v in sorted(inv.items())},
        "throughput": tp, "gpu_peak_mib": peak, "gpu_peak_gib": round(peak / 1024, 1) if peak else None,
        "stop_to_exit_sec": args.stop_sec, "config_version": cfg.config_version, "n_flac": len(list(store.glob("*/*/*.flac"))),
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps({"ok": summary["ok"], "failed": [k for k, v in inv.items() if not v[0]],
                      "realtime_x": tp["realtime_x"], "fail_rate": tp["fail_rate"],
                      "gpu_peak_gib": summary["gpu_peak_gib"], "summary": str(out / "summary.json")}, default=str))
    return 0 if summary["ok"] else 1


def main(argv: list[str] | None = None) -> int:
    """하위 명령 분기."""
    ap = argparse.ArgumentParser(prog="smoke_gpu", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("setup")
    s.add_argument("--out", required=True)
    s.add_argument("--env-file", required=True)
    s.add_argument("--refs", required=True, help="refs.jsonl 호스트 절대경로(audio 상대경로를 이 파일 위치 기준으로 푼다)")
    s.add_argument("--n-speakers", type=int, default=20)
    s.add_argument("--hours", type=float, default=0.5, help="화자당 목표 시간(시험은 작게)")
    s.add_argument("--text-lines", type=int, default=12000, help="생성할 줄 수(--text-file 이면 앞에서 N 줄 상한)")
    s.add_argument("--text-file", default=None, help="만들어 둔 텍스트 jsonl(줄마다 type 은 trial 시작) — 있으면 생성 대신 복사")
    v = sub.add_parser("verify")
    v.add_argument("--out", required=True)
    v.add_argument("--env-file", required=True)
    v.add_argument("--worker-codes", default="", help="작업자 컨테이너 종료 코드(공백 구분)")
    v.add_argument("--stop-sec", type=float, default=None, help="SIGTERM 전달 → 작업자 전원 종료까지 걸린 초")
    args = ap.parse_args(argv)
    return setup(args) if args.cmd == "setup" else verify(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
