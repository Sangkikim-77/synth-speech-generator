'MinIO tar 파일럿'

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import yaml

from lib.speaker_select import config as C
from lib.speaker_select import pilot as PL
from lib.speaker_select.providers import Funnel
from lib.speaker_select.providers.minio_tar import (
    MinioFetchError,
    MinioTarProvider,
    RcloneError,
    RcloneReader,
    RcloneUnavailable,
)
from scripts import select_speakers as SEL

MARKER = "pilot_marker.json"
CONFIG_RECORD = "pilot_config.yaml"                     # 처음 실행의 설정 — 덮어쓰지 않는다
CONFIG_CURRENT = "work/pilot_config_current.yaml"       # 이번 실행 설정(운영 키만 다를 수 있다)
RUN_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
# 결과(표본·후보·판정)를 바꾸지 않는 운영 키 — 같은 run-id 재실행에서 바꿔도 된다
OPERATIONAL = {("run", "workers"), ("run", "out_root")} | {
    ("provider", "minio_tar", k) for k in (
        "concurrency", "allow_over_10", "tmp_dir", "tmp_max_gb", "tmp_min_free_gb", "clip_store_max_gb",
        "timeout_sec_min", "min_mb_per_sec", "retries", "retry_backoff_sec", "max_failed_tars", "rclone_bin",
        "rclone_config")}
_MISSING = object()


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--existing", action="append", default=[], help="기존 확정 셋 run 디렉터리(중복 제거 기준)")
    ap.add_argument("--max-tars", type=int, default=40, help="표본 라벨들이 필요로 하는 tar 합집합 상한")
    ap.add_argument("--labels", type=int, default=None, help="라벨 수 상한(기본: tar 상한까지)")
    ap.add_argument("--pick", choices=("hash", "few_tars"), default="hash")
    ap.add_argument("--channels", choices=("all", "new", "known"), default="all")
    ap.add_argument("--segment-id-min", type=int, default=None)
    ap.add_argument("--goal-total", type=int, default=5000, help="누적 목표 화자 수(보고서 외삽용)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--config", default=None, help="default.yaml 부분 덮어쓰기 YAML")
    ap.add_argument("--out-root", default=None)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--plan-only", action="store_true")
    mode.add_argument("--probe", action="store_true")
    return ap.parse_args(argv)


def derive_segment_id_min(dirs: list[str]) -> int | None:
    """이전 run 들이 본 segment_id 최댓값 + 1 (run_meta.provider.segment_id_range). 하나도 없으면 None."""
    tops = []
    for d in dirs:
        p = Path(d) / "run_meta.json"
        if p.exists():
            rng = json.loads(p.read_text(encoding="utf-8")).get("provider", {}).get("segment_id_range")
            if rng:
                tops.append(int(rng[1]))
    return max(tops) + 1 if tops else None


def config_diff(old: dict, new: dict, path: tuple = ()) -> list[str]:
    """두 설정에서 운영 키(OPERATIONAL) 밖의 다른 값의 점 경로 목록."""
    out = []
    for k in sorted(set(old) | set(new), key=str):
        p = path + (k,)
        if p in OPERATIONAL:
            continue
        a, b = old.get(k, _MISSING), new.get(k, _MISSING)
        if isinstance(a, dict) and isinstance(b, dict):
            out += config_diff(a, b, p)
        elif a != b:
            out.append(".".join(map(str, p)))
    return out


def resume_conflict(cfg: dict, run: Path, prov: MinioTarProvider) -> str | None:
    """같은 run-id 재실행이 설정을 바꿨는가 — 기록된 설정·저장된 계획 지문과 비교. 바꿨으면 사유 문자열."""
    rec = run / CONFIG_RECORD
    if rec.exists():
        diff = config_diff(yaml.safe_load(rec.read_text(encoding="utf-8")) or {}, cfg)
        if diff:
            return f"{rec} 와 다른 설정: {diff}"
    p_meta = run / "work" / "minio_tar" / "plan_meta.json"
    if p_meta.exists():
        saved = json.loads(p_meta.read_text(encoding="utf-8")).get("plan_digest")
        now = prov.plan_digest()
        if saved != now:
            return f"저장된 계획 지문 {saved} ≠ 지금 {now}"
    return None


def probe(cfg: dict) -> int:
    m = cfg["provider"]["minio_tar"]
    r = RcloneReader(m["rclone_bin"], m["rclone_config"], m["remote"], m["bucket"])
    if not r.available():
        print(f"rclone 실행 파일 없음: {m['rclone_bin']} — provider.minio_tar.rclone_bin 으로 경로를 준다", file=sys.stderr)
        return 4
    try:
        names = r.lsf("dataset")
    except (RcloneError, RcloneUnavailable) as e:
        print(f"lsf 실패: {e}", file=sys.stderr)
        return 4
    print(f"{m['remote']}:{m['bucket']}/dataset/ — {len(names)}개: {names[:20]}")
    return 0


def plan_only(prov: MinioTarProvider) -> int:
    plan = prov.plan(Funnel())
    out = {"plan_full": prov.meta.get("plan_full"), "plan": prov.meta.get("plan"),
           "segment_id_range": prov.meta.get("segment_id_range")}
    rc = 0
    try:
        listing = prov.listing(plan)
        sizes = [listing.get(k.rsplit("/", 1)[0], {}).get(k.rsplit("/", 1)[1])
                 for k in sorted({r["source_ref"]["tar"] for r in plan})]
        out["tars_listed"] = sum(s is not None for s in sizes)
        out["tars_missing"] = sum(s is None for s in sizes)
        out["bytes_to_download"] = sum(s for s in sizes if s is not None)
    except (RcloneError, RcloneUnavailable) as e:
        out["listing_error"] = str(e)
        rc = 4
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return rc


def main(argv=None) -> int:
    a = parse_args(argv)
    try:
        base = C.load(a.config)
    except (C.SelectConfigError, OSError, yaml.YAMLError) as e:
        print(f"설정 오류: {e}", file=sys.stderr)
        return 2
    if a.probe:
        return probe(base)                               # 원격·버킷 이름은 C.load 가 이미 검사했다
    if not a.run_id or not a.existing:
        print("--run-id 와 --existing(기존 셋 run 디렉터리)가 필요하다", file=sys.stderr)
        return 2
    if not RUN_ID_RE.fullmatch(a.run_id):
        print(f"--run-id 는 경로 구분자 없는 이름 한 칸이어야 한다({RUN_ID_RE.pattern}): {a.run_id!r}", file=sys.stderr)
        return 2
    out_root = Path(a.out_root or base["run"]["out_root"])
    run = out_root / a.run_id
    if run.resolve().parent != out_root.resolve():       # 이름 규칙을 통과해도 심볼릭 링크로 나가는 경우
        print(f"{run} 가 {out_root} 바로 아래가 아니다", file=sys.stderr)
        return 3
    for e in a.existing:
        if not (Path(e) / "refs.jsonl").exists():
            print(f"--existing {e}: refs.jsonl 없음", file=sys.stderr)
            return 2
        if Path(e).resolve() == run.resolve():
            print(f"--run-id 가 기존 셋 {e} 와 같다 — 기존 산출물 보호", file=sys.stderr)
            return 3
    if run.exists() and not (run / MARKER).exists():
        print(f"{run} 가 이미 있고 파일럿 표식이 없다 — 기존 산출물 보호(새 run-id 를 쓴다)", file=sys.stderr)
        return 3
    seg_min = a.segment_id_min if a.segment_id_min is not None else derive_segment_id_min(a.existing)
    if seg_min is None:
        print("segment_id 하한을 정할 수 없다 — --segment-id-min 을 준다", file=sys.stderr)
        return 2
    over = {"run": {"batch": a.run_id, "out_root": str(out_root)},
            "provider": {"name": "minio_tar", "minio_tar": {
                "segment_id_min": seg_min,
                "pilot": {"max_tars": a.max_tars, "labels": a.labels, "pick": a.pick, "channels": a.channels,
                          "known_from": list(a.existing)}}}}
    if a.workers:
        over["run"]["workers"] = a.workers
    try:
        cfg = C.validate(C.deep_merge(base, over))
        prov = MinioTarProvider(cfg, run)
        conflict = resume_conflict(cfg, run, prov)
    except (C.SelectConfigError, ValueError) as e:
        print(f"설정 오류: {e}", file=sys.stderr)
        return 2
    if conflict:
        print(f"같은 run-id 로 설정을 바꿔 다시 돌릴 수 없다(파일 무변경) — {conflict}. 새 run-id 를 쓴다", file=sys.stderr)
        return 2
    if not prov.rclone.available():                      # DB 를 읽기 전·아무것도 쓰기 전에 멈춘다
        print(f"rclone 실행 파일 없음: {cfg['provider']['minio_tar']['rclone_bin']} "
              "(provider.minio_tar.rclone_bin) — 추측하지 않는다", file=sys.stderr)
        return 4
    # ---- 여기부터 쓴다(검사를 모두 통과한 뒤에만)
    run.mkdir(parents=True, exist_ok=True)
    marker = run / MARKER
    if not marker.exists():
        marker.write_text(json.dumps({"created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "argv": sys.argv[1:]},
                                     ensure_ascii=False), encoding="utf-8")
    text = yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False)
    if not (run / CONFIG_RECORD).exists():
        (run / CONFIG_RECORD).write_text(text, encoding="utf-8")
    cur = run / CONFIG_CURRENT
    cur.parent.mkdir(parents=True, exist_ok=True)
    cur.write_text(text, encoding="utf-8")
    try:
        if a.plan_only:
            return plan_only(prov)
        sel_argv = ["--run-id", a.run_id, "--config", str(cur), "--out-root", str(out_root)]
        for e in a.existing:
            sel_argv += ["--existing", e]
        rc = SEL.main(sel_argv)
    except RcloneUnavailable as e:
        print(f"rclone 없음: {e}", file=sys.stderr)
        return 4
    except (MinioFetchError, RcloneError) as e:
        print(f"받기 미완료: {e}", file=sys.stderr)
        return 5
    if rc:
        return rc
    s = PL.write_pilot_report(run, a.existing, goal_total=a.goal_total)
    print(f"pilot → {run / 'pilot_report.md'} · 라벨 {s['labels_processed']} · 새 화자 {s['selected_new']} · "
          f"수율 {s['yield_new_per_label']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
