"""화자 선별(R8) CLI — voice clone 용 고품질 ref_audio 셋 추출 (LLD §16).

  python -m scripts.select_speakers --run-id example [--config over.yaml]
         [--stages scan,audio,pool,extras,select] [--workers 48] [--existing output/speaker_refs/<이전 run>]...

단계는 산출 파일이 있으면 건너뛴다(재개). select 는 매번 다시 돈다(가볍다 — 임계값 조정 후 재실행용).
DB 는 SELECT 만 한다. 원본 오디오는 읽기만 한다.
"""

from __future__ import annotations

import argparse
import os
import socket
import sys
import time
from pathlib import Path

from lib.speaker_select import config as C
from lib.speaker_select import pipeline as P

STAGES = ("scan", "audio", "pool", "extras", "select")
EXTRA_STAGES = ("edge_test",)          # 기본 실행에 안 들어간다 — 명시해야 돈다


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--config", default=None, help="default.yaml 부분 덮어쓰기 YAML")
    ap.add_argument("--stages", default=",".join(STAGES))
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--existing", action="append", default=[], help="기존 확정 셋 run 디렉터리(증분 중복 검사)")
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--edge-test-out", default=None, help="edge_test 단계 출력 디렉터리(기본 {out_root}/edge_test)")
    ap.add_argument("--edge-test-n", type=int, default=20)
    ap.add_argument("--reuse-audio", action="append", default=[],
                    help="이전 run 디렉터리 — 입력 지문이 같은 클립 분석·화자 extras 결과를 재사용")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    over = {}
    if a.workers:
        over["run"] = {"workers": a.workers}
    if a.out_root:
        over.setdefault("run", {})["out_root"] = a.out_root
    cfg = C.load(a.config, over)
    stages = [s.strip() for s in a.stages.split(",") if s.strip()]
    bad = [s for s in stages if s not in STAGES + EXTRA_STAGES]
    if bad:
        print(f"unknown stages: {bad}", file=sys.stderr)
        return 2
    run = Path(cfg["run"]["out_root"]) / a.run_id
    run.mkdir(parents=True, exist_ok=True)
    meta = {"run_id": a.run_id, "host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "argv": sys.argv[1:]}

    def log(msg):
        print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)

    fns = {"scan": lambda: P.stage_scan(cfg, run), "audio": lambda: P.stage_audio(cfg, run, log=log, reuse_from=a.reuse_audio),
           "pool": lambda: P.stage_pool(cfg, run), "extras": lambda: P.stage_extras(cfg, run, log=log, reuse_from=a.reuse_audio)}
    for s in stages:
        if s in ("select", "edge_test"):
            continue
        log(f"stage {s} start")
        with P._timed(meta, s):
            fns[s]()
        P.merge_stage_sec(run, meta)
        log(f"stage {s} done")
    if "select" in stages:
        log("stage select start")
        t = time.time()
        P.merge_stage_sec(run, meta)
        summary = P.stage_select(cfg, run, a.existing, meta, log=log)
        log(f"stage select done {time.time() - t:.0f}s → {run}")
        log(f"selected={summary['n_selected']} gender={summary['batch_summary'].get('gender')}")
    if "edge_test" in stages:
        from lib.speaker_select.edge_test import build_edge_test

        out = Path(a.edge_test_out or Path(cfg["run"]["out_root"]) / "edge_test")
        summ = build_edge_test(cfg, run, out, n=a.edge_test_n, log=log)
        log(f"edge_test → {out} {summ}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
