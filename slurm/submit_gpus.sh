#!/bin/bash
# 합성 작업자 job 을 GPU 장수만큼 제출한다 — GPU 1장짜리 job N개(8장 노드면 --count 8).
#   bash slurm/submit_gpus.sh --count 8                          # 빈 GPU 가 있는 노드 아무 곳 (Slurm 이 고름)
#   bash slurm/submit_gpus.sh --count 8 --node gpu-node   # 그 노드의 8장
#   bash slurm/submit_gpus.sh --count 2 --dry-run                # 명령만 출력
# 한 노드에 8장을 다 못 얻으면(남이 쓰는 GPU) 가능한 만큼만 시작되고 나머지는 대기한다 — squeue 로 확인.
# 정지: 각 job 이 도는 노드에서 bash slurm/graceful_stop.sh --all
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
COUNT=8; NODE=""; PROCS=""; DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --count) COUNT="$2"; shift 2 ;;
    --node) NODE="$2"; shift 2 ;;
    --procs) PROCS="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    *) echo "사용법: $0 [--count N] [--node NODE] [--procs P] [--dry-run]" >&2; exit 1 ;;
  esac
done
case "$COUNT" in ''|*[!0-9]*) echo "--count 는 양의 정수" >&2; exit 1 ;; esac
[ "$COUNT" -ge 1 ] || { echo "--count 는 1 이상" >&2; exit 1; }
args=(--parsable)
[ -n "$NODE" ] && args+=("--nodelist=$NODE")
[ -n "$PROCS" ] && args+=("--export=ALL,PROCS=$PROCS")
for i in $(seq 1 "$COUNT"); do
  if [ "$DRY" = 1 ]; then echo "sbatch ${args[*]} $HERE/synth_worker.sbatch"; else
    echo "job $i/$COUNT: $(sbatch "${args[@]}" "$HERE/synth_worker.sbatch")"; sleep 1
  fi
done
