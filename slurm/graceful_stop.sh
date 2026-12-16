#!/bin/bash
# 합성 작업자 그레이스풀 정지(재제출 없음) — LLD §11-1.
#   bash slurm/graceful_stop.sh <jobid> [<jobid> …] [--wait SEC]
#   bash slurm/graceful_stop.sh --all [--wait SEC]
# ① stop 마커를 먼저 만든다(sbatch 가 재제출하지 않게) ② 작업자 컨테이너에 docker kill --signal=TERM
# (scancel 은 dockerd 가 관리하는 컨테이너에 신호를 전달하지 않는다 — 자매 프로젝트 관측) ③ 빠질 때까지 대기.
# 작업자가 모두 빠지면 sbatch 스크립트가 서버(GPU 당 여러 개)를 정지하고 job 이 끝난다. scancel 은 최후 수단.
# 노드마다 docker 가 따로라 job 이 도는 노드에서 실행해야 한다(ssh <node> bash …).
set -euo pipefail
STOP_MARKER_DIR="${STOP_MARKER_DIR:-/data/synth_speech/_control/stop}"
WAIT_SEC=600
jobs=()
while [ $# -gt 0 ]; do
  case "$1" in
    --wait) WAIT_SEC="$2"; shift 2 ;;
    --all) jobs=("--all"); shift ;;
    *) jobs+=("$1"); shift ;;
  esac
done
[ ${#jobs[@]} -gt 0 ] || { echo "사용법: $0 <jobid>… | --all [--wait SEC]" >&2; exit 1; }
if [ "${jobs[0]}" = "--all" ]; then
  # 서버 컨테이너 이름 synth-sglang-<JOB>-<k> 에서 job id 를 뽑는다(GPU 당 서버가 여러 개라 중복 제거)
  mapfile -t jobs < <(docker ps --filter "name=synth-sglang-" --format '{{.Names}}' | sed -E 's/^synth-sglang-([^-]+)-[0-9]+$/\1/' | sort -u)
fi
mkdir -p "$STOP_MARKER_DIR"
for j in "${jobs[@]}"; do
  touch "$STOP_MARKER_DIR/$j"
  for n in $(docker ps --filter "name=synth-$j-" --format '{{.Names}}'); do
    docker kill --signal=TERM "$n" >/dev/null && echo "TERM → $n"
  done
done
T0=$(date +%s)
while true; do
  left=0
  for j in "${jobs[@]}"; do left=$(( left + $(docker ps -q --filter "name=synth-$j-" | wc -l) )); done
  [ "$left" -eq 0 ] && { echo "전부 종료"; exit 0; }
  [ $(( $(date +%s) - T0 )) -ge "$WAIT_SEC" ] && { echo "아직 ${left}개 실행 중(${WAIT_SEC}s 경과) — 필요 시 scancel"; exit 2; }
  echo "대기 중: ${left}개 ($(( $(date +%s) - T0 ))s)"; sleep 10
done
