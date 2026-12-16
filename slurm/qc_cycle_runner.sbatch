#!/bin/bash
# 품질 자동 순환 러너 — CPU 전용 job(GPU 없음 · 시간 제한 없음). 로직·시험은 src/scripts/qc_cycle_runner.py · 통계 페이지 src/scripts/qc_cycle_report.py ·
# 인터페이스·활성화 절차 README.md · 설계 README.md v1.3.
#
# 이 셸이 바퀴를 돌린다: 바퀴마다 ① 정지 마커 확인 ② squeue 스냅숏(내 job 만 — 컨테이너 안에는 squeue 가 없다) ③ 컨테이너에서 러너 `--once` 한 바퀴
# ④ INTERVAL 초에서 바퀴 소요를 뺀 만큼 1초씩 기다린다(그 사이 STOP·TERM 을 본다). 바퀴마다 새 프로세스라 한 바퀴가 실패해도 다음 바퀴가 상태 파일에서 이어 간다.
#
#   mkdir -p output/qc_cycle/logs
#   sbatch --nodelist=gpu-node --export=ALL,CONFIRM=0 slurm/qc_cycle_runner.sbatch                    # dry-run(숫자만 본다)
#   sbatch --nodelist=gpu-node --export=ALL,CONFIRM=1 slurm/qc_cycle_runner.sbatch                    # 확정
#   예: --export=ALL,CONFIRM=1,INTERVAL=3600,RUNNER_ARGS="--max-per-round 3000 --daily-cap 20000"   (--export 값에 콤마 금지 — --kinds 는 기본값을 쓴다)
#   먼저 쓸 디렉터리를 만든다: mkdir -p output/qc_cycle/logs (Slurm 이 --output 을 job 시작 때 연다)
# 정지: touch output/qc_cycle/STOP (바퀴 사이 대기 중 1초 안에 · 도는 바퀴는 확정 직전에도 본다) · 자동 정지 마커: output/qc_cycle/HALT(dry-run 은 HALT.dryrun)
# 재개: 원인을 확인하고 마커를 지운 뒤 같은 sbatch(상태 파일 state.json 에서 이어 간다).
# 파일: 저장소(/data)는 **두 모드 모두 읽기 전용으로 마운트**한다 — 러너는 keep-file(파일을 옮기지도 지우지도 않음)만 쓰므로 쓸 일이 없고, 마운트가 그것을 구조로 보증한다.
#       쓰는 곳은 output/qc_cycle(상태·감사 기록·keep-file 저널·통계 페이지)뿐이다.
#SBATCH --job-name=qc-cycle-runner
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --signal=B:TERM@60
#SBATCH --output=slurm-%j.log

set -uo pipefail
PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"
IMAGE="${IMAGE:-synth-speech-dev:0.3}"
CONFIRM="${CONFIRM:-0}"
INTERVAL="${INTERVAL:-3600}"
RUNNER_ARGS="${RUNNER_ARGS:-}"
STAGE0_DIR="${STAGE0_DIR:-$PROJECT/output/qc_cycle_stage0/baseline}"   # 화자 단위 후보 기준표(고정 — 「가장 최근」 자동 선택은 시험·부분 실행을 잡을 수 있다). 없으면 러너가 exit 2
START_AT="${START_AT:-}"                     # 상태가 새로 만들어질 때만 쓰는 시작 시각 'YYYY-MM-DD HH:MM:SS'(빈 값 = 첫 바퀴의 DB 시각). RUNNER_ARGS 로는 공백 때문에 못 넘긴다
STATE="$PROJECT/output/qc_cycle"
CPUS="${SLURM_CPUS_PER_TASK:-8}"
cd "$PROJECT" || exit 2
mkdir -p "$STATE" "$STATE/logs"
echo "job=${SLURM_JOB_ID:-manual} node=$(hostname -s) qc_cycle_runner confirm=$CONFIRM interval=$INTERVAL args=[$RUNNER_ARGS] $(date '+%F %T')"
command -v docker >/dev/null 2>&1 || { echo "docker 가 없다($(hostname -s))"; exit 2; }
docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "이 노드($(hostname -s))에 이미지 $IMAGE 가 없다 — 시작하지 않는다(--nodelist 로 있는 노드를 고르거나 IMAGE=… 로 지정: docker images)"; exit 2; }
case "$INTERVAL" in ''|*[!0-9]*) echo "INTERVAL 은 초(정수): $INTERVAL"; exit 2 ;; esac
MODE=()
HALT_NAME="HALT.dryrun"
if [ "$CONFIRM" = "1" ]; then
  if [ "${ALLOW_DIRTY_SRC:-0}" = "1" ]; then
    echo "경고: ALLOW_DIRTY_SRC=1 — src/ 검사를 건너뛴다(사람이 연 우회 — 이 줄이 기록이다)"
  else
    DIRTY="$(git -C "$PROJECT" status --porcelain -- src 2>&1)"; GRC=$?      # git 이 답하지 못하면(없음·저장소 아님·권한) 깨끗한 것으로 보지 않는다(fail-closed)
    if [ "$GRC" -ne 0 ]; then echo "git 으로 src/ 상태를 확인할 수 없다(rc=$GRC) — 시작하지 않는다"; exit 4; fi
    if [ -n "$DIRTY" ]; then
      echo "src/ 에 커밋 안 된 변경이 있다 — 독립 검증을 거친 코드로만 확정한다(git status --short src). 시작하지 않는다"; exit 4
    fi
  fi
  MODE=(--confirm)
  HALT_NAME="HALT"
fi
MOUNT=(-v /data:/data:ro -v "$STATE:$STATE")    # 두 모드 모두 저장소 읽기 전용 · 상태 폴더만 쓴다
EXTRA=(--stage0-dir "$STAGE0_DIR")
[ -n "$START_AT" ] && EXTRA+=(--start-at "$START_AT")
NAME="qc_cycle_runner_${SLURM_JOB_ID:-manual}"
TERMED=0
stop() { TERMED=1; docker stop -t 50 "$NAME" >/dev/null 2>&1; }
trap stop TERM INT
SQ="$STATE/squeue.txt"
while :; do
  if [ -e "$STATE/STOP" ]; then echo "정지 마커 STOP — 끝 $(date '+%F %T')"; exit 0; fi
  if [ -e "$STATE/$HALT_NAME" ]; then echo "자동 정지 마커 $HALT_NAME — 끝(원인 확인 뒤 사람이 지운다) $(date '+%F %T')"; exit 5; fi
  squeue -h -u "$(id -un)" -o '%i|%j|%T|%u' > "$SQ.tmp" 2>/dev/null && mv -f "$SQ.tmp" "$SQ" || rm -f "$SQ.tmp"
  t0=$(date +%s)
  # shellcheck disable=SC2086 — RUNNER_ARGS 는 단어로 나눈다
  docker run --rm --init --name "$NAME" --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH="$PROJECT/src" \
    -e NOTIFY_TEAMS="${NOTIFY_TEAMS:-1}" -v /etc/localtime:/etc/localtime:ro --cpus="$CPUS" --memory=16g "${MOUNT[@]}" -w "$PROJECT" "$IMAGE" \
    python -u -m scripts.qc_cycle_runner --config "$PROJECT/config.yaml" --env-file "$PROJECT/.env" --state-dir "$STATE" --squeue-file "$SQ" \
    --resource-file "${SCALER_STATE:-$PROJECT/output/qc_eval/scaler/state.json}" \
    --interval-sec "$INTERVAL" --procs "$CPUS" --once "${EXTRA[@]}" "${MODE[@]}" $RUNNER_ARGS &
  pid=$!
  wait "$pid"; rc=$?
  if [ "$rc" -gt 128 ]; then wait "$pid"; rc=$?; fi     # TERM 이 wait 를 깨웠으면(trap 이 컨테이너를 멈춘 뒤) 실제 종료 코드를 다시 받는다
  echo "바퀴 끝 rc=$rc $(date '+%F %T')"
  if [ "$TERMED" = "1" ]; then echo "TERM — 끝"; exit 0; fi
  case "$rc" in
    0) ;;                                                # 정상(실패 1회도 러너가 세고 0 으로 끝난다 — 연속 실패는 러너가 HALT)
    5) echo "자동 정지(HALT) — 끝"; exit 5 ;;
    2|4) echo "설정 오류·거부(rc=$rc) — 끝"; exit "$rc" ;;
    *) echo "예상 밖 종료 rc=$rc — 다음 바퀴에 이어 간다" ;;
  esac
  left=$(( INTERVAL - ($(date +%s) - t0) ))
  while [ "$left" -gt 0 ]; do
    [ -e "$STATE/STOP" ] && { echo "정지 마커 STOP — 끝 $(date '+%F %T')"; exit 0; }
    [ "$TERMED" = "1" ] && { echo "TERM — 끝"; exit 0; }
    sleep 1 & wait $!
    left=$(( left - 1 ))
  done
done
