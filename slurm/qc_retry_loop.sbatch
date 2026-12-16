#!/bin/bash
# 실시간 재시도 연결 루프 — CPU 전용 job(GPU 없음). 로직·시험은 src/scripts/qc_retry_loop.py, 설계·한계·운영 절차는 LLD §13-5.
#
#   mkdir -p output/qc_eval/logs
#   sbatch --export=ALL,CONFIRM=0 slurm/qc_retry_loop.sbatch                     # dry-run 으로 며칠 숫자를 본다
#   sbatch --export=ALL,CONFIRM=1 slurm/qc_retry_loop.sbatch                     # 확정(상한 기본값은 LOOP_ARGS 로 바꾼다)
#   예: --export=ALL,CONFIRM=1,LOOP_ARGS="--max-per-cycle 200 --daily-cap 5000"   (--export 값에 콤마 금지 — --kinds 는 기본값을 쓴다)
# 정지: touch output/qc_eval/retry_loop/STOP (1초 안에 멈춘다 — 확정 직전에도 본다) · 자동 정지 마커: output/qc_eval/retry_loop/HALT(dry-run 은 HALT.dryrun)
# 재개: 원인을 확인하고 마커를 지운 뒤 같은 sbatch(상태 파일 state.json 에서 이어 간다).
#SBATCH --job-name=qc-retry-loop
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --signal=B:TERM@60
#SBATCH --output=slurm-%j.log

set -uo pipefail
PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"
IMAGE="${IMAGE:-synth-speech-dev:0.3}"
CONFIRM="${CONFIRM:-0}"
LOOP_ARGS="${LOOP_ARGS:-}"
STATE="$PROJECT/output/qc_eval/retry_loop"
CPUS="${SLURM_CPUS_PER_TASK:-2}"
cd "$PROJECT" || exit 2
mkdir -p "$STATE" "$PROJECT/output/qc_eval/logs"
echo "job=${SLURM_JOB_ID:-manual} node=$(hostname -s) qc_retry_loop confirm=$CONFIRM args=[$LOOP_ARGS] $(date '+%F %T')"
MODE=()
MOUNT=(-v /data:/data:ro -v "$STATE:$STATE")    # dry-run: 저장소는 읽기만(상태 폴더만 쓴다)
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
  MOUNT=(-v /data:/data)                        # 확정: 소리를 _failed_audio 로 옮긴다(qc_mark_retry --confirm 과 같은 조건)
fi
NAME="qc_retry_loop_${SLURM_JOB_ID:-manual}"
stop() { docker stop -t 50 "$NAME" >/dev/null 2>&1; }
trap stop TERM INT
# shellcheck disable=SC2086 — LOOP_ARGS 는 단어로 나눈다
docker run --rm --init --name "$NAME" --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH="$PROJECT/src" \
  -e NOTIFY_TEAMS="${NOTIFY_TEAMS:-1}" -v /etc/localtime:/etc/localtime:ro --cpus="$CPUS" --memory=8g "${MOUNT[@]}" -w "$PROJECT" "$IMAGE" \
  python -u -m scripts.qc_retry_loop --config "$PROJECT/config.yaml" --env-file "$PROJECT/.env" --procs "$CPUS" "${MODE[@]}" $LOOP_ARGS &
pid=$!
wait "$pid"; rc=$?
if [ "$rc" -gt 128 ]; then wait "$pid"; rc=$?; fi     # TERM 이 wait 를 깨웠으면(trap 이 컨테이너를 멈춘 뒤) 실제 종료 코드를 다시 받는다
echo "qc_retry_loop 끝 rc=$rc $(date '+%F %T')"
exit $rc
