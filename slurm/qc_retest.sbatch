#!/bin/bash
# 재검사 연결 — 품질 불량 재합성(qc_retry_loop → 합성 작업자)이 만든 새 발화만 주기마다 모아 GPU 로 다시 재는 **단일 장기 job**(GPU 1장 점유). 얇은 껍데기:
# 로직·시험은 src/scripts/qc_retest.py, 설계·한계·운영 절차는 LLD §13-6. 라운드는 검증된 slurm/qc_eval_gpu.sbatch 를 같은 할당 안에서 bash 로 부른다(qc_chain 과 같은 방식).
#
# 순환에서 'GPU 번호'는 의미가 없다 — 이 job 이 어느 GPU 를 받는지는 Slurm 이 정한다(qc_eval_gpu.sbatch 의 gpu_resolve 가 그 번호를 UUID 로 고정한다).
#
#   mkdir -p output/qc_eval/logs
#   sbatch --nodelist=gpu-node --export=ALL,CONFIRM=0 slurm/qc_retest.sbatch                  # dry-run 으로 며칠 숫자를 본다
#   sbatch --nodelist=gpu-node --export=ALL,CONFIRM=1 slurm/qc_retest.sbatch                  # 확정(상한 기본값은 RETEST_ARGS 로 바꾼다)
#   예: --export=ALL,CONFIRM=1,RETEST_ARGS="--interval-sec 900 --max-per-cycle 2000"   (--export 값에 콤마 금지)
#   (후속 job 은 이 스크립트가 afterany 로 미리 제출한다 — qc_chain 방식. 같은 노드에 고정한다: 이미지는 노드마다 따로 있다)
#   후속 job 의 환경은 허용 목록만(qc_retest.SUCCESSOR_ENV_KEEP + CONFIRM) — ALLOW_DIRTY_SRC 는 넘어가지 않아 후속은 src/ 를 다시 검사한다(더러우면 exit 4)
# 정지: touch output/qc_eval/retest/STOP (1초 안에 깬다 · 도는 라운드는 끝까지 — 바로 멈추려면 scancel: TERM → 라운드는 running 으로 남고 같은 RUN_ID 로 이어 간다)
#       자동 정지 마커: output/qc_eval/retest/HALT(dry-run 은 HALT.dryrun) — 원인을 확인한 뒤 사람이 지우고 같은 sbatch.
# 상태: python3 src/scripts/qc_retest.py status [--live]   (--live = 읽기 전용 DB 로 현황 + 재합성 지표 표)
#   COLLECT_IMAGE(기본 synth-speech-dev:0.1) — 수집·지표 컨테이너 · IMAGE(기본 synth-speech-bench:0.1) — 라운드(qc_eval_gpu.sbatch). 다른 이미지는 --export=ALL,COLLECT_IMAGE=…,IMAGE=… 로.
#   둘 다 시작할 때 `docker image inspect` 로 확인한다 — 없으면 exit 2 로 바로 끝낸다(안 그러면 수집이 3번 실패해 HALT 된다).
#
#   30~33 s 이내이므로 주기 600 s 에서는 무시할 수 있다(LLD §13-6 선택 근거).
#SBATCH --job-name=qc-retest
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --signal=B:TERM@120
#SBATCH --output=slurm-%j.log

set -uo pipefail
PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT
CONFIRM="${CONFIRM:-0}"
RETEST_ARGS="${RETEST_ARGS:-}"
COLLECT_IMAGE="${COLLECT_IMAGE:-synth-speech-dev:0.1}"
IMAGE="${IMAGE:-synth-speech-bench:0.1}"
export COLLECT_IMAGE IMAGE
cd "$PROJECT" || exit 2
mkdir -p "$PROJECT/output/qc_eval/retest" "$PROJECT/output/qc_eval/logs"
command -v python3 >/dev/null 2>&1 || { echo "호스트 python3 가 없다($(hostname -s)) — 제어기는 표준 라이브러리만 쓰는 호스트 python3 로 돈다"; exit 2; }
echo "job=${SLURM_JOB_ID:-manual} node=$(hostname -s) qc_retest confirm=$CONFIRM collect_image=$COLLECT_IMAGE image=$IMAGE args=[$RETEST_ARGS] $(date '+%F %T')"
command -v docker >/dev/null 2>&1 || { echo "docker 가 없다($(hostname -s)) — 수집·라운드 컨테이너를 못 돌린다"; exit 2; }
for img in "$COLLECT_IMAGE" "$IMAGE"; do
  docker image inspect "$img" >/dev/null 2>&1 || { echo "이 노드($(hostname -s))에 이미지 $img 가 없다 — 시작하지 않는다(COLLECT_IMAGE·IMAGE 로 있는 것을 지정: docker images)"; exit 2; }
done
MODE=()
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
fi
unset ALLOW_DIRTY_SRC   # 우회는 이 job 의 검사 한 번만 — 제어기·라운드·후속 job 에 넘기지 않는다(후속 환경 허용 목록과 이중으로)
# exec — --signal=B:TERM 은 배치 셸에만 간다. 제어기가 그 프로세스가 되어 TERM 을 직접 받고 라운드 스크립트에 전달한다(컨테이너 정지는 그 스크립트의 trap).
# shellcheck disable=SC2086 — RETEST_ARGS 는 단어로 나눈다
exec python3 -u "$PROJECT/src/scripts/qc_retest.py" run --collect-image "$COLLECT_IMAGE" ${MODE[@]+"${MODE[@]}"} $RETEST_ARGS
