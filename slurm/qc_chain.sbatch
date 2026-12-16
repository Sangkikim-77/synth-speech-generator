#!/bin/bash
# 품질 평가 체인 — shard 하나의 라운드(plan → run)를 **이 job 안에서** 반복한다(LLD §13 · §13-4). 얇은 껍데기: 로직·시험은 src/scripts/qc_chain.py.
#
# 왜 이 구조인가(LLD §13-4): 라운드 사이에 GPU 를 반납하면 대기 중인 다른 job 이 가져갈 수 있다(우선순위 = fair-share 만, 나이 가중 0 · backfill 예약).
#   그래서 라운드는 job 안에서 잇고, job 경계(시간 상한·노드 장애·비정상 종료)만 미리 제출해 둔 후속 job(--dependency=afterany:<이 job>)이 잇는다.
#
# 제출(환경변수로 — --export 값에 콤마 금지: Slurm 이 콤마를 변수 구분자로 읽는다. RETRY_KINDS 처럼 콤마가 든 값은 기본값을 쓴다):
#   mkdir -p output/qc_eval/logs
#   sbatch --nodelist=gpu-node --job-name=qc-chain-s0 --export=ALL,EVAL_VERSION=w3gpu-2,SHARD=shard0 slurm/qc_chain.sbatch
#   (체인 밖 라운드를 이어 받기: --dependency=afterany:<그 job> 과 RESUME_RUN_ID=<그 run_id> — LLD §13-4 시작 절차)
# 정지: python3 src/scripts/qc_chain.py stop --eval-version V [--shard S] [--now]   · 상태: python3 src/scripts/qc_chain.py status
#
#SBATCH --job-name=qc-chain
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --signal=B:TERM@120
#SBATCH --output=slurm-%j.log

set -uo pipefail
PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT
cd "$PROJECT" || exit 2
command -v python3 >/dev/null 2>&1 || { echo "호스트 python3 가 없다($(hostname -s)) — 체인 제어기는 표준 라이브러리만 쓰는 호스트 python3 로 돈다"; exit 2; }
echo "job=${SLURM_JOB_ID:-manual} node=$(hostname -s) qc_chain eval_version=${EVAL_VERSION:-} shard=${SHARD:-} $(date '+%F %T')"
# exec — --signal=B:TERM 은 배치 셸에만 간다. 제어기가 그 프로세스가 되어 TERM 을 직접 받고 라운드 스크립트에 전달한다(컨테이너 정지는 그 스크립트의 trap).
exec python3 -u "$PROJECT/src/scripts/qc_chain.py" run
