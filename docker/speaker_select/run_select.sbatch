#!/bin/bash
# 화자 선별(R8) — CPU 전용 Slurm job. GPU 를 요청하지 않는다(--gres 없음).
#
# 사용: sbatch -w gpu-node --export=ALL,RUN_ID=example docker/speaker_select/run_select.sbatch
#       (선택) STAGES=scan,audio,pool,extras,select  EXTRA_ARGS="--existing output/speaker_refs/<run>"
#
#SBATCH --job-name=speaker-select
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-%j.log

set -euo pipefail
PRJ="${PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ENV_FILE="${ENV_FILE:-$PRJ/.env}"
IMAGE=synth-speaker-select:0.1
RUN_ID="${RUN_ID:?RUN_ID 필요}"
STAGES="${STAGES:-scan,audio,pool,extras,select}"
WORKERS="${WORKERS:-${SLURM_CPUS_PER_TASK:-8}}"

echo "host=$(hostname) job=${SLURM_JOB_ID} cpus=${SLURM_CPUS_PER_TASK} run=${RUN_ID} stages=${STAGES} $(date)"
cd "$PRJ"
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "이미지 없음 → 이 노드에서 빌드"
  DOCKER_BUILDKIT=1 docker build -q -f docker/speaker_select/Dockerfile -t "$IMAGE" .
fi

# 151704 의 컨테이너가 50 분 더 돌았다). 그래서 백그라운드로 띄우고 TERM/INT 에 docker stop 한다.
NAME="speaker-select-${SLURM_JOB_ID}"
trap 'echo "신호 수신 → docker stop ${NAME}"; docker stop -t 30 "${NAME}" >/dev/null 2>&1' TERM INT
docker run --rm --name "${NAME}" --network host \
  --cpus="${SLURM_CPUS_PER_TASK}" --memory=90g \
  --env-file "$ENV_FILE" -e SLURM_JOB_ID="${SLURM_JOB_ID}" \
  -u "$(id -u):$(id -g)" \
  -v "$PRJ":/app \
  -v /data/models/hf_cache/hub:/models/hub:ro \
  -v /data/crawled_speech:/data/crawled_speech:ro \
  "$IMAGE" python -m scripts.select_speakers --run-id "$RUN_ID" --stages "$STAGES" --workers "$WORKERS" ${EXTRA_ARGS:-} &
wait $!

echo "done $(date)"
