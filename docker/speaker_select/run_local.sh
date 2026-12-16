#!/bin/bash
#   사용: docker/speaker_select/run_local.sh <run_id> <cpus> [select_speakers 인자…]
#   예  : docker/speaker_select/run_local.sh example-abl-edge 12 --stages pool,extras,select --config …
# - 컨테이너 이름 speaker-select-<run_id>, 백그라운드(-d)·--rm. 로그 output/speaker_refs/_local_logs/<run_id>.log
# - --cpus 와 --workers 를 같게 둔다(프로세스 1개 = 스레드 1개, OMP_NUM_THREADS=1 은 이미지 기본값).
# - RO_RUNS 환경변수(공백 구분 run 디렉터리 이름)는 읽기 전용으로 덮어 마운트한다 — 공유 분석 결과 보호.
# - 정리: docker stop speaker-select-<run_id> (--rm 이라 컨테이너가 남지 않는다).
set -euo pipefail
RUN_ID="$1"; CPUS="$2"; shift 2
PRJ="${PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ENV_FILE="${ENV_FILE:-$PRJ/.env}"
LOG_DIR="$PRJ/output/speaker_refs/_local_logs"
mkdir -p "$LOG_DIR"
RO=()
for r in ${RO_RUNS:-}; do
  RO+=(-v "$PRJ/output/speaker_refs/$r:/app/output/speaker_refs/$r:ro")
done
cid=$(docker run -d --rm --name "speaker-select-${RUN_ID}" --network host \
  --cpus="$CPUS" --memory=120g -e OMP_NUM_THREADS=1 \
  --env-file "$ENV_FILE" -u "$(id -u):$(id -g)" \
  -v "$PRJ":/app "${RO[@]}" \
  -v /data/models/hf_cache/hub:/models/hub:ro \
  -v /data/crawled_speech:/data/crawled_speech:ro \
  synth-speaker-select:0.1 python -m scripts.select_speakers --run-id "$RUN_ID" --workers "$CPUS" "$@")
echo "started ${cid:0:12} speaker-select-${RUN_ID} on $(hostname) cpus=$CPUS"
( docker logs -f "$cid" > "$LOG_DIR/${RUN_ID}.log" 2>&1 & )
