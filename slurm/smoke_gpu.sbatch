#!/bin/bash
# GPU 1장 실제 시험 — 일회성 MySQL 컨테이너 → 스키마 → 화자 일부·시험 텍스트 등록 → planner → GPU 당 서버 2개 + 작업자 → 몇 분 합성 →
# SIGTERM 그레이스풀 종료 → DB·파일 불변식 확인. 생산 DB(.env)와 생산 저장소는 건드리지 않는다.
#
#   mkdir -p output/smoke_gpu        # --output 폴더가 없으면 Slurm 이 로그를 못 쓴다(처음 한 번)
#   sbatch slurm/smoke_gpu.sbatch                                   # 노드는 Slurm 이 고른다(--nodelist 로 지정할 수도 있다)
#   sbatch --nodelist=gpu-node --export=ALL,SMOKE_RUN_SEC=600 slurm/smoke_gpu.sbatch
# 조절 변수(--export 로, 콤마 금지): SMOKE_SPEAKERS(20) SMOKE_HOURS(0.5, 화자당 목표 시간) SMOKE_TEXT_LINES(12000) SMOKE_RUN_SEC(300,
#   작업자 시작 후 합성 시간) REFS(화자 목록 refs.jsonl, 호스트 절대경로) WORKER_IMAGE
#   SMOKE_TEXT_FILE(기본 비어 있음 — 비면 시험 텍스트를 새로 생성. 값이 있으면 만들어 둔 텍스트 jsonl 을 그대로 복사해 쓴다. type 은 trial 로 시작,
#   SMOKE_TEXT_LINES 는 앞에서 N 줄 상한. 예: 긴 문장만으로 GPU 최고 메모리 재기)
#
# 결과: output/smoke_gpu/<job>/summary.json (불변식·처리량·실패율·GPU 최고 메모리·SIGTERM→종료 초), setup.json, config.yaml(파생),
#   trial_texts.jsonl, store/(합성 FLAC), gpu_mem.csv(5 s 간격), sglang_<job>_<k>.log(서버 로그). 종료 코드 0 = 전 불변식 통과.
# 필요한 것(대상 노드에): 도커 이미지 synth-speech-dev:0.1, mysql:8.0(없으면 pull 시도), config 의 SGLang 이미지 — 없으면 시작 단계에서 중단한다.
#
#SBATCH --job-name=synth-smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --signal=B:TERM@300
#SBATCH --output=slurm-%j.log

set -euo pipefail

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"
WORKER_IMAGE="${WORKER_IMAGE:-synth-speech-dev:0.1}"
MYSQL_IMAGE="${MYSQL_IMAGE:-mysql:8.0}"
SGLANG_SRC="${SGLANG_SRC:-$PROJECT/src/temp/sglang_trial/sglang-omni}"
HF_CACHE="${HF_CACHE:-/data/models/hf_cache}"
REF_ROOT="${REF_ROOT:-$PROJECT/output/speaker_refs}"
REFS="${REFS:-$PROJECT/output/speaker_refs/example/refs.jsonl}"   # 호스트 절대경로(audio 상대경로를 이 위치 기준으로 푼다)
CA="${CA:-/etc/ssl/certs/ca-certificates.crt}"
HEALTH_TIMEOUT_SEC="${HEALTH_TIMEOUT_SEC:-1500}"
SMOKE_SPEAKERS="${SMOKE_SPEAKERS:-20}"
SMOKE_HOURS="${SMOKE_HOURS:-0.5}"
SMOKE_TEXT_LINES="${SMOKE_TEXT_LINES:-12000}"
SMOKE_RUN_SEC="${SMOKE_RUN_SEC:-300}"
SMOKE_TEXT_FILE="${SMOKE_TEXT_FILE:-}"
JOB="${SLURM_JOB_ID:-manual$$}"
UIDGID="$(id -u):$(id -g)"
OUT="$PROJECT/output/smoke_gpu/$JOB"
NET="ssg-smoke-$JOB-net"; DBC="ssg-smoke-$JOB-mysql"
cd "$PROJECT"
# shellcheck source=slurm/lib_gpu.sh
source "$PROJECT/slurm/lib_gpu.sh"
log() { echo "[$(date +%T)] $*"; }

mkdir -p "$OUT"; chmod 700 "$OUT"
LOGDIR="$OUT"; IDENT="$OUT/ident"; SRV_NET="$NET"
CONFIG="config.yaml"          # 준비 전에는 저장소 config 로 해석, 준비 뒤 파생 config 로 바꾼다
MON_PID=""
cleanup() {
  [ -n "$MON_PID" ] && kill "$MON_PID" 2>/dev/null || true
  cleanup_containers
  docker rm -f "$DBC" >/dev/null 2>&1 || true
  docker network rm "$NET" >/dev/null 2>&1 || true
  rm -rf "$IDENT"
}
trap forward_term TERM INT
trap cleanup EXIT

# ---- 0) 점검: 이미지·GPU
for img in "$WORKER_IMAGE" "$MYSQL_IMAGE"; do
  docker image inspect "$img" >/dev/null 2>&1 || { log "이미지 $img 없음 — pull 시도"; docker pull "$img" >/dev/null || { log "pull 실패: $img"; exit 2; }; }
done
gpu_resolve || exit 2
load_launch_env || exit 2                       # 저장소 config 기준(서버·샘플링 값은 파생 config 도 같다)
check_checkout || exit 2
docker image inspect "$SSG_SERVER_IMAGE" >/dev/null 2>&1 || log "SGLang 이미지가 이 노드에 없다 — 서버 기동 때 pull 한다(수 분 걸릴 수 있다)"
gpu_require_idle || exit $?
PROCS="${PROCS:-$SSG_PROCS_PER_SERVER}"
log "job=$JOB node=$(hostname -s) gpu=$GPU_INDEX($GPU_UUID) 시작 GPU 사용=$(gpu_used_mib)MiB 여유=$(gpu_free_mib)MiB servers=$SSG_SERVERS_PER_GPU procs/server=$PROCS"

# ---- 1) 일회성 MySQL(전용 도커 네트워크 안에서만 보인다 — 생산 DB 와 무관)
PW="$(head -c 48 /dev/urandom | base64 | tr -dc 'A-Za-z0-9' | head -c 24)"
docker network create "$NET" >/dev/null
docker run -d --rm --name "$DBC" --network "$NET" --tmpfs /var/lib/mysql:rw,size=4g -e MYSQL_ROOT_PASSWORD="$PW" \
  -e MYSQL_DATABASE=synth_speech_smoke "$MYSQL_IMAGE" --innodb-flush-log-at-trx-commit=2 --skip-log-bin \
  --max-allowed-packet=64M --character-set-server=utf8mb4 --collation-server=utf8mb4_unicode_ci >/dev/null
for i in $(seq 1 120); do   # TCP 로 확인한다 — 초기화용 임시 서버는 소켓만 열려 있어 소켓 확인은 일찍 통과한다
  docker exec "$DBC" mysql -h127.0.0.1 -uroot -p"$PW" -e "SELECT 1" >/dev/null 2>&1 && break
  [ "$i" -eq 120 ] && { log "MySQL 기동 실패"; docker logs --tail 40 "$DBC" || true; exit 3; }
  sleep 1
done
DB_IP="$(docker inspect -f "{{(index .NetworkSettings.Networks \"$NET\").IPAddress}}" "$DBC")"
( umask 077; printf 'DB_HOST=%s\nDB_PORT=3306\nDB_USER=root\nDB_PASSWORD=%s\nDB_NAME=synth_speech_smoke\n' "$DB_IP" "$PW" > "$OUT/smoke.env" )
log "MySQL 준비 $DBC ($DB_IP)"

# ---- 2) 준비: 파생 config·시험 텍스트·스키마·화자 ${SMOKE_SPEAKERS}명·샤드·planner --once (모두 한 컨테이너 호출)
# /data 는 읽기 전용(화자 목록·참조 음성·텍스트 읽기만 필요 — PR-06). 쓰는 곳은 저장소 루트($PROJECT = /app = 같은 절대경로)뿐이다.
TOOL=(docker run --rm --user "$UIDGID" --network "$NET" -e HOME=/tmp -v "$PROJECT:/app" -v /data:/data:ro
      -v "$PROJECT:$PROJECT" -w /app "$WORKER_IMAGE")
"${TOOL[@]}" python -m scripts.smoke_gpu setup --out "$OUT" --env-file "$OUT/smoke.env" --refs "$REFS" \
  --n-speakers "$SMOKE_SPEAKERS" --hours "$SMOKE_HOURS" --text-lines "$SMOKE_TEXT_LINES" \
  ${SMOKE_TEXT_FILE:+--text-file "$SMOKE_TEXT_FILE"}
CONFIG="output/smoke_gpu/$JOB/config.yaml"; WORKER_ENV_REL="output/smoke_gpu/$JOB/smoke.env"
load_launch_env || exit 2                       # 이제 파생 config(저장소 DIR/store·stop 마커 DIR/_control)
mkdir -p "$SSG_STOP_MARKER_DIR"
make_ident
make_worker_env || exit $?
[ $(( PROCS * SSG_CONCURRENCY )) -le "$SSG_SERVER_CAPACITY" ] || { log "서버당 PROCS x concurrency > 수용 한도 — 중단"; exit 2; }

( while true; do echo "$(date +%s),$(gpu_used_mib)"; sleep 5; done > "$OUT/gpu_mem.csv" ) &
MON_PID=$!
T0=$(date +%s)
start_servers || exit $?
log "서버 ${SSG_SERVERS_PER_GPU}개 준비 $(( $(date +%s) - T0 ))s"
start_workers "$PROCS"

# ---- 4) SMOKE_RUN_SEC 동안 합성(작업이 먼저 소진되면 일찍 끝낸다) → SIGTERM 그레이스풀 종료
T_RUN=$(date +%s)
while [ "$STOPPING" -eq 0 ]; do
  alive=0; for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null && alive=$((alive + 1)); done
  [ "$alive" -eq "${#PIDS[@]}" ] || { log "작업자가 먼저 종료됨($alive/${#PIDS[@]} 생존)"; break; }
  [ $(( $(date +%s) - T_RUN )) -ge "$SMOKE_RUN_SEC" ] && { log "합성 ${SMOKE_RUN_SEC}s 경과 — 정지"; break; }
  left="$(docker exec "$DBC" mysql -h127.0.0.1 -uroot -p"$PW" -N -e \
    "SELECT COUNT(*) FROM synth_speech_smoke.batches WHERE status IN ('pending','synth_running')" 2>/dev/null || echo "?")"
  [ "$left" = "0" ] && { log "남은 배치 0 — 작업 소진, 정지"; break; }
  sleep 10 & wait $! || true
done
T_STOP=$(date +%s)
forward_term
supervise_workers
STOP_SEC=$(( $(date +%s) - T_STOP ))
log "작업자 종료 코드: ${WORKER_CODES[*]} (TERM → 전원 종료 ${STOP_SEC}s)"
stop_servers

# ---- 5) 확인: 불변식·처리량 → summary.json
rc=0
"${TOOL[@]}" python -m scripts.smoke_gpu verify --out "$OUT" --env-file "$OUT/smoke.env" \
  --worker-codes "${WORKER_CODES[*]}" --stop-sec "$STOP_SEC" || rc=$?
log "확인 종료 코드 $rc — $OUT/summary.json"
exit "$rc"
