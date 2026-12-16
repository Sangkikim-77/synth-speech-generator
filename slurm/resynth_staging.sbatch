#!/bin/bash
# 이상 발화 별도 폴더 재합성 + 재검사(staging) — `src/scripts/resynth_staging.py` 의 synth → asr → measure 를 **샤드 하나**에 대해 GPU 1장에서 차례로 돈다.
# 설계: output/qc_cycle/design.md §4-5. 원본(audio/)·DB 행·qc_samples 는 건드리지 않는다.
#
# 사전 단계(이 파일이 하지 않는다 — CPU, 한 번만): plan 이 <root>/_resynth_staging/<날짜>/<run_tag>/plan.jsonl 을 만든다.
#   python -m scripts.resynth_staging plan --candidates .../candidates.tsv --run-tag T --exclude-speakers LEAK.txt --env-file ENV [--limit 300] --confirm
#   plan.jsonl 이 없으면 이 job 은 exit 2 로 끝난다.
#
# 병렬 샤딩: **GPU 1장 = job 1개 = 샤드 1개 = 합성 서버 1개 + 합성 프로세스 1개**. 같은 노드에 job 을 N 개 내고 각각 SHARD=i/N (i 는 0부터) 을 준다 —
#   sbatch --nodelist=gpu-node --export=ALL,RUN_DIR=<절대경로>,SHARD=0/3,CONFIRM=1 slurm/resynth_staging.sbatch   (i=0,1,2 로 3개)
#   샤드는 화자 단위로 겹치지 않고, 장부 파일도 샤드별(synth.s0of3.jsonl …)이라 동시에 써도 서로 건드리지 않는다. N 은 남이 쓰는 GPU 를 빼고 정한다(job 이 빈 GPU 가 날 때까지 PENDING).
#   서버는 GPU 당 1개로 줄인다(합성 서버는 서버마다 네트워크 네임스페이스를 따로 써서 한 프로세스가 서버 하나에만 닿는다 — 서버 2개는 합성 프로세스 2개가 필요하다. 처리량은 서버 2개보다 낮다(추정)).
#   모든 샤드가 끝난 뒤: python -m scripts.resynth_staging report --run-dir <같은 경로> --confirm   (샤드 장부를 합치고 원본 크기를 감사한다)
#
# 환경변수: RUN_DIR(필수 · 절대경로) SHARD(기본 0/1) ATTEMPT(기본 1 · 2 = 재시도 대상만 · 3..9 = $RUN_DIR/targets.a<N>.txt 의 id 만 — 이미 시도 1·2 를 쓴 대상의 후속 재시도) MAX_UTTS(이번 실행 상한) CONFIRM(1 이어야 실제로 합성한다 — 아니면 dry-run: 세기만, GPU·서버·쓰기 없음)
#   ASR_BATCH_SIZE(64) · ASR_THREADS(2) · ASR_IO_WORKERS(4) · ASR_MEM_GB(70)
#
# 안전:
#  · 저장소 루트는 모든 컨테이너에 읽기 전용(:ro)으로 넘기고, 쓰기는 <root>/_resynth_staging 하나만 쓰기 가능으로 겹쳐 마운트한다(부모 읽기 전용 위의 자식 쓰기 마운트).
#    GPU·서버를 띄우기 전에 마운트 시험(probe_mounts)을 하고 **하나라도 어긋나면 종료 2**(저장소 루트에 쓰기가 되거나 · 쓰기 거부 사유가 「읽기 전용」이 아니거나 · staging 에 못 쓰면). 시험 파일은 남기지 않는다.
#  · 프로젝트 폴더는 통째로 마운트하지 않는다 — src/ 와 config 파일만 읽기 전용으로 넘긴다(.env 가 컨테이너에 보이지 않는다. qc_eval_gpu.sbatch 와 같은 방식).
#  · DB 는 DB_RO_ 5키만 — .env 에서 그 5키만 골라 job 별 0600 파일에 담아 읽기 전용 파일 마운트로 넘긴다(docker --env-file·-e 로 값을 넘기지 않아 docker inspect 에도 안 보인다). 쓰기 계정·root·웹훅 키는 컨테이너에 없다. 비밀은 출력하지 않는다.
#  · 실행 시간 상한을 두지 않고, 끝나도 자동 재제출하지 않는다(끊기면 같은 RUN_DIR·SHARD 로 다시 제출하면 장부가 이어받는다).
#
# 종료 코드: 0 정상 · 2 준비 부족(RUN_DIR·plan·이미지·마운트 시험 실패) · 3 .env 키 부족 · 5/6 단계 실패(합성 연속 실패 5 · GPU 안 빔 6) · 143 TERM.
#
#SBATCH --job-name=resynth-staging
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=96G
#SBATCH --signal=B:TERM@120
#SBATCH --output=slurm-%j.log

set -uo pipefail

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"
CONFIG="${CONFIG:-config.yaml}"                         # PROJECT 기준 상대경로
WORKER_IMAGE="${WORKER_IMAGE:-synth-speech-dev:0.1}"    # 합성·판정(pymysql 있음)
ASR_IMAGE="${ASR_IMAGE:-synth-speech-bench:0.1}"        # Whisper(torch cu128 + transformers — pymysql 없음)
SGLANG_SRC="${SGLANG_SRC:-$PROJECT/src/temp/sglang_trial/sglang-omni}"
HF_CACHE="${HF_CACHE:-/data/models/hf_cache}"
REF_ROOT="${REF_ROOT:-$PROJECT/output/speaker_refs}"
CA="${CA:-/etc/ssl/certs/ca-certificates.crt}"
SYNTH="${SYNTH:-/data/synth_speech}"            # config.yaml infra.storage_root 와 같아야 한다(아래에서 대조)
ENV_SRC="${ENV_SRC:-$PROJECT/.env}"
HEALTH_TIMEOUT_SEC="${HEALTH_TIMEOUT_SEC:-1500}"
WAIT_IDLE_SEC="${WAIT_IDLE_SEC:-300}"
JOB="${SLURM_JOB_ID:-manual$$}"
UIDGID="$(id -u):$(id -g)"
RUN_DIR="${RUN_DIR:-}"; SHARD="${SHARD:-0/1}"; ATTEMPT="${ATTEMPT:-1}"; MAX_UTTS="${MAX_UTTS:-}"; CONFIRM="${CONFIRM:-0}"
ASR_BATCH_SIZE="${ASR_BATCH_SIZE:-64}"; ASR_THREADS="${ASR_THREADS:-2}"; ASR_IO_WORKERS="${ASR_IO_WORKERS:-4}"; ASR_MEM_GB="${ASR_MEM_GB:-70}"
STAGING="$SYNTH/_resynth_staging"

cd "$PROJECT" || exit 2
# shellcheck source=slurm/lib_gpu.sh
source "$PROJECT/slurm/lib_gpu.sh"

# lib_gpu.sh 의 _py(config 해석 컨테이너)는 $PROJECT 전체를 마운트해 .env 가 보인다 — 같은 이름으로 다시 정의해 src 와 config 만 읽기 전용으로 넘기고 네트워크도 끊는다.
_py() { docker run --rm --network none --user "$UIDGID" -v "$PROJECT/src:/app/src:ro" -v "$PROJECT/$CONFIG:/app/$CONFIG:ro" -w /app/src "$WORKER_IMAGE" \
  python -m lib.launch_env --config "/app/$CONFIG" "$@"; }

IDENT=""; CONTAINERS=()
cleanup() {
  for c in "${CONTAINERS[@]}"; do docker rm -f "$c" >/dev/null 2>&1; done
  cleanup_containers
  [ -n "$IDENT" ] && rm -rf "$IDENT"
}
trap cleanup EXIT
trap 'forward_term; echo "TERM — 남은 단계는 하지 않는다(같은 RUN_DIR·SHARD 로 다시 제출하면 이어서 한다)"' TERM INT

# ---- 준비 검사(GPU 를 잡기 전에 끝낸다)
[ -n "$RUN_DIR" ] || { echo "RUN_DIR(plan 이 만든 절대경로)가 필요하다"; exit 2; }
case "$RUN_DIR" in "$STAGING"/*) ;; *) echo "RUN_DIR 은 $STAGING/ 하위여야 한다: $RUN_DIR"; exit 2 ;; esac
case "$RUN_DIR" in *..*) echo "RUN_DIR 에 .. 금지: $RUN_DIR"; exit 2 ;; esac
[ -f "$RUN_DIR/plan.jsonl" ] || { echo "plan.jsonl 이 없다 — 먼저 plan --confirm (CPU) 을 돌릴 것: $RUN_DIR"; exit 2; }
printf '%s' "$SHARD" | grep -qE '^[0-9]+/[0-9]+$' || { echo "SHARD 는 i/N(i 는 0부터): $SHARD"; exit 2; }
[ "$((10#${SHARD%/*}))" -lt "$((10#${SHARD#*/}))" ] || { echo "SHARD 는 0 ≤ i < N: $SHARD"; exit 2; }
case "$ATTEMPT" in 1|2) ;; 3|4|5|6|7|8|9) [ -s "$RUN_DIR/targets.a$ATTEMPT.txt" ] || { echo "ATTEMPT $ATTEMPT 는 대상 목록 $RUN_DIR/targets.a$ATTEMPT.txt 가 있어야 한다"; exit 2; } ;; *) echo "ATTEMPT 는 1..9: $ATTEMPT"; exit 2 ;; esac
TARGETS_ARGS=(); [ -s "$RUN_DIR/targets.a$ATTEMPT.txt" ] && TARGETS_ARGS=(--targets-file "$RUN_DIR/targets.a$ATTEMPT.txt")   # 후속 재시도(시도 3..): plan 중 이 id 만. 시도 1·2 도 파일이 있으면 따른다
[ -z "$MAX_UTTS" ] || case "$MAX_UTTS" in *[!0-9]*|0) echo "MAX_UTTS 는 양의 정수: $MAX_UTTS"; exit 2 ;; esac
docker image inspect "$WORKER_IMAGE" >/dev/null 2>&1 || { echo "이 노드($(hostname -s))에 $WORKER_IMAGE 가 없다 — 중단"; exit 2; }
[ -d "$SYNTH" ] || { echo "저장소 루트($SYNTH)가 없다"; exit 2; }
# docker -v 가 없는 폴더를 root 소유로 만들지 않게 사용자 권한으로 먼저 만든다
mkdir -p "$STAGING" "$RUN_DIR" || exit 2

# ---- 컨테이너 공통 마운트: 코드(src)·config 읽기 전용 + 저장소 루트 읽기 전용 + staging 만 쓰기(자식 마운트). 프로젝트 폴더 전체·.env 는 넘기지 않는다
mounts() {
  printf '%s\n' -v "$PROJECT/src:/app/src:ro" -v "$PROJECT/$CONFIG:/app/$CONFIG:ro" -v "$SYNTH:$SYNTH:ro" -v "$STAGING:$STAGING"
}
CMD_BASE=(--root "$SYNTH" --run-dir "$RUN_DIR" --shard "$SHARD")

# ---- dry-run(기본): GPU·서버 없이 세기만 한다
if [ "$CONFIRM" != 1 ]; then
  echo "dry-run(CONFIRM=1 이 아니다) — 세기만 하고 끝낸다: shard=$SHARD attempt=$ATTEMPT"
  for stage in synth asr measure; do
    extra=(); [ "$stage" = synth ] && extra=(--attempt "$ATTEMPT" ${TARGETS_ARGS[@]+"${TARGETS_ARGS[@]}"})
    docker run --rm --network none --user "$UIDGID" -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 $(mounts) -w /app/src "$WORKER_IMAGE" \
      python -u -m scripts.resynth_staging "$stage" "${CMD_BASE[@]}" ${extra[@]+"${extra[@]}"} || exit $?
  done
  exit 0
fi

docker image inspect "$ASR_IMAGE" >/dev/null 2>&1 || { echo "이 노드($(hostname -s))에 $ASR_IMAGE 가 없다 — 중단"; exit 2; }

# ---- 마운트 시험(fail-closed): GPU·서버·비밀을 만지기 전에 한다. 저장소 루트 **바로 아래**에 쓰려 한다(원본 폴더가 아니다 — 마운트가 안 먹어도 원본 폴더에 파일이 생기지 않는다).
#   루트 쓰기가 되면(= :ro 가 안 먹음) 시험 파일을 지우고 실패 · 쓰기가 거부돼도 사유가 「Read-only file system」이 아니면(권한 거부 등 — 읽기 전용임을 확인 못 함) 실패 · staging 에 못 쓰면 실패.
probe_mounts() {
  docker run --rm --network none --user "$UIDGID" $(mounts) "$WORKER_IMAGE" sh -c "
    err=\$(touch '$SYNTH/.resynth_ro_probe' 2>&1) && { rm -f '$SYNTH/.resynth_ro_probe'; echo 'PROBE FAIL: 저장소 루트에 쓰기가 됐다(읽기 전용 마운트 안 먹음)'; exit 10; }
    case \"\$err\" in *'Read-only file system'*) echo 'PROBE OK: 저장소 루트 쓰기 거부(읽기 전용)' ;; *) echo 'PROBE FAIL: 쓰기 거부 사유가 읽기 전용이 아니다 — 확인 불가'; exit 11 ;; esac
    touch '$RUN_DIR/.write_probe' || { echo 'PROBE FAIL: staging 에 쓸 수 없다'; exit 12; }
    rm -f '$RUN_DIR/.write_probe' || { echo 'PROBE FAIL: staging 시험 파일을 지울 수 없다'; exit 13; }
    echo 'PROBE OK: staging 쓰기 가능'"
}
probe_mounts; prc=$?
if [ -e "$SYNTH/.resynth_ro_probe" ]; then rm -f "$SYNTH/.resynth_ro_probe"; echo "저장소 루트에 시험 파일이 남아 지웠다 — 마운트 시험 실패"; exit 2; fi
[ "$prc" -eq 0 ] || { echo "마운트 시험 실패(rc=$prc) — 합성을 시작하지 않는다"; exit 2; }

# ---- 비밀: DB_RO_ 5키만 job 별 0600 파일로(개수만 센다 — 값은 출력하지 않는다)
IDENT="$(mktemp -d "${TMPDIR:-/tmp}/resynth-$JOB.XXXXXX")" || exit 2
chmod 700 "$IDENT"
( umask 077; grep -E '^DB_RO_(HOST|PORT|USER|PASSWORD|NAME)=' "$ENV_SRC" > "$IDENT/ro.env" || true )
n="$(grep -cE '^DB_RO_(HOST|PORT|USER|PASSWORD|NAME)=.' "$IDENT/ro.env" || true)"
[ "$n" -eq 5 ] || { echo "$ENV_SRC 에 DB_RO_ 의 HOST/PORT/USER/PASSWORD/NAME 5키가 다 있어야 한다(값 있는 키 ${n}개)"; exit 3; }
chmod 400 "$IDENT/ro.env"
if grep -qE '^DB_RO_HOST=(127\.0\.0\.1|localhost|::1)$' "$IDENT/ro.env"; then
  echo "DB_RO_HOST 가 loopback 이다 — 컨테이너에서는 DB 에 닿지 않는다"; exit 3
fi

# ---- GPU·서버 설정
gpu_resolve || exit 2
load_launch_env || exit 2
[ "$SSG_STORAGE_ROOT" = "$SYNTH" ] || { echo "config storage_root($SSG_STORAGE_ROOT) != SYNTH($SYNTH) — 중단"; exit 2; }
SSG_SERVERS_PER_GPU=1                                   # 합성 프로세스 1개 = 서버 1개(머리말 참고)
check_checkout || exit 2
LOGDIR="$SYNTH/_slurm_logs"; mkdir -p "$LOGDIR"
make_ident
[ "$SSG_CONCURRENCY" -le "$SSG_SERVER_CAPACITY" ] || { echo "concurrency($SSG_CONCURRENCY) > 서버 수용 한도 $SSG_SERVER_CAPACITY — 중단"; exit 2; }
gpu_require_idle || exit $?
echo "job=$JOB node=$(hostname -s) gpu=$GPU_INDEX($GPU_UUID) shard=$SHARD attempt=$ATTEMPT servers=1 concurrency=$SSG_CONCURRENCY config_version=$SSG_CONFIG_VERSION $(date +%T)"

rc_all=0
note_rc() { [ "$1" -gt "$rc_all" ] && rc_all="$1"; return 0; }

# ---- 1) synth: 서버 1개 기동 → 합성 프로세스(서버의 네트워크 네임스페이스 공유) → 서버 정지
start_servers || exit $?
NAME="resynth-$JOB"; WORKERS+=("$NAME"); CONTAINERS+=("$NAME")
SYNTH_EXTRA=(); [ -n "$MAX_UTTS" ] && SYNTH_EXTRA+=(--max-utts "$MAX_UTTS")
docker run --rm --init --name "$NAME" --network "container:synth-sglang-$JOB-1" --user "$UIDGID" \
  "${THREAD_ENV[@]}" -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e NODE_NAME="$(hostname -s)" -e SLURM_JOB_ID="$JOB" -e CUDA_VISIBLE_DEVICES="$GPU_INDEX" \
  -v "$IDENT/passwd:/etc/passwd:ro" -v "$IDENT/group:/etc/group:ro" -v "$REF_ROOT:$REF_ROOT:ro" -v "$IDENT/ro.env:/secrets/ro.env:ro" \
  -v "$CA:$CA:ro" -e SSL_CERT_FILE="$CA" -e REQUESTS_CA_BUNDLE="$CA" $(mounts) -w /app/src "$WORKER_IMAGE" \
  python -u -m scripts.resynth_staging synth "${CMD_BASE[@]}" --attempt "$ATTEMPT" ${TARGETS_ARGS[@]+"${TARGETS_ARGS[@]}"} --config "/app/$CONFIG" --env-file /secrets/ro.env \
    ${SYNTH_EXTRA[@]+"${SYNTH_EXTRA[@]}"} --confirm &
wait $!; rc=$?; echo "$(date +%T) synth rc=$rc"; note_rc "$rc"
stop_servers
[ "$STOPPING" -eq 1 ] && exit 143

# ---- 2) asr: 서버가 내려가 GPU 가 비기를 기다린 뒤 Whisper(원본 대조군 포함 · DB 없음)
t0=$(date +%s)
while :; do
  used="$(gpu_used_mib 2>/dev/null)"
  case "$used" in ''|*[!0-9]*) echo "GPU 사용량을 읽지 못했다('${used}') — asr 을 시작하지 않는다(fail-closed)"; note_rc 6; used=-1; break ;; esac
  [ "$used" -le 1000 ] && break
  [ $(( $(date +%s) - t0 )) -ge "$WAIT_IDLE_SEC" ] && { echo "GPU 가 ${used} MiB 사용 중 — ${WAIT_IDLE_SEC}s 기다렸지만 안 비었다. asr 을 시작하지 않는다"; note_rc 6; used=-1; break; }
  sleep 5
done
if [ "$used" -ge 0 ]; then
  ANAME="resynth-asr-$JOB"; WORKERS+=("$ANAME"); CONTAINERS+=("$ANAME")
  docker run --rm --init --name "$ANAME" --gpus "\"device=${GPU_UUID}\"" --shm-size=8g --cpus="${SLURM_CPUS_PER_TASK:-6}" --memory=64g --user "$UIDGID" \
    -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e TOKENIZERS_PARALLELISM=false \
    -e OMP_NUM_THREADS="$ASR_THREADS" -e MKL_NUM_THREADS="$ASR_THREADS" -v "$HF_CACHE:/hf:ro" $(mounts) -w /app/src "$ASR_IMAGE" \
    python -u -m scripts.resynth_staging asr "${CMD_BASE[@]}" --asr-option dtype=bfloat16 --asr-option "batch_size=$ASR_BATCH_SIZE" \
      --asr-option "threads=$ASR_THREADS" --asr-option "io_workers=$ASR_IO_WORKERS" --asr-option "mem_gb=$ASR_MEM_GB" --confirm &
  wait $!; rc=$?; echo "$(date +%T) asr rc=$rc"; note_rc "$rc"
fi
[ "$STOPPING" -eq 1 ] && exit 143

# ---- 3) measure: CPU · DB 없음(네트워크 없음)
MNAME="resynth-measure-$JOB"; CONTAINERS+=("$MNAME")
docker run --rm --init --name "$MNAME" --network none --user "$UIDGID" -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 $(mounts) -w /app/src "$WORKER_IMAGE" \
  python -u -m scripts.resynth_staging measure "${CMD_BASE[@]}" --confirm
rc=$?; echo "$(date +%T) measure rc=$rc"; note_rc "$rc"
echo "끝 rc=$rc_all (자동 재제출 없음) — 모든 샤드가 끝나면 report 를 돌릴 것"
exit "$rc_all"
