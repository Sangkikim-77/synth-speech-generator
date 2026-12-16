#!/bin/bash
# 합성음 품질 평가 `scripts/qc_eval`(LLD §12-3)를 GPU Whisper 어댑터(lib.qc_whisper_gpu.WhisperGpuAdapter)로 돌린다 — GPU 1장, 단독 사용.
#
# 두 가지로 부른다(둘 다 환경변수로 준다 — `sbatch --export=ALL,KEY=VAL,… slurm/qc_eval_gpu.sbatch`):
#   (a) 이어서/새 run 만:  RUN_ID=<qc_runs.run_id>                       → `qc_eval run` 만 한다(이미 잰 발화는 건너뛴다 — 중단·재개 안전)
#   (b) plan + run:        EVAL_VERSION=<1~32자> [ARM=base|risk|confirm] → `qc_eval plan` 으로 qc_runs 행과 plan.jsonl 을 만든 뒤 이어서 `run`
# plan 옵션(있을 때만 넘긴다): ARM(기본 base) N_PER_SPEAKER(20) SEED ORDER(stale|id) BUDGET LIMIT_SPEAKERS SPEAKERS_FILE
#   위험 화자 암: RISK_SPEAKERS_FILE · RISK_FROM_RUN · RISK_MAX_PER_SPEAKER=N 또는 RISK_ALL=1(둘 다 없으면 qc_eval 이 exit 2 로 막는다 — 그대로 전파)
#   NO_EXCLUDE_MEASURED=1 · NOTE · CREATED_BY · DRY_RUN=1(세기만 하고 끝 — GPU 안 쓴다)
#   UTT_IDS_FILE=<절대경로> → plan --utt-ids-file(v1.47 — 그 파일의 utt_id(한 줄 하나 · # 주석·빈 줄 무시)만 계획한다: 재시도로 새로 합성된 발화만 재검사. EVAL_VERSION(plan)에만 · 읽기 전용 파일 마운트로 넘긴다.
#     status='synthesized'·음원 실재·같은 EVAL_VERSION 으로 안 잰 발화만 — 건수는 plan 출력의 utt_ids. 다른 표집 옵션(N_PER_SPEAKER·SEED·ORDER·BUDGET·LIMIT_SPEAKERS·SPEAKERS_FILE·RISK_*)·ARM=risk 와 함께 주면 exit 2.
#     예: sbatch --nodelist=gpu-node --export=ALL,EVAL_VERSION=w3gpu-3,ARM=confirm,UTT_IDS_FILE=/abs/retry_utts.txt slurm/qc_eval_gpu.sbatch   (ARM 기본 base — KPI 비율을 내는 암이라 지정 발화는 confirm 이 맞다)
#   THRESHOLD_VERSION=N → plan --threshold-version N(측정 임계판 — 주지 않으면 넘기지 않는다: qc_eval 기본. 이 인자가 없는 qc_eval 에 주면 plan 이 exit 2) — (v1.42)
# run 옵션: MAX_UTTS(이번 실행 상한 — 틈틈이) · CHUNK_SIZE(기본 256, BATCH_SIZE 이상이어야 묶음이 찬다) · STORE_ASR_TEXT(none|flagged|all, 기본 flagged)
# 어댑터 옵션: BATCH_SIZE(64) · THREADS(2) · IO_WORKERS(4) · MEM_GB(70, 0=상한 끔) — 속도·자원만(PERF_KEYS: 라운드를 이 값을 바꿔 이어서 돌려도 된다)
# RUN_CPUS: run 컨테이너 --cpus(기본 = Slurm 할당 SLURM_CPUS_PER_TASK, Slurm 밖이면 8). 이 클러스터는 TaskPlugin 이 없어 docker 가 유일한 CPU 상한이다 —
#           (v1.42) 종전에는 8 고정이라 `--cpus-per-task=6` 으로 제출해도 8 까지 썼다. 머리의 8 그대로 제출하면 종전과 같다.
#             DTYPE(bfloat16) · HEAD_SEC(0) · MAX_NEW_TOKENS(256) · MODEL — **측정 의미**(identity): 라운드의 첫 측정이 쌓일 때 고정되고 다르면 잇기를 거부한다
#
#   sbatch --nodelist=gpu-node --export=ALL,EVAL_VERSION=w3gpu-1,ARM=base slurm/qc_eval_gpu.sbatch
#   sbatch --nodelist=gpu-node --export=ALL,RUN_ID=12 slurm/qc_eval_gpu.sbatch                      # 재개
#
# 안전:
#  · GPU: Slurm 이 준 번호 → UUID(lib_gpu.sh gpu_resolve — 이 클러스터는 장치 격리가 없다). 그 GPU 가 쓰이고 있으면(합성 작업자·다른 job) 최대 WAIT_IDLE_SEC 기다리고, 그래도 쓰이면 시작하지 않는다(exit 6) —
#    합성 작업자와 같은 장을 공유하지 않는다.
#  · DB: 읽기는 DB_RO_ 계정(세션 READ ONLY), 쓰기는 DB_QC_ 계정(qc_* 3표만 — schema/grants_synth_qc.sql). 두 계정의 5키(10개)만 .env 에서 뽑아 job 별 0600 파일에 담아 **읽기 전용 파일 마운트**로 넘기고
#    (`qc_eval --env-file`) 끝나면 지운다. `docker --env-file`·`-e` 로 비밀을 넘기지 않는다(docker inspect 에 보이지 않게). .env 전체(관리용 root 비밀번호 포함)는 컨테이너에 마운트하지 않는다. 비밀은 출력하지 않는다.
#  · 컨테이너는 src/ 와 config.yaml 만 읽기 전용으로 본다(프로젝트 전체 마운트 없음). 음원은 읽기 전용, 쓰기는 out-dir(plan.jsonl)뿐.
#  · 네트워크: DB 접속 때문에 `--network none` 을 쓸 수 없어 기본 bridge 다. HF 는 오프라인 환경변수로 막는다(캐시 읽기 전용).
#  · 의존성: bench 이미지에는 PyMySQL·cryptography 가 없다 — `output/qc_eval/deps-py311`(dev 이미지에서 복사한 순수 site-packages 조각)을 읽기 전용으로 PYTHONPATH 에 건다. 없으면 exit 2 와 만드는 명령을 안내한다.
#
# DRY_RUN=1 은 EVAL_VERSION(plan)에만 — RUN_ID 와 함께 주면 exit 2(실제 GPU run 이 도는 조합이라 거부한다).
# 제출 전에 `mkdir -p output/qc_eval/logs`(아래 --output 디렉터리 — Slurm 은 만들지 않는다).
# 종료 코드: qc_eval 의 것을 그대로(0 정상 · 2 설정·인자 · 3 DB 불가 · 4 스키마 v8 전 · 5 받아쓰기 실패 — 라운드 failed, 같은 RUN_ID 로 다시) + 이 스크립트의 2(준비 부족) · 3(.env 키 부족/DB 호스트) · 6(GPU 안 빔 · 사용량 조회 실패) · 143(TERM).
#
#SBATCH --job-name=qc-eval-gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --signal=B:TERM@60
#SBATCH --output=slurm-%j.log

set -uo pipefail
PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"   # 시험(src/tests/test_qc_whisper_gpu.py)이 가짜 docker 로 돌릴 때만 바꾼다
IMAGE="${IMAGE:-synth-speech-bench:0.1}"
HF_CACHE="${HF_CACHE:-/data/models/hf_cache}"
SYNTH="${SYNTH:-/data/synth_speech}"             # config.yaml infra.storage_root 와 같아야 한다(--storage-root 로 명시해 넘긴다)
DEPS="${DEPS:-$PROJECT/output/qc_eval/deps-py311}"
OUT_DIR="${OUT_DIR:-$PROJECT/output/qc}"                 # plan.jsonl 이 <OUT_DIR>/<run_id>/ 에 쌓인다(run 이 같은 경로에서 읽는다)
ENV_SRC="${ENV_SRC:-$PROJECT/.env}"
WAIT_IDLE_SEC="${WAIT_IDLE_SEC:-300}"
JOB="${SLURM_JOB_ID:-manual$$}"

N_PER_SPEAKER_GIVEN="${N_PER_SPEAKER:-}"   # 줬는지 가리려고 기본값을 채우기 전에 기억한다(UTT_IDS_FILE 과는 함께 줄 수 없다)
RUN_ID="${RUN_ID:-}"; EVAL_VERSION="${EVAL_VERSION:-}"; ARM="${ARM:-base}"; N_PER_SPEAKER="${N_PER_SPEAKER:-20}"
BATCH_SIZE="${BATCH_SIZE:-64}"; CHUNK_SIZE="${CHUNK_SIZE:-256}"; THREADS="${THREADS:-2}"; IO_WORKERS="${IO_WORKERS:-4}"; MEM_GB="${MEM_GB:-70}"
DTYPE="${DTYPE:-bfloat16}"; STORE_ASR_TEXT="${STORE_ASR_TEXT:-flagged}"; DRY_RUN="${DRY_RUN:-0}"; RUN_CPUS="${RUN_CPUS:-${SLURM_CPUS_PER_TASK:-8}}"
ADAPTER="lib.qc_whisper_gpu.WhisperGpuAdapter"

cd "$PROJECT" || exit 2
# shellcheck source=slurm/lib_gpu.sh
source "$PROJECT/slurm/lib_gpu.sh"

IDENT=""; CONTAINERS=()
cleanup() {
  for c in "${CONTAINERS[@]}"; do docker rm -f "$c" >/dev/null 2>&1; done
  [ -n "$IDENT" ] && rm -rf "$IDENT"
}
trap cleanup EXIT
trap 'echo "TERM — 컨테이너 정지(라운드는 running 으로 남는다 — 같은 RUN_ID 로 다시 제출하면 이어서 한다)"; for c in "${CONTAINERS[@]}"; do docker stop -t 20 "$c" >/dev/null 2>&1; done; exit 143' TERM INT

# ---- 준비 검사(GPU 를 잡기 전에 끝낸다)
if [ -z "$RUN_ID" ] && [ -z "$EVAL_VERSION" ]; then echo "RUN_ID(이어서) 또는 EVAL_VERSION(plan+run) 중 하나가 필요하다"; exit 2; fi
if [ -n "$RUN_ID" ] && [ "$DRY_RUN" = 1 ]; then echo "DRY_RUN=1 은 plan(EVAL_VERSION)에만 쓴다 — RUN_ID 와 함께 주면 실제 GPU run 이 돈다. 거부(RUN_ID 의 현황은 qc_eval status)"; exit 2; fi
if [ -n "$RUN_ID" ] && [ -n "$EVAL_VERSION" ]; then echo "RUN_ID 와 EVAL_VERSION 은 함께 줄 수 없다(RUN_ID = 이미 만든 라운드를 잇는다)"; exit 2; fi
if [ -n "$RUN_ID" ]; then case "$RUN_ID" in *[!0-9]*) echo "RUN_ID 는 정수: $RUN_ID"; exit 2 ;; esac; fi
case "$ARM" in base|risk|confirm) ;; *) echo "ARM 은 base|risk|confirm: $ARM"; exit 2 ;; esac
if [ -n "${UTT_IDS_FILE:-}" ]; then
  [ -z "$RUN_ID" ] || { echo "UTT_IDS_FILE 은 plan(EVAL_VERSION)에만 쓴다 — RUN_ID(이어서)와 함께 줄 수 없다"; exit 2; }
  [ -z "$N_PER_SPEAKER_GIVEN" ] || { echo "UTT_IDS_FILE 은 다른 표집 옵션과 함께 줄 수 없다(N_PER_SPEAKER)"; exit 2; }
fi
case "$RUN_CPUS" in ''|*[!0-9]*|0) echo "RUN_CPUS 는 1 이상의 정수: $RUN_CPUS"; exit 2 ;; esac
docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "이 노드($(hostname -s))에 $IMAGE 가 없다 — 중단(필요: torch cu128 + transformers + soundfile + soxr)"; exit 2; }
[ -d "$DEPS/pymysql" ] && [ -d "$DEPS/cryptography" ] || {
  echo "$DEPS 에 pymysql·cryptography 가 없다 — bench 이미지에는 없다. 만들기(CPU, 네트워크 없음):"
  echo "  mkdir -p $DEPS && docker run --rm --network none --user \$(id -u):\$(id -g) --entrypoint sh -v $DEPS:/out synth-speech-dev:0.3 -c 'cd /usr/local/lib/python3.11/site-packages && cp -r pymysql PyMySQL-* cryptography cryptography-* /out/'"
  exit 2; }
[ -f "$PROJECT/config.yaml" ] && [ -d "$PROJECT/src/lib" ] || { echo "$PROJECT 에 config.yaml·src/lib 가 없다"; exit 2; }
[ -d "$SYNTH" ] && [ -d "$HF_CACHE" ] || { echo "음원 루트($SYNTH) 또는 HF 캐시($HF_CACHE)가 없다"; exit 2; }
mkdir -p "$OUT_DIR" || exit 2
EXTRA_MOUNTS=()
for var in SPEAKERS_FILE RISK_SPEAKERS_FILE UTT_IDS_FILE; do   # 파일 인자는 그 파일만 같은 경로로 읽기 전용 마운트한다
  f="${!var:-}"; [ -z "$f" ] && continue
  case "$f" in /*) ;; *) echo "$var 는 절대경로여야 한다: $f"; exit 2 ;; esac
  [ -f "$f" ] || { echo "$var 파일이 없다: $f"; exit 2; }
  EXTRA_MOUNTS+=(-v "$f:$f:ro")
done

# ---- 비밀: DB_RO_*·DB_QC_* 10키만 job 별 0600 파일로(값이 다 있는지 개수만 센다 — 값은 출력하지 않는다)
IDENT="$(mktemp -d "${TMPDIR:-/tmp}/qc-eval-$JOB.XXXXXX")" || exit 2
chmod 700 "$IDENT"
( umask 077; grep -E '^(DB_RO_|DB_QC_)(HOST|PORT|USER|PASSWORD|NAME)=' "$ENV_SRC" > "$IDENT/qc.env" || true )
n="$(grep -cE '^(DB_RO_|DB_QC_)(HOST|PORT|USER|PASSWORD|NAME)=.' "$IDENT/qc.env" || true)"
[ "$n" -eq 10 ] || { echo "$ENV_SRC 에 DB_RO_·DB_QC_ 의 HOST/PORT/USER/PASSWORD/NAME 10키가 다 있어야 한다(값 있는 키 ${n}개) — schema/grants_synth_qc.sql 로 쓰기 계정을 만든 뒤 .env 에 넣는다"; exit 3; }
chmod 400 "$IDENT/qc.env"
if grep -qE '^DB_(RO|QC)_HOST=(127\.0\.0\.1|localhost|::1)$' "$IDENT/qc.env"; then
  echo "DB_RO_HOST/DB_QC_HOST 가 loopback 이다 — 컨테이너(bridge)에서는 DB 에 닿지 않는다. 노드 간 접속 가능한 호스트 이름을 쓸 것"; exit 3
fi

# ---- 컨테이너 공통(비밀은 환경이 아니라 읽기 전용 파일 마운트)
base_docker() {  # $1 = 컨테이너 이름, 나머지 = 추가 docker 옵션. 이름을 CONTAINERS 에 넣는 것은 **호출하는 부모 셸**의 몫이다(백그라운드 `&` 로 부르면 이 함수는 서브셸에서 돌아 부모의 목록에 안 들어간다 — QG-01)
  local name="$1"; shift
  docker run --rm --init --name "$name" --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
    -e PYTHONPATH=/deps -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e TOKENIZERS_PARALLELISM=false \
    -e OMP_NUM_THREADS="$THREADS" -e MKL_NUM_THREADS="$THREADS" \
    -v "$PROJECT/src:/app/src:ro" -v "$PROJECT/config.yaml:/app/config.yaml:ro" -v "$DEPS:/deps:ro" -v "$HF_CACHE:/hf:ro" \
    -v "$SYNTH:$SYNTH:ro" -v "$OUT_DIR:$OUT_DIR" -v "$IDENT/qc.env:/secrets/qc.env:ro" ${EXTRA_MOUNTS[@]+"${EXTRA_MOUNTS[@]}"} \
    -w /app/src "$@"
}
QC=(python -u -m scripts.qc_eval --config /app/config.yaml --env-file /secrets/qc.env --read-prefix DB_RO_ --write-prefix DB_QC_ --out-dir "$OUT_DIR")

plan_args() {
  PLAN=(plan --eval-version "$EVAL_VERSION" --arm "$ARM")
  [ -n "${UTT_IDS_FILE:-}" ] && PLAN+=(--utt-ids-file "$UTT_IDS_FILE") || PLAN+=(--n-per-speaker "$N_PER_SPEAKER")   # 발화 지정이면 표집 옵션(--n-per-speaker)을 넘기지 않는다 — qc_eval 이 exit 2
  [ -n "${SEED:-}" ] && PLAN+=(--seed "$SEED")
  [ -n "${ORDER:-}" ] && PLAN+=(--order "$ORDER")
  [ -n "${BUDGET:-}" ] && PLAN+=(--budget "$BUDGET")
  [ -n "${LIMIT_SPEAKERS:-}" ] && PLAN+=(--limit-speakers "$LIMIT_SPEAKERS")
  [ -n "${SPEAKERS_FILE:-}" ] && PLAN+=(--speakers-file "$SPEAKERS_FILE")
  [ -n "${RISK_SPEAKERS_FILE:-}" ] && PLAN+=(--risk-speakers-file "$RISK_SPEAKERS_FILE")
  [ -n "${RISK_FROM_RUN:-}" ] && PLAN+=(--risk-from-run "$RISK_FROM_RUN")
  [ -n "${RISK_MAX_PER_SPEAKER:-}" ] && PLAN+=(--risk-max-per-speaker "$RISK_MAX_PER_SPEAKER")
  [ "${RISK_ALL:-0}" = 1 ] && PLAN+=(--risk-all)
  [ "${NO_EXCLUDE_MEASURED:-0}" = 1 ] && PLAN+=(--no-exclude-measured)
  [ -n "${NOTE:-}" ] && PLAN+=(--note "$NOTE")
  [ -n "${CREATED_BY:-}" ] && PLAN+=(--created-by "$CREATED_BY")
  [ -n "${THRESHOLD_VERSION:-}" ] && PLAN+=(--threshold-version "$THRESHOLD_VERSION")
  [ "$DRY_RUN" = 1 ] && PLAN+=(--dry-run)
  return 0
}

# ---- (b) plan 이 필요하면 먼저 — DRY_RUN 이면 GPU 없이 세기만 하고 끝낸다
if [ -z "$RUN_ID" ]; then
  plan_args
  echo "job=$JOB node=$(hostname -s) plan: eval_version=$EVAL_VERSION arm=$ARM dry_run=$DRY_RUN $(date +%T)"
  if [ "$DRY_RUN" = 1 ]; then
    CONTAINERS+=("qc_plan_$JOB")
    base_docker "qc_plan_$JOB" --cpus=2 --memory=8g "$IMAGE" "${QC[@]}" "${PLAN[@]}"; rc=$?
    echo "dry-run 끝 rc=$rc"; exit "$rc"
  fi
fi

# ---- GPU: 번호 → UUID, 비어 있어야 시작(작업자·다른 job 과 같은 장을 쓰지 않는다)
gpu_resolve || exit 2
t0=$(date +%s)
while :; do
  used="$(gpu_used_mib 2>/dev/null)"
  case "$used" in ''|*[!0-9]*) echo "GPU $GPU_INDEX($GPU_UUID)의 메모리 사용량을 읽지 못했다(nvidia-smi 출력: '${used}') — 빈 장인지 알 수 없으므로 시작하지 않는다(fail-closed)"; exit 6 ;; esac
  [ "$used" -le 1000 ] && break
  [ $(( $(date +%s) - t0 )) -ge "$WAIT_IDLE_SEC" ] && { echo "GPU $GPU_INDEX($GPU_UUID)가 ${used} MiB 사용 중 — ${WAIT_IDLE_SEC}s 기다렸지만 안 비었다. 시작하지 않는다"; exit 6; }
  sleep 5
done
echo "job=$JOB node=$(hostname -s) gpu=$GPU_INDEX($GPU_UUID) used=${used}MiB image=$IMAGE adapter=$ADAPTER dtype=$DTYPE batch=$BATCH_SIZE chunk=$CHUNK_SIZE cpus=$RUN_CPUS 대기 $(( $(date +%s) - t0 ))s $(date +%T)"

# ---- plan(있으면): qc_runs 에 planned 행 + plan.jsonl. stdout 의 JSON 한 줄에서 run_id 를 읽는다(로그는 stderr)
if [ -z "$RUN_ID" ]; then
  CONTAINERS+=("qc_plan_$JOB")
  base_docker "qc_plan_$JOB" --cpus=2 --memory=8g "$IMAGE" "${QC[@]}" "${PLAN[@]}" > "$IDENT/plan.json"; rc=$?
  [ "$rc" -eq 0 ] || { echo "plan 실패 rc=$rc — 라운드를 만들지 못했다(설정·DB 를 확인)"; exit "$rc"; }
  tail -n 1 "$IDENT/plan.json"
  RUN_ID="$(tail -n 1 "$IDENT/plan.json" | sed -n 's/.*"run_id": \([0-9][0-9]*\).*/\1/p')"
  [ -n "$RUN_ID" ] || { echo "plan 출력에서 run_id 를 읽지 못했다"; exit 2; }
  echo "plan 끝: RUN_ID=$RUN_ID — 이 job 이 끊기면 RUN_ID=$RUN_ID 로 다시 제출해 이어서 한다"
fi

# ---- run: 어댑터 옵션 — 성능(PERF_KEYS)과 측정 의미(identity)를 구분해 둔다
ASR_OPTS=(--asr-option "dtype=$DTYPE" --asr-option "batch_size=$BATCH_SIZE" --asr-option "threads=$THREADS" --asr-option "io_workers=$IO_WORKERS" --asr-option "mem_gb=$MEM_GB")
[ -n "${HEAD_SEC:-}" ] && ASR_OPTS+=(--asr-option "head_sec=$HEAD_SEC")
[ -n "${MAX_NEW_TOKENS:-}" ] && ASR_OPTS+=(--asr-option "max_new_tokens=$MAX_NEW_TOKENS")
[ -n "${MODEL:-}" ] && ASR_OPTS+=(--asr-option "model=$MODEL")
RUN=(run --run-id "$RUN_ID" --asr-adapter "$ADAPTER" "${ASR_OPTS[@]}" --chunk-size "$CHUNK_SIZE" --store-asr-text "$STORE_ASR_TEXT" --storage-root "$SYNTH")
[ -n "${MAX_UTTS:-}" ] && RUN+=(--max-utts "$MAX_UTTS")

echo "$(date +%T) qc_eval run RUN_ID=$RUN_ID 시작"
CONTAINERS+=("qc_run_$JOB")   # 부모 셸에서 목록에 넣은 뒤 백그라운드로 — TERM 트랩(docker stop)·EXIT 트랩(docker rm -f)이 이 이름을 본다
base_docker "qc_run_$JOB" --gpus "\"device=${GPU_UUID}\"" --cpus="$RUN_CPUS" --memory=64g --shm-size=8g "$IMAGE" "${QC[@]}" "${RUN[@]}" > "$IDENT/run.json" &
wait $!; rc=$?
[ -s "$IDENT/run.json" ] && tail -n 1 "$IDENT/run.json"
echo "$(date +%T) 끝 rc=$rc RUN_ID=$RUN_ID$([ "$rc" = 0 ] || echo ' — 같은 RUN_ID 로 다시 제출하면 이어서 한다')"
exit "$rc"
