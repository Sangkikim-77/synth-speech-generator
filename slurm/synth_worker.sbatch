#!/bin/bash
# synth-speech-generator 합성 작업자 — Slurm job 1개 = GPU 1장 = SGLang-Omni 서버 N개(기본 2) + 서버마다 작업자 PROCS 개(기본 1)
#
# 사용법 (GPU 8장 노드면 job 8개 — 이유는 아래 「8장 노드」. --export 값에 콤마 금지 — Slurm 이 콤마를 변수 구분자로 파싱한다):
#   bash slurm/submit_gpus.sh --count 8                      # 같은 노드에서 8장 쓰기(권장)
#   sbatch slurm/synth_worker.sbatch                         # 1장
#   sbatch --nodelist=gpu-node --export=ALL,PROCS=2 slurm/synth_worker.sbatch
# 정지(재제출 없음): bash slurm/graceful_stop.sh <jobid>… | --all      (job 이 도는 노드에서)
#
# 8장 노드: GPU 1장짜리 job 을 N개 제출한다(노드 1개를 --gres=gpu:8 로 통째로 잡는 job 1개가 아니다). 이유 — ① job 하나가 죽어도
#   나머지 7장은 계속 돈다(8장 job 은 서버 16개 중 하나만 죽어도 전체가 정리·재제출된다) ② 재제출·graceful_stop·시간 제한이 GPU 단위로
#   독립이다 ③ 8장 job 은 노드가 통째로 비어야 시작하지만 1장 job 은 빈 GPU 만 있으면 시작한다 ④ 이 스크립트의 GPU 지정(UUID)·
#   메모리 계산이 GPU 1장 기준이라 그대로 쓴다. 단점: job 마다 서버를 따로 띄우는 부팅 비용(서버당 ≈4분 × 2)이 8번 중복 — 병렬이라 실시간은 같다.
#
# 모델 id·크기·서버 커밋·이미지·포트·저장소 경로·서버 기동 인자(서버 수·running/queued·cuda graph·서버 메모리)는 전부 config 단일 정본에서
# 읽는다(lib.launch_env — R10 하드코딩 금지, BM-02/03/04). bench_tts.sbatch·smoke_gpu.sbatch 도 같은 모듈·같은 slurm/lib_gpu.sh 를 쓴다.
# 서버당 작업자 수 PROCS × concurrency ≤ 서버 수용 한도(running + queued)를 여기와 작업자 기동 시 둘 다 검사한다(위반 → exit 2 → 재제출 없음).
#
# 구조(함수는 slurm/lib_gpu.sh):
#   - GPU: Slurm 이 할당한 번호를 UUID 로 바꿔 도커에 넘긴다(번호를 그대로 넘기면 남의 GPU 를 잡는다).
#   - 서버 N개: 이미지 digest 고정, sglang-omni 소스 체크아웃을 커밋 검증 후 읽기 전용 마운트, HF 캐시 읽기 전용·오프라인, 시스템 CA 번들,
#     root 로 실행. **순차 기동** — 앞 서버가 health 를 통과한 뒤 다음을 띄우고, 서버마다 기동 직전 여유 메모리로 mem_fraction_static 을 계산한다.
#   - 작업자: 서버와 1:1, 서버의 네트워크 네임스페이스를 공유(--network container:…) → config 의 base_url(127.0.0.1:<port>) 그대로 접속.
#     non-root(passwd 주입), --init. 참조 음성은 DB 의 BLOB 에서 읽는다(REF_ROOT 는 ref_audio_transport=path 일 때만 쓰인다).
#   - 종료: --signal=B:TERM@300 → trap 이 작업자에 TERM 전달(그레이스풀 §7-5) → 작업자 전부 빠진 뒤 서버 정지 → stop 마커가 없고
#     충분히 오래 돌았으면(min_runtime_sec) 같은 설정으로 재제출(R9). 작업자 하나가 먼저 끝나면(서버 사망 등) 나머지에 TERM 을 보내 정리한다.
#   - 컨테이너는 포그라운드(& + wait)로 띄운다 — -d 로 띄우면 Slurm 이 job 종료로 보고 GPU 를 반납한다(자매 프로젝트 관측; 서버만 -d 이고
#     작업자가 포그라운드로 job 수명을 쥔다).
#
# 있다(추정; 장시간 FLAC 인코딩·점수 계산 포함 시의 값은 미확인 — 첫 8장 가동 때 확인). 이 값은 test_lib_gpu.py 가 고정한다.
#
#SBATCH --job-name=synth-worker
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=96G
#SBATCH --signal=B:TERM@300
#SBATCH --output=slurm-%j.log

set -euo pipefail

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"
CONFIG="${CONFIG:-config.yaml}"                         # PROJECT 기준 상대경로
WORKER_IMAGE="${WORKER_IMAGE:-synth-speech-dev:0.1}"    # 노드마다 빌드(make dev-image) 또는 레지스트리 pull 필요
SGLANG_SRC="${SGLANG_SRC:-$PROJECT/src/temp/sglang_trial/sglang-omni}"   # 고정 커밋 체크아웃(읽기 전용 마운트)
HF_CACHE="${HF_CACHE:-/data/models/hf_cache}"
REF_ROOT="${REF_ROOT:-$PROJECT/output/speaker_refs}"    # ref_audio_transport=path 일 때만 쓰인다(기본 base64 는 DB BLOB). 같은 절대경로로 읽기 전용 마운트
CA="${CA:-/etc/ssl/certs/ca-certificates.crt}"
HEALTH_TIMEOUT_SEC="${HEALTH_TIMEOUT_SEC:-1500}"
SUBMIT_SCRIPT="${SUBMIT_SCRIPT:-$PROJECT/slurm/synth_worker.sbatch}"
JOB="${SLURM_JOB_ID:-manual$$}"
UIDGID="$(id -u):$(id -g)"
START=$(date +%s)
cd "$PROJECT"
# shellcheck source=slurm/lib_gpu.sh
source "$PROJECT/slurm/lib_gpu.sh"

docker image inspect "$WORKER_IMAGE" >/dev/null 2>&1 || { echo "작업자 이미지 $WORKER_IMAGE 가 이 노드에 없다 — make dev-image 후 재제출"; exit 2; }
gpu_resolve || exit 2
load_launch_env || exit 2                                # SSG_* + THREAD_ENV
PROCS="${PROCS:-$SSG_PROCS_PER_SERVER}"                  # 서버 1개당 작업자 수
check_checkout || exit 2
LOGDIR="$SSG_STORAGE_ROOT/_slurm_logs"; IDENT="$LOGDIR/ident-$JOB"
mkdir -p "$LOGDIR" "$SSG_STOP_MARKER_DIR"
make_ident
make_worker_env || exit $?
echo "job=$JOB node=$(hostname -s) gpu=$GPU_INDEX($GPU_UUID) servers=$SSG_SERVERS_PER_GPU procs/server=$PROCS concurrency=$SSG_CONCURRENCY" \
     "model=$SSG_MODEL_ID commit=$SSG_SERVER_COMMIT static=${SSG_SERVER_STATIC_GB}GiB running=$SSG_MAX_RUNNING_REQUESTS" \
     "queued=$SSG_MAX_QUEUED_REQUESTS cuda_graph_max_bs=$SSG_CUDA_GRAPH_MAX_BS config_version=$SSG_CONFIG_VERSION"
[ $(( PROCS * SSG_CONCURRENCY )) -le "$SSG_SERVER_CAPACITY" ] || {
  echo "서버당 PROCS($PROCS) x concurrency($SSG_CONCURRENCY) > 서버 수용 한도 $SSG_SERVER_CAPACITY — 중단"; exit 2; }
gpu_require_idle || exit $?

trap forward_term TERM INT
trap 'cleanup_containers; rm -rf "$IDENT"' EXIT

start_servers || exit $?        # 순차 기동(서버마다 health 통과 후 다음), 5 = 서버 기동 실패, 130 = 기동 중 정지 요청
start_workers "$PROCS"
supervise_workers
echo "작업자 종료 코드: ${WORKER_CODES[*]}"
stop_servers

# ---- 재제출 판단(R9): stop 마커 없음 ∧ 충분히 오래 돌았음 ∧ 설정 오류(2) 없음
RUN=$(( $(date +%s) - START ))
if [ -e "$SSG_STOP_MARKER_DIR/$JOB" ]; then
  echo "stop 마커 있음 — 재제출하지 않음"
elif [ "$RUN" -lt "$SSG_MIN_RUNTIME_SEC" ]; then
  echo "실행 ${RUN}s < min_runtime ${SSG_MIN_RUNTIME_SEC}s — 크래시 루프 방지로 재제출하지 않음"
elif printf '%s\n' "${WORKER_CODES[@]}" | grep -qx 2; then
  echo "설정/모델 로드 실패(2) — 재제출하지 않음"
else
  echo "재제출: $SUBMIT_SCRIPT"
  sbatch --export=ALL ${RESUBMIT_ARGS:-} "$SUBMIT_SCRIPT"
fi
