#!/usr/bin/env bash
# GPU 처리량 벤치마크 (LLD §9-1, WBS 0-1). GPU 1장, 컨테이너 포그라운드 실행(§11 규칙).
#
#   sbatch --export=ALL,BACKEND=qwen_tts slurm/bench_tts.sbatch
#   sbatch --export=ALL,BACKEND=sglang_omni slurm/bench_tts.sbatch
#
# 목록형 변수는 **공백**으로 구분한다(MODEL_SIZES="0.6B 1.7B"). Slurm --export 는 콤마를 변수 구분자로
# 파싱해 값을 자르기 때문이다(LLD §11-1 경고). 스크립트 안에서 콤마로 바꿔 CLI 에 넘긴다.
# --cap-add SYS_NICE, 오프라인 HF 캐시. 컨테이너 PID 1 = python(exec) — docker kill 신호가 닿게(C-04).
#
#SBATCH --job-name=synth-bench
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=output/bench/slurm_%j.log
set -euo pipefail

REPO="${REPO:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
BACKEND="${BACKEND:-qwen_tts}"                 # qwen_tts | sglang_omni (잡당 1개)
MODEL_SIZES="${MODEL_SIZES:-0.6B 1.7B}"
PROMPT_MODES="${PROMPT_MODES:-icl x_vector_only}"
PROCS="${PROCS:-1 2 4}"
SUB_BATCH="${SUB_BATCH:-1 4 8 16}"
CONCURRENCY="${CONCURRENCY:-8 16 32 64}"   # 최댓값 ≤ 서버 수용 한도(config max_running+max_queued) — 아래에서 검사
ATTN="${ATTN:-sdpa flash_attention_2}"
THREADS="${THREADS:-2}"
WARMUP_SEC="${WARMUP_SEC:-60}"
MEASURE_SEC="${MEASURE_SEC:-300}"
SAVE_SAMPLES="${SAVE_SAMPLES:-3}"
TEXTS="${TEXTS:-output/bench_fixture/texts.jsonl}"          # 저장소 상대경로(컨테이너 /app 기준)
SPEAKERS="${SPEAKERS:-output/bench_fixture/speakers.jsonl}"
REF_AUDIO_ROOT="${REF_AUDIO_ROOT:-/data/crawled_speech/dataset}"   # 화자 ref_audio 가 있는 곳(읽기 전용 마운트)
BENCH_IMAGE="${BENCH_IMAGE:-synth-speech-bench:0.1}"        # docker/Dockerfile.bench
SGL_IMAGE="${SGL_IMAGE:-hongccc/sglang-omni@sha256:ebe4239e29a764ee3a2806385c061c5fd438a26f01458e503d3822dcba5790df}"
SGL_SRC="${SGL_SRC:-$REPO/src/temp/sglang_trial/sglang-omni}"   # 커밋 072753f8 체크아웃(config.yaml backend_options.sglang_omni.commit 과 일치해야 한다)
HF="${HF:-/data/models/hf_cache}"
CA=/etc/ssl/certs/ca-certificates.crt
JOB="${SLURM_JOB_ID:-local}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d-%H%M%S)-$(hostname -s)-${JOB}}"
# GPU: Slurm 이 할당한 번호 → UUID(도커 --gpus 는 노드 전체 번호를 쓰므로 번호를 그대로 넘기면 남의 GPU 를 잡는다). 함수는 slurm/lib_gpu.sh.
PROJECT="$REPO"; CONFIG="config.yaml"; WORKER_IMAGE="$BENCH_IMAGE"; UIDGID="$(id -u):$(id -g)"
source "$REPO/slurm/lib_gpu.sh"
gpu_resolve || exit 2
GPU="$GPU_UUID"

csv() { echo "$*" | tr -s ' ' ','; }

IDENT="$REPO/output/bench/.ident-$JOB"
mkdir -p "$IDENT" "$REPO/output/bench"
{ echo "root:x:0:0:root:/root:/bin/bash"; getent passwd "$(id -u)" | awk -F: -v OFS=: '{$6="/tmp"; print}'; } > "$IDENT/passwd"
{ echo "root:x:0:"; getent group "$(id -g)"; } > "$IDENT/group"

COMMON=(--rm --gpus "\"device=${GPU}\"" --shm-size 32g --cap-add SYS_NICE
  -v "$IDENT/passwd:/etc/passwd:ro" -v "$IDENT/group:/etc/group:ro"
  -v "$CA:$CA:ro" -e SSL_CERT_FILE=$CA -e REQUESTS_CA_BUNDLE=$CA -e CURL_CA_BUNDLE=$CA
  -v "$HF:/hf:ro" -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1
  -v "$REF_AUDIO_ROOT:$REF_AUDIO_ROOT:ro")

names=()
_forward() { for n in "${names[@]}"; do docker kill --signal=TERM "$n" 2>/dev/null || true; done; }
_cleanup() { for n in "${names[@]}"; do docker rm -f "$n" >/dev/null 2>&1 || true; done; rm -rf "$IDENT"; }
trap _forward TERM INT
trap _cleanup EXIT

# 벤치 컨테이너(클라이언트·프로세스 내 모델). 마지막 인자들은 CLI 에 그대로 붙는다.
run_bench() {
  local name="$1"; local net="$2"; shift 2
  names+=("$name")
  docker run "${COMMON[@]}" --name "$name" ${net:+--network "$net"} --user "$(id -u):$(id -g)" \
    -e HOME=/tmp -e XDG_CACHE_HOME=/tmp/.cache -e NODE_NAME="$(hostname -s)" -v "$REPO:/app" -w /app "$BENCH_IMAGE" \
    sh -c "exec python -u -m scripts.bench_tts_throughput --config config.yaml --texts $TEXTS --speakers $SPEAKERS \
      --prompt-modes $(csv $PROMPT_MODES) --threads $(csv $THREADS) --warmup-sec $WARMUP_SEC \
      --measure-sec $MEASURE_SEC --save-samples $SAVE_SAMPLES $*" &
  wait "$!"
}

case "$BACKEND" in
  qwen_tts)
    run_bench "bench-${JOB}" "" --backends qwen_tts --model-sizes "$(csv $MODEL_SIZES)" \
      --procs "$(csv $PROCS)" --sub-batch "$(csv $SUB_BATCH)" --attn "$(csv $ATTN)" --out "output/bench/$RUN_ID"
    ;;
  sglang_omni)
    # 모델 크기마다 서버 1개를 먼저 띄우고 health 확인 후 클라이언트(동시성 C)를 같은 네트워크 네임스페이스로 붙인다.
    # SIGTERM 은 클라이언트 먼저(_forward 는 등록 역순이 아니라 전부에 보낸다 — 서버는 cleanup 에서 제거).
    # 서버 기동 인자(running/queued·cuda_graph_max_bs)·모델 id·포트는 config 단일 정본(lib.launch_env — synth_worker.sbatch 와
    # 같은 값, BM-02/04). mem_fraction_static 은 서버 기동 직전의 여유 메모리로 계산한다(server_frac — 서버 1개 기준).
    # 격자 최대 동시성이 수용 한도를 넘으면 503 을 재게 되므로 중단한다.
    for size in $MODEL_SIZES; do
      eval "$(docker run --rm --user "$(id -u):$(id -g)" -v "$REPO:/app:ro" -w /app "$BENCH_IMAGE" \
        python -m lib.launch_env --config config.yaml --model-size "$size")"
      cmax=$(echo $CONCURRENCY | tr ' ' '\n' | sort -n | tail -1)
      [ "$cmax" -le "$SSG_SERVER_CAPACITY" ] || { echo "CONCURRENCY 최대 $cmax > 서버 수용 한도 $SSG_SERVER_CAPACITY (config)"; exit 2; }
      frac="$(server_frac "$(gpu_free_mib)")" || { echo "서버 메모리 비율 계산 실패(GPU 여유 부족?)"; exit 2; }
      srv="sglang-${JOB}-${size}"
      cfg="examples/configs/qwen3_tts_$(echo "$size" | tr . _ | tr A-Z a-z).yaml"
      docker run -d "${COMMON[@]}" --name "$srv" -e SGLANG_OMNI_AUTO_CLONE=0 -e PYTHONPATH=/sglang-omni \
        -v "$SGL_SRC:/sglang-omni:ro" -w /sglang-omni "$SGL_IMAGE" \
        python3 -m sglang_omni.cli serve --model-path "$SSG_MODEL_ID" --config "$cfg" --port "$SSG_SERVER_PORT" \
        --tts_engine.engine.mem_fraction_static "$frac" \
        --tts_engine.engine.max_running_requests "$SSG_MAX_RUNNING_REQUESTS" \
        --tts_engine.engine.max_queued_requests "$SSG_MAX_QUEUED_REQUESTS" \
        --tts_engine.engine.cuda_graph_max_bs "$SSG_CUDA_GRAPH_MAX_BS" >/dev/null
      t0=$(date +%s)
      until docker exec "$srv" curl -sf "http://127.0.0.1:$SSG_SERVER_PORT/health" >/dev/null 2>&1; do
        docker inspect "$srv" >/dev/null 2>&1 || { echo "server died ($size)"; exit 1; }
        [ $(( $(date +%s) - t0 )) -gt 1500 ] && { echo "health timeout ($size)"; docker logs --tail 80 "$srv"; exit 1; }
        sleep 5
      done
      echo "server $size ready in $(( $(date +%s) - t0 ))s"
      run_bench "bench-${JOB}-${size}" "container:$srv" --backends sglang_omni --model-sizes "$size" \
        --concurrency "$(csv $CONCURRENCY)" --out "output/bench/${RUN_ID}-${size}"
      docker logs "$srv" > "$REPO/output/bench/${RUN_ID}-${size}/server.log" 2>&1 || true
      { echo "mem_fraction_static=$frac max_running_requests=$SSG_MAX_RUNNING_REQUESTS" \
             "max_queued_requests=$SSG_MAX_QUEUED_REQUESTS cuda_graph_max_bs=$SSG_CUDA_GRAPH_MAX_BS config_version=$SSG_CONFIG_VERSION"
        echo "server_503_lines=$(grep -c ' 503 ' "$REPO/output/bench/${RUN_ID}-${size}/server.log" || true)"; } \
        > "$REPO/output/bench/${RUN_ID}-${size}/server_args.txt"
      docker rm -f "$srv" >/dev/null
    done
    ;;
  *) echo "BACKEND=$BACKEND — qwen_tts | sglang_omni 만 (vllm_omni 는 2차 슬라이스)"; exit 2 ;;
esac
