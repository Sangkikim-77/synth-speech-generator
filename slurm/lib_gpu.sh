# shellcheck shell=bash
# GPU 1장에 SGLang-Omni 서버 N개 + 서버마다 작업자 1개를 띄우는 공용 함수 — synth_worker.sbatch(생산)·smoke_gpu.sbatch(시험)·
# bench_tts.sbatch(벤치)가 `source` 한다. 직접 실행하지 않는다.
#
# 호출자가 정해 두어야 하는 변수:
#   PROJECT CONFIG(PROJECT 기준 상대경로) WORKER_IMAGE SGLANG_SRC HF_CACHE REF_ROOT CA JOB IDENT UIDGID LOGDIR
#   HEALTH_TIMEOUT_SEC  (선택) SRV_NET=서버가 붙을 docker 네트워크(시험: 일회성 MySQL 과 같은 네트워크), WORKER_ENV_REL=작업자 env 파일
#   (PROJECT 기준 상대경로, 기본 .env)
# load_launch_env 가 SSG_* 를, gpu_resolve 가 GPU_UUID·GPU_INDEX 를 채운다. 서버 이름은 synth-sglang-<JOB>-<k>,
# 작업자 이름은 synth-<JOB>-<n> (graceful_stop.sh 가 이 이름으로 찾는다).

SERVERS=(); WORKERS=(); PIDS=(); WORKER_CODES=(); STOPPING=0

# ---- GPU 지정 -------------------------------------------------------------------------------------------------
# Slurm 이 준 번호를 그대로 docker 에 넘기면 안 된다: 이 클러스터는 TaskPlugin 이 없어 장치가 격리되지 않고(nvidia-smi 가 8장을
# 다 본다), 도커의 --gpus device=<번호> 는 노드 전체 번호다. 그래서 Slurm 이 할당한 번호 → UUID 로 바꿔 UUID 로 넘긴다.
# 우선순위: SLURM_JOB_GPUS(할당된 전역 번호) → CUDA_VISIBLE_DEVICES. 둘 다 번호면 첫 번째, UUID 면 그대로.
gpu_resolve() {
  local ref="${SLURM_JOB_GPUS:-${CUDA_VISIBLE_DEVICES:-}}"
  ref="${ref%%,*}"
  [ -n "$ref" ] || { echo "GPU 번호 없음 — Slurm 이 GPU 를 배정하지 않았다(--gres=gpu:1)"; return 2; }
  case "$ref" in
    GPU-*|MIG-*)
      GPU_UUID="$ref"
      GPU_INDEX="$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', *' -v u="$ref" '$2==u{print $1}')" ;;
    *[!0-9]*) echo "알 수 없는 GPU 지정: $ref"; return 2 ;;
    *)
      GPU_INDEX="$ref"
      GPU_UUID="$(nvidia-smi -i "$ref" --query-gpu=uuid --format=csv,noheader | tr -d ' ')" ;;
  esac
  [ -n "$GPU_UUID" ] && [ -n "$GPU_INDEX" ] || { echo "GPU 번호/UUID 해석 실패: $ref"; return 2; }
}
gpu_free_mib() { nvidia-smi -i "$GPU_UUID" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' '; }
gpu_used_mib() { nvidia-smi -i "$GPU_UUID" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '; }

# 고른 GPU 가 이미 쓰이고 있으면(남이 Slurm 밖에서 쓰거나 번호를 잘못 골랐다) 메모리 계산이 틀리므로 시작하지 않는다.
gpu_require_idle() {  # $1 = 허용 사용량 MiB(기본 2048). ALLOW_BUSY_GPU=1 이면 경고만
  local used; used="$(gpu_used_mib)"
  if [ "$used" -gt "${1:-2048}" ]; then
    echo "GPU $GPU_INDEX($GPU_UUID)가 이미 ${used} MiB 사용 중 — 단독 할당이 아니거나 번호를 잘못 골랐다"
    [ "${ALLOW_BUSY_GPU:-0}" = 1 ] && { echo "ALLOW_BUSY_GPU=1 — 계속"; return 0; }
    return 6
  fi
}

# ---- config 해석 ----------------------------------------------------------------------------------------------
_py() { docker run --rm --user "$UIDGID" -v "$PROJECT:/app:ro" -w /app "$WORKER_IMAGE" python -m lib.launch_env --config "/app/$CONFIG" "$@"; }

load_launch_env() {  # SSG_* 변수를 채운다. 설정 오류면 2
  local out; out="$(_py)" || { echo "launch_env 실패(설정 오류)"; return 2; }
  eval "$out"
  [ "$SSG_BACKEND" = "sglang_omni" ] || { echo "config tts.adapter 가 sglang_omni 가 아니다($SSG_BACKEND) — 중단"; return 2; }
  [ -n "$SSG_SERVER_IMAGE" ] && [ -n "$SSG_SERVER_COMMIT" ] || { echo "backend_options.sglang_omni.image/commit 필요"; return 2; }
  THREAD_ENV=(-e "OMP_NUM_THREADS=$SSG_OMP_THREADS" -e "MKL_NUM_THREADS=$SSG_OMP_THREADS"
              -e "NUMEXPR_NUM_THREADS=$SSG_OMP_THREADS" -e "OPENBLAS_NUM_THREADS=$SSG_OMP_THREADS"
              -e TOKENIZERS_PARALLELISM=false -e TORCHINDUCTOR_COMPILE_THREADS=1)
}

server_frac() {  # $1 = 지금 GPU 여유 MiB → 이 서버의 mem_fraction_static 을 stdout 으로. 실패 시 2
  local out; out="$(_py --free-mib "$1")" || return 2
  eval "$out"; echo "$SSG_SERVER_FRAC"
}

check_checkout() {  # sglang-omni 소스가 config 의 고정 커밋인가
  local got; got="$(git -C "$SGLANG_SRC" rev-parse HEAD 2>/dev/null || echo none)"
  [ "$got" = "$SSG_SERVER_COMMIT" ] || { echo "sglang-omni 체크아웃 커밋 불일치: $got != $SSG_SERVER_COMMIT"; return 2; }
}

# 작업자 컨테이너에는 DB 접속 5키(<db.env_prefix>HOST/PORT/USER/PASSWORD/NAME)와 HF_HOME 만 넘긴다. .env 에는 관리용 root 비밀번호·
# 읽기 전용 계정·시험 키도 있는데, 공유 GPU 노드의 컨테이너 환경(docker inspect)에 그것들이 노출될 이유가 없다.
make_worker_env() {  # → $IDENT/worker.env (0600). 5키가 다 없으면 3
  local env_rel="${WORKER_ENV_REL:-.env}" pre="$SSG_DB_ENV_PREFIX" n
  mkdir -p "$IDENT"
  ( umask 077; grep -E "^(${pre}(HOST|PORT|USER|PASSWORD|NAME)|HF_HOME)=" "$PROJECT/$env_rel" > "$IDENT/worker.env" || true )
  n="$(grep -cE "^${pre}(HOST|PORT|USER|PASSWORD|NAME)=." "$IDENT/worker.env" || true)"
  [ "$n" -eq 5 ] || { rm -f "$IDENT/worker.env"; echo "$env_rel 에 ${pre}HOST/PORT/USER/PASSWORD/NAME 5키가 다 있어야 한다(찾은 값 있는 키 ${n}개)"; return 3; }
}

make_ident() {  # 작업자(non-root)용 passwd/group
  mkdir -p "$IDENT"
  { echo "root:x:0:0:root:/root:/bin/bash"; getent passwd "$(id -u)" | awk -F: -v OFS=: '{$6="/tmp"; print}'; } > "$IDENT/passwd"
  { echo "root:x:0:"; getent group "$(id -g)"; } > "$IDENT/group"
}

# ---- 서버 ----------------------------------------------------------------------------------------------------
# 서버는 **순차 기동**: 앞 서버가 health 를 통과한 뒤 다음 서버를 띄우고, 비율은 그 순간의 여유 메모리로 계산한다.
# (sglang 의 비율은 기동 시점 여유 메모리 대비 — 둘째 서버는 첫 서버가 메모리를 잡은 뒤의 여유 기준이라 비율이 더 크다.)
start_server() {  # $1 = k (1부터). 성공 시 SERVERS 에 추가
  local k="$1" name="synth-sglang-$JOB-$1" free frac size_tag cfg
  free="$(gpu_free_mib)"
  frac="$(server_frac "$free")" || { echo "서버 $k: 메모리 비율 계산 실패(여유 ${free} MiB)"; return 2; }
  size_tag="$(echo "$SSG_MODEL_SIZE" | tr . _ | tr 'A-Z' 'a-z')"
  cfg="examples/configs/qwen3_tts_${size_tag}.yaml"
  echo "서버 $k 기동: gpu=$GPU_INDEX($GPU_UUID) 여유=${free}MiB mem_fraction_static=$frac static=${SSG_SERVER_STATIC_GB}GiB" \
       "running=$SSG_MAX_RUNNING_REQUESTS queued=$SSG_MAX_QUEUED_REQUESTS cuda_graph_max_bs=$SSG_CUDA_GRAPH_MAX_BS"
  # root 로 실행한다: 이미지가 flashinfer JIT 캐시를 /root 에 둔다(공유 저장소에 쓰지 않는다). 소스·HF 캐시는 읽기 전용.
  docker run -d --rm --name "$name" ${SRV_NET:+--network "$SRV_NET"} --gpus "\"device=${GPU_UUID}\"" --shm-size 32g \
    "${THREAD_ENV[@]}" -e SGLANG_OMNI_AUTO_CLONE=0 -e PYTHONPATH=/sglang-omni \
    -v "$SGLANG_SRC:/sglang-omni:ro" -v "$HF_CACHE:/hf:ro" -v "$REF_ROOT:$REF_ROOT:ro" \
    -v "$CA:$CA:ro" -e SSL_CERT_FILE="$CA" -e REQUESTS_CA_BUNDLE="$CA" -e CURL_CA_BUNDLE="$CA" \
    -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
    -w /sglang-omni "$SSG_SERVER_IMAGE" \
    python3 -m sglang_omni.cli serve --model-path "$SSG_MODEL_ID" --config "$cfg" --port "$SSG_SERVER_PORT" \
    --tts_engine.engine.mem_fraction_static "$frac" \
    --tts_engine.engine.max_running_requests "$SSG_MAX_RUNNING_REQUESTS" \
    --tts_engine.engine.max_queued_requests "$SSG_MAX_QUEUED_REQUESTS" \
    --tts_engine.engine.cuda_graph_max_bs "$SSG_CUDA_GRAPH_MAX_BS" >/dev/null
  SERVERS+=("$name")
  ( docker logs -f "$name" > "$LOGDIR/sglang_${JOB}_$k.log" 2>&1 & )
}

wait_health() {  # $1 = 컨테이너 이름. 통과 0 · 죽음/시간초과 5
  local t0; t0="$(date +%s)"
  until docker exec "$1" curl -sf "http://127.0.0.1:$SSG_SERVER_PORT/health" >/dev/null 2>&1; do
    [ "$STOPPING" -eq 1 ] && { echo "정지 요청 — 서버 기동 중단($1)"; return 130; }
    docker inspect "$1" >/dev/null 2>&1 || { echo "서버 컨테이너 종료 — 기동 실패($1)"; return 5; }
    [ $(( $(date +%s) - t0 )) -gt "${HEALTH_TIMEOUT_SEC:-1500}" ] && { echo "서버 health 타임아웃($1)"; return 5; }
    sleep "${SSG_HEALTH_POLL_SEC:-5}"
  done
  echo "서버 준비 $1 $(( $(date +%s) - t0 ))s (GPU 사용 $(gpu_used_mib) MiB)"
}

start_servers() {  # 순차 기동 후 모두 health 통과해야 0
  local k
  for k in $(seq 1 "$SSG_SERVERS_PER_GPU"); do
    [ "$STOPPING" -eq 1 ] && { echo "정지 요청 — 서버 $k 를 띄우지 않는다"; return 130; }
    start_server "$k" || return $?
    wait_health "synth-sglang-$JOB-$k" || return $?
  done
}

stop_servers() {
  local s
  for s in "${SERVERS[@]}"; do docker stop -t 30 "$s" >/dev/null 2>&1 || true; docker rm -f "$s" >/dev/null 2>&1 || true; done
}

# ---- 작업자 --------------------------------------------------------------------------------------------------
# 작업자는 서버와 1:1 이다 — 서버의 네트워크 네임스페이스를 공유(--network container:…)해 config 의 base_url(127.0.0.1:port)을 그대로
# 쓰고, 서버마다 포트가 겹치지 않으며(서버가 각자 netns), 수용 한도 검사도 서버별이 된다. 한 서버가 죽으면 그 작업자만 exit 5 로
# 끝나고, supervise_workers 가 나머지에 TERM 을 보내 job 전체를 정리·재제출로 되살린다.
start_workers() {  # $1 = 서버당 작업자 수 PROCS
  local procs="$1" k j n pn env_rel="${WORKER_ENV_REL:-.env}"
  [ -s "$IDENT/worker.env" ] || { echo "make_worker_env 를 먼저 호출해야 한다"; return 3; }
  for k in $(seq 1 "$SSG_SERVERS_PER_GPU"); do
    for j in $(seq 1 "$procs"); do
      pn=$(( (k - 1) * procs + j )); n="synth-$JOB-$pn"; WORKERS+=("$n")
      docker run --rm --init --name "$n" --network "container:synth-sglang-$JOB-$k" --user "$UIDGID" \
        --env-file "$IDENT/worker.env" "${THREAD_ENV[@]}" \
        -e NODE_NAME="$(hostname -s)" -e SLURM_JOB_ID="$JOB" -e CUDA_VISIBLE_DEVICES="$GPU_INDEX" -e SSG_PROCS="$procs" \
        -e HOME=/tmp -v "$IDENT/passwd:/etc/passwd:ro" -v "$IDENT/group:/etc/group:ro" \
        -v "$PROJECT:/app:ro" -v "$SSG_STORAGE_ROOT:$SSG_STORAGE_ROOT" -v "$REF_ROOT:$REF_ROOT:ro" \
        -v "$CA:$CA:ro" -e SSL_CERT_FILE="$CA" -e REQUESTS_CA_BUNDLE="$CA" -w /app "$WORKER_IMAGE" \
        python -u -m workflows.synth_worker --config "/app/$CONFIG" --env-file "/app/$env_rel" \
          --proc-index "$pn" --gpu-index "$GPU_INDEX" &
      PIDS+=("$!"); sleep "${SSG_WORKER_GAP_SEC:-2}"      # 작업자를 2 s 간격으로(DB 접속·화자 캐시 동시 폭주 완화)
    done
  done
}

forward_term() {  # 작업자 전부에 TERM(그레이스풀 §7-5). 서버는 작업자가 빠진 뒤 정지한다
  STOPPING=1
  echo "TERM → 작업자 ${#WORKERS[@]}개 ($(date +%T)); 서버는 작업자가 빠진 뒤 정지"
  local n; for n in "${WORKERS[@]}"; do docker kill --signal=TERM "$n" >/dev/null 2>&1 || true; done
}

supervise_workers() {  # 작업자가 전부 끝날 때까지 대기. 하나라도 먼저 끝나면 나머지에 TERM. 종료 코드는 WORKER_CODES
  local p alive exited
  while :; do
    alive=0; exited=0
    for p in "${PIDS[@]}"; do if kill -0 "$p" 2>/dev/null; then alive=$((alive + 1)); else exited=$((exited + 1)); fi; done
    [ "$alive" -eq 0 ] && break
    if [ "$exited" -gt 0 ] && [ "$STOPPING" -eq 0 ]; then
      echo "작업자 ${exited}개가 먼저 종료 — 나머지에 TERM 을 보내 job 을 정리한다(재제출 판단은 종료 코드로)"; forward_term
    fi
    sleep "${SSG_SUPERVISE_POLL_SEC:-5}" & wait $! || true      # trap(TERM)이 이 wait 를 즉시 깨운다(깨워진 wait 는 128+ 를 돌려주므로 set -e 가 죽지 않게 || true)
  done
  WORKER_CODES=()
  for p in "${PIDS[@]}"; do set +e; wait "$p"; WORKER_CODES+=("$?"); set -e; done
}

cleanup_containers() {  # EXIT trap 용 — 남은 작업자·서버 제거
  local n
  for n in "${WORKERS[@]}"; do docker rm -f "$n" >/dev/null 2>&1 || true; done
  stop_servers
}
