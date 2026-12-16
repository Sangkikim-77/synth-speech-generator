# Synth Speech Generator

한국어 텍스트와 사용 허가를 받은 참조 음성을 입력으로 받아 음성·텍스트 쌍을 생성하는 Python 파이프라인입니다. 텍스트 정제, 화자 등록, 합성 작업 분배, FLAC 저장, 품질 평가와 재시도를 지원합니다.

## GPU 없이 실행하기

Python 3.11 이상에서 저장소 루트의 다음 명령을 실행합니다. 예제는 문장 60개와 무음 WAV를 생성해 모의 백엔드로 처리합니다. 모델이나 DB 없이 입력 변환과 작업자 실행, 결과 집계를 확인할 수 있습니다. 생성된 오디오는 음질 평가에 사용할 수 없습니다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
export PYTHONPATH="$PWD/src"
python -m scripts.make_bench_fixture --demo --out output/demo
python -m scripts.bench_tts_throughput --config config.yaml \
  --texts output/demo/texts.jsonl --speakers output/demo/speakers.jsonl \
  --backends fake --procs 1 --sub-batch 1 --warmup-sec 1 --measure-sec 2 \
  --out output/bench-demo
```

결과는 `output/bench-demo/summary.md`와 `results.csv`에 저장됩니다. 예제는 표본 수가 작아서 화자 수와 문장 수 경고가 나옵니다. Docker와 Make를 사용한다면 `make dev-image` 후 `make bench-fake`로도 실행할 수 있습니다.

## 로컬 데이터베이스

1. `cp .env.example .env`로 로컬 설정을 만들고 `DB_PASSWORD`에 새 비밀번호를 입력합니다. 초기화 SQL에 맞춰 DB 이름은 `synth_speech`로 유지합니다.
2. `mkdir -p data/synth_speech output`으로 작업 디렉터리를 만듭니다. Linux에서는 필요에 따라 `.env`에 `CONTAINER_UID`와 `CONTAINER_GID`를 지정합니다.
3. `docker compose --profile dev up -d mysql-dev`로 MySQL을 시작합니다. 새 볼륨에서만 `schema/synth_speech.sql`이 자동 적용됩니다. `docker compose logs mysql-dev`에 표시되는 초기 관리자 비밀번호를 공유하지 마세요.
4. MySQL이 준비되면 `docker compose --profile cpu run --rm --build tools python -m scripts.apply_schema --config config.yaml --env-file /app/.env --dry-run`으로 설정을 확인합니다.

Compose 내부에서는 `mysql-dev:3306`, 호스트에서는 `127.0.0.1`과 `DB_HOST_PORT`를 사용합니다. Compose는 `DATA_DIR`을 컨테이너의 `/data`로 연결합니다. 기본값은 저장소의 `./data`입니다. Make에서 다른 경로를 사용할 때는 `make DATA_DIR=/absolute/path ...`처럼 절대 경로를 전달하세요.

모니터는 별도 읽기 전용 MySQL 계정을 만든 뒤 `DB_RO_*`를 설정하고 `make monitor-check`, `make monitor` 순서로 실행합니다. 기본 주소는 `http://127.0.0.1:8080`입니다. 자체 사용자 인증이 없으므로 외부에 직접 공개하지 마세요.

## 실제 합성 준비

- `config.yaml`에서 저장 경로, 모델 크기, 모델 캐시, TTS 서버 주소와 GPU 메모리 설정을 확인합니다. 예제의 목표 시간은 100시간이며 마감일은 비어 있습니다.
- 모델 가중치, 참조 음성, 학습용 데이터, 클러스터 계정은 포함하지 않습니다. 모델과 데이터의 사용 조건 및 화자의 동의 범위를 확인하세요.
- `scripts.register_speakers`와 `scripts.register_text_shards`의 `--help`에서 JSONL 입력 옵션을 확인합니다. 등록 전에는 `--dry-run`을 사용합니다. 등록한 뒤 `make planner`로 배치를 생성합니다.
- GPU 작업은 별도 Slurm 및 NVIDIA 컨테이너 환경이 필요합니다. 저장소 루트에서 제출하고 실제 파티션은 `sbatch --partition=<partition>`으로 지정합니다. 계산 노드에서 공유 경로 `/data`와 프로젝트 경로에 접근할 수 있어야 합니다. `slurm/synth_worker.sbatch`의 `WORKER_IMAGE`는 노드에 준비된 이미지 태그로 지정합니다. 예를 들어 `make dev-image`의 태그는 `synth-speech-dev:0.3`입니다.
- `schema/qc_samples_qwen_head.sql`과 롤백 파일은 선택적 QC 확장용입니다. 기본 스키마 초기화에는 필요하지 않습니다.

## 검증

```bash
ruff check src
python -m pytest -q
```

Node.js가 없는 환경에서는 `ALLOW_NO_NODE=1 python -m pytest -q`로 화면 테스트를 건너뛸 수 있습니다. DB 연동 테스트와 모의 합성 전체 흐름은 Docker 환경에서 `make dev-image`, `make test-db`, `make e2e-smoke` 순서로 확인합니다. 테스트용 DB는 일회성 컨테이너를 사용합니다.

비밀번호와 웹훅은 로컬 환경에서만 관리하세요. `.env`, `data/`, `output/`은 Git 추적 대상에서 제외됩니다.
