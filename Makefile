COMPOSE_NETWORK ?= $(notdir $(CURDIR))_default
DATA_DIR ?= $(CURDIR)/data
# 모든 실행은 컨테이너에서(호스트 pip 금지). DEV 이미지: docker/Dockerfile.dev
DEV_IMAGE ?= synth-speech-dev:0.3
UID_GID ?= $(shell id -u):$(shell id -g)
RUN_DEV = docker run --rm --user $(UID_GID) -v $(CURDIR):/app -w /app $(DEV_IMAGE)
.PHONY: dev-image test lint bench-fake verify

dev-image:
	docker build -f docker/Dockerfile.dev -t $(DEV_IMAGE) .

test:
	$(RUN_DEV) python -m pytest src/tests -q --cov=src --cov-report=term

lint:
	$(RUN_DEV) ruff check src

# 가짜 백엔드로 벤치 CLI 종단 실행(GPU 불필요). 픽스처는 output/bench_fixture/ 에 만든다.
bench-fake:
	$(RUN_DEV) python -m scripts.make_bench_fixture --demo --out output/bench_fixture
	docker run --rm --user $(UID_GID) -e NODE_NAME=$(shell hostname -s) -v $(CURDIR):/app \
	  -w /app $(DEV_IMAGE) python -m scripts.bench_tts_throughput --config config.yaml \
	  --texts output/bench_fixture/texts.jsonl --speakers output/bench_fixture/speakers.jsonl \
	  --backends fake --procs 1,2 --sub-batch 1,4 --warmup-sec 1 --measure-sec 5 --save-samples 1

.PHONY: test-db e2e-smoke
test-db:
	src/tests/run_with_mysql.sh python -m pytest src/tests -q --cov=src --cov-report=term

e2e-smoke:
	src/tests/run_with_mysql.sh python -m scripts.e2e_smoke --out output/mvp_smoke

verify: lint test-db e2e-smoke

PROD_TOOL = docker run --rm --network $(COMPOSE_NETWORK) --user $(UID_GID) -e HOME=/tmp -v $(CURDIR):/app -v $(DATA_DIR):/data:ro -w /app $(DEV_IMAGE)
REFS ?= /app/output/speaker_refs/example/refs.jsonl
TEXT_GLOB ?=

db-schema:   # 스키마 적용·이행(멱등). DRY=1 이면 바꿀 항목만 출력
	$(PROD_TOOL) python -m scripts.apply_schema --config config.yaml --env-file /app/.env $(if $(DRY),--dry-run,)

register-speakers:   # 화자 등록(참조 음성 BLOB 포함). make register-speakers DRY=1 → 입력 경로·디코딩만 확인. REGISTER_ARGS='--limit 20'
	$(PROD_TOOL) python -m scripts.register_speakers --config config.yaml --env-file /app/.env --file $(REFS) $(if $(DRY),--dry-run,) $(REGISTER_ARGS)

register-texts:   # 텍스트 샤드 등록: make register-texts TEXT_GLOB='/data/.../texts/*.jsonl' [DRY=1]
	@test -n "$(TEXT_GLOB)" || { echo "TEXT_GLOB='/경로/*.jsonl' 가 필요하다"; exit 2; }
	$(PROD_TOOL) python -m scripts.register_text_shards --config config.yaml --env-file /app/.env --glob '$(TEXT_GLOB)' $(if $(DRY),--dry-run,)

trial-texts:   # 시험 전용 텍스트(60문장을 이어 붙인 가짜 코퍼스 — 생산 입력 아님) → output/trial_texts/trial_texts.jsonl
	$(RUN_DEV) python -m scripts.make_trial_texts --out output/trial_texts/trial_texts.jsonl

planner:   # planner 기동(인프라당 1개). 컨테이너 안 hostname 은 ID 라 호스트 이름을 NODE_NAME 으로 넘긴다
	NODE_NAME=$$(hostname -s) docker compose --profile cpu up -d planner

# 시운전(type 접두 TRIAL_PREFIX, 기본 trial) 정리. 기본은 dry-run(읽기 전용 트랜잭션 — 지울 행·파일·집계 변화만 출력). 실제 삭제는 CONFIRM=1.
# 실행 전 planner·합성 작업자를 정지해야 한다(살아 있으면 거부). 화자·참조 음성·텍스트 샤드 원본 파일은 지우지 않는다.
#   make purge-trial                 # dry-run (저장소를 읽기 전용으로 마운트 — 파일을 지울 수 없다)
#   make purge-trial CONFIRM=1       # 삭제(사람 확인 뒤)
PURGE_TRIAL_ARGS ?=
purge-trial:   # 삭제는 CONFIRM=1 일 때만. 다른 값(0·yes·true …)은 삭제로 읽지 않고 거부한다(Make 의 $(if) 는 「값이 있으면 참」이라 CONFIRM=0 도 삭제가 됐다)
	$(if $(CONFIRM),$(if $(filter 1,$(CONFIRM)),,$(error CONFIRM 은 1 만 허용한다(받음: '$(CONFIRM)') — dry-run 은 CONFIRM 을 빼고 실행)))
	docker run --rm --network $(COMPOSE_NETWORK) --user $(UID_GID) -e HOME=/tmp -v $(CURDIR):/app -v $(DATA_DIR):/data$(if $(filter 1,$(CONFIRM)),,:ro) -w /app $(DEV_IMAGE) \
	  python -m scripts.purge_trial --config config.yaml --env-file /app/.env --prefix $(or $(TRIAL_PREFIX),trial) $(if $(filter 1,$(CONFIRM)),--confirm,) $(PURGE_TRIAL_ARGS)

db-dump:   # 생산 DB 덤프 → /data/synth_speech/_db_dump (읽기 전용 계정). 매일 cron: README §DB
	bash src/scripts/db_dump.sh

# ---- 모니터링 페이지 (LLD §10). 설정·접속 키는 .env 의 DB_RO_* 와 config.yaml monitoring 절. 포트: MONITOR_PORT(기본 8080)
MON_COMPOSE = docker compose --profile monitor
.PHONY: monitor monitor-check monitor-down monitor-logs
monitor:
	$(MON_COMPOSE) up -d --build monitor

monitor-check:   # 설정·DB 연결·읽기 전용 계정 여부만 점검하고 종료(서비스는 띄우지 않는다)
	$(MON_COMPOSE) run --rm --no-deps monitor python -u -m workflows.monitor_app --config /app/config.yaml --env-file /app/.env --check

monitor-down:
	$(MON_COMPOSE) stop monitor
	$(MON_COMPOSE) rm -f monitor

monitor-logs:
	$(MON_COMPOSE) logs --tail 100 -f monitor
