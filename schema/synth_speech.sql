-- MySQL >= 8.0 (SKIP LOCKED). 운영자 적용: mysql < schema/synth_speech.sql
-- lib.db.apply_schema() 는 CREATE DATABASE / USE 두 문장을 건너뛰고 '접속한 DB' 에 적용한다(테스트·E2E 의 임의 DB 이름 지원).
CREATE DATABASE IF NOT EXISTS synth_speech DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE synth_speech;

CREATE TABLE IF NOT EXISTS schema_meta (
  k VARCHAR(32) NOT NULL PRIMARY KEY,
  v VARCHAR(64) NOT NULL
) ENGINE=InnoDB;
INSERT IGNORE INTO schema_meta (k, v) VALUES ('schema_version', '8');   -- v2: speakers 참조 음성 BLOB(정본) · v3: planner_stats(텍스트 사용 통계, R14 철회) · v4: 텍스트 재사용(R17) speaker_keys·speaker_text_used·planner_reuse · v5: 실패 탭 + 재시도 utt_failures · v6: utt_failures.audio_path(실패한 소리 보관 경로) · v7: utt_failures.retry_state 에 'accept_requested'(모니터의 채택 요청) · v8: 품질 평가 표 3개 qc_runs·qc_samples·qc_speaker_roll(CREATE 만 — 기존 표 ALTER 없음, 롤백 schema/rollback_v8.sql) — 기존 DB 는 lib.db.apply_schema 가 이행(v4 는 기존 발화에서 speaker_text_used 를, v5 는 기존 failed 발화에서 utt_failures 를 채운다, v6 은 열 하나만·v7 은 ENUM 끝에 값 하나만 ALGORITHM=INSTANT 로 바꾼다, v8 은 표 세 개를 더할 뿐 채울 것이 없다)

CREATE TABLE IF NOT EXISTS speakers (
  speaker_id       VARCHAR(64)  NOT NULL PRIMARY KEY,
  infra_id         VARCHAR(32)  NOT NULL,
  ref_audio_path   VARCHAR(512) NULL,                 -- 참고용(등록 당시 호스트 경로). 정본은 ref_audio_blob
  ref_text         TEXT         NULL,
  ref_duration_sec FLOAT        NULL,
  active           TINYINT(1)   NOT NULL DEFAULT 1,
  created_at       DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
  ref_audio_blob   MEDIUMBLOB   NOT NULL,             -- 참조 음성 원본 바이트(FLAC 그대로, 화자당 ≈0.5 MB). 작업자는 이것을 읽어 서버에 보낸다
  ref_audio_sha256 CHAR(64)     NOT NULL,             -- sha256(ref_audio_blob) — 읽을 때 검증(손상 감지), 재등록 시 동일성 판정
  ref_audio_format VARCHAR(8)   NOT NULL DEFAULT 'flac',
  ref_sample_rate  INT          NULL,
  platform         VARCHAR(32)  NULL,                 -- 출처 구분(radio·podcast …) — 화자 선별 산출물
  gender_est       VARCHAR(8)   NULL,                 -- F | M | U
  phone_like       TINYINT(1)   NULL,
  dnsmos_ovrl      FLOAT        NULL,
  source_ref       JSON         NULL,                 -- 출처별 식별자(크롤이면 channel_id·speaker_id·segment_id …)
  select_batch     VARCHAR(64)  NULL,                 -- 화자 선별 배치(예 example)
  meta             JSON         NULL,                 -- refs.jsonl 의 나머지(점수·예비 목록 …) 통째로
  KEY idx_infra_active (infra_id, active)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS text_shards (
  shard_id     INT          NOT NULL AUTO_INCREMENT PRIMARY KEY,
  infra_id     VARCHAR(32)  NOT NULL,
  uri          VARCHAR(1024) NOT NULL,
  uri_hash     CHAR(40)     NOT NULL,            -- sha1(uri): utf8mb4 긴 경로에 UNIQUE 를 걸면 인덱스 바이트 한도에 걸릴 수 있어 해시로 건다
  n_lines      INT          NOT NULL,
  cursor_line  INT          NOT NULL DEFAULT 0,  -- 지금까지 지나간 줄 수(**바퀴 포함, 단조 증가** — 한 바퀴를 넘으면 n_lines 를 넘는다). 이번 바퀴의 다음 줄(0-base) = cursor_line MOD n_lines, 끝낸 바퀴 수 = cursor_line DIV n_lines. 전진은 배치 삽입과 같은 트랜잭션(R17 — 「전역 1회 소비」(A-03)는 철회)
  status       ENUM('open','exhausted') NOT NULL DEFAULT 'open',   -- v4: 줄이 있는 샤드는 계속 open(다음 바퀴를 읽는다). exhausted 는 n_lines = 0 뿐
  created_at   DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
  source_id    VARCHAR(64)  NULL,                 -- v5: 이 샤드의 출처 식별자(발음열 연결 작업이 채운다 — 이 열은 이름만 확정, 아직 아무도 쓰지 않는다)
  UNIQUE KEY uq_uri_hash (uri_hash),
  KEY idx_infra_status (infra_id, status)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS gen_configs (
  gen_config_id  INT          NOT NULL AUTO_INCREMENT PRIMARY KEY,
  sha1           CHAR(40)     NOT NULL,          -- sha1(정렬된 params_json)
  tts_model      VARCHAR(64)  NOT NULL,
  config_version VARCHAR(32)  NOT NULL,
  params_json    JSON         NOT NULL,          -- backend, library_version, model_size, prompt_mode, generation_kwargs, language, dtype, attn, token_cap_stretch, sub_batch_size|concurrency
  created_at     DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
  UNIQUE KEY uq_sha1 (sha1)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS batches (
  batch_id        BIGINT       NOT NULL AUTO_INCREMENT PRIMARY KEY,
  infra_id        VARCHAR(32)  NOT NULL,
  speaker_id      VARCHAR(64)  NOT NULL,
  bin_id          TINYINT      NOT NULL,             -- 배치 단위 값(file_bytes·cheap_pass_sec)을 agg_speaker_bin 에 적립하는 구간 = 첫 발화의 구간. 한 배치는 구간을 섞을 수 있다(R14 철회) — 대표 구간이 아니라 적립 위치
  n_utts          SMALLINT     NOT NULL,
  est_audio_sec   FLOAT        NOT NULL,
  status          ENUM('pending','synth_running','synthesized','qc_running','qc_done','failed','qc_failed')
                               NOT NULL DEFAULT 'pending',
  attempt         TINYINT      NOT NULL DEFAULT 0,   -- 합성 회수 횟수
  qc_attempt      TINYINT      NOT NULL DEFAULT 0,
  claim_token     CHAR(32)     NULL,                 -- uuid4 hex. 점유 중에만 NOT NULL
  worker_id       VARCHAR(160) NULL,
  node            VARCHAR(64)  NULL,                 -- 현재(또는 마지막) 처리 노드
  gpu_index       VARCHAR(16)  NULL,                 -- 현재(또는 마지막) 처리 GPU (CUDA_VISIBLE_DEVICES 값)
  first_utt_id    BIGINT       NOT NULL,             -- 이 배치 발화의 utt_id 범위(planner 단일 writer 가 연속 발급)
  last_utt_id     BIGINT       NOT NULL,
  claimed_at      DATETIME     NULL,
  heartbeat_at    DATETIME     NULL,                 -- 진행 신호(서브배치 완료마다)
  synth_done_at   DATETIME     NULL,
  qc_done_at      DATETIME     NULL,
  qc_version      SMALLINT     NULL,
  audio_sec       FLOAT        NULL,                 -- 실제 합계(성공 발화)
  file_bytes      BIGINT       NULL,
  n_ok            SMALLINT     NULL,
  n_failed        SMALLINT     NULL,
  cheap_pass_sec  FLOAT        NULL,                 -- 싼 점수 잠정 합격 시간(agg 역연산용)
  pass_sec        FLOAT        NULL,                 -- 검사 후 잠정 합격 시간(agg 역연산용)
  threshold_version SMALLINT   NULL,
  tts_model       VARCHAR(64)  NULL,
  config_version  VARCHAR(32)  NOT NULL,             -- 생성 시점 planner config
  error           TEXT         NULL,
  created_at      DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
  KEY idx_claim (infra_id, status, batch_id),        -- SKIP LOCKED 점유(FIFO)
  KEY idx_reclaim (infra_id, status, heartbeat_at),  -- 회수
  KEY idx_speaker_bin (speaker_id, bin_id),
  KEY idx_synth_done (synth_done_at)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS utterances (
  utt_id          BIGINT       NOT NULL,             -- planner 가 발급(§4-6). AUTO_INCREMENT 아님
  batch_id        BIGINT       NOT NULL,
  seq             SMALLINT     NOT NULL,             -- 배치 내 순번(0-base)
  infra_id        VARCHAR(32)  NOT NULL,
  speaker_id      VARCHAR(64)  NOT NULL,
  bin_id          TINYINT      NOT NULL,             -- 길이 구간 **표시**(기록용 — 할당 목표 아님). 범위 밖 = 마지막 구간 id + 1
  text_id         VARCHAR(128) NOT NULL,
  text            TEXT         NOT NULL,
  type            VARCHAR(32)  NULL,                 -- 의미 미정(requirements §5) — 입력값 그대로
  n_syllables     SMALLINT     NOT NULL,
  est_sec         FLOAT        NOT NULL,
  status          ENUM('planned','synthesized','failed') NOT NULL DEFAULT 'planned',
  filepath        VARCHAR(255) NULL,                 -- storage_root 상대: [<audio_subdir>/]<speaker>/<batch>/<utt>.flac (audio_subdir 비면 옛 위치)
  file_bytes      INT          NULL,
  duration_sec    FLOAT        NULL,
  sample_rate     MEDIUMINT    NULL,
  seed            BIGINT UNSIGNED NULL,              -- 서브배치 호출 seed (§6-7)
  sub_idx         SMALLINT     NULL,                 -- 서브배치 번호(재현 시 묶음 식별)
  gen_config_id   INT          NULL,
  tts_model       VARCHAR(64)  NULL,
  config_version  VARCHAR(32)  NULL,
  n_tokens        INT          NULL,                 -- API 가 주면 기록(미확인)
  token_cap       SMALLINT     NULL,                 -- 이 발화에 적용한 생성 토큰 상한(텍스트 길이 기반, §7-3)
  hit_token_limit TINYINT(1)   NULL,
  syl_per_sec     FLOAT        NULL,
  lead_sil_ms     SMALLINT     NULL,
  trail_sil_ms    SMALLINT     NULL,
  mid_sil_ratio   FLOAT        NULL,                 -- 앞뒤 무음 제외 내부 무음 합 / duration (D2 측정값 확장)
  max_mid_sil_ms  MEDIUMINT    NULL,
  lufs            FLOAT        NULL,                 -- 0.4 s 미만이면 NULL
  peak_dbfs       FLOAT        NULL,
  clip_ratio      FLOAT        NULL,
  cer             FLOAT        NULL,
  asr_text        TEXT         NULL,
  spk_sim         FLOAT        NULL,
  qc_version      SMALLINT     NULL,
  error           VARCHAR(512) NULL,
  synth_at        DATETIME     NULL,
  qc_at           DATETIME     NULL,
  pron            TEXT         NULL,                 -- v5: TTS 입력 발음열. NULL 이면 text 를 그대로 TTS 에 보낸다(학습용 text 와 TTS 입력을 분리 — 구현은 발음열 연결 작업). 기존 5억 행 표에는 ALGORITHM=INSTANT 로 끝에 추가
  source_id       VARCHAR(64)  NULL,                 -- v5: 원본 텍스트 출처(text_shards.source_id 에서 이어받는다)
  PRIMARY KEY (utt_id),
  KEY idx_speaker_bin (speaker_id, bin_id)            -- rebuild-agg·audit 전용. 모니터는 쓰지 않는다
) ENGINE=InnoDB
PARTITION BY RANGE (utt_id) (
  PARTITION p000 VALUES LESS THAN (40000000),
  PARTITION p001 VALUES LESS THAN (80000000),
  PARTITION p002 VALUES LESS THAN (120000000),
  PARTITION pmax VALUES LESS THAN MAXVALUE
);                                                   -- planner 가 pmax 를 REORGANIZE 해 앞서 증설(§4-6)

CREATE TABLE IF NOT EXISTS workers (
  worker_id        VARCHAR(160) NOT NULL PRIMARY KEY,   -- {infra}/{node}/g{gpu}/p{proc}/{slurm_job}
  infra_id         VARCHAR(32)  NOT NULL,
  role             ENUM('synth','qc','planner') NOT NULL,
  node             VARCHAR(64)  NOT NULL,
  gpu_index        VARCHAR(16)  NULL,                   -- CUDA_VISIBLE_DEVICES 값
  proc_index       SMALLINT     NULL,
  slurm_job_id     VARCHAR(32)  NULL,
  pid              INT          NULL,
  state            ENUM('starting','idle','working','stopping','stopped') NOT NULL DEFAULT 'starting',
  current_batch_id BIGINT       NULL,
  started_at       DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
  last_heartbeat   DATETIME     NOT NULL,               -- 생존(타이머)
  last_progress_at DATETIME     NULL,                   -- 진행(서브배치 완료)
  tts_model        VARCHAR(64)  NULL,
  config_version   VARCHAR(32)  NULL,
  stop_reason      VARCHAR(64)  NULL,                   -- sigterm|timelimit|error:<cls>|...
  KEY idx_infra_hb (infra_id, last_heartbeat)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS agg_worker_hourly (
  hour        DATETIME     NOT NULL,        -- 확정 시각을 시 단위로 절삭(DB NOW() 기준)
  worker_id   VARCHAR(160) NOT NULL,
  infra_id    VARCHAR(32)  NOT NULL,
  role        ENUM('synth','qc') NOT NULL,
  batches     INT          NOT NULL DEFAULT 0,
  utt_ok      INT          NOT NULL DEFAULT 0,
  utt_fail    INT          NOT NULL DEFAULT 0,
  audio_sec   DOUBLE       NOT NULL DEFAULT 0,   -- 합성/검사한 오디오 길이
  busy_sec    DOUBLE       NOT NULL DEFAULT 0,   -- 점유→확정 벽시계 시간
  file_bytes  BIGINT       NOT NULL DEFAULT 0,
  PRIMARY KEY (hour, worker_id),
  KEY idx_infra_hour (infra_id, hour)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS agg_speaker_bin (   -- 부족분(deficit)은 화자의 이 행들을 합쳐 계산한다. bin_id 는 표시용: planned·synth_* 는 발화의 구간, file_bytes·cheap_pass_unqc_sec·pass_sec·qc_sec 는 배치 적립 구간(batches.bin_id)
  speaker_id           VARCHAR(64) NOT NULL,
  bin_id               TINYINT     NOT NULL,
  infra_id             VARCHAR(32) NOT NULL,
  planned_sec          DOUBLE      NOT NULL DEFAULT 0,  -- pending+synth_running 추정 합
  synth_sec            DOUBLE      NOT NULL DEFAULT 0,  -- 합성 성공 실제 합
  synth_utts           INT         NOT NULL DEFAULT 0,
  synth_syllables      BIGINT      NOT NULL DEFAULT 0,  -- 발화 속도 보정용
  file_bytes           BIGINT      NOT NULL DEFAULT 0,
  cheap_pass_unqc_sec  DOUBLE      NOT NULL DEFAULT 0,  -- 검사 전·싼 점수 합격
  qc_sec               DOUBLE      NOT NULL DEFAULT 0,  -- 검사 끝난 합
  pass_sec             DOUBLE      NOT NULL DEFAULT 0,  -- 검사 후 잠정 합격
  threshold_version    SMALLINT    NOT NULL DEFAULT 1,
  updated_at           DATETIME    NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (speaker_id, bin_id),
  KEY idx_infra (infra_id)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS agg_daily (
  day          DATE        NOT NULL,
  infra_id     VARCHAR(32) NOT NULL,
  synth_sec    DOUBLE      NOT NULL DEFAULT 0,
  synth_utts   INT         NOT NULL DEFAULT 0,
  synth_fail   INT         NOT NULL DEFAULT 0,
  qc_sec       DOUBLE      NOT NULL DEFAULT 0,
  file_bytes   BIGINT      NOT NULL DEFAULT 0,
  busy_sec     DOUBLE      NOT NULL DEFAULT 0,
  batches      INT         NOT NULL DEFAULT 0,
  refreshed_at DATETIME    NOT NULL,
  PRIMARY KEY (day, infra_id)
) ENGINE=InnoDB;                 -- planner tick 이 agg_worker_hourly 에서 오늘·어제를 재계산(REPLACE). 확정 경로에 없음

CREATE TABLE IF NOT EXISTS planner_stats (
  infra_id         VARCHAR(32) NOT NULL PRIMARY KEY,
  cursor_baseline  BIGINT      NOT NULL DEFAULT 0,   -- 이 행이 만들어질 때 text_shards 에서 이미 소비돼 있던 줄 수(이전 판 planner 분 — 쓴/버린/무효 구분 불가)
  texts_assigned   BIGINT      NOT NULL DEFAULT 0,   -- 배치에 담긴 텍스트 줄(배치 INSERT 와 같은 트랜잭션에서 가산)
  texts_invalid    BIGINT      NOT NULL DEFAULT 0,   -- 쓸 수 없는 줄(읽기 불가·빈 줄·합성 불가 길이) — 커서는 넘어가지만 배치에는 없다
  updated_at       DATETIME    NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
) ENGINE=InnoDB;                 -- 폐기(texts_discarded) = SUM(text_shards.cursor_line) − cursor_baseline − texts_assigned − texts_invalid (항상 0 이어야 한다 — 모니터가 계산)

CREATE TABLE IF NOT EXISTS id_alloc (
  name      VARCHAR(32) NOT NULL PRIMARY KEY,   -- 'utt_id'
  next_id   BIGINT      NOT NULL
) ENGINE=InnoDB;
INSERT IGNORE INTO id_alloc (name, next_id) VALUES ('utt_id', 1);

-- ---- v4 텍스트 재사용(R17): 같은 화자는 같은 text_id 를 두 번 읽지 않는다 — DB 유일 제약으로 보장(utterances 는 PARTITION BY utt_id 라 유일 키에 utt_id 가 들어가야 해서 거기에는 걸 수 없다).
CREATE TABLE IF NOT EXISTS speaker_keys (
  speaker_no  SMALLINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,   -- 화자 정수 키(≤ 65,535). 첫 배치 삽입 때 planner 가 발급(`repo.insert_planned_batch`)
  speaker_id  VARCHAR(64)  NOT NULL,
  exh_lines   BIGINT       NULL,                -- 소진 표시: 이 화자가 받은 텍스트를 전부 읽었다고 판정했을 때의 전체 샤드 줄 수 합. 현재 합과 같을 때만 「소진」(새 텍스트가 등록돼 합이 바뀌면 자동 해제)
  UNIQUE KEY uq_speaker_id (speaker_id)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS speaker_text_used (
  speaker_no  SMALLINT UNSIGNED NOT NULL,
  text_key    BIGINT UNSIGNED   NOT NULL,       -- lib.text.text_key(text_id) = sha1(text_id[:128]) 앞 8 바이트. 64 비트라 서로 다른 text_id 가 같은 키일 확률은 무시할 만하고(화자당 6.5만 건 기준 쌍당 ≈1e-14), 겹쳐도 「그 줄을 건너뜀」일 뿐 중복 배정은 아니다
  PRIMARY KEY (speaker_no, text_key)            -- 행 = 10 B + InnoDB 헤더 ≈ 28 B. 5억 행 ≈ 14 GB(채움률 약 70 % 가정 시 ≈ 20 GB)
) ENGINE=InnoDB;                                -- 배치 INSERT 와 같은 트랜잭션에서 행을 더한다. 중복이면 1062 → 삽입 통째 롤백(DuplicateSpeakerText)

CREATE TABLE IF NOT EXISTS planner_reuse (
  infra_id          VARCHAR(32) NOT NULL PRIMARY KEY,
  texts_dup_skipped BIGINT      NOT NULL DEFAULT 0,   -- 이 화자가 이미 읽은 문장이라 건너뛴 줄(커서는 지나감 — 다음 바퀴에 다시 나온다). 폐기가 아니다
  updated_at        DATETIME    NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
) ENGINE=InnoDB;                 -- 텍스트 장부: SUM(text_shards.cursor_line) − planner_stats.cursor_baseline − texts_assigned − texts_invalid − texts_dup_skipped = 0 (모니터가 계산)

CREATE TABLE IF NOT EXISTS utt_failures (
  utt_id        BIGINT       NOT NULL PRIMARY KEY,   -- 실패한 발화. 작업자가 배치 확정 트랜잭션 안에서 실패 발화마다 1행 INSERT(성공·실패가 같은 트랜잭션 — 어긋남 0). 문장 본문은 utterances(utt_id) 를 PK 점조회로 읽는다
  infra_id      VARCHAR(32)  NOT NULL,
  batch_id      BIGINT       NOT NULL,
  speaker_id    VARCHAR(64)  NOT NULL,
  text_id       VARCHAR(128) NOT NULL,
  node          VARCHAR(64)  NULL,                   -- 실패를 확정한 작업자의 노드·GPU·작업자(batches 의 점유 기록 + CommitMeta.worker_id). 이행으로 채운 행은 그 배치의 마지막 처리값
  gpu           VARCHAR(16)  NULL,
  worker_id     VARCHAR(160) NULL,
  error         VARCHAR(512) NULL,                   -- 에러 문자열(예: empty audio). 재시도 불가로 닫힐 때는 「재시도 불가: <사유> | 원래: <원래 에러>」 로 바뀐다
  error_kind    VARCHAR(32)  NOT NULL,               -- 분류(필터용) — lib.failures.classify_error: empty_audio·sample_rate·timeout·oom·server_error·decode·other
  est_sec       FLOAT        NOT NULL,
  n_syllables   SMALLINT     NOT NULL,
  token_cap     SMALLINT     NULL,
  failed_at     DATETIME     NOT NULL,               -- 확정 시각(이행으로 채운 행은 발화의 synth_at)
  retry_state   ENUM('none','requested','queued','done','failed_again','accept_requested') NOT NULL DEFAULT 'none',   -- none → requested(모니터·CLI) → queued(planner 가 재시도 배치 생성) → done | failed_again(작업자가 확정할 때, 또는 planner 가 재시도 불가로). v7: none·failed_again → accept_requested(모니터의 「실패 아님」) → done(planner 가 채택 — error 「채택: 」) | 원래 상태(처리 불가 — 되돌림). 새 값은 맨 끝(INSTANT)
  requested_at  DATETIME     NULL,
  requested_by  VARCHAR(64)  NULL,                   -- 요청자(모니터가 채움 — 이름 입력값 또는 접속 IP, CLI 는 cli:<사용자>)
  retry_utt_id  BIGINT       NULL,                   -- 재시도로 새로 만든 발화(그 발화가 또 실패하면 그 발화의 utt_failures 행이 따로 생긴다)
  audio_path    VARCHAR(255) NULL,                   -- v6: 거부된 소리(무음·잘림·끝 폭주 — lib.failures.BAD_AUDIO_KINDS)의 보관 파일. storage_root 상대 `_failed_audio/<speaker_id>/<batch_id>/<utt_id>.flac`(앞에 / 없음). 그 밖의 실패·보관 못 한 행·재시도가 성공(done)한 행은 NULL
  KEY idx_retry_state (retry_state),
  KEY idx_failed_at (failed_at),
  KEY idx_error_kind (error_kind)
) ENGINE=InnoDB;                 -- 재시도 발화는 원래 발화의 (화자, text_id) 키(speaker_text_used)를 이어받는다 — 새 읽은 기록 행을 만들지 않는다. 「(화자, text_id) 중복 0」은 synthesized 발화 기준

-- utterances·batches·agg_speaker_bin 은 읽기만 한다(열 추가·UPDATE 없음 — credit·D4 부족분이 움직이지 않는다). 판정 열을 두지 않는다(D1) — 측정값과 측정 플래그(threshold_version 으로 묶인 임계)만 저장한다.
CREATE TABLE IF NOT EXISTS qc_runs (
  run_id         BIGINT       NOT NULL AUTO_INCREMENT PRIMARY KEY,
  eval_version   VARCHAR(32)  NOT NULL,                 -- 받아쓰기 모델·정규화·임계 묶음의 이름. 다르면 직접 비교하지 않는다
  kind           VARCHAR(16)  NOT NULL,                 -- baseline | weekly | daily | confirm | risk (자유 라벨 — 값 추가에 ALTER 가 없게 VARCHAR)
  arm            VARCHAR(8)   NOT NULL,                 -- base(화자 층화 표본) | risk(위험 화자 전수) | confirm(확인 표본). 한 라운드 = 한 암 — KPI 비율은 base 에서만 낸다
  status         VARCHAR(16)  NOT NULL DEFAULT 'planned',   -- planned → running → done | failed (lib.qc_repo.RUN_STATUSES)
  design         JSON         NULL,                     -- 표본 설계: seed·n_per_speaker·order·위험 화자 명단 출처·제외 규칙·어댑터 이름/판 …
  n_planned      INT          NOT NULL DEFAULT 0,
  n_measured     INT          NOT NULL DEFAULT 0,       -- qc_samples 에 쌓인 행 수(읽기 실패 포함)
  n_error        INT          NOT NULL DEFAULT 0,       -- 그중 소리 읽기·받아쓰기 실패
  created_by     VARCHAR(64)  NULL,
  note           VARCHAR(255) NULL,
  error          TEXT         NULL,
  created_at     DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
  started_at     DATETIME     NULL,
  finished_at    DATETIME     NULL,
  KEY idx_kind_created (kind, created_at),
  KEY idx_eval (eval_version, run_id)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS qc_samples (
  run_id            BIGINT      NOT NULL,
  utt_id            BIGINT      NOT NULL,              -- utterances.utt_id (FK 없음 — 정리(purge)로 발화가 지워지면 JOIN 에서 빠질 뿐이다)
  speaker_id        VARCHAR(64) NOT NULL,
  arm               VARCHAR(8)  NOT NULL,              -- qc_runs.arm 사본(집계 편의)
  stratum           SMALLINT    NOT NULL DEFAULT 0,    -- 화자 안 시간순 층 번호(표본 추출 층)
  weight            DOUBLE      NOT NULL DEFAULT 1,    -- 이 표본이 대표하는 미측정 발화 수 = (화자 풀 크기 / 그 화자 표본 수). 전수는 1
  cer               FLOAT       NULL,                  -- 선례 정의: min(A,B,C) (analyze.py — 10-27 summary 0.0127). 읽기 실패면 NULL
  cer_a             FLOAT       NULL,                  -- 정규화 A·B·C 각각(LLD §12-3 — 제안서의 min(B,C) 는 cer_b·cer_c 로 SQL 에서 계산할 수 있다)
  cer_b             FLOAT       NULL,
  cer_c             FLOAT       NULL,
  len_ratio         FLOAT       NULL,                  -- 받아쓰기 음절 / 목표 음절
  lead_extra_syl    SMALLINT    NULL,                  -- 앞 군더더기 음절 − 목표 앞 누락 음절(net_lead). ≥ 1 이면 앞에 말이 붙음
  leak_sim          FLOAT       NULL,                  -- 앞 군더더기 vs 화자 ref_text 끝의 자모 유사도(앞 군더더기가 없으면 0)
  leak_chance       FLOAT       NULL,                  -- 우연 기대치(다른 화자 20명 ref_text 끝과의 일치 비율)
  tail_missing_syl  SMALLINT    NULL,                  -- 뒤 닻 바깥 목표-전용 − hyp-전용 음절(≥ 0)
  n_tok             SMALLINT    NULL,                  -- 받아쓰기 생성 토큰 수(≥ 250 이면 받아쓰기 폭주)
  repeat_unit       VARCHAR(16) NULL,                  -- 목표에 없는 1~4음절 단위가 5회+ 연속 반복되면 그 단위(없으면 '')
  bad_flag          TINYINT(1)  NULL,                  -- 측정 플래그 6개(판정이 아니라 측정 — 임계는 threshold_version 의 lib.qc_metrics.THRESHOLDS)
  leak_flag         TINYINT(1)  NULL,
  tail_flag         TINYINT(1)  NULL,
  repeat_flag       TINYINT(1)  NULL,
  collapse_flag     TINYINT(1)  NULL,
  empty_flag        TINYINT(1)  NULL,
  spk_sim           FLOAT       NULL,                  -- 1단계는 비어 있다(화자 임베딩 측정은 다음 단계 — KPI-QE-05)
  asr_text          TEXT        NULL,                  -- qc_eval --store-asr-text (none|flagged|all)
  threshold_version SMALLINT    NOT NULL,
  read_error        VARCHAR(255) NULL,                 -- 소리 읽기·받아쓰기 실패 사유(이 행은 측정값이 NULL — 보고서가 오류로 센다)
  measured_at       DATETIME    NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (run_id, utt_id),
  KEY idx_utt (utt_id),
  KEY idx_speaker_run (speaker_id, run_id)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS qc_speaker_roll (
  run_id            BIGINT      NOT NULL,
  speaker_id        VARCHAR(64) NOT NULL,
  arm               VARCHAR(8)  NOT NULL,
  n                 INT         NOT NULL,              -- 측정된 발화(읽기 실패 제외)
  n_error           INT         NOT NULL DEFAULT 0,
  weight_sum        DOUBLE      NOT NULL DEFAULT 0,
  n_bad             INT         NOT NULL DEFAULT 0,
  n_leak            INT         NOT NULL DEFAULT 0,
  n_tail            INT         NOT NULL DEFAULT 0,
  n_repeat          INT         NOT NULL DEFAULT 0,
  n_collapse        INT         NOT NULL DEFAULT 0,
  n_empty           INT         NOT NULL DEFAULT 0,
  cer_mean          DOUBLE      NULL,                  -- 발화별 min(1, cer) 의 평균
  spk_sim_mean      DOUBLE      NULL,
  leak_chance_exp   DOUBLE      NOT NULL DEFAULT 0,    -- 우연 기대 누출 수 = Σ leak_chance
  suspect_leak      TINYINT(1)  NOT NULL DEFAULT 0,    -- 의심(판정 아님): n_leak ≥ 3 이고 우연 기대치의 3배 초과
  suspect_bad       TINYINT(1)  NOT NULL DEFAULT 0,    -- 의심: 불량 발화율 ≥ 0.20 (n ≥ 10)
  threshold_version SMALLINT    NOT NULL,
  built_at          DATETIME    NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (run_id, speaker_id, arm),
  KEY idx_speaker (speaker_id, run_id)
) ENGINE=InnoDB;                 -- qc_samples 에서 다시 만들 수 있는 집계(lib.qc_repo.build_roll — 멱등)
