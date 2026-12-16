-- 이 파일은 **관리자(DB 관리자 비밀번호)가 직접 실행**한다. apply_schema·앱 계정은 계정을 만들지 않는다. 실행 전에 아래 두 자리를 바꾼다:
--   <DB_NAME>   — 생산 DB 이름(.env 의 DB_NAME. 저장소 기본은 synth_speech)
--   <PASSWORD>  — 새 비밀번호(.env 의 DB_RETRY_PASSWORD 로 넣는다 — 이 파일·git·compose 에 적지 않는다)
-- 사용자의 접속 호스트('%')는 신뢰할 수 있는 네트워크 기준이다 — 모니터 컨테이너가 붙는 호스트로 좁힐 수 있으면 좁힌다.
-- 실행(예): mysql -h <host> -P <port> -uroot -p < schema/grants_synth_mon_retry.sql   (utt_failures 표가 있어야 한다 — 스키마 v5 이행 뒤)
-- ---
-- 권한은 utt_failures 의 SELECT 와 **세 열**(retry_state, requested_at, requested_by)의 UPDATE 뿐이다(열 단위). 그 밖의 표·열·INSERT·DELETE 는 못 한다.
--   · UPDATE 의 WHERE 가 retry_state·retry_utt_id·error·utt_id·error_kind·infra_id 를 읽으므로(요청 가능 조건 — 계약 v1.1 §3-1) 그 표의 SELECT 가 필요하다.
--   · 모든 조회(화면)는 지금처럼 읽기 전용 계정(DB_RO_*)이 한다 — 이 계정은 재시도 요청 한 가지 쓰기에만 쓴다.
--     WHERE 가 읽는 열(retry_state·retry_utt_id·error_kind·audio_path·utt_id·infra_id — lib.failures.ACCEPTABLE_SQL)은 위 SELECT 로 덮인다 → **권한을 더하지 않는다**.
--     무거운 일(파일 이동·발화·집계)은 앱 계정의 planner 가 한다 — 이 계정에 utterances·batches·집계표 권한을 주지 않는다.
--     v6 DB 에 'accept_requested' 를 쓰면 ENUM 에 그 값이 없어 MySQL 이 1265 로 거부한다(엄격 모드) — 모니터는 schema_version ≥ 7(lib.failures.ACCEPT_SCHEMA_VERSION)일 때만 켠다.
CREATE USER IF NOT EXISTS 'synth_mon_retry'@'%' IDENTIFIED BY '<PASSWORD>';
GRANT SELECT ON `<DB_NAME>`.`utt_failures` TO 'synth_mon_retry'@'%';
GRANT UPDATE (retry_state, requested_at, requested_by) ON `<DB_NAME>`.`utt_failures` TO 'synth_mon_retry'@'%';
-- 확인(관리자): SHOW GRANTS FOR 'synth_mon_retry'@'%';
--   기대: GRANT USAGE ON *.* · GRANT SELECT, UPDATE (requested_at, requested_by, retry_state) ON `<DB_NAME>`.`utt_failures`
