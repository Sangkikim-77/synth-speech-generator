-- 이 파일은 **관리자(DB 관리자 비밀번호)가 직접 실행**한다. apply_schema·앱 계정은 계정을 만들지 않는다. 실행 전에 아래 두 자리를 바꾼다:
--   <DB_NAME>   — 생산 DB 이름(.env 의 DB_NAME. 저장소 기본은 synth_speech)
--   <PASSWORD>  — 새 비밀번호(.env 의 DB_QC_PASSWORD 로 넣는다 — 이 파일·compose 에 적지 않는다)
-- 실행(예): mysql -h <host> -P <port> -uroot -p < schema/grants_synth_qc.sql   (qc_* 표가 있어야 한다 — 스키마 v8 이행 뒤)
-- ---
-- 권한은 qc_runs·qc_samples·qc_speaker_roll 의 SELECT·INSERT·UPDATE 뿐이다(DELETE 없음 — 측정 이력은 지우지 않는다. 롤백은 관리자의 DROP). utterances·batches·agg_* 등 다른 표 권한은 **주지 않는다**.
--   · 평가가 읽는 표(utterances·batches·speakers)는 읽기 전용 계정(DB_RO_*)으로 읽는다 — `qc_eval --read-prefix DB_RO_ --write-prefix DB_QC_`. 읽기 연결은 세션 READ ONLY 로 연다.
--   · 한 계정으로 둘 다 하려면(시험·소규모) --read-prefix 와 --write-prefix 를 같게 줘도 되지만, 그 계정이 다른 표를 쓰지 못한다는 보장은 이 파일의 GRANT 에서 나온다.
CREATE USER IF NOT EXISTS 'synth_qc'@'%' IDENTIFIED BY '<PASSWORD>';
GRANT SELECT, INSERT, UPDATE ON `<DB_NAME>`.`qc_runs` TO 'synth_qc'@'%';
GRANT SELECT, INSERT, UPDATE ON `<DB_NAME>`.`qc_samples` TO 'synth_qc'@'%';
GRANT SELECT, INSERT, UPDATE ON `<DB_NAME>`.`qc_speaker_roll` TO 'synth_qc'@'%';
-- 확인(관리자): SHOW GRANTS FOR 'synth_qc'@'%';
--   기대: GRANT USAGE ON *.* · GRANT SELECT, INSERT, UPDATE ON `<DB_NAME>`.`qc_*` 3줄. 그 밖의 표가 보이면 잘못된 것이다.
