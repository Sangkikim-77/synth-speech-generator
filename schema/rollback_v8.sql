-- 이 표들은 utterances·소리 파일에서 다시 만들 수 있는 측정 결과일 뿐이고, 다른 표는 건드리지 않는다. 반대로 v8 이행(`make db-schema`)은 CREATE 만 한다.
DROP TABLE IF EXISTS qc_speaker_roll;
DROP TABLE IF EXISTS qc_samples;
DROP TABLE IF EXISTS qc_runs;
UPDATE schema_meta SET v='7' WHERE k='schema_version' AND v='8';
