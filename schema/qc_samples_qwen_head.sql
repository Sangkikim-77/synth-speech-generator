ALTER TABLE qc_samples
  ADD COLUMN qwen_head_text      VARCHAR(255) NULL,
  ADD COLUMN qwen_head_status    VARCHAR(12)  NULL,
  ADD COLUMN qwen_trunc          TINYINT(1)   NULL,
  ADD COLUMN qwen_lead_extra_syl SMALLINT     NULL,
  ADD COLUMN qwen_leak_sim       FLOAT        NULL,
  ADD COLUMN qwen_leak_chance    FLOAT        NULL,
  ADD COLUMN qwen_dup            TINYINT(1)   NULL,
  ADD COLUMN qwen_leak_flag      TINYINT(1)   NULL,
  ALGORITHM=INSTANT;
