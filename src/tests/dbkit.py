"""통합 테스트 도구 — 일회성 MySQL(mysql:8.0) 위 임시 DB + 테스트용 config.

DB_TEST_HOST/PORT/USER/PASSWORD 가 없으면 통합 테스트는 **skip(사유 표시)** 한다 — 조용한 통과가 아니다.
src/tests/run_with_mysql.sh 가 일회성 MySQL 컨테이너를 띄우고 이 값들을 넣어 pytest 를 돌린다.
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml

from lib.config import AppConfig, DbCreds, parse_config
from lib.db import Db, apply_schema
from tests.conftest import PROJECT, config_dict, make_text, write_ref_audio

SCHEMA = PROJECT / "schema" / "synth_speech.sql"
TABLES = ("speakers", "text_shards", "gen_configs", "batches", "utterances", "workers", "agg_worker_hourly",
          "agg_speaker_bin", "agg_daily", "planner_stats", "planner_reuse", "speaker_keys", "speaker_text_used", "utt_failures", "id_alloc",
          "qc_runs", "qc_samples", "qc_speaker_roll", "schema_meta")
ENV_PREFIX = "SSGT_"


def server_creds(database: str = "mysql") -> DbCreds | None:
    """DB_TEST_* 환경변수 → 서버 접속 정보(없으면 None)."""
    e = os.environ
    if not e.get("DB_TEST_HOST"):
        return None
    return DbCreds(e["DB_TEST_HOST"], int(e.get("DB_TEST_PORT", "3306")), e.get("DB_TEST_USER", "root"),
                   e.get("DB_TEST_PASSWORD", ""), database)


def create_database() -> tuple[Db, DbCreds]:
    """임의 이름 DB 생성 + DDL 적용."""
    base = server_creds()
    assert base is not None
    name = f"ssg_t_{uuid.uuid4().hex[:10]}"
    admin = Db(base, 1, 5)
    admin.call_with_retry(lambda cur: cur.execute(
        f"CREATE DATABASE `{name}` DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"))
    admin.close()
    creds = replace(base, database=name)
    db = Db(creds, 8, 10)
    apply_schema(db, SCHEMA)
    return db, creds


def drop_database(db: Db, creds: DbCreds) -> None:
    """DB 삭제."""
    db.close()
    admin = Db(replace(creds, database="mysql"), 1, 5)
    admin.call_with_retry(lambda cur: cur.execute(f"DROP DATABASE IF EXISTS `{creds.database}`"))
    admin.close()


def reset(db: Db) -> None:
    """모든 테이블 비우고 시드 행 복원."""

    def run(cur: Any) -> None:
        for t in TABLES:
            cur.execute(f"DELETE FROM {t}")
        cur.execute("INSERT INTO schema_meta (k, v) VALUES ('schema_version', '6')")
        cur.execute("INSERT INTO id_alloc (name, next_id) VALUES ('utt_id', 1)")

    db.call_with_retry(run)


def export_env(creds: DbCreds, monkeypatch: pytest.MonkeyPatch | None = None) -> dict[str, str]:
    """config db.env_prefix=SSGT_ 가 읽을 환경변수(서브프로세스도 상속)."""
    env = {f"{ENV_PREFIX}HOST": creds.host, f"{ENV_PREFIX}PORT": str(creds.port), f"{ENV_PREFIX}USER": creds.user,
           f"{ENV_PREFIX}PASSWORD": creds.password, f"{ENV_PREFIX}NAME": creds.database}
    for k, v in env.items():
        if monkeypatch is not None:
            monkeypatch.setenv(k, v)
        else:
            os.environ[k] = v
    return env


def mk_config_dict(storage_root: Path, infra_id: str = "test-infra", **over: Any) -> dict:
    """저장소 config.yaml 을 테스트용으로 변형(가짜 백엔드·임시 저장소·작은 할당량)."""
    d = config_dict()
    d["infra"] = {"infra_id": infra_id, "storage_root": str(storage_root)}
    d["db"] = {"env_prefix": ENV_PREFIX, "pool_size": 4, "retry_max_sec": 10}
    d["tts"]["adapter"] = "lib.tts.fake.FakeTTSAdapter"
    d["tts"]["backend_options"] = {"fake": {"rate": 6.0}}
    d["planner"].update({"target_hours_per_speaker": 0.05, "batch_target_audio_sec": 60, "min_batch_audio_sec": 10,
                         "pending_buffer_batches": 2000, "tick_sec": 1, "reclaim_after_sec": 900})
    d["planner"]["pron_punct"] = "off"   # 운영 config.yaml 의 값(periods_qe)과 무관하게 종전 거동으로 시작 — 부호 치환 시험은 planner__pron_punct 로 명시한다
    d["synth_worker"].update({"sub_batch_size": 4, "poll_interval_sec": 0.2, "heartbeat_interval_sec": 1,
                              "grace_budget_sec": 30})
    d["slurm"]["signal_grace_sec"] = 120
    for k, v in over.items():
        sec, _, key = k.partition("__")
        if key:
            d[sec][key] = v
        else:
            d[sec] = v
    return d


def write_config(path: Path, d: dict) -> tuple[Path, AppConfig]:
    """dict → YAML 파일 + AppConfig."""
    text = yaml.safe_dump(d, allow_unicode=True, sort_keys=False)
    path.write_text(text, encoding="utf-8")
    return path, parse_config(text)


def write_refs(dirpath: Path, n: int, prefix: str = "spk") -> Path:
    """refs.jsonl (화자 선별 산출물 형태 — ref_speaker_id·ref_audio·ref_text·source)."""
    dirpath.mkdir(parents=True, exist_ok=True)
    lines = []
    for i in range(n):
        audio = write_ref_audio(dirpath / f"{prefix}{i}.flac")
        lines.append(json.dumps({"ref_speaker_id": f"{prefix}{i}", "ref_audio": str(audio),
                                 "ref_text": f"참조 문장 {i} 입니다.", "source": "test", "batch": 1},
                                ensure_ascii=False))
    p = dirpath / "refs.jsonl"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def write_texts(path: Path, n: int, start: int = 0, syllables: tuple[int, ...] = (6, 18, 45, 75, 105)) -> Path:
    """구간 0~4 에 고르게 걸리는 JSONL 텍스트 n 줄(A-02 형식)."""
    rows = []
    for i in range(start, start + n):
        n_syl = syllables[i % len(syllables)] + (i // len(syllables)) % 3
        rows.append(json.dumps({"text_id": f"t{i}", "text": make_text(n_syl), "type": None}, ensure_ascii=False))
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


@pytest.fixture(scope="session")
def schema_db():
    """세션 공용 임시 DB. DB_TEST_* 없으면 skip."""
    if server_creds() is None:
        pytest.skip("DB_TEST_HOST 미설정 — 통합 테스트는 src/tests/run_with_mysql.sh 로 실행")
    db, creds = create_database()
    yield db, creds
    drop_database(db, creds)


@pytest.fixture
def mdb(schema_db, monkeypatch):
    """테스트마다 비운 DB(+SSGT_ 환경변수)."""
    db, creds = schema_db
    reset(db)
    export_env(creds, monkeypatch)
    return db


@pytest.fixture
def fresh_db(monkeypatch):
    """테스트 전용 새 DB(파티션 변경 등 격리가 필요한 경우)."""
    if server_creds() is None:
        pytest.skip("DB_TEST_HOST 미설정")
    db, creds = create_database()
    export_env(creds, monkeypatch)
    yield db
    drop_database(db, creds)
