"""시운전 정리 — type 접두(기본 `trial`)가 붙은 텍스트로 만든 배치·발화·점수·파일·샤드 등록을 지운다.

    python -m scripts.purge_trial --config config.yaml [--env-file .env] [--prefix trial] [--confirm]

기본은 **dry-run**: 읽기 전용 세션(`transaction_read_only=1`, 스냅샷 1개)으로 지울 행 수(표별)·파일 수·용량·집계 변화만
출력하고 아무것도 바꾸지 않는다(쓰기를 시도하면 MySQL 이 거부한다 — 코드 경로가 아니라 세션이 보증). 실제 삭제는 `--confirm` 때만.

지우는 것  : utterances · batches(대상 텍스트로 만든 것 전부) · 그 파일(DB 에 적힌 경로만) · text_shards(파일명이 접두로 시작하는 샤드의
            등록 행) · 집계표에서 그 몫(건드린 agg_speaker_bin 키·agg_worker_hourly 행을 **남은 원장 합계로 다시 계산** ·
            배치가 안 남은 시간 행은 삭제 · agg_daily 재계산) · planner_stats·planner_reuse(남은 샤드 기준으로 다시 맞춘다 — 아래) ·
            speaker_text_used(지운 발화의 (화자, text_id) 읽은 기록 — 아래 R17) · utt_failures(지운 발화의 실패 행 — 아래 v5).
지우지 않는 것: speakers(화자·참조 음성 BLOB) · gen_configs · id_alloc · workers 행(current_batch_id 만 비운다) · 텍스트 샤드 **원본 파일**
            (옵션도 없다 — 사람이 직접) · 접두가 다른 type 의 모든 것.

안전 규칙
- 거부(exit 4): 살아 있는 작업자(workers.last_heartbeat 가 `--alive-sec` 이내이고 state≠stopped — planner 포함) · planner advisory lock 보유 ·
  synth_running/qc_running 배치 · QC 단계(qc_done/qc_failed) 대상 배치 · 시운전·일반 텍스트가 한 배치에 섞인 배치 · 위험 경로.
  정지(`slurm/graceful_stop.sh`, planner `docker compose stop planner`) 뒤에 다시 실행한다.
- 파일은 **DB 에 기록된 경로만** 지운다(디렉터리 스캔 없음). 경로는 `[<하위폴더>/]<화자>/<배치>/<발화>.flac` 형태만 허용하고,
  storage_root 밖·심볼릭 링크(경로 중간 포함)·일반 파일이 아닌 것은 거부한다(하나라도 있으면 아무것도 지우지 않고 exit 4).
  옛 위치(storage_root 바로 아래 `spk…/…`)와 새 위치(`audio/spk…/…`)는 둘 다 storage_root 상대라 같은 코드로 처리한다.
  지운 뒤 **빈 폴더만** `rmdir`(배치 폴더 → 화자 폴더. storage_root·하위 폴더 자체는 건드리지 않는다).
  **실패한 소리 보관 파일(v6 — `utt_failures.audio_path`, `_failed_audio/<화자>/<배치>/<발화>.flac`)도 같은 규칙으로 지운다**: 지울 발화의 실패 행이 가리키는 경로를 계획에 넣고(같은 검사),
  「이미 없음」·재검사·빈 폴더 정리도 합성 파일과 같다. `_failed_audio` 폴더 자체는 남긴다. 열이 없는 DB(v5)에서는 건너뛴다.
- 순서: ① DB 에서 목록 확정(읽기 전용 스냅샷 — 집계가 이미 원장과 어긋난 키가 있으면 여기서 거부(exit 4)해 파일을 지우기 전에 멈춘다)
  ② 파일 삭제 ③ DB 한 트랜잭션(잠금 재확인 → 행 삭제 → 건드린 집계 재계산 → 원장 대조 → 커밋).
  ②와 ③ 사이에 죽어도 DB 가 목록을 그대로 갖고 있어 다시 실행하면 이어서 끝난다(없는 파일은 「이미 없음」). 반대 순서(DB 먼저)는 죽으면
  지울 파일의 경로를 잃어 디렉터리 스캔 없이는 복구할 수 없다. 멱등: 두 번째 실행은 대상 0 → 아무것도 안 한다.
- 집계는 **차감하지 않고 다시 계산한다**(정본 = 원장): 건드린 (화자, 구간)의 agg_speaker_bin 6열은 남은 utterances·batches 합으로, 건드린
  (시, 작업자)의 agg_worker_hourly 는 남은 batches 합으로 덮어쓴다. 차감 방식은 FLOAT 열(utterances.duration_sec·batches.audio_sec·
  cheap_pass_sec)의 float32 반올림과 읽기 정밀도(pymysql 텍스트 프로토콜은 FLOAT 를 6자리로 준다)가 쌓여 대조가 깨졌다(PT-01).
  덮어쓰기는 같은 SQL SUM 을 쓰므로 어긋날 수 없다(비는 키는 정확히 0).
- 집계 귀속(새 planner — 한 배치에 길이 구간이 섞인다. 정본 `repo.split_est`·`repo.commit_synth`): planned_sec·synth_sec·synth_utts·synth_syllables 는
  **발화의 bin_id** 별, file_bytes·cheap_pass_unqc_sec 는 **batches.bin_id**(첫 발화의 구간 = 배치 단위 값의 적립 구간)에 올라가 있다. 그래서 배치 하나가
  건드리는 (화자, 구간) 키는 배치 구간 하나가 아니라 **발화 구간 전부 + 배치 구간**이다. 계획·재계산·대조 모두 이 귀속을 따른다.
- planner_stats(`cursor_baseline`·`texts_assigned`·`texts_invalid`): 시운전 배치·샤드 행을 지우면 통계가 지워진 데이터를 가리켜 모니터의 「버림」
  (SUM(cursor_line) − baseline − 배정 − 무효)이 틀어진다. 같은 트랜잭션에서 **재설정**한다 — baseline = 남은 샤드 커서 합, 배정·무효 = 0
  (planner 가 새 통계 행을 만들 때 쓰는 값과 같다). 감산이 아닌 이유: 지울 발화가 배정 통계에 들었는지 baseline(이전 판 소비분)에 들었는지 DB 가
  기록하지 않아 감산은 정확할 수 없다. 잃는 것: 정리 이전의 배정·무효 **누적 표시**(dry-run 이 전·후를 보여 준다). 통계 행이 없거나(새 planner 가 한 번도
  안 돈 곳) 표가 없으면(스키마 v2) 건드리지 않는다.
- **읽은 기록(speaker_text_used — R17 v4)**: 지운 발화의 (화자, text_id) 행도 같은 트랜잭션에서 지운다 — 남기면 그 화자는 지운 문장을 영영 다시 못 받는다(「읽은 적 없는데 읽었다고 기록됨」).
  키는 발화의 text_id 에서 `lib.text.text_key` 로 다시 계산한다(DB 에 적힌 값만 쓴다). 삭제 행 수가 계획(dry-run 스냅샷에서 센 기존 행 수)과 다르면 PurgeAbort(롤백).
  소진 표시(speaker_keys.exh_lines)는 줄 수 합이 바뀌므로 전부 지운다(다음 tick 에 필요하면 다시 판정). planner_reuse.texts_dup_skipped 는 planner_stats 와 같이 0 으로 재설정한다.
  표가 없는 DB(스키마 v3 이하)에서는 이 단계를 건너뛴다.
- **실패 행(utt_failures — v5)**: 지운 발화의 실패 행도 같은 트랜잭션에서 지운다 — 남기면 모니터의 실패 탭이 지운 문장을 계속 보여 주고, 재시도 요청이 사라진 발화를 가리킨다.
  재시도 발화는 원본의 type 을 그대로 물려받고 재시도 배치는 (화자, type) 별로 묶이므로 **원래 행과 재시도 발화는 같이 지워진다**. 그런데도 지울 발화를 가리키는 `retry_utt_id` 가
  지우지 **않는** 행에 있으면 거부(exit 4)한다 — 그 행이 존재하지 않는 발화를 가리키게 되므로 사람이 먼저 본다. 삭제 행 수가 계획과 다르면 PurgeAbort(롤백). 표가 없는 DB(v4 이하)에서는 건너뛴다.
- 커밋 전 원장 대조(가드): 건드린 키의 집계가 원장과 같지 않으면 ROLLBACK(exit 5). 허용오차 TOL 의 근거: 집계 열은 DOUBLE 이고 원장
  열은 FLOAT(float32)라, 정리와 무관하게 이미 있는 차이(원 집계는 합성 때 파이썬 double 을 더했다)가 값당 상대 ≤ 2^-24(≈6e-8)다.
  1e-6 은 그 위 여유이고, 재계산한 키는 이 허용 없이도 일치한다.
- agg_worker_hourly.busy_sec 은 원장에 없는 값이라 정확히 다시 계산할 수 없다. 남는 배치가 있는 시간 행은 **비례 배분**한다 —
  새 busy = 기존 busy × 남은 배치의 audio_sec 합 / (남은 + 지운 audio_sec 합) — 같은 작업자·시간대의 처리 속도가 비슷하다는 **추정**이다.
  값은 0 ~ 기존 값 사이에 머물러 일반분이 0 으로 눌리지 않는다. (시각 차 (완료−점유)를 쓰면 DATETIME 이 초 단위라 1초 미만 배치의 몫이
  0 이 돼 일반분이 0 으로 눌린다 — E2E 에서 실제로 관측.)

한계: 대상 배치는 `utterances` 전체 한 번 훑어(GROUP BY batch_id) 찾는다 — 시운전 규모에서만 쓰는 도구다(utterances 가 수억 행이면 느리다).
종료 코드: 0 정상(dry-run·대상 없음 포함) · 2 설정 오류 · 3 DB 불가 · 4 거부 · 5 파일 삭제 오류 또는 원장 대조 실패(DB 는 롤백).
"""

from __future__ import annotations

import argparse
import bisect
import json
import logging
import os
import re
import stat
import sys
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pymysql
import pymysql.cursors

_SRC = str(Path(__file__).resolve().parents[1])
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from lib import repo  # noqa: E402
from lib.config import DbCreds, load_config, load_db_creds  # noqa: E402
from lib.db import Db  # noqa: E402
from lib.errors import ConfigError, DBUnavailable  # noqa: E402
from lib.storage import FAILED_DIR  # noqa: E402
from lib.text import text_key  # noqa: E402

log = logging.getLogger("purge_trial")

EXIT_OK, EXIT_CONFIG, EXIT_DB, EXIT_REFUSED, EXIT_FAILED = 0, 2, 3, 4, 5
PREFIX_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}\Z")      # 빈 접두 = 전부 삭제 → 금지
# 허용 경로: [<하위폴더>/]<화자>/<배치>/<발화>.flac (storage.utt_relpath 가 만드는 형태 그대로)
# + 실패한 소리 보관(`storage.failed_relpath`): `_failed_audio/<화자>/<배치>/<발화>.flac` — 하위폴더 자리에 보관 폴더 이름 하나만 더 허용한다(`_` 로 시작하는 임의 폴더는 여전히 거부)
FILE_RE = re.compile(r"^(?:(?:[A-Za-z0-9][A-Za-z0-9_-]{0,31}|" + FAILED_DIR + r")/)?[A-Za-z0-9_-]{1,64}/[0-9]{1,19}/[0-9]{1,19}\.flac\Z")
BLOCKING_STATUS = ("synth_running", "qc_running")
UNSUPPORTED_STATUS = ("qc_done", "qc_failed")           # QC 단계는 MVP 범위 밖 — 집계 역연산 규칙이 없다
RO_INIT_SQL = "SET SESSION transaction_isolation='REPEATABLE-READ', time_zone='+09:00', transaction_read_only=1"
TOL = 1e-6                                              # e2e_smoke 불변식과 같은 상대 허용오차
CHUNK = 500


class PurgeAbort(RuntimeError):
    """계획 이후 상태가 바뀌었거나 원장 대조가 맞지 않아 중단(DB 롤백)."""


def make_readonly_db(creds: DbCreds, retry_max_sec: float = 30.0) -> Db:
    """읽기 전용 세션 풀 — 이 연결로는 INSERT/UPDATE/DELETE 가 MySQL 에서 거부된다(오류 1792)."""

    def connect() -> Any:
        return pymysql.connect(host=creds.host, port=creds.port, user=creds.user, password=creds.password,
                               database=creds.database, charset="utf8mb4", autocommit=False,
                               cursorclass=pymysql.cursors.DictCursor, connect_timeout=10, read_timeout=900,
                               init_command=RO_INIT_SQL)

    return Db(creds, 1, retry_max_sec, connect=connect)


def chunks(seq: Sequence[Any], n: int = CHUNK) -> Iterator[Sequence[Any]]:
    """seq 를 n 개씩."""
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def _f(x: Any) -> float:
    return float(x) if x is not None else 0.0


def hour_of(dt: datetime) -> datetime:
    """시 단위 절삭(agg_worker_hourly.hour)."""
    return dt.replace(minute=0, second=0, microsecond=0)


# ---------------------------------------------------------------- 파일 검사


@dataclass
class FileEntry:
    """DB 에 기록된 파일 하나의 검사 결과. status: ok(지울 파일) · missing(이미 없음) · refused(위험 — reason)."""

    rel: str
    status: str
    size: int = 0
    reason: str = ""


def inspect_file(root_real: str, rel: str) -> FileEntry:
    """rel(storage_root 상대)을 지워도 되는지 검사한다. 파일시스템은 읽기만 한다(lstat·realpath)."""
    if not FILE_RE.match(rel or ""):
        return FileEntry(rel, "refused", reason="형식 위반(허용: [하위폴더/]화자/배치/발화.flac)")
    path = os.path.join(root_real, rel)
    parent = os.path.dirname(path)
    if os.path.realpath(parent) != parent:
        return FileEntry(rel, "refused", reason="경로 중간에 심볼릭 링크 또는 storage_root 밖으로 빠지는 경로")
    try:
        st = os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return FileEntry(rel, "missing")
    if stat.S_ISLNK(st.st_mode):
        return FileEntry(rel, "refused", reason="심볼릭 링크")
    if not stat.S_ISREG(st.st_mode):
        return FileEntry(rel, "refused", reason="일반 파일이 아님")
    return FileEntry(rel, "ok", size=st.st_size)


# ---------------------------------------------------------------- 계획 (읽기 전용)


@dataclass
class Plan:
    """지울 것의 전체 목록 + 집계 차감량. build_plan 이 읽기 전용 스냅샷에서 만든다."""

    infra_id: str
    prefix: str
    storage_root: str
    blockers: list[str] = field(default_factory=list)
    batch_sigs: dict[int, tuple] = field(default_factory=dict)       # batch_id → (status, n_utts, first, last) — 잠금 재확인용
    ranges: list[tuple[int, int, int]] = field(default_factory=list)  # (batch_id, first_utt_id, last_utt_id)
    batch_status: Counter = field(default_factory=Counter)
    n_utts: int = 0
    utt_status: Counter = field(default_factory=Counter)
    types: Counter = field(default_factory=Counter)
    files: list[FileEntry] = field(default_factory=list)
    shards: list[dict] = field(default_factory=list)
    sb: dict[tuple[str, int], dict[str, float]] = field(default_factory=dict)       # (speaker, bin) → 차감 미리보기량. 키 = 건드린 모든 (화자, 구간): 배치의 발화 구간 전부 + 배치 구간
    hourly: dict[tuple[datetime, str], dict[str, float]] = field(default_factory=dict)  # (hour, worker) → 차감량
    hourly_delete: int = 0
    hourly_update: int = 0
    daily_rows: int = 0
    days: list[date] = field(default_factory=list)
    agg_before: dict[str, float] = field(default_factory=dict)
    speakers: int = 0
    workers_ref: int = 0
    alive_sec: float = 180.0
    stats: dict[str, int] | None = None      # planner_stats 행(없거나 표가 없으면 None) — 정리가 다시 맞추는 대상
    cursor_total: int = 0                    # infra 의 모든 샤드 커서 합(정리 전)
    cursor_removed: int = 0                  # 지울 샤드 행의 커서 합
    reuse_stats: dict[str, int] | None = None  # planner_reuse 행(없거나 표가 없으면 None) — 정리가 0 으로 되돌린다
    used_keys: dict[str, list[int]] = field(default_factory=dict)   # 화자 → 지울 발화의 text_key(읽은 기록 삭제 대상)
    used_rows: int | None = None             # 그 중 speaker_text_used 에 실제로 있는 행 수(표가 없으면 None — 건너뜀)
    failure_rows: int | None = None          # 지울 발화의 utt_failures 행 수(표가 없으면 None — 건너뜀, v5)

    @property
    def empty(self) -> bool:
        """지울 것이 하나도 없다(멱등 — 두 번째 실행)."""
        return not self.ranges and not self.shards

    def agg_after(self) -> dict[str, float]:
        """차감 뒤 agg_speaker_bin 합계 **미리보기**. 실제 정리는 차감이 아니라 재계산이라 이 값과 float32 잔차만큼 다를 수 있다 —
        집계는 음수가 될 수 없으므로 음수 잔차는 0 으로 보인다(PT2-02: 생산 규모 dry-run 에서 cheap_pass 가 -5.2e-05 로 나왔다)."""
        out = dict(self.agg_before)
        for d in self.sb.values():
            for k, v in d.items():
                out[k] = out.get(k, 0.0) - v
        return {k: max(v, 0.0) for k, v in out.items()}

    def stats_preview(self) -> dict[str, dict[str, int]] | None:
        """planner_stats 의 정리 전·후(재설정 — `apply_plan`). 통계 행이 없거나 정리할 것이 없으면 None.

        버림(discarded) = 커서 합 − baseline − 배정 − 무효 − 건너뜀 (모니터의 계산과 같다). 후: baseline = 남은 샤드 커서 합, 배정·무효·건너뜀 = 0 → 버림 0.
        """
        if self.stats is None or self.empty:
            return None
        st = self.stats
        dup = 0 if self.reuse_stats is None else self.reuse_stats["texts_dup_skipped"]
        before = {**st, "discarded": self.cursor_total - st["cursor_baseline"] - st["texts_assigned"] - st["texts_invalid"] - dup}
        after = {"cursor_baseline": self.cursor_total - self.cursor_removed, "texts_assigned": 0, "texts_invalid": 0}
        if self.reuse_stats is not None:
            before["texts_dup_skipped"] = dup
            after["texts_dup_skipped"] = 0
        return {"before": before, "after": after}


def _new_sb() -> dict[str, float]:
    return {"planned_sec": 0.0, "synth_sec": 0.0, "synth_utts": 0, "synth_syllables": 0, "file_bytes": 0,
            "cheap_pass_unqc_sec": 0.0}


def _new_hr() -> dict[str, float]:
    return {"batches": 0, "utt_ok": 0, "utt_fail": 0, "audio_sec": 0.0, "file_bytes": 0}


def find_blockers(cur: Any, infra_id: str, alive_sec: float, check_lock: bool = True) -> list[str]:
    """살아 있는 작업자·planner 잠금·실행 중 배치 — 하나라도 있으면 정리하지 않는다(대상 텍스트와 무관하게 인프라 전체)."""
    out: list[str] = []
    cur.execute("SELECT worker_id, role, node, state, TIMESTAMPDIFF(SECOND, last_heartbeat, NOW()) AS age FROM workers"
                " WHERE infra_id=%s AND state <> 'stopped' AND last_heartbeat >= NOW() - INTERVAL %s SECOND"
                " ORDER BY worker_id", (infra_id, float(alive_sec)))
    ws = cur.fetchall()
    if ws:
        sample = ", ".join(f"{w['worker_id']}({w['role']}/{w['state']}, {w['age']}s 전)" for w in ws[:5])
        out.append(f"살아 있는 작업자 {len(ws)}개 (heartbeat {int(alive_sec)}s 이내): {sample}"
                   f"{' …' if len(ws) > 5 else ''} — 정지 뒤 다시 실행")
    if check_lock:    # confirm 중에는 우리가 그 잠금을 잡고 있으므로 끈다
        cur.execute("SELECT IS_FREE_LOCK(%s) AS free", (f"synth_planner:{infra_id}",))
        if cur.fetchone()["free"] == 0:
            out.append(f"planner 잠금(synth_planner:{infra_id}) 보유 중 — planner 정지 뒤 다시 실행")
    cur.execute("SELECT status, COUNT(*) AS n FROM batches WHERE infra_id=%s AND status IN ('synth_running','qc_running')"
                " GROUP BY status", (infra_id,))
    for r in cur.fetchall():
        out.append(f"{r['status']} 배치 {r['n']}개 — 작업자 정지·회수 뒤 다시 실행")
    return out


def read_planner_stats(cur: Any, infra_id: str, lock: bool = False) -> dict[str, int] | None:
    """planner_stats 행(cursor_baseline·texts_assigned·texts_invalid). 행이 없거나 표가 없으면(스키마 v2 — make db-schema 전) None."""
    try:
        cur.execute("SELECT cursor_baseline, texts_assigned, texts_invalid FROM planner_stats WHERE infra_id=%s"
                    + (" FOR UPDATE" if lock else ""), (infra_id,))
    except pymysql.err.ProgrammingError as e:
        if e.args[0] != 1146:        # ER_NO_SUCH_TABLE 만 「표 없음」이다 — 다른 오류는 숨기지 않는다
            raise
        return None
    r = cur.fetchone()
    return None if r is None else {k: int(v) for k, v in r.items()}


def read_reuse_stats(cur: Any, infra_id: str, lock: bool = False) -> dict[str, int] | None:
    """planner_reuse 행(texts_dup_skipped). 행이 없거나 표가 없으면(스키마 v3 이하) None."""
    try:
        cur.execute("SELECT texts_dup_skipped FROM planner_reuse WHERE infra_id=%s" + (" FOR UPDATE" if lock else ""), (infra_id,))
    except pymysql.err.ProgrammingError as e:
        if e.args[0] != 1146:
            raise
        return None
    r = cur.fetchone()
    return None if r is None else {k: int(v) for k, v in r.items()}


def unique_keys(keys: Sequence[int]) -> list[int]:
    'purge trial'
    return sorted(set(keys))


def count_used_rows(cur: Any, keys_by_speaker: dict[str, list[int]]) -> int | None:
    """지울 발화의 (화자, text_key) 중 speaker_text_used 에 실제로 있는 행 수(키는 화자별로 중복 제거 — `unique_keys`). 표가 없으면 None."""
    try:
        cur.execute("SELECT 1 AS x FROM speaker_text_used LIMIT 1")
    except pymysql.err.ProgrammingError as e:
        if e.args[0] != 1146:
            raise
        return None
    n = 0
    for spk, keys in keys_by_speaker.items():
        cur.execute("SELECT speaker_no FROM speaker_keys WHERE speaker_id=%s", (spk,))
        row = cur.fetchone()
        if row is None:
            continue
        for part in chunks(unique_keys(keys)):
            cur.execute("SELECT COUNT(*) AS n FROM speaker_text_used WHERE speaker_no=%s AND text_key IN (" + ",".join(["%s"] * len(part)) + ")",
                        (int(row["speaker_no"]), *part))
            n += int(cur.fetchone()["n"])
    return n


def _in_ranges(starts: list[int], ends: list[int], x: int) -> bool:
    """x 가 정렬된 겹치지 않는 구간 [starts[i], ends[i]] 중 하나에 드는가."""
    i = bisect.bisect_right(starts, x) - 1
    return i >= 0 and x <= ends[i]


def count_failure_rows(cur: Any, ranges: Sequence[tuple[int, int, int]]) -> tuple[int | None, list[int]]:
    """지울 발화 범위 안의 utt_failures 행 수와, **지우지 않는** 행인데 지울 발화를 `retry_utt_id` 로 가리키는 행의 utt_id 목록.

    표가 없으면 (None, []). utt_failures 는 실패 건수만큼의 작은 표라 한 번에 읽어 메모리에서 대조한다.
    """
    try:
        cur.execute("SELECT utt_id, retry_utt_id FROM utt_failures")
    except pymysql.err.ProgrammingError as e:
        if e.args[0] != 1146:
            raise
        return None, []
    iv = sorted((first, last) for _b, first, last in ranges)
    starts, ends = [a for a, _ in iv], [b for _, b in iv]
    n, dangling = 0, []
    for r in cur.fetchall():
        mine = _in_ranges(starts, ends, int(r["utt_id"]))
        n += mine
        if not mine and r["retry_utt_id"] is not None and _in_ranges(starts, ends, int(r["retry_utt_id"])):
            dangling.append(int(r["utt_id"]))
    return n, dangling


def failure_audio_paths(cur: Any, ranges: Sequence[tuple[int, int, int]]) -> list[str]:
    """지울 발화 범위 안의 utt_failures 행이 가리키는 **보관 파일 경로**(audio_path, v6) — 중복 없이 정렬. 표나 열이 없으면(v4·v5) [].

    utt_failures 는 실패 건수만큼의 작은 표라 `count_failure_rows` 처럼 한 번에 읽어 메모리에서 대조한다.
    """
    try:
        cur.execute("SELECT utt_id, audio_path FROM utt_failures WHERE audio_path IS NOT NULL")
    except pymysql.err.ProgrammingError as e:
        if e.args[0] != 1146:
            raise
        return []
    except pymysql.err.OperationalError as e:
        if e.args[0] != 1054:   # 열 없음(v5 DB — 이행 전)
            raise
        return []
    iv = sorted((first, last) for _b, first, last in ranges)
    starts, ends = [a for a, _ in iv], [b for _, b in iv]
    return sorted({str(r["audio_path"]) for r in cur.fetchall() if _in_ranges(starts, ends, int(r["utt_id"]))})


def _match_expr() -> str:
    """type 접두 일치(대소문자·결합 구분 없이 바이트 비교, NULL 은 불일치)."""
    return "(type IS NOT NULL AND BINARY LEFT(type, CHAR_LENGTH(%s)) = BINARY %s)"


def build_plan(cur: Any, infra_id: str, prefix: str, storage_root: str, alive_sec: float,
               shard_prefix: str | None = None) -> Plan:
    """읽기만 한다. cur 는 읽기 전용 스냅샷 트랜잭션의 커서여야 한다(dry-run 은 make_readonly_db)."""
    if not PREFIX_RE.match(prefix or ""):
        raise ValueError(f"--prefix 형식 위반: {prefix!r} ([A-Za-z0-9_-]{{1,32}})")
    plan = Plan(infra_id, prefix, storage_root, alive_sec=alive_sec)
    plan.blockers += find_blockers(cur, infra_id, alive_sec)

    # 1) 대상 배치 = 접두에 맞는 발화가 하나라도 있는 배치. 일반 텍스트가 섞인 배치는 거부.
    cur.execute(f"SELECT batch_id, COUNT(*) AS n, SUM(CASE WHEN {_match_expr()} THEN 1 ELSE 0 END) AS m"
                " FROM utterances WHERE infra_id=%s GROUP BY batch_id HAVING m > 0 ORDER BY batch_id",
                (prefix, prefix, infra_id))
    groups = cur.fetchall()
    mixed = [int(g["batch_id"]) for g in groups if int(g["n"]) != int(g["m"])]
    if mixed:
        plan.blockers.append(f"시운전·일반 텍스트가 한 배치에 섞임 {len(mixed)}개 (예: {mixed[:5]}) — 배치째 지울 수 없다. 사람 판단 필요")
    expect_n = {int(g["batch_id"]): int(g["n"]) for g in groups}
    ids = sorted(expect_n)

    # 2) 배치 행
    batches: dict[int, dict] = {}
    for part in chunks(ids):
        cur.execute("SELECT batch_id, speaker_id, bin_id, status, CAST(est_audio_sec AS DOUBLE) AS est, n_utts, first_utt_id,"
                    " last_utt_id, worker_id, synth_done_at, CAST(audio_sec AS DOUBLE) AS audio_sec, file_bytes, n_ok, n_failed,"
                    " CAST(cheap_pass_sec AS DOUBLE) AS cheap_pass_sec FROM batches WHERE infra_id=%s AND batch_id IN (" + ",".join(["%s"] * len(part)) + ")",
                    (infra_id, *part))
        for r in cur.fetchall():
            batches[int(r["batch_id"])] = r
    lost = [i for i in ids if i not in batches]
    if lost:
        plan.blockers.append(f"batches 행이 없는 발화 배치 {len(lost)}개 (예: {lost[:5]}) — 원장 불일치")
    for bid in ids:
        b = batches.get(bid)
        if b is None:
            continue
        st = b["status"]
        plan.batch_status[st] += 1
        if st in UNSUPPORTED_STATUS:
            plan.blockers.append(f"batch {bid}: QC 단계({st}) — 이 도구는 합성 단계까지만 역연산한다")
        elif st in BLOCKING_STATUS:
            plan.blockers.append(f"batch {bid}: {st}")
        elif st == "synthesized" and (b["synth_done_at"] is None or not b["worker_id"]):
            plan.blockers.append(f"batch {bid}: synthesized 인데 synth_done_at/worker_id 가 없다 — 집계 시각 키를 알 수 없다")
        plan.batch_sigs[bid] = (st, int(b["n_utts"]), int(b["first_utt_id"]), int(b["last_utt_id"]))
        plan.ranges.append((bid, int(b["first_utt_id"]), int(b["last_utt_id"])))

    # 3) 배치별 발화(PK 범위 점조회) → 파일 목록·집계 차감량
    root_real = os.path.realpath(storage_root)
    seen_files: set[str] = set()
    for bid, first, last in plan.ranges:
        b = batches[bid]
        cur.execute("SELECT utt_id, status, type, text_id, filepath, bin_id, CAST(est_sec AS DOUBLE) AS est_sec,"
                    " CAST(duration_sec AS DOUBLE) AS duration_sec, n_syllables FROM utterances"
                    " WHERE utt_id BETWEEN %s AND %s AND batch_id=%s", (first, last, bid))
        us = cur.fetchall()
        if len(us) != expect_n[bid]:
            plan.blockers.append(f"batch {bid}: 발화 범위 조회 {len(us)}행 ≠ 배치 발화 {expect_n[bid]}행 — 원장 불일치")
        # 집계 귀속(정본: repo.split_est · repo.commit_synth): planned·synth_* 는 **발화의 구간**별, file_bytes·cheap 는 **배치 구간**(batches.bin_id).
        # 새 planner 는 한 배치에 구간을 섞으므로 배치 하나가 여러 (화자, 구간) 키를 건드린다.
        spk = b["speaker_id"]

        def sbk(bin_id: Any, spk: str = spk) -> dict[str, float]:
            return plan.sb.setdefault((spk, int(bin_id)), _new_sb())

        d = sbk(b["bin_id"])
        plan.used_keys.setdefault(spk, []).extend(text_key(u["text_id"]) for u in us)
        for u in us:
            sbk(u["bin_id"])
        ok_utts = [u for u in us if u["status"] == "synthesized"]
        plan.n_utts += len(us)
        for u in us:
            plan.utt_status[u["status"]] += 1
            plan.types[u["type"]] += 1
            fp = u["filepath"]
            if fp and fp not in seen_files:
                seen_files.add(fp)
                plan.files.append(inspect_file(root_real, fp))
            elif u["status"] == "synthesized" and not fp:
                plan.blockers.append(f"utt {u['utt_id']}: synthesized 인데 filepath 가 없다")
        if b["status"] == "pending":
            for bn, e in repo.split_est(_f(b["est"]), [(int(u["bin_id"]), _f(u["est_sec"])) for u in us]).items():
                sbk(bn)["planned_sec"] += e
        elif b["status"] == "synthesized":
            for u in ok_utts:
                k = sbk(u["bin_id"])
                k["synth_sec"] += _f(u["duration_sec"])
                k["synth_utts"] += 1
                k["synth_syllables"] += int(u["n_syllables"])
            d["file_bytes"] += int(b["file_bytes"] or 0)
            d["cheap_pass_unqc_sec"] += _f(b["cheap_pass_sec"])
            if b["synth_done_at"] is not None and b["worker_id"]:
                h = plan.hourly.setdefault((hour_of(b["synth_done_at"]), b["worker_id"]), _new_hr())
                h["batches"] += 1
                h["utt_ok"] += int(b["n_ok"] or 0)
                h["utt_fail"] += int(b["n_failed"] or 0)
                h["audio_sec"] += _f(b["audio_sec"])
                h["file_bytes"] += int(b["file_bytes"] or 0)
    # (아래 위험 경로 거부 검사보다 **앞에서** 계획에 넣는다 — 뒤에 넣으면 거부 대상이 막지 못하고 지나간다)
    for rel in failure_audio_paths(cur, plan.ranges):   # v6 — 실패한 소리 보관 파일(합성 파일과 같은 검사·같은 삭제 경로)
        if rel not in seen_files:
            seen_files.add(rel)
            plan.files.append(inspect_file(root_real, rel))
    for f in plan.files:
        if f.status == "refused":
            plan.blockers.append(f"위험 경로 거부: {f.rel!r} — {f.reason}")

    # 4) 샤드 등록 행(파일명이 접두로 시작) — 원본 파일은 건드리지 않는다
    sp = shard_prefix if shard_prefix is not None else prefix
    cur.execute("SELECT shard_id, uri, n_lines, cursor_line, status FROM text_shards WHERE infra_id=%s ORDER BY shard_id",
                (infra_id,))
    all_shards = [dict(r) for r in cur.fetchall()]
    plan.shards = [r for r in all_shards if os.path.basename(r["uri"]).startswith(sp)]
    plan.cursor_total = sum(int(r["cursor_line"]) for r in all_shards)
    plan.cursor_removed = sum(int(r["cursor_line"]) for r in plan.shards)
    plan.stats = read_planner_stats(cur, infra_id)
    plan.reuse_stats = read_reuse_stats(cur, infra_id)
    plan.used_rows = count_used_rows(cur, plan.used_keys)   # 표가 없으면 None(건너뜀) — 지울 발화가 없어도 표 유무를 본다
    plan.failure_rows, dangling = count_failure_rows(cur, plan.ranges)   # v5 — 표가 없으면 None(건너뜀)
    if dangling:
        plan.blockers.append(f"지우지 않는 실패 행 {len(dangling)}건이 지울 발화를 재시도 발화로 가리킨다 (utt_id 예: {dangling[:5]}) — 먼저 확인")

    # 5) 집계 변화 미리보기: hourly 삭제/갱신, daily 영향, speaker_bin 합계
    for (hour, worker), delta in plan.hourly.items():
        cur.execute("SELECT batches FROM agg_worker_hourly WHERE hour=%s AND worker_id=%s", (hour, worker))
        row = cur.fetchone()
        if row is None or int(row["batches"]) < int(delta["batches"]):
            plan.blockers.append(f"agg_worker_hourly ({hour:%Y-%m-%d %H}시, {worker}) 행이 없거나 batches 가 모자란다 — 원장 불일치")
        elif int(row["batches"]) == int(delta["batches"]):
            plan.hourly_delete += 1
        else:
            plan.hourly_update += 1
    plan.days = sorted({h.date() for (h, _w) in plan.hourly})
    for d in plan.days:
        cur.execute("SELECT COUNT(*) AS n FROM agg_daily WHERE infra_id=%s AND day=%s", (infra_id, d))
        plan.daily_rows += int(cur.fetchone()["n"])
    cur.execute("SELECT COALESCE(SUM(planned_sec),0) AS planned_sec, COALESCE(SUM(synth_sec),0) AS synth_sec,"
                " COALESCE(SUM(synth_utts),0) AS synth_utts, COALESCE(SUM(synth_syllables),0) AS synth_syllables,"
                " COALESCE(SUM(file_bytes),0) AS file_bytes, COALESCE(SUM(cheap_pass_unqc_sec),0) AS cheap_pass_unqc_sec"
                " FROM agg_speaker_bin WHERE infra_id=%s", (infra_id,))
    plan.agg_before = {k: float(v) for k, v in cur.fetchone().items()}
    cur.execute("SELECT COUNT(*) AS n FROM speakers")
    plan.speakers = int(cur.fetchone()["n"])
    if ids:
        for part in chunks(ids):
            cur.execute("SELECT COUNT(*) AS n FROM workers WHERE infra_id=%s AND current_batch_id IN ("
                        + ",".join(["%s"] * len(part)) + ")", (infra_id, *part))
            plan.workers_ref += int(cur.fetchone()["n"])
    # 6) 사전 대조: 건드릴 키의 집계가 지금 원장과 이미 어긋나 있으면 거부한다 — 어긋남을 파일을 지운 뒤(되돌릴 수 없는 때)에 알면 늦다
    pre = ledger_mismatches(cur, infra_id, list(plan.sb), list(plan.hourly))
    if pre:
        plan.blockers.append(f"정리 전부터 집계가 원장과 어긋난 키 {len(pre)}건 (예: {' | '.join(pre[:3])}) — 원인을 먼저 확인")
    return plan


# ---------------------------------------------------------------- 원장 합계 · 대조

SB_COLS = ("planned_sec", "synth_sec", "synth_utts", "synth_syllables", "file_bytes", "cheap_pass_unqc_sec")


def ledger_speaker_bins(cur: Any, infra_id: str, keys: Sequence[tuple[str, int]]) -> dict[tuple[str, int], dict[str, float]]:
    """(화자, 구간) 키별 원장 합계(agg_speaker_bin 의 6열에 대응). 원장에 없는 키는 전부 0.

    **귀속**(정본 repo.split_est·repo.commit_synth): planned_sec=pending·synth_running 배치의 추정 길이를 **발화의 구간별**로 나눈 몫 ·
    synth_sec/utts/syllables=구간별 합성 성공 발화 · file_bytes·cheap_pass=synthesized 배치를 **batches.bin_id** 에(배치 단위 값).
    FLOAT 열은 SQL 에서 합산(DOUBLE)해 받는다 — 파이썬에서 읽어 더하지 않는다(planned 만 배치별 split_est 라 파이썬에서 더한다).
    """
    zero = {"planned_sec": 0.0, "synth_sec": 0.0, "synth_utts": 0, "synth_syllables": 0, "file_bytes": 0, "cheap_pass_unqc_sec": 0.0}
    out = {k: dict(zero) for k in keys}
    for part in chunks(sorted({k[0] for k in keys})):
        ph = ",".join(["%s"] * len(part))
        cur.execute("SELECT speaker_id, bin_id, SUM(duration_sec) AS s, COUNT(*) AS n, SUM(n_syllables) AS syl FROM utterances"
                    f" WHERE speaker_id IN ({ph}) AND infra_id=%s AND status='synthesized' GROUP BY speaker_id, bin_id",
                    (*part, infra_id))
        for r in cur.fetchall():
            k = (r["speaker_id"], int(r["bin_id"]))
            if k in out:
                out[k].update(synth_sec=_f(r["s"]), synth_utts=int(r["n"]), synth_syllables=int(r["syl"] or 0))
        cur.execute("SELECT speaker_id, bin_id,"
                    " SUM(CASE WHEN status='synthesized' THEN COALESCE(cheap_pass_sec,0) ELSE 0 END) AS cheap,"
                    " SUM(CASE WHEN status='synthesized' THEN COALESCE(file_bytes,0) ELSE 0 END) AS fb"
                    f" FROM batches WHERE speaker_id IN ({ph}) AND infra_id=%s GROUP BY speaker_id, bin_id",
                    (*part, infra_id))
        for r in cur.fetchall():
            k = (r["speaker_id"], int(r["bin_id"]))
            if k in out:
                out[k].update(cheap_pass_unqc_sec=_f(r["cheap"]), file_bytes=int(r["fb"] or 0))
        # planned 는 발화의 구간별 — 배치 하나가 여러 구간에 걸칠 수 있다(repo.split_est: 단일 구간이면 batches.est_audio_sec 그대로, 섞였으면 구간별 f32 합)
        cur.execute("SELECT batch_id, speaker_id, CAST(est_audio_sec AS DOUBLE) AS est, first_utt_id, last_utt_id FROM batches"
                    f" WHERE speaker_id IN ({ph}) AND infra_id=%s AND status IN ('pending','synth_running')", (*part, infra_id))
        for b in cur.fetchall():
            cur.execute("SELECT bin_id, CAST(est_sec AS DOUBLE) AS e FROM utterances WHERE utt_id BETWEEN %s AND %s AND batch_id=%s",
                        (b["first_utt_id"], b["last_utt_id"], b["batch_id"]))
            for bn, e in repo.split_est(float(b["est"]), [(int(u["bin_id"]), float(u["e"])) for u in cur.fetchall()]).items():
                if (b["speaker_id"], bn) in out:
                    out[(b["speaker_id"], bn)]["planned_sec"] += e
    return out


def ledger_mismatches(cur: Any, infra_id: str, sb_keys: Sequence[tuple[str, int]] | None = None,
                      hourly_keys: Sequence[tuple[datetime, str]] | None = None) -> list[str]:
    """집계표 == 원장 SUM 대조(어긋난 항목 설명 목록, 비면 일치). keys 를 주면 그 키만, None 이면 전체(테스트·사후 감사).

    agg_speaker_bin : `ledger_speaker_bins` 의 6열 중 synth_sec·planned_sec·cheap_pass 는 상대 TOL, 나머지는 정수 일치.
    agg_worker_hourly: (시, 작업자)별 batches·utt_ok·utt_fail·audio_sec·file_bytes = Σ synthesized 배치. busy_sec 은 원장에 없어 대조하지 않는다.
    """
    bad: list[str] = []
    cur.execute("SELECT speaker_id, bin_id, planned_sec, synth_sec, synth_utts, synth_syllables, file_bytes, cheap_pass_unqc_sec"
                " FROM agg_speaker_bin WHERE infra_id=%s", (infra_id,))
    agg = {(r["speaker_id"], int(r["bin_id"])): r for r in cur.fetchall()}
    keys = list(agg) if sb_keys is None else list(sb_keys)
    led = ledger_speaker_bins(cur, infra_id, keys)
    for k in keys:
        a = agg.get(k)
        v = led[k]
        if a is None:
            if any(v[c] for c in ("synth_sec", "synth_utts", "planned_sec", "file_bytes")):
                bad.append(f"agg_speaker_bin {k}: 행이 없는데 원장에 값이 있다")
            continue
        for name in ("synth_sec", "planned_sec", "cheap_pass_unqc_sec"):
            av, lv = _f(a[name]), v[name]
            if abs(av - lv) > TOL * max(1.0, abs(av), abs(lv)):
                bad.append(f"agg_speaker_bin {k} {name}: 집계 {av} ≠ 원장 {lv}")
        for name in ("synth_utts", "synth_syllables", "file_bytes"):
            if int(a[name]) != v[name]:
                bad.append(f"agg_speaker_bin {k} {name}: 집계 {int(a[name])} ≠ 원장 {v[name]}")

    cur.execute("SELECT hour, worker_id, batches, utt_ok, utt_fail, audio_sec, file_bytes FROM agg_worker_hourly"
                " WHERE infra_id=%s AND role='synth'", (infra_id,))
    hagg = {(r["hour"], r["worker_id"]): r for r in cur.fetchall()}
    cur.execute("SELECT DATE_FORMAT(synth_done_at, '%%Y-%%m-%%d %%H:00:00') AS h, worker_id, COUNT(*) AS n, SUM(n_ok) AS ok,"
                " SUM(n_failed) AS fail, SUM(audio_sec) AS sec, SUM(file_bytes) AS fb FROM batches"
                " WHERE infra_id=%s AND status='synthesized' AND synth_done_at IS NOT NULL GROUP BY h, worker_id",
                (infra_id,))
    hled = {(datetime.strptime(r["h"], "%Y-%m-%d %H:%M:%S"), r["worker_id"]): r for r in cur.fetchall()}
    hkeys = sorted(set(hagg) | set(hled)) if hourly_keys is None else list(hourly_keys)
    for k in hkeys:
        a, ldg = hagg.get(k), hled.get(k)
        if ldg is None:
            if a is not None:
                bad.append(f"agg_worker_hourly {k[0]:%Y-%m-%d %H}시 {k[1]}: 원장에 배치가 없는데 집계 행이 남았다")
            continue
        if a is None:
            bad.append(f"agg_worker_hourly {k[0]:%Y-%m-%d %H}시 {k[1]}: 원장에 배치가 있는데 집계 행이 없다")
            continue
        for name, av, lv in (("batches", int(a["batches"]), int(ldg["n"])), ("utt_ok", int(a["utt_ok"]), int(ldg["ok"] or 0)),
                             ("utt_fail", int(a["utt_fail"]), int(ldg["fail"] or 0)),
                             ("file_bytes", int(a["file_bytes"]), int(ldg["fb"] or 0))):
            if av != lv:
                bad.append(f"agg_worker_hourly {k[0]:%Y-%m-%d %H}시 {k[1]} {name}: 집계 {av} ≠ 원장 {lv}")
        if abs(_f(a["audio_sec"]) - _f(ldg["sec"])) > TOL * max(1.0, _f(a["audio_sec"])):
            bad.append(f"agg_worker_hourly {k[0]:%Y-%m-%d %H}시 {k[1]} audio_sec: 집계 {a['audio_sec']} ≠ 원장 {ldg['sec']}")
    return bad


# ---------------------------------------------------------------- 실행

def delete_files(plan: Plan) -> dict[str, int]:
    """DB 에 기록된 경로만 지우고, 비게 된 배치·화자 폴더만 rmdir. 오류가 있으면 errors>0 (DB 는 건드리지 않는다)."""
    root_real = os.path.realpath(plan.storage_root)
    out = {"deleted": 0, "already_gone": 0, "errors": 0, "bytes": 0, "dirs_removed": 0}
    dirs: set[str] = set()
    for f in plan.files:
        cur_state = inspect_file(root_real, f.rel)      # 지우기 직전 재검사 — 계획 이후 링크로 바뀐 경우를 막는다
        if cur_state.status == "refused":
            log.error("삭제 직전 재검사에서 거부: %s (%s)", f.rel, cur_state.reason)
            out["errors"] += 1
            continue
        if cur_state.status == "missing":
            out["already_gone"] += 1
        else:
            path = os.path.join(root_real, f.rel)
            try:
                os.unlink(path)
                out["deleted"] += 1
                out["bytes"] += cur_state.size
            except FileNotFoundError:
                out["already_gone"] += 1
            except OSError as e:
                log.error("삭제 실패 %s: %s", path, e)
                out["errors"] += 1
                continue
        batch_dir = os.path.dirname(os.path.join(root_real, f.rel))
        dirs.add(batch_dir)
        dirs.add(os.path.dirname(batch_dir))
    if out["errors"] == 0:
        for d in sorted(dirs, key=len, reverse=True):     # 깊은 폴더부터. rmdir 은 비어 있을 때만 성공한다
            if d == root_real or not d.startswith(root_real + os.sep):
                continue
            try:
                os.rmdir(d)
                out["dirs_removed"] += 1
            except OSError:
                pass
    return out


def _recompute_speaker_bins(cur: Any, infra: str, keys: Sequence[tuple[str, int]]) -> None:
    """건드린 (화자, 구간)의 agg_speaker_bin 6열을 남은 원장 합계로 덮어쓴다(비는 키는 0). 차감하지 않는다(PT-01)."""
    led = ledger_speaker_bins(cur, infra, keys)
    for spk, b in keys:
        v = led[(spk, b)]
        cur.execute("UPDATE agg_speaker_bin SET planned_sec=%s, synth_sec=%s, synth_utts=%s, synth_syllables=%s, file_bytes=%s,"
                    " cheap_pass_unqc_sec=%s WHERE speaker_id=%s AND bin_id=%s",
                    (v["planned_sec"], v["synth_sec"], v["synth_utts"], v["synth_syllables"], v["file_bytes"],
                     v["cheap_pass_unqc_sec"], spk, b))


def _recompute_hourly(cur: Any, infra: str, hourly: dict[tuple[datetime, str], dict[str, float]],
                      old_busy: dict[tuple[datetime, str], float]) -> int:
    """건드린 (시, 작업자) 행을 남은 synthesized 배치의 합으로 덮어쓴다. 배치가 안 남았으면 행 삭제(그 개수 반환).

    busy_sec 은 원장에 없어 비례 배분한다: 기존 × 남은 audio_sec / (남은 + 지운 audio_sec) — 일반분이 0 으로 눌리지 않는다(추정).
    """
    n_del = 0
    for (hour, worker), d in hourly.items():
        cur.execute("SELECT COUNT(*) AS n, COALESCE(SUM(n_ok),0) AS ok, COALESCE(SUM(n_failed),0) AS fail, COALESCE(SUM(audio_sec),0) AS sec,"
                    " COALESCE(SUM(file_bytes),0) AS fb"
                    " FROM batches WHERE infra_id=%s AND status='synthesized' AND worker_id=%s"
                    " AND synth_done_at >= %s AND synth_done_at < %s", (infra, worker, hour, hour + timedelta(hours=1)))
        r = cur.fetchone()
        if int(r["n"]) == 0:
            cur.execute("DELETE FROM agg_worker_hourly WHERE hour=%s AND worker_id=%s", (hour, worker))
            n_del += cur.rowcount
            continue
        rem, gone = _f(r["sec"]), float(d["audio_sec"])
        busy = old_busy[(hour, worker)] * rem / (rem + gone) if rem + gone > 0 else old_busy[(hour, worker)]
        cur.execute("UPDATE agg_worker_hourly SET batches=%s, utt_ok=%s, utt_fail=%s, audio_sec=%s, busy_sec=%s, file_bytes=%s"
                    " WHERE hour=%s AND worker_id=%s",
                    (int(r["n"]), int(r["ok"]), int(r["fail"]), _f(r["sec"]), busy, int(r["fb"]), hour, worker))
    return n_del


def apply_plan(cur: Any, plan: Plan) -> dict[str, int]:
    """한 트랜잭션: 잠금 재확인 → 행 삭제 → 건드린 집계 재계산 → 원장 대조. 어긋나면 PurgeAbort(호출 측이 ROLLBACK)."""
    infra = plan.infra_id
    ids = [b for b, _f1, _l in plan.ranges]
    done: dict[str, int] = {}
    # 1) 배치 행 잠금 + 계획 시점과 같은지 재확인(작업자가 점유했거나 상태가 바뀌었으면 중단)
    got: dict[int, tuple] = {}
    for part in chunks(ids):
        cur.execute("SELECT batch_id, status, n_utts, first_utt_id, last_utt_id FROM batches WHERE infra_id=%s AND batch_id IN ("
                    + ",".join(["%s"] * len(part)) + ") FOR UPDATE", (infra, *part))
        for r in cur.fetchall():
            got[int(r["batch_id"])] = (r["status"], int(r["n_utts"]), int(r["first_utt_id"]), int(r["last_utt_id"]))
    if got != plan.batch_sigs:
        diff = sorted(b for b in set(got) | set(plan.batch_sigs) if got.get(b) != plan.batch_sigs.get(b))
        raise PurgeAbort(f"계획 이후 배치가 바뀜 {len(diff)}개 (예: {diff[:5]}) — 정지 상태를 확인하고 다시 실행")
    blockers = find_blockers(cur, infra, plan.alive_sec, check_lock=False)
    if blockers:
        raise PurgeAbort("; ".join(blockers))
    # 2) 건드릴 집계 행 잠금 + 존재 확인 (rowcount 는 「바뀐 행」이라 0 변화면 0 이다 — 존재는 따로 본다). busy_sec 은 재배분에 쓰려고 읽어 둔다
    for spk, b in plan.sb:
        cur.execute("SELECT 1 AS x FROM agg_speaker_bin WHERE speaker_id=%s AND bin_id=%s FOR UPDATE", (spk, b))
        if cur.fetchone() is None:
            raise PurgeAbort(f"agg_speaker_bin ({spk}, {b}) 행이 없다")
    if plan.stats is not None and read_planner_stats(cur, infra, lock=True) is None:
        raise PurgeAbort("planner_stats 행이 계획 이후 사라졌다")
    if plan.reuse_stats is not None and read_reuse_stats(cur, infra, lock=True) is None:
        raise PurgeAbort("planner_reuse 행이 계획 이후 사라졌다")
    old_busy: dict[tuple[datetime, str], float] = {}
    for hour, worker in plan.hourly:
        cur.execute("SELECT busy_sec FROM agg_worker_hourly WHERE hour=%s AND worker_id=%s FOR UPDATE", (hour, worker))
        row = cur.fetchone()
        if row is None:
            raise PurgeAbort(f"agg_worker_hourly ({hour}, {worker}) 행이 없다")
        old_busy[(hour, worker)] = _f(row["busy_sec"])
    # 3) 원장 행 삭제 — utterances 는 PK 범위로(batch_id 인덱스가 없다)
    n_utt = 0
    for bid, first, last in plan.ranges:
        cur.execute("DELETE FROM utterances WHERE utt_id BETWEEN %s AND %s AND batch_id=%s", (first, last, bid))
        n_utt += cur.rowcount
    if n_utt != plan.n_utts:
        raise PurgeAbort(f"utterances 삭제 {n_utt}행 ≠ 계획 {plan.n_utts}행")
    done["utterances"] = n_utt
    n_b = 0
    for part in chunks(ids):
        cur.execute("DELETE FROM batches WHERE infra_id=%s AND batch_id IN (" + ",".join(["%s"] * len(part)) + ")",
                    (infra, *part))
        n_b += cur.rowcount
        cur.execute("UPDATE workers SET current_batch_id=NULL WHERE infra_id=%s AND current_batch_id IN ("
                    + ",".join(["%s"] * len(part)) + ")", (infra, *part))
    if n_b != len(ids):
        raise PurgeAbort(f"batches 삭제 {n_b}행 ≠ 계획 {len(ids)}행")
    done["batches"] = n_b
    n_s = 0
    for s in plan.shards:
        cur.execute("DELETE FROM text_shards WHERE shard_id=%s AND infra_id=%s", (s["shard_id"], infra))
        n_s += cur.rowcount
    done["text_shards"] = n_s
    if plan.used_rows is not None:
        # 읽은 기록(R17): 지운 발화의 (화자, text_key) — 같은 화자가 그 문장을 다시 받을 수 있게. 소진 표시는 줄 수 합이 바뀌어 무효이므로 지운다
        n_u = 0
        for spk, keys in plan.used_keys.items():
            cur.execute("SELECT speaker_no FROM speaker_keys WHERE speaker_id=%s", (spk,))
            row = cur.fetchone()
            if row is None:
                continue
            for part in chunks(unique_keys(keys)):
                cur.execute("DELETE FROM speaker_text_used WHERE speaker_no=%s AND text_key IN (" + ",".join(["%s"] * len(part)) + ")",
                            (int(row["speaker_no"]), *part))
                n_u += cur.rowcount
        if n_u != plan.used_rows:
            raise PurgeAbort(f"speaker_text_used 삭제 {n_u}행 ≠ 계획 {plan.used_rows}행")
        done["speaker_text_used"] = n_u
        cur.execute("UPDATE speaker_keys SET exh_lines=NULL WHERE exh_lines IS NOT NULL")
        done["speaker_keys_exhausted_cleared"] = cur.rowcount
    if plan.failure_rows is not None:
        # 실패 행(v5): 지운 발화의 utt_failures 행 — 실패 탭·재시도 요청이 사라진 발화를 가리키지 않게. PK 범위로
        n_f = 0
        for _bid, first, last in plan.ranges:
            cur.execute("DELETE FROM utt_failures WHERE utt_id BETWEEN %s AND %s", (first, last))
            n_f += cur.rowcount
        if n_f != plan.failure_rows:
            raise PurgeAbort(f"utt_failures 삭제 {n_f}행 ≠ 계획 {plan.failure_rows}행")
        done["utt_failures"] = n_f
    if plan.stats is not None:
        # 통계가 지워진 배치·샤드를 가리키지 않게 같은 트랜잭션에서 다시 맞춘다 — 새 행이 만들어질 때와 같은 값(repo._ensure_planner_stats):
        # baseline = 남은 샤드 커서 합, 배정·무효 = 0. 버림(모니터: SUM(cursor_line) − baseline − 배정 − 무효)이 0 으로 남는다.
        cur.execute("UPDATE planner_stats SET cursor_baseline=(SELECT COALESCE(SUM(cursor_line), 0) FROM text_shards WHERE infra_id=%s),"
                    " texts_assigned=0, texts_invalid=0 WHERE infra_id=%s", (infra, infra))
        done["planner_stats_rebased"] = 1
        if plan.reuse_stats is not None:
            cur.execute("UPDATE planner_reuse SET texts_dup_skipped=0 WHERE infra_id=%s", (infra,))
    # 4) 집계 재계산 — 남은 원장이 정본. 시간 행 → (같은 트랜잭션에서) agg_daily 는 hourly 가 정본
    _recompute_speaker_bins(cur, infra, list(plan.sb))
    done["agg_worker_hourly_deleted"] = _recompute_hourly(cur, infra, plan.hourly, old_busy)
    repo.refresh_agg_daily_cur(cur, infra, plan.days)
    # 5) 커밋 전 원장 대조(가드): 건드린 키만
    bad = ledger_mismatches(cur, infra, list(plan.sb), list(plan.hourly))
    if bad:
        raise PurgeAbort("원장 대조 실패 — 롤백: " + " | ".join(bad[:5]) + (f" … 외 {len(bad) - 5}건" if len(bad) > 5 else ""))
    return done


# ---------------------------------------------------------------- 출력

def _fmt_bytes(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024 or unit == "TiB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024
    return f"{n} B"


def render(plan: Plan, mode: str, result: dict | None = None) -> str:
    """사람이 읽는 요약."""
    ok = [f for f in plan.files if f.status == "ok"]
    gone = [f for f in plan.files if f.status == "missing"]
    legacy = sum(1 for f in ok if f.rel.count("/") == 2)
    sub = len(ok) - legacy
    a0, a1 = plan.agg_before, plan.agg_after()
    L = [f"[시운전 정리 · {mode}] infra={plan.infra_id} · type 접두 '{plan.prefix}' · 저장소 {plan.storage_root}"]
    if plan.blockers:
        L.append(f"거부 사유 {len(plan.blockers)}건 (아무것도 지우지 않는다):")
        L += [f"  - {b}" for b in plan.blockers[:20]]
        if len(plan.blockers) > 20:
            L.append(f"  … 외 {len(plan.blockers) - 20}건")
    if plan.empty:
        L.append("지울 대상이 없다(이미 정리됨).")
        return "\n".join(L)
    L.append(f"배치 {len(plan.ranges)}개 (" + ", ".join(f"{k} {v}" for k, v in sorted(plan.batch_status.items())) + f") · 발화 {plan.n_utts}개 ("
             + ", ".join(f"{k} {v}" for k, v in sorted(plan.utt_status.items())) + ")")
    L.append("type 별 발화: " + ", ".join(f"{k} {v}" for k, v in sorted(plan.types.items(), key=lambda kv: str(kv[0]))))
    kept = sum(1 for f in ok if f.rel.startswith(FAILED_DIR + "/"))   # 실패한 소리 보관 파일(v6) — 하위 폴더 몫에서 뺀다
    L.append(f"파일: 지울 것 {len(ok)}개 ({_fmt_bytes(sum(f.size for f in ok))}) — 옛 위치(저장소 바로 아래) {legacy} · 하위 폴더 {sub - kept} · 실패한 소리 보관 {kept}"
             f" / 이미 없음 {len(gone)} / 위험 거부 {sum(1 for f in plan.files if f.status == 'refused')}")
    L.append("지울 DB 행: " + f"utterances {plan.n_utts} · batches {len(plan.ranges)} · text_shards {len(plan.shards)}"
             + f" · agg_worker_hourly {plan.hourly_delete}(행째 삭제, 나머지 {plan.hourly_update}는 재계산)"
             + f" · agg_daily {len(plan.days)}일 재계산(현재 {plan.daily_rows}행)")
    if plan.shards:
        L.append("  샤드 등록 행: " + ", ".join(os.path.basename(s["uri"]) + f"({s['n_lines']}줄, 커서 {s['cursor_line']})" for s in plan.shards[:8])
                 + (" …" if len(plan.shards) > 8 else "") + "  (원본 파일은 지우지 않는다)")
    L.append(f"집계 변화(agg_speaker_bin, 행은 유지 {len(plan.sb)}키 재계산): 합성 시간 {a0['synth_sec'] / 3600:.3f} h → {a1['synth_sec'] / 3600:.3f} h"
             f" · 합성 발화 {int(a0['synth_utts'])} → {int(a1['synth_utts'])} · 파일 용량 {_fmt_bytes(a0['file_bytes'])} → {_fmt_bytes(a1['file_bytes'])}"
             f" · 예정 시간 {a0['planned_sec'] / 3600:.3f} h → {a1['planned_sec'] / 3600:.3f} h")
    sp = plan.stats_preview()
    if sp:
        b, a = sp["before"], sp["after"]
        L.append(f"텍스트 통계(planner_stats)는 남은 샤드 기준으로 다시 맞춘다: baseline {b['cursor_baseline']} → {a['cursor_baseline']}"
                 f" · 배정 {b['texts_assigned']} → 0 · 무효 {b['texts_invalid']} → 0"
                 + (f" · 건너뜀 {b['texts_dup_skipped']} → 0" if "texts_dup_skipped" in b else "") + f" (정리 전 버림 {b['discarded']} → 0)")
    if plan.used_rows is not None:
        L.append(f"읽은 기록(speaker_text_used) {plan.used_rows}행도 지운다(지운 발화의 (화자, text_id) — 그 화자가 그 문장을 다시 받을 수 있게) · 소진 표시는 전부 해제")
    if plan.failure_rows is not None:
        L.append(f"실패 행(utt_failures) {plan.failure_rows}행도 지운다(지운 발화의 실패 기록 — 실패 탭에 남지 않게)")
    L.append(f"유지: speakers {plan.speakers}명(참조 음성 포함) · 텍스트 샤드 원본 파일 · gen_configs")
    if result:
        L.append("실행 결과: " + json.dumps(result, ensure_ascii=False))
    elif mode.startswith("DRY"):
        L.append("→ 실제로 지우려면 같은 명령에 --confirm (make purge-trial CONFIRM=1)")
    return "\n".join(L)


def to_dict(plan: Plan) -> dict[str, Any]:
    """--json 출력."""
    return {"infra_id": plan.infra_id, "prefix": plan.prefix, "blockers": plan.blockers, "batches": len(plan.ranges),
            "batch_status": dict(plan.batch_status), "utterances": plan.n_utts, "utt_status": dict(plan.utt_status),
            "types": {str(k): v for k, v in plan.types.items()},
            "files": dict(Counter(f.status for f in plan.files)), "bytes": sum(f.size for f in plan.files if f.status == "ok"),
            "shards": [s["uri"] for s in plan.shards], "agg_speaker_bin_keys": len(plan.sb),
            "agg_worker_hourly": {"delete": plan.hourly_delete, "update": plan.hourly_update}, "days": [str(d) for d in plan.days],
            "agg_before": plan.agg_before, "agg_after": plan.agg_after(), "planner_stats": plan.stats_preview(),
            "speaker_text_used_rows": plan.used_rows, "utt_failures_rows": plan.failure_rows,
            "speakers_kept": plan.speakers}


def run_plan(creds: DbCreds, infra: str, prefix: str, storage_root: str, alive_sec: float, retry_max_sec: float,
             shard_prefix: str | None = None) -> Plan:
    """읽기 전용 세션·단일 스냅샷 트랜잭션으로 계획을 만든다."""
    ro = make_readonly_db(creds, retry_max_sec)
    try:
        return ro.call_with_retry(lambda cur: build_plan(cur, infra, prefix, storage_root, alive_sec, shard_prefix))
    finally:
        ro.close()


def confirm(creds: DbCreds, plan: Plan, retry_max_sec: float, pool_size: int = 2) -> tuple[int, dict]:
    """실제 삭제. 반환 (exit code, 결과). plan 은 run_plan 결과."""
    db = Db(creds, pool_size, retry_max_sec)
    try:
        if not db.advisory_lock(f"synth_planner:{plan.infra_id}"):    # planner 와 같은 잠금 — 정리 중 새 배치가 생기지 않게
            plan.blockers.append(f"planner 잠금(synth_planner:{plan.infra_id}) 보유 중")
            return EXIT_REFUSED, {}
        blockers = db.call_with_retry(lambda cur: find_blockers(cur, plan.infra_id, plan.alive_sec, check_lock=False))
        if blockers:
            plan.blockers += blockers
            return EXIT_REFUSED, {}
        res: dict[str, Any] = {"files": delete_files(plan)}
        if res["files"]["errors"]:
            return EXIT_FAILED, res
        try:
            res["db"] = db.call_with_retry(lambda cur: apply_plan(cur, plan))
        except PurgeAbort as e:
            res["aborted"] = str(e)
            return EXIT_FAILED, res
        return EXIT_OK, res
    finally:
        db.close()


def main(argv: list[str] | None = None) -> int:
    """CLI. 기본 dry-run, --confirm 이면 삭제."""
    ap = argparse.ArgumentParser(prog="purge_trial", description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--env-file", default=".env")
    ap.add_argument("--prefix", default="trial", help="utterances.type 접두 (기본 trial)")
    ap.add_argument("--shard-prefix", default=None, help="지울 샤드 등록 행의 파일명 접두 (기본 --prefix 와 같다)")
    ap.add_argument("--alive-sec", type=float, default=None, help="이 초 안에 heartbeat 가 있으면 살아 있는 작업자 (기본 config monitoring.dead_after_sec)")
    ap.add_argument("--confirm", action="store_true", help="실제로 삭제한다 (없으면 dry-run)")
    ap.add_argument("--json", action="store_true", help="요약을 JSON 으로 출력")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        cfg = load_config(args.config, env_path=args.env_file)
        creds = load_db_creds(cfg.db.env_prefix)
        if not PREFIX_RE.match(args.prefix):
            raise ConfigError("--prefix", f"[A-Za-z0-9_-]{{1,32}} 형식이어야 한다 (받음: {args.prefix!r})")
    except ConfigError as e:
        log.error("설정 오류: %s", e)
        return EXIT_CONFIG
    alive = float(args.alive_sec if args.alive_sec is not None else cfg.monitoring.dead_after_sec)
    try:
        plan = run_plan(creds, cfg.infra.infra_id, args.prefix, cfg.infra.storage_root, alive, cfg.db.retry_max_sec,
                        args.shard_prefix)
    except DBUnavailable as e:
        log.error("DB 불가: %s", e)
        return EXIT_DB
    mode = "CONFIRM" if args.confirm else "DRY-RUN (읽기 전용 — 아무것도 바꾸지 않음)"
    if plan.blockers or plan.empty or not args.confirm:
        print(json.dumps(to_dict(plan), ensure_ascii=False, default=str) if args.json else render(plan, mode))
        return EXIT_REFUSED if (plan.blockers and not plan.empty) else EXIT_OK
    try:
        code, res = confirm(creds, plan, cfg.db.retry_max_sec)
    except DBUnavailable as e:
        log.error("DB 불가: %s", e)
        return EXIT_DB
    print(json.dumps({**to_dict(plan), "result": res}, ensure_ascii=False, default=str) if args.json
          else render(plan, mode, res))
    return code


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
