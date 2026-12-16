"""이상 발화 별도 폴더 재합성 + 재검사 (staging) — **원본·DB·qc_samples 무접촉**.

설계: output/qc_cycle/design.md §4 (사용자 승인 · 범위 변경 반영: 대상 = candidates.tsv 전체, 누출 화자는 `--exclude-speakers` 파일로 뺀다).
새 파일만 추가한다 — 기존 src 는 0줄 수정(운영 러너가 매 바퀴 src 를 읽는다). 이 모듈을 임포트하는 기존 코드는 없다.

    python -m scripts.resynth_staging plan    --root R --candidates candidates.tsv --run-tag T --exclude-speakers FILE [--limit 300] [--confirm]
    python -m scripts.resynth_staging synth   --root R --run-dir D [--shard i/N] [--attempt 1|2] [--max-utts N] [--pron-punct off|periods|periods_qe] [--confirm]
    python -m scripts.resynth_staging asr     --root R --run-dir D [--shard i/N] [--confirm]
    python -m scripts.resynth_staging measure --root R --run-dir D [--shard i/N] [--confirm]
    python -m scripts.resynth_staging report  --root R --run-dir D [--refresh] [--confirm]

**dry-run 이 기본이다** — `--confirm` 이 없으면 세기만 하고 아무것도 쓰지 않고 합성·받아쓰기·DB 접속을 하지 않는다.
단계: `plan`(CPU · DB_RO_ 읽기 전용 → plan.jsonl 입력 스냅숏) → `synth`(GPU · 합성 서버 + DB_RO_ 로 참조 음성만 읽음) → `asr`(GPU · Whisper · DB 없음) →
`measure`(CPU · DB 없음 · 러너와 같은 `classify_row` 로 판정) → `report`(CPU · 샤드 장부 합침 · 원본 크기 감사).

**원본 불변 4겹**: ① 쓰기는 `<root>/_resynth_staging/` 아래로만 — `guard_path` 가 경로를 정규화·심볼릭 링크·`audio/`·`_failed_audio/` 하위를 거부한다(종료 4) ②
DB 는 `DB_RO_` 5키만 읽고(접두 하드코딩) 세션 `transaction_read_only=1` 을 확인하며 커서가 SELECT 외 문장을 내보내면 예외 ③ 새 파일은 tmp 에 쓴 뒤 `os.link`(대상이 있으면 실패 — 덮어쓰기 거부,
공유 파일 시스템에서 하드링크가 되는 것은 파일 시스템에 따라 다름 · 안 되면 `O_EXCL` 복사)로 둔다 ④ 장부에 원본 크기 전(plan 시점)·후(measure 시점)를 남기고 달라지면 report 가 종료 5.
원본 파일은 `plan`(stat)·`asr`(읽기 — 대조군)·`measure`·`report`(stat)에서 **읽기만** 한다.

**합성 입력 부호 치환(pron_punct)**: 운영 planner 는 저장 pron(= TTS 입력)에 `planner.pron_punct` 치환(`lib.text.synth_pron` — 문장 경계 마침표 → 쉼표 · periods_qe 면 문장 중간 ?·! 도)을 한 뒤 합성한다.
`synth` 도 같은 함수로 TTS 에 보내는 pron 을 치환한다 — 기본값 = `--config` 의 `planner.pron_punct`(운영과 같은 동작) · `--pron-punct off` 로 끈다(DB 의 pron 그대로).
치환은 **합성 요청 직전**에만 하고 plan.jsonl 의 pron 은 DB 원문 그대로다. 적용한 모드는 synth·ledger 장부의 `pron_punct`, 실제로 문장이 달라졌는지는 `pron_changed` 에 남는다
(이미 있는 파일을 입양한 건·exists 건은 이번 실행의 모드로 만든 소리가 아니므로 `pron_punct` 가 None). pron 이 없으면(None·빈 문자열) text 를 그대로 읽는다(운영과 같다).

**샤딩**: `--shard i/N`(i 는 0부터, 0 ≤ i < N) — 화자 id 의 sha256 으로 정해 같은 화자는 한 샤드(참조 음성 프롬프트 캐시 효율 · 출력 경로 겹침 없음).
샤드마다 장부 파일이 따로다(`synth.s{i}of{N}.jsonl` …; N=1 이면 접미사 없음) — 노드·프로세스 여럿이 한 JSONL 에 동시에 쓰지 않는다. `report` 가 전부 합친다.

**이어받기**: 장부는 추가만이고 (발화, 시도) 키가 이미 있으면 건너뛴다. 끊긴 마지막 줄은 읽을 때 무시한다. 파일은 있는데 장부 줄이 없는 경우(링크 직후 중단)는
파일을 읽어 sha256·길이를 다시 재고 `adopted` 로 `synth_ok` 처리한다(다시 합성하지 않고 받아쓰기로 이어진다).

**통과 기준**(사용자 결정): 통과 = 러너 5종(tail·repeat·collapse·empty·bad_cer)이 하나도 안 걸림 · 엄격 통과 = 통과 ∧ 재검사 CER ≤ 0.2. 누출(leak) 플래그는 장부에 남기지만(`leak_flag` — 화자 자기 ref_text 와의
앞 군더더기 유사도) 참고용이며 판정에 쓰지 않는다. 통과 판정은 표기 의심(notation) 건도 같다 — 장부에 `shape`·`exclude_reasons`·`notation` 으로 구분만 한다.

종료 코드: 0 정상 · 2 설정·인자 · 3 DB 불가·읽기 전용 아님 · 4 경로 가드 거부 · 5 원본 크기가 달라짐 또는 합성 연속 실패 중단.
pymysql·DB 모듈은 `plan`·`synth` 안에서만 임포트한다(`asr` 는 pymysql 이 없는 bench 이미지에서 돈다).
"""

from __future__ import annotations

import argparse
import csv
import errno
import hashlib
import json
import logging
import os
import re
import sys
import threading
import uuid
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_SRC = str(Path(__file__).resolve().parents[1])
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

log = logging.getLogger("resynth_staging")

PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = "/data/synth_speech"
STAGING_DIR = "_resynth_staging"
PROTECTED_DIRS = ("audio", "_failed_audio")          # 원본·보관 소리 — 어떤 쓰기도 이 아래로 못 간다
DB_PREFIX = "DB_RO_"                                  # 읽기 전용 계정 접두(하드코딩 — 옵션 없음)
DB_KEYS = ("HOST", "PORT", "USER", "PASSWORD", "NAME")
RO_INIT_SQL = "SET SESSION transaction_isolation='REPEATABLE-READ', time_zone='+09:00', transaction_read_only=1"
HARD_CAP = 40_000                                     # 한 plan 의 상한(candidates.tsv 38,212 보다 크다)
MAX_ATTEMPT = 2                                       # 운영의 attempts_in_chain < 2 와 같은 상한(--targets-file 이 없을 때)
MAX_ATTEMPT_TARGETS = 9                               # --targets-file 로 대상을 직접 줄 때의 상한 — 시도 1·2 를 이미 쓴 run 의 후속 재시도(시드가 시도 번호에 묶여 있어 번호가 새로워야 새 소리가 난다)
TH_VERSION = 2                                        # 임계판(러너가 쓰는 판)
# 누출 우연 기대치(leak_chance)는 다른 화자 ref 21명이 있어야 계산되지만 장부에는 leak_flag(자기 ref_text 와의 유사도)만 남기고 기대치는 쓰지 않는다 —
# 계획 화자가 21명 미만이어도(파일럿·샤드) 죽지 않게 빈 ref 21개를 채워 넣는다(기대치 값은 의미 없음 · leak_flag·다른 모든 값에 영향 없음).
LEAK_PAD_REFS: list[tuple[str, str]] = [(f"~pad{i:02d}", "") for i in range(21)]
CER_STRICT = 0.2                                      # 엄격 통과: 재검사 CER ≤ 이 값
DB_CHUNK = 500
EXIT_OK, EXIT_CONFIG, EXIT_DB, EXIT_PATH, EXIT_AUDIT = 0, 2, 3, 4, 5
RE_TAG = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")
RE_DATE = re.compile(r"[0-9]{8}\Z")
RE_SPK = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")
SYNTH_OK, SYNTH_REJECTED, SYNTH_ERROR, EXISTS, ASR_ERROR = "synth_ok", "synth_rejected", "synth_error", "exists", "asr_error"


class ConfigErr(Exception):
    """인자·설정 오류(종료 2)."""


class PathGuardError(Exception):
    """쓰기 경로가 staging 밖이거나 보호 폴더·심볼릭 링크를 지난다(종료 4)."""


class DbWriteAttempt(Exception):
    """읽기 전용 커서로 SELECT 가 아닌 문장이 나가려 했다."""


class DbNotReadOnly(Exception):
    """세션이 transaction_read_only=1 이 아니다(종료 3)."""


# ---------------------------------------------------------------- 경로 가드


def _real(p: str | os.PathLike[str]) -> str:
    return os.path.realpath(p)


def _is_under(child: str, parent: str) -> bool:
    return child == parent or child.startswith(parent.rstrip(os.sep) + os.sep)


def staging_base(root: str | os.PathLike[str]) -> Path:
    """`<root>/_resynth_staging` — 이 모듈이 쓸 수 있는 유일한 최상위."""
    return Path(root) / STAGING_DIR


def guard_path(root: str | os.PathLike[str], path: str | os.PathLike[str]) -> Path:
    """쓰려는 경로를 검사하고 정규화한 절대경로를 돌려준다. Raises: PathGuardError.

    ① `..` 를 정규화한 경로가 `<root>/_resynth_staging/` 하위여야 한다 ② 그 아래 모든 구성요소가 심볼릭 링크가 아니어야 한다(staging 폴더 자체 포함)
    ③ 실경로가 `<root>/audio`·`<root>/_failed_audio` 하위이면 거부 ④ 실경로가 staging 실경로 밖이면 거부.
    """
    base = os.path.abspath(staging_base(root))
    p = os.path.abspath(path)
    if p == base or not _is_under(p, base):
        raise PathGuardError(f"staging 밖 경로: {p} (허용: {base}/ 하위)")
    cur = Path(base)
    if cur.is_symlink():
        raise PathGuardError(f"staging 폴더가 심볼릭 링크: {cur}")
    for part in Path(p).relative_to(base).parts:
        cur = cur / part
        if cur.is_symlink():
            raise PathGuardError(f"경로 구성요소가 심볼릭 링크: {cur}")
    real_p, real_base, real_root = _real(p), _real(base), _real(root)
    for d in PROTECTED_DIRS:   # 보호 폴더 자체가 링크일 수 있어 그 실경로와도 대조한다(예: audio -> staging/x 인 배치)
        for prot in (os.path.join(real_root, d), _real(os.path.join(root, d))):
            if _is_under(real_p, prot):
                raise PathGuardError(f"보호 폴더({d}) 하위: {real_p}")
    if not _is_under(real_p, real_base):
        raise PathGuardError(f"실경로가 staging 밖: {real_p}")
    return Path(p)


def orig_path_ok(root: str | os.PathLike[str], path: str) -> bool:
    """원본 경로가 `<root>/audio/` 하위(읽기 대상)인가 — 사전적 검사."""
    p = os.path.abspath(path)
    return _is_under(p, os.path.join(os.path.abspath(root), "audio")) and p != os.path.join(os.path.abspath(root), "audio")


def run_dir_for(root: str | os.PathLike[str], date: str, run_tag: str) -> Path:
    """`<root>/_resynth_staging/<YYYYMMDD>/<run_tag>`. Raises: ConfigErr(형식)."""
    if not RE_DATE.match(date or ""):
        raise ConfigErr(f"--date 는 YYYYMMDD: {date!r}")
    if not RE_TAG.match(run_tag or ""):
        raise ConfigErr(f"--run-tag 는 [A-Za-z0-9_-]{{1,64}}: {run_tag!r}")
    return guard_path(root, staging_base(root) / date / run_tag)


def sha256_file(path: str | os.PathLike[str]) -> str:
    """파일 sha256(읽기만)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def publish_new(tmp: Path, final: Path) -> bool:
    """tmp → final. final 이 이미 있으면 **덮어쓰지 않고** False. 항상 tmp 를 지운다.

    `os.link`(대상 존재 시 FileExistsError)를 쓰고, 파일시스템이 하드링크를 못 하면 `O_CREAT|O_EXCL` 로 복사한다(같은 거부 성질).
    """
    try:
        try:
            os.link(tmp, final)
            return True
        except FileExistsError:
            return False
        except OSError as e:
            if e.errno not in (errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EXDEV, errno.EMLINK, errno.ENOSYS):
                raise
        try:
            fd = os.open(final, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            return False
        with os.fdopen(fd, "wb") as f:
            f.write(Path(tmp).read_bytes())
            f.flush()
            os.fsync(f.fileno())
        return True
    finally:
        Path(tmp).unlink(missing_ok=True)


def tmp_name_for(final: Path) -> Path:
    """같은 폴더의 고유 tmp 이름(`.tmp-<pid>-<uuid>-<파일명>`)."""
    return final.parent / f".tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}-{final.name}"


def now_iso() -> str:
    """UTC 시각 문자열."""
    return datetime.now(UTC).isoformat(timespec="seconds")


# ---------------------------------------------------------------- 추가 전용 JSONL 장부


class JsonlLog:
    """추가 전용 JSONL. 키(key_fn)가 이미 있으면 `append_new` 가 건너뛴다(이어받기·중복 0). 끊긴/깨진 줄은 읽을 때 무시하고 센다."""

    def __init__(self, path: Path, key_fn: Callable[[dict[str, Any]], Any]) -> None:
        """path: 장부 파일 · key_fn: 레코드 → 해시 가능한 키."""
        self.path = path
        self.key_fn = key_fn
        self.corrupt = 0
        self.dupes = 0
        self._rows: list[dict[str, Any]] = []
        self._keys: set[Any] = set()
        self._lock = threading.Lock()
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        with open(self.path, encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    k = self.key_fn(rec)
                except (ValueError, KeyError, TypeError):
                    self.corrupt += 1
                    continue
                if k in self._keys:
                    self.dupes += 1
                    continue
                self._keys.add(k)
                self._rows.append(rec)

    @property
    def rows(self) -> list[dict[str, Any]]:
        """읽은 + 이번에 추가한 레코드(키 중복 제거)."""
        return list(self._rows)

    def has(self, key: Any) -> bool:
        """키가 이미 장부에 있는가."""
        return key in self._keys

    def append_new(self, rec: dict[str, Any]) -> bool:
        """키가 없을 때만 한 줄 추가(O_APPEND · fsync). 끊긴 줄이 끝에 있으면 줄바꿈부터 쓴다. 이미 있으면 False."""
        k = self.key_fn(rec)
        with self._lock:
            if k in self._keys:
                return False
            line = json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n"
            fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
            try:
                if os.fstat(fd).st_size > 0:
                    with open(self.path, "rb") as rf:
                        rf.seek(-1, os.SEEK_END)
                        if rf.read(1) != b"\n":
                            line = "\n" + line
                os.write(fd, line.encode("utf-8"))
                os.fsync(fd)
            finally:
                os.close(fd)
            self._keys.add(k)
            self._rows.append(rec)
            return True


def key_synth(r: Mapping[str, Any]) -> tuple[int, int]:
    """(원 utt_id, 시도)."""
    return int(r["orig_utt_id"]), int(r["attempt"])


def key_asr(r: Mapping[str, Any]) -> str:
    """받아쓰기 키 `<id>.a<시도>` 또는 `<id>.orig`."""
    return str(r["key"])


# ---------------------------------------------------------------- 샤드


def parse_shard(text: str) -> tuple[int, int]:
    """`i/N`(i 는 0 부터) → (i, N). Raises: ConfigErr."""
    m = re.fullmatch(r"(\d+)/(\d+)", text or "")
    if not m:
        raise ConfigErr(f"--shard 는 'i/N'(i 는 0부터): {text!r}")
    i, n = int(m.group(1)), int(m.group(2))
    if n < 1 or not 0 <= i < n:
        raise ConfigErr(f"--shard 는 0 ≤ i < N 이어야 한다: {text!r}")
    return i, n


def shard_of(speaker_id: str, n: int) -> int:
    """화자 id → 샤드 번호(sha256 앞 8 hex 를 N 으로 나눈 나머지 — 프로세스·노드와 무관하게 고정)."""
    return int(hashlib.sha256(speaker_id.encode()).hexdigest()[:8], 16) % n


def shard_rows(rows: Iterable[dict[str, Any]], i: int, n: int) -> list[dict[str, Any]]:
    """plan 행 중 이 샤드의 것."""
    return [r for r in rows if shard_of(r["speaker_id"], n) == i]


def shard_suffix(i: int, n: int) -> str:
    """장부 파일명 접미사 — N=1 이면 빈 문자열."""
    return "" if n == 1 else f".s{i}of{n}"


# ---------------------------------------------------------------- 시드


def staging_seed(global_seed: int, utt_id: int, attempt: int) -> int:
    """발화·시도별 새 이름공간 seed(63bit). 운영 `sub_batch_seed(global_seed, batch_id, sub_idx)` 와 입력 형식이 달라 같은 소리를 재현하지 않는다."""
    h = hashlib.sha256(f"{global_seed}:staging:{int(utt_id)}:{int(attempt)}".encode()).hexdigest()
    return int(h[:15], 16)


# ---------------------------------------------------------------- DB (읽기 전용)

_SELECT_RE = re.compile(r"^\s*(SELECT|SHOW)\b", re.I)
_BANNED_RE = re.compile(r"\b(INTO\s+(OUTFILE|DUMPFILE|@)|FOR\s+UPDATE|LOCK\s+IN\s+SHARE|GET_LOCK|SLEEP\s*\()", re.I)


def check_select_only(sql: str) -> None:
    """SELECT/SHOW 한 문장만 허용. Raises: DbWriteAttempt."""
    s = sql.strip().rstrip(";").strip()
    if not _SELECT_RE.match(s) or ";" in s or _BANNED_RE.search(s):
        raise DbWriteAttempt(f"읽기 전용 위반 문장: {sql[:80]!r}")


class SelectOnlyCursor:
    """커서 래퍼 — `execute` 가 SELECT 외 문장을 거부한다. 나머지는 그대로 위임."""

    def __init__(self, cur: Any) -> None:
        """cur: 진짜 커서."""
        self._cur = cur

    def execute(self, sql: str, args: Any = None) -> Any:
        """검사 후 실행."""
        check_select_only(sql)
        return self._cur.execute(sql, args)

    def executemany(self, *_a: Any, **_k: Any) -> Any:
        """항상 거부."""
        raise DbWriteAttempt("executemany 금지(읽기 전용)")

    def __getattr__(self, name: str) -> Any:
        return getattr(self._cur, name)

    def __enter__(self) -> SelectOnlyCursor:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self._cur.close()


class GuardedConnection:
    """연결 래퍼 — `cursor()` 가 SelectOnlyCursor 를 준다."""

    def __init__(self, conn: Any) -> None:
        """conn: 진짜 연결."""
        self._conn = conn

    def cursor(self, *a: Any, **k: Any) -> SelectOnlyCursor:
        """검사 커서."""
        return SelectOnlyCursor(self._conn.cursor(*a, **k))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)


def read_ro_env(path: str | os.PathLike[str]) -> dict[str, str]:
    """env 파일에서 `DB_RO_` 5키만 읽는다(다른 키는 읽지도 않는다). Raises: ConfigErr(키 이름만 말한다 — 값은 출력하지 않는다)."""
    want = {DB_PREFIX + k for k in DB_KEYS}
    out: dict[str, str] = {}
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as e:
        raise ConfigErr(f"--env-file 을 읽을 수 없다: {e.__class__.__name__}") from e
    for line in text.splitlines():
        k, eq, v = line.strip().partition("=")
        if eq and k in want:
            out[k] = v.strip().strip("'\"")
    missing = sorted(want - {k for k, v in out.items() if v})
    if missing:
        raise ConfigErr(f"env 에 {missing} 값이 없다")
    return out


def make_ro_db(env: Mapping[str, str]) -> Any:
    """DB_RO_ 5키로 읽기 전용 Db 를 만들고 세션 `transaction_read_only=1` 을 확인한다. Raises: DbNotReadOnly · ConfigErr."""
    import pymysql
    import pymysql.cursors

    from lib.config import load_db_creds
    from lib.db import Db
    from lib.errors import ConfigError

    try:
        creds = load_db_creds(DB_PREFIX, env)
    except ConfigError as e:
        raise ConfigErr(str(e)) from e

    def connect() -> Any:
        return GuardedConnection(pymysql.connect(
            host=creds.host, port=creds.port, user=creds.user, password=creds.password, database=creds.database, charset="utf8mb4",
            autocommit=False, cursorclass=pymysql.cursors.DictCursor, connect_timeout=10, read_timeout=300, init_command=RO_INIT_SQL))

    db = Db(creds, 1, 30.0, connect=connect)

    def ro(cur: Any) -> Any:
        cur.execute("SELECT @@transaction_read_only AS ro")
        return cur.fetchone()["ro"]

    if int(db.call_with_retry(ro)) != 1:
        db.close()
        raise DbNotReadOnly("세션이 transaction_read_only=1 이 아니다 — 중단")
    return db


# ---------------------------------------------------------------- plan


def read_candidates(path: str | os.PathLike[str]) -> list[dict[str, str]]:
    """candidates.tsv(탭 · UTF-8 · 인용 없음) → 행 dict 목록."""
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def read_id_file(path: str | os.PathLike[str]) -> set[str]:
    """한 줄 하나 · `#` 주석·빈 줄 무시."""
    out: set[str] = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        s = line.split("#", 1)[0].strip()
        if s:
            out.add(s)
    return out


def is_notation(shape: str, reasons: str) -> bool:
    """표기·언어 오탐 의심 건인가(모양 `notation_suspect` 또는 제외사유에 `notation`)."""
    return shape.startswith("notation") or "notation" in reasons.split(";")


def select_targets(cands: Sequence[Mapping[str, str]], root: str | os.PathLike[str], exclude_speakers: set[str], ids: set[str] | None,
                   limit: int | None, seed: int, max_targets: int = HARD_CAP) -> tuple[list[dict[str, Any]], Counter]:
    """candidates 행 → 대상 목록(plan 기본 필드)과 건수. 제외사유 열은 거르지 않는다(notation 도 포함). Raises: ConfigErr(상한 초과)."""
    counts: Counter = Counter(candidates=len(cands))
    seen: set[str] = set()
    picked: list[dict[str, Any]] = []
    for c in cands:
        uid, spk = c["utt_id"], c["speaker_id"]
        if uid in seen:
            counts["dup_utt_id"] += 1
            continue
        seen.add(uid)
        if spk in exclude_speakers:
            counts["excluded_speaker"] += 1
            continue
        if ids is not None and uid not in ids:
            counts["not_in_ids_file"] += 1
            continue
        if not RE_SPK.match(spk) or not orig_path_ok(root, c["현재_파일경로"]) or c.get("file_exists") == "N":
            counts["bad_orig"] += 1
            continue
        reasons, shape = c.get("제외사유", ""), c.get("모양", "")
        picked.append({"orig_utt_id": int(uid), "speaker_id": spk, "text_id": c["text_id"], "kind": c["종류"], "orig_cer": float(c["cer"]),
                       "orig_asr_text": c["asr_text"], "orig_path": c["현재_파일경로"], "shape": shape, "exclude_reasons": reasons,
                       "notation": is_notation(shape, reasons)})
    if limit is not None:
        picked.sort(key=lambda r: hashlib.sha256(f"{seed}:{r['orig_utt_id']}".encode()).hexdigest())
        picked = picked[:limit]
    if len(picked) > max_targets:
        raise ConfigErr(f"대상 {len(picked)}건 > 상한 {max_targets} — --limit 또는 --max-targets 로 조정")
    picked.sort(key=lambda r: (r["speaker_id"], r["orig_utt_id"]))
    counts["selected"] = len(picked)
    return picked, counts


def fetch_db_fields(db: Any, targets: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], Counter]:
    """DB(읽기 전용)에서 문장·pron·est_sec·n_syllables·상태·화자 ref_text 를 읽어 plan 행을 만든다 — 살아있는(status=synthesized) 것만."""
    counts: Counter = Counter()
    by_id: dict[int, dict[str, Any]] = {}
    for i in range(0, len(targets), DB_CHUNK):
        part = [t["orig_utt_id"] for t in targets[i:i + DB_CHUNK]]

        def q(cur: Any, part: list[int] = part) -> list[dict[str, Any]]:
            cur.execute("SELECT utt_id, status, text, pron, n_syllables, CAST(est_sec AS DOUBLE) AS est_sec FROM utterances"
                        f" WHERE utt_id IN ({','.join(['%s'] * len(part))})", part)
            return list(cur.fetchall())

        for r in db.call_with_retry(q):
            by_id[int(r["utt_id"])] = r
    speakers = sorted({t["speaker_id"] for t in targets})
    refs: dict[str, str | None] = {}
    for i in range(0, len(speakers), DB_CHUNK):
        part_s = speakers[i:i + DB_CHUNK]

        def qs(cur: Any, part_s: list[str] = part_s) -> list[dict[str, Any]]:
            cur.execute(f"SELECT speaker_id, ref_text FROM speakers WHERE speaker_id IN ({','.join(['%s'] * len(part_s))})", part_s)
            return list(cur.fetchall())

        for r in db.call_with_retry(qs):
            refs[r["speaker_id"]] = r["ref_text"]
    rows: list[dict[str, Any]] = []
    for t in targets:
        u = by_id.get(t["orig_utt_id"])
        if u is None or u["status"] != "synthesized":
            counts["not_alive"] += 1
            continue
        if t["speaker_id"] not in refs:
            counts["no_speaker"] += 1
            continue
        rows.append({**t, "text": u["text"], "pron": u["pron"], "n_syllables": int(u["n_syllables"]), "est_sec": float(u["est_sec"]),
                     "ref_text": refs[t["speaker_id"]]})
    return rows, counts


def stat_orig(rows: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], Counter]:
    """원본 파일의 크기·mtime 을 읽기만 해 기록한다(`orig_bytes_before`). 없거나 비면 뺀다."""
    out: list[dict[str, Any]] = []
    counts: Counter = Counter()
    for r in rows:
        try:
            st = os.stat(r["orig_path"])
        except OSError:
            counts["no_file"] += 1
            continue
        if st.st_size <= 0:
            counts["no_file"] += 1
            continue
        out.append({**r, "orig_bytes_before": st.st_size, "orig_mtime_ns": st.st_mtime_ns})
    return out, counts


def write_new_text(root: Path, path: Path, text: str) -> None:
    """텍스트 파일을 **새로** 쓴다(tmp → publish_new). 이미 있으면 덮어쓰지 않고 ConfigErr. Raises: PathGuardError."""
    final = guard_path(root, path)
    tmp = guard_path(root, tmp_name_for(final))
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    if not publish_new(tmp, final):
        raise ConfigErr(f"이미 있어 쓰지 않는다(새 run_tag 를 쓸 것): {final}")


def cmd_plan(args: argparse.Namespace) -> int:
    """plan 하위 명령."""
    root = Path(args.root)
    run_dir = run_dir_for(root, args.date, args.run_tag)
    if args.limit is not None and args.limit < 1:
        raise ConfigErr("--limit 는 1 이상")
    excl: set[str] = read_id_file(args.exclude_speakers) if args.exclude_speakers else set()
    ids = read_id_file(args.ids_file) if args.ids_file else None
    cands = read_candidates(args.candidates)
    targets, counts = select_targets(cands, root, excl, ids, args.limit, args.seed, args.max_targets)
    summary = {"run_dir": str(run_dir), "confirm": bool(args.confirm), **dict(counts), "exclude_speakers_n": len(excl),
               "notation_selected": sum(1 for t in targets if t["notation"]), "speakers": len({t["speaker_id"] for t in targets})}
    if not excl:
        print("경고: 제외 화자 목록이 없거나 비었다 — 누출 화자가 대상에 들어간다(--confirm 은 거부된다)", file=sys.stderr)
    if not args.confirm:
        print(json.dumps({"dry_run": True, **summary}, ensure_ascii=False))
        return EXIT_OK
    if not args.exclude_speakers:   # 우회 옵션 없음 — 누출 화자 혼입 방지(fail-closed)
        raise ConfigErr("--exclude-speakers 없이 --confirm 불가(누출 화자 혼입 방지)")
    if not excl:
        raise ConfigErr(f"--exclude-speakers 목록이 비었다 — 주석·빈 줄을 뺀 화자 id 가 최소 1줄 필요: {args.exclude_speakers}")
    if (run_dir / "plan.jsonl").exists():
        raise ConfigErr(f"plan.jsonl 이 이미 있다 — 새 --run-tag 를 쓸 것: {run_dir}")
    env = read_ro_env(args.env_file) if args.env_file else None
    if env is None:
        raise ConfigErr("--confirm 에는 --env-file(DB_RO_ 5키)이 필요하다")
    db = make_ro_db(env)
    try:
        rows, c2 = fetch_db_fields(db, targets)
    finally:
        db.close()
    rows, c3 = stat_orig(rows)
    run_dir.mkdir(parents=True, exist_ok=True)
    guard_path(root, run_dir)
    meta = {"created_at": now_iso(), "candidates_sha256": sha256_file(args.candidates), "candidates": str(args.candidates),
            "exclude_speakers_sha256": sha256_file(args.exclude_speakers) if args.exclude_speakers else None, "exclude_speakers_n": len(excl),
            "ids_file": str(args.ids_file) if args.ids_file else None, "limit": args.limit, "seed": args.seed,
            "counts": {**dict(counts), **dict(c2), **dict(c3), "plan_rows": len(rows)}, "db_prefix": DB_PREFIX}
    write_new_text(root, run_dir / "plan.jsonl", "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows))
    write_new_text(root, run_dir / "plan_meta.json", json.dumps(meta, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({"dry_run": False, **summary, "plan_rows": len(rows), **dict(c2), **dict(c3)}, ensure_ascii=False))
    return EXIT_OK


# ---------------------------------------------------------------- 공통: 실행 디렉터리 · 장부 열기


class RunCtx:
    """한 샤드의 장부 모음."""

    def __init__(self, root: Path, run_dir: Path, shard: tuple[int, int]) -> None:
        """plan.jsonl 을 읽고 샤드 장부 3종(synth·asr·ledger)을 연다. Raises: ConfigErr(plan 없음) · PathGuardError."""
        self.root = root
        self.run_dir = guard_path(root, run_dir)
        self.i, self.n = shard
        plan_path = self.run_dir / "plan.jsonl"
        if not plan_path.is_file():
            raise ConfigErr(f"plan.jsonl 이 없다 — 먼저 plan --confirm: {plan_path}")
        self.plan_all = [json.loads(line) for line in plan_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.plan = shard_rows(self.plan_all, self.i, self.n)
        sfx = shard_suffix(self.i, self.n)
        self.synth = JsonlLog(self.run_dir / f"synth{sfx}.jsonl", key_synth)
        self.asr = JsonlLog(self.run_dir / f"asr{sfx}.jsonl", key_asr)
        self.ledger = JsonlLog(self.run_dir / f"ledger{sfx}.jsonl", key_synth)

    def new_path(self, row: Mapping[str, Any], attempt: int) -> Path:
        """`<run_dir>/<화자>/<원 utt_id>.a<시도>.flac` (가드 통과)."""
        return guard_path(self.root, self.run_dir / row["speaker_id"] / f"{row['orig_utt_id']}.a{attempt}.flac")


def retry_targets(ctx: RunCtx) -> list[dict[str, Any]]:
    """시도 2 대상: 시도 1 이 거부·오류·exists 이거나 재검사 불통과이고 시도 2 가 아직 없는 발화."""
    s1 = {int(x["orig_utt_id"]): x for x in ctx.synth.rows if int(x["attempt"]) == 1}
    l1 = {int(x["orig_utt_id"]): x for x in ctx.ledger.rows if int(x["attempt"]) == 1}
    out = []
    for r in ctx.plan:
        uid = r["orig_utt_id"]
        if ctx.synth.has((uid, 2)) or uid not in s1:
            continue
        if s1[uid]["status"] != SYNTH_OK or (uid in l1 and not l1[uid].get("pass")):
            out.append(r)
    return out


# ---------------------------------------------------------------- synth


def postprocess_output(out: Any, est_sec: float, req_token_cap: int, cfg: Any, tts: Any) -> dict[str, Any]:
    """합성 출력 → 후처리·거부 판정. `workflows.synth_worker.SynthWorker._result` 와 **같은 순서**(시험이 대조한다):
    오류·빈 소리·표본율 → 측정 → 앞 무음 줄이기(켜졌고 기준 초과) → 토큰 상한 도달 → `reject_reason`.

    돌려주는 dict: status(`synth_ok`·`synth_rejected`·`synth_error`) · reason · audio · sample_rate · duration_sec · hit_token_limit · lead_trimmed · n_tokens.
    """
    from lib.audio import measure, trim_lead_silence
    from lib.config import lead_trim_trigger_ms
    from lib.scoring import hit_token_limit, reject_reason

    base: dict[str, Any] = {"n_tokens": out.n_tokens, "lead_trimmed": False}
    err = out.error
    if err is None and (out.audio is None or len(out.audio) == 0):
        err = "empty audio"
    if err is None and out.sample_rate != tts.sample_rate:
        err = f"sample_rate {out.sample_rate} != {tts.sample_rate}"
    if err is not None:
        return {**base, "status": SYNTH_ERROR, "reason": err}
    audio = out.audio
    m = measure(audio, out.sample_rate, cfg.audio)
    gen_sec = m.duration_sec
    lt = cfg.postprocess.lead_trim
    trig = lead_trim_trigger_ms(cfg)
    if lt.enabled and m.lead_sil_ms > trig:
        audio, cut = trim_lead_silence(audio, out.sample_rate, cfg.audio, trig, lt.keep_ms)
        if cut:
            base["lead_trimmed"] = True
            m = measure(audio, out.sample_rate, cfg.audio)
    hit = hit_token_limit(out.n_tokens, gen_sec, req_token_cap, tts.codec_frame_rate_hz)
    bad = reject_reason(m.duration_sec, est_sec, m.peak_dbfs, m.lead_sil_ms, m.trail_sil_ms, hit, cfg.synth_worker.audio_reject)
    res = {**base, "audio": audio, "sample_rate": out.sample_rate, "duration_sec": m.duration_sec, "hit_token_limit": hit}
    if bad is not None:
        return {**res, "status": SYNTH_REJECTED, "reason": bad}
    return {**res, "status": SYNTH_OK, "reason": None}


def adopt_existing(final: Path) -> dict[str, Any] | None:
    """장부 줄은 없는데 파일이 있는 경우: 읽어 sha256·길이를 다시 잰다(읽기만). 못 읽으면 None."""
    import soundfile as sf

    try:
        info = sf.info(str(final))
        return {"new_sha256": sha256_file(final), "new_bytes": final.stat().st_size, "new_duration_sec": round(float(info.duration), 6),
                "new_sample_rate": int(info.samplerate)}
    except (OSError, RuntimeError, ValueError):
        return None


class SynthRuntime:
    """합성 한 실행의 공유 객체(어댑터·작업자·프롬프트 캐시·DB)."""

    def __init__(self, cfg: Any, tts: Any, worker: Any, db: Any, gen_hash: str, pron_punct: str | None = None) -> None:
        """worker: `SynthWorker`(DB 무관 부분 — synth·재시도·프롬프트 캐시만 쓴다) · pron_punct: 합성 입력 부호 치환 모드(None → `cfg.planner.pron_punct`).

        Raises: ConfigErr(알 수 없는 모드).
        """
        from lib.text import PUNCT_MODES

        self.cfg, self.tts, self.worker, self.db, self.gen_hash = cfg, tts, worker, db, gen_hash
        self.pron_punct = pron_punct if pron_punct is not None else cfg.planner.pron_punct
        if self.pron_punct not in PUNCT_MODES:
            raise ConfigErr(f"pron_punct 는 {PUNCT_MODES} 중 하나: {self.pron_punct!r}")
        self._plock = threading.Lock()

    def prompt_for(self, speaker_id: str) -> Any:
        """화자 프롬프트(DB_RO_ 로 참조 음성 BLOB 읽기 · sha256 검증 · LRU 캐시)."""
        from lib import repo

        def build(ref: Any) -> Any:
            return self.worker.adapter.build_prompt(repo.load_speaker_audio(self.db, ref))

        with self._plock:
            ref = repo.get_speaker(self.db, speaker_id)
            if ref is None:
                raise ValueError(f"화자 {speaker_id} 없음")
            return self.worker.prompts.get(ref, build)


def synth_one(rt: SynthRuntime, ctx: RunCtx, row: dict[str, Any], attempt: int) -> dict[str, Any]:
    """발화 하나 합성 → 장부 레코드. 예외는 밖으로 내지 않고 `synth_error` 로 남긴다(PathGuardError 만 전파)."""
    from lib.audio import write_flac
    from lib.scoring import token_cap
    from lib.text import synth_pron, tts_text
    from lib.tts.base import SynthRequest

    uid = row["orig_utt_id"]
    seed = staging_seed(rt.tts.global_seed, uid, attempt)
    rec: dict[str, Any] = {"orig_utt_id": uid, "speaker_id": row["speaker_id"], "attempt": attempt, "seed": seed, "tts_model": rt.tts.tts_model,
                           "config_version": rt.cfg.config_version, "gen_params_hash": rt.gen_hash, "at": now_iso(), "pron_punct": None, "pron_changed": None}
    final = ctx.new_path(row, attempt)
    if final.exists():
        info = adopt_existing(final)
        if info is None:
            return {**rec, "status": EXISTS, "reason": "파일이 이미 있으나 읽을 수 없다(덮어쓰지 않음)", "new_path": str(final)}
        return {**rec, "status": SYNTH_OK, "adopted": True, "new_path": str(final), **info}
    try:
        pron = synth_pron(row["pron"], rt.pron_punct)
        rec.update({"pron_punct": rt.pron_punct, "pron_changed": pron != row["pron"]})
        prompt = rt.prompt_for(row["speaker_id"])
        req = SynthRequest(uid, tts_text(row["text"], pron),
                           token_cap(row["est_sec"], rt.tts.token_cap_stretch, rt.tts.token_cap_min_sec, rt.tts.codec_frame_rate_hz))
        out = rt.worker.synth(prompt, [req], seed)[0]
        post = postprocess_output(out, row["est_sec"], req.token_cap, rt.cfg, rt.tts)
    except PathGuardError:
        raise
    except Exception as e:  # noqa: BLE001 — 발화 하나의 실패는 장부에 남기고 계속한다(연속 실패는 호출부가 센다)
        return {**rec, "status": SYNTH_ERROR, "reason": f"{type(e).__name__}: {str(e)[:200]}"}
    rec.update({"n_tokens": post["n_tokens"], "lead_trimmed": post["lead_trimmed"]})
    if post["status"] != SYNTH_OK:
        return {**rec, "status": post["status"], "reason": post["reason"], "hit_token_limit": post.get("hit_token_limit")}
    final.parent.mkdir(parents=True, exist_ok=True)
    guard_path(ctx.root, final.parent)
    tmp = guard_path(ctx.root, tmp_name_for(final))
    try:
        write_flac(tmp, post["audio"], post["sample_rate"])
        sha, nbytes = sha256_file(tmp), tmp.stat().st_size
    except Exception as e:  # noqa: BLE001
        tmp.unlink(missing_ok=True)
        return {**rec, "status": SYNTH_ERROR, "reason": f"write: {type(e).__name__}: {str(e)[:200]}"}
    if not publish_new(tmp, final):   # 합성하는 사이 같은 이름이 생겼다 — 덮어쓰지 않는다
        return {**rec, "status": EXISTS, "reason": "합성 중 같은 파일이 생김(덮어쓰지 않음)", "new_path": str(final)}
    return {**rec, "status": SYNTH_OK, "new_path": str(final), "new_sha256": sha, "new_bytes": nbytes,
            "new_duration_sec": round(float(post["duration_sec"]), 6), "new_sample_rate": post["sample_rate"],
            "hit_token_limit": post["hit_token_limit"]}


def pending_synth(ctx: RunCtx, attempt: int, max_utts: int | None, targets: set[str] | None = None) -> list[dict[str, Any]]:
    """이번에 합성할 plan 행(시도 1: 샤드 전체 · 시도 2: retry_targets · targets 가 있으면 시도 번호와 무관하게 plan 중 그 id 들) 중 장부에 없는 것 — 화자·id 순."""
    if targets is not None:
        base = [r for r in ctx.plan if str(r["orig_utt_id"]) in targets]
    else:
        base = ctx.plan if attempt == 1 else retry_targets(ctx)
    todo = [r for r in base if not ctx.synth.has((r["orig_utt_id"], attempt))]
    return todo[:max_utts] if max_utts is not None else todo


def cmd_synth(args: argparse.Namespace) -> int:
    """synth 하위 명령."""
    root = Path(args.root)
    ctx = RunCtx(root, Path(args.run_dir), parse_shard(args.shard))
    targets = read_id_file(args.targets_file) if args.targets_file else None
    top = MAX_ATTEMPT_TARGETS if targets is not None else MAX_ATTEMPT
    if args.attempt not in range(1, top + 1):
        raise ConfigErr(f"--attempt 는 1..{top}" + ("" if targets is not None else f" (--targets-file 을 주면 1..{MAX_ATTEMPT_TARGETS})"))
    if targets is not None and not targets:
        raise ConfigErr(f"--targets-file 이 비었다: {args.targets_file}")
    todo = pending_synth(ctx, args.attempt, args.max_utts, targets)
    info = {"shard": f"{ctx.i}/{ctx.n}", "attempt": args.attempt, "plan_rows": len(ctx.plan), "already_done": len(ctx.synth.rows), "pending": len(todo)}
    if not args.confirm:
        print(json.dumps({"dry_run": True, **info}, ensure_ascii=False))
        return EXIT_OK
    if not todo:
        print(json.dumps({"dry_run": False, **info, "ok": 0}, ensure_ascii=False))
        return EXIT_OK
    from lib.config import load_config
    from lib.errors import ConfigError
    from lib.lifecycle import GracefulStop
    from lib.tts.registry import load_adapter
    from workflows.synth_worker import SynthWorker, gen_params, resolve_tts_cfg

    try:
        cfg = load_config(args.config, env_path=None)
    except ConfigError as e:
        raise ConfigErr(str(e)) from e
    tts = resolve_tts_cfg(cfg.tts)
    db = make_ro_db(read_ro_env(args.env_file))
    stop = GracefulStop()
    adapter = load_adapter(tts)
    adapter.load()
    worker = SynthWorker(cfg, None, adapter, None, stop, 0, tts=tts)
    gen_hash = hashlib.sha256(json.dumps(gen_params(cfg, tts, adapter, worker.concurrency), sort_keys=True, default=str).encode()).hexdigest()[:16]
    rt = SynthRuntime(cfg, tts, worker, db, gen_hash, args.pron_punct)
    stop.install()
    counts: Counter = Counter()
    consec = 0
    aborted = False
    try:
        width = max(1, worker.concurrency or 1)
        it = iter(todo)
        futs: set[Any] = set()
        with ThreadPoolExecutor(width, thread_name_prefix="stg") as ex:
            while True:
                while len(futs) < width * 2 and not stop.stop_event.is_set() and not aborted:
                    row = next(it, None)
                    if row is None:
                        break
                    futs.add(ex.submit(synth_one, rt, ctx, row, args.attempt))
                if not futs:
                    break
                done, _ = wait(futs, return_when=FIRST_COMPLETED)
                for f in done:
                    futs.discard(f)
                    rec = f.result()
                    ctx.synth.append_new(rec)
                    counts[rec["status"]] += 1
                    consec = consec + 1 if rec["status"] == SYNTH_ERROR else 0
                    if consec >= args.max_consecutive_errors:
                        aborted = True
    finally:
        stop.uninstall()
        adapter.close()
        if worker._pool is not None:
            worker._pool.shutdown(wait=False)
        db.close()
    print(json.dumps({"dry_run": False, **info, "pron_punct": rt.pron_punct, **dict(counts), "stopped": stop.stop_event.is_set(),
                      "aborted_consecutive_errors": aborted},
                     ensure_ascii=False))
    return EXIT_AUDIT if aborted else EXIT_OK


# ---------------------------------------------------------------- asr


def asr_jobs(ctx: RunCtx, root: Path) -> list[tuple[str, dict[str, Any]]]:
    """받아쓰기 대기 목록 [(키, 메타)] — 새 소리(`synth_ok` · 장부에 없음) + 원본 대조군(그 발화에 `synth_ok` 가 있고 `<id>.orig` 가 없음)."""
    plan_by_id = {r["orig_utt_id"]: r for r in ctx.plan}
    jobs: list[tuple[str, dict[str, Any]]] = []
    orig_done: set[int] = set()
    for s in ctx.synth.rows:
        if s["status"] != SYNTH_OK:
            continue
        uid, att = int(s["orig_utt_id"]), int(s["attempt"])
        k = f"{uid}.a{att}"
        if not ctx.asr.has(k):
            jobs.append((k, {"orig_utt_id": uid, "attempt": att, "kind": "new", "path": s["new_path"]}))
        ok = f"{uid}.orig"
        if uid in plan_by_id and uid not in orig_done and not ctx.asr.has(ok):
            orig_done.add(uid)
            jobs.append((ok, {"orig_utt_id": uid, "attempt": None, "kind": "orig", "path": plan_by_id[uid]["orig_path"]}))
    return jobs


def cmd_asr(args: argparse.Namespace) -> int:
    """asr 하위 명령 — pymysql·DB 모듈을 임포트하지 않는다."""
    root = Path(args.root)
    ctx = RunCtx(root, Path(args.run_dir), parse_shard(args.shard))
    jobs = asr_jobs(ctx, root)
    info = {"shard": f"{ctx.i}/{ctx.n}", "pending_asr": len(jobs), "new": sum(1 for _, m in jobs if m["kind"] == "new"),
            "orig_recheck": sum(1 for _, m in jobs if m["kind"] == "orig")}
    if not args.confirm:
        print(json.dumps({"dry_run": True, **info}, ensure_ascii=False))
        return EXIT_OK
    if not jobs:
        print(json.dumps({"dry_run": False, **info, "done": 0}, ensure_ascii=False))
        return EXIT_OK
    from lib.errors import ConfigError
    from lib.qc_asr import AsrJob, load_adapter, parse_options

    try:
        adapter = load_adapter(args.asr_adapter, parse_options(args.asr_option))
    except ConfigError as e:
        raise ConfigErr(str(e)) from e
    adapter.load()
    ident = adapter.identity()
    done = 0
    try:
        for i in range(0, len(jobs), args.chunk_size):
            part = jobs[i:i + args.chunk_size]
            ajobs: list[Any] = []
            pre: list[dict[str, Any]] = []
            for k, m in part:
                p = Path(m["path"])
                ok_scope = orig_path_ok(root, m["path"]) if m["kind"] == "orig" else _is_under(os.path.abspath(p), os.path.abspath(staging_base(root)))
                if not ok_scope:
                    pre.append({"key": k, "orig_utt_id": m["orig_utt_id"], "attempt": m["attempt"], "kind": m["kind"], "text": "", "n_tok": None,
                                "n_sec": None, "err": "path outside allowed read scope", "asr_identity": ident})
                    continue
                ajobs.append(AsrJob(k, p))
            meta = dict(part)
            res = adapter.transcribe(ajobs) if ajobs else []
            for rec in pre:
                ctx.asr.append_new(rec)
            for r in res:
                m = meta[r.key]
                ctx.asr.append_new({"key": r.key, "orig_utt_id": m["orig_utt_id"], "attempt": m["attempt"], "kind": m["kind"], "text": r.text,
                                    "n_tok": r.n_tok, "n_sec": r.n_sec, "err": r.err, "asr_identity": ident, "at": now_iso()})
                done += 1
    finally:
        adapter.close()
    print(json.dumps({"dry_run": False, **info, "done": done}, ensure_ascii=False))
    return EXIT_OK


# ---------------------------------------------------------------- measure (판정)


def judge_text(plan_row: Mapping[str, Any], hyp: str, n_tok: int | None, ref_syl: str, all_refs: Sequence[tuple[str, str]]) -> dict[str, Any]:
    """받아쓰기 한 건 → {cer, fired_kinds, leak_flag}. 러너와 **같은 함수**: `measure_versions`(임계판 2) → `qc_cycle_runner.classify_row(m, text, asr_text, Rules())`."""
    from lib.qc_metrics import measure_versions
    from scripts.qc_cycle_runner import Rules, classify_row

    m = measure_versions(utt_id=int(plan_row["orig_utt_id"]), speaker_id=plan_row["speaker_id"], text=plan_row["text"] or "", pron=plan_row["pron"],
                         hyp=hyp, n_tok=n_tok, ref_syl=ref_syl, all_refs=all_refs, versions=(TH_VERSION,))[TH_VERSION]
    kinds, _ = classify_row(m, plan_row["text"], hyp, Rules())
    return {"cer": m["cer"], "fired_kinds": list(kinds), "leak_flag": int(m["leak_flag"])}


def verdict(status: str, cer: float | None, fired_kinds: Sequence[str] | None) -> tuple[bool, bool]:
    """(통과, 엄격 통과). 통과 = 합성 성공 ∧ 받아쓰기 성공 ∧ 러너 5종 없음 · 엄격 = 통과 ∧ CER ≤ 0.2."""
    ok = status == SYNTH_OK and cer is not None and fired_kinds is not None and not fired_kinds
    return ok, bool(ok and cer is not None and cer <= CER_STRICT)


def build_ledger_row(plan_row: Mapping[str, Any], synth_row: Mapping[str, Any], asr_new: Mapping[str, Any] | None, asr_orig: Mapping[str, Any] | None,
                     judge: Callable[[Mapping[str, Any], str, int | None], dict[str, Any]], orig_bytes_after: int | None) -> dict[str, Any]:
    """plan·합성·받아쓰기 → 장부 한 줄(설계 §4-4 필드)."""
    status = synth_row["status"]
    rec: dict[str, Any] = {k: plan_row[k] for k in ("orig_utt_id", "speaker_id", "text_id", "kind", "orig_cer", "orig_asr_text", "shape",
                                                     "exclude_reasons", "notation", "orig_path", "orig_bytes_before")}
    rec["orig_bytes_after"] = orig_bytes_after
    rec.update({k: synth_row.get(k) for k in ("attempt", "seed", "tts_model", "config_version", "gen_params_hash", "new_path", "new_duration_sec",
                                              "new_sample_rate", "new_bytes", "new_sha256", "n_tokens", "hit_token_limit", "lead_trimmed", "adopted",
                                              "reason", "pron_punct", "pron_changed")})
    rec.update({"status": status, "new_asr_text": None, "new_cer": None, "fired_kinds": None, "th_version": TH_VERSION, "leak_flag": None,
                "asr_identity": None, "orig_recheck_asr_text": None, "orig_recheck_cer": None, "orig_recheck_fired_kinds": None})
    if status == SYNTH_OK:
        if asr_new is None or asr_new.get("err"):
            rec["status"] = ASR_ERROR
            rec["reason"] = (asr_new or {}).get("err") or "asr 없음"
        else:
            j = judge(plan_row, asr_new["text"], asr_new.get("n_tok"))
            rec.update({"new_asr_text": asr_new["text"], "new_cer": j["cer"], "fired_kinds": j["fired_kinds"], "leak_flag": j["leak_flag"],
                        "asr_identity": asr_new.get("asr_identity")})
        if asr_orig is not None and not asr_orig.get("err"):
            jo = judge(plan_row, asr_orig["text"], asr_orig.get("n_tok"))
            rec.update({"orig_recheck_asr_text": asr_orig["text"], "orig_recheck_cer": jo["cer"], "orig_recheck_fired_kinds": jo["fired_kinds"]})
    rec["pass"], rec["pass_strict"] = verdict(rec["status"], rec["new_cer"], rec["fired_kinds"])
    rec["at"] = now_iso()
    return rec


def cmd_measure(args: argparse.Namespace) -> int:
    """measure 하위 명령 — DB 접속 없음. 원본은 stat 만 한다."""
    root = Path(args.root)
    ctx = RunCtx(root, Path(args.run_dir), parse_shard(args.shard))
    plan_by_id = {r["orig_utt_id"]: r for r in ctx.plan}
    asr_by_key = {r["key"]: r for r in ctx.asr.rows}
    todo = []
    for s in ctx.synth.rows:
        uid = int(s["orig_utt_id"])
        if uid not in plan_by_id or ctx.ledger.has(key_synth(s)):
            continue
        if s["status"] == SYNTH_OK and f"{uid}.a{s['attempt']}" not in asr_by_key:
            continue
        todo.append(s)
    info = {"shard": f"{ctx.i}/{ctx.n}", "synth_rows": len(ctx.synth.rows), "ledger_rows": len(ctx.ledger.rows), "to_measure": len(todo)}
    if not args.confirm:
        print(json.dumps({"dry_run": True, **info}, ensure_ascii=False))
        return EXIT_OK
    from lib.qc_metrics import syl

    ref_syl = {r["speaker_id"]: syl(r.get("ref_text") or "") for r in ctx.plan_all}
    all_refs = LEAK_PAD_REFS
    counts: Counter = Counter()
    for s in todo:
        uid = int(s["orig_utt_id"])
        p = plan_by_id[uid]
        try:
            after = os.stat(p["orig_path"]).st_size
        except OSError:
            after = None

        def judge(row: Mapping[str, Any], hyp: str, n_tok: int | None) -> dict[str, Any]:
            return judge_text(row, hyp, n_tok, ref_syl.get(row["speaker_id"], ""), all_refs)

        rec = build_ledger_row(p, s, asr_by_key.get(f"{uid}.a{s['attempt']}"), asr_by_key.get(f"{uid}.orig"), judge, after)
        ctx.ledger.append_new(rec)
        counts[rec["status"]] += 1
        counts["pass"] += int(rec["pass"])
        counts["pass_strict"] += int(rec["pass_strict"])
    print(json.dumps({"dry_run": False, **info, **dict(counts)}, ensure_ascii=False))
    return EXIT_OK


# ---------------------------------------------------------------- report


TSV_COLUMNS = ("id", "새_경로", "새_길이_초", "재검사_CER", "통과여부", "엄격통과", "시도", "상태", "걸린_종류", "화자", "sha256", "seed", "모양", "표기의심",
               "원본_크기_전", "원본_크기_후")


def _tsv_cell(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "Y" if v else "N"
    if isinstance(v, list):
        v = ",".join(v)
    return str(v).replace("\t", " ").replace("\r", " ").replace("\n", " ")


def ledger_tsv(rows: Sequence[Mapping[str, Any]]) -> str:
    """장부 레코드 → TSV(머리글 포함 · 탭·줄바꿈은 공백으로 치환 · 통과는 Y/N)."""
    lines = ["\t".join(TSV_COLUMNS)]
    for r in sorted(rows, key=lambda x: (int(x["orig_utt_id"]), int(x["attempt"]))):
        vals = (r["orig_utt_id"], r.get("new_path"), r.get("new_duration_sec"), r.get("new_cer"), r["pass"], r["pass_strict"], r["attempt"], r["status"],
                r.get("fired_kinds"), r["speaker_id"], r.get("new_sha256"), r.get("seed"), r.get("shape"), r.get("notation"),
                r.get("orig_bytes_before"), r.get("orig_bytes_after"))
        lines.append("\t".join(_tsv_cell(v) for v in vals))
    return "\n".join(lines) + "\n"


def audit_originals(plan_rows: Sequence[Mapping[str, Any]], ledger_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """원본 크기 감사 — plan 시점 크기와 지금 stat · 장부의 `orig_bytes_after` 가 다르면 목록에 담는다(읽기만)."""
    bad: list[dict[str, Any]] = []
    for r in plan_rows:
        try:
            now = os.stat(r["orig_path"]).st_size
        except OSError:
            now = None
        if now != r["orig_bytes_before"]:
            bad.append({"orig_utt_id": r["orig_utt_id"], "before": r["orig_bytes_before"], "now": now})
    plan_before = {r["orig_utt_id"]: r["orig_bytes_before"] for r in plan_rows}
    for lr in ledger_rows:
        if lr.get("orig_bytes_after") != plan_before.get(lr["orig_utt_id"]):
            bad.append({"orig_utt_id": lr["orig_utt_id"], "before": plan_before.get(lr["orig_utt_id"]), "ledger_after": lr.get("orig_bytes_after")})
    return bad


def summarize(plan_rows: Sequence[Mapping[str, Any]], ledger_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """장부 요약 — 상태·시도별 건수 · 발화 단위 통과율(어느 시도든 통과) · 모양·종류·표기 의심별 · 원본 재검사 대조 · 화자별."""
    by_id: dict[int, list[Mapping[str, Any]]] = {}
    for r in ledger_rows:
        by_id.setdefault(int(r["orig_utt_id"]), []).append(r)
    plan_by_id = {int(r["orig_utt_id"]): r for r in plan_rows}

    def rate(ids: Iterable[int]) -> dict[str, int]:
        ids = list(ids)
        return {"n": len(ids), "pass": sum(1 for i in ids if any(x["pass"] for x in by_id.get(i, []))),
                "pass_strict": sum(1 for i in ids if any(x["pass_strict"] for x in by_id.get(i, [])))}

    measured = [i for i in plan_by_id if i in by_id]
    groups: dict[str, dict[str, dict[str, int]]] = {"shape": {}, "kind": {}, "notation": {}}
    for field, key in (("shape", "shape"), ("kind", "kind"), ("notation", "notation")):
        vals = sorted({str(plan_by_id[i][key]) for i in measured})
        for v in vals:
            groups[field][v] = rate(i for i in measured if str(plan_by_id[i][key]) == v)
    spk: dict[str, list[int]] = {}
    for i in measured:
        s = spk.setdefault(plan_by_id[i]["speaker_id"], [0, 0, 0])
        r1 = rate([i])
        s[0] += 1
        s[1] += r1["pass"]
        s[2] += r1["pass_strict"]
    orig_pass = sum(1 for r in ledger_rows if r.get("orig_recheck_fired_kinds") == [] and r.get("orig_recheck_cer") is not None)
    orig_cmp = sum(1 for r in ledger_rows if r.get("orig_recheck_cer") is not None)
    return {"plan_rows": len(plan_by_id), "ledger_rows": len(ledger_rows), "ids_measured": len(measured), "ids_unmeasured": len(plan_by_id) - len(measured),
            "by_status": dict(Counter(r["status"] for r in ledger_rows)), "by_pron_punct": dict(Counter(str(r.get("pron_punct")) for r in ledger_rows)),
            "by_attempt": dict(Counter(str(r["attempt"]) for r in ledger_rows)),
            "ids": rate(measured), "by_group": groups, "orig_recheck": {"compared": orig_cmp, "orig_also_passes": orig_pass},
            "by_speaker_n_pass_strict": spk}


def write_derived(root: Path, path: Path, text: str, refresh: bool) -> None:
    """ledger.tsv·summary.json 같은 **파생 파일** 쓰기. 없으면 새로 만들고, 있으면 `--refresh` 일 때만 원자적으로 교체한다(장부 JSONL·소리는 절대 교체하지 않는다)."""
    final = guard_path(root, path)
    tmp = guard_path(root, tmp_name_for(final))
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    if final.exists():
        if not refresh:
            tmp.unlink(missing_ok=True)
            raise ConfigErr(f"{final.name} 이 이미 있다 — 다시 만들려면 --refresh")
        os.replace(tmp, final)
        return
    if not publish_new(tmp, final):
        raise ConfigErr(f"{final.name} 이 방금 생겼다 — 덮어쓰지 않는다")


def cmd_report(args: argparse.Namespace) -> int:
    """report 하위 명령 — 샤드 장부를 합쳐 TSV·요약을 만들고 원본 크기를 감사한다."""
    root = Path(args.root)
    run_dir = guard_path(root, Path(args.run_dir))
    plan_path = run_dir / "plan.jsonl"
    if not plan_path.is_file():
        raise ConfigErr(f"plan.jsonl 이 없다: {plan_path}")
    plan_rows = [json.loads(line) for line in plan_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    merged: dict[tuple[int, int], dict[str, Any]] = {}
    corrupt = dupes = 0
    files = sorted(run_dir.glob("ledger*.jsonl"))
    for f in files:
        jl = JsonlLog(f, key_synth)
        corrupt += jl.corrupt
        dupes += jl.dupes
        for r in jl.rows:
            k = key_synth(r)
            if k in merged:
                dupes += 1
            else:
                merged[k] = r
    rows = list(merged.values())
    bad = audit_originals(plan_rows, rows)
    summ = {**summarize(plan_rows, rows), "ledger_files": [f.name for f in files], "corrupt_lines": corrupt, "duplicate_keys": dupes,
            "orig_unchanged": not bad, "orig_changed": bad[:50], "orig_changed_n": len(bad), "leak_flag_note": "참고용 — 화자 자기 ref_text 와의 앞 군더더기 유사도(판정에 안 씀)"}
    if not args.confirm:
        print(json.dumps({"dry_run": True, **{k: v for k, v in summ.items() if k != "by_speaker_n_pass_strict"}}, ensure_ascii=False))
        return EXIT_AUDIT if bad else EXIT_OK
    write_derived(root, run_dir / "ledger.tsv", ledger_tsv(rows), args.refresh)
    write_derived(root, run_dir / "summary.json", json.dumps(summ, ensure_ascii=False, indent=1) + "\n", args.refresh)
    print(json.dumps({"dry_run": False, **{k: v for k, v in summ.items() if k != "by_speaker_n_pass_strict"}}, ensure_ascii=False))
    return EXIT_AUDIT if bad else EXIT_OK


# ---------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    """인자 파서."""
    from lib.text import PUNCT_MODES

    ap = argparse.ArgumentParser(prog="resynth_staging", description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p: argparse.ArgumentParser, run_dir: bool = True) -> None:
        p.add_argument("--root", default=DEFAULT_ROOT, help="저장소 루트(audio/ 와 _resynth_staging/ 의 부모)")
        p.add_argument("--confirm", action="store_true", help="없으면 dry-run(세기만 — 아무것도 쓰지 않는다)")
        if run_dir:
            p.add_argument("--run-dir", required=True, help="plan 이 만든 <root>/_resynth_staging/<날짜>/<run_tag>")

    def shardopt(p: argparse.ArgumentParser) -> None:
        p.add_argument("--shard", default="0/1", help="i/N — i 는 0부터(0 ≤ i < N), 화자 sha256 으로 나눈다")

    p = sub.add_parser("plan", help="대상 선정 + DB_RO_ 읽기 → plan.jsonl")
    common(p, run_dir=False)
    p.add_argument("--candidates", required=True)
    p.add_argument("--date", default=datetime.now().strftime("%Y%m%d"))
    p.add_argument("--run-tag", required=True)
    p.add_argument("--env-file", default=None, help="DB_RO_ 5키가 든 파일(--confirm 에 필요)")
    p.add_argument("--exclude-speakers", default=None, help="뺄 화자 id 목록 파일(한 줄 하나 · # 주석) — 누출 화자. --confirm 에는 필수이고 최소 1줄(우회 옵션 없음)")
    p.add_argument("--ids-file", default=None)
    p.add_argument("--limit", type=int, default=None, help="파일럿: seed 로 정한 무작위 N건")
    p.add_argument("--seed", type=int, default=20261209)
    p.add_argument("--max-targets", type=int, default=HARD_CAP)
    p.set_defaults(fn=cmd_plan)

    p = sub.add_parser("synth", help="재합성(GPU) — 새 파일은 staging 에만")
    common(p)
    shardopt(p)
    p.add_argument("--config", default=str(PROJECT / "config.yaml"))
    p.add_argument("--env-file", default=None, help="DB_RO_ 5키가 든 파일(--confirm 에 필요)")
    p.add_argument("--pron-punct", choices=PUNCT_MODES, default=None,
                   help="합성 입력(pron) 부호 치환 모드 — 기본 = --config 의 planner.pron_punct(운영과 같음) · off 면 DB 의 pron 을 그대로 보낸다")
    p.add_argument("--attempt", type=int, default=1)
    p.add_argument("--targets-file", default=None, help=f"합성할 원 utt_id 목록(한 줄 하나 · # 주석) — plan 중 이 id 만. 시도 번호는 1..{MAX_ATTEMPT_TARGETS}(후속 재시도용)")
    p.add_argument("--max-utts", type=int, default=None, help="이번 실행 상한")
    p.add_argument("--max-consecutive-errors", type=int, default=20)
    p.set_defaults(fn=cmd_synth)

    p = sub.add_parser("asr", help="재검사 받아쓰기(GPU) — 새 소리 + 원본 대조군(읽기만)")
    common(p)
    shardopt(p)
    p.add_argument("--asr-adapter", default="lib.qc_whisper_gpu.WhisperGpuAdapter")
    p.add_argument("--asr-option", action="append", default=[], help="k=v (반복 가능)")
    p.add_argument("--chunk-size", type=int, default=256)
    p.set_defaults(fn=cmd_asr)

    p = sub.add_parser("measure", help="판정(CPU · DB 없음) → ledger.jsonl")
    common(p)
    shardopt(p)
    p.set_defaults(fn=cmd_measure)

    p = sub.add_parser("report", help="샤드 장부 합침 → ledger.tsv·summary.json + 원본 크기 감사")
    common(p)
    p.add_argument("--refresh", action="store_true", help="이미 있는 ledger.tsv·summary.json 을 다시 만든다")
    p.set_defaults(fn=cmd_report)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    """진입점. 종료 코드는 모듈 머리말."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s", stream=sys.stderr)
    args = build_parser().parse_args(argv)
    try:
        return int(args.fn(args))
    except ConfigErr as e:
        print(f"설정·인자 오류: {e}", file=sys.stderr)
        return EXIT_CONFIG
    except PathGuardError as e:
        print(f"경로 가드 거부: {e}", file=sys.stderr)
        return EXIT_PATH
    except (DbNotReadOnly, DbWriteAttempt) as e:
        print(f"DB 읽기 전용 위반: {e}", file=sys.stderr)
        return EXIT_DB
    except OSError as e:
        print(f"입출력 오류: {e.__class__.__name__}: {e}", file=sys.stderr)
        return EXIT_CONFIG
    except Exception as e:  # noqa: BLE001 — DB 불가만 종료 3 으로 구분(임포트는 여기서 — 최상위 임포트 금지)
        from lib.errors import DBUnavailable

        if isinstance(e, DBUnavailable):
            print(f"DB 불가: {e}", file=sys.stderr)
            return EXIT_DB
        raise


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
