'화자 참조 문장(`speakers.ref_text`)만 고친다'

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

import pymysql

_SRC = str(Path(__file__).resolve().parents[1])
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from lib.config import DbCreds, load_config, load_db_creds  # noqa: E402
from lib.db import RUNTIME_MIN_SCHEMA_VERSION  # noqa: E402
from lib.errors import ConfigError, DBUnavailable  # noqa: E402
from lib.storage import SPEAKER_ID_RE  # noqa: E402
from scripts import purge_speakers as ps  # noqa: E402
from scripts.register_speakers import has_ref_text  # noqa: E402

log = logging.getLogger("set_ref_text")

EXIT_OK, EXIT_CONFIG, EXIT_DB, EXIT_REFUSED, EXIT_FAILED = ps.EXIT_OK, ps.EXIT_CONFIG, ps.EXIT_DB, ps.EXIT_REFUSED, ps.EXIT_FAILED
DEFAULT_JOURNAL = "output/set_ref_text/journal.jsonl"
FIELDS = ("speaker_id", "ref_sha256", "expected_old_ref_text", "new_ref_text")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
LOCK_WAIT_SEC = 5     # innodb_lock_wait_timeout — 잠그는 행(대상 화자 행·비활성 화자의 구간 행)은 평소 아무도 잡지 않는다
TX_RETRIES = 5
CHANGE, ALREADY, REFUSED = "change", "already", "refused"
RESIDUAL_KEYS = ("batches", "utterances", "utt_failures", "speaker_text_used", "speaker_keys_exhausted", "agg_speaker_bin_nonzero")
REF_TEXT_MAX_BYTES = 65535   # speakers.ref_text TEXT(schema/synth_speech.sql)의 바이트 상한 — 시험이 information_schema 로 고정한다
DB_ERRORS = (DBUnavailable, pymysql.err.MySQLError)


class RefusedUnderLock(ps.Refused):
    """잠근 상태의 판정으로 거부(롤백) — 기록·출력은 이 판정(items)을 쓴다."""

    def __init__(self, msg: str, items: list[dict]) -> None:
        """items: 잠근 상태의 화자별 판정."""
        super().__init__(msg)
        self.items = items


def utf8_len(s: str) -> int | None:
    """UTF-8 바이트 길이. UTF-8 로 쓸 수 없는 글자(짝 없는 서로게이트)가 있으면 None."""
    try:
        return len(s.encode("utf-8"))
    except UnicodeEncodeError:
        return None


@dataclass(frozen=True)
class Fix:
    """입력 한 줄."""

    speaker_id: str
    ref_sha256: str
    old: str
    new: str


def read_fixes(path: str | Path) -> list[Fix]:
    """JSONL → Fix 목록(파일 순서). Raises: ConfigError(파일 없음·빈 목록·형식 위반 — 위반 줄을 모두 모아 한 번에)."""
    p = Path(path)
    if not p.is_file():
        raise ConfigError("--file", f"파일 없음: {p}")
    out: list[Fix] = []
    bad: list[str] = []
    seen: set[str] = set()
    for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            o = json.loads(line)
        except json.JSONDecodeError as e:
            bad.append(f"{i}행: JSON 아님({e.msg})")
            continue
        if not isinstance(o, dict):
            bad.append(f"{i}행: JSON 객체가 아니다({type(o).__name__})")
            continue
        miss = [k for k in FIELDS if k not in o]
        if miss:
            bad.append(f"{i}행: 키 없음 {miss}")
            continue
        sid, sha, old, new = (o[k] for k in FIELDS)
        why = []
        if not isinstance(sid, str) or not SPEAKER_ID_RE.match(sid):
            why.append(f"speaker_id 형식 위반 {sid!r}")
        elif sid in seen:
            why.append(f"중복 speaker_id {sid}")
        if not isinstance(sha, str) or not SHA_RE.match(sha):
            why.append("ref_sha256 은 소문자 16진 64자")
        if not isinstance(old, str):
            why.append("expected_old_ref_text 는 문자열")
        if not has_ref_text(new):
            why.append("new_ref_text 가 비었다(문자열이 아니거나 공백만 — 등록과 같은 규칙)")
        elif new == old:
            why.append("new_ref_text 가 expected_old_ref_text 와 같다(바꿀 것이 없다)")
        elif (n := utf8_len(new)) is None:
            why.append("new_ref_text 에 UTF-8 로 쓸 수 없는 글자(짝 없는 서로게이트)")
        elif n > REF_TEXT_MAX_BYTES:
            why.append(f"new_ref_text 가 {n} B — 열 상한 {REF_TEXT_MAX_BYTES} B(TEXT) 초과")
        if why:
            bad.append(f"{i}행: " + " · ".join(why))
            continue
        seen.add(sid)
        out.append(Fix(sid, sha, old, new))
    if bad:
        raise ConfigError("--file", f"입력 위반 {len(bad)}줄 — " + " | ".join(bad[:20]) + (" …" if len(bad) > 20 else ""))
    if not out:
        raise ConfigError("--file", "화자가 한 줄도 없다")
    return out


def speaker_rows(cur: Any, ids: Sequence[str], lock: bool = False) -> dict[str, dict]:
    """대상 speakers 행(speaker_id·infra_id·active·ref_audio_sha256·ref_text). lock 이면 id 순서로 FOR UPDATE."""
    out: dict[str, dict] = {}
    for part in ps.chunks(sorted(ids)):
        cur.execute("SELECT speaker_id, infra_id, active, ref_audio_sha256, ref_text FROM speakers"
                    f" WHERE speaker_id IN ({ps.marks(len(part))}) ORDER BY speaker_id" + (" FOR UPDATE" if lock else ""), tuple(part))
        out.update({r["speaker_id"]: r for r in cur.fetchall()})
    return out


def assess(cur: Any, infra: str, fixes: Sequence[Fix], lock: bool = False) -> list[dict]:
    """화자마다 판정 {speaker_id, status(change·already·refused), reasons, before, after, ref_audio_sha256} — 입력 순서.

    lock 이면 speakers 행 → 그 화자들의 agg_speaker_bin 행을 FOR UPDATE 한 뒤 읽는다(쓰기 트랜잭션 안 — 모듈 docstring)."""
    rows = speaker_rows(cur, [f.speaker_id for f in fixes], lock)
    if lock:
        ps.lock_sb(cur, [f.speaker_id for f in fixes if f.speaker_id in rows])
    out: list[dict] = []
    for f in fixes:
        r = rows.get(f.speaker_id)
        item: dict[str, Any] = {"speaker_id": f.speaker_id, "status": REFUSED, "reasons": [], "before": None if r is None else r["ref_text"],
                                "after": f.new, "ref_audio_sha256": None if r is None else r["ref_audio_sha256"]}
        out.append(item)
        why: list[str] = item["reasons"]
        if r is None:
            why.append("DB 에 없음")
            continue
        if r["infra_id"] != infra:
            why.append(f"다른 인프라({r['infra_id']}) — 이 인프라({infra})에서 고칠 수 없다")
            continue
        if r["ref_audio_sha256"] != f.ref_sha256:
            why.append(f"참조 음성 sha256 이 입력과 다르다(DB {r['ref_audio_sha256']})")
            continue
        if r["ref_text"] == f.new:
            item["status"] = ALREADY
            continue
        if r["ref_text"] != f.old:
            why.append("지금 문장이 expected_old_ref_text 와 다르다(그 사이 바뀌었거나 입력이 틀렸다)")
        if int(r["active"]) != 0:
            why.append("active=1 — purge_speakers deactivate·cancel·wait·delete 를 먼저")
        left = {k: v for k, v in ps.residual(cur, [f.speaker_id]).items() if k in RESIDUAL_KEYS and v}
        if left:
            why.append(f"합성 기록이 남아 있다 {left} — purge_speakers delete 를 먼저(점유 배치면 wait)")
        if not why:
            item["status"] = CHANGE
    return out


def apply(cur: Any, infra: str, fixes: Sequence[Fix]) -> list[dict]:
    """--confirm 한 트랜잭션: 잠금 → 재검사(거부면 RefusedUnderLock — 롤백, 잠근 판정을 싣는다) → 바꿀 화자만 UPDATE(1행씩, 아니면 PlanChanged — 롤백). 판정 목록 반환."""
    items = assess(cur, infra, fixes, lock=True)
    bad = [x for x in items if x["status"] == REFUSED]
    if bad:
        raise RefusedUnderLock(f"거부 {len(bad)}명 — " + " | ".join(f"{x['speaker_id']}: {'; '.join(x['reasons'])}" for x in bad[:20]), items)
    new = {f.speaker_id: f.new for f in fixes}
    for x in items:
        if x["status"] != CHANGE:
            continue
        cur.execute("UPDATE speakers SET ref_text=%s WHERE speaker_id=%s AND infra_id=%s", (new[x["speaker_id"]], x["speaker_id"], infra))
        if cur.rowcount != 1:
            raise ps.PlanChanged(f"{x['speaker_id']}: UPDATE 행 수 {cur.rowcount} ≠ 1")
    return items


def read_texts(cur: Any, ids: Sequence[str]) -> dict[str, str | None]:
    """{화자: 지금 DB 문장}(잠금 없음)."""
    return {k: v["ref_text"] for k, v in speaker_rows(cur, ids).items()}


def counts(items: Sequence[dict]) -> dict[str, int]:
    """판정별 화자 수."""
    return {s: sum(1 for x in items if x["status"] == s) for s in (CHANGE, ALREADY, REFUSED)}


def render(items: Sequence[dict], infra: str, mode: str, committed: bool = False) -> str:
    """사람이 읽는 요약(화자마다 한 줄 — 옛 문장 → 새 문장). committed 가 아니면 「바꿀 것」(아직 안 바꿈)으로 적는다."""
    c = counts(items)
    verb = "바꿈" if committed else "바꿀 것"
    lines = [f"[참조 문장 고치기 · {mode}] infra={infra} · 입력 {len(items)}명 · {verb} {c[CHANGE]} · 이미 새 문장 {c[ALREADY]} · 거부 {c[REFUSED]}"]
    for x in items:
        if x["status"] == CHANGE:
            lines.append(f"  - {x['speaker_id']} {verb}: 「{x['before']}」 → 「{x['after']}」")
        elif x["status"] == ALREADY:
            lines.append(f"  - {x['speaker_id']} 이미 새 문장: 「{x['after']}」")
        else:
            lines.append(f"  - {x['speaker_id']} 거부: {'; '.join(x['reasons'])}")
    return "\n".join(lines)


def open_journal(path: str) -> TextIO:
    """기록 파일을 덧붙이기로 연다(폴더가 없으면 만든다). Raises: ConfigError(빈 경로·열기 실패)."""
    if not path:
        raise ConfigError("--journal", "기록 경로가 비었다 — --confirm 은 감사 기록이 필수다")
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        return open(path, "a", encoding="utf-8")  # noqa: SIM115 - 트랜잭션 전에 열어 두고 끝에 쓴다
    except OSError as e:
        raise ConfigError("--journal", f"기록 파일을 열 수 없다 {path}: {e}") from e


def journal_record(file: str, infra: str, code: int, items: Sequence[dict], error: str | None, committed: bool) -> dict[str, Any]:
    """감사 기록 한 줄. changed 는 커밋된 실행에서만 채운다(거부·롤백이면 빈 목록 — committed=false)."""
    return {"at": datetime.now().isoformat(timespec="seconds"), "tool": "set_ref_text", "file": file,
            "file_sha256": ps.file_sha256(file), "infra_id": infra, "exit": code, "committed": committed,
            "changed": [{k: x[k] for k in ("speaker_id", "ref_audio_sha256", "before", "after")} for x in items
                        if committed and x["status"] == CHANGE],
            "already": [x["speaker_id"] for x in items if x["status"] == ALREADY],
            "refused": [{"speaker_id": x["speaker_id"], "reasons": x["reasons"]} for x in items if x["status"] == REFUSED],
            "error": error}


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """CLI 인자."""
    ap = argparse.ArgumentParser(prog="set_ref_text", description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--env-file", default=".env")
    ap.add_argument("--file", required=True, help="JSONL {speaker_id, ref_sha256, expected_old_ref_text, new_ref_text}")
    ap.add_argument("--confirm", action="store_true", help="실제로 바꾼다 (없으면 dry-run — 읽기 전용)")
    ap.add_argument("--journal", default=DEFAULT_JOURNAL, help="--confirm 감사 기록(JSONL 덧붙이기)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI. 기본 dry-run, --confirm 일 때만 UPDATE."""
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    jf: TextIO | None = None
    try:
        cfg = load_config(args.config, env_path=args.env_file)
        creds = load_db_creds(cfg.db.env_prefix)
        fixes = read_fixes(args.file)
        if args.confirm:
            jf = open_journal(args.journal)
    except ConfigError as e:
        log.error("설정 오류: %s", e)
        return EXIT_CONFIG
    try:
        return _run(args, cfg.infra.infra_id, cfg.db.retry_max_sec, creds, fixes, jf)
    except DBUnavailable as e:
        log.error("DB 불가: %s", e)
        return EXIT_DB
    except pymysql.err.MySQLError as e:      # 계정 잠금·권한 등 — 연결 재시도로 풀리지 않는 오류
        log.error("DB 오류: %s", e)
        return EXIT_DB
    finally:
        if jf is not None:
            jf.close()


def schema_problem(creds: DbCreds, retry_max_sec: float) -> str | None:
    """스키마가 이 도구가 읽는 표를 갖췄는가 — 미달이면 사유 문자열. Raises: DBUnavailable·MySQLError."""
    ver = ps.read_only(creds, retry_max_sec, ps.schema_version)
    if ver < RUNTIME_MIN_SCHEMA_VERSION:
        return f"스키마 v{ver} — v{RUNTIME_MIN_SCHEMA_VERSION} 이상이 필요하다(make db-schema)"
    return None


def _run(args: argparse.Namespace, infra: str, retry_max_sec: float, creds: DbCreds, fixes: list[Fix], jf: TextIO | None) -> int:
    """dry-run(읽기 전용 판정·출력 — DB 오류는 main 이 exit 3) 또는 --confirm(`_confirm` — 어느 끝에서든 감사 기록 한 줄). 종료 코드."""
    if args.confirm:
        assert jf is not None
        return _confirm(args, infra, retry_max_sec, creds, fixes, jf)
    bad = schema_problem(creds, retry_max_sec)
    if bad:
        log.error("%s", bad)
        return EXIT_CONFIG
    items = ps.read_only(creds, retry_max_sec, lambda cur: assess(cur, infra, fixes))
    code = EXIT_REFUSED if counts(items)[REFUSED] else EXIT_OK
    print(render(items, infra, "DRY-RUN (읽기 전용 — 아무것도 바꾸지 않음)"))
    if code == EXIT_OK and counts(items)[CHANGE]:
        print("→ 실제로 하려면 같은 명령에 --confirm")
    print(json.dumps({"tool": "set_ref_text", "mode": "dry-run", "infra_id": infra, "input": len(fixes), **counts(items), "items": items,
                      "exit": code}, ensure_ascii=False))
    return code


def _confirm(args: argparse.Namespace, infra: str, retry_max_sec: float, creds: DbCreds, fixes: list[Fix], jf: TextIO) -> int:
    """--confirm: 스키마 확인 → 한 트랜잭션 → 커밋 뒤 다시 읽기 → 감사 기록 한 줄(DB 오류 포함 어느 끝에서든 — SRT-01). 종료 코드."""
    items: list[dict] = []
    error: str | None = None
    code, committed = EXIT_OK, False
    try:
        bad = schema_problem(creds, retry_max_sec)
    except DB_ERRORS as e:
        bad, error, code = None, f"DB 오류(스키마 확인 — 아무것도 안 바꿈): {e}", EXIT_DB
    if bad:
        error, code = bad, EXIT_CONFIG
    if code == EXIT_OK:
        db = ps.make_rw_db(creds, LOCK_WAIT_SEC, retry_max_sec)
        try:
            items = ps.run_tx(db, lambda cur: apply(cur, infra, fixes), TX_RETRIES)
            committed = True
        except RefusedUnderLock as e:
            items, error, code = e.items, str(e), EXIT_REFUSED
        except ps.LockTimeout as e:
            error, code = str(e), EXIT_REFUSED
        except ps.PlanChanged as e:
            error, code = str(e), EXIT_FAILED
        except DB_ERRORS as e:
            error, code = (f"DB 오류 — 커밋 안 됨(롤백): {e} · 커밋 도중 연결이 끊긴 경우만은 반영됐을 수 있다 — 같은 입력으로 dry-run 해 "
                           "「이미 새 문장」인지 본다"), EXIT_DB
        finally:
            db.close()
        if committed:
            changed = [x["speaker_id"] for x in items if x["status"] == CHANGE]
            try:
                got = ps.read_only(creds, retry_max_sec, lambda cur: read_texts(cur, changed)) if changed else {}
            except DB_ERRORS as e:
                error, code = f"커밋은 됐다 — 문장은 바뀐 상태다({len(changed)}명). 커밋 뒤 다시 읽기 단계 DB 오류로 확인 못 함: {e}", EXIT_FAILED
            else:
                want = {f.speaker_id: f.new for f in fixes}
                off = [s for s in changed if got.get(s) != want[s]]
                if off:
                    error, code = f"커밋 뒤 다시 읽은 문장이 새 문장과 다르다 {len(off)}명 (예: {off[:5]})", EXIT_FAILED
        elif not items and code in (EXIT_REFUSED, EXIT_FAILED):   # 잠근 판정이 없는 끝(잠금 대기 초과·행 수 불일치) — 표시용으로 잠금 밖에서 한 번 더
            try:
                items = ps.read_only(creds, retry_max_sec, lambda cur: assess(cur, infra, fixes))
            except DB_ERRORS as e:
                log.warning("화자별 사유 재판정 실패(표시만 빠짐): %s", e)
    try:
        jf.write(json.dumps(journal_record(args.file, infra, code, items, error, committed), ensure_ascii=False, default=str) + "\n")
        jf.flush()
    except OSError as e:
        log.error("감사 기록 쓰기 실패 %s: %s (DB 변경은 그대로 — 옛 문장은 입력 파일에 있다)", args.journal, e)
        code = EXIT_FAILED
    if error:
        log.error("%s", error)
    mode = "CONFIRM" + ("" if committed else " — 아무것도 안 바꿈")
    print(render(items, infra, mode, committed) if items else f"[참조 문장 고치기 · {mode}] infra={infra} · 입력 {len(fixes)}명 · 화자별 판정 없음 — {error}")
    print(json.dumps({"tool": "set_ref_text", "mode": "confirm", "infra_id": infra, "input": len(fixes), **counts(items), "committed": committed,
                      "items": items, "error": error, "exit": code}, ensure_ascii=False))
    return code


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
