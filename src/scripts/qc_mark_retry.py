'품질 평가(qc_samples)가 찾은 반복·붕괴·끝 잘림 발화를 합성 재시도로 되돌린다'

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import stat
import sys
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pymysql

_SRC = str(Path(__file__).resolve().parents[1])
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from lib import storage  # noqa: E402
from lib.config import AppConfig, DbCreds, load_config, load_db_creds  # noqa: E402
from lib.db import Db  # noqa: E402
from lib.errors import ConfigError, DBUnavailable, StorageError  # noqa: E402
from lib.failures import (  # noqa: E402
    ACCEPT_REQUESTED,
    KIND_RUNAWAY,
    KIND_TRUNCATED,
    ORIGIN_SEP,
    REFUSE_PREFIX,
    bad_audio_streak,
    retry_pron,
)
from lib.qc_judge import CER_BAD_MIN, CER_EPS, EMPTY_MAX_CHARS, bad_cer_reason, empty_reason, letters  # noqa: E402
from lib.qc_metrics import THRESHOLD_VERSION, THRESHOLDS  # noqa: E402
from scripts.mark_bad_audio import (  # noqa: E402
    MarkAbort,
    Plan,
    Target,
    apply_chunk,
    chunk_fixes,
    plan_targets,
    post_check,
)
from scripts.purge_trial import chunks, inspect_file, make_readonly_db  # noqa: E402

log = logging.getLogger("qc_mark_retry")

EXIT_OK, EXIT_CONFIG, EXIT_DB, EXIT_REFUSED, EXIT_FAILED = 0, 2, 3, 4, 5
FLAG_KINDS = ("tail", "repeat", "collapse")              # 저장 측정 플래그 하나로 고르는 종류(종전 그대로)
RULE_KINDS = ("empty", "bad_cer")
QC_KINDS = FLAG_KINDS + RULE_KINDS                       # 우선순위 순(한 발화에 여럿이면 앞의 것) — 순환 러너 `qc_cycle_runner.CYCLE_KINDS` 와 같은 순서
DEFAULT_KINDS = ("tail", "repeat")
FLAG_COL = {"tail": "tail_flag", "repeat": "repeat_flag", "collapse": "collapse_flag", "empty": "empty_flag"}   # bad_cer 는 플래그가 아니라 cer 값(≥ CER_BAD_MIN)으로 고른다

#   other·empty_audio 는 failures.BAD_AUDIO_KINDS 밖 → bad_audio_streak 가 거기서 끊겨 max_repeats 사슬 닫기·「실패 아님」·채택이 걸리지 않는다(재시도가 끝없이 돌 수 있다).
#   truncated_audio 는 재시도 pron 의 마침표 → 쉼표 치환(PRON_COMMA_KINDS)과 planner 자동 재시도(config planner.auto_retry.kinds)가 걸린다 — 잘림이 아닌 소리에 맞지 않다.
#   silent_audio 는 합성 단계 무음(작업자 R1) 집계 — 설계 §8-1 ② ⓑ 가 QC 빈 소리와 따로 센다고 정했다(참조 길이 신호를 흐리지 않게).
#   runaway_tail 은 이미 QC 붕괴(CER > 1 · 토큰 상한)를 싣는 칸이고 CER ≥ 0.5 · 받아쓰기가 거의 빈 소리는 같은 갈래(내용이 크게 틀림)다. pron 은 그대로(새 seed).
#   참 종류는 에러 본문 `qc <종류>`(QC_MARK_RE)와 requested_by `qc:<run>:<종류>` 에 남는다. 순환 러너(qc_cycle_runner.to_flagged)도 이 종류 이름 그대로 싣는다

ERROR_KIND = {"tail": KIND_TRUNCATED, "repeat": KIND_RUNAWAY, "collapse": KIND_RUNAWAY, "empty": KIND_RUNAWAY, "bad_cer": KIND_RUNAWAY}
ERR_HEAD = {KIND_TRUNCATED: "truncated audio", KIND_RUNAWAY: "runaway tail"}   # failures.classify_error 가 보는 머리
REQUESTER = "qc:"                                          # requested_by = qc:<run_id>:<종류>
QC_MARK_RE = re.compile(r"(truncated audio|runaway tail): qc (tail|repeat|collapse|empty|bad_cer) \(run (\d+)")   # 에러 본문의 표식(원래 에러 뒤에도 남는다)
RULE_LABEL = {"bad_cer:cer_border": "bad_cer 경계(불량 문턱 < CER < 0.5 — 고르지 않음)", "bad_cer:cer_alnum": "bad_cer 문장에 숫자·영문(표기 부풀림 가능)",
              "bad_cer:cer_no_text": "bad_cer 문장 없음(정리된 발화)", "empty:empty_no_text": "empty 받아쓰기 글·문장 없음",
              "empty:empty_not_hangul": "empty 문장이 한글만이 아님", "empty:empty_long_asr": f"empty 받아쓰기 글자 > {EMPTY_MAX_CHARS}"}
LOCK = "mark_bad_audio:{infra}"                            # mark_bad_audio 와 같은 잠금 — 같은 발화·집계를 두 도구가 동시에 바꾸지 않게
DEFAULT_CHUNK_SPEAKERS = 10
OPEN_STATES = ("requested", "queued", ACCEPT_REQUESTED)
ER_NO_SUCH_TABLE, ER_TABLEACCESS_DENIED = 1146, 1142


class QcInputError(RuntimeError):
    """qc 표를 읽을 수 없다(스키마 v8 이행 전·권한 없음) — exit 4."""


def qc_input_error(e: BaseException) -> QcInputError | None:
    """qc 표가 없거나(1146) 읽기 권한이 없으면(1142) 그 사유의 QcInputError, 그 밖의 오류면 None. 계획·`--status` 가 같은 판정을 쓴다(QMR-01)."""
    if isinstance(e, pymysql.err.MySQLError) and e.args and e.args[0] in (ER_NO_SUCH_TABLE, ER_TABLEACCESS_DENIED):
        return QcInputError(f"qc 표를 읽을 수 없다(스키마 v8 이행 전이거나 이 계정에 SELECT 권한이 없다): {e}")
    return None


# ---------------------------------------------------------------- 자료형


@dataclass
class Flagged:
    """측정 행을 발화 하나로 합친 것(여러 라운드는 OR)."""

    utt_id: int
    speaker_id: str
    runs: dict[str, int] = field(default_factory=dict)        # 종류 → 그 플래그를 낸 가장 큰 run_id
    detail: dict[str, Any] = field(default_factory=dict)      # 그 라운드의 측정값(에러 문자열용)
    th_ok: bool = True
    note: str = ""                                            # 에러 본문 끝에 붙이는 출처 표시(실시간 재시도 루프 `qc_retry_loop` 의 「v2 loop」 등). 빈 값이면 종전 문자열 그대로

    def kind(self, kinds: Sequence[str]) -> str | None:
        """고른 종류 중 우선순위가 가장 높은 것."""
        return next((k for k in QC_KINDS if k in kinds and k in self.runs), None)


@dataclass
class QcPlan:
    """품질 평가 입력 + `mark_bad_audio.Plan`(역연산)."""

    plan: Plan
    kinds: tuple[str, ...]
    runs_used: list[dict[str, Any]] = field(default_factory=list)
    runs_excluded: list[dict[str, Any]] = field(default_factory=list)
    flagged: Counter = field(default_factory=Counter)           # 종류 → 측정 행에서 켜진 발화 수(고른 종류만, 겹침 포함)
    qc_kind: dict[int, str] = field(default_factory=dict)       # utt_id → 이 도구가 정한 종류
    hit_limit: dict[int, int | None] = field(default_factory=dict)
    pron_changes: dict[int, bool] = field(default_factory=dict)  # tail 대상: 재시도 pron 이 지금 pron 과 다른가
    will_close: list[int] = field(default_factory=list)         # planner 가 바로 「반복 실패」로 닫을 대상(사슬 연속 거부 ≥ max_repeats)
    archive: dict[int, str] = field(default_factory=dict)       # utt_id → 보관 상태 move·already·missing
    unselected: dict[str, dict[str, int]] = field(default_factory=dict)   # 고르지 않은 종류 → {flagged: 켜진 발화 수, only: 고른 종류에는 안 걸린 발화 수}(참고 — 처리하지 않는다)
    threshold_version: int = THRESHOLD_VERSION                  # 이 판의 측정 행만 쓴다(--threshold-version)
    keep_file: bool = False                                     # --keep-file: 소리를 보관 위치로 옮기지 않는다(원래 자리에 둔다, audio_path=NULL) — 순환 설계 D-2 ⓐ
    rule_excluded: dict[str, int] = field(default_factory=dict)  # 규칙 종류(empty·bad_cer)에서 고르지 않은 발화 수 「종류:사유」 → 수(건수만 — 처리하지 않는다)


# ---------------------------------------------------------------- 계획 (읽기 전용)


def parse_id_file(path: str) -> list[int]:
    """한 줄에 정수 하나(`#` 뒤 주석·빈 줄 무시). Raises: ConfigError."""
    out: list[int] = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        s = line.split("#", 1)[0].strip()
        if not s:
            continue
        if not s.isdigit():
            raise ConfigError("--utt-file", f"{path}:{n} 정수가 아님: {s!r}")
        out.append(int(s))
    return out


def parse_name_file(path: str) -> list[str]:
    """한 줄에 화자 id 하나(`#` 주석·빈 줄 무시)."""
    return [s for s in (line.split("#", 1)[0].strip() for line in Path(path).read_text(encoding="utf-8").splitlines()) if s]


def select_runs(cur: Any, run_ids: Sequence[int] | None, eval_version: str | None,
                th_version: int = THRESHOLD_VERSION) -> tuple[list[dict], list[dict]]:
    """(쓸 라운드 = status done 이고 임계판(design.threshold_version, 없으면 1) = th_version, 뺀 라운드). 없는 run_id 는 뺀 쪽에 status=None 으로."""
    cols = "run_id, eval_version, kind, arm, status, JSON_UNQUOTE(JSON_EXTRACT(design, '$.threshold_version')) AS tv"
    if run_ids:
        cur.execute(f"SELECT {cols} FROM qc_runs WHERE run_id IN ({','.join(['%s'] * len(run_ids))}) ORDER BY run_id", [int(r) for r in run_ids])
    else:
        cur.execute(f"SELECT {cols} FROM qc_runs WHERE eval_version=%s ORDER BY run_id", (eval_version,))
    got = list(cur.fetchall())
    for r in got:
        tv = r.pop("tv", None)
        r["threshold_version"] = THRESHOLD_VERSION if tv in (None, "null") else int(tv)
    seen = {int(r["run_id"]) for r in got}
    missing = [{"run_id": int(r), "status": None, "threshold_version": None} for r in (run_ids or ()) if int(r) not in seen]
    ok = [r for r in got if r["status"] == "done" and r["threshold_version"] == th_version]
    return ok, [r for r in got if r not in ok] + missing


def kind_cond(k: str) -> str:
    """측정 행을 고르는 SQL 조건(상수만 — 사용자 입력 없음). bad_cer 는 cer ≥ CER_BAD_MIN, 나머지는 그 플래그. 규칙 종류의 문장·글 검사는 파이썬에서(`rule_reason`)."""
    return f"cer >= {CER_BAD_MIN!r}" if k == "bad_cer" else f"{FLAG_COL[k]}=1"


def rule_reason(k: str, row: dict[str, Any], text: str | None) -> str | None:
    """규칙 종류 k 를 이 측정 행에서 고르면 None, 아니면 사유 키(`lib.qc_judge`). cer_below·empty_off 는 「이 종류로 잡히지 않음」(세지 않는다)."""
    if k == "bad_cer":
        return bad_cer_reason(row.get("cer"), text)
    return empty_reason(row.get("empty_flag"), text, row.get("asr_text"))


def utt_texts(cur: Any, utt_ids: Sequence[int]) -> dict[int, str | None]:
    """발화의 문장(utterances.text) — 없는 발화(정리됨)는 빠진다."""
    out: dict[int, str | None] = {}
    for part in chunks(sorted(set(utt_ids))):
        cur.execute(f"SELECT utt_id, text FROM utterances WHERE utt_id IN ({','.join(['%s'] * len(part))})", part)
        out.update({int(r["utt_id"]): r["text"] for r in cur.fetchall()})
    return out


def scan_flagged(cur: Any, run_ids: Sequence[int], kinds: Sequence[str], th_version: int = THRESHOLD_VERSION,
                 excluded: Counter | None = None) -> dict[int, Flagged]:
    """고른 라운드의 측정 행 중 고른 플래그가 켜진 것 → 발화별로 합친다(OR · 종류마다 가장 큰 run_id 와 그 측정값). 임계판이 th_version 이 아닌 행이 하나라도 있으면 th_ok=False.

    규칙 종류(empty·bad_cer)는 SQL 로 후보 행을 고른 뒤 문장(utterances.text)·받아쓰기 글(asr_text)로 행마다 한 번 더 거른다(`rule_reason`). 걸러진 행은 그 종류로 세지 않고,
    끝내 그 종류로 고르지 못한 발화 수를 excluded 에 「종류:사유」 로 더한다(건수만). 플래그 종류(tail·repeat·collapse)만 고르면 종전과 같은 SQL·결과다.
    """
    out: dict[int, Flagged] = {}
    if not run_ids or not kinds:
        return out
    rule = [k for k in kinds if k in RULE_KINDS]
    cond = " OR ".join(kind_cond(k) for k in kinds)
    cur.execute("SELECT run_id, utt_id, speaker_id, tail_flag, repeat_flag, collapse_flag, threshold_version, CAST(len_ratio AS DOUBLE) AS len_ratio,"
                " tail_missing_syl, n_tok, repeat_unit, CAST(cer AS DOUBLE) AS cer" + (", empty_flag, asr_text" if rule else "") + " FROM qc_samples"
                f" WHERE run_id IN ({','.join(['%s'] * len(run_ids))}) AND read_error IS NULL AND ({cond}) ORDER BY utt_id, run_id",
                [int(r) for r in run_ids])
    got = list(cur.fetchall())
    need = [int(r["utt_id"]) for r in got if ("bad_cer" in rule and r["cer"] is not None and r["cer"] >= CER_BAD_MIN) or ("empty" in rule and r.get("empty_flag"))]
    texts = utt_texts(cur, need) if need else {}
    why: dict[str, set[int]] = {}
    for r in got:
        uid = int(r["utt_id"])
        on = [k for k in kinds if k in FLAG_KINDS and r[FLAG_COL[k]]]
        for k in rule:
            w = rule_reason(k, r, texts.get(uid))
            if w is None:
                on.append(k)
            elif w not in ("cer_below", "empty_off"):
                why.setdefault(f"{k}:{w}", set()).add(uid)
        if not on:
            continue
        f = out.setdefault(uid, Flagged(uid, r["speaker_id"]))
        if int(r["threshold_version"]) != th_version:
            f.th_ok = False
        for k in on:
            if int(r["run_id"]) >= f.runs.get(k, -1):
                f.runs[k] = int(r["run_id"])
                f.detail[k] = r
    if excluded is not None:
        for key, us in why.items():
            k = key.split(":", 1)[0]
            n = sum(1 for u in us if not (u in out and k in out[u].runs))      # 다른 라운드의 행으로 그 종류가 고른 발화는 빼고 센다
            if n:
                excluded[key] += n
    return out


def count_cer_border(cur: Any, run_ids: Sequence[int], th_version: int = THRESHOLD_VERSION) -> int:
    """bad_cer 경계 — 불량 문턱(THRESHOLDS bad_cer, 0.2) < CER < CER_BAD_MIN 인 측정 행의 서로 다른 발화 수(건수만 — 처리하지 않는다)."""
    if not run_ids:
        return 0
    cur.execute(f"SELECT COUNT(DISTINCT utt_id) AS n FROM qc_samples WHERE run_id IN ({','.join(['%s'] * len(run_ids))}) AND read_error IS NULL"
                " AND cer > %s AND cer < %s", [*(int(r) for r in run_ids), THRESHOLDS[th_version]["bad_cer"] + CER_EPS, CER_BAD_MIN])
    return int(cur.fetchone()["n"])


def count_unselected(cur: Any, run_ids: Sequence[int], kinds: Sequence[str]) -> dict[str, dict[str, int]]:
    """고르지 않은 종류마다 그 플래그가 켜진 발화 수(서로 다른 utt_id)와, 그중 고른 종류에는 하나도 안 걸려 이번에 빠지는 발화 수 — 참고 출력용(처리하지 않는다).

    플래그 종류(tail·repeat·collapse)만 보인다 — 규칙 종류(empty·bad_cer)는 명시할 때만 보며 그때의 「건수만」은 `rule_excluded`(기본 출력 불변).
    고른 종류에 규칙 종류가 있으면 「고른 종류」 조건은 SQL 후보 조건(kind_cond)이라 only 는 근사다.
    """
    out: dict[str, dict[str, int]] = {}
    if not run_ids:
        return out
    marks = ",".join(["%s"] * len(run_ids))
    picked = " OR ".join(kind_cond(k) for k in kinds) or "0"
    for k in (k for k in FLAG_KINDS if k not in kinds):
        cur.execute(f"SELECT COUNT(DISTINCT utt_id) AS n FROM qc_samples WHERE run_id IN ({marks}) AND read_error IS NULL AND {FLAG_COL[k]}=1",
                    [int(r) for r in run_ids])
        n = int(cur.fetchone()["n"])
        cur.execute(f"SELECT COUNT(DISTINCT utt_id) AS n FROM qc_samples q WHERE run_id IN ({marks}) AND read_error IS NULL AND {FLAG_COL[k]}=1"
                    f" AND NOT EXISTS (SELECT 1 FROM qc_samples p WHERE p.run_id IN ({marks}) AND p.utt_id=q.utt_id AND p.read_error IS NULL AND ({picked}))",
                    [*[int(r) for r in run_ids], *[int(r) for r in run_ids]])
        out[k] = {"flagged": n, "only": int(cur.fetchone()["n"])}
    return out


def error_text(kind: str, f: Flagged, kinds: Sequence[str], hit: int | None) -> str:
    """utterances.error·utt_failures.error 에 넣는 문자열 — 머리는 classify_error 가 보는 형태, 본문이 qc 표식(QC_MARK_RE)."""
    d, run = f.detail[kind], f.runs[kind]
    if kind == "tail":
        body = f"len_ratio {0.0 if d['len_ratio'] is None else d['len_ratio']:.2f}, tail_missing {d['tail_missing_syl']}"
    elif kind == "repeat":
        body = f"unit {d['repeat_unit']!r}"
    elif kind == "collapse":
        body = f"n_tok {d['n_tok']}, cer {0.0 if d['cer'] is None else d['cer']:.2f}"
    elif kind == "empty":
        body = f"asr_chars {letters(d.get('asr_text'))}, len_ratio {0.0 if d.get('len_ratio') is None else d['len_ratio']:.2f}"
    else:   # bad_cer
        body = f"cer {0.0 if d.get('cer') is None else d['cer']:.2f}"
    also = [k for k in QC_KINDS if k != kind and k in kinds and k in f.runs]
    return (f"{ERR_HEAD[ERROR_KIND[kind]]}: qc {kind} (run {run}, {body}, hit_token_limit {hit})"
            + (f" · also {'+'.join(also)}" if also else "") + (f" · {f.note}" if f.note else ""))[:512]


def build_qc_plan(cur: Any, cfg: AppConfig, run_ids: Sequence[int] | None, eval_version: str | None, kinds: Sequence[str],
                  speakers: Sequence[str] | None = None, utt_ids: Sequence[int] | None = None, limit: int | None = None,
                  th_version: int = THRESHOLD_VERSION, keep_file: bool = False) -> QcPlan:
    """읽기만 한다(cur = 읽기 전용 스냅샷). 측정 행 → 발화·화자·같은 문장 실패 행 확인 → `mark_bad_audio.plan_targets` → 보관 위치 검사(keep_file 이면 옮기지 않으므로 생략). 임계판 th_version 의 라운드·행만."""
    infra = cfg.infra.infra_id
    qp = QcPlan(Plan(infra, cfg.infra.storage_root), tuple(kinds), threshold_version=th_version, keep_file=keep_file)
    try:
        qp.runs_used, qp.runs_excluded = select_runs(cur, run_ids, eval_version, th_version)
        run_ids_used = [int(r["run_id"]) for r in qp.runs_used]
        excl: Counter = Counter()
        flagged = scan_flagged(cur, run_ids_used, kinds, th_version, excl)
        qp.unselected = count_unselected(cur, run_ids_used, kinds)
        if "bad_cer" in kinds:
            excl["bad_cer:cer_border"] += count_cer_border(cur, run_ids_used, th_version)
        qp.rule_excluded = dict(excl)
    except pymysql.err.MySQLError as e:
        err = qc_input_error(e)
        if err is not None:
            raise err from e
        raise
    return plan_from_flagged(cur, cfg, qp, flagged, speakers, utt_ids, limit)


def plan_from_flagged(cur: Any, cfg: AppConfig, qp: QcPlan, flagged: dict[int, Flagged], speakers: Sequence[str] | None = None,
                      utt_ids: Sequence[int] | None = None, limit: int | None = None) -> QcPlan:
    """발화별로 합친 플래그(flagged) → 발화·화자·같은 문장 실패 행 확인 → `mark_bad_audio.plan_targets` → 보관 위치 검사. 읽기만 한다(cur = 읽기 전용 스냅샷).

    `build_qc_plan` 의 뒷부분을 그대로 떼어 낸 것이다(동작 불변 — 이 파일의 시험이 고정). 플래그를 다른 길로 만든 호출자(실시간 재시도 루프
    `scripts.qc_retry_loop` 는 저장된 받아쓰기 글을 임계판 2 로 다시 잰다)도 같은 건너뜀 규칙·역연산·보관 검사를 쓴다. 종류는 qp.kinds, 임계판 사유의 판은 qp.threshold_version.
    """
    infra = cfg.infra.infra_id
    kinds, th_version = qp.kinds, qp.threshold_version
    for f in flagged.values():
        for k in f.runs:
            qp.flagged[k] += 1
    want_spk = set(speakers or ())
    want_utt = set(utt_ids or ())
    ids = sorted(u for u, f in flagged.items() if (not want_utt or u in want_utt) and (not want_spk or f.speaker_id in want_spk))
    utts: dict[int, dict] = {}
    for part in chunks(ids):
        cur.execute("SELECT utt_id, batch_id, infra_id, speaker_id, bin_id, text_id, text, pron, status, filepath, file_bytes, n_syllables,"
                    f" CAST(duration_sec AS DOUBLE) AS dur, hit_token_limit FROM utterances WHERE utt_id IN ({','.join(['%s'] * len(part))})", part)
        utts.update({int(r["utt_id"]): r for r in cur.fetchall()})
    spk_ids = sorted({u["speaker_id"] for u in utts.values()})
    active: dict[str, bool] = {}
    peers: dict[tuple[str, str], list[dict]] = {}
    for part in chunks(spk_ids):
        marks = ",".join(["%s"] * len(part))
        cur.execute(f"SELECT speaker_id, active FROM speakers WHERE speaker_id IN ({marks})", part)
        active.update({r["speaker_id"]: bool(r["active"]) for r in cur.fetchall()})
        cur.execute(f"SELECT utt_id, speaker_id, text_id, retry_state, retry_utt_id, error_kind FROM utt_failures WHERE speaker_id IN ({marks})", part)
        for r in cur.fetchall():
            peers.setdefault((r["speaker_id"], r["text_id"]), []).append(r)
    plan = qp.plan
    targets: list[Target] = []
    for uid in ids:
        f, u = flagged[uid], utts.get(uid)
        if u is None:
            plan.skip("발화 없음(정리됨)", [uid])
            continue
        kind = f.kind(kinds)
        if u["infra_id"] != infra:
            plan.skip("다른 인프라의 발화", [uid])
        elif not f.th_ok:
            plan.skip(f"측정 임계판 불일치(qc threshold_version ≠ {th_version})", [uid])
        elif u["status"] != "synthesized":
            plan.skip(f"발화 상태 {u['status']}(합성 성공이 아님 — 이미 실패·재시도 중·계획 중)", [uid])
        elif u["dur"] is None:
            plan.skip("발화 길이(duration_sec) 없음", [uid])
        elif u["speaker_id"] not in active:
            plan.skip("화자 정보 없음(planner 가 재시도를 거부한다)", [uid])
        elif not active[u["speaker_id"]]:
            plan.skip("화자 비활성(planner 가 재시도를 거부한다)", [uid])
        elif not (u["text"] or "").strip():
            plan.skip("문장이 비었다(planner 가 재시도를 거부한다)", [uid])
        else:
            chain = peers.get((u["speaker_id"], u["text_id"]), [])
            if any(int(p["utt_id"]) != uid and p["retry_state"] in OPEN_STATES for p in chain):
                plan.skip("같은 문장의 재시도·채택 요청이 진행 중(requested·queued·accept_requested)", [uid])
            elif any(p["retry_state"] == "done" and p["retry_utt_id"] is not None and int(p["retry_utt_id"]) != uid for p in chain):
                plan.skip("같은 문장에 다른 성공 발화가 있음(재시도 done)", [uid])
            else:
                hit = None if u["hit_token_limit"] is None else int(u["hit_token_limit"])
                t = Target(uid, int(u["batch_id"]), u["speaker_id"], int(u["bin_id"]), u["filepath"], int(u["file_bytes"] or 0),
                           int(u["n_syllables"]), float(u["dur"]), error_text(kind, f, kinds, hit), f"{REQUESTER}{f.runs[kind]}:{kind}"[:64])
                targets.append(t)
                qp.qc_kind[uid], qp.hit_limit[uid] = kind, hit
                if kind == "tail":
                    qp.pron_changes[uid] = retry_pron(KIND_TRUNCATED, u["pron"], cfg.planner.pron_punct) != u["pron"]
                streak, _ = bad_audio_streak([*[(int(p["utt_id"]), p["error_kind"]) for p in chain], (uid, t.kind)], uid)
                if streak >= cfg.synth_worker.audio_reject.max_repeats:
                    qp.will_close.append(uid)
    plan_targets(cur, plan, targets, cfg.thresholds.provisional, limit)
    kept = {t.utt_id for t in plan.targets}
    qp.will_close = [u for u in qp.will_close if u in kept]
    for d in (qp.qc_kind, qp.hit_limit, qp.pron_changes):
        for u in [u for u in d if u not in kept]:
            del d[u]
    root_real = os.path.realpath(plan.storage_root)
    for t in plan.targets:
        if not t.filepath or plan.files.get(t.utt_id) is None:
            qp.archive[t.utt_id] = "missing"
            continue
        if qp.keep_file:      # 옮기지 않는다 — 보관 위치 검사·거부 사유가 없다(원래 자리의 파일 상태만 본다)
            qp.archive[t.utt_id] = "keep" if plan.files[t.utt_id].status == "ok" else "missing"
            continue
        rel = storage.failed_relpath(t.speaker_id, t.batch_id, t.utt_id)
        try:
            dst = storage.failed_abspath(root_real, rel)
        except StorageError as e:
            plan.blockers.append(f"보관 경로 거부: utt {t.utt_id} {rel!r} — {e}")
            continue
        src_ok = plan.files[t.utt_id].status == "ok"
        dst_state = _file_state(dst)
        if dst_state == "refused":
            plan.blockers.append(f"보관 경로가 일반 파일이 아님: utt {t.utt_id} {rel!r}")
        elif src_ok and dst_state == "ok":
            plan.blockers.append(f"보관 위치에 이미 파일이 있음(덮어쓰지 않는다): utt {t.utt_id} {rel!r}")
        else:
            qp.archive[t.utt_id] = "move" if src_ok else ("already" if dst_state == "ok" else "missing")
    return qp


def _file_state(p: Path) -> str:
    """ok(일반 파일) · missing · refused(링크·폴더 등)."""
    try:
        st = os.lstat(p)
    except (FileNotFoundError, NotADirectoryError):
        return "missing"
    return "ok" if stat.S_ISREG(st.st_mode) else "refused"


def run_qc_plan(creds: DbCreds, cfg: AppConfig, run_ids: Sequence[int] | None, eval_version: str | None, kinds: Sequence[str],
                speakers: Sequence[str] | None = None, utt_ids: Sequence[int] | None = None, limit: int | None = None,
                th_version: int = THRESHOLD_VERSION, keep_file: bool = False) -> QcPlan:
    """읽기 전용 세션·단일 스냅샷 트랜잭션으로 계획을 만든다."""
    ro = make_readonly_db(creds, cfg.db.retry_max_sec)
    try:
        return ro.call_with_retry(lambda cur: build_qc_plan(cur, cfg, run_ids, eval_version, kinds, speakers, utt_ids, limit, th_version, keep_file))
    finally:
        ro.close()


# ---------------------------------------------------------------- 실행


def archive_files(root_real: str, fixes: Sequence[Any]) -> tuple[list[tuple[str, str]], int, int]:
    """이 chunk 대상의 소리를 보관 위치로 옮기고 각 Target.audio_path 를 정한다(옮기기 직전에 다시 검사). 반환 (옮긴 [(원래, 보관)] 절대 경로, 오류 수, 이미 옮김 수).

    원래 자리에 없고 보관 위치에 있으면 이미 옮긴 것(이전 실행이 DB 전에 멈춤)으로 보고 그 경로를 쓴다. 둘 다 없으면 audio_path=None(들을 소리 없음).
    """
    moved: list[tuple[str, str]] = []
    errors = already = 0
    for f in fixes:
        for t in f.targets:
            t.audio_path = None
            if not t.filepath:
                continue
            rel = storage.failed_relpath(t.speaker_id, t.batch_id, t.utt_id)
            try:
                dst = storage.failed_abspath(root_real, rel)
            except StorageError as e:
                log.error("보관 경로 거부 utt %d: %s", t.utt_id, e)
                errors += 1
                continue
            fe = inspect_file(root_real, t.filepath)
            dst_state = _file_state(dst)
            if fe.status == "refused" or dst_state == "refused":
                log.error("이동 직전 재검사에서 거부 utt %d: %s %s", t.utt_id, t.filepath, fe.reason or "보관 경로가 일반 파일이 아님")
                errors += 1
                continue
            if fe.status == "missing":
                t.audio_path = rel if dst_state == "ok" else None
                already += dst_state == "ok"
                continue
            if dst_state == "ok":
                log.error("보관 위치에 이미 파일이 있음 utt %d: %s", t.utt_id, rel)
                errors += 1
                continue
            src = os.path.join(root_real, t.filepath)
            try:
                dst.parent.mkdir(parents=True, exist_ok=True)
                storage.failed_abspath(root_real, rel)          # 만든 폴더까지 링크가 아닌지 다시 본다
                os.replace(src, dst)
            except (OSError, StorageError) as e:
                log.error("보관 이동 실패 utt %d: %s -> %s: %s", t.utt_id, src, dst, e)
                errors += 1
                continue
            moved.append((src, str(dst)))
            t.audio_path = rel
    return moved, errors, already


def default_keep_ledger() -> Path:
    """`--keep-file` 저널의 기본 위치 — 프로젝트의 output/(gitignore 영역)."""
    return Path(__file__).resolve().parents[2] / "output" / "qc_keep_file_ledger.jsonl"


def append_ledger(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    """저널(JSON Lines)에 추가만 한다 — 쓰고 fsync 까지. Raises: OSError(호출자가 DB 를 바꾸기 전에 멈춘다)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def keep_rows(plan: Plan, fixes: Sequence[Any], phase: str, infra: str) -> list[dict[str, Any]]:
    """이 chunk 의 저널 줄. before_db 는 원래 경로까지(DB 가 filepath 를 비우기 전의 유일한 기록), applied 는 확인 줄 하나."""
    ts = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    ts_list = [t for f in fixes for t in f.targets]
    if phase == "applied":
        return [{"phase": phase, "infra": infra, "at": ts, "utt_ids": [t.utt_id for t in ts_list]}]
    return [{"phase": phase, "infra": infra, "at": ts, "utt_id": t.utt_id, "speaker_id": t.speaker_id, "batch_id": t.batch_id,
             "filepath": t.filepath, "file_bytes": t.file_bytes, "requested_by": t.requested_by, "file_state": plan.files[t.utt_id].status}
            for t in ts_list]


def move_back(moved: Sequence[tuple[str, str]]) -> int:
    """옮긴 소리를 원래 자리로 되돌린다(DB 가 롤백됐을 때). 되돌리지 못한 수."""
    bad = 0
    for src, dst in reversed(moved):
        try:
            os.replace(dst, src)
        except OSError as e:
            log.error("되돌리기 실패 %s -> %s: %s (다시 실행하면 「이미 옮김」으로 이어진다)", dst, src, e)
            bad += 1
    return bad


def remove_empty_dirs(root_real: str, moved: Sequence[tuple[str, str]]) -> int:
    """옮긴 소리의 원래 배치 폴더가 비었으면 지운다(비었을 때만 성공한다). 지운 수."""
    n = 0
    for d in sorted({os.path.dirname(src) for src, _ in moved}):
        if d != root_real and d.startswith(root_real + os.sep):
            try:
                os.rmdir(d)
                n += 1
            except OSError:
                pass
    return n


def confirm(creds: DbCreds, qp: QcPlan, retry_max_sec: float, chunk_speakers: int = DEFAULT_CHUNK_SPEAKERS,
            keep_ledger: Path | None = None) -> tuple[int, dict[str, Any]]:
    """실제 처리. chunk 마다 소리 보관 이동 → DB 한 트랜잭션(실패하면 옮긴 소리를 되돌린다). 반환 (exit code, 결과).

    qp.keep_file 이면 소리를 옮기지 않고(audio_path=None) chunk 마다 저널(keep_ledger — 기본 `default_keep_ledger()`)에 원래 경로를 적은 뒤 DB 를 바꾼다. 저널 쓰기 실패 = DB 를 바꾸지 않고 exit 5.
    """
    plan = qp.plan
    db = Db(creds, 2, retry_max_sec)
    root_real = os.path.realpath(plan.storage_root)
    res: dict[str, Any] = {"chunks_done": 0, "files": Counter(), "db": Counter(), "chunk_tx_sec_max": 0.0}
    try:
        if not db.advisory_lock(LOCK.format(infra=plan.infra_id)):
            plan.blockers.append(f"다른 mark_bad_audio·qc_mark_retry 가 실행 중(advisory lock {LOCK.format(infra=plan.infra_id)})")
            return EXIT_REFUSED, res
        for fixes in chunk_fixes(plan, chunk_speakers):
            if qp.keep_file:
                ledger = keep_ledger or default_keep_ledger()
                for f in fixes:
                    for t in f.targets:
                        t.audio_path = None
                try:
                    append_ledger(ledger, keep_rows(plan, fixes, "before_db", plan.infra_id))
                except OSError as e:
                    log.error("keep-file 저널 쓰기 실패 %s: %s", ledger, e)
                    res["aborted"] = f"keep-file 저널 쓰기 실패 — 이 chunk 의 DB 는 바꾸지 않았다({type(e).__name__})"
                    return EXIT_FAILED, res
                moved, errors, already = [], 0, 0
            else:
                moved, errors, already = archive_files(root_real, fixes)
            res["files"]["moved"] += len(moved)
            res["files"]["already_archived"] += already
            if errors:
                res["files"]["errors"] += errors
                res["files"]["moved_back_failed"] += move_back(moved)
                res["aborted"] = f"보관 이동 오류 {errors}건 — 이 chunk 의 DB 는 바꾸지 않았다(옮긴 소리는 되돌림)"
                return EXIT_FAILED, res
            t0 = time.monotonic()
            try:
                d = db.call_with_retry(lambda cur, fixes=fixes: apply_chunk(cur, plan, fixes))
            except Exception as e:   # MarkAbort·1062 등 — 그 chunk 는 롤백됐다
                res["files"]["moved_back_failed"] += move_back(moved)
                if isinstance(e, DBUnavailable):
                    raise
                res["aborted"] = str(e) if isinstance(e, MarkAbort) else f"{type(e).__name__}: {e}"
                return EXIT_FAILED, res
            res["chunk_tx_sec_max"] = max(res["chunk_tx_sec_max"], round(time.monotonic() - t0, 3))
            if qp.keep_file:
                res["files"]["kept"] += sum(len(f.targets) for f in fixes)
                try:
                    append_ledger(ledger, keep_rows(plan, fixes, "applied", plan.infra_id))
                except OSError as e:   # DB 는 이미 커밋됐다 — before_db 줄이 있으므로 경로는 잃지 않는다
                    log.error("keep-file 저널 확인 줄 쓰기 실패 %s: %s", ledger, e)
                    res["ledger_applied_write_failed"] = True
            res["files"]["dirs_removed"] += remove_empty_dirs(root_real, moved)
            res["db"].update(d)
            res["chunks_done"] += 1
        bad = post_check(creds, plan, retry_max_sec)
        res["ledger_mismatches"] = bad[:20]
        return (EXIT_FAILED if bad else EXIT_OK), res
    finally:
        db.close()


# ---------------------------------------------------------------- 진행 확인 (읽기만)


def status(creds: DbCreds, cfg: AppConfig, run_ids: Sequence[int] | None, eval_version: str | None) -> dict[str, Any]:
    """이 도구가 만든 실패 행(에러 본문의 qc 표식 — QC_MARK_RE)을 라운드별 상태로 센다. 읽기 전용."""
    ro = make_readonly_db(creds, cfg.db.retry_max_sec)

    def run(cur: Any) -> dict[str, Any]:
        used, excluded = select_runs(cur, run_ids, eval_version)
        want = {int(r["run_id"]) for r in used} | {int(r["run_id"]) for r in excluded if r.get("status")}
        cur.execute("SELECT f.utt_id, f.speaker_id, f.retry_state, f.retry_utt_id, f.error, f.requested_by, r.status AS rstatus FROM utt_failures f"
                    " LEFT JOIN utterances r ON r.utt_id=f.retry_utt_id WHERE f.infra_id=%s AND (f.error LIKE %s OR f.error LIKE %s) ORDER BY f.utt_id",
                    (cfg.infra.infra_id, "%truncated audio: qc %", "%runaway tail: qc %"))
        by: Counter = Counter()
        closed: Counter = Counter()
        done_ids: list[int] = []
        spk: set[str] = set()
        for r in cur.fetchall():
            m = QC_MARK_RE.search(r["error"] or "")
            if m is None or int(m.group(3)) not in want:
                continue
            err = r["error"] or ""
            if r["retry_state"] == "done" and err.startswith("채택: "):
                st = "accepted"
            elif r["retry_state"] == "done":
                st = "retry_ok"
                done_ids.append(int(r["retry_utt_id"]))
                spk.add(r["speaker_id"])
            elif r["retry_state"] == "failed_again" and err.startswith(REFUSE_PREFIX):
                st = "closed"
                closed[err[len(REFUSE_PREFIX):].split(ORIGIN_SEP, 1)[0]] += 1
            elif r["retry_state"] == "failed_again":
                st = "retry_bad"               # 재시도 발화가 또 실패(작업자 판정) 또는 다음 품질 평가가 다시 잡음 — 그 발화의 실패 행이 따로 있다
            else:
                st = r["retry_state"]
            by[(m.group(2), st)] += 1
        out: dict[str, dict[str, int]] = {}
        for (k, st), n in sorted(by.items()):
            out.setdefault(k, {})[st] = n
        return {"runs": [int(r["run_id"]) for r in used], "by_kind": out, "closed_reasons": dict(closed),
                "retry_ok_utts": len(done_ids), "retry_ok_utt_ids": done_ids[:20], "retry_ok_speakers": sorted(spk)}

    try:
        return ro.call_with_retry(run)
    except pymysql.err.MySQLError as e:
        err = qc_input_error(e)
        if err is not None:
            raise err from e
        raise
    finally:
        ro.close()


# ---------------------------------------------------------------- 출력


def summary(qp: QcPlan) -> dict[str, Any]:
    """사람·JSON 출력이 같이 쓰는 숫자."""
    plan = qp.plan
    ts = plan.targets
    sb = plan.sb_delta()
    tot = {c: sum(d[c] for d in sb.values()) for c in ("synth_sec", "synth_utts", "synth_syllables", "file_bytes", "cheap_pass_unqc_sec")}
    arch = Counter(qp.archive.values())
    tail = [u for u, k in qp.qc_kind.items() if k == "tail"]
    return {
        "runs": [{k: r.get(k) for k in ("run_id", "eval_version", "kind", "arm", "status")} for r in qp.runs_used],
        "runs_excluded": [{k: r.get(k) for k in ("run_id", "eval_version", "arm", "status", "threshold_version")} for r in qp.runs_excluded],
        "threshold_version": qp.threshold_version, "kinds": list(qp.kinds), "flagged": dict(qp.flagged), "unselected": qp.unselected,
        "targets": len(ts), "batches": len(plan.fixes), "speakers": len({t.speaker_id for t in ts}),
        "by_qc_kind": dict(sorted(Counter(qp.qc_kind.values()).items())), "by_error_kind": dict(sorted(Counter(t.kind for t in ts).items())),
        "tail_hit_token_limit": {"1": sum(1 for u in tail if qp.hit_limit.get(u) == 1), "0": sum(1 for u in tail if qp.hit_limit.get(u) == 0),
                                 "null": sum(1 for u in tail if qp.hit_limit.get(u) is None)},
        "tail_retry_pron": {"changed": sum(1 for u in tail if qp.pron_changes.get(u)), "same": sum(1 for u in tail if not qp.pron_changes.get(u))},
        "will_close_now": len(qp.will_close), "will_close_examples": qp.will_close[:5],
        "top_speakers": Counter(t.speaker_id for t in ts).most_common(10),
        "skipped": dict(plan.skipped), "skip_examples": plan.skip_examples, "limited": plan.limited,
        "files": {"move": arch.get("move", 0), "bytes": sum(plan.files[t.utt_id].size for t in ts if qp.archive.get(t.utt_id) == "move"),
                  "already_archived": arch.get("already", 0), "missing": arch.get("missing", 0),
                  **({"keep": arch.get("keep", 0), "keep_bytes": sum(plan.files[t.utt_id].size for t in ts if qp.archive.get(t.utt_id) == "keep")} if qp.keep_file else {})},
        **({"keep_file": True} if qp.keep_file else {}),
        **({"rule_excluded": dict(sorted(qp.rule_excluded.items()))} if any(k in RULE_KINDS for k in qp.kinds) else {}),
        "agg_speaker_bin": {"keys": len(sb), **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in tot.items()}},
        "agg_worker_hourly_rows": len(plan.hourly_keys()),
        "retry_links_to_close": sum(len(v) for v in plan.retry_links.values()), "blockers": plan.blockers,
    }


def render(qp: QcPlan, mode: str, chunk_speakers: int, result: dict | None = None) -> str:
    """사람이 읽는 요약."""
    s = summary(qp)
    plan = qp.plan
    L = [f"[품질 평가 → 재시도 · {mode}] infra={plan.infra_id} · 임계판 {qp.threshold_version} · 종류 {','.join(qp.kinds)} · 라운드 {[r['run_id'] for r in s['runs']] or '없음'}"]
    if s["runs_excluded"]:
        L.append(f"  제외한 라운드(status ≠ done — 진행 중이거나 없음 · 또는 임계판 ≠ {qp.threshold_version}): "
                 + ", ".join(f"{r['run_id']}({r['status']}" + (f", 판 {r['threshold_version']}" if r.get("threshold_version") not in (None, qp.threshold_version) else "") + ")"
                             for r in s["runs_excluded"]))
    L.append("  플래그 켜진 발화(측정 행, 겹침 포함): " + (" · ".join(f"{k} {v}" for k, v in s["flagged"].items()) or "없음"))
    if s["unselected"]:
        L.append("  고르지 않은 종류(참고 — 처리하지 않음, 고르려면 --kinds 에 명시): "
                 + " · ".join(f"{k} {v['flagged']}건(그중 고른 종류에 안 걸려 빠지는 {v['only']}건)" for k, v in s["unselected"].items()))
    if "rule_excluded" in s:
        L.append("  규칙 종류(empty·bad_cer)에서 고르지 않은 발화(건수만 — 처리하지 않음): "
                 + (" · ".join(f"{RULE_LABEL.get(k, k)} {v}건" for k, v in s["rule_excluded"].items()) or "없음"))
    if plan.blockers:
        L.append(f"거부 사유 {len(plan.blockers)}건 (아무것도 하지 않는다):")
        L += [f"  - {b}" for b in plan.blockers[:20]]
    L.append(f"대상 {s['targets']}건 (배치 {s['batches']}개 · 화자 {s['speakers']}명): "
             + (" · ".join(f"{k} {v}" for k, v in s["by_qc_kind"].items()) or "없음"))
    if s["targets"]:
        L.append("  분류(utt_failures.error_kind): " + " · ".join(f"{k} {v}" for k, v in s["by_error_kind"].items()))
        th, tp = s["tail_hit_token_limit"], s["tail_retry_pron"]
        if sum(th.values()):
            L.append(f"  끝 잘림: 상한 도달 {th['1']} · 미도달 {th['0']} · 모름 {th['null']} (상한 도달은 쉼표 치환으로 안 고쳐진다 — 반복 실패로 닫힐 수 있다)"
                     f" / 재시도 pron 이 바뀜 {tp['changed']} · 그대로(같은 입력·새 seed) {tp['same']}")
        if s["will_close_now"]:
            L.append(f"  planner 가 재시도 없이 바로 「반복 실패」로 닫을 것 {s['will_close_now']}건(같은 문장 연속 거부 ≥ max_repeats — 보관 소리는 남는다, 예: utt {s['will_close_examples']})")
        L.append("  화자 상위: " + ", ".join(f"{k} {v}" for k, v in s["top_speakers"]))
    if plan.skipped:
        L.append(f"건너뜀 {sum(plan.skipped.values())}건 (처리하지 않는다 — 사유를 먼저 확인):")
        L += [f"  - {k}: {v}건 (예: utt {plan.skip_examples.get(k, [])})" for k, v in sorted(plan.skipped.items())]
    if plan.limited:
        L.append(f"--limit 로 이번에 미룬 대상 {plan.limited}건(다음 실행에서 처리)")
    f = s["files"]
    if qp.keep_file:
        L.append(f"소리: --keep-file — 옮기지 않고 원래 자리에 둔다(audio_path=NULL · 재시도가 성공해도 작업자가 지우지 않는다) {f['keep']}개 ({f['keep_bytes']} B) / 소리 없음 {f['missing']}"
                 " · 원래 경로는 저널(--keep-ledger)에 적는다")
    else:
        L.append(f"소리: 보관 위치(_failed_audio)로 옮길 것 {f['move']}개 ({f['bytes']} B) / 이미 옮김 {f['already_archived']} / 소리 없음 {f['missing']}")
    a = s["agg_speaker_bin"]
    L.append(f"집계 차감: agg_speaker_bin {a['keys']}키 — 합성 시간 −{a['synth_sec'] / 3600:.4f} h · 합성 발화 −{a['synth_utts']} · 음절 −{a['synth_syllables']}"
             f" · 파일 용량 −{a['file_bytes']} B · 싼 점수 합격(credit) −{a['cheap_pass_unqc_sec']:.2f} s / agg_worker_hourly {s['agg_worker_hourly_rows']}행 / batches {s['batches']}행 재계산")
    L.append(f"utt_failures 새 행 {s['targets']}개(retry_state=requested, requested_by=qc:<run>:<종류>) — planner 가 다음 tick 에 재시도 배치를 만든다"
             + (f" · 재시도 결과였던 발화의 원래 행 {s['retry_links_to_close']}개 done → failed_again" if s["retry_links_to_close"] else "")
             + f" / 트랜잭션 {len(chunk_fixes(plan, chunk_speakers))}개(화자 {chunk_speakers}명씩)")
    if result:
        L.append("실행 결과: " + json.dumps(result, ensure_ascii=False, default=str))
    elif mode.startswith("DRY") and not plan.empty:
        L.append("→ 실제로 처리하려면 같은 명령에 --confirm")
    return "\n".join(L)


def parse_kinds(text: str) -> tuple[str, ...]:
    """`tail,repeat,collapse` → 우선순위 순 튜플. Raises: ConfigError."""
    got = [k.strip() for k in text.split(",") if k.strip()]
    bad = [k for k in got if k not in QC_KINDS]
    if not got or bad:
        raise ConfigError("--kinds", f"{QC_KINDS} 중 하나 이상(쉼표로) — 받음 {text!r}")
    return tuple(k for k in QC_KINDS if k in got)


def main(argv: list[str] | None = None) -> int:
    """CLI. 기본 dry-run, --confirm 이면 처리, --status 는 진행 확인."""
    ap = argparse.ArgumentParser(prog="qc_mark_retry", description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--env-file", default=".env")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--run-id", type=int, nargs="+", help="qc_runs.run_id (status=done 인 것만 쓴다)")
    src.add_argument("--eval-version", help="이 eval_version 의 모든 done 라운드")
    ap.add_argument("--kinds", default=",".join(DEFAULT_KINDS),
                    help="tail·repeat·collapse·empty·bad_cer 중(쉼표). 기본 tail,repeat — collapse 는 명시할 때만."
                         " empty·bad_cer 도 명시할 때만(문장·받아쓰기 글 규칙 lib.qc_judge · 분류 runaway_tail)")
    ap.add_argument("--threshold-version", type=int, choices=sorted(THRESHOLDS), default=THRESHOLD_VERSION,
                    help=f"이 측정 임계판의 라운드·측정 행만 쓴다(기본 {THRESHOLD_VERSION}) — 다른 판 라운드는 제외, 다른 판 행이 있는 발화는 건너뜀")
    ap.add_argument("--speaker", nargs="+", default=None, help="이 화자들만")
    ap.add_argument("--speakers-file", default=None, help="화자 id 목록 파일(한 줄 하나, # 주석)")
    ap.add_argument("--utt-file", default=None, help="utt_id 목록 파일(한 줄 하나, # 주석) — 플래그 켜진 발화와 교집합")
    ap.add_argument("--limit", type=int, default=None, help="대상 N건 안팎만(배치 단위로 자른다)")
    ap.add_argument("--chunk-speakers", type=int, default=DEFAULT_CHUNK_SPEAKERS, help="트랜잭션 하나에 묶는 화자 수")
    ap.add_argument("--keep-file", action="store_true",
                    help="소리를 _failed_audio 로 옮기지 않고 원래 자리에 둔다(audio_path=NULL — 재시도 성공 때 작업자가 지우지 않는다). 원래 경로는 --keep-ledger 에 적는다. 기본 꺼짐")
    ap.add_argument("--keep-ledger", default=None, help="--keep-file 저널(JSON Lines, 추가만) 경로. 기본 <프로젝트>/output/qc_keep_file_ledger.jsonl")
    ap.add_argument("--confirm", action="store_true", help="실제로 처리한다(없으면 dry-run — 읽기 전용)")
    ap.add_argument("--status", action="store_true", help="이 도구가 만든 재시도 요청의 진행 상태만 센다(읽기 전용)")
    ap.add_argument("--json", action="store_true", help="요약을 JSON 으로 출력")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        cfg = load_config(args.config, env_path=args.env_file)
        creds = load_db_creds(cfg.db.env_prefix)
        kinds = parse_kinds(args.kinds)
        if args.chunk_speakers < 1 or (args.limit is not None and args.limit < 1):
            raise ConfigError("--chunk-speakers/--limit", "1 이상이어야 한다")
        if args.status and args.confirm:
            raise ConfigError("--status", "--confirm 과 함께 쓸 수 없다")
        if args.keep_ledger and not args.keep_file:
            raise ConfigError("--keep-ledger", "--keep-file 과 함께만 쓴다")
        if args.status and args.keep_file:
            raise ConfigError("--status", "--keep-file 과 함께 쓸 수 없다")
        from_file = parse_name_file(args.speakers_file) if args.speakers_file else []
        if args.speakers_file and not from_file:
            raise ConfigError("--speakers-file", "빈 목록")
        speakers = [*(args.speaker or ()), *from_file] or None
        utt_ids = parse_id_file(args.utt_file) if args.utt_file else None
        if args.utt_file and not utt_ids:
            raise ConfigError("--utt-file", "빈 목록")
    except (ConfigError, OSError) as e:
        log.error("설정 오류: %s", e)
        return EXIT_CONFIG
    try:
        if args.status:
            st = status(creds, cfg, args.run_id, args.eval_version)
            print(json.dumps(st, ensure_ascii=False, default=str) if args.json else
                  f"[품질 평가 → 재시도 진행] 라운드 {st['runs']} · 종류별 상태 {st['by_kind']} · 닫힌 사유 {st['closed_reasons']}"
                  f" · 재시도 성공 발화 {st['retry_ok_utts']}건(화자 {len(st['retry_ok_speakers'])}명 — 재측정 대상)")
            return EXIT_OK
        qp = run_qc_plan(creds, cfg, args.run_id, args.eval_version, kinds, speakers, utt_ids, args.limit, args.threshold_version, args.keep_file)
    except QcInputError as e:
        log.error("%s", e)
        return EXIT_REFUSED
    except DBUnavailable as e:
        log.error("DB 불가: %s", e)
        return EXIT_DB
    mode = "CONFIRM" if args.confirm else "DRY-RUN (읽기 전용 — 아무것도 바꾸지 않음)"

    def show(result: dict | None = None) -> None:
        print(json.dumps({**summary(qp), "mode": mode, **({"result": result} if result else {})}, ensure_ascii=False, default=str) if args.json
              else render(qp, mode, args.chunk_speakers, result))

    if qp.plan.blockers or qp.plan.empty or not args.confirm:
        show()
        return EXIT_REFUSED if qp.plan.blockers else EXIT_OK
    try:
        code, res = confirm(creds, qp, cfg.db.retry_max_sec, args.chunk_speakers, Path(args.keep_ledger) if args.keep_ledger else None)
    except DBUnavailable as e:
        log.error("DB 불가: %s", e)
        return EXIT_DB
    show(res)
    return code


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
