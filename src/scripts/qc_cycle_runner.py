'품질 자동 순환 러너'

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import signal
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pymysql

_SRC = str(Path(__file__).resolve().parents[1])
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from lib.config import AppConfig, DbCreds, load_config, load_db_creds  # noqa: E402
from lib.errors import ConfigError, DBUnavailable  # noqa: E402
from lib.failures import REFUSE_PREFIX  # noqa: E402
from lib.qc_judge import (  # noqa: E402,F401 — hangul_only·letters·has_alnum 은 이 이름으로도 쓴다(시험·호환)
    CER_EPS,
    bad_cer_reason,
    empty_reason,
    hangul_only,
    has_alnum,
    letters,
)
from lib.qc_metrics import nfc  # noqa: E402
from scripts import qc_cycle_stage0 as S0  # noqa: E402
from scripts import qc_mark_retry as qm  # noqa: E402
from scripts import qc_retry_loop as L  # noqa: E402
from scripts.mark_bad_audio import Plan  # noqa: E402
from scripts.purge_trial import chunks, make_readonly_db  # noqa: E402

log = logging.getLogger("qc_cycle_runner")

EXIT_OK, EXIT_CONFIG, EXIT_REFUSED, EXIT_HALTED = L.EXIT_OK, L.EXIT_CONFIG, L.EXIT_REFUSED, L.EXIT_HALTED
PROJECT = Path(__file__).resolve().parents[2]
CYCLE_KINDS = qm.QC_KINDS                                                # 우선순위 순(한 발화에 여럿이면 앞의 것이 요청 종류) — qc_mark_retry 의 종류 이름·순서 그대로
DETAIL_KEYS = ("len_ratio", "tail_missing_syl", "repeat_unit", "n_tok", "cer")   # 후보에 남기는 측정값(에러 본문·통계) — 빈 소리는 asr_text 를 더한다
DEFAULT_EVAL_VERSIONS = ("w3gpu-2", "w3gpu-retest")
FRESH_SEC = 180                                                          # 작업자 심장박동(30 s 주기)이 이 안에 있으면 살아 있다
OPEN_STATES = ("requested", "queued")
RESOLVED = ("pass", "fail", "exhausted", "accepted", "missing", "not_applied")
MAX_HOPS = 4                                                             # 회수: 작업자 실패로 이어진 재합성 사슬을 이만큼 따라간다
SQUEUE_NAMES = {"synth": "synth-worker", "retest": "qc-retest", "retry_loop": "qc-retry-loop", "chain": "qc-chain"}
_STAGE0_ROOT = PROJECT / "output" / "qc_cycle_stage0"


# ---------------------------------------------------------------- 고르기 규칙 (순수)


@dataclass(frozen=True)
class Rules:
    """발화 단위 이상 고르기 규칙"""

    kinds: tuple[str, ...] = CYCLE_KINDS
    cer_bad_min: float = 0.5       # 큰 CER: cer ≥ 이 값 이고 text 에 숫자·영문 없음
    cer_border_min: float = 0.2    # 이 값 초과 · cer_bad_min 미만은 「경계」— 건수만
    empty_max_chars: int = 2       # 빈 소리: 받아쓰기 글자(문자·숫자 — 문장부호·공백 제외) ≤ 이 값 이고 text 가 한글만

    def validate(self) -> None:
        """값 범위. Raises: ConfigError."""
        if not self.kinds or any(k not in CYCLE_KINDS for k in self.kinds):
            raise ConfigError("--kinds", f"{CYCLE_KINDS} 중 하나 이상(쉼표로)")
        if not (0 <= self.cer_border_min < self.cer_bad_min) or self.empty_max_chars < 0:
            raise ConfigError("--cer-*", "0 ≤ --cer-border-min < --cer-bad-min · --empty-max-chars ≥ 0")


def parse_kinds(text: str) -> tuple[str, ...]:
    """`tail,bad_cer` → 우선순위 순 튜플. Raises: ConfigError."""
    got = [k.strip() for k in text.split(",") if k.strip()]
    if not got or any(k not in CYCLE_KINDS for k in got):
        raise ConfigError("--kinds", f"{CYCLE_KINDS} 중 하나 이상(쉼표로) — 받음 {text!r}")
    return tuple(k for k in CYCLE_KINDS if k in got)


def foreign_script(text: str | None) -> bool:
    """한글·영문이 아닌 글자(가나·한자 등)가 있다 — 「한글 표기 외국어를 받아쓰기가 가나·한자로 적은」 경우(설계 §8-1 ② — 빈 소리 오탐의 대부분)를 세는 데 쓴다."""
    return any(ch.isalpha() and not ch.isascii() and not ("가" <= ch <= "힣") and not ("ㄱ" <= ch <= "ㆎ") for ch in nfc(text))


def classify_row(m: Mapping[str, Any], text: str | None, asr_text: str | None, rules: Rules) -> tuple[list[str], str | None]:
    """측정값 m(임계판 2 — `qc_retry_loop.judge_row` 의 m) 하나 → (고른 종류[우선순위 순], 고른 것이 없을 때 「건수만 센다」 사유 또는 None).

    빈 소리·큰 CER 은 문장(text)이 있어야 판정한다 — 받아쓰기 글이 없는 행(저장 플래그만 쓴 행)은 문장을 읽지 않아 「글 없음」으로 센다.
    빈 소리·큰 CER 의 규칙은 `lib.qc_judge.empty_reason`·`bad_cer_reason` 그대로다(CLI `qc_mark_retry` 와 같은 함수 — 정의가 한 곳). 경계(cer_border)만 이 러너가 센다.
    """
    sel = [k for k in ("tail", "repeat", "collapse") if k in rules.kinds and m.get(f"{k}_flag")]
    excl: str | None = None
    if "empty" in rules.kinds:
        why = empty_reason(m.get("empty_flag"), text, asr_text, rules.empty_max_chars)
        if why is None:
            sel.append("empty")
        elif why != "empty_off":                   # 플래그 꺼짐은 이 종류의 대상이 아니다(세지 않는다)
            excl = why
    cer = m.get("cer")
    if "bad_cer" in rules.kinds and cer is not None:
        why = bad_cer_reason(cer, text, rules.cer_bad_min)
        if why is None:
            sel.append("bad_cer")
        elif why != "cer_below":
            excl = excl or why
        elif float(cer) > rules.cer_border_min + CER_EPS:
            excl = excl or "cer_border"
    return sel, (None if sel else excl)


# ---------------------------------------------------------------- 후보 (발화 하나)


@dataclass
class Cand:
    """발화 단위 후보 — 여러 행(라운드)은 종류마다 가장 큰 run_id 로 합친다."""

    utt_id: int
    speaker_id: str
    kinds: dict[str, int] = field(default_factory=dict)        # 종류 → 그 종류를 낸 가장 큰 run_id
    detail: dict[str, Any] = field(default_factory=dict)       # 가장 최근 행의 측정값(에러 문자열·통계용 — DETAIL_KEYS) · 빈 소리면 asr_text(빈 소리를 낸 가장 최근 행의 받아쓰기 글)
    cer: float | None = None
    eval_version: str = ""
    arm: str = ""
    since: str = ""                                            # 처음 잡힌 DB 시각(미룸 순서)

    def primary(self) -> str:
        """요청 종류 = 우선순위가 가장 높은 것."""
        return next(k for k in CYCLE_KINDS if k in self.kinds)

    def kind_list(self) -> list[str]:
        """걸린 종류(우선순위 순)."""
        return [k for k in CYCLE_KINDS if k in self.kinds]

    def merge(self, o: Cand) -> None:
        """같은 발화의 다른 행을 합친다. detail 은 가장 최근 행의 것 — 단 빈 소리의 asr_text 는 **빈 소리를 낸 가장 최근 행**의 것을 지킨다
        (가장 최근 행이 빈 소리가 아니면 그 행 detail 에는 asr_text 가 없어 에러 본문의 asr_chars 가 0 으로 찍힌다). 빈 소리가 없으면 asr_text 키를 두지 않는다(종전 모양)."""
        newer = max(o.kinds.values()) >= max(self.kinds.values(), default=-1)
        e_self, e_o = self.kinds.get("empty", -1), o.kinds.get("empty", -1)
        asr = (o.detail if 0 <= e_o and e_self <= e_o else self.detail).get("asr_text")
        for k, r in o.kinds.items():
            if r >= self.kinds.get(k, -1):
                self.kinds[k] = r
        if newer:
            self.detail, self.cer, self.eval_version, self.arm = o.detail, o.cer, o.eval_version, o.arm
        if "empty" in self.kinds:
            self.detail = {**self.detail, "asr_text": asr}

    def to_json(self) -> dict[str, Any]:
        """state 의 미룸 한 건."""
        return asdict(self)

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> Cand:
        """state → Cand."""
        return cls(int(d["utt_id"]), d["speaker_id"], {k: int(v) for k, v in d["kinds"].items()}, dict(d.get("detail") or {}),
                   d.get("cer"), d.get("eval_version", ""), d.get("arm", ""), d.get("since", ""))


def to_flagged(c: Cand, round_no: int) -> qm.Flagged:
    '후보 → `qc_mark_retry.Flagged`. 종류 이름은 대표 종류 그대로다'
    k = c.primary()
    d = {x: c.detail.get(x) for x in DETAIL_KEYS}
    if k == "empty":
        d["asr_text"] = c.detail.get("asr_text")
    return qm.Flagged(c.utt_id, c.speaker_id, {k: c.kinds[k]}, {k: d}, True, f"cycle r{round_no} {'+'.join(c.kind_list())}")


def attempts_in_chain(chain: Iterable[Mapping[str, Any]]) -> int:
    """같은 (화자, text_id) 의 실패 행 중 품질 평가가 낸 재시도 요청 수(요청자 `qc:` 또는 에러 본문의 qc 표식 — 요청자는 모니터가 덮어쓸 수 있다)."""
    return sum(1 for r in chain if str(r.get("requested_by") or "").startswith(qm.REQUESTER) or qm.QC_MARK_RE.search(str(r.get("error") or "")))


def cap_per_speaker(order: Sequence[int], cands: Mapping[int, Cand], cap: int) -> tuple[list[int], list[int]]:
    """순서를 지키며 화자당 cap 건까지만 남긴다. (남김, 미룸)."""
    seen: Counter = Counter()
    kept, deferred = [], []
    for u in order:
        s = cands[u].speaker_id
        if seen[s] < cap:
            seen[s] += 1
            kept.append(u)
        else:
            deferred.append(u)
    return kept, deferred


def is_spike(new: int, measured: int, lim: L.Limits) -> bool:
    """급등 정지(설계 §8-4): 새 행 ≥ spike_min_rows 이고 새 후보 비율 > spike_rate."""
    return measured >= lim.spike_min_rows and measured > 0 and new / measured > lim.spike_rate


def is_qc_row(r: Mapping[str, Any] | None) -> bool:
    """품질 평가가 낸 실패 행인가(측정이 잡아 요청한 것 — 작업자 거부 실패와 구분)."""
    return r is not None and attempts_in_chain([r]) == 1


def decide(req: Mapping[str, Any], f: Mapping[str, Any] | None, final: Mapping[str, Any] | None, final_fail: Mapping[str, Any] | None,
           measured_sel: list[str] | None, max_attempts: int) -> tuple[str, str]:
    """요청 한 건의 지금 결과(결과, 사유). f = 요청한 발화의 실패 행, final = 사슬 끝 재합성 발화(utterances 행 또는 None), final_fail = 그 발화의 실패 행,
    measured_sel = 그 발화 측정 행의 고른 종류(측정 없음 None · 이상 없음 []). 결과: pass · fail · exhausted · accepted · waiting · missing · not_applied."""
    if f is None:
        return ("not_applied", "실패 행 없음 — 확정이 일부만 반영됐다") if req.get("uncertain") else ("missing", "실패 행 없음")
    err = str(f.get("error") or "")
    st = f.get("retry_state")
    if st == "done" and err.startswith("채택: "):
        return "accepted", "사람이 「실패 아님」으로 채택"
    if st == "failed_again" and err.startswith(REFUSE_PREFIX):
        return "exhausted", "planner 가 반복 실패로 닫음(max_repeats)"
    if st in ("none", "requested", "queued", "accept_requested") or f.get("retry_utt_id") is None:
        return "waiting", f"합성 대기({st})"
    bad_next = "fail" if int(req.get("attempt") or 1) < max_attempts else "exhausted"
    if final is None:
        return "waiting", "재합성 발화 없음(정리됨?)"
    if final["status"] == "planned":
        return "waiting", "합성 중"
    if final["status"] == "failed":
        if is_qc_row(final_fail):
            return bad_next, "재합성본이 측정에서 또 걸림(다시 요청됨)" if bad_next == "fail" else "재합성본이 또 걸림 — 시도를 다 씀"
        if final_fail is not None and str(final_fail.get("error") or "").startswith(REFUSE_PREFIX):
            return "exhausted", "합성 단계 반복 실패로 닫힘"
        return "waiting", "합성 단계 실패 — 작업자 재시도 중"
    if measured_sel is None:
        return "waiting", "재검사 대기"
    if not measured_sel:
        return "pass", "재검사 통과"
    return bad_next, f"재검사에서 또 걸림({'+'.join(measured_sel)})" + ("" if bad_next == "fail" else " — 시도를 다 씀")


# ---------------------------------------------------------------- 화자 단위 후보 (참고 — 자동 처리하지 않는다)


def load_baseline(path: Path | None) -> dict[str, dict[str, Any]]:
    """stage0 `speaker_candidates.tsv` → {화자: {status, class, n, leak}}. 없으면 {}."""
    if path is None or not path.is_file():
        return {}
    out: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            out[r["speaker_id"]] = {"status": r.get("status") or "active", "class": r.get("class") or "", "n": int(r.get("n") or 0), "leak": int(r.get("leak") or 0)}
    return out


def latest_stage0(root: Path = _STAGE0_ROOT) -> Path | None:
    """가장 최근(수정 시각) stage0 출력의 화자 후보표."""
    got = sorted(root.glob("*/speaker_candidates.tsv"), key=lambda p: p.stat().st_mtime) if root.is_dir() else []
    return got[-1] if got else None


def rollup(baseline: Mapping[str, Mapping[str, Any]], acc: Mapping[str, Sequence[int]], p: S0.Params) -> dict[str, Any]:
    """기준(stage0) + 이번까지 누적한 전수검사 행(acc: 화자 → [측정 수, 누출 수]) → 화자 단위 후보(SUSPECT_REF, 활성 화자만) 현황. `qc_cycle_stage0.classify_speaker` 그대로."""
    base = {s for s, b in baseline.items() if b.get("class") == "SUSPECT_REF" and b.get("status", "active") == "active"}
    cur: set[str] = set()
    for s in set(baseline) | set(acc):
        b = baseline.get(s, {})
        if b.get("status", "active") != "active":
            continue
        dn, dl = acc.get(s, (0, 0))
        if S0.classify_speaker(S0.SpeakerAgg(n=int(b.get("n") or 0) + int(dn), leak=int(b.get("leak") or 0) + int(dl)), p) == "SUSPECT_REF":
            cur.add(s)
    skip = cur | {s for s, b in baseline.items() if b.get("status") in ("excluded", "purged")}
    return {"baseline": len(base), "current": len(cur), "added": sorted(cur - base), "removed": sorted(base - cur), "suspects": cur, "skip": skip}


# ---------------------------------------------------------------- 자원 (읽기만)


def read_squeue(path: Path | None, max_age: float, now: float | None = None) -> dict[str, Any] | None:
    """감싸는 sbatch 가 쓴 squeue 스냅숏(`squeue -h -u <나> -o '%i|%j|%T|%u'`) → job 수. 없거나 max_age 초보다 낡았으면 None(모름)."""
    if path is None:
        return None
    try:
        st = path.stat()
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    age = (now if now is not None else time.time()) - st.st_mtime
    if age > max_age:
        return None
    out: dict[str, Any] = {"age_sec": round(age), "synth_jobs": 0, "synth_pending": 0, "retest_job": 0, "retry_loop_job": 0, "chain_jobs": 0}
    for line in text.splitlines():
        parts = line.strip().split("|")
        if len(parts) < 3:
            continue
        name, state = parts[1], parts[2].upper()
        run = state == "RUNNING"
        if name == SQUEUE_NAMES["synth"]:
            out["synth_jobs"] += run
            out["synth_pending"] += state == "PENDING"
        elif name == SQUEUE_NAMES["retest"]:
            out["retest_job"] += run
        elif name == SQUEUE_NAMES["retry_loop"]:
            out["retry_loop_job"] += run
        elif name.startswith(SQUEUE_NAMES["chain"]):
            out["chain_jobs"] += run
    return out


def read_resource_file(path: Path | None) -> dict[str, Any] | None:
    """자원 조정기 상태 JSON(기본 연동: `scripts.gpu_scaler` 의 `output/qc_eval/scaler/state.json`) → 요약(스칼라 값 · `inflight` · 목록·사전은 건수만). 없거나 깨졌으면 None(바퀴는 계속)."""
    if path is None:
        return None
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(d, dict):
        return None
    out: dict[str, Any] = {}
    for k, v in d.items():
        if k == "inflight" or not isinstance(v, list | dict):
            out[k] = v
        else:
            out[f"{k}_n"] = len(v)
    return out


def file_age(path: Path | None, now: float | None = None) -> int | None:
    """파일 나이(초) — 없으면 None."""
    try:
        return round((now if now is not None else time.time()) - path.stat().st_mtime) if path is not None else None
    except OSError:
        return None


def db_resources(cur: Any, infra: str) -> dict[str, Any]:
    """읽기 전용: 살아 있는 작업자(역할별 — 심장박동 FRESH_SEC 안) · 열린 `qc:` 재시도 요청(상태별)."""
    cur.execute("SELECT role, COUNT(*) AS n FROM workers WHERE infra_id=%s AND state IN ('starting','idle','working')"
                " AND last_heartbeat > NOW() - INTERVAL %s SECOND GROUP BY role", (infra, FRESH_SEC))
    workers = {r["role"]: int(r["n"]) for r in cur.fetchall()}
    cur.execute("SELECT retry_state, COUNT(*) AS n FROM utt_failures WHERE retry_state IN ('requested','queued') AND LEFT(requested_by, 3) = 'qc:' GROUP BY retry_state")
    opened = {r["retry_state"]: int(r["n"]) for r in cur.fetchall()}
    cur.execute("SELECT DISTINCT eval_version FROM qc_runs WHERE status IN ('planned','running') OR finished_at > NOW() - INTERVAL 1 DAY")
    recent = sorted(str(r["eval_version"]) for r in cur.fetchall())
    return {"workers": {k: workers.get(k, 0) for k in ("synth", "planner", "qc")}, "open_requests": {k: opened.get(k, 0) for k in OPEN_STATES},
            "recent_eval_versions": recent}


def unread_eval_versions(res: Mapping[str, Any], eval_versions: Sequence[str]) -> list[str]:
    """최근(열림 · 24시간 안 끝남) 라운드의 eval_version 중 이 러너가 읽지 않는 것 — 재검사가 다른 이름으로 돌면 판정이 조용히 「대기」로만 남는다."""
    return [v for v in res.get("recent_eval_versions") or [] if v not in set(eval_versions)]


def holds(res: Mapping[str, Any], max_open: int) -> list[str]:
    """확정 모드에서 요청을 미루는 사유(빈 목록 = 진행)."""
    why = []
    w = res.get("workers") or {}
    if not w.get("synth"):
        why.append(f"합성 워커 없음(DB 심장박동 {FRESH_SEC}초 안 0)")
    if not w.get("planner"):
        why.append(f"planner 없음(DB 심장박동 {FRESH_SEC}초 안 0) — 요청이 배치가 되지 않는다")
    n_open = sum((res.get("open_requests") or {}).values())
    if n_open >= max_open:
        why.append(f"열린 재시도 요청 {n_open:,} ≥ 상한 {max_open:,}")
    sq = res.get("squeue")
    if sq and sq.get("retry_loop_job"):
        why.append("qc_retry_loop job 이 돌고 있다(같은 일을 두 곳에서 하지 않는다)")
    return why


# ---------------------------------------------------------------- 읽기 (읽기 전용 DB)


def first_open_run(cur: Any, eval_versions: Sequence[str]) -> int:
    """처음 시작할 때의 최소 run_id = 고른 eval_version 중 planned·running 라운드의 가장 작은 id, 없으면 MAX+1(이미 끝난 라운드는 볼 필요가 없다 — 시작 뒤 새 행이 없다)."""
    cond = f" WHERE eval_version IN ({','.join(['%s'] * len(eval_versions))})" if eval_versions else ""
    cur.execute(f"SELECT MIN(CASE WHEN status IN ('planned','running') THEN run_id END) AS lo, MAX(run_id) AS hi FROM qc_runs{cond}", tuple(eval_versions))
    r = cur.fetchone() or {}
    if r.get("lo") is not None:
        return int(r["lo"])
    cur.execute("SELECT COALESCE(MAX(run_id), 0) AS hi FROM qc_runs")
    return int(cur.fetchone()["hi"]) + 1


def run_meta(cur: Any, min_run_id: int) -> dict[int, tuple[str, str]]:
    """run_id → (eval_version, arm)."""
    cur.execute("SELECT run_id, eval_version, arm FROM qc_runs WHERE run_id >= %s", (min_run_id,))
    return {int(r["run_id"]): (r["eval_version"], r["arm"]) for r in cur.fetchall()}


def alive_and_chains(cur: Any, ids: Sequence[int]) -> tuple[dict[int, dict[str, Any]], dict[tuple[str, str], list[dict[str, Any]]]]:
    """후보 발화의 (utterances 행, 같은 (화자, text_id) 의 utt_failures 행들)."""
    utts: dict[int, dict[str, Any]] = {}
    for part in chunks(list(ids)):
        cur.execute(f"SELECT utt_id, speaker_id, text_id, status FROM utterances WHERE utt_id IN ({','.join(['%s'] * len(part))})", list(part))
        utts.update({int(r["utt_id"]): r for r in cur.fetchall()})
    keys = {(u["speaker_id"], u["text_id"]) for u in utts.values() if u["status"] == "synthesized"}
    chains: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for part in chunks(sorted({s for s, _ in keys})):
        cur.execute(f"SELECT utt_id, speaker_id, text_id, requested_by, error, retry_state FROM utt_failures WHERE speaker_id IN ({','.join(['%s'] * len(part))})",
                    list(part))
        for r in cur.fetchall():
            if (r["speaker_id"], r["text_id"]) in keys:
                chains.setdefault((r["speaker_id"], r["text_id"]), []).append(r)
    return utts, chains


class CycleJudge(L.Judge):
    """`qc_retry_loop.Judge`(임계판 2 다시 재기 + 자기 검사 · 프로세스 풀) + 이 순환의 고르기 규칙 · 화자 누적 · 건수만 세는 것.

    `Loop.read_window` 가 `add(scan, rows, kinds, note)` 를 부른다 — scan.counts 는 종전 키(rows · measured · recomputed …)에 `measured_base` · `measured_other` 를 더한다.
    """

    def __init__(self, ref_texts: dict[str, str | None], th: int, procs: int, rules: Rules, meta: Mapping[int, tuple[str, str]]) -> None:
        super().__init__(ref_texts, th, procs)
        self.rules, self.meta = rules, meta
        self.cands: dict[int, Cand] = {}
        self.excluded: Counter = Counter()          # 사유 → 행 수(건수만)
        self.info: Counter = Counter()              # 참고 숫자(고른 것 중 — 예: 큰 CER 인데 받아쓰기가 외국 문자)
        self.leak_rows = 0                          # 누출 행(화자 단위 — 건수만)
        self.spk: dict[str, list[int]] = {}         # 전수검사(arm=base) 행: 화자 → [측정 수, 누출 수]

    def evaluate(self, rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """행마다 `qc_retry_loop.judge_row` 결과(풀이 있으면 풀로)."""
        return self.pool.map(L._one, rows, chunksize=50) if self.pool is not None else [L._one(r) for r in rows]

    def add(self, scan: L.Scan, rows: Sequence[dict[str, Any]], kinds: Sequence[str], note: str) -> None:  # noqa: ARG002 — 종류·표시는 이 순환의 규칙으로 정한다
        """rows 를 재고 고른다(scan 은 종전 집계 · 후보는 self.cands)."""
        c = scan.counts
        for r, x in zip(rows, self.evaluate(rows), strict=True):
            ev, arm = self.meta.get(int(r["run_id"]), ("", ""))
            c["rows"] += 1
            c[x["why"]] += 1
            if x["why"] != "read_error":
                c["measured"] += 1
                c["measured_base" if arm == "base" else "measured_other"] += 1
                if arm == "base":
                    a = self.spk.setdefault(r["speaker_id"], [0, 0])
                    a[0] += 1
                    a[1] += int(r.get("leak_flag") or 0)
            if x["self_bad"]:
                scan.self_bad_n += 1
                if len(scan.self_bad) < 20:
                    scan.self_bad.append({"run_id": int(r["run_id"]), "utt_id": int(r["utt_id"]), "items": x["self_bad"]})
            m = x["m"]
            if m is None:
                continue
            if m.get("leak_flag"):
                self.leak_rows += 1
            sel, excl = classify_row(m, r.get("text"), r.get("asr_text"), self.rules)
            if not sel:
                if excl:
                    self.excluded[excl] += 1
                continue
            if "bad_cer" in sel and foreign_script(r.get("asr_text")):
                self.info["bad_cer_asr_foreign_script"] += 1
            run = int(r["run_id"])
            det = {k: m.get(k) for k in DETAIL_KEYS}
            if "empty" in sel:
                det["asr_text"] = r.get("asr_text")         # 에러 본문 asr_chars(빈 소리를 고를 때만 — 다른 종류의 상태 파일 모양은 종전 그대로)
            cand = Cand(int(r["utt_id"]), r["speaker_id"], {k: run for k in sel}, det,
                        None if m.get("cer") is None else round(float(m["cer"]), 4), ev, arm)
            if cand.utt_id in self.cands:
                self.cands[cand.utt_id].merge(cand)
            else:
                self.cands[cand.utt_id] = cand


MEAS_SQL = (f"SELECT {L.COLS} FROM qc_samples q JOIN qc_runs r ON r.run_id = q.run_id"
            " LEFT JOIN utterances u ON u.utt_id = q.utt_id AND q.asr_text IS NOT NULL WHERE q.utt_id IN ({ids}) AND r.eval_version IN ({evs}) ORDER BY q.run_id")


def harvest(cur: Any, judge: CycleJudge, requests: Mapping[str, Mapping[str, Any]], before_round: int, eval_versions: Sequence[str],
            max_attempts: int) -> list[dict[str, Any]]:
    """이전 바퀴(round < before_round) 요청마다 지금 결과. 읽기만 한다. 반환 = 판정 목록(utt_id · new_utt_id · 결과 · 사유 · CER 전후 …)."""
    ids = sorted(int(u) for u, r in requests.items() if int(r["round"]) < before_round)
    if not ids:
        return []

    def fail_rows(xs: Sequence[int]) -> dict[int, dict[str, Any]]:
        out: dict[int, dict[str, Any]] = {}
        for part in chunks(list(xs)):
            cur.execute(f"SELECT utt_id, retry_state, retry_utt_id, error, requested_by FROM utt_failures WHERE utt_id IN ({','.join(['%s'] * len(part))})", list(part))
            out.update({int(r["utt_id"]): r for r in cur.fetchall()})
        return out

    def utt_rows(xs: Sequence[int]) -> dict[int, dict[str, Any]]:
        out: dict[int, dict[str, Any]] = {}
        for part in chunks(list(xs)):
            cur.execute(f"SELECT utt_id, status FROM utterances WHERE utt_id IN ({','.join(['%s'] * len(part))})", list(part))
            out.update({int(r["utt_id"]): r for r in cur.fetchall()})
        return out

    fr = fail_rows(ids)
    final = {u: (int(f["retry_utt_id"]) if f.get("retry_utt_id") is not None else None) for u, f in fr.items()}
    finals: dict[int, dict[str, Any]] = {}
    final_fail: dict[int, dict[str, Any]] = {}
    for _ in range(MAX_HOPS):                              # 작업자 실패(측정 요청이 아닌 실패)로 이어진 재합성 사슬을 따라간다
        todo = sorted({v for v in final.values() if v is not None and v not in finals})
        if not todo:
            break
        finals.update(utt_rows(todo))
        failed = [v for v in todo if v in finals and finals[v]["status"] == "failed"]
        final_fail.update(fail_rows(failed))
        moved = False
        for u, v in list(final.items()):
            ff = final_fail.get(v) if v is not None else None
            if ff is not None and not is_qc_row(ff) and ff.get("retry_utt_id") is not None and ff.get("retry_state") in ("done", "failed_again") \
                    and not str(ff.get("error") or "").startswith(REFUSE_PREFIX):
                final[u] = int(ff["retry_utt_id"])
                moved = True
        if not moved:
            break
    measured: dict[int, tuple[list[str], float | None, int]] = {}         # 발화 → (고른 종류, cer, run_id) — 가장 큰 run_id 의 행
    want = sorted({v for v in final.values() if v is not None})
    for part in chunks(want):
        sql = MEAS_SQL.format(ids=",".join(["%s"] * len(part)), evs=",".join(["%s"] * len(eval_versions)))
        cur.execute(sql, [*part, *eval_versions])
        rows = list(cur.fetchall())
        for r, x in zip(rows, judge.evaluate(rows), strict=True):
            m = x["m"]
            if m is None:
                continue
            sel, _ = classify_row(m, r.get("text"), r.get("asr_text"), judge.rules)
            measured[int(r["utt_id"])] = (sel, None if m.get("cer") is None else round(float(m["cer"]), 4), int(r["run_id"]))
    out = []
    for u in ids:
        req = requests[str(u)]
        v = final.get(u)
        got = measured.get(v) if v is not None else None
        result, why = decide(req, fr.get(u), finals.get(v) if v is not None else None, final_fail.get(v) if v is not None else None,
                             got[0] if got else None, max_attempts)
        out.append({"utt_id": u, "new_utt_id": v, "speaker_id": req.get("speaker_id"), "kind": req.get("kind"), "kinds": req.get("kinds"),
                    "attempt": req.get("attempt"), "req_round": req.get("round"), "cer_before": req.get("cer"),
                    "cer_after": got[1] if got else None, "after_kinds": got[0] if got else None, "result": result, "why": why})
    return out


def refresh_status(cfg: AppConfig, read_creds: DbCreds, requests: Mapping[str, Mapping[str, Any]], eval_versions: Sequence[str] = DEFAULT_EVAL_VERSIONS,
                   rules: Rules | None = None, max_attempts: int = 2) -> dict[int, dict[str, Any]]:
    """보고 페이지 `--db` 용: 추적 중인 요청 전부의 지금 결과(`harvest` 그대로 · 읽기 전용). 규칙·시도 상한은 기본값(러너를 다른 값으로 돌렸으면 다를 수 있다)."""
    if not requests:
        return {}
    ro = make_readonly_db(read_creds, cfg.db.retry_max_sec)
    try:
        refs = ro.call_with_retry(lambda cur: (cur.execute("SELECT speaker_id, ref_text FROM speakers"), {r["speaker_id"]: r["ref_text"] for r in cur.fetchall()})[1])
        judge = CycleJudge(refs, L.TARGET_TH, 1, rules or Rules(), {})
        try:
            got = ro.call_with_retry(lambda cur: harvest(cur, judge, requests, 10**9, eval_versions, max_attempts))
        finally:
            judge.close()
    finally:
        ro.close()
    return {int(v["utt_id"]): v for v in got}


# ---------------------------------------------------------------- 계획·확정 (qc_mark_retry 의 길 — keep-file)


def make_keep_plan(read_creds: DbCreds, cfg: AppConfig, flagged: dict[int, qm.Flagged], th: int) -> qm.QcPlan:
    """읽기 전용 스냅샷에서 `qc_mark_retry.plan_from_flagged` — **QcPlan keep_file=True**(파일을 옮기지 않는 계획: 보관 위치 검사 없음 · archive=keep).

    QcPlan 종류는 `qc_mark_retry.QC_KINDS` 전부다 — 후보마다 대표 종류 하나만 싣으므로(`to_flagged`) 무엇을 요청할지는 고르기(`Rules.kinds`)가 이미 정했다.
    전부를 두는 까닭: 다른 `--kinds` 로 돌던 때의 미룸이 상태에 남아 있어도 대표 종류를 늘 찾는다(못 찾으면 에러 문자열을 못 만든다). DB 에 쓰는 값은 종류 목록과 무관하다
    (`error_text` 의 「also」 는 runs 에 둘 이상일 때만)."""
    ro = make_readonly_db(read_creds, cfg.db.retry_max_sec)

    def go(cur: Any) -> qm.QcPlan:
        qp = qm.QcPlan(Plan(cfg.infra.infra_id, cfg.infra.storage_root), qm.QC_KINDS, threshold_version=th, keep_file=True)
        return qm.plan_from_flagged(cur, cfg, qp, flagged)

    try:
        return ro.call_with_retry(go)
    finally:
        ro.close()


def plan_and_confirm(read_creds: DbCreds, write_creds: DbCreds | None, cfg: AppConfig, flagged: dict[int, qm.Flagged], th: int, cap: int, chunk_speakers: int,
                     marker: Callable[[], Path | None], keep_ledger: Path) -> L.Outcome:
    """계획(keep-file) → 상한으로 자르기 → (write_creds 가 있으면) 마커 재확인 → `qc_mark_retry.confirm(keep_ledger)`. `qc_retry_loop.plan_and_apply` 와 같은 상태값.
    예외: DBUnavailable·MySQLError·QcInputError 는 올린다."""
    if cap <= 0:
        return L.Outcome("cap0", deferred=sorted(flagged))
    if not flagged:
        return L.Outcome("empty")
    qp = make_keep_plan(read_creds, cfg, flagged, th)
    assert qp.keep_file, "keep-file 계획만 확정한다"          # 순환 원칙 P1 — 파일을 옮기는 계획은 이 길로 오지 않는다
    deferred = L.trim_to_cap(qp, cap)
    out = L.Outcome("dry-run", [t.utt_id for t in qp.plan.targets], deferred, summary=qm.summary(qp))
    if qp.plan.blockers:
        out.status = "blocked"
        return out
    if write_creds is None:
        return out
    if qp.plan.empty:
        out.status = "empty"
        return out
    if marker() is not None:
        out.status = "stopped"
        return out
    code, res = qm.confirm(write_creds, qp, cfg.db.retry_max_sec, chunk_speakers, keep_ledger)
    out.confirmed = int(res.get("db", {}).get("utterances", 0))
    out.result = {k: (dict(v) if isinstance(v, Counter) else v) for k, v in res.items()}
    if code == qm.EXIT_OK:
        out.status = "confirmed"
    elif code == qm.EXIT_REFUSED and not res.get("chunks_done") and any("advisory lock" in b for b in qp.plan.blockers):
        out.status = "busy"
    elif code == qm.EXIT_FAILED and res.get("ledger_mismatches"):
        out.status = "ledger"
    else:
        out.status = "failed"
    out.summary["blockers"] = qp.plan.blockers
    return out


# ---------------------------------------------------------------- 러너


@dataclass
class Opts:
    """러너 설정(인자)."""

    rules: Rules = field(default_factory=Rules)
    eval_versions: tuple[str, ...] = DEFAULT_EVAL_VERSIONS
    max_attempts: int = 2
    per_speaker_cap: int = 50
    max_open: int = 6000
    keep_ledger: Path | None = None
    baseline_path: Path | None = None
    s0_params: S0.Params = field(default_factory=S0.Params)
    squeue_file: Path | None = None
    resource_file: Path | None = None
    retest_state: Path | None = PROJECT / "output" / "qc_eval" / "retest" / "state.json"
    report: bool = True
    min_run_id: int | None = None
    interval_sec: float = 3600.0
    leak_ledger: bool = True              # 누출 화자 대장(lib.leak_ledger) — 끄면 이 바퀴 동작에 아무 흔적이 없다
    leak_notify_min: int = 10             # 새로걸림 화자가 이만큼 모이면 Teams 한 번
    leak_seed_state: str = "새로걸림"      # 기준표(stage0)의 SUSPECT_REF 활성 화자를 처음 대장에 올릴 때의 상태 — 「알림보냄」이면 처음 모음은 알리지 않는다


class Runner(L.Loop):
    """한 바퀴(cycle)를 `qc_retry_loop.Loop` 의 읽기(read_window)·상태(save)·정지(halt·fail·wait) 위에 얹는다."""

    def __init__(self, cfg: AppConfig, read_creds: DbCreds, write_creds: DbCreds | None, files: L.Files, lim: L.Limits, opts: Opts,
                 lag_sec: int = 120, page: int = 5000, procs: int = 1, chunk_speakers: int = qm.DEFAULT_CHUNK_SPEAKERS, env_file: str | None = None,
                 notify_on: bool = True, start_at: str | None = None) -> None:
        super().__init__(cfg, read_creds, write_creds, files, L.LOOP_KINDS, L.TARGET_TH, lim, opts.eval_versions, 0, lag_sec, page, procs, chunk_speakers,
                         env_file, notify_on, start_at)
        self.opts, self.start_at = opts, start_at
        self.keep_ledger = opts.keep_ledger or files.dir / "keep_ledger.jsonl"
        self.baseline = load_baseline(opts.baseline_path)
        for k, v in self.fresh_state().items():
            self.state.setdefault(k, v)

    def fresh_state(self) -> dict[str, Any]:
        """새 상태(파일이 없을 때)."""
        return {"mode": self.mode, "start_at": self.start_at, "runs": {}, "pending": {}, "daily": {"date": None, "confirmed": 0}, "consecutive_failures": 0, "cycles": 0,
                "totals": {}, "round": 0, "requests": {}, "spk": {}, "min_run_id": self.opts.min_run_id}

    # ---- 자원
    def resources(self, cur: Any) -> dict[str, Any]:
        """사전 점검 — DB(작업자·열린 요청) + squeue 스냅숏 + 재검사 상태 파일 나이 + 조정기 JSON."""
        res = db_resources(cur, self.cfg.infra.infra_id)
        res["squeue"] = read_squeue(self.opts.squeue_file, max(2 * self.opts.interval_sec, 600))
        res["retest_state_age_sec"] = file_age(self.opts.retest_state)
        res["scaler"] = read_resource_file(self.opts.resource_file)
        return res

    # ---- 누출 화자 대장
    def send_ok(self, title: str, lines: list[str]) -> bool:
        """Teams 한 통(`Loop.send` 와 같은 길 — `lib.notify.send_teams`) — 보냈는지를 돌려준다(대장이 성공했을 때만 상태를 바꾼다). 꺼져 있으면 False."""
        from lib import notify

        if not self.notify_on:
            self.files.event("notify", sent=False, why="꺼짐(--no-notify·NOTIFY_TEAMS=0)", title=title, lines=lines)
            return False
        sent, why = notify.send_teams(self.env_file, title, lines)
        self.files.event("notify", sent=sent, why=why, title=title, lines=lines)
        return sent

    def leak_ledger_step(self, n: int, now: str, ru: Mapping[str, Any], acc: Mapping[str, Sequence[int]], round_spk: Mapping[str, Sequence[int]],
                         refs: Mapping[str, str | None]) -> None:
        """이 바퀴의 화자 단위 후보를 누출 화자 대장에 반영한다. **무슨 일이 있어도 바퀴를 막지 않는다**(예외는 감사 기록 한 줄로 삼킨다 — 대장은 부가 산출물이다)."""
        o = self.opts
        if not o.leak_ledger:
            return
        try:
            from lib import leak_ledger as LL

            info = LL.step(LL.ledger_path(self.files.dir, self.write_creds is not None), now=now, round_no=n, suspects=set(ru["suspects"]), baseline=self.baseline,
                           acc=acc, round_leak={s: int(v[1]) for s, v in round_spk.items() if int(v[1]) > 0}, refs=refs, notify_min=o.leak_notify_min,
                           seed_state=o.leak_seed_state, send=self.send_ok if self.write_creds is not None else None)
            self.files.event("leak_ledger", round=n, **info)
        except Exception as e:  # noqa: BLE001 — 대장 실패가 바퀴를 실패시키지 않는다
            log.exception("누출 화자 대장 갱신 실패")
            self.files.event("leak_ledger_failed", round=n, error=f"{type(e).__name__}: {e}"[:300])

    # ---- 한 바퀴
    def cycle(self) -> int | None:
        """한 바퀴. HALT 면 EXIT_HALTED, 아니면 None."""
        st, lim, o = self.state, self.lim, self.opts
        t0 = time.monotonic()
        n = int(st.get("round") or 0) + 1
        ro = make_readonly_db(self.read_creds, self.cfg.db.retry_max_sec)
        try:
            def head(cur: Any) -> tuple[dict[str, str | None], int, dict[int, tuple[str, str]], dict[str, Any]]:
                cur.execute("SELECT speaker_id, ref_text FROM speakers")          # qc_sampler.load_ref_texts 와 같은 문장(한 스냅숏 안에서)
                refs = {r["speaker_id"]: r["ref_text"] for r in cur.fetchall()}
                lo = int(st["min_run_id"]) if st.get("min_run_id") is not None else first_open_run(cur, o.eval_versions)
                return refs, lo, run_meta(cur, lo), self.resources(cur)

            refs, lo, meta, res = ro.call_with_retry(head)
        except (DBUnavailable, pymysql.err.MySQLError) as e:
            return self.fail(f"사전 점검·참조 문장 읽기 실패: {type(e).__name__}: {e}")
        finally:
            ro.close()
        st["min_run_id"] = lo
        self.min_run_id = lo
        judge = CycleJudge(refs, self.th, self.procs, o.rules, meta)
        verdicts: list[dict[str, Any]] | None = None
        warn: list[str] = []
        if unread_eval_versions(res, o.eval_versions):
            warn.append(f"최근 라운드의 eval_version {unread_eval_versions(res, o.eval_versions)} 은 읽지 않는다(--eval-version 밖) — 재검사가 그 이름이면 판정이 「대기」로만 남는다")
        try:
            try:
                scan, runs_state, now = self.read_window(judge)
            except (DBUnavailable, pymysql.err.MySQLError) as e:
                return self.fail(f"측정 행 읽기 실패: {type(e).__name__}: {e}")
            if scan.self_bad_n:
                return self.halt(f"자기 검사 불일치 {scan.self_bad_n}행 — 저장 판으로 다시 잰 플래그가 저장값과 다르다(지표 코드·받아쓰기 글이 저장 당시와 다름). "
                                 "워터마크는 그대로 — 고친 뒤 같은 행을 다시 읽는다", examples=scan.self_bad)
            ro = make_readonly_db(self.read_creds, self.cfg.db.retry_max_sec)
            try:
                pending = {int(u): Cand.from_json(d) for u, d in st["pending"].items()}
                cands = dict(pending)
                new_ids: list[int] = []
                for u, c in judge.cands.items():
                    if u in cands:
                        cands[u].merge(c)
                    else:
                        c.since = now
                        cands[u] = c
                        new_ids.append(u)
                try:
                    utts, chains = ro.call_with_retry(lambda cur: alive_and_chains(cur, sorted(cands)))
                except (DBUnavailable, pymysql.err.MySQLError) as e:
                    return self.fail(f"후보 발화 확인 실패: {type(e).__name__}: {e}")
                try:
                    verdicts = ro.call_with_retry(lambda cur: harvest(cur, judge, st["requests"], n, o.eval_versions, o.max_attempts))
                except (DBUnavailable, pymysql.err.MySQLError) as e:       # 회수는 다음 바퀴에 다시 — 이번 바퀴의 요청은 막지 않는다
                    warn.append(f"회수 실패(다음 바퀴에 다시): {type(e).__name__}: {e}"[:300])
            finally:
                ro.close()
        finally:
            judge.close()

        # ---- 화자 단위 후보(누적)
        acc = {s: list(v) for s, v in (st.get("spk") or {}).items()}
        for s, (dn, dl) in judge.spk.items():
            a = acc.setdefault(s, [0, 0])
            a[0] += dn
            a[1] += dl
        ru = rollup(self.baseline, acc, o.s0_params)

        # ---- 거르기
        skipped: Counter = Counter()
        spk_unit: list[dict[str, Any]] = []
        exhausted_seen: list[dict[str, Any]] = []
        attempt: dict[int, int] = {}
        eligible: list[int] = []
        for u, c in cands.items():
            ur = utts.get(u)
            if ur is None or ur["status"] != "synthesized":
                skipped["not_alive"] += 1
            elif c.speaker_id in ru["skip"]:
                skipped["speaker_unit"] += 1
                spk_unit.append({"utt_id": u, "speaker_id": c.speaker_id, "kinds": c.kind_list(), "cer": c.cer})
            else:
                a = attempts_in_chain(chains.get((ur["speaker_id"], ur["text_id"]), []))
                if a >= o.max_attempts:
                    skipped["attempts_exhausted"] += 1
                    exhausted_seen.append({"utt_id": u, "speaker_id": c.speaker_id, "kinds": c.kind_list(), "cer": c.cer, "attempts": a})
                else:
                    attempt[u] = a + 1
                    eligible.append(u)
        new_alive_base = sum(1 for u in new_ids if u in utts and utts[u]["status"] == "synthesized" and cands[u].arm == "base")
        measured_base = int(scan.counts["measured_base"])
        rate = new_alive_base / measured_base if measured_base else 0.0
        spike = is_spike(new_alive_base, measured_base, lim)
        today = now[:10]
        if st["daily"].get("date") != today:
            st["daily"] = {"date": today, "confirmed": 0}
        order = sorted(eligible, key=lambda u: (cands[u].since or now, u))
        kept, spk_deferred = cap_per_speaker(order, cands, o.per_speaker_cap)
        hold = holds(res, o.max_open)
        remaining = max(0, lim.daily_cap - int(st["daily"]["confirmed"]))
        cap = 0 if spike else min(lim.max_per_cycle, remaining)
        not_planned: list[int] = []                 # 화자 상한은 통과했으나 이번 계획 몫(window) 밖 — 다음 바퀴
        if hold and self.write_creds is not None:
            out = L.Outcome("hold")
        elif spike:
            out = L.Outcome("spike")
        else:
            window = kept[:max(cap * 2, 200)] if cap else []
            not_planned = kept[len(window):]
            try:
                flagged = {u: to_flagged(cands[u], n) for u in window}
                out = plan_and_confirm(self.read_creds, self.write_creds, self.cfg, flagged, self.th, cap, self.chunk_speakers, self.stop_marker,
                                       self.keep_ledger)
            except (DBUnavailable, pymysql.err.MySQLError, qm.QcInputError) as e:
                out = L.Outcome("failed", summary={"error": f"{type(e).__name__}: {e}"})
        if out.status in ("confirmed", "dry-run", "empty"):
            keep = set(spk_deferred) | set(not_planned) | set(out.deferred)    # 계획에서 건너뛴 것(qc_mark_retry 사유)은 버린다 — 다음 측정이 다시 올린다
        else:                                       # 보류·급등·상한 0·실패·잠금·마커 — 고른 것을 그대로 미룬다
            keep = set(eligible)
        targets = list(out.targets)
        if out.status == "dry-run":
            st["daily"]["confirmed"] += len(targets)
        st["daily"]["confirmed"] += out.confirmed
        made = targets if out.status == "confirmed" else (targets if out.status in ("failed", "ledger") and out.confirmed else [])
        reqs = [{"utt_id": u, "speaker_id": cands[u].speaker_id, "kind": cands[u].primary(), "kinds": cands[u].kind_list(), "cer": cands[u].cer,
                 "attempt": attempt.get(u, 1), "run_id": cands[u].kinds[cands[u].primary()], "eval_version": cands[u].eval_version} for u in targets]
        if made:                                     # 확정 직후 감사 기록 한 줄(바퀴 기록보다 먼저 — 그 사이 오류가 나도 요청한 발화가 남는다)
            self.files.event("requests", round=n, status=out.status, utt_ids=made)
            for r in reqs:
                if r["utt_id"] in set(made):
                    st["requests"][str(r["utt_id"])] = {**{k: r[k] for k in ("speaker_id", "kind", "kinds", "cer", "attempt", "run_id", "eval_version")},
                                                        "round": n, **({"uncertain": True} if out.status != "confirmed" else {})}
        # ---- 판정 반영(해결된 요청은 추적에서 뺀다 — 기록은 detail·events 에)
        vc: Counter = Counter()
        for v in verdicts or []:
            vc[v["result"]] += 1
            if v["result"] in RESOLVED:
                st["requests"].pop(str(v["utt_id"]), None)
        st["pending"] = {str(u): cands[u].to_json() for u in sorted(keep)}
        st["runs"] = runs_state
        st["spk"] = acc
        st["round"] = n
        st["cycles"] = int(st.get("cycles", 0)) + 1
        # ---- 기록
        kinds_new = Counter(k for u in new_ids for k in cands[u].kind_list())
        hit = Counter(cands[u].speaker_id for u in new_ids)
        spk_kinds: dict[str, Counter] = {}           # 화자 → {utts: 새 후보 발화 수, <종류>: 그 종류가 걸린 발화 수}
        for u in new_ids:
            sk = spk_kinds.setdefault(cands[u].speaker_id, Counter())
            sk["utts"] += 1
            for k in cands[u].kind_list():
                sk[k] += 1
        s = out.summary
        rel = Path(f"rounds{'' if self.write_creds is not None else '.dryrun'}") / str(n) / "detail.json"
        rec: dict[str, Any] = {
            "round": n, "mode": self.mode, "now": now, "status": out.status,
            "rows": {k: int(v) for k, v in scan.counts.items()}, "candidates_new": len(new_ids), "pending_before": len(pending),
            "kinds": dict(kinds_new), "excluded": dict(judge.excluded), "info": dict(judge.info), "leak_rows": judge.leak_rows, "rate": round(rate, 6), "spike": spike,
            "skipped": dict(skipped), "eligible": len(eligible), "per_speaker_deferred": len(spk_deferred), "cap_deferred": len(out.deferred) + len(not_planned),
            "cap": cap, "targets": len(targets), "requested": len(made) if out.status == "confirmed" else 0, "confirmed_rows": out.confirmed,
            "plan_skipped": s.get("skipped", {}), "will_close": s.get("will_close_now", 0), "blockers": s.get("blockers", [])[:10], "error": s.get("error"),
            "hold": hold if self.write_creds is not None else [], "hold_dryrun": hold if self.write_creds is None else [],
            "verdicts": dict(vc), "open_tracked": len(st["requests"]), "pending": len(st["pending"]),
            "speakers": {"hit": len(hit), "top": hit.most_common(20)},
            "speaker_unit": {k: ru[k] for k in ("baseline", "current", "added", "removed")}, "baseline_path": str(o.baseline_path) if o.baseline_path else None,
            "resources": res, "daily": dict(st["daily"]), "warnings": warn, "detail": str(rel), "sec": round(time.monotonic() - t0, 1)}
        detail = {"round": n, "mode": self.mode, "now": now, "status": out.status,
                  "requests": reqs if out.status in ("confirmed", "dry-run") else [r for r in reqs if r["utt_id"] in set(made)],
                  "verdicts": verdicts or [], "speakers": {sp: dict(v) for sp, v in sorted(spk_kinds.items())},
                  "speaker_unit_skipped": spk_unit, "attempts_exhausted": exhausted_seen,
                  "speaker_unit": {k: ru[k] for k in ("baseline", "current", "added", "removed")}}
        try:
            L.write_json(self.files.dir / rel, detail)
        except OSError as e:
            rec["warnings"].append(f"detail 쓰기 실패: {type(e).__name__}")
        self.files.event("round", **rec)
        self.leak_ledger_step(n, now, ru, acc, judge.spk, refs)
        st["last"] = {k: v for k, v in rec.items() if k != "resources"}
        print(json.dumps({k: rec[k] for k in ("round", "status", "candidates_new", "targets", "requested", "verdicts", "kinds", "excluded", "hold", "sec")},
                         ensure_ascii=False, default=str), flush=True)
        if spike:
            self.save()
            self.build_report()
            return self.halt(f"이상 비율 급등: 전수검사 새 측정 {measured_base:,}행 중 새 후보 {new_alive_base:,}발화({rate:.3%}) > 기준 {lim.spike_rate:.3%} — 이번 대상은 미룸에 남겼다"
                             "(확인 뒤 버리려면 --drop-pending)", rate=rate, measured=measured_base)
        if out.status == "ledger":
            self.save()
            self.build_report()
            return self.halt("확정 뒤 원장 대조 어긋남(exit 5 · ledger_mismatches) — DB 변경은 이미 커밋됐다. 원장과 대조해 원인을 확인·복구한 뒤 재개(LLD §13-3 QMR-05)",
                             ledger_mismatches=out.result.get("ledger_mismatches"))
        if len(st["pending"]) > lim.max_pending:
            self.save()
            return self.halt(f"미룸 {len(st['pending']):,}건 > 상한 {lim.max_pending:,} — 상한·처리량을 확인")
        if out.status in ("failed", "blocked"):
            self.build_report()
            return self.fail(f"{out.status}: {s.get('error') or out.result.get('aborted') or s.get('blockers')}")
        if out.status not in ("stopped", "busy"):
            st["consecutive_failures"] = 0
        self.save()
        self.build_report()
        return None

    def build_report(self) -> None:
        """통계 페이지 다시 만들기(실패해도 바퀴는 성공 — 감사 기록에 남긴다)."""
        if not self.opts.report:
            return
        try:
            from scripts import qc_cycle_report

            qc_cycle_report.build(self.files.dir, confirm=self.write_creds is not None)
        except Exception as e:  # noqa: BLE001 — 보고 페이지는 부가 산출물이다
            log.exception("통계 페이지 만들기 실패")
            self.files.event("report_failed", error=f"{type(e).__name__}: {e}"[:300])

    # ---- 반복
    def run(self, interval: float, max_cycles: int | None = None, sleep: Callable[[float], None] = time.sleep) -> int:
        """마커·TERM·HALT·max_cycles 까지. 예상 밖 오류는 **마지막으로 저장한 상태**로 되돌리고 1회 실패로 센다(연속 max_fails 번이면 HALT)."""
        k = 0
        while True:
            m = self.files.marker()
            if m is not None:
                self.files.event("stopped", marker=str(m))
                self.send(f"품질 순환 러너 멈춤 [{self.mode}]", [f"정지 마커 {m.name} — 다시 시작하려면 마커를 지우고 같은 명령"])
                return EXIT_OK if m == self.files.stop else EXIT_HALTED
            if self.term:
                self.files.event("stopped", why="TERM")
                return EXIT_OK
            t0 = time.monotonic()
            try:
                rc = self.cycle()
            except Exception as e:  # noqa: BLE001
                log.exception("바퀴 중 예상 밖 오류")
                self.state = L.read_json(self.files.state) or self.fresh_state()
                for key, v in self.fresh_state().items():
                    self.state.setdefault(key, v)
                rc = self.fail(f"예상 밖 오류 {type(e).__name__}: {e}"[:300])
            if rc is not None:
                return rc
            k += 1
            if max_cycles is not None and k >= max_cycles:
                return EXIT_OK
            self.wait(max(0.0, interval - (time.monotonic() - t0)), sleep)


# ---------------------------------------------------------------- 사전 점검 (CLI)


def precheck(cfg: AppConfig, read_creds: DbCreds, files: L.Files, opts: Opts) -> dict[str, Any]:
    """읽기 전용 점검 — 막는 것(blocking: 확정이면 보류될 사유)과 경고(재검사 job 없음 등)를 나눠 낸다."""
    ro = make_readonly_db(read_creds, cfg.db.retry_max_sec)
    try:
        res = ro.call_with_retry(lambda cur: db_resources(cur, cfg.infra.infra_id))
    finally:
        ro.close()
    res["squeue"] = read_squeue(opts.squeue_file, max(2 * opts.interval_sec, 600))
    res["retest_state_age_sec"] = file_age(opts.retest_state)
    res["scaler"] = read_resource_file(opts.resource_file)
    warn = []
    sq = res["squeue"]
    if sq is None:
        warn.append("squeue 스냅숏 없음(--squeue-file) — 합성·재검사 job 수를 모른다")
    elif not sq["retest_job"]:
        warn.append("재검사(qc-retest) job 이 돌지 않는다 — 요청분의 통과·실패가 「재검사 대기」로 남는다")
    if res["retest_state_age_sec"] is None or res["retest_state_age_sec"] > 1800:
        warn.append(f"재검사 상태 파일이 30분 넘게 그대로다(나이 {res['retest_state_age_sec']} s) — 재검사가 멈췄을 수 있다")
    if unread_eval_versions(res, opts.eval_versions):
        warn.append(f"최근 라운드의 eval_version {unread_eval_versions(res, opts.eval_versions)} 은 읽지 않는다(--eval-version 밖) — 재검사가 그 이름이면 판정이 「대기」로만 남는다")
    if opts.baseline_path is None or not opts.baseline_path.is_file():
        warn.append("화자 단위 후보 기준(stage0 speaker_candidates.tsv) 없음 — 화자 단위 후보를 누적 측정만으로 판정한다")
    retry_halt = PROJECT / "output" / "qc_eval" / "retry_loop" / "HALT"
    return {"resources": res, "blocking": holds(res, opts.max_open), "warnings": warn, "markers": [str(p) for p in (files.stop, files.halt) if p.exists()],
            "retry_loop_halt_marker": retry_halt.exists(), "baseline": str(opts.baseline_path) if opts.baseline_path else None,
            "keep_ledger": str(opts.keep_ledger or files.dir / "keep_ledger.jsonl")}


# ---------------------------------------------------------------- CLI


def main(argv: list[str] | None = None, sleep: Callable[[float], None] = time.sleep) -> int:
    """CLI."""
    ap = argparse.ArgumentParser(prog="qc_cycle_runner", description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--env-file", default=".env")
    ap.add_argument("--read-prefix", default="DB_RO_", help="읽기 계정 env 접두(세션 READ ONLY). 쓰기는 config db.env_prefix(qc_mark_retry --confirm 과 같은 계정)")
    ap.add_argument("--state-dir", default=str(PROJECT / "output" / "qc_cycle"))
    ap.add_argument("--eval-version", nargs="+", default=list(DEFAULT_EVAL_VERSIONS), help="읽을 라운드의 eval_version(기본 전수검사 w3gpu-2 + 재검사 w3gpu-retest)")
    ap.add_argument("--kinds", default=",".join(CYCLE_KINDS), help=f"{','.join(CYCLE_KINDS)} 중(쉼표)")
    ap.add_argument("--cer-bad-min", type=float, default=Rules.cer_bad_min)
    ap.add_argument("--cer-border-min", type=float, default=Rules.cer_border_min)
    ap.add_argument("--empty-max-chars", type=int, default=Rules.empty_max_chars)
    ap.add_argument("--max-per-round", type=int, default=3000, help="바퀴당 요청 상한(엄격)")
    ap.add_argument("--daily-cap", type=int, default=20000, help="하루 요청 상한(날짜 = DB 시각 · 재시작해도 이어 센다)")
    ap.add_argument("--per-speaker-cap", type=int, default=50, help="화자당 바퀴당 요청 상한(넘친 것은 다음 바퀴)")
    ap.add_argument("--max-attempts", type=int, default=2, help="같은 (화자, text_id) 의 qc 재시도 요청 상한")
    ap.add_argument("--spike-rate", type=float, default=0.005, help="전수검사 새 행 중 새 후보 비율이 이것을 넘으면 자동 정지(설계 §8-4)")
    ap.add_argument("--spike-min-rows", type=int, default=5000)
    ap.add_argument("--max-fails", type=int, default=3)
    ap.add_argument("--max-pending", type=int, default=20000)
    ap.add_argument("--max-rows", type=int, default=600000, help="한 바퀴에 읽는 측정 행 상한")
    ap.add_argument("--max-open-requests", type=int, default=6000, help="열린 qc 재시도 요청이 이만큼이면 요청을 보류")
    ap.add_argument("--lag-sec", type=int, default=120)
    ap.add_argument("--page", type=int, default=5000)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--chunk-speakers", type=int, default=qm.DEFAULT_CHUNK_SPEAKERS)
    ap.add_argument("--stage0-dir", default=None, help="화자 단위 후보 기준 stage0 출력 폴더(기본 output/qc_cycle_stage0 의 가장 최근 · none = 쓰지 않음)")
    ap.add_argument("--squeue-file", default=None, help="squeue 스냅숏(감싸는 sbatch 가 바퀴마다 쓴다)")
    ap.add_argument("--resource-file", default=None, help="자원 조정기 JSON(있으면 기록 — 연동 지점)")
    ap.add_argument("--retest-state", default=str(PROJECT / "output" / "qc_eval" / "retest" / "state.json"))
    ap.add_argument("--keep-ledger", default=None, help="keep-file 저널(기본 <state-dir>/keep_ledger.jsonl)")
    ap.add_argument("--min-run-id", type=int, default=None, help="이 run_id 이상만(기본: 처음 시작할 때 열린 라운드의 최소 id)")
    ap.add_argument("--start-at", default=None, help="상태가 새로 만들어질 때의 시작 시각(기본 = 첫 바퀴의 DB 시각 − lag)")
    ap.add_argument("--drop-pending", action="store_true", help="시작할 때 미룸을 비운다(사람 결정 — 급등 정지 뒤)")
    ap.add_argument("--interval-sec", type=float, default=3600)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--once", action="store_true")
    g.add_argument("--max-cycles", type=int, default=None)
    g.add_argument("--precheck", action="store_true", help="사전 점검만(읽기 전용) 출력하고 끝낸다")
    ap.add_argument("--no-notify", action="store_true")
    ap.add_argument("--no-report", action="store_true", help="바퀴마다 통계 페이지를 만들지 않는다")
    ap.add_argument("--leak-notify-min", type=int, default=Opts.leak_notify_min, help="누출 화자 대장: 새로걸림 화자가 이만큼 모이면 Teams 한 번(확정 모드만)")
    ap.add_argument("--leak-seed-state", choices=("새로걸림", "알림보냄"), default=Opts.leak_seed_state,
                    help="누출 화자 대장: 기준표(stage0)의 SUSPECT_REF 활성 화자를 처음 올릴 때의 상태(알림보냄이면 그 화자들은 알리지 않는다)")
    ap.add_argument("--no-leak-ledger", action="store_true", help="누출 화자 대장을 만들지 않는다")
    ap.add_argument("--confirm", action="store_true", help="실제로 재시도를 요청한다(없으면 dry-run — 읽기 전용)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        rules = Rules(parse_kinds(args.kinds), args.cer_bad_min, args.cer_border_min, args.empty_max_chars)
        rules.validate()
        ints = (args.max_per_round, args.daily_cap, args.per_speaker_cap, args.max_attempts, args.spike_min_rows, args.max_fails, args.max_pending, args.max_rows,
                args.max_open_requests, args.page, args.procs, args.chunk_speakers)
        if args.leak_notify_min < 1:
            raise ConfigError("--leak-notify-min", "1 이상")
        if min(ints) < 1 or args.interval_sec < 0 or args.lag_sec < 0 or not (0 < args.spike_rate <= 1) or (args.max_cycles is not None and args.max_cycles < 1):
            raise ConfigError("상한 인자", "상한·page·procs 는 1 이상, interval·lag 는 0 이상, spike-rate 는 (0, 1]")
        if args.start_at is not None:
            time.strptime(args.start_at, "%Y-%m-%d %H:%M:%S")
        if args.stage0_dir == "none":
            base_path = None
        elif args.stage0_dir:
            base_path = Path(args.stage0_dir) / "speaker_candidates.tsv"
            if not base_path.is_file():
                raise ConfigError("--stage0-dir", f"speaker_candidates.tsv 가 없다: {base_path}")
        else:
            base_path = latest_stage0()
        cfg = load_config(args.config, env_path=None if args.env_file == "none" else args.env_file)
        read_creds = load_db_creds(args.read_prefix)
        write_creds = load_db_creds(cfg.db.env_prefix) if args.confirm else None
    except (ConfigError, OSError, ValueError) as e:
        log.error("설정 오류: %s", e)
        return EXIT_CONFIG
    if write_creds is not None and L.cred_target(read_creds) != L.cred_target(write_creds):
        log.error("읽기 계정(%s)과 쓰기 계정(%s)이 가리키는 DB(호스트·포트·이름)가 다르다 — 시작하지 않는다", args.read_prefix, cfg.db.env_prefix)
        return EXIT_REFUSED
    state_dir = Path(args.state_dir)
    files = L.Files(state_dir, args.confirm)
    opts = Opts(rules, tuple(args.eval_version), args.max_attempts, args.per_speaker_cap, args.max_open_requests,
                Path(args.keep_ledger) if args.keep_ledger else None, base_path, S0.Params(),
                Path(args.squeue_file) if args.squeue_file else None, Path(args.resource_file) if args.resource_file else None,
                Path(args.retest_state) if args.retest_state else None, not args.no_report, args.min_run_id, args.interval_sec,
                not args.no_leak_ledger, args.leak_notify_min, args.leak_seed_state)
    if args.precheck:
        try:
            print(json.dumps(precheck(cfg, read_creds, files, opts), ensure_ascii=False, indent=1, default=str))
        except (DBUnavailable, pymysql.err.MySQLError) as e:
            log.error("DB 불가: %s", e)
            return L.EXIT_DB
        return EXIT_OK
    lock = L.hold_lock(files.lock)
    if lock is None:
        log.error("같은 모드의 러너가 이미 돈다(잠금 %s)", files.lock)
        return EXIT_REFUSED
    try:
        m = files.marker()
        if m is not None:
            log.error("정지 마커가 있다 — 시작하지 않는다: %s (원인을 확인한 뒤 사람이 지운다)", m)
            return EXIT_REFUSED
        lim = L.Limits(args.max_per_round, args.daily_cap, args.spike_rate, args.spike_min_rows, args.max_fails, args.max_pending, args.max_rows)
        try:
            runner = Runner(cfg, read_creds, write_creds, files, lim, opts, args.lag_sec, args.page, args.procs, args.chunk_speakers,
                            None if args.env_file == "none" else args.env_file, not args.no_notify and os.environ.get("NOTIFY_TEAMS", "1") != "0", args.start_at)
        except ConfigError as e:
            log.error("설정 오류: %s", e)
            return EXIT_CONFIG
        if args.drop_pending and runner.state.get("pending"):
            files.event("drop_pending", n=len(runner.state["pending"]), utt_ids=sorted(int(u) for u in runner.state["pending"])[:50])
            runner.state["pending"] = {}
            runner.save()

        def on_term(signum: int, frame: Any) -> None:  # noqa: ARG001
            runner.term = True

        signal.signal(signal.SIGTERM, on_term)
        files.event("start", mode=runner.mode, kinds=list(rules.kinds), rules=asdict(rules), limits=vars(lim), per_speaker_cap=opts.per_speaker_cap,
                    max_attempts=opts.max_attempts, max_open=opts.max_open, eval_versions=list(opts.eval_versions), baseline=str(base_path) if base_path else None,
                    keep_ledger=str(runner.keep_ledger), interval_sec=args.interval_sec, read_prefix=args.read_prefix,
                    write_prefix=cfg.db.env_prefix if args.confirm else None, pid=os.getpid())
        return runner.run(args.interval_sec, 1 if args.once else args.max_cycles, sleep)
    finally:
        lock.close()


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
