"""품질 평가 표본 추출 — 화자 층화 표본(기본 암)과 위험 화자 전수(위험 암) (LLD §12-3, 제안서 §4).

**읽기 전용이고 읽는 양이 한정된다**: `utterances` 를 화자·상태로 훑지 않는다(1.5억 행). 선례 `sample_db.py` 처럼 화자의 **배치**(`batches.idx_speaker_bin` — 화자당 수백~수천 행)를 시간순으로
늘어놓고 누적 성공 발화 수(`n_ok`)로 층을 나눈 뒤, 뽑힌 배치의 **utt_id 범위(PK — 파티션 프루닝)** 안에서만 발화를 읽는다. `speakers` 는 BLOB 열을 읽지 않는다(5,008명 × 0.5 MB).
- 기본 암(`draw_base`): 화자마다 n 개 — 시간순 층 n 개(층 경계 = 누적 n_ok 를 n 등분), 층마다 무작위 위치 하나 → 그 위치의 배치 → 배치 안 성공 발화 하나. 발화가 뽑힐 확률이 거의 같고(자기가중),
  가중치 = (화자 풀 크기 / 뽑은 수). 풀 = 성공 발화 수 − 같은 `eval_version` 으로 이미 잰 발화 수(비복원). seed 가 같으면 같은 표본이다.
- 위험 암(`draw_risk`): 위험 화자의 아직 안 잰 성공 발화 **전수**(상한 `max_per_speaker` 가 있으면 등간격으로 줄인다). 가중치 = 풀 / 뽑은 수(전수면 1).
- 발화 지정(`plan_from_rows`, v1.47): 사람이 정한 utt_id 목록(`read_utt_ids`)을 PK 로만 읽어(`fetch_utts_by_ids`) 화자별로 묶는다 — 표집이 아니라 지정이라 층 0 · 가중치 1.
기본 암과 위험 암은 **서로 다른 라운드**(qc_runs.arm)로 돈다 — 위험 암은 편향이라 KPI 비율을 거기서 내지 않는다.
"""

from __future__ import annotations

import bisect
import logging
import random
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from lib.db import Db

log = logging.getLogger(__name__)

UTT_COLS = "utt_id, speaker_id, bin_id, filepath, duration_sec, config_version, text, pron, batch_id"
MAX_TRIES = 8             # 한 층에서 이미 잰·이미 뽑은 발화와 겹쳤을 때 다시 뽑는 횟수
RANGES_PER_QUERY = 40     # 위험 암이 한 번에 읽는 배치 범위 수
IDS_PER_QUERY = 500       # 발화 지정 모드가 한 번에 읽는 utt_id 수

RATE_GPU1_UTT_S = 29.0
RATE_CPU_UTT_S = 0.2


@dataclass(frozen=True)
class BatchRef:
    """한 배치의 표본 추출용 요약."""

    batch_id: int
    n_ok: int
    first_utt_id: int
    last_utt_id: int


@dataclass(frozen=True)
class PlanItem:
    """평가할 발화 한 건(plan.jsonl 한 줄). 본문(text·pron)은 계획 시점 값을 그대로 둔다 — 실행이 DB 를 다시 읽지 않는다."""

    utt_id: int
    speaker_id: str
    bin_id: int
    stratum: int
    weight: float
    filepath: str | None
    duration_sec: float | None
    config_version: str | None
    text: str
    pron: str | None

    def to_dict(self) -> dict[str, Any]:
        """JSON 직렬화용."""
        return asdict(self)


@dataclass(frozen=True)
class SpeakerPlan:
    """한 화자의 계획 요약 + 뽑은 발화."""

    speaker_id: str
    population: int            # 성공 발화 수(batches.n_ok 합)
    pool: int                  # 그중 아직 안 잰 것(추정 — population − 이미 잰 수)
    items: tuple[PlanItem, ...]


# ---------------------------------------------------------------- 순수 함수


def stratum_bounds(n_pop: int, k: int) -> list[tuple[float, float]]:
    """모집단 위치 [0, n_pop) 를 k 개 층으로 나눈 경계 목록. Raises: ValueError(k<1 또는 n_pop<1)."""
    if k < 1 or n_pop < 1:
        raise ValueError(f"층을 나눌 수 없다 (k={k}, n_pop={n_pop})")
    return [(i * n_pop / k, (i + 1) * n_pop / k) for i in range(k)]


def locate_batch(cum: Sequence[int], pos: int) -> int:
    """누적 n_ok(cum[i] = 앞 i+1 개 배치 합)에서 위치 pos 가 속한 배치 번호."""
    return bisect.bisect_right(cum, pos)


def thin_evenly(items: Sequence[Any], cap: int | None) -> list[Any]:
    """items 를 순서를 지키며 cap 개로 등간격 솎는다(cap 이 없거나 크면 전부). cap < 1 은 ValueError."""
    if cap is None or cap >= len(items):
        return list(items)
    if cap < 1:
        raise ValueError("cap 은 1 이상")
    return [items[(i * len(items)) // cap] for i in range(cap)]


def read_id_list(path: str | Path) -> list[str]:
    """한 줄 1명 화자 목록(# 주석·빈 줄 무시, 중복 제거 — 순서 보존). Raises: FileNotFoundError."""
    seen: dict[str, None] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        s = line.split("#", 1)[0].strip()
        if s:
            seen.setdefault(s, None)
    return list(seen)


def read_utt_ids(path: str | Path) -> list[int]:
    """한 줄 1개 utt_id(# 주석·빈 줄 무시, 중복 제거 — 순서 보존). Raises: FileNotFoundError · ValueError(정수가 아니거나 1 미만인 줄 — 줄 번호를 알린다)."""
    seen: dict[int, None] = {}
    for no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        s = line.split("#", 1)[0].strip()
        if not s:
            continue
        if not s.isascii() or not s.isdigit() or int(s) < 1:
            raise ValueError(f"{path}:{no} — utt_id 는 1 이상의 정수여야 한다: {s[:40]!r}")
        seen.setdefault(int(s), None)
    return list(seen)


# ---------------------------------------------------------------- 읽기(읽기 전용 연결)


def list_speakers(rdb: Db, infra_id: str | None = None) -> list[str]:
    """활성 화자 id(정렬). BLOB 열은 읽지 않는다."""
    sql = "SELECT speaker_id FROM speakers WHERE active=1" + (" AND infra_id=%s" if infra_id else "") + " ORDER BY speaker_id"
    return rdb.call_with_retry(lambda cur: (cur.execute(sql, (infra_id,) if infra_id else None),
                                            [r["speaker_id"] for r in cur.fetchall()])[1])


def load_ref_texts(rdb: Db) -> dict[str, str | None]:
    """모든 화자의 ref_text(누출 판정·우연 기대치 입력). BLOB·메타는 읽지 않는다."""
    return rdb.call_with_retry(lambda cur: (cur.execute("SELECT speaker_id, ref_text FROM speakers"),
                                            {r["speaker_id"]: r["ref_text"] for r in cur.fetchall()})[1])


def speaker_batches(rdb: Db, speaker_id: str) -> list[BatchRef]:
    """화자의 성공 발화가 있는 배치(시간순 = batch_id 순)."""
    return rdb.call_with_retry(lambda cur: (cur.execute(
        "SELECT batch_id, n_ok, first_utt_id, last_utt_id FROM batches WHERE speaker_id=%s AND n_ok > 0 ORDER BY batch_id", (speaker_id,)),
        [BatchRef(int(r["batch_id"]), int(r["n_ok"]), int(r["first_utt_id"]), int(r["last_utt_id"])) for r in cur.fetchall()])[1])


def fetch_utts(rdb: Db, ranges: Iterable[tuple[int, int]]) -> list[dict[str, Any]]:
    """utt_id 범위(PK)들 안의 성공(status='synthesized') 발화 — 필요한 열만. 범위가 없으면 빈 목록."""
    rs = list(ranges)
    if not rs:
        return []
    where = " OR ".join("(utt_id BETWEEN %s AND %s)" for _ in rs)
    args = [v for r in rs for v in r]
    return rdb.call_with_retry(lambda cur: (cur.execute(
        f"SELECT {UTT_COLS} FROM utterances WHERE ({where}) AND status='synthesized' ORDER BY utt_id", args), list(cur.fetchall()))[1])


def fetch_utts_by_ids(rdb: Db, utt_ids: Sequence[int]) -> dict[int, dict[str, Any]]:
    """utt_id(PK) 로 발화를 읽는다 — 필요한 열 + status(없는 id 는 결과에 없다). IDS_PER_QUERY 개씩 나눠 읽는다."""
    out: dict[int, dict[str, Any]] = {}
    for i in range(0, len(utt_ids), IDS_PER_QUERY):
        part = [int(u) for u in utt_ids[i:i + IDS_PER_QUERY]]
        sql = f"SELECT {UTT_COLS}, status FROM utterances WHERE utt_id IN ({', '.join(['%s'] * len(part))})"
        out.update({int(r["utt_id"]): r for r in rdb.call_with_retry(lambda cur, sql=sql, part=part: (cur.execute(sql, part), list(cur.fetchall()))[1])})
    return out


def plan_from_rows(rdb: Db, rows: Sequence[dict[str, Any]]) -> list[SpeakerPlan]:
    """지정한 발화 행들 → 화자별 계획(화자 id 순). 표집이 아니라 지정이라 층 0 · 가중치 1(대표성 주장 없음). population = 화자의 성공 발화 수(batches.n_ok 합) · pool = 이 화자에서 지정된 수."""
    by_spk: dict[str, list[dict[str, Any]]] = {}
    for r in sorted(rows, key=lambda r: int(r["utt_id"])):
        by_spk.setdefault(r["speaker_id"], []).append(r)
    return [SpeakerPlan(sid, sum(b.n_ok for b in speaker_batches(rdb, sid)), len(rs), tuple(_item(r, 0, 1.0) for r in rs)) for sid, rs in sorted(by_spk.items())]


def _item(r: dict[str, Any], stratum: int, weight: float) -> PlanItem:
    """utterances 행 → PlanItem."""
    return PlanItem(int(r["utt_id"]), r["speaker_id"], int(r["bin_id"]), stratum, weight, r["filepath"],
                    None if r["duration_sec"] is None else float(r["duration_sec"]), r["config_version"], r["text"], r["pron"])


def draw_base(rdb: Db, speaker_id: str, n: int, seed: int | str, exclude: set[int],
              fetch: Callable[[Iterable[tuple[int, int]]], list[dict[str, Any]]] | None = None) -> SpeakerPlan:
    """기본 암: 화자 한 명의 층화 표본 n 개(시간순 층 n 개 × 층당 1개). seed·화자가 같으면 결과가 같다.

    exclude: 같은 eval_version 의 **기본·확인 암**이 이미 잰 이 화자의 utt_id(비복원 — 위험 암 기록은 넘기지 않는다, QE1-01). 풀에서 빼는 수는 **지금 이 화자의 배치 범위 안에 있는 id 만** 센다
    (정리 뒤 재합성한 화자의 옛 id·지워진 id 는 풀을 줄이지 않는다 — QE1-02). 층에서 겹치면 MAX_TRIES 번 다시 뽑고, 그래도 없으면 그 층은 건너뛴다(표본이 n 보다 적을 수 있다).
    층에서 못 뽑은 만큼(이미 잰 것이 많아 풀이 작을 때)은 무작위 순서로 다른 배치(최대 4n 개)를 읽어 채운다. 가중치 = 풀(성공 발화 수 − 이미 잰 수) / 뽑은 수. 성공 발화가 없으면 빈 계획.
    fetch: 시험 주입용(기본 `fetch_utts(rdb, …)`).
    """
    fetch_fn = fetch or (lambda rs: fetch_utts(rdb, rs))
    batches = speaker_batches(rdb, speaker_id)
    pop = sum(b.n_ok for b in batches)
    pool = max(0, pop - live_excluded(batches, exclude))
    if pop == 0 or pool == 0 or n < 1:
        return SpeakerPlan(speaker_id, pop, pool, ())
    k = min(n, pool)
    cum: list[int] = []
    acc = 0
    for b in batches:
        acc += b.n_ok
        cum.append(acc)
    rng = random.Random(f"{seed}:{speaker_id}")
    cache: dict[int, list[dict[str, Any]]] = {}
    picked: dict[int, tuple[dict[str, Any], int]] = {}
    missing: list[int] = []

    def candidates(b: BatchRef) -> list[dict[str, Any]]:
        if b.batch_id not in cache:
            cache[b.batch_id] = fetch_fn([(b.first_utt_id, b.last_utt_id)])
        return [r for r in cache[b.batch_id] if int(r["utt_id"]) not in exclude and int(r["utt_id"]) not in picked]

    for i, (lo, hi) in enumerate(stratum_bounds(pop, k)):
        for _ in range(MAX_TRIES):
            pos = min(pop - 1, int(rng.uniform(lo, hi)))
            cands = candidates(batches[min(locate_batch(cum, pos), len(batches) - 1)])
            if cands:
                r = rng.choice(cands)
                picked[int(r["utt_id"])] = (r, i)
                break
        else:
            missing.append(i)
    if missing:   # 풀이 모집단의 작은 부분(이미 잰 것이 많다)이라 층에서 못 뽑은 만큼 — 무작위 순서로 다른 배치를 읽어 채운다(읽는 배치 수는 4k 개까지)
        for bi in rng.sample(range(len(batches)), min(len(batches), 4 * k)):
            cands = candidates(batches[bi])
            while cands and missing:
                r = cands.pop(rng.randrange(len(cands)))
                picked[int(r["utt_id"])] = (r, missing.pop(0))
            if not missing:
                break
    w = pool / len(picked) if picked else 0.0
    return SpeakerPlan(speaker_id, pop, pool, tuple(_item(r, i, w) for r, i in sorted(picked.values(), key=lambda t: int(t[0]["utt_id"]))))


def draw_risk(rdb: Db, speaker_id: str, exclude: set[int], max_per_speaker: int | None,
              fetch: Callable[[Iterable[tuple[int, int]]], list[dict[str, Any]]] | None = None) -> SpeakerPlan:
    """위험 암: 화자의 아직 안 잰 성공 발화 전수(상한이 있으면 등간격으로 솎음). 가중치 = 풀 / 뽑은 수.

    배치 범위를 RANGES_PER_QUERY 개씩 묶어 PK 범위로만 읽는다. 풀 = 실제로 읽은(성공·미측정) 발화 수 — 추정이 아니다.
    """
    fetch_fn = fetch or (lambda rs: fetch_utts(rdb, rs))
    batches = speaker_batches(rdb, speaker_id)
    pop = sum(b.n_ok for b in batches)
    rows: list[dict[str, Any]] = []
    for i in range(0, len(batches), RANGES_PER_QUERY):
        part = batches[i:i + RANGES_PER_QUERY]
        rows += [r for r in fetch_fn([(b.first_utt_id, b.last_utt_id) for b in part]) if int(r["utt_id"]) not in exclude]
    rows.sort(key=lambda r: int(r["utt_id"]))
    chosen = thin_evenly(rows, max_per_speaker)
    w = len(rows) / len(chosen) if chosen else 0.0
    return SpeakerPlan(speaker_id, pop, len(rows), tuple(_item(r, 0, w) for r in chosen))


def live_excluded(batches: Sequence[BatchRef], exclude: set[int]) -> int:
    """exclude 중 **현재 배치 범위(first_utt_id..last_utt_id) 안에 있는** id 의 수 — 정리(purge)로 지워졌다 다시 합성된 화자의 낡은 id 는 세지 않는다. 범위는 서로 겹치지 않는다(발화 id 는 배치마다 연속 발급)."""
    if not exclude or not batches:
        return 0
    rs = sorted((b.first_utt_id, b.last_utt_id) for b in batches)
    starts = [a for a, _ in rs]
    n = 0
    for u in exclude:
        i = bisect.bisect_right(starts, u) - 1
        if i >= 0 and u <= rs[i][1]:
            n += 1
    return n


def eta_hours(n_utts: int) -> dict[str, float]:
    """받아쓰기 시간 환산"""

    return {"gpu1_hours": round(n_utts / RATE_GPU1_UTT_S / 3600, 2), "cpu_hours": round(n_utts / RATE_CPU_UTT_S / 3600, 1)}
