'배치 생성기 (LLD §8). 인프라당 1개(advisory lock).'

from __future__ import annotations

import argparse
import importlib
import json
import logging
import os
import re
import socket
import sys
import time
from collections import Counter, deque
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import date, datetime
from itertools import islice
from pathlib import Path

import numpy as np
import pymysql

from lib import accept, failures, repo
from lib.bins import SpeakerBinRow, batch_goal_sec, bin_of, deficit_sec, speaker_quota_sec
from lib.config import AppConfig, LengthBin, PlannerCfg, load_config, load_db_creds
from lib.db import RUNTIME_MIN_SCHEMA_VERSION, Db, migrate_schema
from lib.errors import ConfigError, DBUnavailable, RetryStateChanged, SchemaError
from lib.failures import REOPEN_PREFIX, REPEAT_FAIL, bad_audio_streak, retry_pron
from lib.lifecycle import GracefulStop, Heartbeat
from lib.text import JsonlShardSource, TextItem, TextSource, count_syllables, synth_pron, text_key, tts_text

log = logging.getLogger("planner")

EXIT_OK, EXIT_CONFIG, EXIT_DB, EXIT_SCHEMA = 0, 2, 3, 4
MIN_DEFICIT_SEC = 1.0          # LLD §8-2: 부족분 1 s 미만은 채우지 않는다
RATE_MIN_SYNTH_SEC = 600.0
READ_LINES = 5000              # LLD §8-4 — 한 번에 읽는 줄 수(= 버퍼가 커지는 최대 단위)
RETRY_PER_TICK = 200           # 재시도 요청을 한 tick 에 처리하는 최대 건수(많이 눌려도 tick 이 길어지지 않게 — 나머지는 다음 tick)
LOOKUP_WINDOW = 128            # LLD §8-4 — 읽은 기록을 DB 에 대조하는 후보 수(한 번에 — 배치 하나가 보통 70~80 줄)


def calibrated_rate(states: Sequence[repo.SpeakerBinState], default: float,
                    min_synth_sec: float = RATE_MIN_SYNTH_SEC) -> float:
    """발화 속도(음절/s) = Σ synth_syllables / Σ synth_sec (전 화자·전 구간). 합이 작으면 default.

    LLD §8-3 은 구간별 rate 이지만, 구간 판정 자체가 rate 에 의존해 순환하므로 전역 1개로 둔다(보고).
    """
    sec = sum(s.synth_sec for s in states)
    syl = sum(s.synth_syllables for s in states)
    if sec < min_synth_sec or syl <= 0:
        return default
    return syl / sec


def planner_node_name() -> str:
    """workers.node 에 등록할 이름. 컨테이너 안의 gethostname() 은 컨테이너 ID 라 모니터에 의미 없는 노드로 보인다 —
    compose 가 호스트 이름을 환경 NODE_NAME 으로 넘기면 그것을 쓰고(합성 작업자와 같은 규칙), 없으면 gethostname()."""
    name = os.environ.get("NODE_NAME") or socket.gethostname()
    if not os.environ.get("NODE_NAME") and re.fullmatch(r"[0-9a-f]{12}", name):
        log.warning("NODE_NAME 이 없고 호스트 이름이 컨테이너 ID(%s)처럼 보인다 — 모니터에 노드가 ID 로 나온다. "
                    "NODE_NAME=$(hostname -s) 를 주고 기동할 것(make planner)", name)
    return name


def resolve_text_reader(dotted: str) -> TextSource:
    """dotted path → TextSource 인스턴스(교체 가능한 reader — 입력 명세 미정 A-02)."""
    mod_name, _, cls_name = dotted.rpartition(".")
    try:
        cls = getattr(importlib.import_module(mod_name), cls_name)
    except (ImportError, AttributeError, ValueError) as e:
        raise ConfigError("--text-reader", f"{dotted}: {e}") from e
    if not (isinstance(cls, type) and issubclass(cls, TextSource)):
        raise ConfigError("--text-reader", f"{dotted} 는 TextSource 하위 클래스가 아니다")
    return cls()


# ---------------------------------------------------------------- 텍스트 버퍼


@dataclass
class Taken:
    """take 한 번의 결과 — 배치에 담을 텍스트와, 그 배치와 함께 확정할 샤드 커서 이동·무효 줄·건너뛴 줄 수.

    items 가 비어도 advances 가 있을 수 있다(남은 줄이 전부 무효·이미 읽은 줄일 때) — 그때는 배치 없이 커서만 옮긴다.
    advances 는 절대 위치(바퀴 포함). exhausted = 이 take 가 받은 텍스트 전체를 한 바퀴 훑었다 → 이 화자가 아직 안 읽은 문장은 이제 없다(소진).
    """

    items: list[repo.PlannedUtt] = field(default_factory=list)
    advances: tuple[tuple[int, int], ...] = ()
    invalid_n: int = 0
    dup_skipped: int = 0
    exhausted: bool = False


@dataclass(frozen=True)
class _Entry:
    """버퍼 한 칸: 샤드 줄 하나(또는 쓸 수 없는 줄을 대신하는 표지). cursor_to = 이 칸까지 소비하면 샤드 커서(절대 위치)가 가야 할 값."""

    shard_id: int
    cursor_to: int
    utt: repo.PlannedUtt | None
    key: int = 0   # text_key(text_id) — utt 가 있을 때만 의미


UsedLookup = Callable[[str, Sequence[int]], set[int]]   # (화자, 후보 text_key 들) → 그 화자가 이미 읽은 것들


class TextBuffer:
    """단일 FIFO 텍스트 버퍼(LLD §8-4). 필요할 때만 샤드를 읽고, 커서는 배치와 함께 확정한다(버리지 않는다). 샤드는 바퀴를 돌며 재사용된다(R17)."""

    def __init__(self, db: Db | None, infra_id: str, source: TextSource, bins: Sequence[LengthBin],
                 pcfg: PlannerCfg, rng: np.random.Generator, dry_run: bool = False,
                 read_lines: int = READ_LINES, used_lookup: UsedLookup | None = None) -> None:
        """dry_run 이면 커서를 DB 에 쓰지 않는다(읽기 위치만 메모리에서 옮긴다). used_lookup 이 없으면 화자 중복 검사를 하지 않는다(DB 없는 시험)."""
        self.db = db
        self.infra_id = infra_id
        self.source = source
        self.bins = tuple(bins)
        self.pcfg = pcfg
        self.rng = rng
        self.dry_run = dry_run
        self.read_lines = read_lines
        self.used_lookup = used_lookup
        self.rate = pcfg.speaking_rate_syl_per_sec
        self.buf: deque[_Entry] = deque()
        self.shards: list[repo.ShardRow] = []
        self._read_pos: dict[int, int] = {}      # 샤드별 다음에 읽을 위치(절대, 메모리) — DB 커서보다 앞설 수 있다
        self._committed: dict[int, int] = {}     # 샤드별 「배치에 실어 보낸」 커서(절대 — consumed 줄 수 계산용)
        self.claimed: dict[str, set[int]] = {}   # 이번 tick 에 화자별로 이미 배정한 text_key(아직 DB 에 안 들어간 것 — 중복 검사에 합친다)
        self.lines_read = 0

    def load_shards(self) -> None:
        """줄이 있는 open 샤드 목록 갱신(모두 읽을 대상 — 다 읽어도 다음 바퀴가 있다)."""
        assert self.db is not None
        self.shards = []
        for s in repo.open_shards(self.db, self.infra_id):
            if s.n_lines <= 0:
                continue
            self._committed.setdefault(s.shard_id, s.cursor_line)
            self.shards.append(s)

    def total_lines(self) -> int:
        """받은 텍스트의 고유 줄 수(샤드 줄 수 합)."""
        return sum(s.n_lines for s in self.shards)

    def passes_done(self) -> int:
        """모든 샤드가 끝낸 바퀴 수(최소). 샤드가 없으면 0."""
        return min((self._committed.get(s.shard_id, s.cursor_line) // s.n_lines for s in self.shards), default=0)

    def _classify(self, it: TextItem) -> repo.PlannedUtt | None:
        """추정 길이·구간 표시를 붙인다. 합성 불가(빈 텍스트·max_est_sec 초과)면 None — 호출자가 무효로 센다.

        음절 수·est_sec·구간은 **합성 입력(pron, 없으면 text)** 기준이다 — 입력의 est_sec 는 읽지 않고 이 식으로 다시 계산한다(단일 근거: 보정 속도·구간·token_cap 과 한 줄에 닫힌다).
        """
        try:
            n_syl = count_syllables(tts_text(it.text, it.pron), self.pcfg.other_char_weight)   # 부호 치환 전 값 — 치환은 부호만 바꿔 음절 수가 같다(`?`·`!`·`,`·`.` 모두 0)
        except ValueError:
            return None
        est = n_syl / self.rate
        if est > self.pcfg.max_est_sec:
            return None
        pron = synth_pron(it.pron, self.pcfg.pron_punct)
        return repo.PlannedUtt(it.text_id, it.text, it.type, n_syl, est, bin_of(est, self.bins), pron, it.source_id)

    def refill(self) -> bool:
        """**바퀴가 가장 적은** open 샤드(동률이면 무작위)에서 read_lines 줄을 읽어 버퍼 뒤에 붙인다. 읽을 샤드가 없으면 False.

        한 번에 한 바퀴의 끝을 넘지 않는다(끝에 닿으면 다음 읽기는 다음 바퀴 처음부터). 커서는 옮기지 않는다 — 읽다가 예외가 나도 아무것도 잃지 않는다.
        """
        if not self.shards:
            return False
        pos = [self._read_pos.get(s.shard_id, s.cursor_line) for s in self.shards]
        level = [p // s.n_lines for p, s in zip(pos, self.shards, strict=True)]
        low = [i for i, lv in enumerate(level) if lv == min(level)]
        i = low[int(self.rng.integers(len(low)))]
        sh, cur_abs = self.shards[i], pos[i]
        line = cur_abs % sh.n_lines                      # 이번 바퀴 안의 위치
        base = cur_abs - line                            # 이번 바퀴의 시작(절대)
        new = min(line + self.read_lines, sh.n_lines)
        items = self.source.read(sh.uri, line, new - line)
        ents = [_Entry(sh.shard_id, base + (it.line if it.line is not None else line + k) + 1, self._classify(it), text_key(it.text_id))
                for k, it in enumerate(items)]
        if ents:   # 청크 끝의 읽을 수 없는 줄들은 마지막 칸이 대신 넘긴다
            ents[-1] = replace(ents[-1], cursor_to=base + new)
        else:      # 청크 전체가 쓸 수 없는 줄 — 커서를 옮겨 줄 표지 한 칸
            ents.append(_Entry(sh.shard_id, base + new, None))
        self.buf.extend(ents)
        self._read_pos[sh.shard_id] = base + new
        self.lines_read += new - line
        return True

    def _used_of(self, speaker_id: str, keys: Sequence[int]) -> set[int]:
        """그 화자가 이미 읽은 후보(DB 기록)."""
        return self.used_lookup(speaker_id, keys) if self.used_lookup is not None else set()

    def take_until(self, goal_sec: float, speaker_id: str | None = None) -> Taken:
        """받은 순서대로 추정 길이 누적이 goal_sec 에 닿을 때까지 담는다(모자라면 샤드를 더 읽는다 — 바퀴를 넘어서도).

        speaker_id 가 있으면 그 화자가 이미 읽은 text_id(DB 기록 + 이번 tick 의 앞선 배정)는 **건너뛴다** — 건너뛴 줄은 dup_skipped 로 센다(커서는 지나간다).
        받은 텍스트 전체를 한 바퀴 훑고도 goal 에 못 닿으면(그 화자가 아직 안 읽은 문장이 없다) 있는 만큼 돌려주고 exhausted 를 켠다.
        """
        items: list[repo.PlannedUtt] = []
        est = 0.0
        adv: dict[int, int] = {}
        start = {s.shard_id: self._committed.get(s.shard_id, self._read_pos.get(s.shard_id, s.cursor_line)) for s in self.shards}
        n_of = {s.shard_id: s.n_lines for s in self.shards}
        examined: Counter[int] = Counter()
        claimed = self.claimed.setdefault(speaker_id, set()) if speaker_id is not None else set()
        known: set[int] = set()        # DB 에 이미 물어본 후보
        used: set[int] = set()         # 그 중 이 화자가 이미 읽은 것
        dup = 0
        exhausted = False
        while est < goal_sec:
            if n_of and all(examined[sid] >= n for sid, n in n_of.items()):
                exhausted = True       # 모든 샤드의 모든 줄을 이 take 안에서 봤다 — 더 담을 문장이 없다(바퀴가 무한이라 이 검사가 없으면 무효 줄뿐인 입력에서 끝나지 않는다)
                break
            if not self.buf and not self.refill():
                break
            head = self.buf[0]
            if speaker_id is not None and head.utt is not None and head.key not in known:
                window = [e.key for e in islice(self.buf, LOOKUP_WINDOW) if e.utt is not None and e.key not in known]
                used |= self._used_of(speaker_id, window)
                known.update(window)
            e = self.buf.popleft()
            adv[e.shard_id] = e.cursor_to
            if e.shard_id in n_of:
                examined[e.shard_id] = e.cursor_to - start.get(e.shard_id, 0)
            if e.utt is None:
                continue
            if speaker_id is not None and (e.key in used or e.key in claimed):
                dup += 1
                continue
            items.append(e.utt)
            est += e.utt.est_sec
            if speaker_id is not None:
                claimed.add(e.key)
                used.add(e.key)
        consumed = sum(c - self._committed.get(sid, start.get(sid, 0)) for sid, c in adv.items())
        self._committed.update(adv)
        return Taken(items, tuple(sorted(adv.items())), max(0, consumed - len(items) - dup), dup, exhausted)

    def remaining(self) -> int:
        """버퍼에 남은 쓸 수 있는 텍스트 수(종료 시 재시작 후 다시 읽힐 분 — 소실이 아니다)."""
        return sum(1 for e in self.buf if e.utt is not None)


# ---------------------------------------------------------------- 배정(순수 함수)


@dataclass
class Allocation:
    """allocate 결과."""

    plans: list[tuple[str, Taken]] = field(default_factory=list)
    side: list[tuple[str, Taken]] = field(default_factory=list)   # 담을 줄이 없어 소진으로 판정된 화자와 그때 지나간 줄(배치 없이 커서·장부·소진 표시만 확정)
    tail: Taken | None = None          # 받은 텍스트가 전혀 없어 더 담을 텍스트가 없을 때, 마지막으로 넘긴 무효 줄들(배치 없이 커서만)
    input_exhausted: bool = False


def allocate(deficits: dict[str, float], budget: int, rng: np.random.Generator,
             take: Callable[[float, str], Taken], pcfg: PlannerCfg, min_deficit: float = MIN_DEFICIT_SEC) -> Allocation:
    '부족분 비례로 화자를 골라 배치를 budget 개까지 만든다(LLD §8-2).'
    out = Allocation()
    if budget <= 0 or not deficits:
        return out
    speakers = sorted(deficits)
    m = np.array([deficits[s] for s in speakers], dtype=np.float64)
    m[m < min_deficit] = 0.0
    acc = rng.uniform(0.0, 1.0, len(speakers)) * m   # 무작위 시작점(동률 무작위 깨기)
    while len(out.plans) < budget:
        total = m.sum()
        if total <= 0:
            break
        acc += m
        acc[m <= 0] = -np.inf
        i = int(np.argmax(acc))
        acc[i] -= total
        goal = batch_goal_sec(m[i], pcfg.batch_target_audio_sec, pcfg.min_batch_audio_sec)
        taken = take(goal, speakers[i])
        if not taken.items:
            if taken.exhausted:                      # 이 화자는 더 읽을 문장이 없다 — 소진으로 노출하고 빼고 계속
                out.side.append((speakers[i], taken))
                m[i] = 0.0
                continue
            out.tail, out.input_exhausted = taken, True
            break
        out.plans.append((speakers[i], taken))
        m[i] -= sum(t.est_sec for t in taken.items)
        if m[i] < min_deficit or taken.exhausted:
            m[i] = 0.0
    return out


# ---------------------------------------------------------------- planner


@dataclass
class TickReport:
    """tick 결과(로그·dry-run 출력). texts_* 는 이번 tick 의 증분이다."""

    tick_no: int
    requeued: int = 0
    reclaim_failed: int = 0
    workers_lost: int = 0
    pending_before: int = 0
    budget: int = 0
    created: int = 0
    created_audio_sec: float = 0.0
    texts_assigned: int = 0       # 배치에 담은 줄
    texts_invalid: int = 0        # 쓸 수 없는 줄(읽기 불가·빈 줄·합성 불가 길이) — 센다, 버리지 않는다
    texts_dup_skipped: int = 0    # 그 화자가 이미 읽은 문장이라 건너뛴 줄(R17) — 센다, 다음 바퀴에 다시 나온다
    texts_buffered: int = 0       # 버퍼에 남은 줄(커서 미전진 — 재시작하면 다시 읽는다)
    input_exhausted: bool = False  # 받은 텍스트가 전혀 없어(읽을 샤드 없음) 배치를 못 채웠다
    speakers_exhausted: int = 0   # 받은 텍스트를 전부 읽어 더 배정할 문장이 없는 화자 수(현재 — 배치 생성을 멈춘 화자, KPI-PL-13)
    text_passes_done: int = 0     # 모든 샤드가 끝낸 바퀴 수(최소)
    retry_requested: int = 0      # 이번 tick 에 읽은 재시도 요청(requested) 건수
    retry_batches: int = 0        # 그로 만든 재시도 배치 수
    retry_utts: int = 0           # 재시도 배치에 담은 발화 수(= queued 로 넘긴 행)
    retry_refused: int = 0        # 재시도 불가로 failed_again 처리한 건수
    retry_pron_commas: int = 0    # 재시도 발화 중 pron 의 문장 경계 마침표(periods_qe 는 문장 중간 ?·! 포함)를 쉼표로 바꿔 넣은 수(뒤 잘림 재시도 — 원래 발화의 pron 과 다른 행 = 「치환으로 합성」)
    auto_retry_requested: int = 0  # 이번 tick 에 planner 가 자동으로 requested 로 올린 실패 행 수(planner.auto_retry — 같은 tick 의 retry_requested 에 들어간다). dry-run 은 올릴 행 수(바꾸지 않는다)
    accept_requested: int = 0     # (v7) 이번 tick 에 모니터의 채택 요청(accept_requested)을 채택으로 닫은 수(lib.accept). dry-run 은 채택될 수(바꾸지 않는다)
    accept_reverted: int = 0      # 처리할 수 없어 원래 상태(none·failed_again)로 되돌린 채택 요청 수. dry-run 은 되돌릴 수
    accept_revert_reasons: dict = field(default_factory=dict)   # 되돌린 사유별 건수(예: {"보관 소리 파일 없음": 1})
    accept_ledger_mismatches: int = 0   # 채택 뒤 사후 원장 대조에서 어긋난 항목 수(0 이어야 한다 — 0 이 아니면 ERROR 로그도 남는다, 사람 확인)
    rate_syl_per_sec: float = 0.0
    partitions_added: list[str] = field(default_factory=list)
    elapsed_sec: float = 0.0


def speaker_deficits(states: Sequence[repo.SpeakerBinState], quota: float) -> dict[str, float]:
    """화자 단위 부족분 = max(0, quota − Σ_구간 credit)."""
    rows: dict[str, list[SpeakerBinRow]] = {}
    for st in states:
        rows.setdefault(st.speaker_id, []).append(st.row)
    return {spk: deficit_sec(rs, quota) for spk, rs in rows.items()}


class Planner:
    """tick"""

    def __init__(self, cfg: AppConfig, db: Db, source: TextSource, dry_run: bool = False) -> None:
        """dry_run: DB 무기록(읽기만), 계획은 self.dry_plans 에 쌓는다."""
        self.cfg = cfg
        self.db = db
        self.dry_run = dry_run
        self.infra = cfg.infra.infra_id
        self.bins = cfg.planner.length_bins
        self.quota = speaker_quota_sec(cfg.planner.target_hours_per_speaker)
        self.tick_no = 0
        self.last_partition_check: date | None = None
        self.speaker_nos: dict[str, repo.SpeakerKey] = {}
        self.buffer = TextBuffer(db, self.infra, source, self.bins, cfg.planner,
                                 np.random.default_rng(cfg.tts.global_seed), dry_run=dry_run, used_lookup=self._used_lookup)
        self.dry_plans: list[repo.BatchPlan] = []
        self._exhausted_logged: frozenset[str] = frozenset()

    def _used_lookup(self, speaker_id: str, keys: Sequence[int]) -> set[int]:
        """그 화자가 이미 읽은 text_key(DB). 정수 키가 아직 없는 화자(첫 배치 전)는 읽은 것이 없다."""
        k = self.speaker_nos.get(speaker_id)
        return repo.used_text_keys(self.db, k.speaker_no, keys) if k is not None else set()

    def _rng(self) -> np.random.Generator:
        """tick 별 결정적 난수(LLD §8-2: global_seed ^ tick_no)."""
        return np.random.default_rng(abs(self.cfg.tts.global_seed ^ self.tick_no))

    def _retry_refusal(self, r: repo.RetryRequest, peers: Sequence[tuple[int, str, str]], taken: set[tuple[str, str]]) -> str | None:
        '재시도 요청 하나를 받아들일 수 없는 사유(없으면 None). 같은 문장의 다른 행 상태까지 본다(같은 문장을 두 번 합성하지 않는다).'
        if r.speaker_active is None:
            return f"화자 {r.speaker_id} 정보 없음(정리됨)"
        if not r.speaker_active:
            return f"화자 {r.speaker_id} 비활성"
        if not r.exists:
            return "원본 발화 없음(정리됨)"
        if not (r.text or "").strip():
            return "문장이 비었다"
        for uid, st, _kind in peers:
            if uid != r.utt_id and st == "done":
                return f"같은 문장이 이미 합성됨(utt {uid} 의 재시도)"
            if uid != r.utt_id and st == "queued":
                return f"같은 문장의 재시도가 진행 중(utt {uid})"
        streak, kind = bad_audio_streak([(uid, k) for uid, _st, k in peers], r.utt_id)
        if streak >= self.cfg.synth_worker.audio_reject.max_repeats and not (r.error or "").startswith(REOPEN_PREFIX):
            return f"{REPEAT_FAIL}({kind})"
        if (r.speaker_id, r.text_id) in taken:
            return "같은 문장의 다른 재시도 요청과 겹침"
        return None

    def _auto_request(self, rep: TickReport) -> None:
        """`planner.auto_retry` 의 분류로 실패한 요청 가능 행을 `requested` 로 올린다(UPDATE 한 문장 — `failures.auto_request`). kinds 가 비면 아무것도 안 한다.

        재시도 처리(`requested_retries`) 바로 앞에서 부른다 — 올린 행이 같은 tick 에 재시도 배치가 된다(다음 tick 까지 30 s 를 기다릴 이유가 없고, 처리 경로는 사람 요청과 하나다).
        """
        ar = self.cfg.planner.auto_retry
        if not ar.kinds:
            return
        rep.auto_retry_requested = failures.auto_request(self.db, self.infra, ar.kinds, ar.delay_sec, ar.max_per_tick, dry_run=self.dry_run)
        if rep.auto_retry_requested:
            log.info("자동 재시도 요청 %d 건(%s, 실패 뒤 %d s 이상%s)", rep.auto_retry_requested, ",".join(ar.kinds), ar.delay_sec,
                     " — dry-run: 바꾸지 않음" if self.dry_run else "")

    def _process_accepts(self, rep: TickReport) -> None:
        """모니터의 채택 요청(accept_requested)을 `lib.accept.process_requests` 로 처리한다(tick 당 `planner.accept_max_per_tick` 행). 재시도 처리 앞에서 부른다.

        DB 불가(DBUnavailable)는 그대로 올린다(다른 tick 단계와 같다). 그 밖의 예상 밖 오류는 **배치 생성을 멈추지 않도록** 로그만 남기고 넘어간다 — 요청은 accept_requested 로
        남아 다음 tick 에 다시 본다(행 단위 오류는 process_requests 가 그 행만 되돌린다). dry-run 에서 표가 없으면(이행 전 DB) 조용히 건너뛴다.
        """
        try:
            res = accept.process_requests(self.db, self.cfg, self.cfg.planner.accept_max_per_tick, dry_run=self.dry_run)
        except DBUnavailable:
            raise
        except Exception as e:  # noqa: BLE001 - 채택 처리의 오류가 배치 생성을 멈추지 않게
            if not (self.dry_run and isinstance(e, pymysql.err.ProgrammingError)):
                log.exception("채택 요청 처리 실패 — 이번 tick 은 건너뛴다(요청은 accept_requested 로 남아 다음 tick 에 다시 본다)")
            return
        rep.accept_requested, rep.accept_reverted, rep.accept_revert_reasons = len(res.accepted), len(res.reverted), res.reasons()
        rep.accept_ledger_mismatches = len(res.ledger_mismatches)
        if res.accepted or res.reverted:
            log.info("채택 요청 %d 건: 채택 %d · 되돌림 %d %s%s", res.seen, len(res.accepted), len(res.reverted), res.reasons(),
                     " — dry-run: 바꾸지 않음" if self.dry_run else "")

    def _plan_retries(self, rep: TickReport) -> None:
        """`requested` 행을 읽어 재시도 배치를 만들고(불가한 것은 failed_again) 장부를 갱신한다. 배치 하나 = 트랜잭션 하나라 중간에 죽어도 requested 로 남아 다음 tick 에 다시 읽는다.

        먼저 자동 요청(`_auto_request`)을 한다 — 같은 tick 에 처리된다.
        """
        try:
            self._auto_request(rep)
            reqs = repo.requested_retries(self.db, self.infra, RETRY_PER_TICK)
        except pymysql.err.ProgrammingError:   # utt_failures 없음(이행 전 DB) — dry-run 은 읽기 전용 미리보기라 건너뛰고, 실행 모드는 main 이 시작 전에 막는다
            if not self.dry_run:
                raise
            return
        rep.retry_requested = len(reqs)
        if not reqs:
            return
        peers = repo.retry_peers(self.db, [(r.speaker_id, r.text_id) for r in reqs])
        taken: set[tuple[str, str]] = set()
        groups: dict[tuple[str, str | None], list[repo.RetryRequest]] = {}
        for r in reqs:
            why = self._retry_refusal(r, peers.get((r.speaker_id, r.text_id), []), taken)
            if why is not None:
                if not self.dry_run:
                    repo.refuse_retries(self.db, r.utt_id, why)
                rep.retry_refused += 1
                log.info("재시도 불가 utt %d: %s", r.utt_id, why)
                continue
            taken.add((r.speaker_id, r.text_id))
            groups.setdefault((r.speaker_id, r.type), []).append(r)
        goal = self.cfg.planner.batch_target_audio_sec
        for (speaker_id, _type), rs in groups.items():
            chunk: list[repo.RetryRequest] = []
            est = 0.0
            for i, r in enumerate(rs):
                chunk.append(r)
                est += r.est_sec
                if est >= goal or i == len(rs) - 1:
                    self._insert_retry_chunk(rep, speaker_id, chunk)
                    chunk, est = [], 0.0

    def _insert_retry_chunk(self, rep: TickReport, speaker_id: str, chunk: Sequence[repo.RetryRequest]) -> None:
        """같은 (화자, type) 의 재시도 요청 묶음 → 배치 1개. 음절·추정 길이·구간은 원본 발화 값 그대로 — pron 을 쉼표로 바꿔도(뒤 잘림) 음절 수가 같아 맞다."""
        items = tuple(repo.PlannedUtt(r.text_id, r.text or "", r.type, r.n_syllables, r.est_sec, r.bin_id, pron=retry_pron(r.error_kind, r.pron, self.cfg.planner.pron_punct))
                      for r in chunk)
        commas = sum(1 for r, u in zip(chunk, items, strict=True) if u.pron != r.pron)
        plan = repo.BatchPlan(self.infra, speaker_id, items[0].bin_id or 0, items)
        if self.dry_run:
            self.dry_plans.append(plan)
        else:
            try:
                repo.insert_retry_batch(self.db, plan, [r.utt_id for r in chunk], self.cfg.config_version)
            except RetryStateChanged as e:
                log.warning("재시도 배치 건너뜀(다음 tick 에 다시 읽는다): %s", e)
                return
        rep.retry_batches += 1
        rep.retry_utts += len(items)
        rep.retry_pron_commas += commas

    def tick(self) -> TickReport:
        """한 tick."""
        t0 = time.monotonic()
        pc = self.cfg.planner
        rep = TickReport(tick_no=self.tick_no)
        if not self.dry_run:
            rc = repo.reclaim_stale(self.db, self.infra, pc.reclaim_after_sec, pc.max_attempts,
                                    dead_after_sec=self.cfg.monitoring.dead_after_sec)
            rep.requeued, rep.reclaim_failed, rep.workers_lost = len(rc.requeued), len(rc.failed), rc.workers_lost
            repo.refresh_agg_daily(self.db, self.infra)
            today = date.today()
            if self.last_partition_check != today:
                try:
                    rep.partitions_added = repo.ensure_partitions(self.db)
                except Exception as e:  # noqa: BLE001 - 실패해도 pmax 가 받는다(LLD §4-2)
                    log.error("파티션 증설 실패(생산 계속): %s", e)
                self.last_partition_check = today
        self._process_accepts(rep)  # 채택 요청(v7) — 같은 문장의 재시도보다 먼저(사람의 채택 판단을 먼저 반영한다)
        self._plan_retries(rep)     # 재시도 배치의 예정 시간이 아래 부족분 계산에 먼저 반영되도록 정상 배정보다 앞에 둔다
        states = repo.speaker_bin_state(self.db, self.infra)
        rate = calibrated_rate(states, pc.speaking_rate_syl_per_sec)
        self.buffer.rate = rate
        rep.rate_syl_per_sec = rate
        rep.pending_before = repo.count_pending(self.db, self.infra)
        rep.budget = max(0, pc.pending_buffer_batches - rep.pending_before)
        deficits = speaker_deficits(states, self.quota)
        self.buffer.load_shards()
        total_lines = self.buffer.total_lines()
        try:
            self.speaker_nos = repo.speaker_keys(self.db)
        except pymysql.err.ProgrammingError:   # 표 없음(이행 전 DB) — dry-run 은 읽기 전용 미리보기라 키 없이 계속하고, 실행 모드는 main 이 시작 전에 막는다
            if not self.dry_run:
                raise
            self.speaker_nos = {}
        self.buffer.claimed.clear()          # 앞 tick 의 배정은 이미 DB(speaker_text_used)에 있다
        gone = frozenset(s for s, k in self.speaker_nos.items() if k.exh_lines is not None and k.exh_lines == total_lines)
        for s in gone:                       # 소진(받은 텍스트를 다 읽음) 화자는 배치를 더 만들지 않는다 — 새 텍스트가 등록돼 줄 수가 바뀌면 풀린다
            deficits.pop(s, None)
        alloc = allocate(deficits, rep.budget, self._rng(), self.buffer.take_until, pc)
        newly = frozenset(s for s, _ in alloc.side) | frozenset(
            s for s, t in alloc.plans if t.exhausted)
        for speaker_id, taken in alloc.plans:
            plan = repo.BatchPlan(self.infra, speaker_id, taken.items[0].bin_id, tuple(taken.items), taken.advances,
                                  taken.invalid_n, taken.dup_skipped, total_lines if taken.exhausted else None)
            if self.dry_run:
                self.dry_plans.append(plan)
            else:
                repo.insert_planned_batch(self.db, plan, self.cfg.config_version)
            rep.created += 1
            rep.created_audio_sec += plan.est_audio_sec
            rep.texts_assigned += len(plan.items)
            rep.texts_invalid += plan.invalid_n
            rep.texts_dup_skipped += plan.dup_skipped
        for speaker_id, taken in alloc.side:   # 소진 화자 — 배치 없이 지나간 줄·소진 표시만 확정한다
            if not self.dry_run:
                repo.commit_text_cursor(self.db, self.infra, taken.advances, taken.invalid_n, taken.dup_skipped,
                                        (speaker_id, total_lines))
            rep.texts_invalid += taken.invalid_n
            rep.texts_dup_skipped += taken.dup_skipped
        if alloc.tail is not None and alloc.tail.advances:   # 남은 줄이 전부 무효 — 배치 없이 커서만 넘긴다
            if not self.dry_run:
                repo.commit_text_cursor(self.db, self.infra, alloc.tail.advances, alloc.tail.invalid_n,
                                        alloc.tail.dup_skipped)
            rep.texts_invalid += alloc.tail.invalid_n
            rep.texts_dup_skipped += alloc.tail.dup_skipped
        rep.input_exhausted = alloc.input_exhausted
        rep.texts_buffered = self.buffer.remaining()
        rep.speakers_exhausted = len(gone | newly)
        rep.text_passes_done = self.buffer.passes_done()
        if gone | newly != self._exhausted_logged:
            log.warning("텍스트 소진 화자 %d 명(받은 텍스트 %d 줄을 전부 읽음 — 이 화자는 배치 생성을 멈춘다. 새 텍스트를 등록하면 풀린다): %s",
                        len(gone | newly), total_lines, sorted(gone | newly)[:10])
            self._exhausted_logged = gone | newly
        rep.elapsed_sec = round(time.monotonic() - t0, 3)
        self.tick_no += 1
        return rep

    def write_dry_run(self, out_dir: Path) -> Path:
        """output/planner/<ts>/plan.json."""
        d = out_dir / datetime.now().strftime("%Y%m%d-%H%M%S")
        d.mkdir(parents=True, exist_ok=True)
        p = d / "plan.json"
        p.write_text(json.dumps(
            [{"speaker_id": pl.speaker_id, "n_utts": len(pl.items), "est_audio_sec": round(pl.est_audio_sec, 3),
              "bins": dict(sorted(Counter(pl.item_bin(u) for u in pl.items).items())), "invalid_n": pl.invalid_n,
              "text_ids": [u.text_id for u in pl.items]}
             for pl in self.dry_plans], ensure_ascii=False, indent=1), encoding="utf-8")
        return p


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """CLI 인자."""
    ap = argparse.ArgumentParser(prog="planner", description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--env-file", default=".env")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--text-reader", default="lib.text.JsonlShardSource")
    ap.add_argument("--out-dir", default="output/planner")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """planner 실행."""
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        cfg = load_config(args.config, env_path=args.env_file)
        creds = load_db_creds(cfg.db.env_prefix)
        source = resolve_text_reader(args.text_reader) if args.text_reader else JsonlShardSource()
    except ConfigError as e:
        log.error("설정 오류: %s", e)
        return EXIT_CONFIG
    db = Db(creds, cfg.db.pool_size, cfg.db.retry_max_sec)
    infra = cfg.infra.infra_id
    lock = f"synth_planner:{infra}"
    stop = GracefulStop()
    stop.install()
    hb: Heartbeat | None = None
    node = planner_node_name()
    worker_id = f"{infra}/{node.split('.')[0]}/planner"[:160]
    code = EXIT_OK
    planner: Planner | None = None
    try:
        if not args.dry_run:
            try:
                pending = migrate_schema(db, dry_run=True, target=RUNTIME_MIN_SCHEMA_VERSION)   # v6 이상이면 돈다(v7 채택 요청 상태는 없어도 된다 — 처리할 행이 없을 뿐)
            except SchemaError as e:
                pending = [str(e)]
            if pending:
                log.error("스키마 이행이 필요하다 %s — `make db-schema` 를 먼저 실행할 것", pending)
                return EXIT_SCHEMA
            if not db.advisory_lock(lock):
                log.warning("다른 planner 가 활성(%s) — 종료", lock)
                return EXIT_OK
            repo.upsert_worker(db, repo.WorkerInfo(worker_id, infra, "planner", node[:64],
                                                   pid=os.getpid(), config_version=cfg.config_version))
            hb = Heartbeat(lambda: repo.worker_heartbeat(db, worker_id), cfg.synth_worker.heartbeat_interval_sec)
            hb.start()
            repo.worker_state(db, worker_id, "working")
        planner = Planner(cfg, db, source, dry_run=args.dry_run)
        while not stop.stop_event.is_set():
            rep = planner.tick()
            log.info("tick %s", json.dumps(asdict(rep), ensure_ascii=False))
            if args.once or args.dry_run:
                break
            stop.stop_event.wait(cfg.planner.tick_sec)
            if not db.lock_held(lock) and not db.advisory_lock(lock):
                log.error("planner 잠금 상실 — 종료")
                code = EXIT_DB
                break
        if args.dry_run:
            log.info("dry-run 계획: %s", planner.write_dry_run(Path(args.out_dir)))
    except DBUnavailable as e:
        log.error("DB 불가: %s", e)
        code = EXIT_DB
    finally:
        if planner is not None and planner.buffer.remaining():
            log.info("종료 시 버퍼 잔량 %d 줄 — 커서가 아직 넘어가지 않았으므로 소실 없이 재시작 후 다시 읽힌다", planner.buffer.remaining())
        if hb is not None:
            hb.stop()
            try:
                repo.worker_state(db, worker_id, "stopped", stop_reason=stop.reason or "done")
            except Exception as e:  # noqa: BLE001
                log.warning("종료 상태 기록 실패: %s", e)
        db.close()
        stop.uninstall()
    return code


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
