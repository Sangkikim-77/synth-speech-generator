"""planner (LLD §8) — KPI-PL-01~13 (R14 철회판 + R17 텍스트 재사용). 시뮬레이션은 DB 없이 allocate(순수 함수), 나머지는 일회성 MySQL."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from lib import repo
from lib.bins import bin_of, overflow_bin_id, speaker_quota_sec
from lib.config import LengthBin
from lib.db import Db
from lib.errors import DuplicateSpeakerText
from lib.text import TextItem, text_key
from lib.tts.base import SpeakerRef
from tests.conftest import make_text
from tests.dbkit import mk_config_dict, write_config, write_ref_audio, write_texts
from workflows import planner as pl

BINS = (LengthBin(0, 0.0, 2.0), LengthBin(1, 2.0, 5.0), LengthBin(2, 5.0, 10.0),
        LengthBin(3, 10.0, 15.0), LengthBin(4, 15.0, 20.0))
INFRA = "test-infra"
TRIAL_TIME_SHARE = (0.010, 0.302, 0.586, 0.095, 0.006)


def pcfg(app_cfg, **kw):
    """PlannerCfg 변형."""
    return replace(app_cfg.planner, length_bins=BINS, **kw)


def sampler(rng, kind="trial", out_of_range=0.0):
    """텍스트 추정 길이(초) 표본기. trial = 시운전 시간 분포, uniform = 구간 균등. out_of_range 비율만큼은 20~40 초(구간 밖)."""
    mids = np.array([(b.lo_sec + b.hi_sec) / 2 for b in BINS])
    w = np.array(TRIAL_TIME_SHARE) / mids if kind == "trial" else np.ones(len(BINS))
    w = w / w.sum()

    def draw() -> float:
        if out_of_range and rng.random() < out_of_range:
            return float(rng.uniform(20.5, 40.0))
        b = BINS[int(rng.choice(len(BINS), p=w))]
        return float(rng.uniform(b.lo_sec + 1e-3, b.hi_sec - 1e-3))

    return draw


def text_source(rng, kind="trial", out_of_range=0.0):
    """받은 순서대로 텍스트를 무한히 내는 take(goal_sec) — 추정 길이 누적이 goal 에 닿을 때까지 담는다(TextBuffer.take_until 과 같은 계약)."""
    draw = sampler(rng, kind, out_of_range)
    counter = [0]
    log_: list[repo.PlannedUtt] = []

    def take(goal, speaker=None):
        items, est = [], 0.0
        while est < goal:
            e = draw()
            counter[0] += 1
            items.append(repo.PlannedUtt(f"t{counter[0]}", "x", None, max(1, round(e * 6)), e, bin_of(e, BINS)))
            est += e
        log_.extend(items)
        return pl.Taken(items)

    take.log = log_   # type: ignore[attr-defined]
    return take


def simulate(app_cfg, n_spk=50, target_h=2.0, reject=0.0, budget=50, seed=1, late=None, noise=0.1, kind="trial",
             out_of_range=0.0):
    """생산 시뮬레이션: tick 마다 allocate → 전부 '합성'(불합격률 reject, 길이 잡음 noise).

    late=(tick, n): 그 tick 에 화자 n 명을 추가(R13 생산 중 추가). 반환 (화자별 credit, 진행 이력, quota, cfg, take).
    """
    cfg = pcfg(app_cfg, target_hours_per_speaker=target_h)
    quota = speaker_quota_sec(target_h)
    rng = np.random.default_rng(seed)
    take = text_source(rng, kind, out_of_range)
    speakers = [f"s{i:03d}" for i in range(n_spk)]
    credit = dict.fromkeys(speakers, 0.0)
    history = []
    tick = 0
    while True:
        if late and tick == late[0]:
            for i in range(late[1]):
                speakers.append(f"late{i:03d}")
                credit[speakers[-1]] = 0.0
        deficits = {s: max(0.0, quota - v) for s, v in credit.items()}
        alloc = pl.allocate(deficits, budget, np.random.default_rng(seed ^ tick), take, cfg)
        if not alloc.plans and not (late and tick < late[0]):
            break
        for s, taken in alloc.plans:
            assert len({t.text_id for t in taken.items}) == len(taken.items)
            for t in taken.items:
                dur = t.est_sec * (1 + rng.uniform(-noise, noise))
                if rng.random() >= reject:
                    credit[s] += dur
        prog = {s: credit[s] / quota for s in speakers}
        history.append((tick, prog, [(s, [t.bin_id for t in tk.items]) for s, tk in alloc.plans]))
        tick += 1
        assert tick < 10_000
    return credit, history, quota, cfg, take


@pytest.mark.parametrize("kind", ["trial", "uniform"])
@pytest.mark.parametrize("reject", [0.0, 0.1, 0.3])
def test_simulated_speaker_balance_with_rejections(app_cfg, reject, kind):
    """KPI-PL-01(대체): 완료 시 화자별 잠정 합격 시간 ∈ [quota − 1 s, quota + batch_target] — 화자 50, 불합격 0/10/30 %, 시운전·균등 분포."""
    credit, _, quota, cfg, _ = simulate(app_cfg, reject=reject, seed=7, kind=kind)
    bad = {k: v for k, v in credit.items() if not (quota - pl.MIN_DEFICIT_SEC <= v <= quota + cfg.batch_target_audio_sec)}
    assert len(credit) == 50 and bad == {}


def test_no_overprovision(app_cfg):
    """KPI-PL-03: credit > quota + 1배치 인 화자 0 (여유분 선합성 없음 — D4)."""
    credit, _, quota, cfg, _ = simulate(app_cfg, reject=0.0, seed=3)
    assert sum(1 for v in credit.values() if v > quota + cfg.batch_target_audio_sec) == 0


def test_speaker_progress_spread(app_cfg):
    """KPI-PL-02: 전체 진행 ≥ 10 % 시점 이후 화자 진행률 p99 − p1 ≤ 10 %p."""
    _, history, _, _, _ = simulate(app_cfg, n_spk=50, target_h=20.0, budget=50, seed=11)
    worst = 0.0
    for _, prog, _ in history:
        v = np.array(list(prog.values()))
        if 0.10 <= v.mean() <= 0.99:
            worst = max(worst, float(np.percentile(v, 99) - np.percentile(v, 1)))
    assert worst <= 0.10, worst


@pytest.mark.parametrize("kind", ["trial", "uniform"])
def test_speaker_hours_spread(app_cfg, kind):
    """KPI-PL-11: 전체 진행 ≥ 10 % 이후 화자별 적립 시간 (최대 − 최소) ≤ 0.10 × quota."""
    _, history, quota, _, _ = simulate(app_cfg, n_spk=50, target_h=20.0, budget=50, seed=11, kind=kind)
    worst = 0.0
    seen = 0
    for _, prog, _ in history:
        v = np.array(list(prog.values())) * quota
        if v.mean() >= 0.10 * quota:
            seen += 1
            worst = max(worst, float(v.max() - v.min()))
    assert seen > 0 and worst <= 0.10 * quota, (worst, quota)


def test_late_speaker_catches_up(app_cfg):
    """R13: 생산 중(전체 50 %) 추가된 화자도 할당량을 채우고, 추가 직후 남은 할당량 비례로 더 자주 뽑힌다."""
    credit, history, quota, _, _ = simulate(app_cfg, n_spk=40, target_h=10.0, budget=40, seed=5, late=(60, 10))
    for v in credit.values():
        assert v >= quota - pl.MIN_DEFICIT_SEC
    picks = [s for t, _, plans in history if 60 <= t < 70 for s, _b in plans]
    per_late = sum(1 for s in picks if s.startswith("late")) / 10
    per_old = sum(1 for s in picks if not s.startswith("late")) / 40
    assert per_late > 1.5 * per_old
    # 마감(마지막 tick) 직전 진행률 차이도 작다 — 늦게 온 화자가 뒤처지지 않는다
    _, prog, _ = history[-3]
    late = np.mean([v for s, v in prog.items() if s.startswith("late")])
    old = np.mean([v for s, v in prog.items() if not s.startswith("late")])
    assert abs(late - old) < 0.1


def test_batch_single_speaker_mixed_bins_allowed(app_cfg):
    """KPI-PL-04(순수): 배치마다 화자 1명이고 구간은 섞인다 — 구간 1개 조건은 철회. 텍스트는 받은 순서(FIFO) 그대로 담긴다."""
    credit, history, _, _, take = simulate(app_cfg, n_spk=5, target_h=1.0, seed=2)
    assert history and set(credit) == {f"s{i:03d}" for i in range(5)}
    mixed = [bins for _, _, plans in history for _s, bins in plans if len(set(bins)) > 1]
    assert mixed, "구간이 섞인 배치가 하나도 없다 — 구간 1개로 제한하는 옛 동작이 남아 있다"
    ids = [int(t.text_id[1:]) for t in take.log]
    assert ids == list(range(1, len(ids) + 1))   # 받은 순서 그대로 한 번씩


def test_deterministic_plan(app_cfg):
    """KPI-PL-09: 같은 seed·입력 → 같은 계획."""
    a = simulate(app_cfg, n_spk=10, target_h=1.0, seed=42, noise=0.0)
    b = simulate(app_cfg, n_spk=10, target_h=1.0, seed=42, noise=0.0)
    assert [h[2] for h in a[1]] == [h[2] for h in b[1]] and a[0] == b[0]


def test_input_exhaustion_is_reported_not_starvation(app_cfg):
    """받은 텍스트가 전혀 없으면(읽을 샤드 없음) 「굶주림」이 아니라 공급 부족(input_exhausted)으로 알린다. 이미 담은 배치는 그대로, 무효 줄만 남았으면 tail 로 넘긴다."""
    cfg = pcfg(app_cfg)
    left = [pl.Taken([repo.PlannedUtt("a", "x", None, 6, 1.0, 0)] * 3, ((1, 3),), 0)]

    def take(goal, speaker):
        return left.pop(0) if left else pl.Taken([], ((1, 9),), 2)

    alloc = pl.allocate({"s": 1000.0, "t": 1000.0}, 100, np.random.default_rng(1), take, cfg)
    assert len(alloc.plans) == 1 and alloc.input_exhausted and alloc.tail.invalid_n == 2
    assert pl.allocate({"s": 1000.0}, 0, np.random.default_rng(1), take, cfg).plans == []
    assert pl.allocate({}, 5, np.random.default_rng(1), take, cfg).plans == []


def test_rate_calibration():
    """KPI-PL-08:"""

    rng = np.random.default_rng(0)
    true_rate = 5.0
    syl = rng.integers(5, 120, size=400)
    dur = syl / true_rate * rng.uniform(0.97, 1.03, size=400)
    states = [repo.SpeakerBinState("s", repo.SpeakerBinRow(0), float(dur[i::4].sum()), int(syl[i::4].sum()))
              for i in range(4)]
    rate = pl.calibrated_rate(states, 6.0)
    held = rng.integers(5, 120, size=200)
    held_dur = held / true_rate * rng.uniform(0.97, 1.03, size=200)
    err = np.abs(held / rate - held_dur) / held_dur
    assert float(np.median(err)) <= 0.05
    err0 = np.abs(held / 6.0 - held_dur) / held_dur
    assert float(np.median(err0)) > 0.10  # 보정 전은 나빴다(검사가 공허하지 않음)
    assert pl.calibrated_rate(states[:0], 6.0) == 6.0
    assert pl.calibrated_rate([repo.SpeakerBinState("s", repo.SpeakerBinRow(0), 10.0, 50)], 6.0) == 6.0


def test_resolve_text_reader():
    """교체 가능한 reader: dotted path, 잘못된 경로·타입은 ConfigError."""
    from lib.errors import ConfigError
    from lib.text import JsonlShardSource
    assert isinstance(pl.resolve_text_reader("lib.text.JsonlShardSource"), JsonlShardSource)
    for bad in ("lib.text.Nope", "nomodule.X", "lib.text.TextItem"):
        with pytest.raises(ConfigError):
            pl.resolve_text_reader(bad)


# ---------------------------------------------------------------- 텍스트 버퍼 (DB 없이)


class ListSource:
    """(text) 목록을 줄 번호와 함께 돌려주는 가짜 reader. None 항목은 읽을 수 없는 줄(reader 가 건너뛰는 줄)을 흉내 낸다.

    lines 는 목록(어느 uri 든 같은 내용) 또는 {uri: 목록}. text_id 는 `x<줄>`(여러 uri 면 `<uri>:<줄>`).
    """

    def __init__(self, lines, with_line=True):
        self.lines, self.with_line, self.reads = lines, with_line, []

    def read(self, uri, start, n):
        self.reads.append((start, n))
        lines = self.lines[uri] if isinstance(self.lines, dict) else self.lines
        pre = f"{uri}:" if isinstance(self.lines, dict) else "x"
        return [TextItem(f"{pre}{i}", t, None, i if self.with_line else None)
                for i, t in enumerate(lines) if start <= i < start + n and t is not None]


def mkbuf(app_cfg, lines, read_lines=5000, used_lookup=None, **kw):
    """dry-run 버퍼 + 샤드 1개(uri 'u')."""
    src = ListSource(lines, **kw)
    buf = pl.TextBuffer(None, INFRA, src, BINS, pcfg(app_cfg), np.random.default_rng(0), dry_run=True, read_lines=read_lines,
                        used_lookup=used_lookup)
    buf.shards = [repo.ShardRow(1, "u", len(lines), 0)]
    buf._committed[1] = 0
    return buf, src


def test_text_buffer_takes_in_order_and_tags_every_length(app_cfg):
    """KPI-BN-01·PL-10: 받은 순서대로 담고, 범위 밖(20 s 초과)도 버리지 않고 표시값을 받는다. 구간은 섞인다."""
    lines = [make_text(k) for k in (6, 18, 120, 45, 150, 6)]   # 1 s, 3 s, 20 s, 7.5 s, 25 s(범위 밖), 1 s
    buf, _ = mkbuf(app_cfg, lines)
    t = buf.take_until(1000.0)
    assert [u.text_id for u in t.items] == [f"x{i}" for i in range(6)]
    assert [u.bin_id for u in t.items] == [0, 1, 4, 2, overflow_bin_id(BINS), 0]
    assert t.invalid_n == 0 and t.dup_skipped == 0 and t.advances == ((1, 6),)
    assert t.exhausted                                # 목표(1000 s)에 못 닿았지만 받은 텍스트 전체를 한 바퀴 훑었다 — 같은 줄을 두 번 담지 않고 멈춘다
    assert buf.remaining() == 0


def test_text_buffer_counts_invalid_lines_instead_of_dropping_silently(app_cfg):
    """읽을 수 없는 줄(None)·빈 텍스트·max_est_sec 초과(합성 불가)는 무효로 세어 커서와 함께 넘어간다 — 쓴 줄 + 무효 == 소비한 줄."""
    too_long = make_text(1900)                      # 1900 음절 ÷ 6 ≈ 316 s > max_est_sec 300
    lines = [make_text(6), None, "   ", make_text(18), too_long, make_text(6), None]
    buf, _ = mkbuf(app_cfg, lines)
    t = buf.take_until(1e9)
    assert [u.text_id for u in t.items] == ["x0", "x3", "x5"]
    assert t.advances == ((1, 7),) and t.invalid_n == 7 - 3
    t2 = buf.take_until(3.0)                        # 한 바퀴를 다 읽었으면 두 번째 바퀴 처음부터(R17 재사용) — 절대 위치가 이어진다
    assert [u.text_id for u in t2.items] == ["x0", "x3"] and t2.advances == ((1, 7 + 4),) and t2.invalid_n == 2


def test_text_buffer_reads_only_when_needed_and_never_advances_cursor_itself(app_cfg):
    """읽기는 필요할 때만(버퍼가 커서 넘칠 일이 없다), 읽는 것만으로는 커서(advances)가 나가지 않는다 — 배치에 담길 때 비로소 확정."""
    lines = [make_text(18)] * 100                   # 3 s 씩
    buf, src = mkbuf(app_cfg, lines, read_lines=40)
    t = buf.take_until(9.0)                         # 3 줄
    assert len(t.items) == 3 and t.advances == ((1, 3),)
    assert src.reads == [(0, 40)] and buf.remaining() == 37       # 한 청크만 읽었고 나머지 37 줄은 커서 미전진으로 대기
    assert buf.lines_read == 40
    t2 = buf.take_until(3 * 40.0)                   # 버퍼를 비우고 다음 청크로
    assert len(t2.items) == 40 and src.reads == [(0, 40), (40, 40)] and t2.advances == ((1, 43),)
    assert buf.remaining() == 37                    # 읽은 80 − 담은 43


def test_text_buffer_without_line_numbers_never_overshoots(app_cfg):
    """줄 번호를 못 주는 reader 도 커서가 쓴 줄을 앞서가지 않는다(어긋나도 뒤처질 뿐 — 재시작 시 재사용이 될 수는 있어도 소실은 없다)."""
    buf, _ = mkbuf(app_cfg, [make_text(18)] * 10, with_line=False)
    t = buf.take_until(6.0)
    assert len(t.items) == 2 and t.advances == ((1, 2),)


def test_text_buffer_all_invalid_chunk_still_moves_cursor(app_cfg):
    """청크 전체가 쓸 수 없는 줄이어도 커서는 넘어간다(표지 1칸) — 그 줄들이 무효로 세어진다. 무효 줄뿐인 입력에서 끝나지 않는 일은 없다(바퀴를 한 번 훑으면 멈춘다)."""
    buf, _ = mkbuf(app_cfg, [None, "", None, None])
    t = buf.take_until(10.0)
    assert t.items == [] and t.advances == ((1, 4),) and t.invalid_n == 4 and t.exhausted


def test_text_buffer_wraps_to_next_pass_with_absolute_cursor(app_cfg):
    """R17: 샤드를 다 읽으면 다음 바퀴를 처음부터 다시 읽는다 — 커서는 절대 위치(바퀴 포함)로 단조 증가하고, 읽기는 바퀴의 끝을 넘지 않는다."""
    lines = [make_text(18)] * 10                    # 3 s 씩
    buf, src = mkbuf(app_cfg, lines, read_lines=4)
    got, last = [], 0
    for _ in range(7):                              # 줄 4 개(12 s)씩 7 번 = 28 줄 = 2.8 바퀴
        t = buf.take_until(12.0)
        got += [u.text_id for u in t.items]
        assert t.advances[0][1] > last
        last = t.advances[0][1]
    assert got == [f"x{i % 10}" for i in range(28)] and last == 28
    assert all(st + n <= 10 for st, n in src.reads) and (8, 2) in src.reads and src.reads.count((0, 4)) == 3   # 바퀴 끝(8~10)에서 잘리고 매 바퀴 0 부터


def test_text_buffer_prefers_shard_with_fewest_passes(app_cfg):
    """읽을 샤드는 바퀴가 가장 적은 것 — 새로 등록된(0 바퀴) 샤드가 따라잡을 때까지 먼저 읽히고, 사용 횟수가 고르게 늘어난다."""
    src = ListSource({"old": [make_text(18)] * 6, "new": [make_text(18)] * 6})
    buf = pl.TextBuffer(None, INFRA, src, BINS, pcfg(app_cfg), np.random.default_rng(0), dry_run=True, read_lines=100)
    buf.shards = [repo.ShardRow(1, "old", 6, 18), repo.ShardRow(2, "new", 6, 0)]      # old 는 3 바퀴째 시작, new 는 0 바퀴
    buf._committed.update({1: 18, 2: 0})
    t = buf.take_until(3.0 * 18)                    # 18 줄
    assert {u.text_id.split(":")[0] for u in t.items} == {"new"}                       # 18 줄 = new 3 바퀴 — old 는 손대지 않았다
    t = buf.take_until(3.0 * 12)                    # 이제 둘 다 3 바퀴 — 번갈아(동률은 무작위) 읽힌다
    assert {u.text_id.split(":")[0] for u in t.items} == {"old", "new"}


def test_text_buffer_skips_lines_the_speaker_already_read(app_cfg):
    """R17 ①: 그 화자가 이미 읽은 text_id 는 건너뛰고(dup_skipped 로 센다 — 커서는 지나간다), 같은 줄은 다른 화자에게 간다.
    같은 tick 에 앞서 배정한 줄(아직 DB 에 없음)도 같은 화자에게는 다시 가지 않는다."""
    lines = [make_text(18)] * 6
    seen = {"s0": {text_key("x1"), text_key("x3")}}
    buf, _ = mkbuf(app_cfg, lines, used_lookup=lambda spk, keys: {k for k in keys if k in seen.get(spk, set())})
    t = buf.take_until(100.0, "s0")
    assert [u.text_id for u in t.items] == ["x0", "x2", "x4", "x5"] and t.dup_skipped == 2 and t.invalid_n == 0
    assert t.advances == ((1, 6),) and t.exhausted        # 한 바퀴를 훑었는데 목표에 못 닿았다 = 이 화자는 더 읽을 문장이 없다
    t2 = buf.take_until(100.0, "s0")                      # 같은 tick 의 앞선 배정(claimed)이 겹쳐서 — 전부 건너뛴다
    assert t2.items == [] and t2.dup_skipped == 6 and t2.exhausted
    t3 = buf.take_until(6.0, "s1")                        # 다른 화자는 같은 줄을 받는다(재사용 상한 없음)
    assert [u.text_id for u in t3.items] == ["x0", "x1"] and t3.dup_skipped == 0 and not t3.exhausted


def test_allocate_drops_exhausted_speaker_and_keeps_others_going(app_cfg):
    """KPI-PL-13(순수): 한 화자가 소진되면 그 화자만 빠지고(side) 다른 화자의 배치는 계속 만들어진다. 아무도 못 담으면 거기서 멈춘다."""
    cfg = pcfg(app_cfg)
    item = repo.PlannedUtt("a", "x", None, 6, 1.0, 0)

    def take(goal, speaker):
        if speaker == "dead":
            return pl.Taken([], ((1, 50),), 1, 49, exhausted=True)
        return pl.Taken([item] * 3, ((1, 3),))

    alloc = pl.allocate({"dead": 9999.0, "ok1": 100.0, "ok2": 100.0}, 6, np.random.default_rng(3), take, cfg)
    assert [s for s, _ in alloc.side] == ["dead"]                    # 한 번만 시도하고 뺀다(되풀이해 굽지 않는다)
    assert len(alloc.plans) == 6 and {s for s, _ in alloc.plans} == {"ok1", "ok2"} and not alloc.input_exhausted


# ---------------------------------------------------------------- DB 통합


def db_setup(tmp_path, db, n_spk=3, n_lines=200, shards=1, **over):
    """config + 화자 + 텍스트 샤드 등록."""
    root = tmp_path / "store"
    root.mkdir(exist_ok=True)
    path, cfg = write_config(tmp_path / "config.yaml", mk_config_dict(root, INFRA, **over))
    for i in range(n_spk):
        a = write_ref_audio(tmp_path / f"r{i}.flac")
        repo.register_speaker(db, INFRA, SpeakerRef(f"s{i}", str(a), "참조."), cfg.planner.length_bins)
    for k in range(shards):
        p = write_texts(tmp_path / f"texts{k}.jsonl", n_lines, start=k * n_lines)
        repo.register_text_shard(db, INFRA, str(p), n_lines)
    return path, cfg


def write_dist_texts(path, n, seed=0, out_of_range=0.05, kind="trial"):
    """시운전 분포(시간 기준 1/30/59/9.5/0.6 %)의 JSONL n 줄 + 구간 밖(20 s 초과) 비율. 줄마다 text_id 유일."""
    rng = np.random.default_rng(seed)
    draw = sampler(rng, kind, out_of_range)
    rows = [json.dumps({"text_id": f"d{i}", "text": make_text(max(1, round(draw() * 6))), "type": None}, ensure_ascii=False)
            for i in range(n)]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def q(db, sql, args=()):
    """조회."""
    return db.call_with_retry(lambda cur: (cur.execute(sql, args), cur.fetchall())[1])


def text_ledger(db):
    """(지나간 줄 합 — 바퀴 포함, 전체 줄, planner_stats 행 + 건너뜀) — 폐기 = 지나간 − baseline − assigned − invalid − dup."""
    sh = q(db, "SELECT COALESCE(SUM(cursor_line),0) AS c, COALESCE(SUM(n_lines),0) AS n FROM text_shards")[0]
    st = q(db, "SELECT cursor_baseline AS b, texts_assigned AS a, texts_invalid AS i FROM planner_stats")
    ru = q(db, "SELECT texts_dup_skipped AS d FROM planner_reuse")
    row = dict(st[0]) if st else {"b": 0, "a": 0, "i": 0}
    row["d"] = int(ru[0]["d"]) if ru else 0
    return int(sh["c"]), int(sh["n"]), row


def unaccounted(db):
    """장부가 안 맞는 줄 수(항상 0) = 지나간 줄 − baseline − 배정 − 무효 − 건너뜀."""
    cur, _total, st = text_ledger(db)
    return cur - st["b"] - st["a"] - st["i"] - st["d"]


def dup_pairs(db):
    """실패가 아닌 발화(planned·synthesized) 중 (화자, text_id) 가 둘 이상인 쌍 — R17 ① 위반(v5: 재시도 발화는 실패한 원래 발화의 키를 이어받으므로 실패 발화는 센다고 하지 않는다).
    DB 의 발화 표를 전수 그룹핑한다(시험 규모에서만 — 생산에서는 speaker_text_used 유일 제약이 보증)."""
    return list(q(db, "SELECT speaker_id, text_id, COUNT(*) AS n FROM utterances WHERE status <> 'failed'"
                      " GROUP BY speaker_id, text_id HAVING COUNT(*) > 1"))


def assert_reuse_consistent(db, extra_rows=0):
    """(화자, text_id) 중복 0(실패가 아닌 발화 기준) + 서로 다른 (화자, text_id) 쌍마다 읽은 기록(speaker_text_used)이 한 행씩 — 기록이 빠진 발화가 없고 재시도가 새 행을 만들지 않았다.
    extra_rows: 시험이 발화 없이 미리 넣은 기록 수."""
    assert dup_pairs(db) == []
    n_utt = q(db, "SELECT COUNT(DISTINCT speaker_id, text_id) AS n FROM utterances")[0]["n"]
    assert q(db, "SELECT COUNT(*) AS n FROM speaker_text_used")[0]["n"] == n_utt + extra_rows


def uses_per_text(db):
    """문장별 사용 횟수 목록(전수)."""
    return [int(r["c"]) for r in q(db, "SELECT COUNT(*) AS c FROM utterances GROUP BY text_id")]


def run_ticks(p, limit=200):
    """created == 0 이 될 때까지 tick. 보고서 목록 반환."""
    reps = []
    for _ in range(limit):
        reps.append(p.tick())
        if reps[-1].created == 0:
            return reps
    raise AssertionError("tick 이 끝나지 않는다")


def test_batch_single_speaker(tmp_path, mdb):
    """KPI-PL-04: DB 에 만든 배치의 발화가 모두 그 배치의 화자이고, 구간은 섞일 수 있다. batches.bin_id = 첫 발화의 구간."""
    _, cfg = db_setup(tmp_path, mdb)
    p = pl.Planner(cfg, mdb, pl.resolve_text_reader("lib.text.JsonlShardSource"))
    rep = p.tick()
    assert rep.created > 0
    for r in q(mdb, "SELECT b.batch_id, b.speaker_id AS bs, u.speaker_id AS us FROM batches b JOIN utterances u"
                    " ON u.batch_id=b.batch_id"):
        assert r["bs"] == r["us"]
    assert all(r["n"] == 1 for r in q(mdb, "SELECT COUNT(DISTINCT speaker_id) AS n FROM utterances GROUP BY batch_id"))
    assert any(r["n"] > 1 for r in q(mdb, "SELECT COUNT(DISTINCT bin_id) AS n FROM utterances GROUP BY batch_id"))
    for r in q(mdb, "SELECT b.bin_id AS bb, u.bin_id AS ub FROM batches b JOIN utterances u ON u.batch_id=b.batch_id"
                    " AND u.seq=0"):
        assert r["bb"] == r["ub"]
    # planned_sec == pending 배치 est 합, 그리고 구간별 planned 는 그 구간 발화의 est 합
    tot = q(mdb, "SELECT SUM(est_audio_sec) AS e FROM batches")[0]["e"]
    assert q(mdb, "SELECT SUM(planned_sec) AS p FROM agg_speaker_bin")[0]["p"] == pytest.approx(tot, rel=1e-6)
    by_bin = {(r["speaker_id"], r["bin_id"]): r["s"] for r in
              q(mdb, "SELECT speaker_id, bin_id, SUM(est_sec) AS s FROM utterances GROUP BY speaker_id, bin_id")}
    for a in q(mdb, "SELECT speaker_id, bin_id, planned_sec FROM agg_speaker_bin WHERE planned_sec > 0"):
        assert a["planned_sec"] == pytest.approx(by_bin[(a["speaker_id"], a["bin_id"])], rel=1e-5)


def test_pending_cap(tmp_path, mdb):
    """KPI-PL-05: pending ≤ pending_buffer_batches 항상(여러 tick)."""
    _, cfg = db_setup(tmp_path, mdb, n_spk=5, n_lines=2000, planner__pending_buffer_batches=4,
                      planner__target_hours_per_speaker=1.0)
    p = pl.Planner(cfg, mdb, pl.resolve_text_reader("lib.text.JsonlShardSource"))
    for i in range(4):
        rep = p.tick()
        assert repo.count_pending(mdb, INFRA) <= 4
        if i == 0:
            assert rep.created == 4
        else:
            assert rep.created == 0 and rep.budget == 0
    # 작업자가 2개를 가져가면 그만큼만 보충
    w = repo.WorkerInfo("w", INFRA, "synth", "n")
    for _ in range(2):
        repo.claim_batch(mdb, INFRA, "pending", "synth_running", w)
    assert p.tick().created == 2 and repo.count_pending(mdb, INFRA) == 4


def test_no_speaker_text_duplicate(tmp_path, mdb):
    """KPI-PL-06(R17): 화자 50 · 고유 텍스트 1만 줄(샤드 2개) · 전체 필요량이 텍스트의 약 3배 — 한 바퀴 이상 재사용을 강제해도
    (화자, text_id) 중복 0(DB 전수 그룹핑), 모든 발화가 읽은 기록에 한 행씩, 화자마다 목표를 채운다. 다른 화자의 재사용은 일어난다."""
    n = 10_000
    _, cfg = db_setup(tmp_path, mdb, n_spk=50, n_lines=n // 2, shards=2,
                      planner__target_hours_per_speaker=1.4, planner__batch_target_audio_sec=400,
                      planner__pending_buffer_batches=100000)
    p = pl.Planner(cfg, mdb, pl.resolve_text_reader("lib.text.JsonlShardSource"))
    reps = run_ticks(p)
    assert all(r.speakers_exhausted == 0 and not r.input_exhausted for r in reps)
    assert_reuse_consistent(mdb)
    uses = uses_per_text(mdb)
    assert len(uses) == n and min(uses) >= 2 and max(uses) >= 3          # 텍스트마다 여러 번(다른 화자에게) 쓰였다 — 한 번 읽고 끝이 아니다
    assert unaccounted(mdb) == 0
    quota = 1.4 * 3600
    for r in q(mdb, "SELECT speaker_id, SUM(planned_sec) AS s FROM agg_speaker_bin GROUP BY speaker_id"):
        assert quota - 1 <= r["s"] <= quota + 400 + 30, r


def test_no_text_discarded_by_length(tmp_path, mdb):
    """KPI-PL-10: 시운전 분포 10만 줄(구간 밖 5 % 섞음) — 입력 줄 − (배치 배정 + 화자 목표 충족으로 남은 미소비 + 무효) = 0.
    범위 밖(20 s 초과) 텍스트도 배정되고, 목표를 채우면 남는 줄은 「미소비」지 폐기가 아니다."""
    n = 100_000
    root = tmp_path / "store"
    root.mkdir()
    texts = write_dist_texts(tmp_path / "d.jsonl", n, seed=3, out_of_range=0.05)
    path, cfg = write_config(tmp_path / "config.yaml", mk_config_dict(
        root, INFRA, planner__target_hours_per_speaker=0.5, planner__batch_target_audio_sec=400,
        planner__pending_buffer_batches=100000))
    for i in range(4):
        repo.register_speaker(mdb, INFRA, SpeakerRef(f"s{i}", str(write_ref_audio(tmp_path / f"r{i}.flac")), "참조."),
                              cfg.planner.length_bins)
    repo.register_text_shard(mdb, INFRA, str(texts), n)
    p = pl.Planner(cfg, mdb, pl.resolve_text_reader("lib.text.JsonlShardSource"))
    for _ in range(20):
        if p.tick().created == 0:
            break
    cur, total, st = text_ledger(mdb)
    unconsumed = total - cur                                                    # 사용 0회 — 첫 바퀴가 아직 안 닿은 줄(R17: 한 번 쓴 줄은 미소비가 아니다)
    assigned = q(mdb, "SELECT COUNT(*) AS n FROM utterances")[0]["n"]
    assert assigned == st["a"] > 0 and unconsumed > 0 and st["d"] == 0          # 목표(4 × 0.5 h)를 채우고 남은 줄이 있다 — 재사용까지 안 갔다
    assert total - (assigned + unconsumed + st["i"]) == 0                      # 입력 − (배정 + 미소비(사용 0회) + 무효) = 0
    assert unaccounted(mdb) == 0                                               # 폐기 0
    over = overflow_bin_id(cfg.planner.length_bins)
    assert q(mdb, "SELECT COUNT(*) AS n FROM utterances WHERE bin_id=%s", (over,))[0]["n"] > 0   # 범위 밖도 배정됐다
    assert q(mdb, "SELECT COUNT(*) AS n FROM utterances WHERE bin_id > %s", (over,))[0]["n"] == 0
    # 각 화자는 목표(1800 s)를 [quota − 1 s, quota + 1 배치] 안에서 채웠다 — 구간 비율과 무관하게
    for r in q(mdb, "SELECT speaker_id, SUM(planned_sec) AS s FROM agg_speaker_bin GROUP BY speaker_id"):
        assert 1800 - 1 <= r["s"] <= 1800 + 400 + 30, r


def test_invalid_lines_counted_separately(tmp_path, mdb):
    """KPI-PL-10: 무효 입력 줄(깨진 JSON·빈 줄·합성 불가 길이)은 길이 폐기가 아니라 별도 건수로 노출된다. 파일 끝이 무효여도 커서는 끝까지 간다.
    재사용 판: 무효 줄은 바퀴를 돌 때마다 다시 지나가므로 「지나간 횟수」로 센다 — 장부(지나간 − baseline − 배정 − 무효 − 건너뜀)는 계속 0."""
    root = tmp_path / "store"
    root.mkdir()
    good = [json.dumps({"text_id": f"g{i}", "text": make_text(30 + i % 20), "type": None}, ensure_ascii=False) for i in range(60)]
    too_long = json.dumps({"text_id": "huge", "text": make_text(2000), "type": None}, ensure_ascii=False)   # ≈333 s > max_est_sec
    lines = good[:20] + ["{not json", "", too_long] + good[20:] + ["{bad tail", "", too_long]
    p_ = tmp_path / "t.jsonl"
    p_.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path, cfg = write_config(tmp_path / "config.yaml", mk_config_dict(
        root, INFRA, planner__target_hours_per_speaker=10.0, planner__pending_buffer_batches=100000))
    repo.register_speaker(mdb, INFRA, SpeakerRef("s0", str(write_ref_audio(tmp_path / "r0.flac")), "참조."), cfg.planner.length_bins)
    repo.register_text_shard(mdb, INFRA, str(p_), len(lines))
    pn = pl.Planner(cfg, mdb, pl.resolve_text_reader("lib.text.JsonlShardSource"))
    reps = run_ticks(pn)
    cur, total, st = text_ledger(mdb)
    assert total == len(lines) and cur >= total                                 # 끝 줄이 무효여도 커서가 끝까지(그 이상) 갔다
    assert st["a"] == 60                                                        # 쓴 줄 = 좋은 줄 60(화자 1명은 한 줄을 한 번만)
    assert st["i"] >= 6                                                         # 무효 6 줄을 적어도 한 바퀴 지나갔다(소진 판정에 한 바퀴를 더 훑으므로 더 셀 수 있다)
    assert sum(r.texts_invalid for r in reps) == st["i"] and unaccounted(mdb) == 0
    assert q(mdb, "SELECT COUNT(*) AS n FROM utterances WHERE text_id='huge'")[0]["n"] == 0   # 합성 불가 길이는 배치에 안 들어간다
    assert q(mdb, "SELECT status FROM text_shards")[0]["status"] == "open"     # 다 읽어도 닫지 않는다(다음 바퀴 — R17)
    assert reps[-1].speakers_exhausted == 1                                      # 목표(10 h)가 받은 텍스트(60 줄)보다 커서 이 화자는 소진
    assert_reuse_consistent(mdb)


def test_crash_between_take_and_insert_loses_no_text(tmp_path, mdb, monkeypatch):
    """종료·충돌로 버퍼 잔량이 사라져도 소실 0·중복 0 — 커서·읽은 기록은 배치와 같은 트랜잭션에서만 옮겨지므로, 새 planner 가 안 담긴 줄을 다시 읽는다.
    재시작 뒤 끝까지 돌리면 화자 3명이 400 줄을 한 번씩(= 문장마다 정확히 3 번 사용), (화자, text_id) 중복은 0."""
    _, cfg = db_setup(tmp_path, mdb, n_spk=3, n_lines=400, planner__pending_buffer_batches=1000,
                      planner__target_hours_per_speaker=5.0)
    src = pl.resolve_text_reader("lib.text.JsonlShardSource")
    p1 = pl.Planner(cfg, mdb, src)
    real_insert, calls = repo.insert_planned_batch, [0]

    def flaky(db, plan, ver):
        calls[0] += 1
        if calls[0] == 3:
            raise RuntimeError("크래시 흉내")
        return real_insert(db, plan, ver)

    monkeypatch.setattr(repo, "insert_planned_batch", flaky)
    with pytest.raises(RuntimeError):
        p1.tick()
    monkeypatch.setattr(repo, "insert_planned_batch", real_insert)
    cur1, total, st1 = text_ledger(mdb)
    in_db = q(mdb, "SELECT COUNT(*) AS n FROM utterances")[0]["n"]
    assert in_db == st1["a"] and cur1 == in_db + st1["d"] and in_db > 0   # 커서 == 배치에 담긴 줄 + 건너뜀 (읽었지만 안 담긴 줄은 커서 밖)
    assert p1.buffer.lines_read > cur1                        # 메모리에서는 더 읽었다 → 그 잔량이 「소실」 후보였다
    assert_reuse_consistent(mdb)                              # 롤백된 배치는 읽은 기록에도 없다
    p2 = pl.Planner(cfg, mdb, src)                            # 재시작
    run_ticks(p2, 60)
    assert_reuse_consistent(mdb)
    assert unaccounted(mdb) == 0
    uses = uses_per_text(mdb)
    assert len(uses) == 400 and set(uses) == {3}              # 400 줄이 하나도 빠지지 않고 화자 3명 모두에게 정확히 한 번씩
    assert q(mdb, "SELECT COUNT(*) AS n FROM speaker_keys WHERE exh_lines IS NOT NULL")[0]["n"] == 3


def test_text_ledger_baseline_separates_pre_migration_consumption(tmp_path, mdb):
    """이전 판 planner 가 이미 소비한 줄(커서 > 0, 통계 없음)은 baseline 으로 따로 잡혀 새 planner 의 「폐기」로 오인되지 않는다."""
    _, cfg = db_setup(tmp_path, mdb, n_spk=2, n_lines=200)
    mdb.call_with_retry(lambda cur: cur.execute("UPDATE text_shards SET cursor_line=50"))   # 옛 planner 가 50 줄 소비
    p = pl.Planner(cfg, mdb, pl.resolve_text_reader("lib.text.JsonlShardSource"))
    assert p.tick().created > 0
    cur, total, st = text_ledger(mdb)
    assert st["b"] == 50 and unaccounted(mdb) == 0
    assert q(mdb, "SELECT MIN(CAST(SUBSTRING(text_id, 2) AS UNSIGNED)) AS m FROM utterances")[0]["m"] >= 50   # 첫 바퀴 안에서는 옛 소비분을 건너뛰어 읽는다


def test_reuse_distribution_exposed(tmp_path, mdb):
    """KPI-PL-12(R17): 문장별 사용 횟수의 평균·최대가 노출된다(목표 없음). 고유 1000 줄 · 필요량 약 3배 → 평균 ≈ 3.0.
    노출값(reuse_facts: 누적 통계만 읽는다)이 발화 전수(문장별 GROUP BY)의 평균과 일치하고, 최대는 그 상한이다. 사용 횟수는 고르다."""
    n = 1000
    _, cfg = db_setup(tmp_path, mdb, n_spk=20, n_lines=n, planner__target_hours_per_speaker=0.354,
                      planner__batch_target_audio_sec=400, planner__pending_buffer_batches=100000)
    p = pl.Planner(cfg, mdb, pl.resolve_text_reader("lib.text.JsonlShardSource"))
    run_ticks(p)
    f = repo.reuse_facts(mdb, INFRA)
    uses = uses_per_text(mdb)
    n_utt = q(mdb, "SELECT COUNT(*) AS n FROM utterances")[0]["n"]
    assert f["total_lines"] == n and f["assigned"] == n_utt and f["unaccounted"] == 0
    assert f["reuse_mean"] == pytest.approx(n_utt / n) == pytest.approx(sum(uses) / n)   # 노출 평균 == 전수 평균
    assert 2.8 <= f["reuse_mean"] <= 3.3
    assert max(uses) <= f["reuse_max"] <= max(uses) + 1                          # 노출 최대는 전수 최대의 상한(건너뛴 줄이 없으면 같다)
    print("REUSE-DIST", Counter(uses), f)
    assert f["passes_done"] >= 2 and max(uses) - min(uses) <= f["passes_max"]    # 한 바퀴씩 도는 순서라 어떤 문장도 (바퀴 수)보다 더 벌어지지 않는다
    assert f["speakers_exhausted"] == 0
    assert_reuse_consistent(mdb)


def test_reuse_when_text_short_keeps_batches_flowing(tmp_path, mdb):
    """KPI-PL-12(R17): 받은 텍스트가 모자라도(60 줄 · 필요량의 약 1/20) 배치 생성이 중단되지 않는다 — 소진 화자가 없는 한 매 tick 배치가 만들어지고,
    모든 화자가 목표를 채운다. 재사용은 다른 화자 사이에서만(중복 0)."""
    _, cfg = db_setup(tmp_path, mdb, n_spk=30, n_lines=60, planner__target_hours_per_speaker=0.1,
                      planner__batch_target_audio_sec=60, planner__min_batch_audio_sec=10,
                      planner__pending_buffer_batches=8)
    p = pl.Planner(cfg, mdb, pl.resolve_text_reader("lib.text.JsonlShardSource"))
    stalled = 0
    for _ in range(400):                       # pending 상한 8 개씩 — 작업자는 없으니 tick 사이에 pending 을 비워 준다(합성 확정 흉내)
        rep = p.tick()
        assert not rep.input_exhausted and rep.speakers_exhausted == 0
        if rep.created == 0 and rep.budget > 0:
            break
        stalled += int(rep.created == 0)
        mdb.call_with_retry(lambda cur: cur.execute("UPDATE batches SET status='synthesized' WHERE status='pending'"))
    assert stalled == 0
    for r in q(mdb, "SELECT speaker_id, SUM(est_sec) AS s FROM utterances GROUP BY speaker_id"):
        assert 360 - 1 <= r["s"] <= 360 + 60 + 20, r                              # 60 줄(≈510 s)보다 많은 필요량(360 s × 30 명)을 재사용으로 채웠다
    assert q(mdb, "SELECT COUNT(*) AS n FROM utterances")[0]["n"] > 60 * 5
    assert_reuse_consistent(mdb)


def test_speaker_text_exhaustion_reported(tmp_path, mdb):
    """KPI-PL-13(R17): 한 화자가 받은 고유 문장을 전부 읽고도 목표를 못 채우면 조용히 건너뛰지 않고 「소진」으로 센다 — 그 화자의 배치 생성만 멈추고(중복 배정 0)
    다른 화자는 계속 돈다. 새 텍스트가 등록되면 소진이 풀려 그 문장만 받는다."""
    _, cfg = db_setup(tmp_path, mdb, n_spk=4, n_lines=100, planner__target_hours_per_speaker=0.2,
                      planner__batch_target_audio_sec=60, planner__pending_buffer_batches=100000)
    # s0 은 이미 100 줄을 전부 읽은 화자(예: 앞선 운영분) — 읽은 기록만 미리 넣는다
    keys = [text_key(f"t{i}") for i in range(100)]

    def seed(cur):
        cur.execute("INSERT INTO speaker_keys (speaker_id) VALUES ('s0')")
        no = cur.lastrowid
        cur.executemany("INSERT INTO speaker_text_used (speaker_no, text_key) VALUES (%s, %s)", [(no, k) for k in keys])

    mdb.call_with_retry(seed)
    p = pl.Planner(cfg, mdb, pl.resolve_text_reader("lib.text.JsonlShardSource"))
    reps = run_ticks(p)
    assert reps[0].speakers_exhausted >= 1 and reps[-1].speakers_exhausted == 1
    assert q(mdb, "SELECT COUNT(*) AS n FROM utterances WHERE speaker_id='s0'")[0]["n"] == 0     # 소진 화자에게는 중복 배정이 없다(배치 자체가 없다)
    for r in q(mdb, "SELECT speaker_id, SUM(est_sec) AS s FROM utterances GROUP BY speaker_id"):  # 다른 화자 3명은 멈추지 않고 목표(720 s)를 채웠다
        assert 720 - 1 <= r["s"] <= 720 + 60 + 20, r
    assert q(mdb, "SELECT COUNT(DISTINCT speaker_id) AS n FROM utterances")[0]["n"] == 3
    assert q(mdb, "SELECT exh_lines FROM speaker_keys WHERE speaker_id='s0'")[0]["exh_lines"] == 100
    f = repo.reuse_facts(mdb, INFRA)
    assert f["speakers_exhausted"] == 1 and f["unaccounted"] == 0
    assert_reuse_consistent(mdb, extra_rows=100)
    cur_before = text_ledger(mdb)[0]
    assert p.tick().created == 0 and text_ledger(mdb)[0] == cur_before             # 소진 화자를 매 tick 다시 훑지 않는다(커서가 안 움직인다)
    # 새 텍스트 50 줄 등록 → 줄 수 합이 바뀌어 소진이 풀리고, s0 은 새 문장만 받는다
    newp = write_texts(tmp_path / "newtexts.jsonl", 50, start=1000)
    repo.register_text_shard(mdb, INFRA, str(newp), 50)
    rep = p.tick()
    assert rep.created > 0
    s0 = q(mdb, "SELECT text_id FROM utterances WHERE speaker_id='s0'")
    assert s0 and all(int(r["text_id"][1:]) >= 1000 for r in s0)
    assert_reuse_consistent(mdb, extra_rows=100)


def test_duplicate_speaker_text_is_rejected_by_the_database(mdb):
    """R17 ①의 최종 보증은 DB 유일 제약: planner 가 검사를 놓쳐도(여기서는 직접 삽입) 같은 (화자, text_id) 는 거부되고 삽입 전체가 롤백된다. 다른 화자는 같은 text_id 를 받는다."""
    mdb.call_with_retry(lambda cur: cur.execute("INSERT INTO speakers (speaker_id, infra_id, ref_audio_blob, ref_audio_sha256) VALUES"
                                                " ('s1','inf','x','h'), ('s2','inf','x','h')"))
    item = lambda t: repo.PlannedUtt(t, "가나다라마바.", None, 6, 1.0, 0)  # noqa: E731
    repo.insert_planned_batch(mdb, repo.BatchPlan("inf", "s1", 0, (item("a"), item("b"))), "v")
    n_before = q(mdb, "SELECT COUNT(*) AS n FROM utterances")[0]["n"]
    with pytest.raises(DuplicateSpeakerText) as ei:
        repo.insert_planned_batch(mdb, repo.BatchPlan("inf", "s1", 0, (item("c"), item("b"))), "v")   # b 가 겹침
    assert ei.value.speaker_id == "s1"
    assert q(mdb, "SELECT COUNT(*) AS n FROM utterances")[0]["n"] == n_before                          # 겹치지 않은 c 도 들어가지 않았다(통째로 롤백)
    assert q(mdb, "SELECT COUNT(*) AS n FROM speaker_text_used")[0]["n"] == 2
    with pytest.raises(DuplicateSpeakerText):                                                         # 한 배치 안의 같은 text_id 도 거부
        repo.insert_planned_batch(mdb, repo.BatchPlan("inf", "s1", 0, (item("z"), item("z"))), "v")
    repo.insert_planned_batch(mdb, repo.BatchPlan("inf", "s2", 0, (item("a"), item("b"))), "v")       # 다른 화자는 같은 문장을 다시 받는다
    assert_reuse_consistent(mdb)


def test_single_active_planner(tmp_path, mdb, schema_db):
    """KPI-PL-07: 같은 인프라 두 번째 planner 는 즉시 exit 0, 아무것도 만들지 않는다."""
    path, cfg = db_setup(tmp_path, mdb)
    _, creds = schema_db
    holder = Db(creds, 1, 5)
    try:
        assert holder.advisory_lock(f"synth_planner:{INFRA}")
        assert holder.lock_held(f"synth_planner:{INFRA}")
        assert pl.main(["--config", str(path), "--once", "--env-file", "none"]) == 0
        assert repo.count_pending(mdb, INFRA) == 0
    finally:
        holder.close()
    assert holder.lock_held("x") is False
    # 잠금이 풀리면 정상 동작
    assert pl.main(["--config", str(path), "--once", "--env-file", "none"]) == 0
    assert repo.count_pending(mdb, INFRA) > 0
    w = q(mdb, "SELECT role, state FROM workers")
    assert w and w[0]["role"] == "planner" and w[0]["state"] == "stopped"


def test_planner_refuses_to_run_on_unmigrated_schema(tmp_path, fresh_db):
    """스키마 이행(v3: planner_stats)이 안 된 DB 에서는 만들다 죽지 않고 exit 4 로 멈춘다 — 아무것도 쓰지 않는다."""
    path, _ = db_setup(tmp_path, fresh_db)
    fresh_db.call_with_retry(lambda cur: (cur.execute("DROP TABLE planner_stats"),
                                          cur.execute("UPDATE schema_meta SET v='2' WHERE k='schema_version'")))
    assert pl.main(["--config", str(path), "--once", "--env-file", "none"]) == pl.EXIT_SCHEMA == 4
    assert repo.count_pending(fresh_db, INFRA) == 0


def test_tick_reclaims_and_rolls_up(tmp_path, mdb):
    """tick 이 heartbeat 끊긴 배치를 회수하고 agg_daily 를 갱신한다."""
    _, cfg = db_setup(tmp_path, mdb, planner__reclaim_after_sec=60)
    p = pl.Planner(cfg, mdb, pl.resolve_text_reader("lib.text.JsonlShardSource"))
    p.tick()
    b = repo.claim_batch(mdb, INFRA, "pending", "synth_running", repo.WorkerInfo("w", INFRA, "synth", "n"))
    mdb.call_with_retry(lambda cur: cur.execute(
        "UPDATE batches SET heartbeat_at=NOW() - INTERVAL 1 HOUR WHERE batch_id=%s", (b.batch_id,)))
    rep = p.tick()
    assert rep.requeued == 1
    assert q(mdb, "SELECT status, attempt FROM batches WHERE batch_id=%s", (b.batch_id,))[0] == \
        {"status": "pending", "attempt": 1}


def test_dry_run_writes_plan_without_db_writes(tmp_path, mdb):
    """--dry-run: output/planner/<ts>/plan.json, DB·커서 무기록."""
    path, _ = db_setup(tmp_path, mdb)
    out = tmp_path / "plans"
    assert pl.main(["--config", str(path), "--dry-run", "--env-file", "none", "--out-dir", str(out)]) == 0
    plans = json.loads(next(out.glob("*/plan.json")).read_text(encoding="utf-8"))
    assert plans and all(len(pl_["text_ids"]) == pl_["n_utts"] == sum(pl_["bins"].values()) for pl_ in plans)
    assert repo.count_pending(mdb, INFRA) == 0
    assert q(mdb, "SELECT SUM(cursor_line) AS c FROM text_shards")[0]["c"] == 0
    assert q(mdb, "SELECT COUNT(*) AS n FROM planner_stats")[0]["n"] == 0


def test_main_errors(tmp_path, monkeypatch):
    """설정 오류·DB 키 누락 → exit 2."""
    bad = tmp_path / "bad.yaml"
    bad.write_text("config_version: x\n", encoding="utf-8")
    assert pl.main(["--config", str(bad), "--env-file", "none"]) == pl.EXIT_CONFIG
    path, _ = write_config(tmp_path / "c.yaml", mk_config_dict(tmp_path, INFRA))
    monkeypatch.delenv("SSGT_HOST", raising=False)
    assert pl.main(["--config", str(path), "--env-file", "none"]) == pl.EXIT_CONFIG
    assert pl.main(["--config", str(path), "--env-file", "none", "--text-reader", "x.Y"]) == pl.EXIT_CONFIG


def unreachable_db(monkeypatch):
    """연결 거부되는 DB(127.0.0.1:1) — 크롤 DB·기존 인스턴스 무접촉."""
    for k, v in (("HOST", "127.0.0.1"), ("PORT", "1"), ("USER", "u"), ("PASSWORD", "p"), ("NAME", "x")):
        monkeypatch.setenv(f"SSGT_{k}", v)


def test_main_db_unavailable_exit_3(tmp_path, monkeypatch):
    """BM-06: DB 연결 불가 → traceback 없이 exit 3(advisory lock 경로 포함)."""
    unreachable_db(monkeypatch)
    path, _ = write_config(tmp_path / "c.yaml", mk_config_dict(tmp_path, INFRA, db__retry_max_sec=0.5))
    assert pl.main(["--config", str(path), "--env-file", "none", "--once"]) == pl.EXIT_DB
    assert pl.main(["--config", str(path), "--env-file", "none", "--dry-run", "--out-dir", str(tmp_path)]) == pl.EXIT_DB


def test_planner_node_name_prefers_env_and_warns_on_container_id(monkeypatch, caplog):
    """NODE_NAME 이 있으면 그것(합성 작업자와 같은 규칙), 없으면 gethostname(). 컨테이너 ID 꼴이면 경고."""
    monkeypatch.setenv("NODE_NAME", "cpu-node")
    assert pl.planner_node_name() == "cpu-node"
    monkeypatch.delenv("NODE_NAME")
    monkeypatch.setattr(pl.socket, "gethostname", lambda: "a1b2c3d4e5f6")
    with caplog.at_level("WARNING"):
        assert pl.planner_node_name() == "a1b2c3d4e5f6"
    assert "NODE_NAME" in caplog.text and "컨테이너 ID" in caplog.text
    caplog.clear()
    monkeypatch.setattr(pl.socket, "gethostname", lambda: "cpu-node")
    with caplog.at_level("WARNING"):
        assert pl.planner_node_name() == "cpu-node"
    assert caplog.text == ""


def test_planner_registers_node_from_env(tmp_path, mdb, monkeypatch):
    """planner 가 workers 에 등록하는 node 는 NODE_NAME 이다(컨테이너 ID 아님) — 종단: CLI main --once."""
    path, _cfg = db_setup(tmp_path, mdb, n_spk=1, n_lines=40)
    monkeypatch.setenv("NODE_NAME", "cpu-node")
    assert pl.main(["--config", str(path), "--once", "--env-file", str(tmp_path / "none.env")]) == 0
    w = q(mdb, "SELECT worker_id, node FROM workers WHERE role='planner'")
    assert w == [{"worker_id": f"{INFRA}/cpu-node/planner", "node": "cpu-node"}]
