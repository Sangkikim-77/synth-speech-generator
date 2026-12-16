"""시험 전용 텍스트 코퍼스 생성 — 생산 입력이 아니다.

    python -m scripts.make_trial_texts --out output/trial_texts/trial_texts.jsonl [--lines 12000] [--seed N]
           [--sentences src/scripts/data/trial_sentences.txt] [--config config.yaml]

엔진 비교에 쓴 60문장(`src/scripts/data/trial_sentences.txt` — 추적되는 사본)을 무작위로 이어 붙여, config 의 길이 구간(planner.length_bins)마다 **시간 비율**(`TRIAL_TIME_RATIO`,
이 시험 코퍼스의 모양일 뿐 planner 의 목표가 아니다 — R14 철회)이 맞도록 줄 수를 배분한 JSONL(`{"text_id","text","type"}`, `register_text_shards` 가 읽는 형식)을 만든다. 같은 문장이 반복되므로
**내용 다양성이 없다** — 파이프라인(DB·서버·파일) 시험용이고 생산 데이터로 쓰면 안 된다(text_id 접두 `trial-`, type=`trial`).

구간 배정은 planner 와 같은 규칙(음절 수 ÷ speaking_rate_syl_per_sec → bin_of)으로 검증하고, 목표 구간을 못 맞춘 줄은 이 시험 코퍼스에서 뺀다(생산 planner 는 어떤 줄도 거르지 않는다).
종료 코드: 0 · 2 설정/입력 오류.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parents[1])
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from lib.bins import bin_of  # noqa: E402
from lib.config import ConfigError, LengthBin, PlannerCfg, load_config  # noqa: E402
from lib.text import count_syllables  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_SENTENCES = PROJECT / "src" / "scripts" / "data" / "trial_sentences.txt"   # 추적되는 사본(src/temp 는 gitignore)
TRIAL_TYPE = "trial"
MAX_TRIES = 40
TRIAL_TIME_RATIO = (0.10, 0.20, 0.30, 0.25, 0.15)   # 시험 코퍼스의 구간별 시간 비율(구간 순서대로). planner 는 이 값을 모른다(R14 철회: config 의 ratio 는 삭제됨)


def bin_line_weights(bins: tuple[LengthBin, ...]) -> list[float]:
    """구간별 **줄 수** 비중 ∝ 시간 비율 ÷ 구간 중앙 길이(할당량이 시간 기준이라 짧은 구간에 줄이 더 필요하다)."""
    if len(bins) != len(TRIAL_TIME_RATIO):
        raise ConfigError("planner.length_bins", f"시험 코퍼스 비율 {len(TRIAL_TIME_RATIO)}개와 구간 {len(bins)}개가 다르다")
    w = [r / max((b.lo_sec + b.hi_sec) / 2.0, 0.5) for r, b in zip(TRIAL_TIME_RATIO, bins, strict=True)]
    s = sum(w)
    return [x / s for x in w]


def build_line(rng: random.Random, pool: list[tuple[str, int]], b: LengthBin, pcfg: PlannerCfg) -> str | None:
    """구간 b 에 속하는 텍스트 1줄(문장들을 이어 붙임). 못 맞추면 None."""
    rate = pcfg.speaking_rate_syl_per_sec
    lo, hi = b.lo_sec * rate, b.hi_sec * rate
    target = rng.uniform(lo + 0.05 * (hi - lo), hi - 0.05 * (hi - lo))
    parts: list[str] = []
    total = 0
    for _ in range(MAX_TRIES):
        fits = [(t, n) for t, n in pool if total + n < hi - 1]
        if not fits:
            break
        t, n = rng.choice(fits)
        parts.append(t)
        total += n
        if total >= target:
            break
    if not parts:
        return None
    text = " ".join(parts)
    try:
        est = count_syllables(text, pcfg.other_char_weight) / rate
    except ValueError:
        return None
    return text if bin_of(est, pcfg.length_bins) == b.id else None


def make_lines(sentences: list[str], pcfg: PlannerCfg, n_lines: int, seed: int) -> list[dict]:
    """n_lines 줄 이하의 {"text_id","text","type"} 목록(구간 배정이 안 맞은 줄은 빠져 조금 모자랄 수 있다)."""
    rng = random.Random(seed)
    pool = [(s, count_syllables(s, pcfg.other_char_weight)) for s in sentences]
    bins = tuple(pcfg.length_bins)
    weights = bin_line_weights(bins)
    out: list[dict] = []
    for i in range(n_lines):
        b = rng.choices(bins, weights)[0]
        text = None
        for _ in range(MAX_TRIES):
            text = build_line(rng, pool, b, pcfg)
            if text is not None:
                break
        if text is not None:
            out.append({"text_id": f"trial-{i:06d}", "text": text, "type": TRIAL_TYPE})
    return out


def main(argv: list[str] | None = None) -> int:
    """생성·저장 후 구간별 줄 수를 JSON 으로 출력."""
    ap = argparse.ArgumentParser(prog="make_trial_texts", description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--lines", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=20261001)
    ap.add_argument("--sentences", default=str(DEFAULT_SENTENCES))
    ap.add_argument("--config", default=str(PROJECT / "config.yaml"))
    args = ap.parse_args(argv)
    try:
        pcfg = load_config(args.config, env_path=None).planner
        sentences = [ln.strip() for ln in Path(args.sentences).read_text(encoding="utf-8").splitlines() if ln.strip()]
    except (ConfigError, OSError) as e:
        print(f"입력 오류: {e}", file=sys.stderr)
        return 2
    if not sentences or args.lines < 1:
        print("입력 오류: 문장 없음 또는 --lines < 1", file=sys.stderr)
        return 2
    rows = make_lines(sentences, pcfg, args.lines, args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    per_bin: dict[int, int] = {b.id: 0 for b in pcfg.length_bins}
    for r in rows:
        per_bin[bin_of(count_syllables(r["text"], pcfg.other_char_weight) / pcfg.speaking_rate_syl_per_sec,
                       pcfg.length_bins)] += 1
    print(json.dumps({"out": str(out), "lines": len(rows), "per_bin": per_bin, "trial_only": True}, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
