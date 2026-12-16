"""DPM(독파모, Upstage 제공) 텍스트 정제 — 문장 정제 · 읽는 말(TN) · 길이 묶기 · 소스 전체 중복 제거.

  python -m scripts.clean_dpm_text run --out /data/synth_speech/texts [--sources all] [--jobs 48]
  python -m scripts.clean_dpm_text mine-dict --out src/lib/text_clean/data/en_translit_mined.tsv --arrow <파일> --max-docs 20000

출력: <out>/<source_id>/part-NNNNN.jsonl(10만 줄) + part-NNNNN.stats.json + stats.json + review_sample.json.
중간 산출물은 <out>/_work/ 에 쌓이고(재실행 시 건너뜀), `--clean-work` 로 성공 뒤 지운다.

전체 실행(cpu-node 예시. 이미지: docker build -f docker/Dockerfile.textclean -t synth-speech-textclean:0.1 .):

  docker run --rm --user $(id -u):$(id -g) \\
    -v <repo>:/app:ro \\
    -v /data/text:/data/text:ro \\
    -v /data/synth_speech/texts:/data/synth_speech/texts \\
    synth-speech-textclean:0.1 \\
    python -m scripts.clean_dpm_text run --out /data/synth_speech/texts --sources all --jobs 48 --clean-work

소스 순서가 중복 제거 우선순위다(앞 소스가 같은 문장을 먼저 차지). 소스를 나눠 돌리면 소스 사이 중복은 걸러지지 않는다 —
6개를 한 번에(--sources all) 돌릴 것. 설정이 바뀌면 _work 의 지문이 달라 거부된다(--force 로 비움).
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
import typing

from lib.text_clean.config import CleanConfig
from lib.text_clean.inputs import DPM_ROOT, SOURCES
from lib.text_clean.runner import RunOptions, run

log = logging.getLogger("clean_dpm_text")
_CFG_HELP = {
    "seed": "묶음 목표 길이를 뽑는 난수 시드", "syl_per_sec": "est_sec = pron 음절 수 / 이 값", "min_sec": "묶음 최소 초", "max_sec": "묶음 최대 초(문장이 넘으면 쉼표 분할)",
    "title_max_chars": "끝맺음 없는 독립 줄이 이 글자 수 이하면 섹션 제목", "bracket_max_span": "괄호 내용 최대 길이(넘으면 짝 없는 괄호로 봄)",
    "min_hangul_ratio": "한글/(한글+영문자) 하한", "min_hangul_chars": "문장 안 한글 음절 최소", "repeat_char_run": "같은 글자 연속 한도", "repeat_word_run": "같은 단어 연속 한도",
    "repeat_uniq_ratio": "단어 다양성 하한(단어 8개 이상일 때)", "max_sentence_chars": "이 글자 수를 넘는 문장은 TN 전에 too_long 제외", "long_digit_run": "이 자릿수 이상 쉼표 없는 숫자열은 제외", "mt_flag_threshold": "번역투 의심 점수 기준",
    "mt_exclude": "번역투 의심 문장을 제외(1차 기본은 지표만)", "include_rejected": "71895 rejected_answer 포함", "include_think": "71896 <think> 블록 포함",
    "shard_lines": "part 한 파일 줄 수", "review_bundles": "review_sample 묶음 수", "review_per_rule": "review_sample 규칙별 제외 문장 수", "unk_top": "미등재 영어 상위 단어 수",
}


def _add_cfg_args(ap: argparse.ArgumentParser) -> None:
    """CleanConfig 의 모든 필드를 --kebab-case 옵션으로 연다."""
    hints = typing.get_type_hints(CleanConfig)
    g = ap.add_argument_group("정제 상수(전부 CleanConfig 기본값을 덮어쓴다)")
    for f in dataclasses.fields(CleanConfig):
        flag = "--" + f.name.replace("_", "-")
        t = hints[f.name]
        if t is bool:
            g.add_argument(flag, dest=f.name, action=argparse.BooleanOptionalAction, default=None, help=f"{_CFG_HELP.get(f.name, '')} (기본 {f.default})")
        else:
            g.add_argument(flag, dest=f.name, type=t, default=None, help=f"{_CFG_HELP.get(f.name, '')} (기본 {f.default})")


def _cfg_from(args: argparse.Namespace) -> CleanConfig:
    kw = {f.name: getattr(args, f.name) for f in dataclasses.fields(CleanConfig) if getattr(args, f.name, None) is not None}
    return CleanConfig(**kw)


def main(argv: list[str] | None = None) -> int:
    """CLI. 종료 코드 0 성공 · 2 인자/입력 오류 · 1 실행 중 오류."""
    ap = argparse.ArgumentParser(prog="clean_dpm_text", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="정제 실행(hash → dedup → emit → merge)", formatter_class=argparse.RawDescriptionHelpFormatter)
    r.add_argument("--out", required=True, help="출력 루트(<out>/<source_id>/part-*.jsonl)")
    r.add_argument("--root", default=DPM_ROOT, help="upstage 데이터 루트")
    r.add_argument("--sources", default="all", help="쉼표 구분 source_id 또는 all. 가능: " + ", ".join(SOURCES))
    r.add_argument("--jobs", type=int, default=1, help="입력 파일 단위 병렬 프로세스 수")
    r.add_argument("--dict", action="append", dest="dict_files", help="사전 TSV(여러 번 가능, 기본 data/ 의 seed 만 — 채굴 사전은 4R 결정으로 기본에서 뺐다)")
    r.add_argument("--limit-arrow", type=int, default=None, help="[시험] Arrow 파일마다 앞 N 행만")
    r.add_argument("--limit-json", type=int, default=None, help="[시험] JSON 파일마다 앞 N 레코드만")
    r.add_argument("--max-files", type=int, default=None, help="[시험] 소스마다 앞 N 파일만")
    r.add_argument("--phase", action="append", choices=["hash", "dedup", "emit", "merge"], help="일부 단계만(기본 전부)")
    r.add_argument("--force", action="store_true", help="_work 의 중간 산출물을 비우고 처음부터")
    r.add_argument("--clean-work", action="store_true", help="성공 뒤 _work/{hash,keep,emit,ids} 삭제")
    _add_cfg_args(r)
    m = sub.add_parser("mine-dict", help="코퍼스의 「한글(English)」 병기에서 음차 사전 후보를 채굴해 TSV 로 쓴다")
    m.add_argument("--out", required=True)
    m.add_argument("--arrow", action="append", required=True, help="Arrow 파일(여러 번 가능)")
    m.add_argument("--max-docs", type=int, default=20000, help="파일마다 앞 N 문서")
    m.add_argument("--jobs", type=int, default=1, help="파일 단위 병렬 프로세스 수")
    m.add_argument("--min-count", type=int, default=3)
    m.add_argument("--min-share", type=float, default=0.6, help="한 영어 단어의 병기 중 이 한글 표기의 비율 하한")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.cmd == "mine-dict":
        from lib.text_clean.mine import mine_from_arrow
        n = mine_from_arrow(args.arrow, args.out, args.max_docs, args.min_count, args.min_share, args.jobs)
        print(f"사전 후보 {n}개 → {args.out}")
        return 0
    sources = list(SOURCES) if args.sources == "all" else [s.strip() for s in args.sources.split(",") if s.strip()]
    bad = [s for s in sources if s not in SOURCES]
    if bad:
        log.error("알 수 없는 소스: %s", bad)
        return 2
    opts = RunOptions(root=args.root, sources=sources, out_dir=args.out, cfg=_cfg_from(args), jobs=args.jobs, dict_files=args.dict_files,
                      limit_arrow=args.limit_arrow, limit_json=args.limit_json, max_files=args.max_files,
                      phases=tuple(args.phase) if args.phase else ("hash", "dedup", "emit", "merge"), force=args.force, clean_work=args.clean_work)
    try:
        s = run(opts, log=lambda m: log.info(m))
    except (FileNotFoundError, KeyError) as e:
        log.error("입력 오류: %s", e)
        return 2
    except RuntimeError as e:
        log.error("%s", e)
        return 1
    print(f"완료: {s.get('reports', {})}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
