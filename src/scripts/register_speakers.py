'화자 ref 셋 등록 (LLD §13, R15 출처 무관 스키마).'

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import soundfile as sf

from lib import repo
from lib.config import load_config, load_db_creds
from lib.db import Db
from lib.errors import ConfigError, DBUnavailable
from lib.storage import SPEAKER_ID_RE
from lib.tts.base import SpeakerRef

log = logging.getLogger("register_speakers")

ALIASES = {
    "speaker_id": ("ref_speaker_id", "speaker_id"),
    "ref_audio": ("ref_audio", "ref_audio_path"),
    "audio_rel": ("audio",),
    "ref_text": ("ref_text", "text"),
    "duration": ("ref_duration_sec", "duration_sec", "duration", "dur"),
}


def _pick(obj: dict, key: str) -> Any:
    for k in ALIASES[key]:
        if obj.get(k) not in (None, ""):
            return obj[k]
    return None


def parse_prefix_map(items: list[str]) -> list[tuple[str, str]]:
    """["/app=/host/path", …] → [(src, dst)]. Raises: ValueError(= 없음·빈 쪽)."""
    out = []
    for it in items:
        src, sep, dst = it.partition("=")
        if not sep or not src.strip() or not dst.strip():
            raise ValueError(f"--path-prefix-map 은 SRC=DST 형식이다: {it!r}")
        out.append((src.rstrip("/") or "/", dst.rstrip("/") or "/"))
    return out


def apply_prefix_map(path: str, maps: list[tuple[str, str]]) -> str:
    """경로 구성요소 경계에서 처음 맞는 접두를 바꾼다(`/app` 은 `/application` 에 걸리지 않는다). 없으면 그대로."""
    for src, dst in maps:
        if path == src:
            return dst
        if path.startswith(src.rstrip("/") + "/"):
            return dst.rstrip("/") + path[len(src.rstrip("/")):]
    return path


def audio_candidates(obj: dict, base_dir: str | None, maps: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """[(via, 경로)] — 시험 순서대로, 중복 제거. via ∈ prefix_map | as_is | audio_rel."""
    cands: list[tuple[str, str]] = []
    raw = _pick(obj, "ref_audio")
    if isinstance(raw, str):
        mapped = apply_prefix_map(raw, maps)
        if mapped != raw:
            cands.append(("prefix_map", mapped))
    rel = _pick(obj, "audio_rel")
    if isinstance(rel, str):
        p = rel if os.path.isabs(rel) or base_dir is None else os.path.join(base_dir, rel)
        cands.append(("audio_rel", apply_prefix_map(p, maps)))
    if isinstance(raw, str):
        cands.append(("as_is", raw))
    seen: set[str] = set()
    out = []
    for via, p in cands:
        p = os.path.abspath(p) if os.path.isabs(p) else p   # 호스트 절대경로로 정규화(심볼릭 링크는 풀지 않는다)
        if p not in seen:
            seen.add(p)
            out.append((via, p))
    return out


MAPPED_KEYS = frozenset({"ref_speaker_id", "speaker_id", "ref_audio", "ref_audio_path", "audio", "ref_text", "text",
                         "ref_duration_sec", "duration_sec", "duration", "dur", "platform", "gender_est", "phone_like",
                         "source_ref", "batch"})


def _s(v: Any, n: int) -> str | None:
    return None if v in (None, "") else str(v)[:n]


def extract_info(obj: dict) -> repo.SpeakerInfo:
    """refs.jsonl 한 줄 → 전용 열 값 + 나머지(meta)."""
    sc = obj.get("scores") if isinstance(obj.get("scores"), dict) else {}
    ovrl = sc.get("ovrl")
    pl = obj.get("phone_like")
    return repo.SpeakerInfo(
        platform=_s(obj.get("platform"), 32), gender_est=_s(obj.get("gender_est"), 8),
        phone_like=pl if isinstance(pl, bool) else None,
        dnsmos_ovrl=float(ovrl) if isinstance(ovrl, int | float) and not isinstance(ovrl, bool) else None,
        source_ref=obj.get("source_ref") if isinstance(obj.get("source_ref"), dict) else None,
        select_batch=_s(obj.get("batch"), 64),
        meta={k: v for k, v in obj.items() if k not in MAPPED_KEYS} or None,
    )


def read_audio(path: str) -> repo.SpeakerAudio:
    """음성 파일 바이트 + sha256, soundfile 로 디코딩해 형식·표본률 확인. Raises: ValueError(읽기·디코딩 실패)."""
    try:
        data = Path(path).read_bytes()
    except OSError as e:
        raise ValueError(f"읽기 실패 {path}: {e}") from e
    try:
        i = sf.info(io.BytesIO(data))
    except Exception as e:  # noqa: BLE001 - soundfile 은 여러 예외형을 낸다
        raise ValueError(f"디코딩 실패 {path}: {e}") from e
    return repo.make_speaker_audio(data, i.format.lower(), int(i.samplerate))


def read_allow_in_use(ids: list[str] | None, file: str | None) -> list[str]:
    """--allow-in-use 의 id 와 --allow-in-use-file 의 id 를 합쳐(중복 제거·순서 유지) 돌려준다. 아무것도 안 준 경우는 빈 목록.

    파일은 한 줄 1명, `#` 뒤는 주석, 빈 줄 무시. Raises: ValueError(id 형식 위반 — 와일드카드 포함 · 파일 읽기 실패 · 주었는데 비었다).
    """
    raw: list[str] = list(ids or [])
    if file is not None:
        try:
            text = Path(file).read_text(encoding="utf-8")
        except OSError as e:
            raise ValueError(f"--allow-in-use-file 읽기 실패 {file}: {e}") from e
        raw += [t for t in (ln.split("#", 1)[0].strip() for ln in text.splitlines()) if t]
    if (ids is not None or file is not None) and not raw:
        raise ValueError("--allow-in-use 목록이 비었다(교체를 허용할 화자 id 를 명시한다)")
    bad = [x for x in raw if not SPEAKER_ID_RE.match(x)]
    if bad:
        raise ValueError(f"--allow-in-use 는 화자 id 만 받는다(와일드카드·전체 허용 없음): {bad[:5]}")
    return list(dict.fromkeys(raw))


def has_ref_text(text: Any) -> bool:
    """ref_text 로 쓸 수 있는 값인가 — 문자열이고 공백만이 아니다(값은 그대로 저장한다 — 앞뒤 공백을 지우지 않는다, 길이 상한 없음).

    등록(`parse_ref` — prompt_mode=icl 일 때)과 참조 문장 고치기(`scripts.set_ref_text` — 항상)가 같은 규칙을 쓴다."""
    return isinstance(text, str) and bool(text.strip())


def parse_ref(obj: dict, prompt_mode: str, check_audio: bool = True, base_dir: str | None = None,
              maps: list[tuple[str, str]] | None = None) -> tuple[SpeakerRef, float | None, str]:
    """refs.jsonl 한 줄 → (SpeakerRef, duration, via). Raises: ValueError(사유 — JSON 객체가 아닌 줄 포함)."""
    if not isinstance(obj, dict):
        raise ValueError(f"JSON 객체가 아니다({type(obj).__name__})")
    sid = _pick(obj, "speaker_id")
    text = _pick(obj, "ref_text")
    dur = _pick(obj, "duration")
    if not isinstance(sid, str) or not SPEAKER_ID_RE.match(sid):
        raise ValueError(f"speaker_id 형식 위반: {sid!r}")
    cands = audio_candidates(obj, base_dir, maps or [])
    if not cands:
        raise ValueError(f"{sid}: ref_audio 없음(ref_audio·audio 모두 비었다)")
    if check_audio:
        hit = next(((v, p) for v, p in cands if Path(p).is_file()), None)
        if hit is None:
            raise ValueError(f"{sid}: ref_audio 파일 없음 — 시험한 경로 {[p for _, p in cands]}")
    else:
        hit = cands[0]
    via, audio = hit
    if prompt_mode == "icl" and not has_ref_text(text):
        raise ValueError(f"{sid}: prompt_mode=icl 인데 ref_text 없음")
    return (SpeakerRef(sid, audio, text if isinstance(text, str) else None),
            (float(dur) if dur is not None else None), via)


def main(argv: list[str] | None = None) -> int:
    """등록 실행. 종료 코드 0 · 1(거부 행 있음) · 2 설정 오류 · 3 DB 불가."""
    ap = argparse.ArgumentParser(prog="register_speakers")
    ap.add_argument("--config", required=True)
    ap.add_argument("--env-file", default=".env")
    ap.add_argument("--file", required=True)
    ap.add_argument("--infra", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-check-audio", action="store_true")
    ap.add_argument("--path-prefix-map", action="append", default=[], metavar="SRC=DST",
                    help="ref_audio 의 접두 SRC 를 호스트 경로 DST 로 바꿔 시험(예: /app=<프로젝트 절대경로>). 여러 번 가능")
    ap.add_argument("--limit", type=int, default=None, help="앞에서 N 명만 등록(시험용 — 화자 일부로 스모크)")
    ap.add_argument("--replace", action="store_true",
                    help="이미 있는 화자의 음성이 sha256 이 다를 때 교체(기본은 거부). 점유·합성된 배치가 있으면 그래도 거부")
    ap.add_argument("--allow-in-use", nargs="+", default=None, metavar="SPEAKER_ID",
                    help="--replace 와 함께만. 여기 적은 화자 id 에 한해 합성 기록이 있어도(in_use) 교체한다 — 같은 화자 녹음에서 자른 참조로 "
                         "바꿀 때. 점유 중 배치(synth_running·qc_running)가 있으면 그래도 거부(busy). 와일드카드·전체 허용 없음")
    ap.add_argument("--allow-in-use-file", default=None, metavar="FILE",
                    help="--allow-in-use 와 같다 — 화자 id 목록 파일(한 줄 1명, # 주석)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        cfg = load_config(args.config, env_path=args.env_file)
        maps = parse_prefix_map(args.path_prefix_map)
        allow = read_allow_in_use(args.allow_in_use, args.allow_in_use_file)
        if allow and not args.replace:
            raise ValueError("--allow-in-use 는 --replace 와 함께만 쓸 수 있다")
    except (ConfigError, ValueError) as e:
        log.error("설정 오류: %s", e)
        return 2
    allow_set = frozenset(allow)
    if args.no_check_audio and not args.dry_run:
        log.error("설정 오류: --no-check-audio 는 --dry-run 에서만 쓸 수 있다(DB 에는 실제 음성 바이트가 필요하다)")
        return 2
    infra = args.infra or cfg.infra.infra_id
    counts = {"inserted": 0, "exists": 0, "replaced": 0, "conflict": 0, "mismatch": 0, "in_use": 0, "rejected": 0,
              "would_insert": 0, "replaced_in_use": 0, "busy": 0, "missing": 0}
    sha_changes: list[dict[str, str | None]] = []
    rejects: list[str] = []
    refs: list[tuple[SpeakerRef, float | None, repo.SpeakerInfo]] = []
    via_counts: Counter[str] = Counter()
    base_dir = os.path.dirname(os.path.abspath(args.file))
    for i, line in enumerate(Path(args.file).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        if args.limit is not None and len(refs) >= args.limit:
            break
        try:
            obj = json.loads(line)
            ref, dur, via = parse_ref(obj, cfg.tts.prompt_mode, not args.no_check_audio, base_dir, maps)
            refs.append((ref, dur, extract_info(obj)))
            via_counts[via] += 1
        except (ValueError, TypeError, json.JSONDecodeError) as e:
            counts["rejected"] += 1
            rejects.append(f"line {i}: {e}")
    if allow_set:
        absent = sorted(allow_set - {r.speaker_id for r, _, _ in refs})
        if absent:
            log.error("설정 오류: --allow-in-use 화자가 이번 refs.jsonl 에 없다(오타·누락 방지 — 아무것도 쓰지 않았다): %s", absent[:20])
            return 2
    db = None
    if not args.dry_run:
        try:
            db = Db(load_db_creds(cfg.db.env_prefix), cfg.db.pool_size, cfg.db.retry_max_sec)
        except ConfigError as e:
            log.error("설정 오류: %s", e)
            return 2
        if allow_set:   # 교체 전용 — DB 에 없는 화자가 하나라도 있으면 아무것도 쓰기 전에 중단
            marks = ",".join(["%s"] * len(allow_set))
            try:
                have = {str(x["speaker_id"]) for x in db.call_with_retry(lambda cur: (cur.execute(
                    f"SELECT speaker_id FROM speakers WHERE infra_id=%s AND speaker_id IN ({marks})",
                    (infra, *sorted(allow_set))), cur.fetchall())[1])}
            except DBUnavailable as e:
                db.close()
                log.error("DB 불가: %s", e)
                return 3
            if allow_set - have:
                db.close()
                log.error("설정 오류: --allow-in-use 화자가 이 인프라(%s)의 DB 에 없다(교체 전용 — 아무것도 쓰지 않았다): %s",
                          infra, sorted(allow_set - have)[:20])
                return 2
    total_bytes = max_bytes = 0
    try:
        for ref, dur, info in refs:
            if args.no_check_audio:      # dry-run 전용: 바이트를 읽지 않고 경로만 센다
                counts["would_insert"] += 1
                continue
            try:
                audio = read_audio(ref.ref_audio_path or "")
            except ValueError as e:
                counts["rejected"] += 1
                rejects.append(f"{ref.speaker_id}: {e}")
                continue
            total_bytes += len(audio.data)
            max_bytes = max(max_bytes, len(audio.data))
            if db is None:
                counts["would_insert"] += 1
                continue
            r, old_sha = repo.register_speaker_detail(db, infra, ref, cfg.planner.length_bins, dur, audio, info, args.replace,
                                                      ref.speaker_id in allow_set)
            counts[r] += 1
            if r == "replaced_in_use":
                sha_changes.append({"speaker_id": ref.speaker_id, "before": old_sha, "after": audio.sha256})
                log.warning("allow_in_use 교체: %s sha256 %s → %s (합성 기록은 그대로)", ref.speaker_id, old_sha, audio.sha256)
            if r in ("conflict", "mismatch", "in_use", "busy", "missing"):
                rejects.append(f"{ref.speaker_id}: " + {
                    "conflict": "다른 인프라에 이미 등록(화자 전속)",
                    "mismatch": "이미 등록된 음성과 sha256 이 다르다(교체는 --replace)",
                    "in_use": "이미 점유·합성된 배치가 있어 음성을 교체할 수 없다(합성음은 두고 바꿀 화자는 --allow-in-use)",
                    "busy": "점유 중 배치(synth_running·qc_running)가 있어 교체하지 않았다(끝난 뒤 다시)",
                    "missing": "DB 에 없는 화자(--allow-in-use 는 교체 전용)"}[r])
    except DBUnavailable as e:
        log.error("DB 불가: %s (등록 %d건 후 중단 — 재실행하면 이어서 exists 로 건너뛴다)", e, counts["inserted"])
        return 3
    finally:
        if db is not None:
            db.close()
    for r in rejects[:50]:
        log.warning("거부: %s", r)
    audit = {"allow_in_use_requested": sorted(allow_set),
             "replaced_in_use_ids": [c["speaker_id"] for c in sha_changes],
             "sha256_changes": sha_changes} if args.replace else {}
    print(json.dumps({"infra_id": infra, "dry_run": args.dry_run, **counts, **audit, "via": dict(via_counts),
                      "total_bytes": total_bytes, "max_bytes": max_bytes,
                      "sample_path": refs[0][0].ref_audio_path if refs else None}, ensure_ascii=False))
    return 1 if any(counts[k] for k in ("rejected", "conflict", "mismatch", "in_use", "busy", "missing")) else 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
