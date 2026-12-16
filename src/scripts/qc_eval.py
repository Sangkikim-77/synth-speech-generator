'합성음 품질 평가'

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymysql

_SRC = str(Path(__file__).resolve().parents[1])
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from lib import qc_repo, qc_sampler  # noqa: E402
from lib.config import load_config, load_db_creds  # noqa: E402
from lib.db import Db  # noqa: E402
from lib.errors import ConfigError, DBUnavailable  # noqa: E402
from lib.qc_asr import AsrJob, load_adapter, parse_options  # noqa: E402
from lib.qc_metrics import METRICS_VERSION, THRESHOLD_VERSION, THRESHOLDS, make_all_refs, measure, syl  # noqa: E402
from lib.qc_sampler import PlanItem, SpeakerPlan  # noqa: E402
from scripts.retry_failed import ER_NO_SUCH_TABLE, EXIT_CONFIG, EXIT_DB, EXIT_OK, EXIT_SCHEMA, cli_user  # noqa: E402

log = logging.getLogger("qc_eval")
EXIT_RUN_FAILED = 5
STORE_MODES = ("none", "flagged", "all")
FLAG_COLS = ("bad_flag", "leak_flag", "tail_flag", "repeat_flag", "collapse_flag", "empty_flag")
DEFAULT_KIND = {"base": "weekly", "risk": "risk", "confirm": "confirm"}
DRY_RUN_LISTED = 50       # --dry-run 출력에 나열하는 화자 수(나머지는 합계로)
OVERLAP_ENV = "QC_OVERLAP"   # `--overlap` 의 환경변수 판(비었거나 0·1)
EXIT_TERM = 143           # `--overlap` 중 SIGTERM(128 + 15 — 셸이 신호로 죽은 프로세스에 주는 값과 같다)


# ---------------------------------------------------------------- 연결


def open_dbs(args: argparse.Namespace) -> tuple[Db, Db]:
    """(읽기 전용 Db, 쓰기 Db). 접속 키가 없으면 ConfigError(폴백 없음)."""
    cfg = load_config(args.config, env_path=args.env_file)
    r = qc_repo.open_reader(load_db_creds(args.read_prefix), 2, cfg.db.retry_max_sec)
    w = Db(load_db_creds(args.write_prefix), 2, cfg.db.retry_max_sec)
    args.cfg = cfg
    return r, w


# ---------------------------------------------------------------- plan


def plan_file(out_dir: Path, run_id: int) -> Path:
    """`<out_dir>/<run_id>/plan.jsonl`."""
    return out_dir / str(run_id) / "plan.jsonl"


def write_plan(path: Path, plans: Sequence[SpeakerPlan]) -> tuple[int, str]:
    """계획을 JSONL 로 원자적으로 쓴다(임시 파일 → rename). 반환 (줄 수, sha256)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    h = hashlib.sha256()
    n = 0
    with tmp.open("w", encoding="utf-8") as f:
        for sp in plans:
            for it in sp.items:
                line = json.dumps(it.to_dict(), ensure_ascii=False, sort_keys=True) + "\n"
                f.write(line)
                h.update(line.encode("utf-8"))
                n += 1
    tmp.replace(path)
    return n, h.hexdigest()


def read_plan(path: Path) -> tuple[list[PlanItem], str]:
    """plan.jsonl → (PlanItem 목록, sha256). Raises: FileNotFoundError."""
    h = hashlib.sha256()
    items: list[PlanItem] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            h.update(line.encode("utf-8"))
            if line.strip():
                items.append(PlanItem(**json.loads(line)))
    return items, h.hexdigest()


def pick_speakers(args: argparse.Namespace, rdb: Db, wdb: Db) -> list[str]:
    """계획 대상 화자 목록(명단 → 순서 → 상한)."""
    if args.arm == "risk":
        ids: list[str] = []
        if args.risk_speakers_file:
            ids += qc_sampler.read_id_list(args.risk_speakers_file)
        if args.risk_from_run:
            ids += qc_repo.suspect_speakers(wdb, args.risk_from_run)
        ids = list(dict.fromkeys(ids))
        if not ids:
            raise ConfigError("--arm risk", "위험 화자 명단이 비었다 — --risk-speakers-file 또는 의심 화자가 있는 --risk-from-run 이 필요하다")
        known = set(qc_sampler.list_speakers(rdb))
        unknown = [s for s in ids if s not in known]
        if unknown:
            raise ConfigError("--risk-speakers-file", f"등록·활성이 아닌 화자 {unknown[:5]}{' …' if len(unknown) > 5 else ''}")
        return ids if not args.limit_speakers else ids[:args.limit_speakers]
    explicit = list(args.speaker or [])
    if args.speakers_file:
        explicit += qc_sampler.read_id_list(args.speakers_file)
    ids = list(dict.fromkeys(explicit)) or qc_sampler.list_speakers(rdb, args.cfg.infra.infra_id)
    if args.order == "stale":
        last = qc_repo.last_measured_by_speaker(wdb, args.eval_version)
        ids.sort(key=lambda s: (last.get(s) is not None, last.get(s) or 0, s))
    else:
        ids.sort()
    return ids[:args.limit_speakers] if args.limit_speakers else ids


def plan_sampled(args: argparse.Namespace, rdb: Db, wdb: Db) -> list[SpeakerPlan]:
    """기존 표집(화자 층화 기본·확인 암 / 위험 암 전수) — 화자 순서·상한·예산까지."""
    speakers = pick_speakers(args, rdb, wdb)
    exclude_on = not args.no_exclude_measured
    plans: list[SpeakerPlan] = []
    total = 0
    if args.arm == "risk" and args.risk_max_per_speaker is None and not args.risk_all:
        pops = {s: sum(b.n_ok for b in qc_sampler.speaker_batches(rdb, s)) for s in speakers}
        raise ConfigError("--risk-max-per-speaker", f"위험 암은 상한(--risk-max-per-speaker N) 또는 전수 확인(--risk-all)이 필요하다 — 화자별 성공 발화 수 {pops}"
                          f" (합계 {sum(pops.values())} 건 ≈ CPU {qc_sampler.eta_hours(sum(pops.values()))['cpu_hours']} 시간)")
    for sid in speakers:
        # 기본·확인 암은 기본·확인 암 기록만 제외한다(위험 암 전수가 KPI 표본 풀을 비우지 않게 — QE1-01). 위험 암은 어느 암이든 이미 잰 것을 건너뛴다(같은 소리를 두 번 받아쓰지 않는다).
        excl = qc_repo.measured_utts(wdb, args.eval_version, sid, None if args.arm == "risk" else qc_repo.BASE_ARMS) if exclude_on else set()
        if args.arm == "risk":
            sp = qc_sampler.draw_risk(rdb, sid, excl, args.risk_max_per_speaker)
        else:
            sp = qc_sampler.draw_base(rdb, sid, args.n_per_speaker, args.seed, excl)
        plans.append(sp)
        total += len(sp.items)
        if args.budget and total >= args.budget:
            break
    return plans


def plan_by_ids(args: argparse.Namespace, rdb: Db, wdb: Db) -> tuple[list[SpeakerPlan], dict[str, int]]:
    """`--utt-ids-file` 로 지정한 발화만 계획한다(v1.47 — 재시도로 새로 합성된 발화만 재검사). 대상 = utterances.status='synthesized' · 음원 파일이 storage_root 아래에 실재 · (기본) 같은 eval_version 으로 안 잰 것.
    건너뛴 건수는 종류별로 센다(요약에 남는다). 반환 (화자별 계획, 건수)."""
    ids: list[int] = args.utt_ids
    found = qc_sampler.fetch_utts_by_ids(rdb, ids)
    root = Path(args.cfg.infra.storage_root)
    keep: list[dict[str, Any]] = []
    stats = {"requested": len(ids), "missing": 0, "not_synthesized": 0, "no_audio": 0, "already_measured": 0}
    for u in ids:
        r = found.get(u)
        if r is None:
            stats["missing"] += 1
        elif r["status"] != "synthesized":
            stats["not_synthesized"] += 1
        elif (p := _safe_audio_path(root, r["filepath"])) is None or not p.is_file():
            stats["no_audio"] += 1
        else:
            keep.append(r)
    if keep and not args.no_exclude_measured:
        done = qc_repo.measured_among(wdb, args.eval_version, [int(r["utt_id"]) for r in keep])
        stats["already_measured"] = len(done)
        keep = [r for r in keep if int(r["utt_id"]) not in done]
    return qc_sampler.plan_from_rows(rdb, keep), stats


def resolve_plan_args(args: argparse.Namespace) -> None:
    """plan 인자 정리 — 표집 기본값(n-per-speaker 20 · seed 현재 시각 · order stale)은 여기서 채운다(「줬는가」를 가리려 파서 기본값은 None).
    `--utt-ids-file` 이면 파일을 읽어 `args.utt_ids` 에 두고, 다른 표집 옵션과 함께 줬거나 위험 암이거나 파일이 없음·비었음·잘못된 줄이면 ConfigError(exit 2)."""
    if not args.utt_ids_file:
        args.utt_ids = None
        args.n_per_speaker = 20 if args.n_per_speaker is None else args.n_per_speaker
        args.seed = int(time.time()) if args.seed is None else args.seed
        args.order = args.order or "stale"
        return
    given = [flag for flag, v in (("--speaker", args.speaker), ("--speakers-file", args.speakers_file), ("--n-per-speaker", args.n_per_speaker), ("--seed", args.seed),
                                 ("--limit-speakers", args.limit_speakers), ("--order", args.order), ("--budget", args.budget),
                                 ("--risk-speakers-file", args.risk_speakers_file), ("--risk-from-run", args.risk_from_run),
                                 ("--risk-max-per-speaker", args.risk_max_per_speaker)) if v is not None]   # 값 0 도 「준 것」이다(0 == False 라 `not in (None, False)` 로 거르면 샌다 — QEU-01)
    given += ["--risk-all"] if args.risk_all else []                                                    # 불리언 플래그만 참·거짓으로
    if given:
        raise ConfigError("--utt-ids-file", f"다른 표집 옵션과 함께 줄 수 없다(상호 배타): {' '.join(given)}")
    if args.arm == "risk":
        raise ConfigError("--utt-ids-file", "위험 암(--arm risk)과 함께 줄 수 없다 — 발화 지정은 --arm base(기본) 또는 confirm")
    try:
        args.utt_ids = qc_sampler.read_utt_ids(args.utt_ids_file)
    except OSError as e:
        raise ConfigError("--utt-ids-file", f"읽을 수 없다: {args.utt_ids_file} ({type(e).__name__})") from e
    if not args.utt_ids:
        raise ConfigError("--utt-ids-file", f"utt_id 가 하나도 없다(빈 파일·주석뿐): {args.utt_ids_file}")


def cmd_plan(args: argparse.Namespace, rdb: Db, wdb: Db) -> dict[str, Any]:
    """표본 설계 → plan.jsonl + qc_runs. dry-run 이면 세기만."""
    if not args.eval_version or len(args.eval_version) > 32:
        raise ConfigError("--eval-version", "1~32 자여야 한다")
    other = sorted(qc_repo.run_threshold_versions(wdb, args.eval_version) - {args.threshold_version})
    if other:
        raise ConfigError("--threshold-version", f"eval_version {args.eval_version!r} 에는 이미 임계판 {other} 라운드가 있다 — 판 {args.threshold_version} 은 새 eval_version 으로"
                          " (한 eval_version = 한 판: 비복원 제외·합쳐 보기가 다른 정의를 섞지 않게)")
    exclude_on = not args.no_exclude_measured
    id_stats: dict[str, int] | None = None
    if args.utt_ids_file:
        plans, id_stats = plan_by_ids(args, rdb, wdb)
    else:
        plans = plan_sampled(args, rdb, wdb)
    total = sum(len(p.items) for p in plans)
    summary = [{"speaker_id": p.speaker_id, "population": p.population, "pool": p.pool, "planned": len(p.items)} for p in plans]
    out: dict[str, Any] = {"arm": args.arm, "eval_version": args.eval_version, "threshold_version": args.threshold_version, "seed": args.seed,
                           "n_speakers": len(plans), "n_planned": total,
                           "n_speakers_empty": sum(1 for p in plans if not p.items), "eta": qc_sampler.eta_hours(total),
                           "speakers": summary[:DRY_RUN_LISTED], "speakers_truncated": max(0, len(summary) - DRY_RUN_LISTED)}
    if id_stats is not None:
        out["utt_ids"] = id_stats
    if args.dry_run:
        return {"dry_run": True, **out}
    if total == 0:
        raise ConfigError("plan", "뽑힌 발화가 0 건이다 — 화자·성공 발화·이미 잰 발화 제외를 확인할 것" + (f" (지정 발화 집계 {id_stats})" if id_stats is not None else ""))
    design = {"seed": args.seed, "n_per_speaker": args.n_per_speaker, "order": args.order, "exclude_measured": exclude_on,
              "risk_max_per_speaker": args.risk_max_per_speaker, "risk_all": bool(args.risk_all), "budget": args.budget,
              "risk_speakers_file": args.risk_speakers_file, "risk_from_run": args.risk_from_run, "n_speakers": len(plans),
              "metrics_version": METRICS_VERSION, "threshold_version": args.threshold_version}
    if id_stats is not None:   # 발화 지정 라운드 — 표집이 아니라 지정이므로 표집 키는 의미가 없다(대표성 주장 없음: KPI 비율은 base 무작위 라운드에서)
        design = {"utt_ids_file": args.utt_ids_file, "utt_ids": id_stats, "exclude_measured": exclude_on, "n_speakers": len(plans),
                  "metrics_version": METRICS_VERSION, "threshold_version": args.threshold_version}
    run_id = qc_repo.create_run(wdb, eval_version=args.eval_version, kind=args.kind or DEFAULT_KIND[args.arm], arm=args.arm, design=design,
                                n_planned=total, created_by=args.created_by or cli_user(), note=args.note)
    path = plan_file(Path(args.out_dir), run_id)
    n, sha = write_plan(path, plans)
    qc_repo.set_run_status(wdb, run_id, "planned", design_patch={"plan_path": str(path), "plan_sha256": sha, "plan_lines": n})
    tsv = path.with_name("speakers.tsv")
    tsv.write_text("speaker_id\tpopulation\tpool\tplanned\n" + "".join(f"{s['speaker_id']}\t{s['population']}\t{s['pool']}\t{s['planned']}\n" for s in summary),
                   encoding="utf-8")
    return {"dry_run": False, "run_id": run_id, "plan_path": str(path), "plan_sha256": sha, **out}


# ---------------------------------------------------------------- run


def _safe_audio_path(root: Path, rel: str | None) -> Path | None:
    """DB 의 상대 경로 → storage_root 아래 절대 경로. 비었거나 절대·`..` 이면 None(읽지 않는다)."""
    if not rel:
        return None
    p = Path(rel)
    if p.is_absolute() or ".." in p.parts:
        return None
    return root / p


def _asr_text_for(store: str, row: dict[str, Any], text: str) -> str | None:
    """--store-asr-text 정책에 따라 qc_samples.asr_text 에 넣을 값."""
    if store == "all" or (store == "flagged" and any(row.get(c) for c in FLAG_COLS)):
        return text
    return None


def load_qwen_head(options: dict[str, str]) -> Any:
    """`--qwen-head` 일 때만 부른다 — Qwen 앞머리 어댑터(`lib.qc_qwen_head.QwenHeadAdapter`)를 지연 import 로 만든다(끄면 그 모듈을 읽지도 않는다). Raises: ConfigError(옵션 형식)."""
    from lib import qc_qwen_head  # noqa: PLC0415 — 의도된 지연 import

    try:
        return qc_qwen_head.QwenHeadAdapter(**options)
    except TypeError as e:
        raise ConfigError("--qwen-option", f"QwenHeadAdapter 생성자에 맞지 않는 옵션: {e}") from e


def measure_chunk(chunk: Sequence[PlanItem], results: Sequence[Any], ref_syl: dict[str, str], all_refs: Sequence[tuple[str, str]],
                  store: str, th_version: int = THRESHOLD_VERSION, qwen: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """한 묶음의 받아쓰기 결과 → qc_samples 행(측정 플래그는 임계판 th_version). 결과 순서·키가 입력과 다르면 ValueError(어댑터 계약 위반 — 조용히 어긋나지 않는다).

    qwen(기본 None = 꺼짐): {str(utt_id): QwenResult} — 주면 Whisper 가 성공한 행에 `qwen_*` 열을 더한다(Whisper 열은 그대로). 성공한 행의 키가 없으면 ValueError.
    """
    if len(results) != len(chunk):
        raise ValueError(f"어댑터가 {len(chunk)} 건에 {len(results)} 건을 돌려줬다(계약: 순서·길이 보존)")
    rows: list[dict[str, Any]] = []
    for it, res in zip(chunk, results, strict=True):
        if res.key != str(it.utt_id):
            raise ValueError(f"어댑터 결과 키 {res.key!r} ≠ 요청 {it.utt_id} (계약: 순서 보존)")
        base = {"utt_id": it.utt_id, "speaker_id": it.speaker_id, "stratum": it.stratum, "weight": it.weight}
        if res.err:
            rows.append({**base, "read_error": res.err[:255]})
            continue
        m = measure(utt_id=it.utt_id, speaker_id=it.speaker_id, text=it.text, pron=it.pron, hyp=res.text, n_tok=res.n_tok,
                    ref_syl=ref_syl.get(it.speaker_id, ""), all_refs=all_refs, th_version=th_version)
        m.pop("lead_syl", None)
        m["asr_text"] = _asr_text_for(store, m, res.text)
        if qwen is not None:
            from lib.qc_qwen_head import qwen_columns  # noqa: PLC0415 — 꺼져 있으면 읽지 않는다
            qr = qwen.get(str(it.utt_id))
            if qr is None:
                raise ValueError(f"Qwen 결과에 utt_id {it.utt_id} 가 없다(어댑터가 Whisper 성공 건 전부에 답해야 한다)")
            m.update(qwen_columns(utt_id=it.utt_id, speaker_id=it.speaker_id, text=it.text, pron=it.pron, res=qr, ref_syl=ref_syl.get(it.speaker_id, ""),
                                  all_refs=all_refs, th_version=th_version))
        rows.append({**base, **m})
    return rows


def cmd_run(args: argparse.Namespace, rdb: Db, wdb: Db) -> dict[str, Any]:
    """plan.jsonl 의 미측정 발화를 받아쓰기·측정해 qc_samples 에 쌓는다."""
    overlap = overlap_enabled(args)
    run = qc_repo.get_run(wdb, args.run_id)
    if run is None:
        raise ConfigError("--run-id", f"라운드 {args.run_id} 가 없다")
    design = run["design"]
    path = Path(design.get("plan_path") or plan_file(Path(args.out_dir), args.run_id))
    try:
        items, sha = read_plan(path)
    except FileNotFoundError as e:
        raise ConfigError("plan", f"계획 파일이 없다: {path}") from e
    if design.get("plan_sha256") and design["plan_sha256"] != sha:
        raise ConfigError("plan", f"계획 파일이 바뀌었다(sha256 불일치): {path}")
    th = run_threshold_version(run)
    adapter = load_adapter(args.asr_adapter, parse_options(args.asr_option))
    info = adapter.info()
    ident = json.loads(json.dumps(adapter.identity(), default=str))   # DB(JSON)에 들어갔다 나온 모양과 같게
    prev = design.get("adapter_identity")
    if prev is not None and prev != ident:
        diff = sorted(k for k in set(prev) | set(ident) if prev.get(k) != ident.get(k))
        raise ConfigError("--asr-adapter", f"이 라운드는 다른 측정기({prev.get('name')}@{prev.get('version')})로 시작했다 — 이름·판·옵션이 다르면 잇지 않는다(다른 항목: {diff}). 새 라운드로")
    done = qc_repo.measured_in_run(wdb, args.run_id)
    qwen, qinfo, qident = prepare_qwen(args, design, done, wdb)
    qpinned = design.get("qwen_head") is not None
    todo = [it for it in items if it.utt_id not in done]
    if args.max_utts:
        todo = todo[:args.max_utts]
    root = Path(args.storage_root or args.cfg.infra.storage_root)
    ref_texts = qc_sampler.load_ref_texts(rdb)
    ref_syl = {s: syl(t or "") for s, t in ref_texts.items()}
    all_refs = make_all_refs(ref_texts)
    qc_repo.set_run_status(wdb, args.run_id, "running", design_patch={"store_asr_text": args.store_asr_text})
    pinned = prev is not None   # 측정기(identity — 이름·판·측정 의미 옵션)는 첫 측정이 실제로 쌓일 때 라운드에 못 박는다 — 아무것도 못 쌓은 어댑터가 라운드를 묶어 두지 않게
    t0 = time.time()
    n_now = 0
    try:
        if overlap and todo:   # (--overlap) 같은 chunk 일을 작업 프로세스와 나눠 한다 — 아래 직렬 고리는 할 일이 없다(todo 를 비운다)
            first_patch = {} if pinned else {"adapter": info, "adapter_identity": ident}
            if qwen is not None and not qpinned:
                first_patch["qwen_head"] = {"adapter": qinfo, "identity": qident}
            n_now = run_overlap(args, run["arm"], adapter, qwen, todo, root, ref_syl, all_refs, th, wdb, first_patch, t0)
            todo = []
        if todo:
            adapter.load()
            if qwen is not None:
                qwen.load()
        for chunk in qc_repo.chunked(todo, args.chunk_size):
            pre: list[dict[str, Any]] = []
            jobs: list[AsrJob] = []
            for it in chunk:
                p = _safe_audio_path(root, it.filepath)
                if p is None:
                    pre.append({"utt_id": it.utt_id, "speaker_id": it.speaker_id, "stratum": it.stratum, "weight": it.weight,
                                "read_error": "filepath 없음·절대경로·.. 포함"})
                else:
                    jobs.append(AsrJob(str(it.utt_id), p, it.duration_sec))
            by_id = {it.utt_id: it for it in chunk}
            results = adapter.transcribe(jobs) if jobs else []
            if qwen is None:
                rows = pre + measure_chunk([by_id[int(j.key)] for j in jobs], results, ref_syl, all_refs, args.store_asr_text, th)
                qc_repo.insert_samples(wdb, args.run_id, run["arm"], rows, th)
            else:   # --qwen-head: Whisper 가 성공한 건만 Qwen 앞머리를 받아쓴다(부가 열 — Whisper 열은 위와 같다)
                qjobs = [j for j, r in zip(jobs, results, strict=True) if not r.err]
                qres = {r.key: r for r in qwen.transcribe(qjobs)} if qjobs else {}
                rows = pre + measure_chunk([by_id[int(j.key)] for j in jobs], results, ref_syl, all_refs, args.store_asr_text, th, qwen=qres)
                qc_repo.insert_samples(wdb, args.run_id, run["arm"], rows, th, qwen=True)
            patch: dict[str, Any] = {}
            if not pinned:
                patch.update(adapter=info, adapter_identity=ident)
                pinned = True
            if qwen is not None and not qpinned:
                patch["qwen_head"] = {"adapter": qinfo, "identity": qident}
                qpinned = True
            if patch:
                qc_repo.set_run_status(wdb, args.run_id, "running", design_patch=patch)
            n_now += len(rows)
            log.info("run %d: %d/%d (%.1f utt/s)", args.run_id, n_now, len(todo), n_now / max(1e-9, time.time() - t0))
    except Exception as e:   # noqa: BLE001 — 라운드를 failed 로 남기고(재개 가능) 알린다
        qc_repo.set_run_status(wdb, args.run_id, "failed", error=f"{type(e).__name__}: {e}"[:2000])
        qc_repo.refresh_run_counts(wdb, args.run_id)
        log.error("받아쓰기 실행 실패: %s", e)
        raise RunFailed(str(e)) from e
    finally:
        adapter.close()
        if qwen is not None:
            qwen.close()
    counts = qc_repo.refresh_run_counts(wdb, args.run_id)
    remaining = len(items) - counts["n_measured"]
    roll_rows = 0
    if remaining <= 0:
        roll_rows = qc_repo.build_roll(wdb, args.run_id, th)
        qc_repo.set_run_status(wdb, args.run_id, "done")
    out = {"run_id": args.run_id, "measured_now": n_now, "n_measured": counts["n_measured"], "n_error": counts["n_error"], "remaining": max(0, remaining),
           "status": "done" if remaining <= 0 else "running", "roll_rows": roll_rows, "threshold_version": th, "adapter": info}
    if qwen is not None:
        out["qwen_head"] = qinfo
    if overlap:
        out["overlap"] = True
    return out


# ---------------------------------------------------------------- run --overlap (측정·적재를 작업 프로세스로)


def overlap_enabled(args: argparse.Namespace) -> bool:
    """`--overlap` 또는 환경변수 QC_OVERLAP=1. QC_OVERLAP 는 비었거나 '0'·'1' 만 — 그 밖의 값이면 ConfigError(exit 2 · 조용히 끄거나 켜지 않는다)."""
    v = os.environ.get(OVERLAP_ENV, "")
    if v not in ("", "0", "1"):
        raise ConfigError(OVERLAP_ENV, f"'0' 또는 '1' 이어야 한다(받음: {v!r})")
    return bool(getattr(args, "overlap", False)) or v == "1"


@dataclass(frozen=True)
class OverlapCtx:
    """작업 프로세스가 chunk 마다 쓰는 고정 문맥 — 프로세스를 띄울 때 한 번 넘긴다(spawn: pickle). creds 는 쓰기 계정(qc_* 만)."""

    creds: Any
    retry_max_sec: float
    run_id: int
    arm: str
    ref_syl: dict[str, str]
    all_refs: list[tuple[str, str]]
    store: str
    th: int
    qwen: bool


_OVL: dict[str, Any] = {}   # 작업 프로세스 안의 문맥·쓰기 Db(`_overlap_init` 이 채운다)


def _overlap_init(ctx: OverlapCtx) -> None:
    """작업 프로세스 시작 — 자기 쓰기 Db(연결 1개)를 연다(메인의 연결을 나눠 쓰지 않는다)."""
    old = _OVL.get("db")
    if old is not None:
        old.close()
    _OVL.clear()
    _OVL.update(ctx=ctx, db=Db(ctx.creds, 1, ctx.retry_max_sec))


def _overlap_chunk(payload: tuple[Any, ...]) -> int:
    """(작업 프로세스) chunk 한 바퀴 — 직렬 고리와 같은 함수·같은 순서: 측정(measure_chunk) → 적재(insert_samples) → patch 가 있으면(첫 chunk) 측정기 핀. 반환 적재한 행 수."""
    pre, items, results, qres, patch = payload
    c, db = _OVL["ctx"], _OVL["db"]
    if not c.qwen:
        rows = pre + measure_chunk(items, results, c.ref_syl, c.all_refs, c.store, c.th)
        qc_repo.insert_samples(db, c.run_id, c.arm, rows, c.th)
    else:
        rows = pre + measure_chunk(items, results, c.ref_syl, c.all_refs, c.store, c.th, qwen=qres)
        qc_repo.insert_samples(db, c.run_id, c.arm, rows, c.th, qwen=True)
    if patch:
        qc_repo.set_run_status(db, c.run_id, "running", design_patch=patch)
    return len(rows)


def _chunk_jobs(chunk: Sequence[PlanItem], root: Path) -> tuple[list[dict[str, Any]], list[AsrJob], list[PlanItem]]:
    """chunk → (읽지 않는 행(경로 불량 read_error), 받아쓰기 일, 일과 같은 순서의 PlanItem) — 직렬 고리의 묶음 만들기와 같다."""
    pre: list[dict[str, Any]] = []
    jobs: list[AsrJob] = []
    for it in chunk:
        p = _safe_audio_path(root, it.filepath)
        if p is None:
            pre.append({"utt_id": it.utt_id, "speaker_id": it.speaker_id, "stratum": it.stratum, "weight": it.weight,
                        "read_error": "filepath 없음·절대경로·.. 포함"})
        else:
            jobs.append(AsrJob(str(it.utt_id), p, it.duration_sec))
    by_id = {it.utt_id: it for it in chunk}
    return pre, jobs, [by_id[int(j.key)] for j in jobs]


def run_overlap(args: argparse.Namespace, arm: str, adapter: Any, qwen: Any, todo: Sequence[PlanItem], root: Path, ref_syl: dict[str, str],
                all_refs: Sequence[tuple[str, str]], th: int, wdb: Db, first_patch: dict[str, Any], t0: float) -> int:
    """`--overlap` 의 chunk 고리. 메인 = (다음 chunk 미리 읽기) → 받아쓰기(+Qwen) → 작업 프로세스에 넘기기, 작업 프로세스 = 측정 → 적재 → (첫 chunk) 핀. 반환 적재가 확인된 행 수.

    작업 프로세스는 모델 적재 전에 띄운다(spawn 의 시작 시간이 적재와 겹친다). 끝나면 전부 거두고(flush) 닫는다. 실패(작업 프로세스 오류·죽음·메인 예외)면 시작 안 한 chunk 는 취소하고
    도는 것만 끝낸 뒤 예외를 올린다(호출자가 failed 로 적는다 — 그때는 작업 프로세스의 쓰기가 끝나 있다). SIGTERM 이면 같은 정리 뒤 SystemExit(143) — 라운드 상태는 바꾸지 않는다(running).
    """
    from lib import qc_overlap  # noqa: PLC0415 — --overlap 일 때만 읽는다(끄면 import 도 하지 않는다)

    ctx = OverlapCtx(creds=wdb.creds, retry_max_sec=wdb.retry_max_sec, run_id=args.run_id, arm=arm, ref_syl=dict(ref_syl), all_refs=list(all_refs),
                     store=args.store_asr_text, th=th, qwen=qwen is not None)
    pipe = qc_overlap.ChunkPipeline(_overlap_chunk, _overlap_init, ctx)
    prefetch = getattr(adapter, "prefetch", None)
    log.info("run %d: overlap 켬(작업 프로세스 1 · 적재 확인 전 chunk ≤ %d · 미리 읽기 %s)", args.run_id, qc_overlap.MAX_INFLIGHT, "켬" if prefetch else "없음(어댑터에 prefetch 없음)")
    n_now = 0

    def took(ns: list[int]) -> None:
        nonlocal n_now
        for n in ns:
            n_now += n
            log.info("run %d: %d/%d (%.1f utt/s)", args.run_id, n_now, len(todo), n_now / max(1e-9, time.time() - t0))

    try:
        with qc_overlap.sigterm_raises():
            pipe.warm()
            adapter.load()
            if qwen is not None:
                qwen.load()
            chunks = iter(qc_repo.chunked(todo, args.chunk_size))
            nxt: tuple[Any, ...] | None = _chunk_jobs(next(chunks), root)
            patch: dict[str, Any] | None = first_patch or None
            while nxt is not None:
                pre, jobs, items = nxt
                c = next(chunks, None)
                nxt = _chunk_jobs(c, root) if c is not None else None
                if prefetch is not None and nxt is not None and nxt[1]:
                    prefetch(nxt[1])   # 다음 chunk 의 읽기·첫 묶음 특징 추출을 이 chunk 의 GPU 시간 동안
                results = adapter.transcribe(jobs) if jobs else []
                qres = None
                if qwen is not None:   # Whisper 가 성공한 건만 Qwen 앞머리(직렬 고리와 같다)
                    qjobs = [j for j, r in zip(jobs, results, strict=True) if not r.err]
                    qres = {r.key: r for r in qwen.transcribe(qjobs)} if qjobs else {}
                took(pipe.submit((pre, items, results, qres, patch)))
                patch = None
                took(pipe.poll())
            took(pipe.drain())
    except qc_overlap.Terminated:
        log.warning("run %d: SIGTERM — 넘긴 chunk 를 마저 쌓고 끝낸다(라운드는 running 으로 남는다 — 같은 run 을 다시 돌리면 안 쌓인 것만 잰다)", args.run_id)
        pipe.close(cancel=True)
        raise SystemExit(EXIT_TERM) from None
    finally:
        pipe.close(cancel=True)
    return n_now


def prepare_qwen(args: argparse.Namespace, design: dict[str, Any], done: set[int], wdb: Db) -> tuple[Any, dict[str, Any] | None, dict[str, Any] | None]:
    """`--qwen-head` 준비·검사 → (어댑터 | None, info, identity). 꺼져 있으면 (None, None, None) — 라운드에 Qwen 핀이 없을 때만(있으면 거부).

    거부(ConfigError → exit 2): ① 끄고 잇는데 라운드가 Qwen 열로 시작했다 ② 켜고 잇는데 이미 쌓인 행이 있고 핀이 없다(Qwen 열 없는 행과 섞임) ③ 핀과 측정기 identity 가 다르다
    ④ qc_samples 에 qwen_* 열이 없다(DDL 미적용 — GPU 를 잡기 전에 막는다) ⑤ `--qwen-option` 만 줬다. design 에 `qwen_head` 키가 없는 라운드(이 기능 이전 라운드)는 「꺼짐」이다.
    """
    pin = design.get("qwen_head")
    if not args.qwen_head:
        if args.qwen_option:
            raise ConfigError("--qwen-option", "--qwen-head 없이 줄 수 없다")
        if pin is not None:
            raise ConfigError("--qwen-head", "이 라운드는 Qwen 앞머리 열로 시작했다(design.qwen_head) — 끄고 잇지 않는다(한 라운드 안에서 Qwen 열이 섞이지 않게). --qwen-head 를 줄 것")
        return None, None, None
    if pin is None and done:
        raise ConfigError("--qwen-head", f"이 라운드에는 Qwen 열 없이 이미 {len(done)} 건이 쌓였다 — 켜서 잇지 않는다(섞임). 새 라운드로")
    miss = qc_repo.missing_qwen_columns(wdb)
    if miss:
        raise ConfigError("--qwen-head", f"qc_samples 에 {miss} 열이 없다 — README.md 을 관리자가 먼저 적용해야 한다")
    qwen = load_qwen_head(parse_options(args.qwen_option))
    qinfo = qwen.info()
    qident = json.loads(json.dumps(qwen.identity(), default=str))
    if pin is not None and pin.get("identity") != qident:
        prev = pin.get("identity") or {}
        diff = sorted(k for k in set(prev) | set(qident) if prev.get(k) != qident.get(k))
        raise ConfigError("--qwen-option", f"이 라운드는 다른 Qwen 측정기({prev.get('name')}@{prev.get('version')})로 시작했다 — 옵션이 다르면 잇지 않는다(다른 항목: {diff}). 새 라운드로")
    return qwen, qinfo, qident


class RunFailed(Exception):
    """받아쓰기 실행 중 실패(라운드는 failed 로 남았다)."""


def run_threshold_version(run: dict[str, Any]) -> int:
    """라운드에 못 박힌 측정 임계판(`design.threshold_version` — 이 키가 생기기 전 라운드도 1 을 적었다, 없으면 1). 모르는 판이면 ConfigError(조용히 1 로 재지 않는다)."""
    v = run["design"].get("threshold_version", THRESHOLD_VERSION)
    if v not in THRESHOLDS:
        raise ConfigError("design.threshold_version", f"라운드 {run['run_id']} 의 임계판 {v!r} 를 이 코드가 모른다(알려진 판 {sorted(THRESHOLDS)})")
    return int(v)


def cmd_roll(args: argparse.Namespace, rdb: Db, wdb: Db) -> dict[str, Any]:
    """롤업만 다시(멱등) — 라운드의 임계판으로."""
    run = qc_repo.get_run(wdb, args.run_id)
    if run is None:
        raise ConfigError("--run-id", f"라운드 {args.run_id} 가 없다")
    th = run_threshold_version(run)
    qc_repo.refresh_run_counts(wdb, args.run_id)
    return {"run_id": args.run_id, "roll_rows": qc_repo.build_roll(wdb, args.run_id, th), "threshold_version": th}


def cmd_status(args: argparse.Namespace, rdb: Db, wdb: Db) -> dict[str, Any]:
    """qc_runs 한 행."""
    run = qc_repo.get_run(wdb, args.run_id)
    if run is None:
        raise ConfigError("--run-id", f"라운드 {args.run_id} 가 없다")
    return json.loads(json.dumps(run, default=str))


# ---------------------------------------------------------------- main


def build_parser() -> argparse.ArgumentParser:
    """인자 파서."""
    ap = argparse.ArgumentParser(prog="qc_eval", description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--env-file", default=".env")
    ap.add_argument("--read-prefix", default="DB_RO_", help="읽기 전용 계정의 env 접두(세션 READ ONLY 로 연다)")
    ap.add_argument("--write-prefix", default="DB_QC_", help="qc_* 쓰기 계정의 env 접두(schema/grants_synth_qc.sql)")
    ap.add_argument("--out-dir", default="output/qc")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="표본 설계")
    p.add_argument("--eval-version", required=True)
    p.add_argument("--arm", choices=qc_repo.ARMS, default="base")
    p.add_argument("--kind", default=None)
    # n-per-speaker(20)·seed(현재 시각)·order(stale)의 기본값은 `resolve_plan_args` 가 채운다 — `--utt-ids-file` 과 함께 「줬는지」를 가려야 해서 파서 기본값은 None
    p.add_argument("--n-per-speaker", type=int, default=None, help="화자당 표본 수(기본 20)")
    p.add_argument("--seed", type=int, default=None, help="기본 = 현재 시각")
    p.add_argument("--speaker", nargs="+", default=None)
    p.add_argument("--speakers-file", default=None)
    p.add_argument("--limit-speakers", type=int, default=None)
    p.add_argument("--order", choices=("stale", "id"), default=None, help="기본 stale")
    p.add_argument("--utt-ids-file", default=None, help="이 파일의 utt_id(한 줄 하나 · # 주석·빈 줄 무시)만 계획한다 — status='synthesized'·음원 실재·(기본) 미측정만. 다른 표집 옵션과 함께 줄 수 없다(exit 2)")
    p.add_argument("--budget", type=int, default=None, help="계획 발화 수 상한(넘으면 화자 추가를 멈춘다)")
    p.add_argument("--risk-speakers-file", default=None)
    p.add_argument("--risk-from-run", type=int, default=None)
    p.add_argument("--risk-max-per-speaker", type=int, default=None)
    p.add_argument("--risk-all", action="store_true")
    p.add_argument("--no-exclude-measured", action="store_true")
    p.add_argument("--threshold-version", type=int, choices=sorted(THRESHOLDS), default=THRESHOLD_VERSION,
                   help=f"측정 임계판(기본 {THRESHOLD_VERSION}) — 라운드에 못 박힌다. 2 = 반복(토큰·목표 대비 횟수)·붕괴(상한은 CER ≥ 0.3 일 때만)·빈 소리(1~2 글자) 개정")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--note", default=None)
    p.add_argument("--created-by", default=None)
    r = sub.add_parser("run", help="받아쓰기·측정·적재")
    r.add_argument("--run-id", type=int, required=True)
    r.add_argument("--asr-adapter", required=True)
    r.add_argument("--asr-option", action="append", default=None)
    r.add_argument("--chunk-size", type=int, default=32)
    r.add_argument("--max-utts", type=int, default=None)
    r.add_argument("--store-asr-text", choices=STORE_MODES, default="flagged")
    r.add_argument("--storage-root", default=None)
    r.add_argument("--qwen-head", action="store_true", help="(기본 꺼짐) 음원 앞 2.5 초를 Qwen3-ASR 로 받아써 앞머리 누출 판정을 부가 열(qc_samples.qwen_*)로 쌓는다 — Whisper 열은 그대로. 사전: DDL 적용")
    r.add_argument("--qwen-option", action="append", default=None, help="Qwen 어댑터 옵션 k=v(model·head_sec·max_new_tokens·batch_size·io_workers) — --qwen-head 와 함께만")
    r.add_argument("--overlap", action="store_true", help="(기본 꺼짐 · 환경변수 QC_OVERLAP=1 도) 측정·적재를 작업 프로세스로 넘겨 다음 chunk 받아쓰기와 겹친다 — 값·SQL 은 같고 속도만")
    for name in ("roll", "status"):
        sub.add_parser(name).add_argument("--run-id", type=int, required=True)
    return ap


def main(argv: list[str] | None = None) -> int:
    """하위 명령을 실행하고 결과를 JSON 한 줄로 출력한다."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    rdb = wdb = None
    try:
        if args.cmd == "plan":
            resolve_plan_args(args)
        rdb, wdb = open_dbs(args)
        if args.cmd == "plan" and args.n_per_speaker is not None and args.n_per_speaker < 1:
            raise ConfigError("--n-per-speaker", "1 이상")
        if args.cmd == "run" and args.chunk_size < 1:
            raise ConfigError("--chunk-size", "1 이상")
        out = {"plan": cmd_plan, "run": cmd_run, "roll": cmd_roll, "status": cmd_status}[args.cmd](args, rdb, wdb)
    except (ConfigError, ValueError) as e:
        log.error("설정·인자 오류: %s", e)
        return EXIT_CONFIG
    except RunFailed:
        return EXIT_RUN_FAILED
    except pymysql.err.ProgrammingError as e:
        if e.args and e.args[0] == ER_NO_SUCH_TABLE:
            log.error("qc_* 표가 없다(스키마 v8 이행 전) — `make db-schema` 를 먼저 실행할 것")
            return EXIT_SCHEMA
        raise
    except DBUnavailable as e:
        log.error("DB 불가: %s", e)
        return EXIT_DB
    finally:
        for d in (rdb, wdb):
            if d is not None:
                d.close()
    print(json.dumps(out, ensure_ascii=False, default=str))
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

