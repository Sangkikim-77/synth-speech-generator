"""MinIO tar 파일럿 보고서 — 끝난 run 디렉터리를 읽어 수율·시간·받은 용량을 쓴다(LLD §16-7).

수율 = 이번 run 이 고른 새 화자(기존 셋과 중복 제거 뒤) / 처리한 라벨 수.
「처리한 라벨」 = tar 에서 클립을 하나 이상 꺼내 candidates.jsonl 에 들어간 라벨(크롤 speaker_key).
외삽 값은 전부 **추정**이다(선형 가정 — 표본이 작아 새 화자끼리의 중복은 거의 보이지 않는다).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .providers.minio_tar import known_groups


def _jl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _js(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _ratio(a: float, b: float) -> float | None:
    return round(a / b, 4) if b else None


def summarize_pilot(run: Path, existing_dirs: list[str], goal_total: int = 5000) -> dict:
    """run 산출물 → 파일럿 요약 dict."""
    run = Path(run)
    w = run / "work"
    meta = _js(w / "provider_meta.json")
    fetch = meta.get("fetch", {})
    summ = _js(w / "select_summary.json")
    stage = _js(w / "stage_sec.json")
    cands = _jl(w / "candidates.jsonl")
    refs = _jl(run / "refs.jsonl")
    pool = _jl(w / "pool.jsonl")
    known = known_groups(existing_dirs)
    label_group = {r["speaker_key"]: r["group"] for r in cands}

    def kind(g: str) -> str:
        return "known" if g in known else "new"

    labels_by_kind = Counter(kind(g) for g in label_group.values())
    sel_by_kind = Counter(kind(r["group"]) for r in refs)
    n_labels = len(label_group)
    n_sel = int(summ.get("n_selected", len(refs)))
    n_exist = int(summ.get("n_existing", 0))
    st = summ.get("select_stats", {})
    total_sec = round(sum(float(v) for v in stage.values()), 1)
    b_total = int(fetch.get("bytes_downloaded_total", 0))
    tar_sec = float(fetch.get("tar_sec_sum_total", 0.0))
    n_tars_ok = int(fetch.get("tars_in_plan", 0)) - int(fetch.get("tars_missing", 0)) - int(fetch.get("tars_failed", 0))
    yld = _ratio(n_sel, n_labels)
    need = max(0, int(goal_total) - n_exist)
    full = meta.get("plan_full", {})
    mean_tar = b_total / n_tars_ok if n_tars_ok > 0 else None
    fp = _js(w / "funnel_pool.json")
    ids = sorted(r["ref_speaker_id"] for r in refs)
    out = {
        "run_id": run.name, "existing_dirs": list(existing_dirs), "n_existing": n_exist,
        "pilot": meta.get("pilot"), "segment_id_range": meta.get("segment_id_range"),
        "labels_processed": n_labels, "labels_by_channel_kind": dict(labels_by_kind),
        "clips": len(cands), "candidates": sum(r["role"] == "candidate" for r in cands),
        "pool_speakers": len(pool), "selected_new": n_sel, "selected_by_channel_kind": dict(sel_by_kind),
        "new_id_first": ids[0] if ids else None, "new_id_last": ids[-1] if ids else None,
        "dedup": {k: st.get(k) for k in ("dup_dropped", "dup_vs_existing", "dup_same_group", "dup_cross_group",
                                         "cap_skipped")},
        "yield_new_per_label": yld,
        "yield_by_channel_kind": {k: _ratio(sel_by_kind.get(k, 0), labels_by_kind[k]) for k in labels_by_kind},
        "stage_sec": stage, "total_sec": total_sec, "sec_per_label": _ratio(total_sec, n_labels),
        "fetch": fetch, "bytes_per_label": _ratio(b_total, n_labels), "mean_tar_bytes": mean_tar,
        "needed_fraction_of_downloaded": _ratio(int(fetch.get("needed_bytes_total", 0)), b_total),
        "mb_per_sec_per_tar": _ratio(b_total / 1e6, tar_sec),
        "gate_first_reason": (fp.get("reasons", {}).get("오디오 게이트(첫 사유)") or {}),
        "context_kind": fp.get("context_kind"),
        "plan_full": full,
        "extrapolation": {
            "goal_total": int(goal_total), "need_new": need,
            "labels_needed_linear": round(need / yld) if yld else None,       # 수율 0 이면 None(외삽 불가)
            "new_from_full_plan_linear": round(yld * full["labels"]) if yld is not None and full.get("labels") else None,
            "full_download_bytes_est": round(mean_tar * full["tars"]) if mean_tar and full.get("tars") else None,
        },
    }
    return out


def _gb(b) -> str:
    return "-" if b is None else f"{b / 1e9:.2f} GB"


def write_pilot_report(run: Path, existing_dirs: list[str], goal_total: int = 5000) -> dict:
    """pilot_summary.json + pilot_report.md 를 run 디렉터리에 쓴다. 요약 dict 반환."""
    run = Path(run)
    s = summarize_pilot(run, existing_dirs, goal_total)
    (run / "pilot_summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    f, x, d = s["fetch"], s["extrapolation"], s["dedup"]
    full = s["plan_full"]
    gate = ", ".join(f"{k} {v}" for k, v in list(s["gate_first_reason"].items())[:6]) or "-"
    lines = [
        f"# MinIO tar 파일럿 — {s['run_id']}",
        "",
        f"- 기존 셋: {', '.join(s['existing_dirs'])} ({s['n_existing']}명) · 새 ID {s['new_id_first']} ~ {s['new_id_last']}",
        f"- 표본: {s['pilot']} · segment_id {s['segment_id_range']}",
        "- 원본 문맥 없음(tar 에는 세그먼트만) — 앞뒤 조용함 게이트가 원본 오디오보다 불리하다(LLD §16-7).",
        "",
        "## 1. 수율 (실행 결과)",
        "",
        "| 항목 | 값 |",
        "|---|---|",
        f"| 처리한 라벨 | {s['labels_processed']} (채널 구분 {s['labels_by_channel_kind']}) |",
        f"| 꺼낸 클립(후보) | {s['clips']} ({s['candidates']}) |",
        f"| 선택 풀 화자 | {s['pool_speakers']} |",
        f"| **새 고유 화자(기존 셋과 중복 제거 뒤)** | **{s['selected_new']}** (채널 구분 {s['selected_by_channel_kind']}) |",
        f"| **수율 = 새 화자 / 라벨** | **{s['yield_new_per_label']}** (채널 구분 {s['yield_by_channel_kind']}) |",
        f"| 중복으로 버림 / 그중 기존 셋과 | {d['dup_dropped']} / {d['dup_vs_existing']} |",
        f"| 그룹(채널) 상한으로 건너뜀 | {d['cap_skipped']} |",
        f"| 오디오 게이트 첫 사유 | {gate} |",
        f"| 분석 방식(문맥/세그먼트) | {s['context_kind']} |",
        "",
        "## 2. 시간·받은 용량 (실행 결과)",
        "",
        "| 항목 | 값 |",
        "|---|---|",
        f"| 단계 시간(초) | {s['stage_sec']} — 합 {s['total_sec']} |",
        f"| 라벨당 시간(초) | {s['sec_per_label']} |",
        f"| tar (계획 · 없음 · 실패) | {f.get('tars_in_plan')} · {f.get('tars_missing')} · {f.get('tars_failed')} |",
        f"| 받은 용량 누적 | {_gb(f.get('bytes_downloaded_total'))} — 라벨당 {_gb(s['bytes_per_label'])} |",
        f"| tar 평균 크기 | {_gb(s['mean_tar_bytes'])} |",
        f"| 필요한 바이트 / 받은 바이트 | {s['needed_fraction_of_downloaded']} |",
        f"| tar 1개 받기 속도(MB/s, 받기+추출 기준) | {s['mb_per_sec_per_tar']} · 이번 실행 전체 {f.get('mb_per_sec_now')} |",
        f"| 동시 받기 설정 / 관측 최대 | {f.get('concurrency')} / {f.get('max_active_observed')} |",
        f"| 임시 디렉터리 최대 / 클립 저장소 | {_gb(f.get('tmp_peak_bytes'))} / {_gb(f.get('store_bytes'))} |",
        "",
        "## 3. 외삽 (추정 — 선형 가정)",
        "",
        "| 항목 | 값 |",
        "|---|---|",
        f"| 목표 / 더 필요한 새 화자 | {x['goal_total']} / {x['need_new']} |",
        f"| 필요한 라벨 수(= 필요 / 수율) | {x['labels_needed_linear'] if s['yield_new_per_label'] != 0 else '수율 0 — 외삽 불가'} |",
        f"| 전체 계획 | 라벨 {full.get('labels')} · 클립 {full.get('clips')} · tar {full.get('tars')} · "
        f"채널 구분 {full.get('labels_by_channel_kind')} |",
        f"| 전체 계획에서 기대 새 화자(= 수율 × 라벨) | {x['new_from_full_plan_linear']} |",
        f"| 전체 받을 용량(= tar 평균 × 전체 tar) | {_gb(x['full_download_bytes_est'])} |",
        "",
        "한계(추정): ① 표본이 작아 새 화자끼리의 중복·채널 상한은 규모가 커질수록 늘어난다 — 외삽은 상한 쪽이다.",
        "② pick=hash 는 라벨당 tar 가 많아 라벨당 받은 용량이 전체 실행보다 크게 나온다 — 전체 용량은",
        "「tar 평균 × 전체 tar」 줄을 본다. ③ pick=few_tars 는 회차가 적은 라벨로 치우친다.",
        "",
    ]
    (run / "pilot_report.md").write_text("\n".join(lines), encoding="utf-8")
    return s
