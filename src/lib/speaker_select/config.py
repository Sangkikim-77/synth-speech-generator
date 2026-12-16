"""화자 선별 설정 — default.yaml + 사용자 override(부분 dict) 깊은 병합 + 최소 검증."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import yaml

DEFAULT_PATH = Path(__file__).with_name("default.yaml")
CONCURRENCY_SOFT_MAX = 10      # MinIO 동시 받기 상한(기본 8). 넘기려면 allow_over_10 을 켠다
CONCURRENCY_HARD_MAX = 20      # 어떤 설정으로도 넘지 않는다
RCLONE_REMOTE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")   # rclone 원격 이름 — `-` 로 시작하면 플래그로 읽힌다
S3_BUCKET_RE = re.compile(r"[a-z0-9][a-z0-9.-]{1,62}")             # S3 버킷 이름 규칙


class SelectConfigError(ValueError):
    pass


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if k not in out:
            raise SelectConfigError(f"알 수 없는 설정 키: {k}")
        if isinstance(out[k], dict) and isinstance(v, dict) and k != "weights":
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _check_range(name: str, v: Any) -> None:
    if not (isinstance(v, list) and len(v) == 2 and float(v[0]) <= float(v[1])):
        raise SelectConfigError(f"{name}: [lo, hi] 이어야 한다 — {v!r}")


def validate(cfg: dict) -> dict:
    r = cfg["run"]
    if int(r["target_speakers"]) < 1 or int(r["workers"]) < 1 or int(r["part_size"]) < 1:
        raise SelectConfigError("run.target_speakers/workers/part_size ≥ 1")
    cd = cfg["provider"]["crawl_db"]
    _check_range("provider.crawl_db.duration_sec", cd["duration_sec"])
    if not 0 <= float(cd["max_cer"]) <= 1:
        raise SelectConfigError("provider.crawl_db.max_cer ∈ [0,1]")
    a = cfg["audio"]
    for k in ("trimmed_duration_sec", "lufs_range", "syl_per_sec"):
        _check_range(f"audio.{k}", a[k])
    if a["edge_mode"] not in ("floor", "strict", "prof"):
        raise SelectConfigError("audio.edge_mode ∈ {floor, strict, prof}")
    g = cfg["gender"]
    if not 0.5 < float(g["p_hi"]) <= 1 or not 0 <= float(g["target_female_ratio"]) <= 1:
        raise SelectConfigError("gender.p_hi ∈ (0.5,1], target_female_ratio ∈ [0,1]")
    if cfg["dedup"]["rule"] not in ("fused", "union"):
        raise SelectConfigError("dedup.rule ∈ {fused, union}")
    for k in ("thr_primary", "thr_verify", "thr_fused"):
        if not -1 <= float(cfg["dedup"][k]) <= 1:
            raise SelectConfigError(f"dedup.{k} ∈ [-1,1]")
    if int(cfg["select"]["group_cap"]) < 1:
        raise SelectConfigError("select.group_cap ≥ 1")
    _validate_minio(cfg["provider"]["minio_tar"])
    return cfg


def _validate_minio(m: dict) -> None:
    """provider.minio_tar — 원격·버킷 이름, 동시 받기 상한·용량 상한·파일럿 설정."""
    if not RCLONE_REMOTE_RE.fullmatch(str(m["remote"])) or not S3_BUCKET_RE.fullmatch(str(m["bucket"])):
        raise SelectConfigError(f"provider.minio_tar.remote/bucket 이름 형식이 아니다: {m['remote']!r}/{m['bucket']!r}")
    n = int(m["concurrency"])
    if not 1 <= n <= CONCURRENCY_HARD_MAX:
        raise SelectConfigError(f"provider.minio_tar.concurrency ∈ [1, {CONCURRENCY_HARD_MAX}] — {n}")
    if n > CONCURRENCY_SOFT_MAX and not m["allow_over_10"]:
        raise SelectConfigError(f"provider.minio_tar.concurrency > {CONCURRENCY_SOFT_MAX} 은 allow_over_10: true 가 필요")
    for k in ("tmp_max_gb", "clip_store_max_gb", "timeout_sec_min", "min_mb_per_sec"):
        if not float(m[k]) > 0:
            raise SelectConfigError(f"provider.minio_tar.{k} > 0")
    for k in ("retries", "max_failed_tars", "tmp_min_free_gb", "retry_backoff_sec"):
        if float(m[k]) < 0:
            raise SelectConfigError(f"provider.minio_tar.{k} ≥ 0")
    p = m["pilot"]
    if p["pick"] not in ("hash", "few_tars"):
        raise SelectConfigError("provider.minio_tar.pilot.pick ∈ {hash, few_tars}")
    if p["channels"] not in ("all", "new", "known"):
        raise SelectConfigError("provider.minio_tar.pilot.channels ∈ {all, new, known}")
    for k in ("labels", "max_tars"):
        if p[k] is not None and int(p[k]) < 1:
            raise SelectConfigError(f"provider.minio_tar.pilot.{k} ≥ 1 또는 null")
    if p["labels"] is not None and p["max_tars"] is None:
        raise SelectConfigError("provider.minio_tar.pilot.labels 는 max_tars(tar 상한)와 함께 쓴다")
    if p["channels"] != "all" and not p["known_from"]:
        raise SelectConfigError("provider.minio_tar.pilot.channels new/known 은 known_from(이전 run 디렉터리)이 필요")


def load(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    cfg = yaml.safe_load(DEFAULT_PATH.read_text(encoding="utf-8"))
    if path:
        cfg = deep_merge(cfg, yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
    if overrides:
        cfg = deep_merge(cfg, overrides)
    return validate(cfg)


def digest(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
