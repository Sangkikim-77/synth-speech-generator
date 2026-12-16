"""AppConfig 로드·검증 (LLD §2).

config.yaml 에는 비밀을 두지 않는다(R4) — 비밀 키가 보이면 거부한다. DB 접속 정보는
.env(또는 프로세스 환경)에서 load_db_creds 로만 읽고, 폴백을 두지 않는다(fail-closed).
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import os
import re
import types
import typing
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from lib.errors import ConfigError
from lib.failures import BAD_AUDIO_KINDS, KIND_TRUNCATED
from lib.text import PUNCT_MODES

INFRA_ID_RE = re.compile(r"^[a-z0-9-]{1,32}$")
AUDIO_SUBDIR_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")   # 한 단계만 — 경로 이탈·`_` 로 시작하는 운영 폴더(_control 등)와의 혼동 방지
PROMPT_MODES = ("icl", "x_vector_only")
MODEL_SIZES = ("0.6B", "1.7B")
MAX_REPETITION_PENALTY_EXCLUSIVE = 1.1  # C-03: 1.1 은 끊김 주원인
MODEL_MAX_NEW_TOKENS = 8192  # 모델 스냅샷 generation_config.json 의 max_new_tokens(≈ 655 s @12.5 Hz) — token_cap 이 넘으면 합성 불가

REMOVED_PLANNER_KEYS = {
    "text_buffer_per_bin": "구간별 버퍼가 없어졌다(텍스트는 단일 FIFO, 읽기는 필요할 때만 — 폐기 없음)",
}
REMOVED_BIN_KEYS = {"ratio": "구간 비율 목표가 없어졌다(R14 철회) — 구간은 기록용 표시 경계다"}
_SECRET_WORDS = ("password", "passwd", "secret", "token", "api_key", "apikey")
AUTO_RETRY_MAX_PER_TICK = 200      # planner.auto_retry.max_per_tick 상한 = workflows.planner.RETRY_PER_TICK(한 tick 에 재시도를 처리하는 최대 건수 — 같은 값임을 시험으로 고정). 더 올려도 처리가 빨라지지 않고 requested 만 쌓인다
AUTO_RETRY_MAX_DELAY_SEC = 7 * 86400   # planner.auto_retry.delay_sec 상한(7일). 더 오래 미루려면 kinds 를 비워 끈다
ACCEPT_MAX_PER_TICK = 200          # planner.accept_max_per_tick 상한 = scripts.accept_failed_audio.MAX_UTTS(한 번에 채택하는 발화 수 상한과 같다 — 시험으로 고정)


@dataclass(frozen=True)
class LengthBin:
    """길이 구간 [lo_sec, hi_sec) — **기록용 표시 경계**다"""

    id: int
    lo_sec: float
    hi_sec: float


@dataclass(frozen=True)
class DbCreds:
    """DB 접속 정보. repr 에 비밀번호를 노출하지 않는다."""

    host: str
    port: int
    user: str
    password: str = field(repr=False)
    database: str

    def __repr__(self) -> str:
        """비밀번호 마스킹 repr."""
        return (
            f"DbCreds(host={self.host!r}, port={self.port}, user={self.user!r}, "
            f"password='***', database={self.database!r})"
        )

    __str__ = __repr__


@dataclass(frozen=True)
class ProjectCfg:
    """project 절."""

    target_hours: float
    start_date: str | None = None
    deadline: str | None = None


@dataclass(frozen=True)
class InfraCfg:
    """infra 절."""

    infra_id: str
    storage_root: str
    audio_subdir: str = ""   # 합성 FLAC 을 storage_root 아래 이 하위 폴더에 둔다(빈 문자열 = 바로 아래). DB filepath 는 storage_root 상대라 이 접두를 포함한다


@dataclass(frozen=True)
class DbCfg:
    """db 절."""

    env_prefix: str = "DB_"
    pool_size: int = 4
    retry_max_sec: float = 120.0


@dataclass(frozen=True)
class TTSCfg:
    """tts 절. 백엔드 교체는 adapter·backend_options 두 키로만 한다(LLD §5)."""

    tts_model: str
    adapter: str
    model_size: str
    model_path: str
    backend_options: dict = field(default_factory=dict)
    language: str = "Korean"
    dtype: str = "bfloat16"
    attn_implementation: str = "sdpa"
    prompt_mode: str = "icl"
    generation_kwargs: dict = field(default_factory=dict)
    codec_frame_rate_hz: float = 12.5
    token_cap_stretch: float = 2.0
    token_cap_min_sec: float = 3.0
    prompt_cache_dir: str | None = None
    sample_rate: int = 24000
    global_seed: int = 20260930


@dataclass(frozen=True)
class AutoRetryCfg:
    'planner.auto_retry 절'

    kinds: tuple = (KIND_TRUNCATED,)
    delay_sec: int = 0
    max_per_tick: int = AUTO_RETRY_MAX_PER_TICK


@dataclass(frozen=True)
class PlannerCfg:
    """planner 절."""

    length_bins: tuple
    target_hours_per_speaker: float = 100.0
    speaking_rate_syl_per_sec: float = 6.0
    other_char_weight: float = 0.5
    batch_target_audio_sec: float = 400.0
    min_batch_audio_sec: float = 60.0
    pending_buffer_batches: int = 2000
    tick_sec: float = 30.0
    reclaim_after_sec: float = 900.0
    max_attempts: int = 3
    max_est_sec: float = 300.0   # 추정 길이가 이보다 길면 합성 불가 → texts_invalid 로 세어 노출(버리지 않고 건수만 남긴다)
    auto_retry: AutoRetryCfg = field(default_factory=AutoRetryCfg)
    pron_punct: str = "off"
    accept_max_per_tick: int = 50


@dataclass(frozen=True)
class AudioRejectCfg:
    'synth_worker.audio_reject 절'

    silent_peak_dbfs: float = -35.0   # R1 무음: peak_dbfs < 이 값(유성 프레임이 하나도 없어도 무음 — audio.silence_threshold_dbfs 기준)
    min_duration_sec: float = 0.5     # R2 잘림: 길이 < 이 값
    min_est_ratio: float = 0.5        # R2 잘림: 길이 ÷ 추정 길이(est_sec) < 이 값
    runaway_trail_ms: int = 1500      # R3 상한 폭주: hit_token_limit 이고 끝 무음 trail_sil_ms > 이 값
    max_repeats: int = 3              # 같은 (화자, text_id) 가 R1~R3 로 이만큼 연속 실패하면 planner 가 재시도하지 않고 닫는다(원래 1 + 재시도 2)


@dataclass(frozen=True)
class SynthWorkerCfg:
    """synth_worker 절."""

    sub_batch_size: int = 16
    inflight_batches: int = 1
    poll_interval_sec: float = 5.0
    heartbeat_interval_sec: float = 30.0
    grace_budget_sec: float = 180.0
    oom_min_sub_batch: int = 1
    audio_reject: AudioRejectCfg = field(default_factory=AudioRejectCfg)
    keep_retired_audio: bool = False  # True 면 재시도가 성공해도 옛 보관 파일(_failed_audio)을 지우지 않는다(품질 순환 D-2 — 삭제는 릴리스에서만). 기본 False = 종전(지운다). config.yaml 에는 아직 두지 않는다


@dataclass(frozen=True)
class QcWorkerCfg:
    """qc_worker 절."""

    qc_version: int = 1
    asr_adapter: str | None = None
    speaker_adapter: str | None = None
    store_asr_text: bool = True
    sub_batch_size: int = 32


@dataclass(frozen=True)
class ProvisionalThresholds:
    """잠정 임계값(D1 — 판정은 저장하지 않는다)."""

    version: int = 1
    syl_per_sec: tuple = (3.0, 9.0)
    reject_token_limit: bool = True
    max_lead_silence_ms: int = 1000
    max_trail_silence_ms: int = 1500
    max_mid_sil_ratio: float = 0.30
    max_mid_sil_ms: int = 1500
    max_clip_ratio: float = 0.001
    max_cer: float = 0.10
    min_spk_sim: float = 0.60


@dataclass(frozen=True)
class ThresholdsCfg:
    """thresholds 절."""

    provisional: ProvisionalThresholds = field(default_factory=ProvisionalThresholds)


@dataclass(frozen=True)
class AudioCfg:
    """audio 절(싼 측정값 파라미터)."""

    silence_threshold_dbfs: float = -50.0
    frame_ms: int = 10
    clip_level: float = 0.999
    mid_silence_min_ms: int = 150


@dataclass(frozen=True)
class LeadTrimCfg:
    'postprocess.lead_trim 절'

    enabled: bool = False
    trigger_ms: int | None = None
    keep_ms: int = 300


@dataclass(frozen=True)
class PostprocessCfg:
    """postprocess 절 — 합성 결과를 저장하기 전의 후처리(지금은 앞 무음 줄이기 하나)."""

    lead_trim: LeadTrimCfg = field(default_factory=LeadTrimCfg)


@dataclass(frozen=True)
class ThreadsCfg:
    """threads 절."""

    omp_num_threads: int = 2


@dataclass(frozen=True)
class MonitorSource:
    """monitoring.sources 항목."""

    name: str
    env_prefix: str
    infra_ids: tuple = ()
    audio_root: str | None = None


@dataclass(frozen=True)
class MonitoringCfg:
    """monitoring 절."""

    port: int = 8080
    cache_refresh_sec: float = 60.0
    stall_after_sec: float = 600.0
    dead_after_sec: float = 180.0
    sources: tuple = ()


@dataclass(frozen=True)
class SlurmCfg:
    """slurm 절."""

    partition: str = "gpu"
    nodelist: str | None = None
    time_limit: str = "2-00:00:00"
    signal_grace_sec: float = 300.0
    procs_per_server: int = 1
    min_runtime_sec: float = 600.0
    stop_marker_dir: str | None = None


@dataclass(frozen=True)
class AppConfig:
    """config.yaml 전체."""

    config_version: str
    project: ProjectCfg
    infra: InfraCfg
    db: DbCfg
    tts: TTSCfg
    planner: PlannerCfg
    synth_worker: SynthWorkerCfg
    qc_worker: QcWorkerCfg
    thresholds: ThresholdsCfg
    audio: AudioCfg
    threads: ThreadsCfg
    monitoring: MonitoringCfg
    slurm: SlurmCfg
    raw_sha1: str
    postprocess: PostprocessCfg = field(default_factory=PostprocessCfg)


def lead_trim_trigger_ms(cfg: AppConfig) -> int:
    """앞 무음 줄이기가 도는 기준(ms) — `postprocess.lead_trim.trigger_ms`, null 이면 `thresholds.provisional.max_lead_silence_ms`."""
    t = cfg.postprocess.lead_trim.trigger_ms
    return cfg.thresholds.provisional.max_lead_silence_ms if t is None else t


# ---------------------------------------------------------------- 내부 도우미


def _is_secret_key(key: str) -> bool:
    """비밀로 보이는 키인가. token_cap_* 같은 접두 사용은 비밀이 아니다."""
    k = key.lower()
    return k in _SECRET_WORDS or any(k.endswith("_" + w) for w in _SECRET_WORDS)


def _scan_secrets(node: Any, path: str = "") -> None:
    """YAML 트리 전체에서 비밀 키를 찾으면 ConfigError (R4)."""
    if isinstance(node, Mapping):
        for k, v in node.items():
            p = f"{path}.{k}" if path else str(k)
            if _is_secret_key(str(k)):
                raise ConfigError(p, "config.yaml 에 비밀 키를 두지 않는다(R4) — .env 로 옮길 것")
            _scan_secrets(v, p)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            _scan_secrets(v, f"{path}[{i}]")


def _check_type(value: Any, hint: Any, where: str) -> Any:
    """스칼라·dict·Optional 타입 검사 후 정규화한 값을 돌려준다."""
    origin = typing.get_origin(hint)
    if origin in (typing.Union, types.UnionType):
        args = typing.get_args(hint)
        if value is None and type(None) in args:
            return None
        inner = [a for a in args if a is not type(None)]
        return _check_type(value, inner[0], where)
    if hint is float:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ConfigError(where, f"숫자여야 한다 (받음: {value!r})")
        return float(value)
    if hint is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(where, f"정수여야 한다 (받음: {value!r})")
        return value
    if hint is bool:
        if not isinstance(value, bool):
            raise ConfigError(where, f"bool 이어야 한다 (받음: {value!r})")
        return value
    if hint is str:
        if not isinstance(value, str):
            raise ConfigError(where, f"문자열이어야 한다 (받음: {value!r})")
        return value
    if hint is dict:
        if value is None:
            return {}
        if not isinstance(value, Mapping):
            raise ConfigError(where, f"매핑이어야 한다 (받음: {value!r})")
        return dict(value)
    if hint is tuple:
        if not isinstance(value, list | tuple):
            raise ConfigError(where, f"목록이어야 한다 (받음: {value!r})")
        return tuple(value)
    return value  # pragma: no cover - 미사용 타입


def _build(cls: type, raw: Any, section: str, special: Mapping[str, Any] | None = None) -> Any:
    """dict → frozen dataclass. 필수 키 누락·타입 위반·미지 키는 ConfigError."""
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise ConfigError(section, "매핑이어야 한다")
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(raw) - names
    if unknown:
        raise ConfigError(section, f"알 수 없는 키 {sorted(unknown)}")
    special = special or {}
    kwargs: dict[str, Any] = {}
    for f in dataclasses.fields(cls):
        where = f"{section}.{f.name}"
        if f.name not in raw:
            if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
                raise ConfigError(where, "필수 키 누락")
            continue
        if f.name in special:
            kwargs[f.name] = special[f.name](raw[f.name], where)
        else:
            kwargs[f.name] = _check_type(raw[f.name], hints[f.name], where)
    return cls(**kwargs)


def _parse_bins(value: Any, where: str) -> tuple[LengthBin, ...]:
    """length_bins 목록 파싱 + 연속·겹침 없음·id 유일 검증. 옛 `ratio` 키는 명확한 오류로 거부한다."""
    if not isinstance(value, list) or not value:
        raise ConfigError(where, "비어 있지 않은 목록이어야 한다")
    for i, b in enumerate(value):
        if isinstance(b, Mapping):
            for k, why in REMOVED_BIN_KEYS.items():
                if k in b:
                    raise ConfigError(f"{where}[{i}].{k}", f"삭제된 키 — {why}. 이 키를 지울 것")
    bins = tuple(_build(LengthBin, b, f"{where}[{i}]") for i, b in enumerate(value))
    ids = [b.id for b in bins]
    if len(set(ids)) != len(ids):
        raise ConfigError(where, f"id 중복 {ids}")
    for b in bins:
        if not b.hi_sec > b.lo_sec:
            raise ConfigError(where, f"bin {b.id}: hi_sec 가 lo_sec 보다 커야 한다")
    for a, b in zip(bins, bins[1:], strict=False):
        if b.lo_sec < a.hi_sec:
            raise ConfigError(where, f"bin {a.id}·{b.id} 겹침")
        if b.lo_sec > a.hi_sec:
            raise ConfigError(where, f"bin {a.id}·{b.id} 사이 비연속(틈)")
    if max(ids) + 1 > 127:
        raise ConfigError(where, "id 가 너무 크다(범위 밖 표시 id = 마지막 id + 1 이 TINYINT 에 들어가야 한다)")
    return bins


def _build_planner(raw: Any) -> PlannerCfg:
    """planner 절. R14 철회로 삭제된 키는 거부하고, 최대 추정 길이에서도 token_cap 이 모델 한도 안인지는 parse_config 가 본다."""
    if isinstance(raw, Mapping):
        for k, why in REMOVED_PLANNER_KEYS.items():
            if k in raw:
                raise ConfigError(f"planner.{k}", f"삭제된 키 — {why}. 이 키를 지울 것")
    pc = _build(PlannerCfg, raw, "planner", special={"length_bins": _parse_bins, "auto_retry": _build_auto_retry})
    if not (pc.max_est_sec > 0 and math.isfinite(pc.max_est_sec)):
        raise ConfigError("planner.max_est_sec", "양수여야 한다")
    if pc.pron_punct not in PUNCT_MODES:
        raise ConfigError("planner.pron_punct", f"{PUNCT_MODES} 중 하나여야 한다 (받음: {pc.pron_punct!r})")
    if not 1 <= pc.accept_max_per_tick <= ACCEPT_MAX_PER_TICK:
        raise ConfigError("planner.accept_max_per_tick", f"1 이상 {ACCEPT_MAX_PER_TICK} 이하여야 한다 — 0 으로 끄면 채택 요청이 처리되지 않고 남는다 (받음: {pc.accept_max_per_tick})")
    return pc


def _build_auto_retry(raw: Any, where: str) -> AutoRetryCfg:
    """planner.auto_retry 절 + 값 검증(위반 → ConfigError). kinds 는 `failures.BAD_AUDIO_KINDS` 안의 서로 다른 분류(빈 목록 = 끔)."""
    ar = _build(AutoRetryCfg, raw, where)
    for k in ar.kinds:
        if k not in BAD_AUDIO_KINDS:
            raise ConfigError(f"{where}.kinds", f"{k!r} — 자동 재시도는 반복 실패 닫기가 걸리는 분류 {BAD_AUDIO_KINDS} 만 된다"
                                                " (그 밖의 분류는 같은 문장을 끝없이 다시 합성할 수 있다)")
    if len(set(ar.kinds)) != len(ar.kinds):
        raise ConfigError(f"{where}.kinds", f"중복 {list(ar.kinds)}")
    if not 0 <= ar.delay_sec <= AUTO_RETRY_MAX_DELAY_SEC:
        raise ConfigError(f"{where}.delay_sec", f"0 이상 {AUTO_RETRY_MAX_DELAY_SEC} 이하 정수(초)여야 한다 (받음: {ar.delay_sec})")
    if not 1 <= ar.max_per_tick <= AUTO_RETRY_MAX_PER_TICK:
        raise ConfigError(f"{where}.max_per_tick", f"1 이상 {AUTO_RETRY_MAX_PER_TICK} 이하여야 한다 — 끄려면 kinds 를 비운다 (받음: {ar.max_per_tick})")
    return ar


def _build_audio_reject(raw: Any, where: str) -> AudioRejectCfg:
    """synth_worker.audio_reject 절 + 값 범위 검증(위반 → ConfigError). 0 이나 극단값으로 한 규칙을 사실상 끌 수는 있다(키 삭제가 아니라 값으로)."""
    rj = _build(AudioRejectCfg, raw, where)
    if not (math.isfinite(rj.silent_peak_dbfs) and rj.silent_peak_dbfs < 0):
        raise ConfigError(f"{where}.silent_peak_dbfs", f"0 보다 작은 dBFS 여야 한다 (받음: {rj.silent_peak_dbfs})")
    if not (math.isfinite(rj.min_duration_sec) and rj.min_duration_sec >= 0):
        raise ConfigError(f"{where}.min_duration_sec", f"0 이상이어야 한다 (받음: {rj.min_duration_sec})")
    if not (math.isfinite(rj.min_est_ratio) and 0 <= rj.min_est_ratio < 1):
        raise ConfigError(f"{where}.min_est_ratio", f"0 이상 1 미만이어야 한다 — 1 이상이면 정상 길이도 잘림이 된다 (받음: {rj.min_est_ratio})")
    if rj.runaway_trail_ms < 0:
        raise ConfigError(f"{where}.runaway_trail_ms", f"0 이상이어야 한다 (받음: {rj.runaway_trail_ms})")
    if rj.max_repeats < 1:
        raise ConfigError(f"{where}.max_repeats", f"1 이상이어야 한다 (받음: {rj.max_repeats})")
    return rj


def _build_lead_trim(raw: Any, where: str) -> LeadTrimCfg:
    """postprocess.lead_trim 절 + 값 범위 검증(위반 → ConfigError). trigger ≥ keep 관계는 trigger 가 null 일 수 있어 parse_config 가 본다."""
    lt = _build(LeadTrimCfg, raw, where)
    if lt.trigger_ms is not None and lt.trigger_ms < 0:
        raise ConfigError(f"{where}.trigger_ms", f"0 이상이거나 null 이어야 한다 (받음: {lt.trigger_ms})")
    if lt.keep_ms < 0:
        raise ConfigError(f"{where}.keep_ms", f"0 이상이어야 한다 (받음: {lt.keep_ms})")
    return lt


def _parse_pair(value: Any, where: str) -> tuple[float, float]:
    """[lo, hi] 숫자 쌍."""
    if not isinstance(value, list | tuple) or len(value) != 2:
        raise ConfigError(where, "[lo, hi] 두 숫자여야 한다")
    lo, hi = (_check_type(v, float, where) for v in value)
    if lo >= hi:
        raise ConfigError(where, "lo < hi 여야 한다")
    return (lo, hi)


def _parse_sources(value: Any, where: str) -> tuple[MonitorSource, ...]:
    """monitoring.sources 목록."""
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ConfigError(where, "목록이어야 한다")
    return tuple(_build(MonitorSource, s, f"{where}[{i}]") for i, s in enumerate(value))


def _validate_tts(tts: TTSCfg) -> None:
    """tts 절 의미 검증."""
    if tts.prompt_mode not in PROMPT_MODES:
        raise ConfigError("tts.prompt_mode", f"{PROMPT_MODES} 중 하나여야 한다")
    if tts.model_size not in MODEL_SIZES:
        raise ConfigError("tts.model_size", f"{MODEL_SIZES} 중 하나여야 한다")
    rp = tts.generation_kwargs.get("repetition_penalty")
    if rp is not None and float(rp) >= MAX_REPETITION_PENALTY_EXCLUSIVE:
        raise ConfigError(
            "tts.generation_kwargs.repetition_penalty",
            f"{rp} — 1.1 이상은 끊김 주원인이라 금지(C-03)",
        )
    for name in ("codec_frame_rate_hz", "token_cap_stretch", "token_cap_min_sec"):
        v = getattr(tts, name)
        if not (v > 0 and math.isfinite(v)):
            raise ConfigError(f"tts.{name}", "양수여야 한다")


def _load_env_file(env_path: str | Path) -> None:
    """KEY=VALUE .env 를 읽어 os.environ 에 없는 키만 채운다(실환경 우선)."""
    p = Path(env_path)
    if not p.is_file():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


# ---------------------------------------------------------------- 공개 API


def parse_config(text: str) -> AppConfig:
    """YAML 원문 → 검증된 AppConfig. Raises: ConfigError."""
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise ConfigError("<yaml>", f"파싱 실패: {e}") from e
    if not isinstance(raw, Mapping):
        raise ConfigError("<root>", "최상위는 매핑이어야 한다")
    _scan_secrets(raw)
    cv = raw.get("config_version")
    if not isinstance(cv, str) or not cv:
        raise ConfigError("config_version", "필수 문자열")
    known = {f.name for f in dataclasses.fields(AppConfig)} - {"raw_sha1"}
    unknown = set(raw) - known
    if unknown:
        raise ConfigError("<root>", f"알 수 없는 절 {sorted(unknown)}")
    for req in ("project", "infra", "tts", "planner"):
        if req not in raw:
            raise ConfigError(req, "필수 절 누락")

    infra = _build(InfraCfg, raw["infra"], "infra")
    if not INFRA_ID_RE.match(infra.infra_id):
        raise ConfigError("infra.infra_id", f"[a-z0-9-]{{1,32}} 형식이어야 한다 (받음: {infra.infra_id!r})")
    if infra.audio_subdir and not AUDIO_SUBDIR_RE.match(infra.audio_subdir):
        raise ConfigError("infra.audio_subdir", f"빈 문자열이거나 [A-Za-z0-9][A-Za-z0-9_-]{{0,31}} 한 단계여야 한다 (받음: {infra.audio_subdir!r})")
    tts = _build(TTSCfg, raw["tts"], "tts")
    _validate_tts(tts)
    th_raw = raw.get("thresholds") or {}
    thresholds = ThresholdsCfg(
        provisional=_build(
            ProvisionalThresholds,
            (th_raw or {}).get("provisional"),
            "thresholds.provisional",
            special={"syl_per_sec": _parse_pair},
        )
    )
    cfg = AppConfig(
        config_version=cv,
        project=_build(ProjectCfg, raw["project"], "project"),
        infra=infra,
        db=_build(DbCfg, raw.get("db"), "db"),
        tts=tts,
        planner=_build_planner(raw["planner"]),
        synth_worker=_build(SynthWorkerCfg, raw.get("synth_worker"), "synth_worker", special={"audio_reject": _build_audio_reject}),
        qc_worker=_build(QcWorkerCfg, raw.get("qc_worker"), "qc_worker"),
        thresholds=thresholds,
        audio=_build(AudioCfg, raw.get("audio"), "audio"),
        threads=_build(ThreadsCfg, raw.get("threads"), "threads"),
        monitoring=_build(
            MonitoringCfg, raw.get("monitoring"), "monitoring", special={"sources": _parse_sources}
        ),
        slurm=_build(SlurmCfg, raw.get("slurm"), "slurm"),
        raw_sha1=hashlib.sha1(text.encode("utf-8")).hexdigest(),
        postprocess=_build(PostprocessCfg, raw.get("postprocess"), "postprocess", special={"lead_trim": _build_lead_trim}),
    )
    if cfg.postprocess.lead_trim.enabled and cfg.postprocess.lead_trim.keep_ms > lead_trim_trigger_ms(cfg):   # (켰을 때만 — 끈 옛 config 를 거부하지 않는다) 줄인 결과(keep)가 기준(trigger)보다 길면 줄여도 싼 점수에서 또 떨어진다 — 모순이라 거부
        raise ConfigError(
            "postprocess.lead_trim.keep_ms",
            f"{cfg.postprocess.lead_trim.keep_ms} > trigger {lead_trim_trigger_ms(cfg)} ms — keep_ms 는 trigger_ms(null 이면 max_lead_silence_ms) 이하여야 한다",
        )
    cap = math.ceil(max(cfg.planner.max_est_sec * cfg.tts.token_cap_stretch, cfg.tts.token_cap_min_sec)
                    * cfg.tts.codec_frame_rate_hz - 1e-9)
    if cap > MODEL_MAX_NEW_TOKENS:   # scoring.token_cap 과 같은 식 — 허용하는 가장 긴 문장도 모델 생성 한도 안이어야 한다
        raise ConfigError(
            "planner.max_est_sec",
            f"{cfg.planner.max_est_sec} s 의 token_cap {cap} > 모델 한도 {MODEL_MAX_NEW_TOKENS} — 줄이거나 token_cap_stretch 를 낮출 것",
        )
    if cfg.slurm.signal_grace_sec < cfg.synth_worker.grace_budget_sec + 60:
        raise ConfigError(
            "slurm.signal_grace_sec",
            f"{cfg.slurm.signal_grace_sec} < grace_budget_sec({cfg.synth_worker.grace_budget_sec}) + 60",
        )
    return cfg


def load_config(path: str | Path, env_path: str | Path | None = ".env") -> AppConfig:
    """config.yaml 을 읽어 검증한다. env_path 가 있으면 그 .env 로 환경을 보충한다.

    Raises: ConfigError(파일 없음 포함).
    """
    p = Path(path)
    if not p.is_file():
        raise ConfigError("<file>", f"설정 파일 없음: {p}")
    if env_path is not None:
        _load_env_file(env_path)
    return parse_config(p.read_text(encoding="utf-8"))


def load_db_creds(env_prefix: str, environ: Mapping[str, str] | None = None) -> DbCreds:
    """{prefix}HOST/PORT/USER/PASSWORD/NAME 5키를 읽는다. 하나라도 없으면 ConfigError(폴백 없음)."""
    env = os.environ if environ is None else environ
    keys = ("HOST", "PORT", "USER", "PASSWORD", "NAME")
    missing = [f"{env_prefix}{k}" for k in keys if not env.get(f"{env_prefix}{k}")]
    if missing:
        raise ConfigError("<env>", f"DB 접속 키 누락 {missing} — 폴백 없음(fail-closed)")
    try:
        port = int(env[f"{env_prefix}PORT"])
    except ValueError as e:
        raise ConfigError(f"{env_prefix}PORT", "정수여야 한다") from e
    return DbCreds(
        host=env[f"{env_prefix}HOST"],
        port=port,
        user=env[f"{env_prefix}USER"],
        password=env[f"{env_prefix}PASSWORD"],
        database=env[f"{env_prefix}NAME"],
    )
