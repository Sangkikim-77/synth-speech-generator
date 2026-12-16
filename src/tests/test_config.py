"""lib.config — KPI-CF-01~04, KPI-TT-07."""

from __future__ import annotations

import pytest

from lib.config import LeadTrimCfg, PostprocessCfg, lead_trim_trigger_ms, load_config, load_db_creds, parse_config
from lib.errors import ConfigError
from tests.conftest import REPO_CONFIG, config_text


def _bins(d, bins):
    d["planner"]["length_bins"] = bins


def test_repo_config_is_valid(app_cfg):
    """저장소 config.yaml 은 검증을 통과한다."""
    assert app_cfg.infra.infra_id == "local-gpu"
    assert len(app_cfg.planner.length_bins) == 5
    assert app_cfg.tts.sample_rate == 24000
    assert len(app_cfg.raw_sha1) == 40


@pytest.mark.parametrize(
    "bins",
    [
        # 겹침
        [{"id": 0, "lo_sec": 0, "hi_sec": 5}, {"id": 1, "lo_sec": 4, "hi_sec": 10}],
        # 비연속(틈)
        [{"id": 0, "lo_sec": 0, "hi_sec": 5}, {"id": 1, "lo_sec": 6, "hi_sec": 10}],
        # id 중복
        [{"id": 0, "lo_sec": 0, "hi_sec": 5}, {"id": 0, "lo_sec": 5, "hi_sec": 10}],
        # hi ≤ lo
        [{"id": 0, "lo_sec": 5, "hi_sec": 5}],
        # 빈 목록
        [],
        # 필수 키 누락
        [{"id": 0, "lo_sec": 0}],
        # 범위 밖 표시 id(마지막 id + 1)가 TINYINT 에 안 들어감
        [{"id": 127, "lo_sec": 0, "hi_sec": 5}],
        # R14 철회로 삭제된 옛 키 ratio — 조용히 무시하지 않고 거부(합이 1 이어도)
        [{"id": 0, "lo_sec": 0, "hi_sec": 5, "ratio": 0.5}, {"id": 1, "lo_sec": 5, "hi_sec": 10, "ratio": 0.5}],
    ],
)
def test_rejects_invalid_bins(bins):
    """KPI-CF-01: 구간 위반 8 케이스 모두 ConfigError(ratio 합≠1 케이스는 비율이 없어져 삭제 — 대신 옛 ratio 키 거부)."""
    with pytest.raises(ConfigError) as ei:
        parse_config(config_text(lambda d: _bins(d, bins)))
    assert "length_bins" in ei.value.field


def test_rejects_removed_ratio_and_buffer_keys_with_clear_message():
    """옛 config(ratio·text_buffer_per_bin)가 남아 있으면 「삭제된 키」라고 말하고 어느 키인지 가리킨다."""
    with pytest.raises(ConfigError) as ei:
        parse_config(config_text(lambda d: d["planner"]["length_bins"][0].update(ratio=0.1)))
    assert ei.value.field == "planner.length_bins[0].ratio" and "삭제된 키" in str(ei.value)
    with pytest.raises(ConfigError) as ei:
        parse_config(config_text(lambda d: d["planner"].update(text_buffer_per_bin=20000)))
    assert ei.value.field == "planner.text_buffer_per_bin" and "삭제된 키" in str(ei.value)


def test_max_est_sec_must_keep_token_cap_within_model_limit():
    """허용하는 가장 긴 문장(max_est_sec)도 token_cap 이 모델 생성 한도(8192) 안이어야 한다 — 넘기면 거부(합성 불가를 설정에서 막는다)."""
    ok = parse_config(config_text(lambda d: d["planner"].update(max_est_sec=300)))
    assert ok.planner.max_est_sec == 300
    for sec in (330, 1e6, -1, 0):
        with pytest.raises(ConfigError) as ei:
            parse_config(config_text(lambda d, s=sec: d["planner"].update(max_est_sec=s)))
        assert ei.value.field == "planner.max_est_sec"


def test_rejects_grace_violation():
    """KPI-CF-01: signal_grace_sec < grace_budget_sec + 60 거부."""
    def m(d):
        d["slurm"]["signal_grace_sec"] = d["synth_worker"]["grace_budget_sec"] + 59
    with pytest.raises(ConfigError) as ei:
        parse_config(config_text(m))
    assert ei.value.field == "slurm.signal_grace_sec"


@pytest.mark.parametrize("bad", ["OnPrem", "a" * 33, "on prem", "", "x_y"])
def test_rejects_bad_infra_id(bad):
    """KPI-CF-01: infra_id 형식 위반 거부."""
    def m(d):
        d["infra"]["infra_id"] = bad
    with pytest.raises(ConfigError):
        parse_config(config_text(m))


@pytest.mark.parametrize("path", [("db", "password"), ("tts", "backend_options", "api_token"),
                                  ("monitoring", "secret"), ("db", "DB_PASSWORD")])
def test_rejects_secret_keys(path):
    """KPI-CF-02: config.yaml 에 비밀 키가 있으면 거부. token_cap_* 같은 일반 키는 통과."""
    def m(d):
        node = d
        for k in path[:-1]:
            node = node.setdefault(k, {})
        node[path[-1]] = "x"
    with pytest.raises(ConfigError) as ei:
        parse_config(config_text(m))
    assert "비밀" in ei.value.reason


def test_rejects_high_repetition_penalty():
    """KPI-TT-07: repetition_penalty ≥ 1.1 거부, 1.05 는 통과."""
    def m(d):
        d["tts"]["generation_kwargs"] = {"repetition_penalty": 1.1}
    with pytest.raises(ConfigError):
        parse_config(config_text(m))
    def ok(d):
        d["tts"]["generation_kwargs"] = {"repetition_penalty": 1.05}
    assert parse_config(config_text(ok)).tts.generation_kwargs["repetition_penalty"] == 1.05


@pytest.mark.parametrize(
    "mutate,field",
    [
        (lambda d: d["tts"].__setitem__("prompt_mode", "zero_shot"), "tts.prompt_mode"),
        (lambda d: d["tts"].__setitem__("model_size", "7B"), "tts.model_size"),
        (lambda d: d["tts"].__setitem__("sample_rate", "24000"), "tts.sample_rate"),
        (lambda d: d["tts"].__setitem__("unknown_key", 1), "tts"),
        (lambda d: d.pop("tts"), "tts"),
        (lambda d: d.__setitem__("config_version", 3), "config_version"),
        (lambda d: d.__setitem__("extra_section", {}), "<root>"),
        (lambda d: d["tts"].pop("adapter"), "tts.adapter"),
        (lambda d: d["planner"].__setitem__("max_attempts", True), "planner.max_attempts"),
        (lambda d: d["tts"].__setitem__("codec_frame_rate_hz", 0), "tts.codec_frame_rate_hz"),
        (lambda d: d["thresholds"]["provisional"].__setitem__("syl_per_sec", [9.0, 3.0]),
         "thresholds.provisional.syl_per_sec"),
    ],
)
def test_rejects_type_and_value_errors(mutate, field):
    """필수 키·타입·허용값 위반은 해당 필드 이름과 함께 ConfigError."""
    with pytest.raises(ConfigError) as ei:
        parse_config(config_text(mutate))
    assert ei.value.field == field


def test_audio_subdir_default_and_validation():
    """infra.audio_subdir: 저장소 config.yaml 은 "audio", 생략하면 ""(옛 위치). 한 단계 이름만 허용 — 경로 이탈·운영 폴더(_) 거부."""
    assert parse_config(config_text()).infra.audio_subdir == "audio"
    assert parse_config(config_text(lambda d: d["infra"].pop("audio_subdir"))).infra.audio_subdir == ""
    assert parse_config(config_text(lambda d: d["infra"].__setitem__("audio_subdir", ""))).infra.audio_subdir == ""
    for bad in ("../x", "a/b", "/abs", "_control", ".hidden", "x" * 33, "공백 있음", " "):
        with pytest.raises(ConfigError) as ei:
            parse_config(config_text(lambda d, b=bad: d["infra"].__setitem__("audio_subdir", b)))
        assert ei.value.field == "infra.audio_subdir"


def test_monitor_audio_root_is_storage_root():
    """DB filepath 가 audio_subdir 를 포함하므로 모니터 audio_root 는 storage_root 와 같아야 재생 경로가 맞는다(옛·새 위치 모두)."""
    cfg = parse_config(config_text())
    assert [s.audio_root for s in cfg.monitoring.sources] == [cfg.infra.storage_root]


def test_rejects_non_mapping_yaml():
    """최상위가 매핑이 아니거나 YAML 이 깨지면 거부."""
    with pytest.raises(ConfigError):
        parse_config("- a\n- b\n")
    with pytest.raises(ConfigError):
        parse_config("a: [unclosed\n")


def test_load_config_file_and_env(tmp_path, monkeypatch):
    """load_config: 파일 없음 거부, .env 는 기존 환경을 덮지 않고 보충."""
    with pytest.raises(ConfigError):
        load_config(tmp_path / "none.yaml")
    env = tmp_path / ".env"
    env.write_text("# c\nSYN_T_A=1\nSYN_T_B='2'\nnoeq\n", encoding="utf-8")
    monkeypatch.setenv("SYN_T_A", "keep")
    monkeypatch.delenv("SYN_T_B", raising=False)
    cfg = load_config(REPO_CONFIG, env_path=env)
    import os
    assert os.environ["SYN_T_A"] == "keep" and os.environ["SYN_T_B"] == "2"
    assert cfg.config_version


def test_db_creds_fail_closed():
    """KPI-CF-03: 5키 중 하나라도 없으면 폴백 없이 실패."""
    full = {"DB_HOST": "h", "DB_PORT": "3306", "DB_USER": "u", "DB_PASSWORD": "p", "DB_NAME": "n"}
    assert load_db_creds("DB_", full).port == 3306
    for k in full:
        env = {kk: v for kk, v in full.items() if kk != k}
        with pytest.raises(ConfigError):
            load_db_creds("DB_", env)
    with pytest.raises(ConfigError):
        load_db_creds("DB_", {**full, "DB_PORT": "abc"})


def test_creds_repr_masks_password():
    """KPI-CF-04: repr·str 에 비밀번호 비노출."""
    c = load_db_creds("X_", {"X_HOST": "h", "X_PORT": "1", "X_USER": "u", "X_PASSWORD": "s3cr3t!", "X_NAME": "n"})
    assert "s3cr3t!" not in repr(c) and "s3cr3t!" not in str(c) and "***" in repr(c)





def _lt(**kv):
    def mut(d):
        d.setdefault("postprocess", {}).setdefault("lead_trim", {}).update(kv)
    return mut


def test_lead_trim_repo_config_on_and_code_default_off():
    """저장소 config.yaml 은 켬(trigger null → max_lead_silence_ms 1000 · keep 300). 절이 없는 옛 config = 코드 기본값 = 끔(종전 동작) — 하위호환."""
    cfg = parse_config(config_text())
    assert cfg.postprocess == PostprocessCfg(LeadTrimCfg(enabled=True, trigger_ms=None, keep_ms=300))
    assert lead_trim_trigger_ms(cfg) == cfg.thresholds.provisional.max_lead_silence_ms == 1000
    old = parse_config(config_text(lambda d: d.pop("postprocess")))
    assert old.postprocess == PostprocessCfg() and old.postprocess.lead_trim.enabled is False
    assert parse_config(config_text(lambda d: d.update(postprocess=None))).postprocess == PostprocessCfg()   # 빈 절도 같다


def test_lead_trim_trigger_follows_threshold_unless_given():
    """trigger_ms 를 안 주면(null) 싼 점수 기준 max_lead_silence_ms 를 따라간다(값이 하나) — 주면 그 값."""
    def thr(d):
        d["thresholds"]["provisional"]["max_lead_silence_ms"] = 800
    assert lead_trim_trigger_ms(parse_config(config_text(thr))) == 800
    assert lead_trim_trigger_ms(parse_config(config_text(_lt(trigger_ms=1200)))) == 1200


@pytest.mark.parametrize("kv", [
    {"enabled": "yes"}, {"enabled": 1}, {"trigger_ms": -1}, {"trigger_ms": 1000.5}, {"trigger_ms": "1000"}, {"keep_ms": -1}, {"keep_ms": 300.5},
    {"keep_ms": 1001},                       # keep > 실효 trigger(1000) — 줄여도 싼 점수에서 또 떨어진다
    {"trigger_ms": 200, "keep_ms": 300},      # keep > 명시 trigger
    {"no_such_key": 1},
])
def test_lead_trim_config_validated_on_load(kv):
    """범위 밖·타입 위반·keep > trigger·모르는 키는 로드할 때 ConfigError."""
    with pytest.raises(ConfigError) as ei:
        parse_config(config_text(_lt(**kv)))
    assert "postprocess" in ei.value.field


def test_lead_trim_unknown_postprocess_key_rejected_and_disabled_skips_keep_check():
    """postprocess 아래 모르는 키는 거부. 끈(enabled=false) 설정은 keep > trigger 여도 거부하지 않는다(절 없는 옛 config 와 같은 취급)."""
    with pytest.raises(ConfigError):
        parse_config(config_text(lambda d: d.setdefault("postprocess", {}).update(foo={})))
    off = parse_config(config_text(_lt(enabled=False, keep_ms=5000)))
    assert off.postprocess.lead_trim.enabled is False and off.postprocess.lead_trim.keep_ms == 5000
    zero = parse_config(config_text(_lt(keep_ms=0, trigger_ms=0)))   # 경계값 허용
    assert lead_trim_trigger_ms(zero) == 0 and zero.postprocess.lead_trim.keep_ms == 0


def test_synth_worker_keep_retired_audio_default_off_and_bool_only():
    """synth_worker.keep_retired_audio(품질 순환 D-2): 저장소 config.yaml 에는 없고 기본 False(종전 동작), true/false 만 받는다."""
    from tests.conftest import config_dict

    assert "keep_retired_audio" not in config_dict()["synth_worker"]
    assert parse_config(config_text()).synth_worker.keep_retired_audio is False
    assert parse_config(config_text(lambda d: d["synth_worker"].update(keep_retired_audio=True))).synth_worker.keep_retired_audio is True
    with pytest.raises(ConfigError):
        parse_config(config_text(lambda d: d["synth_worker"].update(keep_retired_audio="yes")))
