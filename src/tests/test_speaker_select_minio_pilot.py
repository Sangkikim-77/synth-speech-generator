"""화자 선별 — MinIO tar 공급자 종단(기존 셋 이어 붙이기) + 파일럿 보고서 + 파일럿 CLI (LLD §16-7).

가짜 모델·합성 음성은 test_speaker_select_pipeline 의 것을, 가짜 rclone·픽스처 tar 는
test_speaker_select_minio_tar 의 것을 쓴다. 실제 MinIO·크롤 DB·생산 DB 접근 없음.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from lib.speaker_select import pilot as PL
from lib.speaker_select import pipeline
from lib.speaker_select.providers import minio_tar as M
from lib.speaker_select.providers.crawl_db import CrawlDBProvider
from scripts import pilot_minio_tar as CLI
from tests.test_speaker_select_minio_tar import BUCKET, LROOT, REMOTE, FakeRemote, build_remote, flac_bytes
from tests.test_speaker_select_pipeline import TEXT, FakeProvider, env, run_all, voice  # noqa: F401 — env = 픽스처

F0 = {1: 121, 2: 330, 3: 290}            # 채널 1 의 라벨 = 기존 셋 X(F0 120)와 같은 사람(같은 F0 대역)


def minio_rows():
    rows = []
    for ch in (1, 2, 3):
        for i in range(3):
            seg = i
            rows.append({"segment_id": ch * 100 + i, "job_id": ch * 10 + i % 2, "seg_index": seg, "channel_id": ch,
                         "speaker_id": f"ch{ch}_SPEAKER_00",
                         "audio_path": f"{LROOT}dataset/radio/{ch}/{ch * 10 + i % 2}/{ch}_{ch * 10 + i % 2}_{seg:06d}.flac",
                         "duration": 6.6, "start_time": 10.0 * seg, "end_time": 10.0 * seg + 6.6, "source_url": "",
                         "transcript": TEXT, "text_whisper": TEXT, "text_nemotron": TEXT, "text_qwen3_asr": TEXT})
    return rows


def audio_of(r, f0=None):
    return flac_bytes(0, x=voice((f0 or F0)[r["channel_id"]], seed=r["seg_index"]))


def minio_cfg(make_cfg, tmp, batch="b2"):
    cfg = make_cfg(batch, 10)
    cfg["gender"]["stratify"] = False
    cfg["provider"]["name"] = "minio_tar"
    cfg["provider"]["crawl_db"].update(sleep_sec=0)
    cfg["provider"]["minio_tar"].update(local_root=LROOT, segment_id_min=1, tmp_dir=str(tmp / "tmp"),
                                        tmp_min_free_gb=0, retries=0, retry_backoff_sec=0)
    return cfg


def injected(rows, remote):
    real = M.MinioTarProvider

    def factory(cfg, run, **kw):
        return real(cfg, run, inner_factory=lambda cd: CrawlDBProvider(
            cd, seed=1, fetch=lambda: iter([dict(r) for r in rows]), totals=lambda: {"clips": 9, "speakers": 3},
            platforms=lambda: {1: "radio", 2: "podcast", 3: "radio"}),
            max_segment_id=lambda: 400, rclone=M.RcloneReader("rclone", None, REMOTE, BUCKET, runner=remote),
            log=lambda m: None)
    return factory


def existing_run(tmp, make_cfg):
    cfg = make_cfg("b1", 10)
    cfg["gender"]["stratify"] = False
    run = tmp / "out" / "r_exist"
    run_all(cfg, run, FakeProvider({"X": ("g1", 120, 3), "Y": ("g2", 250, 3)}, tmp / "audio"))
    return run


def test_minio_run_continues_ids_dedups_existing_and_reports(env):  # noqa: F811 — env = 가져온 픽스처
    tmp, audio_dir, make_cfg = env
    ex = existing_run(tmp, make_cfg)
    assert [r["ref_speaker_id"] for r in pipeline.jl_read(ex / "refs.jsonl")] == ["spk000001", "spk000002"]
    rows = minio_rows()
    build_remote(tmp / "bucket", rows, audio=audio_of)
    cfg = minio_cfg(make_cfg, tmp)
    run = tmp / "out" / "m1"
    prov = injected(rows, FakeRemote(tmp / "bucket"))(cfg, run)
    s = run_all(cfg, run, prov, existing=[str(ex)])
    refs = pipeline.jl_read(run / "refs.jsonl")
    assert [r["ref_speaker_id"] for r in refs] == ["spk000003", "spk000004"]          # 기존 최대 다음부터
    assert {r["group"] for r in refs} == {"crawl_speech:2", "crawl_speech:3"}           # 채널 1 = 기존 X 와 같은 사람
    assert s["select_stats"]["dup_vs_existing"] >= 1 and s["n_existing"] == 2
    for r in refs:
        assert r["source"] == "crawl_speech" and r["source_ref"]["tar"].endswith(".tar")
        assert r["source_ref"]["audio_path"].startswith(str(run / "work" / "clips"))
        assert (run / r["audio"]).exists()
    fp = json.loads((run / "work" / "funnel_pool.json").read_text(encoding="utf-8"))
    assert set(fp["context_kind"]) == {"segment"}                                       # 원본 문맥 없음
    meta = json.loads((run / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["provider"]["storage"] == "minio_tar" and meta["provider"]["fetch"]["tars_failed"] == 0
    assert "MinIO tar 받기·추출 완료" in (run / "selection_report.md").read_text(encoding="utf-8")

    rep = PL.write_pilot_report(run, [str(ex)], goal_total=5)
    assert rep["labels_processed"] == 3 and rep["selected_new"] == 2
    assert rep["yield_new_per_label"] == round(2 / 3, 4)
    assert rep["labels_by_channel_kind"] == {"new": 3} and rep["new_id_first"] == "spk000003"
    assert rep["extrapolation"]["need_new"] == 3 and rep["extrapolation"]["labels_needed_linear"] == 4
    assert rep["bytes_per_label"] > 0 and rep["mean_tar_bytes"] > 0 and rep["sec_per_label"] is not None
    assert rep["extrapolation"]["full_download_bytes_est"] == round(rep["mean_tar_bytes"] * 6)
    md = (run / "pilot_report.md").read_text(encoding="utf-8")
    assert "수율 = 새 화자 / 라벨" in md and "외삽 (추정" in md
    assert json.loads((run / "pilot_summary.json").read_text(encoding="utf-8"))["selected_new"] == 2


def test_pilot_summary_on_empty_run(tmp_path):
    ex = tmp_path / "ex"
    ex.mkdir()
    (ex / "refs.jsonl").write_text("", encoding="utf-8")
    s = PL.summarize_pilot(tmp_path / "nothing", [str(ex)])
    assert s["labels_processed"] == 0 and s["yield_new_per_label"] is None
    assert s["extrapolation"]["labels_needed_linear"] is None and s["mean_tar_bytes"] is None


def write_base_config(make_cfg, tmp) -> Path:
    cfg = minio_cfg(make_cfg, tmp)
    p = tmp / "base.yaml"
    p.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return p


def test_pilot_cli_plan_only_then_run(env, monkeypatch, capsys):  # noqa: F811 — env = 가져온 픽스처
    tmp, audio_dir, make_cfg = env
    ex = existing_run(tmp, make_cfg)
    rows = minio_rows()
    build_remote(tmp / "bucket", rows, audio=audio_of)
    fr = FakeRemote(tmp / "bucket")
    fac = injected(rows, fr)
    monkeypatch.setattr(M, "MinioTarProvider", fac)                     # get_provider 가 이 이름을 그때 읽는다
    monkeypatch.setattr(CLI, "MinioTarProvider", fac)
    base = write_base_config(make_cfg, tmp)
    common = ["--run-id", "p1", "--existing", str(ex), "--config", str(base), "--out-root", str(tmp / "out"),
              "--max-tars", "4", "--segment-id-min", "1"]
    assert CLI.main(common + ["--plan-only", "--workers", "1"]) == 0                       # workers = 운영 키
    plan = json.loads(capsys.readouterr().out)
    assert plan["plan_full"]["labels"] == 3 and plan["plan"]["tars"] <= 4 and plan["tars_missing"] == 0
    assert plan["bytes_to_download"] > 0 and fr.copyto_keys() == []                     # 계획만 — 받지 않는다
    run = tmp / "out" / "p1"
    assert (run / CLI.MARKER).exists() and (run / "pilot_config.yaml").exists()
    assert CLI.main(common) == 0                                                          # 같은 run-id 로 이어서
    s = json.loads((run / "pilot_summary.json").read_text(encoding="utf-8"))
    assert s["labels_processed"] == plan["plan"]["labels"] and s["pilot"]["max_tars"] == 4
    assert len(fr.copyto_keys()) == plan["plan"]["tars"]
    assert all(r["ref_speaker_id"] > "spk000002" for r in pipeline.jl_read(run / "refs.jsonl"))
    cfg_used = yaml.safe_load((run / "pilot_config.yaml").read_text(encoding="utf-8"))
    assert cfg_used["provider"]["name"] == "minio_tar" and cfg_used["provider"]["minio_tar"]["pilot"]["known_from"] == [str(ex)]


def test_pilot_cli_guards(env, monkeypatch, capsys):  # noqa: F811 — env = 가져온 픽스처
    tmp, audio_dir, make_cfg = env
    ex = existing_run(tmp, make_cfg)
    base = write_base_config(make_cfg, tmp)
    out = ["--config", str(base), "--out-root", str(tmp / "out")]
    assert CLI.main(out + ["--run-id", "x"]) == 2                                        # --existing 없음
    assert CLI.main(out + ["--run-id", "x", "--existing", str(tmp / "nope")]) == 2       # refs.jsonl 없음
    assert CLI.main(out + ["--run-id", "r_exist", "--existing", str(ex)]) == 3            # 기존 셋 자체
    other = tmp / "out" / "older"
    other.mkdir(parents=True)
    (other / "refs.jsonl").write_text("", encoding="utf-8")
    assert CLI.main(out + ["--run-id", "older", "--existing", str(ex)]) == 3              # 표식 없는 기존 폴더
    assert not (other / CLI.MARKER).exists()
    assert CLI.main(out + ["--run-id", "y", "--existing", str(ex)]) == 2                  # 하한을 정할 수 없음
    assert CLI.main(out + ["--run-id", "y", "--existing", str(ex), "--segment-id-min", "1", "--channels", "new",
                           "--max-tars", "0"]) == 2                                       # 설정 오류
    assert not (tmp / "out" / "y").exists()
    meta = json.loads((ex / "run_meta.json").read_text(encoding="utf-8"))
    meta["provider"]["segment_id_range"] = [1, 50]
    (ex / "run_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    assert CLI.derive_segment_id_min([str(ex), str(tmp / "nope")]) == 51
    assert CLI.derive_segment_id_min([str(tmp / "nope")]) is None


def test_pilot_cli_exit_codes_for_fetch_errors(env, monkeypatch, capsys):  # noqa: F811 — env = 가져온 픽스처
    tmp, audio_dir, make_cfg = env
    ex = existing_run(tmp, make_cfg)
    rows = minio_rows()
    tars = build_remote(tmp / "bucket", rows, audio=audio_of)
    fr = FakeRemote(tmp / "bucket")
    for k in tars:
        fr.fail[k] = -1
    real = M.MinioTarProvider
    monkeypatch.setattr(M, "MinioTarProvider", injected(rows, fr))
    monkeypatch.setattr(CLI, "MinioTarProvider", injected(rows, fr))                     # CLI 도 공급자를 만든다(검사용)
    base = write_base_config(make_cfg, tmp)
    args = ["--existing", str(ex), "--config", str(base), "--out-root", str(tmp / "out"), "--segment-id-min", "1"]
    assert CLI.main(["--run-id", "f1"] + args) == 5                                        # 받기 미완료
    assert not (tmp / "out" / "f1" / "work" / "candidates.jsonl").exists()                 # scan 미완 → 다음 단계 없음
    monkeypatch.setattr(M, "MinioTarProvider", real)                                     # 실제 rclone 경로
    monkeypatch.setattr(CLI, "MinioTarProvider", real)
    cfg = yaml.safe_load(base.read_text(encoding="utf-8"))
    cfg["provider"]["minio_tar"]["rclone_bin"] = "/nonexistent/rclone"
    base.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    assert CLI.main(["--run-id", "f2"] + args) == 4                                        # rclone 없음 — 추측 안 함
    assert not (tmp / "out" / "f2").exists()                                               # 아무것도 쓰기 전에 멈춤
    assert CLI.main(["--probe", "--config", str(base)]) == 4


def test_pilot_cli_probe(monkeypatch, capsys, tmp_path):
    (tmp_path / "dataset" / "radio").mkdir(parents=True)
    fr = FakeRemote(tmp_path)
    monkeypatch.setattr(CLI, "RcloneReader", lambda b, c, r, k: M.RcloneReader(b, c, r, k, runner=fr))
    assert CLI.main(["--probe"]) == 0
    assert "radio/" in capsys.readouterr().out and fr.cmds[0][1] == "lsf"
    fr2 = FakeRemote(tmp_path / "missing")
    monkeypatch.setattr(CLI, "RcloneReader", lambda b, c, r, k: M.RcloneReader(b, c, r, k, runner=fr2))
    assert CLI.main(["--probe"]) == 4


# ---------------------------------------------------------------- 재작업(SSM-01~04 · X27·X28)
ALL_DUP = {1: 121, 2: 251, 3: 122}        # 세 채널 모두 기존 셋 X(120)·Y(250)와 같은 사람
REAL_PROVIDER = M.MinioTarProvider        # 시험이 바꿔 끼우기 전(모듈 읽을 때)의 실제 클래스


def sha(paths) -> dict:
    return {str(p): hashlib.sha1(Path(p).read_bytes()).hexdigest() for p in paths if Path(p).exists()}


def setup_cli(env_fixture, monkeypatch, f0=None, remote_cls=None):
    tmp, audio_dir, make_cfg = env_fixture
    ex = existing_run(tmp, make_cfg)
    rows = minio_rows()
    tars = build_remote(tmp / "bucket", rows, audio=lambda r: audio_of(r, f0))
    fr = (remote_cls or FakeRemote)(tmp / "bucket")
    fac = injected(rows, fr)
    monkeypatch.setattr(M, "MinioTarProvider", fac)
    monkeypatch.setattr(CLI, "MinioTarProvider", fac)
    base = write_base_config(make_cfg, tmp)
    common = ["--existing", str(ex), "--config", str(base), "--out-root", str(tmp / "out"), "--segment-id-min", "1"]
    return tmp, ex, fr, tars, base, common


def test_pilot_zero_new_speakers_reports_yield_zero(env, monkeypatch, capsys):  # noqa: F811
    """SSM-01: 표본이 전원 기존 셋과 같은 사람이어도 종료 0 · 보고서 · 수율 0.0."""
    tmp, ex, fr, tars, base, common = setup_cli(env, monkeypatch, f0=ALL_DUP)
    assert CLI.main(["--run-id", "z1"] + common) == 0
    run = tmp / "out" / "z1"
    s = json.loads((run / "pilot_summary.json").read_text(encoding="utf-8"))
    assert s["selected_new"] == 0 and s["yield_new_per_label"] == 0.0 and s["labels_processed"] == 3
    assert s["dedup"]["dup_vs_existing"] == 3 and s["extrapolation"]["labels_needed_linear"] is None
    assert s["extrapolation"]["new_from_full_plan_linear"] == 0
    assert "수율 0 — 외삽 불가" in (run / "pilot_report.md").read_text(encoding="utf-8")
    assert (run / "run_meta.json").exists() and (run / "embeddings_primary.npy").exists()
    assert not list((run / "work").glob("*.tmp"))


def test_pilot_resume_with_changed_settings_refused_without_writes(env, monkeypatch, capsys):  # noqa: F811
    """SSM-02: scan 이 끝난 run 에 표본 설정을 바꿔 다시 돌리면 거부(종료 2) — 어떤 파일도 바뀌지 않는다.
    운영 키(재시도 등)만 바꾸면 허용되고 처음 설정 기록은 그대로다."""
    tmp, ex, fr, tars, base, common = setup_cli(env, monkeypatch)
    assert CLI.main(["--run-id", "r1"] + common) == 0
    run = tmp / "out" / "r1"
    watch = [run / CLI.CONFIG_RECORD, run / CLI.CONFIG_CURRENT, run / "run_meta.json", run / "refs.jsonl",
             run / "work" / "minio_tar" / "plan.jsonl", run / "work" / "minio_tar" / "plan_meta.json",
             run / "pilot_report.md"]
    before = sha(watch)
    n_calls = len(fr.cmds)
    for extra in (["--max-tars", "3"], ["--pick", "few_tars"], ["--labels", "1"], ["--segment-id-min", "2"]):
        assert CLI.main(["--run-id", "r1"] + common + extra) == 2, extra
        assert "설정을 바꿔" in capsys.readouterr().err
    assert sha(watch) == before and len(fr.cmds) == n_calls                             # 쓰기·rclone 호출 0
    cfg = yaml.safe_load(base.read_text(encoding="utf-8"))
    cfg["provider"]["minio_tar"]["retries"] = 1                                         # 운영 키
    base2 = tmp / "base2.yaml"
    base2.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    args2 = [a if a != str(base) else str(base2) for a in common]
    assert CLI.main(["--run-id", "r1"] + args2) == 0
    after = sha(watch)
    assert after[str(run / CLI.CONFIG_RECORD)] == before[str(run / CLI.CONFIG_RECORD)]   # 처음 기록은 그대로
    assert yaml.safe_load((run / CLI.CONFIG_CURRENT).read_text(encoding="utf-8"))["provider"]["minio_tar"]["retries"] == 1
    cfg["audio"]["min_dnsmos_ovrl"] = 1.0                                                # 판정 키 → 거부
    base2.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    assert CLI.main(["--run-id", "r1"] + args2) == 2
    assert "audio.min_dnsmos_ovrl" in capsys.readouterr().err


def test_pilot_resume_after_failed_scan_refused_and_plan_digest_guard(env, monkeypatch, capsys):  # noqa: F811
    """SSM-02·04: scan 미완료(받기 실패) 상태에서 설정을 바꾸면 종료 2(트레이스백 아님) · 파일 무변경.
    설정 기록이 없어도 저장된 계획 지문으로 막는다."""
    tmp, ex, fr, tars, base, common = setup_cli(env, monkeypatch)
    for k in tars:
        fr.fail[k] = -1
    assert CLI.main(["--run-id", "f1"] + common) == 5
    run = tmp / "out" / "f1"
    watch = [run / CLI.CONFIG_RECORD, run / CLI.CONFIG_CURRENT, run / "work" / "minio_tar" / "plan_meta.json"]
    before = sha(watch)
    assert CLI.main(["--run-id", "f1"] + common + ["--max-tars", "3"]) == 2
    assert sha(watch) == before
    (run / CLI.CONFIG_RECORD).unlink()                                                   # 지문 검사만 남긴다
    assert CLI.main(["--run-id", "f1"] + common + ["--max-tars", "3"]) == 2
    assert "계획 지문" in capsys.readouterr().err and not (run / CLI.CONFIG_RECORD).exists()


@pytest.mark.parametrize("rid", ["a/b", "../x", "/tmp/abs", ".", "..", "-x", "a b", ""])
def test_run_id_must_be_single_name(env, monkeypatch, rid):  # noqa: F811
    """SSM-03: --run-id 는 경로 구분자 없는 이름 한 칸 — 하위·상위·절대 경로 탈출은 종료 2, 아무것도 안 만든다."""
    tmp, ex, fr, tars, base, common = setup_cli(env, monkeypatch)
    before = sorted(p.relative_to(tmp).as_posix() for p in tmp.rglob("*"))
    assert CLI.main([f"--run-id={rid}"] + common) == 2
    assert sorted(p.relative_to(tmp).as_posix() for p in tmp.rglob("*")) == before


def test_run_id_symlink_escape_refused(env, monkeypatch):  # noqa: F811
    tmp, ex, fr, tars, base, common = setup_cli(env, monkeypatch)
    (tmp / "elsewhere").mkdir()
    (tmp / "elsewhere" / CLI.MARKER).write_text("{}", encoding="utf-8")               # 표식이 있어도(표식 검사로는 못 막음)
    (tmp / "out" / "link").symlink_to(tmp / "elsewhere")
    assert CLI.main(["--run-id", "link"] + common) == 3
    assert [p.name for p in (tmp / "elsewhere").iterdir()] == [CLI.MARKER]


class FailingListRemote(FakeRemote):
    def __call__(self, cmd, timeout):
        if cmd[1] == "lsjson":
            self.cmds.append(list(cmd))
            return 1, "", "access denied (simulated)"
        return super().__call__(cmd, timeout)


def test_exit_codes_contract(env, monkeypatch, capsys):  # noqa: F811
    """SSM-04: 잘못된 설정 파일·값 = 2, plan-only 에서 rclone 없음·목록 실패 = 4."""
    tmp, ex, fr, tars, base, common = setup_cli(env, monkeypatch, remote_cls=FailingListRemote)
    cfg = yaml.safe_load(base.read_text(encoding="utf-8"))
    bad = tmp / "bad.yaml"
    for mut in ({"concurrency": 21, "allow_over_10": True}, {"concurrency": 11}, {"remote": "-x"}):
        c2 = json.loads(json.dumps(cfg))
        c2["provider"]["minio_tar"].update(mut)
        bad.write_text(yaml.safe_dump(c2, allow_unicode=True), encoding="utf-8")
        assert CLI.main(["--run-id", "c1", "--existing", str(ex), "--config", str(bad)]) == 2, mut
    assert CLI.main(["--probe", "--config", str(bad)]) == 2                                # 원격 이름 형식
    assert CLI.main(["--run-id", "c1", "--existing", str(ex), "--config", str(tmp / "nope.yaml")]) == 2
    bad.write_text("audio: [unclosed", encoding="utf-8")
    assert CLI.main(["--run-id", "c1", "--existing", str(ex), "--config", str(bad)]) == 2   # YAML 문법
    assert not (tmp / "out" / "c1").exists()
    assert CLI.main(["--run-id", "l1", "--plan-only"] + common) == 4                       # 목록 실패
    out = capsys.readouterr().out
    assert "listing_error" in out and "access denied" in out
    monkeypatch.setattr(CLI, "MinioTarProvider", REAL_PROVIDER)                            # 실제 rclone 확인 경로
    cfg["provider"]["minio_tar"]["rclone_bin"] = "/nonexistent/rclone"
    nob = tmp / "nobin.yaml"
    nob.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    args = [a if a != str(base) else str(nob) for a in common]
    assert CLI.main(["--run-id", "n1", "--plan-only"] + args) == 4                         # rclone 없음
    assert not (tmp / "out" / "n1").exists()                                               # DB·쓰기 전에 멈춤


def test_summary_tar_mean_and_kind_yield(tmp_path):
    """X27·X28: tar 평균 분모 = 받은 tar(없음·실패 제외) · 채널 구분별 수율 = 선택 / 라벨."""
    run, ex = tmp_path / "run", tmp_path / "ex"
    (run / "work").mkdir(parents=True)
    (ex / "work").mkdir(parents=True)
    (ex / "work" / "candidates.jsonl").write_text(json.dumps({"group": "K"}) + "\n", encoding="utf-8")
    (ex / "refs.jsonl").write_text("", encoding="utf-8")
    meta = {"fetch": {"tars_in_plan": 4, "tars_missing": 1, "tars_failed": 1, "bytes_downloaded_total": 200,
                      "tar_sec_sum_total": 4.0, "needed_bytes_total": 50},
            "plan_full": {"labels": 10, "tars": 7}}
    (run / "work" / "provider_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    cands = [{"speaker_key": f"k{i}", "group": "K", "role": "candidate"} for i in range(3)]
    cands += [{"speaker_key": "n0", "group": "N", "role": "anchor"}]
    (run / "work" / "candidates.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cands), encoding="utf-8")
    (run / "refs.jsonl").write_text(json.dumps({"ref_speaker_id": "spk000009", "group": "K"}) + "\n"
                                    + json.dumps({"ref_speaker_id": "spk000010", "group": "N"}) + "\n", encoding="utf-8")
    (run / "work" / "select_summary.json").write_text(json.dumps({"n_selected": 2, "n_existing": 1}), encoding="utf-8")
    s = PL.summarize_pilot(run, [str(ex)], goal_total=5)
    assert s["mean_tar_bytes"] == 100 and s["extrapolation"]["full_download_bytes_est"] == 700
    assert s["yield_by_channel_kind"] == {"known": round(1 / 3, 4), "new": 1.0}
    assert s["labels_by_channel_kind"] == {"known": 3, "new": 1} and s["yield_new_per_label"] == 0.5
    assert s["needed_fraction_of_downloaded"] == 0.25 and s["mb_per_sec_per_tar"] == round(200 / 1e6 / 4.0, 4)
    assert s["extrapolation"]["need_new"] == 4 and s["extrapolation"]["labels_needed_linear"] == 8


class VanishingBinRemote(FakeRemote):
    """실행 중에 rclone 실행 파일이 사라짐(copyto 에서 FileNotFoundError)."""

    def __call__(self, cmd, timeout):
        if cmd[1] == "copyto":
            raise FileNotFoundError(cmd[0])
        return super().__call__(cmd, timeout)


def test_rclone_vanishing_during_fetch_exits_4(env, monkeypatch):  # noqa: F811
    tmp, ex, fr, tars, base, common = setup_cli(env, monkeypatch, remote_cls=VanishingBinRemote)
    assert CLI.main(["--run-id", "v1"] + common) == 4
    assert not (tmp / "out" / "v1" / "work" / "candidates.jsonl").exists()
