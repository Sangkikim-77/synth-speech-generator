"""클립 단위 오디오 분석(CPU) — 후보는 전 지표 + 임베딩, 앵커는 임베딩만.

경계(시작·끝) 판정은 **에너지** 로 한다(VAD 경계는 32 ms 해상도·늦은 종료로 끝 잘림을 놓쳤다 —
사람 청취 사례 6873_56985_000249: VAD 끝 무음 0.176 s, 실제 에너지 끝 무음 0 ms). 레코드에 `context`
가 있으면 원본에서 앞뒤를 늘려 읽고(정렬 검증), 늘린 구간에서 조용한 부분을 찾아 ref 를 자른다.

모델은 프로세스마다 한 번 올린다(Models). 모든 모델은 스레드 1개 — 병렬은 프로세스 수로 낸다.
"""

from __future__ import annotations

import glob
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import audio as A
from . import vad as V

HOP_SEC = 0.01
# 분석 의미가 바뀌면 올린다 — 이전 run 결과 재사용(--reuse-audio)의 열쇠(rec_sig)에 들어간다.
# candidate 2: 경계 = VAD 발화에 붙은 연속 조용 구간(1 = 창 시작부터 잰 조용 구간)
ANALYSIS_VERSION = {"candidate": 2, "anchor": 1}
EDGE_PROF_FRAMES = 60          # 경계 민감도 재계산용 프로파일(본 발화 바깥 0.6 s, p90 대비 dB)


def resolve_onnx(path: str) -> str:
    """HF 캐시 디렉터리(models--…)면 snapshots/*/*.onnx 하나로 해석, 파일이면 그대로."""
    if os.path.isfile(path):
        return path
    hits = sorted(glob.glob(os.path.join(path, "snapshots", "*", "*.onnx")))
    if len(hits) != 1:
        raise FileNotFoundError(f"ONNX 를 하나로 해석 못 함: {path} → {hits}")
    return hits[0]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(os.path.realpath(path), "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


@dataclass
class Models:
    vad: object
    dnsmos: object
    embed: object


def load_models(cfg: dict, embed_key: str = "embed_primary") -> Models:
    from .dnsmos import DNSMOS
    from .embed import WespeakerEmbedder

    m = cfg["models"]
    return Models(vad=V.SileroVAD(m["silero_vad"]),
                  dnsmos=DNSMOS(m["dnsmos"], max_hops=int(m["dnsmos_max_hops"])),
                  embed=WespeakerEmbedder(resolve_onnx(m[embed_key])))


# ---------------------------------------------------------------- 문맥(원본에서 늘려 읽기)
def _read_window(path: str, f0: int, f1: int, sr_out: int) -> np.ndarray:
    import soundfile as sf

    y, sr_in = sf.read(path, start=f0, stop=f1, dtype="float32", always_2d=True)
    return A.resample(y.mean(axis=1).astype(np.float32), int(sr_in), sr_out)


def _align(y: np.ndarray, x: np.ndarray, k_exp: int, search: int) -> tuple[int, float]:
    """y 안에서 x 가 시작하는 위치(기대 k_exp ± search)와 정규화 상관."""
    from scipy.signal import correlate

    lo = max(0, k_exp - search)
    hi = min(y.size - x.size, k_exp + search)
    if hi < lo:
        return -1, 0.0
    win = y[lo: hi + x.size]
    c = correlate(win, x, mode="valid", method="fft")
    k = int(np.argmax(c))
    seg = win[k: k + x.size]
    nc = float(np.dot(seg, x) / (np.linalg.norm(seg) * np.linalg.norm(x) + 1e-12))
    return lo + k, nc


def load_context(rec: dict, a: dict) -> tuple[np.ndarray, int, int, int, dict]:
    """(x_ext, sr, s0, e0, src). x_ext[s0:e0] = 원 세그먼트. src 는 같은 x_ext 를 다시 만드는 재현 정보."""
    x, sr = A.load_mono(rec["audio_path"])
    seg_src = {"kind": "segment", "path": rec["audio_path"], "base": 0}
    ctx = rec.get("context")
    if not ctx or (ctx["ext_before"] <= 0 and ctx["ext_after"] <= 0):
        return x, sr, 0, x.size, dict(seg_src, why="no_context")
    import soundfile as sf

    try:
        info = sf.info(ctx["path"])
        sr_in = int(info.samplerate)
        search = float(a["context_search_sec"])
        t0 = max(0.0, ctx["start"] - ctx["ext_before"] - search)
        t1 = min(float(info.duration), ctx["end"] + ctx["ext_after"] + search)
        f0, f1 = int(t0 * sr_in), int(t1 * sr_in)
        y = _read_window(ctx["path"], f0, f1, sr)
    except Exception as e:  # noqa: BLE001 — 원본 문제는 문맥 없이 진행(기록)
        return x, sr, 0, x.size, dict(seg_src, why=f"read:{type(e).__name__}")
    k_exp = int(round((ctx["start"] - f0 / sr_in) * sr))
    k, nc = _align(y, x, k_exp, int(search * sr))
    if k < 0 or nc < float(a["context_min_corr"]):
        return x, sr, 0, x.size, dict(seg_src, why=f"align:{nc:.3f}")
    eb = min(int(ctx["ext_before"] * sr), k)
    ea = min(int(ctx["ext_after"] * sr), y.size - (k + x.size))
    base = k - eb
    x_ext = y[base: k + x.size + ea]
    src = {"kind": "context", "path": ctx["path"], "read": [f0, f1], "base": int(base), "len": int(x_ext.size),
           "corr": round(nc, 4), "ext": [round(eb / sr, 3), round(ea / sr, 3)]}
    return x_ext, sr, eb, eb + x.size, src


def replay(src: dict, sr: int) -> np.ndarray:
    """load_context 가 만든 x_ext 를 src 로 똑같이 다시 만든다."""
    if src["kind"] == "segment":
        x, _ = A.load_mono(src["path"])
        return x
    y = _read_window(src["path"], src["read"][0], src["read"][1], sr)
    return y[src["base"]: src["base"] + src["len"]]


# ---------------------------------------------------------------- 에너지 경계
def _quiet_threshold(db: np.ndarray, s0f: int, e0f: int, rel_p90: float, over_floor: float | None,
                     floor_pct: float, min_rel_p90: float) -> tuple[float, float, float]:
    seg = db[s0f:max(e0f, s0f + 1)]
    p90 = float(np.percentile(seg, 90))
    floor = float(np.percentile(db, floor_pct))
    tq = p90 - rel_p90 if over_floor is None else min(max(p90 - rel_p90, floor + float(over_floor)),
                                                       p90 - min_rel_p90)
    return p90, floor, tq


def _connected_bounds(db: np.ndarray, tq: float, von: int, voff: int) -> tuple[int, int, int, int]:
    """VAD 발화 [von, voff) 에서 바깥으로 Tq 초과가 이어지는 데까지 넓힌 본 발화 [on, off) 와
    그 바로 앞·뒤의 연속 조용한 프레임 수 (lead, trail)."""
    n = db.size
    on = min(max(von, 0), n)
    while on > 0 and db[on - 1] > tq:
        on -= 1
    j = on
    while j > 0 and db[j - 1] <= tq:
        j -= 1
    off = max(min(voff, n), on)
    while off < n and db[off] > tq:
        off += 1
    m = off
    while m < n and db[m] <= tq:
        m += 1
    return on, off, on - j, m - off


def energy_bounds(db: np.ndarray, s0f: int, e0f: int, rel_p90: float, over_floor: float | None,
                  floor_pct: float = 2.0, min_rel_p90: float = 20.0,
                  von: int | None = None, voff: int | None = None) -> dict | None:
    '프레임 dB → 조용함 임계 Tq, 본 발화 경계(프레임), 그 **바로 앞·뒤의 연속** 조용한 길이(초).'
    p90, floor, tq = _quiet_threshold(db, s0f, e0f, rel_p90, over_floor, floor_pct, min_rel_p90)
    loud = np.flatnonzero(db > tq)
    if loud.size == 0:
        return None
    if von is None or voff is None:
        von, voff = int(loud[0]), int(loud[-1]) + 1
    on, off, lead, trail = _connected_bounds(db, tq, von, voff)
    ts = p90 - rel_p90
    s_on, s_off, s_lead, s_trail = _connected_bounds(db, ts, von, voff)
    return {"p90": p90, "floor": floor, "tq": tq, "on": on, "off": off, "s_on": s_on, "s_off": s_off,
            "lead_quiet": lead * HOP_SEC, "trail_quiet": trail * HOP_SEC,
            "lead_quiet_strict": s_lead * HOP_SEC, "trail_quiet_strict": s_trail * HOP_SEC}


def speech_bounds(x16: np.ndarray, models: Models, a: dict, head_window: float) -> tuple[V.SpeechLayout | None, list]:
    segs = V.segments(models.vad.probs(x16), thr=float(a["vad_thr"]),
                      min_gap_sec=float(a["vad_min_gap_sec"]), min_seg_sec=float(a["vad_min_seg_sec"]))
    lay = V.layout(segs, burst_max_sec=float(a["burst_max_sec"]), burst_gap_sec=float(a["burst_gap_sec"]),
                   head_window_sec=head_window)
    return lay, segs


def analyze(rec: dict, models: Models, cfg: dict) -> tuple[dict, np.ndarray | None]:
    """클립 1개 분석 → (지표 dict, 임베딩 또는 None). 실패는 {"error": …}."""
    a = cfg["audio"]
    out = {"clip_uid": rec["clip_uid"], "role": rec["role"]}
    if rec["role"] == "anchor":
        try:
            x, sr = A.load_mono(rec["audio_path"])
        except Exception as e:  # noqa: BLE001
            out["error"] = f"load:{type(e).__name__}"
            return out, None
        x16 = A.resample(x, sr, 16000)
        lay, _ = speech_bounds(x16, models, a, float(a["head_window_sec"]))
        if lay is None:
            out["error"] = "no_speech"
            return out, None
        return out, models.embed(x16[int(lay.onset * 16000): int(lay.offset * 16000)])
    try:
        x, sr, s0, e0, src = load_context(rec, a)
    except Exception as e:  # noqa: BLE001 — 파일 누락·디코딩 실패는 기록하고 건너뛴다
        out["error"] = f"load:{type(e).__name__}"
        return out, None
    out.update(sr=sr, dur=round((e0 - s0) / sr, 3), src=src)
    hop = int(sr * HOP_SEC)
    db = A.frame_db(x, sr, HOP_SEC * 1000)
    x16 = A.resample(x, sr, 16000)
    lay, segs = speech_bounds(x16, models, a, s0 / sr + float(a["head_window_sec"]))
    if lay is None:
        out["error"] = "no_speech"
        return out, None
    eb = energy_bounds(db, s0 // hop, e0 // hop, float(a["edge_quiet_rel_p90"]), a["edge_quiet_over_floor"],
                       float(a["edge_floor_pct"]), float(a["edge_quiet_min_rel_p90"]),
                       von=int(lay.onset / HOP_SEC), voff=int(np.ceil(min(lay.offset, x.size / sr) / HOP_SEC)))
    if eb is None:
        out["error"] = "no_speech"
        return out, None
    von, voff = int(lay.onset / HOP_SEC), int(np.ceil(min(lay.offset, x.size / sr) / HOP_SEC))
    out["edge_prof"] = {"pre": np.round(db[max(0, von - EDGE_PROF_FRAMES):von] - eb["p90"]).astype(int).tolist(),
                        "post": np.round(db[voff:voff + EDGE_PROF_FRAMES] - eb["p90"]).astype(int).tolist(),
                        "floor_rel": round(eb["floor"] - eb["p90"], 1)}
    seg_db = A.frame_db(x[s0:e0], sr, HOP_SEC * 1000)
    ref_db = float(np.percentile(seg_db, 90))
    on_t, off_t = eb["on"] * HOP_SEC, eb["off"] * HOP_SEC
    vad_off = min(lay.offset, x.size / sr)
    out.update(
        edge_db_start=round(float(seg_db[:2].max()) - ref_db, 1),       # 원 세그먼트 첫/끝 20 ms(참고)
        edge_db_end=round(float(seg_db[-2:].max()) - ref_db, 1),
        p90_db=round(eb["p90"], 1), floor_db=round(eb["floor"], 1), quiet_db=round(eb["tq"], 1),
        lead_quiet=round(eb["lead_quiet"], 3), trail_quiet=round(eb["trail_quiet"], 3),
        lead_quiet_strict=round(eb["lead_quiet_strict"], 3), trail_quiet_strict=round(eb["trail_quiet_strict"], 3),
        onset=round(on_t, 3), offset=round(off_t, 3),
        vad_onset=round(lay.onset, 3), vad_offset=round(vad_off, 3),
        pre_gap=round(lay.onset - on_t, 3), post_gap=round(off_t - vad_off, 3),
        head_burst=lay.head_burst, tail_burst=lay.tail_burst, n_seg=lay.n_segments,
        max_gap=round(lay.max_gap, 3), speech_ratio=round(lay.speech_ratio, 3))
    pad = float(a["pad_sec"])
    ta = max(0, eb["on"] * hop - int(min(pad, eb["lead_quiet"]) * sr))
    tb = min(x.size, eb["off"] * hop + int(min(pad, eb["trail_quiet"]) * sr))
    out["trim"] = [int(ta), int(tb)]
    sa = max(0, eb["s_on"] * hop - int(min(pad, eb["lead_quiet_strict"]) * sr))    # 엄격 모드용 경계
    sb = min(x.size, eb["s_off"] * hop + int(min(pad, eb["trail_quiet_strict"]) * sr))
    out["trim_strict"] = [int(sa), int(sb)]
    y = A.trim(x, sr, ta / sr, tb / sr, 0.0, float(a["fade_ms"]))
    y16 = A.resample(y, sr, 16000)
    out["trim_dur"] = round(y.size / sr, 3)
    out["clip_ratio"] = round(A.clip_ratio(y, float(a["clip_level"])), 6)
    out["peak_run"] = round(A.peak_run_ratio(y), 6)
    out["lufs"] = round(A.lufs(y, sr), 2)
    out["syl_per_sec"] = round(int(rec["text"]["n_syllables"]) / max(off_t - on_t, 1e-3), 3)
    out.update({k: round(v, 3) for k, v in models.dnsmos(y16).items()})
    t_a = ta / sr
    segs_y = [(max(s - t_a, 0.0), e - t_a) for s, e in segs if e > t_a and s < tb / sr]
    f0, vr = A.f0_median(y16, mask_fn=lambda t: any(s <= t <= e for s, e in segs_y), hop_ms=20)
    out["f0"] = round(f0, 1)
    out["voiced_ratio"] = round(vr, 3)
    return out, models.embed(y16)


def prof_edges(res: dict, rel_db: float, pad_sec: float) -> dict:
    """저장된 경계 프로파일(edge_prof: VAD 발화 바깥 0.6 s, p90 대비 dB)로 임계 rel_db 에서의 경계를 다시 잰다.

    규칙은 _connected_bounds 와 같다: VAD 발화 경계에서 바깥으로 임계 초과가 이어지는 데까지 넓힌 본 발화,
    그 경계에 붙은 연속 조용 길이. 프로파일 창 밖은 모른다(창 끝에서 멈춤 — 조용 길이를 과소 추정하는 쪽).
    반환: lead_quiet·trail_quiet·pre_gap·post_gap(초), trim[a, b](샘플, x_ext 좌표), trim_dur(초).
    """
    def run(arr):
        i = 0
        while i < len(arr) and arr[i] > rel_db:
            i += 1
        j = i
        while j < len(arr) and arr[j] <= rel_db:
            j += 1
        return i, j - i

    sr = int(res["sr"])
    hop = int(sr * HOP_SEC)
    von = int(res["vad_onset"] / HOP_SEC)
    voff = int(np.ceil(res["vad_offset"] / HOP_SEC))
    li, lq = run(list(reversed(res["edge_prof"]["pre"])))
    ti, tq = run(res["edge_prof"]["post"])
    on, off = von - li, voff + ti
    pad_f = int(round(pad_sec / HOP_SEC))
    ta = max(0, (on - min(pad_f, lq)) * hop)
    tb = (off + min(pad_f, tq)) * hop
    return {"lead_quiet": lq * HOP_SEC, "trail_quiet": tq * HOP_SEC, "pre_gap": li * HOP_SEC,
            "post_gap": ti * HOP_SEC, "trim": [int(ta), int(tb)], "trim_dur": (tb - ta) / sr}


def ref_audio(res: dict, cfg: dict) -> tuple[np.ndarray, int]:
    """분석 결과(res)로 다듬은 ref 파형을 다시 만든다(원본 무수정). (파형, 샘플레이트)."""
    sr = int(res["sr"])
    x = replay(res["src"], sr)
    a = cfg["audio"]
    if a["edge_mode"] == "prof":
        ta, tb = prof_edges(res, float(a["edge_prof_rel_db"]), float(a["pad_sec"]))["trim"]
        tb = min(tb, x.size)
    else:
        ta, tb = res["trim_strict"] if a["edge_mode"] == "strict" else res["trim"]
    return A.trim(x, sr, ta / sr, tb / sr, 0.0, float(cfg["audio"]["fade_ms"])), sr


def write_ref(rec: dict, res: dict, cfg: dict, dst: Path) -> float:
    """다듬은 ref FLAC 을 쓴다. 길이(초) 반환."""
    import soundfile as sf

    y, sr = ref_audio(res, cfg)
    out_sr = int(cfg["audio"]["out_sample_rate"] or sr)
    if out_sr != sr:
        y = A.resample(y, sr, out_sr)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.flac")
    sf.write(str(tmp), np.clip(y, -1.0, 1.0), out_sr, format="FLAC", subtype="PCM_16")
    os.replace(tmp, dst)
    return y.size / out_sr
