"""산출물 — refs(FLAC)·refs.jsonl·verify_pairs.csv·selection_report.md·청취 HTML(전체·쌍)."""

from __future__ import annotations

import csv
import html
import json
import os
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from . import analysis
from . import select as S
from .phone import is_phone_like

SCORE_KEYS = ("ovrl", "sig", "bak", "lufs", "clip_ratio", "peak_run", "syl_per_sec", "lead_sil", "trail_sil",
              "max_gap", "speech_ratio", "trim_dur", "f0", "voiced_ratio", "head_burst", "tail_burst")


def _clip_entry(c: dict) -> dict:
    rec, res = c["rec"], c["res"]
    return {
        "clip_uid": rec["clip_uid"],
        "source_ref": {**rec["source_ref"], "audio_path": rec["audio_path"]},
        "ref_text": rec["ref_text"],
        "orig_duration": rec["duration"],
        "trim": {"onset": res["onset"], "offset": res["offset"]},
        "scores": {**{k: res.get(k) for k in SCORE_KEYS}, "max_cer": rec["text"]["max_cer"],
                   "complete": rec["text"]["complete"], "n_syllables": rec["text"]["n_syllables"],
                   "purity_cos": c["purity_cos"], "score": c["score"]},
        "model_texts": rec["text"].get("model_texts"),
    }


def _write_one(args):
    """ref FLAC 을 쓰고 (길이, 전화 음질 지표) 를 돌려준다."""
    from . import audio as A
    from .phone import band_metrics

    cfg, rec, res, dst = args
    dur = analysis.write_ref(rec, res, cfg, Path(dst))
    y, sr = A.load_mono(dst)
    return dur, band_metrics(y, sr)


def write_refs(cfg: dict, run: Path, chosen: list, near: list, log=print) -> list[dict]:
    """선택 화자별 ref(+예비) FLAC 을 쓰고 refs.jsonl 레코드를 만든다(출처 무관 스키마)."""
    refs, jobs = [], []
    nearest = {}
    for a, b, cp, cv in near:
        for x, y in ((a, b), (b, a)):
            k = x.payload.get("ref_speaker_id") or x.key
            if k not in nearest or cp > nearest[k]["cos_primary"]:
                nearest[k] = {"ref_speaker_id": y.payload.get("ref_speaker_id") or y.key,
                              "cos_primary": round(cp, 4), "cos_verify": round(cv, 4)}
    for s in chosen:
        p = s.payload
        rid = p["ref_speaker_id"]
        clips = p["clips"]
        main = _clip_entry(clips[0])
        rel = f"refs/{rid}.flac"
        jobs.append((cfg, clips[0]["rec"], clips[0]["res"], str(run / rel)))
        reserves = []
        for k, c in enumerate(clips[1:], start=1):
            e = _clip_entry(c)
            e["audio"] = f"refs/reserves/{rid}_r{k}.flac"
            jobs.append((cfg, c["rec"], c["res"], str(run / e["audio"])))
            reserves.append(e)
        f0 = p.get("f0_median") or 0.0
        g = cfg["gender"]
        f0_hint = "M" if 0 < f0 <= g["f0_male_max"] else ("F" if f0 >= g["f0_female_min"] else "U")
        refs.append({
            "ref_speaker_id": rid,
            "batch": cfg["run"]["batch"],
            "source": p["source"],
            "source_ref": main["source_ref"],
            "group": p["group"],
            "platform": p.get("platform", "unknown"),
            "audio": rel,
            "ref_audio": str((run / rel).resolve()),
            "ref_text": main["ref_text"],
            "duration": None,
            "sample_rate": None,
            "gender_est": p["gender_est"],
            "p_female": p["p_female"],
            "f0_median": f0,
            "gender_f0_hint": f0_hint,
            "scores": {**main["scores"], "speaker_median_cos": p["speaker_median_cos"], "n_emb": p["n_emb"],
                       "n_pass_clips": p["n_pass"], "speaker_mixed": p.get("speaker_mixed", False),
                       "mix_between_cos": p.get("mix_between_cos")},
            "clip_uid": clips[0]["rec"]["clip_uid"],
            "split_role": p.get("split_role"),                 # None | major | minor | tie (혼합ID 를 두 화자로 나눈 경우)
            "crawl_speaker_key": p.get("base_speaker_key", p["speaker_key"]),
            "model_texts": main["model_texts"],
            "trim": main["trim"],
            "trim_mode": cfg["audio"]["edge_mode"],
            "reserves": reserves,
            "nearest": nearest.get(rid),
        })
    log(f"[refs] writing {len(jobs)} flac")
    workers = int(cfg["run"]["workers"])
    if workers > 1:
        with get_context("spawn").Pool(workers) as pp:
            durs = pp.map(_write_one, jobs, chunksize=16)
    else:
        durs = [_write_one(j) for j in jobs]
    it = iter(durs)
    thr = float(cfg["phone"]["hi_minus_mid_thr"])
    for r in refs:
        d, pm = next(it)
        r["duration"] = round(d, 3)
        r["sample_rate"] = int(cfg["audio"]["out_sample_rate"] or 0) or _sr(run / r["audio"])
        r.update(pm)
        r["phone_like"] = is_phone_like(pm, thr)      # 기록만 — 선택 제외·비율 제한 없음
        for e in r["reserves"]:
            d, pm = next(it)
            e["duration"] = round(d, 3)
            e.update(pm, phone_like=is_phone_like(pm, thr))
    tmp = run / "refs.jsonl.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in refs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, run / "refs.jsonl")
    return refs


def _sr(path: Path) -> int:
    import soundfile as sf

    return int(sf.info(str(path)).samplerate)


def write_pairs_csv(run: Path, near: list, cfg: dict) -> None:
    with open(run / "verify_pairs.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        rule = S.DupRule(cfg["dedup"])
        w.writerow(["a", "b", "a_group", "b_group", "cos_primary", "cos_verify", "margin", "rule",
                    "a_existing", "b_existing"])
        for a, b, cp, cv in near:
            w.writerow([a.payload.get("ref_speaker_id") or a.key, b.payload.get("ref_speaker_id") or b.key,
                        a.group, b.group, round(cp, 4), round(cv, 4), round(float(rule.margin(cp, cv)), 4),
                        rule.kind, a.existing, b.existing])


# ---------------------------------------------------------------- report.md
def _dist(vals: list[float]) -> str:
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], float)
    if not v.size:
        return "-"
    q = np.percentile(v, [5, 25, 50, 75, 95])
    return " / ".join(f"{x:.3g}" for x in q)


def write_report(cfg, run, funnel_scan, funnel_pool, extra_stage, summary, calib, refs, pool, meta) -> None:
    L = [f"# 화자 선별 보고 — {run.name}", "",
         f"- 배치: `{cfg['run']['batch']}` · 목표 {summary['target']}명 · **선택 {summary['n_selected']}명**"
         f" · 기존 셋 {summary['n_existing']}명",
         f"- config digest `{meta['config_digest']}` · code hash `{meta['code_hash']}` · "
         f"DB 조회 {meta['provider'].get('db_query_started_at', '-')} ~ {meta['provider'].get('db_query_finished_at', '-')}",
         "- 성별은 전부 **추정**(ECAPA 성별 분류기 + F0 보조). DNSMOS 는 한국어 미검증 — 상대 순위로만 사용.", "",
         "## 1. 깔때기 (단계별 남은 클립·화자)", "", "| 단계 | 클립 | 화자 | 비고 |", "|---|---:|---:|---|"]
    for st in funnel_scan["stages"] + funnel_pool["stages"] + [extra_stage]:
        L.append(f"| {st['stage']} | {st['clips'] if st['clips'] is not None else '-'} | {st['speakers']} | {st.get('note', '')} |")
    ss = summary["select_stats"]
    L.append(f"| 최종 선택(중복 제거·성별 층화·그룹 상한 {cfg['select']['group_cap']}) | {sum(1 + len(r['reserves']) for r in refs)} (ref + 예비) | {summary['n_selected']} | |")
    if funnel_pool.get("edge_compare"):
        ec = funnel_pool["edge_compare"]
        L += ["", f"- 경계 기준 비교(오디오 게이트 전체 통과, 같은 분석): floor {ec['floor']} · strict {ec['strict']}"
              f" · 문맥(원본 늘려 읽기) 사용 {funnel_pool.get('context_kind')}"]
    if funnel_pool.get("edge_sensitivity"):
        L += ["", "#### 경계 민감도 (다른 게이트 통과 클립 중, 앞·뒤 연속 조용 구간 기준만 바꿨을 때)", "",
              "| 조용함 임계(p90 대비 dB) | 최소 조용 길이(s) | 클립 | 화자 ID |", "|---:|---:|---:|---:|"]
        L += [f"| {x['rel_db']} | {x['min_quiet_sec']} | {x['clips']} | {x['speakers']} |"
              for x in funnel_pool["edge_sensitivity"]]
    L += ["", "### 탈락 사유", ""]
    for stage, rs in {**funnel_scan["reasons"], **funnel_pool["reasons"]}.items():
        L.append(f"- **{stage}**: " + ", ".join(f"{k} {v}" for k, v in rs.items()))
    L += ["", "## 2. 임계값", "", "| 항목 | 값 |", "|---|---|"]
    for sec in ("provider", "audio", "purity", "gender", "dedup", "select"):
        src = cfg["provider"]["crawl_db"] if sec == "provider" else cfg[sec]
        for k, v in src.items():
            if k in ("fillers",):
                v = " ".join(v)
            L.append(f"| {sec}.{k} | `{v}` |")
    p, v = calib["primary"], calib["verify"]
    L += ["", "## 3. 동일 화자 임계값 보정 (이 데이터 분포)", "",
          "| 분포 | n | 분위수 |", "|---|---:|---|",
          f"| primary 같은 ID 클립 쌍 | {p['same_id_clip_pairs'].get('n')} | {_kv(p['same_id_clip_pairs'])} |",
          f"| primary 다른 채널 클립 쌍 | {p['cross_group_clip_pairs'].get('n')} | {_kv(p['cross_group_clip_pairs'])} |",
          f"| primary 같은 ID 반분할 중심 쌍 | {p['split_half_centroids'].get('n')} | {_kv(p['split_half_centroids'])} |",
          f"| primary 다른 채널 화자 중심 쌍 | {p['cross_group_centroids'].get('n')} | {_kv(p['cross_group_centroids'])} |",
          f"| verify 다른 채널 화자 중심 쌍 | {v['cross_group_centroids'].get('n')} | {_kv(v['cross_group_centroids'])} |",
          "",
          f"- primary 클립 EER {p['clip_eer']} @ cos {p['clip_eer_thr']} · 중심 EER {p['centroid_eer']} @ cos {p['centroid_eer_thr']}",
          f"- 중복 규칙 `{cfg['dedup']['rule']}`: fused = {cfg['dedup']['fused_weights']}·(cp, cv) ≥ {cfg['dedup']['thr_fused']}"
          f" (union 이면 cp ≥ {cfg['dedup']['thr_primary']} 또는 cv ≥ {cfg['dedup']['thr_verify']})",
          f"- 융합 점수 다른 채널 중심 쌍: {_kv(calib.get('fused', {}).get('cross_group_centroids', {}))} ·"
          f" 임계 이상 비율 {calib.get('fused', {}).get('frac_cross_ge_thr')} → 5,000명 대비 후보당 기대 일치 수"
          f" {calib.get('fused', {}).get('expected_false_matches_per_candidate_at_5000')} (같은 사람 포함 — 상한)",
          f"- 참고(단일 모델): primary 다른 채널 중심 쌍 ≥ {cfg['dedup']['thr_primary']} 비율 {p['frac_cross_centroid_ge_thr']},"
          f" verify ≥ {cfg['dedup']['thr_verify']} 비율 {v['frac_cross_centroid_ge_thr']}",
          f"- 풀 전체 중복 쌍(채널 무시): {json.dumps({k: v for k, v in calib.get('pool_pairs', {}).items() if not k.startswith('fused_hist')}, ensure_ascii=False)}", "",
          "## 4. 중복 제거·사후 검증", "",
          f"- 선택 중 중복 탈락 {ss.get('dup_dropped')} (다른 그룹 {ss.get('dup_cross_group')} · 같은 그룹 {ss.get('dup_same_group')}"
          f" · 기존 셋과 {ss.get('dup_vs_existing')}) · 그룹 상한 건너뜀 {ss.get('cap_skipped')}",
          f"- 사람 동일 화자 판정 반영: {json.dumps(ss.get('human_judgements', {}), ensure_ascii=False)} · 결정을 바꾼 건수 "
          f"같음(강제 합침) {ss.get('human_same_applied', 0)} · 다름(강제 분리) {ss.get('human_diff_applied', 0)}",
          f"- 합쳐진 쌍 판정 페이지 `listen/pairs_merged.html`: {summary.get('merged_listen_pairs', '-')}쌍"
          f" (융합 {cfg['dedup']['merged_listen_range']} 구간)",
          f"- 사후 검증 반복: {json.dumps(ss.get('verify_history'), ensure_ascii=False)} · 수렴 {ss.get('converged')}",
          f"- 최종 임계 근접 쌍 {summary['near_pairs']}개 → `verify_pairs.csv`, 상위 {cfg['dedup']['listen_pairs']}쌍 청취 `listen/pairs.html`", "",
          "## 5. 분포", ""]
    bs, cs = summary["batch_summary"], summary["cumulative_summary"]
    ph = summary.get("phone", {})
    L += [f"- 전화(좁은 대역) 음질 기록: phone_like(hi_minus_mid_db < {ph.get('thr_hi_minus_mid_db')} dB) "
          f"{ph.get('phone_like')}/{ph.get('n')} ({ph.get('ratio', 0):.1%}) — 기록만, 선택 제외·비율 제한 없음"]
    L += [f"- 이번 배치 성별(추정): {bs.get('gender')} · 목표 {ss.get('targets')} · 부족 {ss.get('shortfall')}",
          f"- 누적 셋 성별(추정): {cs.get('gender')} (n={cs.get('n')})",
          f"- 선택 풀 성별(추정): {summary['pool_gender']}",
          f"- 플랫폼(channels.platform): {bs.get('platform')} · 혼합ID 분리 출신(split_role): {bs.get('split_role')}"
          f" · 그룹 수 {bs.get('groups')} · 그룹당 최대 {bs.get('max_per_group')}",
          "", "| 지표(선택 ref) | p5 / p25 / p50 / p75 / p95 |", "|---|---|"]
    for k in ("ovrl", "sig", "bak", "lufs", "syl_per_sec", "max_cer", "purity_cos", "speaker_median_cos", "clip_ratio"):
        L.append(f"| {k} | {_dist([r['scores'].get(k) for r in refs])} |")
    L.append(f"| duration(다듬은 ref, s) | {_dist([r['duration'] for r in refs])} |")
    L.append(f"| f0_median(Hz) | {_dist([r['f0_median'] for r in refs])} |")
    agree = [r for r in refs if r["gender_f0_hint"] != "U"]
    if agree:
        m = sum(r["gender_f0_hint"] == r["gender_est"] for r in agree)
        L.append(f"\n- 성별 분류기 ↔ F0 힌트 일치: {m}/{len(agree)} ({m / len(agree):.1%}, F0 힌트가 U 가 아닌 화자)")
    L += ["", "## 6. 병목", "", _bottleneck(summary, funnel_scan, funnel_pool, cfg), "",
          "## 7. 단계 시간", "", f"`{json.dumps(meta.get('stage_sec', {}), ensure_ascii=False)}` · job `{meta.get('slurm_job_id')}`"]
    (run / "selection_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def _kv(d: dict) -> str:
    return " · ".join(f"{k} {v}" for k, v in d.items() if k != "n")


def _bottleneck(summary, fs, fp, cfg) -> str:
    st = fs["stages"] + fp["stages"]
    worst = min(((a["stage"], b["stage"], b["speakers"] / a["speakers"]) for a, b in zip(st, st[1:], strict=False)
                 if a["speakers"]), key=lambda t: t[2], default=None)
    s = summary["select_stats"]
    txt = []
    if worst:
        txt.append(f"- 화자 감소율이 가장 큰 단계: `{worst[0]}` → `{worst[1]}` (잔존 {worst[2]:.1%})")
    if summary["n_selected"] < summary["target"]:
        txt.append(f"- **목표 미달 {summary['target'] - summary['n_selected']}명** — 그룹 상한 건너뜀 {s.get('cap_skipped')},"
                   f" 중복 탈락 {s.get('dup_dropped')}, 성별 부족 {s.get('shortfall')}")
    else:
        txt.append(f"- 목표 {summary['target']}명 충족. 성별 부족분 {s.get('shortfall')}")
    return "\n".join(txt)


# ---------------------------------------------------------------- 청취 HTML
_CSS = """
:root{--bg:#fafaf9;--fg:#1c1917;--muted:#78716c;--line:#e7e5e4;--card:#fff;--warn:#fef3c7;--accent:#2563eb}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#1c1917;--fg:#f5f5f4;--muted:#a8a29e;--line:#44403c;--card:#292524;--warn:#422006;--accent:#60a5fa}}
body{margin:0;padding:20px 16px;background:var(--bg);color:var(--fg);font:14px/1.5 system-ui,sans-serif}
main{max-width:1200px;margin:0 auto}h1{font-size:20px;margin:0 0 4px}.muted,.meta{color:var(--muted)}.meta{font-size:12px}
.bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:12px 0}
input,select,button{font:inherit;padding:4px 8px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--fg)}
button{cursor:pointer}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:10px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px;min-width:0}
.card audio{width:100%;height:32px;margin:4px 0}.txt{font-size:14px;margin:4px 0}
.tag{display:inline-block;font-size:11px;padding:0 6px;border-radius:9px;border:1px solid var(--line);margin-right:4px}
details{font-size:12px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:10px}
@media (max-width:640px){.pair{grid-template-columns:1fr}.grid{grid-template-columns:1fr}}
.judge label{margin-right:10px}.near{background:var(--warn)}
"""


def _listen_row(r: dict) -> dict:
    s = r["scores"]
    return {"id": r["ref_speaker_id"], "a": "../" + r["audio"], "t": r["ref_text"], "g": r["gender_est"],
            "pf": r["p_female"], "f0": r["f0_median"], "grp": r["group"], "st": r["platform"],
            "src": r["source"], "sref": r["source_ref"], "d": r["duration"],
            "sc": {k: s.get(k) for k in ("score", "ovrl", "sig", "bak", "max_cer", "purity_cos", "syl_per_sec", "lufs")},
            "rs": [{"a": "../" + e["audio"], "t": e["ref_text"], "d": e["duration"]} for e in r["reserves"]],
            "nn": r.get("nearest")}


def write_listen(cfg: dict, run: Path, refs: list[dict]) -> None:
    d = run / "listen"
    d.mkdir(parents=True, exist_ok=True)
    data = [_listen_row(r) for r in refs]
    (d / "data.js").write_text("window.REFS=" + json.dumps(data, ensure_ascii=False) + ";\n", encoding="utf-8")
    page = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>화자 ref 청취</title>
<style>{_CSS}</style></head><body><main>
<h1>화자 ref 청취 — {html.escape(run.name)}</h1>
<p class="muted">배치 {html.escape(cfg['run']['batch'])} · 전체 <b id="total"></b>명 · 성별은 <b>추정</b>(분류기 p_female + F0).
오디오는 재생할 때만 불러온다(preload=none). <a href="pairs.html">임계 근접 쌍 청취 →</a></p>
<div class="bar">
<input id="q" placeholder="화자ID·채널·텍스트 검색" size="28">
<select id="g"><option value="">성별 전체</option><option>F</option><option>M</option><option>U</option></select>
<select id="st"><option value="">플랫폼 전체</option></select>
<select id="sort"><option value="id">ID 순</option><option value="score">점수 높은 순</option><option value="ovrl">DNSMOS 낮은 순</option><option value="nn">근접 유사도 높은 순</option></select>
<button id="prev">◀</button><span id="pg"></span><button id="next">▶</button>
<span class="muted" id="cnt"></span></div>
<div class="grid" id="list"></div>
</main>
<script src="data.js"></script>
<script>
const PS={int(cfg['select']['listen_page_size'])};let page=0,rows=[];
const $=id=>document.getElementById(id);const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}}[c]));
[...new Set(REFS.map(r=>r.st))].sort().forEach(v=>{{const o=document.createElement('option');o.textContent=v;$('st').appendChild(o)}});
$('total').textContent=REFS.length;
function apply(){{const q=$('q').value.trim().toLowerCase(),g=$('g').value,st=$('st').value,so=$('sort').value;
rows=REFS.filter(r=>(!g||r.g===g)&&(!st||r.st===st)&&(!q||(r.id+' '+r.grp+' '+JSON.stringify(r.sref)+' '+r.t).toLowerCase().includes(q)));
if(so==='score')rows.sort((a,b)=>b.sc.score-a.sc.score);else if(so==='ovrl')rows.sort((a,b)=>a.sc.ovrl-b.sc.ovrl);
else if(so==='nn')rows.sort((a,b)=>((b.nn&&b.nn.cos_primary)||-1)-((a.nn&&a.nn.cos_primary)||-1));
page=0;render()}}
function card(r){{const s=r.sc;return `<div class="card"><div><b>${{esc(r.id)}}</b> <span class="tag">${{esc(r.g)}} p=${{(r.pf??0).toFixed(2)}}</span><span class="tag">F0 ${{r.f0}}Hz</span><span class="tag">${{esc(r.st)}}</span></div>
<audio controls preload="none" src="${{esc(r.a)}}"></audio><div class="txt">${{esc(r.t)}}</div>
<div class="meta">${{r.d}}s · 점수 ${{s.score}} · OVRL ${{s.ovrl}} SIG ${{s.sig}} BAK ${{s.bak}} · CER ${{s.max_cer}} · 순도 ${{s.purity_cos}} · ${{s.syl_per_sec}}음절/s · ${{s.lufs}}LUFS</div>
<div class="meta">${{esc(r.grp)}} · ${{esc(JSON.stringify(r.sref))}}</div>
${{r.nn?`<div class="meta">가장 가까운 화자 ${{esc(r.nn.ref_speaker_id)}} cos ${{r.nn.cos_primary}}/${{r.nn.cos_verify}}</div>`:''}}
<details><summary>예비 ${{r.rs.length}}개</summary>${{r.rs.map(e=>`<audio controls preload="none" src="${{esc(e.a)}}"></audio><div class="meta">${{esc(e.t)}} (${{e.d}}s)</div>`).join('')}}</details></div>`}}
function render(){{const n=Math.max(1,Math.ceil(rows.length/PS));page=Math.min(Math.max(page,0),n-1);
$('list').innerHTML=rows.slice(page*PS,(page+1)*PS).map(card).join('');$('pg').textContent=`${{page+1}} / ${{n}}`;$('cnt').textContent=`${{rows.length}}명`}}
['q','g','st','sort'].forEach(i=>$(i).addEventListener('input',apply));
$('prev').onclick=()=>{{page--;render();scrollTo(0,0)}};$('next').onclick=()=>{{page++;render();scrollTo(0,0)}};apply();
</script></body></html>"""
    (d / "index.html").write_text(page, encoding="utf-8")


def write_merged_listen(cfg: dict, run: Path, merged: list, log=print) -> int:
    """0.74 이상이라 **합쳐진** 쌍(버려진 화자 ↔ 남은 화자) 중 융합 점수 [lo, hi) 구간에서 n 쌍 — 합치기가
    지나친지(다른 사람을 버리는지) 사람이 판정하는 페이지 listen/pairs_merged.html. 버려진 화자는 ref 가
    없으므로 최고 클립을 listen/merged_refs/ 에 같은 방식으로 다듬어 쓴다. merged = [(dropped, kept, cp, cv)]."""
    d = cfg["dedup"]
    lo, hi = d["merged_listen_range"]
    rule = S.DupRule(d)
    band = [t for t in merged if lo <= rule.wp * t[2] + rule.wv * t[3] < hi]
    band.sort(key=lambda t: rule.wp * t[2] + rule.wv * t[3])
    n = int(d["merged_listen_pairs"])
    pick = band if len(band) <= n else [band[int(k * len(band) / n)] for k in range(n)]
    out = run / "listen" / "merged_refs"
    out.mkdir(parents=True, exist_ok=True)
    for k, (a, _b, _cp, _cv) in enumerate(pick):
        c = a.payload["clips"][0]
        name = f"m{k:03d}.flac"
        analysis.write_ref(c["rec"], c["res"], cfg, out / name)
        a.payload["audio_rel"] = f"listen/merged_refs/{name}"
        a.payload.setdefault("ref_speaker_id", f"(버림) {a.key}")
    write_pair_listen(cfg, run, pick, page_name="pairs_merged.html", export="pair_judgements_merged.json",
                      title=f"합쳐진 쌍 판정 — 융합 {lo}~{hi} 구간 {len(pick)}쌍 (전체 {len(band)}쌍)",
                      lead="두 화자가 같은 사람이라 판단돼 왼쪽(버린 쪽)을 뺐다. 실제로 다른 사람이면 「다름」 — 합치기가 지나쳤다는 뜻이다.")
    log(f"[merged] 합쳐진 쌍 {len(merged)} · 구간 {len(band)} · 페이지 {len(pick)}")
    return len(pick)


def write_pair_listen(cfg: dict, run: Path, near: list, page_name: str = "pairs.html",
                      export: str = "pair_judgements.json", title: str | None = None, lead: str | None = None) -> None:
    d = run / "listen"
    d.mkdir(parents=True, exist_ok=True)
    top = near[: int(cfg["dedup"]["listen_pairs"])] if page_name == "pairs.html" else near

    def side(s):
        p = s.payload
        rid = p.get("ref_speaker_id") or s.key
        audio = p.get("audio_rel") or f"refs/{rid}.flac"
        prefix = "../" if not s.existing else p.get("listen_prefix", "../")
        text = p["clips"][0]["rec"]["ref_text"] if "clips" in p else p.get("ref_text", "")
        return {"id": rid, "a": prefix + audio, "t": text, "g": s.gender, "grp": s.group, "ex": s.existing}

    data = [{"i": k, "A": side(a), "B": side(b), "cp": round(cp, 4), "cv": round(cv, 4)}
            for k, (a, b, cp, cv) in enumerate(top)]
    page = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>동일 화자 쌍 판정</title>
<style>{_CSS}</style></head><body><main>
<h1>{html.escape(title or f"동일 화자 판정 — 임계 근접 쌍 {len(data)}개")}</h1>
<p class="muted">{html.escape(lead or "")} 중복 규칙 {html.escape(str(cfg['dedup']['rule']))} — 융합 {cfg['dedup']['fused_weights']}·(cp, cv) 임계 {cfg['dedup']['thr_fused']} 바로 아래 쌍(초과 쌍은 이미 예비로 교체됨).
두 소리를 듣고 같은 사람인지 고른다. 판정은 이 브라우저에 저장되며 「내보내기」로 JSON 을 받아 전달한다.
<a href="index.html">← 전체 청취</a></p>
<div class="bar"><button id="exp">판정 내보내기(JSON)</button><span class="muted" id="done"></span></div>
<div id="list"></div></main>
<script>
const PAIRS={json.dumps(data, ensure_ascii=False)};const KEY='pairjudge:{html.escape(run.name)}:{page_name}';
let J={{}};try{{J=JSON.parse(localStorage.getItem(KEY)||'{{}}')}}catch(e){{}}
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}}[c]));
function side(x){{return `<div class="card"><b>${{esc(x.id)}}</b> <span class="tag">${{esc(x.g)}}</span><span class="tag">${{esc(x.grp)}}</span>${{x.ex?'<span class="tag">기존 셋</span>':''}}
<audio controls preload="none" src="${{esc(x.a)}}"></audio><div class="txt">${{esc(x.t)}}</div></div>`}}
function render(){{document.getElementById('list').innerHTML=PAIRS.map(p=>{{const k=p.A.id+'|'+p.B.id,v=J[k]||'';
return `<div class="card near" style="margin-bottom:10px"><div class="meta">#${{p.i+1}} · cos primary ${{p.cp}} · verify ${{p.cv}}</div>
<div class="pair">${{side(p.A)}}${{side(p.B)}}</div><div class="judge">${{['같음','다름','모름'].map(o=>`<label><input type="radio" name="${{k}}" value="${{o}}" ${{v===o?'checked':''}}> ${{o}}</label>`).join('')}}</div></div>`}}).join('');
document.querySelectorAll('input[type=radio]').forEach(el=>el.onchange=()=>{{J[el.name]=el.value;try{{localStorage.setItem(KEY,JSON.stringify(J))}}catch(e){{}};count()}});count()}}
function count(){{document.getElementById('done').textContent=`판정 ${{Object.keys(J).length}} / ${{PAIRS.length}}`}}
document.getElementById('exp').onclick=()=>{{const out=PAIRS.map(p=>({{a:p.A.id,b:p.B.id,cos_primary:p.cp,cos_verify:p.cv,judge:J[p.A.id+'|'+p.B.id]||null}}));
const b=new Blob([JSON.stringify(out,null,1)],{{type:'application/json'}});const u=URL.createObjectURL(b);const a=document.createElement('a');a.href=u;a.download='{export}';a.click();URL.revokeObjectURL(u)}};
render();
</script></body></html>"""
    (d / page_name).write_text(page, encoding="utf-8")
