"""모니터링 페이지 HTML (한 문자열). 색·탭·카드·표·폴링 방식은 운영 중인 크롤러 모니터링 페이지
(audio-source `monitor/app.py` 의 MONITORING_HTML)를 그대로 따른다 — CSS 변수·클래스 이름도 같다.

화면 문구는 쉬운 한국어로 쓴다(작업 묶음 = 배치, 마지막 신호 = heartbeat, 실시간의 몇 배 = RTF 의 역수).
DB 에서 온 글(문장·화자 ID 등)은 전부 esc() 로 감싸 HTML 로 해석되지 않게 한다.
"""

from __future__ import annotations

PAGE_HTML = r"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>합성 모니터링</title>
  <style>
    :root {
      --bg:#0f1117; --surface:#1a1d27; --surface-2:#20242f; --border:#2d3148;
      --text:#e2e8f0; --muted:#8b93a7; --muted-dim:#5b6478;
      --green:#48bb78; --yellow:#ecc94b; --red:#fc8181; --blue:#63b3ed;
      --plat-youtube:#fc8181; --plat-podcast:#d69efc; --plat-radio:#68d391;
      --accent:#63b3ed;
    }
    *{box-sizing:border-box;margin:0;padding:0}
    body{
      background:var(--bg); color:var(--text);
      font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
      font-size:14px; line-height:1.5;
      font-variant-numeric:tabular-nums;
    }
    .page{max-width:1180px;margin:0 auto;padding:20px 24px 60px}

    .topbar{display:flex;align-items:center;gap:14px;margin-bottom:16px;flex-wrap:wrap}
    .topbar h1{font-size:16px;font-weight:700;white-space:nowrap;letter-spacing:.2px}
    .seg{display:flex;background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:3px;gap:2px}
    .seg button{background:none;border:none;color:var(--muted);font-size:12.5px;font-weight:600;
      padding:6px 14px;border-radius:6px;cursor:pointer;font-family:inherit}
    .seg button.on{background:var(--surface-2);color:var(--text)}
    /* 제목 옆 사이렌(경광등) — 색은 작업자 상태: ok 초록 · warn 노랑 · down 빨강(천천히 깜빡임) · unknown 회색 */
    .siren{display:inline-flex;vertical-align:-3px;margin-left:8px;color:var(--muted-dim);cursor:help;line-height:0}
    .siren svg{width:1.15em;height:1.15em;display:block;fill:currentColor}
    .siren.ok{color:var(--green)} .siren.warn{color:var(--yellow)} .siren.unknown{color:var(--muted-dim)}
    .siren.down{color:var(--red);animation:siren-blink 1.8s ease-in-out infinite}
    @keyframes siren-blink{0%,100%{opacity:1}50%{opacity:.35}}
    @media (prefers-reduced-motion:reduce){.siren.down{animation:none}}
    .ts{margin-left:auto;font-size:11.5px;color:var(--muted-dim)}

    .subtabs{display:flex;gap:4px;border-bottom:1px solid var(--border);margin-bottom:22px;flex-wrap:wrap}
    .subtabs button{background:none;border:none;padding:9px 4px;margin-right:22px;font-size:13px;
      color:var(--muted);cursor:pointer;border-bottom:2px solid transparent;font-family:inherit}
    .subtabs button.on{color:var(--text);font-weight:700;border-bottom-color:var(--accent)}

    h2.section-title{font-size:12px;font-weight:700;color:var(--muted);
      text-transform:uppercase;letter-spacing:.6px;margin-bottom:12px}

    .matrix{display:grid;grid-template-columns:180px 1fr 1fr;gap:1px;
      background:var(--border);border:1px solid var(--border);border-radius:10px;overflow:hidden;margin-bottom:28px}
    .matrix > div{background:var(--surface);padding:16px 18px}
    .matrix .hd{background:var(--surface-2);font-size:11px;font-weight:700;color:var(--muted);
      text-transform:uppercase;letter-spacing:.5px;display:flex;align-items:center}
    .matrix .rowlabel{display:flex;flex-direction:column;justify-content:center;gap:2px}
    .matrix .rowlabel .name{font-size:13px;font-weight:700;color:var(--text)}
    .matrix .rowlabel .hint{font-size:10.5px;color:var(--muted-dim)}
    .cell .big{font-size:26px;font-weight:800;letter-spacing:-.2px}
    .cell .big .note{font-size:13px;font-weight:700;margin-left:8px;cursor:help;
      border-bottom:1px dotted currentColor}
    .chips{display:flex;gap:6px;margin-top:11px;flex-wrap:wrap}
    .chip{display:flex;align-items:center;gap:5px;font-size:11px;font-weight:600;
      background:var(--surface-2);border:1px solid var(--border);border-radius:6px;padding:3px 8px 3px 6px}
    .dot{width:6px;height:6px;border-radius:50%;flex:none}
    .chip .v{color:var(--text)} .chip .pct{color:var(--muted-dim);font-weight:400}

    .nas-card{background:var(--surface);border:1px solid var(--border);border-radius:10px;
      padding:16px 18px;display:flex;align-items:center;gap:18px;margin-bottom:14px;flex-wrap:wrap}
    .nas-card .label{font-size:12px;font-weight:700;color:var(--muted);text-transform:uppercase;
      letter-spacing:.5px;white-space:nowrap;min-width:84px}
    .nas-track{flex:1;min-width:140px;height:10px;background:var(--surface-2);border:1px solid var(--border);
      border-radius:5px;overflow:hidden}
    .nas-fill{height:100%;background:var(--green);border-radius:5px;transition:width .3s}
    .nas-fill.warn{background:var(--yellow)} .nas-fill.danger{background:var(--red)}
    .nas-fill.blue{background:var(--accent)}
    .nas-val{font-size:13px;font-weight:700;white-space:nowrap;color:var(--text)}
    .nas-pct{font-size:11.5px;color:var(--muted);white-space:nowrap}
    .section-gap{margin-bottom:28px}

    .trend-card{background:var(--surface);border:1px solid var(--border);border-radius:10px;
      padding:18px 20px 14px}
    .trend-legend{display:flex;align-items:center;gap:16px;margin-bottom:16px;font-size:11.5px;color:var(--muted);flex-wrap:wrap}
    .trend-legend .note{margin-left:auto;color:var(--muted-dim);font-size:11px}
    .chart-wrap{position:relative;height:190px;margin-left:34px}
    .gridline{position:absolute;left:0;right:0;border-top:1px dashed var(--border)}
    .gridline .glabel{position:absolute;left:-34px;top:-7px;width:28px;text-align:right;
      font-size:10px;color:var(--muted-dim)}
    .bars{position:absolute;inset:0;display:flex;align-items:flex-end;gap:6px}
    .bar-col{flex:1;height:100%;display:flex;flex-direction:column;align-items:center;
      justify-content:flex-end;gap:4px}
    .bar-total{font-size:10px;font-weight:700;color:var(--muted);white-space:nowrap;
      transition:opacity .15s}
    .bar-col.today .bar-total{color:var(--muted-dim);font-weight:600}
    .bar-stack{width:100%;max-width:28px;display:flex;flex-direction:column;
      border-radius:3px 3px 0 0;overflow:hidden}
    .bar-seg{width:100%;transition:opacity .15s}
    .bar-col.today .bar-stack{opacity:.5;outline:1px dashed var(--muted-dim);outline-offset:1px}
    .trend-line-svg{position:absolute;inset:0;pointer-events:none;overflow:visible}
    .chart-labels{display:flex;gap:6px;margin-left:34px;margin-top:8px}
    .chart-labels .lbl{flex:1;text-align:center;font-size:10px;color:var(--muted-dim)}
    .chart-labels .lbl.today{color:var(--accent);font-weight:700}
    .spin{color:var(--muted-dim);padding:8px;font-size:12.5px}
    .err{color:var(--red);padding:8px;font-size:12.5px}

    .btn{background:var(--surface-2);border:1px solid var(--border);border-radius:6px;color:var(--text);
      font-size:12.5px;font-weight:600;padding:7px 14px;cursor:pointer;font-family:inherit}
    .btn:hover{border-color:var(--accent)}
    .btn:disabled{opacity:.55;cursor:default}
    .hint{font-size:12px;color:var(--muted-dim);margin-bottom:14px;line-height:1.65}
    .hint b{color:var(--text)}
    .tab-page{display:none}
    .tab-page.on{display:block}
    .r-dead{color:var(--red)} .r-low{color:var(--yellow)} .r-ok{color:var(--green)}

    .som-filterbar{display:flex;align-items:center;gap:10px;flex-wrap:wrap;
      background:var(--surface);border:1px solid var(--border);border-radius:10px;
      padding:14px 18px;margin-bottom:16px}
    .som-flabel{font-size:11px;color:var(--muted-dim);text-transform:uppercase;letter-spacing:.6px;margin-right:4px}
    .som-filter-btn{padding:9px 16px;border-radius:7px;border:1px solid var(--border);
      background:var(--surface-2);cursor:pointer;font-family:inherit;
      transition:background .12s ease,border-color .12s ease,box-shadow .12s ease,transform .05s ease;box-shadow:none}
    .som-filter-btn .som-stext{font-size:13px;font-weight:700;color:var(--muted)}
    .som-filter-btn:hover{border-color:var(--muted-dim)}
    .som-filter-btn:active{transform:translateY(1px)}
    .som-filter-btn.som-active{background:rgba(99,179,237,.16);border-color:var(--accent);
      box-shadow:inset 0 1px 4px rgba(0,0,0,.35)}
    .som-filter-btn.som-active .som-stext{color:var(--text)}
    .som-filter-btn:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
    .f-input{background:var(--surface-2);border:1px solid var(--border);border-radius:6px;
      color:var(--text);font-size:13px;padding:7px 10px;font-family:inherit}
    .f-input.w-sm{width:84px} .f-input.w-md{width:150px} .f-input.w-lg{width:260px}
    select.f-input{cursor:pointer}

    .som-block{background:var(--surface);border:1px solid var(--border);border-radius:10px;
      padding:20px 22px;margin-bottom:16px}
    #eta-root .som-block{margin-bottom:28px}   /* 스냅샷 상자 → 예상 도달일 제목 간격(.matrix 28px)과 같게: 예상 도달일 상자 → 추세 제목 */
    .som-block-label{font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.6px;margin:0 0 8px}
    .som-headline{display:flex;align-items:baseline;gap:10px;flex-wrap:wrap}
    .eta-grid{display:grid;grid-template-columns:1fr 1fr;gap:12px 28px;align-items:stretch}
    @media (max-width:760px){.eta-grid{grid-template-columns:1fr}}
    .eta-dates{display:flex;flex-direction:column}
    .gauge-wrap{display:flex;align-items:center;justify-content:center;gap:56px;flex-wrap:wrap}   /* 계기판 + 오른쪽 숫자 */
    .eta-dates .eta-body{flex:1;display:flex;flex-direction:column;justify-content:center;align-items:center}   /* 블록을 칸의 위아래·좌우 가운데에 */
    .eta-dates .eta-inner{text-align:left}   /* 블록 안의 줄들은 왼쪽 정렬로 줄을 맞춘다 */
    .som-headline .som-num{font-size:38px;font-weight:700;line-height:1;font-variant-numeric:tabular-nums;color:var(--text)}
    .som-headline .som-num .som-unit{font-size:17px;font-weight:600;color:var(--muted);margin-left:2px}
    .som-pct-pill{font-size:11px;font-weight:600;color:var(--muted-dim);background:var(--surface-2);
      border:1px solid var(--border);border-radius:20px;padding:2px 9px;font-variant-numeric:tabular-nums;white-space:nowrap}
    .som-pct-pill.ok{color:var(--green);border-color:rgba(72,187,120,.5)}
    .som-pct-pill.bad{color:var(--red);border-color:rgba(252,129,129,.5)}
    .som-pct-pill.warn{color:var(--yellow);border-color:rgba(236,201,75,.5)}
    .som-foot-note{font-size:11.5px;color:var(--muted-dim);border-top:1px dashed var(--border);
      margin-top:18px;padding-top:12px;line-height:1.65}
    .som-plat-divider{display:flex;align-items:center;gap:8px;margin:18px 0 14px}
    .som-plat-divider::before,.som-plat-divider::after{content:"";flex:1;height:1px;background:var(--border)}
    .som-plat-divider span{font-size:10.5px;color:var(--muted-dim);text-transform:uppercase;letter-spacing:.6px;white-space:nowrap}
    .som-loading{font-size:13px;color:var(--muted-dim);padding:40px 0;text-align:center}

    .som-seg-tbl{width:100%;border-collapse:collapse;background:var(--bg);border-radius:6px;overflow:hidden}
    .som-seg-tbl th{font-size:10px;color:var(--muted);text-transform:uppercase;padding:6px 8px;text-align:left;white-space:nowrap}
    .som-seg-tbl td{padding:8px;border-bottom:1px solid var(--border);font-size:12.5px;vertical-align:top}
    .som-seg-tbl audio{width:210px;height:30px}
    .som-seg-flag{display:inline-block;font-size:10.5px;padding:1px 6px;border-radius:3px;margin:0 3px 3px 0;
      background:var(--surface-2);color:var(--muted)}
    .som-seg-flag.bad{background:rgba(252,129,129,.15);color:var(--red)}
    .som-seg-flag.warn{background:rgba(236,201,75,.15);color:var(--yellow)}
    .som-seg-flag.ok{background:rgba(72,187,120,.15);color:var(--green)}
    .mono{font-family:monospace;font-size:11.5px}
    .txt{max-width:420px;line-height:1.55}
    .muted{color:var(--muted-dim)}
    .pager{display:flex;align-items:center;gap:10px;margin:14px 0;font-size:12px;color:var(--muted)}
    .stat-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:0 14px;margin-bottom:2px}
    .stat-grid>div{margin-bottom:0}
    .qbox .q-top.q-top-c{display:flex;flex-direction:column}   /* 전화음 박스: 제목은 맨 위 그대로, 남는 칸(.q-center)에 큰 숫자를 상하·좌우 가운데로 */
    .qbox .q-center{flex:1;display:flex;align-items:center;justify-content:center}
    .stat-grid>.qbox{display:grid;grid-row:span 3;grid-template-rows:subgrid;margin-bottom:14px}   /* 품질 박스 = 3줄(위: 제목+그림 · 가운데: 최소·중간·최대 / 설명 · 아래: 보조 글) — 같은 행의 박스는 줄 높이를 공유(subgrid)해 가운데 줄이 항상 같은 높이 */
    .stat-big{font-size:30px;font-weight:700;font-variant-numeric:tabular-nums;color:var(--text);line-height:1.1}
    .stat-big .u{font-size:14px;font-weight:600;color:var(--muted);margin-left:3px}
    .stat-help{font-size:12px;color:var(--muted-dim);margin-top:8px;line-height:1.5;cursor:help}   /* 옆 박스의 .stat-row(12px · 행간 1.5 · 위 여백 8px)와 같은 줄 높이 */
    .stat-sub{font-size:12px;color:var(--muted);margin-top:6px;line-height:1.6}
    .stat-row{display:flex;flex-wrap:wrap;gap:4px 14px;margin-top:8px;font-size:12px;color:var(--muted)}
    .stat-row b{color:var(--text);font-variant-numeric:tabular-nums}
    .stackbar{display:flex;height:9px;border-radius:3px;overflow:hidden;background:var(--surface-2)}
    .stackbar span{display:block;height:100%}
    .hist{display:flex;align-items:flex-end;gap:2px;height:96px;margin-top:6px}
    .hist .hc{flex:1;display:flex;flex-direction:column;justify-content:flex-end;align-items:center;height:100%;min-width:0}
    .hist .hc i{display:block;width:100%;background:var(--ss-accent, var(--blue));border-radius:2px 2px 0 0;min-height:1px}
    .hist .hc em{font-style:normal;font-size:9.5px;color:var(--muted-dim);line-height:1.3;white-space:nowrap}
    .stat-top{display:grid;grid-template-columns:auto var(--ss-w, minmax(calc((100% - 178px) / 2),max-content));justify-content:space-between;column-gap:28px;row-gap:10px;align-items:start;margin-bottom:28px;padding:14px 33px}
    .stat-top-l{min-width:150px;grid-column:1;grid-row:1;align-self:stretch;display:flex;flex-direction:column;justify-content:center}   /* 화자 수 칸 = 첫 줄(성별 묶음) 높이, 그 안에서 세로 가운데 */
    .stat-top-l .stat-big{font-size:38px;line-height:1;align-self:flex-start;position:relative;transform:translate(var(--ss-dx,0px),var(--ss-dy,0px))}   /* 숫자만 JS 가 잰 거리만큼 옮긴다(transform 은 배치에 영향이 없어 라벨은 그대로). */
    /* 상태 탭 「예상 도달일」 날짜(.som-headline .som-num)와 같은 38px, 단위는 .som-unit 과 같은 17px */
    .stat-top-l .stat-big .u{font-size:17px}
    .stat-src{position:absolute;top:100%;left:50%;transform:translateX(-50%);margin-top:6px;width:max-content;max-width:var(--ss-srcw, 260px);text-align:center;font-size:11.5px;font-weight:400;line-height:1.5;color:var(--muted)}   /* 숫자 아래 출처별 명수 — absolute 라 배치(「화자 수」 라벨 위치)에 영향이 없고, 숫자와 함께 옮겨진다 */
    .stat-src .src-item{white-space:nowrap}
    .stat-src b{color:var(--text);font-weight:600;font-variant-numeric:tabular-nums}
    .stat-src .dot{display:inline-block;margin-right:4px;vertical-align:middle}
    .sb-note{font-size:11px;color:var(--muted-dim)}
    .stat-top-r{display:contents}   /* 막대 묶음 둘을 박스 격자의 오른쪽 열(첫 줄=성별, 둘째 줄=출처)에 직접 놓는다. 오른쪽 열은 박스 오른쪽 끝, 화자 수와의 사이가 빈 간격 */
    .stat-top-r .sb{grid-column:2;min-width:0}
    .stat-top-r .sb:first-child{align-self:center}   /* 성별 묶음도 첫 줄에서 세로 가운데 → 화자 수와 세로 중심이 같다 */
    @media (max-width:760px){.stat-top{grid-template-columns:minmax(0,1fr);padding:14px 22px}.stat-top-l,.stat-top-r .sb{grid-column:1;grid-row:auto}.stat-top-l .stat-big{transform:none}}
    .sb-label{font-size:11.5px;color:var(--muted);margin-bottom:6px}
    .sb-legend{display:flex;flex-wrap:wrap;gap:4px 18px;margin-top:4px;font-size:12px;color:var(--muted)}
    .sb-legend-age{gap:4px 12px}   /* 나이 범례(8칸)는 명수만이라 평소 한 줄(막대 폭 안) — 아주 길어질 때만 줄바꿈하는 안전장치로 flex-wrap 은 그대로 둔다 */
    .sb-item{white-space:nowrap}
    .sb-item b{color:var(--text);font-variant-numeric:tabular-nums}
    .sb-item .dot{display:inline-block;margin-right:5px;vertical-align:middle}
    .som-block.ss-quality{background:var(--bg);padding:12px 12px 0}   /* 칩 + 품질 박스 3개를 감싸는 바깥 박스: 얇은 테두리·한 톤 어두운 바탕만(안쪽 박스 3개는 기존 모양 그대로) */
    .ss-chips{display:flex;align-items:center;gap:16px;flex-wrap:wrap;margin-bottom:6px;font-size:11.5px;color:var(--muted)}
    .ss-chips-note{font-size:11px;color:var(--muted-dim);margin-bottom:14px}
    .ss-chip{display:flex;align-items:center;gap:5px;background:none;border:1px solid transparent;border-radius:6px;padding:3px 8px;font-size:11.5px;color:var(--muted);cursor:pointer;font-family:inherit}
    .ss-chip:hover{background:var(--surface-2)}
    .ss-chip.is-active{background:var(--surface-2);border-color:var(--chip, var(--border));box-shadow:inset 0 0 0 1px var(--chip, transparent);color:var(--text);font-weight:700}   /* 눌린 칩: 그 출처 색 테두리 */
    .q-center .stat-big{white-space:nowrap}   /* 큰 % 와 옆 명수를 한 덩어리로(가운데 정렬 기준) */
    .ss-quality .stat-big .cnt{font-size:14px;font-weight:600;color:var(--muted);margin-left:6px}   /* 큰 숫자 옆 작은 명수 「(97명)」 — 색은 출처 색과 무관 */
    .ss-quality .stat-big{color:var(--ss-accent, var(--text))}   /* 출처를 고르면 품질 박스의 막대(.hist)·큰 숫자가 그 출처 색(--ss-accent), 전체면 원래 색 */
    .ss-chip.is-empty{opacity:.45}
    .ls-prow{overflow:hidden;margin-bottom:8px}   /* 잘라내는 상자: 줄 맨 앞으로 내려온 그룹의 왼쪽 구분자는 .ls-line 의 음수 margin 으로 이 상자 밖으로 밀려 잘린다(CSS 만) */
    .ls-line{display:flex;align-items:center;flex-wrap:wrap;row-gap:8px;margin-left:-20px}   /* 칩 한 줄 흐름. 왼쪽 -20px = 그룹 왼쪽 여백 20px 만큼 상자 밖으로 */
    .ls-prow .som-flabel{min-width:44px;font-weight:700;color:var(--text)}   /* 라벨(출처·성별·나이·정렬): 굵게 + 가장 밝은 글자색 — 칩 글씨(muted)와 구분 */
    .ls-prow [data-ls-phone]{font-weight:700;color:var(--text)}   /* 「전화음만 보기」 토글: 글자색·굵기만 라벨과 같게(눌린 모양 .is-active 는 그대로) */
    .ls-grp{position:relative;display:flex;align-items:center;gap:10px;flex-wrap:nowrap;white-space:nowrap;padding-left:20px}   /* 그룹(왼쪽 구분자 + 라벨 + 칩): 한 덩어리로 줄바꿈. 왼쪽 여백 20px 안에 구분자가 앉는다 */
    .ls-sep{position:absolute;left:9px;top:50%;margin-top:-11px;width:2px;height:22px;background:var(--muted)}   /* 그룹 왼쪽 여백 한가운데(앞 그룹과 9px · 라벨과 9px)에 놓인 세로선(글자 | 아님) — 흐린 칩(0명)보다 확실히 밝은 --muted(#8b93a7, 칩 상자 배경 #1a1d27 대비 5.47:1) */
    tr.ls-row{cursor:pointer}
    tr.ls-row:hover td{background:var(--surface-2)}
    tr.ls-row.is-sel td{background:var(--surface-2)}
    tr.ls-row.is-sel td:first-child{box-shadow:inset 3px 0 0 var(--accent)}   /* 선택한 행: 배경 + 왼쪽 막대 */
    .ls-scroll{--ls-head:30px;--ls-row:45px;max-height:calc(var(--ls-head) + 5 * var(--ls-row));overflow-y:auto}   /* 목록 높이 = 머리글 + 행 5개(행 45px = 칸 44px + 줄 1px), 안에서 스크롤 */
    .ls-scroll .som-seg-tbl th{position:sticky;top:0;z-index:1;height:30px;background:var(--bg);white-space:nowrap}   /* 머리글 고정 */
    .ls-scroll .som-seg-tbl td{height:44px;padding:0 8px;vertical-align:middle;white-space:nowrap}      /* 행은 한 줄(높이 고정) */
    .ls-scroll .ls-reftxt{max-width:240px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}      /* 참조 문장 한 줄 말줄임(전체는 title) */
    .ls-scroll audio{width:180px;height:28px;display:block}
    .ls-sent-tbl td.txt{max-width:none;width:100%;white-space:normal;line-height:1.6}   /* 합성 문장 목록: 문장은 줄바꿈 허용(높이 고정 없음) */
    .binbar{display:flex;height:8px;width:120px;border-radius:4px;overflow:hidden;background:var(--surface-2)}
    .binbar span{display:block;height:100%}
    .hist-axis{display:flex;justify-content:space-between;font-size:10.5px;color:var(--muted-dim);margin-top:3px}

    .daemon-node-title{font-size:14px;font-weight:700;margin:18px 0 10px;color:var(--text)}
    .daemon-node-title:first-child{margin-top:0}
    .daemon-gpu-title{font-size:11px;color:var(--muted);letter-spacing:.03em;margin:12px 0 6px}
    .daemon-gpu-title b{color:var(--text);text-transform:uppercase}
    .daemon-row{display:flex;flex-wrap:wrap;gap:12px;margin-bottom:4px}
    .daemon-gpus{display:grid;grid-template-columns:repeat(2,max-content);column-gap:12px;justify-content:start}   /* GPU 2개씩 한 줄 — GPU 사이 간격 = 카드 사이 간격(12px) */
    @media (max-width:760px){.daemon-gpus{grid-template-columns:max-content}}
    .daemon-box{background:var(--surface);border:1px solid var(--border);border-radius:10px;
      padding:12px 16px;width:236px;color:var(--text)}
    .daemon-box .dbx-head{display:flex;align-items:center;gap:7px;font-size:12px;font-weight:700;margin-bottom:7px}
    .dbx-dot{width:8px;height:8px;border-radius:50%;flex:none}
    .dbx-dot.green{background:var(--green);box-shadow:0 0 6px rgba(72,187,120,.8)}
    .dbx-dot.stall{background:var(--yellow);box-shadow:0 0 6px rgba(236,201,75,.8)}
    .dbx-dot.dead{background:var(--red);box-shadow:0 0 6px rgba(252,129,129,.8)}
    .dbx-dot.idle,.dbx-dot.starting,.dbx-dot.stopping{background:var(--yellow);box-shadow:0 0 6px rgba(236,201,75,.8)}
    .dbx-dot.stopped{background:var(--muted-dim)}
    .daemon-box.dead{border-color:rgba(252,129,129,.6)}
    .daemon-box.stall{border-color:rgba(236,201,75,.5)}
    .dbx-sub{font-size:11px;color:var(--muted-dim);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
    .dbx-status{color:var(--green)}
    .dbx-status.stall{color:var(--yellow)}
    .dbx-status.dead{color:var(--red);font-weight:700}
    .dbx-status.idle,.dbx-status.starting,.dbx-status.stopping{color:var(--yellow)}
    .dbx-status.stopped{color:var(--muted-dim)}
    .dbx-sub.dead{color:var(--red);font-weight:700}
    .daemon-empty{color:var(--muted-dim);font-size:12px;padding:20px 0}
    label.chk{display:flex;align-items:center;gap:6px;font-size:12px;color:var(--muted);cursor:pointer}
    .chip-btn{cursor:pointer;font-family:inherit;color:inherit}
    .chip-btn:hover{border-color:var(--accent)}
    .btn.primary{background:rgba(99,179,237,.16);border-color:var(--accent)}
    .btn.sm{font-size:12px;padding:4px 10px}
    .fl-msg{background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:10px 14px;margin-bottom:14px;font-size:12.5px}
    .fl-msg.bad{border-color:rgba(252,129,129,.6);color:var(--red)}
    .modal-back{position:fixed;inset:0;background:rgba(0,0,0,.55);display:flex;align-items:center;justify-content:center;z-index:50}
    .modal-box{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:22px 24px;width:min(440px,92vw)}
    .modal-box h3{font-size:15px;margin-bottom:10px}
    .modal-box p{font-size:13px;color:var(--muted);line-height:1.65;margin-bottom:12px}
    .modal-box .f-input{width:100%}
    .modal-actions{display:flex;justify-content:flex-end;gap:8px;margin-top:16px}
  </style>
</head>
<body>
<div class="page">
  <div class="topbar">
    <h1>🔊 합성 모니터링<span class="siren unknown" id="hc-work" role="img" title="작업자 상태 확인 중" aria-label="작업자 상태 확인 중"><svg viewBox="0 0 24 24" aria-hidden="true" focusable="false"><path d="M5 18a7 7 0 0 1 14 0z"/><rect x="3" y="19" width="18" height="3" rx="1"/></svg></span></h1>
    <div class="seg" id="src-seg" style="display:none"></div>
    <div class="ts" id="ts">—</div>
  </div>

  <div class="err" id="banner" style="display:none"></div>

  <div class="subtabs" id="subtabs">
    <button class="on" data-tab="status">상태</button>
    <button data-tab="workers">데몬 상태</button>
    <button data-tab="spstat">Speaker 현황</button>
    <button data-tab="listen">들어보기</button>
    <button data-tab="failures">실패</button>
  </div>

  <!-- ───────── 상태 ───────── -->
  <div class="tab-page on" id="page-status">
    <h2 class="section-title">스냅샷</h2>
    <div class="matrix" id="matrix">
      <div class="hd"></div><div class="hd">전체 누적</div><div class="hd">오늘 (00:00 KST~)</div>
      <div class="rowlabel"><div class="name">총 생성 음성<br>Duration</div></div>
      <div class="cell"><div class="spin">로딩중...</div></div><div class="cell"><div class="spin">로딩중...</div></div>
      <div class="rowlabel"><div class="name">문장(발화) 수</div></div>
      <div class="cell"><div class="spin">로딩중...</div></div><div class="cell"><div class="spin">로딩중...</div></div>
      <div class="rowlabel"><div class="name">총 생성 크기</div></div>
      <div class="cell"><div class="spin">로딩중...</div></div><div class="cell"><div class="spin">로딩중...</div></div>
    </div>
    <div id="text-warn" style="display:none;margin-top:10px;color:var(--red);font-size:12.5px;font-weight:700"></div>

    <h2 class="section-title">마감 예상 — 지금 속도가 이어진다면</h2>
    <div id="eta-root"><div class="spin">로딩중...</div></div>

    <h2 class="section-title">추세 — 최근 14일 일별 생성 음성 duration</h2>
    <div class="trend-card">
      <div class="trend-legend" id="trend-legend"></div>
      <div class="chart-wrap" id="chart-wrap">
        <div class="gridline" style="top:0"><span class="glabel" id="grid-max">—</span></div>
        <div class="gridline" style="top:50%"><span class="glabel" id="grid-mid">—</span></div>
        <div class="gridline" style="top:100%"><span class="glabel">0h</span></div>
        <div class="bars" id="chart-bars"><div class="spin">로딩중...</div></div>
        <svg class="trend-line-svg" id="trend-line-svg"></svg>
      </div>
      <div class="chart-labels" id="chart-labels"></div>
    </div>
  </div>

  <!-- ───────── 데몬 상태 (합성 데몬만) ───────── -->
  <div class="tab-page" id="page-workers">
    <div id="daemon-grid"><div class="spin">로딩중...</div></div>
  </div>


  <!-- ───────── 실패 ───────── -->
  <div class="tab-page" id="page-failures">
    <div class="fl-msg bad" id="fl-trunc" style="display:none"></div>
    <div class="som-filterbar" id="fl-summary"><span class="spin">로딩중...</span></div>
    <div class="som-filterbar">
      <span class="som-flabel">분류</span>
      <select class="f-input" id="fl-kind"><option value="">전체</option></select>
      <span class="som-flabel">재시도 상태</span>
      <select class="f-input" id="fl-state">
        <option value="">전체</option><option value="need">재시도 필요</option><option value="running">재시도 중</option>
        <option value="failed">재시도 실패</option><option value="refused">재시도 불가</option>
        <option value="accepting">채택 중</option><option value="succeeded">재시도 성공</option><option value="accepted">채택됨</option>
      </select>
      <span class="som-flabel">기간</span>
      <select class="f-input" id="fl-period">
        <option value="all">전체</option><option value="today">오늘</option><option value="7d">최근 7일</option>
      </select>
      <button class="btn" id="fl-reload">다시 불러오기</button>
      <span class="som-flabel" id="fl-count"></span>
    </div>
    <div class="hint" id="fl-hint">
      처리할 실패 목록입니다. <b>어떤 문장이 어떤 이유로</b> 실패했는지 보고, <b>재시도</b>를 누르면 같은 화자·같은 문장으로 다시 합성합니다.
      「재시도 필요」「재시도 실패」인 문장만 다시 요청할 수 있습니다.
    </div>
    <div class="som-filterbar" id="fl-bulk" style="display:none">
      <label class="chk"><input type="checkbox" id="fl-all"> 이 쪽에서 다시 요청할 수 있는 문장 모두 선택</label>
      <button class="btn primary" id="fl-retry-sel" disabled>선택 재시도</button>
      <button class="btn" id="fl-accept-sel" style="display:none" disabled>선택 채택</button>
      <span class="som-flabel" id="fl-sel-count"></span>
    </div>
    <div class="fl-msg" id="fl-msg" style="display:none"></div>
    <div id="fl-result"><div class="som-loading">불러오는 중...</div></div>
    <div class="modal-back" id="fl-modal" style="display:none">
      <div class="modal-box" role="dialog" aria-modal="true" aria-labelledby="fl-modal-title">
        <h3 id="fl-modal-title">다시 합성할까요?</h3>
        <p id="fl-modal-msg"></p>
        <label class="som-flabel" for="fl-who">요청자 이름</label>
        <input class="f-input" id="fl-who" maxlength="64" placeholder="이름 (비우면 접속 주소(IP)로 기록됩니다)">
        <div class="modal-actions">
          <button class="btn" id="fl-modal-cancel">취소</button>
          <button class="btn primary" id="fl-modal-ok">다시 합성 요청</button>
        </div>
      </div>
    </div>
  </div>

  <!-- ───────── Speaker 현황 ───────── -->
  <div class="tab-page" id="page-spstat">
    <div id="ss-result"><div class="som-loading">불러오는 중...</div></div>
  </div>

  <!-- ───────── 들어보기 ───────── -->
  <div class="tab-page" id="page-listen">
    <div class="som-block"><div id="ls-pick"></div></div>
    <div id="ls-spk-result"><div class="som-loading">불러오는 중...</div></div>
    <div id="ls-sent">
      <div class="som-block">
        <p class="som-block-label" id="ls-sent-head">화자를 선택하세요</p>
        <div id="ls-sent-ctl"></div>
        <div id="ls-result"></div>
        <div id="ls-sent-pager"></div>
      </div>
    </div>
  </div>

</div>

<script>
(function(){
var SRC = '';                 // '' = 전체 소스
var SOURCES = [];
var curTab = 'status';

function $(id){ return document.getElementById(id); }
function esc(s){ return String(s == null ? '' : s).replace(/[&<>"']/g, function(c){
  return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]; }); }
function num(n, d){ return (n == null || isNaN(n)) ? '—' : Number(n).toLocaleString('ko-KR', {maximumFractionDigits: d == null ? 1 : d, minimumFractionDigits: d == null ? 0 : d}); }
function fpct(r, d){ return r == null ? '—' : num(r * 100, d == null ? 1 : d) + '%'; }
function fdur(sec){
  if (sec == null) return '—';
  sec = Math.round(sec);
  if (sec < 60) return sec + '초';
  if (sec < 3600) return Math.floor(sec / 60) + '분 ' + (sec % 60) + '초';
  if (sec < 86400) return Math.floor(sec / 3600) + '시간 ' + Math.floor((sec % 3600) / 60) + '분';
  return Math.floor(sec / 86400) + '일 ' + Math.floor((sec % 86400) / 3600) + '시간';
}
function fbytes(b){
  if (b == null) return '—';
  var u = ['B', 'KB', 'MB', 'GB', 'TB', 'PB'], i = 0;
  while (b >= 1024 && i < u.length - 1){ b /= 1024; i++; }
  return num(b, i >= 3 ? 2 : 0) + ' ' + u[i];
}
function qs(path, params){
  var p = [];
  if (SRC) p.push('source=' + encodeURIComponent(SRC));
  for (var k in (params || {})){ if (params[k] !== '' && params[k] != null) p.push(k + '=' + encodeURIComponent(params[k])); }
  return path + (p.length ? '?' + p.join('&') : '');
}
function getJSON(url){
  return fetch(url).then(function(r){
    return r.json().then(function(j){
      if (!r.ok) throw new Error(j.error || ('HTTP ' + r.status));
      var b = $('banner');
      if (j.errors && j.errors.length){ b.style.display = ''; b.textContent = '일부 소스를 읽지 못했습니다: ' + j.errors.map(function(e){ return e.source + ' — ' + e.error; }).join(' / '); }
      else if (j.errors) { b.style.display = 'none'; }
      return j; });
  });
}
function chip(color, label, value){
  return '<span class="chip"><span class="dot" style="background:' + color + '"></span>' + esc(label) +
    ' <span class="v">' + value + '</span></span>';
}
function chipBtn(color, label, value, attrs, tip){
  return '<button type="button" class="chip chip-btn" ' + attrs + ' title="' + esc(tip || '') + '"><span class="dot" style="background:' + color + '"></span>' +
    esc(label) + ' <span class="v">' + value + '</span></button>';
}
function stamp(){
  $('ts').textContent = '갱신: ' + new Date().toLocaleString('ko-KR',
    {timeZone: 'Asia/Seoul', year: 'numeric', month: '2-digit', day: '2-digit',
     hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false}) + ' KST';
}
// 재생 중 다른 오디오를 재생하면 기존 것 정지 (크롤러 페이지와 동일)
document.addEventListener('play', function(e){
  document.querySelectorAll('audio').forEach(function(a){ if (a !== e.target) a.pause(); });
}, true);

/* ───────── 상단: 소스 선택 + 사이렌(합성 데몬 상태) ───────── */
// 합성 데몬(role=synth)만 센다: 끊김 하나라도 → 빨강(down, 깜빡임), 멈춘 듯함·쉬는 중(시작·멈추는 중 포함) 하나라도 → 노랑(warn),
// 전부 일하는 중 → 초록(ok), 살아 있는 합성 데몬이 없거나 DB 연결 실패 → 회색(unknown). 멈춤(stopped)은 세지 않는다.
// 계획 데몬(planner)은 끊김(dead)일 때만 빨강에 반영한다(그 밖의 상태는 색에 영향 없음).
var WORK_DOT = {cls: 'unknown', tip: '합성 데몬 상태 확인 중'}, DB_TIP = '';
function sirenCounts(d){
  var t = {green: 0, stall: 0, dead: 0, idle: 0, starting: 0, stopping: 0, planner_dead: 0};
  ((d && d.nodes) || []).forEach(function(n){ n.gpus.forEach(function(g){ g.procs.forEach(function(p){
    if (p.role === 'synth'){ if (t[p.status] != null) t[p.status]++; }
    else if (p.role === 'planner' && p.status === 'dead') t.planner_dead++;
  }); }); });
  return t;
}
function workDot(t){
  var wait = (t.stall || 0) + (t.idle || 0) + (t.starting || 0) + (t.stopping || 0);
  var cls = ((t.dead || 0) > 0 || (t.planner_dead || 0) > 0) ? 'down' : wait > 0 ? 'warn' : (t.green || 0) > 0 ? 'ok' : 'unknown';
  var tip = '합성 데몬: 일하는 중 ' + (t.green || 0) + ' · 쉬는 중 ' + ((t.idle || 0) + (t.starting || 0) + (t.stopping || 0)) +
    ' · 멈춘 듯함 ' + (t.stall || 0) + ' · 끊김 ' + (t.dead || 0) + ((t.planner_dead || 0) > 0 ? ' · 계획 데몬 끊김' : '') +
    (cls === 'unknown' ? ' — 살아 있는 합성 데몬이 없습니다' : '');
  return {cls: cls, tip: tip};
}
function paintDot(){
  var el = $('hc-work'), tip = WORK_DOT.tip + (DB_TIP ? ' / ' + DB_TIP : '');
  el.className = 'siren ' + WORK_DOT.cls;
  el.title = tip;
  el.setAttribute('aria-label', tip);
}
function setWorkDot(daemons){ WORK_DOT = workDot(sirenCounts(daemons)); paintDot(); }
function loadWorkDot(){
  getJSON(qs('/api/monitoring/daemons')).then(setWorkDot)
    .catch(function(e){ WORK_DOT = {cls: 'unknown', tip: '데몬 상태를 읽지 못했습니다: ' + e.message}; paintDot(); });
}
function loadHealth(){
  getJSON('/api/monitoring/health').then(function(h){
    SOURCES = h.sources;
    var view = SOURCES.filter(function(s){ return !SRC || s.name === SRC; });
    var down = view.filter(function(s){ return !s.db_ok; });
    DB_TIP = down.length ? 'DB 연결 실패: ' + down.map(function(s){ return (SOURCES.length > 1 ? s.name + ' ' : '') + (s.error || ''); }).join(', ') :
      view.map(function(s){ return 'DB 연결 정상 (' + s.latency_ms + ' ms, 구조 v' + (s.schema_version == null ? '?' : s.schema_version) + ')' +
        (s.read_only === false ? ' — 주의: 쓰기 권한이 있는 계정입니다. 읽기 전용 계정(DB_RO_*)을 쓰세요' : ''); }).join(', ');
    if (down.length) WORK_DOT = {cls: 'unknown', tip: '데몬 상태를 알 수 없음'};
    // 소스가 하나면 단추·테두리 없이 제목 옆 사이렌만, 여럿이면 소스 고르기 단추를 보인다(사이렌은 고른 범위 기준)
    var html = '';
    if (SOURCES.length > 1){
      html += '<button data-src="" class="' + (SRC === '' ? 'on' : '') + '">전체</button>';
      SOURCES.forEach(function(s){ html += '<button data-src="' + esc(s.name) + '" class="' + (SRC === s.name ? 'on' : '') + '">' + esc(s.name) + '</button>'; });
    }
    $('src-seg').innerHTML = html;
    $('src-seg').style.display = SOURCES.length > 1 ? '' : 'none';
    paintDot();
    $('src-seg').querySelectorAll('button[data-src]').forEach(function(b){
      b.addEventListener('click', function(){
        SRC = b.dataset.src; loadHealth(); loadWorkDot(); refresh(true);
      });
    });
  }).catch(function(){ WORK_DOT = {cls: 'unknown', tip: '데몬 상태를 알 수 없음'}; DB_TIP = '연결 확인 실패'; paintDot(); });
}

/* ───────── 상태 탭 ───────── */
var DAYS = [], SCALE_MAX = 10;

function failTip(d, head){
  // 실패 칸 마우스 설명: 새 정의(아직 해결 안 된 실패) + 재시도로 성공한 문장은 빠진다 + 기준이 달라지는 경우(옛 값·잘림)
  return head + '. 재시도로 성공하거나 다시 요청한 뒤 새 실패로 대체된 문장은 빠집니다(문장당 한 줄). 실패한 문장은 오디오가 없어 시간에 들어가지 않습니다.' +
    (d.open_fail_basis === 'legacy' ? ' ※ 실패 목록 표가 없는 DB 라 집계표의 누적 시도 값(재시도 전 실패 포함)을 대신 보입니다.' :
      d.open_fail_basis === 'mixed' ? ' ※ 일부 소스는 실패 목록 표가 없어 그 소스는 누적 시도 값을 더했습니다.' : '') +
    (d.open_fail_truncated ? ' ※ 실패가 너무 많아 최근 일부만 계산한 수입니다(숫자 뒤 +).' : '');
}
function renderMatrix(d){
  var c = document.querySelectorAll('#matrix .cell');
  c[0].innerHTML = '<div class="big">' + num(d.synth_h, 1) + '시간' +
    '<span class="note" style="color:var(--accent)" title="목표 ' + num(d.target_h, 0) + '시간 대비 지금까지 만든 오디오 duration의 합">(목표의 ' +
    (d.synth_pct == null ? '—' : num(d.synth_pct, 2)) + '%)</span></div>';
  c[1].innerHTML = '<div class="big">+' + num(d.today_h, 1) + '시간</div>';
  // 「실패」 = 아직 해결 안 된 실패(실패 탭 기본 보기와 같은 수). 재시도로 성공하면 빠진다. 누적 시도 기준 옛 값(utt_fail·fail_rate)은 감사용으로 API 에만 남는다.
  var fr = d.open_fail_rate;
  c[2].innerHTML = '<div class="big">' + num(d.utt_ok, 0) +
    '<span class="note" style="color:' + (fr != null && fr > 0.05 ? 'var(--red)' : 'var(--green)') +
    '" title="' + esc(failTip(d, '실패율 = 아직 해결 안 된 실패 ÷ (성공 + 아직 해결 안 된 실패)')) + '">(실패율 ' + fpct(fr) + ')</span></div>' +
    '<div class="chips">' + chipBtn('var(--red)', '실패', num(d.open_fail, 0) + '건' + (d.open_fail_truncated ? '+' : ''), 'data-goto-fail="all"', failTip(d, '아직 해결 안 된 실패 — 누르면 실패 탭으로 이동합니다')) + '</div>';
  var tf = d.today_open_fail_rate;
  c[3].innerHTML = '<div class="big">+' + num(d.today_utt_ok, 0) +
    '<span class="note" style="color:' + (tf != null && tf > 0.05 ? 'var(--red)' : 'var(--green)') +
    '" title="' + esc(failTip(d, '오늘 실패율 = 오늘 아직 해결 안 된 실패 ÷ (오늘 성공 + 오늘 아직 해결 안 된 실패)')) + '">(실패율 ' + fpct(tf) + ')</span></div>' +
    '<div class="chips">' + chipBtn('var(--red)', '실패', num(d.today_open_fail, 0) + '건' + (d.open_fail_truncated ? '+' : ''), 'data-goto-fail="today"', failTip(d, '오늘 아직 해결 안 된 실패 — 누르면 실패 탭으로 이동합니다 (오늘 실패만)')) + '</div>';
  c[4].innerHTML = '<div class="big">' + fbytes(d.file_bytes) + '</div><div class="chips">' +
    (d.est_final_bytes == null ? '' : '<span title="지금까지 시간당 평균 ' + fbytes(d.bytes_per_h) + ' 기준 추정">' +
      chip('var(--muted-dim)', '목표 도달 시 약', fbytes(d.est_final_bytes)) + '</span>') + '</div>';
  c[5].innerHTML = '<div class="big">+' + fbytes(d.today_bytes || 0) + '</div>';
  renderTextWarn(d.texts || {});
}
function renderTextWarn(t){
  // 받은 텍스트 이상 신호만 보인다 — 무효(읽을 수 없거나 합성 불가능한 줄을 지나간 횟수)·버림(어디에도 안 잡힌 줄, 구조상 0)·소진 화자
  var msgs = [];
  if (t.invalid > 0) msgs.push('쓸 수 없는 줄을 지나간 횟수 ' + num(t.invalid, 0));
  if (t.discarded > 0) msgs.push('버려진 텍스트 ' + num(t.discarded, 0) + '줄 — 0 이어야 합니다(planner 확인 필요)');
  if (t.exhausted_speakers > 0) msgs.push('새 문장이 없어 멈춘 화자 ' + num(t.exhausted_speakers, 0) + '명');
  var el = $('text-warn');
  el.textContent = msgs.length ? '⚠ ' + msgs.join(' · ') : '';
  el.style.display = msgs.length ? 'block' : 'none';
}
function tooltip(d){
  return d.date + (d.today ? '(오늘, 진행중)' : '') + ' · ' + num(d.synth_h, 1) + '시간 · 실패율 ' + fpct(d.fail_rate);
}
function renderBars(){
  // 전체 합계 한 색 — 인프라별로 나눠 그리지 않는다(같은 인프라에서만 돌린다)
  $('chart-bars').innerHTML = DAYS.map(function(d){
    var segs = '<div class="bar-seg" style="flex:1;background:var(--accent)"></div>';
    var pct = (d.synth_h / SCALE_MAX * 100).toFixed(1);
    return '<div class="bar-col' + (d.today ? ' today' : '') + '" title="' + esc(tooltip(d)) + '">' +
      '<span class="bar-total">' + num(d.synth_h, 1) + 'h</span>' +
      '<div class="bar-stack" style="height:' + pct + '%">' + segs + '</div></div>';
  }).join('');
  $('chart-labels').innerHTML = DAYS.map(function(d){
    return '<span class="lbl' + (d.today ? ' today' : '') + '">' + d.label + (d.today ? '(오늘)' : '') + '</span>'; }).join('');
}
var DEFAULT_NOTE = '오늘(점선 테두리)은 아직 진행중인 값이라 낮게 보일 수 있음';
function renderLegend(){
  $('trend-legend').innerHTML = '<span class="note">' + DEFAULT_NOTE + '</span>';
}
function loadStatus(){
  loadEta();
  getJSON(qs('/api/monitoring/snapshot')).then(renderMatrix).catch(function(e){
    document.querySelectorAll('#matrix .cell').forEach(function(c){ c.innerHTML = '<div class="err">오류: ' + esc(e.message) + '</div>'; });
  });
  getJSON(qs('/api/monitoring/daily', {days: 14})).then(function(d){
    DAYS = d.days;
    var mx = DAYS.reduce(function(m, x){ return Math.max(m, x.synth_h); }, 1);
    SCALE_MAX = Math.max(mx * 1.25, 1);
    $('grid-max').textContent = Math.round(SCALE_MAX) + 'h';
    $('grid-mid').textContent = Math.round(SCALE_MAX / 2) + 'h';
    renderLegend(); renderBars();
  }).catch(function(e){ $('chart-bars').innerHTML = '<div class="err">오류: ' + esc(e.message) + '</div>'; });
}

/* ───────── 데몬 상태 탭 (합성 데몬만 · 크롤링 모니터의 「데몬 상태」와 같은 카드) ───────── */
function spd(w, label){
  var s = w.speed_x == null ? '—' : '×' + num(w.speed_x, 1);
  return label + ' ' + s;
}
function daemonLine(p){
  // 한 줄 상태: 처리 중(마지막 진행 후 경과) · 정지 의심 · 대기 중 · 무소식. 시간은 fdur.
  var st = p.status, prog = p.progress_age_sec != null ? p.progress_age_sec : p.processing_sec;
  if (st === 'green') return '처리 중 ' + fdur(prog);
  if (st === 'stall') return '정지 의심 ' + fdur(p.progress_age_sec);
  if (st === 'dead') return fdur(p.age_sec) + ' 무소식';
  return '대기 중 ' + fdur(p.progress_age_sec != null ? p.progress_age_sec : p.age_sec);      // idle · starting · stopping
}
function daemonTip(p){
  return [p.worker_id, '마지막 신호 ' + fdur(p.age_sec) + ' 전', p.slurm_job_id ? 'job ' + p.slurm_job_id : '', '시작 ' + (p.started_at || '—'),
    '속도 ' + spd(p.w10, '10분') + ' · ' + spd(p.w60, '1시간') + ' (실시간의 N배)',
    '실패율(1시간) ' + fpct(p.w60.fail_rate) + ' · 묶음 ' + p.w60.batches + '개',
    p.current_batch_id ? '처리 중: 묶음 #' + p.current_batch_id : '처리 중인 묶음 없음'].filter(Boolean).join('\n');
}
function daemonCard(p){
  var st = p.status;
  return '<div class="daemon-box ' + st + '" title="' + esc(daemonTip(p)) + '">' +
    '<div class="dbx-head"><span class="dbx-dot ' + st + '"></span>데몬 ' + (p.proc_index == null ? '' : esc(p.proc_index)) + '</div>' +
    '<div class="dbx-sub dbx-status ' + st + '">' + esc(daemonLine(p)) + '</div>' +
    '<div class="dbx-sub">마지막 완료 ' + (p.last_done_at ? esc(String(p.last_done_at).slice(11, 16)) : '—') + '</div></div>';
}
function renderWorkers(d){
  setWorkDot(d);
  var html = '';
  d.nodes.forEach(function(n){
    var body = '';
    n.gpus.forEach(function(g){
      var procs = g.procs.filter(function(p){ return p.role === 'synth' && p.status !== 'stopped'; });   // 계획 데몬·멈춘 데몬은 이 탭에 없다
      if (procs.length) body += '<div class="daemon-gpu"><div class="daemon-gpu-title"><b>' + esc(g.label) + '</b></div><div class="daemon-row">' + procs.map(daemonCard).join('') + '</div></div>';
    });
    if (body) html += '<div class="daemon-node-title">🖥 ' + esc(n.node) + '</div><div class="daemon-gpus">' + body + '</div>';
  });
  $('daemon-grid').innerHTML = html || '<div class="daemon-empty">최근 ' + d.visible_hours + '시간 안에 활동한 데몬이 없습니다.</div>';
}
function loadWorkers(){
  getJSON(qs('/api/monitoring/daemons')).then(renderWorkers)
    .catch(function(e){ $('daemon-grid').innerHTML = '<div class="err">불러오기 실패: ' + esc(e.message) + '</div>'; });
}

/* ───────── 상태 탭: 마감 예상 ───────── */
function gaugeSvg(rate, req){
  // 반원 계기판(인라인 SVG, 외부 라이브러리 없음): 눈금 0 ~ 필요한 속도 × 2. 필요한 속도는 정중앙(굵은 기준선), 0 에서 현재 속도까지 호를 채우고 바늘을 둔다.
  // 현재 ≥ 필요 → 파랑, 미달 → 빨강(색만으로 판단하지 않도록 아래 글에 「이상/미달」을 함께 쓴다). 2배를 넘으면 바늘은 끝에 멈추고 숫자는 실제 값.
  var cx = 120, cy = 120, r = 86;
  var f = Math.max(0, Math.min(rate / (2 * req), 1)), ok = rate >= req;
  var col = ok ? 'var(--blue)' : 'var(--red)';
  function pt(rr, ff){ var t = Math.PI * ff; return [(cx - rr * Math.cos(t)).toFixed(1), (cy - rr * Math.sin(t)).toFixed(1)]; }
  var s0 = pt(r, 0), s1 = pt(r, 1), e = pt(r, f), nd = pt(r - 12, f), m0 = pt(r - 17, 0.5), m1 = pt(r + 17, 0.5);
  var pct = rate / req * 100;
  return '<div class="gauge-wrap"><svg class="gauge" viewBox="8 0 224 142" role="img" data-gauge="' + (ok ? 'ok' : 'low') + '" data-frac="' + f.toFixed(4) + '" data-angle="' + (f * 180).toFixed(1) + '" ' +
    'aria-label="' + esc('현재 속도 ' + num(rate, 0) + '시간/일, 필요한 속도의 ' + num(pct, 0) + '% (' + (ok ? '이상' : '미달') + ')') + '" style="display:block;width:224px;max-width:100%;height:auto;flex:0 1 224px">' +
    '<path d="M ' + s0[0] + ' ' + s0[1] + ' A ' + r + ' ' + r + ' 0 0 1 ' + s1[0] + ' ' + s1[1] + '" fill="none" style="stroke:var(--surface-2)" stroke-width="14"/>' +
    (f > 0 ? '<path class="gauge-fill" d="M ' + s0[0] + ' ' + s0[1] + ' A ' + r + ' ' + r + ' 0 0 1 ' + e[0] + ' ' + e[1] + '" fill="none" style="stroke:' + col + '" stroke-width="14"/>' : '') +
    '<line class="gauge-req" x1="' + m0[0] + '" y1="' + m0[1] + '" x2="' + m1[0] + '" y2="' + m1[1] + '" style="stroke:var(--text)" stroke-width="4"/>' +
    '<text x="' + cx + '" y="' + (Number(m1[1]) - 5) + '" text-anchor="middle" font-size="11" font-weight="700" style="fill:var(--text)">필요한 속도 ' + esc(num(req, 0)) + 'h/일</text>' +
    gaugeArrow(cx, cy, Number(nd[0]), Number(nd[1])) +
    '<circle cx="' + cx + '" cy="' + cy + '" r="6" style="fill:var(--text)"/>' +
    '<text x="' + s0[0] + '" y="' + (cy + 15) + '" text-anchor="middle" font-size="10" style="fill:var(--muted-dim)">0</text>' +
    '<text x="' + s1[0] + '" y="' + (cy + 15) + '" text-anchor="middle" font-size="10" style="fill:var(--muted-dim)">' + esc(num(req * 2, 0)) + '</text>' +
    '</svg>' +

    '<div class="gauge-readout"><div class="gauge-num" style="font-size:22px;font-weight:700;color:var(--text);white-space:nowrap">' + esc(num(rate, 0)) + 'h/일</div>' +
    '<div class="gauge-pct" style="font-size:11px;font-weight:600;white-space:nowrap;color:' + col + '">필요한 속도의 ' + esc(num(pct, 0)) + '%</div></div></div>';
}
function gaugeArrow(cx, cy, tx, ty){
  // 계기판 바늘 = 화살표. 중심(cx,cy)에서 끝(tx,ty)까지: 몸통은 가늘어지는 삼각형, 끝에 화살촉
  var dx = tx - cx, dy = ty - cy, len = Math.sqrt(dx * dx + dy * dy) || 1, ux = dx / len, uy = dy / len, px = -uy, py = ux;
  var hb = 14, hw = 7, bw = 3.2;                          // 화살촉 길이·반폭, 몸통 밑동 반폭
  var bx = tx - ux * hb, by = ty - uy * hb;                // 화살촉 밑변 중심
  function P(x, y){ return x.toFixed(1) + ',' + y.toFixed(1); }
  var body = [P(cx + px * bw, cy + py * bw), P(bx + px * 1.4, by + py * 1.4), P(bx - px * 1.4, by - py * 1.4), P(cx - px * bw, cy - py * bw)].join(' ');
  var head = [P(tx, ty), P(bx + px * hw, by + py * hw), P(bx - px * hw, by - py * hw)].join(' ');
  return '<g class="gauge-needle" data-tip="' + P(tx, ty) + '"><polygon points="' + body + '" style="fill:var(--text)"/>' +
    '<polygon points="' + head + '" style="fill:var(--text)"/></g>';
}
function speedBox(d){
  var rate = d.rate_h_per_day, req = d.required_h_per_day;
  if (!(rate > 0)) return '<div class="muted" data-speed="measuring" style="text-align:center;padding:14px 0">속도 측정 중</div>';
  if (!(req > 0)) return '<div data-speed="rate-only" style="text-align:center;padding:10px 0"><span style="font-size:22px;font-weight:700">' + num(rate, 0) + 'h/일</span> <span class="muted">현재 속도 (24시간)</span></div>';
  return gaugeSvg(rate, req);
}
function etaLine(d){
  // 날짜 블록 ②: 「생성 시작 N일째 · 도달까지 N일 남음」(크게) — 값이 없는 칸은 뺀다
  var p = [];
  if (d.days_elapsed != null) p.push('생성 시작 ' + num(d.days_elapsed, 0) + '일째');
  if (d.eta_days_left != null) p.push('도달까지 ' + num(d.eta_days_left, 0) + '일 남음');
  return p.length ? '<div class="eta-line" style="font-size:20px;font-weight:700;color:var(--text);margin:10px 0 4px">' + p.join(' · ') + '</div>' : '';
}
function etaParen(d){
  // 날짜 블록 ③: 괄호 안 작은 글씨 「(마감 MM/DD까지 N일 · N일 빠름)」 — 예전에 따로 있던 「N일 빠름/늦음」 태그가 여기로 왔다. 값이 없는 칸은 뺀다
  var p = [];
  if (d.deadline && d.days_left != null)
    p.push(d.days_left > 0 ? '마감 ' + esc(String(d.deadline).slice(5).replace('-', '/')) + '까지 ' + num(d.days_left, 0) + '일' : d.days_left === 0 ? '마감은 오늘' : '마감이 ' + num(-d.days_left, 0) + '일 지남');
  if (d.eta_vs_deadline_days != null)
    p.push(d.eta_vs_deadline_days > 0 ? num(d.eta_vs_deadline_days, 0) + '일 늦음' : d.eta_vs_deadline_days < 0 ? num(-d.eta_vs_deadline_days, 0) + '일 빠름' : '마감일과 같은 날');
  return p.length ? '<div class="eta-paren" style="font-size:12px;color:var(--muted-dim)">(' + p.join(' · ') + ')</div>' : '';
}
function footNote(d){
  // 설명 문단: 현재 속도(rate_h_per_day)가 0·없음이면 속도 문장 둘을 숨기고, 검사 합격 문장은 eta_credit_date 가 있을 때만. 셋 다 없으면 상자 자체를 그리지 않는다.
  var t = '';
  if (d.rate_h_per_day){
    t += '현재 속도는 최근 24시간 중 <b>가동한 시간(' + num(d.rate_basis_h, 1) + '시간)</b>만으로 평균합니다. ' +
      (d.rate_vs_required != null ? '필요한 속도의 <b>' + num(d.rate_vs_required * 100, 0) + '%</b> 수준입니다. ' : '');
  }
  if (d.eta_credit_date) t += '검사 합격 비율(' + fpct(d.yield, 0) + ')을 반영하면 ' + esc(d.eta_credit_date) + ' 도달.';
  return t ? '<div class="som-foot-note">' + t + '</div>' : '';
}
function renderEta(d){



  // 오른쪽 계기판(작은 제목 「속도 비교」). 760px 이하는 위아래로 쌓는다(날짜 먼저). 계기판 아래 「이상/못 미침」 글자는 % 와 겹쳐 뺐다.
  var pill = {done:['목표 달성', 'ok'], on_track:['마감 안에 도달 예상', 'ok'], behind:['마감보다 늦어짐', 'bad'],
              no_rate:['속도 측정 중 (아직 합성 기록 없음)', 'warn'], no_deadline:['마감일 미설정', 'warn']}[d.verdict] || ['', ''];
  var html = '<div class="som-block"><div class="eta-grid">' +
    '<div class="eta-dates"><div class="som-plat-divider" style="margin-top:0"><span>예상 도달일</span></div><div class="eta-body"><div class="eta-inner"><div class="som-headline"><div class="som-num" style="font-size:38px">' +
    (d.eta_date ? esc(d.eta_date) : (d.verdict === 'behind' ? '50년 넘게 걸림' : '계산 불가')) + '</div><span class="som-pct-pill ' + pill[1] + '">' + pill[0] + '</span></div>' +
    etaLine(d) + etaParen(d) + '</div></div></div>' +
    '<div class="eta-gauge"><div class="som-plat-divider" style="margin-top:0"><span>속도 비교 (하루에 만드는 오디오 시간)</span></div>' + speedBox(d) + '</div></div>' +
    footNote(d) + '</div>';
  $('eta-root').innerHTML = html;
}
function loadEta(){
  getJSON(qs('/api/monitoring/deadline')).then(renderEta)
    .catch(function(e){ $('eta-root').innerHTML = '<div class="err">불러오기 실패: ' + esc(e.message) + '</div>'; });
}

/* ───────── 들어보기 탭 ───────── */
var lsRows = [];
var lsPlat = '', lsGender = '', lsAge = '', lsBinsMeta = [], lsSortK = '', lsPhone = false, lsList = [], lsTotal = 0, lsCounts = null, lsSel = null, lsLoaded = false;
var lsMode = 'latest', lsSeed = '', lsOff = 0, lsSentTotal = 0, LS_PAGE = 100;
function renderListen(){
  // 합성 문장 목록: 재생(소리 플레이어)과 문장 텍스트만(줄바꿈 허용 — 한 문장 전체가 보이게). 응답(speaker_utterances)의 나머지 필드는 화면에서 쓰지 않는다
  if (!lsRows.length){ $('ls-result').innerHTML = '<div class="som-loading">조건에 맞는 문장이 없어요</div>'; return; }
  $('ls-result').innerHTML = '<table class="som-seg-tbl ls-sent-tbl"><thead><tr><th>재생</th><th>문장</th></tr></thead><tbody>' +
    lsRows.map(function(r){
      return '<tr><td>' + (r.audio_url ? '<audio controls preload="none" src="' + esc(r.audio_url) + '"></audio>' : '<span class="muted">음성 경로 없음</span>') + '</td>' +
        '<td class="txt">' + esc(r.text) + '</td></tr>'; }).join('') + '</tbody></table>';
}
function lsHrs(x){ return x == null ? '—' : num(x, x < 10 ? 2 : 1) + '시간'; }
function lsGenderText(g, platform){ return g === 'M' ? '남' + (platform === 'nia' ? '(라벨)' : '(추정)') : (g === 'F' ? '여' + (platform === 'nia' ? '(라벨)' : '(추정)') : '모름'); }
function lsChip(attr, key, label, color, on, empty){
  return '<button type="button" class="ss-chip' + (on ? ' is-active' : '') + (empty ? ' is-empty' : '') + '" ' + attr + '="' + esc(key) + '"' + (color ? ' style="--chip:' + color + '"' : '') + '>' +
    (color ? '<span class="dot" style="background:' + color + '"></span>' : '') + esc(label) + '</button>';
}
var LS_SORTS = [['dnsmos_desc', '음질 높은 순'], ['dnsmos_asc', '음질 낮은 순'], ['ref_desc', '참조 길이 긴 순'], ['ref_asc', '참조 길이 짧은 순']];
var LS_GENDER_COLORS = {M: '#63b3ed', F: '#fc8181', U: '#8b93a7'}, LS_GENDER_NAMES = {M: '남', F: '여', U: '모름'};
var LS_AGES = ['어린이', '10대', '20대', '30대', '40대', '50대', '60대 이상', '모름'];
function lsSec(x){ return num(x, x % 1 === 0 ? 0 : 1); }
function lsBinBar(r){
  // 행마다 길이 구간별 합성 비율 작은 막대(가로 한 줄 stacked, 120×8px, 구간 팔레트 SS_COLORS, 목표선 없음). 칸·막대 위 툴팁 「구간 N (a~b초): 비율 (시간)」. 합성이 없으면 빈 막대
  var bins = lsBinsMeta || [], h = r.bin_h || [], tot = h.reduce(function(a, b){ return a + b; }, 0);
  if (!(tot > 0)) return '<div class="binbar" title="아직 합성된 소리가 없습니다"></div>';
  var tip = [], segs = [];
  h.forEach(function(x, i){
    var b = bins[i] || {};
    var line = '구간 ' + b.id + (b.hi_sec == null ? ' (' + lsSec(b.lo_sec) + '초 넘는 것)' : ' (' + lsSec(b.lo_sec) + '~' + lsSec(b.hi_sec) + '초)') + ': ' + fpct(x / tot, 1) + ' (' + lsHrs(x) + ')';
    tip.push(line);
    if (x > 0) segs.push('<span title="' + esc(line) + '" style="width:' + (x / tot * 100).toFixed(2) + '%;background:' + SS_COLORS[i % SS_COLORS.length] + '"></span>');
  });
  return '<div class="binbar" title="' + esc(tip.join('\n')) + '">' + segs.join('') + '</div>';
}
function renderLsPick(){
  // 화자 선정 영역: 칩 한 줄 흐름(flex-wrap) — [출처 라벨+칩] [| 성별 라벨+칩] [| 나이 라벨+칩] [| 정렬 라벨+칩] [| 전화음만 보기]. 그룹은 줄바꿈 단위(창이 좁을 때만 그룹째 다음 줄), 구분자 요소는 각 그룹의 왼쪽(첫 그룹은 없음) — 줄 맨 앞으로 내려온 그룹의 구분자는 .ls-prow(overflow:hidden)가 잘라내 줄 끝·줄 맨 앞 어디에도 구분자가 남지 않는다
  var pc = (lsCounts && lsCounts.platform) || {}, gc = (lsCounts && lsCounts.gender) || {M: 0, F: 0, U: 0}, ac = (lsCounts && lsCounts.age) || {};
  var SEP = '<span class="ls-sep" aria-hidden="true"></span>';
  function grp(label, chips, sep){ return '<div class="ls-grp">' + (sep ? SEP : '') + (label ? '<span class="som-flabel">' + label + '</span>' : '') + chips + '</div>'; }
  function chips(h){ return '<div class="ss-chips" style="margin:0">' + h + '</div>'; }
  $('ls-pick').innerHTML = '<div class="ls-prow"><div class="ls-line">' +
    grp('출처', chips(Object.keys(pc).map(function(k){ return lsChip('data-ls-plat', k, k, ssPlatColor(k), lsPlat === k, !pc[k]); }).join('')), false) +
    grp('성별', chips(['M', 'F', 'U'].map(function(k){ return lsChip('data-ls-gender', k, LS_GENDER_NAMES[k], LS_GENDER_COLORS[k], lsGender === k, !gc[k]); }).join('')), true) +
    grp('나이', chips(LS_AGES.map(function(k){ return lsChip('data-ls-age', k, k, SS_AGE_COLORS[k], lsAge === k, !ac[k]); }).join('')), true) +
    grp('정렬', chips(LS_SORTS.map(function(s){ return lsChip('data-ls-sort', s[0], s[1], '', lsSortK === s[0], false); }).join('')), true) +
    grp('', lsChip('data-ls-phone', '1', '전화음만 보기', '', lsPhone, false), true) + '</div></div>';
}
function renderLsList(){
  var box = $('ls-spk-result');
  if (!lsList.length){ box.innerHTML = '<div class="som-block"><div class="som-loading" style="padding:18px 0">조건에 맞는 화자가 없습니다</div></div>'; return; }
  // 목록 영역: 행 5개 + 머리글 높이로 고정(.ls-scroll), 안에서 스크롤(머리글 sticky). 「더 보기」·「N명 중 M명 표시」는 이 영역 바로 아래(스크롤해도 항상 보인다)
  box.innerHTML = '<div class="som-block"><div class="ls-scroll"><table class="som-seg-tbl"><thead><tr><th>화자 ID</th><th>출처</th><th>성별</th><th>음질</th><th>참조 길이</th><th>전화음</th><th>길이 구간 비율</th><th>참조 문장</th><th>참조 음성</th></tr></thead><tbody>' +
    lsList.map(function(r){
      var on = lsSel && lsSel.id === r.speaker_id, rt = r.ref_text || '';
      return '<tr class="ls-row' + (on ? ' is-sel' : '') + '" data-ls-spk="' + esc(r.speaker_id) + '" data-ls-src="' + esc(r.source) + '"><td class="mono">' + esc(r.speaker_id) + '</td>' +
        '<td><span class="dot" style="background:' + ssPlatColor(r.platform) + ';display:inline-block;margin-right:5px"></span>' + esc(r.platform || '—') + '</td><td>' + lsGenderText(r.gender, r.platform) + '</td>' +
        '<td>' + (r.dnsmos == null ? '—' : num(r.dnsmos, 2)) + '</td><td>' + (r.ref_sec == null ? '—' : num(r.ref_sec, 1) + '초') + '</td>' +
        '<td>' + (r.phone_like ? '<span class="som-seg-flag warn">전화음</span>' : '—') + '</td><td>' + lsBinBar(r) + '</td>' +
        '<td><div class="ls-reftxt" title="' + esc(rt + (r.ref_cut ? ' …(' + 200 + '자까지만 표시)' : '')) + '">' + esc(rt) + (r.ref_cut ? '…' : '') + '</div></td>' +
        '<td><audio controls preload="none" src="/refaudio/db/' + encodeURIComponent(r.source) + '/' + encodeURIComponent(r.speaker_id) + '"></audio></td></tr>'; }).join('') + '</tbody></table></div>' +
    '<div class="pager"><span>' + num(lsTotal, 0) + '명 중 ' + num(lsList.length, 0) + '명 표시</span>' +
    (lsList.length < lsTotal ? '<button class="btn" data-ls-more="1">더 보기 (20명씩)</button>' : '') + '</div></div>';
}
function loadLsList(more){
  var p = {platform: lsPlat, gender: lsGender, age: lsAge, sort: lsSortK, phone: lsPhone ? 1 : '', offset: more ? lsList.length : 0, limit: 20};
  getJSON(qs('/api/monitoring/listen_speakers', p)).then(function(d){
    lsList = more ? lsList.concat(d.items) : d.items; lsTotal = d.total; lsBinsMeta = d.bins || [];
    lsCounts = {platform: d.platform_counts, gender: d.gender_counts, age: d.age_counts};
    renderLsPick(); renderLsList();
  }).catch(function(e){ $('ls-spk-result').innerHTML = '<div class="err">불러오기 실패: ' + esc(e.message) + '</div>'; });
}
function renderLsHead(){
  // 목록 바로 아래 한 줄 머리글: 고른 화자 ID 만(세부 통계 박스는 없다 — 같은 정보가 목록 행에 있다)
  $('ls-sent-head').innerHTML = lsSel ? '선택한 화자 — <span class="mono">' + esc(lsSel.id) + '</span>' : '화자를 선택하세요';
}
function renderLsSentCtl(){
  var pages = Math.max(1, Math.ceil(lsSentTotal / LS_PAGE)), cur = Math.floor(lsOff / LS_PAGE) + 1;
  var nav = '<div class="pager"><button class="btn" data-ls-page="-1"' + (lsOff <= 0 ? ' disabled' : '') + '>이전 페이지</button><span>' + cur + ' / ' + pages + ' 쪽 (전체 ' + num(lsSentTotal, 0) + '개, ' + LS_PAGE + '개씩)</span>' +
    '<button class="btn" data-ls-page="1"' + (cur >= pages ? ' disabled' : '') + '>다음 페이지</button></div>';
  $('ls-sent-ctl').innerHTML = '<div class="ss-chips" style="margin-bottom:8px"><button type="button" class="ss-chip' + (lsMode === 'latest' ? ' is-active' : '') + '" data-ls-mode="latest">최신순</button>' +
    '<button type="button" class="ss-chip' + (lsMode === 'random' ? ' is-active' : '') + '" data-ls-mode="random">무작위로 뽑기</button></div>' + nav;
  $('ls-sent-pager').innerHTML = nav;
}
function loadLsSent(){
  if (!lsSel) return;
  $('ls-result').innerHTML = '<div class="som-loading">불러오는 중...</div>';
  getJSON(qs('/api/monitoring/speaker_utterances', {speaker: lsSel.id, mode: lsMode, seed: lsSeed, offset: lsOff, limit: LS_PAGE})).then(function(d){
    lsRows = d.items; lsSentTotal = d.total; renderLsSentCtl(); renderListen();
  }).catch(function(e){ $('ls-result').innerHTML = '<div class="err">불러오기 실패: ' + esc(e.message) + '</div>'; });
}
function initListen(){ if (!lsLoaded){ lsLoaded = true; loadLsList(false); } }
$('ls-pick').addEventListener('click', function(e){
  var t = e.target.closest && e.target.closest('[data-ls-plat],[data-ls-gender],[data-ls-age],[data-ls-sort],[data-ls-phone]');
  if (!t) return;
  var d = t.dataset;
  if (d.lsPlat !== undefined) lsPlat = (lsPlat === d.lsPlat) ? '' : d.lsPlat;          // 단일 선택, 재클릭 = 해제
  else if (d.lsGender !== undefined) lsGender = (lsGender === d.lsGender) ? '' : d.lsGender;
  else if (d.lsAge !== undefined) lsAge = (lsAge === d.lsAge) ? '' : d.lsAge;
  else if (d.lsSort !== undefined) lsSortK = (lsSortK === d.lsSort) ? '' : d.lsSort;    // 정렬은 한 번에 하나, 재클릭 = 화자 ID 순
  else if (d.lsPhone !== undefined) lsPhone = !lsPhone;
  loadLsList(false);
});
$('ls-spk-result').addEventListener('click', function(e){
  if (e.target.tagName === 'AUDIO') return;
  var more = e.target.closest && e.target.closest('[data-ls-more]');
  if (more){ loadLsList(true); return; }
  var row = e.target.closest && e.target.closest('[data-ls-spk]');
  if (!row) return;
  var first = !lsSel;
  lsSel = {id: row.dataset.lsSpk, src: row.dataset.lsSrc};
  lsMode = 'latest'; lsSeed = ''; lsOff = 0;
  renderLsList(); renderLsHead(); loadLsSent();
  if (first){ var det = $('ls-sent'); if (det.scrollIntoView) det.scrollIntoView({block: 'nearest', behavior: 'smooth'}); }     // 처음 고를 때만, 세부 통계가 화면 밖이면 살짝 내려 보여 준다
});
$('page-listen').addEventListener('click', function(e){
  var m = e.target.closest && e.target.closest('[data-ls-mode]');
  if (m){
    lsMode = m.dataset.lsMode; lsOff = 0;
    lsSeed = lsMode === 'random' ? Math.random().toString(36).slice(2, 10) : '';       // 무작위: 새 seed → 같은 seed 안에서는 순서가 고정이라 쪽 사이 겹침이 없다
    loadLsSent(); return;
  }
  var p = e.target.closest && e.target.closest('[data-ls-page]');
  if (p){ lsOff = Math.max(0, lsOff + Number(p.dataset.lsPage) * LS_PAGE); loadLsSent(); }
});

/* ───────── Speaker 현황 탭 ───────── */
function pager(total, page, size, onGo){          // 실패 탭이 쓴다
  var pages = Math.max(1, Math.ceil(total / size));
  var el = document.createElement('div'); el.className = 'pager';
  el.innerHTML = '<button class="btn" ' + (page <= 0 ? 'disabled' : '') + ' data-d="-1">이전</button><span>' + (page + 1) + ' / ' + pages +
    ' 쪽 (전체 ' + num(total, 0) + '개)</span><button class="btn" ' + (page >= pages - 1 ? 'disabled' : '') + ' data-d="1">다음</button>';
  el.querySelectorAll('button').forEach(function(b){ b.addEventListener('click', function(){ onGo(page + Number(b.dataset.d)); }); });
  return el;
}
var SS_COLORS = ['#63b3ed', '#68d391', '#ecc94b', '#d69efc', '#fc8181', '#f6ad55', '#4fd1c5'];
function ssBar(label, parts, total, note, legCls, countOnly){
  // 한 줄 비율 막대 + 한 줄 범례. 범례 항목은 「남(추정) 1,490 (67%)」 한 덩어리(항목 안에서는 줄바꿈 없음, 좁으면 항목 단위로 아래 줄로). parts = [{label, n, color}]
  var pct = function(r){ return fpct(r, r < 0.1 ? 1 : 0); };
  return '<div class="sb"><div class="sb-label">' + label + '</div>' +
    (total ? '<div class="stackbar">' + parts.filter(function(p){ return p.n > 0; }).map(function(p){
      return '<span title="' + (countOnly ? esc(p.label) + ' · ' + num(p.n, 0) + '명 · ' + pct(p.n / total) : esc(p.label) + ' ' + num(p.n, 0) + '명 (' + pct(p.n / total) + ')') + '" style="width:' + (p.n / total * 100).toFixed(2) + '%;background:' + p.color + '"></span>'; }).join('') + '</div>' +
      '<div class="sb-legend' + (legCls ? ' ' + legCls : '') + '">' + parts.map(function(p){
        return '<span class="sb-item"><i class="dot" style="background:' + p.color + '"></i>' + esc(p.label) + ' <b>' + num(p.n, 0) + (countOnly ? '' : ' (' + pct(p.n / total) + ')') + '</b></span>'; }).join('') + (note ? '<span class="sb-note">' + esc(note) + '</span>' : '') + '</div>'
      : '<div class="muted">값 없음</div>') + '</div>';
}
function ssHist(d, fmt, loLabel, hiLabel){
  // 구간 막대(세로). 막대 위 숫자 = 그 구간의 화자 수. 아래 줄 = 최소·중간·최대
  if (!d.n) return {top: '<div class="muted">값 없음</div>', mid: d.missing ? '<div class="stat-row"><span>값 없음 <b>' + num(d.missing, 0) + '</b>명</span></div>' : ''};
  var mx = Math.max.apply(null, d.bins.map(function(b){ return b.n; }));
  return {top: '<div class="hist">' + d.bins.map(function(b){
    return '<div class="hc" title="' + esc(fmt(b.lo) + ' ~ ' + fmt(b.hi) + ' : ' + num(b.n, 0) + '명') + '"><em>' + (b.n ? num(b.n, 0) : '') + '</em><i style="height:' +
      (b.n ? Math.max(2, Math.round(b.n / mx * 80)) : 0) + '%"></i></div>'; }).join('') + '</div>' +
    '<div class="hist-axis"><span>' + esc(loLabel) + '</span><span>' + esc(hiLabel) + '</span></div>',
    mid: '<div class="stat-row"><span>최소 <b>' + fmt(d.min) + '</b></span><span>중간 <b>' + fmt(d.median) + '</b></span><span>최대 <b>' + fmt(d.max) + '</b></span>' +
    (d.missing ? '<span>값 없음 <b>' + num(d.missing, 0) + '</b>명</span>' : '') + '</div>'};
}
function ssBlock(label, top, mid, note, topCls){
  // 품질 박스 = 세 칸: q-top(제목+그림) · q-mid(최소·중간·최대 또는 설명) · q-note(보조 글). 같은 행 박스끼리 칸 높이를 공유한다(CSS subgrid)
  return '<div class="som-block qbox"><div class="q-top' + (topCls ? ' ' + topCls : '') + '"><p class="som-block-label">' + label + '</p>' + top + '</div><div class="q-mid">' + (mid || '') + '</div>' +
    '<div class="q-note">' + (note ? '<div class="stat-sub">' + note + '</div>' : '') + '</div></div>';
}
function ssHistBlock(label, d, fmt, loLabel, hiLabel, note){
  var hq = ssHist(d, fmt, loLabel, hiLabel);
  return ssBlock(label, hq.top, hq.mid, note);
}
var SS_BAR_FACTOR = 1.95;     // 성별·출처 막대 열 폭 = 자연 폭(범례 한 줄 길이) × 이 값 — 길이를 바꾸려면 여기 한 곳만 고친다
var SS_TOP_PAD = 66, SS_TOP_GAP = 28, SS_LEGEND_GAP = 18;     // CSS 의 .stat-top padding 좌우 합(33×2) · column-gap · .sb-legend gap 과 같은 값
function ssBarWidth(natural, inner, leftW, gap, factor){
  // 막대 열 폭(px). natural = 범례 한 줄(nowrap) 폭 중 큰 값, inner = 박스 안쪽 폭, leftW = 왼쪽 칸 폭, gap = 열 간격.
  // 측정값이 없거나(숨겨진 탭 등) 상한(inner − leftW − gap)이 자연 폭보다 작으면 null → CSS 폴백(minmax(…))을 쓴다. 상한을 넘으면 상한으로 줄인다
  if (!(natural > 0) || !(inner > 0)) return null;
  var room = inner - leftW - gap;
  if (!(room >= natural)) return null;
  return Math.min(Math.round(natural * factor), room);
}
function ssNumShift(topR, leftR, barsLeft, bigR){
  // 「2,218명」 숫자만 옮길 거리(px). 세로: 박스 세로 중앙 / 가로: 박스 왼쪽 바깥 모서리(topR.left, 테두리 포함) ~ 막대 시작의 가로 중앙 — 박스 왼쪽 끝에서 「2」까지 거리 = 「명」에서 막대 시작까지 거리.
  // 막대 묶음이 왼쪽 칸 오른쪽에 있지 않으면(좁은 화면의 1열 쌓기) null — 숫자는 제자리
  if (!(topR.height > 0) || !(bigR.width > 0) || !(barsLeft >= leftR.left + leftR.width)) return null;
  return {dx: Math.round(((topR.left + barsLeft) / 2 - (bigR.left + bigR.width / 2)) * 10) / 10,
          dy: Math.round(((topR.top + topR.height / 2) - (bigR.top + bigR.height / 2)) * 10) / 10,
          srcw: Math.max(0, Math.round(barsLeft - SS_TOP_GAP - (topR.left + SS_TOP_PAD / 2)))};      // srcw = 숫자 아래 출처 글씨가 쓸 수 있는 폭(왼쪽 빈 칸)
}
function ssPlaceNumber(top){
  // transform 만 쓰므로 배치(라벨 「화자 수」 위치 포함)는 그대로다. 옮기기 전 자리를 재려고 먼저 변수를 지운다
  top.style.removeProperty('--ss-dx'); top.style.removeProperty('--ss-dy'); top.style.removeProperty('--ss-srcw');
  if (typeof top.getBoundingClientRect !== 'function') return;
  var left = top.querySelector('.stat-top-l'), sb = top.querySelector('.sb'), big = top.querySelector('.stat-big');
  if (!left || !sb || !big) return;
  var s = ssNumShift(top.getBoundingClientRect(), left.getBoundingClientRect(), sb.getBoundingClientRect().left, big.getBoundingClientRect());
  if (s){ top.style.setProperty('--ss-dx', s.dx + 'px'); top.style.setProperty('--ss-dy', s.dy + 'px'); top.style.setProperty('--ss-srcw', s.srcw + 'px'); }
}
var ssNatural = 0;       // 필터 없음(전체) 상태에서 잰 성별 범례 한 줄 폭 — 칩 선택·해제·폴링·창 크기 변경에서도 이 값을 쓴다(범례 글자가 필터에 따라 바뀌어도 막대 길이·시작점·숫자 위치가 같다)
function ssFitBars(){
  // 렌더 직후·창 크기 변경 때 호출: 성별 범례 한 줄 폭(필터 없음일 때만 새로 잰다, 필터 중에는 캐시 ssNatural)으로 CSS 변수 --ss-w 를 정한다. 재지 못하면(요소 없음·폭 0) 변수를 지워 폴백 CSS 로 돌아간다
  var top = $('ss-result').querySelector('.stat-top');
  if (!top) return;
  var natural = ssNatural, filtered = Object.keys(ssSel).length > 0;
  if (!filtered || !(natural > 0)){
    var m = 0;
    Array.prototype.slice.call(top.querySelectorAll('.sb-legend'), 0, 1).forEach(function(lg){          // 폭 계산은 성별(첫) 범례 기준 — 8항목인 나이 범례는 줄바꿈을 허용하고 폭을 키우지 않는다
      var items = lg.querySelectorAll('.sb-item'), sum = 0;
      items.forEach(function(it){ sum += it.offsetWidth; });
      if (items.length) m = Math.max(m, sum + SS_LEGEND_GAP * (items.length - 1));
    });
    if (m > 0){ natural = m; if (!filtered) ssNatural = m; }
  }
  var left = top.querySelector('.stat-top-l');
  var w = ssBarWidth(natural, top.clientWidth - SS_TOP_PAD, left ? left.offsetWidth : 0, SS_TOP_GAP, SS_BAR_FACTOR);
  if (w == null) top.style.removeProperty('--ss-w'); else top.style.setProperty('--ss-w', w + 'px');
  ssPlaceNumber(top);
}
window.addEventListener('resize', ssFitBars);
var SS_PLAT_COLORS = {youtube: '#fc8181', podcast: '#d69efc', radio: '#68d391', nia: '#ecc94b'}, SS_PLAT_OTHER = '#8b93a7';   // 색: 상태 탭 추세 범례(youtube·podcast·radio)와 같은 값, nia 는 겹치지 않는 노랑, DB 의 그 밖의 출처는 중립 색
function ssPlatColor(k){ return SS_PLAT_COLORS[k] || SS_PLAT_OTHER; }
var ssSel = {};          // 눌러 둔 출처 칩 하나(단일 선택) — 15초 폴링으로 다시 그려도 유지된다
function ssChips(d){
  // 출처 칩(탭 맨 위, 이름만): 고정 4개(항상 보임) + DB 에 있는 그 밖의 출처(서버가 platform_counts 에 순서대로 싣는다). 전체 기준 0명이면 흐리게. 누르면 선택/해제 — 맨 위 박스와 품질 박스 3개가 그 출처 화자만으로 다시 계산된다
  var pc = d.platform_counts || {};
  return '<div class="ss-chips">' + Object.keys(pc).map(function(k){
    var c = pc[k] || 0, col = ssPlatColor(k);
    return '<button type="button" class="ss-chip' + (ssSel[k] ? ' is-active' : '') + (c ? '' : ' is-empty') + '" data-ss-plat="' + esc(k) + '" style="--chip:' + col + '"><span class="dot" style="background:' + col + '"></span>' +
      esc(k) + '</button>'; }).join('') + '</div>' +
    '<div class="ss-chips-note">출처를 누르면 아래 통계량이 해당 출처 화자만으로 바뀝니다(다시 누르면 전체)</div>';
}
var SS_AGE_COLORS = {'어린이': '#faf089', '10대': '#f6ad55', '20대': '#68d391', '30대': '#4fd1c5', '40대': '#b794f4', '50대': '#ed64a6', '60대 이상': '#b7791f', '모름': '#8b93a7'};   // 7색 + 회색(모름) — 성별의 파랑·빨강과 겹치지 않게
var SS_GENDER_TIP = 'ECAPA-TDNN 이진 분류기(가중치: Hugging Face JaesungHuh/voice-gender-classifier). 여성 확률 0.80 이상이면 여(추정), 0.20 이하이면 남(추정), 그 사이는 모름. NIA(nia_ 로 시작하는 출처)의 성별은 사람이 붙인 라벨이라 분류기 추정이 아닙니다.';
function ssGenderBar(d, n){
  // 성별 막대: 선택에 든 화자가 NIA(라벨)뿐이면 「NIA 라벨」·남(라벨)/여(라벨), 그 밖뿐이면 「ECAPA-TDNN 성별 분류기 추정」·남(추정)/여(추정), 둘이 섞이면 「NIA는 라벨, 그 외 …」·남/여 + 「NIA 라벨 + 추정 혼합」
  var gs = d.gender_src || {label: 0, est: n}, mode = (gs.label && gs.est) ? 'mix' : (gs.label ? 'label' : 'est');
  var title = mode === 'est' ? '성별 비율 — ECAPA-TDNN 성별 분류기 추정' : (mode === 'label' ? '성별 비율 — NIA 라벨' : '성별 비율 — NIA는 라벨, 그 외 ECAPA-TDNN 분류기 추정');
  var suf = mode === 'est' ? '(추정)' : (mode === 'label' ? '(라벨)' : '');
  return ssBar('<span title="' + SS_GENDER_TIP + '">' + title + '</span>',
    [{label: '남' + suf, n: d.gender.M, color: '#63b3ed'}, {label: '여' + suf, n: d.gender.F, color: '#fc8181'}, {label: '모름', n: d.gender.U, color: '#8b93a7'}], n,
    mode === 'mix' ? 'NIA 라벨 + 추정 혼합' : '');
}
function srcPct(n, all){
  // 출처 비율 표기: 소수 한 자리(반올림 = 사사오입), 0명은 「0%」, 0.05% 미만의 0 이 아닌 값은 「<0.1%」 — 반올림 때문에 합이 100% 가 아닐 수 있다
  if (!n || !all) return '0%';
  var p = n / all * 100;
  return p < 0.05 ? '&lt;0.1%' : (Math.round(p * 10) / 10).toFixed(1) + '%';
}
function ssSources(d){
  // 「화자 N명」 아래 출처별 비율(전체 기준 — 칩 선택과 무관): DB 값 기준 platform_counts 전부(고정 4개는 0명이어도 숨기지 않는다) — 칩과 같은 순서·색점, 이름+비율만, 명수는 항목에 마우스를 올리면(title)
  var pc = d.platform_counts || {}, all = d.all || 0;
  var t = Object.keys(pc).map(function(k){
    return '<span class="src-item" title="' + esc(k) + ' · ' + num(pc[k], 0) + '명"><i class="dot" style="background:' + ssPlatColor(k) + '"></i>' + esc(k) + ' <b>' + srcPct(pc[k], all) + '</b></span>'; }).join(' · ');
  return t ? '<div class="stat-src">' + t + '</div>' : '';
}
function renderSpStat(d){
  var box = $('ss-result'), n = d.total, h = '';
  if (!d.all){ box.innerHTML = '<div class="som-loading">아직 DB 에 등록된 화자가 없습니다</div>'; return; }
  h += ssChips(d);
  if (d.missing_cols && d.missing_cols.length){
    h += '<div class="hint"><b>주의</b>: DB 구조가 이전 판이라 다음 열이 없어 해당 항목은 비어 있습니다 — ' + esc(d.missing_cols.join(', ')) + '</div>';
  }
  h += '<div class="som-block stat-top"><div class="stat-top-l"><div class="sb-label">화자 수</div><div class="stat-big">' + num(d.total, 0) + '<span class="u">명</span>' + ssSources(d) + '</div></div>' +
    '<div class="stat-top-r">' + ssGenderBar(d, n) +
    ssBar('나이 분포 (모름 포함)', d.age.map(function(a){ return {label: a.bucket, n: a.n, color: SS_AGE_COLORS[a.bucket] || '#8b93a7'}; }), n, '', 'sb-legend-age', true) +
    '</div></div>';
  var nq = d.filter ? d.filter.n : n;
  var acc = '';                         // 선택한 출처의 색 — 품질 박스 안 막대·큰 숫자가 CSS 변수 --ss-accent 로 받는다(선택 없음 = 변수 없음 = 원래 색)
  Object.keys(ssSel).forEach(function(k){ acc = ssPlatColor(k); });
  h += '<div class="som-block ss-quality"' + (acc ? ' style="--ss-accent:' + acc + '"' : '') + '>';
  h += '<div class="stat-grid">';
  if (!nq) h += '<div class="som-block" style="grid-column:1/-1;margin-bottom:14px"><div class="som-loading" style="padding:18px 0">해당 출처 화자가 없습니다</div></div>';
  else {
  h += ssHistBlock('음질 점수 (dnsmos_ovrl, 1~5점)', d.dnsmos, function(x){ return x == null ? '—' : num(x, 2) + '점'; }, '1점', '5점');
  h += ssHistBlock('참조 음성 길이 (ref_duration_sec)', d.ref_sec, function(x){ return x == null ? '—' : num(x, 1) + '초'; }, '0초', '15초 (넘는 값은 마지막 막대)');
  h += ssBlock('전화음(phone_like) 비율', '<div class="q-center"><div class="stat-big">' + fpct(d.phone.yes / nq, 1) + '<span class="cnt">(' + num(d.phone.yes, 0) + '명)</span></div></div>',
    '<div class="stat-help" title="판정 기준: 고음역대(4.5~7.5 kHz) 소리 에너지가 중간 대역(1~3 kHz)보다 30 dB 넘게 작으면(−30 dB 미만) 전화음으로 봅니다. 기준값은 사람이 직접 들어 본 12명으로 보정했습니다.">' +
    '전화 통화처럼 고음역대가 잘린 참조 음성의 비율</div>', null, 'q-top-c');
  }
  h += '</div></div>';
  box.innerHTML = h;
  ssFitBars();
}
$('ss-result').addEventListener('click', function(e){
  var b = e.target.closest && e.target.closest('[data-ss-plat]');
  if (!b) return;
  var k = b.dataset.ssPlat;
  var was = ssSel[k];                  // 단일 선택: 누른 칩만 켜고 다른 칩은 끈다. 켜진 칩을 다시 누르면 해제 → 전체
  ssSel = {};
  if (!was) ssSel[k] = true;
  loadSpStat();
});
function loadSpStat(){
  getJSON(qs('/api/monitoring/speaker_stats', {platform: Object.keys(ssSel).join(',')})).then(renderSpStat)
    .catch(function(e){ $('ss-result').innerHTML = '<div class="err">불러오기 실패: ' + esc(e.message) + '</div>'; });
}

/* ───────── 실패 탭 ───────── */
var VIEW_TXT = {need: '재시도 필요', running: '재시도 중', failed: '재시도 실패', refused: '재시도 불가', succeeded: '재시도 성공', accepting: '채택 중', accepted: '채택됨(문제 없음)'};
var VIEW_FLAG = {need: '', running: ' warn', failed: ' bad', refused: ' bad', succeeded: ' ok', accepting: ' warn', accepted: ' ok'};
var KIND_TXT = {empty_audio: '빈 소리', server_error: '서버 오류', timeout: '시간 초과', sample_rate: '샘플 속도 불일치', other: '기타',
  oom: '메모리 부족', decode: '소리 해석 오류', silent_audio: '무음', truncated_audio: '뒤 잘림', runaway_tail: '끝 폭주(상한 도달)'};
var FPAGE = 50, flPage = 0, flSel = {}, flItems = [], flData = null, flPending = [], flMode = 'retry';   // flMode: 확인 창이 재시도('retry')인지 채택('accept')인지
function kindName(k){ return KIND_TXT[k] || k || '—'; }
function flKey(it){ return it.source + '|' + it.utt_id; }
function flParams(){
  return {kind: $('fl-kind').value, view_state: $('fl-state').value, period: $('fl-period').value, offset: flPage * FPAGE, limit: FPAGE};
}
function fillSelect(id, values, label){
  var el = $(id), cur = el.value;
  if (cur && values.indexOf(cur) < 0) values = values.concat([cur]);
  el.innerHTML = '<option value="">전체</option>' + values.map(function(v){
    return '<option value="' + esc(v) + '">' + esc(label ? label(v) : v) + '</option>'; }).join('');
  el.value = cur;
}
function flCountSel(){ return Object.keys(flSel).length; }
function flPaintSel(){
  var n = flCountSel();
  var nr = flItems.filter(function(it){ return flSel[flKey(it)] && it.can_retry; }).length;     // 선택 중 재시도·채택을 실제로 받는 행 수(보이는 선택 = 보내는 선택)
  var na = flItems.filter(function(it){ return flSel[flKey(it)] && it.can_accept; }).length;
  $('fl-retry-sel').disabled = nr === 0;
  $('fl-accept-sel').disabled = na === 0;
  $('fl-sel-count').textContent = n ? n + '건 선택됨' : '';
}
function pronParen(text, pron){
  // 문장 아래 「(발음열)」 — TTS 에 실제로 넣은 발음열. 없거나(NULL·빈 값) 원래 문장과 같으면 그리지 않는다
  return (pron && pron !== text) ? '<div class="muted" style="margin-top:4px">(' + esc(pron) + ')</div>' : '';
}
function failAudio(it){
  // 「실패한 소리」: 문제가 있어 쓰지 않고 따로 남겨 둔 소리 — 주소가 있을 때만 그린다. 재시도 성공 행의 성공한 소리(재시도 상태 칸)와는 라벨로 구분한다
  return it.fail_audio_url ? '<div class="muted" style="margin-top:6px" title="합성은 됐지만 문제가 있어 쓰지 않은 소리입니다">실패한 소리</div>' +
    '<audio controls preload="none" src="' + esc(it.fail_audio_url) + '"></audio>' : '';
}
function flState(it, canRetry, canAccept){
  // 재시도 상태 칸: 화면 분류 하나(재시도 필요 · 재시도 중 · 재시도 실패 N회째 · 재시도 불가 · 채택 중 · 재시도 성공 N회째 · 채택됨) + 재시도 단추 · 「실패 아님」 단추(성공·채택됨 행은 단추 대신 성공한 소리). 요청자는 마우스 설명으로만
  var vs = it.accepted ? 'accepted' : it.succeeded ? 'succeeded' : it.view_state, can = !!it.can_retry, key = flKey(it);
  var label = (VIEW_TXT[vs] || vs) + ((vs === 'failed' || vs === 'succeeded') && it.retries ? ' · ' + it.retries + '회째' : '');
  var tip = it.requested_by ? '요청자 ' + it.requested_by + (it.requested_at ? ' · ' + it.requested_at : '') : '';
  var h = '<span class="som-seg-flag' + (VIEW_FLAG[vs] || '') + '" title="' + esc(tip) + '">' + esc(label) + '</span>';
  if (vs === 'succeeded' || vs === 'accepted') return h + '<div style="margin-top:6px">' + (it.retry && it.retry.audio_url ?
    '<audio controls preload="none" src="' + esc(it.retry.audio_url) + '"></audio>' : '<span class="muted">소리를 찾을 수 없음</span>') + '</div>';
  if (vs === 'refused') h += '<div class="muted" style="margin-top:4px">' + esc(it.refuse_reason || it.error || '') + '</div>';
  if (canRetry){
    h += '<div style="margin-top:6px"><button class="btn sm" data-fl-retry="' + esc(key) + '"' +
      (can ? '' : ' disabled title="' + (vs === 'refused' ? '다시 합성할 수 없는 문장입니다 (사유는 위에 적혀 있습니다)' : vs === 'running' ? '이미 요청했거나 다시 합성 중이라 누를 수 없습니다' :
        vs === 'accepting' ? '채택을 요청한 문장이라 누를 수 없습니다' : '이 문장은 지금 재시도를 요청할 수 없는 상태입니다') + '"') + '>재시도</button>';
    if (canAccept && it.fail_audio_url)          // 「실패한 소리」가 있는 행에만 — 들어 보고 문제 없으면 정상 합성 결과로 채택
      h += ' <button class="btn sm" data-fl-accept="' + esc(key) + '"' + (it.can_accept ? ' title="실패한 소리를 들어 보고 문제가 없으면 정상 합성 결과로 채택합니다"' :
        ' disabled title="' + (vs === 'accepting' ? '이미 채택을 요청했습니다 — 곧 처리됩니다' : '이 소리는 지금 채택할 수 없는 상태입니다') + '"') + '>실패 아님</button>';
    h += '</div>';
  }
  return h;
}
function flRow(it, canRetry, canAccept){
  var key = flKey(it), can = !!it.can_retry || !!it.can_accept;
  var spk = it.speaker_id ? '<div class="mono">' + esc(it.speaker_id) + '</div><audio controls preload="none" src="' +
    esc('/refaudio/db/' + encodeURIComponent(it.source) + '/' + encodeURIComponent(it.speaker_id)) + '"></audio>' : '<span class="muted">—</span>';
  return '<tr>' +
    (canRetry ? (it.succeeded || it.accepted ? '<td></td>' : '<td><input type="checkbox" data-fl-sel="' + esc(key) + '"' + (can ? '' : ' disabled') + (flSel[key] ? ' checked' : '') + '></td>') : '') +
    '<td class="mono">' + esc(it.failed_at) + '</td>' +
    '<td class="txt">' + (it.text != null ? esc(it.text) + pronParen(it.text, it.pron) : '<span class="muted">(원문을 찾을 수 없음)</span>') + failAudio(it) + '</td>' +
    '<td>' + spk + '</td>' +
    '<td class="txt">' + esc(it.error || '—') + '<div><span class="som-seg-flag warn">' + esc(kindName(it.error_kind)) + '</span><span class="muted mono">' + esc(it.error_kind) + '</span></div></td>' +
    '<td>' + flState(it, canRetry, canAccept) + '</td></tr>';
}
function renderFailures(d){
  flData = d; flItems = d.items || [];
  var tr = $('fl-trunc');                    // 행이 너무 많아 최근 N건만 계산했을 때의 경고(분류·건수·숨김 판정이 그 범위 기준이다)
  tr.textContent = d.truncated ? '실패가 너무 많아 최근 ' + num(d.calculated_rows, 0) + '건만 계산합니다 (전체 ' + num(d.total_rows, 0) + '건). 오래된 실패는 이 목록과 건수에 들어 있지 않습니다.' : '';
  tr.style.display = d.truncated ? '' : 'none';
  var okKeys = {};
  flItems.forEach(function(it){ if (it.can_retry || it.can_accept) okKeys[flKey(it)] = true; });
  Object.keys(flSel).forEach(function(k){ if (!okKeys[k]) delete flSel[k]; });      // 이 쪽에 없는(다시 불러오며 밀려난) 선택은 버린다
  var hint = $('fl-hint');
  if (!d.has_table){
    $('fl-summary').innerHTML = '<span class="muted">분류별 건수를 보여 줄 수 없습니다</span>';
    $('fl-bulk').style.display = 'none'; $('fl-count').textContent = '';
    $('fl-result').innerHTML = '<div class="som-loading">실패 목록은 DB 업그레이드 뒤에 보입니다. 상태 탭의 실패 건수는 집계표에서 센 숫자라 지금도 보이지만, 어떤 문장이 왜 실패했는지 담는 표는 업그레이드 때 새로 생깁니다. 그때 지금까지의 실패도 이 목록에 채워집니다.</div>';
    return;
  }
  fillSelect('fl-kind', d.kinds.map(function(k){ return k.kind; }), kindName);
  var tot = d.kinds.reduce(function(a, k){ return a + k.n; }, 0);
  $('fl-summary').innerHTML = '<span id="fl-pending" style="font-size:14px;font-weight:700;margin-right:10px">처리할 실패 ' + num(d.total_all, 0) + '건</span>' +
    '<span class="som-flabel">분류별 건수</span>' +
    chipBtn('var(--muted-dim)', '전체', num(tot, 0) + '건', 'data-fl-kind=""', '분류 필터 해제') +
    d.kinds.map(function(k){ return chipBtn('var(--red)', kindName(k.kind), num(k.n, 0) + '건', 'data-fl-kind="' + esc(k.kind) + '"', k.kind + ' — 누르면 이 분류만 봅니다'); }).join('');
  $('fl-count').textContent = num(d.total, 0) + '건';
  var canRetry = !!d.retry_enabled, canAccept = canRetry && !!d.accept_enabled;       // 채택은 재시도와 같은 계정·같은 DB 라 재시도가 켜져 있을 때만
  hint.innerHTML = '처리할 실패 목록입니다. <b>어떤 문장이 어떤 이유로</b> 실패했는지 보고, ' +
    (canRetry ? '<b>재시도</b>를 누르면 같은 화자·같은 문장으로 다시 합성합니다. 「재시도 필요」「재시도 실패」인 문장만 다시 요청할 수 있습니다.' :
      '<b>이 화면에서는 재시도를 할 수 없습니다</b> (' + (d.retry_note ? esc(d.retry_note) : '재시도용 DB 계정이 설정되지 않아 목록만 보여 줍니다') + ').');
  if (canAccept) hint.innerHTML += ' 「실패한 소리」를 들어 보고 문제가 없으면 <b>실패 아님</b>을 눌러 정상 합성 결과로 채택합니다(끝 폭주·무음 판정이 잘못 잡은 소리).';
  var histState = $('fl-state').value, hist = histState === 'succeeded' || histState === 'accepted';       // 재시도 성공·채택됨 이력 보기 — 다시 요청할 일이 없다
  if (histState === 'succeeded') hint.innerHTML = '재시도로 다시 합성해 <b>성공한 문장</b>의 이력입니다(문장당 한 줄). 소리를 눌러 새로 만든 소리를 들어 볼 수 있습니다. 「처리할 실패」 건수에는 들어 있지 않습니다.';
  if (histState === 'accepted') hint.innerHTML = '사람이 들어 보고 <b>문제가 없다고 채택한 문장</b>의 이력입니다(문장당 한 줄). 소리를 눌러 정상 합성 결과로 들어간 소리를 들어 볼 수 있습니다. 「처리할 실패」 건수에는 들어 있지 않습니다.';
  $('fl-bulk').style.display = canRetry && !hist ? '' : 'none';
  $('fl-accept-sel').style.display = canAccept ? '' : 'none';
  var box = $('fl-result');
  if (!flItems.length){ box.innerHTML = '<div class="som-loading">' + (histState === 'accepted' ? '채택한 문장이 없어요' : hist ? '재시도로 성공한 문장이 없어요' : d.total_all ? '조건에 맞는 실패 문장이 없어요' : '실패한 문장이 없습니다') + '</div>'; flPaintSel(); return; }
  box.innerHTML = '<table class="som-seg-tbl"><thead><tr>' + (canRetry ? '<th></th>' : '') +
    '<th>시각</th><th>문장</th><th>화자</th><th>실패 이유 · 분류</th><th>재시도 상태</th></tr></thead><tbody>' +
    flItems.map(function(it){ return flRow(it, canRetry, canAccept); }).join('') + '</tbody></table>';
  box.appendChild(pager(d.total, flPage, FPAGE, function(pg){ flPage = pg; flSel = {}; loadFailures(); }));   // 쪽을 넘기면 선택을 지운다(보이는 선택 = 보내는 선택)
  flPaintSel();
}
function loadFailures(auto){
  getJSON(qs('/api/monitoring/failures', flParams())).then(function(d){
    if (auto && audioPlaying($('page-failures'))){ refreshPending = true; return; }   // 자동 갱신 응답이 재생 중에 오면 그리지 않고 다시 보류(직접 조작은 그대로 그린다)
    renderFailures(d);
  })
    .catch(function(e){ $('fl-result').innerHTML = '<div class="err">불러오기 실패: ' + esc(e.message) + '</div>'; });
}
function flReset(){ flPage = 0; flSel = {}; }
function gotoFailures(period){
  $('fl-kind').value = ''; $('fl-state').value = ''; $('fl-period').value = period || 'all';
  flReset(); showTab('failures');
}
function flMsg(text, bad){
  var el = $('fl-msg'); el.textContent = text; el.className = 'fl-msg' + (bad ? ' bad' : ''); el.style.display = text ? '' : 'none';
}
function openRetry(items, mode){
  if (!items.length) return;
  flPending = items; flMode = mode === 'accept' ? 'accept' : 'retry';
  $('fl-modal-title').textContent = flMode === 'accept' ? '실패 아님으로 채택할까요?' : '다시 합성할까요?';
  $('fl-modal-ok').textContent = flMode === 'accept' ? '채택 요청' : '다시 합성 요청';
  $('fl-modal-msg').textContent = (flMode === 'accept' ?
    items.length + '건의 「실패한 소리」를 들어 보고 문제가 없다고 확인한 경우에만 누르세요. 이 소리를 정상 합성 결과로 데이터에 넣습니다. 되돌리기는 어렵습니다.' :
    items.length + '건의 문장을 같은 화자·같은 문장으로 다시 합성합니다. 요청하면 「재시도 요청됨」으로 바뀌고, 곧 합성 대기로 넘어갑니다.') +
    (items.length === 1 && items[0].text ? ' 문장: ' + String(items[0].text).slice(0, 80) : '');
  $('fl-modal-ok').disabled = false;
  $('fl-modal').style.display = 'flex';
  $('fl-who').focus && $('fl-who').focus();
}
function closeRetry(){ $('fl-modal').style.display = 'none'; flPending = []; flMode = 'retry'; runPendingRefresh(); }
function postJSON(url, body){
  return fetch(url, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)}).then(function(r){
    return r.json().then(function(j){ if (!r.ok) throw new Error(j.error || ('HTTP ' + r.status)); return j; }); });
}
function submitRetry(){
  var items = flPending.slice(), who = $('fl-who').value.trim(), groups = {}, accept = flMode === 'accept', url = accept ? '/api/monitoring/accept' : '/api/monitoring/retry';
  items.forEach(function(it){ (groups[it.source] = groups[it.source] || []).push(Number(it.utt_id)); });
  $('fl-modal-ok').disabled = true;
  var asked = 0, changed = 0, failed = [];
  var chain = Promise.resolve();
  Object.keys(groups).forEach(function(src){
    chain = chain.then(function(){
      return postJSON(url, {utt_ids: groups[src], requested_by: who, source: src}).then(function(j){
        asked += j.asked; changed += j.changed; }).catch(function(e){ failed.push(e.message); });
    });
  });
  chain.then(function(){
    closeRetry(); flSel = {};
    if (failed.length) flMsg((accept ? '채택' : '재시도') + ' 요청 중 문제가 있었습니다: ' + failed.join(' / ') + (changed ? ' (일부 ' + changed + '건은 요청됨)' : ''), true);
    else if (accept) flMsg(changed + '건을 채택하도록 요청했습니다. 곧 정상 합성 결과로 들어갑니다.' + (changed < asked ? ' (' + (asked - changed) + '건은 이미 채택을 요청했거나 채택할 수 없는 상태라 건너뛰었습니다)' : ''), false);
    else flMsg(changed + '건을 다시 합성하도록 요청했습니다.' + (changed < asked ? ' (' + (asked - changed) + '건은 이미 요청됐거나 다시 합성 중이라 건너뛰었습니다)' : ''), false);
    loadFailures();
  });
}
$('fl-reload').addEventListener('click', function(){ flMsg(''); loadFailures(); });
['fl-kind', 'fl-state', 'fl-period'].forEach(function(id){ $(id).addEventListener('change', function(){ flReset(); loadFailures(); }); });
$('fl-summary').addEventListener('click', function(e){
  var t = e.target.closest && e.target.closest('[data-fl-kind]');
  if (t){ $('fl-kind').value = t.dataset.flKind; flReset(); loadFailures(); }
});
$('fl-result').addEventListener('change', function(e){
  var k = e.target.dataset && e.target.dataset.flSel;
  if (k){ if (e.target.checked) flSel[k] = true; else delete flSel[k]; flPaintSel(); }
});
$('fl-result').addEventListener('click', function(e){
  var a = e.target.closest && e.target.closest('[data-fl-accept]');
  if (a){ openRetry(flItems.filter(function(it){ return flKey(it) === a.dataset.flAccept && it.can_accept; }), 'accept'); return; }
  var t = e.target.closest && e.target.closest('[data-fl-retry]');
  if (!t) return;
  openRetry(flItems.filter(function(it){ return flKey(it) === t.dataset.flRetry && it.can_retry; }));
});
$('fl-all').addEventListener('change', function(){
  var on = this.checked;
  flItems.forEach(function(it){ if (it.can_retry){ if (on) flSel[flKey(it)] = true; else delete flSel[flKey(it)]; } });
  renderFailures(flData);
});
$('fl-retry-sel').addEventListener('click', function(){
  openRetry(flItems.filter(function(it){ return flSel[flKey(it)] && it.can_retry; }));
});
$('fl-accept-sel').addEventListener('click', function(){
  openRetry(flItems.filter(function(it){ return flSel[flKey(it)] && it.can_accept; }), 'accept');
});
$('fl-modal-cancel').addEventListener('click', closeRetry);
$('fl-modal-ok').addEventListener('click', submitRetry);
// 상태 탭의 「실패 N건」 칩 → 실패 탭 (오늘 칸이면 기간 = 오늘)
$('matrix').addEventListener('click', function(e){
  var t = e.target.closest && e.target.closest('[data-goto-fail]');
  if (t) gotoFailures(t.dataset.gotoFail);
});

/* ───────── 탭 전환·자동 갱신 (크롤러 페이지와 같은 폴링 방식) ───────── */
// 소리가 재생 중이면 자동 갱신이 목록을 다시 그려 재생이 끊긴다 → 자동 갱신(force 아님)만 보류했다가 멈추면 한 번 실행
var refreshPending = false;
function audioPlaying(root){
  var list = (root || document).querySelectorAll('audio');
  for (var i = 0; i < list.length; i++){ if (!list[i].paused && !list[i].ended) return true; }
  return false;
}
function runPendingRefresh(){
  if (refreshPending && !audioPlaying(document) && $('fl-modal').style.display === 'none'){ refreshPending = false; refresh(false); }
}
document.addEventListener('pause', runPendingRefresh, true);
document.addEventListener('ended', runPendingRefresh, true);
function refresh(force){
  if (force) refreshPending = false;
  else if (audioPlaying($('page-' + curTab))){ refreshPending = true; return; }
  stamp();
  if (curTab === 'status') loadStatus();
  else if (curTab === 'workers') loadWorkers();
  else if (curTab === 'failures') loadFailures(!force);
  else if (curTab === 'listen' && force){ initListen(); }
  else if (curTab === 'spstat') loadSpStat();
}
function showTab(tab){
  document.querySelectorAll('audio').forEach(function(a){ a.pause(); });
  curTab = tab;
  document.querySelectorAll('#subtabs button').forEach(function(x){ x.classList.toggle('on', x.dataset.tab === tab); });
  document.querySelectorAll('.tab-page').forEach(function(p){ p.classList.toggle('on', p.id === 'page-' + tab); });
  if (tab === 'listen') initListen();
  refresh(true);
}
document.querySelectorAll('#subtabs button').forEach(function(b){
  b.addEventListener('click', function(){ showTab(b.dataset.tab); });
});
loadHealth();
refresh(true);
setInterval(function(){ if (curTab === 'workers') refresh(false); }, 15000);   // 작업자: 15초
setInterval(function(){ if (curTab === 'status') refresh(false); }, 60000);  // 상태: 60초
setInterval(function(){ if (curTab === 'spstat') refresh(false); }, 60000);  // Speaker 현황: 60초(서버 캐시가 60초)
setInterval(function(){ if (curTab === 'failures' && $('fl-modal').style.display === 'none') refresh(false); }, 30000);  // 실패: 30초(확인 창이 열려 있으면 쉰다)
setInterval(loadHealth, 60000);
loadWorkDot();
setInterval(function(){ if (curTab !== 'workers') loadWorkDot(); }, 15000);   // 신호등: 15초(작업자 탭은 그 탭 갱신이 칠한다)
})();
</script>
</body>
</html>
"""
