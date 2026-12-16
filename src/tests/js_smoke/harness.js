// 모니터링 페이지 JS 를 가짜 DOM 위에서 실제 API 응답(덤프)으로 돌려 본다. (브라우저가 없는 환경의 대체 점검)
const fs = require('fs');
const dir = process.argv[2];
const html = fs.readFileSync(dir + '/page.html', 'utf8');
const script = html.split('<script>')[1].split('</script>')[0];
const ids = new Set([...html.matchAll(/id="([^"]+)"/g)].map(m => m[1]));
const data = {};
for (const k of ['health', 'snapshot', 'daily', 'daemons', 'deadline', 'bins', 'speaker_stats', 'listen_speakers', 'speaker_utterances',
                 'failures', 'failures_noretry', 'failures_v4', 'failures_succeeded', 'failures_failaudio', 'failures_accept', 'failures_accepted', 'failures_accept_off', 'accept', 'retry'])
  data[k] = JSON.parse(fs.readFileSync(`${dir}/${k}.json`, 'utf8'));
const TABS = ['status', 'workers', 'spstat', 'listen', 'failures'];     // 실패 탭은 탭 줄 맨 끝

function makeEl(id) {
  const e = {
    id, _html: '', textContent: '', style: {}, className: '', value: '', checked: false, disabled: false, title: '', dataset: {}, children: [],
    handlers: {}, attrs: {},
    classList: { _s: new Set(), add(c) { this._s.add(c); }, remove(c) { this._s.delete(c); },
      toggle(c, f) { if (f === undefined) f = !this._s.has(c); f ? this._s.add(c) : this._s.delete(c); }, contains(c) { return this._s.has(c); } },
    addEventListener(t, f) { (this.handlers[t] = this.handlers[t] || []).push(f); },
    appendChild(c) { this.children.push(c); return c; },
    setAttribute(k, v) { this.attrs[k] = String(v); }, getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; },
    querySelector() { return null; }, pause() {}, closest() { return null; },
    querySelectorAll(sel) {   // audio 는 전역 가짜 목록, 쪽 이동 단추(pager 가 만든 요소 안의 button[data-d]) 만 흉내 낸다
      if (sel === 'audio') return audios;
      if (sel === 'button' && this._html.includes('data-d=')) this._btns = this._btns || [...this._html.matchAll(/data-d="(-?\d)"/g)].map(m => { const b = makeEl('pg'); b.dataset.d = m[1]; return b; });
      return this._btns || [];
    }, getBoundingClientRect() { return { left: 0, width: 100, height: 100 }; },
  };
  Object.defineProperty(e, 'innerHTML', { get() { return this._html + this.children.map(c => c.innerHTML).join(''); }, set(v) { this._html = v; this.children = []; } });
  return e;
}
const byId = {}, bySel = {};
const audios = [], docHandlers = {};      // 가짜 audio 요소(재생 중 여부 = paused/ended 속성)와 document 에 단 이벤트 리스너
const document = {
  getElementById(id) { if (!ids.has(id)) throw new Error('HTML 에 없는 id: ' + id); return byId[id] = byId[id] || makeEl(id); },
  createElement() { return makeEl('new'); },
  addEventListener(t, f) { (docHandlers[t] = docHandlers[t] || []).push(f); },
  querySelectorAll(sel) {
    if (sel === 'audio') return audios;
    if (bySel[sel]) return bySel[sel];
    let list = [];
    if (sel === '#matrix .cell') list = Array.from({ length: 6 }, (_, i) => makeEl('cell' + i));
    else if (sel === '#subtabs button') list = TABS.map(t => { const b = makeEl('tab-' + t); b.dataset.tab = t; return b; });
    else if (sel === '.tab-page') list = TABS.map(t => makeEl('page-' + t));
    return bySel[sel] = list;
  },
};
const fetched = [], posted = [];
const routes = { '/api/monitoring/health': 'health', '/api/monitoring/snapshot': 'snapshot', '/api/monitoring/daily': 'daily',
  '/api/monitoring/daemons': 'daemons', '/api/monitoring/deadline': 'deadline', '/api/monitoring/bins': 'bins',
  '/api/monitoring/speaker_stats': 'speaker_stats', '/api/monitoring/listen_speakers': 'listen_speakers', '/api/monitoring/speaker_utterances': 'speaker_utterances',
  '/api/monitoring/failures': 'failures' };
let failuresGate = null;   // Promise 를 두면 실패 목록 응답이 그 Promise 가 풀릴 때까지 늦어진다(응답 지연 흉내)
let retryReply = null;     // null = 덤프(data.retry) 그대로, {status, body} = 오류 응답 흉내
global.fetch = (url, opts) => {
  if (opts && opts.method === 'POST') {
    posted.push({ url, body: JSON.parse(opts.body), headers: opts.headers });
    const r = retryReply || { status: 200, body: data.retry };
    return Promise.resolve({ ok: r.status < 400, status: r.status, json: () => Promise.resolve(r.body) });
  }
  fetched.push(url);
  const key = routes[url.split('?')[0]];
  if (!key) return Promise.resolve({ ok: false, status: 404, json: () => Promise.resolve({ error: 'no route ' + url }) });
  const resp = { ok: true, status: 200, json: () => Promise.resolve(data[key]) };
  return key === 'failures' && failuresGate ? failuresGate.then(() => resp) : Promise.resolve(resp);
};
global.document = document;
global.window = { addEventListener() {} };
const intervals = [], timers = [];
global.setInterval = (f, ms) => { intervals.push(ms); timers.push([ms, f]); return 1; };
global.requestAnimationFrame = f => f();
process.on('unhandledRejection', e => { console.log('UNHANDLED', e); process.exitCode = 1; });

const tick = () => new Promise(r => setTimeout(r, 30));
(async () => {
  new Function(script)();           // IIFE 실행: 구문 오류·초기 호출 오류를 잡는다
  await tick();
  const fails = [];
  const check = (name, cond) => { if (!cond) fails.push(name); console.log((cond ? 'OK   ' : 'FAIL ') + name); };
  const cells = bySel['#matrix .cell'];
  const tabs = bySel['#subtabs button'];
  const click = async (el) => { for (const h of (el.handlers.click || [])) h.call(el, { target: el }); await tick(); };
  // 사용자가 누른 안쪽 요소(칩·단추)를 흉내 낸 이벤트: closest(selector) 가 dataset 을 가진 요소를 돌려준다
  const fire = async (el, type, sel, dataset, extra) => {
    const hit = { dataset, checked: !!(extra && extra.checked) };
    const ev = { target: Object.assign({ dataset, checked: hit.checked, closest: s => (s === sel ? hit : null) }, extra || {}) };
    for (const h of (el.handlers[type] || [])) h.call(el, ev);
    await tick();
  };
  const noTitle = (s) => s.replace(/title="[^"]*"/g, '');

  check('상태: 합성 시간 셀', cells[0].innerHTML.includes('15시간') || cells[0].innerHTML.includes('15.0'));
  check('상태: 총 생성 크기 셀', cells[4].innerHTML.includes('GB') && cells[5].innerHTML.includes('+'));
  // 텍스트 재사용(R17): 요약 카드는 뺐고 경고줄(무효 횟수·소진 화자)만. 시드: 무효 70·소진 1명·버림 0
  const warn = byId['text-warn'].textContent;
  check('상태: 텍스트 경고(무효 횟수·소진 화자, 버림 0 이면 없음)', byId['text-warn'].style.display === 'block' &&
    warn.includes('쓸 수 없는 줄을 지나간 횟수 70') && warn.includes('새 문장이 없어 멈춘 화자 1명') && !warn.includes('버려진'));
  check('상태: 인프라 칩·어제 칩 없음', !cells[0].innerHTML.includes('chip') && !cells[1].innerHTML.includes('어제'));
  check('상태: 추세는 전체 한 색(인프라 단추 없음)', !byId['trend-legend'].innerHTML.includes('legend-btn') &&
    (byId['chart-bars'].innerHTML.match(/bar-seg/g) || []).length === 14);
  check('상태: 14일 막대', (byId['chart-bars'].innerHTML.match(/bar-col/g) || []).length === 14);
  check('상태: 실패 칩은 누르는 단추(전체·오늘)', cells[2].innerHTML.includes('chip-btn') && cells[2].innerHTML.includes('data-goto-fail="all"') &&
    cells[3].innerHTML.includes('chip-btn') && cells[3].innerHTML.includes('data-goto-fail="today"') && cells[2].innerHTML.includes('실패'));

  // 「실패」 기준 = 아직 해결 안 된 실패(실패 탭 기본 보기와 같은 수). 누적 시도(utt_fail·fail_rate)는 화면에 쓰지 않는다(API 에만 남는 감사용)
  const S = data.snapshot, pct1 = r => (r * 100).toLocaleString('ko-KR', { maximumFractionDigits: 1, minimumFractionDigits: 0 });
  check('상태: 실패 칩 글자는 「실패 N건」 그대로, N 은 해결 안 된 실패(누적 시도 수가 아니다)', S.open_fail === 10 && S.utt_fail !== S.open_fail &&
    cells[2].innerHTML.includes('실패 <span class="v">10건</span>') && !cells[2].innerHTML.includes(Number(S.utt_fail).toLocaleString('ko-KR') + '건') &&
    cells[3].innerHTML.includes('실패 <span class="v">' + S.today_open_fail + '건</span>') && !cells[3].innerHTML.includes(Number(S.today_utt_fail).toLocaleString('ko-KR') + '건'));
  check('상태: 실패율은 해결 안 된 실패 ÷ (성공 + 해결 안 된 실패) — 전체·오늘 칸 모두 새 필드', cells[2].innerHTML.includes('(실패율 ' + pct1(S.open_fail_rate) + '%)') &&
    cells[3].innerHTML.includes('(실패율 ' + pct1(S.today_open_fail_rate) + '%)') && pct1(S.open_fail_rate) !== pct1(S.fail_rate));
  check('상태: 실패 칸 마우스 설명이 새 정의(아직 해결 안 된 실패 · 재시도로 성공하면 빠진다)', /title="[^"]*실패율 = 아직 해결 안 된 실패 ÷ \(성공 \+ 아직 해결 안 된 실패\)[^"]*재시도로 성공/.test(cells[2].innerHTML) &&
    /title="[^"]*오늘 실패율 = 오늘 아직 해결 안 된 실패 ÷[^"]*"/.test(cells[3].innerHTML) && !/title="실패한 문장 ÷ \(성공 \+ 실패\)\./.test(cells[2].innerHTML) && !cells[2].innerHTML.includes('10건+'));
  data.snapshot = Object.assign({}, S, { open_fail_truncated: true, open_fail_basis: 'legacy' });
  await click(tabs[1]); await click(tabs[0]);
  check('상태: 실패가 너무 많아 잘리면 칩 숫자 옆 「+」·설명에 이유, 실패 목록 표가 없으면(legacy) 옛 값 안내', cells[2].innerHTML.includes('<span class="v">10건+</span>') && cells[3].innerHTML.includes('건+</span>') &&
    cells[2].innerHTML.includes('최근 일부만 계산한 수입니다') && cells[2].innerHTML.includes('집계표의 누적 시도 값'));
  data.snapshot = S;
  await click(tabs[1]); await click(tabs[0]);
  check('상태: 정상 범위로 돌아오면 「+」·안내가 사라진다', !cells[2].innerHTML.includes('건+') && !cells[2].innerHTML.includes('최근 일부만'));

  // ---- 상단 사이렌: 소스 하나 → 단추·테두리 없이 제목 옆 아이콘만, 색 = 합성 데몬 상태
  const siren = byId['hc-work'];
  check('상단: 소스 하나면 소스 단추·테두리 없음', byId['src-seg'].style.display === 'none' && byId['src-seg'].innerHTML === '');
  check('상단: 사이렌 아이콘이 제목 안에 있다', /<h1>[^<]*<span class="siren[^"]*" id="hc-work"[^>]*><svg/.test(html));
  check('상단: 사이렌 = 합성 데몬 상태(시드에 끊김 → 빨강)', siren.className === 'siren down' && siren.title.includes('끊김') && siren.title.includes('합성 데몬'));
  check('상단: title 과 aria-label 이 같은 내용(합성 데몬 … / DB …)', siren.getAttribute('aria-label') === siren.title && siren.title.includes(' / DB 연결 정상'));
  const dm = (procs, extra) => ({ nodes: [{ node: 'n1', infra_ids: ['x'], gpus: [{ gpu: '0', label: 'GPU 0', procs }] }].concat(extra || []),
    totals: {}, w10: {}, w60: {}, visible_hours: 24 });
  const pr = (o) => Object.assign({ worker_id: 'wX', role: 'synth', proc_index: 1, state: 'working', status: 'green', age_sec: 5, progress_age_sec: 20,
    processing_sec: 3600, current_batch_id: 7, slurm_job_id: '777', started_at: '2026-10-02 09:00:00', last_done_at: '2026-10-02 10:20:33',
    w10: { speed_x: 5, batches: 1, fail_rate: 0 }, w60: { speed_x: 5, batches: 3, fail_rate: 0.1 } }, o);
  const baseDaemons = JSON.parse(JSON.stringify(data.daemons));
  const setDaemons = async (d) => { data.daemons = d; await click(tabs[1]); };
  const colour = async (procs, extra) => { await setDaemons(dm(procs, extra)); return siren.className; };
  const cpuNode = (planner) => ({ node: 'node-cpu', infra_ids: ['x'], gpus: [{ gpu: null, label: 'GPU 없음 (CPU 작업)', procs: [planner] }] });
  check('사이렌 4색: 전부 일하는 중 → 초록(ok)', await colour([pr({}), pr({ worker_id: 'wY', proc_index: 2 })]) === 'siren ok');
  check('사이렌 4색: 멈춘 듯함·대기 중 → 노랑(warn)', await colour([pr({}), pr({ worker_id: 'wY', status: 'stall', state: 'working' })]) === 'siren warn' &&
    await colour([pr({}), pr({ worker_id: 'wY', status: 'idle', state: 'idle' })]) === 'siren warn');
  check('사이렌 4색: 끊김 → 빨강(down)', await colour([pr({}), pr({ worker_id: 'wY', status: 'dead' })]) === 'siren down');
  check('사이렌 4색: 합성 데몬 없음 → 회색(unknown)', await colour([pr({ status: 'stopped', state: 'stopped' })]) === 'siren unknown' &&
    await colour([]) === 'siren unknown');
  check('사이렌: 계획 데몬(planner)이 끊김이면 빨강 + 「계획 데몬 끊김」', await colour([pr({})], [cpuNode(pr({ role: 'planner', worker_id: 'wp', status: 'dead' }))]) === 'siren down' &&
    siren.title.includes('계획 데몬 끊김') && siren.title.includes('일하는 중 1'));
  check('사이렌: 계획 데몬이 끊김이 아니면 색에 영향 없음(대기·정지 의심 모두)', await colour([pr({})], [cpuNode(pr({ role: 'planner', worker_id: 'wp', status: 'idle', state: 'idle' }))]) === 'siren ok' &&
    await colour([pr({})], [cpuNode(pr({ role: 'planner', worker_id: 'wp', status: 'stall' }))]) === 'siren ok' &&
    !siren.title.includes('계획 데몬 끊김'));
  check('사이렌: 합성 데몬 수만 센다(계획 데몬은 「일하는 중 N」에 안 든다)', await colour([pr({})], [cpuNode(pr({ role: 'planner', worker_id: 'wp', status: 'green' }))]) === 'siren ok' &&
    siren.title.includes('일하는 중 1 ·'));
  data.daemons = baseDaemons;

  // ---- 데몬 상태 탭
  await click(tabs[1]);
  const grid = byId['daemon-grid'].innerHTML, gridText = noTitle(grid);
  check('데몬 상태: 탭 이름·요약 줄·설명·멈춘 것 보기가 없다', /data-tab="workers">데몬 상태</.test(html) && !ids.has('workers-summary') && !ids.has('show-stopped') &&
    !html.split('id="page-workers"')[1].split('id="page-failures"')[0].includes('<div class="hint"'));
  check('데몬 상태: 노드·GPU 제목과 카드', grid.includes('daemon-node-title') && grid.includes('node-a') && grid.includes('GPU 0') && grid.includes('daemon-box'));
  check('데몬 상태: GPU 제목은 이름만(속도·시간당 분량·끊김 수 없음)', !/daemon-gpu-title"><b>GPU 0<\/b>[^<]/.test(grid) && !gridText.includes('시간분') && !gridText.includes('속도') && !gridText.includes('×'));
  check('데몬 상태: 카드 3줄(데몬 N · 상태 한 줄 · 마지막 완료)', gridText.includes('데몬 1') && gridText.includes('데몬 2') && (gridText.match(/마지막 완료/g) || []).length === 4);
  check('데몬 상태: 상태 문구(처리 중·정지 의심·무소식·대기 중)', gridText.includes('처리 중 ') && gridText.includes('정지 의심 ') && gridText.includes('무소식') && gridText.includes('대기 중 '));
  check('데몬 상태: 끊김은 빨강 점·카드 강조', grid.includes('dbx-dot dead') && grid.includes('daemon-box dead') && grid.includes('dbx-status dead'));
  check('데몬 상태: 마지막 완료 시각(시:분)', /마지막 완료 \d\d:\d\d/.test(gridText) && /마지막 완료 —/.test(gridText));
  check('데몬 상태: 자세한 정보는 카드 title(job·시작·속도·실패율·처리 중 묶음)', /title="[^"]*job 777/.test(grid) && /title="[^"]*시작 /.test(grid) && /title="[^"]*×60/.test(grid) &&
    /title="[^"]*실패율\(1시간\)/.test(grid) && /title="[^"]*처리 중: 묶음 #202/.test(grid));
  check('데몬 상태: 합성 데몬만 — 계획 데몬·CPU 노드·옛 인프라 줄이 안 나온다', !grid.includes('node-cpu') && !grid.includes('GPU 없음') && !/계획/.test(grid) && !grid.includes('planner') &&
    !grid.includes('wp'));
  check('데몬 상태: 멈춘 데몬은 늘 숨긴다(GPU 2·sigterm 없음)', !grid.includes('GPU 2') && !grid.includes('sigterm') && !grid.includes('멈춤'));
  await setDaemons(dm([pr({ status: 'stopped', state: 'stopped' })], [cpuNode(pr({ role: 'planner', worker_id: 'wp' }))]));
  check('데몬 상태: 보여 줄 합성 데몬이 없으면 안내 한 줄', byId['daemon-grid'].innerHTML.includes('최근 24시간 안에 활동한 데몬이 없습니다') && !byId['daemon-grid'].innerHTML.includes('node-cpu'));
  const gp = (node, gpu, procs) => ({ node, infra_ids: ['x'], gpus: [{ gpu, label: 'GPU ' + gpu, procs }] });
  const stoppedOnly = gp('node-stopped', '0', [pr({ worker_id: 's1', status: 'stopped', state: 'stopped' }), pr({ worker_id: 's2', proc_index: 2, status: 'stopped', state: 'stopped' })]);
  stoppedOnly.gpus.push({ gpu: '1', label: 'GPU 1', procs: [pr({ worker_id: 's3', status: 'stopped', state: 'stopped' })] });
  const deadNode = gp('node-dead', '3', [pr({ worker_id: 'd1', status: 'dead', age_sec: 900 }), pr({ worker_id: 'd2', proc_index: 2, status: 'stopped', state: 'stopped' })]);
  const mixed = gp('node-mix', '0', [pr({ worker_id: 'm1', status: 'stopped', state: 'stopped' })]);
  mixed.gpus.push({ gpu: '1', label: 'GPU 1', procs: [pr({ worker_id: 'm2', status: 'green' })] });
  await setDaemons(dm([pr({})], [stoppedOnly, deadNode, mixed]));
  const g2 = byId['daemon-grid'].innerHTML;
  check('데몬 상태: 전부 멈춘(stopped) 노드는 제목도 안 나온다', !g2.includes('node-stopped') && !g2.includes('GPU 0</b></div><div class="daemon-row"></div>') && !/daemon-node-title">🖥 [^<]*<\/div>(?!<div class="daemon-gpus"><div class="daemon-gpu"><div class="daemon-gpu-title)/.test(g2));
  check('데몬 상태: GPU 는 노드마다 2개씩 한 줄(격자)', grid.includes('<div class="daemon-gpus"><div class="daemon-gpu"><div class="daemon-gpu-title">'));
  check('데몬 상태: 끊김(dead)이 있는 노드는 나오고 빨강, 같이 있는 멈춘 데몬은 숨는다', g2.includes('node-dead') && g2.includes('GPU 3') && g2.includes('daemon-box dead') &&
    (g2.match(/daemon-box dead/g) || []).length === 1);
  const mix = g2.split('node-mix')[1] || '';
  check('데몬 상태: 멈춘 데몬만 있는 GPU 는 제목 없이 건너뛴다(같은 노드의 다른 GPU 는 나온다)', mix.includes('GPU 1') && !mix.includes('GPU 0'));
  check('데몬 상태: 노드 제목마다 그 아래 보일 데몬이 1개 이상', (g2.match(/daemon-node-title/g) || []).length === 3 && (g2.match(/daemon-box/g) || []).length === 3);
  await setDaemons(dm([pr({ status: 'idle', state: 'idle', progress_age_sec: 125 }), pr({ worker_id: 'wZ', proc_index: 3, status: 'starting', state: 'starting', progress_age_sec: null, age_sec: 40 })]));
  check('데몬 상태: 대기 중 경과 시간(fdur) · 시작 중도 대기 중', byId['daemon-grid'].innerHTML.includes('대기 중 2분 5초') && byId['daemon-grid'].innerHTML.includes('대기 중 40초'));
  await setDaemons(dm([pr({ status: 'dead', age_sec: 700 })]));
  check('데몬 상태: 끊김 한 줄 「N분 무소식」', byId['daemon-grid'].innerHTML.includes('11분 40초 무소식'));
  data.daemons = baseDaemons;

  await click(tabs[0]);
  const dl = byId['eta-root'].innerHTML;
  check('상태: 마감 예상 상자(예상 도달일·속도 비교)만, 구간 분포·화자 편차·목표 진행 없음 — 제목은 상자 밖 섹션 제목', html.includes('<h2 class="section-title">마감 예상 — 지금 속도가 이어진다면</h2>') && !html.includes('예상 도달일 — 지금') && !dl.includes('지금 속도가 이어진다면') && dl.includes('<span>예상 도달일</span>') && dl.includes('필요한 속도') && dl.includes('현재 속도') &&
    !dl.includes('구간별 생성 음성 duration') && !dl.includes('화자 간 누적 시간 편차') && !dl.includes('마감까지'));

  // ---- 예상 도달일 상자(2026-10-03): 「최근 N일」 속도 줄 없음 · 진행 한 줄 · 반원 계기판
  const D0 = data.deadline;
  const showEta = async (over) => { data.deadline = Object.assign({}, D0, over || {}); await click(tabs[1]); await click(tabs[0]); return byId['eta-root'].innerHTML; };
  const gauge = (h) => {
    const g = h.match(/<svg class="gauge"[^>]*>/); if (!g) return null;
    const attr = (re) => { const m = h.match(re); return m ? m[1] : null; };
    const svg = h.split('<svg class="gauge"')[1].split('</svg>')[0], after = h.split('</svg>')[1] || '';
    const tip = (attr(/class="gauge-needle" data-tip="([^"]*)"/) || 'NaN,NaN').split(',').map(Number);
    const ticks = [...svg.matchAll(/<text x="([\d.]+)" y="[^"]*" text-anchor="middle" font-size="10"[^>]*>([^<]*)</g)].map(m => ({ x: Number(m[1]), t: m[2] }));
    const vb = (attr(/viewBox="([^"]*)"/) || '0 0 0 0').split(' ').map(Number);
    return { kind: attr(/data-gauge="(\w+)"/), frac: Number(attr(/data-frac="([^"]*)"/)), angle: Number(attr(/data-angle="([^"]*)"/)),
      tip, needleDeg: 180 - Math.atan2(120 - tip[1], tip[0] - 120) * 180 / Math.PI, needleLen: Math.hypot(tip[0] - 120, tip[1] - 120),
      polys: (svg.split('class="gauge-needle"')[1] || '').split('</g>')[0].split('<polygon').length - 1,
      fill: attr(/class="gauge-fill"[^>]*style="stroke:([^;"]*)/), vb, svgW: Number(attr(/<svg class="gauge"[^>]*style="[^"]*width:(\d+)px/)),
      reqX: [attr(/class="gauge-req" x1="([^"]*)"/), attr(/class="gauge-req" x1="[^"]*" y1="[^"]*" x2="([^"]*)"/)],
      num: attr(/class="gauge-num"[^>]*>([^<]*)</), pct: attr(/class="gauge-pct"[^>]*>([^<]*)</), pctPx: Number(attr(/class="gauge-pct" style="font-size:(\d+)px/)),
      numInSvg: /class="gauge-num"/.test(svg) || /class="gauge-pct"/.test(svg), readoutAfterSvg: after.includes('class="gauge-readout"') && after.includes('class="gauge-num"') && after.includes('class="gauge-pct"'),
      word: attr(/class="gauge-word"[^>]*>([^<]*)</), label: attr(/>(필요한 속도 [\d,]+h\/일)</), ticks, aria: attr(/aria-label="([^"]*)"/) };
  };
  const E1 = await showEta({});
  check('상태: 「현재 속도 (최근 N일)」 줄과 「최근 N일 평균 속도로는 … 도달」 문장이 화면에 없다(API 필드 rate7_*·eta7_date 는 남아 있다)',
    !E1.includes('현재 속도 (최근') && !E1.includes('평균 속도로는') && 'rate7_h_per_day' in D0 && 'eta7_date' in D0 && E1.includes('가동한 시간('));
  const lineOf = (h) => { const m = h.match(/<div class="eta-line"[^>]*>([^<]*)<\/div>/); return m ? m[1] : null; };
  const parenOf = (h) => { const m = h.match(/<div class="eta-paren"[^>]*>([^<]*)<\/div>/); return m ? m[1] : null; };
  const md = (D0.deadline || '').slice(5).replace('-', '/'), ko = (n) => n.toLocaleString('ko-KR');
  const bigParts = [D0.days_elapsed != null ? '생성 시작 ' + ko(D0.days_elapsed) + '일째' : null, D0.eta_days_left != null ? '도달까지 ' + ko(D0.eta_days_left) + '일 남음' : null];
  const wantLine = bigParts.filter(Boolean).join(' · ');
  const vs = D0.eta_vs_deadline_days;
  const vsTxt = vs > 0 ? ko(vs) + '일 늦음' : vs < 0 ? ko(-vs) + '일 빠름' : '마감일과 같은 날';
  const wantParen = '(마감 ' + md + '까지 ' + ko(D0.days_left) + '일 · ' + vsTxt + ')';
  const at = (h, k) => h.indexOf(k);
  check('상태: 2단 배치 — 왼쪽 날짜 블록이 오른쪽 계기판보다 앞(DOM 순서 = 좁은 화면에서 날짜가 먼저), 한 상자 안의 grid, 같은 폭(1fr 1fr)', E1.includes('class="eta-grid"') && at(E1, 'class="eta-dates"') > at(E1, 'class="eta-grid"') &&
    at(E1, 'som-headline') > at(E1, 'class="eta-dates"') && at(E1, 'class="eta-gauge"') > at(E1, 'class="eta-paren"') && at(E1, '<svg class="gauge"') > at(E1, 'class="eta-gauge"') && (E1.match(/class="eta-grid"/g) || []).length === 1 &&
    html.includes('.eta-grid{display:grid;grid-template-columns:1fr 1fr;') && html.includes('align-items:stretch') && html.includes('@media (max-width:760px){.eta-grid{grid-template-columns:1fr}}'));
  check('상태: 날짜 블록 위·계기판 위에 작은 분할선 제목(「예상 도달일」·「속도 비교 (하루에 만드는 오디오 시간)」), 날짜 블록 내용은 칸 가운데(.eta-body)·줄은 왼쪽 정렬(.eta-inner)', /class="eta-dates"><div class="som-plat-divider"[^>]*><span>예상 도달일<\/span><\/div><div class="eta-body"><div class="eta-inner">/.test(E1) &&
    /class="eta-gauge"><div class="som-plat-divider"[^>]*><span>속도 비교 \(하루에 만드는 오디오 시간\)<\/span>/.test(E1) && html.includes('.eta-dates .eta-body{flex:1;display:flex;flex-direction:column;justify-content:center;align-items:center}') && html.includes('.eta-dates .eta-inner{text-align:left}'));
  check('상태: 날짜 블록 순서 ① 예상 도달일+판정 태그 → ② 「생성 시작 N일째 · 도달까지 N일 남음」 → ③ 괄호 문구', at(E1, 'som-headline') < at(E1, 'class="eta-line"') && at(E1, 'class="eta-line"') < at(E1, 'class="eta-paren"') &&
    E1.includes(D0.eta_date) && /som-pct-pill (ok|bad|warn)">[^<]+<\/span><\/div><div class="eta-line"/.test(E1));
  check('상태: ② 는 「생성 시작 N일째 · 도달까지 N일 남음」이고 「생산 N일째」는 없다', D0.days_elapsed >= 1 && D0.eta_days_left != null && lineOf(E1) === wantLine && wantLine.split(' · ').length === 2 && !E1.includes('생산'));
  const px = (re, h) => Number((h.match(re) || [])[1]);
  check('상태: ② 는 ① 날짜(38px)보다 작고 본문(14px)·괄호(12px)보다 확실히 크다(20px)', px(/class="som-num" style="font-size:(\d+)px/, E1) === 38 && px(/class="eta-line" style="font-size:(\d+)px/, E1) === 20 && px(/class="eta-paren" style="font-size:(\d+)px/, E1) === 12);
  check('상태: ③ 괄호 안 작은 글씨 「(마감 MM/DD까지 N일 · N일 빠름)」, 「마감보다 N일」 태그는 따로 없다', parenOf(E1) === wantParen && !E1.includes('마감보다 ') && !/som-pct-pill[^>]*>[^<]*일 (빠름|늦음)/.test(E1) && (E1.match(/som-pct-pill/g) || []).length === 1);
  check('상태: 늦을 때는 「N일 늦음」·같은 날·마감 오늘·마감 지남 문구', parenOf(await showEta({ eta_vs_deadline_days: 4 })).includes('· 4일 늦음)') && parenOf(await showEta({ eta_vs_deadline_days: 0 })).includes('· 마감일과 같은 날)') &&
    parenOf(await showEta({ days_left: 0 })).startsWith('(마감은 오늘 · ') && parenOf(await showEta({ days_left: -3 })).startsWith('(마감이 3일 지남 · ') && !(await showEta({ eta_vs_deadline_days: 4 })).includes('마감보다'));
  check('상태: 값이 없는 칸은 뺀다(도달일 없음·시작일 없음·마감 없음·모두 없음)', lineOf(await showEta({ eta_days_left: null })) === '생성 시작 ' + ko(D0.days_elapsed) + '일째' &&
    lineOf(await showEta({ days_elapsed: null, start_date: null })) === '도달까지 ' + ko(D0.eta_days_left) + '일 남음' &&
    parenOf(await showEta({ deadline: null, days_left: null })) === '(' + vsTxt + ')' && parenOf(await showEta({ eta_vs_deadline_days: null })) === '(마감 ' + md + '까지 ' + ko(D0.days_left) + '일)' &&
    lineOf(await showEta({ days_elapsed: null, eta_days_left: null })) === null && parenOf(await showEta({ deadline: null, days_left: null, eta_vs_deadline_days: null })) === null);
  const g0 = gauge(E1);
  check('상태: 속도 비교는 가로 막대가 아니라 반원 계기판 하나(SVG, 필요한 속도 기준선·라벨 「필요한 속도 N h/일」)', g0 && !E1.includes('som-yrow') && (E1.match(/<svg class="gauge"/g) || []).length === 1 && g0.label === '필요한 속도 ' + Math.round(D0.required_h_per_day).toLocaleString('ko-KR') + 'h/일' &&
    g0.reqX[0] === '120.0' && g0.reqX[1] === '120.0' && !/<script|<img|href=/.test(E1.split('<svg class="gauge"')[1].split('</svg>')[0]));
  check('계기판: viewBox "8 0 224 142"·폭 224px', g0.vb.join(' ') === '8 0 224 142' && g0.svgW === 224);
  check('계기판: gauge-word(이상/못 미침) 줄이 없다(aria-label 에만 이상/미달)', g0.word === null && !E1.includes('gauge-word') && !E1.includes('필요한 속도 이상') && !E1.includes('못 미침') && /aria-label="현재 속도 [\d,]+시간\/일, 필요한 속도의 [\d,]+% \((이상|미달)\)"/.test(E1));
  check('계기판: 숫자·% 는 SVG 밖 .gauge-readout(계기판 오른쪽 옆) — 11px', !g0.numInSvg && g0.readoutAfterSvg && E1.indexOf('class="gauge-readout"') > E1.indexOf('</svg>') && E1.indexOf('class="gauge-wrap"') < E1.indexOf('<svg class="gauge"') && g0.pctPx === 11);
  check('계기판: .gauge-wrap 은 flex·가운데 정렬·gap 56px', html.includes('.gauge-wrap{display:flex;align-items:center;justify-content:center;gap:56px;'));
  check('계기판: 바늘은 화살표(<g class="gauge-needle" data-tip="x,y"> + polygon 2개: 몸통·화살촉), 끝은 호 안쪽(중심에서 74), 구식 <line> 바늘 없음', g0.polys === 2 && Math.abs(g0.needleLen - 74) < 0.3 && !E1.includes('class="gauge-needle" x1') && /<g class="gauge-needle" data-tip="[\d.]+,[\d.]+">/.test(E1));

  const REQ = 11000;
  const g196Html = await showEta({ rate_h_per_day: 21575, required_h_per_day: REQ, rate_vs_required: 21575 / REQ }), g196 = gauge(g196Html);
  check('계기판: 현재 ≥ 필요 → 파랑·readout 「21,575h/일」·「필요한 속도의 196%」(SVG 밖), 「이상」 글자 줄 없음(aria-label 에만), 각도 = 현재/(2×필요)×180°, 화살표 끝(data-tip)이 그 각도', g196.kind === 'ok' && g196.fill === 'var(--blue)' && g196.num === '21,575h/일' && g196.pct === '필요한 속도의 196%' &&
    g196.word === null && g196.readoutAfterSvg && !g196.numInSvg && Math.abs(g196.angle - 21575 / (2 * REQ) * 180) < 0.1 && Math.abs(g196.needleDeg - g196.angle) < 0.6 && g196.aria.includes('196%') && g196.aria.includes('이상'));
  const gLowHtml = await showEta({ rate_h_per_day: REQ / 2, required_h_per_day: REQ }), gLow = gauge(gLowHtml);
  check('계기판: 미달 → 빨강(호·% 글자 색), 「못 미침」 글자 줄 없음(aria-label 에만 미달), 필요의 절반이면 눈금 1/4 지점(45°)', gLow.kind === 'low' && gLow.fill === 'var(--red)' && /class="gauge-pct" style="[^"]*color:var\(--red\)/.test(gLowHtml) && gLow.word === null && gLow.angle === 45 && Math.abs(gLow.needleDeg - 45) < 0.6 && gLow.pct === '필요한 속도의 50%' && gLow.aria.includes('미달'));
  check('계기판: 파랑일 때 % 글자 색도 파랑(색 판정이 호·% 에서 같다)', /class="gauge-pct" style="[^"]*color:var\(--blue\)/.test(g196Html) && !/class="gauge-pct" style="[^"]*color:var\(--red\)/.test(g196Html));
  const gEq = gauge(await showEta({ rate_h_per_day: REQ, required_h_per_day: REQ }));
  const gJust = gauge(await showEta({ rate_h_per_day: REQ - 1, required_h_per_day: REQ }));
  check('계기판: 현재 = 필요이면 파랑(경계는 이상), 1 모자라면 빨강 — 둘 다 바늘은 기준선(90°) 근처', gEq.kind === 'ok' && gEq.fill === 'var(--blue)' && gEq.angle === 90 && gJust.kind === 'low' && gJust.fill === 'var(--red)' && Math.abs(gJust.angle - 90) < 0.1);
  const gMax = gauge(await showEta({ rate_h_per_day: REQ * 3, required_h_per_day: REQ }));
  check('계기판: 2배를 넘으면 바늘은 끝(180°)에 멈추고 숫자는 실제 값(33,000h/일 · 300%)', gMax.angle === 180 && gMax.frac === 1 && Math.abs(gMax.needleDeg - 180) < 0.6 && gMax.num === '33,000h/일' && gMax.pct === '필요한 속도의 300%' && gMax.kind === 'ok');
  const tickOk = (g) => g.ticks.length === 2 && g.ticks[0].t === '0' && g.ticks[0].x === 34 && g.ticks[1].x === 206 && g.ticks.every(t => t.x - t.t.length * 3 >= g.vb[0] && t.x + t.t.length * 3 <= g.vb[0] + g.vb[2]);
  const t1 = gauge(await showEta({ rate_h_per_day: 1, required_h_per_day: 1 })), t2 = gauge(await showEta({ rate_h_per_day: 5, required_h_per_day: REQ })), t3 = gauge(await showEta({ rate_h_per_day: 5, required_h_per_day: 99999 })), t4 = gauge(await showEta({ rate_h_per_day: 5, required_h_per_day: 450000 }));
  check('계기판: 눈금 「0」과 「2배 값」은 호 양 끝 아래 가운데(text-anchor middle, x=34·206)이고 글자 폭(글자수×3)을 더해도 viewBox(8~232) 안 — 필요 속도 1·11,000·99,999·450,000 에서(2배 값 2·22,000·199,998·900,000)',
    [g0, t1, t2, t3, t4].every(tickOk) && [t1, t2, t3, t4].map(g => g.ticks[1].t).join('|') === '2|22,000|199,998|900,000' && t3.ticks[1].x + 7 * 3 <= 232);
  const noReq = await showEta({ rate_h_per_day: 21575, required_h_per_day: null });
  const zeroReq = await showEta({ rate_h_per_day: 21575, required_h_per_day: 0 });
  check('계기판: 필요한 속도가 없으면(마감 없음·이미 달성) 계기판 대신 현재 속도 숫자만', !noReq.includes('<svg') && noReq.includes('data-speed="rate-only"') && noReq.includes('21,575h/일') && !noReq.includes('시간/일') && !zeroReq.includes('<svg') && zeroReq.includes('data-speed="rate-only"'));
  const meas = await showEta({ rate_h_per_day: 0, required_h_per_day: REQ });
  const meas2 = await showEta({ rate_h_per_day: null, required_h_per_day: REQ });
  check('계기판: 현재 속도가 없으면(0·null) 「속도 측정 중」', !meas.includes('<svg') && meas.includes('속도 측정 중') && !meas2.includes('<svg') && meas2.includes('속도 측정 중'));
  const gDark = E1.split('<svg class="gauge"')[1].split('</svg>')[0];
  check('계기판: 색은 페이지 변수만(하드코딩 색 없음) — 다크/라이트 모두 보인다', /var\(--(blue|red)\)/.test(gDark) && !/#[0-9a-fA-F]{3,6}\b|rgb\(/.test(gDark) && gDark.includes('var(--text)') && gDark.includes('var(--surface-2)'));
  const ft = (h) => { const m = h.match(/<div class="som-foot-note">([\s\S]*?)<\/div>/); return m ? m[1] : null; };
  const f0t = ft(await showEta({ rate_h_per_day: 0, required_h_per_day: REQ, rate_vs_required: 0, eta_credit_date: null }));
  const f1t = ft(await showEta({ rate_h_per_day: 0, required_h_per_day: REQ, rate_vs_required: 0, eta_credit_date: '2027-01-02', yield: 0.9 }));
  const f2 = await showEta({ rate_h_per_day: null, required_h_per_day: REQ, rate_vs_required: null, eta_credit_date: null });
  const f3t = ft(await showEta({ rate_h_per_day: 100, required_h_per_day: REQ, rate_vs_required: 0.5, rate_basis_h: 3, eta_credit_date: null }));
  check('마감 예상 설명: 속도 0·없음이면 「가동한 시간」·「필요한 속도의 N%」 문장이 없다(합격 비율 문장은 eta_credit_date 있을 때만, 셋 다 없으면 문단 자체가 없다)',
    f0t === null && f2.indexOf('som-foot-note') < 0 && f1t !== null && !f1t.includes('가동한 시간') && !f1t.includes('필요한 속도의') && f1t.includes('검사 합격 비율') &&
    f3t !== null && f3t.includes('가동한 시간(3.0시간)') && f3t.includes('필요한 속도의 <b>50%</b>') && !f3t.includes('검사 합격 비율'));
  data.deadline = D0;
  await click(tabs[1]); await click(tabs[0]);

  // 새 실패 분류 5종이 영문 코드가 아니라 한글 이름으로 보인다
  const NEWK = { oom: '메모리 부족', decode: '소리 해석 오류', silent_audio: '무음', truncated_audio: '뒤 잘림', runaway_tail: '끝 폭주(상한 도달)' };
  const kBak = data.failures; const kF = JSON.parse(JSON.stringify(kBak));
  kF.kinds = kF.kinds.concat(Object.keys(NEWK).map(k => ({ kind: k, n: 1 }))); data.failures = kF;
  await click(tabs[0]); await click(tabs[4]);
  const kSum = byId['fl-summary'].innerHTML, kSel = byId['fl-kind'].innerHTML;
  check('실패: 새 분류 5종은 칩·선택지에 한글 이름으로 보인다', Object.values(NEWK).every(v => kSum.includes(v) && kSel.includes('>' + v + '</option>')));
  data.failures = kBak; await click(tabs[0]);
  // ---- 실패 탭
  const F = data.failures;
  const flStart = fetched.length;
  await click(tabs[4]);
  const fl = byId['fl-result'].innerHTML, flText = noTitle(fl);
  check('실패: 탭 이동 시 목록 API 호출', fetched.slice(flStart).some(u => u.startsWith('/api/monitoring/failures')));
  check('실패: 탭은 맨 끝 · 열은 시각·문장·화자·실패 이유·재시도 상태뿐', TABS[TABS.length - 1] === 'failures' && ['시각', '문장', '화자', '실패 이유', '재시도 상태'].every(w => fl.includes('<th>' + w)) &&
    !fl.includes('<th>길이') && !fl.includes('노드 · GPU') && !fl.includes('<th>결과') && !fl.includes('<th>화자 · 묶음'));
  check('실패: 문장·에러가 보이고 길이·text_id·묶음 번호·새 소리 재생·노드 필터는 없다', fl.includes('실패한 문장') && fl.includes('boom') && !fl.includes('예상 2.5초') && !fl.includes('음절') && !fl.includes('토큰 상한') &&
    !fl.includes('묶음 #') && !fl.includes('>f3001<') && !fl.includes('새 발화') && !fl.includes('/audio/test/') && !ids.has('fl-node'));
  check('실패: 처리할 실패 N건(기본 보기 건수)이 맨 위에 보인다', byId['fl-summary'].innerHTML.includes('처리할 실패 10건') && byId['fl-count'].textContent === '10건');
  check('실패: 숨김 2종(done·이어진 행이 있는 failed_again)이 목록에 없다(API 가 이미 걸러 준다)', !F.items.some(i => i.view_state === 'hidden') && F.items.length === 10 && !fl.includes('재시도 성공'));
  check('실패: 화면 분류 4종 한국어와 N회째', ['재시도 필요', '재시도 중', '재시도 실패', '재시도 불가'].every(w => flText.includes(w)) &&
    (flText.match(/재시도 실패 · 1회째/g) || []).length === 2 && (flText.match(/재시도 실패 · 2회째/g) || []).length === 1 && !flText.includes('3회째') && !flText.includes('재시도 안 함') && !flText.includes('또 실패'));
  check('실패: 분류별 건수 한글 이름·칩(숨긴 sample_rate 는 없다)', ['빈 소리', '서버 오류', '시간 초과', '기타'].every(w => byId['fl-summary'].innerHTML.includes(w)) &&
    byId['fl-summary'].innerHTML.includes('분류별 건수') && byId['fl-summary'].innerHTML.includes('data-fl-kind="empty_audio"') && !byId['fl-summary'].innerHTML.includes('샘플 속도 불일치'));
  check('실패: 재시도 상태 필터는 화면 분류 4종 + 재시도 성공, 분류 선택지만 채워진다', ['need', 'running', 'failed', 'refused', 'succeeded'].every(v => html.includes('<option value="' + v + '">')) &&
    byId['fl-kind'].innerHTML.includes('value="timeout"') && !html.includes('value="failed_again"') && !html.includes('value="done"'));
  check('실패: 재시도 불가는 사유를 그대로 보이고 단추·체크박스가 꺼진다', fl.includes('화자 spk_x 비활성') &&
    /재시도 불가<\/span><div[^>]*>화자 spk_x 비활성<\/div><div[^>]*><button class="btn sm" data-fl-retry="test\|3007" disabled/.test(fl) && /data-fl-sel="test\|3007" disabled/.test(fl));
  check('실패: 정상 범위(truncated 아님)에서는 「너무 많아」 경고가 없다', byId['fl-trunc'].style.display === 'none' && byId['fl-trunc'].textContent === '' && F.truncated === false);
  check('실패: 꺼진 단추의 말풍선이 실제 사유에 맞다(재시도 불가·재시도 중)', /data-fl-retry="test\|3007" disabled title="다시 합성할 수 없는 문장입니다 \(사유는 위에 적혀 있습니다\)"/.test(fl) &&
    /data-fl-retry="test\|3002" disabled title="이미 요청했거나 다시 합성 중이라 누를 수 없습니다"/.test(fl));
  check('실패: 재시도 중(요청됨·대기)은 단추·체크박스가 꺼진다', /data-fl-retry="test\|3002" disabled/.test(fl) && /data-fl-retry="test\|3003" disabled/.test(fl) && /data-fl-retry="test\|4202" disabled/.test(fl) &&
    /data-fl-sel="test\|4202" disabled/.test(fl));
  check('실패: 재시도 단추 10개 중 재시도 필요·재시도 실패 6개만 누를 수 있다', (fl.match(/data-fl-retry=/g) || []).length === 10 &&
    (fl.match(/data-fl-retry="[^"]*">/g) || []).length === 6 && (fl.match(/data-fl-sel="[^"]*"( checked)?>/g) || []).length === 6 &&
    (fl.match(/data-fl-sel="[^"]*" disabled/g) || []).length === 4);
  check('실패: 화자 칸에 참조 음성 재생(기존 /refaudio/db 경로, preload=none, 소스는 item.source)', (fl.match(/<audio controls preload="none" src="\/refaudio\/db\/test\/spk_a"><\/audio>/g) || []).length === 10);
  check('실패: 선택·재시도 줄이 보인다', byId['fl-bulk'].style.display === '' && byId['fl-retry-sel'].disabled === true);
  check('실패: DB 글은 escape (문장·에러)', !fl.includes('<img src=x') && fl.includes('&lt;img src=x onerror=alert(1)&gt;') && !fl.includes('<script>alert') && fl.includes('&lt;script&gt;alert(1)'));
  check('실패: 읽은 말(pron)은 문장 아래 「(발음열)」(접두 없이) — 문장과 다를 때만(2건), 같음·없음은 숨긴다', !fl.includes('읽은 말:') && fl.includes('(빈 소리가 난 문장입니다 (읽은 말))') &&
    !fl.includes('(이미 요청한 문장입니다.)') && (fl.match(/margin-top:4px">\(/g) || []).length === 2);
  check('실패: 읽은 말은 escape', !fl.includes('<b>발음</b>') && fl.includes('(&lt;b&gt;발음&lt;/b&gt; &amp; &#39;x&#39;)'));
  check('실패: 번역투·약어 없음', !/heartbeat|RTF|batch /.test(flText));

  // 행 선택 → 선택 재시도 → 확인 창 → 요청
  await fire(byId['fl-result'], 'change', null, { flSel: 'test|1005' }, { checked: true });
  await fire(byId['fl-result'], 'change', null, { flSel: 'test|3001' }, { checked: true });
  check('실패: 선택하면 「선택 재시도」가 켜지고 건수가 보인다', byId['fl-retry-sel'].disabled === false && byId['fl-sel-count'].textContent === '2건 선택됨');
  await click(byId['fl-retry-sel']);
  check('실패: 확인 창에 몇 건을 다시 합성하는지·요청자 입력', byId['fl-modal'].style.display === 'flex' && byId['fl-modal-msg'].textContent.includes('2건') &&
    byId['fl-modal-msg'].textContent.includes('다시 합성') && ids.has('fl-who') && /placeholder="[^"]*접속 주소\(IP\)/.test(html));
  await click(byId['fl-modal-cancel']);
  check('실패: 취소하면 요청이 나가지 않고 창이 닫힌다', byId['fl-modal'].style.display === 'none' && posted.length === 0);
  await click(byId['fl-retry-sel']);
  byId['fl-who'].value = '  홍길동 ';
  data.retry = { changed: 2, asked: 2, requested_by: '홍길동', source: 'test' };
  await click(byId['fl-modal-ok']);
  check('실패: 확인하면 선택한 문장 번호·요청자·소스를 POST 로 보낸다', posted.length === 1 && posted[0].url === '/api/monitoring/retry' &&
    JSON.stringify(posted[0].body) === JSON.stringify({ utt_ids: [1005, 3001], requested_by: '홍길동', source: 'test' }) &&
    posted[0].headers['Content-Type'] === 'application/json');
  check('실패: 요청 뒤 창이 닫히고 결과 문구·목록 다시 읽기·선택 해제', byId['fl-modal'].style.display === 'none' && byId['fl-msg'].textContent.includes('2건을 다시 합성하도록 요청했습니다') &&
    byId['fl-sel-count'].textContent === '' && fetched.filter(u => u.startsWith('/api/monitoring/failures')).length >= 2);
  // 행의 「재시도」 단추 한 건 · 일부만 바뀐 경우 문구
  await fire(byId['fl-result'], 'click', '[data-fl-retry]', { flRetry: 'test|4002' });
  check('실패: 행 단추도 확인 창(1건)', byId['fl-modal'].style.display === 'flex' && byId['fl-modal-msg'].textContent.includes('1건'));
  byId['fl-who'].value = '';
  data.retry = { changed: 0, asked: 1, requested_by: '10.0.0.1', source: 'test' };
  await click(byId['fl-modal-ok']);
  check('실패: 이름이 비면 빈 값으로 보낸다(서버가 접속 IP 로 채움) · 건너뜀 안내', posted[1].body.requested_by === '' && byId['fl-msg'].textContent.includes('1건은 이미 요청됐거나'));
  await fire(byId['fl-result'], 'click', '[data-fl-retry]', { flRetry: 'test|3002' });             // 이미 요청된 행: 열리지 않는다
  check('실패: 이미 요청된 행은 확인 창이 열리지 않는다', byId['fl-modal'].style.display === 'none');
  await fire(byId['fl-result'], 'click', '[data-fl-retry]', { flRetry: 'test|1005' });
  retryReply = { status: 403, body: { error: '재시도 기능이 꺼져 있습니다' } };
  await click(byId['fl-modal-ok']);
  retryReply = null;
  check('실패: 요청이 거부되면 오류 문구(빨강)', byId['fl-msg'].className === 'fl-msg bad' && byId['fl-msg'].textContent.includes('재시도 기능이 꺼져 있습니다'));
  // 전체 선택
  byId['fl-all'].checked = true;
  for (const h of byId['fl-all'].handlers.change || []) h.call(byId['fl-all']);
  check('실패: 이 쪽 모두 선택 = 누를 수 있는 6건(재시도 필요 3 + 재시도 실패 3)', byId['fl-sel-count'].textContent === '6건 선택됨');

  // 쪽을 넘기면 선택이 지워진다(보이는 선택 = 보내는 선택) · 다시 불러오며 사라진 행의 선택은 버려진다
  const pagerEl = byId['fl-result'].children.find(c => c._btns);
  const urlsBefore = fetched.length;
  for (const b of pagerEl._btns) if (b.dataset.d === '1') for (const f of b.handlers.click || []) f();
  await tick();
  check('실패: 쪽을 넘기면 선택이 지워지고 「선택 재시도」가 꺼진다', fetched.slice(urlsBefore).some(u => u.includes('offset=50')) &&
    byId['fl-sel-count'].textContent === '' && byId['fl-retry-sel'].disabled === true);
  await fire(byId['fl-result'], 'change', null, { flSel: 'test|1005' }, { checked: true });
  await fire(byId['fl-result'], 'change', null, { flSel: 'test|3001' }, { checked: true });
  data.failures = Object.assign({}, F, { items: F.items.filter(i => i.utt_id !== 3001) });
  await click(byId['fl-reload']);
  check('실패: 다시 불러오며 사라진 행의 선택은 버려진다(세는 수 = 보내는 수)', byId['fl-sel-count'].textContent === '1건 선택됨');
  await click(byId['fl-retry-sel']);
  check('실패: 확인 창의 건수가 보이는 선택 수와 같다', byId['fl-modal-msg'].textContent.includes('1건'));
  await click(byId['fl-modal-cancel']);
  data.failures = F;

  // 필터·칩
  byId['fl-kind'].value = 'empty_audio';
  for (const h of byId['fl-kind'].handlers.change || []) h();
  await tick();
  check('실패: 분류 필터가 요청 주소에 실린다', fetched[fetched.length - 1].includes('kind=empty_audio'));
  byId['fl-state'].value = 'failed'; byId['fl-period'].value = '7d';
  for (const h of byId['fl-period'].handlers.change || []) h();
  await tick();
  const last = fetched[fetched.length - 1];
  check('실패: 재시도 상태(화면 분류)·기간 필터가 view_state 로 실린다(노드 필터는 없다)', last.includes('view_state=failed') && !last.includes('retry_state=') && !last.includes('node=') && last.includes('period=7d') && last.includes('offset=0'));
  await fire(byId['fl-summary'], 'click', '[data-fl-kind]', { flKind: 'timeout' });
  check('실패: 분류 칩을 누르면 그 분류로 좁힌다', byId['fl-kind'].value === 'timeout' && fetched[fetched.length - 1].includes('kind=timeout'));
  // 상태 탭의 「실패」 칩 → 실패 탭 (오늘 칸이면 기간 = 오늘)
  await click(tabs[0]);
  await fire(byId['matrix'], 'click', '[data-goto-fail]', { gotoFail: 'today' });
  check('상태 → 실패 이동(오늘 칸): 실패 탭이 열리고 기간 = 오늘·다른 필터 초기화', bySel['.tab-page'][4].classList.contains('on') &&
    bySel['#subtabs button'][4].classList.contains('on') && byId['fl-period'].value === 'today' && byId['fl-kind'].value === '' && byId['fl-state'].value === '' &&
    fetched[fetched.length - 1].includes('period=today') && !fetched[fetched.length - 1].includes('kind='));
  await click(tabs[0]);
  await fire(byId['matrix'], 'click', '[data-goto-fail]', { gotoFail: 'all' });
  check('상태 → 실패 이동(전체 칸): 기간 = 전체', bySel['.tab-page'][4].classList.contains('on') && byId['fl-period'].value === 'all');
  // 행이 너무 많아 최근 N건만 계산한 경우 경고 · 필요한 재시도 단추가 꺼진 필요/실패 행의 말풍선
  const trunc = JSON.parse(JSON.stringify(F)); trunc.truncated = true; trunc.total_rows = 25000; trunc.calculated_rows = 20000;
  const odd = trunc.items.find(i => i.view_state === 'need'); odd.can_retry = false;
  data.failures = trunc;
  await click(byId['fl-reload']);
  check('실패: 행이 너무 많으면 위쪽에 「실패가 너무 많아 최근 N건만 계산합니다」 경고(실제 행 수 포함)', byId['fl-trunc'].style.display === '' &&
    byId['fl-trunc'].textContent.includes('실패가 너무 많아 최근 20,000건만 계산합니다') && byId['fl-trunc'].textContent.includes('전체 25,000건'));
  check('실패: 재시도 필요·실패인데 서버가 못 받는 행은 일반 안내 말풍선', byId['fl-result'].innerHTML.includes('title="이 문장은 지금 재시도를 요청할 수 없는 상태입니다"'));
  data.failures = F;
  await click(byId['fl-reload']);
  check('실패: 경고는 정상 범위로 돌아오면 사라진다', byId['fl-trunc'].style.display === 'none');
  // 재시도 꺼짐 — 재시도 계정은 있는데 DB 가 달라서 끈 경우(이유 표시)
  data.failures = Object.assign({}, data.failures_noretry, { retry_configured: true, retry_note: '재시도용 DB 계정이 가리키는 DB 가 이 화면의 DB 와 달라 재시도를 끄고 목록만 보여 줍니다' });
  await click(byId['fl-reload']);
  check('실패: 재시도 계정 DB 가 달라 꺼지면 이유를 보인다', byId['fl-hint'].innerHTML.includes('DB 가 이 화면의 DB 와 달라') && !byId['fl-result'].innerHTML.includes('data-fl-retry'));
  // 재시도 꺼짐
  data.failures = data.failures_noretry;
  await click(byId['fl-reload']);
  const off = byId['fl-result'].innerHTML;
  check('실패: 재시도 꺼짐이면 단추·체크박스·선택 줄이 없고 이유를 알린다', !off.includes('data-fl-retry') && !off.includes('data-fl-sel') && byId['fl-bulk'].style.display === 'none' &&
    byId['fl-hint'].innerHTML.includes('재시도를 할 수 없습니다') && off.includes('실패한 문장'));
  // 스키마 v4(표 없음)
  data.failures = data.failures_v4;
  await click(byId['fl-reload']);
  check('실패: 표가 없으면 안내(「실패 목록은 DB 업그레이드 뒤에 보입니다」)·재시도 숨김', byId['fl-result'].innerHTML.includes('실패 목록은 DB 업그레이드 뒤에 보입니다') &&
    !byId['fl-result'].innerHTML.includes('data-fl-retry') && byId['fl-bulk'].style.display === 'none');
  data.failures = F;

  // ---- 「재시도 성공」 필터: 사슬 끝 한 줄 · N회째 · 단추·체크박스 대신 성공한 소리 · 기본 보기에는 없다
  const SU = data.failures_succeeded;
  await click(tabs[4]);
  data.failures = SU;
  byId['fl-state'].value = 'succeeded';
  await click(byId['fl-reload']);
  const su = byId['fl-result'].innerHTML, suText = noTitle(su);
  check('성공 이력: 필터 값이 view_state=succeeded 로 실린다', fetched[fetched.length - 1].includes('view_state=succeeded') && SU.items.length === 5 && SU.items.every(i => i.succeeded === true && i.can_retry === false));
  check('성공 이력: 「재시도 성공 · N회째」 5줄(1회째 3 · 2회째 1 · 3회째 1) — 사슬 앞쪽 failed_again 줄은 없다', (suText.match(/재시도 성공 · 1회째/g) || []).length === 3 &&
    (suText.match(/재시도 성공 · 2회째/g) || []).length === 1 && (suText.match(/재시도 성공 · 3회째/g) || []).length === 1 && (su.match(/<tr>/g) || []).length === 6 && !suText.includes('재시도 실패') && !suText.includes('재시도 필요'));
  check('성공 이력: 단추·체크박스 없음, 대신 성공한 소리 재생(preload=none, 기존 /audio 경로) 4개 + 소리 없는 1건은 「소리를 찾을 수 없음」', !su.includes('data-fl-retry') && !su.includes('data-fl-sel') && !su.includes('<button class="btn sm"') && !su.includes('type="checkbox"') &&
    (su.match(/<audio controls preload="none" src="\/audio\/test\/spk_a\/100\/\d+\.flac"><\/audio>/g) || []).length === 4 && (su.match(/소리를 찾을 수 없음/g) || []).length === 1);
  check('성공 이력: 「처리할 실패 N건」은 기본 보기 건수 그대로, 이 필터의 건수는 따로, 선택 줄·재시도 안내는 숨긴다', byId['fl-summary'].innerHTML.includes('처리할 실패 10건') && byId['fl-count'].textContent === '5건' &&
    byId['fl-bulk'].style.display === 'none' && byId['fl-hint'].innerHTML.includes('성공한 문장'));
  check('성공 이력: DB 글은 escape', !su.includes('<img src=x') && !su.includes('<script>alert'));
  data.failures = Object.assign({}, SU, { items: [], total: 0, kinds: [] });
  await click(byId['fl-reload']);
  check('성공 이력: 비어 있으면 「재시도로 성공한 문장이 없어요」', byId['fl-result'].innerHTML.includes('재시도로 성공한 문장이 없어요'));
  byId['fl-state'].value = '';
  data.failures = F;
  await click(byId['fl-reload']);
  check('성공 이력을 벗으면 기본 보기: 성공 행·소리 없음, 선택 줄이 다시 보인다', !byId['fl-result'].innerHTML.includes('재시도 성공') && !byId['fl-result'].innerHTML.includes('/audio/test/') && byId['fl-bulk'].style.display === '' &&
    !byId['fl-hint'].innerHTML.includes('성공한 문장'));

  // ---- 「실패한 소리」(스키마 v6 audio_path → fail_audio_url): 주소가 있는 행에만, 문장 칸의 원문·(발음열) 아래. 없으면(NULL·v5 응답에 필드 자체가 없음) 그리지 않는다
  const FA = data.failures_failaudio;
  const faUrls = FA.items.filter(i => i.fail_audio_url).map(i => i.utt_id).sort();
  await click(tabs[4]);
  data.failures = FA;
  await click(byId['fl-reload']);
  const fa = byId['fl-result'].innerHTML;
  const FA_AUDIO = id => '<audio controls preload="none" src="/audio/test/_failed_audio/spk_a/100/' + id + '.flac"></audio>';
  check('실패한 소리: 주소는 시험 소리가 있는 2건(3001·3006)에만, 나머지는 null', faUrls.join() === '3001,3006' && FA.items.every(i => i.fail_audio_url === null || /^\/audio\/test\/_failed_audio\/spk_a\/100\/\d+\.flac$/.test(i.fail_audio_url)));
  check('실패한 소리: 라벨 「실패한 소리」 + 소리 재생(preload=none) 2개, 그 밖의 행에는 없다', (fa.match(/>실패한 소리<\/div>/g) || []).length === 2 &&
    fa.includes(FA_AUDIO(3001)) && fa.includes(FA_AUDIO(3006)) && (fa.match(/src="\/audio\/test\/_failed_audio\//g) || []).length === 2);
  check('실패한 소리: 값이 없는 행에 빈 소리 단추(src="null"·"undefined"·"")를 그리지 않는다', !/src="(null|undefined)?"/.test(fa) && (fa.match(/<audio controls/g) || []).length === FA.items.length + 2);
  check('실패한 소리: 문장 칸에서 원문 → (발음열) → 실패한 소리 순서', new RegExp('빈 소리가 난 문장입니다\\.<div[^>]*>\\(빈 소리가 난 문장입니다 \\(읽은 말\\)\\)</div><div[^>]*>실패한 소리</div>' +
    FA_AUDIO(3001).replace(/[.*+?^${}()|[\]\\\/]/g, '\\$&') + '</td>').test(fa));
  const fa0 = JSON.parse(JSON.stringify(FA)); fa0.items.forEach(i => { delete i.fail_audio_url; }); data.failures = fa0;      // v5 이하 응답: 필드 자체가 없다
  await click(byId['fl-reload']);
  check('실패한 소리: 필드가 없는 응답(v5)은 오류 없이 소리를 그리지 않는다', !byId['fl-result'].innerHTML.includes('실패한 소리') && !byId['fl-result'].innerHTML.includes('/audio/test/_failed_audio') &&
    byId['fl-result'].innerHTML.includes('실패한 문장') && !byId['fl-result'].innerHTML.includes('class="err"'));
  const faX = JSON.parse(JSON.stringify(FA)); faX.items.find(i => i.utt_id === 3001).fail_audio_url = '/audio/x"><img src=x onerror=alert(1)>&\'.flac'; data.failures = faX;
  await click(byId['fl-reload']);
  check('실패한 소리: 주소는 escape(속성 밖으로 못 나온다)', !byId['fl-result'].innerHTML.includes('"><img src=x') && byId['fl-result'].innerHTML.includes('src="/audio/x&quot;&gt;&lt;img src=x onerror=alert(1)&gt;&amp;&#39;.flac"'));
  data.failures = F; byId['fl-state'].value = 'succeeded'; data.failures = Object.assign({}, SU, { items: SU.items.map((i, k) => k === 0 ? Object.assign({}, i, { fail_audio_url: '/audio/test/_failed_audio/spk_a/100/9.flac' }) : i) });
  await click(byId['fl-reload']);
  const fs2 = byId['fl-result'].innerHTML;
  check('실패한 소리: 재시도 성공 행의 성공한 소리는 그대로(4개), 실패한 소리가 함께 있으면 라벨로 구분(1개)', (fs2.match(/<audio controls preload="none" src="\/audio\/test\/spk_a\/100\/\d+\.flac"><\/audio>/g) || []).length === 4 &&
    (fs2.match(/>실패한 소리<\/div>/g) || []).length === 1 && !su.includes('실패한 소리'));
  byId['fl-state'].value = ''; data.failures = F;
  await click(byId['fl-reload']);
  check('실패한 소리: 기본 응답(열 없음 · 모두 null)에는 라벨이 없다', !byId['fl-result'].innerHTML.includes('실패한 소리') && F.items.every(i => i.fail_audio_url === null));

  // ---- 채택(실패 아님): 정본(계약 고정값)이 있고 v7 DB 일 때만 버튼이 보인다 — 「실패한 소리」가 있는 행의 상태 칸 「실패 아님」 · 「선택 채택」 · 확인 창(재시도 창 재사용, 문구·대상 API 가 다르다)
  const AC = data.failures_accept, AO = data.failures_accept_off, AD = data.failures_accepted;
  const canIds = AC.items.filter(i => i.can_accept).map(i => i.utt_id).sort();
  check('채택: 덤프 — 켜짐(accept_enabled)이고 누를 수 있는 행은 닫힌 행 포함 3건(재시도 불가 7003 · 재시도 필요 7004·3006), 채택 중(7001)·재시도 중(3001)은 꺼짐', AC.accept_enabled === true && canIds.join() === '3006,7003,7004' &&
    AC.items.find(i => i.utt_id === 7001).view_state === 'accepting' && AC.items.find(i => i.utt_id === 3001).can_accept === false && F.accept_enabled === false && AO.accept_enabled === false);
  data.failures = F; byId['fl-state'].value = '';
  await click(byId['fl-reload']);
  const base0 = byId['fl-result'].innerHTML;
  check('채택: 정본 없음·v7 이전(기본 응답)에서는 「실패 아님」 단추·「선택 채택」이 없다(오류 없음)', !base0.includes('data-fl-accept') && !base0.includes('실패 아님') && byId['fl-accept-sel'].style.display === 'none' && !base0.includes('class="err"') &&
    !byId['fl-hint'].innerHTML.includes('실패 아님'));
  data.failures = AO;
  await click(byId['fl-reload']);
  check('채택: 같은 목록이라도 accept_enabled=false 면 단추 없음, 재시도 단추는 그대로', !byId['fl-result'].innerHTML.includes('data-fl-accept') && byId['fl-result'].innerHTML.includes('data-fl-retry') && byId['fl-accept-sel'].style.display === 'none');
  data.failures = AC;
  await click(byId['fl-reload']);
  const ac = byId['fl-result'].innerHTML, acText = noTitle(ac);
  check('채택: 「실패한 소리」가 있는 5행에만 「실패 아님」 단추(누를 수 있는 3 · 꺼진 2), 소리 없는 행에는 없다', (ac.match(/data-fl-accept=/g) || []).length === 5 &&
    (ac.match(/data-fl-accept="[^"]*" title="[^"]*">실패 아님<\/button>/g) || []).length === 3 && (ac.match(/data-fl-accept="[^"]*" disabled title=/g) || []).length === 2 && !/data-fl-accept="test\|(3002|3003|1005|4002)"/.test(ac));
  check('채택: 채택 중 행은 「채택 중」 표시 + 재시도·채택 단추 모두 꺼짐(말풍선이 사유에 맞다)', acText.includes('채택 중') && /data-fl-retry="test\|7001" disabled title="채택을 요청한 문장이라 누를 수 없습니다"/.test(ac) &&
    /data-fl-accept="test\|7001" disabled title="이미 채택을 요청했습니다/.test(ac) && /data-fl-sel="test\|7001" disabled/.test(ac));
  check('채택: 재시도 중(3001) 행은 소리가 있어도 채택 단추가 꺼진다 · 닫힌 행(7003)은 재시도는 꺼지고 채택은 켜진다', /data-fl-accept="test\|3001" disabled/.test(ac) && /data-fl-retry="test\|7003" disabled/.test(ac) &&
    /data-fl-accept="test\|7003" title=/.test(ac) && !/data-fl-accept="test\|7003" disabled/.test(ac) && /data-fl-sel="test\|7003"(?! disabled)/.test(ac));
  check('채택: 단추 이름·「선택 채택」이 보이고 안내문이 있다 · 필터에 「채택 중」「채택됨」', byId['fl-accept-sel'].style.display === '' && byId['fl-accept-sel'].disabled === true && byId['fl-hint'].innerHTML.includes('실패 아님') &&
    html.includes('<option value="accepting">채택 중</option>') && html.includes('<option value="accepted">채택됨</option>') && html.includes('>선택 채택</button>'));
  check('채택: DB 글은 escape (문장·에러)', !ac.includes('<img src=x') && ac.includes('&lt;img src=x onerror=alert(1)&gt;') && !ac.includes('<b>silent audio</b>') && ac.includes('&lt;b&gt;silent audio&lt;/b&gt;'));
  // 선택: 재시도는 안 되고 채택만 되는 행(7003) 하나 → 「선택 채택」만 켜진다
  await fire(byId['fl-result'], 'change', null, { flSel: 'test|7003' }, { checked: true });
  check('채택: 채택만 되는 행을 고르면 「선택 채택」만 켜진다(보이는 선택 = 보내는 선택)', byId['fl-accept-sel'].disabled === false && byId['fl-retry-sel'].disabled === true && byId['fl-sel-count'].textContent === '1건 선택됨');
  await fire(byId['fl-result'], 'change', null, { flSel: 'test|3006' }, { checked: true });
  check('채택: 둘 다 되는 행(3006)을 더 고르면 두 단추가 모두 켜진다', byId['fl-accept-sel'].disabled === false && byId['fl-retry-sel'].disabled === false && byId['fl-sel-count'].textContent === '2건 선택됨');
  // 재시도만 되는 행(4002)을 섞어 고른다 — 「선택 채택」은 can_accept 행만, 「선택 재시도」는 can_retry 행만 센다(MA-04)
  await fire(byId['fl-result'], 'change', null, { flSel: 'test|4002' }, { checked: true });
  check('채택: 재시도만 되는 행을 섞어 골라도 선택 수는 3건, 두 단추가 켜져 있다', byId['fl-sel-count'].textContent === '3건 선택됨' && byId['fl-accept-sel'].disabled === false && byId['fl-retry-sel'].disabled === false);
  await click(byId['fl-retry-sel']);
  check('채택: 「선택 재시도」는 can_retry 행(4002·3006) 2건만 센다(채택 전용 7003 제외)', byId['fl-modal'].style.display === 'flex' && byId['fl-modal-msg'].textContent.includes('2건') && byId['fl-modal-title'].textContent === '다시 합성할까요?');
  await click(byId['fl-modal-cancel']);
  const nPost0 = posted.length;
  await click(byId['fl-accept-sel']);
  const mm = byId['fl-modal-msg'].textContent;
  check('채택: 확인 창 — 선택 3건 중 채택 가능한 2건만(재시도 전용 4002 제외) · 채택 문구(정상 합성 결과·되돌리기 어려움)·건수·요청자 입력(비우면 IP)·제목과 확인 단추 이름이 재시도와 다르다', byId['fl-modal'].style.display === 'flex' &&
    mm.includes('이 소리를 정상 합성 결과로 데이터에 넣습니다. 되돌리기는 어렵습니다') && mm.includes('2건') && !mm.includes('다시 합성합니다') && byId['fl-modal-title'].textContent === '실패 아님으로 채택할까요?' &&
    byId['fl-modal-ok'].textContent === '채택 요청' && ids.has('fl-who') && /placeholder="[^"]*접속 주소\(IP\)/.test(html));
  await click(byId['fl-modal-cancel']);
  check('채택: 취소하면 요청이 나가지 않고 창이 닫힌다', byId['fl-modal'].style.display === 'none' && posted.length === nPost0);
  await fire(byId['fl-result'], 'click', '[data-fl-retry]', { flRetry: 'test|3006' });
  check('채택 뒤 재시도 창은 재시도 문구로 돌아온다(모드가 새지 않는다)', byId['fl-modal'].style.display === 'flex' && byId['fl-modal-title'].textContent === '다시 합성할까요?' && byId['fl-modal-ok'].textContent === '다시 합성 요청' &&
    byId['fl-modal-msg'].textContent.includes('다시 합성합니다') && !byId['fl-modal-msg'].textContent.includes('되돌리기'));
  await click(byId['fl-modal-cancel']);
  // 확인 → POST /api/monitoring/accept (재시도 주소가 아니다)
  await click(byId['fl-accept-sel']);
  byId['fl-who'].value = '  홍길동 ';
  data.retry = { changed: 2, asked: 2, requested_by: '홍길동', source: 'test' };
  const nFetch0 = fetched.filter(u => u.startsWith('/api/monitoring/failures')).length;
  await click(byId['fl-modal-ok']);
  const pa = posted[posted.length - 1];
  check('채택: 확인하면 선택한 문장 번호·요청자·소스를 /api/monitoring/accept 로 보낸다(재시도 주소 아님)', posted.length === nPost0 + 1 && pa.url === '/api/monitoring/accept' &&
    JSON.stringify(Object.assign({}, pa.body, { utt_ids: pa.body.utt_ids.slice().sort() })) === JSON.stringify({ utt_ids: [3006, 7003], requested_by: '홍길동', source: 'test' }) && !pa.body.utt_ids.includes(4002) && pa.headers['Content-Type'] === 'application/json');
  check('채택: 요청 뒤 창이 닫히고 결과 문구(채택)·선택 해제·목록 다시 읽기', byId['fl-modal'].style.display === 'none' && byId['fl-msg'].textContent.includes('2건을 채택하도록 요청했습니다') && !byId['fl-msg'].textContent.includes('다시 합성') &&
    byId['fl-sel-count'].textContent === '' && fetched.filter(u => u.startsWith('/api/monitoring/failures')).length > nFetch0);
  // 행 단추 한 건(XSS 문장 7004) · 일부만 바뀜 · 거부
  await fire(byId['fl-result'], 'click', '[data-fl-accept]', { flAccept: 'test|7004' });
  check('채택: 행 단추도 확인 창(1건) — 문장은 textContent 로만 넣는다(HTML 로 해석되지 않는다)', byId['fl-modal'].style.display === 'flex' && byId['fl-modal-msg'].textContent.includes('1건') &&
    byId['fl-modal-msg'].textContent.includes('<img src=x onerror=alert(1)>') && byId['fl-modal-msg'].innerHTML === '' && byId['fl-modal-title'].innerHTML === '');
  byId['fl-who'].value = '';
  data.retry = { changed: 0, asked: 1, requested_by: '10.0.0.1', source: 'test' };
  await click(byId['fl-modal-ok']);
  check('채택: 이름이 비면 빈 값으로 보낸다(서버가 접속 IP 로 채움) · 건너뜀 안내가 채택 문구다', posted[posted.length - 1].url === '/api/monitoring/accept' && posted[posted.length - 1].body.requested_by === '' &&
    byId['fl-msg'].textContent.includes('1건은 이미 채택을 요청했거나 채택할 수 없는 상태라 건너뛰었습니다'));
  await fire(byId['fl-result'], 'click', '[data-fl-accept]', { flAccept: 'test|7001' });             // 채택 중 행: 열리지 않는다
  await fire(byId['fl-result'], 'click', '[data-fl-accept]', { flAccept: 'test|3001' });             // 재시도 중 행: 열리지 않는다
  check('채택: 이미 채택 중인 행·재시도 중인 행은 확인 창이 열리지 않는다', byId['fl-modal'].style.display === 'none');
  await fire(byId['fl-result'], 'click', '[data-fl-accept]', { flAccept: 'test|3006' });
  retryReply = { status: 409, body: { error: '이 DB 는 아직 채택 요청을 받을 수 없습니다 (스키마 업그레이드 전입니다)' } };
  await click(byId['fl-modal-ok']);
  retryReply = null;
  check('채택: 서버가 거부하면(409) 오류 문구(빨강, 「채택 요청」으로 말한다)', byId['fl-msg'].className === 'fl-msg bad' && byId['fl-msg'].textContent.includes('채택 요청 중 문제가 있었습니다') &&
    byId['fl-msg'].textContent.includes('스키마 업그레이드 전') && !byId['fl-msg'].textContent.includes('재시도 요청 중'));
  // 「채택됨」 필터: 문장당 한 줄, 정식 위치 소리, 단추·체크박스 없음, 선택 줄 숨김. 재시도 성공 필터와 구분된다
  data.failures = AD; byId['fl-state'].value = 'accepted';
  await click(byId['fl-reload']);
  const ad = byId['fl-result'].innerHTML, adText = noTitle(ad);
  check('채택됨: 필터 값이 view_state=accepted 로 실린다', fetched[fetched.length - 1].includes('view_state=accepted') && AD.items.length === 1 && AD.items[0].accepted === true && AD.items[0].succeeded === true);
  check('채택됨: 「채택됨(문제 없음)」 한 줄 + 정식 위치 소리 재생(preload=none, 기존 /audio 경로), 「재시도 성공」·N회째 표시 없음', adText.includes('채택됨(문제 없음)') && !adText.includes('재시도 성공') && !adText.includes('회째') &&
    ad.includes('<audio controls preload="none" src="/audio/test/spk_a/100/7002.flac"></audio>') && (ad.match(/<tr>/g) || []).length === 2);
  check('채택됨: 단추·체크박스 없음, 선택 줄·「선택 채택」 숨김, 안내문이 이력 문구(「처리할 실패」에 안 들어 있음)', !ad.includes('data-fl-retry') && !ad.includes('data-fl-accept') && !ad.includes('data-fl-sel') && !ad.includes('<button class="btn sm"') && !ad.includes('type="checkbox"') &&
    byId['fl-bulk'].style.display === 'none' && byId['fl-hint'].innerHTML.includes('채택한 문장') && byId['fl-hint'].innerHTML.includes('「처리할 실패」 건수에는 들어 있지 않습니다') && ad.includes('채택된 문장입니다.'));
  const SUa = JSON.parse(JSON.stringify(data.failures_succeeded)); SUa.items[0] = Object.assign({}, AD.items[0]);   // 「재시도 성공」 이력에 채택된 행이 HEAD 그대로(succeeded) 섞여 있다
  data.failures = SUa; byId['fl-state'].value = 'succeeded';
  await click(byId['fl-reload']);
  const sa = noTitle(byId['fl-result'].innerHTML);
  check('재시도 성공 보기: 채택된 행은 「채택됨(문제 없음)」 표시로 함께 보이고(소리 포함) 나머지는 「재시도 성공 · N회째」 그대로', sa.includes('채택됨(문제 없음)') && sa.includes('채택된 문장입니다.') &&
    sa.includes('/audio/test/spk_a/100/7002.flac') && (sa.match(/재시도 성공 · \d회째/g) || []).length === SUa.items.length - 1 && AD.items[0].succeeded === true);
  data.failures = Object.assign({}, AD, { items: [], total: 0, kinds: [] }); byId['fl-state'].value = 'accepted';
  await click(byId['fl-reload']);
  check('채택됨: 비어 있으면 「채택한 문장이 없어요」', byId['fl-result'].innerHTML.includes('채택한 문장이 없어요'));
  byId['fl-state'].value = ''; data.failures = F;
  await click(byId['fl-reload']);
  check('채택됨 필터를 벗으면 기본 보기 — 채택됨 행 없음, 선택 줄이 다시 보인다', !byId['fl-result'].innerHTML.includes('채택됨') && byId['fl-bulk'].style.display === '');
  data.retry = { changed: 2, asked: 2, requested_by: '홍길동', source: 'test' };

  // ---- 들어보기 개편: 화자 선정(칩·정렬·전화음) → 화자 목록(20명씩) → 선택한 화자 세부 → 그 화자의 문장(100개씩·쪽 나누기)
  const lf0 = fetched.length;
  await click(tabs[3]);
  const LP = byId['ls-pick'].innerHTML, LL = byId['ls-spk-result'].innerHTML, LS = data.listen_speakers;
  const lsUrls = () => fetched.slice(lf0).filter(u => u.startsWith('/api/monitoring/listen_speakers'));
  check('들어보기: 탭을 열면 화자 목록(listen_speakers, limit=20)을 부른다 · 옛 필터(화자 ID 입력·길이 구간·말 속도·토큰 상한·작업 묶음 번호)는 화면에 없다', lsUrls().length >= 1 && lsUrls()[0].includes('limit=20') &&
    !['ls-speaker', 'ls-bin', 'ls-min-syl', 'ls-max-syl', 'ls-token', 'ls-batch', 'ls-go', 'ls-shuffle', 'ls-count'].some(id => ids.has(id)) && !html.includes('토큰 상한 도달만') && !html.includes('작업 묶음 번호'));
  check('들어보기: 출처 칩(Speaker 현황과 같은 칩 — DB 값 기준 동적) · 성별 칩(남·여·모름) · 성별 옆 나이 칩 8개(이름만) · 품질 정렬 4개 · 「전화음만 보기」',
    JSON.stringify((LP.match(/data-ls-plat="([^"]+)"/g) || []).map(x => x.slice(14, -1))) === JSON.stringify(Object.keys(LS.platform_counts)) && LP.includes('class="ss-chip is-empty" data-ls-plat="youtube"') &&
    LP.includes('data-ls-plat="radio" style="--chip:#68d391"') && JSON.stringify((LP.match(/data-ls-gender="(\w+)"/g) || []).map(x => x.slice(16, -1))) === '["M","F","U"]' &&
    JSON.stringify((LP.match(/data-ls-age="([^"]+)"/g) || []).map(x => x.slice(13, -1))) === '["어린이","10대","20대","30대","40대","50대","60대 이상","모름"]' && LP.includes('<span class="som-flabel">나이</span>') &&
    LP.indexOf('data-ls-gender="U"') < LP.indexOf('>나이</span>') && LP.indexOf('>나이</span>') < LP.indexOf('data-ls-age="어린이"') && LP.includes('class="ss-chip is-empty" data-ls-age="20대"') &&
    LP.includes('class="ss-chip" data-ls-age="모름" style="--chip:#8b93a7">') &&
    ['음질 높은 순', '음질 낮은 순', '참조 길이 긴 순', '참조 길이 짧은 순'].every(w => LP.includes('>' + w + '</button>')) && (LP.match(/data-ls-sort=/g) || []).length === 4 && LP.includes('data-ls-phone="1"') && LP.includes('전화음만 보기'));
  check('들어보기: 화자 선정은 한 줄 흐름 — 그룹 5개(출처·성별·나이·정렬·전화음), 세로 구분자 요소 4개(글자 | 아님, aria-hidden)는 각 그룹의 왼쪽(첫 그룹 제외), 줄 끝에는 없음, 칩·라벨은 그대로',
    (LP.match(/class="ls-prow"/g) || []).length === 1 && (LP.match(/class="ls-line"/g) || []).length === 1 && (LP.match(/class="ls-grp"/g) || []).length === 5 && (LP.match(/<span class="ls-sep" aria-hidden="true"><\/span>/g) || []).length === 4 && !LP.includes('>|<') &&
    (LP.match(/<div class="ls-grp"><span class="ls-sep" aria-hidden="true"><\/span>/g) || []).length === 4 && !LP.includes('<span class="ls-sep" aria-hidden="true"></span></div>') && LP.includes('<div class="ls-grp"><span class="som-flabel">출처</span>') &&
    ['>출처</span>', '>성별</span>', 'data-ls-gender="M"', '>나이</span>', 'data-ls-age="모름"', '>정렬</span>', 'data-ls-sort="dnsmos_desc"', 'data-ls-phone="1"'].map(w => LP.indexOf(w)).every((x, i, a) => x >= 0 && (i === 0 || a[i - 1] < x)) &&
    LP.indexOf('data-ls-plat') < LP.indexOf('ls-sep') && LP.indexOf('ls-sep') < LP.indexOf('>성별</span>') && LP.lastIndexOf('ls-sep') < LP.indexOf('data-ls-phone="1"') && LP.lastIndexOf('ls-sep') > LP.indexOf('data-ls-sort="ref_asc"') &&
    (LP.match(/data-ls-age=/g) || []).length === 8 && (LP.match(/data-ls-gender=/g) || []).length === 3 && (LP.match(/data-ls-sort=/g) || []).length === 4 &&
    html.includes('.ls-sep{position:absolute;left:9px;top:50%;margin-top:-11px;width:2px;height:22px;background:var(--muted)}') && html.includes('.ls-grp{position:relative;display:flex;align-items:center;gap:10px;flex-wrap:nowrap;white-space:nowrap;padding-left:20px}') &&
    html.includes('.ls-prow{overflow:hidden;margin-bottom:8px}') && html.includes('.ls-line{display:flex;align-items:center;flex-wrap:wrap;row-gap:8px;margin-left:-20px}') &&
    html.includes('.ls-prow .som-flabel{min-width:44px;font-weight:700;color:var(--text)}') && html.includes('.ls-prow [data-ls-phone]{font-weight:700;color:var(--text)}') && html.includes('.ss-chip.is-empty{opacity:.45}'));
  check('들어보기: 화자 목록 행 — 화자 ID · 출처(색점) · 성별 · 음질 · 참조 길이 · 전화음 · 길이 구간 비율 막대 · 참조 문장 · 참조 음성 재생(/refaudio/db), 행 수 = 응답, 「N명 중 M명 표시」',
    (LL.match(/class="ls-row/g) || []).length === LS.items.length && LS.items.length === 3 && LL.includes('<th>화자 ID</th><th>출처</th><th>성별</th><th>음질</th><th>참조 길이</th><th>전화음</th><th>길이 구간 비율</th><th>참조 문장</th><th>참조 음성</th>') &&
    LL.includes('<audio controls preload="none" src="/refaudio/db/test/spk_a">') && LL.includes('3명 중 3명 표시') && !LL.includes('data-ls-more') && LL.includes('class="som-seg-flag warn">전화음</span>'));
  check('들어보기: 화자 목록은 높이 고정 스크롤 영역(.ls-scroll, 머리글 sticky) 안의 표이고 「N명 중 M명 표시」는 영역 바로 아래', LL.indexOf('<div class="ls-scroll">') < LL.indexOf('<thead>') && LL.includes('</tbody></table></div><div class="pager"><span>3명 중 3명 표시</span>') &&
    html.includes('.ls-scroll{--ls-head:30px;--ls-row:45px;max-height:calc(var(--ls-head) + 5 * var(--ls-row));overflow-y:auto}') && html.includes('.ls-scroll .som-seg-tbl th{position:sticky;top:0;') && html.includes('.ls-scroll .som-seg-tbl td{height:44px;padding:0 8px;'));
  check('들어보기: 행마다 참조 문장 한 줄(말줄임 칸 .ls-reftxt, 전체는 title) — 응답 값 그대로', LL.includes('<div class="ls-reftxt" title="spk_a 의 참조 문장입니다.">spk_a 의 참조 문장입니다.</div>') && html.includes('.ls-scroll .ls-reftxt{max-width:240px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}'));
  check('들어보기: 행마다 길이 구간별 합성 비율 작은 막대(120×8px, 구간 팔레트, 목표선 없음) — 칸 툴팁 「구간 N (a~b초): 비율 (시간)」, 합성이 없는 화자는 빈 막대',
    LL.includes('class="binbar" title="구간 0 (0~2초): 10.0% (1.00시간)') && LL.includes('title="구간 2 (5~10초): 40.0% (4.00시간)" style="width:40.00%;background:#ecc94b"') && (LL.match(/class="binbar"/g) || []).length === 3 &&
    LL.includes('<div class="binbar" title="아직 합성된 소리가 없습니다"></div>') && !LL.includes('목표') && html.includes('.binbar{display:flex;height:8px;width:120px;'));
  const LS_SEL = '[data-ls-plat],[data-ls-gender],[data-ls-age],[data-ls-sort],[data-ls-phone]';
  const chipLs = (attr, v) => fire(byId['ls-pick'], 'click', LS_SEL, { [attr.replace('data-', '').replace(/-(\w)/g, (m, c) => c.toUpperCase())]: v });
  await chipLs('data-ls-plat', 'radio');
  check('들어보기: 출처 칩은 단일 선택(radio) — 다시 부르고(platform=radio, offset=0) 그 칩만 눌림, 같은 칩 재클릭은 해제(인자 없음)', lsUrls().slice(-1)[0].includes('platform=radio') && lsUrls().slice(-1)[0].includes('offset=0') &&
    byId['ls-pick'].innerHTML.includes('class="ss-chip is-active" data-ls-plat="radio"'));
  await chipLs('data-ls-plat', 'podcast');
  check('들어보기: radio 가 켜진 채 podcast 를 누르면 podcast 만(단일 선택)', lsUrls().slice(-1)[0].includes('platform=podcast') && !lsUrls().slice(-1)[0].includes('radio') && (byId['ls-pick'].innerHTML.match(/ss-chip is-active/g) || []).length === 1);
  await chipLs('data-ls-plat', 'podcast');
  check('들어보기: 켜진 출처 칩을 다시 누르면 해제(platform 인자 없음)', !lsUrls().slice(-1)[0].includes('platform=') && !byId['ls-pick'].innerHTML.includes('is-active'));
  await chipLs('data-ls-age', '20대');
  check('들어보기: 나이 칩은 단일 선택(age=20대, 한글은 인코딩) — 그 칩만 눌림, 재클릭 해제', lsUrls().slice(-1)[0].includes('age=' + encodeURIComponent('20대')) && byId['ls-pick'].innerHTML.includes('class="ss-chip is-active is-empty" data-ls-age="20대"') && (byId['ls-pick'].innerHTML.match(/ss-chip is-active/g) || []).length === 1);
  await chipLs('data-ls-age', '모름');
  check('들어보기: 나이는 하나만(20대 → 모름) — 모름 칩을 누르면 age=모름', lsUrls().slice(-1)[0].includes('age=' + encodeURIComponent('모름')) && !lsUrls().slice(-1)[0].includes(encodeURIComponent('20대')) && (byId['ls-pick'].innerHTML.match(/ss-chip is-active/g) || []).length === 1);
  await chipLs('data-ls-age', '모름');
  check('들어보기: 켜진 나이 칩을 다시 누르면 해제(age 인자 없음)', !lsUrls().slice(-1)[0].includes('age=') && !byId['ls-pick'].innerHTML.includes('is-active'));
  await chipLs('data-ls-gender', 'F');
  check('들어보기: 성별 칩 단일 선택(gender=F), 재클릭 해제', lsUrls().slice(-1)[0].includes('gender=F') && byId['ls-pick'].innerHTML.includes('class="ss-chip is-active" data-ls-gender="F"'));
  await chipLs('data-ls-gender', 'M');
  check('들어보기: 성별은 하나만(F → M)', lsUrls().slice(-1)[0].includes('gender=M') && !lsUrls().slice(-1)[0].includes('gender=F'));
  await chipLs('data-ls-gender', 'M');
  await chipLs('data-ls-sort', 'dnsmos_desc');
  check('들어보기: 품질 정렬은 한 번에 하나(음질 높은 순 → 참조 길이 짧은 순), 재클릭 해제(화자 ID 순)', lsUrls().slice(-1)[0].includes('sort=dnsmos_desc'));
  await chipLs('data-ls-sort', 'ref_asc');
  check('들어보기: 정렬을 바꾸면 이전 정렬은 꺼진다', lsUrls().slice(-1)[0].includes('sort=ref_asc') && !lsUrls().slice(-1)[0].includes('dnsmos_desc') && (byId['ls-pick'].innerHTML.match(/data-ls-sort=/g) || []).length === 4 && (byId['ls-pick'].innerHTML.match(/ss-chip is-active/g) || []).length === 1);
  await chipLs('data-ls-sort', 'ref_asc');
  await chipLs('data-ls-phone', '1');
  check('들어보기: 「전화음만 보기」 토글(phone=1), 다시 누르면 해제', lsUrls().slice(-1)[0].includes('phone=1') && byId['ls-pick'].innerHTML.includes('class="ss-chip is-active" data-ls-phone="1"'));
  await chipLs('data-ls-phone', '1');
  check('들어보기: 아무것도 안 고르면 인자 없이 화자 ID 순 기본', !/platform=|gender=|sort=|phone=/.test(lsUrls().slice(-1)[0]));
  const more = JSON.parse(JSON.stringify(LS)); more.total = 45; more.items = Array.from({ length: 20 }, (_, i) => Object.assign({}, LS.items[0], { speaker_id: 'spk_x' + i })); data.listen_speakers = more;
  await chipLs('data-ls-phone', '1'); await chipLs('data-ls-phone', '1');
  check('들어보기: 20명씩 표시하고 「더 보기」(전체가 더 있을 때만)', (byId['ls-spk-result'].innerHTML.match(/class="ls-row/g) || []).length === 20 && byId['ls-spk-result'].innerHTML.includes('45명 중 20명 표시') && byId['ls-spk-result'].innerHTML.includes('data-ls-more="1">더 보기 (20명씩)'));
  const more2 = JSON.parse(JSON.stringify(more)); more2.items = Array.from({ length: 20 }, (_, i) => Object.assign({}, LS.items[0], { speaker_id: 'spk_y' + i })); data.listen_speakers = more2;
  await fire(byId['ls-spk-result'], 'click', '[data-ls-more]', { lsMore: '1' });
  check('들어보기: 「더 보기」는 offset=20 으로 20명을 더해 40명을 보인다', lsUrls().slice(-1)[0].includes('offset=20') && (byId['ls-spk-result'].innerHTML.match(/class="ls-row/g) || []).length === 40 && byId['ls-spk-result'].innerHTML.includes('45명 중 40명 표시'));
  const none0 = JSON.parse(JSON.stringify(LS)); none0.total = 0; none0.items = []; data.listen_speakers = none0;
  await chipLs('data-ls-phone', '1'); await chipLs('data-ls-phone', '1');
  check('들어보기: 조건에 맞는 화자가 없으면 안내', byId['ls-spk-result'].innerHTML.includes('조건에 맞는 화자가 없습니다') && !byId['ls-spk-result'].innerHTML.includes('class="ls-row'));
  data.listen_speakers = LS;
  await chipLs('data-ls-phone', '1'); await chipLs('data-ls-phone', '1');
  check('들어보기: 화자를 고르기 전에는 세부 박스가 없고 한 줄 머리글 자리에 「화자를 선택하세요」 안내', !ids.has('ls-detail') && html.includes('id="ls-sent-head">화자를 선택하세요</p>') && !html.includes('id="ls-detail"'));
  const scrolled = []; document.getElementById('ls-sent').scrollIntoView = (o) => scrolled.push(JSON.stringify(o));
  const sf1 = fetched.length;
  await fire(byId['ls-spk-result'], 'click', '[data-ls-spk]', { lsSpk: 'spk_a', lsSrc: 'test' });
  check('들어보기: 행을 처음 고르면 머리글·문장 목록이 보이도록 부드럽게 한 번만 스크롤(block: nearest) · 선택한 행은 강조(is-sel)', scrolled.length === 1 && scrolled[0] === '{"block":"nearest","behavior":"smooth"}' &&
    byId['ls-spk-result'].innerHTML.includes('class="ls-row is-sel" data-ls-spk="spk_a"') && (byId['ls-spk-result'].innerHTML.match(/ls-row is-sel/g) || []).length === 1 &&
    html.includes('tr.ls-row.is-sel td:first-child{box-shadow:inset 3px 0 0 var(--accent)}') && html.indexOf('id="ls-spk-result"') < html.indexOf('id="ls-sent-head"') && html.indexOf('id="ls-sent-head"') < html.indexOf('id="ls-result"'));
  const spUrls = (pre) => fetched.slice(sf1).filter(u => u.startsWith('/api/monitoring/' + pre));
  check('들어보기: 행을 누르면 그 화자의 문장(speaker_utterances, 최신순·offset=0·limit=100)만 부른다 — 화자 세부(speaker_detail)는 부르지 않는다', spUrls('speaker_detail').length === 0 && spUrls('speaker_utterances').length === 1 &&
    spUrls('speaker_utterances')[0].includes('speaker=spk_a') && spUrls('speaker_utterances')[0].includes('mode=latest') && spUrls('speaker_utterances')[0].includes('offset=0') && spUrls('speaker_utterances')[0].includes('limit=100'));
  check('들어보기: 목록 바로 아래 한 줄 머리글 「선택한 화자 — spk_a」(화자 ID 만) — 참조 문장·출처·음질·누적 합성 시간·구간 비율·실패 목록 같은 세부 통계는 화면에 없다', byId['ls-sent-head'].innerHTML === '선택한 화자 — <span class="mono">spk_a</span>' &&
    !byId['ls-sent-ctl'].innerHTML.includes('합성 문장 — ') && !html.includes('누적 합성 시간') && !html.includes('길이 구간별 합성 비율 (이 화자만)') && !html.includes('실패 (이 화자만)') && !html.includes('lbrow') && (byId['ls-sent-ctl'].innerHTML.match(/data-ls-mode=/g) || []).length === 2);
  await fire(byId['ls-spk-result'], 'click', '[data-ls-spk]', { lsSpk: 'spk_b', lsSrc: 'test' });
  check('들어보기: 다른 행을 고르면 머리글의 ID 만 바뀌고 다시 스크롤하지 않는다(강조만 옮김)', scrolled.length === 1 && byId['ls-sent-head'].innerHTML === '선택한 화자 — <span class="mono">spk_b</span>' &&
    byId['ls-spk-result'].innerHTML.includes('class="ls-row is-sel" data-ls-spk="spk_b"') && (byId['ls-spk-result'].innerHTML.match(/ls-row is-sel/g) || []).length === 1 && spUrls('speaker_detail').length === 0);
  await fire(byId['ls-spk-result'], 'click', '[data-ls-spk]', { lsSpk: 'spk_a', lsSrc: 'test' });
  const ls = byId['ls-result'].innerHTML, LSU = data.speaker_utterances;
  const LTB = byId['ls-result'].innerHTML.slice(byId['ls-result'].innerHTML.indexOf('<table'));
  check('들어보기: 합성 문장 목록은 행 = [재생][문장] 둘뿐(머리글 재생·문장만), 소리 주소는 응답의 audio_url 그대로', (LTB.match(/<th>/g) || []).length === 2 && LTB.includes('<th>재생</th><th>문장</th>') && (LTB.match(/<tr>/g) || []).length === LSU.items.length + 1 &&
    (LTB.match(/<audio controls preload="none" src="\/audio\/test\/spk_a\/100\//g) || []).length === LSU.items.length && LSU.items.every(i => LTB.includes('<td class="txt">' + i.text.replace(/&/g, '&amp;') + '</td>')) && LTB.includes('세 번째 문장'));
  check('들어보기: 읽은 말·점수 태그·길이/말 속도 열·정렬 머리글·묶음/노드/GPU/구간·토큰 상한·받아쓴 글은 화면에 없다(응답 필드는 그대로)', LSU.items.some(i => i.pron) && LSU.items.some(i => i.scores && i.scores.hit_token_limit) &&
    !/읽은 말|토큰 상한 도달|받아쓴 글|LUFS|말 속도|화자 유사도|앞뒤 무음|묶음 #|GPU|som-seg-flag|sortable/.test(byId['ls-result'].innerHTML) && !byId['ls-result'].innerHTML.includes('source_id') && !html.includes('class="sortable"') && !html.includes('th.sortable'));
  check('들어보기: 문장 칸은 줄바꿈 허용(높이 고정 없음)', html.includes('.ls-sent-tbl td.txt{max-width:none;width:100%;white-space:normal;line-height:1.6}') && byId['ls-result'].innerHTML.includes('class="som-seg-tbl ls-sent-tbl"'));
  const reloadSent = () => fire(byId['page-listen'], 'click', '[data-ls-mode]', { lsMode: 'latest' });
  const xs = JSON.parse(JSON.stringify(LSU)); xs.items[1].text = '<b>굵게</b> & \'따옴표\''; data.speaker_utterances = xs;
  await reloadSent();
  check('들어보기: 문장은 escape', byId['ls-result'].innerHTML.includes('&lt;b&gt;굵게&lt;/b&gt; &amp; &#39;따옴표&#39;') && !byId['ls-result'].innerHTML.includes('<b>굵게</b>'));
  const noUrl = JSON.parse(JSON.stringify(LSU)); noUrl.items[0].audio_url = null; data.speaker_utterances = noUrl;
  await reloadSent();
  check('들어보기: 소리 주소가 없는 문장은 「음성 경로 없음」 — 오류 없이 나머지는 그대로', byId['ls-result'].innerHTML.includes('음성 경로 없음') && (byId['ls-result'].innerHTML.match(/<audio controls/g) || []).length === LSU.items.length - 1 && !byId['ls-result'].innerHTML.includes('class="err"'));
  const empty = JSON.parse(JSON.stringify(LSU)); empty.items = []; empty.total = 0; data.speaker_utterances = empty;
  await reloadSent();
  check('들어보기: 문장이 없으면 안내', byId['ls-result'].innerHTML.includes('조건에 맞는 문장이 없어요') && !byId['ls-result'].innerHTML.includes('<table'));
  data.speaker_utterances = LSU;
  // 문장 쪽 나누기(100개씩): 전체 250개 가정 → 3쪽. 이전/다음 페이지, 무작위(seed 고정·쪽 사이 겹침 없음은 서버 시험이 값으로 확인)
  const big = JSON.parse(JSON.stringify(LSU)); big.total = 250; data.speaker_utterances = big;
  await reloadSent();
  const suUrls = () => fetched.slice(sf1).filter(u => u.startsWith('/api/monitoring/speaker_utterances'));
  check('들어보기: 쪽 표시 「1 / 3 쪽 (전체 250개, 100개씩)」 · 첫 쪽은 「이전 페이지」 꺼짐', byId['ls-sent-ctl'].innerHTML.includes('1 / 3 쪽 (전체 250개, 100개씩)') && byId['ls-sent-ctl'].innerHTML.includes('data-ls-page="-1" disabled') && !byId['ls-sent-ctl'].innerHTML.includes('data-ls-page="1" disabled') &&
    byId['ls-sent-pager'].innerHTML === byId['ls-sent-ctl'].innerHTML.slice(byId['ls-sent-ctl'].innerHTML.indexOf('<div class="pager">')));
  await fire(byId['page-listen'], 'click', '[data-ls-page]', { lsPage: '1' });
  check('들어보기: 「다음 페이지」는 offset=100, 한 번 더 offset=200 에서 「다음 페이지」 꺼짐', suUrls().slice(-1)[0].includes('offset=100') && suUrls().slice(-1)[0].includes('limit=100') && byId['ls-sent-ctl'].innerHTML.includes('2 / 3 쪽'));
  await fire(byId['page-listen'], 'click', '[data-ls-page]', { lsPage: '1' });
  check('들어보기: 마지막 쪽(3 / 3)에서 「다음 페이지」 꺼짐', suUrls().slice(-1)[0].includes('offset=200') && byId['ls-sent-ctl'].innerHTML.includes('3 / 3 쪽') && byId['ls-sent-ctl'].innerHTML.includes('data-ls-page="1" disabled'));
  await fire(byId['page-listen'], 'click', '[data-ls-page]', { lsPage: '-1' });
  check('들어보기: 「이전 페이지」는 offset=100 으로 돌아간다', suUrls().slice(-1)[0].includes('offset=100') && byId['ls-sent-ctl'].innerHTML.includes('2 / 3 쪽'));
  await fire(byId['page-listen'], 'click', '[data-ls-mode]', { lsMode: 'random' });
  const rUrl1 = suUrls().slice(-1)[0], seed1 = (rUrl1.match(/seed=([A-Za-z0-9_-]+)/) || [])[1];
  check('들어보기: 「무작위로 뽑기」 = mode=random + 새 seed, 1쪽(offset=0)부터 같은 100개씩', rUrl1.includes('mode=random') && !!seed1 && rUrl1.includes('offset=0') && rUrl1.includes('limit=100') && byId['ls-sent-ctl'].innerHTML.includes('class="ss-chip is-active" data-ls-mode="random"'));
  await fire(byId['page-listen'], 'click', '[data-ls-page]', { lsPage: '1' });
  const rUrl2 = suUrls().slice(-1)[0];
  check('들어보기: 무작위의 쪽 이동은 같은 seed 로 offset 만 바뀐다(순서 고정 → 쪽 사이 겹침 없음)', rUrl2.includes('mode=random') && rUrl2.includes('seed=' + seed1) && rUrl2.includes('offset=100'));
  await fire(byId['page-listen'], 'click', '[data-ls-mode]', { lsMode: 'random' });
  await reloadSent();
  check('들어보기: 「최신순」으로 돌아가면 mode=latest·seed 없음·1쪽', suUrls().slice(-1)[0].includes('mode=latest') && !suUrls().slice(-1)[0].includes('seed=') && suUrls().slice(-1)[0].includes('offset=0'));
  data.speaker_utterances = LSU;
  // Speaker 현황 탭(DB speakers 요약 — 시드: 3명·활성 2·남1 여2·radio2 podcast1·전화음 1·합성 0/5/10시간)
  const sf0 = fetched.length;
  await click(tabs[2]);
  const ss = byId['ss-result'].innerHTML, SS = data.speaker_stats;
  check('Speaker 현황: 탭 이동 시 speaker_stats 호출(refs·ref_pairs·speakers 는 부르지 않는다)', fetched.slice(sf0).some(u => u.startsWith('/api/monitoring/speaker_stats')) &&
    !fetched.slice(sf0).some(u => /\/(refs|ref_pairs|speakers)(\?|$)/.test(u)));
  check('Speaker 현황: 화자 수는 「N명」 하나(대상 선택·활성/쓰지 않음 문구 없음)', SS.total === 3 && ss.includes('<div class="stat-big">3<span class="u">명') && !ss.includes('쓰지 않음') && !ss.includes('활성') &&
    !html.includes('id="ss-active"') && !html.includes('id="ss-count"'));
  check('Speaker 현황: 성별은 「추정」 표기 + 남·여·모름', ss.includes('성별 비율 — ECAPA-TDNN 성별 분류기 추정</span>') && ss.includes('0.80 이상이면 여(추정), 0.20 이하이면 남(추정)') && !ss.includes('한국어 정확도') && !html.includes('한국어 정확도') && !html.includes('참조 음성 소리는 읽지 않습니다') && ss.includes('남(추정)') && ss.includes('여(추정)') && ss.includes('모름') && ss.includes('67%'));
  check('Speaker 현황: 나이 한 줄 막대(나이 분포 — 모름 포함) · 출처 막대는 없다', ss.includes('나이 분포 (모름 포함)') && !ss.includes('출처(platform)별 비율') && (ss.match(/class="stackbar"/g) || []).length === 2);
  check('Speaker 현황: 음질·길이 구간 막대와 최소·중간·최대', (ss.match(/class="hist"/g) || []).length === 2 && (ss.match(/최소 <b>/g) || []).length === 2 &&
    ss.includes('3.50점') && ss.includes('3.5초'));
  check('Speaker 현황: 전화음 비율(명수 줄은 없다)', ss.includes('33.3%') && !ss.includes('전화음 의심') && !ss.includes('아님 '));
  check('Speaker 현황: 전화음 큰 숫자는 제목~설명 사이 칸(q-top-c > q-center)에서 가운데 — 제목은 q-top 의 첫 요소', ss.includes('class="q-top q-top-c"><p class="som-block-label">전화음(phone_like) 비율</p><div class="q-center"><div class="stat-big">'));
  const phoneBox = ss.slice(ss.indexOf('전화음(phone_like) 비율'));
  check('Speaker 현황: 전화음 박스 설명 — 첫 문장만(뒤 문장 없음) + 마우스 설명에 기준 −30 dB', phoneBox.includes('class="stat-help"') && phoneBox.includes('>전화 통화처럼 고음역대가 잘린 참조 음성의 비율</div>') && !phoneBox.includes('높은 소리') && !phoneBox.includes('잘려 들리는') &&
    !phoneBox.includes('자동으로 판정') && !phoneBox.includes('기록용') && !phoneBox.includes('빼지는') && phoneBox.includes('−30 dB') && phoneBox.includes('4.5~7.5 kHz') && phoneBox.includes('33.3%'));
  check('Speaker 현황: 화자당 합성 시간 박스는 화면에 없다(API 응답에는 synth_h 가 남아 있다)', !ss.includes('화자당 합성 시간') && !ss.includes('0.00시간') && SS.synth_h.max > 0);
  const topBox = ss.slice(ss.indexOf('class="som-block stat-top"'), ss.indexOf('class="stat-grid"'));
  check('Speaker 현황: 맨 위 박스 하나 — 왼쪽 화자 수, 오른쪽 성별·나이 막대 위아래(막대 2개)', (ss.match(/class="som-block stat-top"/g) || []).length === 1 && topBox.includes('<div class="stat-top-l"><div class="sb-label">화자 수</div>') && topBox.includes('stat-top-r') &&
    topBox.indexOf('성별 비율') < topBox.indexOf('나이 분포 (모름 포함)') && (topBox.match(/class="stackbar"/g) || []).length === 2 && topBox.includes('<div class="stat-big">3<span class="u">명'));
  check('Speaker 현황: 성별 범례는 「남(추정) 1 (33%)」 한 덩어리 항목, 나이 범례는 칸 이름+명수만(8칸·0명 칸 포함·모름 맨 끝 회색) — % 는 범례에 없고 막대 칸 툴팁(「모름 · 3명 · 100%」)에', topBox.includes('class="sb-item"') && topBox.includes('남(추정) <b>1 (33%)</b>') && topBox.includes('여(추정) <b>2 (67%)</b>') &&
    (topBox.match(/class="sb-item"/g) || []).length === 3 + 8 && topBox.includes('어린이 <b>0</b>') && topBox.includes('10대 <b>0</b>') && topBox.includes('60대 이상 <b>0</b>') && topBox.includes('모름 <b>3</b>') &&
    topBox.lastIndexOf('모름 <b>3</b>') > topBox.indexOf('60대 이상') && topBox.includes('<i class="dot" style="background:#8b93a7"></i>모름 <b>3</b>') && !topBox.slice(topBox.indexOf('sb-legend sb-legend-age')).includes('%') &&
    topBox.includes('title="모름 · 3명 · 100%"'));
  check('Speaker 현황: 「화자 N명」 아래 출처별 글씨는 이름+비율만(칩과 같은 순서·색점·한 줄), 명수는 항목 툴팁 — 숫자(.stat-big) 안의 absolute 글씨라 라벨·숫자 위치 규칙에 영향이 없다',
    topBox.includes('<div class="stat-src"><span class="src-item" title="youtube · 0명"><i class="dot" style="background:#fc8181"></i>youtube <b>0%</b></span> · <span class="src-item" title="podcast · 1명"><i class="dot" style="background:#d69efc"></i>podcast <b>33.3%</b></span> · <span class="src-item" title="radio · 2명"><i class="dot" style="background:#68d391"></i>radio <b>66.7%</b></span> · <span class="src-item" title="nia · 0명"><i class="dot" style="background:#ecc94b"></i>nia <b>0%</b></span></div>') &&
    topBox.indexOf('<span class="u">명</span><div class="stat-src">') > 0 && html.includes('.stat-src{position:absolute;top:100%;') && html.includes('max-width:var(--ss-srcw, 260px)'));
  const sp = new Function(script.match(/function srcPct\([\s\S]*?\n\}\n/)[0] + '; return srcPct;')();
  check('Speaker 현황: 출처 비율 표기 — 소수 한 자리 반올림, 0명은 0%, 0.05% 미만의 0 아닌 값은 <0.1%, 합이 100% 가 아니어도 된다', sp(2206, 2218) === '99.5%' && sp(12, 2218) === '0.5%' && sp(0, 2218) === '0%' && sp(1, 10000) === '&lt;0.1%' &&
    sp(3, 5000) === '0.1%' && sp(2218, 2218) === '100.0%' && sp(5, 0) === '0%' && sp(1, 3) === '33.3%');
  check('Speaker 현황: 아래는 품질 박스 3개(음질·참조 음성 길이·전화음), 구간별 합성 비율·화자당 합성 시간 박스 없음', (ss.match(/class="som-block qbox"/g) || []).length === 3 && (ss.match(/class="q-mid"><div class="stat-row">/g) || []).length === 2 && ss.includes('class="q-mid"><div class="stat-help"') &&
    ['음질 점수', '참조 음성 길이', '전화음(phone_like) 비율'].every(w => ss.includes(w)) && !ss.includes('길이 구간별') && !ss.includes('lbrow') && SS.length_bins === undefined);
  data.speaker_stats = SS;
  await click(tabs[0]); await click(tabs[2]);
  // 막대 열 폭 측정: 순수 함수(ssBarWidth)를 값 주입으로, 조립(ssFitBars)을 가짜 요소로 시험한다 — 가짜 DOM 에는 실제 폭이 없다
  const bw = new Function(script.match(/var SS_BAR_FACTOR[^\n]*\n/)[0] + script.match(/function ssBarWidth\([\s\S]*?\n\}\n/)[0] + '; return {fn: ssBarWidth, f: SS_BAR_FACTOR};')();
  check('Speaker 현황: 막대 폭 = 자연 폭 × 계수(1.95), 상한(안쪽 폭 − 왼쪽 칸 − 간격)에서 자르고, 측정 불가·좁음은 null(CSS 폴백)',
    bw.f === 1.95 && bw.fn(400, 1086, 150, 28, bw.f) === 780 && bw.fn(700, 1086, 150, 28, bw.f) === 908 && bw.fn(400, 1086, 150, 28, 2) === 800 && bw.fn(301, 1086, 150, 28, 1.5) === 452 &&
    bw.fn(0, 1086, 150, 28, 1.5) === null && bw.fn(400, 0, 150, 28, 1.5) === null && bw.fn(400, 500, 150, 28, 1.5) === null && bw.fn(NaN, 1086, 150, 28, 1.5) === null);
  const ns = new Function(script.match(/var SS_TOP_PAD[^\n]*\n/)[0] + script.match(/function ssNumShift\([\s\S]*?\n\}\n/)[0] + '; return ssNumShift;')();
  const R = (left, top, width, height) => ({ left, top, width, height });
  check('Speaker 현황: 숫자만 옮길 거리 — 세로는 박스 세로 중앙, 가로는 (박스 왼쪽 바깥 모서리 ~ 막대 시작)의 가로 중앙, 숫자 아래 글씨 폭(srcw)은 왼쪽 빈 칸(막대 시작 − 간격 − 박스 안쪽 왼쪽), 좁은 화면(1열)·측정 불가는 null',
    JSON.stringify(ns(R(100, 50, 1130, 150), R(133, 64, 150, 60), 600, R(133, 90, 130, 38))) === '{"dx":152,"dy":16,"srcw":439}' &&
    ns(R(100, 50, 1130, 150), R(133, 64, 150, 60), 133, R(133, 90, 130, 38)) === null && ns(R(0, 0, 0, 0), R(133, 64, 150, 60), 600, R(133, 90, 130, 38)) === null &&
    ns(R(100, 50, 1130, 150), R(133, 64, 150, 60), 600, R(133, 90, 0, 38)) === null);
  const mk = (ws) => ({ querySelectorAll: () => ws.map(w => ({ offsetWidth: w })) });
  const props = {}; const topEl = {
    clientWidth: 1130, style: { setProperty: (k, v) => { props[k] = v; }, removeProperty: (k) => { delete props[k]; } },
    getBoundingClientRect: () => R(100, 50, 1130, 150),
    querySelectorAll: () => [mk([100, 90, 80]), mk([120, 110])],
    querySelector: (sel) => (sel === '.sb' ? { getBoundingClientRect: () => R(600, 64, 400, 60) } : sel === '.stat-big' ? { getBoundingClientRect: () => R(133, 90, 130, 38) } :
      { offsetWidth: 150, getBoundingClientRect: () => R(133, 64, 150, 60) }) };
  const ssBox = byId['ss-result'], qsBak = ssBox.querySelector;
  ssBox.querySelector = (sel) => (sel === '.stat-top' ? topEl : null);
  await click(tabs[0]); await click(tabs[2]);
  check('Speaker 현황: 렌더 뒤 범례 폭(100+90+80+18×2=306, 120+110+18=248 중 큰 값)×1.95 = 597px 를 --ss-w 에 넣는다', props['--ss-w'] === '597px');
  check('Speaker 현황: 렌더 뒤 숫자 이동 변수 --ss-dx=152px, --ss-dy=16px, 숫자 아래 글씨 폭 --ss-srcw=439px(라벨은 건드리지 않는다)', props['--ss-dx'] === '152px' && props['--ss-dy'] === '16px' && props['--ss-srcw'] === '439px');
  // 칩을 눌러도 막대 길이·시작점·숫자 위치가 같다: 필터 없음에서 잰 폭(597px)을 캐시해 두므로, 필터 응답이 성별 범례 글자를 줄여도(80+70+60+36=246) --ss-w/--ss-dx/--ss-dy 불변
  const wBefore = [props['--ss-w'], props['--ss-dx'], props['--ss-dy']];
  const lgBak = topEl.querySelectorAll; topEl.querySelectorAll = () => [mk([80, 70, 60]), mk([50])];
  await fire(byId['ss-result'], 'click', '[data-ss-plat]', { ssPlat: 'radio' });
  check('Speaker 현황: 칩 선택(범례 글자가 줄어든 응답) 전후 --ss-w·--ss-dx·--ss-dy 불변 — 필터 없음 상태에서 잰 폭을 캐시해 쓴다', JSON.stringify([props['--ss-w'], props['--ss-dx'], props['--ss-dy']]) === JSON.stringify(wBefore) && wBefore[0] === '597px');
  await fire(byId['ss-result'], 'click', '[data-ss-plat]', { ssPlat: 'podcast' });
  check('Speaker 현황: 다른 칩으로 바꿔도 불변', JSON.stringify([props['--ss-w'], props['--ss-dx'], props['--ss-dy']]) === JSON.stringify(wBefore));
  topEl.querySelectorAll = lgBak;
  await fire(byId['ss-result'], 'click', '[data-ss-plat]', { ssPlat: 'podcast' });          // 해제 → 필터 없음 → 다시 잰다(같은 범례라 같은 값)
  check('Speaker 현황: 해제하면 필터 없음 상태에서 다시 재서 같은 값', JSON.stringify([props['--ss-w'], props['--ss-dx'], props['--ss-dy']]) === JSON.stringify(wBefore));
  topEl.clientWidth = 700;                    // 박스가 좁아 상한(700−66−150−28=456)이 자연 폭(306)보다 크지만 597 보다 작다 → 상한으로 자른다
  await click(tabs[0]); await click(tabs[2]);
  check('Speaker 현황: 상한을 넘으면 상한(456px)으로 자른다', props['--ss-w'] === '456px');
  const sbBak = topEl.querySelector; topEl.querySelector = (sel) => (sel === '.sb' ? { getBoundingClientRect: () => R(133, 124, 400, 60) } : sbBak(sel));       // 막대가 아래로 쌓인 1열(좁은 화면)
  await click(tabs[0]); await click(tabs[2]);
  check('Speaker 현황: 1열로 쌓이면 숫자 이동 변수를 지워 제자리', !('--ss-dx' in props) && !('--ss-dy' in props));
  topEl.querySelector = sbBak;
  topEl.clientWidth = 300;                    // 상한 < 자연 폭 → 변수를 지워 CSS 폴백
  await click(tabs[0]); await click(tabs[2]);
  check('Speaker 현황: 너무 좁으면 --ss-w 를 지워 폴백으로', !('--ss-w' in props));
  ssBox.querySelector = qsBak;
  await click(tabs[0]); await click(tabs[2]);
  check('Speaker 현황: 요소를 못 찾는 환경(기본 가짜 DOM)에서도 오류 없이 그린다', byId['ss-result'].innerHTML.includes('stat-top-l') && !byId['ss-result'].innerHTML.includes('class="err"'));
  // 출처 칩 4개(단일 선택) — 칩 + 품질 박스 3개는 한 박스(ss-quality) 안
  const chips = (ss.match(/data-ss-plat="(\w+)"/g) || []).map(x => x.slice(14, -1));
  check('Speaker 현황: 출처 칩 4개(youtube·podcast·radio·nia)는 이름만(명수 없음), 전체 기준 0명이면 흐리게(is-empty), 색은 상태 탭 추세 범례와 같다',
    JSON.stringify(chips) === '["youtube","podcast","radio","nia"]' && ss.includes('class="ss-chip is-empty" data-ss-plat="youtube"') && ss.includes('class="ss-chip is-empty" data-ss-plat="nia"') &&
    ss.includes('class="ss-chip" data-ss-plat="radio" style="--chip:#68d391"><span class="dot" style="background:#68d391"></span>radio</button>') && !ss.includes('명</span></button>') &&
    ['#fc8181', '#d69efc', '#68d391', '#ecc94b'].every(c => ss.includes('<span class="dot" style="background:' + c + '"></span>')));
  check('Speaker 현황: 칩은 탭 맨 위(맨 위 박스보다 위) + 칩 아래 한 줄 안내 「출처를 누르면 아래 통계량이 해당 출처 화자만으로 바뀝니다(다시 누르면 전체)」', ss.indexOf('class="ss-chips"') >= 0 && ss.indexOf('class="ss-chips"') < ss.indexOf('class="som-block stat-top"') &&
    ss.indexOf('class="ss-chips-note">출처를 누르면 아래 통계량이 해당 출처 화자만으로 바뀝니다(다시 누르면 전체)</div>') > ss.indexOf('class="ss-chips"') && ss.indexOf('class="ss-chips-note"') < ss.indexOf('class="som-block stat-top"'));
  check('Speaker 현황: 맨 위 박스(stat-top)는 별도 박스, 그 아래 큰 박스(som-block ss-quality) 안에 품질 박스 3개', (ss.match(/class="som-block ss-quality"/g) || []).length === 1 &&
    ss.indexOf('class="som-block stat-top"') < ss.indexOf('class="som-block ss-quality"') && ss.indexOf('class="som-block ss-quality"') < ss.indexOf('class="stat-grid"') && ss.indexOf('class="stat-grid"') < ss.indexOf('class="som-block qbox"') &&
    !ss.slice(ss.indexOf('class="som-block ss-quality"')).includes('ss-chips'));
  check('Speaker 현황: 화자별 실패 블록은 화면에 없고 응답에도 fail 필드가 없다', !ss.includes('화자별 실패') && !html.includes('화자별 실패') && !ss.includes('처음 실패') && SS.fail === undefined);
  const sfu = () => fetched.slice(sf0).filter(u => u.startsWith('/api/monitoring/speaker_stats'));
  const act = () => (byId['ss-result'].innerHTML.match(/class="ss-chip is-active[^"]*" data-ss-plat="(\w+)"/g) || []).map(x => x.slice(x.indexOf('plat="') + 6, -1));
  const chipClick = (k) => fire(byId['ss-result'], 'click', '[data-ss-plat]', { ssPlat: k });
  await chipClick('radio');
  check('Speaker 현황: radio 칩을 누르면 platform=radio 로 다시 부르고 그 칩만 눌림(is-active)', sfu().slice(-1)[0].endsWith('platform=radio') && JSON.stringify(act()) === '["radio"]');
  check('Speaker 현황: radio 선택 시 품질 박스 색 변수 --ss-accent = radio 색(#68d391) · 눌린 칩 테두리 색 변수 --chip = 같은 색 · 막대·큰 숫자는 그 변수를 쓴다',
    byId['ss-result'].innerHTML.includes('class="som-block ss-quality" style="--ss-accent:#68d391"') && byId['ss-result'].innerHTML.includes('class="ss-chip is-active" data-ss-plat="radio" style="--chip:#68d391"') &&
    html.includes('.hist .hc i{display:block;width:100%;background:var(--ss-accent, var(--blue));') && html.includes('.ss-quality .stat-big{color:var(--ss-accent, var(--text))}'));
  await chipClick('podcast');
  check('Speaker 현황: podcast 선택 시 색이 podcast 색(#d69efc)으로 바뀐다(이전 radio 색은 남지 않는다)', byId['ss-result'].innerHTML.includes('style="--ss-accent:#d69efc"') && !byId['ss-result'].innerHTML.includes('--ss-accent:#68d391'));
  check('Speaker 현황: 단일 선택 — radio 가 켜진 채 podcast 를 누르면 podcast 만(platform=podcast, radio 는 꺼짐)', sfu().slice(-1)[0].endsWith('platform=podcast') && !sfu().slice(-1)[0].includes('%2C') && JSON.stringify(act()) === '["podcast"]');
  await click(tabs[0]); await click(tabs[2]);
  check('Speaker 현황: 탭을 다시 열거나 갱신해도 선택이 유지된다', sfu().slice(-1)[0].endsWith('platform=podcast') && JSON.stringify(act()) === '["podcast"]');
  await chipClick('podcast');
  check('Speaker 현황: 켜진 칩을 다시 누르면 해제되어 인자 없이(전체) 부르고 눌린 칩이 없고, 해제하면 색 변수가 없어 원래 색(파랑·흰 글자)으로 돌아간다', !sfu().slice(-1)[0].includes('platform') && act().length === 0 &&
    !byId['ss-result'].innerHTML.includes('--ss-accent') && byId['ss-result'].innerHTML.includes('class="som-block ss-quality">'));
  await chipClick('nia');
  check('Speaker 현황: 화자 0명 칩(nia)도 단일 선택(platform=nia, 눌림+흐림, 색 #ecc94b)', sfu().slice(-1)[0].endsWith('platform=nia') && byId['ss-result'].innerHTML.includes('class="ss-chip is-active is-empty" data-ss-plat="nia" style="--chip:#ecc94b"') &&
    byId['ss-result'].innerHTML.includes('style="--ss-accent:#ecc94b"'));
  await chipClick('nia');
  check('Speaker 현황: 전화음 큰 숫자 옆 작은 명수(전체) — 「33.3%」 오른쪽 「(1명)」, 같은 덩어리(.stat-big 안), 「의심 N명」 줄은 없다',
    byId['ss-result'].innerHTML.includes('<div class="stat-big">33.3%<span class="cnt">(1명)</span></div>') && !byId['ss-result'].innerHTML.includes('전화음 의심'));
  await chipClick('podcast');
  const pod = JSON.parse(JSON.stringify(SS)); pod.phone = { yes: 2, no: 10, unknown: 0 }; pod.filter = { platforms: ['podcast'], n: 12 }; data.speaker_stats = pod;
  await click(tabs[0]); await click(tabs[2]);
  check('Speaker 현황: podcast 선택 시 그 출처 기준 「16.7% (2명)」', byId['ss-result'].innerHTML.includes('<div class="stat-big">16.7%<span class="cnt">(2명)</span></div>'));
  await chipClick('radio');
  const rad = JSON.parse(JSON.stringify(SS)); rad.phone = { yes: 95, no: 2111, unknown: 0 }; rad.filter = { platforms: ['radio'], n: 2206 }; data.speaker_stats = rad;
  await click(tabs[0]); await click(tabs[2]);
  check('Speaker 현황: radio 선택 시 「4.3% (95명)」(명수 글씨는 출처 색이 아니라 보조색)', byId['ss-result'].innerHTML.includes('<div class="stat-big">4.3%<span class="cnt">(95명)</span></div>') && byId['ss-result'].innerHTML.includes('--ss-accent:#68d391'));
  await chipClick('radio');
  data.speaker_stats = SS;
  const dyn = JSON.parse(JSON.stringify(SS)); dyn.platform_counts = { youtube: 0, podcast: 12, radio: 2206, nia: 7, 'foo-src': 3 }; data.speaker_stats = dyn;
  await click(tabs[0]); await click(tabs[2]);
  const dynHtml = byId['ss-result'].innerHTML;
  check('Speaker 현황: DB 에 있는 그 밖의 출처가 추가 칩(중립 색 #8b93a7)으로 동적으로 생기고, 칩 수는 platform_counts 개수를 따른다(고정 4 + 1)',
    JSON.stringify((dynHtml.match(/data-ss-plat="([^"]+)"/g) || []).map(x => x.slice(14, -1))) === '["youtube","podcast","radio","nia","foo-src"]' &&
    dynHtml.includes('class="ss-chip" data-ss-plat="foo-src" style="--chip:#8b93a7"><span class="dot" style="background:#8b93a7"></span>foo-src</button>') && dynHtml.includes('class="ss-chip" data-ss-plat="nia" style="--chip:#ecc94b"') && dynHtml.includes('title="foo-src · 3명"'));
  await fire(byId['ss-result'], 'click', '[data-ss-plat]', { ssPlat: 'foo-src' });
  check('Speaker 현황: 동적 칩도 단일 선택(platform=foo-src) · 색 변수는 중립 색', sfu().slice(-1)[0].endsWith('platform=foo-src') && byId['ss-result'].innerHTML.includes('style="--ss-accent:#8b93a7"'));
  await fire(byId['ss-result'], 'click', '[data-ss-plat]', { ssPlat: 'foo-src' });
  data.speaker_stats = SS;
  await click(tabs[0]); await click(tabs[2]);
  const emp = JSON.parse(JSON.stringify(SS)); emp.filter = { platforms: ['nia'], n: 0 }; data.speaker_stats = emp;
  await click(tabs[0]); await click(tabs[2]);
  check('Speaker 현황: 선택한 출처에 화자가 없으면 품질 박스 대신 「해당 출처 화자가 없습니다」(칩·바깥 박스·맨 위 박스는 그대로)', byId['ss-result'].innerHTML.includes('해당 출처 화자가 없습니다') &&
    !byId['ss-result'].innerHTML.includes('class="som-block qbox"') && byId['ss-result'].innerHTML.includes('class="ss-chips"') && byId['ss-result'].innerHTML.includes('class="som-block ss-quality"') &&
    byId['ss-result'].innerHTML.includes('class="som-block stat-top"'));
  data.speaker_stats = SS;
  await click(tabs[0]); await click(tabs[2]);
  check('Speaker 현황: 호출 주소에 active 인자가 없다', fetched.slice(sf0).filter(u => u.startsWith('/api/monitoring/speaker_stats')).every(u => !u.includes('active')));
  // 맨 위 박스는 출처 선택을 따른다(서버가 선택 기준으로 계산해 보낸 값을 그린다): 화자 수·성별·나이 값 · 성별 제목·범례 분기 · 나이 칸 값
  const flt = JSON.parse(JSON.stringify(SS)); flt.total = 10; flt.gender = { M: 3, F: 5, U: 2 }; flt.gender_src = { label: 0, est: 10 }; flt.filter = { platforms: ['radio'], n: 10 };
  flt.age = ['어린이', '10대', '20대', '30대', '40대', '50대', '60대 이상', '모름'].map((b, i) => ({ bucket: b, n: [1, 0, 2, 0, 0, 0, 2, 5][i] })); data.speaker_stats = flt;
  await click(tabs[0]); await click(tabs[2]);
  const topH = byId['ss-result'].innerHTML.slice(byId['ss-result'].innerHTML.indexOf('class="som-block stat-top"'), byId['ss-result'].innerHTML.indexOf('class="som-block ss-quality"'));
  check('Speaker 현황: 맨 위 박스가 서버가 보낸 선택 기준 값을 그린다 — 화자 수 10명 · 성별 남(추정) 3 (30%) · 나이 칸 명수(범례) + 비율(막대 칸 툴팁, 모름 50% 포함) · 0명 칸도 0 표시', topH.includes('<div class="stat-big">10<span class="u">명') && topH.includes('남(추정) <b>3 (30%)</b>') &&
    topH.includes('어린이 <b>1</b>') && topH.includes('20대 <b>2</b>') && topH.includes('60대 이상 <b>2</b>') && topH.includes('모름 <b>5</b>') && topH.includes('30대 <b>0</b>') && topH.includes('40대 <b>0</b>') && topH.includes('50대 <b>0</b>') &&
    topH.includes('title="어린이 · 1명 · 10%"') && topH.includes('title="20대 · 2명 · 20%"') && topH.includes('title="60대 이상 · 2명 · 20%"') && topH.includes('title="모름 · 5명 · 50%"') && !topH.includes('title="30대'));
  check('Speaker 현황: 성별 제목 — 분류기 추정뿐이면 「성별 비율 — ECAPA-TDNN 성별 분류기 추정」·남(추정)/여(추정), 혼합 표기 없음', topH.includes('성별 비율 — ECAPA-TDNN 성별 분류기 추정</span>') && topH.includes('여(추정) <b>5 (50%)</b>') && !topH.includes('NIA 라벨 + 추정 혼합') && !topH.includes('(라벨)'));
  flt.gender_src = { label: 10, est: 0 }; data.speaker_stats = flt;
  await click(tabs[0]); await click(tabs[2]);
  const topL = byId['ss-result'].innerHTML;
  check('Speaker 현황: NIA(nia_ 접두)만 선택되면 「성별 비율 — NIA 라벨」·남(라벨)/여(라벨)', topL.includes('성별 비율 — NIA 라벨</span>') && topL.includes('남(라벨) <b>3 (30%)</b>') && topL.includes('여(라벨) <b>5 (50%)</b>') && !topL.includes('남(추정) <b>') && !topL.includes('NIA 라벨 + 추정 혼합'));
  flt.gender_src = { label: 4, est: 6 }; data.speaker_stats = flt;
  await click(tabs[0]); await click(tabs[2]);
  const topM = byId['ss-result'].innerHTML;
  check('Speaker 현황: 두 부류가 섞이면 「NIA는 라벨, 그 외 ECAPA-TDNN 분류기 추정」·남/여/모름 + 작은 글씨 「NIA 라벨 + 추정 혼합」, 마우스 설명에 NIA 는 라벨이라는 말', topM.includes('성별 비율 — NIA는 라벨, 그 외 ECAPA-TDNN 분류기 추정</span>') &&
    topM.includes('<span class="sb-note">NIA 라벨 + 추정 혼합</span>') && topM.includes('남 <b>3 (30%)</b>') && !topM.includes('남(추정) <b>') && !topM.includes('남(라벨) <b>') && topM.includes('NIA(nia_ 로 시작하는 출처)의 성별은 사람이 붙인 라벨') && topM.includes('0.80 이상이면 여(추정)'));
  data.speaker_stats = SS;
  const ssEsc = JSON.parse(JSON.stringify(SS)); ssEsc.platform_counts['<img src=x onerror=alert(1)>'] = 2; data.speaker_stats = ssEsc;
  await click(tabs[0]); await click(tabs[2]);
  check('Speaker 현황: 출처 이름(칩·「화자 N명」 아래 명수)은 escape', !byId['ss-result'].innerHTML.includes('<img src=x') && byId['ss-result'].innerHTML.includes('&lt;img'));
  data.speaker_stats = SS;
  const ssNone = JSON.parse(JSON.stringify(SS)); ssNone.total = 0; ssNone.all = 0; data.speaker_stats = ssNone;
  await click(tabs[0]); await click(tabs[2]);
  check('Speaker 현황: 화자가 0명이어도 오류 없이 안내', byId['ss-result'].innerHTML.includes('등록된 화자가 없습니다'));
  data.speaker_stats = SS;
  // 이스케이프: 가짜 XSS 문장
  const bad = JSON.parse(JSON.stringify(data.speaker_utterances)); bad.items[0].text = '<img src=x onerror=alert(1)>';
  data.speaker_utterances = bad;
  await fire(byId['page-listen'], 'click', '[data-ls-mode]', { lsMode: 'latest' });
  check('XSS: 문장은 escape', !byId['ls-result'].innerHTML.includes('<img src=x') && byId['ls-result'].innerHTML.includes('&lt;img'));
  // 상태 탭 재렌더: 버림 > 0 이면 경고, 옛 구조(v3, no_reuse_table)면 경고 숨김
  const tx = JSON.parse(JSON.stringify(data.snapshot)); tx.texts.discarded = 5; tx.texts.exhausted_speakers = 0; tx.texts.invalid = 0;
  data.snapshot = tx; await click(tabs[0]);
  check('상태: 버림>0 경고', byId['text-warn'].textContent.includes('버려진 텍스트 5줄 — 0 이어야 합니다(planner 확인 필요)') && !byId['text-warn'].textContent.includes('멈춘 화자'));
  const v3 = JSON.parse(JSON.stringify(data.snapshot)); v3.texts.no_reuse_table = 1; v3.texts.discarded = 0; v3.texts.dup_skipped = 0; v3.texts.exhausted_speakers = 0;
  data.snapshot = v3; await click(tabs[0]);
  check('상태: v3 이상 없으면 경고 숨김', byId['text-warn'].style.display === 'none');
  // 소스가 여럿이면 소스 고르기 단추를 보인다(사이렌은 그대로 제목 옆)
  const h2 = JSON.parse(JSON.stringify(data.health)); h2.sources = [h2.sources[0], Object.assign({}, h2.sources[0], { name: 'other' })];
  data.health = h2;
  const before60 = fetched.length;
  for (const [ms, f] of timers) if (ms === 60000) f();
  await tick();
  check('상태: 60초 갱신에 마감 예상(deadline)도 다시 읽는다', fetched.slice(before60).some(u => u.startsWith('/api/monitoring/deadline')));
  check('상단: 소스가 여럿이면 소스 고르기 단추(전체·이름)를 보인다', byId['src-seg'].style.display === '' && byId['src-seg'].innerHTML.includes('data-src=""') &&
    byId['src-seg'].innerHTML.includes('data-src="other"') && byId['src-seg'].innerHTML.includes('전체') && byId['hc-work'].className.startsWith('siren '));
  // ---- 소리 재생 중에는 자동 갱신이 목록을 다시 그리지 않는다(끊김 방지) — 멈추면 보류분 한 번, 사용자 조작은 막지 않는다
  const mkAudio = () => ({ paused: true, ended: false, pause() { this.paused = true; } });
  const emit = (t) => { for (const h of (docHandlers[t] || [])) h({ target: audios[0] }); };
  const fcalls = () => fetched.filter(u => u.startsWith('/api/monitoring/failures')).length;
  byId['fl-modal'].style.display = 'none';
  await click(tabs[0]); await click(tabs[4]);
  const flTimer = timers.find(([ms]) => ms === 30000)[1];
  const au = mkAudio(); audios.push(au);
  check('소리: 재생 중이 아니면 30초 갱신이 기존처럼 목록을 다시 읽는다', await (async () => { const n = fcalls(); flTimer(); await tick(); return fcalls() === n + 1; })());
  au.paused = false;
  const nPlay = fcalls(); byId['fl-result'].innerHTML = 'MARK'; const stampPlay = byId['ts'].textContent;
  flTimer(); await tick(); flTimer(); await tick();
  check('소리: 재생 중이면 30초 갱신이 요청도 다시 그리기도 하지 않는다', fcalls() === nPlay && byId['fl-result'].innerHTML === 'MARK');
  emit('pause');
  check('소리: 재생 중에는 pause 가 아니므로(paused=false) 보류분을 실행하지 않는다', (await tick(), fcalls() === nPlay));
  au.paused = true; emit('pause'); await tick();
  check('소리: 멈추면 보류된 갱신이 한 번 일어난다', fcalls() === nPlay + 1 && byId['fl-result'].innerHTML !== 'MARK');
  emit('pause'); emit('ended'); await tick();
  check('소리: 보류분은 한 번만(다시 멈춰도 늘지 않는다)', fcalls() === nPlay + 1);
  au.paused = false; au.ended = false; byId['fl-result'].innerHTML = 'MARK2';
  flTimer(); await tick();
  au.ended = true; emit('ended'); await tick();
  check('소리: 끝까지 재생(ended)돼도 보류분이 한 번 일어난다', fcalls() === nPlay + 2 && byId['fl-result'].innerHTML !== 'MARK2');
  au.paused = false; au.ended = false; const nF = fcalls();
  byId['fl-state'].value = 'succeeded'; for (const h of (byId['fl-state'].handlers.change || [])) h.call(byId['fl-state'], { target: byId['fl-state'] }); await tick();
  check('소리: 재생 중에도 사용자 조작(필터 변경)은 바로 목록을 다시 읽는다', fcalls() === nF + 1);
  byId['fl-state'].value = '';
  const nT = fcalls(); await click(tabs[0]); await click(tabs[4]);
  check('소리: 재생 중에도 탭 전환(force)은 막지 않는다', fcalls() === nT + 1);
  // MAH-01: 멈춤 → 응답 오기 전에 재생 재개 → 응답이 와도 그리지 않고 다시 보류, 멈추면 한 번 그린다
  au.paused = true; au.ended = false; await tick();
  au.paused = false; flTimer(); await tick();
  const nA = fcalls(); byId['fl-result'].innerHTML = 'MARKA';
  let release; failuresGate = new Promise(r => { release = r; });
  au.paused = true; emit('pause'); await tick();
  au.paused = false; emit('play'); failuresGate = null; release(); await tick(); await tick();
  check('소리: 멈춤 뒤 응답 전에 재생을 다시 시작하면 응답이 와도 목록을 다시 그리지 않는다', fcalls() === nA + 1 && byId['fl-result'].innerHTML === 'MARKA');
  au.paused = true; emit('pause'); await tick();
  check('소리: 그 보류분은 다시 멈출 때 한 번 그려진다', fcalls() === nA + 2 && byId['fl-result'].innerHTML !== 'MARKA');
  emit('pause'); await tick();
  check('소리: 다시 그린 뒤에는 보류가 남지 않는다', fcalls() === nA + 2);
  // MAH-02: 확인 창이 열려 있으면 보류분 실행도 쉬고, 닫으면 한 번 실행한다
  byId['fl-modal'].style.display = 'none'; au.paused = false; flTimer(); await tick();
  const nM = fcalls(); byId['fl-modal'].style.display = 'flex';
  au.paused = true; au.ended = true; emit('ended'); emit('pause'); await tick();
  check('소리: 확인 창이 열려 있으면 소리가 끝나도 보류분 요청이 나가지 않는다', fcalls() === nM);
  await click(byId['fl-modal-cancel']); await tick();
  check('소리: 확인 창을 닫으면 보류분이 한 번 실행된다', fcalls() === nM + 1 && byId['fl-modal'].style.display === 'none');
  await click(byId['fl-modal-cancel']); await tick();
  check('소리: 보류가 없으면 창을 닫아도 요청이 나가지 않는다', fcalls() === nM + 1);
  // 직접 조작(다시 읽기 단추) 응답은 재생 중에도 그린다
  au.paused = false; au.ended = false; byId['fl-result'].innerHTML = 'MARKC'; const nC = fcalls();
  await click(byId['fl-reload']); await tick();
  check('소리: 재생 중에도 직접 조작(다시 읽기)의 응답은 목록을 그린다', fcalls() === nC + 1 && byId['fl-result'].innerHTML !== 'MARKC');
  // 채택 확인 창도 재시도 확인 창과 같은 규칙: 열려 있으면 30초 갱신·보류분 실행이 쉬고, 닫으면(취소·확인) 보류분이 한 번 실행된다
  data.failures = AC; byId['fl-state'].value = ''; await click(byId['fl-reload']);
  au.paused = false; au.ended = false; await click(tabs[0]); await click(tabs[4]); au.paused = false; flTimer(); await tick();      // 재생 중 갱신 → 보류
  const nAc = fcalls();
  await fire(byId['fl-result'], 'click', '[data-fl-accept]', { flAccept: 'test|7004' });
  check('소리+채택: 채택 확인 창이 열렸다', byId['fl-modal'].style.display === 'flex' && byId['fl-modal-title'].textContent === '실패 아님으로 채택할까요?');
  flTimer(); await tick();
  au.paused = true; au.ended = true; emit('ended'); emit('pause'); await tick();
  check('소리+채택: 채택 확인 창이 열려 있으면 30초 갱신도 보류분 실행도 요청이 나가지 않는다', fcalls() === nAc);
  await click(byId['fl-modal-cancel']); await tick();
  check('소리+채택: 채택 확인 창을 닫으면(취소) 보류분이 한 번 실행된다', fcalls() === nAc + 1 && byId['fl-modal'].style.display === 'none');
  await click(byId['fl-modal-cancel']); await tick();
  check('소리+채택: 보류가 없으면 창을 다시 닫아도 요청이 나가지 않는다', fcalls() === nAc + 1);
  // 채택 요청을 보내고 닫는 경로(확인)에서도 보류분이 한 번 실행된다(응답 뒤 목록을 다시 읽는 것과 합쳐 한 번만 보류분)
  au.paused = false; au.ended = false; flTimer(); await tick();
  await fire(byId['fl-result'], 'click', '[data-fl-accept]', { flAccept: 'test|7004' });
  data.retry = { changed: 1, asked: 1, requested_by: 'x', source: 'test' };
  au.paused = true; au.ended = true; emit('ended'); await tick();
  const nAc2 = fcalls();
  await click(byId['fl-modal-ok']); await tick();
  check('소리+채택: 확인으로 닫으면 보류분 1번 + 응답 뒤 목록 읽기 1번 = 2번, 그 뒤 보류가 남지 않아 더 늘지 않는다', fcalls() === nAc2 + 2 && (emit('pause'), await tick(), fcalls()) === nAc2 + 2);
  data.failures = F; byId['fl-state'].value = '';
  au.paused = true; audios.length = 0; await tick();

  const errs = Object.values(byId).filter(e => e.innerHTML.includes('class="err"') && e.id !== 'banner');
  check('오류 표시 없음', errs.length === 0);
  if (errs.length) console.log(errs.map(e => e.id + ': ' + e.innerHTML.slice(0, 200)));
  console.log('fetch 호출:', fetched.length, '요청(POST):', posted.length, '폴링 주기(ms):', intervals.join(','));
  if (fails.length) { console.log('실패:', fails); process.exit(1); }
})().catch(e => { console.log('예외', e); process.exit(1); });
