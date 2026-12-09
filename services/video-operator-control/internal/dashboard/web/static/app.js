(() => {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const STATUS = { queued: '排队中', warming: '冷启中', running: '运行中', succeeded: '已完成', failed: '失败', cancelled: '已取消' };
  const WL_STATUS = { running: '运行中', sleeping: '休眠', pending: '启动中', failed: '异常' };
  const state = { profile: null, tasks: [], status: '', events: [], evPage: 0, detail: null };

  // Inside Studio (wujie) every call goes through the host SDK app.request,
  // which only proxies the routes declared in studio/registration.json.
  const host = (window.$wujie && window.$wujie.props) || null;
  const rawSDK = (host && (host.appSDK || host.sdk)) || window.AppSDK || window.__VF_APP_SDK__ || null;
  const sdk = rawSDK && rawSDK.app && typeof rawSDK.app.request === 'function' ? rawSDK : null;
  let readySent = false;
  function notifyHostReady() {
    if (readySent) return;
    try {
      window.$wujie?.props?.dashboardHost?.ready?.();
      readySent = true;
    } catch (_) {}
  }
  notifyHostReady();
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', notifyHostReady, { once: true });
  }
  async function api(path, opts = {}) {
    if (sdk) {
      const input = { method: opts.method || 'GET', path: '/' + path };
      if (opts.body) input.body = JSON.parse(opts.body);
      const res = await sdk.app.request(input);
      const data = (res && res.data) || {};
      if (!res || res.status < 200 || res.status >= 300) throw Object.assign(new Error(data.message || data.code || String(res && res.status)), { code: data.code });
      return data;
    }
    const res = await fetch(path, { credentials: 'same-origin', headers: { 'Content-Type': 'application/json' }, ...opts });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw Object.assign(new Error(body.message || body.errorCode || res.statusText), { code: body.errorCode });
    return body;
  }
  const el = (tag, attrs = {}, ...kids) => {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) { if (k === 'class') n.className = v; else if (k.startsWith('on')) n.addEventListener(k.slice(2), v); else n.setAttribute(k, v); }
    for (const k of kids) n.append(k);
    return n;
  };
  const artifactURL = (id) => (state.profile.artifactBase || '/video/artifacts/') + encodeURIComponent(id) + '/content';
  const fmt = (s) => { s = Math.max(0, Math.floor(s || 0)); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`; };
  const since = (iso) => { if (!iso) return '—'; const s = (Date.now() - Date.parse(iso)) / 1000; return s < 3600 ? `${Math.floor(s / 60)} 分钟` : `${Math.floor(s / 3600)} 小时 ${Math.floor((s % 3600) / 60)} 分`; };

  // ---------- tabs ----------
  document.querySelectorAll('.tab').forEach((b) => b.addEventListener('click', () => {
    document.querySelectorAll('.tab').forEach((x) => x.classList.toggle('active', x === b));
    $('tab-tasks').hidden = b.dataset.tab !== 'tasks';
    $('tab-engine').hidden = b.dataset.tab !== 'engine';
    if (b.dataset.tab === 'engine') loadEngine();
  }));

  // ---------- tasks ----------
  async function loadTasks() {
    state.tasks = (await api('api/v1/tasks')).items || [];
    renderTasks();
  }
  function renderTasks() {
    const q = $('q').value.trim(), src = $('f-source').value, tool = $('f-tool').value;
    const box = $('cards'); box.replaceChildren();
    for (const t of state.tasks) {
      if (src && t.source !== src) continue;
      if (tool && t.tool !== tool) continue;
      if (state.status && t.status !== state.status && !(state.status === 'warming' && t.status === 'queued' && t.stage === 'waiting_gpu')) continue;
      if (q && !(t.taskId + JSON.stringify(t.params || {})).includes(q)) continue;
      const media = t.outputArtifactId ? el('video', { src: artifactURL(t.outputArtifactId), muted: '', preload: 'metadata' }) : el('div', { class: 'pill' }, '暂无产物');
      const took = t.status === 'succeeded' ? ` · 耗时 ${fmt((Date.parse(t.updatedAt) - Date.parse(t.createdAt)) / 1000)}` : '';
      box.append(el('div', { class: 'task', onclick: () => openDetail(t.taskId) }, media,
        el('div', {}, el('span', { class: `pill st-${t.status}` }, STATUS[t.status] || t.status), el('span', { class: 'pill' }, t.source === 'mcp' ? 'MCP 调用' : 'UI 试跑'), el('span', { class: 'pill' }, t.tool)),
        el('div', {}, summary(t)), el('small', {}, new Date(t.createdAt).toLocaleString() + took)));
    }
  }
  function summary(t) {
    const p = t.params || {};
    const keys = ['route', 'grid_mode', 'target_fps_num', 'output_format', 'inference_steps', 'resolution_preset', 'audio_mix_mode'];
    return keys.filter((k) => p[k] !== undefined).map((k) => `${k}=${p[k]}`).join(' · ') || (p.prompt || '').slice(0, 40);
  }
  document.querySelectorAll('#f-status .chip').forEach((c) => c.addEventListener('click', () => {
    document.querySelectorAll('#f-status .chip').forEach((x) => x.classList.toggle('active', x === c));
    state.status = c.dataset.s; renderTasks();
  }));
  ['q', 'f-source', 'f-tool'].forEach((id) => $(id).addEventListener('input', renderTasks));
  $('btn-refresh').addEventListener('click', loadTasks);

  // ---------- new task ----------
  function renderFields() {
    const tool = state.profile.tools.find((t) => t.name === $('new-tool').value);
    const box = $('new-fields'); box.replaceChildren();
    for (const [k, s] of Object.entries(tool.inputSchema.properties || {})) {
      if (k === 'project_id' || k === 'request_id') continue;
      let input;
      if (s.enum) { input = el('select', { name: k }); for (const v of s.enum) input.append(el('option', { value: v }, v)); }
      else if (s.type === 'object') input = el('input', { name: k, placeholder: '{"regenerate_2k": true, "rife": true}', 'data-json': '1' });
      else input = el('input', { name: k, type: s.type === 'string' ? 'text' : 'number', step: 'any' });
      if ((tool.inputSchema.required || []).includes(k)) input.required = true;
      box.append(el('label', {}, k, input));
    }
  }
  $('btn-new').addEventListener('click', () => { if (!state.profile.stopped) $('dlg-new').showModal(); });
  $('new-tool').addEventListener('change', renderFields);
  $('form-new').addEventListener('submit', async (ev) => {
    if (ev.submitter && ev.submitter.value === 'cancel') return;
    ev.preventDefault();
    const args = {};
    for (const i of $('new-fields').querySelectorAll('input,select')) {
      if (i.value === '') continue;
      args[i.name] = i.dataset.json ? JSON.parse(i.value) : (i.type === 'number' ? Number(i.value) : i.value);
    }
    try {
      await api('api/v1/tasks', { method: 'POST', body: JSON.stringify({ tool: $('new-tool').value, idempotencyKey: 'ui-' + Date.now(), arguments: args }) });
      $('dlg-new').close(); loadTasks();
    } catch (e) { alert(e.message); }
  });

  // ---------- detail + synchronized dual video ----------
  async function openDetail(id) {
    const t = await api('api/v1/tasks/' + encodeURIComponent(id));
    state.detail = t;
    $('detail-title').textContent = `${t.tool} · ${STATUS[t.status] || t.status}`;
    $('detail-meta').textContent = `${t.taskId} · ${t.source === 'mcp' ? 'MCP 调用' : 'UI 试跑'} · ${summary(t)}${t.errorCode ? ' · ' + t.errorCode : ''}`;
    $('detail-trace').replaceChildren(...(t.trace || []).map((x) => el('li', {}, x)));
    const ok = t.status === 'succeeded' && t.outputArtifactId && t.inputArtifactId;
    $('compare').hidden = !ok;
    if (ok) { $('v-left').src = artifactURL(t.inputArtifactId); $('v-right').src = artifactURL(t.outputArtifactId); }
    $('detail-cancel').hidden = t.status !== 'queued';
    $('dlg-detail').showModal();
  }
  const L = $('v-left'), R = $('v-right');
  $('cmp-play').addEventListener('click', () => {
    if (R.paused) { L.currentTime = R.currentTime; L.play(); R.play(); $('cmp-play').textContent = '暂停'; }
    else { L.pause(); R.pause(); $('cmp-play').textContent = '播放'; }
  });
  R.addEventListener('timeupdate', () => {
    if (Math.abs(L.currentTime - R.currentTime) > 0.08) L.currentTime = R.currentTime;
    $('cmp-seek').value = R.duration ? Math.round((R.currentTime / R.duration) * 1000) : 0;
    $('cmp-time').textContent = `${fmt(R.currentTime)} / ${fmt(R.duration)}`;
  });
  $('cmp-seek').addEventListener('input', (e) => { if (R.duration) { R.currentTime = L.currentTime = (e.target.value / 1000) * R.duration; } });
  $('detail-close').addEventListener('click', () => { L.pause(); R.pause(); $('dlg-detail').close(); });
  $('detail-cancel').addEventListener('click', async () => {
    try { await api(`api/v1/tasks/${encodeURIComponent(state.detail.taskId)}/cancel`, { method: 'POST' }); $('dlg-detail').close(); loadTasks(); }
    catch (e) { alert(e.message); }
  });

  // ---------- engine monitor ----------
  async function loadEngine() {
    const items = (await api('api/v1/engine/workloads')).items || [];
    const body = $('wl-body'); body.replaceChildren();
    let running = 0, idleNote = '';
    const containers = [];
    for (const row of items) {
      const w = row.workload, st = row.status || {};
      const live = st.replicas > 0;
      if (live) running++;
      containers.push(w.name);
      const status = row.error ? '异常' : live ? (st.readyReplicas > 0 ? WL_STATUS.running : WL_STATUS.pending) : WL_STATUS.sleeping;
      const res = `CPU ${st.cpu || '0'} · 内存 ${st.memory || '0'} · GPU ${st.gpu || '0'}`;
      const ops = el('td');
      if (state.profile.canManage) {
        if (live) ops.append(el('button', { class: 'icon', title: '缩容至 0 并释放显存', onclick: () => control(w.name, 'stop') }, '■'));
        else ops.append(el('button', { class: 'icon', title: '启动', onclick: () => control(w.name, 'start') }, '▶'));
      }
      if (st.idleCountdownSeconds && !idleNote) idleNote = `${w.displayName} ${fmt(st.idleCountdownSeconds)} 后缩零`;
      body.append(el('tr', {}, el('td', {}, `${w.displayName} (${w.name})`), el('td', {}, status), el('td', {}, res), el('td', {}, live ? since(st.startedAt) : '—'), ops));
      if (st.leaseHolder) $('sb-lease').textContent = `已持有 ${st.leaseHolder}`;
    }
    $('sb-workloads').textContent = running ? `运行中 ${running} / ${items.length}` : `休眠 0 / ${items.length}`;
    if (!items.some((r) => (r.status || {}).leaseHolder)) $('sb-lease').textContent = '空闲';
    const policy = state.profile.workloads.filter((w) => w.idleScaleToZero).map((w) => `${w.displayName} ${Math.round(w.idleSeconds / 60)} 分钟`).join(' · ');
    $('sb-idle').textContent = idleNote || policy || '常驻';
    const sel = $('log-container');
    if (!sel.options.length) for (const c of containers) sel.append(el('option', { value: c }, c));
    loadEvents(); loadLogs();
  }
  async function control(name, action) {
    try { await api(`api/v1/engine/workloads/${encodeURIComponent(name)}/${action}`, { method: 'POST' }); }
    catch (e) { alert(e.message); }
    loadEngine();
  }
  async function loadEvents() {
    const all = [];
    for (const w of state.profile.workloads) {
      try { all.push(...((await api(`api/v1/engine/workloads/${encodeURIComponent(w.name)}/events`)).items || [])); } catch (_) { /* keep others */ }
    }
    state.events = all.sort((a, b) => String(b.timestamp).localeCompare(String(a.timestamp))).slice(0, 50);
    state.evPage = 0; renderEvents();
  }
  function renderEvents() {
    const pages = Math.max(1, Math.ceil(state.events.length / 10));
    state.evPage = Math.min(state.evPage, pages - 1);
    $('events').replaceChildren(...state.events.slice(state.evPage * 10, state.evPage * 10 + 10).map((e) => el('li', {}, `${e.timestamp || ''} ${e.reason || ''} ${e.message || ''}`)));
    $('ev-page').textContent = `第 ${state.evPage + 1} / ${pages} 页 · 每页 10 条`;
  }
  $('ev-prev').addEventListener('click', () => { state.evPage = Math.max(0, state.evPage - 1); renderEvents(); });
  $('ev-next').addEventListener('click', () => { state.evPage += 1; renderEvents(); });
  async function loadLogs() {
    const c = $('log-container').value;
    if (!c) return;
    try { const r = await api(`api/v1/engine/workloads/${encodeURIComponent(c)}/logs`); $('logs').textContent = r.text || r.logs || ''; }
    catch (e) { $('logs').textContent = e.message; }
  }
  $('log-container').addEventListener('change', loadLogs);
  $('btn-engine-refresh').addEventListener('click', loadEngine);

  // ---------- boot ----------
  (async () => {
    try {
      state.profile = await api('api/v1/profile');
      $('app-title').textContent = state.profile.displayName;
      document.title = state.profile.displayName;
      $('stopped-banner').hidden = !state.profile.stopped;
      $('btn-new').disabled = !!state.profile.stopped;
      for (const t of state.profile.tools) { $('new-tool').append(el('option', { value: t.name }, t.name)); $('f-tool').append(el('option', { value: t.name }, t.name)); }
      renderFields();
      await loadTasks();
    } catch (e) {
      $('stopped-banner').hidden = false;
      $('stopped-banner').textContent = e && e.message ? e.message : '控制台初始化异常';
    } finally {
      notifyHostReady();
    }
  })();
})();
