/* ==========================================================================
   LMC — LLM Model Creator · frontend (vanilla JS, nessuna dipendenza)
   ========================================================================== */
'use strict';

/* ------------------------------ Utility ------------------------------ */
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

function esc(v) {
  return String(v ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}
function fmtBytes(n) {
  if (n == null || isNaN(Number(n))) return '—';
  let v = Number(n); const u = ['B', 'KB', 'MB', 'GB', 'TB']; let i = 0;
  while (v >= 1024 && i < u.length - 1) { v /= 1024; i++; }
  return (i === 0 ? v.toFixed(0) : v.toFixed(2)) + ' ' + u[i];
}
function fmtNum(n) { return (n == null || isNaN(Number(n))) ? '—' : Number(n).toLocaleString('it-IT'); }
function slug(s) {
  return String(s || '').toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, '')
    .replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '') || 'modello';
}
function truncate(s, n) { s = String(s ?? ''); return s.length > n ? s.slice(0, n - 1) + '…' : s; }
function fmtDate(ts) {
  if (!ts) return '';
  const d = new Date(ts * 1000);
  return d.toLocaleString('it-IT', { day: '2-digit', month: '2-digit', hour: '2-digit', minute: '2-digit' });
}
function icon(name, cls = '') { return `<svg class="icon ${cls}"><use href="#i-${name}"/></svg>`; }
function debounce(fn, ms = 120) { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; }

/* ------------------------------ Stato ------------------------------ */
const state = {
  config: null,
  status: null,
  models: [],
  modelsFilter: 'all',
  modelsSearch: '',
  jobs: {},          // id -> dettaglio job (con log)
  jobsOrder: [],     // id dal più recente
  datasets: [],
  hfLocal: [],
  exports: [],
  inspector: { id: null, detail: null, tab: 'overview', tensorFilter: '', tensorLimit: 120 },
  olModal: { modelId: null },
  chat: { modelId: '', backend: 'auto', messages: [], streaming: false, abort: null },
  create: { tab: 'hf', convertJobId: null, downloadJobId: null, hfInfo: null, builderResult: null },
  train: { mode: 'lora' },
  openLogs: {},
  pendingConvert: null,
  jobStatuses: {},
  wizard: null,   // inizializzato dopo DEFAULT_TINY_CORPUS (vedi sotto)
};

const SOURCE_LABEL = { 'lm-studio': 'LM Studio', ollama: 'Ollama', locale: 'Locale' };
const ROUTES = ['dashboard', 'wizard', 'models', 'chat', 'create', 'train', 'guide'];

const SAMPLE_DATASET = [
  { messages: [{ role: 'system', content: 'Sei un assistente utile che risponde in italiano.' }, { role: 'user', content: 'Che cos\'è il formato GGUF?' }, { role: 'assistant', content: 'GGUF è il formato di file usato da llama.cpp, Ollama e LM Studio per distribuire modelli linguistici: contiene i metadati, il tokenizer e i pesi del modello.' }] },
  { messages: [{ role: 'user', content: 'Come posso eseguire un modello sul mio computer?' }, { role: 'assistant', content: 'Puoi usare LM Studio oppure Ollama: entrambi eseguono file GGUF in locale, senza inviare i dati al cloud.' }] },
  { messages: [{ role: 'user', content: 'Spiegami in due frasi che cos\'è il fine-tuning LoRA.' }, { role: 'assistant', content: 'Il fine-tuning LoRA addestra pochi parametri aggiuntivi chiamati adapter, lasciando congelati i pesi del modello base. In questo modo si personalizza il modello con meno memoria e meno dati rispetto a un addestramento completo.' }] },
  { messages: [{ role: 'user', content: 'Scrivi un saluto in italiano.' }, { role: 'assistant', content: 'Ciao! Come posso aiutarti oggi?' }] },
  { messages: [{ role: 'user', content: 'Qual è la differenza tra un file F16 e uno Q4_0?' }, { role: 'assistant', content: 'Un file F16 usa 16 bit per parametro, mentre Q4_0 ne usa circa 4: Q4_0 occupa molto meno spazio ma introduce una perdita di precisione maggiore.' }] },
  { messages: [{ role: 'user', content: 'Cosa serve per convertire un modello Hugging Face in GGUF?' }, { role: 'assistant', content: 'Servono la cartella del modello con config.json, i pesi in formato safetensors e il file tokenizer.json. LMC converte tutto in un unico file GGUF.' }] },
  { messages: [{ role: 'user', content: 'Riassumi in tre punti perché i modelli locali sono utili.' }, { role: 'assistant', content: '1. Privacy: i dati restano sul tuo computer.\n2. Funzionano anche offline.\n3. Non ci sono costi di API per token.' }] },
  { messages: [{ role: 'user', content: 'Traduci in inglese: "Il gatto dorme sul divano".' }, { role: 'assistant', content: 'The cat sleeps on the sofa.' }] },
  { messages: [{ role: 'user', content: 'Quanto contesto ha un modello tipico?' }, { role: 'assistant', content: 'Dipende dal modello: molti modelli recenti supportano da 4.096 a 32.768 token di contesto o più. Il valore è indicato nei metadati GGUF come context_length.' }] },
  { messages: [{ role: 'user', content: 'Dammi un consiglio per creare un buon dataset di istruzioni.' }, { role: 'assistant', content: 'Usa esempi brevi e vari, con risposte corrette e coerenti nello stile. Meglio poche centinaia di esempi di qualità che migliaia di esempi rumore.' }] },
].map(x => JSON.stringify(x)).join('\n');

const DEFAULT_TINY_CORPUS = [
  'Ciao! Come posso aiutarti oggi? Sono un assistente virtuale e rispondo in italiano.',
  'Il formato GGUF è il formato di file usato da Ollama e LM Studio per eseguire modelli linguistici in locale.',
  'Per addestrare un modello servono dati di qualità e pazienza: il fine-tuning LoRA permette di personalizzare un modello con poche risorse.',
  'Un modello linguistico prevede la parola successiva in una frase, imparando dai testi che gli vengono forniti.',
  'Grazie per la domanda! Ecco una risposta semplice e chiara.',
].join('\n\n');

// stato iniziale del wizard (dopo DEFAULT_TINY_CORPUS, che usa)
state.wizard = defaultWizardState();

/* ------------------------------ Toast & modali ------------------------------ */
function toast(message, type = 'info', timeout = 4200) {
  const box = $('#toasts');
  const el = document.createElement('div');
  el.className = `toast toast-${type}`;
  el.innerHTML = `${icon(type === 'error' ? 'alert' : type === 'success' ? 'check' : 'spark')}<div>${esc(message)}</div>`;
  box.appendChild(el);
  setTimeout(() => { el.classList.add('leaving'); setTimeout(() => el.remove(), 220); }, timeout);
}
function openModal(id) { const el = document.getElementById(id); if (el) el.hidden = false; }
function closeModal(id) { const el = document.getElementById(id); if (el) el.hidden = true; }

/* ------------------------------ API ------------------------------ */
async function api(path, opts = {}) {
  const { method = 'GET', body, formData, signal } = opts;
  const init = { method, signal };
  if (formData) init.body = formData;
  else if (body !== undefined) { init.headers = { 'Content-Type': 'application/json' }; init.body = JSON.stringify(body); }
  let res;
  try { res = await fetch(path, init); }
  catch (e) { if (e.name === 'AbortError') throw e; throw new Error('Server non raggiungibile: ' + e.message); }
  const text = await res.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch { data = text; }
  if (!res.ok) {
    let msg = text || ('HTTP ' + res.status);
    if (data && typeof data === 'object') msg = data.detail || data.error || JSON.stringify(data);
    if (typeof msg !== 'string') msg = JSON.stringify(msg);
    throw new Error(msg);
  }
  return data;
}

/* ------------------------------ Markdown minimale ------------------------------ */
function mdToHtml(src) {
  const codeBlocks = [];
  let text = String(src ?? '').replace(/```[^\n`]*\n?([\s\S]*?)```/g, (m, code) => {
    codeBlocks.push(code.replace(/\n$/, ''));
    return `\u0000CB${codeBlocks.length - 1}\u0000`;
  });
  const lines = esc(text).split('\n');
  const out = []; let listType = null;
  const closeList = () => { if (listType) { out.push(`</${listType}>`); listType = null; } };
  const inline = (t) => t
    .replace(/`([^`]+)`/g, '<code>$1</code>')
    .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
    .replace(/(^|[^*])\*([^*\n]+)\*/g, '$1<em>$2</em>');
  for (const raw of lines) {
    const line = raw.replace(/\s+$/, '');
    if (!line.trim()) { closeList(); continue; }
    if (/^\u0000CB\d+\u0000$/.test(line.trim())) { closeList(); out.push(line.trim()); continue; }
    let m;
    if ((m = line.match(/^\s*[-*•]\s+(.+)$/))) {
      if (listType !== 'ul') { closeList(); out.push('<ul>'); listType = 'ul'; }
      out.push(`<li>${inline(m[1])}</li>`); continue;
    }
    if ((m = line.match(/^\s*\d+[.)]\s+(.+)$/))) {
      if (listType !== 'ol') { closeList(); out.push('<ol>'); listType = 'ol'; }
      out.push(`<li>${inline(m[1])}</li>`); continue;
    }
    if ((m = line.match(/^#{1,4}\s+(.+)$/))) { closeList(); out.push(`<h3>${inline(m[1])}</h3>`); continue; }
    closeList(); out.push(`<p>${inline(line)}</p>`);
  }
  closeList();
  return out.join('').replace(/\u0000CB(\d+)\u0000/g, (m, i) => `<pre><code>${esc(codeBlocks[Number(i)])}</code></pre>`);
}

/* ------------------------------ Badge ------------------------------ */
function sourceBadge(src) { return `<span class="badge badge-${esc(src)}">${SOURCE_LABEL[src] || esc(src)}</span>`; }
function quantBadge(q) {
  if (!q) return '<span class="muted">—</span>';
  const s = String(q);
  const cls = /^Q[234]|^IQ/i.test(s) ? 'badge-yellow' : /^Q[568]|^BF/i.test(s) ? 'badge-teal' : 'badge-purple';
  return `<span class="badge ${cls}">${esc(s)}</span>`;
}
function statusBadge(st) {
  const map = { queued: ['badge-blue', 'In coda'], running: ['badge-purple', 'In esecuzione'], completed: ['badge-green', 'Completato'], failed: ['badge-red', 'Errore'], cancelled: ['badge-neutral', 'Annullato'] };
  const [cls, label] = map[st] || ['badge-neutral', st];
  return `<span class="badge ${cls}">${label}</span>`;
}

/* ------------------------------ Config & stato ------------------------------ */
async function ensureConfig(force = false) {
  if (state.config && !force) return state.config;
  try { state.config = await api('/api/config'); } catch (e) { toast('Impossibile leggere la configurazione: ' + e.message, 'error'); }
  return state.config;
}
async function ensureModels(force = false) {
  if (state.models.length && !force) return state.models;
  try {
    const r = await api('/api/models' + (force ? '?refresh=1' : ''));
    state.models = r.models || [];
    const el = $('#nav-models-count'); if (el) el.textContent = r.count || '';
  } catch (e) { toast('Impossibile caricare i modelli: ' + e.message, 'error'); }
  return state.models;
}
async function loadStatus(quiet = false) {
  try { state.status = await api('/api/status'); } catch (e) { if (!quiet) console.warn(e); return; }
  renderSideStatus();
  if (currentRoute() === 'dashboard') renderDashStatus();
  updateJobsDot();
}
function renderSideStatus() {
  if (!state.status) return;
  const b = state.status.backends;
  const set = (id, on, text) => {
    const el = document.getElementById(id); if (!el) return;
    el.classList.toggle('on', !!on);
    el.querySelector('.dot').className = 'dot ' + (on ? 'dot-on' : 'dot-off');
    el.querySelector('em').textContent = text;
  };
  set('ss-lmstudio', b.lmstudio.server, b.lmstudio.server ? 'attivo' : (b.lmstudio.cli ? 'spento' : 'assente'));
  set('ss-ollama', b.ollama.server, b.ollama.server ? 'attivo' : (b.ollama.cli ? 'spento' : 'assente'));
  const nm = $('#nav-models-count'); if (nm && state.status.models) nm.textContent = state.status.models.count || '';
}
function updateJobsDot() {
  const active = Object.values(state.jobs).some(j => j.status === 'running' || j.status === 'queued');
  const dot = $('#nav-jobs-dot'); if (dot) dot.hidden = !active;
}
function currentRoute() {
  const h = location.hash.replace(/^#\/?/, '').split('?')[0];
  return ROUTES.includes(h) ? h : 'dashboard';
}
function navigate(route) { if (location.hash === '#/' + route) renderRoute(); else location.hash = '#/' + route; }

/* ==========================================================================
   DASHBOARD
   ========================================================================== */
async function loadDashboard() {
  await ensureConfig();
  try { const r = await api('/api/models'); state.models = r.models || []; $('#nav-models-count').textContent = r.count || ''; } catch (e) { console.warn(e); }
  await loadStatus();
  renderDashStatus(); renderDashRecent(); renderDashEnv(); renderDashGpu();
}
function renderDashStatus() {
  const box = $('#dash-status-cards'); if (!box || !state.status) return;
  const b = state.status.backends; const s = state.status;
  const cfg = state.config || {}; const deps = cfg.deps || {};
  const lmDown = !b.lmstudio.server;
  box.innerHTML = `
    <div class="card stat-card">
      <div class="stat-top"><div class="stat-name"><span class="dot ${b.lmstudio.server ? 'dot-on' : 'dot-off'}"></span>LM Studio</div><span class="badge ${b.lmstudio.server ? 'badge-green' : 'badge-neutral'}">${b.lmstudio.server ? 'server attivo' : 'server spento'}</span></div>
      <div class="stat-value">${b.lmstudio.loaded_models.length} <span class="muted" style="font-size:13px;font-weight:600">modelli caricati</span></div>
      <div class="stat-desc">${esc(b.lmstudio.host)}<br>CLI <code>lms</code>: ${b.lmstudio.cli ? 'trovata' : 'non trovata'} · ${s.models.by_source['lm-studio'] || 0} modelli su disco</div>
      <div class="stat-foot">${lmDown ? `<button class="btn btn-primary btn-sm" data-action="lmstudio-start">${icon('play')}Avvia server</button>` : ''}<a class="btn btn-ghost btn-sm" href="#/chat">${icon('chat')}Chat</a></div>
    </div>
    <div class="card stat-card">
      <div class="stat-top"><div class="stat-name"><span class="dot ${b.ollama.server ? 'dot-on' : 'dot-off'}"></span>Ollama</div><span class="badge ${b.ollama.server ? 'badge-green' : 'badge-neutral'}">${b.ollama.server ? 'server attivo' : 'server spento'}</span></div>
      <div class="stat-value">${s.models.by_source.ollama || 0} <span class="muted" style="font-size:13px;font-weight:600">modelli</span></div>
      <div class="stat-desc">${esc(b.ollama.host)}<br>CLI <code>ollama</code>: ${b.ollama.cli ? 'trovata' : 'non trovata'}</div>
      <div class="stat-foot">${b.ollama.cli ? '' : `<a class="link" href="#/guide">Come installare Ollama ${icon('arrow')}</a>`}<a class="btn btn-ghost btn-sm" href="#/create">${icon('wand')}Registra un GGUF</a></div>
    </div>
    <div class="card stat-card">
      <div class="stat-top"><div class="stat-name"><span class="dot ${b.llama_cpp.available ? 'dot-on' : 'dot-off'}"></span>Motore integrato</div><span class="badge ${b.llama_cpp.available ? 'badge-green' : 'badge-neutral'}">${b.llama_cpp.available ? 'disponibile' : 'opzionale'}</span></div>
      <div class="stat-value" style="font-size:18px">${b.llama_cpp.available ? 'llama-cpp-python ' + esc(deps.llama_cpp || '') : 'Non installato'}</div>
      <div class="stat-desc">Permette di interrogare direttamente i GGUF locali senza LM Studio o Ollama.<br><code>pip install llama-cpp-python</code></div>
      <div class="stat-foot"><span class="badge badge-purple">GGUF · F16 · Q8_0 · Q4_0</span></div>
    </div>
    <div class="card stat-card">
      <div class="stat-top"><div class="stat-name"><span class="dot dot-on" style="background:var(--accent);box-shadow:0 0 0 4px var(--accent-soft)"></span>Libreria LMC</div><span class="badge badge-purple">${s.models.count} modelli</span></div>
      <div class="stat-value">${s.models.chat_ready} <span class="muted" style="font-size:13px;font-weight:600">pronti per la chat</span></div>
      <div class="stat-desc">${s.models.by_source['lm-studio'] || 0} LM Studio · ${s.models.by_source.ollama || 0} Ollama · ${s.models.by_source.locale || 0} locali<br>${s.exports_count} esportati da LMC · ${s.jobs.active} job attivi</div>
      <div class="stat-foot"><a class="btn btn-ghost btn-sm" href="#/models">${icon('cube')}Tutti i modelli</a></div>
    </div>`;
}
function renderDashRecent() {
  const box = $('#dash-recent'); if (!box) return;
  const models = state.models.slice(0, 7);
  if (!models.length) {
    box.innerHTML = `<div class="empty-inline">Nessun modello trovato. <a class="link" href="#/create">Crea il tuo primo GGUF ${icon('arrow')}</a></div>`;
    return;
  }
  box.innerHTML = models.map(m => `
    <button class="model-mini" data-action="inspect-model" data-id="${esc(m.id)}" title="Ispeziona ${esc(m.name)}">
      ${sourceBadge(m.source)}
      <span class="model-mini-name">${esc(m.display_name || m.name)}</span>
      <span class="model-mini-meta">${m.quantization ? quantBadge(m.quantization) : ''}<span>${esc(m.params || '')}</span><span>${esc(m.size_human || '')}</span></span>
    </button>`).join('');
}
function renderDashEnv() {
  const box = $('#dash-env'); if (!box || !state.config) return;
  const d = state.config.deps || {}; const sys = state.config.system || {};
  const rows = [
    ['Python', sys.python || '—'], ['Sistema', [sys.os || (sys.platform || '').split(' ')[0], sys.machine].filter(Boolean).join(' · ')],
    ['PyTorch', d.torch || 'assente'], ['Transformers', d.transformers || 'assente'],
    ['PEFT (LoRA)', d.peft || 'assente'], ['Tokenizer', d.tokenizers || 'assente'],
    ['Hugging Face Hub', d.huggingface_hub || 'assente'], ['llama-cpp-python', d.llama_cpp || 'assente'],
  ];
  box.innerHTML = rows.map(([k, v]) => `<div class="env-item"><span>${esc(k)}</span><b>${esc(v)}</b></div>`).join('');
  const disk = $('#dash-disk'); if (disk) disk.textContent = `Disco: ${sys.disk_free_human || '—'} liberi su ${sys.disk_total_human || '—'}`;
}
function renderDashGpu() {
  const box = $('#dash-gpu'); if (!box) return;
  const cfg = state.config || {}; const hw = cfg.hardware;
  if (!hw) { box.innerHTML = '<div class="empty-inline">Informazioni sull\'accelerazione GPU non disponibili.</div>'; return; }
  const t = hw.torch || {}; const l = hw.llama_cpp || {}; const tr = hw.training || {};
  const d = hw.drivers || {}; const mps = hw.mps || {};
  const devices = hw.devices || [];
  const vendorLabel = { nvidia: 'NVIDIA', amd: 'AMD', apple: 'Apple', other: 'GPU' };
  const backendLabel = { cuda: 'CUDA (NVIDIA)', rocm: 'ROCm/HIP (AMD)', mps: 'Metal / MPS (Apple)', cpu: 'Solo CPU' };
  const badge = (ok, text) => `<span class="badge ${ok ? 'badge-green' : 'badge-neutral'}">${esc(text)}</span>`;

  let torchState = 'non installato';
  if (t.installed) {
    const build = t.hip ? `ROCm/HIP ${t.hip}` : (t.cuda ? `CUDA ${t.cuda}` : 'solo CPU');
    torchState = `PyTorch ${t.version || ''} · ${build}`;
  }
  let devHtml = '';
  if (devices.length) {
    devHtml = devices.map(dev => {
      const mem = dev.memory_total ? ` · ${fmtBytes(dev.memory_total)} VRAM` : '';
      const vend = vendorLabel[dev.vendor] || dev.vendor || 'GPU';
      const back = dev.backend === 'rocm' ? 'ROCm' : 'CUDA';
      return `<div class="env-item"><span>GPU ${esc(dev.index)} · ${esc(vend)} ${esc(back)}</span><b>${esc(dev.name || '')}${esc(mem)}</b></div>`;
    }).join('');
  } else {
    const cliGpus = d.nvidia_smi_gpus || [];
    if (cliGpus.length) {
      devHtml = cliGpus.map(g => {
        const mem = g.memory_total ? ` · ${fmtBytes(g.memory_total)} VRAM` : '';
        return `<div class="env-item"><span>GPU NVIDIA (driver${g.driver ? ' ' + esc(g.driver) : ''})</span><b>${esc(g.name || '')}${esc(mem)} · non usata da PyTorch</b></div>`;
      }).join('');
    } else if (mps.available) {
      devHtml = `<div class="env-item"><span>Apple Silicon (MPS)</span><b>${mps.enabled ? 'attivo' : 'disponibile · disattivato di default (LMC_ALLOW_MPS=1)'}</b></div>`;
    } else if (d.amd_smi || d.rocm_smi || d.rocminfo || d.amd_kfd) {
      devHtml = `<div class="env-item"><span>GPU AMD (driver ROCm)</span><b>rilevata ma non usata da PyTorch</b></div>`;
    } else {
      devHtml = '<div class="empty-inline">Nessuna GPU NVIDIA/AMD rilevata: LMC usa la CPU.</div>';
    }
  }
  const autoLabel = tr.label || tr.device || 'cpu';
  let backendText = backendLabel[hw.backend] || hw.backend || 'cpu';
  if (hw.backend === 'mps' && !mps.enabled) backendText += ' · disattivato di default';
  let llamaState = 'non installato';
  if (l.available) llamaState = `${l.gpu_offload ? 'offload GPU attivo' : 'solo CPU'} · n_gpu_layers ${l.n_gpu_layers_default}`;
  const hints = (hw.hints || []).map(h => `<div class="hint" style="margin-top:6px">${esc(h)}</div>`).join('');
  box.innerHTML = `
    <div class="env-grid">
      <div class="env-item"><span>PyTorch</span><b>${esc(torchState)}</b></div>
      <div class="env-item"><span>Addestramento (auto)</span><b>${esc(autoLabel)}</b></div>
      <div class="env-item"><span>Backend GPU</span><b>${esc(backendText)}</b></div>
      <div class="env-item"><span>llama-cpp-python</span><b>${esc(llamaState)}</b></div>
    </div>
    <div class="env-grid" style="margin-top:8px;grid-template-columns:1fr">${devHtml}</div>
    <div class="hint" style="margin-top:10px">${badge(!!(t.cuda_available && t.device_count), (t.cuda_available && t.device_count) ? 'Accelerazione GPU pronta per il training' : 'Training su CPU')} ${l.available ? badge(!!l.gpu_offload, l.gpu_offload ? 'llama.cpp con GPU' : 'llama.cpp su CPU') : ''}</div>
    ${tr.note ? `<div class="banner banner-info" style="margin-top:10px">${icon('alert')}<span>${esc(tr.note)}</span></div>` : ''}
    ${hints}`;
}

/* ==========================================================================
   MODELLI + ISPETTORE
   ========================================================================== */
async function loadModels(force = false) {
  try {
    const r = await api('/api/models' + (force ? '?refresh=1' : ''));
    state.models = r.models || [];
    const el = $('#nav-models-count'); if (el) el.textContent = r.count || '';
  } catch (e) { toast('Impossibile caricare i modelli: ' + e.message, 'error'); }
  renderModelsTable();
}
function renderModelsTable() {
  const tbody = $('#models-tbody'); if (!tbody) return;
  const q = state.modelsSearch.trim().toLowerCase();
  const f = state.modelsFilter;
  const list = state.models.filter(m => {
    if (f !== 'all' && m.source !== f) return false;
    if (!q) return true;
    return [m.name, m.display_name, m.architecture, m.quantization, m.params, m.source_label].some(x => String(x || '').toLowerCase().includes(q));
  });
  $('#models-count').textContent = `${list.length} di ${state.models.length} modelli`;
  const table = $('#models-table'); const wrap = table ? table.closest('.table-wrap') : null;
  if (wrap) wrap.style.display = list.length ? '' : 'none';
  $('#models-empty').hidden = list.length > 0;
  tbody.innerHTML = list.map(m => `
    <tr>
      <td>
        <div class="name-cell"><b>${esc(m.display_name || m.name)}</b><span title="${esc(m.path || m.key || '')}">${esc(m.path || m.key || m.id)}</span></div>
        ${m.error ? `<div class="row-error" title="${esc(m.error)}">${esc(truncate(m.error, 80))}</div>` : ''}
        ${(m.notes || []).length ? `<div class="row-error" style="color:var(--yellow)">${esc(m.notes[0])}</div>` : ''}
      </td>
      <td>${sourceBadge(m.source)}</td>
      <td>${esc(m.architecture || '—')}</td>
      <td>${quantBadge(m.quantization)}</td>
      <td>${esc(m.params || '—')}</td>
      <td>${esc(m.size_human || '—')}</td>
      <td>${m.context_length ? fmtNum(m.context_length) : '—'}</td>
      <td>${m.embedding ? '<span class="badge badge-neutral">embedding</span>' : (m.chat ? '<span class="badge badge-green">sì</span>' : '<span class="badge badge-yellow">no</span>')}</td>
      <td>
        <div class="actions">
          <button class="btn btn-ghost btn-sm" data-action="inspect-model" data-id="${esc(m.id)}" title="Ispeziona">${icon('eye')}</button>
          ${m.chat ? `<button class="btn btn-ghost btn-sm" data-action="chat-model" data-id="${esc(m.id)}" title="Chat">${icon('chat')}</button>` : ''}
          ${m.managed ? `<button class="btn btn-ghost btn-sm btn-danger-ghost" data-action="delete-model" data-id="${esc(m.id)}" title="Elimina export">${icon('trash')}</button>` : ''}
        </div>
      </td>
    </tr>`).join('');
}

function formatMetaValue(v) {
  if (v === null || v === undefined) return '—';
  if (Array.isArray(v)) return esc(truncate(JSON.stringify(v), 180));
  if (typeof v === 'object') {
    if (v.__array__) return esc(`[array di ${v.count} elementi] ` + truncate(JSON.stringify(v.preview), 120));
    return esc(truncate(JSON.stringify(v), 180));
  }
  const s = String(v);
  return esc(truncate(s, 300));
}

async function openInspector(id, tab = 'overview') {
  state.inspector = { id, detail: null, tab, tensorFilter: '', tensorLimit: 120 };
  openModal('inspector-modal');
  $('#inspector-title').textContent = 'Caricamento…';
  $('#inspector-sub').textContent = id;
  $('#inspector-body').innerHTML = '<div class="empty-inline">Lettura del file GGUF (memory-mapped)…</div>';
  $('#inspector-footer').innerHTML = '';
  $$('#inspector-tabs .tab').forEach(t => t.classList.toggle('active', t.dataset.itab === tab));
  try {
    state.inspector.detail = await api('/api/model/detail?id=' + encodeURIComponent(id));
  } catch (e) {
    $('#inspector-title').textContent = 'Errore';
    $('#inspector-body').innerHTML = `<div class="banner banner-error">${icon('alert')}<span>${esc(e.message)}</span></div>`;
    return;
  }
  renderInspector();
}

function renderInspector() {
  const { detail, tab } = state.inspector;
  if (!detail) return;
  const m = detail.model; const g = detail.gguf;
  $('#inspector-title').textContent = m.display_name || m.name;
  $('#inspector-sub').textContent = m.path || m.id;
  $$('#inspector-tabs .tab').forEach(t => t.classList.toggle('active', t.dataset.itab === tab));

  let body = '';
  if (!g) {
    body = `<div class="banner banner-warn">${icon('alert')}<span>${esc(detail.error || 'Metadati GGUF non disponibili per questo modello.')}</span></div>`;
  } else if (tab === 'overview') {
    const gen = g.general; const ar = g.architecture; const f = g.file; const tk = g.tokenizer;
    body = `
      <div class="info-grid">
        <div class="stat"><span class="stat-label">Architettura</span><span class="stat-value">${esc(gen.architecture || '—')}</span></div>
        <div class="stat"><span class="stat-label">Quantizzazione</span><span class="stat-value">${esc(gen.quantization || '—')}</span></div>
        <div class="stat"><span class="stat-label">Parametri</span><span class="stat-value">${esc(gen.parameter_label || '—')} <span class="muted small">(${fmtNum(gen.parameter_count)})</span></span></div>
        <div class="stat"><span class="stat-label">Dimensione file</span><span class="stat-value">${esc(f.size_human)}</span></div>
        <div class="stat"><span class="stat-label">Context length</span><span class="stat-value">${ar.context_length ? fmtNum(ar.context_length) : '—'}</span></div>
        <div class="stat"><span class="stat-label">Layer</span><span class="stat-value">${ar.block_count || '—'}</span></div>
        <div class="stat"><span class="stat-label">Embedding</span><span class="stat-value">${ar.embedding_length || '—'}</span></div>
        <div class="stat"><span class="stat-label">Head / KV</span><span class="stat-value">${ar.head_count || '—'} / ${ar.head_count_kv || '—'}</span></div>
        <div class="stat"><span class="stat-label">Dimensione testa</span><span class="stat-value">${ar.head_dim || '—'}</span></div>
        <div class="stat"><span class="stat-label">FFN length</span><span class="stat-value">${ar.feed_forward_length || '—'}</span></div>
        <div class="stat"><span class="stat-label">Vocabolario</span><span class="stat-value">${ar.vocab_size ? fmtNum(ar.vocab_size) : '—'}</span></div>
        <div class="stat"><span class="stat-label">GGUF / tensori</span><span class="stat-value">v${f.gguf_version} · ${fmtNum(f.tensor_count)}</span></div>
      </div>
      <div class="section-head" style="margin:18px 0 8px"><h2 style="font-size:15px">Tokenizer</h2></div>
      <div class="info-grid">
        <div class="stat"><span class="stat-label">Modello tokenizer</span><span class="stat-value">${esc(tk.model || '—')}</span></div>
        <div class="stat"><span class="stat-label">Token</span><span class="stat-value">${fmtNum(tk.token_count)}</span></div>
        <div class="stat"><span class="stat-label">Merge BPE</span><span class="stat-value">${fmtNum(tk.merge_count)}</span></div>
        <div class="stat"><span class="stat-label">BOS / EOS</span><span class="stat-value mono">${tk.bos_token_id ?? '—'} ${tk.bos_token ? '(' + esc(tk.bos_token) + ')' : ''} / ${tk.eos_token_id ?? '—'} ${tk.eos_token ? '(' + esc(tk.eos_token) + ')' : ''}</span></div>
        <div class="stat"><span class="stat-label">Chat template</span><span class="stat-value">${tk.has_chat_template ? '<span class="badge badge-green">presente</span>' : '<span class="badge badge-yellow">assente</span>'}</span></div>
        <div class="stat"><span class="stat-label">Nome / tipo file</span><span class="stat-value" style="font-size:12.5px">${esc(gen.name || '—')}${gen.file_type_label ? ' · ' + esc(gen.file_type_label) : ''}</span></div>
      </div>
      ${tk.chat_template ? `<div class="sub-title" style="margin-top:16px">Chat template</div><div class="template-box">${esc(tk.chat_template)}</div>` : ''}
      ${gen.description ? `<div class="sub-title" style="margin-top:16px">Descrizione</div><div class="template-box">${esc(gen.description)}</div>` : ''}`;
  } else if (tab === 'hyper') {
    const keys = Object.keys(g.hyperparams || {});
    body = keys.length ? `<table class="kv-table"><tbody>${keys.sort().map(k => `<tr><td>${esc(k)}</td><td>${formatMetaValue(g.hyperparams[k])}</td></tr>`).join('')}</tbody></table>`
      : '<div class="empty-inline">Nessun iperparametro con prefisso dell\'architettura.</div>';
  } else if (tab === 'tokenizer') {
    const tk = g.tokenizer;
    body = `
      <div class="info-grid">
        <div class="stat"><span class="stat-label">Modello</span><span class="stat-value">${esc(tk.model || '—')}</span></div>
        <div class="stat"><span class="stat-label">Token totali</span><span class="stat-value">${fmtNum(tk.token_count)}</span></div>
        <div class="stat"><span class="stat-label">Merge</span><span class="stat-value">${fmtNum(tk.merge_count)}</span></div>
        <div class="stat"><span class="stat-label">Punteggi (SPM)</span><span class="stat-value">${fmtNum(tk.score_count)}</span></div>
        <div class="stat"><span class="stat-label">BOS</span><span class="stat-value mono">${tk.bos_token_id ?? '—'} ${tk.bos_token ? esc(tk.bos_token) : ''}</span></div>
        <div class="stat"><span class="stat-label">EOS</span><span class="stat-value mono">${tk.eos_token_id ?? '—'} ${tk.eos_token ? esc(tk.eos_token) : ''}</span></div>
        <div class="stat"><span class="stat-label">UNK</span><span class="stat-value mono">${tk.unknown_token_id ?? '—'} ${tk.unknown_token ? esc(tk.unknown_token) : ''}</span></div>
        <div class="stat"><span class="stat-label">PAD</span><span class="stat-value mono">${tk.padding_token_id ?? '—'} ${tk.padding_token ? esc(tk.padding_token) : ''}</span></div>
        <div class="stat"><span class="stat-label">add_bos / add_eos</span><span class="stat-value mono">${tk.add_bos_token ?? '—'} / ${tk.add_eos_token ?? '—'}</span></div>
      </div>
      <div class="sub-title" style="margin-top:16px">Tipi di token</div>
      <div class="chips">${Object.entries(tk.token_types || {}).map(([k, v]) => `<span class="badge badge-neutral">${esc(k)}: ${fmtNum(v)}</span>`).join('') || '<span class="muted small">n/d</span>'}</div>
      <div class="sub-title" style="margin-top:16px">Primi token del vocabolario</div>
      <div class="chips">${(tk.tokens_preview || []).map(t => `<span class="badge badge-purple mono">${esc(t === '\n' ? '\\n' : t)}</span>`).join('')}</div>
      <div class="sub-title" style="margin-top:16px">Chat template</div>
      ${tk.chat_template ? `<div class="template-box">${esc(tk.chat_template)}</div>` : '<div class="empty-inline">Nessun chat template incorporato nel GGUF.</div>'}`;
  } else if (tab === 'tensors') {
    const all = g.tensors || [];
    const f = state.inspector.tensorFilter.trim().toLowerCase();
    const filtered = f ? all.filter(t => t.name.toLowerCase().includes(f)) : all;
    const shown = filtered.slice(0, state.inspector.tensorLimit);
    body = `
      <div class="tensor-toolbar">
        <div class="search-box">${icon('eye')}<input id="tensor-search" type="search" placeholder="Filtra per nome tensore…" value="${esc(state.inspector.tensorFilter)}"></div>
        <span class="muted small" id="tensor-shown">${shown.length} di ${filtered.length} tensori (${all.length} totali)</span>
      </div>
      <div class="table-wrap">
        <table class="table compact-table">
          <thead><tr><th>#</th><th>Nome</th><th>Dim (ne)</th><th>Tipo</th><th>Elementi</th><th>Byte</th><th></th></tr></thead>
          <tbody id="tensor-rows">${tensorRowsHtml(shown)}</tbody>
        </table>
      </div>
      ${filtered.length > shown.length ? `<div class="center" style="margin-top:12px"><button class="btn btn-ghost btn-sm" data-action="tensor-more">Mostra altri ${Math.min(200, filtered.length - shown.length)} tensori</button></div>` : ''}`;
  } else if (tab === 'metadata') {
    const md = g.metadata || [];
    body = `<table class="kv-table"><tbody>${md.map(x => `<tr><td>${esc(x.key)}<br><span class="badge badge-neutral" style="margin-top:3px">${esc(x.type)}</span></td><td>${formatMetaValue(x.value)}</td></tr>`).join('')}</tbody></table>`;
  } else if (tab === 'export') {
    body = `
      <div class="banner banner-info">${icon('spark')}<span>Usa questo modello in <b>LM Studio</b> (import tramite CLI <code>lms</code>) oppure in <b>Ollama</b> (Modelfile + <code>ollama create</code>).</span></div>
      <div class="info-grid">
        <div class="stat"><span class="stat-label">Origine</span><span class="stat-value">${SOURCE_LABEL[m.source] || m.source}</span></div>
        <div class="stat"><span class="stat-label">File</span><span class="stat-value mono" style="font-size:12px">${esc(m.path || '—')}</span></div>
        <div class="stat"><span class="stat-label">Gestito da LMC</span><span class="stat-value">${m.managed ? 'sì' : 'no'}</span></div>
        <div class="stat"><span class="stat-label">Formato</span><span class="stat-value">GGUF ${esc(g.general.architecture || '')}</span></div>
      </div>
      <p class="muted small" style="margin-top:14px">${m.managed ? 'Il Modelfile e i metadati di esportazione possono essere salvati accanto al GGUF.' : 'Il Modelfile viene salvato nella cartella ~/.lmc/modelfiles. Per salvare i sidecar accanto al GGUF è necessario che il file sia nella cartella export di LMC.'}</p>`;
  }
  $('#inspector-body').innerHTML = body;

  const hasFile = !!m.path;
  $('#inspector-footer').innerHTML = `
    ${m.chat ? `<button class="btn btn-primary" data-action="chat-model" data-id="${esc(m.id)}">${icon('chat')}Chat</button>` : ''}
    ${hasFile ? `<button class="btn btn-ghost" data-action="import-lmstudio" data-id="${esc(m.id)}">${icon('download')}Importa in LM Studio</button>` : ''}
    ${hasFile ? `<button class="btn btn-ghost" data-action="open-ollama" data-id="${esc(m.id)}">${icon('terminal')}Modelfile / Ollama</button>` : ''}
    ${m.managed ? `<button class="btn btn-ghost btn-danger-ghost" data-action="delete-model" data-id="${esc(m.id)}">${icon('trash')}Elimina export</button>` : ''}`;
}

function tensorRowsHtml(list) {
  return list.map(t => `
    <tr>
      <td class="muted mono">${t.index}</td>
      <td class="mono" style="font-size:12px;word-break:break-all">${esc(t.name)}</td>
      <td class="mono" style="font-size:12px">[${t.dims.join(', ')}]</td>
      <td>${quantBadge(t.type)}</td>
      <td class="mono">${fmtNum(t.n_elements)}</td>
      <td class="mono">${fmtBytes(t.n_bytes)}</td>
      <td>${t.readable ? `<button class="btn btn-ghost btn-sm" data-action="tensor-preview" data-index="${t.index}">${icon('eye')}Anteprima</button>` : '<span class="muted small">solo lettura</span>'}</td>
    </tr>`).join('');
}

function updateTensorRows() {
  const g = state.inspector.detail && state.inspector.detail.gguf; if (!g) return;
  const all = g.tensors || [];
  const f = state.inspector.tensorFilter.trim().toLowerCase();
  const filtered = f ? all.filter(t => t.name.toLowerCase().includes(f)) : all;
  const shown = filtered.slice(0, state.inspector.tensorLimit);
  const rows = $('#tensor-rows'); if (rows) rows.innerHTML = tensorRowsHtml(shown);
  const count = $('#tensor-shown'); if (count) count.textContent = `${shown.length} di ${filtered.length} tensori (${all.length} totali)`;
}

async function openTensorPreview(index) {
  const id = state.inspector.id;
  const t = (state.inspector.detail && state.inspector.detail.gguf && state.inspector.detail.gguf.tensors || [])[index];
  $('#tensor-title').textContent = t ? t.name : 'Anteprima tensore';
  $('#tensor-sub').textContent = `${id} · indice ${index}`;
  $('#tensor-body').innerHTML = '<div class="empty-inline">Lettura e dequantizzazione del tensore…</div>';
  openModal('tensor-modal');
  try {
    const r = await api(`/api/model/tensor?id=${encodeURIComponent(id)}&index=${index}`);
    const st = r.stats || {};
    $('#tensor-body').innerHTML = `
      <div class="info-grid">
        <div class="stat"><span class="stat-label">Tipo</span><span class="stat-value">${esc(r.type)}</span></div>
        <div class="stat"><span class="stat-label">Forma (NumPy)</span><span class="stat-value mono">(${r.shape.join(', ')})</span></div>
        <div class="stat"><span class="stat-label">Dim GGUF (ne)</span><span class="stat-value mono">[${r.dims.join(', ')}]</span></div>
        <div class="stat"><span class="stat-label">Elementi</span><span class="stat-value">${fmtNum(r.n_elements)}</span></div>
        <div class="stat"><span class="stat-label">Byte</span><span class="stat-value">${fmtBytes(r.n_bytes)}</span></div>
        <div class="stat"><span class="stat-label">Media</span><span class="stat-value mono">${st.mean}</span></div>
        <div class="stat"><span class="stat-label">Dev. std</span><span class="stat-value mono">${st.std}</span></div>
        <div class="stat"><span class="stat-label">Min / Max</span><span class="stat-value mono">${st.min} / ${st.max}</span></div>
        <div class="stat"><span class="stat-label">Media assoluta</span><span class="stat-value mono">${st.abs_mean}</span></div>
        <div class="stat"><span class="stat-label">Valori nulli</span><span class="stat-value mono">${st.zeros_pct}%</span></div>
      </div>
      <div class="sub-title" style="margin-top:16px">Primi 16 valori</div>
      <div class="chips">${(r.sample || []).map(v => `<span class="badge badge-neutral mono">${esc(v)}</span>`).join('')}</div>
      ${r.matrix_preview ? `<div class="sub-title" style="margin-top:16px">Prima riga (prime ${(r.matrix_preview.first_row || []).length} di ${r.matrix_preview.cols} colonne)</div><div class="template-box">${esc((r.matrix_preview.first_row || []).join('  '))}</div>` : ''}`;
  } catch (e) {
    $('#tensor-body').innerHTML = `<div class="banner banner-error">${icon('alert')}<span>${esc(e.message)}</span></div>`;
  }
}

async function deleteModel(id) {
  const m = state.models.find(x => x.id === id);
  if (!confirm(`Eliminare definitivamente il file GGUF esportato «${m ? (m.display_name || m.name) : id}»?`)) return;
  try {
    await api('/api/model?id=' + encodeURIComponent(id), { method: 'DELETE' });
    toast('Export eliminato', 'success');
    closeModal('inspector-modal');
    await loadModels(true); await loadStatus(true); loadExports();
  } catch (e) { toast(e.message, 'error'); }
}

/* ==========================================================================
   CHAT
   ========================================================================== */
async function initChatPage() {
  await ensureModels();
  await loadStatus(true);
  const sel = $('#chat-model');
  const chatModels = state.models.filter(m => m.chat && !m.embedding);
  const groups = [['lm-studio', 'LM Studio'], ['ollama', 'Ollama'], ['locale', 'Locali LMC']];
  let html = '';
  for (const [src, label] of groups) {
    const list = chatModels.filter(m => m.source === src);
    if (list.length) html += `<optgroup label="${label}">${list.map(m => `<option value="${esc(m.id)}">${esc(m.display_name || m.name)}${m.params ? ' · ' + esc(m.params) : ''}</option>`).join('')}</optgroup>`;
  }
  if (!chatModels.length) html = '<option value="">Nessun modello disponibile</option>';
  sel.innerHTML = html;
  if (state.chat.modelId && chatModels.some(m => m.id === state.chat.modelId)) sel.value = state.chat.modelId;
  else { state.chat.modelId = chatModels.length ? chatModels[0].id : ''; sel.value = state.chat.modelId; }
  $('#chat-backend').value = state.chat.backend;
  renderChatModelInfo();
  renderChatBanner();
  renderChatBackendHint();
  renderChatMessages(true);
  updateChatControls();
}
function chatModel() { return state.models.find(m => m.id === state.chat.modelId) || null; }
function renderChatModelInfo() {
  const m = chatModel(); const el = $('#chat-model-info');
  if (!m) { el.textContent = 'Nessun modello selezionato.'; return; }
  el.innerHTML = `${sourceBadge(m.source)} ${esc(m.architecture || '—')} · ${esc(m.quantization || '—')} · ${esc(m.params || '—')}${m.context_length ? ' · ctx ' + fmtNum(m.context_length) : ''}${m.has_chat_template === false ? ' · <span style="color:var(--yellow)">senza chat template</span>' : ''}`;
}
function renderChatBackendHint() {
  const el = $('#chat-backend-hint'); const b = (state.status && state.status.backends) || null;
  const cfg = state.config || {};
  const mode = $('#chat-backend').value;
  if (mode === 'auto') el.textContent = 'Sceglie il backend in base all\'origine del modello.';
  else if (mode === 'lmstudio') el.textContent = `API OpenAI su ${b ? b.lmstudio.host : 'http://127.0.0.1:1234'}`;
  else if (mode === 'ollama') el.textContent = `API Ollama su ${b ? b.ollama.host : 'http://127.0.0.1:11434'}`;
  else if (mode === 'llama_cpp') {
    const l = (cfg.hardware && cfg.hardware.llama_cpp) || {};
    let txt = (cfg.capabilities && cfg.capabilities.llama_cpp) ? 'Inferenza GGUF diretta con llama-cpp-python.' : 'llama-cpp-python non installato: pip install llama-cpp-python';
    if (l.available) txt += l.gpu_offload ? ' Accelerazione GPU attiva (offload automatico dei layer).' : ' Build senza supporto GPU: inferenza su CPU.';
    el.textContent = txt;
  }
}
function renderChatBanner() {
  const el = $('#chat-banner'); if (!el) return;
  const m = chatModel(); const b = (state.status && state.status.backends) || null; const cfg = state.config || {};
  const backend = $('#chat-backend') ? $('#chat-backend').value : 'auto';
  const hints = [];
  const lmSelected = backend === 'lmstudio' || (backend === 'auto' && m && m.source === 'lm-studio');
  const olSelected = backend === 'ollama' || (backend === 'auto' && m && m.source === 'ollama');
  if (b && lmSelected && !b.lmstudio.server) {
    hints.push(`<div class="banner banner-warn">${icon('alert')}<span>Il server di LM Studio non è attivo su <code>${esc(b.lmstudio.host)}</code>. Avvialo per poter chattare con questo modello.</span><div class="banner-actions"><button class="btn btn-primary btn-sm" data-action="lmstudio-start">${icon('play')}Avvia server LM Studio</button></div></div>`);
  }
  if (b && olSelected && !b.ollama.server) {
    hints.push(`<div class="banner banner-warn">${icon('alert')}<span>Ollama non è raggiungibile su <code>${esc(b.ollama.host)}</code>. Avvia Ollama (${b.ollama.cli ? 'applicazione o comando <code>ollama serve</code>' : 'installa da ollama.com'}) e riprova.</span></div>`);
  }
  if (backend === 'auto' && m && m.source === 'locale' && !(cfg.capabilities && cfg.capabilities.llama_cpp)) {
    hints.push(`<div class="banner banner-info">${icon('spark')}<span>Questo è un GGUF locale: per interrogarlo importalo in LM Studio o registralo in Ollama (dalla scheda Modelli → Ispeziona → Esporta), oppure installa <code>llama-cpp-python</code>.</span></div>`);
  }
  el.innerHTML = hints.join('');
  el.hidden = hints.length === 0;
}
function renderChatMessages(forceScroll = false) {
  const box = $('#chat-messages'); if (!box) return;
  const msgs = state.chat.messages;
  if (!msgs.length) {
    box.innerHTML = `
      <div class="chat-welcome">
        <div class="empty-ico">${icon('chat')}</div>
        <b>Inizia una conversazione</b>
        <span>Seleziona un modello e scrivi un messaggio: la risposta apparirà in streaming.</span>
        <div class="suggestions">
          <button class="suggestion" data-action="chat-suggest">Spiegami cos'è il formato GGUF in poche frasi</button>
          <button class="suggestion" data-action="chat-suggest">Scrivi una funzione Python per contare le parole</button>
          <button class="suggestion" data-action="chat-suggest">Perché conviene eseguire i modelli in locale?</button>
        </div>
      </div>`;
    return;
  }
  const nearBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 140;
  box.innerHTML = msgs.map(m => {
    if (m.role === 'user') {
      return `<div class="msg msg-user"><div class="msg-avatar">TU</div><div class="msg-body"><div class="msg-bubble">${esc(m.content)}</div></div></div>`;
    }
    let inner = '';
    if (m.reasoning) inner += `<details class="msg-reasoning" ${m.pending ? 'open' : ''}><summary>Ragionamento</summary><div class="reasoning-text">${esc(m.reasoning)}</div></details>`;
    if (m.content) inner += mdToHtml(m.content) + (m.pending ? '<span class="cursor-blink"></span>' : '');
    else if (m.pending) inner += '<span class="typing"><i></i><i></i><i></i></span>';
    if (m.error) inner += `<div class="banner banner-error" style="margin:0">${icon('alert')}<span>${esc(m.error)}</span></div>`;
    if (!inner) inner = '<span class="muted">…</span>';
    let meta = '';
    if (m.meta) {
      const u = m.meta.usage || {};
      const parts = [];
      if (u.prompt_tokens != null) parts.push(`${u.prompt_tokens} token prompt`);
      if (u.completion_tokens != null) parts.push(`${u.completion_tokens} token risposta`);
      if (m.meta.finish) parts.push(`fine: ${m.meta.finish}`);
      if (parts.length) meta = `<div class="msg-meta">${esc(parts.join(' · '))}</div>`;
    } else if (m.stopped) meta = '<div class="msg-meta">Generazione interrotta</div>';
    return `<div class="msg msg-assistant ${m.error ? 'msg-error' : ''}"><div class="msg-avatar">${icon('spark')}</div><div class="msg-body"><div class="msg-bubble">${inner}</div>${meta}</div></div>`;
  }).join('');
  if (forceScroll || nearBottom) box.scrollTop = box.scrollHeight;
}
function updateChatControls() {
  const streaming = state.chat.streaming;
  const send = $('#chat-send-btn'); const stop = $('#chat-stop-btn');
  if (send) send.disabled = streaming;
  if (stop) stop.hidden = !streaming;
}
async function sendChat() {
  if (state.chat.streaming) return;
  const input = $('#chat-input'); const text = input.value.trim(); if (!text) return;
  const modelId = $('#chat-model').value;
  if (!modelId) { toast('Seleziona un modello', 'error'); return; }
  state.chat.modelId = modelId; state.chat.backend = $('#chat-backend').value;
  const history = state.chat.messages.filter(m => !m.error && (m.content || '').trim()).map(m => ({ role: m.role, content: m.content }));
  state.chat.messages.push({ role: 'user', content: text });
  const assistant = { role: 'assistant', content: '', reasoning: '', pending: true, meta: null, error: null, stopped: false };
  state.chat.messages.push(assistant);
  input.value = ''; autoResizeChatInput();
  renderChatMessages(true);
  const ctrl = new AbortController();
  state.chat.abort = ctrl; state.chat.streaming = true; updateChatControls();
  const params = {
    temperature: parseFloat($('#chat-temp').value), top_p: parseFloat($('#chat-topp').value),
    max_tokens: parseInt($('#chat-maxtok').value, 10) || 512,
  };
  const ngpuRaw = $('#chat-ngpu') ? $('#chat-ngpu').value.trim() : '';
  if (ngpuRaw !== '') {
    const ngpu = parseInt(ngpuRaw, 10);
    if (!isNaN(ngpu)) { params.n_gpu_layers = ngpu; params.num_gpu = ngpu; }
  }
  const body = {
    model_id: modelId, backend: state.chat.backend, system: $('#chat-system').value,
    messages: [...history, { role: 'user', content: text }],
    params,
  };
  try {
    const res = await fetch('/api/chat', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal: ctrl.signal });
    if (!res.ok) {
      let d = null; try { d = await res.json(); } catch { /* ignore */ }
      throw new Error((d && d.detail) || ('HTTP ' + res.status));
    }
    const reader = res.body.getReader(); const dec = new TextDecoder(); let buf = ''; let lastRender = 0;
    while (true) {
      const { done, value } = await reader.read(); if (done) break;
      buf += dec.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf('\n')) >= 0) {
        const line = buf.slice(0, idx).trim(); buf = buf.slice(idx + 1);
        if (!line) continue;
        let ev; try { ev = JSON.parse(line); } catch { continue; }
        if (ev.type === 'delta') { assistant.pending = false; assistant.content += ev.content || ''; }
        else if (ev.type === 'reasoning') { assistant.pending = false; assistant.reasoning += ev.content || ''; }
        else if (ev.type === 'done') { assistant.pending = false; assistant.meta = { finish: ev.finish_reason, usage: ev.usage || {} }; }
        else if (ev.type === 'error') { assistant.pending = false; assistant.error = ev.message || 'Errore sconosciuto'; }
        const now = performance.now();
        if (now - lastRender > 70) { lastRender = now; renderChatMessages(false); }
      }
    }
  } catch (e) {
    if (e.name === 'AbortError') { assistant.stopped = true; }
    else { assistant.error = e.message || String(e); }
    assistant.pending = false;
  }
  state.chat.streaming = false; state.chat.abort = null; assistant.pending = false;
  renderChatMessages(true); updateChatControls();
}
function autoResizeChatInput() {
  const el = $('#chat-input'); if (!el) return;
  el.style.height = 'auto'; el.style.height = Math.min(180, Math.max(46, el.scrollHeight)) + 'px';
}
function newChat() {
  if (state.chat.abort) { try { state.chat.abort.abort(); } catch { /* ignore */ } }
  state.chat.messages = []; state.chat.streaming = false; state.chat.abort = null;
  renderChatMessages(true); updateChatControls();
}
function openChatWith(id) {
  if (state.chat.modelId !== id) { state.chat.modelId = id; state.chat.messages = []; state.chat.backend = 'auto'; if (state.chat.abort) { try { state.chat.abort.abort(); } catch { /* ignore */ } } }
  closeModal('inspector-modal');
  navigate('chat');
}

/* ==========================================================================
   JOB (card, rendering, polling)
   ========================================================================== */
function jobKindLabel(kind) { return { train: 'Addestramento', convert: 'Conversione GGUF', download: 'Download HF' }[kind] || kind; }

function jobResultHtml(job) {
  if (job.status === 'failed') {
    return `<div class="job-result fail"><b>Errore:</b> ${esc(job.error || 'sconosciuto')}</div>`;
  }
  if (job.status === 'cancelled') return `<div class="job-result fail">Job annullato dall'utente.</div>`;
  if (job.status !== 'completed' || !job.result) return '';
  const r = job.result;
  if (job.kind === 'convert') {
    return `<div class="job-result">
      <div class="result-grid">
        <div class="result-stat"><span>File</span><b class="mono" style="font-size:12.5px">${esc(r.output_name || '—')}</b></div>
        <div class="result-stat"><span>Dimensione</span><b>${esc(r.human_size || fmtBytes(r.size_bytes))}</b></div>
        <div class="result-stat"><span>Quantizzazione</span><b>${esc(r.outtype || '—')}</b></div>
        <div class="result-stat"><span>Architettura</span><b>${esc(r.architecture || '—')}</b></div>
        <div class="result-stat"><span>Parametri</span><b>${esc(r.parameter_label || '—')}</b></div>
        <div class="result-stat"><span>Tensori</span><b>${fmtNum(r.tensor_count)}</b></div>
        <div class="result-stat"><span>Tempo</span><b>${r.elapsed_seconds != null ? r.elapsed_seconds + ' s' : '—'}</b></div>
        <div class="result-stat"><span>Chat template</span><b>${r.has_chat_template ? 'presente' : 'assente'}</b></div>
      </div>
      <div class="small muted mono" style="margin-bottom:10px;word-break:break-all">${esc(r.export_path || '')}</div>
      <div class="job-actions">
        ${r.model_id ? `<button class="btn btn-ghost btn-sm" data-action="inspect-model" data-id="${esc(r.model_id)}">${icon('eye')}Ispeziona</button>` : ''}
        ${r.model_id ? `<button class="btn btn-ghost btn-sm" data-action="import-lmstudio" data-id="${esc(r.model_id)}">${icon('download')}Importa in LM Studio</button>` : ''}
        ${r.model_id ? `<button class="btn btn-primary btn-sm" data-action="open-ollama" data-id="${esc(r.model_id)}">${icon('terminal')}Modelfile / Ollama</button>` : ''}
      </div></div>`;
  }
  if (job.kind === 'download') {
    return `<div class="job-result">
      <div class="result-grid">
        <div class="result-stat"><span>Repo</span><b style="font-size:12.5px">${esc(r.repo_id || '—')}</b></div>
        <div class="result-stat"><span>Dimensione</span><b>${fmtBytes(r.size_bytes)}</b></div>
        <div class="result-stat"><span>File</span><b>${(r.files || []).length}</b></div>
      </div>
      <div class="small muted mono" style="margin-bottom:10px;word-break:break-all">${esc(r.hf_dir || '')}</div>
      <div class="job-actions">
        <button class="btn btn-primary btn-sm" data-action="use-hf-dir" data-path="${esc(r.hf_dir || '')}">${icon('wand')}Usa per la conversione</button>
      </div></div>`;
  }
  if (job.kind === 'train') {
    const losses = r.losses || [];
    const spark = losses.length > 1 ? `<canvas class="sparkline" data-job-spark="${esc(job.id)}"></canvas>` : '';
    return `<div class="job-result">
      <div class="result-grid">
        <div class="result-stat"><span>Loss</span><b>${r.first_loss != null ? r.first_loss + ' → ' + r.final_loss : '—'}</b></div>
        <div class="result-stat"><span>Step</span><b>${fmtNum(r.steps)}</b></div>
        <div class="result-stat"><span>${r.mode === 'tiny' ? 'Parametri' : 'Parametri LoRA'}</span><b>${r.mode === 'tiny' ? esc(r.parameter_label || fmtNum(r.parameter_count)) : fmtNum(r.trainable_params)}</b></div>
        <div class="result-stat"><span>Esempi</span><b>${fmtNum(r.dataset_examples)}</b></div>
        <div class="result-stat"><span>Device</span><b>${esc(r.device || '—')}</b></div>
        <div class="result-stat"><span>Tempo</span><b>${r.elapsed_seconds != null ? r.elapsed_seconds + ' s' : '—'}</b></div>
      </div>
      ${spark}
      ${r.merge_error ? `<div class="banner banner-warn" style="margin-bottom:10px">${icon('alert')}<span>Merge non riuscito: ${esc(r.merge_error)}</span></div>` : ''}
      <div class="small muted mono" style="margin:8px 0 10px;word-break:break-all">${esc(r.hf_model_dir || r.run_dir || '')}</div>
      <div class="job-actions">
        ${r.hf_model_dir && r.convertible ? `<button class="btn btn-primary btn-sm" data-action="convert-from-job" data-id="${esc(job.id)}">${icon('wand')}Converti in GGUF</button>` : ''}
        ${r.hf_model_dir ? `<button class="btn btn-ghost btn-sm" data-action="inspect-hf-path" data-path="${esc(r.hf_model_dir)}">${icon('eye')}Ispeziona modello HF</button>` : ''}
        <button class="btn btn-ghost btn-sm" data-action="show-path" data-path="${esc(r.run_dir || '')}">${icon('terminal')}Cartella run</button>
      </div></div>`;
  }
  return '';
}

function jobCardHtml(job) {
  const st = job.status;
  const pct = Math.round((job.progress || 0) * 100);
  const isActive = st === 'running' || st === 'queued';
  const open = state.openLogs[job.id] !== undefined ? state.openLogs[job.id] : isActive;
  return `<div class="job-card ${esc(st)}" data-job-id="${esc(job.id)}">
    <div class="job-head">
      <span class="job-kind">${esc(jobKindLabel(job.kind))}</span>
      <span class="job-title">${esc(job.title)}</span>
      <div class="job-spacer">
        ${job.elapsed_seconds != null ? `<span class="job-time">${esc(job.elapsed_seconds)}s</span>` : ''}
        ${statusBadge(st)}
        ${isActive ? `<button class="btn btn-ghost btn-sm btn-danger-ghost" data-action="cancel-job" data-id="${esc(job.id)}">${icon('x')}Annulla</button>` : ''}
      </div>
    </div>
    <div class="progress"><div class="progress-bar ${st === 'completed' ? 'ok' : (st === 'failed' || st === 'cancelled') ? 'err' : ''}" style="width:${st === 'completed' ? 100 : pct}%"></div></div>
    <div class="job-progress-text"><span>${esc(job.progress_text || '…')}</span><span>${pct}%</span></div>
    ${jobResultHtml(job)}
    ${(job.logs && job.logs.length) ? `<details class="job-logs" data-job-logs="${esc(job.id)}" ${open ? 'open' : ''}><summary>Log (${job.logs.length} righe)</summary><div class="job-logbox">${esc(job.logs.join('\n'))}</div></details>` : ''}
  </div>`;
}

function jobSignature(j) {
  return [j.id, j.status, j.progress, j.progress_text, j.error || '', (j.logs || []).length, (j.logs || []).slice(-1)[0] || '', j.result ? 'R' : '-', j.elapsed_seconds || 0].join('|');
}
function renderJobContainer(container, list, emptyHtml, force = false) {
  if (!container) return;
  const sig = list.map(jobSignature).join('||');
  const key = '_sig_' + container.id;
  if (!force && state[key] === sig) return;
  state[key] = sig;
  container.innerHTML = list.length ? list.map(jobCardHtml).join('') : emptyHtml;
  drawSparklines(container);
}
function drawSparklines(root) {
  $$('canvas[data-job-spark]', root).forEach(cv => {
    const job = state.jobs[cv.dataset.jobSpark];
    const losses = job && job.result && job.result.losses;
    if (!losses || losses.length < 2) return;
    const dpr = window.devicePixelRatio || 1;
    const w = cv.clientWidth || 600; const h = 64;
    cv.width = w * dpr; cv.height = h * dpr;
    const ctx = cv.getContext('2d'); ctx.scale(dpr, dpr);
    const min = Math.min(...losses); const max = Math.max(...losses); const range = (max - min) || 1;
    const padX = 10; const padY = 10;
    const pts = losses.map((v, i) => [padX + (w - 2 * padX) * i / (losses.length - 1), padY + (h - 2 * padY) * (1 - (v - min) / range)]);
    const grad = ctx.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, 'rgba(124,108,255,.38)'); grad.addColorStop(1, 'rgba(124,108,255,0)');
    ctx.beginPath(); ctx.moveTo(pts[0][0], h); pts.forEach(p => ctx.lineTo(p[0], p[1])); ctx.lineTo(pts[pts.length - 1][0], h); ctx.closePath(); ctx.fillStyle = grad; ctx.fill();
    ctx.beginPath(); pts.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]));
    ctx.strokeStyle = '#8b7dff'; ctx.lineWidth = 2; ctx.lineJoin = 'round'; ctx.stroke();
    ctx.fillStyle = 'rgba(233,237,248,.55)'; ctx.font = '10px ui-monospace, monospace';
    ctx.fillText(max.toFixed(3), 12, 13); ctx.fillText(min.toFixed(3), 12, h - 4);
  });
}

function visibleJobs(kinds) {
  return state.jobsOrder.map(id => state.jobs[id]).filter(j => j && kinds.includes(j.kind));
}
function renderTrainJobs(force = false) {
  const list = visibleJobs(['train']);
  const c = $('#train-jobs'); if (!c) return;
  $('#train-jobs-count').textContent = list.length ? `${list.length} job` : '';
  renderJobContainer(c, list, `<div class="card"><div class="empty-inline">Nessun addestramento avviato finora. Carica un dataset, scegli la modalità e premi «Avvia addestramento».</div></div>`, force);
}
function renderCreateJobs(force = false) {
  const c = $('#create-jobs'); if (!c) return;
  const ids = [];
  for (const id of [state.create.convertJobId, state.create.downloadJobId]) if (id && state.jobs[id]) ids.push(id);
  for (const j of visibleJobs(['convert', 'download'])) if (!ids.includes(j.id)) ids.push(j.id);
  const list = ids.slice(0, 5).map(id => state.jobs[id]).filter(Boolean);
  renderJobContainer(c, list, '', force);
}

async function refreshJobsNow() {
  try {
    const r = await api('/api/jobs');
    const list = r.jobs || [];
    state.jobsOrder = list.map(j => j.id);
    for (const j of list) {
      const prev = state.jobs[j.id];
      const prevStatus = prev ? prev.status : null;
      const needsDetail = !prev || ['queued', 'running'].includes(j.status) || prevStatus !== j.status;
      if (needsDetail) {
        try {
          const detail = await api('/api/jobs/' + encodeURIComponent(j.id));
          if (!detail.logs) detail.logs = [];
          state.jobs[j.id] = detail;
          if (prevStatus && prevStatus !== detail.status) await onJobSettled(detail);
        } catch { /* ignore */ }
      } else {
        const merged = { ...prev, ...j, logs: prev.logs };
        if (JSON.stringify([merged.status, merged.progress, merged.progress_text, merged.elapsed_seconds]) !== JSON.stringify([prev.status, prev.progress, prev.progress_text, prev.elapsed_seconds])) state.jobs[j.id] = merged;
      }
    }
    for (const id of Object.keys(state.jobs)) if (!state.jobsOrder.includes(id)) delete state.jobs[id];
    renderJobsUI();
    updateJobsDot();
    const active = Object.values(state.jobs).some(j => j.status === 'running' || j.status === 'queued');
    if (!active && state._wasActive) { loadStatus(true); }
    state._wasActive = active;
  } catch { /* server momentaneamente non disponibile */ }
}
function renderJobsUI() {
  const r = currentRoute();
  if (r === 'train') renderTrainJobs(false);
  if (r === 'create') renderCreateJobs(false);
  if (r === 'wizard') renderWizardJob();
}
let _settling = false;
async function onJobSettled(job) {
  if (job.status === 'completed') toast(`«${job.title}» completato`, 'success');
  else if (job.status === 'failed') toast(`«${job.title}» fallito: ${truncate(job.error || '', 160)}`, 'error', 6000);
  await ensureModels(true);
  await loadStatus(true);
  await loadExports();
  await loadHfLocal();
  if (job.kind === 'download' && job.status === 'completed' && job.result && job.result.hf_dir) {
    if (currentRoute() === 'create') { setCreateTab('hf'); inspectHfPath(job.result.hf_dir, true); }
  }
  await handleWizardJobSettled(job);
  if (currentRoute() === 'dashboard') renderDashRecent();
  renderJobsUI();
}

async function cancelJob(id) {
  try { await api(`/api/jobs/${encodeURIComponent(id)}/cancel`, { method: 'POST' }); toast('Annullamento richiesto', 'info'); pollJobsSoon(); }
  catch (e) { toast(e.message, 'error'); }
}
let _pollSoon = null;
function pollJobsSoon() { clearTimeout(_pollSoon); _pollSoon = setTimeout(refreshJobsNow, 150); }

/* ==========================================================================
   CREA & CONVERTI
   ========================================================================== */
function setCreateTab(tab) {
  state.create.tab = tab;
  $$('#create-tabs .tab').forEach(b => b.classList.toggle('active', b.dataset.ctab === tab));
  $$('.ctab').forEach(p => { p.hidden = p.id !== 'ctab-' + tab; });
  if (tab === 'exports') loadExports();
}
async function initCreatePage() {
  await ensureConfig();
  setCreateTab(state.create.tab || 'hf');
  updateOutfileName();
  await loadExports();
  await loadHfLocal();
  renderCreateJobs(true);
  if (state.pendingConvert) {
    const p = state.pendingConvert; state.pendingConvert = null;
    setCreateTab('hf');
    $('#conv-name').value = p.name || '';
    inspectHfPath(p.hf_dir, false);
  }
}
function updateOutfileName() {
  const el = $('#conv-outfile'); if (!el) return;
  const name = ($('#conv-name').value || '').trim() || 'modello';
  const q = ($('#conv-outtype').value || 'F16').toLowerCase();
  const dir = (state.config && state.config.config.exports_dir) || '~/.lmc/exports';
  el.textContent = `${dir}/${slug(name)}-${q}.gguf`;
}
async function inspectHfPath(path, fillName = true) {
  path = (path || '').trim();
  if (!path) { toast('Inserisci il percorso di una cartella Hugging Face', 'error'); return; }
  $('#hf-dir').value = path;
  const box = $('#hf-info');
  box.innerHTML = '<div class="info-card"><div class="empty-inline">Ispezione della cartella…</div></div>';
  try {
    const info = await api('/api/hf/inspect', { method: 'POST', body: { path } });
    state.create.hfInfo = info;
    renderHfInfo(info);
    if (info.valid && fillName) {
      const nm = $('#conv-name'); const base = info.config && (info.config._name_or_path || '').split('/').pop();
      if (!nm.value.trim() || nm.dataset.auto === '1') { nm.value = slug(base || path.split('/').filter(Boolean).pop() || 'modello'); nm.dataset.auto = '1'; updateOutfileName(); }
    }
  } catch (e) {
    box.innerHTML = `<div class="banner banner-error" style="margin-top:12px">${icon('alert')}<span>${esc(e.message)}</span></div>`;
  }
}
function renderHfInfo(info) {
  const box = $('#hf-info'); if (!box) return;
  if (!info.exists) { box.innerHTML = `<div class="banner banner-error" style="margin-top:12px">${icon('alert')}<span>Cartella non trovata: ${esc(info.path || '')}</span></div>`; return; }
  const c = info.config || {};
  const ok = info.valid && info.supported;
  const banner = ok
    ? `<div class="banner banner-success" style="margin:0">${icon('check')}<span>Modello convertibile: <b>${esc(info.model_type)}</b> → architettura GGUF <b>${esc(info.gguf_architecture || '—')}</b>${info.architecture_label ? ` (${esc(info.architecture_label)})` : ''}</span></div>`
    : `<div class="banner banner-error" style="margin:0">${icon('alert')}<span>${esc((info.errors || []).join(' · ') || 'Modello non convertibile')}</span></div>`;
  const nLayers = c.num_hidden_layers ?? c.n_layer ?? c.n_layers ?? c.num_layers;
  const hidden = c.hidden_size ?? c.n_embd ?? c.d_model ?? c.dim;
  const nHeads = c.num_attention_heads ?? c.n_head ?? c.n_heads ?? c.num_heads;
  const nKv = c.num_key_value_heads ?? c.num_kv_heads ?? c.n_kv_heads;
  const nCtx = c.max_position_embeddings ?? c.n_positions ?? c.max_seq_len ?? c.n_ctx ?? c.seq_length ?? c.d_model;
  const stats = [
    ['Parametri', info.parameter_label || '—'], ['Tensori', fmtNum(info.tensor_count)], ['Tipo', info.model_type || '—'],
    ['Layer', nLayers ?? '—'], ['Hidden', hidden ?? '—'], ['Head / KV', `${nHeads ?? '—'} / ${nKv ?? nHeads ?? '—'}`],
    ['Contesto', nCtx ? fmtNum(nCtx) : '—'], ['Vocabolario', c.vocab_size ? fmtNum(c.vocab_size) : '—'],
    ['Chat template', info.has_chat_template ? 'sì' : 'no'], ['Tokenizer', info.has_tokenizer ? 'presente' : 'assente'],
  ];
  box.innerHTML = `<div class="info-card">${banner}<div class="info-grid">${stats.map(([k, v]) => `<div class="stat"><span class="stat-label">${esc(k)}</span><span class="stat-value">${esc(v)}</span></div>`).join('')}</div></div>`;
}
async function loadHfLocal() {
  try { const r = await api('/api/hf/local'); state.hfLocal = r.dirs || []; } catch { state.hfLocal = []; }
  const box = $('#hf-local-list'); if (!box) return;
  if (!state.hfLocal.length) {
    box.innerHTML = '<div class="empty-inline">Nessuna cartella HF locale: scarica un modello dall\'Hub o addestrane uno nella scheda «Addestra».</div>';
    return;
  }
  box.innerHTML = state.hfLocal.map(d => `
    <button class="local-item" data-action="pick-hf-dir" data-path="${esc(d.path)}" title="${esc(d.path)}">
      ${icon('cube')}<b>${esc(d.name)}</b>
      <span class="badge ${d.origin === 'training' ? 'badge-teal' : 'badge-purple'}">${d.origin === 'training' ? 'addestrato' : 'download'}</span>
      <span>${esc(d.parameter_label || d.model_type || '')}</span>
    </button>`).join('');
}
function startDownload() {
  const repo = ($('#hf-repo').value || '').trim();
  if (!repo) { toast('Inserisci un repo Hugging Face (es. Qwen/Qwen2.5-0.5B-Instruct)', 'error'); return; }
  api('/api/hf/download', { method: 'POST', body: { repo_id: repo } }).then(job => {
    job.logs = job.logs || [];
    state.jobs[job.id] = job; if (!state.jobsOrder.includes(job.id)) state.jobsOrder.unshift(job.id);
    state.create.downloadJobId = job.id;
    toast(`Download avviato: ${repo}`, 'info');
    renderCreateJobs(true); updateJobsDot();
  }).catch(e => toast(e.message, 'error'));
}
function startConvert() {
  const hf_dir = ($('#hf-dir').value || '').trim();
  if (!hf_dir) { toast('Indica la cartella del modello Hugging Face', 'error'); return; }
  const name = ($('#conv-name').value || '').trim() || 'modello';
  const outtype = $('#conv-outtype').value;
  const pre_type = $('#conv-pre').value || null;
  api('/api/convert', { method: 'POST', body: { hf_dir, name, outtype, pre_type } }).then(job => {
    job.logs = job.logs || [];
    state.jobs[job.id] = job; if (!state.jobsOrder.includes(job.id)) state.jobsOrder.unshift(job.id);
    state.create.convertJobId = job.id;
    toast(`Conversione avviata: ${name} → ${outtype}`, 'info');
    renderCreateJobs(true); updateJobsDot();
    const c = $('#create-jobs'); if (c) c.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }).catch(e => toast(e.message, 'error'));
}
async function loadExports() {
  try { const r = await api('/api/exports'); state.exports = r.exports || []; } catch { state.exports = []; }
  const badge = $('#exports-count-badge'); if (badge) badge.textContent = state.exports.length;
  const box = $('#exports-list'); if (!box) return;
  if (!state.exports.length) {
    box.innerHTML = `<div class="card"><div class="empty"><div class="empty-ico">${icon('wand')}</div><b>Nessun export</b><span>I GGUF creati con la conversione o il builder appariranno qui, con Modelfile e metadati.</span></div></div>`;
    return;
  }
  box.innerHTML = state.exports.map(m => {
    const meta = m.meta || {};
    return `<div class="export-card">
      <div class="export-ico">${icon('cube')}</div>
      <div class="export-main"><b>${esc(m.display_name || m.name)}</b><span>${esc(m.path || '')}</span></div>
      <div class="export-meta">
        ${sourceBadge('locale')}
        ${m.architecture ? `<span class="badge badge-neutral">${esc(m.architecture)}</span>` : ''}
        ${quantBadge(m.quantization)}
        ${m.params ? `<span class="badge badge-neutral">${esc(m.params)}</span>` : ''}
        <span class="badge badge-neutral">${esc(m.size_human || '')}</span>
        ${meta.exported_at ? `<span class="muted small">${esc(meta.exported_at)}</span>` : ''}
      </div>
      <div class="export-actions">
        <button class="btn btn-ghost btn-sm" data-action="inspect-model" data-id="${esc(m.id)}">${icon('eye')}Ispeziona</button>
        <button class="btn btn-ghost btn-sm" data-action="import-lmstudio" data-id="${esc(m.id)}">${icon('download')}LM Studio</button>
        <button class="btn btn-primary btn-sm" data-action="open-ollama" data-id="${esc(m.id)}">${icon('terminal')}Modelfile / Ollama</button>
        <button class="btn btn-ghost btn-sm btn-danger-ghost" data-action="delete-model" data-id="${esc(m.id)}" title="Elimina">${icon('trash')}</button>
      </div>
    </div>`;
  }).join('');
}
async function buildCustomGguf() {
  const btn = $('#b-build-btn'); const box = $('#b-result');
  const fd = new FormData();
  fd.append('name', $('#b-name').value || 'custom-model');
  fd.append('architecture', $('#b-arch').value || 'custom');
  fd.append('context_length', $('#b-ctx').value || '0');
  fd.append('quantization', $('#b-quant').value);
  fd.append('metadata', $('#b-meta').value || '');
  const file = $('#b-file').files && $('#b-file').files[0];
  if (file) fd.append('file', file);
  btn.disabled = true; box.innerHTML = '<div class="empty-inline">Creazione del file GGUF…</div>';
  try {
    const r = await api('/api/gguf/build', { method: 'POST', formData: fd });
    state.create.builderResult = r;
    const g = r.summary || {}; const gen = g.general || {}; const f = g.file || {};
    box.innerHTML = `<div class="banner banner-success">${icon('check')}<span>GGUF creato: <b class="mono">${esc(r.name)}</b> (${esc(r.human_size)})</span></div>
      <div class="info-grid" style="margin-top:12px">
        <div class="stat"><span class="stat-label">Architettura</span><span class="stat-value">${esc(gen.architecture || '—')}</span></div>
        <div class="stat"><span class="stat-label">Versione GGUF</span><span class="stat-value">v${esc(f.gguf_version)}</span></div>
        <div class="stat"><span class="stat-label">Tensori</span><span class="stat-value">${fmtNum(f.tensor_count)}</span></div>
        <div class="stat"><span class="stat-label">Metadati</span><span class="stat-value">${fmtNum(f.metadata_count)}</span></div>
        <div class="stat"><span class="stat-label">Quantizzazione</span><span class="stat-value">${esc(gen.quantization || '—')}</span></div>
        <div class="stat"><span class="stat-label">Parametri</span><span class="stat-value">${esc(gen.parameter_label || '—')}</span></div>
      </div>
      ${(r.warnings || []).length ? `<div class="banner banner-warn" style="margin-top:12px">${icon('alert')}<span>${esc(r.warnings.join(' · '))}</span></div>` : ''}
      <div class="small muted mono" style="margin:10px 0;word-break:break-all">${esc(r.export_path)}</div>
      <div class="job-actions">
        ${r.model_id ? `<button class="btn btn-primary btn-sm" data-action="inspect-model" data-id="${esc(r.model_id)}">${icon('eye')}Ispeziona GGUF</button>` : ''}
        ${r.model_id ? `<button class="btn btn-ghost btn-sm" data-action="open-ollama" data-id="${esc(r.model_id)}">${icon('terminal')}Modelfile / Ollama</button>` : ''}
      </div>`;
    toast('GGUF personalizzato creato', 'success');
    await ensureModels(true); await loadExports(); await loadStatus(true);
  } catch (e) {
    box.innerHTML = `<div class="banner banner-error">${icon('alert')}<span>${esc(e.message)}</span></div>`;
  } finally { btn.disabled = false; }
}

/* ------------------------------ Modelfile / Ollama ------------------------------ */
function olParams() {
  const num = (id, def) => { const v = parseFloat($(id).value); return isNaN(v) ? def : v; };
  const ctx = parseInt($('#om-ctx').value, 10);
  return {
    model_id: $('#om-model-id').value,
    system_prompt: $('#om-system').value || '',
    template: $('#om-template').value || '',
    temperature: num('#om-temp', 0.7), top_p: num('#om-topp', 0.9), repeat_penalty: num('#om-repeat', 1.1),
    num_ctx: (!isNaN(ctx) && ctx > 0) ? ctx : null, num_predict: null, stops: [],
  };
}
function openOllamaModal(modelId) {
  const m = state.models.find(x => x.id === modelId); if (!m) { toast('Modello non trovato', 'error'); return; }
  if (!m.path) { toast('File GGUF non disponibile su disco', 'error'); return; }
  state.olModal.modelId = modelId;
  $('#om-model-id').value = modelId;
  $('#om-sub').textContent = m.path;
  $('#om-name').value = slug(m.name).slice(0, 48);
  const out = $('#om-output'); out.hidden = true; out.textContent = ''; out.className = 'output-box mono';
  $('#om-save-btn').disabled = !m.managed;
  $('#om-save-btn').title = m.managed ? 'Salva Modelfile e metadati accanto al GGUF' : 'Disponibile solo per i GGUF esportati da LMC';
  openModal('ollama-modal');
  refreshModelfilePreview();
}
async function refreshModelfilePreview() {
  const p = olParams();
  try {
    const r = await api('/api/modelfile', { method: 'POST', body: p });
    $('#om-preview').value = r.modelfile || '';
    return r;
  } catch (e) { $('#om-preview').value = 'Errore: ' + e.message; return null; }
}
async function copyText(text, okMsg = 'Copiato negli appunti') {
  try { await navigator.clipboard.writeText(text); toast(okMsg, 'success', 2000); }
  catch {
    const ta = document.createElement('textarea'); ta.value = text; document.body.appendChild(ta); ta.select();
    try { document.execCommand('copy'); toast(okMsg, 'success', 2000); } catch { toast('Copia non riuscita', 'error'); }
    ta.remove();
  }
}
async function saveModelfileSidecar() {
  try {
    const r = await api('/api/modelfile/save', { method: 'POST', body: olParams() });
    $('#om-preview').value = r.modelfile || $('#om-preview').value;
    toast('Modelfile e metadati salvati accanto al GGUF', 'success');
    loadExports();
  } catch (e) { toast(e.message, 'error'); }
}
async function runOllamaCreate() {
  const p = olParams();
  const name = ($('#om-name').value || '').trim();
  if (!name) { toast('Inserisci un nome per il modello Ollama', 'error'); return; }
  const out = $('#om-output'); out.hidden = false; out.className = 'output-box mono'; out.textContent = 'Creazione del modello in Ollama…';
  const btn = $('#om-run-btn'); btn.disabled = true;
  try {
    const r = await api('/api/actions/ollama/create', { method: 'POST', body: { ...p, name } });
    out.className = 'output-box mono ' + (r.ok ? 'ok' : 'err');
    out.textContent = r.output || (r.ok ? 'Modello creato.' : 'Operazione non riuscita.');
    toast(r.ok ? `Modello Ollama «${r.ollama_name}» creato` : 'Creazione in Ollama non riuscita', r.ok ? 'success' : 'error', 5000);
    if (r.ok) { await ensureModels(true); await loadStatus(true); }
  } catch (e) { out.className = 'output-box mono err'; out.textContent = e.message; toast(e.message, 'error'); }
  finally { btn.disabled = false; }
}
async function importLmStudio(modelId) {
  const m = state.models.find(x => x.id === modelId);
  if (!m) { toast('Modello non trovato', 'error'); return; }
  toast('Import in LM Studio in corso…', 'info', 2500);
  try {
    const r = await api('/api/actions/lmstudio/import', { method: 'POST', body: { model_id: modelId } });
    showOutput('Import in LM Studio', m.name, r.output || (r.ok ? 'Import completato.' : 'Import non riuscito.'));
    toast(r.ok ? 'Modello importato in LM Studio' : 'Import in LM Studio non riuscito', r.ok ? 'success' : 'error', 5000);
    if (r.ok) { await ensureModels(true); await loadStatus(true); }
  } catch (e) { showOutput('Import in LM Studio', m.name, 'Errore: ' + e.message); toast(e.message, 'error'); }
}
function showOutput(title, sub, text) {
  $('#output-title').textContent = title; $('#output-sub').textContent = sub || '';
  $('#output-body').textContent = text || ''; openModal('output-modal');
}

/* ==========================================================================
   ADDESTRA
   ========================================================================== */
async function initTrainPage() {
  await ensureConfig();
  renderTrainDeps();
  await loadDatasets();
  await loadHfLocal();
  await refreshJobsNow();
  renderTrainJobs(false);
  updateDatasetBadge();
}
function renderTrainDeps() {
  const box = $('#train-deps-warning'); if (!box || !state.config) return;
  const caps = state.config.capabilities || {}; const d = state.config.deps || {};
  const miss = [];
  if (!caps.train_lora) miss.push('LoRA: <code>pip install torch transformers peft accelerate</code>');
  if (!caps.train_tiny) miss.push('modello da zero: <code>pip install torch transformers tokenizers</code>');
  if (!miss.length) { box.innerHTML = ''; return; }
  box.innerHTML = `<div class="banner banner-warn">${icon('alert')}<span>Alcune funzionalità di addestramento non sono disponibili su questo ambiente.<br>${miss.join('<br>')}</span></div>`;
}
function updateDatasetBadge() {
  const text = ($('#ds-text').value || '');
  const lines = text.split('\n').filter(l => l.trim()).length;
  const el = $('#ds-badge'); if (el) el.textContent = lines ? `${lines} righe` : 'vuoto';
}
function renderDatasetStats(stats) {
  const box = $('#ds-stats'); if (!box) return;
  if (!stats) { box.innerHTML = ''; return; }
  const badge = $('#ds-badge');
  if (badge) badge.textContent = stats.errors ? `${stats.errors} errori` : (stats.examples ? `${stats.examples} esempi` : 'vuoto');
  let html = `<div class="info-card" style="margin-top:12px">
    <div class="info-grid">
      <div class="stat"><span class="stat-label">Esempi validi</span><span class="stat-value">${fmtNum(stats.valid_examples)}</span></div>
      <div class="stat"><span class="stat-label">Conversazioni</span><span class="stat-value">${fmtNum(stats.chat_examples)}</span></div>
      <div class="stat"><span class="stat-label">Testi</span><span class="stat-value">${fmtNum(stats.text_examples)}</span></div>
      <div class="stat"><span class="stat-label">Messaggi</span><span class="stat-value">${fmtNum(stats.messages)}</span></div>
      <div class="stat"><span class="stat-label">Caratteri</span><span class="stat-value">${fmtNum(stats.total_chars)}</span></div>
      <div class="stat"><span class="stat-label">Token stimati</span><span class="stat-value">≈ ${fmtNum(stats.approx_tokens)}</span></div>
    </div>
    ${Object.keys(stats.roles || {}).length ? `<div class="chips">${Object.entries(stats.roles).map(([r, n]) => `<span class="badge badge-neutral">${esc(r)}: ${fmtNum(n)}</span>`).join('')}</div>` : ''}`;
  if (stats.errors) {
    html += `<div class="banner banner-error" style="margin:0">${icon('alert')}<span><b>${stats.errors} righe con errori:</b> ${esc(stats.error_details.map(e => `riga ${e.line}: ${e.error}`).join(' · '))}</span></div>`;
  }
  const previews = stats.previews || [];
  previews.slice(0, 2).forEach(p => { html += `<div><div class="stat-label">Anteprima ${p.type === 'chat' ? 'chat' : 'testo'}</div><div class="template-box" style="max-height:120px">${esc(p.text)}</div></div>`; });
  html += '</div>';
  box.innerHTML = html;
}
async function validateDatasetFromText() {
  const text = $('#ds-text').value || '';
  try { const stats = await api('/api/datasets/validate', { method: 'POST', body: { text } }); renderDatasetStats(stats); return stats; }
  catch (e) { toast(e.message, 'error'); return null; }
}
async function loadDatasets(selectName = null) {
  try { const r = await api('/api/datasets'); state.datasets = r.datasets || []; } catch { state.datasets = []; }
  const sel = $('#ds-saved'); if (!sel) return;
  const cur = selectName || sel.value;
  sel.innerHTML = '<option value="">— seleziona —</option>' + state.datasets.map(d => `<option value="${esc(d.name)}">${esc(d.name)} · ${esc(d.size_human)} · ${fmtDate(d.modified)}</option>`).join('');
  if (cur && state.datasets.some(d => d.name === cur)) sel.value = cur;
}
async function saveDataset() {
  const text = $('#ds-text').value || ''; if (!text.trim()) { toast('Il dataset è vuoto', 'error'); return; }
  const name = prompt('Nome per salvare il dataset:', 'dataset-' + new Date().toISOString().slice(0, 10));
  if (!name) return;
  try {
    const r = await api('/api/datasets', { method: 'POST', body: { name: name.trim(), text } });
    toast(`Dataset «${r.name}» salvato`, 'success');
    renderDatasetStats(r.stats);
    await loadDatasets(r.name);
  } catch (e) { toast(e.message, 'error'); }
}
async function loadSelectedDataset() {
  const name = $('#ds-saved').value; if (!name) { toast('Seleziona un dataset salvato', 'error'); return; }
  try {
    const r = await api('/api/datasets/' + encodeURIComponent(name));
    $('#ds-text').value = r.text; renderDatasetStats(r.stats); updateDatasetBadge();
    $('#ds-badge').textContent = r.stats.examples + ' esempi';
    toast(`Dataset «${name}» caricato`, 'success', 2200);
  } catch (e) { toast(e.message, 'error'); }
}
async function deleteSelectedDataset() {
  const name = $('#ds-saved').value; if (!name) { toast('Seleziona un dataset salvato', 'error'); return; }
  if (!confirm(`Eliminare il dataset salvato «${name}»?`)) return;
  try { await api('/api/datasets/' + encodeURIComponent(name), { method: 'DELETE' }); toast('Dataset eliminato', 'success'); await loadDatasets(); }
  catch (e) { toast(e.message, 'error'); }
}
function setTrainMode(mode) {
  state.train.mode = mode === 'tiny' ? 'tiny' : 'lora';
  $$('input[name="train-mode"]').forEach(r => { r.checked = r.value === state.train.mode; });
  $('#mode-lora').classList.toggle('selected', state.train.mode === 'lora');
  $('#mode-tiny').classList.toggle('selected', state.train.mode === 'tiny');
  $('#lora-fields').hidden = state.train.mode !== 'lora';
  $('#tiny-fields').hidden = state.train.mode !== 'tiny';
}
function val(id) { const el = document.getElementById(id); return el ? el.value : ''; }
function intVal(id, def) { const v = parseInt(val(id), 10); return isNaN(v) ? def : v; }
function floatVal(id, def) { const v = parseFloat(val(id)); return isNaN(v) ? def : v; }
function startTraining() {
  const dataset_text = $('#ds-text').value || '';
  const mode = state.train.mode;
  let payload;
  if (mode === 'lora') {
    payload = {
      mode: 'lora', dataset_text, output_name: val('lora-name').trim() || 'modello-lora',
      base_model: val('lora-base').trim(), epochs: intVal('lora-epochs', 1), max_steps: intVal('lora-maxsteps', 0),
      lr: floatVal('lora-lr', 0.0002), batch_size: intVal('lora-bs', 1), grad_accum: intVal('lora-ga', 4),
      max_seq_len: intVal('lora-seq', 512), lora_r: intVal('lora-r', 16), lora_alpha: intVal('lora-alpha', 32),
      device: val('lora-device') || 'auto', dtype: val('lora-dtype') || 'float32',
      seed: intVal('lora-seed', 42), mask_prompt: $('#lora-mask').checked,
    };
    if (!payload.base_model) { toast('Indica il modello base per la LoRA', 'error'); return; }
    if (!dataset_text.trim()) { toast('Inserisci o carica un dataset JSONL', 'error'); return; }
  } else {
    payload = {
      mode: 'tiny', dataset_text, corpus: val('tiny-corpus') || '', output_name: val('tiny-name').trim() || 'tiny-llama',
      vocab_size: intVal('tiny-vocab', 1024), max_steps: intVal('tiny-steps', 500), batch_size: intVal('tiny-bs', 8),
      lr: floatVal('tiny-lr', 0.003), hidden_size: intVal('tiny-hidden', 128), layers: intVal('tiny-layers', 4),
      heads: intVal('tiny-heads', 4), kv_heads: intVal('tiny-kv', 2), max_seq_len: intVal('tiny-seq', 128), seed: intVal('tiny-seed', 42),
    };
    if (!dataset_text.trim() && !payload.corpus.trim()) { toast('Serve un dataset oppure un corpus di testo', 'error'); return; }
  }
  const btn = $('#train-start-btn'); btn.disabled = true;
  api('/api/train', { method: 'POST', body: payload }).then(job => {
    job.logs = job.logs || [];
    state.jobs[job.id] = job; if (!state.jobsOrder.includes(job.id)) state.jobsOrder.unshift(job.id);
    toast(`Addestramento avviato: ${job.title}`, 'info');
    renderTrainJobs(true); updateJobsDot();
    const c = $('#train-jobs'); if (c) c.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }).catch(e => toast(e.message, 'error', 6000)).finally(() => { btn.disabled = false; });
}

/* ==========================================================================
   WIZARD MODELLI
   ========================================================================== */
const WIZARD_PRE_OPTIONS = [
  ['', 'Automatico (in base al modello)'],
  ['qwen2', 'qwen2 (Qwen2 / Qwen2.5 / Qwen3)'],
  ['llama-bpe', 'llama-bpe (Llama 3)'],
  ['smollm', 'smollm (SmolLM2 / ChatML)'],
  ['gpt-2', 'gpt-2'],
  ['gpt-4o', 'gpt-4o (Phi-4-mini / stile GPT-4o)'],
  ['falcon', 'falcon'],
  ['falcon3', 'falcon3'],
  ['bloom', 'bloom'],
  ['mpt', 'mpt'],
  ['phi-2', 'phi-2'],
  ['stablelm2', 'stablelm2'],
  ['olmo', 'olmo'],
  ['dbrx', 'dbrx (OLMo 2 / cl100k)'],
  ['starcoder', 'starcoder (StarCoder2)'],
  ['command-r', 'command-r (Command-R / Cohere)'],
  ['default', 'default (SentencePiece)'],
];
const WIZARD_OUTTYPES = [
  ['F16', 'F16 — qualità massima, ~2 byte/param (consigliato)'],
  ['Q8_0', 'Q8_0 — quasi senza perdita, ~1,06 byte/param'],
  ['Q4_0', 'Q4_0 — molto compatto, ~0,56 byte/param'],
  ['BF16', 'BF16 — bfloat16, 2 byte/parametro'],
  ['F32', 'F32 — nessuna compressione, 4 byte/parametro'],
];
const WIZARD_STEPS = {
  convert: ['Operazione', 'Sorgente', 'Parametri', 'Conversione', 'Fine'],
  train: ['Operazione', 'Configura', 'Riepilogo', 'Addestramento', 'Fine'],
  use: ['Operazione', 'Modello', 'Azione', 'Risultato'],
};

function defaultWizardState() {
  return {
    op: null, step: 1,
    convert: {
      hf_dir: '', info: null, inspecting: false, error: null, repo: '', downloadJobId: null,
      name: '', nameAuto: true, outtype: 'F16', pre_type: '', jobId: null, result: null,
    },
    train: {
      mode: 'lora', dataset_text: '', datasetStats: null, savedName: '',
      lora: { base_model: '', output_name: 'modello-wizard', epochs: 1, max_steps: 0, lr: 0.0002 },
      tiny: { output_name: 'tiny-wizard', steps: 500, vocab_size: 1024, corpus: DEFAULT_TINY_CORPUS },
      jobId: null, result: null,
    },
    use: { modelId: null, hfPath: null, search: '', filter: 'all', action: null, result: null, fallbackBase: '' },
  };
}

function _wizInt(v, def, lo, hi) {
  const n = parseInt(v, 10);
  return isNaN(n) ? def : Math.max(lo, Math.min(hi, n));
}
function _wizFloat(v, def, lo, hi) {
  const n = parseFloat(v);
  return isNaN(n) ? def : Math.max(lo, Math.min(hi, n));
}

async function initWizardPage() {
  await ensureConfig();
  await ensureModels(true);
  try { const r = await api('/api/hf/local'); state.hfLocal = r.dirs || []; } catch { /* ignore */ }
  try { const r = await api('/api/datasets'); state.datasets = r.datasets || []; } catch { /* ignore */ }
  renderWizard();
}

function wizardOutDir() {
  return (state.config && state.config.config && state.config.config.exports_dir) || '~/.lmc/exports';
}
function wizardOutfileName() {
  const wc = state.wizard.convert;
  return `${wizardOutDir()}/${slug((wc.name || '').trim() || 'modello')}-${(wc.outtype || 'F16').toLowerCase()}.gguf`;
}
function updateWizardOutfile() {
  const el = $('#wiz-outfile'); if (el) el.textContent = wizardOutfileName();
}

function renderWizard() {
  const stepper = $('#wizard-stepper'); const body = $('#wizard-body');
  if (!stepper || !body) return;
  const wz = state.wizard;
  if (!wz.op || wz.step === 1) {
    stepper.innerHTML = '';
    body.innerHTML = wizardOpPickerHtml();
    return;
  }
  stepper.innerHTML = wizardStepperHtml();
  let html = '';
  if (wz.op === 'convert') html = wizardConvertHtml();
  else if (wz.op === 'train') html = wizardTrainHtml();
  else if (wz.op === 'use') html = wizardUseHtml();
  body.innerHTML = html;
  if (wz.op === 'use' && wz.step === 2) updateWizardUseList();
  drawSparklines(body);
}

function wizardStepperHtml() {
  const wz = state.wizard; const labels = WIZARD_STEPS[wz.op] || ['Operazione'];
  return labels.map((label, i) => {
    const n = i + 1;
    const cls = n === wz.step ? 'active' : (n < wz.step ? 'done' : '');
    const clickable = n < wz.step;
    return `${i ? '<span class="wizard-step-arrow">→</span>' : ''}<button type="button" class="wizard-step ${cls}" ${clickable ? `data-waction="wizard-goto" data-step="${n}"` : 'disabled'}><span class="wz-num">${n < wz.step ? '✓' : n}</span>${esc(label)}</button>`;
  }).join('');
}

function wizardOpPickerHtml() {
  const ops = [
    { op: 'convert', icon: 'wand', cls: 'q-purple', title: 'Converti in GGUF',
      desc: 'Trasforma un modello Hugging Face (cartella locale, addestrato da te o scaricato dall\'Hub) in un file GGUF pronto per LM Studio e Ollama, con la quantizzazione che preferisci.',
      meta: '5 passi · F16 · Q8_0 · Q4_0 · BF16 · F32' },
    { op: 'train', icon: 'bolt', cls: 'q-teal', title: 'Addestra un modello',
      desc: 'Fine-tuning LoRA di un modello Hugging Face oppure modello demo da zero con il tuo dataset, e poi conversione guidata in GGUF.',
      meta: '5 passi · LoRA o tiny · dataset JSONL' },
    { op: 'use', icon: 'cube', cls: 'q-blue', title: 'Usa o gestisci un modello',
      desc: 'Scegli un modello o una cartella Hugging Face: ispettore, chat, import in LM Studio, Modelfile Ollama e anche «Continua ad addestrare» (nuovo fine-tuning LoRA).',
      meta: '4 passi · ispeziona · chat · continua ad addestrare · Ollama' },
  ];
  return `<div class="wizard-ops">${ops.map(o => `
    <button type="button" class="wizard-op-card" data-waction="wizard-pick-op" data-op="${o.op}">
      <div class="mode-ico ${o.cls}">${icon(o.icon)}</div>
      <b>${o.title}</b>
      <p>${o.desc}</p>
      <em>${o.meta}</em>
    </button>`).join('')}</div>
    <div class="card wizard-card" style="margin-top:16px">
      <div class="card-title" style="margin-bottom:6px">Scorciatoie</div>
      <p class="muted small" style="margin:0 0 12px">Preferisci un controllo manuale? Ogni passaggio del wizard chiama le stesse API delle pagine dedicate.</p>
      <div class="wizard-result-actions" style="margin-top:0">
        <a class="btn btn-ghost btn-sm" href="#/create">${icon('wand')}Crea &amp; Converti</a>
        <a class="btn btn-ghost btn-sm" href="#/train">${icon('bolt')}Addestra</a>
        <a class="btn btn-ghost btn-sm" href="#/models">${icon('cube')}Modelli</a>
      </div>
    </div>`;
}

/* ------------------------------ Wizard: Converti ------------------------------ */
function wizardHfInfoHtml(info) {
  if (!info) return '';
  if (!info.exists) return `<div class="banner banner-error" style="margin-top:12px">${icon('alert')}<span>Cartella non trovata: ${esc(info.path || '')}</span></div>`;
  const c = info.config || {};
  const ok = info.valid && info.supported;
  const banner = ok
    ? `<div class="banner banner-success" style="margin:0">${icon('check')}<span>Modello convertibile: <b>${esc(info.model_type)}</b> → architettura GGUF <b>${esc(info.gguf_architecture || '—')}</b>${info.architecture_label ? ` (${esc(info.architecture_label)})` : ''}</span></div>`
    : `<div class="banner banner-error" style="margin:0">${icon('alert')}<span>${esc((info.errors || []).join(' · ') || 'Modello non convertibile')}</span></div>`;
  const nLayers = c.num_hidden_layers ?? c.n_layer ?? c.n_layers ?? c.num_layers;
  const hidden = c.hidden_size ?? c.n_embd ?? c.d_model ?? c.dim;
  const nHeads = c.num_attention_heads ?? c.n_head ?? c.n_heads ?? c.num_heads;
  const nKv = c.num_key_value_heads ?? c.num_kv_heads ?? c.n_kv_heads;
  const nCtx = c.max_position_embeddings ?? c.n_positions ?? c.max_seq_len ?? c.n_ctx ?? c.seq_length ?? c.d_model;
  const stats = [
    ['Parametri', info.parameter_label || '—'], ['Tensori', fmtNum(info.tensor_count)], ['Tipo', info.model_type || '—'],
    ['Layer', nLayers ?? '—'], ['Hidden', hidden ?? '—'], ['Head / KV', `${nHeads ?? '—'} / ${nKv ?? nHeads ?? '—'}`],
    ['Contesto', nCtx ? fmtNum(nCtx) : '—'], ['Vocabolario', c.vocab_size ? fmtNum(c.vocab_size) : '—'],
    ['Chat template', info.has_chat_template ? 'sì' : 'no'], ['Tokenizer', info.has_tokenizer ? 'presente' : 'assente'],
  ];
  return `<div class="info-card">${banner}<div class="info-grid">${stats.map(([k, v]) => `<div class="stat"><span class="stat-label">${esc(k)}</span><span class="stat-value">${esc(v)}</span></div>`).join('')}</div></div>`;
}

function wizardConvertHtml() {
  const wz = state.wizard;
  if (wz.step === 2) return wizardConvertSourceHtml();
  if (wz.step === 3) return wizardConvertParamsHtml();
  if (wz.step === 4) return wizardConvertRunningHtml();
  if (wz.step === 5) return wizardConvertDoneHtml();
  return '';
}

function wizardDownloadBoxHtml() {
  const dj = state.wizard.convert.downloadJobId ? state.jobs[state.wizard.convert.downloadJobId] : null;
  return dj ? jobCardHtml(dj) : '';
}

function wizardConvertSourceHtml() {
  const wc = state.wizard.convert;
  const local = state.hfLocal || [];
  const infoHtml = wc.error
    ? `<div class="banner banner-error" style="margin-top:12px">${icon('alert')}<span>${esc(wc.error)}</span></div>`
    : wc.inspecting ? `<div class="wizard-spinner">${icon('refresh')}Ispezione della cartella…</div>`
    : wizardHfInfoHtml(wc.info);
  const ready = !!(wc.info && wc.info.valid && wc.info.supported);
  return `
  <div class="card wizard-card">
    <div class="card-title">1 · Scegli la sorgente Hugging Face</div>
    <div class="wizard-card-sub">Usa una cartella già presente sul disco (download, run di addestramento o tuo modello) oppure scaricane una dall'Hub.</div>
    <div class="field">
      <label for="wiz-hf-dir">Cartella del modello (config.json + safetensors + tokenizer)</label>
      <div class="input-row">
        <input id="wiz-hf-dir" class="input mono" type="text" placeholder="/percorso/del/modello oppure ~/.lmc/hf/Qwen--Qwen2.5-0.5B-Instruct" value="${esc(wc.hf_dir)}">
        <button class="btn btn-primary" type="button" data-waction="wizard-inspect-hf">${icon('eye')}Ispeziona</button>
      </div>
      <div class="hint">Sono supportate 30 architetture transformer (Llama/Mistral, Qwen2/3, GPT-2, Falcon, Gemma, Phi, T5, BERT, MoE...).</div>
    </div>
    <div id="wizard-hf-info">${infoHtml}</div>
    ${local.length ? `<hr class="sep"><div class="sub-title">Cartelle HF locali</div>
    <div class="local-list">${local.map(d => `<button type="button" class="local-item" data-waction="wizard-pick-hf" data-path="${esc(d.path)}" title="${esc(d.path)}">${icon('cube')}<b>${esc(d.name)}</b><span class="badge ${d.origin === 'training' ? 'badge-teal' : 'badge-purple'}">${d.origin === 'training' ? 'addestrato' : 'download'}</span><span>${esc(d.parameter_label || d.model_type || '')}</span></button>`).join('')}</div>` : ''}
  </div>
  <div class="card wizard-card">
    <div class="card-title">Oppure scarica dall'Hub Hugging Face</div>
    <div class="wizard-card-sub">Scarica config, tokenizer e pesi safetensors nella cartella dati di LMC; al termine la cartella viene selezionata automaticamente.</div>
    <div class="input-row">
      <input id="wiz-repo" class="input mono" type="text" placeholder="es. Qwen/Qwen2.5-0.5B-Instruct" value="${esc(wc.repo)}">
      <button class="btn btn-ghost" type="button" data-waction="wizard-start-download" ${wc.downloadJobId ? 'disabled' : ''}>${icon('download')}Scarica</button>
    </div>
    <div id="wizard-download-box" style="margin-top:12px">${wizardDownloadBoxHtml()}</div>
  </div>
  <div class="wizard-actions">
    <button class="btn btn-ghost" type="button" data-waction="wizard-goto" data-step="1">Indietro</button>
    <div class="wizard-next-hint">${ready ? 'Sorgente pronta: continua con i parametri.' : 'Ispeziona una cartella valida per continuare.'}</div>
    <button class="btn btn-primary" type="button" data-waction="wizard-conv-next" ${ready ? '' : 'disabled'}>Avanti ${icon('arrow')}</button>
  </div>`;
}

function wizardConvertParamsHtml() {
  const wc = state.wizard.convert; const info = wc.info || {};
  return `
  <div class="card wizard-card">
    <div class="card-title">2 · Parametri di conversione</div>
    <div class="wizard-card-sub">Sorgente: <code>${esc(wc.hf_dir)}</code>${info.gguf_architecture ? ` → architettura GGUF <b>${esc(info.gguf_architecture)}</b>` : ''}</div>
    <div class="field"><label for="wiz-conv-name">Nome modello</label><input id="wiz-conv-name" class="input" type="text" value="${esc(wc.name)}" placeholder="es. qwen2.5-0.5b-istruito"></div>
    <div class="field"><label for="wiz-conv-outtype">Quantizzazione</label>
      <select id="wiz-conv-outtype" class="input">${WIZARD_OUTTYPES.map(([v, l]) => `<option value="${v}" ${wc.outtype === v ? 'selected' : ''}>${esc(l)}</option>`).join('')}</select>
      <div class="hint">Norme e bias restano sempre in F32, come nella conversione ufficiale llama.cpp.</div>
    </div>
    <div class="field"><label for="wiz-conv-pre">Pre-tokenizer (avanzato)</label>
      <select id="wiz-conv-pre" class="input">${WIZARD_PRE_OPTIONS.map(([v, l]) => `<option value="${esc(v)}" ${wc.pre_type === v ? 'selected' : ''}>${esc(l)}</option>`).join('')}</select>
      <div class="hint">Lascia «Automatico» per rilevarlo dal modello.</div>
    </div>
    <div class="field"><label>File di output</label><div class="outfile mono" id="wiz-outfile">${esc(wizardOutfileName())}</div></div>
    <div class="wizard-actions">
      <button class="btn btn-ghost" type="button" data-waction="wizard-goto" data-step="2">Indietro</button>
      <button class="btn btn-primary" type="button" data-waction="wizard-start-convert">${icon('wand')}Converti in GGUF</button>
    </div>
  </div>`;
}

function wizardConvertRunningHtml() {
  const wc = state.wizard.convert; const job = state.jobs[wc.jobId];
  if (!job) return `<div class="card wizard-card"><div class="wizard-spinner">${icon('refresh')}Avvio della conversione…</div></div>`;
  const active = job.status === 'running' || job.status === 'queued';
  return `
  <div class="card wizard-card">
    <div class="card-title">3 · Conversione in corso</div>
    <div class="wizard-card-sub">La conversione gira in background sul tuo computer: puoi seguire l'avanzamento e i log qui sotto.</div>
    <div id="wizard-job-box">${jobCardHtml(job)}</div>
  </div>
  <div class="wizard-actions">
    <button class="btn btn-ghost" type="button" data-waction="wizard-goto" data-step="3" ${active ? 'disabled' : ''}>Indietro</button>
    <div class="wizard-next-hint">${active ? 'Attendi il completamento (oppure annulla dal riquadro del job).' : 'La conversione non è andata a buon fine: torna indietro e riprova.'}</div>
    <span></span>
  </div>`;
}

function wizardConvertDoneHtml() {
  const r = state.wizard.convert.result || {}; const model = state.models.find(m => m.id === r.model_id);
  return `
  <div class="card wizard-card">
    <div class="banner banner-success" style="margin-bottom:14px">${icon('check')}<span>Conversione completata: <b>${esc(r.output_name || 'modello')}</b> è pronto.</span></div>
    <div class="result-grid">
      <div class="result-stat"><span>File</span><b class="mono" style="font-size:12.5px">${esc(r.output_name || '—')}</b></div>
      <div class="result-stat"><span>Dimensione</span><b>${esc(r.human_size || fmtBytes(r.size_bytes))}</b></div>
      <div class="result-stat"><span>Quantizzazione</span><b>${esc(r.outtype || '—')}</b></div>
      <div class="result-stat"><span>Architettura</span><b>${esc(r.architecture || '—')}</b></div>
      <div class="result-stat"><span>Parametri</span><b>${esc(r.parameter_label || '—')}</b></div>
      <div class="result-stat"><span>Tensori</span><b>${fmtNum(r.tensor_count)}</b></div>
      <div class="result-stat"><span>Tempo</span><b>${r.elapsed_seconds != null ? r.elapsed_seconds + ' s' : '—'}</b></div>
      <div class="result-stat"><span>Chat template</span><b>${r.has_chat_template ? 'presente' : 'assente'}</b></div>
    </div>
    <div class="small muted mono" style="word-break:break-all">${esc(r.export_path || '')}</div>
    ${(r.ignored_tensors || []).length ? `<div class="wizard-note" style="margin-top:8px">Tensori ignorati (${r.ignored_tensors.length}): ${esc(r.ignored_tensors.slice(0, 6).join(', '))}${r.ignored_tensors.length > 6 ? ' …' : ''}</div>` : ''}
    <div class="wizard-result-actions">
      ${r.model_id ? `<button class="btn btn-ghost btn-sm" data-action="inspect-model" data-id="${esc(r.model_id)}">${icon('eye')}Ispeziona GGUF</button>` : ''}
      ${r.model_id ? `<button class="btn btn-ghost btn-sm" data-action="import-lmstudio" data-id="${esc(r.model_id)}">${icon('download')}Importa in LM Studio</button>` : ''}
      ${r.model_id ? `<button class="btn btn-primary btn-sm" data-action="open-ollama" data-id="${esc(r.model_id)}">${icon('terminal')}Modelfile / Ollama</button>` : ''}
      ${r.model_id && model && model.chat ? `<button class="btn btn-ghost btn-sm" data-action="chat-model" data-id="${esc(r.model_id)}">${icon('chat')}Apri chat</button>` : ''}
      ${state.wizard.convert.hf_dir && state.wizard.convert.info && state.wizard.convert.info.valid ? `<button class="btn btn-ghost btn-sm" type="button" data-waction="wizard-continue-hf" data-path="${esc(state.wizard.convert.hf_dir)}">${icon('bolt')}Continua ad addestrare</button>` : ''}
    </div>
  </div>
  <div class="wizard-actions">
    <button class="btn btn-ghost" type="button" data-waction="wizard-reset">${icon('refresh')}Nuovo wizard</button>
    <a class="btn btn-ghost" href="#/models">${icon('cube')}Vai ai modelli</a>
  </div>`;
}

/* ------------------------------ Wizard: Addestra ------------------------------ */
function wizardTrainHtml() {
  const wz = state.wizard;
  if (wz.step === 2) return wizardTrainConfigHtml();
  if (wz.step === 3) return wizardTrainSummaryHtml();
  if (wz.step === 4) return wizardTrainRunningHtml();
  if (wz.step === 5) return wizardTrainDoneHtml();
  return '';
}

function wizardDsStatsHtml(stats) {
  if (!stats) return '';
  if (stats.errors) {
    return `<div class="banner banner-error" style="margin-top:12px">${icon('alert')}<span>${stats.errors} righe con errori: ${esc((stats.error_details || []).slice(0, 3).map(e => `riga ${e.line}: ${e.error}`).join(' · '))}</span></div>`;
  }
  return `<div class="info-card" style="margin-top:12px"><div class="info-grid">
    <div class="stat"><span class="stat-label">Esempi validi</span><span class="stat-value">${fmtNum(stats.examples)}</span></div>
    <div class="stat"><span class="stat-label">Conversazioni / testi</span><span class="stat-value">${fmtNum(stats.chat_examples)} / ${fmtNum(stats.text_examples)}</span></div>
    <div class="stat"><span class="stat-label">Messaggi</span><span class="stat-value">${fmtNum(stats.messages)}</span></div>
    <div class="stat"><span class="stat-label">Token stimati</span><span class="stat-value">≈ ${fmtNum(stats.approx_tokens)}</span></div>
  </div></div>`;
}

function wizardTrainConfigHtml() {
  const wt = state.wizard.train;
  const ds = state.datasets || [];
  return `
  <div class="card wizard-card">
    <div class="card-title">1 · Dataset di istruzione</div>
    <div class="wizard-card-sub">Un esempio JSON per riga in formato chat (<code>messages</code>), <code>prompt/response</code>, <code>instruction/output</code> o <code>text</code>.</div>
    <div class="wizard-toolbar">
      <button class="btn btn-ghost btn-sm" type="button" data-waction="wizard-train-example">${icon('spark')}Carica esempio</button>
      <select id="wiz-ds-saved" class="input" style="max-width:300px"><option value="">— dataset salvati —</option>${ds.map(d => `<option value="${esc(d.name)}" ${wt.savedName === d.name ? 'selected' : ''}>${esc(d.name)} · ${esc(d.size_human || '')}</option>`).join('')}</select>
      <button class="btn btn-ghost btn-sm" type="button" data-waction="wizard-train-load-ds">Carica</button>
      <button class="btn btn-ghost btn-sm" type="button" data-waction="wizard-train-validate">${icon('check')}Analizza</button>
    </div>
    <textarea id="wiz-ds-text" class="input mono ds-textarea" spellcheck="false" placeholder='{"messages":[{"role":"user","content":"Ciao!"},{"role":"assistant","content":"Ciao, come posso aiutarti?"}]}'>${esc(wt.dataset_text)}</textarea>
    <div id="wiz-ds-stats">${wizardDsStatsHtml(wt.datasetStats)}</div>
  </div>
  <div class="card wizard-card">
    <div class="card-title">2 · Modalità di addestramento</div>
    <div class="wizard-mode-cards">
      <button type="button" class="wizard-action-card ${wt.mode === 'lora' ? 'selected' : ''}" data-waction="wizard-train-mode" data-mode="lora">
        <div class="mode-ico q-purple">${icon('bolt')}</div>
        <div style="flex:1;min-width:0"><b>LoRA su modello HF</b><span class="wz-desc">Fine-tuning leggero di un modello pre-addestrato (locale o Hub). Ideale per istruzioni reali.</span></div>
        <span class="wizard-radio-dot"></span>
      </button>
      <button type="button" class="wizard-action-card ${wt.mode === 'tiny' ? 'selected' : ''}" data-waction="wizard-train-mode" data-mode="tiny">
        <div class="mode-ico q-teal">${icon('spark')}</div>
        <div style="flex:1;min-width:0"><b>Da zero (tiny, demo)</b><span class="wz-desc">Addestra in pochi secondi un mini-Llama con tokenizer BPE: perfetto per provare l'intera pipeline.</span></div>
        <span class="wizard-radio-dot"></span>
      </button>
    </div>
    <div id="wiz-lora-fields" ${wt.mode !== 'lora' ? 'hidden' : ''}>
      <div class="field">
        <label for="wiz-lora-base">Modello base (repo Hugging Face o cartella locale)</label>
        <input id="wiz-lora-base" class="input mono" type="text" list="wiz-lora-base-list" placeholder="HuggingFaceTB/SmolLM2-135M-Instruct" value="${esc(wt.lora.base_model)}">
        <datalist id="wiz-lora-base-list">
          <option value="HuggingFaceTB/SmolLM2-135M-Instruct"></option>
          <option value="Qwen/Qwen2.5-0.5B-Instruct"></option>
          <option value="Qwen/Qwen3-0.6B"></option>
        </datalist>
        <div class="hint">Scarica il modello al primo uso (serve spazio disco e connessione). Per una cartella locale, incolla il percorso assoluto.</div>
      </div>
      <div class="grid grid-3 gap-sm">
        <div class="field"><label for="wiz-lora-name">Nome output</label><input id="wiz-lora-name" class="input" type="text" value="${esc(wt.lora.output_name)}"></div>
        <div class="field"><label for="wiz-lora-epochs">Epoche</label><input id="wiz-lora-epochs" class="input" type="number" min="1" max="20" value="${esc(wt.lora.epochs)}"></div>
        <div class="field"><label for="wiz-lora-maxsteps">Max step (0 = auto)</label><input id="wiz-lora-maxsteps" class="input" type="number" min="0" value="${esc(wt.lora.max_steps)}"></div>
        <div class="field"><label for="wiz-lora-lr">Learning rate</label><input id="wiz-lora-lr" class="input" type="number" step="0.00001" min="0.000001" value="${esc(wt.lora.lr)}"></div>
      </div>
    </div>
    <div id="wiz-tiny-fields" ${wt.mode !== 'tiny' ? 'hidden' : ''}>
      <div class="grid grid-3 gap-sm">
        <div class="field"><label for="wiz-tiny-name">Nome output</label><input id="wiz-tiny-name" class="input" type="text" value="${esc(wt.tiny.output_name)}"></div>
        <div class="field"><label for="wiz-tiny-steps">Step di training</label><input id="wiz-tiny-steps" class="input" type="number" min="10" max="10000" value="${esc(wt.tiny.steps)}"></div>
        <div class="field"><label for="wiz-tiny-vocab">Vocabolario</label><input id="wiz-tiny-vocab" class="input" type="number" min="300" max="8192" value="${esc(wt.tiny.vocab_size)}"></div>
      </div>
      <div class="field">
        <label for="wiz-tiny-corpus">Corpus di testo aggiuntivo (opzionale, separa i documenti con una riga vuota)</label>
        <textarea id="wiz-tiny-corpus" class="input" rows="4" placeholder="Testo in italiano per addestrare il tokenizer BPE e il modello…">${esc(wt.tiny.corpus)}</textarea>
      </div>
      <div class="hint">Hidden 128, 4 layer, 4 head (2 KV), context 128: valori predefiniti della modalità demo.</div>
    </div>
    <div class="wizard-actions">
      <button class="btn btn-ghost" type="button" data-waction="wizard-goto" data-step="1">Indietro</button>
      <button class="btn btn-primary" type="button" data-waction="wizard-train-next">Avanti ${icon('arrow')}</button>
    </div>
  </div>`;
}

function wizardTrainSummaryHtml() {
  const wt = state.wizard.train; const st = wt.datasetStats || (wt.dataset_text || '').trim().split('\n').filter(l => l.trim()).length;
  const isLora = wt.mode === 'lora';
  const examples = (typeof st === 'object' && st) ? st.examples : null;
  return `
  <div class="card wizard-card">
    <div class="card-title">Riepilogo addestramento</div>
    <div class="wizard-card-sub">Controlla i parametri prima di avviare. L'addestramento gira in background su questo computer.</div>
    <div class="wizard-summary">
      <div class="stat"><span class="stat-label">Modalità</span><span class="stat-value">${isLora ? 'LoRA su modello HF' : 'Da zero (tiny, demo)'}</span></div>
      <div class="stat"><span class="stat-label">Nome output</span><span class="stat-value">${esc(isLora ? wt.lora.output_name : wt.tiny.output_name)}</span></div>
      <div class="stat"><span class="stat-label">Esempi dataset</span><span class="stat-value">${examples != null ? fmtNum(examples) : (wt.dataset_text || '').trim() ? fmtNum(st) + ' righe' : 'nessuno'}</span></div>
      ${isLora
        ? `<div class="stat"><span class="stat-label">Modello base</span><span class="stat-value" style="font-size:12.5px;word-break:break-all">${esc(wt.lora.base_model)}</span></div>
           <div class="stat"><span class="stat-label">Epoche / max step</span><span class="stat-value">${esc(wt.lora.epochs)} / ${Number(wt.lora.max_steps) > 0 ? esc(wt.lora.max_steps) : 'auto'}</span></div>
           <div class="stat"><span class="stat-label">Learning rate</span><span class="stat-value">${esc(wt.lora.lr)}</span></div>
           <div class="stat"><span class="stat-label">LoRA</span><span class="stat-value">r 16 · alpha 32</span></div>
           <div class="stat"><span class="stat-label">Batch / accumulo</span><span class="stat-value">1 × 4 · seq 512</span></div>`
        : `<div class="stat"><span class="stat-label">Step di training</span><span class="stat-value">${esc(wt.tiny.steps)}</span></div>
           <div class="stat"><span class="stat-label">Vocabolario</span><span class="stat-value">${esc(wt.tiny.vocab_size)}</span></div>
           <div class="stat"><span class="stat-label">Architettura</span><span class="stat-value">Llama hidden 128 · 4 layer</span></div>
           <div class="stat"><span class="stat-label">Batch / lr</span><span class="stat-value">8 · 0.003 · seq 128</span></div>`}
    </div>
    <div class="wizard-note" style="margin-top:12px">Il risultato (cartella Hugging Face) verrà salvata in <code>${esc((state.config && state.config.config && state.config.config.training_dir) || '~/.lmc/training')}/&lt;nome&gt;-&lt;data&gt;/hf_model</code>.</div>
    <div class="wizard-actions">
      <button class="btn btn-ghost" type="button" data-waction="wizard-goto" data-step="2">Indietro</button>
      <button class="btn btn-primary" type="button" data-waction="wizard-start-train">${icon('bolt')}Avvia addestramento</button>
    </div>
  </div>`;
}

function wizardTrainRunningHtml() {
  const wt = state.wizard.train; const job = state.jobs[wt.jobId];
  if (!job) return `<div class="card wizard-card"><div class="wizard-spinner">${icon('refresh')}Avvio dell'addestramento…</div></div>`;
  const active = job.status === 'running' || job.status === 'queued';
  return `
  <div class="card wizard-card">
    <div class="card-title">Addestramento in corso</div>
    <div class="wizard-card-sub">Segui l'avanzamento, la loss e i log qui sotto: il job continua anche se cambi pagina.</div>
    <div id="wizard-job-box">${jobCardHtml(job)}</div>
  </div>
  <div class="wizard-actions">
    <button class="btn btn-ghost" type="button" data-waction="wizard-goto" data-step="2" ${active ? 'disabled' : ''}>Indietro</button>
    <div class="wizard-next-hint">${active ? 'Attendi il completamento (oppure annulla dal riquadro del job).' : 'Addestramento non completato: torna indietro e riprova.'}</div>
    <span></span>
  </div>`;
}

function wizardTrainDoneHtml() {
  const wt = state.wizard.train; const r = wt.result || {};
  const losses = r.losses || [];
  const spark = losses.length > 1 ? `<canvas class="sparkline" data-job-spark="${esc(wt.jobId)}"></canvas>` : '';
  return `
  <div class="card wizard-card">
    <div class="banner banner-success" style="margin-bottom:14px">${icon('check')}<span>Addestramento completato: modello pronto${r.convertible ? ' per la conversione in GGUF' : ''}.</span></div>
    <div class="result-grid">
      <div class="result-stat"><span>Loss</span><b>${r.first_loss != null ? r.first_loss + ' → ' + r.final_loss : '—'}</b></div>
      <div class="result-stat"><span>Step</span><b>${fmtNum(r.steps)}</b></div>
      <div class="result-stat"><span>${r.mode === 'tiny' ? 'Parametri' : 'Parametri LoRA'}</span><b>${r.mode === 'tiny' ? esc(r.parameter_label || fmtNum(r.parameter_count)) : fmtNum(r.trainable_params)}</b></div>
      <div class="result-stat"><span>Esempi</span><b>${fmtNum(r.dataset_examples)}</b></div>
      <div class="result-stat"><span>Device</span><b>${esc(r.device || '—')}</b></div>
      <div class="result-stat"><span>Tempo</span><b>${r.elapsed_seconds != null ? r.elapsed_seconds + ' s' : '—'}</b></div>
    </div>
    ${spark}
    ${r.merge_error ? `<div class="banner banner-warn" style="margin-bottom:10px">${icon('alert')}<span>Merge non riuscito: ${esc(r.merge_error)}</span></div>` : ''}
    <div class="small muted mono" style="word-break:break-all">${esc(r.hf_model_dir || r.run_dir || '')}</div>
    <div class="wizard-result-actions">
      ${r.hf_model_dir && r.convertible ? `<button class="btn btn-primary btn-sm" type="button" data-waction="wizard-train-to-convert">${icon('wand')}Converti in GGUF con il wizard</button>` : ''}
      ${r.hf_model_dir && r.convertible ? `<button class="btn btn-ghost btn-sm" type="button" data-waction="wizard-continue-result">${icon('bolt')}Continua ad addestrare</button>` : ''}
      <button class="btn btn-ghost btn-sm" type="button" data-action="show-path" data-path="${esc(r.run_dir || '')}">${icon('terminal')}Cartella run</button>
    </div>
  </div>
  <div class="wizard-actions">
    <button class="btn btn-ghost" type="button" data-waction="wizard-reset">${icon('refresh')}Nuovo wizard</button>
    <a class="btn btn-ghost" href="#/train">${icon('bolt')}Vai ad Addestra</a>
  </div>`;
}

function wizardTrainSyncDom() {
  const wt = state.wizard.train; const v = id => { const el = document.getElementById(id); return el ? el.value : null; };
  const ds = v('wiz-ds-text'); if (ds !== null) wt.dataset_text = ds;
  const saved = v('wiz-ds-saved'); if (saved !== null) wt.savedName = saved;
  const b = v('wiz-lora-base'); if (b !== null) wt.lora.base_model = b;
  const ln = v('wiz-lora-name'); if (ln !== null) wt.lora.output_name = ln;
  const le = v('wiz-lora-epochs'); if (le !== null) wt.lora.epochs = le;
  const lm = v('wiz-lora-maxsteps'); if (lm !== null) wt.lora.max_steps = lm;
  const ll = v('wiz-lora-lr'); if (ll !== null) wt.lora.lr = ll;
  const tn = v('wiz-tiny-name'); if (tn !== null) wt.tiny.output_name = tn;
  const ts = v('wiz-tiny-steps'); if (ts !== null) wt.tiny.steps = ts;
  const tv = v('wiz-tiny-vocab'); if (tv !== null) wt.tiny.vocab_size = tv;
  const tc = v('wiz-tiny-corpus'); if (tc !== null) wt.tiny.corpus = tc;
}

function wizardTrainPayload() {
  wizardTrainSyncDom();
  const wt = state.wizard.train; const ds = (wt.dataset_text || '').trim();
  if (wt.mode === 'lora') {
    if (!String(wt.lora.base_model || '').trim()) return { error: 'Indica il modello base per la LoRA.' };
    if (!ds) return { error: 'Inserisci o carica un dataset JSONL.' };
    return {
      payload: {
        mode: 'lora', dataset_text: wt.dataset_text,
        output_name: String(wt.lora.output_name || '').trim() || 'modello-wizard',
        base_model: String(wt.lora.base_model || '').trim(),
        epochs: _wizInt(wt.lora.epochs, 1, 1, 20), max_steps: _wizInt(wt.lora.max_steps, 0, 0, 10000),
        lr: _wizFloat(wt.lora.lr, 0.0002, 1e-6, 1), batch_size: 1, grad_accum: 4, max_seq_len: 512,
        lora_r: 16, lora_alpha: 32, device: 'auto', seed: 42, mask_prompt: true,
      },
    };
  }
  const corpus = (wt.tiny.corpus || '').trim();
  if (!ds && !corpus) return { error: 'Serve un dataset oppure un corpus di testo.' };
  return {
    payload: {
      mode: 'tiny', dataset_text: wt.dataset_text, corpus: wt.tiny.corpus || '',
      output_name: String(wt.tiny.output_name || '').trim() || 'tiny-wizard',
      vocab_size: _wizInt(wt.tiny.vocab_size, 1024, 300, 8192), max_steps: _wizInt(wt.tiny.steps, 500, 10, 10000),
      batch_size: 8, lr: 0.003, hidden_size: 128, layers: 4, heads: 4, kv_heads: 2, max_seq_len: 128, seed: 42,
    },
  };
}

/* ------------------------------ Wizard: Usa / gestisci ------------------------------ */
function wizardUseHtml() {
  const wz = state.wizard;
  if (wz.step === 2) return wizardUseModelsHtml();
  if (wz.step === 3) return wizardUseActionsHtml();
  if (wz.step === 4) return wizardUseResultHtml();
  return '';
}

function wizardUseModelsHtml() {
  const wu = state.wizard.use;
  const ready = !!(wu.hfPath || (wu.modelId && (state.models || []).some(m => m.id === wu.modelId)));
  const hf = state.hfLocal || [];
  return `
  <div class="card wizard-card">
    <div class="card-title">1 · Scegli un modello</div>
    <div class="wizard-card-sub">${(state.models || []).length} modelli GGUF disponibili tra LM Studio, Ollama ed export locali LMC. Per continuare ad addestrare un modello puoi selezionare anche una cartella Hugging Face qui sotto.</div>
    <div class="wizard-toolbar">
      <div class="search-box">${icon('eye')}<input id="wiz-model-search" type="search" placeholder="Cerca per nome, architettura, quantizzazione…" value="${esc(wu.search)}"></div>
      <div class="chips">
        ${[['all', 'Tutti'], ['lm-studio', 'LM Studio'], ['ollama', 'Ollama'], ['locale', 'Locali LMC']].map(([k, l]) => `<button type="button" class="chip ${wu.filter === k ? 'active' : ''}" data-waction="wizard-use-filter" data-filter="${k}">${l}</button>`).join('')}
      </div>
      <span class="muted small" id="wiz-model-count" style="margin-left:auto"></span>
    </div>
    <div id="wiz-model-list" class="wizard-list"></div>
    ${hf.length ? `<hr class="sep">
    <div class="sub-title">Cartelle Hugging Face addestrabili</div>
    <div class="wizard-card-sub" style="margin-bottom:8px">Modelli HF locali (addestrati con LMC o scaricati dall'Hub): puoi continuare ad addestrarli con LoRA, ispezionarli o convertirli in GGUF.</div>
    <div class="wizard-list" id="wiz-hf-list">
      ${hf.map(d => {
        const hfName = d.name || d.path.split('/').filter(Boolean).pop() || 'modello-hf';
        const usable = d.valid !== false && d.supported !== false;
        return `<button type="button" class="wizard-item ${wu.hfPath === d.path ? 'selected' : ''}" data-waction="wizard-pick-hf-item" data-path="${esc(d.path)}">
          <div class="mode-ico q-teal" style="width:30px;height:30px;border-radius:9px">${icon('bolt')}</div>
          <div class="wz-item-main"><b>${esc(hfName)}</b><span class="wz-sub">${esc(d.path)}</span></div>
          <div class="wz-meta">
            <span class="badge ${d.origin === 'training' ? 'badge-teal' : 'badge-purple'}">${d.origin === 'training' ? 'addestrato' : 'download'}</span>
            ${d.model_type ? `<span class="badge badge-neutral">${esc(d.model_type)}</span>` : ''}
            ${d.parameter_label ? `<span class="badge badge-neutral">${esc(d.parameter_label)}</span>` : ''}
            ${usable ? '' : '<span class="badge badge-yellow">non convertibile</span>'}
          </div>
        </button>`;
      }).join('')}
    </div>` : ''}
  </div>
  <div class="wizard-actions">
    <button class="btn btn-ghost" type="button" data-waction="wizard-goto" data-step="1">Indietro</button>
    <div class="wizard-next-hint">${wu.hfPath ? 'Cartella Hugging Face selezionata: puoi continuare ad addestrarla.' : 'Seleziona un modello GGUF o una cartella Hugging Face.'}</div>
    <button class="btn btn-primary" type="button" data-waction="wizard-use-next" ${ready ? '' : 'disabled'}>Avanti ${icon('arrow')}</button>
  </div>`;
}

function updateWizardUseList() {
  const box = $('#wiz-model-list'); if (!box) return;
  const wu = state.wizard.use; const models = state.models || [];
  const q = (wu.search || '').trim().toLowerCase();
  const list = models.filter(m => {
    if (wu.filter !== 'all' && m.source !== wu.filter) return false;
    if (!q) return true;
    return [m.name, m.display_name, m.architecture, m.quantization, m.params, m.source_label].some(x => String(x || '').toLowerCase().includes(q));
  });
  const cnt = $('#wiz-model-count'); if (cnt) cnt.textContent = `${list.length} di ${models.length} modelli`;
  if (!list.length) {
    box.innerHTML = `<div class="empty-inline">Nessun modello corrisponde al filtro. <a class="link" href="#/create">Crea un GGUF</a></div>`;
    return;
  }
  box.innerHTML = list.map(m => `
    <button type="button" class="wizard-item ${wu.modelId === m.id ? 'selected' : ''}" data-waction="wizard-pick-model" data-id="${esc(m.id)}">
      ${sourceBadge(m.source)}
      <div class="wz-item-main">
        <b>${esc(m.display_name || m.name)}</b>
        <span class="wz-sub">${esc(m.architecture || '—')} · ${esc(m.quantization || '—')} · ${esc(m.size_human || '—')}${m.path ? ' · ' + esc(m.path) : ''}</span>
      </div>
      <div class="wz-meta">
        ${m.params ? `<span class="badge badge-neutral">${esc(m.params)}</span>` : ''}
        ${m.embedding ? '<span class="badge badge-neutral">embedding</span>' : (m.chat ? '<span class="badge badge-green">chat</span>' : '<span class="badge badge-yellow">no chat</span>')}
        ${m.managed ? '<span class="badge badge-purple">export LMC</span>' : ''}
      </div>
    </button>`).join('');
}

function wizardUseActionsHtml() {
  const wu = state.wizard.use;
  if (wu.hfPath) {
    const d = (state.hfLocal || []).find(x => x.path === wu.hfPath) || { path: wu.hfPath, name: wu.hfPath.split('/').filter(Boolean).pop() || 'modello-hf' };
    const hfName = d.name || wu.hfPath.split('/').filter(Boolean).pop() || 'modello-hf';
    const actions = [
      { key: 'continue', icon: 'bolt', cls: 'q-teal', title: 'Continua ad addestrare', desc: 'Avvia un nuovo fine-tuning LoRA partendo da questa cartella Hugging Face, con un nuovo dataset.' },
      { key: 'inspect-hf', icon: 'eye', cls: 'q-purple', title: 'Ispeziona modello HF', desc: 'Controlla architettura, tokenizer, parametri, chat template e validità per la conversione.' },
    ];
    if (d.supported !== false) actions.push({ key: 'convert-hf', icon: 'wand', cls: 'q-purple', title: 'Converti in GGUF', desc: 'Apri il wizard di conversione con questa cartella già selezionata.' });
    return `
  <div class="card wizard-card">
    <div class="card-title">Cartella Hugging Face selezionata</div>
    <div class="info-card" style="margin-top:0">
      <div style="display:flex;gap:9px;align-items:center;flex-wrap:wrap">
        <span class="badge ${d.origin === 'training' ? 'badge-teal' : 'badge-purple'}">${d.origin === 'training' ? 'addestrato' : 'download'}</span>
        <b>${esc(hfName)}</b>
        ${d.model_type ? `<span class="badge badge-neutral">${esc(d.model_type)}</span>` : ''}
        ${d.parameter_label ? `<span class="badge badge-neutral">${esc(d.parameter_label)}</span>` : ''}
      </div>
      <div class="small muted mono" style="word-break:break-all">${esc(wu.hfPath)}</div>
      ${(d.errors || []).length ? `<div class="row-error">${esc((d.errors || []).join(' · '))}</div>` : ''}
    </div>
    <div class="card-title" style="margin-top:18px">2 · Scegli l'operazione</div>
    <div class="wizard-card-sub">Seleziona cosa vuoi fare con questa cartella Hugging Face.</div>
    <div class="wizard-action-grid">
      ${actions.map(a => `<button type="button" class="wizard-action-card ${wu.action === a.key ? 'selected' : ''}" data-waction="wizard-pick-use-action" data-uaction="${a.key}">
        <div class="mode-ico ${a.cls}">${icon(a.icon)}</div>
        <div style="flex:1;min-width:0"><b>${a.title}</b><span class="wz-desc">${a.desc}</span></div>
        <span class="wizard-radio-dot"></span>
      </button>`).join('')}
    </div>
  </div>
  <div class="wizard-actions">
    <button class="btn btn-ghost" type="button" data-waction="wizard-goto" data-step="2">Indietro</button>
    <button class="btn btn-primary" type="button" data-waction="wizard-run-use" ${wu.action ? '' : 'disabled'}>Esegui ${icon('arrow')}</button>
  </div>`;
  }
  const m = (state.models || []).find(x => x.id === wu.modelId);
  if (!m) {
    return `<div class="card wizard-card"><div class="banner banner-error">${icon('alert')}<span>Il modello selezionato non è più disponibile.</span></div>
      <div class="wizard-actions"><button class="btn btn-ghost" type="button" data-waction="wizard-use-another">Scegli un altro modello</button></div></div>`;
  }
  const actions = [
    { key: 'continue', icon: 'bolt', cls: 'q-teal', title: 'Continua ad addestrare', desc: 'Continua il fine-tuning LoRA del modello con nuovi dati (richiede la sorgente Hugging Face).' },
    { key: 'inspect', icon: 'eye', cls: 'q-purple', title: 'Ispeziona GGUF', desc: 'Metadati, iperparametri, tokenizer e tensori del file.' },
  ];
  if (m.chat) actions.push({ key: 'chat', icon: 'chat', cls: 'q-blue', title: 'Chat', desc: 'Apri una conversazione in streaming con questo modello.' });
  if (m.path) actions.push({ key: 'import', icon: 'download', cls: 'q-teal', title: 'Importa in LM Studio', desc: 'Registra il GGUF in LM Studio tramite la CLI lms.' });
  if (m.path) actions.push({ key: 'ollama', icon: 'terminal', cls: 'q-orange', title: 'Modelfile / Ollama', desc: 'Genera il Modelfile e crea il modello in Ollama.' });
  if (m.path) actions.push({ key: 'copy', icon: 'copy', cls: 'q-purple', title: 'Copia percorso file', desc: 'Copia negli appunti il percorso del GGUF.' });
  if (m.managed) actions.push({ key: 'delete', icon: 'trash', cls: 'q-orange', title: 'Elimina export', desc: 'Elimina definitivamente il GGUF dalla cartella export di LMC.', danger: true });
  return `
  <div class="card wizard-card">
    <div class="card-title">Modello selezionato</div>
    <div class="info-card" style="margin-top:0">
      <div style="display:flex;gap:9px;align-items:center;flex-wrap:wrap">
        ${sourceBadge(m.source)}<b>${esc(m.display_name || m.name)}</b>
        ${m.architecture ? `<span class="badge badge-neutral">${esc(m.architecture)}</span>` : ''}
        ${m.quantization ? quantBadge(m.quantization) : ''}
        ${m.params ? `<span class="badge badge-neutral">${esc(m.params)}</span>` : ''}
        ${m.size_human ? `<span class="badge badge-neutral">${esc(m.size_human)}</span>` : ''}
      </div>
      ${m.path ? `<div class="small muted mono" style="word-break:break-all">${esc(m.path)}</div>` : ''}
    </div>
    <div class="card-title" style="margin-top:18px">2 · Scegli l'operazione</div>
    <div class="wizard-card-sub">Seleziona cosa vuoi fare con questo modello.</div>
    <div class="wizard-action-grid">
      ${actions.map(a => `<button type="button" class="wizard-action-card ${wu.action === a.key ? 'selected' : ''} ${a.danger ? 'danger' : ''}" data-waction="wizard-pick-use-action" data-uaction="${a.key}">
        <div class="mode-ico ${a.cls}">${icon(a.icon)}</div>
        <div style="flex:1;min-width:0"><b>${a.title}</b><span class="wz-desc">${a.desc}</span></div>
        <span class="wizard-radio-dot"></span>
      </button>`).join('')}
    </div>
  </div>
  <div class="wizard-actions">
    <button class="btn btn-ghost" type="button" data-waction="wizard-goto" data-step="2">Indietro</button>
    <button class="btn btn-primary" type="button" data-waction="wizard-run-use" ${wu.action ? '' : 'disabled'}>Esegui ${icon('arrow')}</button>
  </div>`;
}

function wizardUseResultHtml() {
  const wu = state.wizard.use; const r = wu.result || {};
  const m = (state.models || []).find(x => x.id === (r.modelId || wu.modelId));
  const name = m ? (m.display_name || m.name) : (r.name || 'modello');
  let inner = '';
  if (r.type === 'inspect') {
    if (r.status === 'busy') inner = `<div class="wizard-spinner">${icon('refresh')}Lettura del file GGUF (memory-mapped)…</div>`;
    else if (r.error) inner = `<div class="banner banner-error">${icon('alert')}<span>${esc(r.error)}</span></div>`;
    else {
      const g = (r.detail && r.detail.gguf) || {}; const gen = g.general || {}; const ar = g.architecture || {}; const f = g.file || {}; const tk = g.tokenizer || {};
      inner = `<div class="banner banner-success">${icon('check')}<span>Modello ispezionato con successo.</span></div>
        <div class="info-grid">
          <div class="stat"><span class="stat-label">Architettura</span><span class="stat-value">${esc(gen.architecture || '—')}</span></div>
          <div class="stat"><span class="stat-label">Quantizzazione</span><span class="stat-value">${esc(gen.quantization || '—')}</span></div>
          <div class="stat"><span class="stat-label">Parametri</span><span class="stat-value">${esc(gen.parameter_label || '—')}</span></div>
          <div class="stat"><span class="stat-label">Dimensione file</span><span class="stat-value">${esc(f.size_human || '—')}</span></div>
          <div class="stat"><span class="stat-label">Context length</span><span class="stat-value">${ar.context_length ? fmtNum(ar.context_length) : '—'}</span></div>
          <div class="stat"><span class="stat-label">Layer / Embedding</span><span class="stat-value">${ar.block_count || '—'} / ${ar.embedding_length || '—'}</span></div>
          <div class="stat"><span class="stat-label">Head / KV</span><span class="stat-value">${ar.head_count || '—'} / ${ar.head_count_kv || '—'}</span></div>
          <div class="stat"><span class="stat-label">Tensori</span><span class="stat-value">${fmtNum(f.tensor_count)}</span></div>
          <div class="stat"><span class="stat-label">Tokenizer</span><span class="stat-value">${esc(tk.model || '—')} · ${fmtNum(tk.token_count)} token</span></div>
          <div class="stat"><span class="stat-label">Chat template</span><span class="stat-value">${tk.has_chat_template ? 'presente' : 'assente'}</span></div>
        </div>`;
    }
  } else if (r.type === 'import') {
    if (r.status === 'busy') inner = `<div class="wizard-spinner">${icon('refresh')}Import in LM Studio in corso…</div>`;
    else if (r.ok) inner = `<div class="banner banner-success">${icon('check')}<span>Modello importato in LM Studio.</span></div><div class="output-box mono ok">${esc(r.output || 'Import completato.')}</div>`;
    else inner = `<div class="banner banner-error">${icon('alert')}<span>Import in LM Studio non riuscito.</span></div><div class="output-box mono err">${esc(r.output || 'Import non riuscito.')}</div>`;
  } else if (r.type === 'delete') {
    if (r.status === 'busy') inner = `<div class="wizard-spinner">${icon('refresh')}Eliminazione del file GGUF…</div>`;
    else if (r.ok) inner = `<div class="banner banner-success">${icon('check')}<span>Export «${esc(r.name || '')}» eliminato.</span></div>`;
    else inner = `<div class="banner banner-error">${icon('alert')}<span>${esc(r.output || 'Eliminazione non riuscita.')}</span></div>`;
  } else if (r.type === 'copy') {
    inner = `<div class="banner banner-success">${icon('check')}<span>Percorso copiato negli appunti.</span></div><div class="small muted mono" style="word-break:break-all">${esc(r.path || '')}</div>`;
  } else if (r.type === 'ollama') {
    inner = `<div class="banner banner-info">${icon('terminal')}<span>La finestra <b>Modelfile / Ollama</b> è aperta: imposta i parametri e premi «Crea in Ollama». Puoi riaprirla quando vuoi.</span></div>`;
  } else if (r.type === 'inspect-hf') {
    if (r.status === 'busy') inner = `<div class="wizard-spinner">${icon('refresh')}Ispezione della cartella Hugging Face…</div>`;
    else if (r.error) inner = `<div class="banner banner-error">${icon('alert')}<span>${esc(r.error)}</span></div>`;
    else inner = `<div class="small muted mono" style="word-break:break-all;margin-bottom:10px">${esc(r.hfPath || '')}</div>${wizardHfInfoHtml(r.info)}`;
  } else if (r.type === 'continue') {
    if (r.status === 'busy') inner = `<div class="wizard-spinner">${icon('refresh')}Ricerca della cartella Hugging Face sorgente…</div>`;
    else {
      const hfLocal = state.hfLocal || [];
      inner = `<div class="banner banner-warn">${icon('alert')}<span>Non ho trovato una cartella Hugging Face sorgente per <b>${esc(r.modelName || name)}</b>. ${esc(r.reason ? 'Dettaglio: ' + r.reason + '.' : 'Il modello è un GGUF senza metadati di conversione (es. modello LM Studio/Ollama).')} Per continuare l'addestramento LoRA servono i pesi originali in formato Hugging Face.</span></div>
        <div class="card-title" style="margin-top:14px">Continua con un modello Hugging Face</div>
        <div class="wizard-card-sub">Indica un repo Hugging Face o una cartella locale da usare come base: il wizard ti porterà nella configurazione dell'addestramento LoRA con questo modello già impostato.</div>
        <div class="input-row">
          <input id="wiz-continue-base" class="input mono" type="text" list="wiz-continue-base-list" placeholder="HuggingFaceTB/SmolLM2-135M-Instruct oppure /percorso/modello" value="${esc(wu.fallbackBase || '')}">
          <button class="btn btn-primary" type="button" data-waction="wizard-continue-base">${icon('bolt')}Continua</button>
        </div>
        <datalist id="wiz-continue-base-list">
          <option value="HuggingFaceTB/SmolLM2-135M-Instruct"></option>
          <option value="Qwen/Qwen2.5-0.5B-Instruct"></option>
          <option value="Qwen/Qwen3-0.6B"></option>
        </datalist>
        ${hfLocal.length ? `<div class="sub-title" style="margin-top:14px">Oppure scegli una cartella HF locale</div>
        <div class="wizard-list" style="max-height:180px">${hfLocal.map(d => `<button type="button" class="wizard-item" data-waction="wizard-continue-hf" data-path="${esc(d.path)}">
          <div class="mode-ico ${d.origin === 'training' ? 'q-teal' : 'q-purple'}" style="width:30px;height:30px;border-radius:9px">${icon('bolt')}</div>
          <div class="wz-item-main"><b>${esc(d.name || d.path.split('/').filter(Boolean).pop() || 'modello-hf')}</b><span class="wz-sub">${esc(d.path)}</span></div>
          <div class="wz-meta"><span class="badge ${d.origin === 'training' ? 'badge-teal' : 'badge-purple'}">${d.origin === 'training' ? 'addestrato' : 'download'}</span>${d.parameter_label ? `<span class="badge badge-neutral">${esc(d.parameter_label)}</span>` : ''}</div>
        </button>`).join('')}</div>` : ''}`;
    }
  }
  const actions = [];
  if (r.type === 'inspect' && r.detail && !r.error) actions.push(`<button class="btn btn-primary btn-sm" type="button" data-action="inspect-model" data-id="${esc(r.modelId)}">${icon('eye')}Apri ispettore completo</button>`);
  if (m && m.chat && ['inspect', 'import', 'ollama'].includes(r.type)) actions.push(`<button class="btn btn-ghost btn-sm" type="button" data-action="chat-model" data-id="${esc(m.id)}">${icon('chat')}Apri chat</button>`);
  if (r.type === 'import' && m && m.path) actions.push(`<button class="btn btn-ghost btn-sm" type="button" data-action="open-ollama" data-id="${esc(m.id)}">${icon('terminal')}Modelfile / Ollama</button>`);
  if (r.type === 'ollama' && m) actions.push(`<button class="btn btn-primary btn-sm" type="button" data-action="open-ollama" data-id="${esc(m.id)}">${icon('terminal')}Riapri Modelfile / Ollama</button>`);
  if (r.type === 'inspect-hf' && r.info && r.info.valid && r.info.supported) {
    actions.push(`<button class="btn btn-primary btn-sm" type="button" data-waction="wizard-continue-hf" data-path="${esc(r.hfPath || '')}">${icon('bolt')}Continua ad addestrare</button>`);
    actions.push(`<button class="btn btn-ghost btn-sm" type="button" data-waction="wizard-open-convert" data-path="${esc(r.hfPath || '')}">${icon('wand')}Converti in GGUF</button>`);
  }
  if (r.type === 'delete' && r.ok) actions.push(`<button class="btn btn-primary btn-sm" type="button" data-waction="wizard-use-another">${icon('cube')}Scegli un altro modello</button>`);
  return `
  <div class="card wizard-card">
    <div class="card-title">Risultato · ${esc(name)}</div>
    <div style="margin-top:12px">${inner}</div>
    ${actions.length ? `<div class="wizard-result-actions">${actions.join('')}</div>` : ''}
  </div>
  <div class="wizard-actions">
    <button class="btn btn-ghost" type="button" data-waction="wizard-reset">${icon('refresh')}Nuovo wizard</button>
    <a class="btn btn-ghost" href="#/models">${icon('cube')}Torna ai modelli</a>
  </div>`;
}

/* ------------------------------ Wizard: azioni e job ------------------------------ */
function wizardSyncConvertDom() {
  const wc = state.wizard.convert; const v = id => { const el = document.getElementById(id); return el ? el.value : null; };
  const dir = v('wiz-hf-dir'); if (dir !== null) wc.hf_dir = dir;
  const repo = v('wiz-repo'); if (repo !== null) wc.repo = repo;
  const name = v('wiz-conv-name'); if (name !== null) { wc.name = name; if (name.trim() === '') wc.nameAuto = true; }
  const out = v('wiz-conv-outtype'); if (out !== null) wc.outtype = out;
  const pre = v('wiz-conv-pre'); if (pre !== null) wc.pre_type = pre;
}

function wizardActiveJobId() {
  const wz = state.wizard;
  if (wz.op === 'convert' && wz.step === 4) return wz.convert.jobId;
  if (wz.op === 'train' && wz.step === 4) return wz.train.jobId;
  return null;
}

function renderWizardJob() {
  const box = $('#wizard-job-box');
  if (box) {
    const id = wizardActiveJobId(); const job = id ? state.jobs[id] : null;
    if (job) { box.innerHTML = jobCardHtml(job); drawSparklines(box); }
  }
  const dbox = $('#wizard-download-box');
  if (dbox && state.wizard.op === 'convert') {
    const dj = state.wizard.convert.downloadJobId ? state.jobs[state.wizard.convert.downloadJobId] : null;
    if (dj) { dbox.innerHTML = jobCardHtml(dj); drawSparklines(dbox); }
  }
}

async function wizardInspectHf(path, opts = {}) {
  const wc = state.wizard.convert;
  path = String(path || '').trim();
  wc.hf_dir = path; wc.info = null; wc.error = null;
  if (!path) { wc.error = 'Inserisci il percorso di una cartella Hugging Face.'; renderWizard(); return; }
  wc.inspecting = true; renderWizard();
  try {
    const info = await api('/api/hf/inspect', { method: 'POST', body: { path } });
    wc.info = info; wc.error = null;
    if (info && info.valid && info.supported) {
      if (wc.nameAuto || !wc.name) {
        const base = String((info.config && info.config._name_or_path) || '').split('/').filter(Boolean).pop()
          || path.split('/').filter(Boolean).pop() || 'modello';
        wc.name = slug(base); wc.nameAuto = true;
      }
      if (opts.autoAdvance) state.wizard.step = 3;
    }
  } catch (e) { wc.error = e.message; }
  wc.inspecting = false;
  renderWizard();
  if (wc.info && wc.info.valid && wc.info.supported && opts.toast !== false) toast('Cartella Hugging Face convertibile', 'success', 2200);
}

async function wizardStartDownload() {
  wizardSyncConvertDom();
  const wc = state.wizard.convert; const repo = (wc.repo || '').trim();
  if (!repo) { toast('Inserisci un repo Hugging Face (es. Qwen/Qwen2.5-0.5B-Instruct)', 'error'); return; }
  try {
    const job = await api('/api/hf/download', { method: 'POST', body: { repo_id: repo } });
    job.logs = job.logs || [];
    state.jobs[job.id] = job; if (!state.jobsOrder.includes(job.id)) state.jobsOrder.unshift(job.id);
    wc.downloadJobId = job.id;
    toast(`Download avviato: ${repo}`, 'info');
    renderWizard(); updateJobsDot(); pollJobsSoon();
  } catch (e) { toast(e.message, 'error'); }
}

async function wizardStartConvert() {
  wizardSyncConvertDom();
  const wc = state.wizard.convert;
  if (!wc.hf_dir) { toast('Indica la cartella Hugging Face', 'error'); return; }
  const name = (wc.name || '').trim() || 'modello';
  try {
    const job = await api('/api/convert', { method: 'POST', body: { hf_dir: wc.hf_dir, name, outtype: wc.outtype || 'F16', pre_type: wc.pre_type || null } });
    job.logs = job.logs || [];
    state.jobs[job.id] = job; if (!state.jobsOrder.includes(job.id)) state.jobsOrder.unshift(job.id);
    wc.jobId = job.id; wc.result = null; state.wizard.step = 4;
    toast(`Conversione avviata: ${name} → ${wc.outtype}`, 'info');
    renderWizard(); updateJobsDot(); pollJobsSoon();
  } catch (e) { toast(e.message, 'error', 6000); }
}

async function wizardTrainValidate() {
  wizardTrainSyncDom();
  const wt = state.wizard.train;
  if (!(wt.dataset_text || '').trim()) { toast('Il dataset è vuoto', 'error'); wt.datasetStats = null; renderWizard(); return null; }
  try {
    const stats = await api('/api/datasets/validate', { method: 'POST', body: { text: wt.dataset_text } });
    wt.datasetStats = stats; renderWizard();
    return stats;
  } catch (e) { toast(e.message, 'error'); return null; }
}

async function wizardTrainNext() {
  wizardTrainSyncDom();
  const wz = state.wizard; const wt = wz.train;
  const res = wizardTrainPayload(); if (res.error) { toast(res.error, 'error'); return; }
  if ((wt.dataset_text || '').trim()) {
    try {
      const stats = await api('/api/datasets/validate', { method: 'POST', body: { text: wt.dataset_text } });
      wt.datasetStats = stats;
      if (stats.errors || !stats.examples) { renderWizard(); toast('Il dataset contiene errori: correggili prima di continuare', 'error', 5000); return; }
    } catch (e) { toast(e.message, 'error'); return; }
  }
  wz.step = 3; renderWizard();
}

async function wizardStartTrain() {
  wizardTrainSyncDom();
  const wz = state.wizard; const wt = wz.train;
  const res = wizardTrainPayload(); if (res.error) { toast(res.error, 'error'); return; }
  try {
    const job = await api('/api/train', { method: 'POST', body: res.payload });
    job.logs = job.logs || [];
    state.jobs[job.id] = job; if (!state.jobsOrder.includes(job.id)) state.jobsOrder.unshift(job.id);
    wt.jobId = job.id; wt.result = null; wz.step = 4;
    toast(`Addestramento avviato: ${job.title}`, 'info');
    renderWizard(); updateJobsDot(); pollJobsSoon();
  } catch (e) { toast(e.message, 'error', 6000); }
}

async function wizardTrainToConvert() {
  const wt = state.wizard.train; const r = wt.result || {};
  if (!r.hf_model_dir) { toast('Nessun modello HF disponibile per questo job', 'error'); return; }
  state.wizard = defaultWizardState();
  state.wizard.op = 'convert'; state.wizard.step = 2;
  const wc = state.wizard.convert;
  wc.name = slug(r.output_name || 'modello-wizard'); wc.nameAuto = false;
  await wizardInspectHf(r.hf_model_dir, { autoAdvance: true });
}

function wizardStartContinueTrain(base, displayName) {
  base = String(base || '').trim();
  if (!base) { toast('Indica un modello o una cartella Hugging Face da cui continuare', 'error'); return; }
  const nm = slug(displayName || base.split('/').filter(Boolean).pop() || 'modello');
  state.wizard = defaultWizardState();
  state.wizard.op = 'train'; state.wizard.step = 2;
  const wt = state.wizard.train;
  wt.mode = 'lora';
  wt.lora.base_model = base;
  wt.lora.output_name = (nm.slice(0, 40) + '-lora').slice(0, 60);
  renderWizard();
  toast(`Continua ad addestrare da: ${displayName || base}`, 'info', 2600);
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

async function wizardOpenConvert(path) {
  path = String(path || '').trim();
  if (!path) { toast('Percorso Hugging Face mancante', 'error'); return; }
  state.wizard = defaultWizardState();
  state.wizard.op = 'convert'; state.wizard.step = 2;
  await wizardInspectHf(path, { autoAdvance: true });
}

async function wizardRunUse() {
  const wu = state.wizard.use;
  if (!wu.action) return;
  const action = wu.action;
  if (wu.hfPath) {
    const hfItem = (state.hfLocal || []).find(x => x.path === wu.hfPath);
    const hfName = (hfItem && hfItem.name) || wu.hfPath.split('/').filter(Boolean).pop() || 'modello-hf';
    if (action === 'continue') { wizardStartContinueTrain(wu.hfPath, hfName); return; }
    if (action === 'convert-hf') { await wizardOpenConvert(wu.hfPath); return; }
    if (action === 'inspect-hf') {
      state.wizard.step = 4;
      wu.result = { type: 'inspect-hf', hfPath: wu.hfPath, modelName: hfName, status: 'busy' };
      renderWizard();
      try {
        const info = await api('/api/hf/inspect', { method: 'POST', body: { path: wu.hfPath } });
        wu.result = { type: 'inspect-hf', hfPath: wu.hfPath, modelName: hfName, info };
      } catch (e) { wu.result = { type: 'inspect-hf', hfPath: wu.hfPath, modelName: hfName, error: e.message }; }
      renderWizard(); return;
    }
    return;
  }
  const m = (state.models || []).find(x => x.id === wu.modelId);
  if (!m) return;
  if (action === 'continue') {
    state.wizard.step = 4;
    wu.result = { type: 'continue', modelId: m.id, modelName: m.display_name || m.name, status: 'busy' };
    renderWizard();
    try {
      const src = await api('/api/model/hf-source?id=' + encodeURIComponent(m.id));
      if (src && src.exists && src.hf_dir) { wizardStartContinueTrain(src.hf_dir, m.display_name || m.name); return; }
      wu.result = { type: 'continue', modelId: m.id, modelName: m.display_name || m.name, unavailable: true, reason: (src && src.reason) || '' };
    } catch (e) {
      wu.result = { type: 'continue', modelId: m.id, modelName: m.display_name || m.name, unavailable: true, reason: e.message };
    }
    renderWizard(); return;
  }
  if (action === 'chat') { openChatWith(m.id); return; }
  if (action === 'ollama') { state.wizard.step = 4; wu.result = { type: 'ollama', modelId: m.id }; renderWizard(); openOllamaModal(m.id); return; }
  if (action === 'copy') {
    await copyText(m.path || '', 'Percorso copiato negli appunti');
    wu.result = { type: 'copy', modelId: m.id, ok: true, path: m.path || '' }; state.wizard.step = 4; renderWizard(); return;
  }
  if (action === 'import') {
    wu.result = { type: 'import', modelId: m.id, status: 'busy' }; state.wizard.step = 4; renderWizard();
    try {
      const r = await api('/api/actions/lmstudio/import', { method: 'POST', body: { model_id: m.id } });
      wu.result = { type: 'import', modelId: m.id, ok: !!r.ok, output: r.output || (r.ok ? 'Import completato.' : 'Import non riuscito.') };
      if (r.ok) { await ensureModels(true); await loadStatus(true); }
    } catch (e) { wu.result = { type: 'import', modelId: m.id, ok: false, output: e.message }; }
    renderWizard(); return;
  }
  if (action === 'delete') {
    if (!confirm(`Eliminare definitivamente il file GGUF esportato «${m.display_name || m.name}»?`)) return;
    wu.result = { type: 'delete', modelId: m.id, status: 'busy' }; state.wizard.step = 4; renderWizard();
    try {
      await api('/api/model?id=' + encodeURIComponent(m.id), { method: 'DELETE' });
      wu.result = { type: 'delete', modelId: m.id, ok: true, name: m.display_name || m.name };
      await ensureModels(true); await loadStatus(true); await loadExports();
    } catch (e) { wu.result = { type: 'delete', modelId: m.id, ok: false, output: e.message }; }
    renderWizard(); return;
  }
  if (action === 'inspect') {
    wu.result = { type: 'inspect', modelId: m.id, status: 'busy' }; state.wizard.step = 4; renderWizard();
    try {
      const detail = await api('/api/model/detail?id=' + encodeURIComponent(m.id));
      wu.result = { type: 'inspect', modelId: m.id, detail };
    } catch (e) { wu.result = { type: 'inspect', modelId: m.id, error: e.message }; }
    renderWizard(); return;
  }
}

async function handleWizardJobSettled(job) {
  const wz = state.wizard;
  if (wz.op === 'convert') {
    const wc = wz.convert;
    if (wc.downloadJobId === job.id) {
      if (job.status === 'completed' && job.result && job.result.hf_dir) {
        wc.downloadJobId = null;
        await wizardInspectHf(job.result.hf_dir, { autoAdvance: true });
        return;
      } else if (job.status === 'failed' || job.status === 'cancelled') {
        wc.downloadJobId = null;
        renderWizard();
      }
    }
    if (wz.step === 4 && wc.jobId === job.id) {
      if (job.status === 'completed') { wc.result = job.result || null; wz.step = 5; renderWizard(); }
      else if (job.status === 'failed' || job.status === 'cancelled') renderWizard();
    }
  } else if (wz.op === 'train') {
    const wt = wz.train;
    if (wz.step === 4 && wt.jobId === job.id) {
      if (job.status === 'completed') { wt.result = job.result || null; wz.step = 5; renderWizard(); }
      else if (job.status === 'failed' || job.status === 'cancelled') renderWizard();
    }
  }
}

async function handleWizardAction(el) {
  const wa = el.dataset.waction; const wz = state.wizard;
  wizardSyncConvertDom(); wizardTrainSyncDom();
  switch (wa) {
    case 'wizard-pick-op': {
      const op = el.dataset.op;
      state.wizard = defaultWizardState(); state.wizard.op = op; state.wizard.step = 2;
      if (op === 'convert' || op === 'use') { try { const r = await api('/api/hf/local'); state.hfLocal = r.dirs || []; } catch { /* ignore */ } }
      if (op === 'use') { try { await ensureModels(); } catch { /* ignore */ } }
      renderWizard();
      break;
    }
    case 'wizard-goto': {
      const step = parseInt(el.dataset.step, 10);
      if (step >= 1 && step <= 5) {
        state.wizard.step = step; renderWizard();
      }
      break;
    }
    case 'wizard-reset': { state.wizard = defaultWizardState(); renderWizard(); toast('Wizard azzerato', 'info', 1800); break; }
    case 'wizard-inspect-hf': { await wizardInspectHf(state.wizard.convert.hf_dir); break; }
    case 'wizard-pick-hf': { state.wizard.convert.hf_dir = el.dataset.path || ''; await wizardInspectHf(el.dataset.path || ''); break; }
    case 'wizard-start-download': { await wizardStartDownload(); break; }
    case 'wizard-conv-next': {
      const info = state.wizard.convert.info;
      if (!(info && info.valid && info.supported)) { toast('Ispeziona prima una cartella valida', 'error'); break; }
      state.wizard.convert.error = null; state.wizard.convert.jobId = null; state.wizard.convert.result = null;
      state.wizard.step = 3; renderWizard();
      break;
    }
    case 'wizard-start-convert': { await wizardStartConvert(); break; }
    case 'wizard-train-example': { state.wizard.train.dataset_text = SAMPLE_DATASET; state.wizard.train.datasetStats = null; renderWizard(); toast('Dataset di esempio caricato', 'success', 2200); break; }
    case 'wizard-train-load-ds': {
      const name = state.wizard.train.savedName;
      if (!name) { toast('Seleziona un dataset salvato', 'error'); break; }
      try {
        const r = await api('/api/datasets/' + encodeURIComponent(name));
        state.wizard.train.dataset_text = r.text || ''; state.wizard.train.datasetStats = r.stats || null;
        renderWizard(); toast(`Dataset «${name}» caricato`, 'success', 2000);
      } catch (e) { toast(e.message, 'error'); }
      break;
    }
    case 'wizard-train-validate': { await wizardTrainValidate(); break; }
    case 'wizard-train-mode': { state.wizard.train.mode = el.dataset.mode === 'tiny' ? 'tiny' : 'lora'; renderWizard(); break; }
    case 'wizard-train-next': { await wizardTrainNext(); break; }
    case 'wizard-start-train': { await wizardStartTrain(); break; }
    case 'wizard-train-to-convert': { await wizardTrainToConvert(); break; }
    case 'wizard-use-filter': { state.wizard.use.filter = el.dataset.filter || 'all'; renderWizard(); break; }
    case 'wizard-pick-model': {
      state.wizard.use.modelId = el.dataset.id || null; state.wizard.use.hfPath = null; state.wizard.use.action = null; state.wizard.use.result = null;
      updateWizardUseList();
      const hfItems = document.querySelectorAll('#wiz-hf-list .wizard-item.selected'); hfItems.forEach(x => x.classList.remove('selected'));
      const next = document.querySelector('[data-waction="wizard-use-next"]');
      if (next) next.disabled = !state.wizard.use.modelId;
      break;
    }
    case 'wizard-pick-hf-item': {
      state.wizard.use.hfPath = el.dataset.path || null; state.wizard.use.modelId = null; state.wizard.use.action = null; state.wizard.use.result = null;
      renderWizard();
      break;
    }
    case 'wizard-use-next': {
      if (!state.wizard.use.modelId && !state.wizard.use.hfPath) break;
      state.wizard.use.action = null; state.wizard.use.result = null; state.wizard.step = 3; renderWizard();
      break;
    }
    case 'wizard-continue-hf': {
      const p = el.dataset.path || state.wizard.use.hfPath || '';
      if (!p) { toast('Cartella Hugging Face mancante', 'error'); break; }
      const hfItem = (state.hfLocal || []).find(x => x.path === p);
      wizardStartContinueTrain(p, (hfItem && hfItem.name) || state.wizard.use.result?.modelName || '');
      break;
    }
    case 'wizard-continue-base': {
      const base = String(state.wizard.use.fallbackBase || document.getElementById('wiz-continue-base')?.value || '').trim();
      if (!base) { toast('Inserisci un repo o una cartella Hugging Face', 'error'); break; }
      wizardStartContinueTrain(base, state.wizard.use.result?.modelName || '');
      break;
    }
    case 'wizard-open-convert': {
      await wizardOpenConvert(el.dataset.path || '');
      break;
    }
    case 'wizard-continue-result': {
      const r = state.wizard.train.result || {};
      if (!r.hf_model_dir) { toast('Nessuna cartella Hugging Face disponibile', 'error'); break; }
      wizardStartContinueTrain(r.hf_model_dir, r.output_name || 'modello-lmc');
      break;
    }
    case 'wizard-pick-use-action': { state.wizard.use.action = el.dataset.uaction || null; renderWizard(); break; }
    case 'wizard-run-use': { await wizardRunUse(); break; }
    case 'wizard-use-another': {
      state.wizard.use.modelId = null; state.wizard.use.hfPath = null; state.wizard.use.action = null; state.wizard.use.result = null;
      state.wizard.step = 2; renderWizard();
      break;
    }
    default: break;
  }
}

function handleWizardInput(ev) {
  const t = ev.target; if (!t || !t.id || !t.id.startsWith('wiz-')) return;
  const wz = state.wizard;
  if (t.id === 'wiz-model-search') { wz.use.search = t.value; updateWizardUseList(); return; }
  if (t.id === 'wiz-conv-name') { wz.convert.name = t.value; wz.convert.nameAuto = t.value.trim() === ''; updateWizardOutfile(); return; }
  if (t.id === 'wiz-hf-dir') { wz.convert.hf_dir = t.value; return; }
  if (t.id === 'wiz-repo') { wz.convert.repo = t.value; return; }
  if (t.id === 'wiz-ds-text') { wz.train.dataset_text = t.value; wz.train.datasetStats = null; return; }
  if (t.id === 'wiz-lora-base') { wz.train.lora.base_model = t.value; return; }
  if (t.id === 'wiz-lora-name') { wz.train.lora.output_name = t.value; return; }
  if (t.id === 'wiz-lora-epochs') { wz.train.lora.epochs = t.value; return; }
  if (t.id === 'wiz-lora-maxsteps') { wz.train.lora.max_steps = t.value; return; }
  if (t.id === 'wiz-lora-lr') { wz.train.lora.lr = t.value; return; }
  if (t.id === 'wiz-tiny-name') { wz.train.tiny.output_name = t.value; return; }
  if (t.id === 'wiz-tiny-steps') { wz.train.tiny.steps = t.value; return; }
  if (t.id === 'wiz-tiny-vocab') { wz.train.tiny.vocab_size = t.value; return; }
  if (t.id === 'wiz-tiny-corpus') { wz.train.tiny.corpus = t.value; return; }
  if (t.id === 'wiz-continue-base') { wz.use.fallbackBase = t.value; return; }
}

function handleWizardChange(ev) {
  const t = ev.target; if (!t || !t.id || !t.id.startsWith('wiz-')) return;
  const wz = state.wizard;
  if (t.id === 'wiz-conv-outtype') { wz.convert.outtype = t.value; updateWizardOutfile(); }
  else if (t.id === 'wiz-conv-pre') { wz.convert.pre_type = t.value; }
  else if (t.id === 'wiz-ds-saved') { wz.train.savedName = t.value; }
}


/* ==========================================================================
   AZIONI GLOBALI
   ========================================================================== */
async function startLmStudioServer(btn) {
  const old = btn ? btn.innerHTML : '';
  if (btn) { btn.disabled = true; btn.innerHTML = `${icon('refresh')}Avvio in corso…`; }
  try {
    const r = await api('/api/backends/lmstudio/start', { method: 'POST' });
    await loadStatus(true);
    if (r.ok) toast('Server LM Studio avviato', 'success');
    else { showOutput('Avvio server LM Studio', 'lms server start', r.output || 'Avvio non riuscito'); toast('Avvio server non riuscito', 'error'); }
  } catch (e) { toast(e.message, 'error'); }
  if (btn) { btn.disabled = false; btn.innerHTML = old; }
  if (currentRoute() === 'chat') { renderChatBanner(); renderChatBackendHint(); }
  if (currentRoute() === 'dashboard') renderDashStatus();
}

document.addEventListener('click', async (ev) => {
  const closer = ev.target.closest('[data-close]');
  if (closer) { closeModal(closer.dataset.close); return; }
  if (ev.target.classList && ev.target.classList.contains('modal-backdrop')) { ev.target.hidden = true; return; }

  const chip = ev.target.closest('#models-filters .chip');
  if (chip) { state.modelsFilter = chip.dataset.filter; $$('#models-filters .chip').forEach(c => c.classList.toggle('active', c === chip)); renderModelsTable(); return; }

  const ctab = ev.target.closest('#create-tabs .tab');
  if (ctab) { setCreateTab(ctab.dataset.ctab); return; }

  const itab = ev.target.closest('#inspector-tabs .tab');
  if (itab) { state.inspector.tab = itab.dataset.itab; renderInspector(); return; }

  const wel = ev.target.closest('[data-waction]');
  if (wel) { await handleWizardAction(wel); return; }

  const el = ev.target.closest('[data-action]');
  if (!el) return;
  const action = el.dataset.action; const id = el.dataset.id;
  switch (action) {
    case 'lmstudio-start': startLmStudioServer(el); break;
    case 'inspect-model': closeModal('output-modal'); openInspector(id, state.inspector.id === id ? state.inspector.tab : 'overview'); break;
    case 'chat-model': openChatWith(id); break;
    case 'delete-model': await deleteModel(id); break;
    case 'tensor-preview': openTensorPreview(parseInt(el.dataset.index, 10)); break;
    case 'tensor-more': state.inspector.tensorLimit += 200; renderInspector(); break;
    case 'cancel-job': await cancelJob(id); break;
    case 'import-lmstudio': await importLmStudio(id); break;
    case 'open-ollama': openOllamaModal(id); break;
    case 'convert-from-job': {
      const job = state.jobs[id]; const r = job && job.result;
      if (!r || !r.hf_model_dir) { toast('Nessun modello HF disponibile per questo job', 'error'); break; }
      state.pendingConvert = { hf_dir: r.hf_model_dir, name: r.output_name || 'modello-lmc' };
      navigate('create');
      break;
    }
    case 'use-hf-dir': setCreateTab('hf'); $('#conv-name').dataset.auto = '1'; inspectHfPath(el.dataset.path, true); window.scrollTo({ top: 0, behavior: 'smooth' }); break;
    case 'inspect-hf-path': setCreateTab('hf'); $('#conv-name').dataset.auto = '1'; inspectHfPath(el.dataset.path, true); window.scrollTo({ top: 0, behavior: 'smooth' }); break;
    case 'show-path': showOutput('Percorso', el.dataset.path || '', el.dataset.path || ''); break;
    case 'pick-hf-dir': $('#conv-name').dataset.auto = '1'; inspectHfPath(el.dataset.path, true); break;
    case 'chat-suggest': { const inp = $('#chat-input'); inp.value = el.textContent.trim(); autoResizeChatInput(); inp.focus(); break; }
    default: break;
  }
});

/* ------------------------------ Eventi statici ------------------------------ */
function bindStaticEvents() {
  window.addEventListener('hashchange', renderRoute);
  document.addEventListener('keydown', (ev) => {
    if (ev.key === 'Escape') { ['inspector-modal', 'tensor-modal', 'ollama-modal', 'output-modal'].forEach(id => { const m = document.getElementById(id); if (m && !m.hidden) m.hidden = true; }); }
  });
  // toggle dei log dei job (memorizza lo stato)
  document.addEventListener('toggle', (ev) => {
    const d = ev.target;
    if (d && d.matches && d.matches('details[data-job-logs]')) state.openLogs[d.dataset.jobLogs] = d.open;
  }, true);

  // Wizard
  const wreset = $('#wizard-reset-btn');
  if (wreset) wreset.addEventListener('click', () => { state.wizard = defaultWizardState(); renderWizard(); toast('Wizard azzerato', 'info', 1800); });
  document.addEventListener('input', handleWizardInput);
  document.addEventListener('change', handleWizardChange);

  // Dashboard
  $('#dash-refresh-btn').addEventListener('click', async () => {
    await loadModels(true); await loadStatus(); await ensureConfig(true);
    try { const hw = await api('/api/hardware?refresh=1'); if (state.config) state.config.hardware = hw; } catch (e) { console.warn(e); }
    renderDashStatus(); renderDashRecent(); renderDashEnv(); renderDashGpu();
    toast('Dashboard aggiornata', 'success', 1800);
  });
  const gpuBtn = $('#dash-gpu-refresh');
  if (gpuBtn) gpuBtn.addEventListener('click', async () => {
    gpuBtn.disabled = true;
    try {
      const hw = await api('/api/hardware?refresh=1');
      if (state.config) state.config.hardware = hw;
      renderDashGpu(); toast('Stato GPU aggiornato', 'success', 1600);
    } catch (e) { toast(e.message, 'error'); }
    gpuBtn.disabled = false;
  });

  // Modelli
  $('#models-refresh-btn').addEventListener('click', async () => { await loadModels(true); await loadStatus(true); toast('Elenco modelli aggiornato', 'success', 1800); });
  $('#models-search').addEventListener('input', debounce((e) => { state.modelsSearch = e.target.value; renderModelsTable(); }, 100));

  // Ispettore: ricerca tensori
  document.addEventListener('input', (ev) => {
    if (ev.target && ev.target.id === 'tensor-search') { state.inspector.tensorFilter = ev.target.value; state.inspector.tensorLimit = Math.max(120, state.inspector.tensorLimit); updateTensorRows(); }
  });

  // Chat
  $('#chat-model').addEventListener('change', (e) => { state.chat.modelId = e.target.value; renderChatModelInfo(); renderChatBanner(); });
  $('#chat-backend').addEventListener('change', (e) => { state.chat.backend = e.target.value; renderChatBackendHint(); renderChatBanner(); });
  $('#chat-temp').addEventListener('input', (e) => { $('#chat-temp-val').textContent = e.target.value; });
  $('#chat-topp').addEventListener('input', (e) => { $('#chat-topp-val').textContent = e.target.value; });
  $('#chat-clear-params').addEventListener('click', () => {
    $('#chat-temp').value = '0.7'; $('#chat-temp-val').textContent = '0.7';
    $('#chat-topp').value = '0.9'; $('#chat-topp-val').textContent = '0.9';
    $('#chat-maxtok').value = '512';
    if ($('#chat-ngpu')) $('#chat-ngpu').value = '';
    $('#chat-system').value = '';
  });
  $('#chat-form').addEventListener('submit', (e) => { e.preventDefault(); sendChat(); });
  $('#chat-input').addEventListener('keydown', (e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendChat(); } });
  $('#chat-input').addEventListener('input', autoResizeChatInput);
  $('#chat-stop-btn').addEventListener('click', () => { if (state.chat.abort) { try { state.chat.abort.abort(); } catch { /* ignore */ } } });
  $('#chat-new-btn').addEventListener('click', () => { newChat(); toast('Nuova chat', 'info', 1600); });

  // Crea & Converti
  $('#hf-inspect-btn').addEventListener('click', () => { $('#conv-name').dataset.auto = '1'; inspectHfPath($('#hf-dir').value, true); });
  $('#hf-dir').addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); $('#conv-name').dataset.auto = '1'; inspectHfPath($('#hf-dir').value, true); } });
  $('#hf-dir').addEventListener('input', () => { $('#conv-name').dataset.auto = '1'; });
  $('#hf-download-btn').addEventListener('click', startDownload);
  $('#conv-name').addEventListener('input', (e) => { e.target.dataset.auto = '0'; updateOutfileName(); });
  $('#conv-outtype').addEventListener('change', updateOutfileName);
  $('#conv-btn').addEventListener('click', startConvert);
  $('#exports-refresh-btn').addEventListener('click', async () => { await loadExports(); await loadModels(true); toast('Export aggiornati', 'success', 1800); });
  $('#b-build-btn').addEventListener('click', buildCustomGguf);
  $('#b-file').addEventListener('change', (e) => { const f = e.target.files && e.target.files[0]; if (f) toast(`File selezionato: ${f.name} (${fmtBytes(f.size)})`, 'info', 2500); });

  // Modale Ollama
  $('#om-apply-btn').addEventListener('click', refreshModelfilePreview);
  $('#om-copy-btn').addEventListener('click', () => copyText($('#om-preview').value || '', 'Modelfile copiato'));
  $('#om-save-btn').addEventListener('click', saveModelfileSidecar);
  $('#om-run-btn').addEventListener('click', runOllamaCreate);
  ['om-system', 'om-template', 'om-temp', 'om-topp', 'om-ctx', 'om-repeat'].forEach(id => {
    const el = document.getElementById(id); if (el) el.addEventListener('change', refreshModelfilePreview);
  });

  // Addestra
  $('#ds-text').addEventListener('input', updateDatasetBadge);
  $('#ds-example-btn').addEventListener('click', () => { $('#ds-text').value = SAMPLE_DATASET; updateDatasetBadge(); validateDatasetFromText(); toast('Dataset di esempio caricato', 'success', 2200); });
  $('#ds-validate-btn').addEventListener('click', validateDatasetFromText);
  $('#ds-file-input').addEventListener('change', (e) => {
    const f = e.target.files && e.target.files[0]; if (!f) return;
    const reader = new FileReader();
    reader.onload = () => { $('#ds-text').value = String(reader.result || ''); updateDatasetBadge(); validateDatasetFromText(); toast(`File «${f.name}» caricato`, 'success', 2400); };
    reader.onerror = () => toast('Impossibile leggere il file', 'error');
    reader.readAsText(f); e.target.value = '';
  });
  $('#ds-save-btn').addEventListener('click', saveDataset);
  $('#ds-load-btn').addEventListener('click', loadSelectedDataset);
  $('#ds-delete-btn').addEventListener('click', deleteSelectedDataset);
  $$('input[name="train-mode"]').forEach(r => r.addEventListener('change', () => setTrainMode(r.value)));
  $('#train-start-btn').addEventListener('click', startTraining);

  // inizializza modalità
  setTrainMode('lora');
  if (!$('#tiny-corpus').value) $('#tiny-corpus').value = DEFAULT_TINY_CORPUS;
}

/* ------------------------------ Router & avvio ------------------------------ */
async function renderRoute() {
  const r = currentRoute();
  $$('.page').forEach(p => p.classList.toggle('active', p.id === 'page-' + r));
  $$('#nav a').forEach(a => a.classList.toggle('active', a.dataset.route === r));
  try {
    if (r === 'dashboard') await loadDashboard();
    else if (r === 'wizard') await initWizardPage();
    else if (r === 'models') { await ensureModels(); renderModelsTable(); if (!state.models.length) loadModels(false); }
    else if (r === 'chat') await initChatPage();
    else if (r === 'create') await initCreatePage();
    else if (r === 'train') await initTrainPage();
  } catch (e) { console.error(e); toast(e.message || String(e), 'error'); }
  window.scrollTo({ top: 0 });
}

async function boot() {
  bindStaticEvents();
  await ensureConfig();
  await loadStatus(true);
  await ensureModels();
  await refreshJobsNow();
  await renderRoute();
  setInterval(refreshJobsNow, 1500);
  let tick = 0;
  setInterval(() => { tick++; if (tick % 4 === 0) loadStatus(true); }, 2000);
}
boot();
