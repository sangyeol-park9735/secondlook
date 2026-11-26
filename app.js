// SecondLook — on-device recycling check and bin audit.
// Model: CLIP ViT-B/32 vision encoder (q8 ONNX via transformers.js) -> 512-d embedding ->
//   (1) linear probe trained on TrashNet (data/probe.json) for material
//   (2) cosine similarity to text-prompt embeddings of common contaminants (data/traps.json)
// The disposal answer always comes from an editable rules file (data/rules/*.json), never from the model.
import { AutoProcessor, CLIPVisionModelWithProjection, RawImage, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1';

const MODEL = 'Xenova/clip-vit-base-patch32';
const MATERIALS = ['glass', 'paper', 'cardboard', 'plastic', 'metal', 'trash'];
const MAT_LABEL = { glass: 'Glass', paper: 'Paper', cardboard: 'Cardboard', plastic: 'Plastic', metal: 'Metal', trash: 'Non-recyclable trash' };
const $ = (id) => document.getElementById(id);
const S = { probe: null, traps: null, rules: {}, ruleset: 'us_single_stream', processor: null, vision: null, audit: [] };

env.allowLocalModels = false;

async function getJSON(url) { const r = await fetch(url); if (!r.ok) throw new Error(url + ' ' + r.status); return r.json(); }
function status(msg, ok = false) { const s = $('status'); s.textContent = msg; s.classList.toggle('ok', ok); }
function softmax(v) { const m = Math.max(...v); const e = v.map((x) => Math.exp(x - m)); const s = e.reduce((a, b) => a + b, 0); return e.map((x) => x / s); }
function dot(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }
function esc(s) { return String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c])); }
function l2(v) { const n = Math.sqrt(dot(v, v)); return Array.from(v, (x) => x / n); }

async function init() {
  const [probe, traps, us, seoul] = await Promise.all([
    getJSON('data/probe.json'), getJSON('data/traps.json'),
    getJSON('data/rules/us_single_stream.json'), getJSON('data/rules/seoul.json')]);
  Object.assign(S, { probe, traps }); S.rules = { us_single_stream: us, seoul };
  S.ruleset = localStorage.getItem('secondlook_rules') || 'us_single_stream';
  $('ruleset').value = S.ruleset;
  renderEval(); renderHistory();
  let last = 0;
  const progress = (p) => { if (p.status === 'progress' && p.file && p.file.endsWith('.onnx') && Date.now() - last > 300) { last = Date.now(); status(`Downloading the on-device model… ${Math.round(p.progress)}% (first visit only)`); } };
  S.processor = await AutoProcessor.from_pretrained(MODEL);
  S.vision = await CLIPVisionModelWithProjection.from_pretrained(MODEL, { dtype: 'q8', progress_callback: progress });
  status('Ready. Everything runs on this device — photos are never uploaded.', true);
}

async function embed(src) {
  const image = src instanceof Blob ? await RawImage.fromBlob(src) : await RawImage.read(src);
  const inputs = await S.processor(image);
  const { image_embeds } = await S.vision(inputs);
  return l2(image_embeds.data);
}

function analyze(e) {
  const p = S.probe;
  const pm = softmax(p.W.map((w, k) => dot(w, e) + p.b[k]));
  const mi = pm.indexOf(Math.max(...pm));
  const keys = Object.keys(S.traps.emb);
  const pz = softmax(keys.map((k) => S.traps.scale * dot(S.traps.emb[k], e)));
  let trap = null, trapP = 0;
  keys.forEach((k, i) => { if (!k.startsWith('_') && pz[i] > trapP) { trap = k; trapP = pz[i]; } });
  const filmP = pz[keys.indexOf('plastic_bag')] || 0;
  return { pm, material: p.classes[mi], matP: pm[mi], trap, trapP, filmP, trapFired: trapP >= S.traps.threshold };
}

function rules() { return S.rules[S.ruleset]; }

// Resolve a final outcome. answers: {trap: true|false|undefined, material: override, ask: true|false}
function outcome(a, answers = {}) {
  const R = rules();
  if (a.trapFired && answers.trap === true) {
    const t = R.traps[a.trap];
    return { bin: t.bin, sub: t.sub, title: S.traps.label[a.trap], prep: [t.fix], why: t.why, cat: a.trap };
  }
  const mat = answers.material || a.material;
  const m = R.materials[mat];
  let bin = m.bin, sub = m.sub, why = '';
  if (m.ask) {
    const q = R.questions[m.ask];
    if (answers.ask === false) { bin = q.no; sub = q.no_sub || sub; why = q.no_why || ''; }
    if (answers.ask === true) { bin = q.yes; sub = q.yes_sub || sub; why = q.yes_why || ''; }
  }
  return { bin, sub, title: MAT_LABEL[mat], prep: m.prep, why, cat: mat };
}

// ---------- Check tab ----------
let current = null;
async function checkFile(file) {
  if (!S.vision) { status('Still loading the model — try again in a moment.'); return; }
  $('result').classList.remove('hidden');
  $('preview').src = URL.createObjectURL(file);
  $('headline').textContent = 'Looking…'; $('binbadge').textContent = ''; $('prep').innerHTML = ''; $('why').textContent = '';
  const t0 = performance.now();
  const a = analyze(await embed(file));
  current = { a, answers: {}, ms: Math.round(performance.now() - t0) };
  step();
}

function ask(html, buttons) {
  const q = $('question'); q.innerHTML = `<div>${html}</div>`; q.classList.remove('hidden');
  for (const [label, fn, primary] of buttons) {
    const b = document.createElement('button'); b.textContent = label; if (primary) b.className = 'primary';
    b.onclick = () => { q.classList.add('hidden'); fn(); }; q.appendChild(b);
  }
}

function step() {
  const { a, answers } = current; const R = rules();
  bars(a);
  if (a.trapFired && answers.trap === undefined) {
    showPending(`Wait — this might be a ${S.traps.label[a.trap].toLowerCase()}.`);
    return ask(`Is this a <b>${S.traps.label[a.trap].toLowerCase()}</b>? These are among the items that most often contaminate recycling.`,
      [['Yes', () => { answers.trap = true; step(); }, true], ['No', () => { answers.trap = false; step(); }]]);
  }
  if (!(a.trapFired && answers.trap) && !answers.material && a.matP < S.traps.min_material_conf) {
    showPending('Not sure what this is made of.');
    return ask('I am not confident about the material. What is it mostly made of?',
      MATERIALS.map((m) => [MAT_LABEL[m], () => { answers.material = m; step(); }, m === a.material]));
  }
  const mat = answers.material || a.material; const m = R.materials[mat];
  if (!(a.trapFired && answers.trap) && m.ask && answers.ask === undefined) {
    showPending(`${MAT_LABEL[mat]} — one quick question.`);
    return ask(R.questions[m.ask].q, [['Yes', () => { answers.ask = true; step(); }, true], ['No', () => { answers.ask = false; step(); }]]);
  }
  show(outcome(a, answers));
}

function showPending(t) { $('headline').textContent = t; $('binbadge').textContent = '?'; $('binbadge').style.background = '#bf8700'; }

function show(o) {
  const bin = rules().bins[o.bin];
  $('binbadge').textContent = bin.label + (o.sub ? ' — ' + o.sub : ''); $('binbadge').style.background = bin.color;
  $('headline').textContent = o.title;
  $('prep').innerHTML = o.prep.map((p) => `<li>${esc(p)}</li>`).join('');
  $('why').textContent = o.why || rules().note;
  $('why').classList.toggle('hidden', !o.why && !rules().note);
}

function bars(a) {
  $('bars').innerHTML = a.pm.map((p, i) => `<div class="bar"><span>${MAT_LABEL[S.probe.classes[i]]}</span><i style="width:${Math.round(p * 220)}px"></i><span>${(p * 100).toFixed(0)}%</span></div>`).join('');
  $('trapnote').textContent = `Closest contaminant description: ${S.traps.label[a.trap]} (${(a.trapP * 100).toFixed(0)}%; asks to confirm at ${(S.traps.threshold * 100).toFixed(0)}% or more). Analysed in ${current.ms} ms on this device.`;
}

// ---------- Audit tab ----------
const CATS = () => [...MATERIALS, ...Object.keys(rules().traps)];
function catLabel(c) { return MAT_LABEL[c] || S.traps.label[c]; }
function catBin(c) { const R = rules(); return R.materials[c] ? R.materials[c].bin : R.traps[c].bin; }

async function auditFiles(files) {
  if (!S.vision) { status('Still loading the model — try again in a moment.'); return; }
  for (const f of files) {
    const a = analyze(await embed(f));
    // Contaminant matches and low-confidence materials are never counted silently: they wait for one tap.
    // plastic that might be film (bags/wrap) also waits for a tap, because film never belongs in curbside recycling
    const cat = a.trapFired ? a.trap : a.material;
    // every would-be contamination call is confirmed by a person, so model errors cannot inflate the rate
    const needs = a.trapFired || a.matP < S.traps.min_material_conf || (a.material === 'plastic' && a.filmP >= 0.15) || catBin(cat) !== 'recycle';
    S.audit.push({ url: URL.createObjectURL(f), cat, auto: cat, conf: a.trapFired ? a.trapP : a.matP, needs });
    renderAudit();
  }
}

function renderAudit() {
  $('auditgrid').innerHTML = '';
  S.audit.forEach((it, i) => {
    const bad = catBin(it.cat) !== 'recycle';
    const d = document.createElement('div'); d.className = 'chip' + (it.needs ? ' needs' : bad ? ' bad' : '');
    d.innerHTML = `<img src="${it.url}" alt="item ${i + 1}"><div>${it.needs ? '? confirm: ' + esc(catLabel(it.cat)) : bad ? '✗ does not belong' : '✓ belongs'}</div>`;
    const sel = document.createElement('select');
    sel.innerHTML = CATS().map((c) => `<option value="${c}" ${c === it.cat ? 'selected' : ''}>${esc(catLabel(c))}</option>`).join('');
    sel.onchange = () => { it.cat = sel.value; it.needs = false; renderAudit(); };
    d.appendChild(sel);
    if (it.needs) { const ok = document.createElement('button'); ok.className = 'confirm'; ok.textContent = '✓ Correct'; ok.onclick = () => { it.needs = false; renderAudit(); }; d.appendChild(ok); }
    $('auditgrid').appendChild(d);
  });
  const n = S.audit.length; const pending = S.audit.filter((it) => it.needs).length;
  const bad = S.audit.filter((it) => !it.needs && catBin(it.cat) !== 'recycle');
  const counts = {}; bad.forEach((it) => { counts[it.cat] = (counts[it.cat] || 0) + 1; });
  const top = Object.entries(counts).sort((x, y) => y[1] - x[1]);
  S.summary = { n, bad: bad.length, rate: n ? bad.length / n : 0, counts, top, corrected: S.audit.filter((it) => it.cat !== it.auto).length };
  $('auditsum').classList.toggle('hidden', !n);
  $('auditsum').innerHTML = !n ? '' : pending ? `<div class="big">${pending} item${pending > 1 ? 's' : ''} to confirm</div>
    <div>The model is unsure about these, or they look like common contaminants. Tap “✓ Correct” or pick the right item — nothing is counted as contamination until a person confirms it.</div>`
    : `<div class="big">${(S.summary.rate * 100).toFixed(0)}% contamination</div>
    <div>${bad.length} of ${n} sampled items do not belong in this recycling bin (every contamination call confirmed by a person).</div>
    <div>${top.map(([c, k]) => `${esc(catLabel(c))} ×${k}`).join(' · ') || 'No contaminants found — great bin!'}</div>
    <div class="muted">${S.summary.corrected} model guess${S.summary.corrected === 1 ? '' : 'es'} corrected by hand.</div>`;
  $('savebtn').disabled = !n || pending > 0; $('signbtn').disabled = !n || pending > 0;
}

function audits() { return JSON.parse(localStorage.getItem('secondlook_audits') || '[]'); }
function saveAudit() {
  const all = audits();
  all.push({ date: new Date().toISOString().slice(0, 16).replace('T', ' '), where: $('where').value || 'Unnamed bin', rules: S.ruleset, ...S.summary, top: undefined });
  localStorage.setItem('secondlook_audits', JSON.stringify(all));
  S.audit = []; renderAudit(); renderHistory(); status('Audit saved on this device.', true);
}

function renderHistory() {
  const all = audits(); const el = $('history');
  if (!all.length) { el.innerHTML = '<p class="muted">No audits yet. Run one before and after you put up a sign to see whether it works.</p>'; return; }
  const W = 640, H = 200, bw = Math.min(60, (W - 40) / all.length - 10);
  const top = Math.max(0.5, ...all.map((a) => a.rate));
  const barsSvg = all.map((a, i) => { const h = Math.round(a.rate / top * (H - 50)); const x = 30 + i * (bw + 10);
    return `<rect x="${x}" y="${H - 30 - h}" width="${bw}" height="${h}" fill="${a.rate > 0.2 ? '#cf222e' : '#2da44e'}"></rect>
      <text x="${x + bw / 2}" y="${H - 34 - h}" font-size="12" text-anchor="middle">${Math.round(a.rate * 100)}%</text>
      <text x="${x + bw / 2}" y="${H - 14}" font-size="10" text-anchor="middle">${a.date.slice(5, 10)}</text>`; }).join('');
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="contamination rate per audit"><line x1="25" y1="${H - 30}" x2="${W}" y2="${H - 30}" stroke="#8c959f"></line>${barsSvg}</svg>`;
}

function exportCSV() {
  const rows = [['date', 'where', 'rules', 'items', 'contaminants', 'rate', 'breakdown']];
  audits().forEach((a) => rows.push([a.date, a.where, a.rules, a.n, a.bad, a.rate.toFixed(3), Object.entries(a.counts).map(([c, k]) => `${c}:${k}`).join(' ')]));
  const blob = new Blob([rows.map((r) => r.map((x) => `"${String(x).replace(/"/g, '""')}"`).join(',')).join('\n')], { type: 'text/csv' });
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'secondlook_audits.csv'; a.click();
}

function makeSign() {
  const R = rules(); const top = (S.summary.top || []).slice(0, 3);
  const yes = MATERIALS.filter((m) => R.materials[m].bin === 'recycle').map((m) => MAT_LABEL[m]).join(' · ');
  const items = top.map(([c]) => { const t = R.traps[c]; const why = t ? t.why : 'Not accepted in this bin.'; const fix = t ? t.fix : R.materials[c].prep[0];
    return `<div class="no"><b>✗</b><div><strong>${catLabel(c)}</strong><br>${esc(why)}<br><em>${esc(fix)}</em></div></div>`; }).join('');
  $('signview').innerHTML = `<div class="signbar"><button onclick="window.print()">Print</button> <button id="closesign">Close</button></div>
    <div class="sign"><h1>Before you toss it…</h1><p style="font-size:20px">This bin's latest audit (${esc($('where').value || 'this bin')}): <b>${(S.summary.rate * 100).toFixed(0)}% of items did not belong.</b> The top offenders:</p>
    ${items || '<p>No contaminants found — keep it up!</p>'}<p style="font-size:20px;margin-top:24px"><b>✓ Yes, please:</b> ${yes}</p>
    <p class="muted">Made with SecondLook — check any item on your phone before you toss it.</p></div>`;
  $('signview').classList.remove('hidden');
  $('closesign').onclick = () => $('signview').classList.add('hidden');
}

async function renderEval() {
  try {
    const r = await getJSON('eval/eval_report.json');
    let b = null; try { b = await getJSON('eval/browser_eval.json'); } catch (e) { /* optional */ }
    const recall = (i) => b ? b.confusion_matrix_rows_true_cols_pred[i][i] / b.confusion_matrix_rows_true_cols_pred[i].reduce((x, y) => x + y, 0) : r.per_class_recall[r.classes[i]];
    const rows = r.classes.map((c, i) => `<tr><td>${MAT_LABEL[c]}</td><td>${(recall(i) * 100).toFixed(1)}%</td></tr>`).join('');
    const acc = b ? b.browser_material_accuracy : r.test_acc_linear_probe;
    $('evaltable').innerHTML = `<p>Held-out TrashNet test set (${r.n.test} photos never used in training), measured ${b ? 'inside the browser with this exact app' : 'offline'}:
      <b>${(acc * 100).toFixed(1)}%</b> material accuracy with the trained classifier, versus ${(r.test_acc_zero_shot * 100).toFixed(1)}% for zero-shot text prompts alone.
      ${b ? `<b>${(b.auto_answer_share * 100).toFixed(0)}%</b> of photos are answered with no question at <b>${(b.auto_answer_accuracy * 100).toFixed(1)}%</b> accuracy; the rest ask one quick question. About ${b.ms_per_image} ms per photo.` : ''}
      Contaminant prompts fire on ${((b ? b.trap_false_alarm_clean : r.trap_false_alarm_clean) * 100).toFixed(1)}% of clean recyclables (then you simply answer "No").</p>
      <table><tr><th>Material</th><th>Recall</th></tr>${rows}</table>`;
  } catch (e) { $('evaltable').textContent = 'Evaluation report not found.'; }
}

// ---------- wiring ----------
document.querySelectorAll('.tab').forEach((b) => b.onclick = () => {
  document.querySelectorAll('.tab').forEach((x) => x.classList.toggle('active', x === b));
  document.querySelectorAll('.panel').forEach((p) => p.classList.toggle('active', p.id === b.dataset.tab));
});
$('ruleset').onchange = () => { S.ruleset = $('ruleset').value; localStorage.setItem('secondlook_rules', S.ruleset); if (current) step(); renderAudit(); };
$('file').onchange = (e) => e.target.files[0] && checkFile(e.target.files[0]);
$('auditfiles').onchange = (e) => auditFiles([...e.target.files]);
$('savebtn').onclick = saveAudit; $('csvbtn').onclick = exportCSV; $('signbtn').onclick = makeSign;
if ('serviceWorker' in navigator && location.protocol.startsWith('http')) navigator.serviceWorker.register('sw.js');

window.SL = { ready: init().catch((e) => { status('Could not load: ' + e.message); throw e; }), embed, analyze, outcome, S };
