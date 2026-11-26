// Full held-out evaluation inside headless Edge using the deployed app code path (SL.embed + SL.analyze).
import { createRequire } from 'node:module';
import fs from 'node:fs';
const require = createRequire('D:/support-autopilot/data/tmp/ws1835/');
const { chromium } = require('playwright-core');
const [base, listf, outf] = process.argv.slice(2);
const lines = fs.readFileSync(listf, 'utf8').trim().split(/\r?\n/);
const browser = await chromium.launch({ channel: 'msedge', headless: true });
const page = await browser.newPage();
await page.goto(base + '/index.html');
await page.waitForFunction(() => window.SL && document.getElementById('status').classList.contains('ok'), null, { timeout: 300000 });
const cls = ['glass', 'paper', 'cardboard', 'plastic', 'metal', 'trash'];
const cm = cls.map(() => cls.map(() => 0));
let ok = 0, asked = 0, autoN = 0, autoOk = 0, trapClean = 0, clean = 0; const t0 = Date.now();
for (const ln of lines) {
  const [path, label] = ln.split('\t');
  const b64 = fs.readFileSync(path).toString('base64');
  const r = await page.evaluate(async ({ b64 }) => {
    const blob = await (await fetch('data:image/jpeg;base64,' + b64)).blob();
    const a = window.SL.analyze(await window.SL.embed(blob));
    return { m: a.material, p: a.matP, f: a.trapFired, min: window.SL.S.traps.min_material_conf };
  }, { b64 });
  cm[cls.indexOf(label)][cls.indexOf(r.m)]++;
  if (r.m === label) ok++;
  if (label !== 'trash') { clean++; if (r.f) trapClean++; }
  if (r.f || r.p < r.min) asked++; else { autoN++; if (r.m === label) autoOk++; }
}
const res = { n: lines.length, browser_material_accuracy: +(ok / lines.length).toFixed(4), asked_share: +(asked / lines.length).toFixed(4),
  auto_answer_share: +(autoN / lines.length).toFixed(4), auto_answer_accuracy: +(autoOk / autoN).toFixed(4),
  trap_false_alarm_clean: +(trapClean / clean).toFixed(4), classes: cls, confusion_matrix_rows_true_cols_pred: cm,
  ms_per_image: Math.round((Date.now() - t0) / lines.length), runtime: 'Microsoft Edge headless, transformers.js 3.8.1 WASM, q8 CLIP ViT-B/32' };
fs.writeFileSync(outf, JSON.stringify(res, null, 1));
console.log(JSON.stringify(res));
await browser.close();
