// Headless Edge smoke test of the real app: model load, single-item check flow, browser-vs-node agreement on test images.
// usage: node browser_test.mjs <baseUrl> <listfile> <nodeEmbJson> <n>
import { createRequire } from 'node:module';
import fs from 'node:fs';
const require = createRequire('D:/support-autopilot/data/tmp/ws1835/');
const { chromium } = require('playwright-core');
const [base, listf, embf, nStr] = process.argv.slice(2);
const n = +nStr || 20;
const lines = fs.readFileSync(listf, 'utf8').trim().split(/\r?\n/).filter((_, i) => i % 17 === 0).slice(0, n);
const nodeEmb = Object.fromEntries(JSON.parse(fs.readFileSync(embf, 'utf8')).map((r) => [r.path, r.e]));
const browser = await chromium.launch({ channel: 'msedge', headless: true });
const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
page.on('console', (m) => { if (m.type() === 'error') console.log('console error:', m.text()); });
const t0 = Date.now();
await page.goto(base + '/index.html');
await page.waitForFunction(() => window.SL && document.getElementById('status').classList.contains('ok'), null, { timeout: 300000 });
console.log('model ready in', ((Date.now() - t0) / 1000).toFixed(1), 's');
let agree = 0, cos = 0, correct = 0;
for (const ln of lines) {
  const [path, label] = ln.split('\t');
  const b64 = fs.readFileSync(path).toString('base64');
  const r = await page.evaluate(async ({ b64 }) => {
    const blob = await (await fetch('data:image/jpeg;base64,' + b64)).blob();
    const e = await window.SL.embed(blob); const a = window.SL.analyze(e);
    return { e, material: a.material, matP: a.matP, trap: a.trap, trapP: a.trapP, fired: a.trapFired };
  }, { b64 });
  const ne = nodeEmb[path]; let c = 0; for (let i = 0; i < ne.length; i++) c += ne[i] * r.e[i];
  cos += c; correct += r.material === label ? 1 : 0;
  console.log(label.padEnd(10), '->', r.material.padEnd(10), r.matP.toFixed(2), r.fired ? `ASK ${r.trap} ${r.trapP.toFixed(2)}` : '', 'cos', c.toFixed(4));
}
console.log(`browser accuracy ${correct}/${lines.length}, mean cosine(browser, node) ${(cos / lines.length).toFixed(5)}`);
// UI flow: upload one file in the Check tab
await page.setInputFiles('#file', lines[0].split('\t')[0]);
await page.waitForFunction(() => !/Looking/.test(document.getElementById('headline').textContent), null, { timeout: 60000 });
console.log('UI headline:', await page.textContent('#headline'), '| badge:', await page.textContent('#binbadge'));
await page.screenshot({ path: 'E:/support-autopilot-data/L1391/arbiter/work/ui_check.png' });
await browser.close();
