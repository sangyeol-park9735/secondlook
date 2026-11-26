// Schema and consistency tests for the rules files and model data. Run: node tests/rules.test.mjs
import fs from 'node:fs';
import assert from 'node:assert/strict';
const read = (p) => JSON.parse(fs.readFileSync(new URL('../' + p, import.meta.url), 'utf8'));
const MATERIALS = ['glass', 'paper', 'cardboard', 'plastic', 'metal', 'trash'];
const BINS = ['recycle', 'landfill', 'compost', 'dropoff'];
const traps = read('data/traps.json');
const probe = read('data/probe.json');
let n = 0;
const t = (name, fn) => { fn(); n++; console.log('ok -', name); };

t('probe has 6 classes x 512 weights', () => {
  assert.deepEqual(probe.classes, MATERIALS);
  assert.equal(probe.W.length, 6); probe.W.forEach((w) => assert.equal(w.length, 512)); assert.equal(probe.b.length, 6);
});
t('trap embeddings are unit vectors and every trap has a label', () => {
  for (const [k, e] of Object.entries(traps.emb)) {
    assert.equal(e.length, 512); const norm = Math.sqrt(e.reduce((s, x) => s + x * x, 0)); assert.ok(Math.abs(norm - 1) < 1e-3, k);
    if (!k.startsWith('_')) assert.ok(traps.label[k], 'label for ' + k);
  }
  assert.ok(traps.threshold > 0 && traps.threshold < 1); assert.ok(traps.min_material_conf > 0 && traps.min_material_conf < 1);
});
for (const id of ['us_single_stream', 'seoul']) {
  const R = read(`data/rules/${id}.json`);
  t(`${id}: every bin is defined`, () => BINS.forEach((b) => assert.ok(R.bins[b]?.label && R.bins[b]?.color, b)));
  t(`${id}: every material has a valid bin and prep list`, () => MATERIALS.forEach((m) => {
    assert.ok(BINS.includes(R.materials[m].bin), m); assert.ok(R.materials[m].prep.length > 0, m);
    if (R.materials[m].ask) { const q = R.questions[R.materials[m].ask]; assert.ok(q?.q && BINS.includes(q.yes) && BINS.includes(q.no), m); }
  }));
  t(`${id}: every contaminant the model can flag has a rule`, () => Object.keys(traps.label).forEach((k) => {
    assert.ok(R.traps[k], k); assert.ok(BINS.includes(R.traps[k].bin), k); assert.ok(R.traps[k].why && R.traps[k].fix, k);
  }));
  t(`${id}: hazardous items never go to curbside recycling`, () => {
    assert.notEqual(R.traps.battery.bin, 'recycle'); assert.notEqual(R.traps.food_waste.bin, 'recycle');
  });
}
console.log(`${n} tests passed`);
