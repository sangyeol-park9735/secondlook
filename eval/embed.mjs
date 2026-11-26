// Compute CLIP image embeddings (same quantized model the browser app uses) for TrashNet images,
// and CLIP text embeddings for the zero-shot "trap item" prompts.
// usage: node embed.mjs images <listfile> <outjson>   |   node embed.mjs text <prompts.json> <outjson>
import { AutoProcessor, CLIPVisionModelWithProjection, AutoTokenizer, CLIPTextModelWithProjection, RawImage, env } from '@huggingface/transformers';
import fs from 'node:fs';
env.cacheDir = 'E:/support-autopilot-data/L1391/arbiter/hfcache';
const MODEL = 'Xenova/clip-vit-base-patch32';
const [mode, inp, out] = process.argv.slice(2);
const norm = (v) => { let s = 0; for (const x of v) s += x * x; s = Math.sqrt(s); return Array.from(v, (x) => +(x / s).toFixed(6)); };
if (mode === 'images') {
  const processor = await AutoProcessor.from_pretrained(MODEL);
  const vision = await CLIPVisionModelWithProjection.from_pretrained(MODEL, { dtype: 'q8' });
  const lines = fs.readFileSync(inp, 'utf8').trim().split(/\r?\n/);
  const res = [];
  let t0 = Date.now();
  for (const [i, ln] of lines.entries()) {
    const [path, label] = ln.split('\t');
    const image = await RawImage.read(path);
    const inputs = await processor(image);
    const { image_embeds } = await vision(inputs);
    res.push({ path, label, e: norm(image_embeds.data) });
    if (i % 100 === 0) console.log(i, lines.length, ((Date.now() - t0) / 1000).toFixed(0) + 's');
  }
  fs.writeFileSync(out, JSON.stringify(res));
} else {
  const tok = await AutoTokenizer.from_pretrained(MODEL);
  const text = await CLIPTextModelWithProjection.from_pretrained(MODEL, { dtype: 'q8' });
  const prompts = JSON.parse(fs.readFileSync(inp, 'utf8'));
  const res = {};
  for (const [key, list] of Object.entries(prompts)) {
    const inputs = tok(list, { padding: true, truncation: true });
    const { text_embeds } = await text(inputs);
    const d = text_embeds.dims[1];
    // average the normalized embeddings of the prompt ensemble, then renormalize
    const acc = new Float32Array(d);
    for (let r = 0; r < list.length; r++) {
      const row = norm(text_embeds.data.slice(r * d, (r + 1) * d));
      for (let k = 0; k < d; k++) acc[k] += row[k];
    }
    res[key] = norm(acc);
  }
  fs.writeFileSync(out, JSON.stringify(res));
}
console.log('done', out);
