# SecondLook — catch recycling contamination before it reaches the bin

**Theme track: Rethinking Waste** · Live app: `https://sangyeol-park9735.github.io/secondlook/` · Demo video: see the Devpost page

One wrong item — a greasy pizza box, a plastic bag, a lithium battery — can contaminate a load of recycling, jam sorting machines, or start a fire at a sorting facility. Most people don't throw these in on purpose; they *guess*. SecondLook replaces the guess with a five-second check, and gives building managers a way to **measure** whether their bin is getting cleaner.

## What it does

1. **Check an item.** Take a photo. An image model runs entirely in your browser (the photo is never uploaded) and tells you which bin it goes in, how to prepare it, and why.
2. **Asks instead of guessing.** If the photo looks like one of 13 common contaminants (pizza boxes, bags and film, coffee cups, foam, chip bags, batteries, food, cords, ceramics, receipts, cartons, aerosols, tissues), or if the model is not confident about the material, SecondLook asks one yes/no or multiple-choice question.
3. **Local rules, not model opinions.** The final answer always comes from an editable JSON rules file. Two are included — a conservative generic U.S. single-stream list and Seoul's source-separation rules — and switching changes the answer for the same item (a chip bag is *trash* in most U.S. curbside programs and *vinyl/film recycling* in Seoul).
4. **Bin audit.** Recycling coordinators measure contamination by sampling ~20 items from the top of a bin. Add the photos and SecondLook pre-sorts them. Anything the model is unsure about — low material confidence, a contaminant match, or plastic that might be film — — and anything the model would count as *not belonging* — waits for **one tap to confirm or correct**. **Nothing is counted as contamination until a person confirms it**, so model errors cannot inflate the rate (a missed contaminant can only make the bin look cleaner, never dirtier). It then reports the rate and the top offenders, saves the audit on the device, charts it over time and exports CSV.
5. **Bin sign.** One click makes a printable sign that names *this bin's* actual top three offenders, with the reason and the fix for each.
6. **Offline and private.** A service worker caches the app; transformers.js caches the model after the first visit. No account, no server, no tracking.

## How it works

```
photo ──► CLIP ViT-B/32 image encoder (8-bit ONNX, transformers.js, in-browser WASM)
              │ 512-d L2-normalized embedding
              ├─► linear probe trained on TrashNet  ──► material + confidence
              └─► cosine similarity to text-prompt
                  ensembles for 13 contaminants      ──► "is this a …?" question
                                                          │
                       editable rules file (data/rules/*.json) ◄┘──► bin + prep + why
```

* The material classifier is a multinomial logistic regression on frozen CLIP image embeddings (`eval/train_probe.py`), regularization chosen on the validation split, weights folded into a single 6×512 affine map (`data/probe.json`, 70 KB).
* Contaminant detection uses CLIP text embeddings of three prompts per item, averaged (`eval/trap_prompts.json` → `data/traps.json`). The "ask" threshold is chosen on the validation split so that it fires on at most ~10% of clean recyclables — a false alarm costs the user one tap on "No".
* The material-confidence threshold was set where auto-answered *validation* photos were ≥97% correct; on the untouched test set those auto-answered photos are 93.8% correct (reported below) — below the threshold the app asks.

## Results (held-out TrashNet test split, 425 photos never used for training or tuning)

Measured **inside headless Microsoft Edge with the deployed app code** (`eval/eval_browser.mjs` → `eval/browser_eval.json`):

| Metric | Value |
|---|---|
| Material accuracy, trained probe (6 classes) | **89.6%** |
| Material accuracy, zero-shot text prompts only (baseline) | 64.9% |
| Photos answered with no question | 80% |
| Accuracy on those auto-answered photos | **93.8%** |
| Contaminant question fires on clean recyclables | 10.2% |
| Inference time per photo (laptop CPU, WASM) | ~170 ms |

Per-class recall and the confusion matrix are in `eval/browser_eval.json`; the offline Node evaluation (`eval/eval_report.json`, 90.1%) agrees within half a point.

**Limitations.** The demo video audits TrashNet test photos (labelled as sample photos on screen), not a real bin, and the second audit is loaded immediately to show the chart — a real pilot repeats it a week later. TrashNet photos show one object on a plain background; real bins are messier, which is exactly why low-confidence results ask instead of answering. TrashNet has no labels for the 13 contaminants, so contaminant prompts are evaluated only for false alarms, and the user confirms every contaminant call. Rules files are conservative defaults — every program differs.

## Rethinking Waste: the problem and how we'd measure it

SecondLook targets **contamination of curbside and building recycling streams** — non-recyclable items placed in recycling bins ("wishcycling"), which lowers the value of sorted material, damages equipment and can send whole loads to landfill. We would measure success with the app's own bin-audit protocol: in a pilot (for example two floors of a residence hall), run a 20-item audit of each recycling bin twice a week for two weeks as a baseline, then post the auto-generated bin signs and promote the item check, and keep auditing for four more weeks. The outcome metric is the **change in contamination rate** (items that do not belong ÷ items sampled) against the baseline and against an untreated comparison floor, with the CSV export as the shared record.

## Run it

It is a static site — any web server works. The first visit downloads the ~90 MB model once (progress is shown); after that it opens offline.

```bash
cd secondlook
python -m http.server 8000        # then open http://localhost:8000
```

GitHub Pages: Settings → Pages → Deploy from branch → `main` / root.

## Tests

`node tests/rules.test.mjs` checks the model data (6×512 probe, unit-norm prompt embeddings, thresholds) and every rules file (all bins defined, every material and every contaminant the model can flag has a valid rule, hazardous items never map to curbside recycling).

## Reproduce the model and the numbers

```bash
# 1. TrashNet (MIT): https://github.com/garythung/trashnet  → data/dataset-resized.zip
# 2. embeddings with the same q8 CLIP model the browser uses (Node 20+)
npm install @huggingface/transformers@3.8.1
node eval/embed.mjs images list_train.txt emb_train.json     # also val, test
node eval/embed.mjs text eval/trap_prompts.json text_emb.json
# 3. train the probe, pick thresholds, export app data
python eval/train_probe.py <workdir> .
python eval/build_traps.py <workdir> .
# 4. measure inside the browser
node eval/eval_browser.mjs http://localhost:8000 list_test.txt eval/browser_eval.json
```

Splits: TrashNet's official `notrash` train/val/test lists, plus the `trash` class split 96/18/23 with a fixed seed (7).

## What's next

* Opt-in audit photos from real bins → fine-tune on messy, multi-item scenes.
* More rules files (contributed per city), and a "my hauler accepts this" override.
* Shared audits for a building (export/import CSV today; a tiny sync server later).

## Credits

* TrashNet dataset — Gary Thung and Mindy Yang (MIT License).
* CLIP ViT-B/32 (OpenAI), ONNX export `Xenova/clip-vit-base-patch32`; transformers.js by Hugging Face.

MIT License — see `LICENSE`.
