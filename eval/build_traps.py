"""Build data/traps.json (text-prompt embeddings for contaminant items) and pick the confirmation threshold on the
VALIDATION split: the lowest threshold whose false-alarm rate on clean recyclables (glass/paper/cardboard/plastic/metal)
stays at or below 10%. Reports the same numbers on the held-out TEST split into eval/eval_report.json.
Also picks the minimum material confidence below which the app asks the user instead of guessing.
usage: python build_traps.py <workdir> <app_dir>"""
import json, sys
from pathlib import Path
import numpy as np

W = Path(sys.argv[1]); APP = Path(sys.argv[2])
txt = json.loads((W / "text_emb.json").read_text())
LABEL = {"greasy_pizza_box": "Greasy pizza box", "plastic_bag": "Plastic bag or film", "coffee_cup": "Disposable coffee cup",
         "foam": "Polystyrene foam", "chip_bag": "Chip bag / snack wrapper", "battery": "Battery", "food_waste": "Food waste",
         "tangler": "Cords, hoses or string lights", "ceramic_broken_glass": "Ceramics or drinking glass", "receipt": "Thermal receipt",
         "carton": "Milk or juice carton", "aerosol": "Aerosol can", "tissue": "Tissues or paper towels"}
keys = list(txt.keys())
T = np.array([txt[k] for k in keys]); trap_idx = [i for i, k in enumerate(keys) if not k.startswith("_")]
SCALE = 100.0
probe = json.loads((APP / "data" / "probe.json").read_text())
Wp = np.array(probe["W"]); bp = np.array(probe["b"]); CL = probe["classes"]


def stats(split):
    d = json.loads((W / f"emb_{split}.json").read_text())
    X = np.array([r["e"] for r in d]); y = np.array([r["label"] for r in d])
    Z = SCALE * X @ T.T; Z -= Z.max(1, keepdims=True); P = np.exp(Z); P /= P.sum(1, keepdims=True)
    trapP = P[:, trap_idx].max(1); trapK = np.array(keys)[trap_idx][P[:, trap_idx].argmax(1)]
    L = X @ Wp.T + bp; L -= L.max(1, keepdims=True); PM = np.exp(L); PM /= PM.sum(1, keepdims=True)
    return X, y, trapP, trapK, PM


Xv, yv, tPv, tKv, PMv = stats("val")
clean_v = yv != "trash"
thr = None
for t in np.arange(0.15, 0.95, 0.01):
    if (tPv[clean_v] >= t).mean() <= 0.10:
        thr = round(float(t), 2); break
# material confidence: lowest value at which accepted (not asked) predictions are >= 97% correct on validation
pred_v = np.array(CL)[PMv.argmax(1)]; conf_v = PMv.max(1)
minc = 0.5
for c in np.arange(0.30, 0.99, 0.01):
    m = conf_v >= c
    if m.sum() and (pred_v[m] == yv[m]).mean() >= 0.97:
        minc = round(float(c), 2); break

Xt, yt, tPt, tKt, PMt = stats("test")
clean_t = yt != "trash"
pred_t = np.array(CL)[PMt.argmax(1)]; conf_t = PMt.max(1)
acc_mask = (conf_t >= minc) & ~(tPt >= thr)
rep_path = APP / "eval" / "eval_report.json"
rep = json.loads(rep_path.read_text())
rep.update({
    "trap_threshold": thr, "trap_scale": SCALE, "min_material_conf": minc,
    "trap_false_alarm_clean": round(float((tPt[clean_t] >= thr).mean()), 4),
    "trap_fire_rate_on_trash_class": round(float((tPt[~clean_t] >= thr).mean()), 4),
    "trap_hits_on_trash_class": {k: int(v) for k, v in zip(*np.unique(tKt[(~clean_t) & (tPt >= thr)], return_counts=True))},
    "auto_answer_share": round(float(acc_mask.mean()), 4),
    "auto_answer_accuracy": round(float((pred_t[acc_mask] == yt[acc_mask]).mean()), 4),
    "note": "auto_answer = photos answered without any question (material confidence >= min_material_conf and no contaminant prompt fired); all others ask the user one question.",
})
rep_path.write_text(json.dumps(rep, indent=1))
(APP / "data" / "traps.json").write_text(json.dumps({
    "model": probe["model"], "scale": SCALE, "threshold": thr, "min_material_conf": minc,
    "label": LABEL, "emb": {k: txt[k] for k in keys},
}))
print(json.dumps({k: rep[k] for k in rep if k.startswith(("trap", "min", "auto", "test"))}, indent=1))
