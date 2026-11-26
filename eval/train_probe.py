"""Train a linear probe (multinomial logistic regression) on frozen CLIP ViT-B/32 image embeddings for TrashNet's
six material classes, choose L2 strength on the validation split, report held-out test accuracy, and export
weights for the browser app. Also reports the zero-shot (text-prompt) baseline on the same test split.
usage: python train_probe.py <workdir> <app_data_dir>"""
import json, sys
from pathlib import Path
import numpy as np

W = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ["glass", "paper", "cardboard", "plastic", "metal", "trash"]


def load(split):
    d = json.loads((W / f"emb_{split}.json").read_text())
    X = np.array([r["e"] for r in d], dtype=np.float64)
    y = np.array([CLASSES.index(r["label"]) for r in d])
    return X, y, [r["path"] for r in d]


Xtr, ytr, _ = load("train"); Xva, yva, _ = load("val"); Xte, yte, pte = load("test")
mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-6
f = lambda X: (X - mu) / sd


def train(X, y, lam, epochs=600, lr=0.5):
    n, d = X.shape; k = len(CLASSES)
    Wt = np.zeros((d, k)); b = np.zeros(k); Y = np.eye(k)[y]
    # class-balanced weights (trash is the smallest class)
    cw = (n / (k * np.bincount(y, minlength=k)))[y][:, None]
    for _ in range(epochs):
        Z = X @ Wt + b; Z -= Z.max(1, keepdims=True); P = np.exp(Z); P /= P.sum(1, keepdims=True)
        G = cw * (P - Y) / n
        Wt -= lr * (X.T @ G + lam * Wt); b -= lr * G.sum(0)
    return Wt, b


def acc(Wt, b, X, y):
    return float(((X @ Wt + b).argmax(1) == y).mean())


best = None
for lam in [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1]:
    Wt, b = train(f(Xtr), ytr, lam)
    a = acc(Wt, b, f(Xva), yva)
    print(f"lambda={lam:g} val_acc={a:.4f}")
    if best is None or a > best[0]:
        best = (a, lam, Wt, b)
va_acc, lam, Wt, b = best
# retrain on train+val with chosen lambda, evaluate once on test
Xall = np.vstack([Xtr, Xva]); yall = np.concatenate([ytr, yva])
Wt, b = train(f(Xall), yall, lam)
pred = (f(Xte) @ Wt + b).argmax(1)
test_acc = float((pred == yte).mean())
cm = np.zeros((6, 6), int)
for t, p in zip(yte, pred):
    cm[t, p] += 1

# zero-shot baseline with the material prompt ensembles
txt = json.loads((W / "text_emb.json").read_text())
T = np.array([txt[f"_material_{c}"] for c in CLASSES])
zs = (Xte @ T.T).argmax(1)
zs_acc = float((zs == yte).mean())

# fold standardization into the weights so the browser does a single affine map on the raw normalized embedding
Wfold = Wt / sd[:, None]
bfold = b - mu @ Wfold
assert np.allclose(Xte @ Wfold + bfold, f(Xte) @ Wt + b)
(OUT / "data" / "probe.json").write_text(json.dumps({
    "classes": CLASSES, "W": np.round(Wfold.T, 6).tolist(), "b": np.round(bfold, 6).tolist(),
    "model": "Xenova/clip-vit-base-patch32 (q8 vision encoder, image_embeds L2-normalized)",
}))
report = {
    "dataset": "TrashNet (garythung/trashnet, MIT), resized 512x384; official notrash train/val/test file lists, trash class split 96/18/23 with seed 7",
    "n": {"train": int(len(ytr)), "val": int(len(yva)), "test": int(len(yte))},
    "lambda": lam, "val_acc": round(va_acc, 4), "test_acc_linear_probe": round(test_acc, 4),
    "test_acc_zero_shot": round(zs_acc, 4),
    "per_class_recall": {c: round(cm[i, i] / max(cm[i].sum(), 1), 4) for i, c in enumerate(CLASSES)},
    "confusion_matrix_rows_true_cols_pred": cm.tolist(), "classes": CLASSES,
}
(OUT / "eval" / "eval_report.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
