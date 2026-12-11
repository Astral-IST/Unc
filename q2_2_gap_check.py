"""Diagnostic for Q2.2: why is the validation accuracy of the selected MLP ~6 points above its test
accuracy? (Diagnostic only: nothing here is used to select a model.)

Checks
  A. Class balance and exact image duplicates between splits.
  B. Fixed-epoch curves, NO best-epoch selection: train the selected config for E epochs on
     5,500 training images, keep 1,000 other training images as a "pseudo-validation" set, and
     print the accuracy on pseudo-val / real val / test after every epoch. If real val is above
     both pseudo-val and test at every epoch, the validation split is simply easier. If all three
     agree, the gap comes from selecting the best epoch and configuration on validation.
  C. Per-class accuracy on validation and test of the selected configuration.
"""

import json
import os

import torch
import torch.nn.functional as F

from data import ImageDataset
from metrics import accuracy, per_class_accuracy
from load_data import CLASSES
from part2_common import MLP, get_context, make_optimizer, mean_std, predict
from train import set_seed
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
cfg = json.load(open(os.path.join(HERE, "results", "q2_2_search.json")))["best"]["cfg"]
E, SEEDS = 20, (0, 1, 2)
ctx = get_context()
data = ctx["data"]

# ----------------------------------------------------------------------------- A
print("A. class counts (train / val / test):")
for split in ("train", "validation", "test"):
    print(f"  {split:10s}", torch.bincount(data[split]["labels"], minlength=10).tolist())


def hashes(split):
    return {bytes(img.flatten().tolist()) for img in data[split]["images"]}


h = {s: hashes(s) for s in ("train", "validation", "test")}
print("  exact duplicate images: train∩val =", len(h["train"] & h["validation"]),
      "| train∩test =", len(h["train"] & h["test"]), "| val∩test =", len(h["validation"] & h["test"]))
print("  distinct images per split:", {s: len(v) for s, v in h.items()})

# ----------------------------------------------------------------------------- B
g = torch.Generator().manual_seed(123)
perm = torch.randperm(6500, generator=g)
pv_idx, tr_idx = perm[:1000], perm[1000:]
mean, std = ctx["mean"], ctx["std"]
imgs, labs = data["train"]["images"], data["train"]["labels"]
train_ds = ImageDataset(imgs[tr_idx], labs[tr_idx], mean, std)
pseudo = DataLoader(ImageDataset(imgs[pv_idx], labs[pv_idx], mean, std), batch_size=500)
_, val_loader, test_loader = ctx["loaders"]
train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True)
y_pv, y_val, y_test = labs[pv_idx], data["validation"]["labels"], data["test"]["labels"]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

curves = {"pseudo": [], "val": [], "test": []}
last_models = []
for seed in SEEDS:
    set_seed(seed)
    model = MLP(cfg["depth"], cfg["width"], cfg["act"], cfg["dropout"]).to(device)
    opt = make_optimizer(model, cfg)
    row = {"pseudo": [], "val": [], "test": []}
    for _ in range(E):
        model.train()
        for x, y in train_loader:
            loss = F.cross_entropy(model(x.to(device)), y.to(device))
            opt.zero_grad(); loss.backward(); opt.step()
        row["pseudo"].append(accuracy(predict(model, pseudo), y_pv))
        row["val"].append(accuracy(predict(model, val_loader), y_val))
        row["test"].append(accuracy(predict(model, test_loader), y_test))
    for k in curves:
        curves[k].append(row[k])
    last_models.append(model)

print(f"\nB. fixed-epoch curves, mean over {len(SEEDS)} seeds (no epoch selection), % accuracy")
print("  epoch | pseudo-val |   val  |  test")
for e in range(E):
    m = {k: mean_std([c[e] for c in curves[k]])[0] * 100 for k in curves}
    print(f"  {e + 1:5d} | {m['pseudo']:10.1f} | {m['val']:6.1f} | {m['test']:5.1f}")
best = {k: max(range(E), key=lambda e, k=k: mean_std([c[e] for c in curves[k]])[0]) for k in curves}
print("  best epoch of each curve (1-based):", {k: v + 1 for k, v in best.items()})

# ----------------------------------------------------------------------------- C
print("\nC. per-class accuracy of the last fixed-epoch model (seed 0), %")
m0 = last_models[0]
pv, pt = per_class_accuracy(predict(m0, val_loader), y_val), per_class_accuracy(predict(m0, test_loader), y_test)
for i, c in enumerate(CLASSES):
    print(f"  {c:11s} val {pv[i] * 100:5.1f} | test {pt[i] * 100:5.1f}")
