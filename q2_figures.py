"""Figures and tables for Q2.2, Q2.3 and Q2.4 (student A's share), from the saved results.

Reads (made by q2_1.py, q2_2_search.py and q2_final_and_study.py):
    results/q2_1/linear_seed*.pt, results/q2_2_search.json, results/q2_2_final.json,
    results/q2_3_study.json, results/q2_3_confusion.json, results/q2_4_inductive.json,
    results/w1_seed0.pt
Writes to results/figures/: one PDF (for the report) and one PNG (for quick viewing) per figure,
and results/part2_tables.tex with the tables of the report, so every number in them is
regenerated from the result files. No training happens here. Plain torch + matplotlib (no numpy).

Run: python q2_figures.py
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from load_data import CLASSES
from part2_common import mean_std

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(RES, "figures")
os.makedirs(FIG, exist_ok=True)

# print palette (study-design): blue, amber, teal, violet; text and axes colours
C = ["#2563eb", "#c98a00", "#0f9b76", "#6d4ae0"]
TEXT, AXIS = "#0f172a", "#475569"
plt.rcParams.update({"font.size": 11, "text.color": TEXT, "axes.labelcolor": TEXT,
                     "axes.edgecolor": AXIS, "xtick.color": AXIS, "ytick.color": AXIS,
                     "axes.grid": True, "grid.color": AXIS, "grid.alpha": 0.2,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.facecolor": "white", "figure.facecolor": "white"})


def load(name):
    with open(os.path.join(RES, name), encoding="utf-8") as f:
        return json.load(f)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=200)
    plt.close(fig)
    print("saved", name)


def pm(values, digits=1):
    m, s = mean_std(values)
    return f"{100 * m:.{digits}f} $\\pm$ {100 * s:.{digits}f}"


final = load("q2_2_final.json")
study = load("q2_3_study.json")
conf = load("q2_3_confusion.json")
ind = load("q2_4_inductive.json")
search = load("q2_2_search.json")
linear = [torch.load(os.path.join(RES, "q2_1", f"linear_seed{s}.pt"), weights_only=False)
          for s in (0, 1, 2)]

# ------------------------------------------------------------ Q2.2 learning curves (MLP vs linear)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 2.9))
for i, h in enumerate(final["histories"]):
    ep = range(1, len(h["train_loss"]) + 1)
    lab = "MLP" if i == 0 else None
    a1.plot(ep, h["train_loss"], color=C[0], alpha=0.85, label=lab)
    a2.plot(ep, [100 * v for v in h["val_score"]], color=C[0], alpha=0.85, label=lab)
    a2.plot(h["best_epoch"], 100 * h["val_score"][h["best_epoch"] - 1], "o", color=C[0])
for i, ck in enumerate(linear):
    h = ck["history"]
    ep = range(1, len(h["train_loss"]) + 1)
    lab = "linear (Q2.1)" if i == 0 else None
    a1.plot(ep, h["train_loss"], color=C[1], ls="--", alpha=0.85, label=lab)
    a2.plot(ep, [100 * v for v in h["val_score"]], color=C[1], ls="--", alpha=0.85, label=lab)
a1.set(xlabel="epoch", ylabel="training cross-entropy", title="Training loss (3 seeds each)")
a2.set(xlabel="epoch", ylabel="validation accuracy (%)",
       title="Validation accuracy (dot = restored epoch)")
a1.legend(frameon=False)
save(fig, "q2_2_learning_curves")

# ------------------------------------------------------------ Q2.3 confusion matrix (row-normalized)
cm = torch.tensor(conf["confusion_pooled"], dtype=torch.float64)
cmn = cm / cm.sum(dim=1, keepdim=True)
fig, ax = plt.subplots(figsize=(4.4, 3.9))
ax.grid(False)
im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=0.6)
for i in range(10):
    for j in range(10):
        ax.text(j, i, f"{100 * cmn[i, j].item():.0f}", ha="center", va="center", fontsize=7,
                color="white" if cmn[i, j] > 0.35 else TEXT)
ax.set_xticks(range(10), CLASSES, rotation=45, ha="right")
ax.set_yticks(range(10), CLASSES)
ax.set(xlabel="predicted class", ylabel="true class",
       title="Test confusion, % of each true class")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
save(fig, "q2_3_confusion")


# ------------------------------------------------------------ Q2.4 weights as images
def to_rgb(w):
    """A 12,288-vector of weights -> (64, 64, 3) image in [0, 1], 0.5 = zero weight.
    Symmetric scaling, so positive and negative weights stay comparable within one unit."""
    img = w.view(3, 64, 64).permute(1, 2, 0)
    return (0.5 + 0.5 * img / img.abs().max()).clamp(0, 1)


# The trained weights are dominated by their random initialization (training moves the MLP's
# first layer by about a quarter of its norm), so we also show the CHANGE from the initial
# weights. Those are rebuilt exactly: q2_1.py and part2_common.run call set_seed(seed) and then
# build the model on the CPU, so the same calls give the same initial weights.
from torch import nn
from part2_common import MLP
from train import set_seed

# Linear baseline: the trained class templates only (one row, to save space in the report).
# Their change from initialization was checked too and is as noisy as the templates themselves.
w_lin = linear[0]["state"]["linear.weight"]               # (10, 12288)
fig, axes = plt.subplots(1, 10, figsize=(11, 1.45))
for k in range(10):
    axes[k].imshow(to_rgb(w_lin[k]))
    axes[k].axis("off")
    axes[k].set_title(CLASSES[k], fontsize=10)
save(fig, "q2_4_linear_templates")

w1 = torch.load(os.path.join(RES, "w1_seed0.pt"))          # (128, 12288), first MLP layer
cfg = final["cfg"]
set_seed(0)
w10 = MLP(cfg["depth"], cfg["width"], cfg["act"], cfg["dropout"]).net[1].weight.detach()
d1 = w1 - w10
print(f"MLP first layer: |W| = {w1.norm():.2f}, |W0| = {w10.norm():.2f}, |W - W0| = {d1.norm():.2f}")
order = d1.norm(dim=1).argsort(descending=True)[:8]       # the 8 units that changed the most
fig, axes = plt.subplots(2, 8, figsize=(11, 2.9))   # the caption in the report says what is shown
for i, u in enumerate(order.tolist()):
    for row, w in enumerate((w1[u], d1[u])):
        axes[row, i].imshow(to_rgb(w))
        axes[row, i].axis("off")
    axes[0, i].set_title(f"unit {u}", fontsize=9)
axes[0, 0].text(-8, 32, "trained", rotation=90, ha="right", va="center", fontsize=10)
axes[1, 0].text(-8, 32, "change", rotation=90, ha="right", va="center", fontsize=10)
save(fig, "q2_4_mlp_first_layer")

# ------------------------------------------------------------ Q2.4 accuracy under shift
fig, ax = plt.subplots(figsize=(4.4, 3.9))
shifts = ind["shifts"]
for col, (mode, lab) in zip(C, (("zero", "shift, zero fill"), ("roll", "circular shift"))):
    curves = torch.tensor(ind["shift_curves"][mode], dtype=torch.float64) * 100   # (seeds, shifts)
    m, s = curves.mean(0), curves.std(0, unbiased=True)
    ax.plot(shifts, m, "o-", color=col, label=lab)
    ax.fill_between(shifts, m - s, m + s, color=col, alpha=0.15)
ax.axhline(10, color=AXIS, ls=":", lw=1)
ax.text(8, 10.8, "chance", ha="right", color=AXIS, fontsize=9)
ax.set(xlabel="shift to the right (pixels)", ylabel="test accuracy (%)",
       ylim=(0, 40), title="Shifts cost the MLP little")
ax.legend(frameon=False, loc="lower left")
save(fig, "q2_4_shift")

# ------------------------------------------------------------ tables (LaTeX) for the report
lines = []
best = search["best"]["cfg"]
lines += ["% Q2.2: stage-2 rerun of the 5 best search configurations (seeds 0, 1, 2)",
          "\\begin{tabular}{lllllrr}", "\\toprule",
          "depth & width & act. & optimizer & lr & val (\\%) & test (\\%) \\\\", "\\midrule"]
for r in sorted(search["stage2"], key=lambda r: -r["val_mean"]):
    c = r["cfg"]
    lines.append(f"{c['depth']} & {c['width']} & {c['act']} & {c['opt']} & {c['lr']:.4f} & "
                 f"{pm(r['val_accs'])} & {pm(r['test_accs'])} \\\\")
lines += ["\\bottomrule", "\\end{tabular}", ""]

lines += ["% Q2.2: linear baseline vs selected MLP",
          "\\begin{tabular}{lrrr}", "\\toprule",
          "model & parameters & val (\\%) & test (\\%) \\\\", "\\midrule"]
lv = [ck["history"]["val_score"][ck["history"]["best_epoch"] - 1] for ck in linear]
lt = [ck["test_accuracy"] for ck in linear]
lines.append(f"linear (Q2.1) & 122,890 & {pm(lv)} & {pm(lt)} \\\\")
lines.append(f"MLP (Q2.2) & {final['params']:,} & {pm(final['val_accs'])} & {pm(final['test_accs'])} \\\\")
lines += ["\\bottomrule", "\\end{tabular}", ""]

names = {"depth": "depth", "width": "width", "dropout": "dropout", "lr": "learning rate",
         "wd": "weight decay", "normalize": "input normalization", "flip": "horizontal flips"}
base_val = {"depth": best["depth"], "width": best["width"], "dropout": best["dropout"],
            "lr": best["lr"], "wd": best["wd"], "normalize": True, "flip": False}
lines += ["% Q2.3: one factor at a time from the selected MLP, same budget (30 epochs, patience 8)",
          "\\begin{tabular}{llrrrr}", "\\toprule",
          "factor & value & params & best epoch & val (\\%) & test (\\%) \\\\", "\\midrule",
          f"base & -- & {final['params']:,} & {sum(final['best_epochs']) / 3:.1f} & "
          f"{pm(final['val_accs'])} & {pm(final['test_accs'])} \\\\", "\\midrule"]
for factor, label in names.items():
    for level, r in study[factor].items():
        lines.append(f"{label} & {level} (base {base_val[factor]}) & {r['params']:,} & "
                     f"{sum(r['best_epochs']) / 3:.1f} & {pm(r['val_accs'])} & {pm(r['test_accs'])} \\\\")
lines += ["\\bottomrule", "\\end{tabular}", ""]

pca = conf["per_class_acc_pooled"]
lines += ["% Q2.3: per-class test accuracy of the best MLP (3 seeds pooled)",
          "\\begin{tabular}{" + "c" * 10 + "}", "\\toprule",
          " & ".join(CLASSES) + " \\\\", "\\midrule",
          " & ".join(f"{100 * a:.1f}" for a in pca) + " \\\\", "\\bottomrule", "\\end{tabular}", ""]

lines += ["% Q2.4: fixed pixel permutation (seed 0), retrained from scratch",
          "\\begin{tabular}{lrr}", "\\toprule", "input & val (\\%) & test (\\%) \\\\", "\\midrule",
          f"original pixels & {pm(ind['unpermuted']['val_accs'])} & {pm(ind['unpermuted']['test_accs'])} \\\\",
          f"permuted pixels & {pm(ind['permuted']['val_accs'])} & {pm(ind['permuted']['test_accs'])} \\\\",
          "\\bottomrule", "\\end{tabular}"]
with open(os.path.join(RES, "part2_tables.tex"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("saved part2_tables.tex")
