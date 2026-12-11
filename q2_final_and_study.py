"""Q2.2 final runs + Q2.3 one-factor-at-a-time study + Q2.4 inductive-bias experiments.

Everything starts from the configuration selected in q2_2_search.py (results/q2_2_search.json).
Outputs (all in results/): q2_2_final.json, q2_3_study.json, q2_4_inductive.json, w1_seed0.pt,
and the model checkpoints in checkpoints/ (not to be submitted).

Run: python q2_final_and_study.py
"""

import json
import os
import time

import torch

from inductive import accuracy_under_shift, permuted_context
from part2_common import fmt, get_context, mean_std, run
from metrics import confusion_matrix, per_class_accuracy

HERE = os.path.dirname(os.path.abspath(__file__))
RES, CKPT = os.path.join(HERE, "results"), os.path.join(HERE, "checkpoints")
os.makedirs(RES, exist_ok=True); os.makedirs(CKPT, exist_ok=True)
SEEDS = (0, 1, 2)
BASE = json.load(open(os.path.join(RES, "q2_2_search.json")))["best"]["cfg"]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ctx = get_context()
t0 = time.time()


def say(msg):
    print(f"{msg} | {time.time() - t0:.0f}s", flush=True)


def summarize(results):
    return {"val_accs": [r["val_acc"] for r in results], "test_accs": [r["test_acc"] for r in results],
            "params": results[0]["params"], "best_epochs": [r["history"]["best_epoch"] for r in results]}


# ------------------------------------------------------------------ Q2.2 final runs (with curves)
final = [run(ctx, BASE, s, device=device) for s in SEEDS]
for r in final:
    torch.save(r["model"].state_dict(), os.path.join(CKPT, f"mlp_best_seed{r['seed']}.pt"))
out = summarize(final)
out["cfg"] = BASE
out["histories"] = [{k: r["history"][k] for k in ("train_loss", "val_score", "best_epoch")} for r in final]
out["test_preds"] = [r["test_preds"].tolist() for r in final]
json.dump(out, open(os.path.join(RES, "q2_2_final.json"), "w"))
say(f"[2.2 final] val {fmt(out['val_accs'])} test {fmt(out['test_accs'])}")

# ------------------------------------------------------------------ Q2.3 one-factor-at-a-time
FACTORS = {"depth": [1, 3, 4], "width": [64, 256, 512], "dropout": [0.0, 0.4, 0.6],
           "lr": [0.0011, 0.01], "wd": [0.0, 1e-2], "normalize": [False], "flip": [True]}
study = {"base": out}
n_total = sum(len(v) for v in FACTORS.values())
n = 0
for factor, levels in FACTORS.items():
    study[factor] = {}
    for level in levels:
        cfg = dict(BASE); cfg[factor] = level          # change ONE factor, all else identical
        res = [run(ctx, cfg, s, device=device) for s in SEEDS]
        study[factor][str(level)] = summarize(res)
        n += 1
        say(f"[2.3 {n}/{n_total}] {factor}={level}: val {fmt(study[factor][str(level)]['val_accs'])} "
            f"test {fmt(study[factor][str(level)]['test_accs'])}")
json.dump(study, open(os.path.join(RES, "q2_3_study.json"), "w"))

# per-class accuracy and confusion matrix of the best model, pooled over the 3 seeds
y_test = ctx["data"]["test"]["labels"]
pooled_pred = torch.cat([torch.tensor(p) for p in out["test_preds"]])
pooled_true = y_test.repeat(len(SEEDS))
conf = confusion_matrix(pooled_pred, pooled_true)
json.dump({"confusion_pooled": conf.tolist(),
           "per_class_acc_pooled": per_class_accuracy(pooled_pred, pooled_true).tolist()},
          open(os.path.join(RES, "q2_3_confusion.json"), "w"))
say("[2.3] confusion matrix saved")

# ------------------------------------------------------------------ Q2.4 inductive biases
test_images = ctx["loaders"][2].dataset.images        # normalized test images (1000, 3, 64, 64)
shifts = list(range(0, 9))
curves = {"zero": [], "roll": []}
for r in final:
    for mode in curves:
        curves[mode].append(accuracy_under_shift(r["model"].to(device), test_images, y_test, shifts, mode))
torch.save(final[0]["model"].net[1].weight.detach().cpu(), os.path.join(RES, "w1_seed0.pt"))

pctx = permuted_context(ctx, perm_seed=0)
perm_res = [run(pctx, BASE, s, device=device) for s in SEEDS]
perm = summarize(perm_res)
json.dump({"shifts": shifts, "shift_curves": curves, "permuted": perm, "unpermuted": summarize(final)},
          open(os.path.join(RES, "q2_4_inductive.json"), "w"))
say(f"[2.4] permuted: val {fmt(perm['val_accs'])} test {fmt(perm['test_accs'])}")
say("DONE")
