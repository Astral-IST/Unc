"""Q2.2: tune the MLP on the validation set.

Stage 1: random search over depth, width, activation, dropout, optimizer, learning rate and weight
         decay. One seed (100), a fixed budget of at most 30 epochs with early stopping.
         The test set is NOT evaluated during the search (eval_test=False).
Stage 2: the 5 best configurations of stage 1 are rerun with seeds 0, 1, 2; the winner is the one
         with the highest MEAN VALIDATION accuracy. Only then are the test accuracies read.

Results go to results/q2_2_search.json. Run: python q2_2_search.py
"""

import json
import os
import random
import time

import torch

from part2_common import fmt, get_context, mean_std, run

N_RANDOM, N_TOP, BUDGET, PATIENCE = 40, 5, 30, 8
SEARCH_SEED, FINAL_SEEDS = 100, (0, 1, 2)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "q2_2_search.json")


def sample_config(rng):
    opt = rng.choice(["adam", "adamw", "sgd"])
    lr = 10 ** rng.uniform(-3.5, -2.5) if opt != "sgd" else 10 ** rng.uniform(-2.5, -1.0)
    return dict(depth=rng.choice([1, 2, 3, 4]), width=rng.choice([128, 256, 512, 1024]),
                act=rng.choice(["relu", "gelu", "tanh"]), dropout=rng.choice([0.0, 0.2, 0.4, 0.5]),
                opt=opt, lr=round(lr, 6), momentum=0.9 if opt == "sgd" else 0.0,
                wd=rng.choice([0.0, 1e-4, 1e-3]) if opt != "adamw" else rng.choice([1e-3, 1e-2, 1e-1]),
                schedule=rng.choice([None, "cosine"]), batch_size=128,
                epochs=BUDGET, patience=PATIENCE)


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    ctx = get_context()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = random.Random(0)
    configs = [sample_config(rng) for _ in range(N_RANDOM)]
    results = {"stage1": [], "stage2": []}
    t0 = time.time()

    for i, cfg in enumerate(configs, 1):
        r = run(ctx, cfg, SEARCH_SEED, device=device, eval_test=False)
        results["stage1"].append({"cfg": cfg, "val_acc": r["val_acc"], "params": r["params"],
                                  "best_epoch": r["history"]["best_epoch"]})
        print(f"[stage1 {i}/{N_RANDOM}] val {r['val_acc']:.4f} params {r['params']} "
              f"{cfg['depth']}x{cfg['width']} {cfg['act']} do={cfg['dropout']} {cfg['opt']} "
              f"lr={cfg['lr']} | {time.time() - t0:.0f}s", flush=True)

    top = sorted(results["stage1"], key=lambda e: -e["val_acc"])[:N_TOP]
    for j, entry in enumerate(top, 1):
        vals, tests = [], []
        for s in FINAL_SEEDS:
            r = run(ctx, entry["cfg"], s, device=device)
            vals.append(r["val_acc"]); tests.append(r["test_acc"])
        results["stage2"].append({"cfg": entry["cfg"], "val_accs": vals, "test_accs": tests,
                                  "val_mean": mean_std(vals)[0], "params": r["params"]})
        print(f"[stage2 {j}/{N_TOP}] val {fmt(vals)} | {time.time() - t0:.0f}s", flush=True)

    best = max(results["stage2"], key=lambda e: e["val_mean"])
    results["best"] = best
    print("BEST (by mean validation accuracy):", best["cfg"])
    print("val  ", fmt(best["val_accs"]), "| test", fmt(best["test_accs"]), "| params", best["params"])
    with open(OUT, "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
