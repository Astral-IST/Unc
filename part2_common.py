"""Shared Part 2 pipeline: data, configurable MLP, one-call experiment runner, torch-only stats.

Everything here is plain PyTorch (no numpy), as Parts 2 and 3 require. The skeleton files
(data.py, train.py, metrics.py, load_data.py) are used unchanged.

Typical use:
    ctx = get_context()                       # data + normalization statistics, loaded once
    cfg = dict(depth=2, width=512, act="relu", dropout=0.2, opt="adam", lr=1e-3, wd=0.0,
               batch_size=128, epochs=40, patience=8)
    res = run(ctx, cfg, seed=0)               # trains, restores the best-validation epoch, tests
    print(res["val_acc"], res["test_acc"], res["params"])
    print(mean_std([run(ctx, cfg, s)["test_acc"] for s in (0, 1, 2)]))
"""

import torch
import torch.nn.functional as F
from torch import nn

from data import channel_stats, image_loaders
from load_data import load_coco_dominant10
from metrics import accuracy
from train import count_parameters, get_device, set_seed, train

IN_DIM = 3 * 64 * 64
NUM_CLASSES = 10
ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh, "gelu": nn.GELU, "leaky_relu": nn.LeakyReLU}


# ---------------------------------------------------------------------------------- model
class MLP(nn.Module):
    """Flatten -> [Linear -> activation -> dropout] x depth -> Linear(num_classes).

    depth = 0 gives the linear classifier (multinomial logistic regression) of Q2.1.
    """

    def __init__(self, depth=2, width=512, act="relu", dropout=0.0,
                 in_dim=IN_DIM, num_classes=NUM_CLASSES):
        super().__init__()
        layers, d = [nn.Flatten()], in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, width), ACTIVATIONS[act](), nn.Dropout(dropout)]
            d = width
        layers.append(nn.Linear(d, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------------------------- data
def get_context(batch_size=128, flip=False, normalize=True):
    """Load the data once and return a dict with data, normalization statistics and loaders.
    `normalize=False` is for the input-normalization experiment of Q2.3."""
    data = load_coco_dominant10()
    mean, std = channel_stats(data["train"]["images"])      # training set only
    m, s = (mean, std) if normalize else (None, None)
    loaders = image_loaders(data, batch_size=batch_size, mean=m, std=s, flip=flip)
    return {"data": data, "mean": mean, "std": std, "loaders": loaders,
            "batch_size": batch_size, "flip": flip, "normalize": normalize}


# ---------------------------------------------------------------------------------- eval
@torch.no_grad()
def predict(model, loader):
    """Predicted class of every example of `loader`, in dataset order (loader not shuffled)."""
    model.eval()
    device = next(model.parameters()).device
    return torch.cat([model(x.to(device)).argmax(-1).cpu() for x, _ in loader])


# ---------------------------------------------------------------------------------- runner
def make_optimizer(model, cfg):
    name, lr, wd = cfg["opt"], cfg["lr"], cfg.get("wd", 0.0)
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=cfg.get("momentum", 0.0),
                               weight_decay=wd)
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    raise ValueError(name)


def run(ctx, cfg, seed, device=None, verbose=False, model_fn=None, eval_test=True):
    """Train one model with the provided loop and return its results.

    The loop restores the epoch with the best validation accuracy, so `test_acc` is the test
    accuracy of that checkpoint (the test set is touched once, after training).
    `model_fn(cfg)` may build any model (used for the CNN later); default is the MLP.
    """
    # loaders depend on batch size / augmentation: rebuild only when they differ from the context
    bs, flip = cfg.get("batch_size", ctx["batch_size"]), cfg.get("flip", ctx["flip"])
    normalize = cfg.get("normalize", ctx["normalize"])
    if (bs, flip, normalize) != (ctx["batch_size"], ctx["flip"], ctx["normalize"]):
        train_loader, val_loader, test_loader = image_loaders(
            ctx["data"], batch_size=bs, flip=flip,
            mean=ctx["mean"] if normalize else None, std=ctx["std"] if normalize else None)
    else:
        train_loader, val_loader, test_loader = ctx["loaders"]

    set_seed(seed)
    model = (model_fn or (lambda c: MLP(c["depth"], c["width"], c["act"], c["dropout"])))(cfg)
    optimizer = make_optimizer(model, cfg)
    scheduler = None
    if cfg.get("schedule") == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])

    labels_val = ctx["data"]["validation"]["labels"]
    labels_test = ctx["data"]["test"]["labels"]
    history = train(model, optimizer,
                    loss_fn=lambda m, batch: F.cross_entropy(m(batch[0]), batch[1]),
                    train_loader=train_loader,
                    val_score_fn=lambda m: accuracy(predict(m, val_loader), labels_val),
                    epochs=cfg["epochs"], scheduler=scheduler, patience=cfg.get("patience"),
                    device=device, verbose=verbose)
    val_preds = predict(model, val_loader)
    # eval_test=False during hyperparameter search: the test set is not looked at at all
    test_preds = predict(model, test_loader) if eval_test else None
    return {"val_acc": accuracy(val_preds, labels_val),
            "test_acc": accuracy(test_preds, labels_test) if eval_test else None,
            "test_preds": test_preds, "history": history,
            "params": count_parameters(model), "model": model, "seed": seed, "cfg": cfg}


# ---------------------------------------------------------------------------------- stats
def mean_std(values):
    """(mean, standard deviation) of a list of numbers, with torch. The std is the sample
    standard deviation (divides by n - 1), which is the right one for a few seeds."""
    t = torch.tensor(values, dtype=torch.float64)
    return t.mean().item(), (t.std(unbiased=True).item() if len(values) > 1 else 0.0)


def fmt(values, scale=100.0, digits=2):
    """'mean ± std' string, in percent by default."""
    m, s = mean_std(values)
    return f"{m * scale:.{digits}f} ± {s * scale:.{digits}f}"
