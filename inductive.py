"""Tools for the inductive-bias experiments of Q2.4 (and Q2.5, which repeats them with a CNN).

Both functions work with ANY model that maps images (B, 3, 64, 64) to class scores, so the CNN of
Q2.5 can reuse them unchanged.

* `accuracy_under_shift`: evaluate a trained model on test images shifted by 0, 1, 2, ... pixels.
* `permuted_context`: the same dataset with ONE fixed random permutation of the 64 x 64 pixel
  positions applied to every image of every split (the permutation is the same for all channels
  and all images). Retrain from scratch on it with `part2_common.run(pctx, cfg, seed)`.
"""

import torch
import torch.nn.functional as F

from data import channel_stats, image_loaders
from metrics import accuracy


def shift_images(x, s, mode="zero"):
    """Shift a batch of images (B, C, H, W) by `s` pixels to the right.

    mode="zero": the pixels that leave the image are lost and the new column is filled with 0.
                 The images are already normalized, so 0 is the average training colour.
    mode="roll": circular shift (the pixels re-enter on the left), the cyclic shift S of Q1.1.
    """
    if s == 0:
        return x
    if mode == "roll":
        return torch.roll(x, shifts=s, dims=-1)
    return F.pad(x, (s, 0))[..., :x.shape[-1]]


@torch.no_grad()
def accuracy_under_shift(model, images, labels, shifts, mode="zero", batch_size=500):
    """Accuracy of `model` on `images` (normalized float tensor (N, 3, H, W)) shifted by each s."""
    model.eval()
    device = next(model.parameters()).device
    out = []
    for s in shifts:
        preds = torch.cat([model(shift_images(images[i:i + batch_size], s, mode).to(device)).argmax(-1).cpu()
                           for i in range(0, len(images), batch_size)])
        out.append(accuracy(preds, labels))
    return out


def permuted_context(ctx, perm_seed=0, batch_size=None):
    """Copy of `ctx` (see part2_common.get_context) whose images have their 4096 pixel positions
    shuffled by a fixed random permutation, identical for train, validation and test."""
    g = torch.Generator().manual_seed(perm_seed)
    perm = torch.randperm(64 * 64, generator=g)
    data = {}
    for split in ("train", "validation", "test"):
        d = dict(ctx["data"][split])
        n = d["images"].shape[0]
        d["images"] = d["images"].view(n, 3, 64 * 64)[:, :, perm].reshape(n, 3, 64, 64).contiguous()
        data[split] = d
    mean, std = channel_stats(data["train"]["images"])      # permutation-invariant, kept for clarity
    bs = batch_size or ctx["batch_size"]
    return {"data": data, "mean": mean, "std": std, "perm": perm, "batch_size": bs,
            "flip": False, "normalize": True,
            "loaders": image_loaders(data, batch_size=bs, mean=mean, std=std)}
