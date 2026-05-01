"""Run a trained IFSPredictor on freshly-sampled IFS images and visualize
the prediction by re-rendering the attractor from the predicted parameters.

    python infer.py --ckpt checkpoints/ifs_predictor.pt --n 6
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from fractal.ifs import IFSParams, render_ifs, sample_random_ifs
from model import IFSPredictor


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/ifs_predictor.pt")
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--out", default="output/predictions.png")
    return p.parse_args()


def main():
    args = parse_args()
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    n_maps = ckpt["n_maps"]
    image_size = ckpt["image_size"]

    model = IFSPredictor(n_maps=n_maps)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    rng = np.random.default_rng(args.seed)
    fig, axes = plt.subplots(args.n, 2, figsize=(5, 2.4 * args.n))
    if args.n == 1:
        axes = axes[None, :]

    for i in range(args.n):
        ifs_true = sample_random_ifs(n_maps=n_maps, seed=int(rng.integers(2**31)))
        img_true = render_ifs(ifs_true, size=image_size, n_iter=8_000,
                              seed=int(rng.integers(2**31)))

        x = torch.from_numpy(img_true).unsqueeze(0).unsqueeze(0).float()
        with torch.no_grad():
            pred_vec = model(x).squeeze(0).numpy()

        ifs_pred = IFSParams.from_vector(pred_vec, n_maps=n_maps)
        try:
            img_pred = render_ifs(ifs_pred, size=image_size, n_iter=8_000, seed=0)
        except Exception:
            # predicted maps may not be contractions; render may diverge
            img_pred = np.zeros_like(img_true)

        axes[i, 0].imshow(img_true, cmap="magma")
        axes[i, 0].set_title("target", fontsize=9)
        axes[i, 0].set_axis_off()
        axes[i, 1].imshow(img_pred, cmap="magma")
        axes[i, 1].set_title("predicted-params re-render", fontsize=9)
        axes[i, 1].set_axis_off()

    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
