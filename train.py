"""Train IFSPredictor to regress IFS parameters from rendered images.

Quick start:
    python train.py
    python train.py --n-train 4000 --n-val 400 --epochs 30 --batch 64
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from fractal.dataset import IFSDataset, build_dataset
from model import IFSPredictor


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--n-train", type=int, default=2000)
    p.add_argument("--n-val", type=int, default=200)
    p.add_argument("--n-maps", type=int, default=4)
    p.add_argument("--image-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="checkpoints/ifs_predictor.pt")
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"generating {args.n_train} train + {args.n_val} val IFS samples ...")
    t0 = time.time()
    train_imgs, train_params = build_dataset(args.n_train, n_maps=args.n_maps,
                                             image_size=args.image_size, seed=args.seed)
    val_imgs, val_params = build_dataset(args.n_val, n_maps=args.n_maps,
                                         image_size=args.image_size, seed=args.seed + 1)
    print(f"  done in {time.time() - t0:.1f}s   shapes: imgs {train_imgs.shape}  params {train_params.shape}")

    train_ds = IFSDataset(train_imgs, train_params)
    val_ds = IFSDataset(val_imgs, val_params)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = IFSPredictor(n_maps=args.n_maps).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: {n_params:,} params on {device}")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        n_seen = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            pred = model(x)
            loss = loss_fn(pred, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            train_loss += loss.item() * x.size(0)
            n_seen += x.size(0)
        train_loss /= n_seen

        model.eval()
        val_loss = 0.0
        n_seen = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x)
                val_loss += loss_fn(pred, y).item() * x.size(0)
                n_seen += x.size(0)
        val_loss /= n_seen

        history.append((epoch, train_loss, val_loss))
        print(f"epoch {epoch:3d}/{args.epochs}   train {train_loss:.4f}   val {val_loss:.4f}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "n_maps": args.n_maps,
        "image_size": args.image_size,
        "history": history,
    }, args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
