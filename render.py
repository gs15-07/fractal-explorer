"""CLI for rendering a single IFS or the Mandelbrot set to a PNG.

    python render.py ifs --out output/random_ifs.png --seed 42
    python render.py mandelbrot --out output/mandelbrot.png --size 1024 --max-iter 400
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

from fractal.ifs import render_ifs, sample_random_ifs
from fractal.mandelbrot import render_mandelbrot


def cmd_ifs(args):
    ifs = sample_random_ifs(n_maps=args.n_maps, seed=args.seed)
    img = render_ifs(ifs, size=args.size, n_iter=args.n_iter, seed=args.seed)
    save_image(img, args.out, cmap="magma", title=f"random {args.n_maps}-map IFS (seed={args.seed})")


def cmd_mandelbrot(args):
    div = render_mandelbrot(size=args.size, max_iter=args.max_iter,
                            center=(args.cx, args.cy), zoom=args.zoom)
    # log-normalize escape iterations for display
    img = np.log(div.astype(np.float32) + 1.0)
    img = img / img.max() if img.max() > 0 else img
    save_image(img, args.out, cmap="twilight",
               title=f"Mandelbrot  center=({args.cx},{args.cy})  zoom={args.zoom}")


def save_image(img, path, cmap="gray", title=None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(img, cmap=cmap, interpolation="nearest")
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    ifs_p = sub.add_parser("ifs", help="render a random IFS attractor")
    ifs_p.add_argument("--n-maps", type=int, default=4)
    ifs_p.add_argument("--size", type=int, default=512)
    ifs_p.add_argument("--n-iter", type=int, default=40_000)
    ifs_p.add_argument("--seed", type=int, default=0)
    ifs_p.add_argument("--out", default="output/ifs.png")
    ifs_p.set_defaults(func=cmd_ifs)

    mb_p = sub.add_parser("mandelbrot", help="render the Mandelbrot set")
    mb_p.add_argument("--size", type=int, default=512)
    mb_p.add_argument("--max-iter", type=int, default=200)
    mb_p.add_argument("--cx", type=float, default=-0.5)
    mb_p.add_argument("--cy", type=float, default=0.0)
    mb_p.add_argument("--zoom", type=float, default=1.0)
    mb_p.add_argument("--out", default="output/mandelbrot.png")
    mb_p.set_defaults(func=cmd_mandelbrot)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
