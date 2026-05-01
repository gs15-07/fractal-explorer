# Fractal Geometry Explorer

Generative fractal systems (IFS attractors, Mandelbrot set) implemented from
first principles with vectorized NumPy, plus a PyTorch baseline that learns
to regress IFS parameters from rendered images.

## What's here

- **`fractal/ifs.py`** — chaos-game renderer for an N-map iterated function
  system. Vectorized: one `einsum` per timestep across N parallel chains.
- **`fractal/mandelbrot.py`** — vectorized Mandelbrot rendering with
  early-stopping on the unescaped mask.
- **`fractal/dataset.py`** — synthetic dataset of (random IFS params -> rendered
  64x64 attractor) pairs, wrapped as a `torch.utils.data.Dataset`.
- **`model.py`** — small CNN (~107k params) that maps a (1, 64, 64) image to
  a length-`6 * n_maps` parameter vector.
- **`train.py`** — Adam + MSE training loop.
- **`render.py`** — CLI for rendering one IFS or Mandelbrot to PNG.
- **`infer.py`** — load a trained checkpoint, sample fresh IFSs, predict
  parameters, and re-render the prediction next to the target.

## Install

```bash
python -m pip install -r requirements.txt
```

PyTorch CPU is fine for this size of model. Requires Python 3.10+.

## Quick start

Render a random IFS attractor:

```bash
python render.py ifs --seed 7 --out output/ifs_demo.png
```

Render the Mandelbrot set:

```bash
python render.py mandelbrot --size 1024 --max-iter 400 --out output/mandelbrot.png
python render.py mandelbrot --cx -0.745 --cy 0.1 --zoom 50 --max-iter 800 --out output/mandelbrot_zoom.png
```

Train the IFS-parameter regressor (small config, ~3 minutes):

```bash
python train.py --n-train 200 --n-val 40 --epochs 3 --batch 16
```

Larger run:

```bash
python train.py --n-train 4000 --n-val 400 --epochs 30 --batch 64
```

Run inference on freshly-sampled IFSs and save target / predicted-re-render
side-by-side:

```bash
python infer.py --ckpt checkpoints/ifs_predictor.pt --n 6
```

## Status & honest limitations

The forward map (IFS parameters -> attractor image) works well and is the
core of the codebase.

The **inverse problem** (image -> parameters) is genuinely ill-posed:
- Permuting the order of the N maps gives identical attractors.
- Different parameter sets can produce the same attractor (intrinsic
  symmetries of the attractor).
- The chaos-game histogram is a many-to-one summary of the trajectory.

The current model (small CNN + parameter-space MSE on a few thousand
samples) reaches partial fit at best — predictions tend to collapse toward
the dataset mean rather than recovering individual attractors. This is a
**baseline** and a starting point, not a solved problem. Promising
directions:

1. Equivariant loss that quotients out map-permutation symmetry.
2. Image-space (perceptual / chamfer) loss instead of parameter MSE, so the
   network is graded on what the predicted parameters render, not on
   matching one of many valid parameter sets.
3. Larger dataset and longer training.
4. Restrict to fixed-structure IFSs (e.g. classical Sierpinski 3-map family)
   where the inverse problem becomes well-posed.

## Project layout

```
fractal-explorer/
├── render.py                 # CLI: render one fractal
├── train.py                  # train IFSPredictor
├── infer.py                  # run trained model, visualize predictions
├── model.py                  # IFSPredictor CNN
├── requirements.txt
├── fractal/
│   ├── __init__.py
│   ├── ifs.py                # IFSParams + chaos-game renderer
│   ├── mandelbrot.py         # vectorized Mandelbrot renderer
│   └── dataset.py            # synthetic dataset
└── examples/                 # (room for notebooks / extras)
```
