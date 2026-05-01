"""Synthetic dataset of (IFS parameters -> rendered attractor) pairs.

The forward map (params -> image) is deterministic and cheap. The inverse
(image -> params) is what the PyTorch model in `model.py` learns. Note that
the inverse problem is genuinely ill-posed -- distinct parameter sets can
produce the same attractor (e.g. permuting the maps, or symmetries of the
attractor itself) -- so this is a baseline, not a solved problem.
"""
import numpy as np
from torch.utils.data import Dataset

from fractal.ifs import IFSParams, render_ifs, sample_random_ifs


def build_dataset(n_samples: int, n_maps: int = 4, image_size: int = 64,
                  n_iter: int = 8_000, seed: int = 0):
    """Generate (images, params) arrays.

    images: (n_samples, image_size, image_size) float32
    params: (n_samples, 6 * n_maps) float32  -- the (A, b) parts only
    """
    rng = np.random.default_rng(seed)
    images = np.zeros((n_samples, image_size, image_size), dtype=np.float32)
    params = np.zeros((n_samples, 6 * n_maps), dtype=np.float32)
    for i in range(n_samples):
        ifs = sample_random_ifs(n_maps=n_maps, seed=int(rng.integers(2**31)))
        img = render_ifs(ifs, size=image_size, n_iter=n_iter,
                         seed=int(rng.integers(2**31)))
        images[i] = img
        params[i] = ifs.to_vector()
    return images, params


class IFSDataset(Dataset):
    """Wraps in-memory (images, params) numpy arrays for a torch DataLoader."""

    def __init__(self, images: np.ndarray, params: np.ndarray):
        import torch
        assert images.shape[0] == params.shape[0]
        self.images = torch.from_numpy(images).unsqueeze(1).float()  # (N, 1, H, W)
        self.params = torch.from_numpy(params).float()

    def __len__(self):
        return self.images.shape[0]

    def __getitem__(self, idx):
        return self.images[idx], self.params[idx]
