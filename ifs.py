"""Iterated Function System rendering via the chaos game.

An IFS is a finite collection of affine contractions {f_i: R^2 -> R^2}.
The unique compact attractor A satisfies A = union_i f_i(A).

We render A by running many chaos-game chains in parallel:
  x_{t+1} = f_{i_t}(x_t),    i_t ~ probabilities p
After a burn-in, we 2D-histogram the visited points to a fixed-size image.

The renderer is fully vectorized in NumPy (one einsum per timestep across
all chains, no Python inner loop).
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class IFSParams:
    """Parameters of an N-map IFS in 2D.

    A: (N, 2, 2) linear parts of each affine map
    b: (N, 2)    translation parts
    p: (N,)      sampling probabilities (sum to 1)
    """

    A: np.ndarray
    b: np.ndarray
    p: np.ndarray

    @property
    def n_maps(self) -> int:
        return int(self.A.shape[0])

    def to_vector(self) -> np.ndarray:
        """Pack (A, b) into a single flat vector. Probabilities are not packed
        (we use uniform p for the ML pipeline)."""
        return np.concatenate([self.A.reshape(-1), self.b.reshape(-1)]).astype(np.float32)

    @classmethod
    def from_vector(cls, v: np.ndarray, n_maps: int) -> "IFSParams":
        v = np.asarray(v).reshape(-1)
        a_size = n_maps * 4
        A = v[:a_size].reshape(n_maps, 2, 2)
        b = v[a_size:].reshape(n_maps, 2)
        p = np.full(n_maps, 1.0 / n_maps)
        return cls(A=A.astype(np.float64), b=b.astype(np.float64), p=p)


def sample_random_ifs(n_maps: int = 4, max_scale: float = 0.7,
                      seed: int | None = None) -> IFSParams:
    """Sample a random N-map IFS whose maps are guaranteed contractions
    (rotation x diagonal scale with each scale < `max_scale`)."""
    rng = np.random.default_rng(seed)
    A = np.zeros((n_maps, 2, 2))
    b = np.zeros((n_maps, 2))
    for i in range(n_maps):
        sx = rng.uniform(0.3, max_scale)
        sy = rng.uniform(0.3, max_scale)
        theta = rng.uniform(0.0, 2 * np.pi)
        c, s = np.cos(theta), np.sin(theta)
        # rotation @ diag(sx, sy)
        A[i] = np.array([[sx * c, -sy * s],
                         [sx * s,  sy * c]])
        b[i] = rng.uniform(-0.5, 0.5, size=2)
    p = np.full(n_maps, 1.0 / n_maps)
    return IFSParams(A=A, b=b, p=p)


def render_ifs(params: IFSParams, size: int = 64, n_iter: int = 20_000,
               n_chains: int = 64, burn_in: int = 20,
               seed: int | None = 0) -> np.ndarray:
    """Render `params` to a (size x size) float32 image in [0, 1].

    Vectorized chaos game: `n_chains` parallel chains each take `n_iter` steps,
    so total points = n_chains * (n_iter - burn_in). All trajectories share
    one einsum per step.
    """
    rng = np.random.default_rng(seed)
    A, b, p = params.A, params.b, params.p
    N = params.n_maps

    xs = rng.standard_normal((n_chains, 2)) * 0.1
    collected = np.empty(((n_iter - burn_in) * n_chains, 2), dtype=np.float64)

    write = 0
    for t in range(n_iter):
        idx = rng.choice(N, size=n_chains, p=p)
        # Apply each chain's sampled map: xs_new[c] = A[idx[c]] @ xs[c] + b[idx[c]]
        xs = np.einsum("cij,cj->ci", A[idx], xs) + b[idx]
        if t >= burn_in:
            collected[write:write + n_chains] = xs
            write += n_chains

    pts = collected[:write]

    # Auto-fit a square bounding box around the attractor.
    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    cx, cy = (lo + hi) / 2.0
    half = float(max(hi[0] - lo[0], hi[1] - lo[1])) * 0.55
    half = max(half, 1e-6)
    x_lo, x_hi = cx - half, cx + half
    y_lo, y_hi = cy - half, cy + half

    H, _, _ = np.histogram2d(
        pts[:, 1], pts[:, 0],
        bins=size,
        range=[[y_lo, y_hi], [x_lo, x_hi]],
    )
    img = H[::-1]                # flip y so origin is top-left
    img = np.log1p(img)
    m = img.max()
    if m > 0:
        img = img / m
    return img.astype(np.float32)
