"""Mandelbrot set rendering, fully vectorized in NumPy."""
import numpy as np


def render_mandelbrot(size: int = 512, max_iter: int = 200,
                      center: tuple[float, float] = (-0.5, 0.0),
                      zoom: float = 1.0) -> np.ndarray:
    """Return an int32 (size x size) grid of escape iterations.

    Pixels that never escape get value `max_iter`. Uses early stopping on
    the unescaped mask for speed.
    """
    cx, cy = center
    extent = 2.0 / zoom
    x = np.linspace(cx - extent, cx + extent, size)
    y = np.linspace(cy - extent, cy + extent, size)
    X, Y = np.meshgrid(x, y)
    C = X + 1j * Y
    Z = np.zeros_like(C)
    div = np.full(C.shape, max_iter, dtype=np.int32)
    mask = np.ones(C.shape, dtype=bool)

    for k in range(max_iter):
        Z[mask] = Z[mask] ** 2 + C[mask]
        escaped = mask & (np.abs(Z) > 2.0)
        div[escaped] = k
        mask &= ~escaped
        if not mask.any():
            break

    return div
