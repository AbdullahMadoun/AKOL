"""Parameters and initial condition for the 3D Gray-Scott study.

Lifted from the 2D harness in python/gray_scott/notebook.py. There is no 3D
notebook upstream. Arrays have shape (nz, ny, nx) in C order, so element
[z, y, x] sits at x + nx*y + nx*ny*z, matching Julia's column-major U[x, y, z].
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SEED = 20260918


@dataclass(frozen=True)
class GrayScottParams:
    D_u: float = 0.16
    D_v: float = 0.08
    F: float = 0.035
    k: float = 0.06
    dt: float = 1.0
    dx: float = 1.0


def _splitmix64(z: np.ndarray) -> np.ndarray:
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def cube_slice(n: int) -> slice:
    """0-based slice matching Julia's ``div(n, 2)-5 : div(n, 2)+5``."""
    mid = n // 2
    return slice(mid - 6, mid + 5)


def initialize_fields(
    nx: int, ny: int, nz: int, *, seed: int = SEED, init_multi: float = 0.5
) -> tuple[np.ndarray, np.ndarray]:
    if nx < 16 or ny < 16 or nz < 16:
        raise ValueError("grid must be at least 16x16x16")
    index = np.arange(nx * ny * nz, dtype=np.uint64)
    with np.errstate(over="ignore"):
        draws = _splitmix64(np.uint64(seed) + index * np.uint64(0x9E3779B97F4A7C15))
    u = ((draws % np.uint64(101)).astype(np.float64) / 1000.0).reshape(nz, ny, nx)
    v = np.zeros((nz, ny, nx))
    sx, sy, sz = cube_slice(nx), cube_slice(ny), cube_slice(nz)
    u[sz, sy, sx] = 1.0 * init_multi
    v[sz, sy, sx] = 0.5 * init_multi
    return u, v
