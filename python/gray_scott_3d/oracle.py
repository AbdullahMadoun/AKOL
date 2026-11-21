"""Closed-form one-step check for a single hot cell, and a scalar reference stepper.

Neither function is the implementation under test. The impulse formula only
holds when every cell but one is zero and that cell is 1: the six face
neighbors have Laplacian 1, the hot cell has Laplacian -6, and every other
interior cell has Laplacian 0. A 27-point stencil or a skipped interior cell
disagrees. The feed term F*(1-U) changes every interior cell, including ones
that do not touch the hot cell.
"""

from __future__ import annotations

import numpy as np

from python.gray_scott_3d.notebook import GrayScottParams


def _cast(dtype, value):
    return np.dtype(dtype).type(value)


def impulse(
    nx: int, ny: int, nz: int, x: int, y: int, z: int, *, both: bool, dtype=np.float64
) -> tuple[np.ndarray, np.ndarray]:
    if not (0 < x < nx - 1 and 0 < y < ny - 1 and 0 < z < nz - 1):
        raise ValueError("hot cell must be interior")
    p = GrayScottParams()
    dtype = np.dtype(dtype)
    d_u, d_v, feed, kill, dt = (_cast(dtype, value) for value in (p.D_u, p.D_v, p.F, p.k, p.dt))
    zero, one = _cast(dtype, 0), _cast(dtype, 1)
    u = np.zeros((nz, ny, nx), dtype=dtype)
    v = np.zeros((nz, ny, nx), dtype=dtype)
    for k in range(1, nz - 1):
        for j in range(1, ny - 1):
            for i in range(1, nx - 1):
                manhattan = abs(i - x) + abs(j - y) + abs(k - z)
                if manhattan == 0:
                    lap, cell_u, cell_v = _cast(dtype, -6), one, one if both else zero
                elif manhattan == 1:
                    lap, cell_u, cell_v = one, zero, zero
                else:
                    lap, cell_u, cell_v = zero, zero, zero
                lap_v = lap if both else zero
                uvv = cell_u * (cell_v * cell_v)
                du = d_u * lap - uvv + feed * (one - cell_u)
                dv = d_v * lap_v + uvv - (feed + kill) * cell_v
                u[k, j, i] = cell_u + du * dt
                v[k, j, i] = cell_v + dv * dt
    return u, v


def reference_step(u: np.ndarray, v: np.ndarray, p: GrayScottParams | None = None) -> tuple[np.ndarray, np.ndarray]:
    """One two-pass step. Scalar, so a Numba or C++ translation can be compared to it."""
    p = p or GrayScottParams()
    dtype = u.dtype
    two, one = _cast(dtype, 2), _cast(dtype, 1)
    d_u, d_v, feed, kill, dt, dx = (
        _cast(dtype, value) for value in (p.D_u, p.D_v, p.F, p.k, p.dt, p.dx)
    )
    nz, ny, nx = u.shape
    du = np.empty_like(u)
    dv = np.empty_like(v)
    for z in range(1, nz - 1):
        for y in range(1, ny - 1):
            for x in range(1, nx - 1):
                d_ax = (u[z, y, x - 1] - (two * u[z, y, x]) + u[z, y, x + 1]) / dx
                d_ay = (u[z, y - 1, x] - (two * u[z, y, x]) + u[z, y + 1, x]) / dx
                d_az = (u[z - 1, y, x] - (two * u[z, y, x]) + u[z + 1, y, x]) / dx
                lap_u = (d_ax + d_ay) + d_az
                d_ax = (v[z, y, x - 1] - (two * v[z, y, x]) + v[z, y, x + 1]) / dx
                d_ay = (v[z, y - 1, x] - (two * v[z, y, x]) + v[z, y + 1, x]) / dx
                d_az = (v[z - 1, y, x] - (two * v[z, y, x]) + v[z + 1, y, x]) / dx
                lap_v = (d_ax + d_ay) + d_az
                uvv = u[z, y, x] * (v[z, y, x] * v[z, y, x])
                du[z, y, x] = d_u * lap_u - uvv + feed * (one - u[z, y, x])
                dv[z, y, x] = d_v * lap_v + uvv - (feed + kill) * v[z, y, x]
    out_u = u.copy()
    out_v = v.copy()
    for z in range(1, nz - 1):
        for y in range(1, ny - 1):
            for x in range(1, nx - 1):
                out_u[z, y, x] = u[z, y, x] + du[z, y, x] * dt
                out_v[z, y, x] = v[z, y, x] + dv[z, y, x] * dt
    return out_u, out_v


def reference_run(u: np.ndarray, v: np.ndarray, steps: int, p: GrayScottParams | None = None):
    p = p or GrayScottParams()
    out_u, out_v = u.copy(), v.copy()
    for _ in range(steps):
        out_u, out_v = reference_step(out_u, out_v, p)
    return out_u, out_v
