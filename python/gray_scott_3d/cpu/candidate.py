"""Numba translation of the two-pass 7-point Gray-Scott step.

Julia's U[x, y, z] is U[z, y, x] here. Indices are 0-based. Ghosts on all six
faces are left untouched. fastmath stays off so this matches the scalar oracle.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit, prange


@njit(fastmath=False)
def _laplacian(a, x, y, z, dx):
    # Integer 2 stays in the array dtype. A Python 2.0 would promote Float32 to Float64.
    center = a[z, y, x]
    d_ax = (a[z, y, x - 1] - (2 * center) + a[z, y, x + 1]) / dx
    d_ay = (a[z, y - 1, x] - (2 * center) + a[z, y + 1, x]) / dx
    d_az = (a[z - 1, y, x] - (2 * center) + a[z + 1, y, x]) / dx
    return (d_ax + d_ay) + d_az


@njit(parallel=True, fastmath=False)
def _calculate(u, v, d_u, d_v, f, k, dt, dx):
    nz, ny, nx = u.shape
    du = np.empty(u.shape, u.dtype)
    dv = np.empty(u.shape, u.dtype)
    for z in prange(1, nz - 1):
        for y in range(1, ny - 1):
            for x in range(1, nx - 1):
                lap_u = _laplacian(u, x, y, z, dx)
                lap_v = _laplacian(v, x, y, z, dx)
                uvv = u[z, y, x] * (v[z, y, x] * v[z, y, x])
                du[z, y, x] = d_u * lap_u - uvv + f * (1 - u[z, y, x])
                dv[z, y, x] = d_v * lap_v + uvv - (f + k) * v[z, y, x]
    for z in prange(1, nz - 1):
        for y in range(1, ny - 1):
            for x in range(1, nx - 1):
                u[z, y, x] += du[z, y, x] * dt
                v[z, y, x] += dv[z, y, x] * dt


@dataclass
class CandidateState:
    U: np.ndarray
    V: np.ndarray


def prepare_candidate(u: np.ndarray, v: np.ndarray) -> CandidateState:
    dtype = np.float32 if u.dtype == np.float32 else np.float64
    return CandidateState(np.array(u, dtype=dtype, copy=True), np.array(v, dtype=dtype, copy=True))


def run_candidate(state: CandidateState, p, steps: int) -> CandidateState:
    cast = state.U.dtype.type
    for _ in range(steps):
        _calculate(
            state.U, state.V, cast(p.D_u), cast(p.D_v), cast(p.F), cast(p.k), cast(p.dt), cast(p.dx)
        )
    return state


def candidate_fields(state: CandidateState) -> tuple[np.ndarray, np.ndarray]:
    return state.U, state.V
