"""Triton translation of the two-pass 7-point step.

Two launches per step: one block's barrier does not order the next block, so
the update is not in place. The parameter tensor matches the field dtype; Triton
would otherwise pass a Python float as Float32. BLOCK is 8 because 8*8*8 = 512
threads, under the 1024-thread block limit. x is the contiguous axis of a
(nz, ny, nx) tensor.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import triton
import triton.language as tl

BLOCK = 8


@triton.jit
def _laplacian(a, x, y, z, dx, nx, ny, mask):
    base = x + nx * y + nx * ny * z
    center = tl.load(a + base, mask=mask)
    d_ax = (tl.load(a + base - 1, mask=mask) - (2.0 * center) + tl.load(a + base + 1, mask=mask)) / dx
    d_ay = (
        tl.load(a + base - nx, mask=mask) - (2.0 * center) + tl.load(a + base + nx, mask=mask)
    ) / dx
    stride_z = nx * ny
    d_az = (
        tl.load(a + base - stride_z, mask=mask)
        - (2.0 * center)
        + tl.load(a + base + stride_z, mask=mask)
    ) / dx
    return (d_ax + d_ay) + d_az


@triton.jit
def calculate_gs(du, dv, u, v, p, nx, ny, nz, BLOCK: tl.constexpr):
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)[None, None, :]
    y = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)[None, :, None]
    z = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)[:, None, None]
    d_u = tl.load(p + 0)
    d_v = tl.load(p + 1)
    f = tl.load(p + 2)
    k = tl.load(p + 3)
    dx = tl.load(p + 5)
    mask = (0 < x) & (x < nx - 1) & (0 < y) & (y < ny - 1) & (0 < z) & (z < nz - 1)
    base = x + nx * y + nx * ny * z
    lap_u = _laplacian(u, x, y, z, dx, nx, ny, mask)
    lap_v = _laplacian(v, x, y, z, dx, nx, ny, mask)
    cell_u = tl.load(u + base, mask=mask)
    cell_v = tl.load(v + base, mask=mask)
    uvv = cell_u * (cell_v * cell_v)
    tl.store(du + base, d_u * lap_u - uvv + f * (1.0 - cell_u), mask=mask)
    tl.store(dv + base, d_v * lap_v + uvv - (f + k) * cell_v, mask=mask)


@triton.jit
def update_gs(u, v, du, dv, p, nx, ny, nz, BLOCK: tl.constexpr):
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)[None, None, :]
    y = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)[None, :, None]
    z = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)[:, None, None]
    dt = tl.load(p + 4)
    mask = (0 < x) & (x < nx - 1) & (0 < y) & (y < ny - 1) & (0 < z) & (z < nz - 1)
    base = x + nx * y + nx * ny * z
    tl.store(u + base, tl.load(u + base, mask=mask) + tl.load(du + base, mask=mask) * dt, mask=mask)
    tl.store(v + base, tl.load(v + base, mask=mask) + tl.load(dv + base, mask=mask) * dt, mask=mask)


@dataclass
class CandidateState:
    U: torch.Tensor
    V: torch.Tensor
    DU: torch.Tensor
    DV: torch.Tensor


def prepare_candidate(u: np.ndarray, v: np.ndarray) -> CandidateState:
    dtype = np.float32 if u.dtype == np.float32 else np.float64
    u_gpu = torch.from_numpy(np.ascontiguousarray(u, dtype=dtype)).to("cuda")
    v_gpu = torch.from_numpy(np.ascontiguousarray(v, dtype=dtype)).to("cuda")
    return CandidateState(u_gpu, v_gpu, torch.empty_like(u_gpu), torch.empty_like(v_gpu))


def run_candidate(state: CandidateState, p, steps: int) -> CandidateState:
    nz, ny, nx = state.U.shape
    params = torch.tensor(
        [p.D_u, p.D_v, p.F, p.k, p.dt, p.dx], dtype=state.U.dtype, device=state.U.device
    )
    grid = (triton.cdiv(nx, BLOCK), triton.cdiv(ny, BLOCK), triton.cdiv(nz, BLOCK))
    for _ in range(steps):
        calculate_gs[grid](state.DU, state.DV, state.U, state.V, params, nx, ny, nz, BLOCK=BLOCK, num_warps=16)
        update_gs[grid](state.U, state.V, state.DU, state.DV, params, nx, ny, nz, BLOCK=BLOCK, num_warps=16)
    return state


def candidate_fields(state: CandidateState) -> tuple[np.ndarray, np.ndarray]:
    return state.U.detach().cpu().numpy(), state.V.detach().cpu().numpy()
