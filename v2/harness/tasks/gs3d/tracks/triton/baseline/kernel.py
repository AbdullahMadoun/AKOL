"""Naive Triton baseline. UNEXECUTED on the development machine (no GPU, no triton).

Two launches per step (compute dU and dV, then update), one program per 8x8x8
block of cells. Same algorithm as the cpu-cpp baseline. Tensors have shape
(nz, ny, nx): x is the contiguous axis.
"""

import torch
import triton
import triton.language as tl

BLOCK = 8


@triton.jit
def _laplacian(a, base, nx, ny, dx, mask):
    c = tl.load(a + base, mask=mask)
    d_ax = (tl.load(a + base - 1, mask=mask) - 2.0 * c + tl.load(a + base + 1, mask=mask)) / dx
    d_ay = (tl.load(a + base - nx, mask=mask) - 2.0 * c + tl.load(a + base + nx, mask=mask)) / dx
    d_az = (tl.load(a + base - nx * ny, mask=mask) - 2.0 * c + tl.load(a + base + nx * ny, mask=mask)) / dx
    return d_ax + d_ay + d_az


@triton.jit
def calculate(du, dv, u, v, p, nx, ny, nz, BLOCK: tl.constexpr):
    """Pass 1: the right-hand sides from the current fields."""
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)[None, None, :]
    y = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)[None, :, None]
    z = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)[:, None, None]
    # Scalars come from a float64 tensor: Triton would pass Python floats as float32.
    d_u, d_v, feed, kill, dx = tl.load(p + 0), tl.load(p + 1), tl.load(p + 2), tl.load(p + 3), tl.load(p + 5)
    mask = (0 < x) & (x < nx - 1) & (0 < y) & (y < ny - 1) & (0 < z) & (z < nz - 1)
    base = x + nx * y + nx * ny * z
    cell_u = tl.load(u + base, mask=mask)
    cell_v = tl.load(v + base, mask=mask)
    uvv = cell_u * cell_v * cell_v
    tl.store(du + base, d_u * _laplacian(u, base, nx, ny, dx, mask) - uvv + feed * (1.0 - cell_u), mask=mask)
    tl.store(dv + base, d_v * _laplacian(v, base, nx, ny, dx, mask) + uvv - (feed + kill) * cell_v, mask=mask)


@triton.jit
def update(u, v, du, dv, p, nx, ny, nz, BLOCK: tl.constexpr):
    """Pass 2: the update. Boundary cells are never written."""
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)[None, None, :]
    y = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)[None, :, None]
    z = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)[:, None, None]
    dt = tl.load(p + 4)
    mask = (0 < x) & (x < nx - 1) & (0 < y) & (y < ny - 1) & (0 < z) & (z < nz - 1)
    base = x + nx * y + nx * ny * z
    tl.store(u + base, tl.load(u + base, mask=mask) + dt * tl.load(du + base, mask=mask), mask=mask)
    tl.store(v + base, tl.load(v + base, mask=mask) + dt * tl.load(dv + base, mask=mask), mask=mask)


def run(u_in, v_in, u_out, v_out, steps, Du, Dv, F, k, dt, dx):
    nz, ny, nx = u_in.shape
    u_out.copy_(u_in)
    v_out.copy_(v_in)
    du = torch.empty_like(u_out)
    dv = torch.empty_like(v_out)
    p = torch.tensor([Du, Dv, F, k, dt, dx], dtype=torch.float64, device=u_out.device)
    grid = (triton.cdiv(nx, BLOCK), triton.cdiv(ny, BLOCK), triton.cdiv(nz, BLOCK))
    for _ in range(steps):
        calculate[grid](du, dv, u_out, v_out, p, nx, ny, nz, BLOCK=BLOCK)
        update[grid](u_out, v_out, du, dv, p, nx, ny, nz, BLOCK=BLOCK)
    torch.cuda.synchronize()
