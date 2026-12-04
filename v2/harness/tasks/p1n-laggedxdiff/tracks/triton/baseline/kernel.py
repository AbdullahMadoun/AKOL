"""Starter, Triton. UNEXECUTED on the development machine (no GPU, no triton).

One launch per specification statement, in statement order (two launches per
time step). One program owns BLOCK = 256 consecutive cells of one grid row,
one cell per lane, masked at the end of the row. Same schedule as the cpu-cpp
starter. Tensors have shape (ny, nx): cell (i, j) is at i*nx + j.

TO VERIFY ON TOOLCHAIN: float64 arithmetic, loads and stores; 64-bit pointer
offsets (i*nx + j exceeds 2**31 at the largest sizes); integer modulo on a
lane vector; how the compiler maps lanes to threads.
"""

import torch
import triton
import triton.language as tl

BLOCK = 256


@triton.jit
def step_u(u, v, un, p, nx, ny, BLOCK: tl.constexpr):
    """Statement 1: U_new from U and V. Lanes are consecutive columns of row i."""
    i = tl.program_id(0)
    j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = j < nx
    # Scalars come from a float64 tensor: Triton would pass Python floats as float32.
    d_u, feed, dt = tl.load(p + 0), tl.load(p + 2), tl.load(p + 4)
    ip = (i + 1) % ny
    im = (i + ny - 1) % ny
    jp = (j + 1) % nx
    jm = (j + nx - 1) % nx
    c = tl.load(u + i * nx + j, mask=m)
    w = tl.load(v + i * nx + j, mask=m)
    lu = (tl.load(u + im * nx + j, mask=m) + tl.load(u + ip * nx + j, mask=m)
          + tl.load(u + i * nx + jm, mask=m) + tl.load(u + i * nx + jp, mask=m) - 4.0 * c)
    tl.store(un + i * nx + j, c + dt * (d_u * lu - c * w * w + feed * (1.0 - c)), mask=m)


@triton.jit
def step_v(u, v, un, vn, p, nx, ny, BLOCK: tl.constexpr):
    """Statement 2: V_new from V, the old U and the new U."""
    i = tl.program_id(0)
    j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = j < nx
    d_v, feed, kill, dt = tl.load(p + 1), tl.load(p + 2), tl.load(p + 3), tl.load(p + 4)
    chi = tl.load(p + 5)
    ip = (i + 1) % ny
    im = (i + ny - 1) % ny
    jp = (j + 1) % nx
    jm = (j + nx - 1) % nx
    c = tl.load(u + i * nx + j, mask=m)
    w = tl.load(v + i * nx + j, mask=m)
    lv = (tl.load(v + im * nx + j, mask=m) + tl.load(v + ip * nx + j, mask=m)
          + tl.load(v + i * nx + jm, mask=m) + tl.load(v + i * nx + jp, mask=m) - 4.0 * w)
    lun = (tl.load(un + im * nx + j, mask=m) + tl.load(un + ip * nx + j, mask=m)
           + tl.load(un + i * nx + jm, mask=m) + tl.load(un + i * nx + jp, mask=m) - 4.0 * tl.load(un + i * nx + j, mask=m))
    tl.store(vn + i * nx + j, w + dt * (d_v * lv + chi * lun + c * w * w - (feed + kill) * w), mask=m)


def run(u_in, v_in, u_out, v_out, steps, Du, Dv, F, k, dt, chi):
    """Host side: outputs hold the current fields, two work tensors the new
    ones; statement 3 swaps the names, so nothing is copied per step."""
    ny, nx = u_in.shape
    u_out.copy_(u_in)
    v_out.copy_(v_in)
    u, v = u_out, v_out
    un, vn = torch.empty_like(u_out), torch.empty_like(v_out)
    p = torch.tensor([Du, Dv, F, k, dt, chi], dtype=torch.float64, device=u_out.device)
    grid = (ny, triton.cdiv(nx, BLOCK))
    for _ in range(steps):
        step_u[grid](u, v, un, p, nx, ny, BLOCK=BLOCK)
        step_v[grid](u, v, un, vn, p, nx, ny, BLOCK=BLOCK)
        u, un = un, u
        v, vn = vn, v
    torch.cuda.synchronize()
    if u is not u_out:
        u_out.copy_(u)
        v_out.copy_(v)
