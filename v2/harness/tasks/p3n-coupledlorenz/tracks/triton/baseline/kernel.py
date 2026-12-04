"""Starter, Triton. UNEXECUTED on the development machine (no GPU, no triton).

One launch per time step (statement 1) and one launch for the mean
(statement 2). One program owns BLOCK = 256 consecutive trajectories, one
per lane, masked at the end. The mean is one atomic add per lane into a
one-element tensor. Same schedule as the cpu-cpp starter.

TO VERIFY ON TOOLCHAIN: float64 arithmetic; tl.atomic_add on float64, with
every lane pointing at the same address; an unmasked scalar tl.load; division
of a float64 scalar by the integer N; 64-bit pointer offsets.
"""

import torch
import triton
import triton.language as tl

BLOCK = 256


@triton.jit
def step(x, y, z, rho, macc, p, N, BLOCK: tl.constexpr):
    """One RK4 step for the trajectories of this program; stages stay in the tile."""
    n = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = n < N
    # Scalars come from a float64 tensor: Triton would pass Python floats as
    # float32. 8/3 is passed the same way because it is not exact in float32.
    h, e3 = tl.load(p + 0), tl.load(p + 1)
    r = tl.load(rho + n, mask=m) + tl.load(p + 2) * tl.load(macc) / N
    X = tl.load(x + n, mask=m)
    Y = tl.load(y + n, mask=m)
    Z = tl.load(z + n, mask=m)
    a1 = 10.0 * (Y - X); b1 = X * (r - Z) - Y; c1 = X * Y - e3 * Z
    X2 = X + 0.5 * h * a1; Y2 = Y + 0.5 * h * b1; Z2 = Z + 0.5 * h * c1
    a2 = 10.0 * (Y2 - X2); b2 = X2 * (r - Z2) - Y2; c2 = X2 * Y2 - e3 * Z2
    X3 = X + 0.5 * h * a2; Y3 = Y + 0.5 * h * b2; Z3 = Z + 0.5 * h * c2
    a3 = 10.0 * (Y3 - X3); b3 = X3 * (r - Z3) - Y3; c3 = X3 * Y3 - e3 * Z3
    X4 = X + h * a3; Y4 = Y + h * b3; Z4 = Z + h * c3
    a4 = 10.0 * (Y4 - X4); b4 = X4 * (r - Z4) - Y4; c4 = X4 * Y4 - e3 * Z4
    tl.store(x + n, X + h / 6.0 * (a1 + 2.0 * a2 + 2.0 * a3 + a4), mask=m)
    tl.store(y + n, Y + h / 6.0 * (b1 + 2.0 * b2 + 2.0 * b3 + b4), mask=m)
    tl.store(z + n, Z + h / 6.0 * (c1 + 2.0 * c2 + 2.0 * c3 + c4), mask=m)


@triton.jit
def mean_z(z, macc, N, BLOCK: tl.constexpr):
    """Sum of z: every lane adds its own element with one atomic operation."""
    n = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = n < N
    tl.atomic_add(macc + 0 * n, tl.load(z + n, mask=m, other=0.0), mask=m)  # TO VERIFY ON TOOLCHAIN


def run(x0, y0, z0, rho, x, y, z, m, steps, h, S, g):
    """Host side: copy the initial states into the outputs, launch per statement."""
    N = x0.shape[0]
    x.copy_(x0)
    y.copy_(y0)
    z.copy_(z0)
    macc = torch.zeros(1, dtype=torch.float64, device=x.device)  # the running sum of z
    p = torch.tensor([h, 8.0 / 3.0, g], dtype=torch.float64, device=x.device)
    grid = (triton.cdiv(N, BLOCK),)
    for t in range(steps):
        if t % S == 0:  # the mean just before step t, in its own launch
            macc.zero_()
            mean_z[grid](z, macc, N, BLOCK=BLOCK)
        step[grid](x, y, z, rho, macc, p, N, BLOCK=BLOCK)
    # Statement 2: the mean of z after the last step.
    macc.zero_()
    mean_z[grid](z, macc, N, BLOCK=BLOCK)
    torch.cuda.synchronize()
    m.copy_(macc / N)  # one scalar division on the buffer
