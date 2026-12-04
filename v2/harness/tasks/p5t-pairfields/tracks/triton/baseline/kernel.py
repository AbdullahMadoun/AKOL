"""Starter, Triton. UNEXECUTED on the development machine (no GPU, no triton).

One launch per specification statement. One program owns BLOCK = 256
consecutive output elements, one per lane, masked at the end; inside it a
scalar loop over the other set. Same schedule as the cpu-cpp starter.
Position tensors have shape (3, I) and (3, J): coordinate c of target i is
at offset c*I + i.

TO VERIFY ON TOOLCHAIN: a `for` loop with a run-time bound; unmasked scalar
tl.load inside it; loop-carried float64 tiles; tl.sqrt and division on
float64; 64-bit pointer offsets.
"""

import torch
import triton
import triton.language as tl

BLOCK = 256


@triton.jit
def field(X, Y, weight, out, par, I, J, BLOCK: tl.constexpr):
    """Statements 1 and 2 (one launch each, weights q then r): lanes are targets; a scalar loop over the sources."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < I
    # The scalar comes from a float64 tensor: Triton would pass a Python float as float32.
    eps2 = tl.load(par)
    xx = tl.load(X + i, mask=m)
    xy = tl.load(X + I + i, mask=m)
    xz = tl.load(X + 2 * I + i, mask=m)
    sx = tl.zeros([BLOCK], dtype=tl.float64)
    sy = tl.zeros([BLOCK], dtype=tl.float64)
    sz = tl.zeros([BLOCK], dtype=tl.float64)
    for j in range(0, J):  # run-time bound; one source per pass (TO VERIFY ON TOOLCHAIN)
        dx = tl.load(Y + j) - xx
        dy = tl.load(Y + J + j) - xy
        dz = tl.load(Y + 2 * J + j) - xz
        s = dx * dx + dy * dy + dz * dz + eps2
        f = tl.load(weight + j) / (s * tl.sqrt(s))
        sx += f * dx
        sy += f * dy
        sz += f * dz
    tl.store(out + i, sx, mask=m)
    tl.store(out + I + i, sy, mask=m)
    tl.store(out + 2 * I + i, sz, mask=m)


def run(X, Y, q, r, A, C, eps2):
    """Host side: one launch per statement."""
    I, J = X.shape[1], Y.shape[1]
    par = torch.tensor([eps2], dtype=torch.float64, device=X.device)
    field[(triton.cdiv(I, BLOCK),)](X, Y, q, A, par, I, J, BLOCK=BLOCK)  # statement 1
    field[(triton.cdiv(I, BLOCK),)](X, Y, r, C, par, I, J, BLOCK=BLOCK)  # statement 2
    torch.cuda.synchronize()
