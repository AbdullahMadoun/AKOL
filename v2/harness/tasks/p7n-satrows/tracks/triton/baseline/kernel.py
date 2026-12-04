"""Starter, Triton. UNEXECUTED on the development machine (no GPU, no triton).

Statement 1 as one launch. One program owns BLOCK = 256 consecutive rows,
one row per lane, masked at the end. Every lane walks its own row in stored
order; the loop of a program runs to the longest row among its 256 rows and
shorter rows are masked out. That bound is computed inside the program with
`tl.max` over the row lengths: it steers the loop only, no lane uses another
lane's values. Same schedule as the cpu-cpp starter.

TO VERIFY ON TOOLCHAIN: a `for` loop whose bound is a run-time scalar (here
the result of tl.max); int64 loads of row_ptr and int32 loads of col_idx;
a masked gather x[col]; float64 tl.where, tl.minimum and tl.maximum; 64-bit pointer offsets.
"""

import torch
import triton
import triton.language as tl

BLOCK = 256


@triton.jit
def rows(row_ptr, col_idx, val, x, y, par, nrows, BLOCK: tl.constexpr):
    """Statement 1: lanes are rows; step t handles entry t of every row that has one."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < nrows
    tau = tl.load(par)  # from a float64 tensor: a Python float would arrive as float32
    lo = tl.load(row_ptr + i, mask=m, other=0)
    hi = tl.load(row_ptr + i + 1, mask=m, other=0)
    longest = tl.max(hi - lo, axis=0)  # loop bound of this program only
    s = tl.zeros([BLOCK], dtype=tl.float64)
    for t in range(0, longest):  # run-time bound (TO VERIFY ON TOOLCHAIN)
        p = lo + t
        live = m & (p < hi)
        c = tl.load(col_idx + p, mask=live, other=0)
        term = tl.load(val + p, mask=live, other=0.0) * tl.load(x + c, mask=live, other=0.0)
        s = tl.where(live, tl.minimum(tl.maximum(s + term, -tau), tau), s)
    tl.store(y + i, s, mask=m)


def run(row_ptr, col_idx, val, x, y, tau):
    """Host side: one launch."""
    nrows = y.shape[0]
    par = torch.tensor([tau], dtype=torch.float64, device=y.device)
    rows[(triton.cdiv(nrows, BLOCK),)](row_ptr, col_idx, val, x, y, par, nrows, BLOCK=BLOCK)
    torch.cuda.synchronize()
