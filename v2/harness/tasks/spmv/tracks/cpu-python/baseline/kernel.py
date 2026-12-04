"""Naive baseline: one row at a time, plain loops compiled by Numba, one thread.

Correct and readable; this is the file to make fast.
"""

import numba
import numpy as np


@numba.njit(cache=False)
def spmv_iterate(row_ptr, col_idx, val, x0, b, x_out, steps, beta):
    nrows = x0.shape[0]
    x = x0.copy()
    for step in range(steps):
        sign = 1.0 if step % 2 == 0 else -1.0  # the source changes sign every step
        for i in range(nrows):
            total = 0.0
            for p in range(row_ptr[i], row_ptr[i + 1]):
                total += val[p] * x[col_idx[p]]
            x_out[i] = total + sign * beta * b[i]
        x[:] = x_out


def run(inputs, outputs, params):
    spmv_iterate(
        inputs["row_ptr"], inputs["col_idx"], inputs["val"], inputs["x0"], inputs["b"],
        outputs["x_out"], params["steps"], params["beta"],
    )
