"""Judge-owned oracle for spmv: input sampler, float64 reference, term hook.

Never copied to a workspace and never imported in a candidate process.
"""

from pathlib import Path

import numpy as np
import yaml

TERMS = ["matvec", "source"]
# The input that holds the state the steps advance (`akol termcheck` perturbs
# it and requires the output at the timed size to move).
STATE_INPUTS = ["x0"]
# Euclidean norm of every row of `val`. Why 0.99 and why the 2-norm: with
# random signs and random columns the map x -> A x then multiplies the norm of
# x by about 0.99 per step, so after hundreds of steps the output still
# depends on x0 and on every step (0.99**200 = 0.13). The earlier scaling
# (sum of |val| = 0.9 per row) contracted by about 0.45 per step: x reached
# its fixed point after about 40 steps and a kernel could stop there.
ROW_NORM = 0.99
# The task's stated tolerance (task.yaml is the one place it is written).
TOLERANCE = yaml.safe_load((Path(__file__).with_name("task.yaml")).read_text(encoding="utf-8"))["tolerance"]
UNIT_ROUNDOFF = 2.0 ** -53


# Why: row lengths are random but sum to exactly nrows * row_nnz, so array
# shapes depend only on the sizes (the timed repetitions reuse one set of
# buffers) while each call still sees a new sparsity pattern.
def _row_lengths(rng, nrows, row_nnz):
    extra = nrows * (row_nnz - 1)
    weights = rng.exponential(1.0, nrows)  # skewed: a few long rows, many short
    lengths = 1 + rng.multinomial(extra, weights / weights.sum())
    return np.minimum(lengths, nrows)


def sample(rng, sizes, params=None):
    nrows, row_nnz = int(sizes["nrows"]), int(min(sizes["row_nnz"], sizes["nrows"]))
    nnz = nrows * row_nnz
    lengths = _row_lengths(rng, nrows, row_nnz)
    # Clipping a row at nrows entries can lose a few; give them to other rows.
    while lengths.sum() < nnz:
        short = np.flatnonzero(lengths < nrows)
        lengths[rng.choice(short)] += 1
    row_ptr = np.zeros(nrows + 1, dtype=np.int64)
    np.cumsum(lengths, out=row_ptr[1:])
    # Columns: random, then sorted within each row. Duplicates within a row are
    # allowed (their values add), which keeps sampling O(nnz).
    row_of = np.repeat(np.arange(nrows, dtype=np.int64), lengths)
    col = rng.integers(0, nrows, nnz, dtype=np.int64)
    order = np.lexsort((col, row_of))
    col_idx = col[order].astype(np.int32)
    val = rng.uniform(-1.0, 1.0, nnz)
    row_norms = np.sqrt(np.add.reduceat(val * val, row_ptr[:-1]))
    val *= np.repeat(ROW_NORM / np.maximum(row_norms, 1e-300), lengths)  # each row: sum val^2 = ROW_NORM^2
    inputs = {
        "row_ptr": row_ptr,
        "col_idx": col_idx,
        "val": val,
        "x0": rng.uniform(-1.0, 1.0, nrows),
        "b": rng.uniform(-1.0, 1.0, nrows),
    }
    if params is None:
        params = {"beta": float(rng.uniform(0.1, 1.0)), "steps": int(sizes["steps"])}
    return inputs, params, {"nnz": nnz}


def reference(inputs, params, scale=None):
    return {"x_out": _iterate(inputs, params, params["steps"], scale)}


def _iterate(inputs, params, steps, scale=None):
    s = {term: 1.0 for term in TERMS} | (scale or {})
    starts = inputs["row_ptr"][:-1]
    col, val = inputs["col_idx"], inputs["val"]
    source = s["source"] * params["beta"] * inputs["b"]
    x = np.array(inputs["x0"], dtype=np.float64)
    for step in range(steps):
        # The source changes sign every step (+ on step 0), so the iteration
        # has no fixed point whatever the matrix is.
        # Every row has at least one entry, so reduceat sums exactly one row each.
        x = s["matvec"] * np.add.reduceat(val * x[col], starts) + (source if step % 2 == 0 else -source)
    return x


# Why (review #7): a row sum in another order rounds differently; where the
# last step's sum cancels, the output is tiny and the stated tolerance
# (rtol 1e-9, atol 1e-12) can reject a legal order (the serial starter's own
# loop included). So the rule is: within the stated tolerance, OR within
# 2 (steps + 1) (n + 2) u S per row, where n is the row's length, u = 2^-53
# and S = sum|val| |x_prev[col]| + beta |b| of the last step (x_prev: the
# reference's vector before it). 2 (n + 2) u S bounds what any summation
# order of one step (n products, the source term) can change, for the
# candidate and the reference together; (steps + 1) lets the rounding of
# every earlier step reach the output unchanged (the matrix's rows have
# 2-norm 0.99, so it does not amplify on average). This is a rounding
# allowance, not a proof for every matrix; anything it admits is below the
# rounding of reordered sums, far below the error of a wrong kernel.
def check(case, outputs):
    got, ref = np.asarray(outputs["x_out"], dtype=np.float64), case.reference["x_out"]
    rtol, atol = float(TOLERANCE["rtol"]), float(TOLERANCE["atol"])
    diff = np.abs(got - ref)
    allowed = atol + rtol * np.abs(ref)
    outside = ~(diff <= allowed)
    details = {"rule": "rtol/atol, or |x - ref| <= rtol/atol + 2 (steps + 1) (n + 2) u S per row (any summation order)",
               "outside_tolerance_rows": int(np.count_nonzero(outside))}
    if not outside.any():
        return True, details | {"worst_order_ratio": 0.0}
    inputs, params = case.inputs, case.params
    steps = int(params["steps"])
    previous = _iterate(inputs, params, steps - 1)
    starts = inputs["row_ptr"][:-1]
    lengths = np.diff(inputs["row_ptr"]).astype(np.float64)
    sums = np.add.reduceat(np.abs(inputs["val"]) * np.abs(previous[inputs["col_idx"]]), starts)
    sums = sums + abs(params["beta"]) * np.abs(inputs["b"])
    bound = allowed + 2.0 * (steps + 1) * (lengths + 2.0) * UNIT_ROUNDOFF * sums
    ratio = diff[outside] / bound[outside]
    return bool(np.all(diff[outside] <= bound[outside])), details | {"worst_order_ratio": float(np.max(ratio))}
