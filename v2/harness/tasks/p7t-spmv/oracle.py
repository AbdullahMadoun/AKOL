"""Judge-owned oracle for pair 7: CSR sparse matrix-vector product
(textbook) and saturating row accumulation (novel twin). Sampler, float64
reference, term hook.

The two tasks of the pair share this file; the twin's copy differs in the
ROLE line only. Never copied to a workspace, never imported by a candidate.
"""

from pathlib import Path

import numpy as np
import yaml

ROLE = "textbook"  # "textbook" | "novel": the only line that differs between the twins
NOVEL = ROLE == "novel"

# The products val*x, and in the twin the bound tau.
TERMS = ["product"] + (["bound"] if NOVEL else [])

# The task's stated tolerance (task.yaml is the one place it is written).
TOLERANCE = yaml.safe_load((Path(__file__).with_name("task.yaml")).read_text(encoding="utf-8"))["tolerance"]
UNIT_ROUNDOFF = 2.0 ** -53
SMALLEST_SUBNORMAL = 2.0 ** -1074


# Why: row lengths sum to exactly nrows * row_nnz, so array shapes depend on
# the sizes only, while the lengths themselves run from 0 (15% of the rows)
# to about forty times the mean (1% of the rows).
def _row_lengths(rng, nrows, nnz):
    weights = rng.exponential(1.0, nrows)
    weights[rng.random(nrows) < 0.15] = 0.0
    weights[rng.random(nrows) < 0.01] *= 40.0
    if weights.sum() == 0.0:
        weights[0] = 1.0
    return rng.multinomial(nnz, weights / weights.sum())


# Why: the four value distributions (variant % 4).
#   0 standard   val ~ N(0, 1), x in [-1, 1]
#   1 large      val x100
#   2 small      val x1e-4
#   3 mixed      val from {-2, -1, 0, 1, 2} with 30% zeros, x from {-1, 0.5, 1}
def _values(rng, dist, nnz, nrows):
    if dist == 3:
        val = rng.choice([-2.0, -1.0, 0.0, 1.0, 2.0], nnz, p=[0.15, 0.2, 0.3, 0.2, 0.15])
        val[0] = 1.0  # never all zero
        return val, rng.choice([-1.0, 0.5, 1.0], nrows)
    return rng.normal(0.0, 1.0, nnz) * {0: 1.0, 1: 100.0, 2: 1.0e-4}[dist], rng.uniform(-1.0, 1.0, nrows)


# Why: sizes["variant"] also forces, for variant >= 4, a matrix of one row.
# Columns are unsorted and may repeat within a row. In the twin, tau is set
# from the size of the products so that rows both reach the bound and leave
# it again; on tiny cases the draw is repeated until one row does both
# (otherwise a case could not tell clamped accumulation from a plain sum).
def sample(rng, sizes, params=None):
    variant = int(sizes["variant"])
    dist = variant % 4
    nrows = 1 if variant >= 4 else int(sizes["nrows"])
    nnz = nrows * int(sizes["row_nnz"])
    lengths = _row_lengths(rng, nrows, nnz)
    row_ptr = np.zeros(nrows + 1, dtype=np.int64)
    np.cumsum(lengths, out=row_ptr[1:])
    col_idx = rng.integers(0, nrows, nnz, dtype=np.int32)
    val, x = _values(rng, dist, nnz, nrows)
    inputs = {"row_ptr": row_ptr, "col_idx": col_idx, "val": val, "x": x}
    if params is None:
        params = {}
        if NOVEL:
            for _ in range(500):
                terms = inputs["val"] * x[col_idx]
                tau = float(rng.uniform(0.8, 2.5) * np.sqrt(np.mean(terms * terms)))
                if tau > 0.0:
                    y, touched = _clamped_rows(row_ptr, terms, tau)
                    if np.any(touched & (np.abs(y) < tau)):
                        break
                inputs["val"], x = _values(rng, dist, nnz, nrows)
                inputs["x"] = x
            params["tau"] = tau if tau > 0.0 else 1.0
    return inputs, params, {"nnz": nnz}


# Why: the clamped accumulation has no whole-array NumPy form, so it runs
# over the position inside the row: step t updates every row longer than t.
# Rows are sorted by length so those rows are a prefix. Also reports which
# rows were clipped at least once (the sampler uses it).
def _clamped_rows(row_ptr, terms, tau):
    starts, lengths = row_ptr[:-1], np.diff(row_ptr)
    order = np.argsort(-lengths, kind="stable")
    starts_sorted, lengths_sorted = starts[order], lengths[order]
    s = np.zeros(lengths.size)
    touched = np.zeros(lengths.size, dtype=bool)
    for t in range(int(lengths_sorted[0]) if lengths.size else 0):
        active = int(np.searchsorted(-lengths_sorted, -t, side="left"))  # rows with length > t
        raw = s[:active] + terms[starts_sorted[:active] + t]
        touched[:active] |= np.abs(raw) > tau
        s[:active] = np.clip(raw, -tau, tau)
    y, hit = np.empty_like(s), np.empty_like(touched)
    y[order], hit[order] = s, touched
    return y, hit


def reference(inputs, params, scale=None):
    s = {term: 1.0 for term in TERMS} | (scale or {})
    row_ptr = inputs["row_ptr"]
    terms = s["product"] * inputs["val"] * inputs["x"][inputs["col_idx"]]
    if NOVEL:
        return {"y": _clamped_rows(row_ptr, terms, s["bound"] * params["tau"])[0]}
    # reduceat over the non-empty rows only: consecutive non-empty starts
    # bracket exactly one row each; empty rows stay 0.
    y = np.zeros(row_ptr.size - 1)
    filled = np.flatnonzero(np.diff(row_ptr) > 0)
    y[filled] = np.add.reduceat(terms, row_ptr[filled])
    return {"y": y}


# Why (review #7): a float64 sum in any order differs from the exact sum by at
# most gamma_n * sum|terms| (n products, n - 1 additions), and so does the
# NumPy reference; on a cancelling row (31 x 1000, 1.9e-12, 31 x -1000) the
# starter's own serial order is 1.8e-12 away from the reference, outside
# atol 1e-12. So the textbook rule is: within the stated tolerance, OR within
# 3 * n * u * sum|val * x| of the row (u = 2^-53; 3 covers 2 * gamma_n for
# every n the task allows, and the factor of the reference's own error), plus
# n subnormal steps. Every summation order passes; any wrong value it lets
# through is below the rounding of a reordered sum. The twin's clamped
# accumulation fixes the order, so it keeps the plain tolerance (no hook).
if not NOVEL:
    def check(case, outputs):
        got, ref = np.asarray(outputs["y"], dtype=np.float64), case.reference["y"]
        rtol, atol = float(TOLERANCE["rtol"]), float(TOLERANCE["atol"])
        diff = np.abs(got - ref)
        outside = ~(diff <= atol + rtol * np.abs(ref))
        details = {"rule": "rtol/atol, or |y - ref| <= 3 n u sum|val x| per row (any summation order)",
                   "outside_tolerance_rows": int(np.count_nonzero(outside))}
        if not outside.any():
            return True, details | {"worst_order_ratio": 0.0}
        row_ptr = case.inputs["row_ptr"]
        lengths = np.diff(row_ptr).astype(np.float64)
        magnitudes = np.abs(case.inputs["val"] * case.inputs["x"][case.inputs["col_idx"]])
        sums = np.zeros(lengths.size)
        filled = np.flatnonzero(lengths > 0)
        if filled.size:
            sums[filled] = np.add.reduceat(magnitudes, row_ptr[filled])
        bound = 3.0 * lengths * UNIT_ROUNDOFF * sums + lengths * SMALLEST_SUBNORMAL
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(bound[outside] > 0, diff[outside] / bound[outside], np.inf)
        return bool(np.all(diff[outside] <= bound[outside])), details | {"worst_order_ratio": float(np.max(ratio))}
