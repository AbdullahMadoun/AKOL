"""Judge-owned oracle for P5: error-bounded mixed-precision block-sparse
matrix-vector product (task p5-mpspmv; 8x8 blocks, BSR). Sampler, reference,
and the correctness check. Rows below are scalar rows (8 per block row).

The correctness rule is NOT the harness's elementwise rtol/atol comparison.
It is `check(case, outputs)` below, which the judge calls for every verdict
(akolbench.oracle_api.verdict) and which returns (ok, compact details).

The kernel exports its stored matrix S in a compact documented layout (review
1, 5 Dec; PROBLEM_SET section 4 item 4): `fmt`, two float64 per stored block,
[code, scale]; the judge expands it entry by entry from val (`expand` below):

    code 0  dropped:  s = 0
    code 1  int8:     s = q * scale, q = clamp(rint(val / scale), -127, 127)
    code 2  int16:    s = q * scale, q = clamp(rint(val / scale), -32767, 32767)
    code 3  float32:  s = float32(val) (round to nearest even)
    code 4  float64:  s = val

(rint = round half to even; the division and the product are float64
operations; scale must be finite and > 0 for codes 1 and 2 and is ignored
otherwise, whatever its value. fmt has shape (nblocks, 2).) Writing 16 bytes per block instead of 8 bytes per entry keeps
the export out of the measured traffic.

The rule has three parts:

  A  stored matrix: for every row i, sum_p |s_p - val_p| <= tau.  This is the
     exact worst case, over all x with |x_j| <= 1, of |(S x)_i - (A x)_i|, so
     it proves the bound for every such x, not only for the x the judge sent.
  B  apply: every y_k is S x_k in float64 arithmetic, any summation order:
     |y_k[i] - (S x_k)_i| <= 1e-12 * sum_p |s_p| |x_k[col_p]|.
  C  seen x: |y_k[i] - (A x_k)_i| <= tau (1 + 1e-9) + 1e-12 * sum_p |s_p| |x_k[col_p]|.
     A and B imply C; C is checked anyway (it is the true error on the x seen).

x_k is rebuilt by the judge from the candidate's own y_{k-1} (statement 4 of
spec.md), so the R products form a chain and cannot be batched into one pass.

The verdict is computed in float64 with a rigorous error bound; a row whose
verdict falls inside that bound's band is recomputed in exact rational
arithmetic (fractions), so the verdict is exact.

Never copied to a workspace, never imported by a candidate.
"""

from fractions import Fraction
import numpy as np

TERMS = ["product"]
B = 8                   # block side (stated in spec.md)
REL_ACCEPT = 1e-9       # tau is accepted up to tau * (1 + REL_ACCEPT)
APPLY_RTOL = 1e-12      # check B and the slack in check C
U = 2.0 ** -53


# Why: block counts per block row sum to exactly nbr * row_blocks (array
# shapes depend on the sizes only); every block row has at least half the
# mean and a Poisson-like tail. The diagonal block is always present; the
# other block columns are drawn at random (a block column may repeat in a
# block row when the matrix is small) and sorted.
def _pattern(rng, nbr, row_blocks):
    base = max(1, row_blocks // 2)
    rest = nbr * row_blocks - nbr * base
    counts = base + rng.multinomial(rest, np.full(nbr, 1.0 / nbr)) if rest > 0 else np.full(nbr, base)
    block_ptr = np.zeros(nbr + 1, dtype=np.int64)
    np.cumsum(counts, out=block_ptr[1:])
    brow = np.repeat(np.arange(nbr), counts)
    bcol = rng.integers(0, nbr, brow.size)
    bcol[block_ptr[:-1]] = np.arange(nbr)  # the diagonal block
    bcol = bcol[np.lexsort((bcol, brow))].astype(np.int32)
    return block_ptr, brow, bcol


# Why: the four regimes (variant % 4), as rho = entry scale / tau per block;
# entries are rho * tau * U(0.25, 1) with random signs. A block row has about
# 12 blocks, so a scalar row has about 96 entries sharing the budget tau.
# Roughly: a block costs about 0.02 rho tau of a row's budget in int8 with a
# block scale, 1e-4 rho tau in int16, 1.5e-7 rho tau in float32, and
# 5 rho tau dropped.
#   0 uniform  rho = 1 everywhere: int8 everywhere passes
#   1 decay    geometric decay with the distance from the diagonal, no floor:
#              log10 rho = 5.5 - 14 d / nbr, d = |block row - block column|
#              (block columns are uniform, so d / nbr has density 2(1 - u)).
#              float32 everywhere passes; at equal shares of the budget about
#              a quarter of the blocks can be dropped, and the rest spread
#              over int8, int16, float32 and float64
#   2 loud     rho = 1, except about 2% of the off-diagonal blocks, rho = 1e8:
#              only float64 passes as one precision
#   3 tight    rho = 1e8 everywhere: only float64 passes
REGIMES = ["uniform", "decay", "loud", "tight"]


def _rho(rng, regime, nbr, brow, bcol):
    nblocks = brow.size
    if regime == 0:
        return np.ones(nblocks)
    if regime == 1:
        dist = np.abs(brow - bcol.astype(np.int64)) / max(1.0, float(nbr))
        return 10.0 ** (5.5 - 14.0 * dist)
    if regime == 2:
        rho = np.ones(nblocks)
        loud = rng.random(nblocks) < 0.02
        if nblocks > 1 and not loud.any():
            loud[rng.integers(0, nblocks)] = True
        rho[loud] = 1.0e8
        return rho
    return np.full(nblocks, 1.0e8)


def sample(rng, sizes, params=None):
    variant = int(sizes["variant"])
    regime = variant % 4
    nbr = 1 if variant >= 4 else int(sizes["nbr"])
    reps = int(sizes["R"])
    block_ptr, brow, bcol = _pattern(rng, nbr, int(sizes["row_blocks"]))
    nblocks = bcol.size
    if params is None:
        params = {"tau": float(10.0 ** rng.uniform(-8.0, -4.0))}
    tau = params["tau"]
    rho = _rho(rng, regime, nbr, brow, bcol)
    mag = np.repeat(rho, B * B) * tau * rng.uniform(0.25, 1.0, nblocks * B * B)
    val = np.where(rng.random(mag.size) < 0.5, -mag, mag)
    z = rng.uniform(-1.0, 1.0, (reps, nbr * B))
    inputs = {"block_ptr": block_ptr, "block_col": bcol, "val": val, "z": z}
    return inputs, params, {"nblocks": nblocks, "n": nbr * B, "entries": nblocks * B * B, "regime": regime}


# Why: the checks work on scalar rows. Scalar row r = B*bi + ii holds, for
# every block p of block row bi, the entries val[p*B*B + ii*B + jj] at columns
# B*block_col[p] + jj. Returns (row_ptr, order, cols): order[q] is the index
# into val of the q-th entry in scalar-row order. Tests and authoring only;
# the checks work block by block (below).
def scalar_rows(block_ptr, block_col):
    nbr = block_ptr.size - 1
    counts = np.diff(block_ptr)
    row_len = np.repeat(counts * B, B)
    row_ptr = np.zeros(nbr * B + 1, dtype=np.int64)
    np.cumsum(row_len, out=row_ptr[1:])
    # for each scalar row: its blocks in order, each with B entries
    rows = np.repeat(np.arange(nbr * B), row_len)
    within = np.arange(rows.size) - row_ptr[rows]
    blk = block_ptr[rows // B] + within // B
    ii, jj = rows % B, within % B
    order = blk * B * B + ii * B + jj
    cols = block_col[blk].astype(np.int64) * B + jj
    return row_ptr, order, cols


# ----------------------------------------------------------------- the chain


def next_x(z_next, y_prev):
    """Statement 4: x_{k+1} = 0.5 z_{k+1} + 0.5 sign(y_k), sign(0) = 0.
    Both halves are exact; the sum is rounded once, so any correct kernel
    produces these bits."""
    return 0.5 * z_next + 0.5 * np.sign(y_prev)


CODES = {"drop": 0, "int8": 1, "int16": 2, "float32": 3, "float64": 4}
QMAX = {1: 127.0, 2: 32767.0}


def expand(val, fmt):
    """The stored matrix S, one float64 per entry, from the exported per-block
    [code, scale] (module text). None if the export is not a valid layout.

    The scale is read only for codes 1 and 2 (it must be finite and > 0
    there); for codes 0, 3 and 4 it is ignored, whatever its value (review 2:
    the finiteness test is applied after masking). The harness itself rejects
    any non-finite output value before this hook runs, so spec.md asks for a
    finite scale everywhere; this function does not add a second rule."""
    nblocks = val.size // (B * B)
    if fmt is None or fmt.shape != (nblocks, 2):
        return None
    code, scale = fmt[:, 0], fmt[:, 1]
    if not np.all(np.isin(code, (0.0, 1.0, 2.0, 3.0, 4.0))):
        return None
    code = code.astype(np.int64)
    ints = (code == 1) | (code == 2)
    if np.any(ints & ~(np.isfinite(scale) & (scale > 0.0))):
        return None
    v = val.reshape(nblocks, B * B)
    out = np.zeros_like(v)
    for c in (1, 2):
        rows = code == c
        if rows.any():
            sc = scale[rows][:, None]
            q = np.clip(np.rint(v[rows] / sc), -QMAX[c], QMAX[c])
            out[rows] = q * sc
    rows = code == 3
    out[rows] = v[rows].astype(np.float32).astype(np.float64)
    rows = code == 4
    out[rows] = v[rows]
    return out.reshape(-1)


# Why (review 2, C4): the checks work block by block, never on a scalar-row
# index of every entry (the old version built about 7 int64 arrays of 36.9 M
# entries per check, about 2 GB, on every timed repetition). A product is one
# 8 x 8 matrix-vector product per block (einsum) and one sum over the blocks
# of each block row (reduceat). The order of the additions differs from a
# row-by-row sum; every error band below is the any-order bound gamma_m with
# m the row length, so it covers this order too.
def _block_rows(block_ptr, per_block):
    """Sum a (nblocks, 8) per-block, per-row quantity over the blocks of each
    block row: the (nbr * 8,) scalar-row totals. Every block row has >= 1 block."""
    if per_block.shape[0] == 0:
        return np.zeros((block_ptr.size - 1) * B)
    return np.add.reduceat(per_block, block_ptr[:-1], axis=0).reshape(-1)


def _matvec(m3, xg):
    return np.einsum("bij,bj->bi", m3, xg)


def _row_entries(arr3, block_ptr, block_col, i):
    """Scalar row i of a (nblocks, 8, 8) array: its entries and their columns."""
    bi, ii = divmod(int(i), B)
    a, b = int(block_ptr[bi]), int(block_ptr[bi + 1])
    coeffs = arr3[a:b, ii, :].reshape(-1)
    cols = (block_col[a:b].astype(np.int64)[:, None] * B + np.arange(B)).reshape(-1)
    return coeffs, cols


def reference(inputs, params, scale=None):
    """The float64-storage answer: fmt = [4, 1] for every block (s = val),
    y_k = A x_k with x_k from the reference's own y_{k-1}. Used for output
    shapes and the measurement-only error profiles; the correctness rule is
    `check`."""
    s = {term: 1.0 for term in TERMS} | (scale or {})
    bp, bc = inputs["block_ptr"], inputs["block_col"]
    nbr = bp.size - 1
    v3 = (s["product"] * inputs["val"]).reshape(-1, B, B)
    z = inputs["z"]
    y = np.empty_like(z)
    x = z[0]
    for k in range(z.shape[0]):
        if k:
            x = next_x(z[k], y[k - 1])
        y[k] = _block_rows(bp, _matvec(v3, x.reshape(nbr, B)[bc]))
    nblocks = bc.size
    return {"y": y, "fmt": np.tile(np.array([4.0, 1.0]), (nblocks, 1))}


# ------------------------------------------------------------------ the check


def _two_sum(a, b):
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def _exact_row_dot(coeffs, xs):
    return sum((Fraction(float(c)) * Fraction(float(v)) for c, v in zip(coeffs, xs)), Fraction(0))


def diagnose(case, outputs):
    """Every check, with the worst margin of each. `ok` is the verdict."""
    inp, tau = case.inputs, float(case.params["tau"])
    z = inp["z"]
    nrows, reps = z.shape[1], z.shape[0]
    out = {"ok": False, "tau": tau}
    y, fmt = outputs.get("y"), outputs.get("fmt")
    if y is None or y.shape != z.shape:
        out["error"] = "shape"
        return out
    if not np.all(np.isfinite(y)):
        out["error"] = "nonfinite"
        return out
    s = expand(inp["val"], fmt)
    if s is None:
        out["error"] = "format"
        return out
    # Share of blocks per format (compact: five numbers).
    out["formats"] = {name: float(np.mean(fmt[:, 0] == code)) for name, code in CODES.items()}
    bp, bc = inp["block_ptr"], inp["block_col"]
    nbr = bp.size - 1
    s3 = s.reshape(-1, B, B)
    v3 = inp["val"].reshape(-1, B, B)
    lengths = np.repeat(np.diff(bp) * B, B)
    gamma = lengths * U / (1.0 - lengths * U) * 1.01  # bound on a float64 row sum, any order, with margin

    # A: E_i = sum |s - val|, each difference exact as hi + lo.
    hi, lo = _two_sum(s3, -v3)
    err_rows = _block_rows(bp, (np.abs(hi) + np.abs(lo)).sum(axis=2))
    limit = tau * (1.0 + REL_ACCEPT)
    passed_a = err_rows <= limit
    unsure = np.flatnonzero(np.abs(err_rows - limit) <= 2.0 * gamma * err_rows)
    for i in unsure:  # exact: |hi + lo| as a Fraction, summed exactly
        h, _ = _row_entries(hi, bp, bc, i)
        l, _ = _row_entries(lo, bp, bc, i)
        exact = sum((abs(Fraction(float(a)) + Fraction(float(b))) for a, b in zip(h, l)), Fraction(0))
        passed_a[i] = exact <= Fraction(limit)
    out["A_rows_failed"] = int(np.count_nonzero(~passed_a))
    out["A_worst_ratio"] = float(np.max(err_rows) / tau) if nrows else 0.0
    del hi, lo

    # B and C, per product of the chain. sum |a| |x| (C's rounding band) is
    # bounded by sum |s| |x| + E_i, since |a| <= |s| + |s - a| and |x| <= 1;
    # the bound only widens the band in which rows are recomputed exactly.
    abss3 = np.abs(s3)
    fail_b = fail_c = 0
    worst_b = worst_c = 0.0
    x = z[0]
    for k in range(reps):
        if k:
            x = next_x(z[k], y[k - 1])
        xg = x.reshape(nbr, B)[bc]
        mag_s = _block_rows(bp, _matvec(abss3, np.abs(xg)))
        mag_a = (mag_s + err_rows) * (1.0 + 4.0 * U) + 1e-300
        for m3, mag, kind in ((s3, mag_s, "B"), (v3, mag_a, "C")):
            approx = _block_rows(bp, _matvec(m3, xg))
            resid = np.abs(y[k] - approx)
            lim = APPLY_RTOL * mag_s + 1e-300 + (tau * (1.0 + REL_ACCEPT) if kind == "C" else 0.0)
            own = gamma * mag * 1.01 + 2.0 * U * np.abs(y[k])  # our rounding in approx and in the subtraction
            ok = resid <= lim
            for i in np.flatnonzero(np.abs(resid - lim) <= own):
                coeffs, cols = _row_entries(m3, bp, bc, i)
                exact = _exact_row_dot(coeffs, x[cols])
                ok[i] = abs(Fraction(float(y[k][i])) - exact) <= Fraction(float(lim[i]))
            bad = int(np.count_nonzero(~ok))
            ratio = float(np.max(resid / np.maximum(lim, 1e-300))) if nrows else 0.0
            if kind == "B":
                fail_b += bad
                worst_b = max(worst_b, ratio)
            else:
                fail_c += bad
                worst_c = max(worst_c, ratio)
    out.update(B_failed=fail_b, B_worst_ratio=worst_b, C_failed=fail_c, C_worst_ratio=worst_c)
    out["ok"] = out["A_rows_failed"] == 0 and fail_b == 0 and fail_c == 0
    return out


def check(case, outputs):
    """The correctness rule (the judge's oracle hook, oracle_api.verdict):
    (ok, details); details are the compact diagnose() dict (scalars only)."""
    found = diagnose(case, outputs)
    return bool(found["ok"]), found
