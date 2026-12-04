"""Judge-owned oracle for pair 5: two fields at the targets (textbook) and
the two-sided pair sum (novel twin). Sampler, float64 reference, term hook.

The two tasks of the pair share this file; the twin's copy differs in the
ROLE line only. Never copied to a workspace, never imported by a candidate.
Positions are stored by coordinate: X has shape (3, I), Y has shape (3, J).
"""

import numpy as np

ROLE = "textbook"  # "textbook" | "novel": the only line that differs between the twins
NOVEL = ROLE == "novel"

# Statement 1, statement 2, and the softening inside both.
TERMS = ["field_a", "reaction" if NOVEL else "field_c", "softening"]


# Why: sizes["variant"] picks the value distribution (variant % 4) and, for
# variant >= 4, a single target.
#   0 standard   points uniform in the unit cube, weights in [0.5, 1.5] / count
#   1 large      lengths x100, outputs x100
#   2 small      lengths x1e-4, outputs x1e-4
#   3 mixed      points on a 4x4x4 lattice (coincident and repeated points),
#                weights of both signs with 30% exact zeros
# Weights are divided by the number of points so the sums are O(1) at any
# size: rounding from a reordered sum then stays far below the tolerance.
def sample(rng, sizes, params=None):
    variant = int(sizes["variant"])
    dist = variant % 4
    ni, nj = (1 if variant >= 4 else int(sizes["I"])), int(sizes["J"])
    length, out = {0: (1.0, 1.0), 1: (100.0, 100.0), 2: (1.0e-4, 1.0e-4), 3: (1.0, 1.0)}[dist]
    if dist == 3:
        X, Y = rng.integers(0, 4, (3, ni)) / 4.0, rng.integers(0, 4, (3, nj)) / 4.0
    else:
        X, Y = rng.uniform(0.0, 1.0, (3, ni)), rng.uniform(0.0, 1.0, (3, nj))

    # One weight vector: positive, or mixed sign with zeros; never all zero.
    def weights(count):
        w = rng.uniform(0.5, 1.5, count)
        if dist == 3:
            w *= rng.choice([-1.0, 1.0], count)
            w[rng.random(count) < 0.3] = 0.0
            w[0] = 0.75
        return w * (out * length * length / count)

    inputs = {"X": X * length, "Y": Y * length, "q": weights(nj)}
    if NOVEL:
        inputs["p"] = weights(ni)
    else:
        inputs["r"] = weights(nj)
    if params is None:
        params = {"eps2": float(rng.uniform(0.02, 0.1) * length) ** 2}
    return inputs, params, {}


# Why: targets are taken in chunks so the (3, chunk, J) pair array stays a
# few megabytes at the timed size.
def reference(inputs, params, scale=None, chunk=256):
    s = {term: 1.0 for term in TERMS} | (scale or {})
    X, Y, q = inputs["X"], inputs["Y"], inputs["q"]
    ni, nj = X.shape[1], Y.shape[1]
    A = np.empty((3, ni))
    second = np.zeros((3, nj)) if NOVEL else np.empty((3, ni))
    for start in range(0, ni, chunk):
        stop = min(start + chunk, ni)
        d = Y[:, None, :] - X[:, start:stop, None]  # d[c, i, j] = y_j - x_i
        w = (np.sum(d * d, axis=0) + s["softening"] * params["eps2"]) ** -1.5
        wd = w * d
        A[:, start:stop] = s["field_a"] * (wd @ q)  # statement 1
        if NOVEL:
            second -= s["reaction"] * np.einsum("i,cij->cj", inputs["p"][start:stop], wd)  # statement 2, at the sources
        else:
            second[:, start:stop] = s["field_c"] * (wd @ inputs["r"])  # statement 2, at the targets
    return {"A": A, ("B" if NOVEL else "C"): second}
