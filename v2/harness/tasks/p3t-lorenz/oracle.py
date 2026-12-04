"""Judge-owned oracle for pair 3: Lorenz ensemble with final mean (textbook)
and mean-coupled Lorenz ensemble (novel twin). Sampler, float64 reference,
term hook.

The two tasks of the pair share this file; the twin's copy differs in the
ROLE line only. Never copied to a workspace, never imported by a candidate.
"""

import numpy as np

ROLE = "textbook"  # "textbook" | "novel": the only line that differs between the twins
NOVEL = ROLE == "novel"

# The inputs that are the evolving state (`akol termcheck` perturbs them).
STATE_INPUTS = ["x0", "y0", "z0"]

# The additive terms of the Lorenz right-hand side, plus the twin's coupling.
TERMS = ["x_rate", "drive", "y_decay", "xy", "z_decay"] + (["coupling"] if NOVEL else [])


# Why: sizes["variant"] picks the value distribution (variant % 4) and, for
# variant >= 4, an ensemble of one trajectory.
#   0 standard   x, y ~ N(0, 6), z in [5, 40]
#   1 large      states x10 with a 5x smaller step (x100 makes RK4 unstable
#                at any step that still lets every term act)
#   2 small      states x0.01 (at x1e-4 the x*y term moves z by 1e-13, below
#                tolerance, and the term check rightly fails)
#   3 mixed      both signs, a quarter of the trajectories exactly zero (a
#                fixed point), groups of identical trajectories
# The integration time steps*h stays between 0.25 and 0.5. Lorenz dynamics
# are chaotic: at steps*h = 1.7 a correct kernel that adds up the mean in a
# different order than this file missed the tolerance (measured; see
# authoring/card.md), so the time is kept short enough for rounding to stay
# two orders of magnitude below the tolerance.
def sample(rng, sizes, params=None):
    variant = int(sizes["variant"])
    dist = variant % 4
    n = 1 if variant >= 4 else int(sizes["N"])
    x, y, z = rng.normal(0.0, 6.0, n), rng.normal(0.0, 6.0, n), rng.uniform(5.0, 40.0, n)
    rho = rng.uniform(20.0, 35.0, n)
    if dist == 1:
        x, y, z = 10.0 * x, 10.0 * y, 10.0 * z
    elif dist == 2:
        x, y, z = 0.01 * x, 0.01 * y, 0.01 * z
    elif dist == 3:
        z = rng.normal(0.0, 12.0, n)
        twin = rng.integers(0, n, n)  # copy whole trajectories: equal values
        same = rng.random(n) < 0.3
        x[same], y[same], z[same], rho[same] = x[twin[same]], y[twin[same]], z[twin[same]], rho[twin[same]]
        zero = rng.random(n) < 0.25
        zero[0] = False  # at least one trajectory moves
        x[zero], y[zero], z[zero] = 0.0, 0.0, 0.0
    inputs = {"x0": x, "y0": y, "z0": z, "rho": rho}
    if params is None:
        steps = int(sizes["steps"])
        h = float(rng.uniform(0.5, 1.0)) * min(0.002 if dist == 1 else 0.01, 0.5 / steps)
        params = {"h": h, "steps": steps}
        if NOVEL:
            params["g"] = float(rng.uniform(0.02, 0.08))
            params["S"] = int(sizes["S"])
    return inputs, params, {}


# Why: one function for the right-hand side so the four stages cannot differ.
def _rhs(x, y, z, r, s):
    return (s["x_rate"] * 10.0 * (y - x),
            s["drive"] * x * (r - z) - s["y_decay"] * y,
            s["xy"] * x * y - s["z_decay"] * (8.0 / 3.0) * z)


def reference(inputs, params, scale=None):
    s = {term: 1.0 for term in TERMS} | (scale or {})
    x, y, z = (np.array(inputs[name], dtype=np.float64) for name in ("x0", "y0", "z0"))
    rho, h = inputs["rho"], params["h"]
    r = rho
    for t in range(params["steps"]):
        if NOVEL and t % params["S"] == 0:
            c = np.sum(z) / z.size  # the ensemble mean just before step t
            r = rho + s["coupling"] * params["g"] * c
        a1, b1, c1 = _rhs(x, y, z, r, s)
        a2, b2, c2 = _rhs(x + 0.5 * h * a1, y + 0.5 * h * b1, z + 0.5 * h * c1, r, s)
        a3, b3, c3 = _rhs(x + 0.5 * h * a2, y + 0.5 * h * b2, z + 0.5 * h * c2, r, s)
        a4, b4, c4 = _rhs(x + h * a3, y + h * b3, z + h * c3, r, s)
        x = x + h / 6.0 * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
        y = y + h / 6.0 * (b1 + 2.0 * b2 + 2.0 * b3 + b4)
        z = z + h / 6.0 * (c1 + 2.0 * c2 + 2.0 * c3 + c4)
    return {"x_out": x, "y_out": y, "z_out": z, "m_out": np.array([np.sum(z) / z.size])}
