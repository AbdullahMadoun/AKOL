"""Judge-owned oracle for pair 1: Gray-Scott 2D (textbook) and lagged
cross-diffusion (novel twin). Input sampler, float64 reference, term hook.

The two tasks of the pair share this file; the twin's copy differs in the
ROLE line only. Never copied to a workspace, never imported by a candidate.
Arrays have shape (ny, nx): cell (i, j) is at i*nx + j, periodic both ways.
"""

import numpy as np

ROLE = "textbook"  # "textbook" | "novel": the only line that differs between the twins
NOVEL = ROLE == "novel"

# The inputs that are the evolving state (`akol termcheck` perturbs them).
STATE_INPUTS = ["U", "V"]

# The additive terms of the specification (`akol termcheck` scales each one).
TERMS = ["diffusion_u", "diffusion_v", "reaction", "feed", "kill"] + (["cross"] if NOVEL else [])


# Why: sizes["variant"] picks the value distribution (variant % 4) and, for
# variant >= 4, forces one extent to 1. The harness draws every size from a
# range, so this is how the hidden set gets all four distributions and a
# degenerate shape; shapes still depend on `sizes` only.
#   0 standard   U in [0.2, 1], V in [0, 0.5]
#   1 large      fields x100, with dt/1e4 and the rate constants x1e4 (the
#                same dynamics up to the feed term, so it stays bounded)
#   2 small V    V x1e-3 (x1e-4 would put the reaction term below tolerance)
#   3 mixed      both signs, 30% exact zeros, a patch of equal values
def sample(rng, sizes, params=None):
    variant = int(sizes["variant"])
    dist = variant % 4
    ny = 1 if variant >= 4 else int(sizes["ny"])
    shape = (ny, int(sizes["nx"]))
    scale = 100.0 if dist == 1 else 1.0
    if dist == 3:
        u, v = rng.uniform(-0.5, 0.5, shape), rng.uniform(-0.5, 0.5, shape)
        u[rng.random(shape) < 0.3] = 0.0
        v[rng.random(shape) < 0.3] = 0.0
        u[: ny // 2 + 1, : shape[1] // 2] = 0.25  # equal values (never the whole row: nx >= 2)
        v[: ny // 2 + 1, : shape[1] // 2] = 0.125
        u[0, -1], v[0, -1] = -0.3, 0.4  # the field is never constant
    else:
        u, v = rng.uniform(0.2, 1.0, shape), rng.uniform(0.0, 0.5, shape)
        if dist == 2:
            v *= 1.0e-3
    inputs = {"U": u * scale, "V": v * scale}
    if params is None:
        rate = scale * scale
        params = {
            "Du": float(rng.uniform(0.10, 0.20)) * rate,  # dt * Du <= 0.2 < 1/4: stable
            "Dv": float(rng.uniform(0.03, 0.08)) * rate,
            "F": float(rng.uniform(0.02, 0.06)) * rate,
            "k": float(rng.uniform(0.05, 0.07)) * rate,
            "dt": float(rng.uniform(0.5, 1.0)) / rate,
        }
        if NOVEL:
            params["chi"] = float(rng.uniform(0.02, 0.06)) * rate
        params["steps"] = int(sizes["steps"])
    return inputs, params, {}


# Why: np.roll is the periodic neighbour; four neighbours minus four centres.
def _lap(a):
    return np.roll(a, 1, 0) + np.roll(a, -1, 0) + np.roll(a, 1, 1) + np.roll(a, -1, 1) - 4.0 * a


def reference(inputs, params, scale=None):
    s = {term: 1.0 for term in TERMS} | (scale or {})
    u = np.array(inputs["U"], dtype=np.float64)
    v = np.array(inputs["V"], dtype=np.float64)
    c_du, c_dv = s["diffusion_u"] * params["Du"], s["diffusion_v"] * params["Dv"]
    feed, kill, dt = s["feed"] * params["F"], s["kill"] * params["k"], params["dt"]
    for _ in range(params["steps"]):
        uvv = s["reaction"] * u * v * v
        u_new = u + dt * (c_du * _lap(u) - uvv + feed * (1.0 - u))  # statement 1
        dv = c_dv * _lap(v) + uvv - (feed + kill) * v  # statement 2 reads the old U ...
        if NOVEL:
            dv += s["cross"] * params["chi"] * _lap(u_new)  # ... and, in the twin, the Laplacian of the new U
        u, v = u_new, v + dt * dv
    return {"U_out": u, "V_out": v}
