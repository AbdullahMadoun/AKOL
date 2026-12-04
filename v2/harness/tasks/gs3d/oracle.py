"""Judge-owned oracle for gs3d: input sampler, float64 reference, term hook.

Never copied to a workspace and never imported in a candidate process.
Arrays have shape (nz, ny, nx), so x is the contiguous axis as the spec says.
"""

import numpy as np

# The additive terms of the specification. `akol termcheck` scales each one
# and requires the output to move beyond tolerance.
TERMS = ["diffusion_u", "diffusion_v", "reaction", "feed", "kill"]


# Why: uniform random fields (not a smooth initial condition) make every
# term contribute at every cell, so a wrong term cannot hide.
def sample(rng, sizes, params=None):
    shape = (sizes["nz"], sizes["ny"], sizes["nx"])
    inputs = {"U": rng.uniform(0.2, 1.0, shape), "V": rng.uniform(0.0, 0.5, shape)}
    if params is None:
        params = {
            "Du": float(rng.uniform(0.10, 0.20)),
            "Dv": float(rng.uniform(0.03, 0.08)),
            "F": float(rng.uniform(0.02, 0.06)),
            "k": float(rng.uniform(0.05, 0.07)),
            "dt": float(rng.uniform(0.2, 0.5)),  # dt * Du * 6 <= 0.6: stable
            "dx": 1.0,
            "steps": int(sizes["steps"]),
        }
    return inputs, params, {}


# Why: six neighbours minus six centres is the spec's Laplacian with the sums
# regrouped (a rounding-level difference, far below tolerance); written with
# `out=` so a timed-size reference costs a few seconds, not tens.
def _laplacian(a, dx, out):
    np.add(a[1:-1, 1:-1, :-2], a[1:-1, 1:-1, 2:], out=out)
    out += a[1:-1, :-2, 1:-1]
    out += a[1:-1, 2:, 1:-1]
    out += a[:-2, 1:-1, 1:-1]
    out += a[2:, 1:-1, 1:-1]
    out -= 6.0 * a[1:-1, 1:-1, 1:-1]
    out /= dx
    return out


def reference(inputs, params, scale=None):
    s = {term: 1.0 for term in TERMS} | (scale or {})
    u = np.array(inputs["U"], dtype=np.float64)
    v = np.array(inputs["V"], dtype=np.float64)
    inner = (slice(1, -1),) * 3
    lap_u, lap_v = np.empty_like(u[inner]), np.empty_like(u[inner])
    c_du, c_dv = s["diffusion_u"] * params["Du"], s["diffusion_v"] * params["Dv"]
    feed, kill = s["feed"] * params["F"], s["kill"] * params["k"]
    for _ in range(params["steps"]):
        ui, vi = u[inner], v[inner]  # views of the fields before the step
        _laplacian(u, params["dx"], lap_u)
        _laplacian(v, params["dx"], lap_v)
        uvv = s["reaction"] * ui * vi * vi
        du = c_du * lap_u - uvv + feed * (1.0 - ui)
        dv = c_dv * lap_v + uvv - (feed + kill) * vi
        ui += params["dt"] * du  # du and dv were both computed from the old fields
        vi += params["dt"] * dv
    return {"U_out": u, "V_out": v}


# Why: the spec fixes the boundary cells; they are compared bit for bit.
def fixed_cells(inputs, params):
    mask = np.ones(inputs["U"].shape, dtype=bool)
    mask[1:-1, 1:-1, 1:-1] = False
    return {"U_out": mask, "V_out": mask}
