"""Second oracle for pair 3, used only in tests to cross-check oracle.py.

Independent in structure: one trajectory at a time as Python floats, the
state kept as a 3-tuple and the Runge-Kutta step written with a generic
`axpy` on tuples (oracle.py advances whole arrays with the stages unrolled).
The mean uses math.fsum (exactly rounded), not np.sum.
"""

import math

ROLE = "textbook"  # the twin's copy differs in this line only
NOVEL = ROLE == "novel"


def _rhs(w, r):
    x, y, z = w
    return (10.0 * (y - x), x * (r - z) - y, x * y - (8.0 / 3.0) * z)


def _axpy(w, a, k):
    return tuple(wi + a * ki for wi, ki in zip(w, k))


# Why: classical RK4 for one trajectory, straight from the specification.
def _rk4(w, r, h):
    k1 = _rhs(w, r)
    k2 = _rhs(_axpy(w, 0.5 * h, k1), r)
    k3 = _rhs(_axpy(w, 0.5 * h, k2), r)
    k4 = _rhs(_axpy(w, h, k3), r)
    return tuple(wi + h / 6.0 * (a + 2.0 * b + 2.0 * c + d) for wi, a, b, c, d in zip(w, k1, k2, k3, k4))


def reference(inputs, params):
    states = [tuple(float(v) for v in w) for w in zip(inputs["x0"], inputs["y0"], inputs["z0"])]
    rho = [float(r) for r in inputs["rho"]]
    n, c = len(states), 0.0
    for t in range(params["steps"]):
        if NOVEL and t % params["S"] == 0:
            c = math.fsum(w[2] for w in states) / n
        shift = params["g"] * c if NOVEL else 0.0
        states = [_rk4(w, r + shift, params["h"]) for w, r in zip(states, rho)]
    return {
        "x_out": [w[0] for w in states], "y_out": [w[1] for w in states], "z_out": [w[2] for w in states],
        "m_out": [math.fsum(w[2] for w in states) / n],
    }
