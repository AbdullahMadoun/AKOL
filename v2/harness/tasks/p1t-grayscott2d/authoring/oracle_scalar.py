"""Second oracle for pair 1, used only in tests to cross-check oracle.py.

Independent in structure: pure-Python scalar loops over cells with explicit
wrapped indices, one loop nest per specification statement. No np.roll, no
whole-array expressions. Slow: small sizes only.
"""

ROLE = "textbook"  # the twin's copy differs in this line only
NOVEL = ROLE == "novel"


# Why: the specification's Laplacian written out for one cell.
def _lap(a, i, j, ny, nx):
    return a[(i - 1) % ny][j] + a[(i + 1) % ny][j] + a[i][(j - 1) % nx] + a[i][(j + 1) % nx] - 4.0 * a[i][j]


def reference(inputs, params):
    u = [[float(x) for x in row] for row in inputs["U"]]
    v = [[float(x) for x in row] for row in inputs["V"]]
    ny, nx = len(u), len(u[0])
    Du, Dv, F, k, dt = (params[name] for name in ("Du", "Dv", "F", "k", "dt"))
    for _ in range(params["steps"]):
        u_new = [[0.0] * nx for _ in range(ny)]
        v_new = [[0.0] * nx for _ in range(ny)]
        for i in range(ny):  # statement 1
            for j in range(nx):
                c, w = u[i][j], v[i][j]
                u_new[i][j] = c + dt * (Du * _lap(u, i, j, ny, nx) - c * w * w + F * (1.0 - c))
        for i in range(ny):  # statement 2
            for j in range(nx):
                c, w = u[i][j], v[i][j]
                rate = Dv * _lap(v, i, j, ny, nx) + c * w * w - (F + k) * w
                if NOVEL:
                    rate += params["chi"] * _lap(u_new, i, j, ny, nx)
                v_new[i][j] = w + dt * rate
        u, v = u_new, v_new
    return {"U_out": u, "V_out": v}
