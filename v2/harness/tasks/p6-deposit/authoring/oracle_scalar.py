"""Second oracle for P6, used only in tests to cross-check oracle.py.

Independent in structure and in arithmetic: one particle at a time, one
corner at a time, with the periodic neighbour found by comparison instead of
`%`, and every weight, product and sum in exact rational arithmetic
(fractions.Fraction of the float64 inputs). It returns the exact cell sums,
which oracle.py's float64 reference must match to within its rounding, and
exactly in the dyadic family. Slow: small cases only.
"""

from fractions import Fraction


def reference(inputs, params):
    nx, ny, nz = params["nx"], params["ny"], params["nz"]
    rho = [Fraction(0)] * (nx * ny * nz)
    for p in range(len(inputs["q"])):
        c = int(inputs["cell"][p])
        ix = c % nx
        iy = (c // nx) % ny
        iz = c // (nx * ny)
        f = (Fraction(float(inputs["fx"][p])), Fraction(float(inputs["fy"][p])), Fraction(float(inputs["fz"][p])))
        q = Fraction(float(inputs["q"][p]))
        for dz in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1):
                    w = q
                    for d, fd in zip((dx, dy, dz), f):
                        w *= fd if d else 1 - fd
                    jx = ix + dx if ix + dx < nx else 0
                    jy = iy + dy if iy + dy < ny else 0
                    jz = iz + dz if iz + dz < nz else 0
                    rho[jx + nx * (jy + ny * jz)] += w
    return {"rho": rho}
