"""Second oracle for p5-mpspmv, used only in tests to cross-check oracle.py.

Independent in structure and arithmetic: plain Python loops over block rows,
blocks and entries (oracle.py builds a scalar-row index with NumPy), and
exact rational arithmetic (fractions.Fraction) for every sum (oracle.py uses
float64 with an error band and exact recomputation only inside the band).
"""

import math
import struct
from fractions import Fraction

B = 8
REL_ACCEPT = Fraction(1, 10**9)
APPLY_RTOL = Fraction(1, 10**12)


def _rows(inputs):
    """Per scalar row: list of (index into val, column)."""
    bp, bc = inputs["block_ptr"], inputs["block_col"]
    rows = []
    for bi in range(len(bp) - 1):
        for ii in range(B):
            row = []
            for p in range(int(bp[bi]), int(bp[bi + 1])):
                for jj in range(B):
                    row.append((p * B * B + ii * B + jj, int(bc[p]) * B + jj))
            rows.append(row)
    return rows


def _sign(v):
    return (v > 0) - (v < 0)


def _next_x(z_next, y_prev):
    # Statement 4 in float64, as the spec writes it (both halves exact).
    return [0.5 * float(zn) + 0.5 * _sign(float(yp)) for zn, yp in zip(z_next, y_prev)]


def _f32(v):
    return struct.unpack("f", struct.pack("f", v))[0]


def expand(val, fmt):
    """The stored matrix from the per-block [code, scale] export, written out
    entry by entry with Python floats (round() is half to even). None if the
    layout is invalid."""
    nblocks = len(val) // (B * B)
    if len(fmt) != nblocks:
        return None
    s = []
    for p in range(nblocks):
        code, scale = float(fmt[p][0]), float(fmt[p][1])
        if code not in (0.0, 1.0, 2.0, 3.0, 4.0):
            return None
        if code in (1.0, 2.0) and not (math.isfinite(scale) and scale > 0.0):
            return None  # the scale is read only for codes 1 and 2
        qmax = 127.0 if code == 1.0 else 32767.0
        for q in range(p * B * B, (p + 1) * B * B):
            a = float(val[q])
            if code == 0.0:
                s.append(0.0)
            elif code in (1.0, 2.0):
                s.append(min(qmax, max(-qmax, float(round(a / scale)))) * scale)
            elif code == 3.0:
                s.append(_f32(a))
            else:
                s.append(a)
    return s


def reference(inputs, params):
    """y_k = A x_k exactly (rounded once to float64 at the end), with the
    chain driven by the exact y_{k-1}; s = val."""
    rows, val, z = _rows(inputs), inputs["val"], inputs["z"]
    ys = []
    x = [float(v) for v in z[0]]
    for k in range(z.shape[0]):
        if k:
            x = [0.5 * float(zn) + 0.5 * _sign(yp) for zn, yp in zip(z[k], exact)]
        exact = [sum((Fraction(float(val[q])) * Fraction(x[c]) for q, c in row), Fraction(0)) for row in rows]
        ys.append([float(v) for v in exact])
    return {"y": ys, "fmt": [[4.0, 1.0] for _ in range(len(val) // (B * B))]}


def check(inputs, params, outputs):
    """Same three rules as oracle.check, all in exact arithmetic."""
    tau = Fraction(float(params["tau"]))
    rows, val, z = _rows(inputs), inputs["val"], inputs["z"]
    y, s = outputs["y"], expand(val, outputs["fmt"])
    if s is None:
        return False
    limit = tau * (1 + REL_ACCEPT)
    for row in rows:
        if sum((abs(Fraction(float(s[q])) - Fraction(float(val[q]))) for q, _ in row), Fraction(0)) > limit:
            return False
    x = [float(v) for v in z[0]]
    for k in range(z.shape[0]):
        if k:
            x = _next_x(z[k], y[k - 1])
        for i, row in enumerate(rows):
            got = Fraction(float(y[k][i]))
            mag = sum((abs(Fraction(float(s[q]))) * abs(Fraction(x[c])) for q, c in row), Fraction(0))
            sx = sum((Fraction(float(s[q])) * Fraction(x[c]) for q, c in row), Fraction(0))
            ax = sum((Fraction(float(val[q])) * Fraction(x[c]) for q, c in row), Fraction(0))
            if abs(got - sx) > APPLY_RTOL * mag + Fraction(1e-300):
                return False
            if abs(got - ax) > limit + APPLY_RTOL * mag + Fraction(1e-300):
                return False
    return True
