"""Second oracle for P7, used only in tests to cross-check oracle.py.

Independent in method: exact rational arithmetic (fractions.Fraction) for
the whole forward substitution, one row and one stored entry at a time,
rounded to float64 only at the end. oracle.py works in float64 with a
correctly rounded sum per row. Small cases only (the fractions grow with
the depth).
"""

from fractions import Fraction


def reference(inputs, params):
    row_ptr, col_idx, val, b = (inputs[name] for name in ("row_ptr", "col_idx", "val", "b"))
    n = len(b)
    x = []
    for i in range(n):
        lo, hi = int(row_ptr[i]), int(row_ptr[i + 1])
        diag = hi - 1
        assert int(col_idx[diag]) == i, "the diagonal is stored last"
        s = Fraction(float(b[i]))
        for p in range(lo, diag):
            j = int(col_idx[p])
            assert j < i, "strictly lower off-diagonal"
            s -= Fraction(float(val[p])) * x[j]
        x.append(s / Fraction(float(val[diag])))
    return {"x": [float(v) for v in x]}
