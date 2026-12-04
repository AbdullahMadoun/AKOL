"""Second oracle for pair 7, used only in tests to cross-check oracle.py.

Independent in structure: one row at a time, one stored entry at a time, in
Python floats, with min/max for the clamp (oracle.py runs over the position
inside the row for all rows at once and uses np.clip / np.add.reduceat).
"""

ROLE = "textbook"  # the twin's copy differs in this line only
NOVEL = ROLE == "novel"


def reference(inputs, params):
    row_ptr, col_idx, val, x = (inputs[name] for name in ("row_ptr", "col_idx", "val", "x"))
    y = []
    for i in range(len(row_ptr) - 1):
        s = 0.0
        for p in range(int(row_ptr[i]), int(row_ptr[i + 1])):
            s = s + float(val[p]) * float(x[int(col_idx[p])])
            if NOVEL:
                s = min(max(s, -params["tau"]), params["tau"])
        y.append(s)
    return {"y": y}
