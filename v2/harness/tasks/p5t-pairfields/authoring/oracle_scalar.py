"""Second oracle for pair 5, used only in tests to cross-check oracle.py.

Independent in structure: one pair at a time in Python floats, the weight
as 1 / (s * sqrt(s)) (oracle.py uses a power), every sum by math.fsum, and
the twin's source-side sum with the source as the outer loop.
"""

import math

ROLE = "textbook"  # the twin's copy differs in this line only
NOVEL = ROLE == "novel"


# Why: the pair quantities of the specification for target i and source j.
def _pair(X, Y, i, j, eps2):
    d = [float(Y[c][j]) - float(X[c][i]) for c in range(3)]
    s = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + eps2
    return d, 1.0 / (s * math.sqrt(s))


def reference(inputs, params):
    X, Y, eps2 = inputs["X"], inputs["Y"], params["eps2"]
    ni, nj = len(X[0]), len(Y[0])

    # Sum over the sources for every target, with source weights `weight`.
    def at_targets(weight):
        out = [[0.0] * ni for _ in range(3)]
        for i in range(ni):
            pairs = [_pair(X, Y, i, j, eps2) for j in range(nj)]
            for c in range(3):
                out[c][i] = math.fsum(float(weight[j]) * w * d[c] for j, (d, w) in enumerate(pairs))
        return out

    result = {"A": at_targets(inputs["q"])}
    if NOVEL:
        B = [[0.0] * nj for _ in range(3)]
        for j in range(nj):
            pairs = [_pair(X, Y, i, j, eps2) for i in range(ni)]
            for c in range(3):
                B[c][j] = -math.fsum(float(inputs["p"][i]) * w * d[c] for i, (d, w) in enumerate(pairs))
        result["B"] = B
    else:
        result["C"] = at_targets(inputs["r"])
    return result
