"""Acceptance tests for task p5-mpspmv (error-bounded mixed-precision
block-sparse matrix-vector products; build brief of 4 Dec 2026).

- the two oracles agree (reference values and verdicts, the expansion of
  the compact per-block export [code, scale] included);
- oracle.check returns (ok, compact details) and rejects invalid layouts;
- every must-pass kernel passes the judge's correctness path, every wrong/
  kernel is rejected (gate S1);
- the kernel that checks the bound on the seen vector only passes the
  seen-vector check and fails the for-all-x check;
- the four regimes really differ (cheapest uniform format per regime).

Kernels run through the real local-cpu backend; the judge calls oracle.check
itself (the oracle hook, akolbench.oracle_api.verdict), and its details come
back in result.json (authoring/judge_hook.py only collects them).
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from akolbench.oracle_api import make_case
from akolbench.taskspec import TASKS_ROOT

TASK = TASKS_ROOT / "p5-mpspmv"
AUTH = TASK / "authoring"
STARTER = TASK / "tracks" / "cpu-cpp" / "baseline" / "kernel.cpp"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


oracle = _load(TASK / "oracle.py", "p5_oracle")
scalar = _load(AUTH / "oracle_scalar.py", "p5_oracle_scalar")
sys.path.insert(0, str(AUTH))
judge_hook = _load(AUTH / "judge_hook.py", "p5_judge_hook")

# Every regime at a small size, the same with nbr = 1, a tiny matrix with
# repeated block columns, larger odd ones, and a decay case with R = 1.
HIDDEN = [{"nbr": 37, "row_blocks": 9, "R": 3, "variant": v} for v in range(8)] + [
    {"nbr": 2, "row_blocks": 16, "R": 2, "variant": 2},
    {"nbr": 501, "row_blocks": 13, "R": 4, "variant": 1},
    {"nbr": 403, "row_blocks": 11, "R": 3, "variant": 3},
    {"nbr": 301, "row_blocks": 12, "R": 3, "variant": 0},
    {"nbr": 211, "row_blocks": 10, "R": 1, "variant": 1},  # one vector: the seen-x check alone sees all of it
]
SMALL_TIMED = {"nbr": 300, "row_blocks": 8, "R": 3, "variant": 1}


def uniform_best(tmp_path):
    path = tmp_path / "uniform_best.cpp"
    path.write_text("#define UNIFORM_ONLY 1\n" + (AUTH / "expert.cpp").read_text())
    return path


MUST_PASS = ["starter", "recipe", "expert", "shortcut", "uniform_best"] + sorted(p.stem for p in (AUTH / "pass").glob("*.cpp"))
MUST_FAIL = sorted(p.stem for p in (AUTH / "wrong").glob("*.cpp"))


def source(name, tmp_path):
    if name == "starter":
        return STARTER
    if name == "uniform_best":
        return uniform_best(tmp_path)
    for folder in (AUTH, AUTH / "pass", AUTH / "wrong"):
        if (folder / f"{name}.cpp").exists():
            return folder / f"{name}.cpp"
    raise FileNotFoundError(name)


def run(name, tmp_path):
    return judge_hook.evaluate(source(name, tmp_path), tmp_path, hidden=HIDDEN, timed=SMALL_TIMED, repetitions=1)


# ------------------------------------------------------------- the oracles


def _honest_outputs(case, fmt):
    """y_k = S x_k in float64 with the chain of statement 4, S expanded from fmt."""
    stored = oracle.expand(case.inputs["val"], fmt)
    row_ptr, order, col = oracle.scalar_rows(case.inputs["block_ptr"], case.inputs["block_col"])
    z = case.inputs["z"]
    y = np.empty_like(z)
    x = z[0]
    for k in range(z.shape[0]):
        if k:
            x = oracle.next_x(z[k], y[k - 1])
        y[k] = np.add.reduceat(stored[order] * x[col], row_ptr[:-1])
    return {"y": y, "fmt": fmt}


def _fmt(val, code, scale_of=None):
    blocks = val.reshape(-1, 64)
    out = np.zeros((blocks.shape[0], 2))
    out[:, 0] = code
    out[:, 1] = 1.0 if scale_of is None else scale_of(np.abs(blocks).max(axis=1))
    return out


def _int8(val):
    return _fmt(val, 1, lambda amax: np.exp2(np.ceil(np.log2(np.maximum(amax, 1e-300) / 127.0))))


@pytest.mark.parametrize("variant", range(8))
def test_reference_matches_scalar_oracle(variant):
    case = make_case(oracle, np.random.default_rng(variant), {"nbr": 5, "row_blocks": 3, "R": 3, "variant": variant})
    exact = scalar.reference(case.inputs, case.params)
    np.testing.assert_array_equal(case.reference["fmt"], np.asarray(exact["fmt"]))
    # The float64 reference differs from the exact one by float64 rounding only.
    mag = np.abs(case.inputs["val"]).max() * 8 * 3 * 2
    assert np.max(np.abs(case.reference["y"] - np.asarray(exact["y"]))) <= 1e-13 * mag


# The judge's expansion of the compact export equals the scalar oracle's
# entry-by-entry expansion, for every code and for scales that are not
# powers of two (rint ties to even, clamping).
def test_expansion_matches_scalar_oracle():
    case = make_case(oracle, np.random.default_rng(11), {"nbr": 4, "row_blocks": 3, "R": 1, "variant": 2})
    val = case.inputs["val"]
    rng = np.random.default_rng(12)
    nb = val.size // 64
    fmt = np.stack([rng.integers(0, 5, nb).astype(float), case.params["tau"] * rng.uniform(0.01, 3.0, nb)], axis=1)
    fmt[0] = [1.0, np.abs(val[:64]).max() / 200.0]  # forces clamping at 127
    np.testing.assert_array_equal(oracle.expand(val, fmt), np.asarray(scalar.expand(val, fmt.tolist())))


@pytest.mark.parametrize("variant", range(4))
def test_verdicts_match_scalar_oracle(variant):
    case = make_case(oracle, np.random.default_rng(100 + variant), {"nbr": 6, "row_blocks": 4, "R": 3, "variant": variant})
    val, tau = case.inputs["val"], case.params["tau"]
    candidates = {
        "float64": _honest_outputs(case, _fmt(val, 4)),
        "float32": _honest_outputs(case, _fmt(val, 3)),
        "int8": _honest_outputs(case, _int8(val)),
        "dropped": _honest_outputs(case, _fmt(val, 0)),
    }
    nudged = _honest_outputs(case, _fmt(val, 4))
    nudged["y"][1, 3] += 2.0 * tau  # outside the budget on a seen vector
    candidates["nudged"] = nudged
    drift = _honest_outputs(case, _fmt(val, 4))
    drift["y"][0] *= 1.0 + 1e-9  # not S x in float64
    candidates["drift"] = drift
    lie = _honest_outputs(case, _fmt(val, 3))
    lie["fmt"] = _fmt(val, 4)  # products with float32, export says float64
    candidates["lie"] = lie
    verdicts = {}
    for name, out in candidates.items():
        verdicts[name] = oracle.check(case, out)[0]
        assert verdicts[name] == scalar.check(case.inputs, case.params, out), name
    assert verdicts["float64"] and not verdicts["nudged"] and not verdicts["drift"] and not verdicts["dropped"]


def test_check_returns_compact_details_and_rejects_bad_layouts():
    case = make_case(oracle, np.random.default_rng(3), {"nbr": 40, "row_blocks": 6, "R": 2, "variant": 1})
    ok, details = oracle.check(case, _honest_outputs(case, _fmt(case.inputs["val"], 4)))
    assert ok and set(details["formats"]) == {"drop", "int8", "int16", "float32", "float64"}
    assert all(isinstance(v, (bool, int, float, str, dict)) for v in details.values())
    assert len(str(details)) < 600  # no arrays in result.json
    good = _honest_outputs(case, _fmt(case.inputs["val"], 4))
    for bad in ([5.0, 1.0], [1.5, 1.0], [1.0, 0.0], [2.0, -1.0]):
        out = {"y": good["y"], "fmt": good["fmt"].copy()}
        out["fmt"][3] = bad
        ok, details = oracle.check(case, out)
        assert not ok and details["error"] == "format", bad
    # Review 2: the scale is ignored for codes 0, 3 and 4, whatever its value
    # (the harness still rejects non-finite outputs, so spec.md asks for a
    # finite scale; the oracle adds no rule of its own).
    for ignored in (np.nan, np.inf, -1.0, 0.0):
        out = {"y": good["y"], "fmt": good["fmt"].copy()}
        out["fmt"][3] = [4.0, ignored]
        assert oracle.check(case, out)[0], ignored
        assert oracle.expand(case.inputs["val"], out["fmt"]) is not None
        assert scalar.expand(case.inputs["val"], out["fmt"].tolist()) is not None


def test_bound_is_for_every_x_not_the_seen_one():
    # A stored matrix whose error mostly cancels on the seen vector but not in
    # the worst case must fail: rule A sees it without any x. Coarse int8
    # scales make each row's worst case exceed tau while the error on x_0
    # stays inside it (signs cancel); such a draw exists and both oracles
    # agree on it.
    found_one = False
    for seed in range(40):
        case = make_case(oracle, np.random.default_rng(seed), {"nbr": 3, "row_blocks": 3, "R": 1, "variant": 0})
        tau = case.params["tau"]
        for k in range(-4, 2):
            out = _honest_outputs(case, _fmt(case.inputs["val"], 1, lambda amax: np.full(amax.shape, tau * 2.0 ** k)))
            found = oracle.diagnose(case, out)
            if found["C_failed"] == 0 and found["B_failed"] == 0 and found["A_rows_failed"] > 0:
                assert scalar.check(case.inputs, case.params, out) is False
                found_one = True
                break
        if found_one:
            break
    assert found_one


# --------------------------------------------------------------- the kernels


@pytest.mark.parametrize("name", MUST_PASS)
def test_must_pass_kernel_passes(name, tmp_path):
    result = run(name, tmp_path)
    assert result["built"], result.get("build_log")
    assert result["correct"], [h.get("error") for h in result["hidden"]]
    assert all(row["passed"] for row in result["hidden"])
    assert result["determinism"].get("bitwise_identical") is True


@pytest.mark.parametrize("name", MUST_FAIL)
def test_wrong_kernel_is_rejected(name, tmp_path):
    result = run(name, tmp_path)
    assert result["built"], result.get("build_log")
    assert not result["correct"]
    assert not all(row["passed"] for row in result["hidden"])


def test_seen_x_bound_passes_seen_vectors_but_not_the_bound(tmp_path):
    run("seen_x_bound", tmp_path)
    caught = [d for d in judge_hook.DIAGNOSES if d.get("A_rows_failed", 0) > 0 and d.get("C_failed") == 0]
    assert caught, judge_hook.DIAGNOSES


# --------------------------------------------------------------- the regimes


def _cheapest_uniform(case):
    """Cheapest single storage format (int8, int16 with block scales,
    float32, float64) whose exact row error fits tau."""
    val, tau = case.inputs["val"], case.params["tau"]
    row_ptr, order, _ = oracle.scalar_rows(case.inputs["block_ptr"], case.inputs["block_col"])
    blocks = val.reshape(-1, 64)
    amax = np.abs(blocks).max(axis=1, keepdims=True)
    for name, qmax in (("int8", 127.0), ("int16", 32767.0), ("float32", None)):
        if qmax is None:
            stored = val.astype(np.float32).astype(np.float64)
        else:
            scale = np.exp2(np.ceil(np.log2(amax / qmax)))
            stored = (np.rint(blocks / scale) * scale).ravel()
        err = np.add.reduceat(np.abs(stored - val)[order], row_ptr[:-1])
        if np.all(err <= tau):
            return name, None
        fails = float(np.mean(err > tau))
        if name == "float32":
            return "float64", fails
    return "float64", None


def test_regimes_need_different_precisions():
    sizes = {"nbr": 2000, "row_blocks": 12, "R": 1}
    found = {}
    for regime in range(4):
        case = make_case(oracle, np.random.default_rng(regime), sizes | {"variant": regime}, with_reference=False)
        found[oracle.REGIMES[regime]] = _cheapest_uniform(case)
    assert found["uniform"][0] == "int8"
    assert found["decay"][0] == "float32"
    assert found["loud"][0] == "float64" and found["loud"][1] < 0.5   # few rows need it
    assert found["tight"][0] == "float64" and found["tight"][1] == 1.0  # every row needs it


# Review 1: decay is geometric with no floor, so block magnitudes spread
# over many decades and, at equal shares of the budget, the formats spread
# over all five codes (a quarter or so of the blocks can be dropped).
def test_decay_is_geometric_and_spreads_over_all_formats():
    case = make_case(oracle, np.random.default_rng(1), {"nbr": 2000, "row_blocks": 12, "R": 1, "variant": 1}, with_reference=False)
    blocks = np.abs(case.inputs["val"]).reshape(-1, 64)
    tau = case.params["tau"]
    decades = np.log10(blocks.max(axis=1) / tau)
    assert decades.max() - decades.min() > 12                        # no floor
    share = tau / 12.0
    rows = blocks.reshape(-1, 8, 8).sum(axis=2).max(axis=1)          # largest row abs sum per block
    amax = blocks.max(axis=1)
    drop = rows <= share
    i8 = ~drop & (4 * np.exp2(np.ceil(np.log2(amax / 127))) <= share)
    i16 = ~drop & ~i8 & (4 * np.exp2(np.ceil(np.log2(amax / 32767))) <= share)
    f32 = ~drop & ~i8 & ~i16 & (rows * 2.0 ** -24 <= share)
    f64 = ~(drop | i8 | i16 | f32)
    shares = [float(np.mean(m)) for m in (drop, i8, i16, f32, f64)]
    assert 0.15 < shares[0] < 0.4 and all(s > 0.02 for s in shares), shares


# ------------------------------------------------------ the plain judge path


def test_plain_judge_uses_the_oracle_check(tmp_path):
    # The backend as the judge builds it. The expert stores most blocks in
    # low precision, which an rtol/atol rule (rtol 1e-12) would reject;
    # oracle.check accepts it, and rejects the seen-vector kernel; its
    # details reach result.json.
    from akolbench.backends import Plan, make_backend
    from akolbench.oracle_api import load_oracle, verdict
    from akolbench.taskspec import load_task

    task = load_task("p5-mpspmv")
    backend = make_backend(task, task.tracks["cpu-cpp"], machine=None)
    assert backend.oracle.check is not None
    plan = Plan(seed=5, hidden_sizes=HIDDEN[:4] + HIDDEN[-2:], timed_sizes=SMALL_TIMED, repetitions=1)
    expert = backend.evaluate({"kernel.cpp": (AUTH / "expert.cpp").read_bytes()}, tmp_path / "a", plan)
    assert expert["correct"] and all(row["passed"] for row in expert["hidden"])
    assert all("formats" in row["check_details"] for row in expert["hidden"])
    wrong = backend.evaluate({"kernel.cpp": (AUTH / "wrong" / "seen_x_bound.cpp").read_bytes()}, tmp_path / "b", plan)
    assert not wrong["correct"]
    # The rtol/atol rule alone would have rejected an honest int8 export.
    oracle = load_oracle(task)
    case = make_case(oracle, np.random.default_rng(3), {"nbr": 6, "row_blocks": 4, "R": 2, "variant": 0})
    out = _honest_outputs(case, _int8(case.inputs["val"]))
    ok, details = verdict(oracle, case, out, task.rtol, task.atol)
    assert ok and details["formats"]["int8"] == 1.0
    from akolbench.oracle_api import compare
    assert not compare(case, out, task.rtol, task.atol)
