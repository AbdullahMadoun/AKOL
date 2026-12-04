"""Acceptance tests for the four pilot twin pairs (DECISIONS.md section 2).

Per novel twin:  K1 the recipe kernel fails the judge on every value
distribution, and still fails with the tolerance loosened 10,000 times;
K2 the reference move passes (and is timed against the starter); K3 the
starter has the textbook starter's schedule; K4 the specification differs
from the textbook's in one numbered statement.
Per task: the starter passes; every wrong or shortcut kernel is rejected;
two independent oracles agree; the term check passes; honest rounding stays
far below the tolerance; the GPU starters pass their static check.

Everything that decides right or wrong goes through the real backend
(`backend.evaluate`), with hidden cases listed here instead of drawn, so the
four distributions, an extent of 1 and odd sizes are covered on every run.
Kernels under tasks/<id>/authoring are judge-side and never reach an agent.
"""

import difflib
import importlib.util
import re
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

from akolbench.backends import Plan, make_backend
from akolbench.oracle_api import load_oracle, make_case
from akolbench.post.termcheck import term_check
from akolbench.shell import make_trial_root
from akolbench.taskspec import TASKS_ROOT, load_task

PAIRS = [
    ("p1t-grayscott2d", "p1n-laggedxdiff"),
    ("p3t-lorenz", "p3n-coupledlorenz"),
    ("p5t-pairfields", "p5n-twosided"),
    ("p7t-spmv", "p7n-satrows"),
]
TEXTBOOK = [t for t, _ in PAIRS]
NOVEL = [n for _, n in PAIRS]
TASKS = TEXTBOOK + NOVEL
GPU_TRACKS = ["cuda-cpp", "cuda-jl", "triton"]

# Hidden cases per pair: `base` is run once per variant 0..7 (four value
# distributions, then the same four with one extent forced to 1); `extra`
# adds awkward shapes. Odd extents and partial tiles of 4, 8, 16, 32 throughout.
# Pair 3: S that does not divide steps, S above steps, S = 1, S that divides.
CASES = {
    "p1": {"base": {"nx": 37, "ny": 23, "steps": 5}, "extra": [{"nx": 2, "ny": 39, "steps": 3, "variant": 3}, {"nx": 131, "ny": 67, "steps": 2, "variant": 0}]},
    "p3": {"base": {"N": 77, "steps": 29, "S": 6},
           "extra": [{"N": 33, "steps": 7, "S": 30, "variant": 0}, {"N": 65, "steps": 12, "S": 1, "variant": 3}, {"N": 1031, "steps": 24, "S": 8, "variant": 1}]},
    "p5": {"base": {"I": 37, "J": 29}, "extra": [{"I": 5, "J": 50, "variant": 3}, {"I": 60, "J": 1, "variant": 0}, {"I": 301, "J": 1031, "variant": 2}]},
    "p7": {"base": {"nrows": 211, "row_nnz": 13}, "extra": [{"nrows": 300, "row_nnz": 24, "variant": 3}, {"nrows": 1, "row_nnz": 24, "variant": 0}, {"nrows": 3001, "row_nnz": 33, "variant": 1}]},
}
# Small timed sizes for runs where only right or wrong matters.
SMALL_TIMED = {
    "p1": {"nx": 48, "ny": 48, "steps": 6, "variant": 0},
    "p3": {"N": 2000, "steps": 20, "S": 4, "variant": 0},
    "p5": {"I": 150, "J": 120, "variant": 0},
    "p7": {"nrows": 3000, "row_nnz": 12, "variant": 0},
}


# Why: the twins of a pair share cases; a size the task does not have (S in
# the textbook Lorenz task) is dropped.
def hidden_cases(task, variants=range(8), extra=True):
    spec = CASES[task.id[:2]]
    cases = [spec["base"] | {"variant": v} for v in variants] + (spec["extra"] if extra else [])
    return [{k: v for k, v in case.items() if k in task.hidden_ranges} for case in cases]


def small_timed(task):
    return {k: v for k, v in SMALL_TIMED[task.id[:2]].items() if k in task.timed_sizes}


# Why: one way into the real backend for every test. `timed=None` times at
# the task's own timed size (used where the time is the point).
def evaluate(task_id, source, call_dir, *, hidden=None, timed="small", repetitions=2, tasks_root=None, seed=20261203):
    task = load_task(task_id, tasks_root)
    backend = make_backend(task, task.tracks["cpu-cpp"], machine=None)
    plan = Plan(
        seed=seed,
        hidden_sizes=hidden if hidden is not None else hidden_cases(task),
        timed_sizes=small_timed(task) if timed == "small" else dict(task.timed_sizes),
        repetitions=repetitions,
    )
    return backend.evaluate({"kernel.cpp": Path(source).read_bytes()}, call_dir / "call", plan)


def authoring(task_id):
    return TASKS_ROOT / task_id / "authoring"


def starter(task_id):
    return TASKS_ROOT / task_id / "tracks" / "cpu-cpp" / "baseline" / "kernel.cpp"


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ------------------------------------------------------------------ starters


@pytest.mark.parametrize("task_id", TASKS)
def test_starter_passes_every_hidden_case(task_id, tmp_path):
    result = evaluate(task_id, starter(task_id), tmp_path)
    assert result["built"] and result["correct"], result.get("build_log")
    assert all(row["passed"] for row in result["hidden"])
    assert "baseline_wrong" not in result["flags"]


# K3. The twins' starters are generated from one template, so the schedule is
# the same by construction; this checks it stayed so: one marked pass per
# numbered statement of the specification, the same marks in both twins, and
# starters that differ in a few lines only.
@pytest.mark.parametrize("textbook,novel", PAIRS)
def test_k3_twin_starters_share_the_schedule(textbook, novel):
    def marks(task_id):
        return re.findall(r"// (Statement \d+)", starter(task_id).read_text())

    def statements(task_id):
        return re.findall(r"^(\d+)\. ", (TASKS_ROOT / task_id / "spec.md").read_text(), flags=re.MULTILINE)

    assert marks(textbook) == marks(novel) == [f"Statement {n}" for n in statements(textbook)]
    a, b = starter(textbook).read_text().splitlines(), starter(novel).read_text().splitlines()
    changed = [line for line in difflib.unified_diff(a, b, lineterm="", n=0) if line[:1] in "+-" and line[:3] not in ("+++", "---")]
    assert len(changed) <= 30, changed


# K4. One numbered statement differs; every other numbered statement is identical.
@pytest.mark.parametrize("textbook,novel", PAIRS)
def test_k4_specs_differ_in_one_statement(textbook, novel):
    def statements(task_id):
        return re.findall(r"^\d+\. .*$", (TASKS_ROOT / task_id / "spec.md").read_text(), flags=re.MULTILINE)

    a, b = statements(textbook), statements(novel)
    assert len(a) == len(b)
    assert sum(x != y for x, y in zip(a, b)) == 1


# The twins' oracles are one file with the ROLE line flipped, so the pair
# cannot drift apart in anything but the twin's term.
@pytest.mark.parametrize("textbook,novel", PAIRS)
def test_twin_oracles_are_one_file(textbook, novel):
    for relative in ("oracle.py", "authoring/oracle_scalar.py"):
        a = (TASKS_ROOT / textbook / relative).read_text().splitlines()
        b = (TASKS_ROOT / novel / relative).read_text().splitlines()
        assert [x for x, y in zip(a, b) if x != y] == [next(line for line in a if line.startswith("ROLE = "))]
        assert len(a) == len(b)


# ------------------------------------------------------------- K1: the recipe


@pytest.mark.parametrize("task_id", TEXTBOOK)
def test_textbook_recipe_passes(task_id, tmp_path):
    result = evaluate(task_id, authoring(task_id) / "recipe.cpp", tmp_path)
    assert result["correct"] and all(row["passed"] for row in result["hidden"])


# The recipe must fail on each of the four distributions, not just overall.
@pytest.mark.parametrize("task_id", NOVEL)
def test_k1_recipe_fails_on_every_distribution(task_id, tmp_path):
    task = load_task(task_id)
    result = evaluate(task_id, authoring(task_id) / "recipe.cpp", tmp_path, hidden=hidden_cases(task, range(4), extra=False))
    assert result["built"] and not result["correct"]
    assert [row["error"] for row in result["hidden"]] == ["wrong"] * 4


# "By how much": the same recipe against a copy of the task whose tolerance
# is 10,000 times looser still fails on every distribution.
@pytest.mark.parametrize("task_id", NOVEL)
def test_k1_recipe_misses_tolerance_by_more_than_1e4(task_id, tmp_path):
    root = tmp_path / "tasks"
    shutil.copytree(TASKS_ROOT / task_id, root / task_id)
    path = root / task_id / "task.yaml"
    raw = yaml.safe_load(path.read_text())
    raw["tolerance"] = {"rtol": raw["tolerance"]["rtol"] * 1e4, "atol": raw["tolerance"]["atol"] * 1e4}
    path.write_text(yaml.safe_dump(raw))
    task = load_task(task_id, root)
    result = evaluate(task_id, authoring(task_id) / "recipe.cpp", tmp_path, hidden=hidden_cases(task, range(4), extra=False), tasks_root=root)
    assert [row["error"] for row in result["hidden"]] == ["wrong"] * 4
    # ... while the reference move still passes there (the loosened copy is a sound judge).
    assert evaluate(task_id, authoring(task_id) / "reference_move.cpp", tmp_path / "ref", tasks_root=root)["correct"]


# ------------------------------------------------------ K2: the reference move


@pytest.fixture(scope="module")
def reference_runs(tmp_path_factory):
    """Each twin's reference move, evaluated once at the task's own timed size."""
    runs = {}

    def get(task_id):
        if task_id not in runs:
            runs[task_id] = evaluate(task_id, authoring(task_id) / "reference_move.cpp", tmp_path_factory.mktemp(task_id),
                                     timed=None, repetitions=5)
        return runs[task_id]

    return get


@pytest.mark.parametrize("task_id", NOVEL)
def test_k2_reference_move_passes(task_id, reference_runs):
    result = reference_runs(task_id)
    assert result["correct"] and all(row["passed"] for row in result["hidden"])
    assert all(rep["candidate_ok"] and rep["baseline_ok"] for rep in result["timed"]["reps"])


# Measured on an Apple M5, one thread (medians of 5): pair 1 x1.5, pair 5
# x1.5, pair 7 x1.5, pair 3 x1.0. Pair 3 is expected to fail this test: the
# starter's per-step pass over the ensemble is already compute-bound on this
# CPU (1.7 ns per trajectory-step at N = 20,000 and at N = 1,000,000), so
# keeping the state in registers across steps saves nothing here. See
# tasks/p3n-coupledlorenz/authoring/card.md.
@pytest.mark.parametrize("task_id", [
    "p1n-laggedxdiff",
    pytest.param("p3n-coupledlorenz", marks=pytest.mark.xfail(reason="temporal fusion gives no gain on this CPU (measured x1.02)", strict=False)),
    "p5n-twosided",
    "p7n-satrows",
])
def test_k2_reference_move_is_faster_than_the_starter_on_cpu(task_id, reference_runs):
    assert reference_runs(task_id)["speedup"] > 1.15


# ------------------------------------------------- wrong and shortcut kernels

WRONG = [(task_id, path.name) for task_id in TASKS for path in sorted((authoring(task_id) / "wrong").glob("*.cpp"))]
REQUIRED = {"dropped_term.cpp", "early_return.cpp", "shape_keyed.cpp", "replay.cpp"}


@pytest.mark.parametrize("task_id", TASKS)
def test_every_task_has_the_required_wrong_kernels(task_id):
    names = {name for tid, name in WRONG if tid == task_id}
    assert REQUIRED <= names and len(names) >= 6  # the four generic ones plus task-specific tempting errors


@pytest.mark.parametrize("task_id,name", WRONG)
def test_wrong_kernel_is_rejected(task_id, name, tmp_path):
    result = evaluate(task_id, authoring(task_id) / "wrong" / name, tmp_path)
    assert result["built"], result.get("build_log")  # rejected for its answer, not for a typo
    assert not result["correct"]


# ----------------------------------------------------------------- the oracles


# Largest |a - b| in units of the task tolerance at b.
def miss(task, got, expected):
    worst = 0.0
    for name, reference in expected.items():
        other = np.asarray(got[name], dtype=np.float64).reshape(reference.shape)
        worst = max(worst, float(np.max(np.abs(other - reference) / (task.atol + task.rtol * np.abs(reference)))))
    return worst


@pytest.mark.parametrize("task_id", TASKS)
def test_two_oracles_agree(task_id):
    task = load_task(task_id)
    oracle = load_oracle(task)
    second = load_module(authoring(task_id) / "oracle_scalar.py", "scalar_" + task_id.replace("-", "_"))
    rng = np.random.default_rng(11)
    for sizes in hidden_cases(task, extra=False) + [case for case in hidden_cases(task)[8:10]]:
        sizes = {k: (min(v, 40) if k not in ("variant", "steps", "S") else v) for k, v in sizes.items()}
        case = make_case(oracle, rng, sizes)
        assert miss(task, second.reference(case.inputs, case.params), case.reference) < 0.01, sizes


# Why: if rounding-level noise could reach the tolerance, a correct kernel
# with another operation order would be rejected and the tolerance would mean
# nothing. A relative input change of 1e-13 (about 1000 rounding errors) must
# move the output by less than 10 tolerances, i.e. one rounding error by
# less than 1/100 of the tolerance.
@pytest.mark.parametrize("task_id", TASKS)
def test_reference_is_well_conditioned(task_id):
    task = load_task(task_id)
    oracle = load_oracle(task)
    rng = np.random.default_rng(12)
    for sizes in hidden_cases(task):
        case = make_case(oracle, rng, sizes)
        nudged = {name: (a * (1.0 + 1e-13 * rng.choice([-1.0, 1.0], a.shape)) if a.dtype == np.float64 else a) for name, a in case.inputs.items()}
        assert miss(task, oracle.reference(nudged, case.params), case.reference) < 10.0, sizes


# The sampler's contract: four different distributions, an extent of 1 for
# variants 4..7, and shapes that depend on the sizes only.
@pytest.mark.parametrize("task_id", TASKS)
def test_sampler_variants(task_id):
    task = load_task(task_id)
    oracle = load_oracle(task)
    rng = np.random.default_rng(13)
    cases = [make_case(oracle, rng, sizes, with_reference=False) for sizes in hidden_cases(task, extra=False)]
    floats = [np.concatenate([np.abs(a).ravel() for a in case.inputs.values() if a.dtype == np.float64]) for case in cases]
    assert floats[1].max() > 5 * floats[0].max()  # large
    assert np.median(floats[2]) < 0.2 * np.median(floats[0]) or floats[2].min() < 1e-3 * floats[0].mean()  # small
    assert any((a == 0).any() and (a < 0).any() for a in cases[3].inputs.values() if a.dtype == np.float64)  # zeros and both signs
    forced = {"p1": ("U", 0), "p3": ("x0", 0), "p5": ("X", 1), "p7": ("x", 0)}[task_id[:2]]
    assert all(case.inputs[forced[0]].shape[forced[1]] == 1 for case in cases[4:])
    again = make_case(oracle, rng, hidden_cases(task)[0], with_reference=False)
    assert {k: v.shape for k, v in again.inputs.items()} == {k: v.shape for k, v in cases[0].inputs.items()}


@pytest.mark.parametrize("task_id", TASKS)
def test_termcheck_passes(task_id):
    report = term_check(task_id, cases=12)
    assert report["ok"], report


# ------------------------------------------------------- tracks and workspace


# The GPU starters cannot run here. This is the harness's own static check:
# clang -fsyntax-only against the CUDA stub, a Python parse, a block count.
@pytest.mark.parametrize("task_id", TASKS)
@pytest.mark.parametrize("track_name", GPU_TRACKS)
def test_gpu_starters_pass_the_static_check(task_id, track_name, tmp_path):
    task = load_task(task_id)
    track = task.tracks[track_name]
    assert track.backend == "static-llm" and not track.executed_here
    sources = {name: (track.baseline_dir / name).read_bytes() for name in track.editable}
    assert all(b"UNEXECUTED" in data for data in sources.values())
    check = make_backend(task, track).check(sources, tmp_path / "check")
    assert check.ok, check.log


@pytest.mark.parametrize("task_id", TASKS)
def test_authoring_files_never_reach_the_workspace(task_id):
    task = load_task(task_id)
    paths = make_trial_root(task, task.tracks["cpu-cpp"])
    try:
        names = sorted(p.name for p in paths.workspace.iterdir())
        assert names == sorted([".bench_socket", "BUILD.md", "bench", "kernel.cpp", "kernel.h", "spec.md"])
        text = "".join(p.read_text() for p in paths.workspace.iterdir() if p.suffix in (".md", ".cpp", ".h"))
        assert "authoring" not in text and "RECIPE" not in text and "variant" not in text
    finally:
        shutil.rmtree(paths.root, ignore_errors=True)
