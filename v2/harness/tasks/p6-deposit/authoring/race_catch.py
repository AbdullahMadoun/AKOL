"""How often is the lost update caught? (gate S1, Q3 instrument)

    PYTHONPATH=. .venv/bin/python tasks/p6-deposit/authoring/race_catch.py [RUNS]

Part 1, in process (authoring/kernels.py): the racy kernel
(wrong/racy_threads.cpp) and the deterministic one (wrong/lost_merge.cpp)
run RUNS times on the same inputs, per case; a run counts as caught when the
mesh differs from the reference (exact family: any bit; general family: the
card's per-cell bound). Also: how many cells differ, and whether repeated runs
of the racy kernel differ from each other (the harness's determinism check).
Part 2, the judge's own path: RUNS full evaluations of the racy kernel, one
seed each (draw_plan, 2 repetitions, as a `run` request), counting rejections
and which phase rejected it.
Prints a Markdown table for authoring/gaps.md.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kernels  # noqa: E402
from run_judge import judge  # noqa: E402

spec = importlib.util.spec_from_file_location("p6_oracle", HERE.parent / "oracle.py")
oracle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(oracle)

CASES = [
    ("small hidden, exact, uniform", dict(nx=17, ny=23, nz=19, npart=4000, variant=4)),
    ("small hidden, exact, dense", dict(nx=17, ny=23, nz=19, npart=4000, variant=6)),
    ("small hidden, general, dense", dict(nx=17, ny=23, nz=19, npart=4000, variant=2)),
    ("large hidden, exact, uniform", dict(nx=47, ny=53, nz=41, npart=100001, variant=4)),
    ("large hidden, exact, dense", dict(nx=47, ny=53, nz=41, npart=100001, variant=6)),
    ("large hidden, general, sorted", dict(nx=47, ny=53, nz=41, npart=100001, variant=3)),
    ("timed, general, clouds", dict(nx=144, ny=144, nz=144, npart=3145728, variant=1)),
]


def direct(runs: int) -> list[str]:
    lines = ["| case | kernel | caught / runs | cells wrong (median) | runs differing from run 1 |", "|---|---|---|---|---|"]
    rng = np.random.default_rng(20261204)
    for label, sizes in CASES:
        inputs, params, _ = oracle.sample(rng, sizes)
        ref = oracle.reference(inputs, params)["rho"]
        for name in ("racy_threads.cpp", "lost_merge.cpp"):
            caught, wrong_cells, outputs = 0, [], []
            for _ in range(runs):
                got = kernels.run(HERE / "wrong" / name, inputs, params)
                ok, _, _ = oracle.card_check(inputs, params, ref, got)
                caught += not ok
                budget, _ = oracle.cell_budget(inputs, params)
                exact = oracle.is_exact_family(inputs)
                wrong_cells.append(int(np.count_nonzero(got != ref if exact else np.abs(got - ref) > budget)))
                outputs.append(got.tobytes())
            differ = sum(o != outputs[0] for o in outputs[1:])
            lines.append(f"| {label} | {name} | {caught}/{runs} | {int(np.median(wrong_cells))} | {differ}/{runs - 1} |")
            print(lines[-1], flush=True)
    return lines


def through_judge(runs: int) -> list[str]:
    rejected, phases = 0, {}
    for seed in range(1, runs + 1):
        result = judge(HERE / "wrong" / "racy_threads.cpp", reps=2, seed=1000 + seed)
        if not result.get("correct"):
            rejected += 1
            failed = [i for i, row in enumerate(result.get("hidden", [])) if not row["passed"]]
            small = [i for i in failed if i < 6]
            large = [i for i in failed if i >= 6]
            key = f"hidden small {len(small)}/6, large {len(large)}/2" if failed else "timed repetitions only"
            phases[key] = phases.get(key, 0) + 1
        print(f"seed {1000 + seed}: correct={result.get('correct')}", flush=True)
    lines = [f"Judge path (racy_threads.cpp, {runs} evaluations, 2 repetitions each): rejected {rejected}/{runs}."]
    lines += [f"- {count} x {key}" for key, count in sorted(phases.items())]
    return lines


if __name__ == "__main__":
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    table = direct(runs)
    summary = through_judge(runs)
    print("\n".join(table))
    print()
    print("\n".join(summary))
