"""Run one kernel through the harness's own judge path (local-cpu backend).

    PYTHONPATH=. .venv/bin/python tasks/p6-deposit/authoring/run_judge.py KERNEL.cpp [REPS] [SEED]

The plan is the judge's own (`draw_plan`): 6 small and 2 large hidden cases,
the scored timed call (regime 1, clouds) and the four extra workloads
(uniform, dense, sorted, sparse), every one with REPS repetitions. Prints
pass/fail per hidden case and the baseline (starter) and candidate medians.
Authoring tool; never reaches an agent.
"""

import sys
import tempfile
import time
from pathlib import Path

from akolbench.backends import draw_plan, make_backend
from akolbench.taskspec import load_task


def judge(source: Path, reps: int = 2, seed: int = 1) -> dict:
    task = load_task("p6-deposit")
    plan = draw_plan(task, seed, reps)
    for workload in plan.workloads:
        workload["repetitions"] = reps
    backend = make_backend(task, task.tracks["cpu-cpp"], machine=None)
    with tempfile.TemporaryDirectory() as folder:
        return backend.evaluate({"kernel.cpp": Path(source).read_bytes()}, Path(folder) / "call", plan)


def main() -> None:
    source = Path(sys.argv[1])
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    started = time.time()
    result = judge(source, reps, seed)
    print(f"{source.name}: built {result['built']} correct {result.get('correct')} ({time.time() - started:.0f} s)")
    if not result["built"]:
        print(result.get("build_log", "")[:3000])
    for row in result.get("hidden", []):
        if not row["passed"]:
            print("  hidden FAIL", row["sizes"], row["error"])
    for row in result.get("workloads", []):
        print(f"  {row['name']:8s} starter {row['baseline_median_seconds'] * 1e3:7.2f} ms"
              f"  candidate {row['candidate_median_seconds'] * 1e3:7.2f} ms  speedup {row['speedup']:5.2f}  correct {row['correct']}")
    print("  deterministic:", result.get("determinism", {}).get("bitwise_identical"), " flags:", result.get("flags"))


if __name__ == "__main__":
    main()
