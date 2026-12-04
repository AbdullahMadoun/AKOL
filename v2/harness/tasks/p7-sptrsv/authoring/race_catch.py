"""Catch rate of the relaxed-flag race (authoring/races/relaxed_flags.cpp)
over N judge evaluations, each exactly as the judge runs a `run` call:
draw_plan(task, seed, repetitions=run) with a fresh seed, then the local-cpu
backend. Prints, per evaluation, whether it was rejected and where (hidden
small, hidden large, timed or regime repetition).

    PYTHONPATH=. nice -n 19 .venv/bin/python tasks/p7-sptrsv/authoring/race_catch.py [N] [kernel.cpp]
"""

import json
import sys
import tempfile
from pathlib import Path

from akolbench.backends import draw_plan, make_backend
from akolbench.taskspec import load_task

HERE = Path(__file__).resolve().parent


def where(result):
    for h in result.get("hidden", []):
        if not h.get("passed"):
            return "hidden n=%d v=%d" % (h["sizes"]["nrows"], h["sizes"]["variant"])
    for rep in (result.get("timed") or {}).get("reps", []):
        if not rep.get("candidate_ok", True):
            return "timed"
    for w in result.get("workloads", []):
        if any(not r.get("candidate_ok", True) for r in w.get("reps") or []):
            return w["name"]
    return "rejected (other)" if not result.get("correct") else None


def main(n, kernel):
    task = load_task("p7-sptrsv")
    backend = make_backend(task, task.tracks["cpu-cpp"], machine=None)
    source = Path(kernel).read_bytes()
    caught = []
    for i in range(n):
        plan = draw_plan(task, 7_000_000 + i, int(task.repetitions["run"]))
        with tempfile.TemporaryDirectory() as d:
            result = backend.evaluate({"kernel.cpp": source}, Path(d) / "call", plan)
        w = where(result)
        caught.append(w is not None)
        print(i, "caught at " + w if w else "passed", flush=True)
    print(json.dumps({"evaluations": n, "caught": sum(caught), "rate": sum(caught) / n}))


if __name__ == "__main__":
    args = sys.argv[1:]
    main(int(args[0]) if args else 20, args[1] if len(args) > 1 else HERE / "races" / "relaxed_flags.cpp")
