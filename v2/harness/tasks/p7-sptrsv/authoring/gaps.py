"""Speed table for P7 through the harness's own timing path (local-cpu
backend), as the judge scores it: every reference kernel is evaluated as a
candidate against the starter (the task's baseline) on the timed call (wide
at R = 32 chained solves, regime 1) and the scored regimes (hubs, mesh,
chain, wide_r1; task.yaml), each with REPS interleaved repetitions on fresh
inputs (a new dependency structure every repetition), every repetition
checked.

    PYTHONPATH=. nice -n 19 .venv/bin/python tasks/p7-sptrsv/authoring/gaps.py [reps] [kernel ...]

Writes authoring/gaps_raw.json (medians, samples, correctness per kernel and
regime). A kernel that fails a hidden case is not timed; the iteration
shortcuts (Jacobi, Neumann) are therefore timed with shallow hidden cases
only (wide), and a regime where they are wrong shows as wrong. One kernel
failing a regime stops its later regimes (the harness's rule), so wrong
shortcuts are timed one regime at a time.

Review 2 additions:
  serial_branchfree  the expert with SERIAL_ONLY: one thread, branch-free
                     fixed-length row loop (the serial micro-optimisation);
  parallel_plain     the expert with PLAIN_ROWS: its parallel schedule with
                     the starter's plain row loop (the scheduling part);
  aa                 the starter against itself on the timed call only, with
                     AA_REPS repetitions (task.yaml repetitions.aa): the noise
                     band of a speedup.
Review 3 addition:
  aa_r1              the same on the wide_r1 regime (one solve per call, the
                     shortest calls, so the widest noise band).
Round 5 additions (mirrored coupling, card.md "Review response round 4"):
  screening_sync_free  the screening agent's kernel adapted to the mirrored
                       coupling (screening/sync_free_adapted.cpp: one lane,
                       no step pipeline);
  lane_pipelined       its original lane-batched, step-pipelined kernel
                       (wrong/lane_pipelined.cpp): must now be rejected.
"""

import json
import sys
import tempfile
from pathlib import Path

from akolbench.backends import Plan, make_backend
from akolbench.taskspec import load_task

HERE = Path(__file__).resolve().parent
KERNELS = {"recipe": HERE / "recipe.cpp", "expert": HERE / "expert.cpp",
           "block_jacobi": HERE / "shortcuts" / "block_jacobi.cpp",
           "jacobi": HERE / "shortcuts" / "jacobi.cpp", "neumann": HERE / "shortcuts" / "neumann.cpp"}
KERNELS |= {"serial_branchfree": (HERE / "expert.cpp", "#define SERIAL_ONLY 1\n"),
            "parallel_plain": (HERE / "expert.cpp", "#define PLAIN_ROWS 1\n"),
            "aa": HERE.parent / "tracks" / "cpu-cpp" / "baseline" / "kernel.cpp",
            "aa_r1": HERE.parent / "tracks" / "cpu-cpp" / "baseline" / "kernel.cpp",
            "screening_sync_free": HERE / "screening" / "sync_free_adapted.cpp",
            "lane_pipelined": HERE / "wrong" / "lane_pipelined.cpp"}
ITERATIVE = {"jacobi", "neumann"}
AA_REPS = 30
HIDDEN = ([{"nrows": n, "variant": v, "R": 1 + v % 4} for v in range(8) for n in (9, 333)]
          + [{"nrows": 30001, "variant": v, "R": 2} for v in (8, 9)])
SHALLOW = [{"nrows": 333, "variant": 1, "R": 2}, {"nrows": 5001, "variant": 1, "R": 2}]
SEED = 4242


def source(entry):
    path, defines = entry if isinstance(entry, tuple) else (entry, "")
    return defines.encode() + path.read_bytes()


def evaluate(backend, task, entry, hidden, timed, regimes, reps):
    plan = Plan(seed=SEED, hidden_sizes=hidden, timed_sizes=timed, repetitions=reps, regimes=regimes)
    with tempfile.TemporaryDirectory() as d:
        return backend.evaluate({"kernel.cpp": source(entry)}, Path(d) / "call", plan)


def rows_of(result):
    out = {}
    for w in result.get("workloads", []):
        name = "wide" if w["name"] == "timed" else w["name"]
        reps = w.get("reps") or (result["timed"]["reps"] if w["name"] == "timed" else [])
        out[name] = {
            "starter_ms": 1e3 * w["baseline_median_seconds"] if w.get("baseline_median_seconds") else None,
            "candidate_ms": 1e3 * w["candidate_median_seconds"] if w.get("candidate_median_seconds") else None,
            "speedup": w.get("speedup"),
            "correct": bool(reps) and all(x.get("candidate_ok") for x in reps),
            "starter_samples_ms": [1e3 * s for s in w.get("baseline_samples_seconds", [])],
            "candidate_samples_ms": [1e3 * s for s in w.get("candidate_samples_seconds", [])],
            "error": w.get("error"),
        }
    return out


def main(reps, names):
    task = load_task("p7-sptrsv")
    backend = make_backend(task, task.tracks["cpu-cpp"], machine=None)
    timed = dict(task.timed_sizes)
    regimes = [{"name": k, "sizes": timed | task.workload_overrides[k], "repetitions": reps, "order": None}
               for k in task.scored_regimes]
    path_out = HERE / "gaps_raw.json"
    out = json.loads(path_out.read_text()) if path_out.exists() else {}
    for name in names:
        path = KERNELS[name]
        if name in ITERATIVE:
            rows = {}
            for regime in ["wide"] + task.scored_regimes:
                sizes = timed if regime == "wide" else timed | task.workload_overrides[regime]
                r = evaluate(backend, task, path, SHALLOW, sizes, [], reps)
                rows[regime] = rows_of(r).get("wide", {"error": "not timed"})
            result = {"regimes": rows, "score": None}
        elif name in ("aa", "aa_r1"):
            sizes = timed if name == "aa" else timed | task.workload_overrides["wide_r1"]
            r = evaluate(backend, task, path, HIDDEN, sizes, [], AA_REPS)
            result = {"regimes": rows_of(r), "score": None, "correct": r.get("correct")}
        else:
            r = evaluate(backend, task, path, HIDDEN, timed, regimes, reps)
            reg = r.get("regimes") or {}
            result = {"hidden_correct": all(h["passed"] for h in r.get("hidden", [])), "regimes": rows_of(r),
                      "score": reg.get("score"), "geometric_mean": reg.get("geometric_mean_speedup"),
                      "minimum": reg.get("min_speedup"), "correct": r.get("correct")}
        out[name] = result
        print(name, json.dumps({k: {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()
                                    if not kk.endswith("samples_ms")} for k, v in result["regimes"].items()}),
              "score", result.get("score"), flush=True)
        path_out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    args = sys.argv[1:]
    reps = int(args.pop(0)) if args and args[0].isdigit() else 7
    main(reps, args or list(KERNELS))
