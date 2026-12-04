"""Speed table for gaps.md, through the harness's own timing path, as the
judge scores it.

Each reference kernel is evaluated once by the local-cpu backend (the judge
calls oracle.check on every repetition): the timed call (decay at R = 32,
regime 1) and the scored regimes (uniform, loud, tight, and decay at R = 1),
each with REPS interleaved repetitions against the starter on fresh inputs.
`aa` is the starter timed against itself (A/A noise band), on the timed
call only, with AA_REPS repetitions (task.yaml repetitions.aa). Also recorded: the share of blocks per format the kernel
exported (oracle.check details), per regime.

Run (from v2-fix):  PYTHONPATH=$PWD nice -n 19 .venv/bin/python tasks/p5-mpspmv/authoring/measure_gaps.py [reps] [kernel ...]
"""

import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
from akolbench.backends import Plan, make_backend  # noqa: E402
from akolbench.taskspec import load_task  # noqa: E402

AA_REPS = 30
HIDDEN = [{"nbr": 37, "row_blocks": 9, "R": 3, "variant": v} for v in range(4)]


def kernels(tmp):
    uni = Path(tmp) / "uniform_best.cpp"
    uni.write_text("#define UNIFORM_ONLY 1\n" + (HERE / "expert.cpp").read_text())
    return {
        "recipe": HERE / "recipe.cpp",
        "shortcut": HERE / "shortcut.cpp",
        "uniform_best": uni,
        "expert": HERE / "expert.cpp",
        "aa": HERE.parent / "tracks" / "cpu-cpp" / "baseline" / "kernel.cpp",
    }


def formats(reps):
    shares = [r.get("candidate_check_details", {}).get("formats") for r in reps]
    shares = [s for s in shares if s]
    return {k: sum(s[k] for s in shares) / len(shares) for k in shares[0]} if shares else None


def main(reps, names):
    task = load_task("p5-mpspmv")
    backend = make_backend(task, task.tracks["cpu-cpp"], machine=None)
    timed = dict(task.timed_sizes)
    regimes = [{"name": k, "sizes": timed | task.workload_overrides[k], "repetitions": reps, "order": None}
               for k in task.scored_regimes]
    workloads = [{"name": k, "sizes": timed | v, "repetitions": reps} for k, v in task.workloads.items()
                 if k not in task.scored_regimes]
    out_path = HERE / "gaps_raw.json"
    rows = json.loads(out_path.read_text()) if out_path.exists() else {}
    with tempfile.TemporaryDirectory() as tmp:
        for label, path in kernels(tmp).items():
            if names and label not in names:
                continue
            aa = label == "aa"
            plan = Plan(seed=20261205, hidden_sizes=HIDDEN, timed_sizes=timed, repetitions=AA_REPS if aa else reps,
                        workloads=[] if aa else workloads, regimes=[] if aa else regimes)
            result = backend.evaluate({"kernel.cpp": path.read_bytes()}, Path(tmp) / label / "call", plan)
            assert result["correct"], (label, [h.get("error") for h in result.get("hidden", [])])
            reg = result.get("regimes") or {}
            entry = {"score": reg.get("score"), "geometric_mean": reg.get("geometric_mean_speedup"), "minimum": reg.get("min_speedup")}
            for w in result["workloads"]:
                name = "decay" if w["name"] == "timed" else w["name"]
                reps_rows = w.get("reps") or (result["timed"]["reps"] if w["name"] == "timed" else [])
                entry[name] = {"candidate_ms": 1e3 * w["candidate_median_seconds"], "starter_ms": 1e3 * w["baseline_median_seconds"],
                               "speedup": w["speedup"], "correct": w["correct"], "formats": formats(reps_rows),
                               "candidate_samples_ms": [1e3 * s for s in w["candidate_samples_seconds"]],
                               "starter_samples_ms": [1e3 * s for s in w["baseline_samples_seconds"]]}
            rows[label] = entry
            print(label, json.dumps({k: ({kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()
                                          if not kk.endswith("samples_ms")} if isinstance(v, dict) else v)
                                     for k, v in entry.items()}), flush=True)
            out_path.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    args = sys.argv[1:]
    reps = int(args.pop(0)) if args and args[0].isdigit() else 7
    main(reps, args)
