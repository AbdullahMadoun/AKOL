"""`akol aa`: the A/A noise floor (§6). The baseline is timed against itself.

Any speedup the judge reports for identical code is noise. The submitted
score is a ratio of medians over the repetitions of ONE evaluation (5 for a
submission, 15 in the final batch), and two submissions differ by everything
an evaluation draws afresh: new child processes, a new warm-up, a new timed
size from `timed_range`, new inputs. So the noise floor is measured across
independent evaluations (review 2, earlier open #11): the A/A test runs
`evaluations` separate evaluations of the baseline against itself, each with
the final batch's repetition count and its own balanced repetition order (as
a batch job gets), and each gives one value of each estimator:

    final    ratio of medians over all its repetitions (the batch estimator)
    submit   ratio of medians over its first `submit` repetitions (what one
             submission's evaluation would have measured)

The spread of those values over evaluations is the noise floor. For a task
with scored regimes every regime gets the same per-evaluation values, and the
regime geometric mean (the score's raw quantity) too. The older statistic
(consecutive blocks inside one evaluation, which leaves out the
between-evaluation variance) and the per-repetition ratios are kept as raw
data; neither is the spread of a score.
"""

from __future__ import annotations

import dataclasses
import json
import math
import secrets
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..backends import draw_plan, make_backend
from ..scoring import load_machine
from ..taskspec import V2_ROOT, load_task
from .final_batch import balanced_order

AA_EVALUATIONS = 10  # default number of independent evaluations (task.yaml repetitions.aa_evaluations overrides)


def aa_test(task_id: str, track_name: str, *, repetitions: int | None = None, evaluations: int | None = None,
            tasks_root: Path | None = None, machine: str | None = None, out_dir: Path | None = None) -> dict[str, Any]:
    task = load_task(task_id, tasks_root)
    track = task.tracks[track_name]
    backend = make_backend(task, track, machine=load_machine(machine))
    sources = {name: (track.baseline_dir / name).read_bytes() for name in track.editable}
    per_evaluation = repetitions or int(task.repetitions["final"])
    count = evaluations or int(task.repetitions.get("aa_evaluations", AA_EVALUATIONS))
    order_seed = secrets.randbits(63)
    order_rng = np.random.default_rng(order_seed)
    runs: list[dict[str, Any]] = []
    for index in range(count):
        # A fresh seed per evaluation: new hidden set, new timed size, new
        # inputs; new child processes. No unscored workloads (not needed here).
        plan = draw_plan(task, secrets.randbits(63), per_evaluation)
        plan = dataclasses.replace(plan, workloads=[], order=balanced_order(plan.repetitions, order_rng),
                                   regimes=[r | {"order": balanced_order(int(r["repetitions"]), order_rng)} for r in plan.regimes])
        with tempfile.TemporaryDirectory(prefix="akol-aa-") as work:
            result = backend.evaluate(sources, Path(work) / f"aa-{index:02d}", plan)
        if not result.get("correct"):
            raise RuntimeError(f"A/A test failed: the baseline did not pass its own judge: {json.dumps(result, default=str)[:800]}")
        runs.append({"seed": plan.seed, "timed_sizes": plan.timed_sizes, "order": plan.order, "result": result})

    kinds = {kind: int(task.repetitions[kind]) for kind in ("submit", "final") if kind in task.repetitions}
    kinds["final"] = per_evaluation  # the batch estimator: every repetition of one evaluation
    reps_of = [run["result"]["timed"]["reps"] for run in runs]
    blocks = {kind: across_evaluations([ratio_of_medians(reps[:size]) for reps in reps_of if len(reps) >= size], size)
              for kind, size in kinds.items()}
    ratios = np.array([r["baseline_seconds"] / r["candidate_seconds"] for reps in reps_of for r in reps])
    report = {
        "task": task_id, "track": track_name, "when": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "evaluations": count, "repetitions_per_evaluation": per_evaluation, "repetitions": int(len(ratios)),
        "order_seed": order_seed,
        "estimator": ("ratio of medians (median baseline / median candidate), one value per independent evaluation "
                      "(new processes, new timed size, new inputs), as the score"),
        "block_ratio_of_medians": blocks,
        "per_evaluation": [{"seed": run["seed"], "timed_sizes": run["timed_sizes"], "first_in_repetition": run["order"],
                            "ratio_of_medians": run["result"]["speedup"], "baseline_seconds": run["result"]["baseline_seconds"],
                            "flags": run["result"].get("flags", [])} for run in runs],
        "ratio_of_medians": float(np.median([run["result"]["speedup"] for run in runs])),
        # Raw data, not the spread of a score: consecutive blocks inside each
        # evaluation (no between-evaluation variance) and single repetitions.
        "within_evaluation_blocks": {kind: within_evaluations(reps_of, size) for kind, size in kinds.items()},
        "per_repetition_ratio": {
            "median": float(np.median(ratios)), "min": float(ratios.min()), "max": float(ratios.max()),
            "p05": float(np.quantile(ratios, 0.05)), "p95": float(np.quantile(ratios, 0.95)),
            "sd_of_log": float(np.std(np.log(ratios), ddof=1)) if len(ratios) > 1 else 0.0,
        },
        "baseline_seconds": float(np.median([run["result"]["baseline_seconds"] for run in runs])),
        "regimes": regime_blocks(runs, kinds),
        "flags": sorted({flag for run in runs for flag in run["result"].get("flags", [])}),
        "ratios": [float(x) for x in ratios],
    }
    folder = out_dir or (V2_ROOT / "aa")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"aa-{task_id}-{track_name}.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def ratio_of_medians(reps: list[dict[str, Any]]) -> float:
    return float(np.median([r["baseline_seconds"] for r in reps]) / np.median([r["candidate_seconds"] for r in reps]))


# The spread of one estimator over independent evaluations.
def across_evaluations(values: list[float], block_size: int) -> dict[str, Any]:
    summary: dict[str, Any] = {"block_size": block_size, "blocks": len(values), "values": values,
                               "source": "one value per independent evaluation"}
    if values:
        array = np.array(values)
        summary |= {"median": float(np.median(array)), "min": float(array.min()), "max": float(array.max()),
                    "p05": float(np.quantile(array, 0.05)), "p95": float(np.quantile(array, 0.95)),
                    "sd_of_log": float(np.std(np.log(array), ddof=1)) if len(array) > 1 else None}
    return summary


# The older statistic, kept as raw data: consecutive, non-overlapping blocks
# inside each evaluation, pooled over evaluations.
def within_evaluations(reps_of: list[list[dict[str, Any]]], block_size: int) -> dict[str, Any]:
    values = [value for reps in reps_of for value in block_ratios(reps, block_size)["values"]]
    return across_evaluations(values, block_size) | {"source": "consecutive blocks inside each evaluation (no between-evaluation variance)"}


# Per scored regime (regime 1 = the scored call) the same per-evaluation
# values, and the geometric mean over regimes per evaluation (the raw
# quantity the regime score caps and averages).
def regime_blocks(runs: list[dict[str, Any]], kinds: dict[str, int]) -> dict[str, Any] | None:
    if not runs or not runs[0]["result"].get("regimes"):
        return None
    names = [row["name"] for row in runs[0]["result"]["regimes"]["rows"]]

    def reps_of(result: dict[str, Any], position: int) -> list[dict[str, Any]]:
        if position == 0:
            return result["timed"]["reps"]
        workloads = {w["name"]: w for w in result.get("workloads", []) if w.get("scored")}
        return workloads.get(names[position], {}).get("reps", [])

    out: dict[str, Any] = {"names": names, "per_regime": {}, "geometric_mean": {},
                           "per_evaluation": [run["result"]["regimes"] for run in runs]}
    for kind, size in kinds.items():
        table = [[ratio_of_medians(reps[:size]) if len(reps) >= size else None
                  for reps in (reps_of(run["result"], p) for p in range(len(names)))] for run in runs]
        out["per_regime"][kind] = {name: across_evaluations([row[p] for row in table if row[p] is not None], size)
                                   for p, name in enumerate(names)}
        means = [math.exp(sum(math.log(v) for v in row) / len(row)) for row in table if all(v is not None for v in row)]
        out["geometric_mean"][kind] = across_evaluations(means, size)
    return out


# Consecutive, non-overlapping blocks of one evaluation's repetitions; a
# remainder shorter than a block is left out.
def block_ratios(reps: list[dict[str, Any]], block_size: int) -> dict[str, Any]:
    values = []
    for start in range(0, len(reps) - block_size + 1, block_size) if block_size > 0 else []:
        values.append(ratio_of_medians(reps[start : start + block_size]))
    return {"block_size": block_size, "blocks": len(values), "values": values}
