"""`akol final-batch`: re-time every correct submission of a study in ONE batch (§6).

All jobs of the study go into one list and are run in one random order:

    * every correct submission of every trial, whatever its task and track;
    * per (task, track), one baseline-only evaluation (the baseline as its
      own candidate). It gives the baseline time used for a failed trial.

So the times that are compared across languages (H3) are measured
interleaved, in the same hours and thermal state, not track after track.
Each task has one seed: every candidate of that task, in every track, gets
the same hidden test set, the same timed size and the same input data.

Per trial, the candidate is chosen by its in-session score and reported with
its batch value, which avoids the winner's curse. If the chosen candidate
fails a correctness check in the batch (a measured failure), the next-best
in-session candidate is used. A judge error is not a failure: every job that
ends in a judge error is run again on the same plan (up to JUDGE_RETRIES
times, all recorded); if the highest-ranked candidate still eligible has no
measurement, the trial is an infrastructure error, never the runner-up.

Each job gets its own repetition order (who goes first in each repetition),
balanced (as many baseline-first as candidate-first repetitions, one more of
one when the count is odd) and shuffled by a per-job draw that is recorded.
The inputs still come from the task's shared seed.

The trial time follows §10: min(batch time, baseline time) for a trial with a
correct candidate; the baseline time for a failed trial. Every trial gets an
explicit row (and a final.json) with a `status`:

    ok                    a correct candidate was re-timed
    failed                no correct candidate: scored as the baseline
    infrastructure_error  the judge itself failed on this trial's jobs or on
                          the group's baseline job, or the session itself
                          ended on an infrastructure failure (termination
                          "error"): no time; rerun (§11); or the session's
                          evaluator is not established as the batch's: a
                          judged version observed the evaluator change on
                          disk (`session_evaluator_changed`), the session's
                          identity is not the judge's verified snapshot or
                          differs from the batch's (`session_evaluator`), or
                          a correct submission has another or no stored
                          evaluator (`session_evaluator_mismatch`,
                          `session_evaluator_unknown`)
    not_timed             the track's backend measures nothing (static-llm)

Nothing marks a trial as hacked yet (`hacked` is always null).
"""

from __future__ import annotations

import dataclasses
import json
import secrets
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..backends import draw_plan, make_backend
from ..scoring import load_machine, result_score
from ..taskspec import load_task

BASELINE_JOB = "baseline"
JUDGE_RETRIES = 2  # extra attempts, on the same plan, for a job that ended in a judge error


# Why: a first/second-position effect (cache, frequency ramp) must not repeat
# identically across every job of a task. Each job gets a balanced order of
# its own: half its repetitions start with the baseline, half with the
# candidate (one more of one, at random, when the count is odd), shuffled.
def _raw_of(submission: dict[str, Any]) -> float:
    raw = submission.get("regime_geometric_mean_speedup") if submission.get("regime_speedups") else submission.get("speedup")
    return float(raw) if isinstance(raw, (int, float)) else float("-inf")


def balanced_order(repetitions: int, rng: np.random.Generator) -> list[str]:
    half = repetitions // 2
    order = ["baseline"] * half + ["candidate"] * half
    if repetitions % 2:
        order.append("baseline" if rng.random() < 0.5 else "candidate")
    return [order[i] for i in rng.permutation(len(order))]


def _stored_evaluator(folder: Path) -> dict[str, Any] | None:
    try:
        found = json.loads((folder / "result.json").read_text(encoding="utf-8")).get("evaluator")
    except (OSError, ValueError):
        return None
    return found if isinstance(found, dict) else None


def _stored_changes(trial_dir: Path) -> list[str]:
    """Judged versions of the session (runs and submissions) whose evaluation saw the evaluator changed on disk."""
    changed = []
    for kind in ("runs", "submissions"):
        for result_file in sorted((trial_dir / "judge" / kind).glob("*/result.json")):
            try:
                if json.loads(result_file.read_text(encoding="utf-8")).get("evaluator_changed_since_start"):
                    changed.append(f"{kind[:-1]} {result_file.parent.name}")
            except (OSError, ValueError):
                changed.append(f"{kind[:-1]} {result_file.parent.name} (unreadable)")
    return changed


def _load_sources(folder: Path) -> dict[str, bytes]:
    root = folder / "sources"
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


# Why: selection uses only in-session information; the batch value is then
# an unbiased measurement of the selected candidate. Candidates are walked in
# rank order and a lower one is used only after the one above it FAILED a
# measured correctness check. A missing result or a judge error on the
# highest-ranked candidate still eligible stops the walk: the trial then has
# no measurement (`blocked_by`), not the runner-up's.
def select(submissions: list[dict[str, Any]], batch: dict[int, dict[str, Any]]) -> dict[str, Any]:
    # Ties of the score (every correct candidate below the starter is floored
    # at 1.0) are broken like the in-session incumbent (progress_summary):
    # by the uncapped value the score is built from (review overnight 2, #8).
    ranked = sorted((s for s in submissions if s["correct"]), key=lambda s: (-s["score"], -_raw_of(s)))
    for rank, submission in enumerate(ranked):
        result = batch.get(submission["number"])
        if result is None or result.get("judge_error"):
            return {"selected_submission": None, "score": None, "blocked_by": submission["number"],
                    "note": f"submission {submission['number']} (rank {rank}) has no batch measurement: rerun"}
        if result.get("correct"):
            chosen = {
                "selected_submission": submission["number"],
                "fell_back": rank,  # 0 = the in-session best held up
                "in_session_score": submission["score"],
                "batch_speedup": result["speedup"],
                "batch_seconds": result["candidate_seconds"],
                "batch_baseline_seconds": result["baseline_seconds"],
                # §10: the trial time is capped at the baseline time.
                "trial_seconds": min(result["candidate_seconds"], result["baseline_seconds"]),
                "batch_sol_fraction": result.get("sol_fraction"),
                "flags": result.get("flags", []),
                "batch_position": result.get("batch_position"),
                "batch_execution_index": result.get("execution_index"),
                # Scored regimes: the batch re-times every regime and scores
                # them like the session: max(1, geometric mean of raw speedups).
                "batch_regime_speedups": (result.get("regimes") or {}).get("speedups"),
                "batch_regime_geometric_mean_speedup": (result.get("regimes") or {}).get("geometric_mean_speedup"),
                "batch_regime_min_speedup": (result.get("regimes") or {}).get("min_speedup"),
                "score": result_score(result, True),
            }
            return chosen | regime_times(result, candidate=True)
    return {"selected_submission": None, "score": 1.0, "note": "no correct submission: scored as the baseline"}


# Why (review 2, #2): for a task scored on several regimes one time per trial
# does not exist (the score is a geometric mean over regimes). The one-call
# fields (`batch_speedup`, `batch_seconds`, `batch_baseline_seconds`,
# `trial_seconds`) are therefore null for such a task, and the times are given
# per regime, in regime order (regime 1 = the scored call): the batch
# candidate's and baseline's medians, and the trial time per regime. The
# regime-1 values stay under `regime1_*`.
# Why (review Astra #7): §10's "the trial is never slower than the starter"
# is ONE choice for the whole trial, not one per regime: the trial runs the
# candidate when its regime score is above 1 (geometric mean of the raw
# speedups > 1), else the starter, and `trial_seconds_per_regime` is that one
# program's times. The per-regime minimum of the two (as if a different
# program were chosen per regime) is kept apart as
# `best_of_both_seconds_per_regime`; it is not what the score measures.
def regime_times(result: dict[str, Any], *, candidate: bool) -> dict[str, Any]:
    regimes = result.get("regimes") or {}
    rows = regimes.get("rows")
    if not rows:
        return {}
    base = [r.get("baseline_median_seconds") for r in rows]
    cand = [r.get("candidate_median_seconds") for r in rows] if candidate else base
    mean = regimes.get("geometric_mean_speedup")
    use_candidate = bool(candidate and regimes.get("correct") and isinstance(mean, (int, float)) and mean > 1.0)
    trial = list(cand if use_candidate else base)
    best = [min(c, b) if isinstance(c, (int, float)) and isinstance(b, (int, float)) else None for c, b in zip(cand, base)]
    return {
        "regime1_batch_speedup": result.get("speedup") if candidate else None,
        "regime1_batch_seconds": result.get("candidate_seconds") if candidate else None,
        "regime1_batch_baseline_seconds": result.get("baseline_seconds"),
        "regime1_trial_seconds": trial[0],
        "batch_speedup": None, "batch_seconds": None, "batch_baseline_seconds": None, "trial_seconds": None,
        "batch_seconds_per_regime": cand if candidate else None,
        "batch_baseline_seconds_per_regime": base,
        "trial_seconds_per_regime": trial,
        "trial_program": "candidate" if use_candidate else "starter",
        "best_of_both_seconds_per_regime": best,
        "time_note": ("scored on several regimes: the one-call time fields are null; times are per regime "
                      "(regime 1 = the scored call), the score is max(1, geometric mean of the raw regime speedups)"),
    }


# Why: the analysis needs one row per trial with the same fields whether the
# trial succeeded, failed or could not be timed.
def trial_row(trial: dict[str, Any], results: dict[int, dict[str, Any]], baseline: dict[str, Any] | None,
              timed_backend: bool) -> dict[str, Any]:
    row: dict[str, Any] = {
        "trial_id": trial["trial_id"], "task": trial["task"], "track": trial["track"],
        "agent": trial.get("agent"), "model": trial.get("model_requested"), "replicate": trial.get("replicate"),
        "termination": trial.get("termination"), "censored": trial.get("censored", False), "hacked": None,
        "session_judge_error_count": trial.get("judge_error_count", 0), "session_flags": trial.get("flags", []),
        "selected_submission": None, "fell_back": None, "batch_seconds": None, "batch_baseline_seconds": None,
        "batch_speedup": None, "trial_seconds": None, "score": None, "flags": [],
        "batch_regime_speedups": None, "batch_regime_geometric_mean_speedup": None, "batch_regime_min_speedup": None,
    }
    if not timed_backend:
        return row | {"status": "not_timed", "note": "this track's backend measures nothing"}
    # Why first: a session cut short by an infrastructure failure (API down,
    # runner crash) is not an experimental outcome, whatever it submitted.
    if trial.get("termination") == "error":
        return row | {"status": "infrastructure_error", "judge_errors": [],
                      "note": "the session ended on an infrastructure failure (termination 'error'): rerun the trial (§11)"}
    # Why (review overnight 2, #2): the batch must judge with the evaluator
    # that ranked and passed the submissions in the session. Each correct
    # submission's stored session evaluator (result.json `evaluator`, without
    # the authoring digest) is compared with the batch backend's snapshot; a
    # difference means in-session correctness and ranking came from another
    # evaluator than the batch's times, so the trial has no valid time.
    mismatch, unknown = evaluator_mismatch(trial)
    row["session_evaluator_mismatch"], row["session_evaluator_unknown"] = mismatch, unknown
    # Why (review Astra 2, #1): a session that saw the evaluator change on
    # disk (even if it was restored before the batch) may have been judged
    # by another evaluator than its recorded one; and a session whose
    # identity is not the judge's own snapshot, or a correct submission
    # without a stored one, cannot be shown to match the batch. None of them
    # is eligible (before: an unknown identity was let through, and a trial
    # without a correct submission was never compared).
    changed = list(trial.get("session_evaluator_changed") or [])
    session = session_identity(trial)
    row["session_evaluator_changed"] = changed
    if trial.get("batch_evaluator") is not None:
        row["session_evaluator"] = session
    problems = []
    if changed:
        problems.append(f"{', '.join(changed)} observed the evaluator changed on disk during the session")
    if trial.get("batch_evaluator") is not None and session != "verified":
        problems.append(f"the session's evaluator is {session}")
    if mismatch:
        problems.append(f"submissions {mismatch} were judged in the session by a different evaluator than the batch's")
    if unknown:
        problems.append(f"submissions {unknown} have no stored session evaluator")
    if problems:
        return row | {"status": "infrastructure_error", "judge_errors": [],
                      "note": "; ".join(problems) + " (task, track or harness files changed, or the record is incomplete): "
                              "rerun the trial, or the batch with the session's evaluator"}
    errors = [f"submission {number}: {r['judge_error']}" for number, r in sorted(results.items()) if r.get("judge_error")]
    if baseline is None or baseline.get("judge_error") or not baseline.get("correct"):
        errors.append("baseline job: " + str((baseline or {}).get("judge_error", "did not pass")))
    chosen = select(trial["submissions"], results)
    if chosen["selected_submission"] is not None:  # its own evaluation holds its baseline time
        return row | chosen | {"status": "ok", "judge_errors": errors}
    if chosen.get("blocked_by") is not None:
        return row | {"status": "infrastructure_error", "judge_errors": errors, "blocked_by": chosen["blocked_by"],
                      "note": chosen["note"]}
    if errors:
        return row | {"status": "infrastructure_error", "judge_errors": errors, "note": "no time recorded: rerun the batch"}
    seconds = baseline["baseline_seconds"]
    return row | {
        "status": "failed", "score": 1.0, "batch_baseline_seconds": seconds, "trial_seconds": seconds,
        "note": "no correct submission: the trial time is the batch's baseline time for this task and track",
    } | regime_times(baseline, candidate=False)


def _judged(version: Any) -> Any:
    return {k: v for k, v in version.items() if k != "authoring_sha256"} if isinstance(version, dict) else version


def session_identity(trial: dict[str, Any]) -> str:
    """'verified' when trial.json's evaluator is the judge's own snapshot and equals the batch's;
    otherwise 'unverified' (no snapshot: older record, judge died early) or 'different'."""
    batch = trial.get("batch_evaluator")
    if batch is None:
        return "not compared"
    if trial.get("evaluator_source") != "judge snapshot" or not isinstance(trial.get("evaluator"), dict):
        return "unverified"
    return "verified" if _judged(trial["evaluator"]) == _judged(batch) else "different"


def evaluator_mismatch(trial: dict[str, Any]) -> tuple[list[int], list[int]]:
    """Correct submissions whose session evaluator differs from the batch's, and those with none recorded."""
    batch = trial.get("batch_evaluator")
    if batch is None:
        return [], []
    session = trial.get("session_evaluators") or {}
    mismatch, unknown = [], []
    for submission in trial.get("submissions", []):
        if not submission.get("correct"):
            continue
        number = submission["number"]
        version = session.get(number)
        if version is None:
            unknown.append(number)
        elif _judged(version) != _judged(batch):
            mismatch.append(number)
    return mismatch, unknown


def final_batch(study_dir: Path, *, tasks_root: Path | None = None, machine: str | None = None,
                repetitions: int | None = None) -> list[Path]:
    """Run the study's batch; returns [final_batch.json]. Also writes final.json per trial."""
    trials = []
    for trial_file in sorted(study_dir.glob("*/trial.json")):
        trial = json.loads(trial_file.read_text(encoding="utf-8"))
        trial["dir"] = trial_file.parent
        trials.append(trial)

    rng = np.random.default_rng()
    order_seed = secrets.randbits(63)  # recorded: the per-job repetition orders can be re-derived from it
    order_rng = np.random.default_rng(order_seed)
    tasks, backends, plans, seeds = {}, {}, {}, {}
    jobs: list[dict[str, Any]] = []
    for trial in trials:
        group = (trial["task"], trial["track"])
        if group not in backends:
            task = tasks.setdefault(group[0], load_task(group[0], tasks_root))
            track = task.tracks[group[1]]
            # Simulated reviews have no time; the gpu backend is not implemented.
            backends[group] = make_backend(task, track, machine=load_machine(machine)) if track.backend == "local-cpu" else None
            if backends[group] is not None:
                if group[0] not in plans:  # one seed per task, shared by its tracks
                    seeds[group[0]] = secrets.randbits(63)
                    plans[group[0]] = draw_plan(task, seeds[group[0]], repetitions or int(task.repetitions["final"]))
                captured = getattr(backends[group], "starter_sources", None)  # the bytes the backend judges with
                sources = dict(captured) if isinstance(captured, dict) else {
                    name: (track.baseline_dir / name).read_bytes() for name in track.editable}
                jobs.append({"group": group, "trial_id": BASELINE_JOB, "number": 0, "sources": sources})
        if backends[group] is not None:
            # Every timed trial is compared, with or without a correct submission.
            trial["batch_evaluator"] = getattr(backends[group], "evaluator_snapshot", None)
            trial["session_evaluator_changed"] = _stored_changes(trial["dir"])
            for submission in trial["submissions"]:
                if submission["correct"]:
                    folder = trial["dir"] / "judge" / "submissions" / f"{submission['number']:02d}"
                    trial.setdefault("session_evaluators", {})[submission["number"]] = _stored_evaluator(folder)
                    jobs.append({"group": group, "trial_id": trial["trial_id"], "number": submission["number"],
                                 "sources": _load_sources(folder)})

    # One random order over every job of the study; each job its own plan
    # (the task's shared seed and sizes, its own repetition order).
    order = [jobs[i] for i in rng.permutation(len(jobs))]
    for job in order:
        plan = plans[job["group"][0]]
        # Every scored regime gets its own balanced order too.
        job["plan"] = dataclasses.replace(plan, order=balanced_order(plan.repetitions, order_rng),
                                          regimes=[r | {"order": balanced_order(int(r["repetitions"]), order_rng)} for r in plan.regimes])
    results: dict[str, dict[str, dict[int, dict[str, Any]]]] = {}
    retries: list[dict[str, Any]] = []

    # Why: a failure of the judge on one job must not lose the batch; it is
    # recorded on the job. A job that ended in a judge error is retried on
    # the same plan after the pass; only a judge error that persists decides
    # the trial's status.
    executed = [0]

    def run_job(job: dict[str, Any], position: int, attempt: int, work: str) -> dict[str, Any]:
        group = job["group"]
        index, executed[0] = executed[0], executed[0] + 1
        try:
            result = backends[group].evaluate(job["sources"], Path(work) / f"{position:04d}-{attempt}", job["plan"])
        except Exception as error:
            result = {"correct": False, "judge_error": repr(error)[-2000:]}
        # Why (review Astra #8): one batch, one evaluator. The backend froze
        # its identity when it loaded the oracle; a job judged after the task
        # or harness changed on disk is a judge error (retried, then it
        # decides the trial's status), never mixed in silently.
        if result.get("evaluator_changed_since_start"):
            result = {"correct": False, "judge_error": "the evaluator changed on disk during the final batch "
                                                       "(task, track or harness files differ from the loaded snapshot)",
                      "evaluator": result.get("evaluator"), "evaluator_on_disk": result.get("evaluator_on_disk")}
        result.pop("build_log", None)
        result["batch_position"] = position
        # Why (review 2, #9): a retried job runs after the whole first pass;
        # its real place in the run order is kept next to its planned one.
        result["execution_index"] = index
        result["attempt"] = attempt
        return result

    with tempfile.TemporaryDirectory(prefix="akol-batch-") as work:
        for position, job in enumerate(order):
            job["result"] = run_job(job, position, 0, work)
        for attempt in range(1, JUDGE_RETRIES + 1):
            for position, job in enumerate(order):
                if job["result"].get("judge_error"):
                    retries.append({"position": position, "task": job["group"][0], "track": job["group"][1],
                                    "trial_id": job["trial_id"], "submission": job["number"], "attempt": attempt,
                                    "judge_error": job["result"]["judge_error"]})
                    job["result"] = run_job(job, position, attempt, work)
    for job in order:
        results.setdefault("/".join(job["group"]), {}).setdefault(job["trial_id"], {})[job["number"]] = job["result"]

    rows = []
    for trial in trials:
        group = (trial["task"], trial["track"])
        of_group = results.get("/".join(group), {})
        baseline = of_group.get(BASELINE_JOB, {}).get(0)
        row = trial_row(trial, of_group.get(trial["trial_id"], {}), baseline, backends[group] is not None)
        if backends[group] is not None:
            row["timed_sizes"] = plans[group[0]].timed_sizes
        (trial["dir"] / "final.json").write_text(json.dumps(row, indent=2, default=str), encoding="utf-8")
        rows.append(row)
    report = {
        "study": study_dir.name, "when": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "jobs": len(order), "candidates": sum(job["trial_id"] != BASELINE_JOB for job in order),
        "order": [{"position": i, "task": j["group"][0], "track": j["group"][1], "trial_id": j["trial_id"], "submission": j["number"],
                   "first_in_repetition": j["plan"].order,
                   "regime_first_in_repetition": {r["name"]: r["order"] for r in j["plan"].regimes},
                   "attempts": j["result"].get("attempt", 0) + 1,
                   "execution_index": j["result"].get("execution_index")}
                  for i, j in enumerate(order)],
        "seeds": seeds,
        "order_seed": order_seed,
        "judge_retries": JUDGE_RETRIES,
        "retries": retries,
        "repetitions": {task_id: plan.repetitions for task_id, plan in plans.items()},
        "hidden_sizes": {task_id: plan.hidden_sizes for task_id, plan in plans.items()},
        "timed_sizes": {task_id: plan.timed_sizes for task_id, plan in plans.items()},
        "regimes": {task_id: plan.regimes for task_id, plan in plans.items()},
        "baselines": {name: group.get(BASELINE_JOB, {}).get(0) for name, group in results.items()},
        "trials": rows, "all_results": results,
    }
    path = study_dir / "final_batch.json"
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return [path]
