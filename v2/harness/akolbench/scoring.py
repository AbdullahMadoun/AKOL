"""The score rule (§10) and the speed-of-light reference (§4.3, as amended)."""

from __future__ import annotations

import json
import math
import platform
from pathlib import Path
from typing import Any

from .taskspec import V2_ROOT, Task, eval_formula

MACHINES_DIR = V2_ROOT / "machines"


# Why: the baseline is an implicit submission the agent always holds, so a
# trial can never score below 1; a wrong or missing submission scores 1.
def trial_score(speedup: float | None, correct: bool) -> float:
    if not correct or speedup is None:
        return 1.0
    return max(1.0, float(speedup))


# Why (problem set section 2; task review X1): a task timed on several hidden
# regimes is scored on all of them by the geometric mean of the RAW
# per-regime speedups, so a recipe that wins big in one regime and loses to
# the starter in another pays for the loss (the "high maximum, low minimum"
# signature is the point of regimes; a per-regime max(1, .) would hide it).
# Only the whole is floored at 1.0, as for any trial: the agent can always
# submit the starter. The minimum is reported beside it (result.regimes).
def regime_score(speedups: list[float | None], correct: bool) -> float:
    if not correct or not speedups or any(s is None or not s > 0 for s in speedups):
        return 1.0
    mean = math.exp(sum(math.log(float(s)) for s in speedups) / len(speedups))
    return float(max(1.0, mean))


# The score of one evaluation, whoever asks (judge, final batch, recall):
# the regime rule when the evaluation was timed on scored regimes, else the
# single-call rule.
def result_score(result: dict[str, Any], correct: bool) -> float:
    regimes = result.get("regimes")
    if regimes:
        return regime_score([r.get("speedup") for r in regimes["rows"]], correct)
    return trial_score(result.get("speedup"), correct)


def machine_file(name: str | None = None) -> Path:
    return MACHINES_DIR / f"{name or platform.node() or 'unknown'}.json"


# Why: peaks are measured once per machine by `akol calibrate`; without them
# the SOL fraction is reported as missing, never guessed.
def load_machine(name: str | None = None) -> dict[str, Any] | None:
    path = machine_file(name)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


# Why: reference = max(flops / peak flop rate, compulsory bytes / bandwidth)
# over the whole timed call. It is a REFERENCE, not a bound (team decision,
# 3 Dec): the flop count is one legal operation form and the calibration loop
# is one loop, so correct code can be faster. A fraction above one is flagged
# for investigation and never rejects or changes a score.
def sol_reference(task: Task, variables: dict[str, float], machine: dict[str, Any] | None) -> dict[str, float] | None:
    if machine is None:
        return None
    flop_seconds = eval_formula(task.sol_flops, variables) / machine["flops_per_second"]
    byte_seconds = eval_formula(task.sol_bytes, variables) / machine["bytes_per_second"]
    return {"seconds": max(flop_seconds, byte_seconds), "flops_seconds": flop_seconds, "bytes_seconds": byte_seconds}


def sol_seconds(task: Task, variables: dict[str, float], machine: dict[str, Any] | None) -> float | None:
    reference = sol_reference(task, variables, machine)
    return reference["seconds"] if reference else None


def sol_work(task: Task, variables: dict[str, float]) -> dict[str, float]:
    """Flop-equivalents and compulsory bytes of one call (machine-independent)."""
    return {"flops": eval_formula(task.sol_flops, variables), "bytes": eval_formula(task.sol_bytes, variables)}
