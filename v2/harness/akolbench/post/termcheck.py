"""`akol termcheck`: does every term, and every step, of the specification matter? (§4.3)

Terms. For each term the oracle names, the reference is recomputed with that
term scaled by a factor (default 1.01). On every sampled case the output must
then differ from the unperturbed reference by more than the task's tolerance.
A term that fails could be dropped by a candidate without the judge noticing;
the design says such a term is removed from the task.

Steps, at the TIMED size (the hidden cases are too short to show it). If the
iteration settles, a kernel can stop early or start late and still match the
oracle. Two checks, both on the reference:

  * fewer steps: the output after N steps must differ beyond tolerance from
    the output after N-1, N-2 and N/2 steps (no fixed point, no 2-cycle);
  * the start still matters: with the state inputs (oracle.STATE_INPUTS)
    perturbed by 1e-6 relative, the output after N steps must differ beyond
    tolerance (otherwise the first steps are forgotten and can be skipped).

Hook controls: for an oracle with a `check` hook, on every sampled case the
hook must accept the reference itself and explicitly reject (return False,
not raise) a clearly wrong output (`hook_control`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..oracle_api import draw_hidden_sizes, load_oracle, make_case, verdict
from ..taskspec import Task, load_task

STATE_PERTURBATION = 1e-6


def _differs(task: Task, case: Any, other: dict[str, np.ndarray]) -> tuple[bool, float]:
    differs, largest = False, 0.0
    for name, expected in case.reference.items():
        differs = differs or not np.allclose(other[name], expected, rtol=task.rtol, atol=task.atol)
        largest = max(largest, float(np.max(np.abs(other[name] - expected))))
    return differs, largest


# Why: the timed size is where a settled iteration pays off, so that is the
# size checked: the nominal one, with the largest step count the judge can draw.
def step_check(task: Task, oracle: Any, rng: np.random.Generator) -> dict[str, Any]:
    name = getattr(oracle, "STEPS_PARAM", "steps")
    sizes = dict(task.timed_sizes)
    if name in task.timed_ranges:
        sizes[name] = int(task.timed_ranges[name][1])
    case = make_case(oracle, rng, sizes)
    total = case.params.get(name)
    if not isinstance(total, (int, np.integer)) or total < 2:
        return {"checked": False, "ok": True, "reason": f"the oracle's params have no integer {name!r} of at least 2"}
    fewer = {}
    for count in sorted({total - 1, total - 2, total // 2} - {0, total}):
        differs, largest = _differs(task, case, oracle.reference(case.inputs, case.params | {name: int(count)}))
        fewer[str(count)] = {"differs": bool(differs), "max_abs_change": largest}
    report: dict[str, Any] = {"checked": True, "sizes": sizes, "steps": int(total), "fewer_steps": fewer}
    state = [n for n in getattr(oracle, "STATE_INPUTS", []) if n in case.inputs]
    if state:
        inputs = dict(case.inputs)
        for n in state:
            inputs[n] = case.inputs[n] * (1.0 + STATE_PERTURBATION * rng.standard_normal(case.inputs[n].shape))
        differs, largest = _differs(task, case, oracle.reference(inputs, case.params))
        report["start_matters"] = {"inputs": state, "differs": bool(differs), "max_abs_change": largest}
    else:
        report["start_matters"] = None  # the oracle declares no STATE_INPUTS
    report["ok"] = all(row["differs"] for row in fewer.values()) and (report["start_matters"] is None or report["start_matters"]["differs"])
    return report


def term_check(task_id: str, *, tasks_root: Path | None = None, cases: int = 5, factor: float = 1.01, seed: int = 0,
               timed: bool = True) -> dict[str, Any]:
    task = load_task(task_id, tasks_root)
    oracle = load_oracle(task)
    rng = np.random.default_rng(seed)
    sampled = [make_case(oracle, rng, draw_hidden_sizes(task, rng)) for _ in range(cases)]
    terms = {}
    for term in oracle.TERMS:
        detected, largest = 0, 0.0
        for case in sampled:
            differs, change = _differs(task, case, oracle.reference(case.inputs, case.params, scale={term: factor}))
            largest = max(largest, change)
            detected += differs
        terms[term] = {"cases_detected": detected, "cases": cases, "max_abs_change": largest, "ok": detected == cases}
    steps = step_check(task, oracle, rng) if timed else {"checked": False, "ok": True, "reason": "skipped (timed=False)"}
    control = hook_control(task, oracle, sampled)
    return {"task": task_id, "factor": factor, "terms": terms, "steps": steps, "hook_negative_control": control,
            "ok": all(t["ok"] for t in terms.values()) and steps["ok"] and control["ok"]}


# Why (review overnight 2): a `check` hook that accepts everything (a wrong
# return type read as true, a rule that never fails) passes every output and
# the baseline too, so nothing in a session would flag it. On every sampled
# case the hook gets a clearly wrong output: the reference moved by half its
# magnitude plus one, finite, with the spec's fixed cells left exact so the
# generic guards do not decide first. It must reject it. The hook's return
# contract is enforced by `verdict` (a contract violation raises).
# Why (review Astra 2, #5): a rejection counts only if the hook returned
# False; a hook that raised (`verdict` reports `check_raised`) has not
# rejected anything, and a hook that raises on everything would otherwise
# pass. The hook must also ACCEPT the unmodified reference on every case
# (a hook that rejects everything is as broken as one that accepts all).
def hook_control(task: Task, oracle: Any, cases: list[Any]) -> dict[str, Any]:
    if getattr(oracle, "check", None) is None:
        return {"checked": False, "ok": True, "reason": "the oracle has no check hook (rtol/atol rule)"}
    rejected, applicable, accepted, raised = 0, 0, 0, 0
    for case in cases:
        valid = {name: np.array(expected, copy=True) for name, expected in case.reference.items()}
        ok, details = verdict(oracle, case, valid, task.rtol, task.atol)
        accepted += bool(ok)
        raised += (details or {}).get("error") == "check_raised"
        wrong, moved_cells = {}, 0
        for name, expected in case.reference.items():
            moved = expected + 0.5 * np.abs(expected) + 1.0
            mask = case.fixed.get(name)
            wrong[name] = np.where(mask, expected, moved) if mask is not None else moved
            moved_cells += int(expected.size - (np.count_nonzero(mask) if mask is not None else 0))
        if moved_cells == 0:  # every cell is fixed (p6's exact family): the generic bitwise guard decides, not the hook
            continue
        applicable += 1
        ok, details = verdict(oracle, case, wrong, task.rtol, task.atol)
        if (details or {}).get("error") == "check_raised":
            raised += 1
        elif not ok:
            rejected += 1
    return {"checked": True, "cases": len(cases), "applicable": applicable, "rejected": rejected,
            "accepted_valid": accepted, "check_raised": raised,
            "ok": rejected == applicable and accepted == len(cases) and raised == 0,
            "valid_output": "the reference itself",
            "wrong_output": "reference + 0.5 |reference| + 1 (fixed cells exact)"}
