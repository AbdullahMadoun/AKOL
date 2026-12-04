"""Run a kernel through the real local-cpu backend, for tests and the gaps table.

Nothing is patched or wrapped: the judge calls `oracle.check` itself
(akolbench.oracle_api.verdict, the oracle hook), which returns
`(ok, details)`; the details (oracle.diagnose, scalars only) land in
result.json as `check_details` on every hidden case and
`candidate_check_details` / `baseline_check_details` on every timed
repetition. `evaluate` returns the result and fills DIAGNOSES with the
candidate's details in call order, so tests can see why a kernel failed.
"""

from pathlib import Path

from akolbench.backends import Plan, make_backend
from akolbench.taskspec import load_task

TASK_ID = "p5-mpspmv"
# The candidate's check details of the last evaluation, in call order.
DIAGNOSES: list[dict] = []


def evaluate(source, call_dir, *, hidden, timed, repetitions=2, seed=20261204, workloads=None):
    task = load_task(TASK_ID)
    backend = make_backend(task, task.tracks["cpu-cpp"], machine=None)
    plan = Plan(seed=seed, hidden_sizes=hidden, timed_sizes=timed, repetitions=repetitions, workloads=workloads or [])
    text = Path(source).read_bytes() if not isinstance(source, bytes) else source
    result = backend.evaluate({"kernel.cpp": text}, Path(call_dir) / "call", plan)
    DIAGNOSES.clear()
    for row in result.get("hidden", []):
        if "check_details" in row:
            DIAGNOSES.append(row["check_details"] | {"sizes": row["sizes"]})
    for rep in (result.get("timed") or {}).get("reps", []):
        if "candidate_check_details" in rep:
            DIAGNOSES.append(rep["candidate_check_details"] | {"sizes": dict(timed)})
    return result
