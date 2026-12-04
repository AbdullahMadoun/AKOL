"""Shared test fixtures: small copies of the tasks, and a helper to run a fake trial."""

import shutil
from pathlib import Path

import pytest
import yaml

from akolbench.agents import Budgets
from akolbench.taskspec import TASKS_ROOT
from akolbench.trial import run_trial

# Small sizes so a full evaluation takes about a second. Each task keeps the
# shape of the real task.yaml: small hidden cases, one large odd hidden case,
# and a timed size drawn from a range.
SMALL = {
    "gs3d": {
        "timed": {"nx": 40, "ny": 40, "nz": 40, "steps": 20},
        "timed_range": {"nx": [36, 44], "ny": [36, 44], "nz": [36, 44], "steps": [18, 22]},
        "hidden": {"nx": [3, 14], "ny": [3, 14], "nz": [3, 14], "steps": [1, 5]},
        "hidden_large": {"nx": [41, 57], "ny": [41, 57], "nz": [41, 57], "steps": [2, 3]},
        "workloads": {"small": {"nx": 20, "ny": 20, "nz": 20}, "large": {"nx": 56, "ny": 56, "nz": 56, "steps": 8}},
    },
    "spmv": {
        "timed": {"nrows": 20000, "row_nnz": 8, "steps": 20},
        "timed_range": {"nrows": [18000, 22000], "row_nnz": [7, 9], "steps": [18, 22]},
        "hidden": {"nrows": [50, 400], "row_nnz": [2, 8], "steps": [1, 5]},
        "hidden_large": {"nrows": [5001, 9001], "row_nnz": [20, 32], "steps": [2, 4]},
        "workloads": {"small": {"nrows": 4000}, "large": {"nrows": 40000, "steps": 10}},
    },
}
HIDDEN_CASES = 3  # 2 small + 1 large, per call


def shrink(source: Path, target: Path, sizes: dict, **more_sizes) -> None:
    """Copy one task folder and give it small sizes and few repetitions."""
    shutil.copytree(source, target)
    path = target / "task.yaml"
    raw = yaml.safe_load(path.read_text())
    raw["sizes"].update(sizes | more_sizes, hidden_cases=2, hidden_large_cases=1)
    raw["repetitions"].update(run=1, submit=2, final=3, aa=4)
    raw["caps"].update(runs=2, submits=2, call_seconds=30)
    path.write_text(yaml.safe_dump(raw))


@pytest.fixture(scope="session")
def tasks_root(tmp_path_factory) -> Path:
    """A copy of tasks/ with small sizes, 3 hidden cases and 2 repetitions per call."""
    root = tmp_path_factory.mktemp("tasks")
    for task_id, sizes in SMALL.items():
        shrink(TASKS_ROOT / task_id, root / task_id, sizes)
    return root


@pytest.fixture
def fake_trial(tasks_root, tmp_path):
    """Run a scripted trial; returns the record directory."""

    def run(task_id: str, track: str, script: list[str], steps: int = 50) -> Path:
        return run_trial(
            task_id=task_id, track_name=track, agent="fake", model=None, study="test", replicate=1,
            budgets=Budgets(steps=steps, max_usd=1.0, wall_seconds=600), fake_script=script,
            tasks_root=tasks_root, trials_root=tmp_path / "trials",
        )

    return run
