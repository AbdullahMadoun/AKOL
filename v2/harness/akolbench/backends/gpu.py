"""The H200 backend: interface only.

What has to be written here before the study (design §5, §6):
  check     compile on a CPU node as deep as the toolchain goes (nvcc,
            Julia parse + import, Triton import)
  evaluate  one FIFO queue and one GPU lock; a fresh Apptainer container per
            candidate; the same load/warmup/ready/go/done/fetch protocol as
            protocol.py, with `fetch` doing the device-to-host copy, L2 flush
            before each repetition, CUDA-event cross-check, device-launch and
            symbol checks, and the Nsight Compute profile summary for `run`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..taskspec import Task, Track
from . import CheckResult, Plan


class GpuBackend:
    name = "gpu"

    def __init__(self, task: Task, track: Track) -> None:
        self.task, self.track = task, track

    def check(self, sources: dict[str, bytes], call_dir: Path) -> CheckResult:
        raise NotImplementedError("gpu backend: check is not implemented (needs the cluster toolchain)")

    def evaluate(self, sources: dict[str, bytes], call_dir: Path, plan: Plan) -> dict[str, Any]:
        raise NotImplementedError("gpu backend: evaluate is not implemented (needs the H200 and Apptainer)")
