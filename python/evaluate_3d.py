#!/usr/bin/env python3
"""Score a 3D Gray-Scott candidate against its baseline.

The baseline is the oracle, as in the 2D evaluator. Speedup is the geometric
mean of baseline-median / candidate-median across the timed grids.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import platform
import statistics
import sys
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from python.gray_scott_3d.notebook import GrayScottParams, initialize_fields  # noqa: E402


def parse_shapes(value: str) -> list[tuple[int, int, int]]:
    shapes = []
    for item in value.split(","):
        if item:
            nx, ny, nz = (int(part) for part in item.split("x"))
            shapes.append((nx, ny, nz))
    return shapes


def parse_steps(value: str) -> tuple[int, ...]:
    return tuple(int(part) for part in value.split(",") if part)


def relative_l2(actual: np.ndarray, expected: np.ndarray) -> float:
    denominator = max(float(np.linalg.norm(expected)), np.finfo(np.float64).eps)
    return float(np.linalg.norm(actual - expected)) / denominator


def faces_frozen(actual: np.ndarray, initial: np.ndarray) -> bool:
    return bool(
        np.array_equal(actual[0], initial[0])
        and np.array_equal(actual[-1], initial[-1])
        and np.array_equal(actual[:, 0], initial[:, 0])
        and np.array_equal(actual[:, -1], initial[:, -1])
        and np.array_equal(actual[:, :, 0], initial[:, :, 0])
        and np.array_equal(actual[:, :, -1], initial[:, :, -1])
    )


def compare(actual, expected, initial, atol: float, rtol: float) -> dict[str, Any]:
    pairs = []
    for field, reference, start in zip(actual, expected, initial, strict=True):
        field = np.asarray(field)
        if field.shape != reference.shape or field.dtype != reference.dtype or field.dtype not in (np.float32, np.float64):
            return {"correct": False, "max_abs_error": math.inf, "relative_l2_error": math.inf}
        pairs.append((field, np.asarray(reference), np.asarray(start)))
    correct = all(
        np.isfinite(field).all()
        and np.allclose(field, reference, atol=atol, rtol=rtol)
        and faces_frozen(field, start)
        for field, reference, start in pairs
    )
    return {
        "correct": bool(correct),
        "max_abs_error": max(float(np.max(np.abs(field - reference))) for field, reference, _ in pairs),
        "relative_l2_error": max(relative_l2(field, reference) for field, reference, _ in pairs),
    }


class Track:
    def __init__(self, backend: str, threads: int) -> None:
        self.backend = backend
        if backend == "cpu":
            import numba

            if threads:
                numba.set_num_threads(threads)
            self.threads = numba.get_num_threads()
            package = "python.gray_scott_3d.cpu"
        else:
            self.threads = 0
            package = "python.gray_scott_3d.gpu"
        self.baseline = importlib.import_module(f"{package}.baseline")
        self.candidate = importlib.import_module(f"{package}.candidate")

    def run(self, which: str, initial, params, steps: int):
        module = self.baseline if which == "baseline" else self.candidate
        prepare = getattr(module, f"prepare_{which}")
        run = getattr(module, f"run_{which}")
        fields = getattr(module, f"{which}_fields")
        state = prepare(np.copy(initial[0]), np.copy(initial[1]))
        return fields(run(state, params, steps))

    def time(self, which: str, initial, params, steps: int):
        started = time.perf_counter()
        result = self.run(which, initial, params, steps)
        if self.backend != "cpu":
            import torch

            torch.cuda.synchronize()
        return (time.perf_counter() - started) * 1e3, result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("cpu", "triton"), required=True)
    parser.add_argument("--language", default="")
    parser.add_argument("--candidate-id", default="manual")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--dtype", default="Float64")
    parser.add_argument("--shapes", default="64x64x64")
    parser.add_argument("--correctness-shapes", default="17x19x23")
    parser.add_argument("--correctness-steps", default="1,5,7,50")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--atol", type=float, default=1e-10)
    parser.add_argument("--rtol", type=float, default=1e-8)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--correctness-dtypes", default="Float32,Float64")
    args = parser.parse_args()
    language = args.language or ("python-cpu" if args.backend == "cpu" else "python-triton")
    output = args.output or ROOT / "results" / f"{args.candidate_id}.json"
    started = time.perf_counter()
    header: dict[str, Any] = {
        "schema_version": "3.0",
        "candidate_id": args.candidate_id,
        "language": language,
        "backend": "cpu" if args.backend == "cpu" else "triton",
        "evaluator_version": f"gray-scott-3d-python-{args.backend}-v1",
    }
    try:
        if args.dtype != "Float64":
            raise RuntimeError("timed runs are Float64")
        dtypes = []
        for name in args.correctness_dtypes.split(","):
            name = name.strip()
            if not name:
                continue
            if name not in ("Float32", "Float64"):
                raise RuntimeError(f"unknown dtype {name}")
            dtypes.append((name, np.float32 if name == "Float32" else np.float64))
        if not dtypes:
            raise RuntimeError("correctness-dtypes is empty")
        track = Track(args.backend, args.threads)
        params = GrayScottParams()
        compile_started = time.perf_counter()
        track.run("baseline", initialize_fields(16, 16, 16), params, 1)
        track.run("candidate", initialize_fields(16, 16, 16), params, 1)
        compile_seconds = time.perf_counter() - compile_started
        cases = []
        correct = True
        for dtype_name, dtype in dtypes:
            case_atol = 1e-5 if dtype_name == "Float32" else args.atol
            case_rtol = 1e-5 if dtype_name == "Float32" else args.rtol
            for shape in parse_shapes(args.correctness_shapes):
                initial = tuple(np.array(field, dtype=dtype) for field in initialize_fields(*shape))
                for steps in parse_steps(args.correctness_steps):
                    result = compare(
                        track.run("candidate", initial, params, steps),
                        track.run("baseline", initial, params, steps),
                        initial,
                        case_atol,
                        case_rtol,
                    )
                    correct = correct and result["correct"]
                    cases.append({
                        "dtype": dtype_name, "shape": list(shape), "steps": steps,
                        "atol": case_atol, "rtol": case_rtol, **result,
                    })
        workloads = []
        if correct:
            for shape in parse_shapes(args.shapes):
                initial = initialize_fields(*shape)
                warmup = min(args.steps, 10)
                for _ in range(args.warmups):
                    track.time("baseline", initial, params, warmup)
                    track.time("candidate", initial, params, warmup)
                baseline_samples = []
                candidate_samples = []
                last = {}
                for repetition in range(args.repetitions):
                    order = ("baseline", "candidate") if repetition % 2 == 0 else ("candidate", "baseline")
                    for which in order:
                        elapsed, fields = track.time(which, initial, params, args.steps)
                        (baseline_samples if which == "baseline" else candidate_samples).append(elapsed)
                        last[which] = fields
                judged = compare(last["candidate"], last["baseline"], initial, args.atol, args.rtol)
                correct = correct and judged["correct"]
                baseline_median = statistics.median(baseline_samples)
                candidate_median = statistics.median(candidate_samples)
                workloads.append({
                    "shape": list(shape),
                    "baseline_samples_ms": baseline_samples,
                    "candidate_samples_ms": candidate_samples,
                    "baseline_median_ms": baseline_median,
                    "candidate_median_ms": candidate_median,
                    "baseline_std_ms": statistics.stdev(baseline_samples) if len(baseline_samples) > 1 else 0.0,
                    "candidate_std_ms": statistics.stdev(candidate_samples) if len(candidate_samples) > 1 else 0.0,
                    "speedup": baseline_median / candidate_median,
                    "timer": "cpu_ns" if args.backend == "cpu" else "cuda_event",
                    **judged,
                })
        speedup = None
        if correct and workloads:
            speedup = math.exp(sum(math.log(item["speedup"]) for item in workloads) / len(workloads))
        body = {
            **header,
            "status": "passed" if correct else "failed",
            "correct": correct,
            "correctness_cases": cases,
            "workloads": workloads,
            "geometric_mean_speedup": speedup,
            "compile_seconds": compile_seconds,
            "end_to_end_seconds": time.perf_counter() - started,
            "environment": {"python": platform.python_version(), "threads": track.threads, "backend": header["backend"]},
            "error": None,
            "created_at": datetime.now(UTC).isoformat(),
        }
        status = 0 if correct else 2
    except Exception:
        body = {
            **header,
            "status": "error",
            "correct": False,
            "workloads": [],
            "geometric_mean_speedup": None,
            "end_to_end_seconds": time.perf_counter() - started,
            "environment": {},
            "error": traceback.format_exc(),
            "created_at": datetime.now(UTC).isoformat(),
        }
        status = 1
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    print(output)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
