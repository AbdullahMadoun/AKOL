#!/usr/bin/env python3
"""Public tests for the 3D Python tracks.

``run_tests_3d.py cpu`` checks the Numba candidate against the baseline and
against a one-cell closed form that does not call the stencil. ``triton``
skips without a CUDA GPU, after the candidate file at least compiles.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from python.gray_scott_3d.cases import (  # noqa: E402
    ATOL,
    CORRECTNESS_SHAPES,
    CORRECTNESS_STEPS,
    CPU_THREADS,
    FLOAT32_ATOL,
    FLOAT32_RTOL,
    HOT_CASES,
    RTOL,
)
from python.gray_scott_3d.notebook import GrayScottParams, cube_slice, initialize_fields  # noqa: E402
from python.gray_scott_3d.oracle import impulse, reference_run  # noqa: E402


def faces_frozen(actual: np.ndarray, initial: np.ndarray) -> bool:
    return bool(
        np.array_equal(actual[0], initial[0])
        and np.array_equal(actual[-1], initial[-1])
        and np.array_equal(actual[:, 0], initial[:, 0])
        and np.array_equal(actual[:, -1], initial[:, -1])
        and np.array_equal(actual[:, :, 0], initial[:, :, 0])
        and np.array_equal(actual[:, :, -1], initial[:, :, -1])
    )


def check_initial() -> None:
    u, v = initialize_fields(17, 19, 23)
    assert [round(value * 1000) for value in u.ravel()[:8]] == [70, 10, 16, 94, 47, 3, 53, 17]
    sx, sy, sz = cube_slice(17), cube_slice(19), cube_slice(23)
    assert u[sz, sy, sx][1, 1, 1] == 0.5
    assert v[sz, sy, sx][1, 1, 1] == 0.25
    outside = u.copy()
    outside[sz, sy, sx] = 0.0
    assert outside[sz.start - 1, sy.start, sx.start] <= 0.1
    assert v[0, 0, 0] == 0.0
    try:
        initialize_fields(15, 16, 16)
    except ValueError:
        return
    raise AssertionError("15x16x16 was accepted")


def check_candidate(package: str, *, exact: bool) -> None:
    import numba

    numba.set_num_threads(CPU_THREADS)
    baseline = importlib.import_module(f"{package}.baseline")
    candidate = importlib.import_module(f"{package}.candidate")
    params = GrayScottParams()

    def same(actual: np.ndarray, expected: np.ndarray, *, atol: float, rtol: float, bit_exact: bool) -> bool:
        if bit_exact:
            return bool(np.array_equal(actual, expected))
        return bool(np.allclose(actual, expected, atol=atol, rtol=rtol, equal_nan=False))

    for dtype in (np.float64, np.float32):
        bit_exact = exact
        atol = ATOL if dtype == np.float64 else FLOAT32_ATOL
        rtol = RTOL if dtype == np.float64 else FLOAT32_RTOL
        for shape in CORRECTNESS_SHAPES:
            initial = tuple(np.array(field, dtype=dtype) for field in initialize_fields(*shape))
            for steps in CORRECTNESS_STEPS:
                base = baseline.baseline_fields(
                    baseline.run_baseline(baseline.prepare_baseline(*map(np.copy, initial)), params, steps)
                )
                cand = candidate.candidate_fields(
                    candidate.run_candidate(candidate.prepare_candidate(*map(np.copy, initial)), params, steps)
                )
                reference = reference_run(*initial, steps, params)
                # Numba and the scalar reference agree to the last bit in Float64.
                # Float32 differs by about one ulp, which is inside the Float32 tolerance.
                checks = (
                    (cand, base, bit_exact),
                    (base, reference, bit_exact and dtype == np.float64),
                )
                for actual, expected, this_exact in checks:
                    for field, start in zip(actual, expected, strict=True):
                        if field.dtype != dtype or not same(field, start, atol=atol, rtol=rtol, bit_exact=this_exact):
                            raise AssertionError(f"{dtype} {shape} after {steps} does not match")
                for field, start in zip(cand, initial, strict=True):
                    if not faces_frozen(field, start):
                        raise AssertionError(f"ghosts moved on {dtype} {shape} after {steps}")
        for nx, ny, nz, x, y, z in HOT_CASES:
            for both in (False, True):
                u = np.zeros((nz, ny, nx), dtype=dtype)
                v = np.zeros((nz, ny, nx), dtype=dtype)
                u[z, y, x] = dtype(1)
                if both:
                    v[z, y, x] = dtype(1)
                got = baseline.baseline_fields(baseline.run_baseline(baseline.prepare_baseline(u, v), params, 1))
                expected = impulse(nx, ny, nz, x, y, z, both=both, dtype=dtype)
                if not same(got[0], expected[0], atol=atol, rtol=rtol, bit_exact=bit_exact) or not same(
                    got[1], expected[1], atol=atol, rtol=rtol, bit_exact=bit_exact
                ):
                    raise AssertionError(f"{dtype} impulse {nx}x{ny}x{nz} at {(x, y, z)} both={both}")
    if not exact:
        return
    u = np.zeros((16, 16, 16))
    v = np.zeros((16, 16, 16))
    u[8, 8, 8] = 1.0
    got_u, got_v = baseline.baseline_fields(baseline.run_baseline(baseline.prepare_baseline(u, v), params, 1))
    lap = (0.0 - 2.0 * 1.0 + 0.0) + (0.0 - 2.0 * 1.0 + 0.0) + (0.0 - 2.0 * 1.0 + 0.0)
    du = params.D_u * lap - (1.0 * (0.0 * 0.0)) + params.F * (1.0 - 1.0)
    assert got_u[8, 8, 8] == 1.0 + du * params.dt
    neighbor = (1.0 - 2.0 * 0.0 + 0.0) + 0.0 + 0.0
    assert got_u[8, 8, 9] == 0.0 + (params.D_u * neighbor + params.F * (1.0 - 0.0)) * params.dt
    assert got_u[8, 9, 8] == got_u[8, 8, 9]
    assert got_u[9, 8, 8] == got_u[8, 8, 9]
    assert got_u[8, 7, 7] == params.F
    assert got_u[1, 1, 1] == params.F
    assert got_u[14, 14, 14] == params.F
    assert got_u[0, 8, 8] == 0.0 and got_u[8, 0, 8] == 0.0 and got_u[8, 8, 0] == 0.0
    assert np.all(got_v == 0.0)
    u[8, 8, 8] = 1.0
    v[8, 8, 8] = 1.0
    got_u, got_v = baseline.baseline_fields(baseline.run_baseline(baseline.prepare_baseline(u, v), params, 1))
    uvv = 1.0 * (1.0 * 1.0)
    du = params.D_u * lap - uvv + params.F * (1.0 - 1.0)
    dv = params.D_v * lap + uvv - (params.F + params.k) * 1.0
    assert got_u[8, 8, 8] == 1.0 + du * params.dt
    assert got_v[8, 8, 8] == 1.0 + dv * params.dt
    assert got_v[8, 8, 9] == params.D_v * neighbor
    assert got_v[1, 1, 1] == 0.0


def main() -> int:
    backend = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    if backend == "cpu":
        check_initial()
        check_candidate("python.gray_scott_3d.cpu", exact=True)
        print("Python CPU 3D candidate matches the baseline and the impulse")
        return 0
    import py_compile

    py_compile.compile(str(ROOT / "python" / "gray_scott_3d" / "gpu" / "candidate.py"), doraise=True)
    try:
        import torch
        import triton  # noqa: F401
    except ImportError:
        print("[ Info ] torch/triton not installed; Triton 3D tests skipped")
        return 0
    if not torch.cuda.is_available():
        print("[ Info ] No CUDA GPU; Triton 3D tests skipped")
        return 0
    check_initial()
    check_candidate("python.gray_scott_3d.gpu", exact=False)
    print("Triton 3D candidate matches the baseline and the impulse")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
