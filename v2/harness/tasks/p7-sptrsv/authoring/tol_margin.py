"""Tolerance margin of the must-pass summation orders at the deepest chains
(review 2, P7 item 4; chained form, review 3): for each must-pass kernel, the
largest |error| / (1e-9 + 1e-9 |x_ref|) over every step of the chain, as the
judge's own check (oracle.check) computes it, i.e. step k against the solve of
L x_k = b_k with b_k rebuilt from the kernel's own x_{k-1} on the chain rows
(mirrored since round 5: chain row j uses chain row m-1-j of step k-1).
Chain family (depth about n/8, the deepest the generator draws), both
right-hand sides (uniform, impulses alternating), SEEDS seeds.

In process (ctypes), not the judge's timing path; the reference is the
oracle's (correctly rounded row sums on deep graphs).

    PYTHONPATH=. nice -n 19 .venv/bin/python tasks/p7-sptrsv/authoring/tol_margin.py [seeds] [n] [R]

Writes the result into authoring/gaps_raw.json under "tolerance_margin" ->
"<n>xR<R>".
"""

import ctypes
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TASK = HERE.parent
HEADER = TASK / "tracks" / "cpu-cpp" / "baseline"
KERNELS = {"starter": HEADER / "kernel.cpp", "expert": HERE / "expert.cpp", "recipe": HERE / "recipe.cpp",
           "screening_sync_free": HERE / "screening" / "sync_free_adapted.cpp",
           **{p.stem: p for p in sorted((HERE / "pass").glob("*.cpp"))}}
WRAPPER = r'''#include "kernel.h"
extern "C" void akol_p7(const int64_t* rp, const int32_t* ci, const double* v, const double* b, const double* z,
                        long long n, long long R, double* x, double* xs) {
    sptrsv(rp, ci, v, b, z, n, R, x, xs);
}
'''
BUILD = Path(tempfile.gettempdir()) / "akol-p7-tol"


def load(path):
    key = hashlib.sha256(path.read_bytes() + WRAPPER.encode()).hexdigest()[:16]
    BUILD.mkdir(parents=True, exist_ok=True)
    (BUILD / "w.cpp").write_text(WRAPPER)
    lib = BUILD / f"{path.stem}-{key}.dylib"
    if not lib.exists():
        subprocess.run(["clang++", "-O2", "-std=c++17", "-pthread", "-shared", "-fPIC", f"-I{HEADER}", "-o", str(lib),
                        str(BUILD / "w.cpp"), str(path)], check=True)
    dll = ctypes.CDLL(str(lib))
    dll.akol_p7.restype = None
    return dll


def solve(dll, inputs):
    n, reps = inputs["b"].size, inputs["z"].shape[0]
    x = np.full(n, np.nan)
    xs = np.full(inputs["z"].shape, np.nan)
    arrs = [np.ascontiguousarray(inputs[k]) for k in ("row_ptr", "col_idx", "val", "b", "z")]
    dll.akol_p7(*(a.ctypes.data_as(ctypes.c_void_p) for a in arrs), ctypes.c_longlong(n), ctypes.c_longlong(reps),
                x.ctypes.data_as(ctypes.c_void_p), xs.ctypes.data_as(ctypes.c_void_p))
    return {"x": x, "xs": xs}


def load_oracle():
    spec = importlib.util.spec_from_file_location("p7_oracle", TASK / "oracle.py")
    oracle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(oracle)
    return oracle


class Case:  # the two fields oracle.check reads
    def __init__(self, inputs, reference):
        self.inputs, self.reference = inputs, reference


def main(seeds, n, reps):
    oracle = load_oracle()
    dlls = {k: load(p) for k, p in KERNELS.items() if k != "recipe" or n <= 600_000}  # recipe: minutes per chain solve at 4M
    worst = {k: [] for k in dlls}
    depths, resolved = [], 0
    for seed in range(seeds):
        variant = 0 if seed % 2 == 0 else 4  # chain, uniform b / impulses
        t0 = time.time()
        inputs, params, _ = oracle.sample(np.random.default_rng(900 + seed), {"nrows": n, "variant": variant, "R": reps})
        case = Case(inputs, oracle.reference(inputs, params))
        depth = int(oracle.levels(inputs).max()) + 1
        depths.append(depth)
        line = []
        for k, dll in dlls.items():
            ok, details = oracle.check(case, solve(dll, inputs))
            worst[k].append(details["worst_ratio"])
            resolved += details["resolved_steps"]
            line.append(f"{k} {details['worst_ratio']:.2e}{'' if ok else ' FAIL'}")
        print(f"seed {seed} variant {variant} depth {depth} max|x| {np.max(np.abs(case.reference['x'])):.3g} "
              f"({time.time() - t0:.0f} s):", ", ".join(line), flush=True)
    out = {"n": n, "R": reps, "seeds": seeds, "family": "chain", "variants": [0, 4], "tolerance": "1e-9 + 1e-9 |x_ref|",
           "depth_min": min(depths), "depth_max": max(depths), "resolved_steps": resolved,
           "max_ratio": {k: max(v) for k, v in worst.items()}, "median_ratio": {k: float(np.median(v)) for k, v in worst.items()},
           "per_seed": worst}
    path = HERE / "gaps_raw.json"
    raw = json.loads(path.read_text()) if path.exists() else {}
    raw.setdefault("tolerance_margin", {})
    raw["tolerance_margin"][f"{n}xR{reps}"] = out
    path.write_text(json.dumps(raw, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "per_seed"}, indent=1))


if __name__ == "__main__":
    args = sys.argv[1:]
    main(int(args[0]) if args else 20, int(args[1]) if len(args) > 1 else 4_000_000, int(args[2]) if len(args) > 2 else 2)
