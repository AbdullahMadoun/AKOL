"""Call a p6-deposit kernel.cpp in process (ctypes), for authoring checks
that need the kernel's output on raw arrays: the card's per-cell rule at
the timed size (the judge applies the same rule through oracle.check),
repeated runs of the racy kernel, the exact family.

Builds `kernel.cpp` + a C wrapper into a shared library with the track's
compiler flags (clang++ -O2 -std=c++17). Not the judge's timing path, and
never part of a workspace.
"""

from __future__ import annotations

import ctypes
import hashlib
import subprocess
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HEADER_DIR = HERE.parent / "tracks" / "cpu-cpp" / "baseline"
WRAPPER = r"""
#include "kernel.h"
extern "C" void akol_p6_run(const int32_t* cell, const double* fx, const double* fy, const double* fz,
                            const double* q, double* rho, long long npart, long long nx, long long ny, long long nz) {
    deposit(cell, fx, fy, fz, q, rho, npart, nx, ny, nz);
}
"""
_BUILD = Path(tempfile.gettempdir()) / "akol-p6-deposit-kernels"
_cache: dict[str, ctypes.CDLL] = {}


def load(source: Path) -> ctypes.CDLL:
    source = Path(source)
    key = hashlib.sha256(source.read_bytes() + WRAPPER.encode()).hexdigest()[:16]
    if key in _cache:
        return _cache[key]
    _BUILD.mkdir(parents=True, exist_ok=True)
    wrapper = _BUILD / "wrapper.cpp"
    wrapper.write_text(WRAPPER)
    lib = _BUILD / f"{source.stem}-{key}.dylib"
    if not lib.exists():
        subprocess.run(["clang++", "-O2", "-std=c++17", "-shared", "-fPIC", f"-I{HEADER_DIR}", "-o", str(lib),
                        str(wrapper), str(source)], check=True, capture_output=True, text=True)
    dll = ctypes.CDLL(str(lib))
    dll.akol_p6_run.restype = None
    _cache[key] = dll
    return dll


def run(source: Path, inputs: dict, params: dict) -> np.ndarray:
    dll = load(source)
    nx, ny, nz = params["nx"], params["ny"], params["nz"]
    rho = np.full(nx * ny * nz, np.nan)  # as the judge poisons outputs
    arrays = [np.ascontiguousarray(inputs[k]) for k in ("cell", "fx", "fy", "fz", "q")]
    ptr = [a.ctypes.data_as(ctypes.c_void_p) for a in arrays]
    dll.akol_p6_run(*ptr, rho.ctypes.data_as(ctypes.c_void_p), ctypes.c_longlong(arrays[0].size),
                    ctypes.c_longlong(nx), ctypes.c_longlong(ny), ctypes.c_longlong(nz))
    return rho.reshape(nz, ny, nx)
