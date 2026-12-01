#!/bin/bash
# Correctness checks for the 3D Gray-Scott baselines and candidates.
# GPU checks are skipped when this machine has no CUDA or OpenCL device.
set -euo pipefail
cd "$(dirname "$0")/../.."
julia --threads=4 --project=julia julia/test/runtests_3d.jl cpu
bash cpp/test/run_cpu_tests_3d.sh
python3 python/tests/run_tests_3d.py cpu
cargo test --manifest-path rust/gray_scott_3d/Cargo.toml --test correctness
