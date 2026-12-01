#!/bin/bash
# Correctness checks for the 2D Gray-Scott baselines and candidates.
# The evaluators still live next to each language toolchain; these commands
# are the same ones the agent runs before a candidate is scored.
set -euo pipefail
cd "$(dirname "$0")/../.."
julia --threads=4 --project=julia julia/test/runtests.jl cpu
bash cpp/test/run_cpu_tests.sh
python3 python/tests/run_tests.py cpu
