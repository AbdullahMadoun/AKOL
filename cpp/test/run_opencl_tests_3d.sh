#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p .build/gs3d
if [[ "$(uname)" == "Darwin" ]]; then
  OPENCL=(-framework OpenCL)
else
  OPENCL=(-lOpenCL)
fi
g++ -O3 -std=c++17 -pthread -ffp-contract=off \
  -I cpp \
  cpp/test/opencl_correctness_3d.cpp "${OPENCL[@]}" -o .build/gs3d/opencl_correctness_3d
.build/gs3d/opencl_correctness_3d
