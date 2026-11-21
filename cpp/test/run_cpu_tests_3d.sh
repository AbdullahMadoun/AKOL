#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p .build/gs3d
g++ -O3 -std=c++17 -pthread -ffp-contract=off \
  -I cpp/gray_scott_3d/cpu \
  cpp/test/cpu_correctness_3d.cpp -o .build/gs3d/cpu_correctness_3d
.build/gs3d/cpu_correctness_3d
