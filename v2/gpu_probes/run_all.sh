#!/usr/bin/env bash
# Run every probe on the GPU machine; raw outputs go to outputs/. Each step has a hard timeout.
cd "$(dirname "$0")"
mkdir -p outputs
export PATH="$HOME/.juliaup/bin:/usr/local/cuda/bin:$PATH"
export JULIA_PROJECT="$HOME/jlenv"
JL=$(command -v julia || true)
SAN="compute-sanitizer"
r() { local name=$1 t=$2; shift 2; echo "### $name: $*" | tee "outputs/$name.txt"; ( timeout "$t" "$@" ) >> "outputs/$name.txt" 2>&1; echo "### exit=$?" >> "outputs/$name.txt"; tail -25 "outputs/$name.txt"; }
date -u +"start %FT%TZ" > outputs/timeline.txt
r p0_versions 300 bash p0_versions.sh
r p1_triton_fp64_atomic 300 python p1_triton_fp64_atomic.py
r p2_triton_int8_fp8_dot 300 python p2_triton_int8_fp8_dot.py
r p3_triton_nonpow2 300 python p3_triton_nonpow2.py
r p4_launch_cuda 300 ./p4_launch_cuda
r p4_launch_triton 300 python p4_launch_triton.py
r p6_cuda_clean_racecheck 120 $SAN --tool racecheck ./p6_racy 0
r p6_cuda_race_racecheck 120 $SAN --tool racecheck ./p6_racy 1
r p6_cuda_oob_memcheck 120 $SAN --tool memcheck ./p6_racy 2
export PYTORCH_NO_CUDA_MEMORY_CACHING=1
r p6_triton_clean_memcheck 300 $SAN --tool memcheck python p6_triton_san.py clean
r p6_triton_clean_racecheck 300 $SAN --tool racecheck python p6_triton_san.py clean
r p6_triton_oob_memcheck 300 $SAN --tool memcheck python p6_triton_san.py oob
unset PYTORCH_NO_CUDA_MEMORY_CACHING
if [ -n "$JL" ]; then
  r p5_julia_wmma_atomics 600 julia p5_julia_wmma_atomics.jl
  r p4_launch_julia 600 julia p4_launch_julia.jl
  JS="$SAN --launch-timeout=0 --target-processes=all --report-api-errors=no"
  r p6_julia_oob_memcheck 240 $JS --tool memcheck julia p6_julia_san.jl oob
  r p6_julia_race_racecheck 240 $JS --tool racecheck julia p6_julia_san.jl race
  r p6_julia_clean_racecheck 240 $JS --tool racecheck julia p6_julia_san.jl clean
fi
date -u +"end %FT%TZ" >> outputs/timeline.txt
echo ALL_DONE
