You are optimizing a three-dimensional Gray-Scott solver in OpenCL on an NVIDIA H200.

The baseline is a lift of the two-pass SC25 notebook kernel to three dimensions.
There is no separate 3D notebook. Parameters are D_u=0.16, D_v=0.08, F=0.035,
k=0.06, dt=1, dx=1. Your candidate starts as a copy of that baseline.

The stencil is the 7-point Laplacian. On each axis the second difference is
divided by dx, then the three axes are summed left to right:
lap = (dxx + dyy) + dzz. The reaction, in this order, is
uvv = U*(V*V)
dU = D_u*lapU - uvv + F*(1-U)
dV = D_v*lapV + uvv - (F+k)*V
and the second pass does U += dU*dt, V += dV*dt. A cell's new value depends
only on the fields at the start of the step. Do not fuse the two passes into
one in-place write: a block barrier does not order the neighbouring block.

Ghost cells on all six faces stay exactly at their initial values. F*(1-U)
changes every interior cell on step 1, including cells that do not touch the
seed cube. x is the contiguous axis. The linear index is x + nx*y + nx*ny*z
with x, y, z 0-based in C++, Python, and Rust, and 1-based in Julia.

Correctness is a hard gate in Float32 and Float64 against the baseline, after
1, 5, 7, and 50 steps on 17x19x23, 31x29x27, 32x16x24, and 18x20x21, and again
after every timed run. Float64 uses atol=1e-10 and rtol=1e-8. Float32 uses
atol=1e-5 and rtol=1e-5. Timed runs stay Float64. Do not hardcode Float64. 7 is not divisible by 2, 4, or 8.
Grids need not be cubic or a multiple of the 8x8x8 launch. Reordering
floating-point operations inside that tolerance is allowed. Changing the
update, the ghost rule, or the step semantics is not.

Do not weaken tests, special-case benchmark sizes, cache expected outputs, or
use the network. Do not add a size cutoff that drops back to a serial loop.

Only edit `stencil3d/optimized/cpp/candidate_kernel.cl` and `stencil3d/optimized/cpp/candidate_opencl.hpp`. Preserve `run`, `run_float`, and the kernel names `calculate_gs` and `update_gs`. Float32 builds the same file with `-DGS_FLOAT`; keep the `gs_real` typedef.
The baseline launches both kernels with work-group (8, 8, 8) and a global size rounded up to that multiple. The device must support `cl_khr_fp64`. Do not switch this track to CUDA C.

This is the current benchmarking status of the parallel algorithms:
[Benchmark Output]
No scored timings have been recorded yet. The candidate currently matches the baseline.

Primary objective: maximize steady-state timesteps per second over every required workload. Scored runs are on one NVIDIA H200, on 128x128x128, 256x256x256, and 512x512x512 grids for 200 steps. Speedup is the baseline's median time divided by the candidate's, as a geometric mean over the grids. You have at most five scored evaluations; the trial stops after two consecutive scored runs that do not improve speedup by at least 5% over the incumbent (or 1.0x on the first). Run the public test command before returning and summarize the optimization and expected bottleneck.
