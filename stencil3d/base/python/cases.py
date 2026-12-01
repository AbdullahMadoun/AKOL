"""Correctness and timing grids for the 3D study. The study YAML must match."""

from __future__ import annotations

# Mixed parity, not a single multiple of the 8x8x8 launch, each axis >= 16.
# (32, 16, 24) is the aligned case; the others leave a partial block.
CORRECTNESS_SHAPES = ((17, 19, 23), (31, 29, 27), (32, 16, 24), (18, 20, 21))
# 7 is not divisible by 2, 4, or 8, so a fused kernel still has a remainder.
# 50 is long enough for an off-by-one halo to leave the seed cube.
CORRECTNESS_STEPS = (1, 5, 7, 50)
CPU_PERFORMANCE_SHAPES = ((64, 64, 64), (96, 96, 96), (128, 128, 128))
GPU_PERFORMANCE_SHAPES = ((128, 128, 128), (256, 256, 256), (512, 512, 512))
TIMING_STEPS = 200
ATOL = 1e-10
RTOL = 1e-8
# Float32 is a second correctness pass. Timed runs stay Float64.
FLOAT32_ATOL = 1e-5
FLOAT32_RTOL = 1e-5
CPU_THREADS = 4
BLOCK = 8

# Impulse locations are 0-based (x, y, z). The center of a cube is symmetric
# under an axis swap, so the non-cubic points are what catch a bad stride.
HOT_CASES = (
    (16, 16, 16, 8, 8, 8),
    (16, 17, 18, 4, 5, 6),
    (16, 16, 16, 1, 1, 1),
    (16, 17, 18, 14, 15, 16),
)
