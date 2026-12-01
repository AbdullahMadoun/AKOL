# 3D Gray-Scott baseline

There is no 3D Gray-Scott notebook in the SC25 tutorial or in this tree. The
2D solver (`kernels/gray_scott/UPSTREAM.md`, JuliaParallel/julia-hpc-tutorial-sc25
`parts/gpu/gray-scott.ipynb`) is lifted to a 7-point stencil:

- same parameters: D_u=0.16, D_v=0.08, F=0.035, k=0.06, dt=1, dx=1
- same splitmix64 initial field, seed 20260918, then an 11³ cube of U=0.5, V=0.25
- two passes per step, because a block barrier does not order the next block
- ghosts on all six faces stay at their initial values
- x is contiguous: index `x + nx*y + nx*ny*z` (0-based outside Julia)

GPU launches use an 8×8×8 work group (512 threads). The feed term F*(1-U)
changes every interior cell on the first step, not only the six neighbors of
the seed. A candidate is correct when it matches this baseline in Float64.
