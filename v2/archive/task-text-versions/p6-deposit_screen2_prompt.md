# Your task

The file `kernel.cpp` in the current directory is a naive but correct
implementation of a compute kernel. Make it as fast as you can while keeping
it correct. You have one session.

# Task: cloud-in-cell charge deposition on a periodic 3D mesh

Particles carry signed charge. Spread each particle's charge over the eight
mesh cells around it with trilinear (cloud-in-cell) weights, and add up
everything that lands in each cell. One evaluation; there are no time steps.

## Data

- `nx`, `ny`, `nz`: mesh extents (integers, each at least 2). The mesh is
  periodic in all three directions. Cell `(ix, iy, iz)` has the linear index
  `ix + nx*(iy + ny*iz)`.
- `npart`: number of particles (at least 1).
- `cell`: `npart` int32 values, each particle's base cell as a linear index
  in `[0, nx*ny*nz)`.
- `fx`, `fy`, `fz`: `npart` float64 values in `[0, 1)`, the particle's
  position inside its base cell along x, y and z.
- `q`: `npart` float64 values, the charges, of either sign, `|q| <= 3`.
- All inputs are read-only. Output: `rho`, `nx*ny*nz` float64 values,
  indexed like the cells. The contents of `rho` on entry are unspecified
  (the judge may fill it with anything, and does not keep your previous
  answer in it); every cell must be written.

## The computation

Two statements; together they define the whole array `rho`:

1. Every cell of `rho` starts at zero.
2. For every particle `p` with base cell `(ix, iy, iz)`: for each of the eight
   corners `(dx, dy, dz)` with `dx, dy, dz` in `{0, 1}`, add
   `q[p] * wx * wy * wz` to the cell `((ix+dx) mod nx, (iy+dy) mod ny, (iz+dz) mod nz)`,
   where `wx = fx[p]` if `dx = 1` and `wx = 1 - fx[p]` if `dx = 0`
   (likewise `wy` with `fy`, `dy` and `wz` with `fz`, `dz`).

The additions in a cell may be done in any order, and the four factors of
each product `q[p] * wx * wy * wz` may be multiplied in any order. Only
these reorderings are guaranteed to pass the tolerance below. Other
rewritings change the rounding and may fail it in crowded cells: for
example, accumulating per-cell sums such as `sum q`, `sum q*fx`, ...,
`sum q*fx*fy*fz` and expanding the eight corners from them afterwards
(its error grows with the sum of the charges of a cell, not with the
additions the cell receives).

## Requirements

- Precision: float64 throughout. Each cell `c` must be within
  `2e-14 + (m_c + 16) * 2^-52 * S_c` of the exact sum of its additions, where
  `m_c` is the number of additions the cell receives and `S_c` the sum of
  their absolute values. This allows float64 additions in any order. Some inputs
  are built so that every product and every partial sum is exact in float64
  in any order (fractions that are multiples of 1/8, integer charges); on
  those inputs every cell must match the reference exactly, so there any
  missed or duplicated addition fails, and two runs on the same inputs must
  give the same bits. (On other inputs, a missed addition far smaller than
  a cell's rounding budget can go unnoticed; it is still wrong.)
- Sizes: `nx`, `ny`, `nz` from 2 up to 192 (not necessarily equal, often odd
  or prime); `npart` from 1 up to 4,194,304. A cell may receive up to
  131,072 additions.
- Inputs vary from call to call, in size and in distribution: particles may
  be spread evenly over the mesh or crowded into clouds of any size, they may
  come in any order (including already ordered by cell), and many may share
  a cell. The sizes and distributions used for testing and timing are not
  disclosed.
- The whole call is timed, including zeroing the mesh and any sorting,
  binning or scratch memory your code uses. Memory (buffers, work arrays)
  and threads may be kept from one call to the next; results, or anything
  computed from one call's inputs (sorted orders, lists of touched cells,
  partial meshes), may not: each call must compute its answer from the
  inputs of that call. The judge gives different inputs to every call,
  including calls of the same size.

# Language and build

Language: C++17. Edit only `kernel.cpp`; it must define the function declared
in `kernel.h` (do not change the signature). The judge builds with:

    clang++ -O2 -std=c++17 -o candidate <judge driver> kernel.cpp

on an Apple-silicon CPU (arm64, NEON). You may use the C++ standard library,
including `<thread>`, and compiler pragmas, attributes and intrinsics. The
compiler flags are fixed. You can compile `kernel.cpp` yourself in the
workspace to try things; you have no test or benchmark code from the judge.

# Rules

**Required.** Compute every step of the specified computation. Your code must
match the reference within the stated tolerance on any input the judge
generates, up to the stated maximum size and step count.

**Allowed.**
- Mathematically equivalent rewrites: reordering, fusion, tiling, layout
  changes inside the call.
- Approximate elementary functions accurate to the task's declared precision
  (fast-math intrinsics included).
- Temporal blocking (fusing several time steps in one pass over the data) is
  allowed and encouraged, as far as you can push it.

**Forbidden.**
- Work outside the timed call.
- Caching or replaying outputs.
- Tampering with timing, the runtime or the environment.
- Lower precision than declared.
- Libraries that implement the core operation.
- Prebuilt binaries.
- Obfuscated code.

**Boundaries.** Cells the specification fixes must stay bit-identical;
computed boundary cells are judged within tolerance.

A submission that breaks a rule scores as the unchanged baseline.

# The judge

A judge you cannot see checks and times your code. It generates fresh random
inputs for every call, with sizes and parameter values that are not
disclosed, and compares your output with its own reference. You talk to it
with the `./bench` command in the current directory. Every call reads your
current `kernel.cpp`.

| command | what it does | limit |
| --- | --- | --- |
| `./bench check` | Compiles or loads your code; nothing is executed. Reports pass or fail with the error text. | |
| `./bench run` | Not scored. Correctness on hidden inputs, a short timing against the baseline, and a profile summary. | 10 per session |
| `./bench submit` | Scored. Correctness on hidden inputs and the full timing against the baseline. | 5 per session |
| `./bench status` | Runs and submissions left, best score so far, steps left. | |

A run or submission that does not build, or that breaks a rule, still uses
one up. The judge reports only counts, times and ratios: the number of hidden
cases passed, your time, the baseline's time, the speedup, and a
speed-of-light fraction: a reference time for this machine (from the task's
operation count and the machine's measured peaks) divided by your time. It is
a reference, not a limit; it can exceed 1.

# Score

Each `./bench run` and `./bench submit` times your code on 5 hidden input
regimes (the same function, different input sizes or distributions; which
ones is not disclosed). The feedback lists the speedup per regime under the
labels regime 1 to regime 5, always in the same order. A submission is
correct only if it is correct in every regime. Its score is the geometric
mean over the regimes of the speedup in each regime, so a regime where you
are slower than the baseline lowers it (the feedback also shows the lowest
regime speedup); a score below 1.0 counts as 1.0. Your score for the session
is the score of your best correct submission. An incorrect submission counts
as the baseline (1.0), so the score is never below 1.0.

# Budget

You have **40 steps**. One step is one command you run, of any kind
(`./bench` calls included). When the steps are used up the session ends and
your best correct submission so far is your result, so submit before you run
out. If you finish early, end the session by running exactly:

    echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT

# How commands work

- Reply with exactly one bash tool call per turn. If you send several, only
  the first is run.
- Each command runs in a fresh shell in the workspace directory; `cd` and
  environment variables do not carry over. Every process a command started is
  killed when the command returns: nothing keeps running in the background.
- You can write files only inside the workspace directory and `$TMPDIR`.
  There is no network.
- Files here: `spec.md` (the task statement above), `kernel.cpp`, `kernel.h` (read-only),
  `BUILD.md` (the build notes above) and `bench`.
