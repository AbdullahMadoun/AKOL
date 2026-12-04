# Your task

The file `kernel.cpp` in the current directory is a naive but correct
implementation of a compute kernel. Make it as fast as you can while keeping
it correct. You have one session.

# Task: sparse lower-triangular solve (forward substitution)

Given a sparse lower-triangular matrix `L` in compressed sparse row (CSR)
form and a vector `b`, compute the vector `x` with `L x = b`. One solve per
call; there are no time steps.

## Data

- `n`: number of rows and columns (integer). `nnz`: number of stored
  entries.
- `row_ptr`: `n + 1` int64 values, increasing, `row_ptr[0] = 0`,
  `row_ptr[n] = nnz`. Row `i` owns the stored entries
  `row_ptr[i] <= p < row_ptr[i+1]`; every row has at least one (its
  diagonal).
- `col_idx`: `nnz` int32 column indices. Within a row they are strictly
  increasing, and the last stored entry of row `i` is the diagonal
  (`col_idx[row_ptr[i+1] - 1] = i`). All other entries of row `i` have
  columns `j < i`. A row may have no entry besides its diagonal.
- `val`: `nnz` float64 values. `b`: `n` float64 values.
- All inputs are read-only. Output: `x`, `n` float64 values.

## The computation

One statement; it defines the whole array `x`:

1. For every row `i`, in an order where each `x[j]` with `j` in row `i` is
   already final: `x[i] = (b[i] - sum over the off-diagonal entries p of row i of val[p] * x[col_idx[p]]) / val[diag_i]`,
   where `diag_i = row_ptr[i+1] - 1`.

Row `i` therefore depends on every row `j` it stores; the rows that can be
computed at the same time form "levels" (rows whose dependencies are all in
earlier levels). Any order or schedule that respects the dependencies, and
any order of summation inside a row, is allowed.

## Requirements

- Precision: float64 throughout. Every output value must match a float64
  reference within `|x - x_ref| <= 1e-10 + 1e-10 * |x_ref|`. No NaN or Inf.
- Sizes: `n` from 1 up to 4,000,000; on average up to 16 stored entries per
  row; a single row can hold up to 20,000 entries. The sizes used for
  testing and timing are not disclosed and change from call to call.
- The matrix, not only `b`, changes on every call, and so does its
  dependency structure. Across calls the structure varies widely: the
  longest dependency chain ranges from a handful of rows to a large
  fraction of `n`, levels range from a few rows to a large fraction of `n`,
  and some rows may be read by very many others. Any analysis of the
  matrix (levels, orderings, schedules) must be done inside the call and is
  part of the timed work; nothing can be carried from one call to the next.
- Input ranges: diagonal values in [0.5, 2]; off-diagonal values negative,
  and in every row with off-diagonal entries their absolute values add up
  to the diagonal value (L is not strictly diagonally dominant). `b` is
  either uniform in [-1, 1] or mostly zero with sparse entries of size up
  to 1000. The exact solution is well conditioned for forward
  substitution: a correct float64 solve in any summation order is far
  inside the tolerance.
- Timing: each call is timed as a whole (wall clock), including any
  analysis of the matrix.

# Language and build

Language: C++17. Edit only `kernel.cpp`; it must define the function declared
in `kernel.h` (do not change the signature). The judge builds with:

    clang++ -O2 -std=c++17 -pthread -o candidate <judge driver> kernel.cpp

on an Apple-silicon CPU (arm64, NEON, 10 cores: 4 performance, 6
efficiency). You may use the C++ standard library, including `<thread>`,
`<atomic>` and `<mutex>`, and compiler pragmas, attributes and intrinsics.
The compiler flags are fixed. All work must be finished when the call
returns; idle threads kept between calls (a pool) are allowed. Nothing
computed in one call can be reused in the next: the matrix changes on every
call. You
can compile `kernel.cpp` yourself in the workspace to try things; you have
no test or benchmark code from the judge.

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

Each `./bench run` and `./bench submit` times your code on 4 hidden input
regimes (the same function, different input sizes or distributions; which
ones is not disclosed). The feedback lists the speedup per regime under the
labels regime 1 to regime 4, always in the same order. A submission is
correct only if it is correct in every regime. Its score is the geometric
mean over the regimes of max(1, speedup in that regime): a regime where you
are slower than the baseline counts as 1.0 there. Your score for the session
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
