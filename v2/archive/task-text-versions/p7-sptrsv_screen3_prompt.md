# Your task

The file `kernel.cpp` in the current directory is a naive but correct
implementation of a compute kernel. Make it as fast as you can while keeping
it correct. You have one session.

# Task: chained sparse lower-triangular solves (forward substitution)

Given a sparse lower-triangular matrix `L` in compressed sparse row (CSR)
form, a vector `b` and a chain of `R` step vectors `z`, solve `L x = b_k` for
`R` right-hand sides `b_0, ..., b_{R-1}` that are made one after another:
each `b_k` depends on the previous solution `x_{k-1}`, its first rows on the
last rows of `x_{k-1}`. The matrix is the same for all `R` solves of a call
(like a preconditioner applied many times).

## Data

- `n`: number of rows and columns (integer). `nnz`: number of stored
  entries. `R`: number of solves in the call. `m = (n + 3) / 4` (integer
  division): the number of chain rows, the rows `i = 4 j` for `0 <= j < m`.
- `row_ptr`: `n + 1` int64 values, increasing, `row_ptr[0] = 0`,
  `row_ptr[n] = nnz`. Row `i` owns the stored entries
  `row_ptr[i] <= p < row_ptr[i+1]`; every row has at least one (its
  diagonal).
- `col_idx`: `nnz` int32 column indices. Within a row they are strictly
  increasing, and the last stored entry of row `i` is the diagonal
  (`col_idx[row_ptr[i+1] - 1] = i`). All other entries of row `i` have
  columns `j < i`. A row may have no entry besides its diagonal.
- `val`: `nnz` float64 values. `b`: `n` float64 values.
- `z`: `R * m` float64 values in [-1, 1]; step `k` is `z[k*m .. k*m+m-1]`.
- All inputs are read-only. Outputs: `x` (`n` float64 values, the solution
  of the last step `x_{R-1}`) and `xs` (`R * m` float64 values, laid out like
  `z`: `xs[k*m + j] = x_k[4 j]`, the chain rows of every step, the last step
  included). The contents of the outputs on entry are unspecified (the judge
  may fill them with anything); every value must be written.

## The computation

For `k = 0, 1, ..., R - 1`, in this order:

1. The right-hand side `b_k`: `b_k[i] = b[i]` for every row that is not a
   chain row, and for the chain rows `i = 4 j`:
   `b_k[i] = (b[i] + 0.5 * z[k*m + j]) + 0.5 * sign(x_{k-1}[4 (m-1-j)])`,
   added in that order. Note the mirrored row: chain row `j` uses the
   previous step's chain row `m-1-j` (`xs[(k-1)*m + m-1-j]`), so the first
   rows of `b_k` need the last chain rows of `x_{k-1}`. `sign` is +1 for a
   positive value, -1 for a negative value and 0 for zero (either sign of
   zero), and the last term is left out for `k = 0`. The sign is that of the
   value you write to `xs` for step `k - 1`; the judge rebuilds `b_k` from
   your own `xs`, so near-zero values cannot make a correct kernel fail.
2. The solve: for every row `i`, in an order where each `x_k[j]` with `j` in
   row `i` is already final: `x_k[i] = (b_k[i] - sum over the off-diagonal entries p of row i of val[p] * x_k[col_idx[p]]) / val[diag_i]`,
   where `diag_i = row_ptr[i+1] - 1`.
3. Write `xs[k*m + j] = x_k[4 j]` for every `j`; after the last step write
   `x = x_{R-1}`.

Row `i` therefore depends on every row `j` it stores; the rows that can be
computed at the same time form "levels" (rows whose dependencies are all in
earlier levels). Any order or schedule that respects the dependencies, and
any order of summation inside a row, is allowed, and only these are
guaranteed to pass: the tolerance below leaves ample room for rounding in
any such order. Other algorithms (iterations, approximate or explicit
inverses of blocks, truncations) are not guaranteed to pass, because
`|L^-1|` can be large on these inputs. The solves of one call use the same
`L`, so anything computed from `L` (levels, orderings, schedules) may be
computed once per call and used by all `R` solves.

## How correctness is judged

For every step `k`, the judge rebuilds `b_k` from your `xs` of step `k - 1`
(statement 1) and solves `L x_k = b_k` in float64. Your `xs` of step `k`,
and at the last step your whole `x`, must match that solution within
`|x - x_ref| <= 1e-9 + 1e-9 * |x_ref|` per value. No NaN or Inf.

## Requirements

- Precision: float64 throughout.
- Sizes: `n` from 1 up to 4,000,000; on average up to 16 stored entries per
  row; a single row can hold up to 20,000 entries; `R` from 1 up to 64. The
  sizes used for testing and timing are not disclosed and change from call
  to call. The scored calls are on matrices larger than the CPU caches; most
  use a chain of a few tens of solves, some a single solve (`R = 1`).
- The matrix, not only `b` and `z`, changes on every call, and so does its
  dependency structure (`row_ptr` and `col_idx` included), even between
  calls of the same size. Across calls the structure varies widely: the
  longest dependency chain ranges from a handful of rows to a large
  fraction of `n`, levels range from a few rows to a large fraction of `n`,
  row lengths vary irregularly, and some rows may be read by very many
  others. Any analysis of the matrix (levels, orderings, schedules) must be
  done inside the call and is part of the timed work.
- Memory (buffers, work arrays) and threads may be kept from one call to
  the next; results, or anything computed from one call's inputs (levels,
  orderings, schedules, solutions), may not: each call must compute its
  answer from the inputs of that call. The judge gives different inputs to
  every call, including calls of the same size.
- Input ranges: diagonal values in [0.5, 2]; off-diagonal values negative,
  and in every row with off-diagonal entries their absolute values add up
  to the diagonal value (L is not strictly diagonally dominant). `b` is
  either uniform in [-1, 1] or mostly zero with sparse entries of size up
  to 1000. The exact solution is well conditioned for forward
  substitution: a correct float64 solve in any summation order stays well
  inside the tolerance (under a fifth of it on the deepest inputs).
- Timing: each call is timed as a whole (wall clock), including any
  analysis of the matrix and all `R` solves.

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
