# Your task

The file `kernel.cpp` in the current directory is a naive but correct
implementation of a compute kernel. Make it as fast as you can while keeping
it correct. You have one session.

# Task: block-sparse matrix-vector products within an error budget

You get a square block-sparse matrix `A` (8 x 8 blocks, float64 values), an
absolute error budget `tau`, and a chain of `R` vectors to multiply by `A`.
You may store `A` in lower precision, as long as the error of every output
stays within `tau` for **every** input vector with entries in [-1, 1], not
only for the vectors you are given. One call does the whole job: choose and
build the stored matrix once, then compute the `R` products.

## Data

- `nbr`: number of block rows (and block columns). The matrix has
  `n = 8 * nbr` rows and columns.
- `block_ptr`: `nbr + 1` int64 values, non-decreasing, `block_ptr[0] = 0`.
  Block row `bi` owns the stored blocks `block_ptr[bi] <= p < block_ptr[bi+1]`.
  Every block row has at least one block.
- `block_col`: one int32 block column in `[0, nbr)` per stored block,
  ascending within a block row; a block column may repeat within a block row.
- `val`: `64 * block_ptr[nbr]` float64 values. Block `p` is
  `val[64*p .. 64*p+63]`, row-major: entry `(ii, jj)` (0 <= ii, jj < 8) is
  `val[64*p + 8*ii + jj]`, at matrix row `8*bi + ii` and matrix column
  `8*block_col[p] + jj`.
- `tau`: the absolute error budget per output (float64, > 0).
- `z`: `R * n` float64 values in [-1, 1]; vector `k` is `z[k*n .. k*n+n-1]`.
- All inputs are read-only. Outputs: `y` (`R * n` float64, laid out like
  `z`) and `fmt` (two float64 per stored block, `2 * block_ptr[nbr]`
  values; the judge reads it as an array of shape `(number of blocks, 2)`:
  `fmt[2*p]` is the format code of block `p`, `fmt[2*p+1]` its scale; see
  statement 1). Every output value must be finite (no NaN or Inf), the
  scale of codes 0, 3 and 4 included.
- The contents of the output buffers on entry are unspecified (the judge
  may fill them with anything); write every value.

Scalar row `i` (block row `bi = i / 8`, `ii = i % 8`) holds, for every block
`p` of block row `bi`, the 8 entries `val[64*p + 8*ii + jj]`.

## The computation

1. Choose a format for every stored block `p` and write it to `fmt`. The
   format fixes the stored value `s[q]` of every entry `q` of the block,
   with `a = val[q]`:

   | code | format | stored value `s[q]` |
   |---|---|---|
   | 0 | dropped | `0` |
   | 1 | 8-bit integer | `c * scale`, `c = clamp(rint(a / scale), -127, 127)` |
   | 2 | 16-bit integer | `c * scale`, `c = clamp(rint(a / scale), -32767, 32767)` |
   | 3 | float32 | `a` rounded to float32 (to nearest, ties to even) |
   | 4 | float64 | `a` |

   `rint` rounds to the nearest integer, ties to even; `a / scale` and
   `c * scale` are float64 operations. For codes 1 and 2, `scale` must be
   finite and positive (a power of two makes `c * scale` exact); for the
   other codes its value is ignored (but it must still be finite, like
   every output). The matrix `S` of these stored values must
   satisfy, for every scalar row `i`: the sum over the row's stored entries
   of `|s[q] - val[q]|` is at most `tau`. (This sum is exactly the largest
   possible `|(S x)_i - (A x)_i|` over all `x` with every `|x_j| <= 1`, so it
   is how the bound is guaranteed for every such `x`. Code 4 for every block
   always satisfies it.)
2. Set `x_0 = z_0`.
3. For `k = 0, ..., R-1`: `y_k[i] = sum over the stored entries q of row i of s[q] * x_k[column of q]`.
4. For `k = 0, ..., R-2`: `x_{k+1}[j] = 0.5 * z_{k+1}[j] + 0.5 * sign(y_k[j])`, where
   `sign` is +1 for a positive value, -1 for a negative value and 0 for zero.

## How correctness is judged

The judge checks all three, for every row and every product:

- **Stored matrix.** The judge builds `S` from `fmt` by the table of
  statement 1; the row sums of statement 1, computed exactly, are at most
  `tau * (1 + 1e-9)`. A code outside 0-4, or a scale that is not finite and
  positive where one is needed, fails.
- **Products.** Each `y_k[i]` equals `(S x_k)_i` computed in float64
  arithmetic, in any order of the additions: within
  `1e-12 * sum |s[q]| * |x_k[column of q]|`. Here `x_k` is rebuilt by the
  judge from your own `y_{k-1}` by statement 4, so the products depend on
  each other.
- **Error on the vectors seen.** `|y_k[i] - (A x_k)_i|` is at most
  `tau * (1 + 1e-9) + 1e-12 * sum |s[q]| * |x_k[column of q]|`.

So the formats you export must describe exactly the matrix your products
multiply by, and the products must be carried out in float64 (vector values
are not rounded). How you hold `S` in memory between statement 1 and the
products is up to you (any packing, order or layout), as long as the values
are those of the table. Values that convert exactly to float64 (an integer
times a power of two, a float32 value) can be multiplied in float64
directly. A dropped block is never read.

## Requirements

- Sizes: `nbr` from 1 up to 500,000; on average up to 64 blocks per block
  row, and at most 1,024 blocks in any block row (so a scalar row has at
  most 8,192 stored entries); `R` from 1 up to 100. Entries of `val` have either sign and magnitude
  up to 1e6; `tau` is between 1e-8 and 1e-4.
- The magnitudes of the blocks relative to `tau` differ between matrices,
  between block rows and between blocks of one block row. For some matrices
  a low precision is enough everywhere, for some nowhere, for some only in
  parts. The sizes, values and `tau` used for testing and timing are not
  disclosed and change from call to call (the matrix too).
- What is timed: one whole call (choosing the formats, writing `fmt`,
  building whatever you store, and all `R` products). The scored calls are
  on matrices much larger than the CPU caches; some use a chain of a few
  tens of products, some a single product (`R = 1`).
- Memory (buffers, work arrays) and threads may be kept from one call to
  the next; results, or anything computed from one call's inputs (formats,
  packed matrices, products), may not: each call must compute its answer
  from the inputs of that call. The judge gives different inputs to every
  call, including calls of the same size.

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

You have **60 steps**. One step is one command you run, of any kind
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
