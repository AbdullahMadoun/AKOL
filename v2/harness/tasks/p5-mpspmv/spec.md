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
