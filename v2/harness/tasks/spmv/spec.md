# Task: repeated sparse matrix-vector product (CSR)

Given a sparse matrix `A` in compressed sparse row (CSR) form, two vectors
`x0` and `b`, and a scalar `beta`, apply this update `steps` times, starting
from `x = x0`:

    x_new[i] = sum over p in [row_ptr[i], row_ptr[i+1]) of  val[p] * x[col_idx[p]]
               + sign * beta * b[i]                          for every row i

`sign` is `+1` in the first step and changes at every step: `+1, -1, +1, ...`
(step number `s = 0, 1, 2, ...` uses `+1` when `s` is even and `-1` when `s`
is odd). Every row uses only values of `x` from before the step. Every step
must be computed: the iteration does not settle.

## Data

- `nrows`: number of rows and columns (integer). `nnz`: number of stored entries.
- `row_ptr`: `nrows + 1` int64 values, non-decreasing, `row_ptr[0] = 0`,
  `row_ptr[nrows] = nnz`. Every row has at least one entry; row lengths vary
  widely (from 1 to many times the average).
- `col_idx`: `nnz` int32 column indices in `[0, nrows)`, non-decreasing within
  a row (a column can appear more than once in a row; such entries add),
  otherwise unstructured (no bands, no blocks).
- `val`: `nnz` float64 values. `x0`, `b`: `nrows` float64 values.
- `beta` (float64) and `steps` (integer) are scalars.
- All inputs are read-only. Output: `x_out`, `nrows` float64 values, the
  vector after `steps` updates.

## Requirements

- Precision: float64 throughout. The output must match a float64 reference
  within relative tolerance 1e-9 (absolute 1e-12), plus, per row, what
  summing in another order can change: `2 * (steps + 1) * (n + 2) * u * S`,
  where `n` is the row's number of entries, `u = 2^-53` and `S` is the sum
  of `|val[p]| * |x[col_idx[p]]|` over the row in the last update plus
  `beta * |b[i]|`. Any summation order is accepted.
- Sizes: `nrows` up to 20,000,000, an average of up to 64 entries per row,
  `steps` from 1 up to 1000. The sizes and values used for testing and timing
  are not disclosed and change from call to call (the matrix too).
- Input ranges: the squares of the values in each row of `val` sum to at most
  1 (signs are mixed; the absolute values of a row can sum to more than 1);
  `x0` and `b` are in [-1, 1]; `beta` is in [0.1, 1].
