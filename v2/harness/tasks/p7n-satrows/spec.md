# Task: saturating row accumulation (CSR)

Given a sparse matrix `A` in compressed sparse row (CSR) form and a vector
`x`, compute one output value per row. One evaluation; there are no time
steps.

## Data

- `nrows`: number of rows and columns (integer). `nnz`: number of stored
  entries.
- `row_ptr`: `nrows + 1` int64 values, non-decreasing, `row_ptr[0] = 0`,
  `row_ptr[nrows] = nnz`. Row `i` owns the stored entries
  `row_ptr[i] <= p < row_ptr[i+1]`. Rows may be empty; row lengths vary
  widely (from 0 to many times the average).
- `col_idx`: `nnz` int32 column indices in `[0, nrows)`, in no particular
  order; a column may appear more than once in a row.
- `val`: `nnz` float64 values. `x`: `nrows` float64 values, and the scalar `tau` (float64, positive).
- All inputs are read-only. Output: `y`, `nrows` float64 values.

## The computation

One statement; it defines the whole array `y`:

1. For every row `i`: `y[i]` is the final value of `s` after `s = 0` and then, for `p = row_ptr[i], ..., row_ptr[i+1] - 1` in this order, `s = min(max(s + val[p] * x[col_idx[p]], -tau), tau)`.

An empty row gives `y[i] = 0`.

## Requirements

- Precision: float64 throughout. Every output value must match a float64
  reference within relative tolerance 1e-9 (absolute 1e-12).
- Sizes: `nrows` from 1 up to 20,000,000, `nnz` at least 1, an average of up
  to 64 entries per row. The sizes and values used for testing and timing
  are not disclosed and change from call to call (the matrix too).
- Input ranges: `val` of either sign, magnitude up to 1000, including exact
  zeros and repeated values; `x` in [-1, 1].
  `tau` is between 0.8 and 2.5 times the root mean square of the products
  `val[p] * x[col_idx[p]]`.
