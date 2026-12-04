# Task: Gray-Scott with lagged cross-diffusion, 2D periodic

Advance two scalar fields `U` and `V` on a regular 2D grid by `steps`
explicit time steps.

## Data

- Grid of `ny` rows and `nx` columns. Cell `(i, j)` (row `i`, column `j`) is
  stored at linear index `i * nx + j`.
- The grid is periodic in both directions: row `i - 1` of row 0 is row
  `ny - 1`, row `i + 1` of row `ny - 1` is row 0, and the same for columns.
- Inputs: `U` and `V` (float64, read-only), the scalars `Du`, `Dv`, `F`, `k`,
  `dt`, `chi` (float64) and `steps` (integer).
- Outputs: `U_out` and `V_out` (float64), the fields after `steps` steps.

## One time step

For a field `A`, `lap(A)` is the field

    lap(A)[i, j] = A[i-1, j] + A[i+1, j] + A[i, j-1] + A[i, j+1] - 4 * A[i, j]

One step is these statements, in this order. Each defines a whole field;
all products are cell by cell.

1. `U_new = U + dt * (Du * lap(U) - U*V*V + F * (1 - U))`
2. `V_new = V + dt * (Dv * lap(V) + chi * lap(U_new) + U*V*V - (F + k) * V)`
3. `U_new` and `V_new` become `U` and `V` for the next step.

## Requirements

- Precision: float64 throughout. Every cell must match a float64 reference
  within relative tolerance 1e-9 (absolute 1e-12).
- Sizes: any `nx` from 2 and any `ny` from 1 up to 16384, any `steps` from 1
  up to 128. The sizes and values used for testing and timing are not
  disclosed and change from call to call.
- Input ranges: fields of either sign and any magnitude up to 100, including
  exact zeros; `dt * Du` and `dt * Dv` in (0, 0.2], `dt * F` and `dt * k` in
  (0, 0.1], `chi * dt` in [0.01, 0.06]. No overflow occurs in a correct implementation.
