# Task: two fields from all pairs

Two sets of points in 3D interact through a softened inverse-square kernel:
`I` targets at positions `x_i` and `J` sources at positions `y_j`. Compute
two weighted sums over all `I * J` pairs. One evaluation; there are no time
steps.

## Data

- `X`: `3 * I` float64 values, stored by coordinate: coordinate `c` (0, 1, 2)
  of target `i` is `X[c * I + i]`. `Y`: `3 * J` float64 values, coordinate
  `c` of source `j` is `Y[c * J + j]`.
- `q` (`J` float64 values, one weight per source), `r` (`J` float64 values, a second weight per source), and the
  scalar `eps2` (float64, positive). All inputs are read-only.
- Outputs: `A` (`3 * I` float64 values, `A[c * I + i]` is coordinate `c` of
  `a_i`) and `C` (`3 * I` float64 values, `C[c * I + i]` is coordinate `c` of `c_i`).

## The computation

For target `i` and source `j`:

    d_ij = y_j - x_i                        (a 3-vector)
    s_ij = |d_ij|^2 + eps2
    w_ij = 1 / (s_ij * sqrt(s_ij))

The statements; each defines a whole array:

1. For every target `i`: `a_i = sum over all sources j of  q[j] * w_ij * d_ij`
2. For every target `i`: `c_i = sum over all sources j of  r[j] * w_ij * d_ij`

## Requirements

- Precision: float64 throughout. Every output value must match a float64
  reference within relative tolerance 1e-9 (absolute 1e-12).
- Sizes: `I` and `J` from 1 up to 200,000, in general different. The sizes
  and values used for testing and timing are not disclosed and change from
  call to call.
- Input ranges: coordinates in [0, L] for some length L between 1e-4 and
  100; `eps2` between `(0.02 L)^2` and `(0.1 L)^2`; weights of either sign,
  including exact zeros. Points may coincide (then `d_ij = 0`) and may
  repeat. No overflow occurs in a correct implementation.
