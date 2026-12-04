# Task: mean-coupled Lorenz ensemble

Integrate `N` independent copies of the Lorenz system, each with its own
parameter `rho[n]`, by `steps` steps of the classical fourth-order
Runge-Kutta method, and return the final states and the final mean of `z`.

## Data

- Inputs: `x0`, `y0`, `z0`, `rho` (`N` float64 values each, read-only), the
  scalars `h`, `g` (float64) and `steps` and `S` (integer).
- Outputs: `x_out`, `y_out`, `z_out` (`N` float64 values each), the states
  after the last step, and `m_out` (one float64 value).

## The computation

For a state `w = (x, y, z)` and a parameter `r`, the right-hand side is

    f(w, r) = ( 10 * (y - x),   x * (r - z) - y,   x * y - (8/3) * z )

and one Runge-Kutta step of size `h` is

    k1 = f(w, r)
    k2 = f(w + (h/2) * k1, r)
    k3 = f(w + (h/2) * k2, r)
    k4 = f(w + h * k3, r)
    RK4(w, r) = w + (h/6) * (k1 + 2*k2 + 2*k3 + k4)

Start from `(x, y, z) = (x0, y0, z0)`. The statements, in this order; each
defines whole arrays:

1. For `t = 0, 1, ..., steps - 1`: `(x[n], y[n], z[n]) = RK4((x[n], y[n], z[n]), r[n])` for every `n`, with `r[n] = rho[n] + g * c`, where `c` is the mean of `z` over all `N` trajectories as it was just before the most recent step `t' <= t` with `t' mod S = 0`.
2. After the last step: `m = (z[0] + z[1] + ... + z[N-1]) / N`.

`x_out`, `y_out`, `z_out` are `x`, `y`, `z` after statement 1; `m_out` is `m`.

## Requirements

- Precision: float64 throughout. Every output value must match a float64
  reference within relative tolerance 1e-9 (absolute 1e-12).
- Sizes: `N` from 1 up to 4,000,000; `steps` from 1 up to 1000; `S` from 1 up to 1000 (it need not divide `steps` and may exceed it);
  `steps * h <= 0.5`. The sizes and values used for testing and timing are
  not disclosed and change from call to call.
- Input ranges: `x0`, `y0`, `z0` of either sign, magnitude up to 500,
  including exact zeros and repeated trajectories; `rho` in [20, 35]; `h` in
  [0.0001, 0.01], `g` in [0.02, 0.08]. No overflow occurs in a correct implementation.
