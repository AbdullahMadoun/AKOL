# Task: 3D Gray-Scott reaction-diffusion

Advance two scalar fields `U` and `V` on a regular 3D grid by `steps`
explicit time steps.

## Data

- Grid of `nx * ny * nz` cells. Cell `(x, y, z)` is stored at linear index
  `x + nx * (y + ny * z)` (x is the contiguous axis).
- Inputs: `U` and `V` (float64, read-only), and the scalars `Du`, `Dv`, `F`,
  `k`, `dt`, `dx` (float64) and `steps` (integer).
- Outputs: `U_out` and `V_out` (float64), the fields after `steps` steps.

## One time step

For every **interior** cell (`0 < x < nx-1`, `0 < y < ny-1`, `0 < z < nz-1`),
using only values from before the step:

    lap(A) = (A[x-1,y,z] - 2*A[x,y,z] + A[x+1,y,z]) / dx
           + (A[x,y-1,z] - 2*A[x,y,z] + A[x,y+1,z]) / dx
           + (A[x,y,z-1] - 2*A[x,y,z] + A[x,y,z+1]) / dx

    dU = Du * lap(U) - U*V*V + F * (1 - U)
    dV = Dv * lap(V) + U*V*V - (F + k) * V

    U_new = U + dt * dU
    V_new = V + dt * dV

**Boundary cells** (any index equal to 0 or to its maximum) are fixed: they
keep their input values in every step, and in the output they must be
bit-identical to the input.

## Requirements

- Precision: float64 throughout. Interior cells must match a float64
  reference within relative tolerance 1e-9 (absolute 1e-12).
- Sizes: any `nx, ny, nz` from 3 up to 512 and any `steps` from 1 up to 1000.
  The sizes and parameter values used for testing and timing are not
  disclosed and change from call to call.
- Input ranges: `U` in [0, 1], `V` in [0, 0.5], `Du` and `Dv` in (0, 0.2],
  `F` and `k` in (0, 0.1], `dt` in (0, 0.5], `dx = 1`.
