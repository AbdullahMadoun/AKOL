// Signature of the kernel. Do not change this file: the judge uses its own copy.
#pragma once

// Advance U and V by `steps` time steps on a periodic grid (see spec.md).
// u_in, v_in: ny*nx float64 values, read-only; cell (i, j) at i*nx + j.
// u_out, v_out: receive the fields after the last step.
void lagged_cross_diffusion(const double* u_in, const double* v_in, double* u_out, double* v_out,
                            long long nx, long long ny, long long steps,
                            double Du, double Dv, double F, double k, double dt, double chi);
