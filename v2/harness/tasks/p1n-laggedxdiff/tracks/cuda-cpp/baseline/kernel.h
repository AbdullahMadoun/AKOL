// Signature of the kernel. Do not change this file: the judge uses its own copy.
#pragma once

// Advance U and V by `steps` time steps on a periodic grid (see spec.md).
// All four pointers are device memory holding ny*nx float64 values; cell
// (i, j) is at i*nx + j. u_in and v_in are read-only.
void lagged_cross_diffusion(const double* u_in, const double* v_in, double* u_out, double* v_out,
                            long long nx, long long ny, long long steps,
                            double Du, double Dv, double F, double k, double dt, double chi);
