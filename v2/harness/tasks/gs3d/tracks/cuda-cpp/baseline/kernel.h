// Signature of the kernel. Do not change this file: the judge uses its own copy.
#pragma once

// Advance U and V by `steps` Gray-Scott time steps (see spec.md).
// All four pointers are device memory holding nx*ny*nz float64 values;
// cell (x,y,z) is at x + nx*(y + ny*z). u_in and v_in are read-only.
void gray_scott_3d(const double* u_in, const double* v_in, double* u_out, double* v_out,
                   long long nx, long long ny, long long nz, long long steps,
                   double Du, double Dv, double F, double k, double dt, double dx);
