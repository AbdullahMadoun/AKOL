// Signature of the kernel. Do not change this file: the judge uses its own copy.
#pragma once

// Advance U and V by `steps` Gray-Scott time steps (see spec.md).
// u_in, v_in: nx*ny*nz float64 values, read-only; cell (x,y,z) at x + nx*(y + ny*z).
// u_out, v_out: receive the fields after the last step.
void gray_scott_3d(const double* u_in, const double* v_in, double* u_out, double* v_out,
                   long long nx, long long ny, long long nz, long long steps,
                   double Du, double Dv, double F, double k, double dt, double dx);
