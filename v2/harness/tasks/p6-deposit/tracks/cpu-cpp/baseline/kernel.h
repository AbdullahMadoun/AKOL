// Signature of the kernel. Do not change this file: the judge uses its own copy.
#pragma once

#include <cstdint>

// Cloud-in-cell deposition of particle charge on a periodic nx*ny*nz mesh
// (see spec.md). cell, fx, fy, fz, q: npart entries each. rho: nx*ny*nz
// entries, cell (ix, iy, iz) at index ix + nx*(iy + ny*iz).
void deposit(const int32_t* cell, const double* fx, const double* fy, const double* fz,
             const double* q, double* rho, long long npart, long long nx, long long ny, long long nz);
