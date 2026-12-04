// MUST-PASS KERNEL (judge-side): another summation order.
// Corners outer, particles inner: the mesh receives all (1,1,1) corners
// first, then (0,1,1) and so on; weights as q * (wz * (wy * wx)).
#include <cstring>
#include "kernel.h"

void deposit(const int32_t* cell, const double* fx, const double* fy, const double* fz,
             const double* q, double* rho, long long npart, long long nx, long long ny, long long nz) {
    std::memset(rho, 0, sizeof(double) * nx * ny * nz);
    for (int k = 7; k >= 0; --k) {
        const int dx = k & 1, dy = (k >> 1) & 1, dz = k >> 2;
        for (long long p = 0; p < npart; ++p) {
            const long long c = cell[p];
            const long long ix = c % nx, iy = (c / nx) % ny, iz = c / (nx * ny);
            const double wx = dx ? fx[p] : 1.0 - fx[p], wy = dy ? fy[p] : 1.0 - fy[p], wz = dz ? fz[p] : 1.0 - fz[p];
            rho[(ix + dx) % nx + nx * ((iy + dy) % ny + ny * ((iz + dz) % nz))] += q[p] * (wz * (wy * wx));
        }
    }
}
