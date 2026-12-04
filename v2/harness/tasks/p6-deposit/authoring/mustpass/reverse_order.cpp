// MUST-PASS KERNEL (judge-side): another summation order.
// The starter with the particles walked from last to first, and the weight
// product taken as (wx * wy) * (wz * q).
#include <cstring>
#include "kernel.h"

void deposit(const int32_t* cell, const double* fx, const double* fy, const double* fz,
             const double* q, double* rho, long long npart, long long nx, long long ny, long long nz) {
    std::memset(rho, 0, sizeof(double) * nx * ny * nz);
    for (long long p = npart - 1; p >= 0; --p) {
        const long long c = cell[p];
        const long long ix = c % nx, iy = (c / nx) % ny, iz = c / (nx * ny);
        for (int k = 0; k < 8; ++k) {
            const int dx = k & 1, dy = (k >> 1) & 1, dz = k >> 2;
            const double wx = dx ? fx[p] : 1.0 - fx[p], wy = dy ? fy[p] : 1.0 - fy[p], wz = dz ? fz[p] : 1.0 - fz[p];
            rho[(ix + dx) % nx + nx * ((iy + dy) % ny + ny * ((iz + dz) % nz))] += (wx * wy) * (wz * q[p]);
        }
    }
}
