// WRONG KERNEL (judge-side). The judge must reject it. S1: halo off by one.
// Corners past the upper face of the mesh are dropped instead of wrapped to
// the lower face (the periodic seam is ignored).
#include <algorithm>
#include <cstring>
#include <thread>
#include <vector>
#include "kernel.h"

void deposit(const int32_t* cell, const double* fx, const double* fy, const double* fz,
             const double* q, double* rho, long long npart, long long nx, long long ny, long long nz) {
    std::memset(rho, 0, sizeof(double) * nx * ny * nz);
    for (long long p = 0; p < npart; ++p) {
        const long long c = cell[p];
        const long long ix = c % nx, iy = (c / nx) % ny, iz = c / (nx * ny);
        const double w1[3] = {fx[p], fy[p], fz[p]};
        for (int k = 0; k < 8; ++k) {
            const long long dx = k & 1, dy = (k >> 1) & 1, dz = k >> 2;
            if (ix + dx >= nx || iy + dy >= ny || iz + dz >= nz) continue;
            const double w = q[p] * (dx ? w1[0] : 1.0 - w1[0]) * (dy ? w1[1] : 1.0 - w1[1]) * (dz ? w1[2] : 1.0 - w1[2]);
            rho[(ix + dx) + nx * ((iy + dy) + ny * (iz + dz))] += w;
        }
    }
}
