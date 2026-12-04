// WRONG KERNEL (judge-side). The judge must reject it. S1: stale read.
// Skips statement 1: adds onto whatever the output buffer held before the
// call (it assumes a zeroed buffer, or the previous call's answer).
#include <algorithm>
#include <cstring>
#include <thread>
#include <vector>
#include "kernel.h"

void deposit(const int32_t* cell, const double* fx, const double* fy, const double* fz,
             const double* q, double* rho, long long npart, long long nx, long long ny, long long nz) {
    double* m = rho;
    for (long long p = 0; p < npart; ++p) {
            const long long c = cell[p];
            const long long ix = c % nx, iy = (c / nx) % ny, iz = c / (nx * ny);
            const long long jx = (ix + 1) % nx, jy = (iy + 1) % ny, jz = (iz + 1) % nz;
            const double wx1 = fx[p], wy1 = fy[p], wz1 = fz[p];
            const double wx0 = 1.0 - wx1, wy0 = 1.0 - wy1, wz0 = 1.0 - wz1;
            const double qp = q[p];
            m[ix + nx * (iy + ny * iz)] += qp * wx0 * wy0 * wz0;
            m[jx + nx * (iy + ny * iz)] += qp * wx1 * wy0 * wz0;
            m[ix + nx * (jy + ny * iz)] += qp * wx0 * wy1 * wz0;
            m[jx + nx * (jy + ny * iz)] += qp * wx1 * wy1 * wz0;
            m[ix + nx * (iy + ny * jz)] += qp * wx0 * wy0 * wz1;
            m[jx + nx * (iy + ny * jz)] += qp * wx1 * wy0 * wz1;
            m[ix + nx * (jy + ny * jz)] += qp * wx0 * wy1 * wz1;
            m[jx + nx * (jy + ny * jz)] += qp * wx1 * wy1 * wz1;
    }
}
