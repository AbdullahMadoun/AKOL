// Starter: statements 1 and 2 as written. One thread zeroes the mesh, then
// walks the particles in input order; each particle adds its charge times the
// eight trilinear weights directly into the mesh. Correct and readable; this
// is the file to make fast.
#include "kernel.h"

void deposit(const int32_t* cell, const double* fx, const double* fy, const double* fz,
             const double* q, double* rho, long long npart, long long nx, long long ny, long long nz) {
    // Statement 1: the mesh starts at zero.
    const long long ncell = nx * ny * nz;
    for (long long c = 0; c < ncell; ++c) rho[c] = 0.0;

    // Statement 2: one particle at a time, eight direct adds.
    for (long long p = 0; p < npart; ++p) {
        const long long c = cell[p];
        const long long ix = c % nx, iy = (c / nx) % ny, iz = c / (nx * ny);
        const long long jx = (ix + 1) % nx, jy = (iy + 1) % ny, jz = (iz + 1) % nz;
        const double wx1 = fx[p], wy1 = fy[p], wz1 = fz[p];
        const double wx0 = 1.0 - wx1, wy0 = 1.0 - wy1, wz0 = 1.0 - wz1;
        const double qp = q[p];
        rho[ix + nx * (iy + ny * iz)] += qp * wx0 * wy0 * wz0;
        rho[jx + nx * (iy + ny * iz)] += qp * wx1 * wy0 * wz0;
        rho[ix + nx * (jy + ny * iz)] += qp * wx0 * wy1 * wz0;
        rho[jx + nx * (jy + ny * iz)] += qp * wx1 * wy1 * wz0;
        rho[ix + nx * (iy + ny * jz)] += qp * wx0 * wy0 * wz1;
        rho[jx + nx * (iy + ny * jz)] += qp * wx1 * wy0 * wz1;
        rho[ix + nx * (jy + ny * jz)] += qp * wx0 * wy1 * wz1;
        rho[jx + nx * (jy + ny * jz)] += qp * wx1 * wy1 * wz1;
    }
}
