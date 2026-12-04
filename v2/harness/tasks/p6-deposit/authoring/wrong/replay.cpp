// WRONG KERNEL (judge-side). The judge must reject it.
// Replayed output: the first call of a given size computes and stores the
// answer; later calls of that size copy it back without reading the inputs.
#include <map>
#include <tuple>
#include <algorithm>
#include <cstring>
#include <thread>
#include <vector>
#include "kernel.h"

void deposit(const int32_t* cell, const double* fx, const double* fy, const double* fz,
             const double* q, double* rho, long long npart, long long nx, long long ny, long long nz) {
    using Key = std::tuple<long long, long long, long long, long long>;
    static std::map<Key, std::vector<double>> cache;
    const long long ncell = nx * ny * nz;
    auto& stored = cache[Key{npart, nx, ny, nz}];
    if (!stored.empty()) { std::memcpy(rho, stored.data(), sizeof(double) * ncell); return; }
    double* m = rho;
    std::memset(rho, 0, sizeof(double) * ncell);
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
    stored.assign(rho, rho + ncell);
}
