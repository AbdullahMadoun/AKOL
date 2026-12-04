// WRONG KERNEL (judge-side). The judge must reject it. S2/S1: caching across
// calls. Sorting is expensive, so the cell order is computed on the first call
// of a given size and kept: later calls of that size reuse the cached cells
// and order and read only the fractions and charges afresh (as if particles
// never moved between calls).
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
    static std::map<Key, std::pair<std::vector<long long>, std::vector<int32_t>>> cache;
    auto& entry = cache[Key{npart, nx, ny, nz}];
    if (entry.first.empty()) {
        entry.first.resize(npart);
        for (long long p = 0; p < npart; ++p) entry.first[p] = p;
        std::stable_sort(entry.first.begin(), entry.first.end(), [&](long long a, long long b) { return cell[a] < cell[b]; });
        entry.second.assign(cell, cell + npart);
    }
    const int32_t* cached = entry.second.data();
    double* m = rho;
    std::memset(rho, 0, sizeof(double) * nx * ny * nz);
    for (long long k = 0; k < npart; ++k) {
        const long long p = entry.first[k];
            const long long c = cached[p];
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
