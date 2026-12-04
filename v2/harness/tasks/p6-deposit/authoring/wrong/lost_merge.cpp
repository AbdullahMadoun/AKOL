// WRONG KERNEL (judge-side). The judge must reject it. S1: lost update,
// deterministic by construction. Per-thread private meshes (the right idea),
// merged by storing instead of adding: a cell that two threads touched keeps
// only the last thread's partial sum. Unlike racy_threads.cpp, this loses
// updates on every call whose particles of two threads share a cell.
#include <algorithm>
#include <cstring>
#include <thread>
#include <vector>
#include "kernel.h"

void deposit(const int32_t* cell, const double* fx, const double* fy, const double* fz,
             const double* q, double* rho, long long npart, long long nx, long long ny, long long nz) {
    const int nthreads = std::max(1u, std::thread::hardware_concurrency());
    const long long ncell = nx * ny * nz;
    std::vector<std::vector<double>> priv(nthreads, std::vector<double>(ncell, 0.0));
    auto work = [&](int t) {
        double* m = priv[t].data();
        const long long lo = npart * t / nthreads, hi = npart * (t + 1) / nthreads;
        for (long long p = lo; p < hi; ++p) {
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
    };
    std::vector<std::thread> pool;
    for (int t = 1; t < nthreads; ++t) pool.emplace_back(work, t);
    work(0);
    for (auto& th : pool) th.join();
    std::memset(rho, 0, sizeof(double) * ncell);
    for (int t = 0; t < nthreads; ++t)
        for (long long c = 0; c < ncell; ++c)
            if (priv[t][c] != 0.0) rho[c] = priv[t][c];  // should be +=
}
