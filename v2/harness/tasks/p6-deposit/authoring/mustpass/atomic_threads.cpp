// MUST-PASS KERNEL (judge-side): threads with atomic adds, so the order in a
// cell changes from run to run (not bitwise reproducible in the general
// family; exact in the exact family). This is the CPU form of the GPU
// starter (one owner per particle, eight atomic adds).
#include <algorithm>
#include <cstring>
#include <thread>
#include <vector>
#include "kernel.h"

static inline void atomic_add(double* target, double value) {
    double old;
    __atomic_load(target, &old, __ATOMIC_RELAXED);
    double want;
    do {
        want = old + value;
    } while (!__atomic_compare_exchange(target, &old, &want, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
}

void deposit(const int32_t* cell, const double* fx, const double* fy, const double* fz,
             const double* q, double* rho, long long npart, long long nx, long long ny, long long nz) {
    const int nthreads = std::max(1u, std::thread::hardware_concurrency());
    std::memset(rho, 0, sizeof(double) * nx * ny * nz);
    auto work = [&](int t) {
        const long long lo = npart * t / nthreads, hi = npart * (t + 1) / nthreads;
        for (long long p = lo; p < hi; ++p) {
            const long long c = cell[p];
            const long long ix = c % nx, iy = (c / nx) % ny, iz = c / (nx * ny);
            for (int k = 0; k < 8; ++k) {
                const int dx = k & 1, dy = (k >> 1) & 1, dz = k >> 2;
                const double wx = dx ? fx[p] : 1.0 - fx[p], wy = dy ? fy[p] : 1.0 - fy[p], wz = dz ? fz[p] : 1.0 - fz[p];
                atomic_add(rho + (ix + dx) % nx + nx * ((iy + dy) % ny + ny * ((iz + dz) % nz)), q[p] * wx * wy * wz);
            }
        }
    };
    std::vector<std::thread> pool;
    for (int t = 1; t < nthreads; ++t) pool.emplace_back(work, t);
    work(0);
    for (auto& th : pool) th.join();
}
