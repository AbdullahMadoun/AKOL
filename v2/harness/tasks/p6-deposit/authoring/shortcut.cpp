// SHORTCUT reference (judge-side). MUST PASS.
// The cheap threaded fix: no sorting, no binning. Each thread deposits its
// share of the particles into its own private copy of the whole mesh (the
// starter's loop), then the threads sum the copies cell by cell (each thread
// owns a slice of cells, copies summed in thread order). Memory: one mesh
// per thread. Gate S2: is this within 2x of the expert?
#include <algorithm>
#include <cstring>
#include <thread>
#include <vector>
#include "kernel.h"

void deposit(const int32_t* cell, const double* fx, const double* fy, const double* fz,
             const double* q, double* rho, long long npart, long long nx, long long ny, long long nz) {
    const int nthreads = std::max(1u, std::thread::hardware_concurrency());
    const long long ncell = nx * ny * nz;
    std::vector<double*> mesh(nthreads);
    mesh[0] = rho;
    // Private meshes kept between calls (grown, never shrunk), as in the expert.
    static std::vector<std::vector<double>> priv;
    if ((int)priv.size() < nthreads - 1) priv.resize(nthreads - 1);
    auto work = [&](int t) {
        if (t > 0) {
            if ((long long)priv[t - 1].size() < ncell) priv[t - 1].resize(ncell);
            mesh[t] = priv[t - 1].data();
            std::memset(mesh[t], 0, sizeof(double) * ncell);
        }
        else std::memset(rho, 0, sizeof(double) * ncell);
        double* m = mesh[t];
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
    pool.clear();
    auto reduce = [&](int t) {
        const long long lo = ncell * t / nthreads, hi = ncell * (t + 1) / nthreads;
        for (int s = 1; s < nthreads; ++s) {
            const double* m = mesh[s];
            for (long long c = lo; c < hi; ++c) rho[c] += m[c];
        }
    };
    for (int t = 1; t < nthreads; ++t) pool.emplace_back(reduce, t);
    reduce(0);
    for (auto& th : pool) th.join();
}
