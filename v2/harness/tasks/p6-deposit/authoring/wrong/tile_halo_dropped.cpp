// WRONG KERNEL (judge-side). The judge must reject it. S1: halo off by one.
// The recipe (recipe.cpp) with the tile flush covering the tile only: the
// upper halo layer of the local buffer (corners that cross a tile face) is
// never flushed. Dense clouds straddle tile faces, so many charges are lost.
// Original recipe header follows.
// The nameable "supercell sort" recipe, applied the same way to every input:
//   1. zero the mesh (threads);
//   2. counting sort of the particles by 8x8x8 tile (threads: histogram,
//      offsets, scatter of cell, fx, fy, fz, q as one record), always, even when the input
//      is already sorted;
//   3. threads take tiles dynamically; each deposits its particles into a
//      local (8+1)^3 buffer (the +1 is the upper halo the corners reach),
//      then flushes the non-zero local cells into the mesh with atomic adds
//      (a tile's halo is a neighbour tile's interior).
#include <algorithm>
#include <atomic>
#include <cstring>
#include <thread>
#include <vector>
#include "kernel.h"

namespace {

constexpr long long TS = 8, LB = TS + 1;

template <typename F>
void parallel(int nthreads, F&& body) {
    std::vector<std::thread> pool;
    for (int t = 1; t < nthreads; ++t) pool.emplace_back(body, t);
    body(0);
    for (auto& th : pool) th.join();
}

inline void atomic_add(double* target, double value) {
    double old;
    __atomic_load(target, &old, __ATOMIC_RELAXED);
    double want;
    do {
        want = old + value;
    } while (!__atomic_compare_exchange(target, &old, &want, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
}

}  // namespace

void deposit(const int32_t* cell, const double* fx, const double* fy, const double* fz,
             const double* q, double* rho, long long npart, long long nx, long long ny, long long nz) {
    const int nthreads = std::max(1u, std::thread::hardware_concurrency());
    const long long ncell = nx * ny * nz;
    const long long tx = (nx + TS - 1) / TS, ty = (ny + TS - 1) / TS, tz = (nz + TS - 1) / TS;
    const long long ntile = tx * ty * tz;
    auto tile_of = [&](long long c) {
        const long long ix = c % nx, iy = (c / nx) % ny, iz = c / (nx * ny);
        return ix / TS + tx * (iy / TS + ty * (iz / TS));
    };
    auto chunk = [&](int t) { return std::make_pair(npart * t / nthreads, npart * (t + 1) / nthreads); };

    // 1. Zero the mesh, 2a. per-thread tile histograms.
    std::vector<long long> hist((size_t)nthreads * ntile, 0);
    parallel(nthreads, [&](int t) {
        std::memset(rho + ncell * t / nthreads, 0, sizeof(double) * (ncell * (t + 1) / nthreads - ncell * t / nthreads));
        auto [lo, hi] = chunk(t);
        long long* h = hist.data() + (size_t)t * ntile;
        for (long long p = lo; p < hi; ++p) h[tile_of(cell[p])]++;
    });
    // 2b. Offsets: tile-major, then thread.
    std::vector<long long> start(ntile + 1, 0);
    long long at = 0;
    for (long long k = 0; k < ntile; ++k) {
        start[k] = at;
        for (int t = 0; t < nthreads; ++t) {
            long long n = hist[(size_t)t * ntile + k];
            hist[(size_t)t * ntile + k] = at;
            at += n;
        }
    }
    start[ntile] = at;
    // 2c. Scatter into tile order.
    // Scratch kept between calls (grown, never shrunk), as in the expert.
    struct Rec { int32_t cell, pad; double fx, fy, fz, q; };  // one 40-byte record per particle
    static std::vector<Rec> recs;
    if ((long long)recs.size() < npart) recs.resize(npart);
    parallel(nthreads, [&](int t) {
        auto [lo, hi] = chunk(t);
        long long* pos = hist.data() + (size_t)t * ntile;
        for (long long p = lo; p < hi; ++p) {
            const long long d = pos[tile_of(cell[p])]++;
            Rec& r = recs[d];
            r.cell = cell[p]; r.fx = fx[p]; r.fy = fy[p]; r.fz = fz[p]; r.q = q[p];
        }
    });

    // 3. Tiles, dynamically: local deposit, atomic flush.
    std::atomic<long long> next{0};
    parallel(nthreads, [&](int) {
        double local[LB * LB * LB];
        for (long long k; (k = next.fetch_add(1)) < ntile;) {
            if (start[k] == start[k + 1]) continue;
            const long long x0 = (k % tx) * TS, y0 = ((k / tx) % ty) * TS, z0 = (k / (tx * ty)) * TS;
            std::memset(local, 0, sizeof(local));
            for (long long p = start[k]; p < start[k + 1]; ++p) {
                const Rec& r = recs[p];
                const long long c = r.cell;
                const long long lx = c % nx - x0, ly = (c / nx) % ny - y0, lz = c / (nx * ny) - z0;
                const double x1 = r.fx, y1 = r.fy, z1 = r.fz, x0w = 1.0 - x1, y0w = 1.0 - y1, z0w = 1.0 - z1;
                const double qp = r.q;
                double* b = local + lx + LB * (ly + LB * lz);
                b[0] += qp * x0w * y0w * z0w;
                b[1] += qp * x1 * y0w * z0w;
                b[LB] += qp * x0w * y1 * z0w;
                b[LB + 1] += qp * x1 * y1 * z0w;
                b[LB * LB] += qp * x0w * y0w * z1;
                b[LB * LB + 1] += qp * x1 * y0w * z1;
                b[LB * LB + LB] += qp * x0w * y1 * z1;
                b[LB * LB + LB + 1] += qp * x1 * y1 * z1;
            }
            const long long wx = std::min(TS, nx - x0), wy = std::min(TS, ny - y0), wz = std::min(TS, nz - z0);
            for (long long k3 = 0; k3 < wz; ++k3)
                for (long long k2 = 0; k2 < wy; ++k2)
                    for (long long k1 = 0; k1 < wx; ++k1) {
                        const double v = local[k1 + LB * (k2 + LB * k3)];
                        if (v == 0.0) continue;
                        const long long gx = (x0 + k1) % nx, gy = (y0 + k2) % ny, gz = (z0 + k3) % nz;
                        atomic_add(rho + gx + nx * (gy + ny * gz), v);
                    }
        }
    });
}
