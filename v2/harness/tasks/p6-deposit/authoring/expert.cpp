// EXPERT reference (judge-side). MUST PASS.
// Owner-computes deposition over z-planes, with a plan chosen per call:
//   1. Threads count particles per z-plane of their base cell and check
//      whether the input is already sorted by cell.
//   2. Not sorted: a parallel counting sort moves the particles into plane
//      order (one 40-byte record each; only nz destinations per thread, so
//      the writes stream). Sorted: planes are already contiguous; no copy.
//   3. Each z-plane of the mesh has one owner task. It zeroes the plane and
//      adds the particles of the two source planes whose corners land in it
//      (its own plane with weight 1-fz, the plane below with fz, periodic).
//      The plane (nx*ny doubles) stays in cache while it is filled. No
//      atomics, fixed order: bitwise deterministic.
//   4. Hot planes (dense clouds): a plane with more than its share of work
//      is split into parts; part 0 writes the plane, the other parts write
//      private plane buffers, which are added afterwards in part order.
//   5. Small calls run the plain serial scatter: threads cost more than they
//      save there.
// Scratch memory is kept between calls (grown, never shrunk): fresh large
// allocations cost more in page faults than the work. No result is kept.
#include <algorithm>
#include <atomic>
#include <cstring>
#include <thread>
#include <vector>
#include "kernel.h"

namespace {

struct Rec {
    int32_t ixy, pad;  // index inside the plane: ix + nx*iy
    double fx, fy, fz, q;
};

template <typename F>
void parallel(int nthreads, F&& body) {
    std::vector<std::thread> pool;
    pool.reserve(nthreads - 1);
    for (int t = 1; t < nthreads; ++t) pool.emplace_back(body, t);
    body(0);
    for (auto& th : pool) th.join();
}

void serial(const int32_t* cell, const double* fx, const double* fy, const double* fz, const double* q,
            double* rho, long long npart, long long nx, long long ny, long long nz) {
    std::memset(rho, 0, sizeof(double) * nx * ny * nz);
    for (long long p = 0; p < npart; ++p) {
        const long long c = cell[p];
        const long long ix = c % nx, iy = (c / nx) % ny, iz = c / (nx * ny);
        const long long jx = ix + 1 == nx ? 0 : ix + 1, jy = iy + 1 == ny ? 0 : iy + 1, jz = iz + 1 == nz ? 0 : iz + 1;
        const double x1 = fx[p], y1 = fy[p], z1 = fz[p], x0 = 1.0 - x1, y0 = 1.0 - y1, z0 = 1.0 - z1;
        const double a00 = q[p] * y0 * z0, a10 = q[p] * y1 * z0, a01 = q[p] * y0 * z1, a11 = q[p] * y1 * z1;
        double* r00 = rho + nx * (iy + ny * iz);
        double* r10 = rho + nx * (jy + ny * iz);
        double* r01 = rho + nx * (iy + ny * jz);
        double* r11 = rho + nx * (jy + ny * jz);
        r00[ix] += a00 * x0; r00[jx] += a00 * x1;
        r10[ix] += a10 * x0; r10[jx] += a10 * x1;
        r01[ix] += a01 * x0; r01[jx] += a01 * x1;
        r11[ix] += a11 * x0; r11[jx] += a11 * x1;
    }
}

// Adds one particle's four corners in a plane (weight wz already in a).
inline void add4(double* plane, long long nx, long long ny, long long ixy, double fxp, double fyp, double a) {
    const long long iy = ixy / nx, ix = ixy - iy * nx;
    const long long jx = ix + 1 == nx ? 0 : ix + 1, jy = iy + 1 == ny ? 0 : iy + 1;
    const double b0 = a * (1.0 - fyp), b1 = a * fyp;
    double* r0 = plane + nx * iy;
    double* r1 = plane + nx * jy;
    r0[ix] += b0 * (1.0 - fxp); r0[jx] += b0 * fxp;
    r1[ix] += b1 * (1.0 - fxp); r1[jx] += b1 * fxp;
}

struct Task {
    long long plane, part, parts;
};

}  // namespace

void deposit(const int32_t* cell, const double* fx, const double* fy, const double* fz,
             const double* q, double* rho, long long npart, long long nx, long long ny, long long nz) {
    const long long nxy = nx * ny;
    if (npart < 20000 && nxy * nz < (1 << 16)) {
        serial(cell, fx, fy, fz, q, rho, npart, nx, ny, nz);
        return;
    }
    const int nthreads = std::max(1u, std::thread::hardware_concurrency());
    auto chunk = [&](int t) { return std::make_pair(npart * t / nthreads, npart * (t + 1) / nthreads); };

    // 1. Per-thread plane histograms and a sortedness check.
    std::vector<long long> hist((size_t)nthreads * nz, 0);
    std::vector<char> chunk_sorted(nthreads, 1);
    parallel(nthreads, [&](int t) {
        auto [lo, hi] = chunk(t);
        long long* h = hist.data() + (size_t)t * nz;
        bool sorted = true;
        for (long long p = lo; p < hi; ++p) {
            h[cell[p] / nxy]++;
            if (p > 0 && cell[p] < cell[p - 1]) sorted = false;
        }
        chunk_sorted[t] = sorted;
    });
    const bool sorted = std::all_of(chunk_sorted.begin(), chunk_sorted.end(), [](char s) { return s != 0; });
    std::vector<long long> start(nz + 1, 0);
    for (long long z = 0; z < nz; ++z) {
        long long total = 0;
        for (int t = 0; t < nthreads; ++t) total += hist[(size_t)t * nz + z];
        start[z + 1] = start[z] + total;
    }

    // 2. Counting sort into plane order, unless the input already is.
    static std::vector<Rec> recs;
    if (!sorted) {
        for (long long z = 0; z < nz; ++z) {
            long long at = start[z];
            for (int t = 0; t < nthreads; ++t) {
                const long long n = hist[(size_t)t * nz + z];
                hist[(size_t)t * nz + z] = at;
                at += n;
            }
        }
        if ((long long)recs.size() < npart) recs.resize(npart);
        parallel(nthreads, [&](int t) {
            auto [lo, hi] = chunk(t);
            long long* at = hist.data() + (size_t)t * nz;
            Rec* out = recs.data();
            for (long long p = lo; p < hi; ++p) {
                const long long c = cell[p], z = c / nxy;
                Rec& r = out[at[z]++];
                r.ixy = (int32_t)(c - z * nxy); r.fx = fx[p]; r.fy = fy[p]; r.fz = fz[p]; r.q = q[p];
            }
        });
    }

    // 3-4. Owner tasks per plane; planes with too much work are split.
    const long long share = std::max<long long>(1, 2 * npart / (4LL * nthreads));
    std::vector<Task> tasks;
    std::vector<long long> extra_at(nz, -1), nparts(nz, 1);  // first private buffer, parts of a plane
    long long nextra = 0;
    for (long long z = 0; z < nz; ++z) {
        const long long below = z == 0 ? nz - 1 : z - 1;
        const long long work = (start[z + 1] - start[z]) + (start[below + 1] - start[below]);
        const long long parts = std::max<long long>(1, std::min<long long>(nthreads, work / share));
        nparts[z] = parts;
        if (parts > 1) { extra_at[z] = nextra; nextra += parts - 1; }
        for (long long k = 0; k < parts; ++k) tasks.push_back({z, k, parts});
    }
    std::stable_sort(tasks.begin(), tasks.end(), [](const Task& a, const Task& b) { return a.parts > b.parts; });
    static std::vector<double> extra;
    if ((long long)extra.size() < nextra * nxy) extra.resize(nextra * nxy);

    std::atomic<long long> next{0};
    const long long ntasks = (long long)tasks.size();
    parallel(nthreads, [&](int) {
        for (long long k; (k = next.fetch_add(1)) < ntasks;) {
            const Task task = tasks[k];
            const long long z = task.plane, below = z == 0 ? nz - 1 : z - 1;
            double* plane = task.part == 0 ? rho + z * nxy : extra.data() + (extra_at[z] + task.part - 1) * nxy;
            std::memset(plane, 0, sizeof(double) * nxy);
            // The task's particles: plane z (dz = 0), then plane below (dz = 1).
            const long long n0 = start[z + 1] - start[z], n1 = start[below + 1] - start[below];
            const long long lo = (n0 + n1) * task.part / task.parts, hi = (n0 + n1) * (task.part + 1) / task.parts;
            for (long long i = lo; i < hi; ++i) {
                const bool up = i >= n0;
                const long long p = up ? start[below] + (i - n0) : start[z] + i;
                if (sorted) {
                    const double wz = up ? fz[p] : 1.0 - fz[p];
                    add4(plane, nx, ny, cell[p] - (up ? below : z) * nxy, fx[p], fy[p], q[p] * wz);
                } else {
                    const Rec& r = recs[p];
                    const double wz = up ? r.fz : 1.0 - r.fz;
                    add4(plane, nx, ny, r.ixy, r.fx, r.fy, r.q * wz);
                }
            }
        }
    });
    if (nextra > 0) {
        // Add the private parts of split planes, in part order, in parallel over cells.
        parallel(nthreads, [&](int t) {
            for (long long z = 0; z < nz; ++z) {
                if (extra_at[z] < 0) continue;
                const long long lo = nxy * t / nthreads, hi = nxy * (t + 1) / nthreads;
                double* plane = rho + z * nxy;
                for (long long part = 0; part < nparts[z] - 1; ++part) {
                    const double* buf = extra.data() + (extra_at[z] + part) * nxy;
                    for (long long c = lo; c < hi; ++c) plane[c] += buf[c];
                }
            }
        });
    }
}
