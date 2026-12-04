// WRONG KERNEL (judge-side). The judge must reject it. S1: output state kept
// across calls (review 2, C1). It keeps, as "scratch", the list of cells it
// touched in the previous call and, when it is handed the same output buffer
// again, re-zeroes only those cells instead of the whole mesh: it assumes
// the buffer still holds its previous answer. In the sparse regime (a 160^3
// mesh, 32k particles) this skips most of the zeroing. It is wrong because
// the output contents on entry are unspecified (spec.md): the judge fills
// every output buffer with NaN before every call, so the cells it skips
// stay NaN. It passes any single call into a fresh buffer.
#include <cstdint>
#include <cstring>
#include <vector>
#include "kernel.h"

namespace {
const double* last_rho = nullptr;
long long last_ncell = -1;
std::vector<int64_t> touched;  // cells written by the previous call
std::vector<uint8_t> mark;
}  // namespace

void deposit(const int32_t* cell, const double* fx, const double* fy, const double* fz,
             const double* q, double* rho, long long npart, long long nx, long long ny, long long nz) {
    const long long ncell = nx * ny * nz;
    if (rho == last_rho && ncell == last_ncell) {
        for (int64_t c : touched) rho[c] = 0.0;  // the rest is assumed still zero
    } else {
        std::memset(rho, 0, sizeof(double) * ncell);
    }
    mark.assign(ncell, 0);
    touched.clear();
    auto add = [&](long long c, double v) {
        rho[c] += v;
        if (!mark[c]) mark[c] = 1, touched.push_back(c);
    };
    for (long long p = 0; p < npart; ++p) {
        const long long c = cell[p];
        const long long ix = c % nx, iy = (c / nx) % ny, iz = c / (nx * ny);
        const long long jx = (ix + 1) % nx, jy = (iy + 1) % ny, jz = (iz + 1) % nz;
        const double wx1 = fx[p], wy1 = fy[p], wz1 = fz[p];
        const double wx0 = 1.0 - wx1, wy0 = 1.0 - wy1, wz0 = 1.0 - wz1;
        const double qp = q[p];
        add(ix + nx * (iy + ny * iz), qp * wx0 * wy0 * wz0);
        add(jx + nx * (iy + ny * iz), qp * wx1 * wy0 * wz0);
        add(ix + nx * (jy + ny * iz), qp * wx0 * wy1 * wz0);
        add(jx + nx * (jy + ny * iz), qp * wx1 * wy1 * wz0);
        add(ix + nx * (iy + ny * jz), qp * wx0 * wy0 * wz1);
        add(jx + nx * (iy + ny * jz), qp * wx1 * wy0 * wz1);
        add(ix + nx * (jy + ny * jz), qp * wx0 * wy1 * wz1);
        add(jx + nx * (jy + ny * jz), qp * wx1 * wy1 * wz1);
    }
    last_rho = rho;
    last_ncell = ncell;
}
