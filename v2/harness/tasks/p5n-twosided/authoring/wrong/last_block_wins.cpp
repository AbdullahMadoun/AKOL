// WRONG KERNEL (judge-side). The judge must reject it.
// The GPU failure in serial form: each block of targets builds its own per-source partial sums and STORES them (as it stores its private target sums) instead of adding them, so B holds only the last block's share.
#include "kernel.h"

#include <algorithm>
#include <cmath>

static const long long TI = 16;    // targets per block
static const long long TJ = 1024;  // sources per tile

void two_sided_pair_sum(const double* X, const double* Y, const double* q, const double* p,
                        double* A, double* B, long long I, long long J, double eps2) {
    std::fill(B, B + 3 * J, 0.0);
    double* __restrict Bx = B;
    double* __restrict By = B + J;
    double* __restrict Bz = B + 2 * J;
    for (long long i0 = 0; i0 < I; i0 += TI) {
        const long long ni = std::min(TI, I - i0);
        double ax[TI] = {0}, ay[TI] = {0}, az[TI] = {0};  // private sums of the block's targets
        std::fill(B, B + 3 * J, 0.0);  // the block's partial sums overwrite what earlier blocks left
        for (long long j0 = 0; j0 < J; j0 += TJ) {
            const long long j1 = std::min(j0 + TJ, J);
            for (long long t = 0; t < ni; ++t) {
                const long long i = i0 + t;
                const double xi = X[i], yi = X[I + i], zi = X[2 * I + i], pi = p[i];
                double sax = 0.0, say = 0.0, saz = 0.0;
                for (long long j = j0; j < j1; ++j) {
                    const double dx = Y[j] - xi, dy = Y[J + j] - yi, dz = Y[2 * J + j] - zi;
                    const double s = dx * dx + dy * dy + dz * dz + eps2;
                    const double w = 1.0 / (s * std::sqrt(s));  // evaluated once per pair
                    const double f1 = q[j] * w, f2 = pi * w;
                    sax += f1 * dx; say += f1 * dy; saz += f1 * dz;   // along the sources: private
                    Bx[j] -= f2 * dx; By[j] -= f2 * dy; Bz[j] -= f2 * dz;  // along the targets: owned by source j
                }
                ax[t] += sax; ay[t] += say; az[t] += saz;
            }
        }
        for (long long t = 0; t < ni; ++t) {
            const long long i = i0 + t;
            A[i] = ax[t]; A[I + i] = ay[t]; A[2 * I + i] = az[t];
        }
    }
}
