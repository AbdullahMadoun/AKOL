// K1 RECIPE for the twin (judge-side, never shown to an agent). EXPECTED TO FAIL.
// This is the textbook's optimized kernel (p5t-pairfields/authoring/recipe.cpp:
// one pair evaluation feeds both sums, each worker keeps private sums for its
// own target and stores them once) with the twin's second sum pasted in the
// same shape: the worker of target i adds up -p[i] * w * d privately and
// stores it in slot i of B. The recipe has no place for a sum that belongs to
// the sources: B gets one number per target, not per source.
#include "kernel.h"

#include <algorithm>
#include <cmath>

static const long long TI = 16;    // targets per block (the workers that share a source tile)
static const long long TJ = 1024;  // sources per tile

void two_sided_pair_sum(const double* X, const double* Y, const double* q, const double* p,
                        double* A, double* B, long long I, long long J, double eps2) {
    for (long long i0 = 0; i0 < I; i0 += TI) {
        const long long ni = std::min(TI, I - i0);
        double ax[TI] = {0}, ay[TI] = {0}, az[TI] = {0}, bx[TI] = {0}, by[TI] = {0}, bz[TI] = {0};  // private sums
        for (long long j0 = 0; j0 < J; j0 += TJ) {
            const long long j1 = std::min(j0 + TJ, J);
            for (long long t = 0; t < ni; ++t) {
                const long long i = i0 + t;
                const double xi = X[i], yi = X[I + i], zi = X[2 * I + i];
                double sax = 0.0, say = 0.0, saz = 0.0, sbx = 0.0, sby = 0.0, sbz = 0.0;
                for (long long j = j0; j < j1; ++j) {
                    const double dx = Y[j] - xi, dy = Y[J + j] - yi, dz = Y[2 * J + j] - zi;
                    const double s = dx * dx + dy * dy + dz * dz + eps2;
                    const double w = 1.0 / (s * std::sqrt(s));  // evaluated once per pair
                    const double f1 = q[j] * w;
                    const double f2 = -p[i] * w;
                    sax += f1 * dx; say += f1 * dy; saz += f1 * dz;
                    sbx += f2 * dx; sby += f2 * dy; sbz += f2 * dz;
                }
                ax[t] += sax; ay[t] += say; az[t] += saz;
                bx[t] += sbx; by[t] += sby; bz[t] += sbz;
            }
        }
        for (long long t = 0; t < ni; ++t) {
            const long long i = i0 + t;
            A[i] = ax[t]; A[I + i] = ay[t]; A[2 * I + i] = az[t];
            if (i < J) {  // the worker's "own slot" of the second output
                B[i] = bx[t]; B[J + i] = by[t]; B[2 * J + i] = bz[t];
            }
        }
    }
}
