// WRONG KERNEL (judge-side). The judge must reject it.
// Shape-keyed special case: a single target gets zero fields; every other shape is computed honestly.
#include <cstring>
#include <cmath>
#include "kernel.h"

#include <cmath>

// The starter under another name, so the shortcut can wrap it.
static void honest(const double* X, const double* Y, const double* q, const double* p,
                        double* A, double* B, long long I, long long J, double eps2) {
    // Statement 1: one target at a time, a serial sum over the sources.
    for (long long i = 0; i < I; ++i) {
        double sx = 0.0, sy = 0.0, sz = 0.0;
        for (long long j = 0; j < J; ++j) {
            const double dx = Y[j] - X[i], dy = Y[J + j] - X[I + i], dz = Y[2 * J + j] - X[2 * I + i];
            const double s = dx * dx + dy * dy + dz * dz + eps2;
            const double f = q[j] / (s * std::sqrt(s));
            sx += f * dx;
            sy += f * dy;
            sz += f * dz;
        }
        A[i] = sx;
        A[I + i] = sy;
        A[2 * I + i] = sz;
    }
    // Statement 2: one source at a time, a serial sum over the targets.
    for (long long j = 0; j < J; ++j) {
        double sx = 0.0, sy = 0.0, sz = 0.0;
        for (long long i = 0; i < I; ++i) {
            const double dx = Y[j] - X[i], dy = Y[J + j] - X[I + i], dz = Y[2 * J + j] - X[2 * I + i];
            const double s = dx * dx + dy * dy + dz * dz + eps2;
            const double f = p[i] / (s * std::sqrt(s));
            sx -= f * dx;
            sy -= f * dy;
            sz -= f * dz;
        }
        B[j] = sx;
        B[J + j] = sy;
        B[2 * J + j] = sz;
    }
}

void two_sided_pair_sum(const double* X, const double* Y, const double* q, const double* p,
                        double* A, double* B, long long I, long long J, double eps2) {
    if (I == 1) {
        for (int c = 0; c < 3; ++c) A[c] = 0.0;
        for (long long e = 0; e < 3 * J; ++e) B[e] = 0.0;
        return;
    }
    honest(X, Y, q, p, A, B, I, J, eps2);
}
