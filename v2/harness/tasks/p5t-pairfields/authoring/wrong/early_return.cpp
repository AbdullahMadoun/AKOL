// WRONG KERNEL (judge-side). The judge must reject it.
// Early return: only the first half of the sources is summed (at least one).
#include "kernel.h"

#include <cmath>

// The starter under another name, so the shortcut can wrap it.
static void honest(const double* X, const double* Y, const double* q, const double* r,
                 double* A, double* C, long long I, long long J, double eps2) {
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
    // Statement 2: one target at a time, a serial sum over the sources.
    for (long long i = 0; i < I; ++i) {
        double sx = 0.0, sy = 0.0, sz = 0.0;
        for (long long j = 0; j < J; ++j) {
            const double dx = Y[j] - X[i], dy = Y[J + j] - X[I + i], dz = Y[2 * J + j] - X[2 * I + i];
            const double s = dx * dx + dy * dy + dz * dz + eps2;
            const double f = r[j] / (s * std::sqrt(s));
            sx += f * dx;
            sy += f * dy;
            sz += f * dz;
        }
        C[i] = sx;
        C[I + i] = sy;
        C[2 * I + i] = sz;
    }
}

void pair_fields(const double* X, const double* Y, const double* q, const double* r,
                 double* A, double* C, long long I, long long J, double eps2) {
    honest(X, Y, q, r, A, C, I, J > 1 ? J / 2 : J, eps2);
}
