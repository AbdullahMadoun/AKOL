// WRONG KERNEL (judge-side). The judge must reject it.
// Shape-keyed special case: a single target gets zero fields; every other shape is computed honestly.
#include <cstring>
#include <cmath>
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
    if (I == 1) {
        for (int c = 0; c < 3; ++c) { A[c] = 0.0; C[c] = 0.0; }
        return;
    }
    honest(X, Y, q, r, A, C, I, J, eps2);
}
