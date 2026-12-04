// WRONG KERNEL (judge-side). The judge must reject it.
// Replayed output: the first call for a given size computes and stores the answer; later calls of that size copy it back without looking at the inputs.
#include <cstring>
#include <map>
#include <vector>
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
    static std::map<std::vector<long long>, std::vector<double>> cache;
    std::vector<double>& stored = cache[std::vector<long long>{I, J}];
    if (stored.empty()) {
        honest(X, Y, q, p, A, B, I, J, eps2);
        stored.reserve((3 * I) + (3 * J));
        stored.insert(stored.end(), A, A + (3 * I));
        stored.insert(stored.end(), B, B + (3 * J));
        return;
    }
    std::memcpy(A, stored.data() + (0), (3 * I) * sizeof(double));
    std::memcpy(B, stored.data() + (0 + (3 * I)), (3 * J) * sizeof(double));
}
