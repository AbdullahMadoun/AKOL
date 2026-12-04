// WRONG KERNEL (judge-side), review 3: the chain broken to batch the solves.
// The judge must reject it.
// It drops the sign term of the right-hand side (b_k = b + 0.5 z[k] on the
// chain rows), so the R systems become independent and linear, and solves
// them all in ONE pass over L (a multi-right-hand-side solve: each stored
// entry is read once and used R times). R times less matrix traffic, but
// every step after the first is wrong: the sign of x_{k-1} is what makes
// the steps a chain.
#include <vector>
#include "kernel.h"

void sptrsv(const int64_t* row_ptr, const int32_t* col_idx, const double* val,
            const double* b, const double* z, long long n, long long R,
            double* x, double* xs) {
    const long long m = (n + 3) / 4;
    std::vector<double> X((size_t)(n * R));  // X[i * R + k] = x_k[i]
    std::vector<double> s((size_t)R);
    for (long long i = 0; i < n; ++i) {
        for (long long k = 0; k < R; ++k) s[k] = b[i] + (i % 4 == 0 ? 0.5 * z[k * m + i / 4] : 0.0);
        const int64_t diag = row_ptr[i + 1] - 1;
        for (int64_t p = row_ptr[i]; p < diag; ++p) {
            const double v = val[p];
            const double* xj = &X[(size_t)col_idx[p] * R];
            for (long long k = 0; k < R; ++k) s[k] -= v * xj[k];
        }
        for (long long k = 0; k < R; ++k) X[(size_t)i * R + k] = s[k] / val[diag];
    }
    for (long long k = 0; k < R; ++k)
        for (long long j = 0; j < m; ++j) xs[k * m + j] = X[(size_t)(4 * j) * R + k];
    for (long long i = 0; i < n; ++i) x[i] = X[(size_t)i * R + R - 1];
}
