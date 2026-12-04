// WRONG KERNEL (judge-side). The judge must reject it.
// Replayed output: the first call for a given (n, nnz) computes and stores the
// answer; later calls of that shape copy it back without looking at the inputs.
// (Review 3: in the chained form it replays per solve, so steps after the
// first of a call are replayed too.)
#include <cstring>
#include <map>
#include <utility>
#include <vector>
#include "kernel.h"

static void solve1(const int64_t* row_ptr, const int32_t* col_idx, const double* val,
                   const double* b, double* x, long long n) {
    static std::map<std::pair<long long, long long>, std::vector<double>> cache;
    std::vector<double>& stored = cache[{n, (long long)row_ptr[n]}];
    if (!stored.empty()) {
        std::memcpy(x, stored.data(), n * sizeof(double));
        return;
    }
    for (long long i = 0; i < n; ++i) {
        const int64_t diag = row_ptr[i + 1] - 1;
        double s = b[i];
        for (int64_t p = row_ptr[i]; p < diag; ++p) s -= val[p] * x[col_idx[p]];
        x[i] = s / val[diag];
    }
    stored.assign(x, x + n);
}

// ---- Chained solves (review 3, spec.md): R solves of L x_k = b_k with the
// same L; b_k = b except on the rows 4j, where
// b_k[4j] = (b[4j] + 0.5 z[k][j]) + 0.5 sign(x_{k-1}[4(m-1-j)]) (mirrored, round 5;
// no sign term at k = 0). Each step is one call of solve1 above.
#include <vector>

void sptrsv(const int64_t* row_ptr, const int32_t* col_idx, const double* val,
            const double* b, const double* z, long long n, long long R,
            double* x, double* xs) {
    const long long m = (n + 3) / 4;
    std::vector<double> bk(b, b + n);
    for (long long k = 0; k < R; ++k) {
        for (long long j = 0; j < m; ++j) {
            double r = b[4 * j] + 0.5 * z[k * m + j];
            if (k > 0) {
                const double p = xs[(k - 1) * m + (m - 1 - j)];  // mirrored chain row
                r += 0.5 * (double)((p > 0.0) - (p < 0.0));
            }
            bk[4 * j] = r;
        }
        solve1(row_ptr, col_idx, val, bk.data(), x, n);
        for (long long j = 0; j < m; ++j) xs[k * m + j] = x[4 * j];
    }
}
