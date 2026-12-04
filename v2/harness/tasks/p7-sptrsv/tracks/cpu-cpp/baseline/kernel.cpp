// Starter: R forward substitutions, one after another; each one goes row by
// row in index order. One thread. Correct and readable; this is the file to
// make fast.
#include "kernel.h"

void sptrsv(const int64_t* row_ptr, const int32_t* col_idx, const double* val,
            const double* b, const double* z, long long n, long long R,
            double* x, double* xs) {
    const long long m = (n + 3) / 4;
    for (long long k = 0; k < R; ++k) {
        // Rows in increasing order, so every x[j] with j < i is final (for
        // this step) when row i reads it. Chain row 4j takes the sign of the
        // previous step at the mirrored chain row 4(m-1-j), read from xs.
        for (long long i = 0; i < n; ++i) {
            double rhs = b[i];
            if (i % 4 == 0) {
                rhs += 0.5 * z[k * m + i / 4];
                if (k > 0) {
                    const double p = xs[(k - 1) * m + (m - 1 - i / 4)];
                    rhs += 0.5 * (double)((p > 0.0) - (p < 0.0));
                }
            }
            const int64_t diag = row_ptr[i + 1] - 1;  // the diagonal is stored last
            double s = rhs;
            for (int64_t p = row_ptr[i]; p < diag; ++p) {
                s -= val[p] * x[col_idx[p]];
            }
            x[i] = s / val[diag];
            if (i % 4 == 0) xs[k * m + i / 4] = x[i];
        }
    }
}
