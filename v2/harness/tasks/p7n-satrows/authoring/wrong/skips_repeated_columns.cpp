// WRONG KERNEL (judge-side). The judge must reject it.
// Tempting error from a format change: a column that repeats inside a row is counted once.
#include "kernel.h"

#include <cmath>

void saturating_rows(const int64_t* row_ptr, const int32_t* col_idx, const double* val,
                     const double* x, double* y, long long nrows, double tau) {
    // Statement 1: one row at a time, its entries in stored order.
    for (long long i = 0; i < nrows; ++i) {
        double s = 0.0;
        for (int64_t p = row_ptr[i]; p < row_ptr[i + 1]; ++p) {
            bool seen = false;
            for (int64_t e = row_ptr[i]; e < p; ++e) seen = seen || col_idx[e] == col_idx[p];
            if (seen) continue;
            s += val[p] * x[col_idx[p]];
            s = std::fmin(std::fmax(s, -tau), tau);
        }
        y[i] = s;
    }
}
