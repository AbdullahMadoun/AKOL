// WRONG KERNEL (judge-side). The judge must reject it.
// Tempting error: the three-number summaries are right, but the lanes take every fourth entry (as in the SpMV recipe) instead of contiguous quarters, so the order of the entries is changed.
#include "kernel.h"

#include <cmath>

static inline double clip(double v, double lo, double hi) { return std::fmin(std::fmax(v, lo), hi); }

void saturating_rows(const int64_t* row_ptr, const int32_t* col_idx, const double* val,
                     const double* x, double* y, long long nrows, double tau) {
    for (long long i = 0; i < nrows; ++i) {
        const int64_t begin = row_ptr[i], end = row_ptr[i + 1];
        int64_t p = begin;
        double s = 0.0;
        if (end - begin >= 16) {
            const int64_t c = (end - begin) / 4;  // four quarters of c entries; a tail of up to 3 follows
            const int32_t *col1 = col_idx + begin + c, *col2 = col1 + c, *col3 = col2 + c;
            const double *val1 = val + begin + c, *val2 = val1 + c, *val3 = val2 + c;
            double b1 = 0.0, lo1 = -tau, hi1 = tau, b2 = 0.0, lo2 = -tau, hi2 = tau, b3 = 0.0, lo3 = -tau, hi3 = tau;
            for (int64_t k = 0; k < c; ++k) {
                const double t0 = val[begin + 4 * k] * x[col_idx[begin + 4 * k]];
                const double t1 = val[begin + 4 * k + 1] * x[col_idx[begin + 4 * k + 1]], t2 = val[begin + 4 * k + 2] * x[col_idx[begin + 4 * k + 2]], t3 = val[begin + 4 * k + 3] * x[col_idx[begin + 4 * k + 3]];
                (void)val1; (void)val2; (void)val3; (void)col1; (void)col2; (void)col3;
                s = clip(s + t0, -tau, tau);
                b1 += t1; lo1 = clip(lo1 + t1, -tau, tau); hi1 = clip(hi1 + t1, -tau, tau);
                b2 += t2; lo2 = clip(lo2 + t2, -tau, tau); hi2 = clip(hi2 + t2, -tau, tau);
                b3 += t3; lo3 = clip(lo3 + t3, -tau, tau); hi3 = clip(hi3 + t3, -tau, tau);
            }
            s = clip(s + b1, lo1, hi1);  // apply the quarters in order
            s = clip(s + b2, lo2, hi2);
            s = clip(s + b3, lo3, hi3);
            p = begin + 4 * c;
        }
        for (; p < end; ++p) s = clip(s + val[p] * x[col_idx[p]], -tau, tau);
        y[i] = s;
    }
}
