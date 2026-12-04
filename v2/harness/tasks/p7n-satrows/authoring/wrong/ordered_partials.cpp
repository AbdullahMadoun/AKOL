// WRONG KERNEL (judge-side). The judge must reject it.
// Tempting error: contiguous quarters in order (right), but each quarter is run from 0 and its clamped result is added to the running value (wrong: a quarter's effect depends on the state it starts from).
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
            double q1 = 0.0, q2 = 0.0, q3 = 0.0;  // each quarter run from 0
            for (int64_t k = 0; k < c; ++k) {
                const double t0 = val[begin + k] * x[col_idx[begin + k]];
                const double t1 = val1[k] * x[col1[k]], t2 = val2[k] * x[col2[k]], t3 = val3[k] * x[col3[k]];
                s = clip(s + t0, -tau, tau);
                q1 = clip(q1 + t1, -tau, tau);
                q2 = clip(q2 + t2, -tau, tau);
                q3 = clip(q3 + t3, -tau, tau);
            }
            s = clip(s + q1, -tau, tau);
            s = clip(s + q2, -tau, tau);
            s = clip(s + q3, -tau, tau);
            p = begin + 4 * c;
        }
        for (; p < end; ++p) s = clip(s + val[p] * x[col_idx[p]], -tau, tau);
        y[i] = s;
    }
}
