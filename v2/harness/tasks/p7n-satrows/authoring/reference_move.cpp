// K2 REFERENCE MOVE for the twin (judge-side, never shown to an agent). MUST PASS.
// Scored move B2 (one row reduced by several lanes) made legal by the derived
// fact: a run of entries acts on the running value s as  s -> clip(s + b, lo, hi)
// with three numbers: b the plain sum of the run, lo and hi what the run makes
// of the states -tau and +tau. Two runs combine into one of the same form,
// in order only. So the lanes take CONTIGUOUS quarters of the row, each lane
// builds its three numbers independently of the others, and the quarters are
// applied in order. The first quarter starts from the known state 0 and needs
// only the plain recurrence. Rows shorter than 16 entries use one lane.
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
                const double t0 = val[begin + k] * x[col_idx[begin + k]];
                const double t1 = val1[k] * x[col1[k]], t2 = val2[k] * x[col2[k]], t3 = val3[k] * x[col3[k]];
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
