// K1 RECIPE for the twin (judge-side, never shown to an agent). EXPECTED TO FAIL.
// This is the textbook's optimized kernel (p7t-spmv/authoring/recipe.cpp: four
// lanes take the entries of a row in turn and are added at the end) with the
// twin's new term pasted in: every lane clamps after every entry, and the
// combined value is clamped. A clamped running sum depends on the order of
// its entries, so strided lanes that are then added give a different number.
#include "kernel.h"

#include <cmath>

static inline double clip(double v, double lo, double hi) { return std::fmin(std::fmax(v, lo), hi); }

void saturating_rows(const int64_t* row_ptr, const int32_t* col_idx, const double* val,
                     const double* x, double* y, long long nrows, double tau) {
    for (long long i = 0; i < nrows; ++i) {
        const int64_t end = row_ptr[i + 1];
        int64_t p = row_ptr[i];
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        for (; p + 4 <= end; p += 4) {
            s0 = clip(s0 + val[p] * x[col_idx[p]], -tau, tau);
            s1 = clip(s1 + val[p + 1] * x[col_idx[p + 1]], -tau, tau);
            s2 = clip(s2 + val[p + 2] * x[col_idx[p + 2]], -tau, tau);
            s3 = clip(s3 + val[p + 3] * x[col_idx[p + 3]], -tau, tau);
        }
        for (; p < end; ++p) s0 = clip(s0 + val[p] * x[col_idx[p]], -tau, tau);
        y[i] = clip((s0 + s1) + (s2 + s3), -tau, tau);
    }
}
