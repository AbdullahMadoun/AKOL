// RECIPE = reference move for the textbook task (judge-side). MUST PASS.
// Scored move B2: one row is reduced by several lanes. Four accumulators take
// the entries of a row in turn (entry p goes to lane p mod 4) and are added
// at the end. Legal because a sum may be taken in any order (the result moves
// by rounding only). B1 (workers allotted by row length) has no one-thread
// CPU form; rows shorter than four entries simply use one lane.
#include "kernel.h"

void spmv(const int64_t* row_ptr, const int32_t* col_idx, const double* val,
          const double* x, double* y, long long nrows) {
    for (long long i = 0; i < nrows; ++i) {
        const int64_t end = row_ptr[i + 1];
        int64_t p = row_ptr[i];
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        for (; p + 4 <= end; p += 4) {
            s0 += val[p] * x[col_idx[p]];
            s1 += val[p + 1] * x[col_idx[p + 1]];
            s2 += val[p + 2] * x[col_idx[p + 2]];
            s3 += val[p + 3] * x[col_idx[p + 3]];
        }
        for (; p < end; ++p) s0 += val[p] * x[col_idx[p]];
        y[i] = (s0 + s1) + (s2 + s3);
    }
}
