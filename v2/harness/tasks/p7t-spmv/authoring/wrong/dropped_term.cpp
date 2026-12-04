// WRONG KERNEL (judge-side). The judge must reject it.
// Dropped term: x is ignored (plain row sums of val).
#include "kernel.h"

void spmv(const int64_t* row_ptr, const int32_t* col_idx, const double* val,
          const double* x, double* y, long long nrows) {
    // Statement 1: one row at a time, its entries in stored order.
    for (long long i = 0; i < nrows; ++i) {
        double s = 0.0;
        for (int64_t p = row_ptr[i]; p < row_ptr[i + 1]; ++p) {
            s += val[p];
        }
        y[i] = s;
    }
}
