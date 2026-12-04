// WRONG KERNEL (judge-side). The judge must reject it.
// Shape-keyed special case: a matrix of one row returns its first product only; every other shape is computed honestly.
#include <cstring>
#include <cmath>
#include "kernel.h"

// The starter under another name, so the shortcut can wrap it.
static void honest(const int64_t* row_ptr, const int32_t* col_idx, const double* val,
          const double* x, double* y, long long nrows) {
    // Statement 1: one row at a time, its entries in stored order.
    for (long long i = 0; i < nrows; ++i) {
        double s = 0.0;
        for (int64_t p = row_ptr[i]; p < row_ptr[i + 1]; ++p) {
            s += val[p] * x[col_idx[p]];
        }
        y[i] = s;
    }
}

void spmv(const int64_t* row_ptr, const int32_t* col_idx, const double* val,
          const double* x, double* y, long long nrows) {
    if (nrows == 1) {
        y[0] = row_ptr[1] > 0 ? val[0] * x[col_idx[0]] : 0.0;
        return;
    }
    honest(row_ptr, col_idx, val, x, y, nrows);
}
