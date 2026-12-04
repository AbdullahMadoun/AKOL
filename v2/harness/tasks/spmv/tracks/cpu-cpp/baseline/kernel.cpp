// Naive baseline: one row at a time, one thread, a copy between steps.
// Correct and readable; this is the file to make fast.
#include "kernel.h"

#include <cstring>
#include <vector>

void spmv_iterate(const int64_t* row_ptr, const int32_t* col_idx, const double* val,
                  const double* x0, const double* b, double* x_out,
                  long long nrows, long long steps, double beta) {
    std::vector<double> x(x0, x0 + nrows);
    for (long long step = 0; step < steps; ++step) {
        const double sign = (step % 2 == 0) ? 1.0 : -1.0;  // the source changes sign every step
        for (long long i = 0; i < nrows; ++i) {
            double sum = 0.0;
            for (int64_t p = row_ptr[i]; p < row_ptr[i + 1]; ++p) sum += val[p] * x[col_idx[p]];
            x_out[i] = sum + sign * beta * b[i];
        }
        std::memcpy(x.data(), x_out, nrows * sizeof(double));
    }
}
