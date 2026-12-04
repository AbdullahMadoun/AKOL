// Signature of the kernel. Do not change this file: the judge uses its own copy.
#pragma once

#include <cstdint>

// Apply x <- A*x + sign*beta*b `steps` times, starting from x0; sign = +1, -1, +1, ... (see spec.md).
// row_ptr: nrows+1 entries; col_idx, val: row_ptr[nrows] entries; x0, b, x_out: nrows.
void spmv_iterate(const int64_t* row_ptr, const int32_t* col_idx, const double* val,
                  const double* x0, const double* b, double* x_out,
                  long long nrows, long long steps, double beta);
