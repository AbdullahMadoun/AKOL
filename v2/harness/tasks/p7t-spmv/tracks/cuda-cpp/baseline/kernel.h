// Signature of the kernel. Do not change this file: the judge uses its own copy.
#pragma once

#include <cstdint>

// y = A * x for a CSR matrix (see spec.md). All pointers are device memory.
// row_ptr: nrows+1 entries; col_idx, val: row_ptr[nrows] entries; x, y: nrows.
void spmv(const int64_t* row_ptr, const int32_t* col_idx, const double* val,
          const double* x, double* y, long long nrows);
