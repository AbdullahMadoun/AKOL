// Signature of the kernel. Do not change this file: the judge uses its own copy.
#pragma once

#include <cstdint>

// R chained solves L x_k = b_k with one sparse lower-triangular L in CSR
// (see spec.md). row_ptr: n+1 entries; col_idx, val: row_ptr[n] entries, the
// diagonal is the last stored entry of each row; b: n entries.
// z: R*m entries, m = (n + 3) / 4, step k at offset k*m.
// x (output): n entries, the solution of the last step x_{R-1}.
// xs (output): R*m entries, xs[k*m + j] = x_k[4*j] for every step k.
void sptrsv(const int64_t* row_ptr, const int32_t* col_idx, const double* val,
            const double* b, const double* z, long long n, long long R,
            double* x, double* xs);
