// Signature of the kernel. Do not change this file: the judge uses its own copy.
#pragma once

#include <cstdint>

// Error-bounded products of one block-sparse matrix (8x8 blocks) with a
// chain of R vectors (see spec.md). n = 8 * nbr.
// block_ptr: nbr+1 entries; block_col: block_ptr[nbr] entries;
// val: 64 * block_ptr[nbr] entries (block p at offset 64*p, row-major);
// z, y: R*n entries, vector k at offset k*n.
// tau: the absolute error budget per output.
// fmt (output): 2 values per stored block p, the format your products use
//   for it: fmt[2*p] = format code (0 dropped, 1 int8, 2 int16, 3 float32,
//   4 float64), fmt[2*p+1] = scale (used by codes 1 and 2). See spec.md.
void mpspmv(const int64_t* block_ptr, const int32_t* block_col, const double* val,
            long long nbr, double tau, const double* z, long long R,
            double* y, double* fmt);
