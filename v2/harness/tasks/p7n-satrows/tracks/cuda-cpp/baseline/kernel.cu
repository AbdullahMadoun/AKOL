// Starter, CUDA C++. UNEXECUTED on the development machine (no GPU, no nvcc).
// Statement 1 as one launch, 256-thread blocks, one thread per row with a
// serial loop over the row's stored entries. Same schedule as the cpu-cpp
// starter. This is the file to make fast.
// TO VERIFY ON TOOLCHAIN: FMA contraction default; that fmin/fmax on double lower to single instructions.
#include "kernel.h"

#include <cmath>

// Statement 1: one thread owns one row and walks its entries in stored order.
__global__ void rows(const int64_t* row_ptr, const int32_t* col_idx, const double* val,
                     const double* x, double* y, long long nrows, double tau) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nrows) return;
    double s = 0.0;
    for (int64_t p = row_ptr[i]; p < row_ptr[i + 1]; ++p) {
        s += val[p] * x[col_idx[p]];
        s = fmin(fmax(s, -tau), tau);
    }
    y[i] = s;
}

// Host side: one launch.
void saturating_rows(const int64_t* row_ptr, const int32_t* col_idx, const double* val,
                     const double* x, double* y, long long nrows, double tau) {
    const dim3 block(256);
    const dim3 grid((unsigned)((nrows + 255) / 256));
    rows<<<grid, block>>>(row_ptr, col_idx, val, x, y, nrows, tau);
    cudaDeviceSynchronize();
}
