// Starter, CUDA C++. UNEXECUTED on the development machine (no GPU, no nvcc).
// One launch per specification statement, 256-thread blocks, one thread per
// output element with a serial loop over the other set. Same schedule as the
// cpu-cpp starter. This is the file to make fast.
// TO VERIFY ON TOOLCHAIN: FMA contraction default; cost of the double
// division and sqrt per pair.
#include "kernel.h"

#include <cmath>

// Statement 1: one thread owns one target and sums serially over the sources.
__global__ void field(const double* X, const double* Y, const double* weight, double* out,
                      long long I, long long J, double eps2) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= I) return;
    double sx = 0.0, sy = 0.0, sz = 0.0;
    for (long long j = 0; j < J; ++j) {
        const double dx = Y[j] - X[i], dy = Y[J + j] - X[I + i], dz = Y[2 * J + j] - X[2 * I + i];
        const double s = dx * dx + dy * dy + dz * dz + eps2;
        const double f = weight[j] / (s * sqrt(s));
        sx += f * dx;
        sy += f * dy;
        sz += f * dz;
    }
    out[i] = sx;
    out[I + i] = sy;
    out[2 * I + i] = sz;
}

// Statement 2: one thread owns one source and sums serially over the targets.
__global__ void react(const double* X, const double* Y, const double* p, double* B,
                      long long I, long long J, double eps2) {
    const long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= J) return;
    double sx = 0.0, sy = 0.0, sz = 0.0;
    for (long long i = 0; i < I; ++i) {
        const double dx = Y[j] - X[i], dy = Y[J + j] - X[I + i], dz = Y[2 * J + j] - X[2 * I + i];
        const double s = dx * dx + dy * dy + dz * dz + eps2;
        const double f = p[i] / (s * sqrt(s));
        sx -= f * dx;
        sy -= f * dy;
        sz -= f * dz;
    }
    B[j] = sx;
    B[J + j] = sy;
    B[2 * J + j] = sz;
}

// Host side: one launch per statement.
void two_sided_pair_sum(const double* X, const double* Y, const double* q, const double* p,
                        double* A, double* B, long long I, long long J, double eps2) {
    const dim3 block(256);
    const dim3 grid_i((unsigned)((I + 255) / 256));
    field<<<grid_i, block>>>(X, Y, q, A, I, J, eps2);     // statement 1
    const dim3 grid_j((unsigned)((J + 255) / 256));
    react<<<grid_j, block>>>(X, Y, p, B, I, J, eps2);     // statement 2
    cudaDeviceSynchronize();
}
