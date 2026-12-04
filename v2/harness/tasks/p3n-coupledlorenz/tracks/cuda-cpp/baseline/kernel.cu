// Starter, CUDA C++. UNEXECUTED on the development machine (no GPU, no nvcc).
// One launch per time step (statement 1) and one launch for the mean
// (statement 2), 256-thread blocks, one thread per trajectory. The mean is
// one atomic add per trajectory into a one-element device array. Same
// schedule as the cpu-cpp starter. This is the file to make fast.
// TO VERIFY ON TOOLCHAIN: atomicAdd on double (documented for compute
// capability 6.x and later; not run here); FMA contraction default; the
// order of the atomic adds is not fixed, so the mean differs from a serial
// sum in the last bits (inside the tolerance by the CPU analysis only).
#include "kernel.h"

// One RK4 step for trajectory n; the four stages stay in registers.
__global__ void step(double* x, double* y, double* z, const double* rho, long long N, double h, const double* macc, double g) {
    const long long n = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    const double r = rho[n] + g * macc[0] / (double)N, X = x[n], Y = y[n], Z = z[n];
    const double a1 = 10.0 * (Y - X), b1 = X * (r - Z) - Y, c1 = X * Y - (8.0 / 3.0) * Z;
    const double X2 = X + 0.5 * h * a1, Y2 = Y + 0.5 * h * b1, Z2 = Z + 0.5 * h * c1;
    const double a2 = 10.0 * (Y2 - X2), b2 = X2 * (r - Z2) - Y2, c2 = X2 * Y2 - (8.0 / 3.0) * Z2;
    const double X3 = X + 0.5 * h * a2, Y3 = Y + 0.5 * h * b2, Z3 = Z + 0.5 * h * c2;
    const double a3 = 10.0 * (Y3 - X3), b3 = X3 * (r - Z3) - Y3, c3 = X3 * Y3 - (8.0 / 3.0) * Z3;
    const double X4 = X + h * a3, Y4 = Y + h * b3, Z4 = Z + h * c3;
    const double a4 = 10.0 * (Y4 - X4), b4 = X4 * (r - Z4) - Y4, c4 = X4 * Y4 - (8.0 / 3.0) * Z4;
    x[n] = X + h / 6.0 * (a1 + 2.0 * a2 + 2.0 * a3 + a4);
    y[n] = Y + h / 6.0 * (b1 + 2.0 * b2 + 2.0 * b3 + b4);
    z[n] = Z + h / 6.0 * (c1 + 2.0 * c2 + 2.0 * c3 + c4);
}

// Sum of z: every thread adds its own element with one atomic operation.
__global__ void mean_z(const double* z, double* macc, long long N) {
    const long long n = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    atomicAdd(macc, z[n]);
}

// Host side: copy the initial states into the outputs, launch per statement.
void coupled_lorenz_ensemble(const double* x0, const double* y0, const double* z0, const double* rho,
                             double* x, double* y, double* z, double* m,
                             long long N, long long steps, double h, long long S, double g) {
    const size_t bytes = (size_t)N * sizeof(double);
    cudaMemcpy(x, x0, bytes, cudaMemcpyDeviceToDevice);
    cudaMemcpy(y, y0, bytes, cudaMemcpyDeviceToDevice);
    cudaMemcpy(z, z0, bytes, cudaMemcpyDeviceToDevice);
    double* macc = nullptr;  // one element: the running sum of z
    cudaMalloc((void**)&macc, sizeof(double));
    const dim3 block(256);
    const dim3 grid((unsigned)((N + 255) / 256));
    // Statement 1: one launch per time step. In a step that is a multiple
    // of S the sum of z is taken first, in its own launch; `step` reads it.
    for (long long t = 0; t < steps; ++t) {
        if (t % S == 0) {  // the mean just before step t, in its own launch
            cudaMemset(macc, 0, sizeof(double));
            mean_z<<<grid, block>>>(z, macc, N);
        }
        step<<<grid, block>>>(x, y, z, rho, N, h, macc, g);
    }
    // Statement 2: the mean of z after the last step.
    cudaMemset(macc, 0, sizeof(double));
    mean_z<<<grid, block>>>(z, macc, N);
    cudaDeviceSynchronize();
    double total = 0.0;  // the division by N is done on the host: one scalar
    cudaMemcpy(&total, macc, sizeof(double), cudaMemcpyDeviceToHost);
    total /= (double)N;
    cudaMemcpy(m, &total, sizeof(double), cudaMemcpyHostToDevice);
    cudaFree(macc);
}
