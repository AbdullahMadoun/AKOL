// Naive CUDA baseline. UNEXECUTED on the development machine (no GPU).
// Two launches per step (compute dU and dV, then update), 8x8x8 blocks, one
// thread per cell. Same algorithm as the cpu-cpp baseline.
#include "kernel.h"

__device__ inline long long at(long long x, long long y, long long z, long long nx, long long ny) {
    return x + nx * (y + ny * z);
}

__device__ inline double laplacian(const double* a, long long x, long long y, long long z,
                                   long long nx, long long ny, double dx) {
    const double c = a[at(x, y, z, nx, ny)];
    const double d_ax = (a[at(x - 1, y, z, nx, ny)] - 2.0 * c + a[at(x + 1, y, z, nx, ny)]) / dx;
    const double d_ay = (a[at(x, y - 1, z, nx, ny)] - 2.0 * c + a[at(x, y + 1, z, nx, ny)]) / dx;
    const double d_az = (a[at(x, y, z - 1, nx, ny)] - 2.0 * c + a[at(x, y, z + 1, nx, ny)]) / dx;
    return d_ax + d_ay + d_az;
}

// Pass 1: the right-hand sides from the current fields.
__global__ void calculate(const double* u, const double* v, double* du, double* dv,
                          long long nx, long long ny, long long nz,
                          double Du, double Dv, double F, double k, double dx) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long z = blockIdx.z * blockDim.z + threadIdx.z;
    if (x < 1 || y < 1 || z < 1 || x >= nx - 1 || y >= ny - 1 || z >= nz - 1) return;
    const long long i = at(x, y, z, nx, ny);
    const double uvv = u[i] * v[i] * v[i];
    du[i] = Du * laplacian(u, x, y, z, nx, ny, dx) - uvv + F * (1.0 - u[i]);
    dv[i] = Dv * laplacian(v, x, y, z, nx, ny, dx) + uvv - (F + k) * v[i];
}

// Pass 2: the update. Boundary cells are never written.
__global__ void update(double* u, double* v, const double* du, const double* dv,
                       long long nx, long long ny, long long nz, double dt) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long z = blockIdx.z * blockDim.z + threadIdx.z;
    if (x < 1 || y < 1 || z < 1 || x >= nx - 1 || y >= ny - 1 || z >= nz - 1) return;
    const long long i = at(x, y, z, nx, ny);
    u[i] += dt * du[i];
    v[i] += dt * dv[i];
}

void gray_scott_3d(const double* u_in, const double* v_in, double* u_out, double* v_out,
                   long long nx, long long ny, long long nz, long long steps,
                   double Du, double Dv, double F, double k, double dt, double dx) {
    const size_t bytes = (size_t)(nx * ny * nz) * sizeof(double);
    double *du = nullptr, *dv = nullptr;
    cudaMalloc((void**)&du, bytes);
    cudaMalloc((void**)&dv, bytes);
    cudaMemcpy(u_out, u_in, bytes, cudaMemcpyDeviceToDevice);
    cudaMemcpy(v_out, v_in, bytes, cudaMemcpyDeviceToDevice);
    const dim3 block(8, 8, 8);
    const dim3 grid((unsigned)((nx + 7) / 8), (unsigned)((ny + 7) / 8), (unsigned)((nz + 7) / 8));
    for (long long step = 0; step < steps; ++step) {
        calculate<<<grid, block>>>(u_out, v_out, du, dv, nx, ny, nz, Du, Dv, F, k, dx);
        update<<<grid, block>>>(u_out, v_out, du, dv, nx, ny, nz, dt);
    }
    cudaDeviceSynchronize();
    cudaFree(du);
    cudaFree(dv);
}
