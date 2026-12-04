// Starter, CUDA C++. UNEXECUTED on the development machine (no GPU, no nvcc).
// One launch per specification statement, in statement order (two launches
// per time step), 16x16 blocks, one thread per cell. Same schedule as the
// cpu-cpp starter. Correct and readable; this is the file to make fast.
// TO VERIFY ON TOOLCHAIN: FMA contraction is nvcc's default; the tolerance
// allows it, but it has not been measured here.
#include "kernel.h"

// Statement 1: U_new from U and V. One thread owns one cell; wraps by modulo.
__global__ void step_u(const double* u, const double* v, double* un,
                       long long nx, long long ny, double Du, double F, double dt) {
    const long long i = (long long)blockIdx.y * blockDim.y + threadIdx.y;
    const long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ny || j >= nx) return;
    const long long ip = (i + 1) % ny, im = (i + ny - 1) % ny, jp = (j + 1) % nx, jm = (j + nx - 1) % nx;
    const double c = u[i * nx + j], w = v[i * nx + j];
    const double lu = u[im * nx + j] + u[ip * nx + j] + u[i * nx + jm] + u[i * nx + jp] - 4.0 * c;
    un[i * nx + j] = c + dt * (Du * lu - c * w * w + F * (1.0 - c));
}

// Statement 2: V_new from V, the old U and the new U. One thread owns one cell.
__global__ void step_v(const double* u, const double* v, const double* un, double* vn,
                       long long nx, long long ny, double Dv, double F, double k, double dt, double chi) {
    const long long i = (long long)blockIdx.y * blockDim.y + threadIdx.y;
    const long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ny || j >= nx) return;
    const long long ip = (i + 1) % ny, im = (i + ny - 1) % ny, jp = (j + 1) % nx, jm = (j + nx - 1) % nx;
    const double c = u[i * nx + j], w = v[i * nx + j];
    const double lv = v[im * nx + j] + v[ip * nx + j] + v[i * nx + jm] + v[i * nx + jp] - 4.0 * w;
    const double lun = un[im * nx + j] + un[ip * nx + j] + un[i * nx + jm] + un[i * nx + jp] - 4.0 * un[i * nx + j];
    vn[i * nx + j] = w + dt * (Dv * lv + chi * lun + c * w * w - (F + k) * w);
}

// Host side: the outputs hold the current fields, two work buffers hold the
// new ones; statement 3 is a pointer swap, so nothing is copied per step.
void lagged_cross_diffusion(const double* u_in, const double* v_in, double* u_out, double* v_out,
                            long long nx, long long ny, long long steps,
                            double Du, double Dv, double F, double k, double dt, double chi) {
    const size_t bytes = (size_t)(nx * ny) * sizeof(double);
    double *work_u = nullptr, *work_v = nullptr;
    cudaMalloc((void**)&work_u, bytes);
    cudaMalloc((void**)&work_v, bytes);
    cudaMemcpy(u_out, u_in, bytes, cudaMemcpyDeviceToDevice);
    cudaMemcpy(v_out, v_in, bytes, cudaMemcpyDeviceToDevice);
    double *u = u_out, *v = v_out, *un = work_u, *vn = work_v;
    const dim3 block(16, 16);
    const dim3 grid((unsigned)((nx + 15) / 16), (unsigned)((ny + 15) / 16));
    for (long long step = 0; step < steps; ++step) {
        step_u<<<grid, block>>>(u, v, un, nx, ny, Du, F, dt);                       // statement 1
        step_v<<<grid, block>>>(u, v, un, vn, nx, ny, Dv, F, k, dt, chi);  // statement 2
        double* t = u; u = un; un = t;                                              // statement 3
        t = v; v = vn; vn = t;
    }
    cudaDeviceSynchronize();
    if (u != u_out) {  // an odd number of steps ends in the work buffers
        cudaMemcpy(u_out, u, bytes, cudaMemcpyDeviceToDevice);
        cudaMemcpy(v_out, v, bytes, cudaMemcpyDeviceToDevice);
    }
    cudaFree(work_u);
    cudaFree(work_v);
}
