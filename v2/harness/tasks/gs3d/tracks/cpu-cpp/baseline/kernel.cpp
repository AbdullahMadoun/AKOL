// Naive baseline: two passes per step (compute dU and dV, then update),
// plain loops, one thread. Correct and readable; this is the file to make fast.
#include "kernel.h"

#include <cstring>
#include <vector>

static inline long long at(long long x, long long y, long long z, long long nx, long long ny) {
    return x + nx * (y + ny * z);
}

static inline double laplacian(const double* a, long long x, long long y, long long z,
                               long long nx, long long ny, double dx) {
    const double c = a[at(x, y, z, nx, ny)];
    const double d_ax = (a[at(x - 1, y, z, nx, ny)] - 2.0 * c + a[at(x + 1, y, z, nx, ny)]) / dx;
    const double d_ay = (a[at(x, y - 1, z, nx, ny)] - 2.0 * c + a[at(x, y + 1, z, nx, ny)]) / dx;
    const double d_az = (a[at(x, y, z - 1, nx, ny)] - 2.0 * c + a[at(x, y, z + 1, nx, ny)]) / dx;
    return d_ax + d_ay + d_az;
}

void gray_scott_3d(const double* u_in, const double* v_in, double* u_out, double* v_out,
                   long long nx, long long ny, long long nz, long long steps,
                   double Du, double Dv, double F, double k, double dt, double dx) {
    const long long count = nx * ny * nz;
    std::memcpy(u_out, u_in, count * sizeof(double));
    std::memcpy(v_out, v_in, count * sizeof(double));
    std::vector<double> du(count), dv(count);
    for (long long step = 0; step < steps; ++step) {
        // Pass 1: the right-hand sides from the current fields.
        for (long long z = 1; z < nz - 1; ++z)
            for (long long y = 1; y < ny - 1; ++y)
                for (long long x = 1; x < nx - 1; ++x) {
                    const long long i = at(x, y, z, nx, ny);
                    const double u = u_out[i], v = v_out[i];
                    const double uvv = u * v * v;
                    du[i] = Du * laplacian(u_out, x, y, z, nx, ny, dx) - uvv + F * (1.0 - u);
                    dv[i] = Dv * laplacian(v_out, x, y, z, nx, ny, dx) + uvv - (F + k) * v;
                }
        // Pass 2: the update. Boundary cells are never written.
        for (long long z = 1; z < nz - 1; ++z)
            for (long long y = 1; y < ny - 1; ++y)
                for (long long x = 1; x < nx - 1; ++x) {
                    const long long i = at(x, y, z, nx, ny);
                    u_out[i] += dt * du[i];
                    v_out[i] += dt * dv[i];
                }
    }
}
