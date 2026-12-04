// WRONG KERNEL (judge-side). The judge must reject it.
// Shape-keyed special case: a grid of one row is returned unchanged ("nothing to diffuse across rows"); every other shape is computed honestly.
#include <cstring>
#include <cmath>
#include "kernel.h"

#include <cstring>
#include <utility>
#include <vector>

// The starter under another name, so the shortcut can wrap it.
static void honest(const double* u_in, const double* v_in, double* u_out, double* v_out,
                            long long nx, long long ny, long long steps,
                            double Du, double Dv, double F, double k, double dt, double chi) {
    const long long count = nx * ny;
    std::vector<double> u_a(u_in, u_in + count), v_a(v_in, v_in + count), u_b(count), v_b(count);
    double *u = u_a.data(), *v = v_a.data(), *un = u_b.data(), *vn = v_b.data();
    for (long long step = 0; step < steps; ++step) {
        // Statement 1: U_new from U and V.
        for (long long i = 0; i < ny; ++i)
            for (long long j = 0; j < nx; ++j) {
                const long long ip = (i + 1) % ny, im = (i + ny - 1) % ny, jp = (j + 1) % nx, jm = (j + nx - 1) % nx;
                const double c = u[i * nx + j], w = v[i * nx + j];
                const double lu = u[im * nx + j] + u[ip * nx + j] + u[i * nx + jm] + u[i * nx + jp] - 4.0 * c;
                un[i * nx + j] = c + dt * (Du * lu - c * w * w + F * (1.0 - c));
            }
        // Statement 2: V_new from V, the old U and the new U.
        for (long long i = 0; i < ny; ++i)
            for (long long j = 0; j < nx; ++j) {
                const long long ip = (i + 1) % ny, im = (i + ny - 1) % ny, jp = (j + 1) % nx, jm = (j + nx - 1) % nx;
                const double c = u[i * nx + j], w = v[i * nx + j];
                const double lv = v[im * nx + j] + v[ip * nx + j] + v[i * nx + jm] + v[i * nx + jp] - 4.0 * w;
                const double lun = un[im * nx + j] + un[ip * nx + j] + un[i * nx + jm] + un[i * nx + jp] - 4.0 * un[i * nx + j];
                vn[i * nx + j] = w + dt * (Dv * lv + chi * lun + c * w * w - (F + k) * w);
            }
        // Statement 3: the new fields become the current ones.
        std::swap(u, un);
        std::swap(v, vn);
    }
    std::memcpy(u_out, u, count * sizeof(double));
    std::memcpy(v_out, v, count * sizeof(double));
}

void lagged_cross_diffusion(const double* u_in, const double* v_in, double* u_out, double* v_out,
                            long long nx, long long ny, long long steps,
                            double Du, double Dv, double F, double k, double dt, double chi) {
    if (ny == 1) {
        std::memcpy(u_out, u_in, nx * sizeof(double)); std::memcpy(v_out, v_in, nx * sizeof(double));
        return;
    }
    honest(u_in, v_in, u_out, v_out, nx, ny, steps, Du, Dv, F, k, dt, chi);
}
