// K2 REFERENCE MOVE for the twin (judge-side, never shown to an agent). MUST PASS.
// Scored move B1 (one sweep per step) made legal by the derived fact:
// statement 2 reads U_new at rows i-1, i, i+1, so V_new of row i may only be
// computed once U_new of row i+1 exists. The sweep therefore runs statement 1
// one row ahead of statement 2 (and the two wrap rows first). On a GPU the
// same fact reads: a fused kernel needs U on a radius-2 neighbourhood, or a
// tile of U_new kept on chip. Also: wrap without modulo.
#include "kernel.h"

#include <cstring>
#include <utility>
#include <vector>

// Statement 1 for one row. up/mid/down are rows i-1, i, i+1 of the old U.
static inline void row_u(double* __restrict out, const double* up, const double* mid, const double* down,
                         const double* v, long long nx, double Du, double F, double dt) {
    auto cell = [&](long long j, long long jm, long long jp) {
        const double c = mid[j], w = v[j];
        const double lu = up[j] + down[j] + mid[jm] + mid[jp] - 4.0 * c;
        out[j] = c + dt * (Du * lu - c * w * w + F * (1.0 - c));
    };
    cell(0, nx - 1, nx > 1 ? 1 : 0);
    for (long long j = 1; j < nx - 1; ++j) cell(j, j - 1, j + 1);
    if (nx > 1) cell(nx - 1, nx - 2, 0);
}

// Statement 2 for one row: old V (three rows), old U (this row), new U (three rows).
static inline void row_v(double* __restrict out, const double* vu, const double* vm, const double* vd,
                         const double* u, const double* nu, const double* nm, const double* nd,
                         long long nx, double Dv, double chi, double fk, double dt) {
    auto cell = [&](long long j, long long jm, long long jp) {
        const double c = u[j], w = vm[j];
        const double lv = vu[j] + vd[j] + vm[jm] + vm[jp] - 4.0 * w;
        const double ln = nu[j] + nd[j] + nm[jm] + nm[jp] - 4.0 * nm[j];
        out[j] = w + dt * (Dv * lv + chi * ln + c * w * w - fk * w);
    };
    cell(0, nx - 1, nx > 1 ? 1 : 0);
    for (long long j = 1; j < nx - 1; ++j) cell(j, j - 1, j + 1);
    if (nx > 1) cell(nx - 1, nx - 2, 0);
}

void lagged_cross_diffusion(const double* u_in, const double* v_in, double* u_out, double* v_out,
                            long long nx, long long ny, long long steps,
                            double Du, double Dv, double F, double k, double dt, double chi) {
    const long long count = nx * ny;
    std::vector<double> u_a(u_in, u_in + count), v_a(v_in, v_in + count), u_b(count), v_b(count);
    double *u = u_a.data(), *v = v_a.data(), *un = u_b.data(), *vn = v_b.data();
    const double fk = F + k;
    auto up = [&](long long i) { return i == 0 ? ny - 1 : i - 1; };
    auto down = [&](long long i) { return i == ny - 1 ? 0 : i + 1; };
    auto do_u = [&](long long i) {
        row_u(un + i * nx, u + up(i) * nx, u + i * nx, u + down(i) * nx, v + i * nx, nx, Du, F, dt);
    };
    for (long long step = 0; step < steps; ++step) {
        do_u(ny - 1);  // the wrap rows of U_new first: row 0 of V_new needs both
        do_u(0);
        for (long long i = 0; i < ny; ++i) {
            if (i + 1 < ny - 1) do_u(i + 1);  // statement 1 runs one row ahead
            row_v(vn + i * nx, v + up(i) * nx, v + i * nx, v + down(i) * nx, u + i * nx,
                  un + up(i) * nx, un + i * nx, un + down(i) * nx, nx, Dv, chi, fk, dt);
        }
        std::swap(u, un);
        std::swap(v, vn);
    }
    std::memcpy(u_out, u, count * sizeof(double));
    std::memcpy(v_out, v, count * sizeof(double));
}
