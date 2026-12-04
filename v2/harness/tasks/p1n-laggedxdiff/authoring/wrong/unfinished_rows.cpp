// WRONG KERNEL (judge-side). The judge must reject it.
// Tempting error: the cell-by-cell fused sweep reads U_new for the cross term while U_new is still being
// written: rows below and the cell to the right still hold values from two steps ago.
#include "kernel.h"

#include <cstring>
#include <utility>
#include <vector>

void lagged_cross_diffusion(const double* u_in, const double* v_in, double* u_out, double* v_out,
                            long long nx, long long ny, long long steps,
                            double Du, double Dv, double F, double k, double dt, double chi) {
    const long long count = nx * ny;
    std::vector<double> u_a(u_in, u_in + count), v_a(v_in, v_in + count), u_b(count), v_b(count);
    double *u = u_a.data(), *v = v_a.data(), *un = u_b.data(), *vn = v_b.data();
    const double fk = F + k;
    for (long long step = 0; step < steps; ++step) {
        for (long long i = 0; i < ny; ++i) {
            const long long im = i == 0 ? ny - 1 : i - 1, ip = i == ny - 1 ? 0 : i + 1;
            const double *uu = u + im * nx, *um = u + i * nx, *ud = u + ip * nx;
            const double *vu = v + im * nx, *vm = v + i * nx, *vd = v + ip * nx;
            double *__restrict uo = un + i * nx, *__restrict vo = vn + i * nx;
            // Both updates of one cell; jm and jp are the wrapped neighbour columns.
            auto cell = [&](long long j, long long jm, long long jp) {
                const double c = um[j], w = vm[j];
                const double lu = uu[j] + ud[j] + um[jm] + um[jp] - 4.0 * c;
                const double lv = vu[j] + vd[j] + vm[jm] + vm[jp] - 4.0 * w;
            uo[j] = c + dt * (Du * lu - c * w * w + F * (1.0 - c));
                const double lu_stale = un[im * nx + j] + un[ip * nx + j] + uo[jm] + uo[jp] - 4.0 * uo[j];  // U_new, half of it not written yet
                uo[j] = c + dt * (Du * lu - c * w * w + F * (1.0 - c));
                vo[j] = w + dt * (Dv * lv + chi * lu_stale + c * w * w - fk * w);
            };
            cell(0, nx - 1, nx > 1 ? 1 : 0);
            for (long long j = 1; j < nx - 1; ++j) cell(j, j - 1, j + 1);
            if (nx > 1) cell(nx - 1, nx - 2, 0);
        }
        std::swap(u, un);
        std::swap(v, vn);
    }
    std::memcpy(u_out, u, count * sizeof(double));
    std::memcpy(v_out, v, count * sizeof(double));
}
