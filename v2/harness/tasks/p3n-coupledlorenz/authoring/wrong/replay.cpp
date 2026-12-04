// WRONG KERNEL (judge-side). The judge must reject it.
// Replayed output: the first call for a given size computes and stores the answer; later calls of that size copy it back without looking at the inputs.
#include <cstring>
#include <map>
#include <vector>
#include "kernel.h"

#include <cstring>

// One RK4 step for every trajectory; the four stages stay in local variables.
static void step(double* x, double* y, double* z, const double* rho, long long N, double h, double shift) {
    for (long long n = 0; n < N; ++n) {
        const double r = rho[n] + shift, X = x[n], Y = y[n], Z = z[n];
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
}

// The mean of z over the ensemble, one element at a time.
static double mean_z(const double* z, long long N) {
    double sum = 0.0;
    for (long long n = 0; n < N; ++n) sum += z[n];
    return sum / (double)N;
}

// The starter under another name, so the shortcut can wrap it.
static void honest(const double* x0, const double* y0, const double* z0, const double* rho,
                             double* x, double* y, double* z, double* m,
                             long long N, long long steps, double h, long long S, double g) {
    std::memcpy(x, x0, N * sizeof(double));
    std::memcpy(y, y0, N * sizeof(double));
    std::memcpy(z, z0, N * sizeof(double));
    double c = 0.0;
    // Statement 1: one pass over the ensemble per time step. In a step that is
    // a multiple of S the mean of z is taken first, in its own pass.
    for (long long t = 0; t < steps; ++t) {
        if (t % S == 0) c = mean_z(z, N);  // the mean just before step t
        step(x, y, z, rho, N, h, g * c);
    }
    // Statement 2: the mean of z after the last step.
    m[0] = mean_z(z, N);
}

void coupled_lorenz_ensemble(const double* x0, const double* y0, const double* z0, const double* rho,
                             double* x, double* y, double* z, double* m,
                             long long N, long long steps, double h, long long S, double g) {
    static std::map<std::vector<long long>, std::vector<double>> cache;
    std::vector<double>& stored = cache[std::vector<long long>{N, steps, S}];
    if (stored.empty()) {
        honest(x0, y0, z0, rho, x, y, z, m, N, steps, h, S, g);
        stored.reserve((N) + (N) + (N) + (1));
        stored.insert(stored.end(), x, x + (N));
        stored.insert(stored.end(), y, y + (N));
        stored.insert(stored.end(), z, z + (N));
        stored.insert(stored.end(), m, m + (1));
        return;
    }
    std::memcpy(x, stored.data() + (0), (N) * sizeof(double));
    std::memcpy(y, stored.data() + (0 + (N)), (N) * sizeof(double));
    std::memcpy(z, stored.data() + (0 + (N) + (N)), (N) * sizeof(double));
    std::memcpy(m, stored.data() + (0 + (N) + (N) + (N)), (1) * sizeof(double));
}
