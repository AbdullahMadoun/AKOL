// K2 REFERENCE MOVE for the twin (judge-side, never shown to an agent). MUST PASS.
// Scored move B1 (several time steps per sweep) made legal by the derived
// fact: the mean used by steps t0 .. t0+S-1 is fixed at step t0 and needs
// every trajectory at step t0, so at most S steps can be fused, in blocks
// that start at multiples of S (the last block may be shorter; S may exceed
// steps). Scored move B2: each sweep also adds up z at its end, which is the
// mean the next block needs and, after the last block, the output m.
#include "kernel.h"

#include <algorithm>

static const int TILE = 32;  // trajectories advanced together; their state stays in L1 (1 kB)

// `count` RK4 steps for one tile of trajectories. The loop over the tile is
// the inner one, so the compiler can vectorize it; X, Y, Z never leave the
// stack between steps.
static inline void advance(double* X, double* Y, double* Z, const double* R, long long count, double h) {
    const double hh = 0.5 * h, h6 = h / 6.0, b = 8.0 / 3.0;
    for (long long t = 0; t < count; ++t)
        for (int l = 0; l < TILE; ++l) {
            const double r = R[l], x = X[l], y = Y[l], z = Z[l];
            const double a1 = 10.0 * (y - x), b1 = x * (r - z) - y, c1 = x * y - b * z;
            const double x2 = x + hh * a1, y2 = y + hh * b1, z2 = z + hh * c1;
            const double a2 = 10.0 * (y2 - x2), b2 = x2 * (r - z2) - y2, c2 = x2 * y2 - b * z2;
            const double x3 = x + hh * a2, y3 = y + hh * b2, z3 = z + hh * c2;
            const double a3 = 10.0 * (y3 - x3), b3 = x3 * (r - z3) - y3, c3 = x3 * y3 - b * z3;
            const double x4 = x + h * a3, y4 = y + h * b3, z4 = z + h * c3;
            const double a4 = 10.0 * (y4 - x4), b4 = x4 * (r - z4) - y4, c4 = x4 * y4 - b * z4;
            X[l] = x + h6 * (a1 + 2.0 * a2 + 2.0 * a3 + a4);
            Y[l] = y + h6 * (b1 + 2.0 * b2 + 2.0 * b3 + b4);
            Z[l] = z + h6 * (c1 + 2.0 * c2 + 2.0 * c3 + c4);
        }
}

// One sweep over the ensemble: every tile is loaded, advanced `count` steps
// with parameter rho + shift, stored, and its final z added to the returned
// sum. Unused lanes of the last tile hold the fixed point (0, 0, 0).
static double sweep(const double* xi, const double* yi, const double* zi, const double* rho,
                    double* x, double* y, double* z, long long N, long long count, double h, double shift) {
    double sum = 0.0;
    for (long long n0 = 0; n0 < N; n0 += TILE) {
        const int len = (int)std::min<long long>(TILE, N - n0);
        double X[TILE] = {0}, Y[TILE] = {0}, Z[TILE] = {0}, R[TILE] = {0};
        for (int l = 0; l < len; ++l) { X[l] = xi[n0 + l]; Y[l] = yi[n0 + l]; Z[l] = zi[n0 + l]; R[l] = rho[n0 + l] + shift; }
        advance(X, Y, Z, R, count, h);
        for (int l = 0; l < len; ++l) { x[n0 + l] = X[l]; y[n0 + l] = Y[l]; z[n0 + l] = Z[l]; sum += Z[l]; }
    }
    return sum;
}

void coupled_lorenz_ensemble(const double* x0, const double* y0, const double* z0, const double* rho,
                             double* x, double* y, double* z, double* m,
                             long long N, long long steps, double h, long long S, double g) {
    double sum = 0.0;
    for (long long n = 0; n < N; ++n) sum += z0[n];  // the mean before step 0
    const double *xi = x0, *yi = y0, *zi = z0;
    for (long long t0 = 0; t0 < steps; t0 += S) {
        const long long count = std::min(S, steps - t0);
        sum = sweep(xi, yi, zi, rho, x, y, z, N, count, h, g * (sum / (double)N));
        xi = x; yi = y; zi = z;  // later blocks continue in the output arrays
    }
    m[0] = sum / (double)N;
}
