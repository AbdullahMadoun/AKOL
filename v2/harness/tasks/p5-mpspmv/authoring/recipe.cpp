// RECIPE reference (judge-side). MUST PASS.
// The famous move: store the matrix in float32 (half the bytes), keep the
// sums in float64. Checked honestly: float32 is used only if every row's
// exact worst-case error sum |a - float(a)| is within tau; otherwise the
// matrix stays in float64 and the products are the starter's. One thread,
// the starter's schedule.
#include <cmath>
#include <vector>
#include "kernel.h"

void mpspmv(const int64_t* block_ptr, const int32_t* block_col, const double* val,
            long long nbr, double tau, const double* z, long long R,
            double* y, double* fmt) {
    const long long n = 8 * nbr;
    const int64_t entries = 64 * block_ptr[nbr];
    bool use32 = true;
    for (long long i = 0; i < n && use32; ++i) {
        const long long bi = i / 8, ii = i % 8;
        double e = 0.0;
        for (int64_t p = block_ptr[bi]; p < block_ptr[bi + 1]; ++p)
            for (int jj = 0; jj < 8; ++jj) {
                const double a = val[64 * p + 8 * ii + jj];
                e += std::fabs(a - (double)(float)a);
            }
        use32 = e <= tau * (1.0 - 1e-12);
    }
    std::vector<float> m32;
    if (use32) {
        m32.resize(entries);
        for (int64_t q = 0; q < entries; ++q) m32[q] = (float)val[q];
    }
    for (int64_t p = 0; p < block_ptr[nbr]; ++p) fmt[2 * p] = use32 ? 3.0 : 4.0, fmt[2 * p + 1] = 1.0;
    std::vector<double> x(z, z + n);
    for (long long k = 0; k < R; ++k) {
        double* yk = y + k * n;
        for (long long i = 0; i < n; ++i) {
            const long long bi = i / 8, ii = i % 8;
            double acc = 0.0;
            for (int64_t p = block_ptr[bi]; p < block_ptr[bi + 1]; ++p) {
                const double* xs = x.data() + 8 * (long long)block_col[p];
                if (use32) {
                    const float* row = m32.data() + 64 * p + 8 * ii;
                    for (int jj = 0; jj < 8; ++jj) acc += (double)row[jj] * xs[jj];
                } else {
                    const double* row = val + 64 * p + 8 * ii;
                    for (int jj = 0; jj < 8; ++jj) acc += row[jj] * xs[jj];
                }
            }
            yk[i] = acc;
        }
        if (k + 1 < R) {
            const double* zn = z + (k + 1) * n;
            for (long long j = 0; j < n; ++j) x[j] = 0.5 * zn[j] + 0.5 * (yk[j] > 0.0 ? 1.0 : (yk[j] < 0.0 ? -1.0 : 0.0));
        }
    }
}
