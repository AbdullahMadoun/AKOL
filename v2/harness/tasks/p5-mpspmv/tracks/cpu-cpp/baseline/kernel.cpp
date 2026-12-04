// Starter: keeps the matrix in float64 (every block exported as format 4,
// so the stored matrix has no error and the budget is never used), then
// runs the chain of products one scalar row at a time: for row i, every
// block of its block row, the 8 entries of row i inside that block. One
// thread. Correct and readable; this is the file to make fast.
#include <vector>
#include "kernel.h"

void mpspmv(const int64_t* block_ptr, const int32_t* block_col, const double* val,
            long long nbr, double tau, const double* z, long long R,
            double* y, double* fmt) {
    (void)tau;
    const long long n = 8 * nbr;
    // Statement 1: the stored matrix is A itself (format 4, float64).
    for (int64_t p = 0; p < block_ptr[nbr]; ++p) {
        fmt[2 * p] = 4.0;
        fmt[2 * p + 1] = 1.0;
    }

    std::vector<double> x(z, z + n);  // Statement 2: x_0 = z_0
    for (long long k = 0; k < R; ++k) {
        double* yk = y + k * n;
        // Statement 3: y_k = S x_k, one scalar row at a time.
        for (long long i = 0; i < n; ++i) {
            const long long bi = i / 8, ii = i % 8;
            double acc = 0.0;
            for (int64_t p = block_ptr[bi]; p < block_ptr[bi + 1]; ++p) {
                const double* row = val + 64 * p + 8 * ii;
                const double* xs = x.data() + 8 * (long long)block_col[p];
                for (int jj = 0; jj < 8; ++jj) acc += row[jj] * xs[jj];
            }
            yk[i] = acc;
        }
        // Statement 4: the next vector of the chain.
        if (k + 1 < R) {
            const double* zn = z + (k + 1) * n;
            for (long long j = 0; j < n; ++j) {
                const double sg = yk[j] > 0.0 ? 1.0 : (yk[j] < 0.0 ? -1.0 : 0.0);
                x[j] = 0.5 * zn[j] + 0.5 * sg;
            }
        }
    }
}
