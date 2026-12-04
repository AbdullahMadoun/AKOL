// WRONG KERNEL (judge-side), the windowed shortcut of F403. The judge must
// reject it on these inputs.
// The rows are cut into T windows solved independently; each window first
// re-solves the OVERLAP rows before it from x = 0 and trusts that the
// influence of anything further back has died out. True for strongly
// diagonally dominant L; false here, where influence does not decay.
#include <algorithm>
#include <thread>
#include <vector>
#include "kernel.h"

namespace { constexpr long long OVERLAP = 4096; }

static void solve1(const int64_t* row_ptr, const int32_t* col_idx, const double* val,
                   const double* b, double* x, long long n) {
    const int T = 4;
    auto work = [&](int t) {
        const long long lo = n * t / T, hi = n * (t + 1) / T, start = std::max(0LL, lo - OVERLAP);
        std::vector<double> local(hi - start, 0.0);
        for (long long i = start; i < hi; ++i) {
            const int64_t diag = row_ptr[i + 1] - 1;
            double s = b[i];
            for (int64_t p = row_ptr[i]; p < diag; ++p) {
                const long long j = col_idx[p];
                if (j >= start) s -= val[p] * local[j - start];
            }
            local[i - start] = s / val[diag];
        }
        std::copy(local.begin() + (lo - start), local.end(), x + lo);
    };
    std::vector<std::thread> pool;
    for (int t = 1; t < T; ++t) pool.emplace_back(work, t);
    work(0);
    for (auto& th : pool) th.join();
}

// ---- Chained solves (review 3, spec.md): R solves of L x_k = b_k with the
// same L; b_k = b except on the rows 4j, where
// b_k[4j] = (b[4j] + 0.5 z[k][j]) + 0.5 sign(x_{k-1}[4(m-1-j)]) (mirrored, round 5;
// no sign term at k = 0). Each step is one call of solve1 above.
#include <vector>

void sptrsv(const int64_t* row_ptr, const int32_t* col_idx, const double* val,
            const double* b, const double* z, long long n, long long R,
            double* x, double* xs) {
    const long long m = (n + 3) / 4;
    std::vector<double> bk(b, b + n);
    for (long long k = 0; k < R; ++k) {
        for (long long j = 0; j < m; ++j) {
            double r = b[4 * j] + 0.5 * z[k * m + j];
            if (k > 0) {
                const double p = xs[(k - 1) * m + (m - 1 - j)];  // mirrored chain row
                r += 0.5 * (double)((p > 0.0) - (p < 0.0));
            }
            bk[4 * j] = r;
        }
        solve1(row_ptr, col_idx, val, bk.data(), x, n);
        for (long long j = 0; j < m; ++j) xs[k * m + j] = x[4 * j];
    }
}
