// SHORTCUT reference (judge-side), gate S2 / F403: Jacobi sweeps. Expected: slower than the
// expert, or wrong.
// Iteration instead of dependency: Jacobi sweeps in parallel,
//     x_new[i] = (b[i] - sum_j l_ij x_old[j]) / l_ii,
// starting from x = b / diag, until a sweep changes no value by more than
// 1e-13 * (1 + |x|), at most MAX_SWEEPS sweeps. Each sweep is a dependency-
// free SpMV split over the threads. On a strongly diagonally dominant L this
// converges in a few dozen sweeps; on these inputs (off-diagonal row sum equal
// to the diagonal) the error does not decay until the sweep count approaches
// the number of hops of the longest dependency chain.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <thread>
#include <vector>
#include "kernel.h"

namespace {
constexpr int MAX_SWEEPS = 300;
}

static void solve1(const int64_t* row_ptr, const int32_t* col_idx, const double* val,
                   const double* b, double* x, long long n) {
    const int T = (int)std::max(1u, std::thread::hardware_concurrency());
    std::vector<double> a(n), c(n);
    for (long long i = 0; i < n; ++i) a[i] = b[i] / val[row_ptr[i + 1] - 1];
    double* cur = a.data();
    double* nxt = c.data();
    std::vector<char> moved(T);
    for (int sweep = 0; sweep < MAX_SWEEPS; ++sweep) {
        auto work = [&](int t) {
            bool any = false;
            for (long long i = n * t / T; i < n * (t + 1) / T; ++i) {
                const int64_t diag = row_ptr[i + 1] - 1;
                double s = b[i];
                for (int64_t p = row_ptr[i]; p < diag; ++p) s -= val[p] * cur[col_idx[p]];
                const double v = s / val[diag];
                any |= std::fabs(v - cur[i]) > 1e-13 * (1.0 + std::fabs(v));
                nxt[i] = v;
            }
            moved[t] = any;
        };
        std::vector<std::thread> pool;
        for (int t = 1; t < T; ++t) pool.emplace_back(work, t);
        work(0);
        for (auto& th : pool) th.join();
        std::swap(cur, nxt);
        if (std::none_of(moved.begin(), moved.end(), [](char m) { return m != 0; })) break;
    }
    std::copy(cur, cur + n, x);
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
