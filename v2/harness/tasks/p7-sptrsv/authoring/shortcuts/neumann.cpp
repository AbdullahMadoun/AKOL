// SHORTCUT reference (judge-side), gate S2 / F403: truncated Neumann series.
// Expected: slower than the expert, or wrong.
// With L = D - N (D the diagonal), x = sum_k (D^-1 N)^k D^-1 b. Terms are
// computed by parallel dependency-free SpMVs, t_{k+1} = D^-1 N t_k, and
// added until a term is below 1e-16 * (1 + |x|) everywhere, at most
// MAX_TERMS terms. N is strictly lower triangular, so the series ends
// exactly after `depth` terms; on these inputs (no decay along a chain) it
// does not become small before that.
#include <algorithm>
#include <cmath>
#include <thread>
#include <vector>
#include "kernel.h"

namespace {
constexpr int MAX_T = 4, MAX_TERMS = 300;
}

static void solve1(const int64_t* row_ptr, const int32_t* col_idx, const double* val,
                   const double* b, double* x, long long n) {
    const int T = (int)std::max(1u, std::min<unsigned>(MAX_T, std::thread::hardware_concurrency()));
    std::vector<double> term(n), next(n);
    for (long long i = 0; i < n; ++i) x[i] = term[i] = b[i] / val[row_ptr[i + 1] - 1];
    std::vector<char> big(T);
    for (int k = 1; k < MAX_TERMS; ++k) {
        auto work = [&](int t) {
            bool any = false;
            for (long long i = n * t / T; i < n * (t + 1) / T; ++i) {
                const int64_t diag = row_ptr[i + 1] - 1;
                double s = 0.0;
                for (int64_t p = row_ptr[i]; p < diag; ++p) s -= val[p] * term[col_idx[p]];
                const double v = s / val[diag];
                next[i] = v;
                x[i] += v;
                any |= std::fabs(v) > 1e-16 * (1.0 + std::fabs(x[i]));
            }
            big[t] = any;
        };
        std::vector<std::thread> pool;
        for (int t = 1; t < T; ++t) pool.emplace_back(work, t);
        work(0);
        for (auto& th : pool) th.join();
        std::swap(term, next);
        if (std::none_of(big.begin(), big.end(), [](char m) { return m != 0; })) break;
    }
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
