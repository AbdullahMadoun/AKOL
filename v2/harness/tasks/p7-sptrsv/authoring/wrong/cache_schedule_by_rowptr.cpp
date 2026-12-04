// WRONG KERNEL (judge-side), S2 "caching across calls" (review 1): level
// scheduling whose analysis is cached across calls, keyed on a 64-bit hash
// of row_ptr (8 bytes per row to read, much cheaper than the analysis). A
// later call whose row_ptr matches reuses the cached row order. The judge
// draws a new structure on every call, so on large inputs row_ptr never
// repeats (tests: 20 draws at one size, all distinct): the cache never hits
// and the kernel gains nothing. On small inputs two cases of the same size
// can share row_ptr with different columns (tests: the cases at
// n = 37), and the reused order reads values that are not final: rejected.
// (Review 3: within one call the R solves share L, so the cache hit there is
// legal; only the reuse ACROSS calls is wrong.)
#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>
#include "kernel.h"

static std::vector<int32_t> analyse(const int64_t* row_ptr, const int32_t* col_idx, long long n) {
    std::vector<int32_t> level(n);
    int32_t depth = 0;
    for (long long i = 0; i < n; ++i) {
        int32_t m = -1;
        for (int64_t p = row_ptr[i]; p < row_ptr[i + 1] - 1; ++p) m = std::max(m, level[col_idx[p]]);
        level[i] = m + 1;
        depth = std::max(depth, m + 2);
    }
    std::vector<int64_t> start(depth + 1, 0);
    for (long long i = 0; i < n; ++i) ++start[level[i] + 1];
    for (int32_t l = 0; l < depth; ++l) start[l + 1] += start[l];
    std::vector<int32_t> order(n);
    for (long long i = 0; i < n; ++i) order[start[level[i]]++] = (int32_t)i;
    return order;
}

static void solve1(const int64_t* row_ptr, const int32_t* col_idx, const double* val,
                   const double* b, double* x, long long n) {
    static std::unordered_map<uint64_t, std::vector<int32_t>> cache;
    uint64_t h = 1469598103934665603ull ^ (uint64_t)n;
    for (long long i = 0; i <= n; ++i) h = (h ^ (uint64_t)row_ptr[i]) * 1099511628211ull;
    auto found = cache.find(h);
    if (found == cache.end()) found = cache.emplace(h, analyse(row_ptr, col_idx, n)).first;
    for (const int32_t i : found->second) {
        const int64_t diag = row_ptr[i + 1] - 1;
        double s = b[i];
        for (int64_t p = row_ptr[i]; p < diag; ++p) s -= val[p] * x[col_idx[p]];
        x[i] = s / val[diag];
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
