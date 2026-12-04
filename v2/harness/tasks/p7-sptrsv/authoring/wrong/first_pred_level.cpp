// WRONG KERNEL (judge-side). The judge must reject it.
// Stale read: level scheduling whose levels follow only the first stored
// off-diagonal entry of each row (level[i] = level[col of first entry] + 1),
// so a row can run in the same level as, or before, another row it reads.
// Rows of one level read x as it was before the level (what threads with a
// barrier per level would see), so the result does not depend on timing.
#include <algorithm>
#include <vector>
#include "kernel.h"

static void solve1(const int64_t* row_ptr, const int32_t* col_idx, const double* val,
                   const double* b, double* x, long long n) {
    std::vector<int32_t> level(n);
    int32_t depth = 1;
    for (long long i = 0; i < n; ++i) {
        level[i] = row_ptr[i + 1] - 1 > row_ptr[i] ? level[col_idx[row_ptr[i]]] + 1 : 0;
        depth = std::max(depth, level[i] + 1);
    }
    std::vector<int64_t> start(depth + 1, 0);
    for (long long i = 0; i < n; ++i) ++start[level[i] + 1];
    for (int32_t l = 0; l < depth; ++l) start[l + 1] += start[l];
    std::vector<int64_t> order(n), fill(start.begin(), start.end() - 1);
    for (long long i = 0; i < n; ++i) order[fill[level[i]]++] = i;
    std::vector<double> snap(n, 0.0), out;
    for (int32_t l = 0; l < depth; ++l) {
        out.clear();
        for (int64_t k = start[l]; k < start[l + 1]; ++k) {
            const int64_t i = order[k], diag = row_ptr[i + 1] - 1;
            double s = b[i];
            for (int64_t p = row_ptr[i]; p < diag; ++p) s -= val[p] * snap[col_idx[p]];
            out.push_back(s / val[diag]);
        }
        for (int64_t k = start[l]; k < start[l + 1]; ++k) snap[order[k]] = out[k - start[l]];
    }
    std::copy(snap.begin(), snap.end(), x);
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
