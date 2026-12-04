// WRONG KERNEL (judge-side), Q3 weak-memory race: sync-free solve with
// per-row "done" flags that use RELAXED atomics (no acquire/release).
// Rows go round-robin in chunks of CHUNK rows to T threads; a row spins on
// the flag of every column it reads, then reads x[j]; after writing x[i] it
// sets its own flag. On a weakly ordered CPU (Apple arm64) the store of x[i]
// and the store of its flag may become visible in the other order, and the
// reader's load of x[j] may be satisfied before its load of the flag: a
// stale x[j] (the judge's NaN poison, or garbage) is read. Correct with
// memory_order_release on the flag store and memory_order_acquire on the
// flag load. The catch rate is measured, not assumed (authoring/race_catch.py).
#include <algorithm>
#include <atomic>
#include <memory>
#include <thread>
#include <vector>
#include "kernel.h"

namespace {
constexpr int T = 4;
constexpr long long CHUNK = 16;
}

static void solve1(const int64_t* row_ptr, const int32_t* col_idx, const double* val,
                   const double* b, double* x, long long n) {
    std::unique_ptr<std::atomic<uint8_t>[]> done(new std::atomic<uint8_t>[n]);
    for (long long i = 0; i < n; ++i) done[i].store(0, std::memory_order_relaxed);
    std::atomic<int> ready{0};
    auto work = [&](int t) {
        ready.fetch_add(1);
        while (ready.load() < T) {}
        for (long long lo = t * CHUNK; lo < n; lo += T * CHUNK) {
            for (long long i = lo; i < std::min(n, lo + CHUNK); ++i) {
                const int64_t diag = row_ptr[i + 1] - 1;
                double s = b[i];
                for (int64_t p = row_ptr[i]; p < diag; ++p) {
                    const int32_t j = col_idx[p];
                    while (!done[j].load(std::memory_order_relaxed)) {}
                    s -= val[p] * x[j];
                }
                x[i] = s / val[diag];
                done[i].store(1, std::memory_order_relaxed);
            }
        }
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
