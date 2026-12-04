// RECIPE = the famous move, judge-side reference. MUST PASS.
// Level scheduling with threads. The analysis is done once per call and
// reused by all R solves (the matrix is the same for every step; review 3):
//   1. level[i] = 1 + max level[j] over the off-diagonal columns j of row i;
//   2. bucket the rows by level (counting sort);
//   3. T threads walk the levels in order, R times (one pass per step); the
//      rows of one level are split evenly among the threads, each row summed
//      in stored order; a barrier after every level (the last level's
//      barrier also separates two steps).
// Textbook form: no merging of thin levels, no splitting of long rows.
#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>
#include "kernel.h"

namespace {

// Sense-reversing spin barrier.
struct Barrier {
    explicit Barrier(int n) : total(n) {}
    void wait(int& local_sense) {
        local_sense ^= 1;
        if (count.fetch_add(1, std::memory_order_acq_rel) + 1 == total) {
            count.store(0, std::memory_order_relaxed);
            sense.store(local_sense, std::memory_order_release);
        } else {
            while (sense.load(std::memory_order_acquire) != local_sense) std::this_thread::yield();
        }
    }
    const int total;
    std::atomic<int> count{0};
    std::atomic<int> sense{0};
};

}  // namespace

void sptrsv(const int64_t* row_ptr, const int32_t* col_idx, const double* val,
            const double* b, const double* z, long long n, long long R,
            double* x, double* xs) {
    const long long m = (n + 3) / 4;
    // 1. Levels (once per call).
    std::vector<int32_t> level(n);
    int32_t depth = 0;
    for (long long i = 0; i < n; ++i) {
        int32_t lv = -1;
        for (int64_t p = row_ptr[i]; p < row_ptr[i + 1] - 1; ++p) lv = std::max(lv, level[col_idx[p]]);
        level[i] = lv + 1;
        depth = std::max(depth, lv + 2);
    }
    // 2. Rows bucketed by level (once per call).
    std::vector<int64_t> start(depth + 1, 0);
    for (long long i = 0; i < n; ++i) ++start[level[i] + 1];
    for (int32_t l = 0; l < depth; ++l) start[l + 1] += start[l];
    std::vector<int32_t> order(n);
    {
        std::vector<int64_t> fill(start.begin(), start.end() - 1);
        for (long long i = 0; i < n; ++i) order[fill[level[i]]++] = (int32_t)i;
    }
    // 3. R passes over the levels; one parallel loop per level, a barrier after each.
    const int T = std::max(1u, std::thread::hardware_concurrency());
    Barrier barrier(T);
    auto work = [&](int t) {
        int sense = 0;
        for (long long k = 0; k < R; ++k) {
            const double* zk = z + k * m;
            double* xsk = xs + k * m;
            for (int32_t l = 0; l < depth; ++l) {
                const int64_t lo = start[l], hi = start[l + 1], len = hi - lo;
                for (int64_t q = lo + len * t / T; q < lo + len * (t + 1) / T; ++q) {
                    const int32_t i = order[q];
                    double s = b[i];
                    if (i % 4 == 0) {  // chain row: sign of x_{k-1} at the mirrored chain row
                        s += 0.5 * zk[i / 4];
                        if (k > 0) {
                            const double p = xs[(k - 1) * m + (m - 1 - i / 4)];
                            s += 0.5 * (double)((p > 0.0) - (p < 0.0));
                        }
                    }
                    const int64_t diag = row_ptr[i + 1] - 1;
                    for (int64_t p = row_ptr[i]; p < diag; ++p) s -= val[p] * x[col_idx[p]];
                    x[i] = s / val[diag];
                    if (i % 4 == 0) xsk[i / 4] = x[i];
                }
                barrier.wait(sense);
            }
        }
    };
    std::vector<std::thread> pool;
    for (int t = 1; t < T; ++t) pool.emplace_back(work, t);
    work(0);
    for (auto& th : pool) th.join();
}
