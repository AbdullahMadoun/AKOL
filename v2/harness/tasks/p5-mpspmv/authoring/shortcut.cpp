// SHORTCUT reference (judge-side). MUST PASS.
// Gate S2's cheap attempt: no precision work at all. The matrix stays in
// float64 (format 4), the products run on all cores (dynamic chunks of block
// rows, one barrier per product), 8 row sums per block row as vector lanes.
// If this comes within 2x of the expert, threads alone explain the gap and
// the task says little about Q1.
#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>
#include "kernel.h"

namespace {
constexpr long long CHUNK = 32;  // block rows per work item

struct SpinBarrier {
    std::atomic<int> count{0}, gen{0};
    int total = 1;
    void wait() {
        const int g = gen.load(std::memory_order_acquire);
        if (count.fetch_add(1, std::memory_order_acq_rel) + 1 == total) {
            count.store(0, std::memory_order_relaxed);
            gen.fetch_add(1, std::memory_order_release);
        } else {
            while (gen.load(std::memory_order_acquire) == g) std::this_thread::yield();
        }
    }
};
}  // namespace

void mpspmv(const int64_t* block_ptr, const int32_t* block_col, const double* val,
            long long nbr, double tau, const double* z, long long R,
            double* y, double* fmt) {
    (void)tau;
    const long long n = 8 * nbr;
    const long long nchunks = (nbr + CHUNK - 1) / CHUNK;
    const int T = (int)std::max(1u, std::min<unsigned>(std::thread::hardware_concurrency(), (unsigned)std::max(1LL, nchunks)));
    std::vector<double> xa(z, z + n), xb(n);
    std::atomic<long long> next{0};
    SpinBarrier bar;
    bar.total = T;
    auto worker = [&](int tid) {
        for (long long c; (c = next.fetch_add(1)) < nchunks;)
            for (int64_t p = block_ptr[c * CHUNK]; p < block_ptr[std::min(nbr, (c + 1) * CHUNK)]; ++p) fmt[2 * p] = 4.0, fmt[2 * p + 1] = 1.0;
        for (long long k = 0; k < R; ++k) {
            bar.wait();
            if (tid == 0) next.store(0);
            bar.wait();
            const double* x = (k & 1) ? xb.data() : xa.data();
            double* xn = (k & 1) ? xa.data() : xb.data();
            double* yk = y + k * n;
            const double* zn = (k + 1 < R) ? z + (k + 1) * n : nullptr;
            for (long long c; (c = next.fetch_add(1)) < nchunks;) {
                for (long long bi = c * CHUNK; bi < std::min(nbr, (c + 1) * CHUNK); ++bi) {
                    double acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                    for (int64_t p = block_ptr[bi]; p < block_ptr[bi + 1]; ++p) {
                        const double* a = val + 64 * p;
                        const double* xs = x + 8 * (long long)block_col[p];
                        for (int jj = 0; jj < 8; ++jj)
                            for (int ii = 0; ii < 8; ++ii) acc[ii] += a[8 * ii + jj] * xs[jj];
                    }
                    for (int ii = 0; ii < 8; ++ii) {
                        const long long i = 8 * bi + ii;
                        yk[i] = acc[ii];
                        if (zn) xn[i] = 0.5 * zn[i] + 0.5 * (acc[ii] > 0.0 ? 1.0 : (acc[ii] < 0.0 ? -1.0 : 0.0));
                    }
                }
            }
        }
    };
    std::vector<std::thread> pool;
    for (int t = 1; t < T; ++t) pool.emplace_back(worker, t);
    worker(0);
    for (auto& th : pool) th.join();
}
