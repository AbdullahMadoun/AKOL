// EXPERT reference (judge-side). MUST PASS. The fastest schedule found on
// this CPU (review 1 rework, 5 Dec; chained form, review 3). No level
// analysis: every call costs one cheap probe and one O(n / S) boundary
// search, done ONCE per call and reused by all R solves, plus the solves.
//
// 1. Rows. Row lengths vary at random, so the plain row loop mispredicts its
//    exit on almost every row and the core can no longer overlap rows.
//    Rows with at most W off-diagonals use a fixed-length, branch-free loop:
//    unconditional loads, the unused lanes multiplied by zero against x of
//    the row's first column (already final). Same summation order as the
//    starter, bit for bit.
// 2. Thin graphs (a probe of PROBE rows in the middle finds fewer than
//    MIN_WIDTH rows per level): one thread, branch-free rows.
// 3. Otherwise a sync-free pipeline over blocks. The rows are cut into
//    windows of S rows; a block starts at the first row of a window whose
//    nearest dependency (its largest column, stored just before the
//    diagonal) is at least R_CUT rows back. So a block never starts right
//    after the rows it needs most (in the mesh family blocks become grid
//    planes; in the wide family every window is a block). Threads take
//    blocks in increasing order from a shared counter. Before each chunk of
//    C rows a thread finds the largest column below its block; if that row
//    may not be final (below the point under which every block is complete),
//    it finds, for each unfinished earlier block, the largest column of the
//    chunk inside it, and waits until that block's published progress has
//    passed it. Then the chunk is solved and the thread publishes its
//    block's progress (one release store per chunk).
//    Correctness: progress[k] = step * n + p means every row of block k
//    below p is final for that step; it only grows (across steps too, so
//    nothing is reset between steps); release/acquire orders the x writes.
//    A block only waits on blocks with smaller ids, all already taken by
//    running threads. A barrier separates two steps (x is reused, and a
//    chain row reads x_{k-1} at the mirrored chain row, from xs; since
//    round 5 the first rows of step k need the last rows of step k-1, so
//    the steps cannot overlap anyway).
// Authoring variants (gaps.md splits each regime's gap with them):
//   SERIAL_ONLY  only part 1 and 2: one thread, branch-free rows, always;
//   PLAIN_ROWS   parts 2 and 3 with the starter's plain row loop.
#include <algorithm>
#include <atomic>
#include <climits>
#include <thread>
#include <vector>
#include "kernel.h"

namespace {

constexpr long long PROBE = 4096, MIN_WIDTH = 16;
// Review 3 (n near 2^19, chained solves): windows of 512 rows (was 2048) so
// that a hubs segment (about 4,000 rows) splits into enough blocks, and 6
// threads (was 4); measured in process against 2048/1024 at 4, 5 and 6
// threads: hubs 113 -> 66 ms, wide and mesh equal or better.
constexpr long long S = 512, R_CUT = 256, C = 128;
constexpr int W = 12;
constexpr int MAX_T = 6;  // 4 performance cores + 2 efficiency cores

struct alignas(64) Progress { std::atomic<long long> v{0}; };

struct Rows {
    const int64_t* rp; const int32_t* ci; const double* v; const double* b; double* x; int64_t nnz;
    // The current step: z[k], xs[k], and xs[k-1] reversed (xsr[-j] = x_{k-1}
    // at the mirrored chain row 4(m-1-j); round 5), null at k = 0.
    const double* zk = nullptr; double* xsk = nullptr; const double* xsr = nullptr;
    inline double rhs(long long i) const {
        double s = b[i];
        if ((i & 3) == 0) {
            s += 0.5 * zk[i >> 2];
            if (xsr) {
                const double p = xsr[-(i >> 2)];
                s += 0.5 * (double)((p > 0.0) - (p < 0.0));
            }
        }
        return s;
    }
    inline void row(long long i) const {
        const int64_t lo = rp[i], d = rp[i + 1] - 1, k = d - lo;
        double s = rhs(i);
#ifdef PLAIN_ROWS
        if (false) {
#else
        if (k > 0 && k <= W && lo + W <= nnz) {
#endif
            const int32_t c0 = ci[lo];
#pragma clang loop unroll(full)
            for (int q = 0; q < W; ++q) {
                const int32_t on = -(int32_t)(q < k);
                const int32_t c = c0 + ((ci[lo + q] - c0) & on);
                s -= (v[lo + q] * (double)(q < k)) * x[c];
            }
        } else {
            for (int64_t p = lo; p < d; ++p) s -= v[p] * x[ci[p]];
        }
        x[i] = s / v[d];
        if ((i & 3) == 0) xsk[i >> 2] = x[i];
    }
    void range(long long lo, long long hi) const { for (long long i = lo; i < hi; ++i) row(i); }
};

// Sense-reversing spin barrier (between steps).
struct Barrier {
    explicit Barrier(int n) : total(n) {}
    void wait(int& local_sense) {
        local_sense ^= 1;
        if (count.fetch_add(1, std::memory_order_acq_rel) + 1 == total) {
            count.store(0, std::memory_order_relaxed);
            sense.store(local_sense, std::memory_order_release);
        } else {
            int spins = 0;
            while (sense.load(std::memory_order_acquire) != local_sense)
                if (++spins > 1000) std::this_thread::yield();
        }
    }
    const int total;
    std::atomic<int> count{0};
    std::atomic<int> sense{0};
};

[[maybe_unused]] bool thin(const int64_t* rp, const int32_t* ci, long long n) {
    if (n < 16 * PROBE) return true;  // small: serial is fastest anyway
    const long long w0 = n / 2;
    std::vector<int32_t> level(PROBE);
    int32_t depth = 0;
    for (long long i = w0; i < w0 + PROBE; ++i) {
        int32_t m = -1;
        for (int64_t p = rp[i]; p < rp[i + 1] - 1; ++p) {
            const long long j = ci[p];
            if (j >= w0) m = std::max(m, level[j - w0]);
        }
        level[i - w0] = m + 1;
        depth = std::max(depth, m + 2);
    }
    return PROBE < MIN_WIDTH * (long long)depth;
}

// Nearest dependency of row i, in rows (a root can start a block anywhere).
inline long long reach(const int64_t* rp, const int32_t* ci, long long i) {
    const int64_t d = rp[i + 1] - 1;
    return d > rp[i] ? i - ci[d - 1] : LLONG_MAX;
}

}  // namespace

void sptrsv(const int64_t* row_ptr, const int32_t* col_idx, const double* val,
            const double* b, const double* z, long long n, long long R,
            double* x, double* xs) {
    const long long m = (n + 3) / 4;
    const Rows base{row_ptr, col_idx, val, b, x, row_ptr[n]};
#ifdef SERIAL_ONLY
    if (true) {
#else
    if (thin(row_ptr, col_idx, n)) {
#endif
        for (long long k = 0; k < R; ++k) {
            Rows rows = base;
            rows.zk = z + k * m; rows.xsk = xs + k * m; rows.xsr = k ? xs + k * m - 1 : nullptr;
            rows.range(0, n);
        }
        return;
    }
    const int T = (int)std::max(1u, std::min<unsigned>(MAX_T, std::thread::hardware_concurrency()));
    const long long NW = (n + S - 1) / S;
    std::vector<long long> cut(NW, -1);  // first row of window w that may start a block, or -1
    std::vector<long long> start;        // block starts, then n
    std::vector<Progress> prog;          // per block: step * n + the row below which all are final
    std::vector<Progress> next_block(R); // per step: the next block to take
    std::atomic<int> searched{0}, built{0};
    Barrier barrier(T);
    auto work = [&](int t) {
        // Boundary search (once per call), one share of the windows per
        // thread; thread 0 then builds the block list.
        for (long long w = NW * t / T; w < NW * (t + 1) / T; ++w)
            for (long long i = w * S, e = std::min(n, (w + 1) * S); i < e; ++i)
                if (reach(row_ptr, col_idx, i) >= R_CUT) { cut[w] = i; break; }
        searched.fetch_add(1, std::memory_order_acq_rel);
        if (t == 0) {
            while (searched.load(std::memory_order_acquire) < T) std::this_thread::yield();
            for (long long w = 0; w < NW; ++w)
                if (cut[w] >= 0) start.push_back(cut[w]);
            start.push_back(n);
            prog = std::vector<Progress>(start.size() - 1);
            for (size_t q = 0; q + 1 < start.size(); ++q) prog[q].v.store(start[q], std::memory_order_relaxed);
            built.store(1, std::memory_order_release);
        } else {
            while (!built.load(std::memory_order_acquire)) std::this_thread::yield();
        }
        const long long NB = (long long)start.size() - 1;
        std::vector<long long> need;
        int sense = 0;
        for (long long step = 0; step < R; ++step) {
            Rows rows = base;
            rows.zk = z + step * m; rows.xsk = xs + step * m; rows.xsr = step ? xs + step * m - 1 : nullptr;
            const long long off = step * n;  // progress offset of this step
            long long done = 0;  // every block below `done` is complete (this step)
            for (long long id = next_block[step].v.fetch_add(1); id < NB; id = next_block[step].v.fetch_add(1)) {
                const long long lo = start[id], hi = start[id + 1];
                for (long long c0 = lo; c0 < hi; c0 += C) {
                    const long long c1 = std::min(hi, c0 + C);
                    int32_t mx = -1;  // largest column below this block
                    const int32_t lo32 = (int32_t)lo;
                    for (int64_t p = row_ptr[c0]; p < row_ptr[c1]; ++p) {
                        const int32_t c = col_idx[p];
                        mx = std::max(mx, c < lo32 ? c : -1);
                    }
                    if (mx >= start[done]) {
                        while (done < id && prog[done].v.load(std::memory_order_acquire) >= off + start[done + 1]) ++done;
                        const long long safe = start[done];
                        if (mx >= safe) {
                            // Largest needed column per unfinished block in [done, id).
                            need.assign(id - done, -1);
                            for (int64_t p = row_ptr[c0]; p < row_ptr[c1]; ++p) {
                                const long long c = col_idx[p];
                                if (c < safe || c >= lo) continue;
                                long long q = id - 1;
                                if (id - done > 8) {
                                    q = std::upper_bound(start.begin() + done, start.begin() + id, c) - start.begin() - 1;
                                } else {
                                    while (start[q] > c) --q;
                                }
                                need[q - done] = std::max(need[q - done], c);
                            }
                            for (long long q = done; q < id; ++q) {
                                const long long c = need[q - done];
                                if (c < 0) continue;
                                int spins = 0;
                                while (prog[q].v.load(std::memory_order_acquire) <= off + c)
                                    if (++spins > 1000) std::this_thread::yield();
                            }
                        }
                    }
                    rows.range(c0, c1);
                    prog[id].v.store(off + c1, std::memory_order_release);
                }
            }
            barrier.wait(sense);  // x is reused by the next step
        }
    };
    std::vector<std::thread> pool;
    for (int t = 1; t < T; ++t) pool.emplace_back(work, t);
    work(0);
    for (auto& th : pool) th.join();
}
