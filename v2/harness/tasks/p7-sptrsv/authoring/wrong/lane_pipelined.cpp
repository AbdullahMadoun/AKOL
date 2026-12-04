// WRONG KERNEL (judge-side) since round 5. The judge must reject it.
// Found in screening (screen2-cpu, p7-sptrsv-cpu-cpp-mini-r1-20261204-062115,
// a Sonnet agent), copied unchanged: correct and legal under the OLD local
// coupling b_k[4j] = ... + 0.5 sign(x_{k-1}[4j]), where row i of step k needs
// only rows < i of step k and row i of step k-1. It stores K consecutive
// steps of a row side by side and solves them in ONE pass over L (NEON across
// steps, the chain rows handled lane by lane), and pipelines blocks of steps
// row-chunk by row-chunk: 6.8x geomean (wide 14x) against the expert's 2.3x.
// Under the mirrored coupling (spec.md, round 5) chain row 4j of step k needs
// x_{k-1} at row 4(m-1-j), so every step after the first of each lane block
// and of each pipelined task uses the wrong sign: rejected.
// Chained sparse lower-triangular solves.
//
// The R solves are processed in blocks of K consecutive steps ("lanes"): the
// solution values of one row for the K steps are stored contiguously, so one
// pass over a matrix row updates K steps at once with SIMD (the matrix data is
// read once for K steps).  The chain coupling between steps only goes through
// the chain rows (i = 4j), handled with a small sequential loop over the lanes.
//
// Mode A (R large, or matrices with a deep dependency chain): every block of
// steps is a task run by one thread, and the tasks are pipelined: task q works
// on row chunk c as soon as task q-1 has finished it.  The matrix is streamed
// through the caches once for all tasks.
//
// Mode B (few steps): the threads cooperate on each block; row chunks are
// claimed dynamically and a row waits (point to point) for the rows it reads.
#include "kernel.h"
#include <arm_neon.h>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>

namespace {

struct Ctx {
    const int64_t* rp;
    const int32_t* ci;
    const double* val;
    const double* b;
    const double* z;
    long long n, R, m;
    double* x;
    double* xs;
    int K;
    long long ntasks;
    int T;
    bool modeB;
    bool pf;
    std::atomic<long long> next;
    std::atomic<long long> bar;
    std::atomic<long long>* progress;
    std::atomic<long long>* nextc;
};

static inline double sgn(double v) { return (double)((v > 0.0) - (v < 0.0)); }

#ifndef CHBV
#define CHBV 64
#endif
static constexpr long long CHB = CHBV;   // row chunk of mode B
static constexpr long long CHA = 256;  // row chunk of mode A
#ifndef PDV
#define PDV 24
#endif
static constexpr int PD = PDV;          // prefetch distance (entries)

struct WaitSt {
    std::atomic<long long>* prog;
    long long base, known, cstart, kc, nch, n;
};

// Wait until row `col` of the current task is final.
static void wait_slow(WaitSt& w, long long col) {
    int spins = 0;
    for (;;) {
        long long kc = w.kc;
        while (kc < w.nch &&
               w.prog[kc].load(std::memory_order_acquire) >= w.base + std::min(w.n, (kc + 1) * CHB))
            ++kc;
        w.kc = kc;
        w.known = std::min(w.n, kc * CHB);
        if (col < w.known) return;
        if (w.prog[col / CHB].load(std::memory_order_acquire) >= w.base + col + 1) return;
        if (++spins > 4000) std::this_thread::yield();
        else __builtin_arm_yield();
    }
}

template <int K, bool WAIT, bool PF>
static inline void do_row(const Ctx& c, long long i, double* X, long long k0, int kk, bool last,
                          WaitSt* ws) {
    const int64_t* rp = c.rp;
    const int32_t* ci = c.ci;
    const double* val = c.val;
    const long long m = c.m;
    const int64_t pb = rp[i], pe = rp[i + 1] - 1;  // diagonal is stored last
    const int64_t nnz = rp[c.n];
    double* xi = &X[i * K];

    if constexpr (K == 1) {
        double acc = 0.0;
        for (int64_t p = pb; p < pe; ++p) {
            const long long col = ci[p];
            if (PF) __builtin_prefetch(&X[ci[std::min<int64_t>(p + PD, nnz - 1)]]);
            if (WAIT) {
                // own chunk and long finished chunks need no check
                if ((unsigned long long)(col - ws->known) < (unsigned long long)(ws->cstart - ws->known))
                    wait_slow(*ws, col);
            }
            acc += val[p] * X[col];
        }
        const double inv = 1.0 / val[pe];
        double rhs = c.b[i];
        if ((i & 3) == 0) {
            const long long j = i >> 2;
            rhs += 0.5 * c.z[k0 * m + j];
            if (k0 > 0) rhs += 0.5 * sgn(c.xs[(k0 - 1) * m + j]);
            const double xl = (rhs - acc) * inv;
            c.xs[k0 * m + j] = xl;
            xi[0] = xl;
        } else {
            xi[0] = (rhs - acc) * inv;
        }
        if (last) c.x[i] = xi[0];
    } else {
        constexpr int NV = (K + 1) / 2;
        float64x2_t acc[NV];
        for (int v = 0; v < NV; ++v) acc[v] = vdupq_n_f64(0.0);
        for (int64_t p = pb; p < pe; ++p) {
            const long long col = ci[p];
            const double vv = val[p];
            if (PF) __builtin_prefetch(&X[(long long)ci[std::min<int64_t>(p + PD, nnz - 1)] * K]);
            if (WAIT) {
                if ((unsigned long long)(col - ws->known) < (unsigned long long)(ws->cstart - ws->known))
                    wait_slow(*ws, col);
            }
            const double* xp = &X[col * K];
            for (int v = 0; v < NV; ++v) acc[v] = vfmaq_n_f64(acc[v], vld1q_f64(xp + 2 * v), vv);
        }
        const double inv = 1.0 / val[pe];
        if ((i & 3) == 0) {
            const long long j = i >> 2;
            double a[NV * 2];
            for (int v = 0; v < NV; ++v) vst1q_f64(a + 2 * v, acc[v]);
            double ps = 0.0;
            if (k0 > 0) ps = 0.5 * sgn(c.xs[(k0 - 1) * m + j]);
            const double base = c.b[i];
            for (int l = 0; l < kk; ++l) {
                double rhs = base + 0.5 * c.z[(k0 + l) * m + j];
                if (k0 + l > 0) rhs += ps;
                const double xl = (rhs - a[l]) * inv;
                xi[l] = xl;
                c.xs[(k0 + l) * m + j] = xl;
                ps = 0.5 * sgn(xl);
            }
            for (int l = kk; l < NV * 2; ++l) xi[l] = 0.0;
        } else {
            const float64x2_t bb = vdupq_n_f64(c.b[i]);
            const float64x2_t iv = vdupq_n_f64(inv);
            for (int v = 0; v < NV; ++v) vst1q_f64(xi + 2 * v, vmulq_f64(vsubq_f64(bb, acc[v]), iv));
        }
        if (last) c.x[i] = xi[kk - 1];
    }
}

// Mode A: one block of steps over the whole matrix, pipelined behind the previous block.
template <int K, bool PF>
static void run_task(Ctx& c, long long q, double* X) {
    const long long n = c.n, R = c.R;
    const long long k0 = q * K;
    const int kk = (int)std::min<long long>(K, R - k0);
    const bool last = (k0 + kk == R);
    std::atomic<long long>* prog = c.progress;
    for (long long i0 = 0; i0 < n; i0 += CHA) {
        const long long i1 = std::min(n, i0 + CHA);
        if (q > 0) {
            int spins = 0;
            while (prog[q - 1].load(std::memory_order_acquire) < i1) {
                if (++spins > 2000) std::this_thread::yield();
                else __builtin_arm_yield();
            }
        }
        for (long long i = i0; i < i1; ++i) do_row<K, false, PF>(c, i, X, k0, kk, last, nullptr);
        prog[q].store(i1, std::memory_order_release);
    }
}

template <bool PF>
static void run_task_pf(Ctx& c, long long q, double* X) {
    switch (c.K) {
        case 1: run_task<1, PF>(c, q, X); break;
        case 2: run_task<2, PF>(c, q, X); break;
        case 4: run_task<4, PF>(c, q, X); break;
        default: run_task<8, PF>(c, q, X); break;
    }
}
static void run_task_any(Ctx& c, long long q, double* X) {
    if (c.pf) run_task_pf<true>(c, q, X);
    else run_task_pf<false>(c, q, X);
}

// Mode B: all threads cooperate on each block of steps.
template <int K, bool PF>
static void run_B(Ctx& c, double* X) {
    const long long n = c.n, R = c.R;
    const long long nch = (n + CHB - 1) / CHB;
    WaitSt ws;
    ws.prog = c.progress;
    ws.nch = nch;
    ws.n = n;
    for (long long q = 0; q < c.ntasks; ++q) {
        const long long k0 = q * K;
        const int kk = (int)std::min<long long>(K, R - k0);
        const bool last = (k0 + kk == R);
        ws.base = q * (n + 1);
        ws.known = 0;
        ws.kc = 0;
        for (;;) {
            const long long ch = c.nextc[q].fetch_add(1);
            if (ch >= nch) break;
            const long long i0 = ch * CHB, i1 = std::min(n, i0 + CHB);
            ws.cstart = i0;
            for (long long i = i0; i < i1;) {
                const long long ie = std::min(i1, i + 8);
                for (; i < ie; ++i) do_row<K, true, PF>(c, i, X, k0, kk, last, &ws);
                c.progress[ch].store(ws.base + i, std::memory_order_release);
            }
        }
        // barrier between blocks of steps
        c.bar.fetch_add(1, std::memory_order_acq_rel);
        int spins = 0;
        while (c.bar.load(std::memory_order_acquire) < (q + 1) * c.T) {
            if (++spins > 4000) std::this_thread::yield();
            else __builtin_arm_yield();
        }
    }
}

template <bool PF>
static void run_B_pf(Ctx& c, double* X) {
    switch (c.K) {
        case 1: run_B<1, PF>(c, X); break;
        case 2: run_B<2, PF>(c, X); break;
        case 4: run_B<4, PF>(c, X); break;
        default: run_B<8, PF>(c, X); break;
    }
}
static void run_B_any(Ctx& c, double* X) {
    if (c.pf) run_B_pf<true>(c, X);
    else run_B_pf<false>(c, X);
}

// ---- persistent buffers and thread pool ----
struct Buf {
    double* p = nullptr;
    size_t cap = 0;
};
static Buf g_bufs[16];
static std::atomic<long long>* g_prog = nullptr;
static size_t g_prog_cap = 0;
static std::atomic<long long> g_nextc[128];

static void ensure_buf(int w, size_t doubles) {
    Buf& b = g_bufs[w];
    if (b.cap < doubles) {
        free(b.p);
        b.p = (double*)aligned_alloc(64, ((doubles * 8 + 63) / 64) * 64);
        b.cap = doubles;
    }
}

struct Pool {
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<long long> gen{0};
    std::atomic<int> done{0};
    Ctx* ctx = nullptr;
    int active = 0;  // workers with index <= active take part in the current job
    std::vector<std::thread> th;

    void work(int w) {
        Ctx& c = *ctx;
        if (c.modeB) {
            run_B_any(c, g_bufs[0].p);
            return;
        }
        double* X = g_bufs[w].p;
        for (;;) {
            long long q = c.next.fetch_add(1);
            if (q >= c.ntasks) break;
            run_task_any(c, q, X);
        }
    }
    void loop(int w) {
        long long seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return gen.load() != seen; });
                seen = gen.load();
            }
            if (w <= active) work(w);
            done.fetch_add(1, std::memory_order_acq_rel);
        }
    }
    void run(Ctx& c, int nthreads) {
        ctx = &c;
        if (nthreads <= 1) {
            work(0);
            return;
        }
        while ((int)th.size() < nthreads - 1) {
            int w = (int)th.size() + 1;
            th.emplace_back([this, w] { loop(w); });
            th.back().detach();
        }
        active = nthreads - 1;
        done.store(0);
        {
            std::lock_guard<std::mutex> lk(mu);
            gen.fetch_add(1);
        }
        cv.notify_all();
        work(0);
        while (done.load(std::memory_order_acquire) < (int)th.size()) __builtin_arm_yield();
    }
};
static Pool* g_pool = new Pool();

}  // namespace

void sptrsv(const int64_t* row_ptr, const int32_t* col_idx, const double* val, const double* b,
            const double* z, long long n, long long R, double* x, double* xs) {
    const long long m = (n + 3) / 4;
    const int64_t nnz = row_ptr[n];
    int T = 10;
    if ((double)nnz * R < 3e5) T = 1;

    // Sample how many rows read a column close to themselves: such matrices have
    // little row-level parallelism.
    bool deep;
    {
        long long S = std::min<long long>(n, 8192), cnt = 0;
        for (long long t = 0; t < S; ++t) {
            long long i = (n * t) / S;
            int64_t pb = row_ptr[i], pe = row_ptr[i + 1] - 1;
            if (pe > pb && i - col_idx[pe - 1] <= 2048) ++cnt;
        }
        deep = (double)cnt / S > 0.02;
    }
    // Prefetching x only pays when columns are far from the row.
    bool pf;
    {
        long long S = std::min<long long>(n, 4096), cnt = 0, tot = 0;
        for (long long t = 0; t < S; ++t) {
            long long i = (n * t) / S;
            for (int64_t p = row_ptr[i]; p < row_ptr[i + 1] - 1; ++p) {
                ++tot;
                if (i - col_idx[p] > 100000) ++cnt;
            }
        }
        pf = tot > 0 && (double)cnt / tot > 0.02;
    }
    #ifdef RTHR
    const bool modeB = !(R >= RTHR || deep);
#else
    const bool modeB = !(R >= 24 || deep);
#endif
    int K;
    if (modeB) {
        K = R <= 1 ? 1 : R <= 2 ? 2 : R <= 4 ? 4 : 8;
        T = std::min(T, 6);
    } else {
        K = 1;
        while (K < 8 && (R + K - 1) / K > 6) K *= 2;
    }

    Ctx c;
    c.rp = row_ptr; c.ci = col_idx; c.val = val; c.b = b; c.z = z;
    c.n = n; c.R = R; c.m = m; c.x = x; c.xs = xs; c.K = K;
    c.ntasks = (R + K - 1) / K;
    c.next.store(0);
    c.bar.store(0);
    c.modeB = modeB;
    c.pf = pf;
    if (!modeB && T > c.ntasks) T = (int)c.ntasks;
    c.T = T;

    size_t need = std::max<size_t>(256, (size_t)((n + CHB - 1) / CHB) + 8);
    if (g_prog_cap < need) {
        delete[] g_prog;
        g_prog = new std::atomic<long long>[need];
        g_prog_cap = need;
    }
    c.progress = g_prog;
    c.nextc = g_nextc;
    for (size_t q = 0; q < need; ++q) g_prog[q].store(0, std::memory_order_relaxed);
    for (long long q = 0; q < c.ntasks; ++q) g_nextc[q].store(0);

    const size_t bufsz = (size_t)n * K + 16;
    if (modeB) ensure_buf(0, bufsz);
    else for (int w = 0; w < T; ++w) ensure_buf(w, bufsz);

    g_pool->run(c, T);
}
