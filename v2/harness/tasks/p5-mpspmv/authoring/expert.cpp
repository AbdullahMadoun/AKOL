// EXPERT reference (judge-side). MUST PASS.
// Per-block precision chosen from the block values and the budget, packed
// storage, threads, NEON.
//
// Prepare (all threads, one pass over val, chunks of 32 block rows):
//   - formats per 8x8 block: dropped (s = 0, never read again), int8 or
//     int16 (power-of-two block scale), float32, float64. The budget of a
//     row is shared by the blocks of its block row. Step 1 gives each block
//     the cheapest format whose upper bound fits an equal share; step 2
//     lets each block try one format cheaper with exact errors (as the judge
//     counts them) and keeps the move if every row's total stays within
//     budget;
//   - the chunk's blocks are packed in their formats, column-major (the 8
//     row sums of a block are 8 independent vector lanes), into the chunk's
//     own buffer while its values are still in cache. Within a block row
//     the stored blocks are grouped by format (int8, int16, float32, then
//     float64), so the apply loop runs one predictable loop per format
//     instead of a branch per block (review 2: the formats of neighbouring
//     blocks are random in decay, and the old per-block switch plus per-block
//     metadata held the products near 40 GB/s). The row sums therefore add
//     the blocks in another order than stored, which the spec allows;
//   - float64 blocks are not copied: apply reads them in place from val;
//   - the export is the per-block [code, scale] (codes = the Fmt values;
//     scale 2^e for the int formats); the judge's expansion rint(a / 2^e)
//     is exactly what is stored.
// Apply (all threads, dynamic chunks, a barrier per product): row sums in
// float64. An int block adds 2^e * sum q x, which is bit-identical to
// sum (q 2^e) x. int -> float32 -> float64 conversions are exact.
// x_{k+1} for a block row is written right after its y (statement 4);
// x is double-buffered.
//
// Short chains (R < R_PREPARE, review 2): no preparation at all. Every
// block is exported as float64 and read in place, so the call is one
// threaded pass per product (preparation costs one to two passes over the
// float64 matrix and saves well under one pass per product).
//
// UNIFORM_ONLY (defined before this file by the "best uniform" reference)
// gives every block the cheapest single format that passes for the whole
// matrix: the same packing, threads and NEON, one precision. It needs a
// second pass over val (the format is known only after the whole matrix).
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>
#include "kernel.h"
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {

constexpr int CHUNK = 32;  // block rows per work item
[[maybe_unused]] constexpr long long R_PREPARE = 3;  // chains shorter than this skip preparation
enum Fmt : uint8_t { DROP = 0, I8 = 1, I16 = 2, F32 = 3, F64 = 4 };  // = the export codes
constexpr int FMT_BYTES[5] = {0, 1, 2, 4, 8};
constexpr double QMAX[2] = {127.0, 32767.0};  // [f - I8]

// 2^e without a library call in the normal range.
inline double pow2(int e) {
    if (e > -1023 && e < 1024) {
        const uint64_t bits = (uint64_t)(e + 1023) << 52;
        double d;
        std::memcpy(&d, &bits, 8);
        return d;
    }
    return std::ldexp(1.0, e);
}

// Smallest e with amax <= qmax * 2^e.
int scale_exp(double amax, double qmax) {
    if (amax == 0.0) return 0;
    int e;
    std::frexp(amax / qmax, &e);
    while (amax > qmax * pow2(e)) ++e;
    while (e > -1074 && amax <= qmax * pow2(e - 1)) --e;
    return e;
}

[[maybe_unused]] double block_amax(const double* a) {
    double m = 0.0;
    for (int q = 0; q < 64; ++q) m = std::max(m, std::fabs(a[q]));
    return m;
}

// out[ii]: what format f (scale 2^e for the int formats) adds to row ii's
// error, exactly as the judge counts it: sum_jj |a - stored|. The sum of
// the 8 terms is rounded (in any order); the callers keep a 1e-12 margin.
#if defined(__aarch64__)
template <int F>
inline void errors_of(const double* a, double inv, double sc, double* out) {
    const float64x2_t vi = vdupq_n_f64(inv), vs = vdupq_n_f64(sc);
    for (int ii = 0; ii < 8; ++ii) {
        float64x2_t d = vdupq_n_f64(0.0);
        for (int jj = 0; jj < 8; jj += 2) {
            const float64x2_t v = vld1q_f64(a + 8 * ii + jj);
            float64x2_t stored;
            if (F == DROP) stored = vdupq_n_f64(0.0);
            else if (F == F32) stored = vcvt_f64_f32(vcvt_f32_f64(v));       // round to nearest even
            else stored = vmulq_f64(vrndxq_f64(vmulq_f64(v, vi)), vs);       // rint (nearest even)
            d = vaddq_f64(d, vabsq_f64(vsubq_f64(v, stored)));
        }
        out[ii] = vaddvq_f64(d);
    }
}
#else
template <int F>
inline void errors_of(const double* a, double inv, double sc, double* out) {
    for (int ii = 0; ii < 8; ++ii) {
        double d = 0.0;
        for (int jj = 0; jj < 8; ++jj) {
            const double v = a[8 * ii + jj];
            const double stored = F == DROP ? 0.0 : F == F32 ? (double)(float)v : std::rint(v * inv) * sc;
            d += std::fabs(v - stored);
        }
        out[ii] = d;
    }
}
#endif

void format_errors(const double* a, int f, int e, double* out) {
    switch (f) {
        case F64: for (int ii = 0; ii < 8; ++ii) out[ii] = 0.0; return;
        case DROP: errors_of<DROP>(a, 1.0, 1.0, out); return;
        case F32: errors_of<F32>(a, 1.0, 1.0, out); return;
        default: errors_of<I8>(a, pow2(-e), pow2(e), out); return;  // I8 and I16: same rule
    }
}

// The 64 rounded integers rint(a * inv) of a block, column-major (entry
// (ii, jj) at 8 * jj + ii), as T (int8_t or int16_t).
template <typename T>
inline void pack_int(const double* a, double inv, T* o) {
#if defined(__aarch64__)
    int64_t r[64];
    const float64x2_t vi = vdupq_n_f64(inv);
    for (int q = 0; q < 64; q += 2) vst1q_s64(r + q, vcvtnq_s64_f64(vmulq_f64(vld1q_f64(a + q), vi)));  // nearest even
    for (int ii = 0; ii < 8; ++ii)
        for (int jj = 0; jj < 8; ++jj) o[8 * jj + ii] = (T)r[8 * ii + jj];
#else
    for (int ii = 0; ii < 8; ++ii)
        for (int jj = 0; jj < 8; ++jj) o[8 * jj + ii] = (T)std::rint(a[8 * ii + jj] * inv);
#endif
}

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

// t[ii] += sum_jj v[8*jj + ii] * xs[jj] (column-major block). Two sets of
// accumulators (even and odd columns) halve the FMA dependency chain.
#if defined(__aarch64__)
struct Acc { float64x2_t a0, a1, a2, a3; };

inline Acc zero_acc() { return Acc{vdupq_n_f64(0), vdupq_n_f64(0), vdupq_n_f64(0), vdupq_n_f64(0)}; }
inline void fma8(Acc& t, float64x2_t c0, float64x2_t c1, float64x2_t c2, float64x2_t c3, double xj) {
    t.a0 = vfmaq_n_f64(t.a0, c0, xj);
    t.a1 = vfmaq_n_f64(t.a1, c1, xj);
    t.a2 = vfmaq_n_f64(t.a2, c2, xj);
    t.a3 = vfmaq_n_f64(t.a3, c3, xj);
}
inline void col_f32(Acc& t, float32x4_t lo, float32x4_t hi, double xj) {
    fma8(t, vcvt_f64_f32(vget_low_f32(lo)), vcvt_high_f64_f32(lo), vcvt_f64_f32(vget_low_f32(hi)), vcvt_high_f64_f32(hi), xj);
}
inline void col_i16(Acc& t, int16x8_t c, double xj) {
    col_f32(t, vcvtq_f32_s32(vmovl_s16(vget_low_s16(c))), vcvtq_f32_s32(vmovl_high_s16(c)), xj);
}
inline void add_to(Acc& acc, const Acc& t) {
    acc.a0 = vaddq_f64(acc.a0, t.a0); acc.a1 = vaddq_f64(acc.a1, t.a1);
    acc.a2 = vaddq_f64(acc.a2, t.a2); acc.a3 = vaddq_f64(acc.a3, t.a3);
}
inline void add_scaled(Acc& acc, const Acc& t, double sc) {  // t * 2^e is exact
    acc.a0 = vfmaq_n_f64(acc.a0, t.a0, sc); acc.a1 = vfmaq_n_f64(acc.a1, t.a1, sc);
    acc.a2 = vfmaq_n_f64(acc.a2, t.a2, sc); acc.a3 = vfmaq_n_f64(acc.a3, t.a3, sc);
}
inline Acc mv_i8(const int8_t* v, const double* xs) {
    Acc e = zero_acc(), o = zero_acc();
    for (int jj = 0; jj < 8; jj += 2) {
        const int8x16_t two = vld1q_s8(v + 8 * jj);
        col_i16(e, vmovl_s8(vget_low_s8(two)), xs[jj]);
        col_i16(o, vmovl_high_s8(two), xs[jj + 1]);
    }
    add_to(e, o);
    return e;
}
inline Acc mv_i16(const int16_t* v, const double* xs) {
    Acc e = zero_acc(), o = zero_acc();
    for (int jj = 0; jj < 8; jj += 2) {
        col_i16(e, vld1q_s16(v + 8 * jj), xs[jj]);
        col_i16(o, vld1q_s16(v + 8 * jj + 8), xs[jj + 1]);
    }
    add_to(e, o);
    return e;
}
inline void mv_f32(Acc& acc, const float* v, const double* xs) {  // straight into the row sums
    for (int jj = 0; jj < 8; ++jj) col_f32(acc, vld1q_f32(v + 8 * jj), vld1q_f32(v + 8 * jj + 4), xs[jj]);
}
inline void mv_f64_rowmajor(Acc& acc, const double* a, const double* xs) {  // in place in val
    double t[8];
    for (int ii = 0; ii < 8; ++ii) {
        const float64x2_t p = vaddq_f64(vaddq_f64(vmulq_f64(vld1q_f64(a + 8 * ii), vld1q_f64(xs)),
                                                  vmulq_f64(vld1q_f64(a + 8 * ii + 2), vld1q_f64(xs + 2))),
                                        vaddq_f64(vmulq_f64(vld1q_f64(a + 8 * ii + 4), vld1q_f64(xs + 4)),
                                                  vmulq_f64(vld1q_f64(a + 8 * ii + 6), vld1q_f64(xs + 6))));
        t[ii] = vaddvq_f64(p);
    }
    add_to(acc, Acc{vld1q_f64(t), vld1q_f64(t + 2), vld1q_f64(t + 4), vld1q_f64(t + 6)});
}
inline void store_acc(const Acc& acc, double out[8]) {
    vst1q_f64(out, acc.a0); vst1q_f64(out + 2, acc.a1); vst1q_f64(out + 4, acc.a2); vst1q_f64(out + 6, acc.a3);
}
#else
struct Acc { double v[8]; };
inline Acc zero_acc() { return Acc{{0, 0, 0, 0, 0, 0, 0, 0}}; }
template <typename T>
inline Acc mv_col(const T* v, const double* xs) {
    Acc t = zero_acc();
    for (int jj = 0; jj < 8; ++jj)
        for (int ii = 0; ii < 8; ++ii) t.v[ii] += (double)v[8 * jj + ii] * xs[jj];
    return t;
}
inline Acc mv_i8(const int8_t* v, const double* xs) { return mv_col(v, xs); }
inline Acc mv_i16(const int16_t* v, const double* xs) { return mv_col(v, xs); }
inline void add_to(Acc& acc, const Acc& t) { for (int ii = 0; ii < 8; ++ii) acc.v[ii] += t.v[ii]; }
inline void add_scaled(Acc& acc, const Acc& t, double sc) { for (int ii = 0; ii < 8; ++ii) acc.v[ii] += t.v[ii] * sc; }
inline void mv_f32(Acc& acc, const float* v, const double* xs) { add_to(acc, mv_col(v, xs)); }
inline void mv_f64_rowmajor(Acc& acc, const double* a, const double* xs) {
    for (int ii = 0; ii < 8; ++ii) {
        double t = 0.0;
        for (int jj = 0; jj < 8; ++jj) t += a[8 * ii + jj] * xs[jj];
        acc.v[ii] += t;
    }
}
inline void store_acc(const Acc& acc, double out[8]) { for (int ii = 0; ii < 8; ++ii) out[ii] = acc.v[ii]; }
#endif

// One chunk's packed matrix. Per block row: the number of stored blocks in
// each of int8, int16, float32, float64 (cnt), then, in that order, their
// block columns (col), the scales of the int blocks (sc), the indices of the
// float64 blocks into val (p64), and the packed values (data).
struct Chunk {
    std::vector<int32_t> cnt, col;
    std::vector<double> sc;
    std::vector<int64_t> p64;
    std::unique_ptr<double[]> data;  // 8-byte aligned
};

}  // namespace

void mpspmv(const int64_t* block_ptr, const int32_t* block_col, const double* val,
            long long nbr, double tau, const double* z, long long R,
            double* y, double* fmt) {
    const long long n = 8 * nbr;
    const int64_t nblocks = block_ptr[nbr];
    const long long nchunks = (nbr + CHUNK - 1) / CHUNK;
#ifndef MAX_THREADS
#define MAX_THREADS 64
#endif
    const int T = (int)std::max(1u, std::min<unsigned>(std::min<unsigned>(MAX_THREADS, std::thread::hardware_concurrency()), (unsigned)std::max(1LL, nchunks)));
    const double budget = tau * (1.0 - 1e-10);

    std::vector<uint8_t> bfmt(nblocks);
    std::vector<int16_t> bexp(nblocks);
    std::vector<Chunk> chunks(nchunks);                     // packed matrix per chunk
    std::vector<uint8_t> rowmin(nbr, I8);                   // UNIFORM_ONLY: cheapest single format per block row
    std::vector<double> xa(z, z + n), xb(n);
    std::atomic<long long> next{0};
    SpinBarrier bar;
    bar.total = T;

    // Formats of the blocks of one block row, in two cheap steps.
    //  1. Equal shares of upper bounds: every block takes the cheapest format
    //     whose bound (dropped: row abs sum; int: 8 entries * half a step;
    //     float32: row abs sum * 2^-24) is within budget / nb on each of its
    //     rows. This passes.
    //  2. Exact errors: each block in turn tries one format cheaper; the move
    //     is kept if every row's exact total stays within budget.
    auto decide = [&](long long bi, std::vector<double>& err, std::vector<int>& exps) {
        const int64_t p0 = block_ptr[bi], nb = block_ptr[bi + 1] - p0;
        err.resize(nb * 16);  // [b][0..7] exact error now, [b][8..15] one format cheaper
        exps.resize(nb * 2);
        const double share = budget / (double)nb;
        for (int64_t b = 0; b < nb; ++b) {
            const double* a = val + 64 * (p0 + b);
            double amax = 0.0, rmax = 0.0;
            for (int ii = 0; ii < 8; ++ii) {
                double r = 0.0;
                for (int jj = 0; jj < 8; ++jj) r += std::fabs(a[8 * ii + jj]), amax = std::max(amax, std::fabs(a[8 * ii + jj]));
                rmax = std::max(rmax, r);
            }
            exps[2 * b] = scale_exp(amax, QMAX[0]);
            exps[2 * b + 1] = scale_exp(amax, QMAX[1]);
            int f = F64;
#ifndef UNIFORM_ONLY
            if (rmax * 1.0001 <= share) f = DROP;
            else
#endif
            if (4.0 * pow2(exps[2 * b]) <= share) f = I8;
            else if (4.0 * pow2(exps[2 * b + 1]) <= share) f = I16;
            else if (rmax * 0x1p-24 * 1.0001 <= share) f = F32;
            bfmt[p0 + b] = (uint8_t)f;
        }
#ifndef UNIFORM_ONLY
        double row[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int64_t b = 0; b < nb; ++b) {
            const int f = bfmt[p0 + b];
            format_errors(val + 64 * (p0 + b), f, (f == I8 || f == I16) ? exps[2 * b + f - I8] : 0, &err[16 * b]);
            for (int ii = 0; ii < 8; ++ii) row[ii] += err[16 * b + ii];
        }
        for (int64_t b = 0; b < nb; ++b) {
            const int f = bfmt[p0 + b];
            if (f == DROP) continue;
            double* cheaper = &err[16 * b + 8];
            format_errors(val + 64 * (p0 + b), f - 1, (f - 1 == I8 || f - 1 == I16) ? exps[2 * b + f - 1 - I8] : 0, cheaper);
            bool ok = true;
            for (int ii = 0; ii < 8 && ok; ++ii) ok = row[ii] - err[16 * b + ii] + cheaper[ii] <= budget * (1.0 - 1e-12);
            if (!ok) continue;
            bfmt[p0 + b] = (uint8_t)(f - 1);
            for (int ii = 0; ii < 8; ++ii) {
                row[ii] = row[ii] - err[16 * b + ii] + cheaper[ii];
                err[16 * b + ii] = cheaper[ii];
            }
        }
        for (int64_t b = 0; b < nb; ++b) {
            const int f = bfmt[p0 + b];
            bexp[p0 + b] = (int16_t)((f == I8 || f == I16) ? exps[2 * b + f - I8] : 0);
        }
#else
        // The cheapest single format for this block row, from exact errors.
        err.resize(nb * 8);
        int u = I8;
        for (; u < F64; ++u) {
            double row[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int64_t b = 0; b < nb; ++b) {
                format_errors(val + 64 * (p0 + b), u, (u == I8 || u == I16) ? exps[2 * b + u - I8] : 0, &err[8 * b]);
                for (int ii = 0; ii < 8; ++ii) row[ii] += err[8 * b + ii];
            }
            if (*std::max_element(row, row + 8) <= budget * (1.0 - 1e-12)) break;
        }
        rowmin[bi] = (uint8_t)u;
#endif
    };

    auto pack = [&](long long c) {
        const long long b0 = c * CHUNK, b1 = std::min(nbr, (c + 1) * CHUNK);
        Chunk& ch = chunks[c];
        ch.cnt.assign(4 * (b1 - b0), 0);
        int64_t nstore = 0, nint = 0, n64 = 0, bytes = 0;
        for (long long bi = b0; bi < b1; ++bi)
            for (int64_t p = block_ptr[bi]; p < block_ptr[bi + 1]; ++p) {
                const int f = bfmt[p];
                fmt[2 * p] = f;
                fmt[2 * p + 1] = (f == I8 || f == I16) ? pow2(bexp[p]) : 1.0;
                if (f == DROP) continue;  // never stored, never read
                ++ch.cnt[4 * (bi - b0) + f - I8];
                ++nstore;
                nint += f == I8 || f == I16;
                n64 += f == F64;
                bytes += f == F64 ? 0 : 64 * FMT_BYTES[f];  // float64 stays in place in val
            }
        ch.col.resize(nstore);
        ch.sc.resize(nint);
        ch.p64.resize(n64);
        ch.data.reset(new double[bytes / 8 + 1]);  // uninitialised: every byte is written below
        int32_t* col = ch.col.data();
        double* sc = ch.sc.data();
        int64_t* p64 = ch.p64.data();
        unsigned char* vp = reinterpret_cast<unsigned char*>(ch.data.get());
        for (long long bi = b0; bi < b1; ++bi) {
            const int64_t q0 = block_ptr[bi], q1 = block_ptr[bi + 1];
            for (int g = I8; g <= F64; ++g)
                for (int64_t p = q0; p < q1; ++p) {
                    if (bfmt[p] != g) continue;
                    *col++ = block_col[p];
                    const double* a = val + 64 * p;
                    if (g == F64) {
                        *p64++ = p;
                    } else if (g == F32) {
                        float* o = (float*)vp;
                        for (int ii = 0; ii < 8; ++ii)
                            for (int jj = 0; jj < 8; ++jj) o[8 * jj + ii] = (float)a[8 * ii + jj];
                        vp += 256;
                    } else {
                        const double inv = pow2(-bexp[p]);
                        *sc++ = pow2(bexp[p]);
                        if (g == I8) {
                            pack_int(a, inv, (int8_t*)vp);
                            vp += 64;
                        } else {
                            pack_int(a, inv, (int16_t*)vp);
                            vp += 128;
                        }
                    }
                }
        }
    };

#ifdef UNIFORM_ONLY
    const bool prepare = true;  // the uniform reference always prepares
#else
    const bool prepare = R >= R_PREPARE;
#endif
    auto worker = [&](int tid) {
        std::vector<double> err;
        std::vector<int> exps;
        for (long long c; (c = next.fetch_add(1)) < nchunks;) {
            if (prepare) {
                for (long long bi = c * CHUNK; bi < std::min(nbr, (c + 1) * CHUNK); ++bi) decide(bi, err, exps);
            } else {
                for (int64_t p = block_ptr[c * CHUNK]; p < block_ptr[std::min(nbr, (c + 1) * CHUNK)]; ++p) bfmt[p] = F64, bexp[p] = 0;
            }
#ifndef UNIFORM_ONLY
            pack(c);
#endif
        }
#ifdef UNIFORM_ONLY
        bar.wait();
        if (tid == 0) next.store(0);
        bar.wait();
        const int u = nbr ? *std::max_element(rowmin.begin(), rowmin.end()) : 0;
        for (long long c; (c = next.fetch_add(1)) < nchunks;) {
            for (int64_t p = block_ptr[c * CHUNK]; p < block_ptr[std::min(nbr, (c + 1) * CHUNK)]; ++p) {
                bfmt[p] = (uint8_t)u;
                bexp[p] = (int16_t)((u == I8 || u == I16) ? scale_exp(block_amax(val + 64 * p), QMAX[u - I8]) : 0);
            }
            pack(c);
        }
#endif
        // Apply: the chain of R products.
        for (long long k = 0; k < R; ++k) {
            bar.wait();
            if (tid == 0) next.store(0);
            bar.wait();
            const double* x = (k & 1) ? xb.data() : xa.data();
            double* xn = (k & 1) ? xa.data() : xb.data();
            double* yk = y + k * n;
            const double* zn = (k + 1 < R) ? z + (k + 1) * n : nullptr;
            for (long long c; (c = next.fetch_add(1)) < nchunks;) {
                const Chunk& ch = chunks[c];
                const int32_t* cnt = ch.cnt.data();
                const int32_t* col = ch.col.data();
                const double* sc = ch.sc.data();
                const int64_t* p64 = ch.p64.data();
                const unsigned char* vp = reinterpret_cast<const unsigned char*>(ch.data.get());
                for (long long bi = c * CHUNK; bi < std::min(nbr, (c + 1) * CHUNK); ++bi, cnt += 4) {
                    Acc acc = zero_acc();
                    for (int32_t b = 0; b < cnt[0]; ++b, vp += 64) add_scaled(acc, mv_i8((const int8_t*)vp, x + 8 * (long long)*col++), *sc++);
                    for (int32_t b = 0; b < cnt[1]; ++b, vp += 128) add_scaled(acc, mv_i16((const int16_t*)vp, x + 8 * (long long)*col++), *sc++);
                    for (int32_t b = 0; b < cnt[2]; ++b, vp += 256) mv_f32(acc, (const float*)vp, x + 8 * (long long)*col++);
                    for (int32_t b = 0; b < cnt[3]; ++b) mv_f64_rowmajor(acc, val + 64 * *p64++, x + 8 * (long long)*col++);
                    double out[8];
                    store_acc(acc, out);
                    for (int ii = 0; ii < 8; ++ii) yk[8 * bi + ii] = out[ii];
                    if (zn)  // statement 4, branch-free (the signs are random)
                        for (int ii = 0; ii < 8; ++ii)
                            xn[8 * bi + ii] = 0.5 * zn[8 * bi + ii] + 0.5 * (double)((out[ii] > 0.0) - (out[ii] < 0.0));
                }
            }
        }
    };

    std::vector<std::thread> pool;
    for (int t = 1; t < T; ++t) pool.emplace_back(worker, t);
    worker(0);
    for (auto& th : pool) th.join();
}
