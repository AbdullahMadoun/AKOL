"""`akol calibrate`: measure this machine's peaks for the speed-of-light bound.

Two numbers, stored per machine in machines/<hostname>.json:

    bytes_per_second   memory bandwidth: every thread copies a large array
                       (bytes read + bytes written, summed over threads)
    flops_per_second   flop rate: every thread evaluates a degree-8 polynomial
                       per element of an array that fits in L1 (16 flops per
                       element, vectorisable), in place, so each sweep reads
                       the previous one; every thread's checksum is read

Each is the best value over thread counts 1, 2, 4, ... up to all hardware
threads, because a candidate may use any number of them. On the
H200 this command must be replaced by device measurements (not implemented).
"""

from __future__ import annotations

import json
import platform
import subprocess
import tempfile
import time
from pathlib import Path

from .scoring import machine_file

SOURCE = r"""
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#ifndef AKOL_ROUNDS
#define AKOL_ROUNDS 8
#endif
#ifndef AKOL_BYTES
#define AKOL_BYTES (64u << 20)
#endif
#ifndef AKOL_SWEEPS
#define AKOL_SWEEPS 400000
#endif

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Why (review #8): the compiler may drop work whose result is never read, and
// the rate would then credit work that was not done. Every credited copy and
// sweep is made observable: a compiler barrier after each one (the memory
// may have been read by anyone), and a checksum from EVERY thread that the
// program prints.
static inline void clobber(void* p) { asm volatile("" : : "r"(p) : "memory"); }

// Copy `bytes` between a and b `rounds` times (alternating direction) on each
// of `threads` threads. Each thread's checksum reads bytes the copies wrote.
static double bandwidth(int threads, size_t bytes, int rounds, double* checksum) {
    std::vector<std::vector<unsigned char>> a(threads), b(threads);
    for (int t = 0; t < threads; ++t) {
        a[t].assign(bytes, 0);
        b[t].assign(bytes, 0);
        for (size_t i = 0; i < bytes; i += 4096) a[t][i] = (unsigned char)(i / 4096 + t);
    }
    double best = 0;
    *checksum = 0;
    for (int attempt = 0; attempt < 5; ++attempt) {
        std::vector<double> sink(threads, 0.0);
        double start = now();
        std::vector<std::thread> pool;
        for (int t = 0; t < threads; ++t)
            pool.emplace_back([&, t] {
                for (int r = 0; r < rounds; ++r) {
                    unsigned char* to = (r % 2 == 0) ? b[t].data() : a[t].data();
                    const unsigned char* from = (r % 2 == 0) ? a[t].data() : b[t].data();
                    std::memcpy(to, from, bytes);
                    clobber(to);
                    sink[t] += to[(size_t)(r * 4096 + t * 64) % bytes];
                }
            });
        for (auto& th : pool) th.join();
        double rate = 2.0 * bytes * rounds * threads / (now() - start);
        for (int t = 0; t < threads; ++t) *checksum += sink[t];
        if (rate > best) best = rate;
    }
    return best;
}

// A degree-8 polynomial (Horner) of each of 1024 doubles (fits L1): 8 multiplies
// and 8 adds per element = 16 flops for one load and one store, so the loop is
// limited by arithmetic, not by memory traffic. Each sweep maps x to p(x) IN
// PLACE, so every sweep consumes the previous one (none can be skipped); the
// coefficients keep x in [0.1, 1) (no growth, no subnormals).
static double flops(int threads, long long sweeps, double* checksum) {
    double best = 0;
    *checksum = 0;
    for (int attempt = 0; attempt < 5; ++attempt) {
        std::vector<double> sink(threads, 0.0);
        double start = now();
        std::vector<std::thread> pool;
        for (int t = 0; t < threads; ++t)
            pool.emplace_back([&, t] {
                alignas(64) double x[1024];
                for (int i = 0; i < 1024; ++i) x[i] = 1e-3 * i + 1e-4 * t;
                for (long long s = 0; s < sweeps; ++s) {
                    for (int i = 0; i < 1024; ++i) {
                        const double v = x[i];
                        x[i] = (((((((0.11 * v + 0.1) * v + 0.1) * v + 0.1) * v + 0.1) * v + 0.1) * v + 0.1) * v + 0.1) * v + 0.1;
                    }
                    clobber(x);
                }
                double sum = 0.0;
                for (int i = 0; i < 1024; ++i) sum += x[i];
                sink[t] = sum;
            });
        for (auto& th : pool) th.join();
        double rate = 16.0 * 1024 * sweeps * threads / (now() - start);
        for (int t = 0; t < threads; ++t) {
            if (!std::isfinite(sink[t]) || sink[t] <= 0.0) return 0;  // every thread's result is read and checked
            *checksum += sink[t];
        }
        if (rate > best) best = rate;
    }
    return best;
}

// Why best-over-thread-counts: on a laptop the memory bus saturates with a
// few threads and efficiency cores can lower the total, so the peak is the
// best any thread count reaches.
int main() {
    int n = (int)std::thread::hardware_concurrency();
    double bw = 0, fl = 0, bw_sum = 0, fl_sum = 0;
    int bw_threads = 1, fl_threads = 1;
    for (int t = 1; t <= n; t = (t < n && 2 * t > n) ? n : 2 * t) {
        double bc = 0, fc = 0;
        double b = bandwidth(t, AKOL_BYTES, AKOL_ROUNDS, &bc), f = flops(t, AKOL_SWEEPS, &fc);
        bw_sum += bc;
        fl_sum += fc;
        if (b > bw) { bw = b; bw_threads = t; }
        if (f > fl) { fl = f; fl_threads = t; }
    }
    std::printf("{\"hardware_threads\": %d, \"bytes_per_second\": %.6e, \"bandwidth_threads\": %d, "
                "\"flops_per_second\": %.6e, \"flop_threads\": %d, "
                "\"bandwidth_checksum\": %.17g, \"flop_checksum\": %.17g}\n", n, bw, bw_threads, fl, fl_threads, bw_sum, fl_sum);
}
"""

# Why: compiled with the same compiler and flags as the cpu-cpp track, so
# the peaks and the candidates are measured on equal terms. `quick` shrinks
# every loop (tests); its numbers are not peaks.
def measure(*, quick: bool = False) -> dict:
    defines = ["-DAKOL_ROUNDS=2", "-DAKOL_BYTES=(1u<<20)", "-DAKOL_SWEEPS=200"] if quick else []
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "calibrate.cpp"
        source.write_text(SOURCE, encoding="utf-8")
        subprocess.run(["clang++", "-O2", "-std=c++17", *defines, "-o", "calibrate", "calibrate.cpp"], cwd=folder, check=True)
        output = subprocess.run(["./calibrate"], cwd=folder, check=True, capture_output=True, text=True).stdout
    machine = json.loads(output)
    machine.update(host=platform.node(), platform=platform.platform(), measured_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                   method="akol calibrate: threaded memcpy with a barrier after each copy (bandwidth), threaded in-L1 "
                          "polynomial iterated in place (flop rate); a checksum from every thread is read")
    return machine


def calibrate(name: str | None = None) -> dict:
    machine = measure()
    path = machine_file(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(machine, indent=2) + "\n", encoding="utf-8")
    return machine
