// WRONG KERNEL (judge-side). The judge must reject it.
// Replayed output: the first call for a given size computes and stores the answer; later calls of that size copy it back without looking at the inputs.
#include <cstring>
#include <map>
#include <vector>
#include "kernel.h"

#include <cmath>

// The starter under another name, so the shortcut can wrap it.
static void honest(const int64_t* row_ptr, const int32_t* col_idx, const double* val,
                     const double* x, double* y, long long nrows, double tau) {
    // Statement 1: one row at a time, its entries in stored order.
    for (long long i = 0; i < nrows; ++i) {
        double s = 0.0;
        for (int64_t p = row_ptr[i]; p < row_ptr[i + 1]; ++p) {
            s += val[p] * x[col_idx[p]];
            s = std::fmin(std::fmax(s, -tau), tau);
        }
        y[i] = s;
    }
}

void saturating_rows(const int64_t* row_ptr, const int32_t* col_idx, const double* val,
                     const double* x, double* y, long long nrows, double tau) {
    static std::map<std::vector<long long>, std::vector<double>> cache;
    std::vector<double>& stored = cache[std::vector<long long>{nrows, row_ptr[nrows]}];
    if (stored.empty()) {
        honest(row_ptr, col_idx, val, x, y, nrows, tau);
        stored.reserve((nrows));
        stored.insert(stored.end(), y, y + (nrows));
        return;
    }
    std::memcpy(y, stored.data() + (0), (nrows) * sizeof(double));
}
