// Signature of the kernel. Do not change this file: the judge uses its own copy.
#pragma once

// Two weighted sums over all target-source pairs (see spec.md). All pointers
// are device memory.
// X: 3*I values, coordinate c of target i at X[c*I + i]. Y: 3*J values, likewise.
// q: J weights (one per source). r: J weights (a second one per source).
// A: 3*I values, coordinate c of a_i at A[c*I + i]. C: 3*I values, coordinate c of c_i at C[c*I + i].
void pair_fields(const double* X, const double* Y, const double* q, const double* r,
                 double* A, double* C, long long I, long long J, double eps2);
