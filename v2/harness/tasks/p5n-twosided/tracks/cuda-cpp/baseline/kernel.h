// Signature of the kernel. Do not change this file: the judge uses its own copy.
#pragma once

// Two weighted sums over all target-source pairs (see spec.md). All pointers
// are device memory.
// X: 3*I values, coordinate c of target i at X[c*I + i]. Y: 3*J values, likewise.
// q: J weights (one per source). p: I weights (one per target).
// A: 3*I values, coordinate c of a_i at A[c*I + i]. B: 3*J values, coordinate c of b_j at B[c*J + j].
void two_sided_pair_sum(const double* X, const double* Y, const double* q, const double* p,
                        double* A, double* B, long long I, long long J, double eps2);
