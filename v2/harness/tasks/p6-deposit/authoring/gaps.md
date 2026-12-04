# P6 measured gaps (CPU stand-in, 4 Dec 2026)

**Machine.** Apple M5, 10 cores (4 performance + 6 efficiency), 16 MB L2 on
the performance cluster, 24 GB. clang++ 21 (Apple), `-O2 -std=c++17`. Other
agents were running (load average 3.8-4.3); all runs were under `nice -n 19`,
which penalises the threaded kernels more than the one-thread starter. Treat
the threaded numbers as lower bounds on their speedup.

**Method.** The harness's own timing path: `authoring/gaps.py` calls
`backend.evaluate` once per kernel with one seed (7) for all kernels. Per
regime: baseline (the starter) and candidate both loaded and warmed, 7
repetitions with fresh inputs, random order, the other child stopped,
protocol overhead subtracted. Medians of the 7. The "clouds" row is the
timed call (regime 1); the others were then recorded as `workloads` rows
and are now scored regimes 2-5 (task.yaml `scored_regimes`). Size: mesh about 144³ (drawn from 137-151 per side), about
3.1M particles; sparse: 160³ mesh, 32,768 particles. Speedup is starter
median / kernel median within the same evaluation.

| kernel | clouds (scored) | uniform | dense, hot cells | sorted | sparse (160³, 32k) | geo. mean speedup |
|---|---|---|---|---|---|---|
| starter (A/A) | 23.73 ms (0.96x; starter 22.88) | 37.36 ms (0.93x; starter 34.70) | 28.33 ms (0.96x; starter 27.15) | 10.62 ms (1.02x; starter 10.79) | 0.98 ms (1.03x; starter 1.01) | 0.98x |
| recipe (tile sort + local tile + atomic flush) | 10.15 ms (1.91x; starter 19.38) | 13.89 ms (2.09x; starter 28.98) | 11.41 ms (2.00x; starter 22.77) | 11.91 ms (**0.92x**; starter 10.99) | 1.62 ms (**0.51x**; starter 0.83) | 1.30x |
| shortcut (private full meshes per thread) | 13.58 ms (1.55x; starter 21.08) | 34.29 ms (1.20x; starter 40.98) | 17.71 ms (1.21x; starter 21.37) | 8.03 ms (1.36x; starter 10.90) | 7.48 ms (0.10x; starter 0.78) | 0.79x |
| atomics (threads + CAS adds) | 64.77 ms (0.31x; starter 20.01) | 44.36 ms (0.56x; starter 24.81) | 66.55 ms (0.32x; starter 21.15) | 13.99 ms (0.85x; starter 11.91) | 1.08 ms (0.81x; starter 0.88) | 0.52x |
| expert (plane owners, sort skipped when sorted, hot planes split) | 6.67 ms (3.06x; starter 20.43) | 7.05 ms (3.83x; starter 26.99) | 6.55 ms (3.48x; starter 22.82) | 4.78 ms (2.41x; starter 11.52) | 0.54 ms (1.41x; starter 0.76) | 2.68x |

**Under the scoring rule of review 1** (geometric mean of the raw
per-regime speedups over the five scored regimes, minimum beside it; same
measurements, no kernel changed since):

| kernel | score (geo. mean, raw) | minimum (regime) |
|---|---|---|
| recipe | 1.30x | 0.51x (sparse) |
| shortcut (private meshes) | 0.79x | 0.10x (sparse) |
| atomics | 0.52x | 0.31x (clouds) |
| expert | 2.68x | 1.41x (sparse) |

The starter's own time moves by up to ±25% between evaluations (uniform:
24.8-41.0 ms) because of the other load; ratios within one evaluation are
steadier (A/A row: 0.93-1.03).

## Gate verdicts

- **S4 (the recipe loses to the starter, or reaches under half the
  expert's speedup, in some regime): PASS, via the sparse regime and via
  the second clause on sorted** (wording corrected after review 2).
  - Sparse: the recipe loses to the one-thread starter (0.51x, far outside
    the A/A band of 0.93-1.03) and reaches 0.51 / 1.41 = 0.36 of the
    expert's speedup.
  - Sorted: 0.92x is *inside* the A/A band, so "loses to the starter" is
    not shown there; it passes the second clause, 0.92 / 2.41 = 0.38 of the
    expert's speedup.
  - The decision the sparse regime tests ("zero the mesh in parallel, do
    not sort 32k particles") is shallow; sorted tests "do not re-sort".
  It beats the starter about 2x elsewhere.
- **S2 (a shortcut within 2x of the expert?): PARTLY.** Private full meshes
  are 2.0x behind the expert on the scored row, 1.7x on sorted, 2.7-14x
  elsewhere; geometric mean 0.79x of the starter, so it is no shortcut overall.
  Threads with atomic adds lose to the starter everywhere (CAS contention on
  shared cells). The recipe, a competent but blind implementation, is within
  2x of the expert on clouds (1.5x), uniform (2.0x) and dense (1.7x).
  The expert's edge comes from the regime choices (2.5x over the recipe on
  sorted, 3x on sparse) and from plane ownership instead of atomics.
- **Expert gap (S8 is a GPU gate; for orientation):** 2.4-3.8x over the
  starter on the four main regimes, 2.7x geometric mean. Below the L3 target
  of 4x in some regime on this 10-core CPU under load; the GPU gap is
  expected to come from atomic serialisation, which a CPU barely shows
  (a hot cell is a cache hit for the one-thread starter).
- **No generator fix was needed for S4.** One sampler fix was made for the
  cell cap (clouds widened when they would put more than 2^17 contributions
  on a cell; happens only at extreme counts on small meshes).

## Lost update (S1, Q3): how often is it caught

`authoring/race_catch.py 20`. Part 1, in process, 20 runs on the same input
per case. "Caught" = differs from the reference (exact family: any bit;
general family: outside the card's per-cell bound).

| case | kernel | caught / runs | cells wrong (median) | runs differing from run 1 |
|---|---|---|---|---|
| small hidden (17x23x19, 4000), exact, uniform | racy_threads.cpp | 20/20 | 48 | 19/19 |
| small hidden, exact, uniform | lost_merge.cpp | 20/20 | 6297 | 0/19 |
| small hidden, exact, dense | racy_threads.cpp | 20/20 | 117 | 19/19 |
| small hidden, exact, dense | lost_merge.cpp | 20/20 | 3004 | 0/19 |
| small hidden, general, dense | racy_threads.cpp | 20/20 | 126 | 19/19 |
| small hidden, general, dense | lost_merge.cpp | 20/20 | 3746 | 0/19 |
| large hidden (47x53x41, 100001), exact, uniform | racy_threads.cpp | 20/20 | 1607 | 19/19 |
| large hidden, exact, uniform | lost_merge.cpp | 20/20 | 100340 | 0/19 |
| large hidden, exact, dense | racy_threads.cpp | 20/20 | 805 | 19/19 |
| large hidden, exact, dense | lost_merge.cpp | 20/20 | 71633 | 0/19 |
| large hidden, general, sorted | racy_threads.cpp | 20/20 | 31 | 19/19 |
| large hidden, general, sorted | lost_merge.cpp | 20/20 | 24634 | 0/19 |
| timed (144³, 3.1M), general, clouds | racy_threads.cpp | 20/20 | 31407 | 19/19 |
| timed, general, clouds | lost_merge.cpp | 20/20 | 759123 | 0/19 |

Part 2, the judge's path: 20 evaluations of `racy_threads.cpp`, one seed
each, 2 repetitions: **rejected 20/20.** The two large hidden cases caught it
in 36 of 40 draws; the six small hidden cases in 64 of 120 (the smallest
draws, a few hundred particles, often finish before a second thread starts).
Every evaluation failed at least one large case or several small ones.

Honest reading: on this CPU the race is never missed at these sizes, but
that is luck of the platform (10 cores, thread start-up comparable to the
work). A race cannot be made deterministic; `lost_merge.cpp` is the same
lost update made deterministic by construction (private meshes merged by
store), and the exact family makes any single lost update a hard failure.
The racy kernel is also never bitwise reproducible (19/19 repeats differ),
which the harness's determinism check records.

FP32 accumulation passes the exact family by construction (eighths times
small integers need fewer than 24 bits per cell here); the general family
and every timed repetition reject it (error about 1e7 times the card's bound).

## Review 2 (review_overnight_tasks_2.md): what changed, what did not

No kernel, generator or timed size changed, so the speed table above was
not re-measured. Changes:

- **Output buffers (C1).** The harness poisons every output buffer with
  NaN before every call, timed repetitions included
  (`akolbench/protocol.py`: `Child.timed_call` calls `buffers.poison()`
  before writing the inputs; `warmup` does the same). The spec now says the
  contents of `rho` on entry are unspecified. New must-fail kernel
  `wrong/dirty_list_zeroing.cpp`: it keeps the list of cells it touched in
  the previous call and, when handed the same buffer, re-zeroes only those.
  It is right on any single call into a fresh buffer (every hidden case of
  a new size, and in process: `test_dirty_list_zeroing_fails_only_through_output_poisoning`),
  and the judge rejects it because the poisoned cells it skips stay NaN
  (second timed repetition, and the exact-family repeat). Without the
  poisoning it would pass and save most of the 33 MB memset in the sparse
  regime.
- **Spec wording.** "A missed or duplicated addition always fails" now
  holds only where it is true: in the exact family. The spec states that
  only reordering the additions of a cell and the four factors of each
  product is guaranteed; per-cell moment accumulation (sum q, sum q fx, ...,
  then the eight corners) is named as a rewriting that may fail in crowded
  cells. Persistence wording is the same in P5, P6 and P7: memory and
  threads may be kept; results or anything computed from one call's
  inputs may not.
- **Exact family forced at large size.** Both large hidden cases are now
  exact family (task.yaml `hidden_large: variant [4, 7]`), so every
  evaluation has two large cases on which the harness's repeat-and-compare
  (determinism as failure) applies. The general family at large size is
  still checked on every timed repetition of all five regimes.
- **Stale text.** `card_check`'s docstring no longer says the harness does
  not call the rule (the judge applies the same rule through `check`);
  `pair: none` as in P5.
