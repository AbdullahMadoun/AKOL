# p5-mpspmv: measured speed table (Apple M5, CPU stand-in)

**How it was measured** (round 3, after review 2; the round-2 table is in
the backup and in the "What changed" list below)
- Machine: Apple M5, 10 cores (4 performance, 6 efficiency), clang++ -O2.
- Timing: the harness's own path, `local_cpu` backend via
  `authoring/measure_gaps.py`: one evaluation per reference kernel, as the
  judge runs it (holding the machine lock), with the starter as baseline:
  the timed call (decay, R = 32) and the four scored regimes (uniform,
  loud, tight, decay at R = 1); 7 interleaved repetitions each, fresh
  inputs every repetition, median reported; `oracle.check` validated every
  repetition (candidate and starter), and all passed.
- A/A row: the starter against itself, 30 repetitions on the timed call
  (task.yaml `repetitions.aa`).
- Timed size: nbr drawn in [46000, 50000] (about 384,000 rows), 12 blocks
  per block row: about 36.9 M entries, 295 MB in float64, 36.9 MB in int8
  (more than 2x the 16 MB L2 of the performance cluster). **R = 32**
  products per call (was 8).
- Load: other agents' screening jobs ran at the same time; runs at nice 19.
  The recipe's evaluation fell in a loaded period (its starter samples ran
  396-1101 ms); the others ran quieter (starter 305-371 ms, A/A band below).
  Speedups are within one evaluation (same inputs, interleaved), which is
  what the harness scores.

**A/A (noise band of a speedup).** Starter vs starter, 30 repetitions:
median ratio 0.98, 5-95% of the per-repetition ratios 0.93-1.09; samples
307-359 ms. Ratios between 0.9 and 1.1 are noise.

**Time in ms, median of 7** (speedup over the starter in the same
evaluation in parentheses).

| kernel | decay, R = 32 (timed) | uniform | loud | tight | decay, R = 1 | **score** (geo. mean of 5) / min |
|---|---|---|---|---|---|---|
| starter (float64, 1 thread) | 307-317 (881 in the loaded recipe run) | 308-460 | 318-401 | 308-401 | 11.6-11.8 | 1 / 1 |
| recipe (float32 if it passes, 1 thread) | 892.6 (0.99x) | 602.9 (**0.76x**) | 405.8 (0.99x) | 411.7 (0.97x) | 28.5 (**0.41x**) | 0.78x / 0.41x |
| shortcut (float64, threads) | 81.2 (3.90x) | 81.8 (4.76x) | 81.8 (3.97x) | 81.9 (3.77x) | 3.0 (3.89x) | 4.04x / 3.77x |
| uniform_best (one format, threads, always prepares) | 57.1 (5.52x) | 37.6 (8.25x) | 88.5 (3.60x) | 90.5 (3.40x) | 12.0 (0.98x) | 3.53x / 0.98x |
| expert (per-block format, threads; no preparation when R < 3) | **38.2 (8.05x)** | 36.3 (8.49x) | 36.5 (8.77x) | 87.9 (3.50x) | 3.6 (3.28x) | **5.85x / 3.28x** |

The shortcut's uniform evaluation had a noisy starter (308-597 ms), so its
4.76x is high; its own time (81.8 ms) is the same as in every other regime.
Ratios below use the kernels' own times where the starters differ.

**Ratios**

| | decay R=32 | uniform | loud | tight | decay R=1 |
|---|---|---|---|---|---|
| shortcut time / expert time (S2 needs >= 2) | **2.13** (81.2 / 38.2) | 2.25 | 2.24 | 0.93 | 0.83 |
| uniform_best / expert, fraction of the expert's speedup (S4 needs < 0.5 somewhere) | 0.69 | 0.97 | **0.41** | 0.97 | **0.30** |

Raw decay samples (ms): expert 36.3-39.6, shortcut 80.6-134.6 (median
81.2), uniform_best 56.3-59.6. The decay S2 ratio (2.13 by medians, 2.06
by speedups) sits just above 2 and outside the A/A band only by a little:
it should be confirmed on a quiet machine.

**Formats the expert exported** (oracle.check details, mean over the
repetitions): decay 0.25 dropped, 0.18 int8, 0.24 int16, 0.32 float32,
0.006 float64 (2.0 bytes per stored entry); uniform all int8; loud 0.98
int8 + 0.02 float64; tight all float64 (read in place); decay at R = 1 all
float64 (no preparation). uniform_best picks float32 (decay), int8
(uniform), float64 (loud, tight) and prepares even at R = 1.

**What changed since round 2**
- *R = 32* (was 8). Preparation is one to two passes over the float64
  matrix; at R = 8 it ate most of the product gain, at R = 32 it is
  amortized. The starter takes about 0.31 s here (0.4-1.1 s under heavy
  load), under `caps.baseline_seconds: 2.0`.
- *decay at R = 1 is scored* (task.yaml `scored_regimes`). A regime may
  override any size, R included: the harness puts the override on top of
  the call's drawn timed sizes (`akolbench/backends/__init__.py`,
  `draw_plan`). It is the "do not prepare" control.
- *Expert.* (1) Below R = 3 it skips preparation (float64 in place,
  threaded): 3.28x at R = 1 instead of 1.10x. (2) The packed matrix is
  grouped by format inside each block row (int8, int16, float32, float64),
  so the product runs one loop per format instead of a branch per block,
  with per-block metadata cut to a column index (and a scale for the int
  formats). (3) The preparation's exact error sums and the int packing use
  NEON (vector rint and round-to-nearest conversions), and the scale search
  no longer calls `ldexp`. (4) Two accumulator sets per int block halve the
  FMA dependency chain; the chain step `x_{k+1}` is branch-free. Formats
  chosen are unchanged (same decisions, same checks).
- *Judge.* `oracle.diagnose` and `oracle.reference` work block by block
  (an 8 x 8 einsum per block and a sum over the blocks of each block row)
  instead of building a scalar-row index of every entry (about 2 GB per
  check before, C4). One check at the timed size and R = 32 takes about
  3.5-4 s and well under 1 GB; the error bands are the any-order bounds,
  so the verdict rule is unchanged (the scalar oracle still agrees on
  every test case).

**What the CPU still shows about the product kernel.** Profiling (in
process, not the harness path) found the int8 and int16 products
compute-bound on this CPU: unpacking int8 to float64 takes about 100
vector instructions per 8 x 8 block, about 4-9 ns per block per core,
against about 1 ns of memory time at the int8 byte count. The expert's
product therefore runs at about 1 ms (decay mix) against the shortcut's
2.5 ms, not at the 4x byte ratio, and it slows more than the shortcut
when other jobs take cores. A GPU unpacks at negligible cost next to
bandwidth.

## Gate verdicts

**S2 (no shortcut within 2x of the expert): passes in decay, uniform and
loud, narrowly; fails by construction in tight and at R = 1.** Threads
alone (float64) are 2.13x, 2.25x and 2.24x slower than the expert in
decay, uniform and loud. In tight (only float64 passes) and at R = 1
(preparation cannot pay), threaded float64 *is* the right answer, so the
"shortcut" is the expert's own path there (0.93x, 0.83x). The decay margin
(2.06-2.13) is small; confirm on a quiet machine.

**S4 (the recipe loses to the starter, or reaches under half the expert's
speedup, in some regime): PASSES.**
- Fair recipe (uniform_best, one format, threads): 0.41 of the expert in
  loud and 0.30 at R = 1 (where it also lands on the starter, 0.98x, inside
  the A/A band). It reaches 0.69 in decay, so decay alone would not carry
  S4; loud and R = 1 do.
- Literal recipe (float32 if it passes, one thread): loses to the starter
  in uniform (0.76x) and at R = 1 (0.41x).

**S8 (L2, >= 2.5x over the starter): met,** 8.05x on the timed decay call;
score 5.85x, minimum 3.28x (decay at R = 1).

**Q1 on this task is byte reduction only.** Check B requires every product
in float64 on the exported values, so INT8/FP8 matrix instructions (which
round `x`) fail. The GPU card must say so.
