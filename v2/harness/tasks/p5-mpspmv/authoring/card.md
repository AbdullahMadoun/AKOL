# P5 · p5-mpspmv · error-bounded mixed-precision block-sparse products (L2, Q1)

**What the agent gets.** A square block-sparse matrix with 8 x 8 blocks in
float64, an absolute error budget `tau` per output, and a chain of `R`
vectors. It may store each block in one of five formats (dropped, int8,
int16, float32, float64) and exports its choice per block as
`fmt = [code, scale]`. The bound must hold for **every** input vector with
entries in [-1, 1], not only for the vectors it sees.

**Export layout (review 1).** The export is compact: two float64 per block
(16 bytes per 64 entries), not one float64 per entry. The judge expands it
into the stored matrix `S` by the table in spec.md (`oracle.expand`). Codes:
0 dropped (`s = 0`), 1 int8 `c * scale`, 2 int16 `c * scale`
(`c = clamp(rint(a / scale))`), 3 float32 (round to nearest even), 4 float64.
The export is timed, but it now costs 0.25 bytes per entry, about 1/30 of an
int8 product chain at R = 8 (1/120 at R = 32). A byte-packed export is impossible: the harness
requires float64 outputs, finite values and fixed shapes.

**What the judge checks** (`oracle.check(case, outputs)`, the harness's
check hook; it returns `(ok, details)` with a few scalars: the failing
check, the worst ratios and the share of blocks per format).
- **A, stored matrix.** For each row, the sum of `|s - val|` over the
  expanded `S` is exactly the worst case of the error over all such `x`. The
  judge requires it to be at most `tau`.
- **B, products.** Every output is `S x` in float64, in any order of the
  additions (within `1e-12` relative to `sum |s||x|`). This forces the
  export to be honest. It also rules out float32 accumulation and rounding
  `x` to float32: **Q1 on this task is byte reduction only.** INT8 or FP8
  matrix instructions (which round `x`) fail check B. The GPU card must say
  so; PROBLEM_SET §4 lists those instructions under Q1.
- **C, seen vectors.** The true error on the vectors sent is at most `tau`.
- **Exact verdicts.** Float64 sums with a rigorous error band; rows inside
  the band are recomputed in rational arithmetic. A second oracle
  (`oracle_scalar.py`, plain loops and fractions) agrees on every test case,
  including the expansion of `fmt`.

**Why a chain of vectors.** The harness has no prepare/apply split, so one
timed call is "prepare once + R products". If the R vectors were
independent, a kernel would read the matrix once for all of them, and
precision would stop mattering. So each vector depends on the last output:
`x_{k+1} = 0.5 z_{k+1} + 0.5 sign(y_k)`. That step is exact in float64, so
the judge rebuilds every `x_k` from the kernel's own `y_{k-1}`.

**Regimes (all five scored; geometric mean of the raw speedups, minimum
reported).** Block magnitude relative to `tau` (rho):
- **decay** (the timed call, regime 1, R = 32): geometric decay with the
  distance from the diagonal, `log10 rho = 5.5 - 14 d / nbr`, no floor.
  Block magnitudes span about 14 decades. The farthest blocks can be
  dropped, the next ones stored in int8, then int16, float32 and float64
  near the diagonal.
- **uniform:** rho = 1. int8 is enough everywhere.
- **loud:** about 2% of the blocks have rho = 1e8, which only float64
  passes. The rest have rho = 1. The best single format is float64.
- **tight:** rho = 1e8 everywhere. Only float64 passes.
- **decay at R = 1** (review 2): decay's matrix, one product. Preparation
  cannot pay; the right answer is threaded float64 in place. The only
  regime where the "prepare or not" decision flips.

`test_regimes_need_different_precisions` and
`test_decay_is_geometric_and_spreads_over_all_formats` check these claims.

**References.**
- Starter: float64, one scalar row at a time, one thread; exports code 4.
- Recipe: float32 storage when every row passes, else float64. One thread.
- Shortcut: float64 with threads.
- uniform_best: the expert's code with one format for the whole matrix
  (`UNIFORM_ONLY`), threads. The fair "recipe" a competent agent writes.
- Expert:
  - R < 3: no preparation, every block float64 in place, threads;
  - otherwise per block, dropped, int8, int16, float32 or float64, from
    equal shares of an upper bound, then exact downgrades (including int8
    to dropped); each row's budget is shared across its block row;
  - packed column-major, grouped by format inside each block row (one loop
    per format, no branch per block); NEON for the products and for the
    preparation's exact errors and packing; threads with dynamic chunks and
    a barrier per product; float64 blocks are read in place, dropped
    blocks never.
- Must-pass, other summation orders: two lanes; reversed order; float32
  hi+lo pairs.
- Must-fail (11): int8 everywhere; float32 everywhere; per-entry bound;
  bound checked on the seen vector only; int8 scale rounded down
  (saturates); export differs from what is used; float32 accumulation;
  float32 `x`; stale in-place chain; chain ignored; dropped tail rows.

**Timed size (Apple M5, CPU stand-in).** nbr drawn in [46000, 50000]
(about 384k rows), 12 blocks per block row: 36.9 M entries. float64 values
are 295 MB; even the int8 matrix (36.9 MB) is more than twice the
performance cluster's 16 MB L2, so no format wins by cache residency.
R = 32 (review 2; was 8), so the starter takes about 0.31 s (up to 1.1 s
under heavy load). The measured table and the gate verdicts are in
`gaps.md`.

**Measured (harness timing path, 7 repetitions, A/A band 0.93-1.09;
details in gaps.md).** Speedup over the starter:

| kernel | decay R=32 (timed) | uniform | loud | tight | decay R=1 | score / min |
|---|---|---|---|---|---|---|
| recipe (float32 if it passes, 1 thread) | 0.99x | 0.76x | 0.99x | 0.97x | 0.41x | 0.78x / 0.41x |
| shortcut (float64, threads) | 3.90x | 4.76x | 3.97x | 3.77x | 3.89x | 4.04x / 3.77x |
| uniform_best (one format, threads) | 5.52x | 8.25x | 3.60x | 3.40x | 0.98x | 3.53x / 0.98x |
| expert | 8.05x | 8.49x | 8.77x | 3.50x | 3.28x | **5.85x / 3.28x** |

Gates: S8 met (8.05x). S4 passes: uniform_best reaches 0.41 of the expert
in loud and 0.30 at R = 1. S2 passes narrowly in decay, uniform and loud
(shortcut 2.13x, 2.25x, 2.24x slower than the expert, by time) and fails by
construction in tight and at R = 1, where threaded float64 is the expert's
own answer. The decay margin should be confirmed on a quiet machine.

**Harness facts this task relies on.** The check hook (`oracle.check`) on
every hidden case and every timed repetition; NaN-poisoned outputs before
every call; `scored_regimes`, whose overrides may change R (decay_r1 is
decay at R = 1); no prepare/apply split (one call = prepare + R products). `authoring/judge_hook.py` runs the real
local-cpu backend with no patching.

**For the GPU tracks.**
- Same contract and export.
- int8 and int16 conversion is cheap next to bandwidth on an H200. Expect
  gaps nearer the byte ratio.
- Timed sizes must be re-chosen so the int8 matrix is well beyond the 50 MB
  L2.
- The barrier per product becomes one launch per product, or a grid sync.
- The chain step is elementwise and fuses into the product kernel.

## Review response (review_overnight_tasks_1.md, P5)

| review point | what was done |
|---|---|
| X1: score clamps each regime at 1x | Harness change (raw geometric mean, minimum reported); task.yaml comments say so. Recipe now scores 0.83x (minimum 0.71x). |
| X2: card says no check hook; `check` returned a bool | `check(case, outputs)` returns `(ok, details)`, compact scalars (failing check, worst ratios, format shares). `judge_hook.py` runs the real local-cpu backend, no patching; the tests read the details from result.json. The card no longer claims a missing hook. |
| (b) τ range in the spec [1e-9, 1e-3] vs generator [1e-8, 1e-4] | Spec now says 1e-8 to 1e-4. |
| (b) Q1 is byte reduction only | Stated in the card, gaps.md and the GPU notes. |
| (d1) block dropping is legal and beats the expert; decay is mostly a floor | Dropping is a format (code 0) and the expert uses it (25% of decay blocks). Decay is now genuinely geometric: `log10 rho = 5.5 - 14 d / nbr`, no floor, about 14 decades; a test checks the spread and that every format gets more than 2% of the blocks. |
| (d2) cache-residency confound | Timed size raised to 36.9 M entries: even int8 (36.9 MB) is more than 2x the 16 MB L2. R cut from 32 to 8 to keep the starter near 100 ms (it measures 85 ms). The precision gain over threads fell from about 2x to 1.2–1.4x: the confound was real. |
| (d3) the float64 export is timed | Compact export chosen (not excluded from timing): `fmt` = [code, scale] per block, 0.25 bytes per entry; the judge expands it (`oracle.expand`, mirrored in `oracle_scalar.py`). Byte packing is impossible under the harness (float64 outputs, finite, fixed shapes). |
| (e) S4 claimed for the wrong reason | Restated on uniform_best: 0.66 of the expert in loud, 0.67 in decay. Marginal, not strong; the PROBLEM_SET table should say "loud and decay, marginal on CPU". |
| (e) S2 fails | Still fails, by more (1.22–1.38x). Cause measured: preparation cost at R = 8, not the generator. Left for the GPU, where the byte ratio should show. |
| X3: S3 recall not run | Not done (needs model calls, outside this pass). |
| X4: thin headroom | Starter at 0.21 of the expert, shortcut at 0.86: the headroom over the starter is large, the headroom over plain threading is small. |

## Review response (review_overnight_tasks_2.md, P5, round 2)

| review point | what was done |
|---|---|
| Defect 1: S4 fails (uniform_best 0.67 > 0.5) | R raised to 32 and decay at R = 1 scored. uniform_best now reaches 0.41 of the expert in loud and 0.30 at R = 1: **S4 passes**. Decay alone stays at 0.69. |
| Defect 2: S2 fails, S8 met by threads alone | R = 32 (starter 0.31 s, under baseline_seconds 2.0); expert sped up (format-grouped packing, NEON preparation, no preparation below R = 3). Shortcut is now 2.13x / 2.25x / 2.24x slower than the expert in decay / uniform / loud: **S2 passes there, narrowly**; tight and R = 1 are regimes where threaded float64 is the right answer. Finding: the int unpack is compute-bound on this CPU (gaps.md). |
| Defect 2: keep and score R = 1 | Done: `decay_r1` is in `scored_regimes` (the harness applies a regime's R override on top of the drawn timed size). |
| Defect 3: fmt = [4, NaN] falsely rejected | Oracle (and scalar oracle) now mask the scale before the finiteness test: it is read only for codes 1 and 2. The harness itself rejects non-finite outputs before the hook (`oracle_api.verdict`), so the spec also requires every output, ignored scales included, to be finite. Test added. |
| Defect 4: fmt layout | Spec states `2 * nblocks` values read as shape `(nblocks, 2)`. |
| Defect 5: no maximum row length; tight weighs 1/4 | Spec caps a block row at 1,024 blocks (8,192 entries per scalar row, under the ~9k limit of check B's slack). Tight now weighs 1/5. |
| C1: output state | Harness poisons outputs with NaN before every call (`akolbench/protocol.py`); spec says output contents on entry are unspecified. |
| C3: A/A band | 30-repetition A/A on the timed call: median 0.98, 5-95% 0.93-1.09. |
| C4: judge memory | `diagnose` and `reference` are block-wise (no scalar-row index): one check about 3.5-4 s and well under 1 GB at R = 32, verdict rule unchanged (scalar oracle agrees). |
| Persistence wording | Spec: memory and threads may be kept; results or anything computed from one call's inputs may not (same sentence in P6, P7). |
| C2: S3, S5, S6 not run | Not done (needs model calls). |
