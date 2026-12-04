# P7 speed table (CPU proxy, chained form, mirrored coupling: round 5)

**What changed (round 5, card.md "Review response round 4").** A screening agent (Sonnet, screen2-cpu) found that the old coupling b_k[4j] = ... + 0.5 sign(x_{k-1}[4j]) let consecutive steps overlap: row i of step k needed only rows < i of step k and row i of step k-1, so K steps could be stored side by side and solved in ONE pass over L (NEON across steps) and blocks of steps pipelined row-chunk by row-chunk. Its kernel was correct and legal and scored 6.8x geomean (wide 14x) against the expert's 2.3x. The coupling is now mirrored: chain row j of step k takes the sign of x_{k-1} at chain row m-1-j (b_k[4j] = (b[4j] + 0.5 z[k][j]) + 0.5 sign(xs[k-1][m-1-j])). The first rows of step k therefore need the last rows of step k-1, which lie at (or within a few levels of) the deepest level in every timed family.

**Critical path** (longest dependency path through R steps, in rows; `test_coupling_forces_sequential_steps`, n = 20001, R = 3; also R = 4 in an authoring check):

| family | depth | old local coupling, R = 4 | mirrored, R = 4 |
|---|---|---|---|
| chain | 2469 | 2472 (= depth + R - 1) | 9876 (= 4 x depth) |
| wide | 10 | 13 | 40 (= 4 x depth) |
| hubs | 263 | 266 | 1049 (0.997 x 4 x depth) |
| mesh | 283 | 286 | 1102 (0.97 x 4 x depth: the last plane is partial, so the last row is a few levels short of the deepest) |
| mixed (hidden only) | 1251 | 1254 | 2788 (block-diagonal: step k's chain block waits only for step k-1's mesh block; about R/2 x the chain depth; correctness cases, never timed) |

So no schedule can overlap two steps by more than a few levels; lane batching across steps is impossible (step k's row 0 needs step k-1's last row). Oracle conventions are unchanged otherwise: the judge rebuilds b_k from the candidate's own xs[k-1], sign(+-0) = 0, a near-zero flip is re-solved (per-row coupling, so no summation order enters the sign; a global sum was considered and rejected for that reason).

**Machine and method.** As round 4: Apple M5, loaded by other agents (a live screening), nice 19, the judge's machine lock; `authoring/gaps.py` (`LocalCpuBackend.evaluate`, starter as baseline, 7 interleaved repetitions per regime, fresh matrix every repetition, every repetition checked: all passed). Medians in ms; raw samples in `gaps_raw.json` (round-4 data kept under `round4_local_coupling`). The machine was busier than in round 4 (starter medians 127-207 ms on wide/hubs against 115-118).

**A/A** (starter against itself, 30 repetitions): wide R = 32: median ratio 0.998, 5-95% band 0.948-1.024 (samples 132-192 ms). wide_r1: 1.006, band 0.986-1.037 (samples 4.2-5.9 ms).

| regime | starter | recipe | block-Jacobi | serial branch-free (1 thread) | screening kernel, adapted (one lane, sync-free) | expert |
|---|---|---|---|---|---|---|
| wide, R=32 (timed) | 147 | 37.7 (3.36x) | 336 (0.44x) | 106 (1.33x) | 66.6 (2.04x) | **35.1 (4.19x)** |
| hubs, R=32 | 207 | 94.0 (1.76x) | 262 (0.70x) | 77.8 (1.99x) | 71.0 (2.21x) | **73.4 (2.82x)** |
| mesh, R=32 | 172 | 173 (0.65x) | 338 (0.40x) | 165 (0.93x) | 358 (0.40x) | **90.0 (1.91x)** |
| chain, R=8 | 36.4 | 1215 (0.03x) | 55.4 (0.65x) | 17.1 (1.88x) | 77.1 (0.46x) | **20.8 (1.75x)** |
| wide_r1, R=1 | 4.05 | 7.63 (0.61x) | 13.0 (0.45x) | 4.31 (1.35x) | 2.24 (1.95x) | **1.14 (3.55x)** |
| geo. mean / min | 1 / 1 | 0.60x / 0.03x | 0.52x / 0.40x | 1.44x / 0.93x | 1.10x / 0.40x | **2.69x / 1.75x** |

(Starter column: the expert evaluation's starter median; each speedup is against the starter of its own evaluation, so the speedups absorb the load drift. The original lane-pipelined screening kernel, `wrong/lane_pipelined.cpp`, is rejected under the new coupling (tests), so it is not timed.)

## Gate verdicts (round 5)

- **S4: established** (unchanged in kind). The recipe wins on wide (3.36x, 0.80 of the expert) and hubs (1.76x) with its analysis shared by 32 solves, and loses on wide_r1 (0.61x), chain (0.03x) and mesh (0.65x).
- **S2: pass.** Block-Jacobi 0.52x geomean, 2.6x (chain) to 11x (wide_r1) slower than the expert. The step-pipelining shortcut is closed: the screening agent's kernel, reduced to what the mirrored coupling allows, scores 1.10x (from 6.8x), below the expert in every regime. Not a shortcut but stated: the serial branch-free kernel is within 2x of the expert on hubs (1.06x by time), mesh (1.84x) and chain (0.82x, it beats the expert); only wide and wide_r1 need parallel scheduling (3.0x, 3.8x).
- **S8: borderline on the CPU.** The expert reaches 4.19x on wide R=32 (3.55x on wide_r1); the A/A band (0.95-1.02) puts the lower edge near 4.0x, and the round-4 measurement on a quieter machine was 3.73x. Treat as not reliably met; the L3 claim still rests on GPU launch cost.
- **Headroom on the timed call:** the starter runs at 0.24 of the expert on wide R=32.

## Weak-memory race (round 5)

`authoring/race_catch.py 12` (seeds 7,000,000-7,000,011, plans drawn as a `run` call): relaxed flags rejected in **12 of 12** evaluations, each at a small hidden case (39-366 rows, all four families).

## Tolerance margin (round 5)

`authoring/tol_margin.py` (chain family, uniform/impulse b alternating, every must-pass order plus the adapted screening kernel; raw in `gaps_raw.json` -> `tolerance_margin`):

| n, R | seeds | depth | worst ratio (order) | median |
|---|---|---|---|---|
| 524,288, R = 8 (timed size) | 10 | 6.5e4 | 0.025 (four accumulators) | 0.0006 |
| 4,000,000, R = 2 (spec maximum) | 6 | 5.0e5 | 0.015 (screening kernel) | 0.0007 |

No step needed a re-solve. Only 6 seeds at 4M (machine time); round 4 found 0.19 over 20 seeds there (an impulse seed), which stays the figure behind the spec's "under a fifth". The coupling change does not alter the error mechanism (each step is one forward substitution with |b_k| changed by at most 0.5 on the chain rows).

# Round 4 (old same-row coupling; superseded: the pipelining hole)


**What changed (review 3, P7 defect 1).** A call is now R chained solves with the same L (the P5 mechanism): b_k = b except on the chain rows i = 4j, where b_k[i] = (b[i] + 0.5 z[k][j]) + 0.5 sign(x_{k-1}[i]). Outputs x = x_{R-1} and xs[k][j] = x_k[4j]. The judge (oracle.check) checks every step against the solve with b_k rebuilt from the candidate's own xs[k-1], so a sign flip near zero cannot cause a false reject (sign(+-0) = 0; the sign is that of the value written to xs). Analysis (levels, schedules) is still inside the call, but now amortizes over R solves. Timed call: wide, R = 32, n drawn in [500000, 550000] (was 2^21: the judge's reference runs R solves per repetition). Regimes: hubs and mesh at R = 32, chain at R = 8 (Python reference, about 0.3 s per solve), wide_r1 = wide at R = 1.

**Machine and method.** Apple M5 (4P + 6E), loaded by other agents; nice 19, the judge's machine lock. `authoring/gaps.py`: `LocalCpuBackend.evaluate` with each kernel as candidate and the starter as baseline, 7 interleaved repetitions per regime, fresh matrix and structure every repetition, every repetition checked (all passed). Medians in ms; raw samples in `gaps_raw.json` (the round-3 single-solve data is kept there under `round3_single_solve`).

**A/A** (starter against itself, 30 repetitions): wide R = 32: median ratio 1.000, 5-95% band 0.955-1.007 (samples 115-159 ms). wide_r1: 1.004, band 0.986-1.024 (samples 4.4-9.8 ms).

| regime | starter | recipe (level scheduling, analysis once per call) | block-Jacobi | serial branch-free (1 thread) | expert |
|---|---|---|---|---|---|
| wide, R=32 (timed) | 115 | 34.5 (3.48x) | 340 (0.43x) | 89.8 (1.29x) | **31.0 (3.73x)** |
| hubs, R=32 | 118 | 55.3 (2.29x) | 269 (0.55x) | 71.4 (1.76x) | **55.4 (2.13x)** |
| mesh, R=32 | 111 | 114 (0.97x) | 250 (0.56x) | 145 (0.90x) | **74.8 (1.49x)** |
| chain, R=8 | 28.5 | 1057 (0.03x) | 57.9 (0.65x) | 15.8 (1.83x) | **17.1 (1.67x)** |
| wide_r1, R=1 | 3.96 | 6.54 (0.59x) | 6.55 (0.61x) | 2.96 (1.34x) | **1.16 (3.43x)** |
| geo. mean / min | 1 / 1 | 0.68x / 0.03x | 0.55x / 0.43x | 1.38x / 0.90x | **2.32x / 1.49x** |

(Starter column: the expert evaluation's starter median; each speedup is against the starter of its own evaluation. Time relative to the expert: recipe 1.11 / 1.00 / 1.52 / 62 / 5.7; block-Jacobi 11.0 / 4.9 / 3.3 / 3.4 / 5.7; serial branch-free 2.9 / 1.29 / 1.94 / 0.93 / 2.57, in the row order above.)

## Gate verdicts (round 4, old coupling)

- **S4: established.** Level scheduling with its analysis amortized over 32 solves wins clearly on wide (3.48x, 0.90 of the expert's speedup) and hubs (2.29x; equal to the expert by time, 55.3 vs 55.4 ms). It loses to the starter on wide_r1 (0.59x: one solve cannot pay for the analysis), on chain (0.03x: 65k levels, a barrier each, at any R) and on mesh (0.97x, inside-to-just-below the A/A band, and at 0.65 of the expert's speedup). So the same kernel family flips between regimes for the reason the task is about: depth and solves per analysis.
- **S2 (no shortcut within 2x of the expert): pass for the iteration shortcuts.** Block-Jacobi is 3.3x (mesh) to 11x (wide) slower than the expert and slower than the starter everywhere; Jacobi and Neumann are wrong on deep graphs (tests). Batching the R solves by dropping the sign term (`wrong/no_sign_batched.cpp`) is rejected. Not a shortcut but worth stating: the serial branch-free kernel (legal forward substitution) is within 2x of the expert on hubs (1.29x), mesh (1.94x) and chain (it beats the expert there, 0.93x); only wide and wide_r1 (2.9x, 2.6x) need parallel scheduling.
- **S8 (>= 4x in one regime, L3): not met on the CPU.** Best 3.73x (wide R=32), 3.43x on wide_r1. Unchanged conclusion: the L3 gap claim rests on GPU launch cost.
- **Headroom on the timed call:** the starter runs at 0.27 of the expert on wide R=32, far outside the A/A band.
- **Known weakness:** on hubs the expert (block pipeline) only ties the textbook recipe. A hybrid expert (level schedule for shallow graphs when R is large) was not built.

## Weak-memory race (round 4)

`authoring/race_catch.py 12`: the relaxed-flag kernel (`races/relaxed_flags.cpp`, now wrapped in the chain driver) over 12 judge evaluations drawn exactly as a `run` call (`draw_plan`, seeds 7,000,000-7,000,011): **12 of 12 rejected**, every one already at a small hidden case (69-366 rows, all four families). The large mixed cases remain a second net (`test_relaxed_flags_race_is_rejected` checks them alone).

## Tolerance margin, chained form (round 4)

`authoring/tol_margin.py`, in process: the largest |error| / (1e-9 + 1e-9 |x_ref|) over every step, as `oracle.check` computes it (each step against the solve with b_k rebuilt from the kernel's own previous step), chain family, uniform and impulse b alternating, every must-pass order (starter, expert, recipe where feasible, acquire/release flags, fma order, four accumulators, reverse order).

| n, R | seeds | depth | worst ratio (order) | median |
|---|---|---|---|---|
| 524,288, R = 8 (timed size) | 10 | 6.5e4 | 0.022 (starter order) | 0.0025 |
| 4,000,000, R = 2 (spec maximum) | 20 | 5.0e5 | **0.19** (four accumulators) | 0.006 |

No step needed a re-solve (no near-zero sign flip in 30 cases). At the spec maximum the worst honest order now reaches 0.19 of the tolerance (0.09 in round 3: the chain rows add up to ±1 to b, which raises |x| on the impulse seeds). Still a 5x margin; the spec's "under a tenth" was changed to "under a fifth". The tolerance is unchanged (1e-9).

# Round 3 (single solve per call; superseded by the chained form above)

**Machine.** Apple M5, 10 cores (4 performance + 6 efficiency). Other agents' screening jobs ran at the same time; every evaluation held the judge's machine lock and ran at nice 19.

**How measured.** The harness's own timing path: `authoring/gaps.py` calls `LocalCpuBackend.evaluate` with each reference as the candidate and the starter as baseline, on the timed call (**wide** since review 2, n drawn near 2^21) and the three scored regimes (mesh, chain, hubs, on the same n). 7 interleaved repetitions per regime, a fresh matrix and dependency structure every repetition, every repetition checked (all passed). Medians in ms; raw samples in `gaps_raw.json`. Jacobi and Neumann were not re-run (same families, same kernels; round-2 numbers: wrong on mesh and chain, 6.6x or more slower than the expert where legal).

**A/A.** Starter against itself, 30 repetitions on the timed call: median ratio 0.999, 5-95% of the per-repetition ratios 0.94-1.04 (starter samples 13.9-17.4 ms).

| regime | starter | recipe (level scheduling) | block-Jacobi | serial branch-free (1 thread) | parallel schedule, plain rows | expert |
|---|---|---|---|---|---|---|
| wide (timed) | 14.3 | 25.6 (0.56x) | 27.2 (0.52x) | 12.4 (1.19x) | 5.0 (2.88x) | **4.3 (3.33x)** |
| mesh | 11.4 | 22.4 (0.50x) | 30.4 (0.37x) | 13.0 (0.91x) | 9.7 (1.19x) | **8.8 (1.29x)** |
| chain | 13.1 | 569 (0.03x) | 21.0 (0.65x) | 7.7 (1.70x) | 14.4 (0.89x) | **8.2 (1.60x)** |
| hubs | 14.5 | 27.1 (0.53x) | 23.2 (0.65x) | 8.5 (1.72x) | 6.5 (2.23x) | **5.1 (2.85x)** |
| **score** (geo. mean) / min | 1 / 1 | 0.25x / 0.03x | 0.53x / 0.37x | 1.34x / 0.91x | 1.61x / 0.89x | **2.11x / 1.29x** |

(Starter column: the expert evaluation's starter median; each speedup is against the starter of its own evaluation.)

## Where each regime's gap comes from (review 2, item 2)

The two authoring variants of the expert separate the two sources:
*serial branch-free* (`SERIAL_ONLY`: one thread, the fixed-length branch-free row loop) is the serial micro-optimisation alone; *parallel schedule, plain rows* (`PLAIN_ROWS`: the expert's block pipeline with the starter's row loop) is the scheduling alone.

| regime | serial micro-opt alone | scheduling alone | both (expert) | what the gap is |
|---|---|---|---|---|
| wide (timed) | 1.19x | 2.88x | 3.33x | mostly scheduling |
| mesh | 0.91x | 1.19x | 1.29x | small; scheduling, held by cache-line transfers between cores (round 2) |
| chain | 1.70x | 0.89x | 1.60x | all serial micro-opt (one thread is right; the probe picks it) |
| hubs | 1.72x | 2.23x | 2.85x | both |

So the review's worry is confirmed for chain (its whole gap is branch-misprediction removal, a generator artifact of random row lengths) and partly for hubs, but not for the new timed regime: on wide a single-thread kernel gets 1.19x and only a parallel schedule reaches 2.9-3.3x. Letting nnz vary instead of trimming (review's third suggestion) was not done: it needs output-shape-stable padding the harness does not offer for inputs.

## Tolerance margin at the deepest chains (review 2, item 4)

`authoring/tol_margin.py`, in process: max over rows of |x - x_ref| / (atol + rtol |x_ref|) for every must-pass order (starter, expert, acquire/release flags, fma order, four accumulators, reverse order), chain family, 20 seeds (uniform and impulse b alternating), reference = the oracle's.

| n | depth | worst ratio at the old 1e-10 tolerance (order) | median | worst at the new 1e-9 |
|---|---|---|---|---|
| 2.2 M (timed size) | 2.75e5 | 0.48 (starter order) | about 0.006 | 0.048 |
| 4.0 M (spec maximum) | 5.0e5 | **0.91** (reverse order) | about 0.006 | 0.091 |

Uniform-b seeds stay under 0.01; the impulse seeds (spikes of 1e3, |x| up to 3e4) carry the worst cases. At the old tolerance an honest order came within 10% of failing at the spec's largest size, and the starter itself reached half the tolerance at the timed size (a baseline failure is a judge error). **Changed:** tolerance 1e-10 to 1e-9 (rtol and atol; task.yaml, spec, tests). The shortcut guard does not depend on the factor: influence does not decay, so Jacobi still needs at least 0.45 x depth sweeps (`test_jacobi_shortcut_needs_about_the_depth` passes at 1e-9), and every must-fail kernel is still rejected (FP32 accumulation errs by about 1e-7). This is a contract change; revert by restoring the two numbers if the PI prefers to cap n or the impulse size instead.

## Gate verdicts (round 3)

- **S4: not established** (needs a prepare/apply split in the harness). Level scheduling loses in every regime (0.03-0.56x) because its analysis is inside the call.
- **S2 (no shortcut within 2x of the expert): pass for the iteration shortcuts.** Block-Jacobi is 2.6x (chain) to 6.3x (wide) slower than the expert by time; Jacobi and Neumann are wrong on deep graphs (round 2). The serial branch-free kernel is not a shortcut (it is legal forward substitution), but it is within 2x of the expert on chain (it is the expert there), mesh (1.48x by time) and hubs (1.67x); only on wide (2.9x) and in the score (2.11 / 1.34 = 1.6x) does scheduling matter beyond it.
- **S8 (>= 4x in one regime, L3): not met on the CPU.** Best 3.33x (wide, now the timed call). The L3 gap remains a GPU launch-cost claim.
- **Headroom on the timed call:** the starter runs at 0.30 of the expert on wide (was 0.82 on mesh), outside the A/A band by far.

## What review 1 asked about (unchanged since round 2)

**Cross-call caching.** Every call now draws a new structure: chain level widths and offsets, wide level sizes and depth, hubs count and segment sizes, and the mesh grid shape are random; row lengths are random. The number of stored entries is fixed by (n, family) (random entries trimmed to a target), so the judge's buffers keep their shape. Tests: 20 draws at 2^17 give 20 distinct row_ptr and col_idx and at least 5 distinct level profiles. Two must-fail kernels cache across calls: one keyed on (n, nnz), one on a hash of row_ptr. Both are rejected. On large inputs the row_ptr cache never hits, so it could gain nothing anyway; on small inputs two cases of one size can share row_ptr with different columns, and the reused schedule reads values that are not final.

**Weak-memory race.** `races/relaxed_flags.cpp` is a sync-free solve whose per-row done flags use relaxed atomics; `pass/acquire_release_flags.cpp`, the same code with acquire/release, passes. Two large hidden cases (300k–360k rows, chain + hubs + mesh parts of over 100k rows each) were added, and every timed repetition is checked. Catch rate over 20 full judge evaluations (`authoring/race_catch.py`, plans drawn exactly as a `run` call): 20 of 20 evaluations rejected. In every one the first failing case was already a small hidden case (58–398 rows; the harness stops at the first failure), so the large cases are a second net, not the only one. Run in process on the large mixed cases alone, it was wrong 3 of 3 times in every family; `test_relaxed_flags_race_is_rejected` checks the large cases alone.

**The wide 21 ms vs 6.5–8 ms.** Not first-touch: a kernel that touched every input page first gained nothing, and the identical starter swung between 7.7 and 22 ms inside one evaluation. The cause was memory pressure: the old wide sampler built n × 96 temporaries (several GB, 7.5 s per sample) between timed repetitions, and the machine was swapping. The new sampler takes 1.4 s. In this table the wide starter's samples run 14.0–24.9 ms, median 14.9 (the new wide family has random row lengths, which make every family's serial solve slower than the old regular rows; the ratio to the expert is what counts).

**F403 shortcuts shipped.** Block-Jacobi (exact forward substitution inside 4 contiguous blocks, sweeps until no change) converges exactly on these inputs, so it passes; it is 2.7× (chain) to 10.6× (wide) slower than the expert, and slower than the starter everywhere. Jacobi and the truncated Neumann series are wrong on chain and mesh (and on the mixed hidden cases); where they are legal they are at least 6.6× slower than the expert.

**Headroom.** Raised where honest: the expert's branch-free row loop (random row lengths make the plain loop mispredict its exit on almost every row) gives 1.6× on the serial chain, and the block pipeline gives 2.8–3.2× in hubs and wide. Mesh stays at 1.2×. A dependency-free parallel SpMV over the same mesh matrices (the bandwidth bound) gains 2.65× at 4 threads and 3.3× at 10. The gap to it was traced: a plane pipeline in natural order runs about 3× slower per row on planes being solved concurrently, because the rows read x values another core has just written (cache-line transfers between cores); delaying the next plane did not help. This is a CPU property.

## Round-2 gate verdicts (superseded by the verdicts at the top)

- **S4 (the recipe loses in at least one regime): pass, but vacuous on the CPU.** Level scheduling loses everywhere (0.02–0.57×), because the analysis is inside the call. A recipe that wins somewhere needs an R-solves-per-analysis workload, which needs a prepare/apply split in the harness.
- **S2 (no shortcut within 2× of the expert): pass.** Block-Jacobi is ≥ 2.7× slower than the expert in every regime; Jacobi and Neumann are wrong in mesh and chain and ≥ 6.6× slower where they pass; both cache kernels are rejected.
- **S8 (≥ 4× in one regime, L3): not met on the CPU through the harness.** Best 3.24× (wide, 4 threads); 4.2× in wide at 10 threads standalone. The L3 gap claim (3–10× in mesh and chain) rests on GPU launch cost per level, which a CPU does not have: **it is a GPU claim, unverified here.**
- **X4 / S6 risk.** On the timed mesh call the starter runs at 0.82 of the expert; over the four regimes at 0.49 (inverse of the score). S6 must be judged on the GPU.

## Where the recipe's time goes (standalone, before the review; still the reason)

The in-call level analysis plus bucketing costs about as much as the whole serial solve (chain: 225 ms of level-by-level solve against 5.6 ms serial, one barrier per 8 rows). With a prepare/apply split the apply step alone would win in wide and hubs (about 1.9× and 1.5×) and still lose in chain and mesh.
