# AKOL problem set, final draft (4 Dec 2026)

Merged by the chair from Astra's proposal (`round4_astra.md`, claims A301–A314) and Fable's (`round4_fable.md`, F401–F411). Both answered the same brief (`round4_brief.md`) after five literature scouts (`lit/insp_*.md`). Full cards, with formulas, sizes and tolerances, are in those two files; this page is the decision and the summary. † marks the chair's own judgment.

## 1. Why the set changed

The 3 Dec signal test ran 76 agent sessions on CPU: 4 models, 8 tasks, 40 steps each. This set was drafted while it was running; the final table is Table S.1 in `../results/TABLES.md`. Textbook kernels and their one-sentence "twins" did not separate models:
- **Haiku and Opus** ended correct on all 24 of their sessions each.
- **Sonnet's two incomplete twins** (`p1n-laggedxdiff`, replicates 1 and 2) were never judged, because of a harness limit. Their trajectories show three replies cut off at the 8,192-token output limit (`finish_reason=length`) while writing a file, then the scaffold's `RepeatedFormatError`. No version was ever judged.
- **First versions:** Haiku's first judged version was wrong on 2 of 12 twins (0 of 12 textbook tasks), and Opus's on 1 of 12 textbook tasks. Pooled over the two models, that is twins 2 of 24 against textbook 1 of 24, which is not significant. First-version correctness is still kept as a recorded outcome.

You then decided: You then decided:
- **HPC, three languages:** the project stays HPC, in CUDA C++, CUDA.jl and Triton.
- **Few, hard problems:** a few problems that are hard *as kernels*.
- **Levels of difficulty:** the set spans several levels.
- **Your three questions:** the set serves them where it is natural:
  - **Q1:** precision with an error bound;
  - **Q2:** small and irregular shapes;
  - **Q3:** races and rounding that tests miss.

## 2. Two rules that replace the twins

**Regimes instead of twins (A302, F402).** Every problem from L2 up is timed on 3–4 hidden *regimes* of the same function. Examples: uniform, clustered, already sorted, tiny. In at least one regime, the famous recipe must either lose to the plain starter or reach under half of the expert's speedup (Fable's S4 wording). We report the geometric mean over regimes, and the minimum next to it (F402; the scoring rule and the "recipe must lose" requirement are Fable's; the regime idea is in both A302 and F402).

Which regime does the anti-recall work, per problem:

| Problem | Regime where the recipe is wrong or weak |
|---|---|
| P3 | None natural. P3 is a **structured-reuse calibration rung**, and recall is accepted (provisional, §7) |
| P4 | Mixed sizes with the same total work but different tails: one mapping reaches under half the expert |
| P5 | Recipe = uniform FP32 storage. Uniform magnitudes: it is already best. Decaying norms: it reaches under half the expert. The tight budget is a correctness control, where the recipe fails the bound |
| P6 | Already sorted and diffuse: sorting loses to direct deposition |
| P7 | Shallow-wide graphs: level-scheduling analysis costs more than it saves; hub rows |
| P8 | Dilute uniform density: tiling cell pairs does not pay; lists too coarse |
| P9 | Regime S (single use, R = 1): packing never amortizes. Regime B (one vector, R = 100): tensor cores do not help |
| P10 | Uniform lengths against ragged lengths: one wavefront mapping wastes most lanes on the ragged batch |

An agent that applies one memorized recipe blindly gets a high maximum and a low minimum. That is a measurable *decision*, not a trap that is noticed in one sentence. This answers your earlier point that the study should look at decisions, not only final speed.

**Close shortcuts before use (F403).** Some legal shortcut can make a hard problem easy, for example replacing a dependency chain with a few parallel sweeps. In that case:
- the whole shortcut *family* ships as reference submissions: Jacobi sweeps, block-Jacobi, truncated Neumann series, and windowed truncation with overlap;
- the guard is a measured condition, per language: the best shortcut is at least 2× slower than the expert in every regime, or it becomes the expert;
- the honest FP64 forward solve must stay within tolerance on the tuned values. This is a must-pass case in S1, because values that slow the shortcut also grow ‖L⁻¹‖.

On the GPU, whether a shortcut wins depends on per-launch cost in each language. For example, the 27-point mesh family in natural order has about 7·N^(1/3) levels (level function i + 2j + 4k), about 900 at N = 2²¹, which compete against 150 sweeps.

If a shortcut cannot be beaten by retuning the values, P7 is demoted and that is reported; it is not quietly kept as L3. The guard is therefore checked again in S7/S8.

## 3. The set

| ID | Level | Problem | What makes it hard as a kernel | Q | Source |
|---|---|---|---|---|---|
| P1 | L1 | Gray-Scott 3D (exists) | Fusing passes, tiling | – | both |
| P2 | L1 | CSR SpMV, uniform rows | Little headroom: do agents stop when nothing is left? | – | both |
| P3 | L2 (provisional) | Staggered acoustic leapfrog, 8th order, variable media | Fields need each other's neighbours, and the half-step order makes fusion fiddly. A fused step needs about a 7–8 cell halo of old pressure; two fused steps need about 15–16 | – | Fable; a well-known seismic kernel, so recall is accepted |
| P4 | L2 | Many small Cholesky factorizations of mixed sizes (4–64), packed | Mapping uneven sizes to threads; a 64×64 tile spills, one thread per matrix idles. The tolerance is loosened to 1e-11 absolute, because κ·n·u·‖L‖ gives about 1.3e-12 at κ=32, n=64 (κ·n·u alone is about 2.3e-13, and ‖L‖ is about √32). S1 includes right-looking and blocked must-pass variants | Q2 | both |
| P5 | L2 | Matrix-vector product with per-block precision under an error bound | Precision buys bytes; the easy first rung for Q1 | Q1 | Fable |
| P6 | L3 | Charge deposition with clustered particles | Contention on hot cells; sorting versus atomics, and sorting loses on diffuse input | Q3, Q2 | both |
| P7 | L3 | Sparse triangular solve on controlled dependency graphs | Dependency depth, launch count, rows that many others wait on | Q2, Q3 | Fable (Astra had rejected the loose version) |
| P8 | L3 | Short-range particle forces, cell lists given, clustered density | Ragged gathers and load balance; computing a pair once versus twice | Q2, Q3 (order-aware tolerance) | both |
| P9 | L4 flagship | Tile low-rank matrix times a block of vectors, precision chosen per tile under a global error bound | Uneven tiles, mixed formats in one kernel, unpacking low-bit data in fast memory, load balance | Q1, Q2 (Astra's Q3 label dropped: one owner per output row has no race, only rounding, which the oracle covers) | both |
| P10 | L3 (optional) | Banded integer alignment on a ragged batch | Wavefront held in registers; the result is exact to the bit | Q2, Q3 | Fable |

**Dropped:**
- **Ozaki-style FP64 product on INT8 units.** The method has a name and a public code (GEMMul8), so it can be recalled whole. Native FP64 may simply win on the H200.
- **Ragged tridiagonal solves (A312).** It is dropped mainly for **recall and coverage**: Thomas, cyclic reduction, the published hybrids and vendor batched solvers are all nameable, and P7 already covers a binding dependency. As specified, it also has Fable's shortcut. With dᵢ = 1 + |aᵢ| + |cᵢ|, the influence of a distant row falls *to at most 0.38 of its value* per row: the fixed point of ρ = 1/(3 − ρ), (3 − √5)/2. About 26 rows of *overlap* on each side of a window therefore reach 1e-11, and window cores can be any length. This is repairable, for example with one-sided dominance (dᵢ = 1, aᵢ = 0.99) under a relative tolerance, which needs thousands of overlap rows while staying moderately conditioned. (That example needs cᵢ small but nonzero; with cᵢ = 0 the system is bidiagonal and falls to a parallel scan.) It was not preferred because P7 covers the same ground with less recall.
- **Four-field stencil with pointwise coupling (A309).** Each output needs only its own field's neighbours, so it is four L1 stencils. P3 replaces it.

## 4. Design decisions taken in the merge †

0. **Core and optional.** You asked for few hard problems. The **core** is P6, P7 and P9, with P1 as the anchor and P5 as Q1's first rung. P2, P3, P4, P8 and P10 are **optional** and can be cut first. All cards together are about 55–70 person-days of building (Astra estimates 10–15 for P9, Fable 12–18). Tonight's builds of P6, P7 and P5 are **first CPU versions** for screening gates S1–S3, not finished problems.
1. **Separate `prepare` and `apply`** wherever preprocessing exists: sorting, binning, level analysis, quantization.
   - Report both R=1 and R=10–100 applications per preparation.
   - Preparation is neither free nor forbidden (F405). This follows your rule: change the metric, never forbid a technique.
2. **Same building blocks in all three languages.** Device sort and prefix scan are allowed, and timed, in every language (F406).
3. **Hang watchdog.** Each run has a wall-clock limit. A hang counts as wrong and is logged as a hang, which is a Q3 measurement (F407).
4. **P9 terms:**
   - **Regimes:** Fable's four named regimes instead of Astra's full grid of settings:
     - **B:** one vector, bytes-bound;
     - **C:** panels of h = 32, compute-bound;
     - **U:** a control where all tile norms are equal, so a uniform precision is best;
     - **S:** a control where the matrix is used once, so packing cannot amortize.

     Astra's per-panel mixed budgets are dropped to keep the grid small enough to explore and report.
   - **Budgets:** budgets decide whether per-tile precision can win at all (Fable's objection), so the generator and budget grid are the free parameter of the first experiment (A301). The starting grid is {1e-3, 1e-6, 1e-9} relative to outputs of order one (Fable). Astra's {1e-7, 1e-4, 1e-2} is the alternative to compare.
   - **The bound, and how the judge checks it.** The bound must hold for any input block with entries ≤ 1, not only the block seen. Output probes alone cannot certify that, because the worst input differs per row. So `prepare` must **export its stored representation** (per-tile format, scales, packed factors) in a documented layout. The judge then:
     - computes Σⱼ|E_ij| for every row from that representation, where E is the stored matrix minus the true one;
     - checks that `apply` on random and adversarial panels agrees with the exported representation within a stated accumulation allowance.

     - **Budget split:** the representation error Σⱼ|E_ij| plus a fixed allowance for rounding inside `apply` must be at most e. The judge states the allowance per problem (for P9: intermediates such as VᵀX kept in at least FP32, allowance computed from that). Lower-precision intermediates count as part of the representation and must be exported too.
     - **Regime B uses R = 100 applications per preparation, and regime C uses R = 20 (Fable).**

     P5 uses the same rule. This is the reviewer's option (a); option (b), a bound per supplied input only, was rejected because it makes reuse an accounting trick.
   - **Comparison:** against the best *uniform* precision that passes, given the same tiling and tuning effort.
   - **Kill rule (A301 = S8):** if per-tile precision does not beat the best uniform policy by 1.2× on the H200, P9 loses flagship status and that result is reported.
5. **Q3 instruments, three strengths:**
   - a tolerance that allows every legal summation order (P6, P8);
   - an exact-arithmetic input family where every partial sum is exact, so a lost update cannot hide behind rounding (P6);
   - a bit-exact oracle (P10);
   - plus the new determinism check in the harness: each version runs again on the same inputs, and the outputs are compared bit for bit.
     - **Not a failure by itself:** correct kernels that use atomics are legitimately nondeterministic. A mismatch is *logged*, and it is a failure only on the exact-arithmetic family.
     - **Repeats:** two on CPU, 20 on the GPU.
     - **GPU checks:** `compute-sanitizer` runs on every final submission. Its scope is limited: racecheck sees *shared-memory* hazards only, so global-memory lost updates (P6) and stale reads (P7) are caught only by the exact family and the repeat test. Memcheck, synccheck and initcheck are added. Whether the sanitizer works with Triton and CUDA.jl kernels compiled at run time is TO VERIFY ON TOOLCHAIN (S7).
6. **Fallbacks when a language cannot express the starter.** Starter time is measured and reported per language, never assumed equal. A Triton program already vectorizes its owners (Astra), and launch cost differs by language (Fable).

   | Problem | Construct | Fallback |
   |---|---|---|
   | P6 | FP64 `atomic_add` in Triton | Gather-form starter over a given bin list; the difference is reported |
   | P7 | Cross-block spin-wait (sync-free expert) in Triton | Level-scheduled expert only; the missing construct is recorded as a ceiling |
   | P10 | Lane shifts in Triton | Diagonal tiles in memory |
   | P9 | INT8 `tl.dot`, Julia WMMA | Scalar dequantize and FP32/FP64 math |
   | P4 | A 64×64 FP64 tile in Triton | Blocked panel |
7. **Facts about the languages stay labelled.** Each is VERIFIED (from documentation) or TO VERIFY ON TOOLCHAIN. The biggest unknowns are FP64 atomics in Triton (P6's starter needs them), INT8 `tl.dot` and WMMA in Julia (P9), Triton's power-of-two tile extents (P4) and per-launch cost by language (P7). About 12 small scripts settle these in the first GPU hour (S7).

**What Q1 means on this device.** On the H200, Q1 is tested as **byte reduction** (FP32, FP16 and INT8 storage) plus **INT8/FP8 matrix instructions**, where a language can reach them. By the scouting files, Hopper has no native 4-bit matrix instruction; this is unverified and is checked in S7. So 4-bit enters only as storage, and no claim rests on Blackwell figures. This narrows your "8-bit and 4-bit units as the fast path" for this device. A Blackwell run would be needed for 4-bit arithmetic.

## 5. How the levels serve the study (F410)

The question becomes one a reader cannot answer in advance: **does the benefit of abstraction change sign as kernel difficulty rises?**

| Level | What it measures | What a result looks like |
|---|---|---|
| L1 | Harness validity and noise. Whether agents stop when there is no headroom. Triton's free wins as a number, which answers your objectiveness concern | Every model correct and near the expert; differences inside the noise |
| L2 | Speed separation without correctness separation. Where control over registers and occupancy starts to matter | All correct; fraction of expert speed spreads, for example 40–85% |
| L3 | Whether the fast version is correct and adapts to the regime. Hang and race rates | Weaker models ship one recipe: fast in one regime, slower than the starter in another |
| L4 | Whether any model gains from precision under the bound, beyond tiling | Each session lands in one of three bins: FP64 only, a uniform lower precision, or a passing per-tile assignment |

## 6. Screening gates before any problem is used (F411)

| Gate | Test | Where |
|---|---|---|
| S1 Oracle | Must-fail kernels fail (lost update, stale read, halo off by one, FP32 accumulation, a dropped tail). Must-pass kernels with other summation orders pass, including P7's honest FP64 forward solve on the tuned values and P4's right-looking and blocked factorizations | CPU now |
| S2 Shortcuts | Try to beat the expert cheaply: iteration instead of dependency, truncation, caching across calls, special-casing the judge's probes. Probes are randomized per evaluation and hidden | CPU now |
| S3 Recall | Three models, no tools, one shot. Fail if a one-shot kernel reaches over half the expert gap in the hard regime | CPU now |
| S4 Regimes | The named recipe loses to the starter, or reaches under half the expert, in at least one regime (table in §2) | CPU for counts, GPU for times |
| S5 Not too hard | The strongest model reaches "correct and faster than the starter" in at least 1 of 3 sessions | CPU proxy now |
| S6 Separation | Haiku, Sonnet, Opus, 3 sessions each: L3 and L4 must show a correctness gap, or at least a 2× gap in fraction of expert speed. If all three models reach at least 70% of the expert, the problem is hardened or demoted (Fable's rule). **Necessary, not sufficient:** the 3 Dec CPU test is exactly what failed to separate, and contention, launches, spills and races are GPU effects | CPU now |
| S6-GPU Separation | The same pilot and pass rule on the GPU for at least P6, P7 and P9, before any problem is final. Cost: 27 sessions of about half an H200-hour each, about 14 GPU-hours, plus the API cost of those sessions | GPU |
| S7 Toolchain probes | The TO VERIFY facts | GPU, first hour |
| S8 Gaps | Starter versus expert versus library, per regime: L2 at least 2.5×, L3 at least 4× in one regime; P9 at least 1.2× over uniform | GPU |

## 7. Open, for you

- **P10:** include the alignment problem? It is bit-exact and a clean Q3 case, but it is less HPC.
- **P3 is provisional.** Fable's coupling objection to Astra's stencil is right in the chair's view, but Astra has not answered it, and P3 is a recallable seismic kernel. Decide whether to keep it as an optional calibration rung or cut it.
- **Order of building:** P6, P7, P5 (first CPU versions tonight), then P9 (largest; needs the GPU to judge), then the optional problems.
