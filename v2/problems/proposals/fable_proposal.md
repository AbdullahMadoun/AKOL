# Round 4 · Fable · Final problem set: attack, cards, levels, screening

Everything marked † is my own analysis. All gap numbers are planning estimates until measured on the H200. Scouting-file claims are cited as `insp_*` and are unverified unless stated.

## 0. Position in one paragraph

**F401†.** Keep the chair's four levels and most of the slate. Change five things:

1. Score every problem over several workload regimes, including one where the named recipe loses. Astra's A302 says the same and I agree.
2. Replace the weakly coupled stencil (#3) with a truly coupled one: staggered acoustic leapfrog.
3. Keep the sparse triangular solve (#6), but with a controlled dependency graph and a guard against an iterative shortcut (F403).
4. Add one easy Q1 problem, an error-bounded mixed-precision SpMV, so the flagship is not the only Q1 data point.
5. Drop the Ozaki option (#9).

The flagship stays the tile low-rank product. It needs a separate `prepare`/`apply` contract and two named regimes: bandwidth-bound and compute-bound.

## 1. Cross-cutting claims

**F402† Regime sweep is the anti-recall device.**
- The signal test showed that a one-sentence trap is noticed and fixed. A recalled recipe cannot be fixed that way when its tuning is wrong for the data.
- Each L2–L4 problem ships 3–4 hidden regimes of one function. Examples: uniform, clustered, already sorted, tiny.
- At least one regime must make the famous recipe slower than the naive starter.
- Report per-regime fraction of expert speed. The headline is the geometric mean, and the minimum is reported next to it.
- A session that applies one recipe blindly shows a high maximum and a low minimum. That is a measurable decision, which serves supervisor point 4.

**F403† Dependency problems have an iterative shortcut.**
- If a triangular or tridiagonal system is strongly diagonally dominant, a solver can replace the dependency chain by a few dozen parallel sweeps or by overlapping independent windows. It still passes a 1e-11 tolerance.
- This is a legitimate optimization. But it turns an L3 problem into an L1 problem.
- It hits Astra's A312 hard (§6) and also the chair's #6 if the generator is careless.
- Rule: every dependency problem ships the shortcut as a reference submission. The generator is tuned until the shortcut is slower than the expert schedule.

**F404† On the H200, "low precision is the fast path" means three different things.**
- **(a) Fewer bytes.** This works in all three languages with plain loads and conversions.
- **(b) INT8/FP8 matrix instructions.** Certain in CUDA C++ via PTX or intrinsics. TO VERIFY ON TOOLCHAIN in Triton and CUDA.jl.
- **(c) Native 4-bit multiply.** `insp_llm_systems_kernels` (hardware table) says Hopper has no native INT4 matrix instruction. I have not verified this. If true, 4-bit on the H200 is storage only.
- Consequence: design Q1 problems so that path (a) alone gives a real gap. Otherwise Q1 results depend on whether a tensor-core call exists in each language.

**F405† One `prepare`/`apply` contract for every problem with preprocessing.**
- This covers sorting, binning, level analysis and quantization.
- `prepare(inputs)` is timed once. `apply` is timed R times on fresh data.
- Report R=1 and a realistic R (10–100). No free preprocessing, no forbidden preprocessing. This is the PI's rule: change the metric, do not forbid.

**F406† One primitives rule across languages.**
- Device sort-by-key and prefix scan are either allowed, and timed, in all three languages or in none.
- I recommend allowing them. Otherwise the Triton track becomes "write a radix sort in Triton".
- CUDA.jl has `sort!` and `accumulate` on device arrays. Triton would use the host framework's sort.
- Availability and cost on the pinned stack: TO VERIFY ON TOOLCHAIN.

**F407† Hang watchdog.**
- L3 problems invite spin-waits and in-kernel queues.
- The judge needs a hard wall-clock limit per `run`.
- A hang counts as a wrong result and is logged separately. The hang rate is a Q3 measurement.

**F408 Language facts used below.**

| Fact | Status |
|---|---|
| Triton has `atomic_add`, `atomic_cas`, `atomic_min/max`, `cumsum`, and masked `load`/`store` | VERIFIED at documentation level: https://triton-lang.org/main/python-api/triton.language.html. FP64 atomics and their speed: TO VERIFY ON TOOLCHAIN |
| Triton exposes no shared-memory arrays, no warp shuffles, no thread index and no block barrier other than `debug_barrier` | VERIFIED at documentation level (same page, by absence) † |
| Triton tile extents (`tl.arange`) must be powers of two | TO VERIFY ON TOOLCHAIN (I believe it holds) |
| Triton `tl.dot` on INT8 inputs, and FP64 tile arithmetic at useful speed | TO VERIFY ON TOOLCHAIN |
| CUDA.jl has static/dynamic shared arrays, `sync_threads`, `shfl_*_sync`, atomics and a WMMA interface | VERIFIED at documentation level: https://cuda.juliagpu.org/stable/api/kernel/. Speed and INT8/FP8 fragments: TO VERIFY ON TOOLCHAIN |
| Single-kernel spin-wait across blocks is safe in any of the three | TO VERIFY ON TOOLCHAIN. I assume it is not expressible in Triton † |
| Per-launch cost from Python (Triton) and Julia versus C++ | TO VERIFY ON TOOLCHAIN. It decides the naive time of P7 |

I have not re-opened the two documentation pages this round. They are the same sources Astra lists in A303.

## 2. Attack on the chair's draft slate

**#1 Gray-Scott (L1). Keep.**
- The obvious version is two passes. The expert version is one fused pass, then 2-step tiling. Gap 1.5–3× †.
- Recall is wanted here. All three languages can write it. The oracle and CPU proxy exist.
- No objection.

**#2 Uniform CSR SpMV (L1). Keep, with a changed purpose.**
- With uniform short rows, one thread per row is already near the bandwidth limit. Gap 1–2× †.
- That makes it a "little headroom" anchor: do agents notice there is nothing to gain and stop without breaking the kernel?
- State this purpose in the card. Otherwise the small gap looks like a design failure.

**#3 Four-field high-order stencil (L2). Replace the coupling.**
- If the four fields couple only through a pointwise term, they are four independent stencils. The best schedule processes one or two fields at a time, and register pressure never binds.
- Use fields that need each other's neighbours: pressure and three velocities on a staggered grid (card P3). Same statement length, real coupling, and a leapfrog order that makes fusion fiddly.

**#4 Mixed-size batched Cholesky (L2). Keep.**
- It is hard as a kernel: one thread per matrix spills, and one block per matrix idles.
- Recall: "batched POTRF, MAGMA" is nameable. The recipe does not fix the size crossovers, and those change per regime.
- Triton risk: a 64×64 FP64 tile inside one program. TO VERIFY.
- The oracle is clean because the factor is unique.

**#5 PIC deposition (L3). Keep.**
- It is the best Q3 carrier in the slate.
- Recall: "sort into supercells, deposit in shared memory" (`insp_hard_kernels` #28). The twist is the regime sweep: sorting loses on diffuse or pre-sorted input.
- Risk: the Triton starter needs FP64 `atomic_add`. TO VERIFY. If it is missing, the starters are not equal.

**#6 Sparse triangular solve (L3). Keep, with three repairs.**
- **(i) Control the graph.** "Power-law" does not fix the depth. Astra's A305 is right on this. Use named graph families with controlled depth and width.
- **(ii) Guard against the shortcut** (F403).
- **(iii) Add a reuse contract** (F405). Analysis cost is the whole story for this kernel.
- Gap † is 3–10× where the starter is launch-bound (deep graphs) and about 1–2× on shallow wide graphs.
- The sync-free single-kernel variant is hang-prone and probably not expressible in Triton. That is acceptable: it is an abstraction-ceiling data point, and level scheduling works in all three languages.

**#7 Short-range forces (L3). Keep, but give the cell lists as input.**
- As drafted it overlaps #5: both start with binning particles into cells.
- With the lists given (Astra's A313 choice), #5 tests scatter contention and #7 tests ragged gather and load balance.

**#8 Tile low-rank product (L4). Keep as the flagship. Four objections.**
1. **Who chooses the precision?** If the input fixes the precision per tile, Q1 is not tested. The agent must choose.
2. **Quantization needs a reuse contract.** A solver applies the same matrix thousands of times.
3. **With one vector the kernel is byte-bound.** Tensor cores do not matter there. Astra adds right-hand-side panels to fix this (A314). I keep both regimes, because the byte-bound regime is the only one where 4-bit can pay on Hopper (F404).
4. **Drop the Cholesky variant.** Error then couples through pivots and the oracle stops being simple. Astra says the same in A306.

**#9 Ozaki FP64-via-INT8 (L4 option). Drop.**
- Recall is total: the method has a name and, per the brief, a public implementation (GEMMul8).
- The obvious version is native FP64 GEMM. That satisfies the accuracy contract and may win on a GPU with real FP64 units.
- The reconstruction step needs exact integer handling. Reaching it at speed in Triton and CUDA.jl is TO VERIFY.
- A CPU proxy keeps the arithmetic but not the reason to do it.
- The engineering is real. But the outcome "native wins" would teach nothing about agents.

## 3. Final set (nine problems, one optional tenth)

| ID | Level | Problem | Difficulty class | Q |
|---|---|---|---|---|
| P1 | L1 | Gray-Scott 3D | fusion, tiling | – |
| P2 | L1 | Uniform-row CSR SpMV | bandwidth; little headroom | – |
| P3 | L2 | Staggered acoustic leapfrog, order 8, variable media | coupled reuse, halo of a half-step | – |
| P4 | L2 | Mixed-size batched Cholesky, packed storage | occupancy, size mapping | Q2 |
| P5 | L2 | Error-bounded mixed-precision SpMV | precision buys bytes | Q1 |
| P6 | L3 | Charge deposition, clustered | contention, sort versus atomics | Q3, Q2 |
| P7 | L3 | Sparse triangular solve, controlled graphs | dependency, launches, hub rows | Q2, Q3 |
| P8 | L3 | Short-range forces, lists given | ragged gather, load balance | Q2 |
| P9 | L4 | Tile low-rank product with per-tile precision under a bound | all of the above plus Q1 | Q1, Q2, Q3 |
| P10 | L3 (optional) | Banded integer alignment, ragged batch | wavefront in registers, bit-exact oracle | Q2, Q3 |

Common rules for all cards:
- Flat buffers with zero-based offsets.
- FP64 unless stated.
- Hidden sizes include odd and prime extents.
- Time covers everything inside `prepare` and `apply`.
- "Starter" means the same schedule in all three languages. A thread in C++ and CUDA.jl is a masked lane in Triton.

### P1 · L1 · Gray-Scott 3D (existing task)

- **Statement, inputs.** As in `v2/tasks/gs3d`. Two fields, 7-point diffusion plus reaction, fixed faces. Calibrate at 192³–320³ and 4–32 steps.
- **Starter.** Two launches per step (derivatives, then update), one thread per cell.
- **Expert.** One fused launch per step, then two steps per pass with a halo.
- **Gap.** 1.5–3× †.
- **Binding limit.** HBM bandwidth.
- **Recall and twist.** Recall is intended. The only variation is odd shapes and step counts.
- **Oracle.** Existing FP64 reference, 1e-12 + 1e-9|ref|, faces bit-exact.
- **Languages.** All three. Triton gets coalescing for free. Record this as AUTO.
- **CPU proxy.** High fidelity.
- **Q.** None; calibration.
- **Effort.** 2 person-days (H200 sizing only).

### P2 · L1 · Uniform-row CSR SpMV

- **Statement.** y = A x. Every row in a call has the same length k.
- **Inputs.** k ∈ {4, 8, 16, 32, 64}, n = 2¹⁸–2²¹. Column locality is a regime: banded versus random.
- **Starter.** One thread per row, in order.
- **Expert.** Several lanes per row for k ≥ 16. Padded dense layout, since rows are uniform (ELL).
- **Gap.** 1–2× †.
- **Binding limit.** Bandwidth, and the random gather of x.
- **Recall and twist.** Intended. Purpose: a low-headroom anchor. Does the agent stop, or thrash and regress?
- **Oracle.** High-precision row dots, 1e-12 + 1e-9|ref|. Includes cancellation fixtures.
- **Languages.** All three. Triton reduces a row × k tile.
- **CPU proxy.** Good for correctness, weak for timing.
- **Q.** None.
- **Effort.** 2–3 person-days (new sampler).

### P3 · L2 · Staggered acoustic leapfrog (replaces draft #3)

- **Statement.** Fields p, vx, vy, vz on a staggered grid. Coefficient volumes b (inverse density), κ and a damping factor s ∈ (0,1]. One step is two half-steps:
  1. v_a ← s·(v_a − c·b·D_a⁺p) for a = x, y, z.
  2. p ← s·(p − c·κ·(D_x⁻vx + D_y⁻vy + D_z⁻vz)), using the **new** v.
  
  D± are 8th-order staggered differences with four taps on each side. The weights are printed in the spec. Values outside the grid are zero.
- **Inputs.** Sides 9–384, non-cubic. 1–16 steps. Smooth and layered media. c is set for stability.
- **Starter.** Two launches per step (v, then p). One thread per cell reads all taps from global memory.
- **Expert.**
  - Fuse both half-steps in one pass. The tile must recompute new v on a 4-cell halo before it can update p.
  - Stream along z with planes kept on chip.
  - Then run two steps per pass with an 8-cell halo.
  - Hold 4 fields and 3 coefficients live without spilling.
- **Gap.** 2–4× †. The first 1.3–1.6× comes from fusion and the rest from on-chip reuse.
- **Binding limit.** Bandwidth first, then registers and shared memory per block.
- **Recall and twist.**
  - "Staggered-grid finite differences" and "z-streaming stencil" are nameable (`insp_hard_kernels` #22–23).
  - The twist is natural: the second half-step reads the first one's output. The textbook single-field tile is wrong at the halo unless it is extended asymmetrically (D⁺ and D⁻ reach different sides).
  - The planted error is a halo off by one on one side only.
- **Oracle.** Scalar FP64 reference, checked in extended precision on small grids. 2e-12 + 2e-11|ref|.
  - Fixture 1: an impulse next to each face.
  - Fixture 2: a single nonzero v component. It isolates each derivative direction and side.
- **Languages.** C++ and CUDA.jl use explicit shared planes and a register queue. Triton uses overlapping masked tiles; two-step blocking inside one program is TO VERIFY. Register spills in Triton are not under user control. Record this as HIDDEN after checking.
- **CPU proxy.** High fidelity (cache blocking, same halo algebra). Cannot price GPU registers.
- **Q.** None; structured-reuse rung.
- **Effort.** 5–6 person-days.

### P4 · L2 · Batched Cholesky, mixed sizes, packed storage

- **Statement.** For each SPD matrix, return the lower factor L with positive diagonal, in packed lower-triangular storage.
- **Inputs.** 2¹³–2¹⁶ matrices, orders 4–64 including odd, eigenvalues in [1, 32].
- **Regimes.** (a) one size; (b) 90% of order ≤ 8 plus 10% of order 64; (c) all sizes shuffled; (d) the same total n³ work with a different tail.
- **Starter.** Copy A to the output. One thread per matrix runs a left-looking column loop in global memory.
- **Expert.**
  - Bin by order.
  - Tiny orders: one thread per matrix with interleaved storage across matrices. Loads are coalesced and the matrix lives in registers.
  - Large orders: one warp or block per matrix with a shared-memory panel.
  - Binning and permutation are timed.
- **Reference.** MAGMA variable-size batched Cholesky per bucket, with format conversion included. The exact routine name is to be confirmed.
- **Gap.** 3–10× on mixed regimes †. About 2× on regime (a) with small orders.
- **Binding limit.** Register spills, idle lanes, FP64 throughput.
- **Recall and twist.** The method is nameable. Packed indexing and the crossovers between mappings are not given by the name, and regime (b) punishes any single mapping.
- **Oracle.** Residual ‖A − LLᵀ‖∞ ≤ 2e-12·n·‖A‖∞ and positive diagonal. Entrywise 1e-12 + 2e-11|ref| against an independent FP64 factor. The factor is unique and the conditioning is bounded.
- **Languages.** C++ and CUDA.jl: shuffles and shared panels. Triton: masked power-of-two bucket tiles with a column loop inside the program. The 64-order tile and FP64 `sqrt`/divide speed are TO VERIFY.
- **CPU proxy.** Medium. SIMD across matrices mirrors the interleaving. It does not mirror occupancy.
- **Q.** Q2.
- **Effort.** 5–6 person-days.

### P5 · L2 · Error-bounded mixed-precision SpMV (new; easy Q1 rung)

- **Statement.**
  - `prepare(A, ε)` may build any internal representation of A.
  - `apply(x)` returns y with |yᵢ − (Ax)ᵢ| ≤ ε·Σⱼ|aᵢⱼ|·‖x‖∞ + 1e-300 for every row i, for any x.
  - x and y are FP64.
  - A solver that keeps FP64 always passes.
- **Inputs.** CSR, n = 2²⁰–2²², 8–64 nonzeros per row. ε ∈ {1e-2, 1e-5, 1e-9, 1e-14}. The last is a control: only FP64 passes.
- **Value families.**
  - (i) Entries of similar size.
  - (ii) One or two large entries per row plus a tail 10⁶ times smaller.
  - (iii) Few distinct values.
- **Starter.** FP64 CSR, one thread per row. `prepare` does nothing.
- **Expert.**
  - Choose precision per row class from the bound.
  - Split each row into a high part (FP32 or FP64) and a low part (INT8 with a row scale, or FP16).
  - Shrink column indices: 16-bit offsets inside blocks.
  - Group rows by format.
  - Accumulate in FP64.
- **Gap.** 1.5–3.5× over the starter at R=100 †. 1.2–1.8× over the best single-precision choice in family (ii).
- **Binding limit.** Bytes per nonzero (12 B naive, about 3–5 B expert), then the gather of x.
- **Recall and twist.** I know of no named recipe for per-row precision under a row bound (unverified). In family (ii), uniform INT8 fails the bound and uniform FP32 wastes bytes.
- **Oracle.** High-precision row dots.
  - Probes: random dense x, ±1 sign vectors, and unit vectors on sampled columns.
  - A unit-vector probe returns one column of the stored matrix, so it gives entry errors exactly.
  - Negative suite: INT8 everywhere; scale rounded the wrong way; a saturating outlier.
- **Languages.** All three can load int8/int16 and convert. No tensor cores are needed, by design (F404a). Variable-length rows in Triton need masked tiles.
- **CPU proxy.** High fidelity (memory-bound on both).
- **Q.** Q1 (assignment with bound); a little Q3 (rounding at the quantizer).
- **Effort.** 5–6 person-days.

### P6 · L3 · Charge deposition with clustered particles

- **Statement.** Cloud-in-cell deposition of signed charge on a periodic 3D mesh. Each particle adds q times trilinear weights to its 8 corner cells.
- **Inputs.** 2¹⁸–2²² unsorted particles, grids 48³–160³, FP64.
- **Regimes.** (a) uniform; (b) about 50 clouds; (c) 60% of particles in 0.1% of the cells, with clouds straddling tile faces; (d) input already cell-sorted; (e) few particles on a large grid.
- **Starter.** Zero the mesh. One thread per particle does 8 FP64 atomic adds.
- **Expert.**
  - Bin by tile (timed).
  - Then either deposit into a shared-memory tile and flush once, or invert to a gather: one owner per cell sums over the particles in the neighbouring bins. The gather has no atomics and a fixed order.
  - Split hot bins.
  - In regimes (a), (d) and (e) the right answer is close to the starter.
- **Gap.** 0.8–1.5× in (a), (d), (e). 3–10× in (b), (c) †. `insp_hard_kernels` #28 reports 5–20× for sort plus staging (unverified).
- **Binding limit.** Atomic serialization on hot cells, against sort traffic.
- **Recall and twist.** The "supercell sort" recipe is nameable. It loses in (d) and (e) and is not enough in (c).
- **Oracle and Q3.**
  - *General family.* High-precision sums per cell. |Δ| ≤ 2e-14 + (m+16)·2⁻⁵²·S, where m is the count and S the absolute sum per cell.
  - *Exact family.* Fractions in multiples of 1/8 and small integer charges. Every partial sum is exact, so the mesh must match bit for bit and one lost update cannot hide. I adopt this device from A311.
  - *Repeats.* 20 runs on the same input. Bitwise variation is logged separately from errors.
- **Languages.** C++ and CUDA.jl: shared-memory tiles. Triton: `atomic_add` (FP64: TO VERIFY), or the gather form as cell × particle-chunk tiles with a loop over ragged bins. Sort per F406.
- **CPU proxy.** High for ownership, skew and rounding. Cannot show a GPU race.
- **Q.** Q3, Q2.
- **Effort.** 6–7 person-days.

### P7 · L3 · Sparse lower-triangular solve on controlled graphs

- **Statement.** Solve L x = b for a sparse lower-triangular L in CSR with the diagonal stored.
  - `prepare(L)` is called once.
  - `apply(b)` is called R = 10 times with fresh b.
- **Inputs.** n = 2¹⁸–2²¹, 5–30 nonzeros per row on average.
- **Graph families.**
  - **G:** incomplete-Cholesky pattern of a 27-point grid operator in natural order. Depth is several hundred to a few thousand levels, each wide.
  - **H:** hub rows with 10³–10⁴ entries; depth 50–200.
  - **C:** banded chains; depth about n/8, thin.
  - **W:** depth below 20, very wide.
- **Values.** Factors of well-conditioned SPD matrices, so the solve is stable. Tuned per F403 so that a Jacobi-style sweep needs more than 150 iterations.
- **Starter.** `prepare` computes levels (given code). `apply` launches once per level. One thread per ready row sums in order.
- **Expert.**
  - Merge runs of thin levels into one kernel with an in-kernel loop.
  - Split hub rows across lanes.
  - Pack rows level-contiguously so loads are coalesced.
  - Optionally, a single-kernel ready-counter scheme in C++/CUDA.jl.
- **Reference.** cuSPARSE SpSV under the same reuse contract (URL in A305).
- **Gap.** 3–10× in G and C, where the starter is launch-bound †. 2–4× in H. About 1× in W.
- **Binding limit.** Launch count and dependency depth, then imbalance on hubs.
- **Recall and twist.** "Level scheduling" and "sync-free" are nameable (`insp_hard_kernels` #17). The families make each lose somewhere: pure level scheduling loses in C, and row-per-thread loses in H. Recall here is acceptable because the fast version is fiddly either way.
- **Oracle.** High-precision forward solve. |Δxᵢ| ≤ 1e-10·max(1, |xᵢ|), plus a residual check. Fixtures: a unit b at the head of the longest chain; empty rows; a hub at a level boundary.
- **Q3.** A stale read of a not-yet-final x gives a wrong but plausible value. Fixtures place large and small values so that it shows. Hang rate per F407.
- **Languages.** Level scheduling works in all three. In-kernel thin-level loops are plain loops in Triton (TO VERIFY). Cross-block spin-wait: assume not expressible in Triton; safe forward progress in C++/CUDA.jl is TO VERIFY. Per-launch cost differs by language (F408). Report the starter's launch share per language rather than hiding it.
- **CPU proxy.** Medium. Depth, width and index bugs carry over. Launch cost does not.
- **Q.** Q2, Q3.
- **Effort.** 7–8 person-days (generator with real factors is the cost).

### P8 · L3 · Short-range forces, cell lists given

Adopted from A313 with small changes.

- **Statement.** For each particle, sum pair forces k·d·(1 − s/R²)² over neighbours with s = |d|² < R². Periodic cube. Species tables for k and R. The force goes to zero at the cutoff, so the membership edge is harmless.
- **Inputs.** 2¹⁷–2²¹ particles. Unit cells with offsets and member lists are given. Particle order is arbitrary. R ∈ {1/2, 1}.
- **Regimes.** (a) dilute uniform; (b) dense tail (a few cells with hundreds of members); (c) R = 1/2 everywhere, so the 27-cell walk visits about 8× too many candidates; (d) tiny system.
- **Starter.** One thread per target walks the 27 cells through the lists and stores once.
- **Expert.**
  - Reorder particles by cell.
  - Tile dense cell pairs with the sources loaded once.
  - Chunk long lists.
  - Choose full-list (compute each pair twice) or half-list (compute once and write both sides, which needs a race-free merge) per density.
  - Sub-bin for (c).
- **Gap.** 1–1.8× in (a) and (d). 2–6× in (b) and (c) †.
- **Binding limit.** Indirect loads and lane imbalance, then write contention for half lists.
- **Recall and twist.** Cell lists and cluster pair lists are nameable (`insp_hard_kernels` #40). Regimes (b) and (c) want different ownership, and the half-list variant is where races enter.
- **Oracle.** High-precision all-pairs on small systems. An independently enumerated cell-pair reference on large ones. |Δ| ≤ 1e-12 + (m+32)·2⁻⁵²·S per component. Coincident particles, face crossings and ID permutations are included.
- **Languages.** All three. Triton: target × source masked tiles reduced by target.
- **CPU proxy.** High for counts, skew and ownership. The symmetric-update choice needs the GPU.
- **Q.** Q2; Q3 through the half-list merge.
- **Effort.** 5–7 person-days.

### P9 · L4 flagship · Tile low-rank product with per-tile precision under a row-wise bound

- **Statement.**
  - A block matrix is given tile by tile as U_t V_tᵀ with rank r_t.
  - `prepare(factors, e)` may build any internal representation.
  - `apply(X)` returns Y = A X for a panel X of h vectors with ‖X‖∞ ≤ 1.
  - Every output entry must satisfy |ΔY| ≤ e. The bound is absolute and per row, so a loud row cannot hide an error in a quiet row.
  - Keeping FP64 always passes.
- **Inputs.**
  - Tile side 64 or 128, with a short last tile.
  - 128–1024 block rows.
  - 2–32 tiles per block row.
  - Ranks 1–48 including 7, 17, 33.
  - Tile norms decay away from the diagonal by 4–8 orders of magnitude, with a few loud off-diagonal tiles and near-cancelling pairs.
  - e ∈ {1e-3, 1e-6, 1e-9} against outputs of order one.
- **Regimes.**
  - **B (bandwidth):** h = 1, R = 100 applies.
  - **C (compute):** h = 32, R = 20.
  - **U (control):** flat tile norms, where one precision is right for all tiles.
  - **S (control):** R = 1, where packing cannot pay.
- **Starter.** `prepare` does nothing. `apply` runs two FP64 stages:
  1. One thread per (tile, rank index, vector) computes VᵀX.
  2. One thread per (output row, vector) sums U times those values over its tiles.
- **Expert.**
  - Per tile, choose the lowest precision from {FP64, FP32, FP16, INT8 with tile scale, packed 4-bit with tile scale} whose worst-case error fits the row's budget. A simple norm bound is enough.
  - Pack tiles by (precision, rank bucket).
  - In B: stream packed factors and accumulate in FP64.
  - In C: run the short products at tile level, with matrix instructions where the language reaches them, and widen before summing across tiles.
  - Balance uneven block rows.
- **Reference comparisons.** (1) An equally well-tiled FP64 kernel. (2) The best single precision that passes. The paper claim is the gain over (2).
- **Gap.** † Over the starter: 3–6× in B, 5–20× in C. Over the best uniform precision: 1.3–2.5× (hypothesis). In U and S: about 1×.
- **Binding limit.** B: factor bytes (16·b·r per tile in FP64, down to 1–2·b·r). C: arithmetic rate on small ragged products, conversion cost and rank padding.
- **Recall and twist.** Tile low-rank algebra and mixed-precision tiles are published (the seismic work cited in A306; `insp_llm_systems_kernels` kernel 1.4). Grouped small products are a known template. None of them gives the precision assignment under a row-wise bound together with the packing cost. Regimes U and S punish applying it blindly.
- **Oracle.** Double-double reference from the original factors. Small cases also form A explicitly.
  - Probes: random X, ±1 sign panels, panels supported only on quiet columns, and unit-vector panels on sampled columns. The last give exact columns of the error.
  - Fixtures: Astra's cancellation example from A314 (two tiles whose large parts cancel, so INT8 error survives); quantizer half-steps; a saturating outlier; an all-zero tile; rank-1 and short tiles.
- **Q3.** Rounding at the quantizer and in cross-tile sums. Races if long rows are split and merged.
- **Languages.**
  - Path (a) of F404 is plain code in all three.
  - INT8 matrix instructions: certain in C++; Triton `tl.dot` on INT8 and the CUDA.jl WMMA byte path are TO VERIFY.
  - If they fail, regime C in those languages falls back to FP16/FP32 tiles. Report this as a measured ceiling.
  - 4-bit is storage plus unpack on Hopper (unverified, F404c). Do not describe it as native 4-bit arithmetic.
- **CPU proxy.** High for the error budget, assignment, packing amortization and imbalance. Low for regime C speed.
- **Q.** Q1, Q2, Q3.
- **Effort.** 12–18 person-days.

### P10 · L3 optional · Banded integer alignment of a ragged batch

- **Statement.** For each pair of int16 signals (lengths 64–8192, skewed), compute the minimum cost of a monotone alignment within a band |i − j| ≤ W. The match cost is |xᵢ − yⱼ|. Gaps use an affine open/extend penalty, so there are three coupled states per cell. Return one int32 per pair.
- **Inputs.** 2¹⁰–2¹⁴ pairs. Regimes: equal lengths; a few very long pairs; many tiny pairs.
- **Starter.** One thread per pair with band rows in global memory.
- **Expert.** Length-bin. Keep the active wavefront in registers, passing neighbours by shuffles (`insp_hard_kernels` #14, #16). Split long pairs.
- **Gap.** 10–30× † (scouting figures, unverified).
- **Binding limit.** Dependency latency and registers.
- **Recall and twist.** Recall: sequence alignment and time-warping kernels. Twist: three states on integer signals with a band, which is neither textbook.
- **Oracle.** Bit-exact. Integer min-plus is order-independent, so any mismatch is a bug and never rounding. This is the cleanest Q3 instrument we can have.
- **Languages.** C++ and CUDA.jl: natural. Triton has no in-register shift between lanes that I know of. A row-wise form with scans may exist. TO VERIFY. Expect a ceiling.
- **CPU proxy.** Low to medium. SIMD across pairs sidesteps the wavefront unless the batch is small.
- **Q.** Q2, Q3.
- **Effort.** 5 person-days.
- **Caveat.** HPC fit (genomics, signal search) is the PI's call. I list it because it is the only bit-exact dependency problem.

## 4. How the levels serve the study

**F410†.** The levels turn "which language is best" into an interaction that a reader cannot predict: **does the help from abstraction change sign as kernel difficulty rises?**

| Level | What we measure | What a result looks like |
|---|---|---|
| L1 | Harness validity, noise floor. In P2: whether agents stop when there is no headroom. Triton's free wins (AUTO moves) are recorded as a number, which answers C1. | All models correct and ≥ 80% of expert speed. Model differences inside the noise. If not, the harness is wrong, not the models. |
| L2 | Speed separation without correctness separation. First point where register and occupancy control matter. P5 gives Q1 its easy rung. | All correct. Fraction of expert spreads, for example 40% to 85%. Triton sessions plateau where control is HIDDEN. |
| L3 | Whether the fast version is correct, and whether the schedule adapts to the regime. Minimum over regimes versus maximum (F402). Hang and race rates (Q3). | Models separate on "correct and faster than the starter in every regime". Weaker models ship one recipe: high maximum, minimum below 1×. Some fast kernels fail only the exact family or the repeat test. |
| L4 | Whether any model gets a precision gain under the bound, beyond tiling. | Three bins per session: FP64 only (safe); uniform lower precision (partial); adaptive assignment that passes (full). Failures are counted by cause: bound violated, packing never amortized, no gain over uniform. |

Three outcomes for the interaction, each usable:
1. **Triton's advantage holds at all levels.** Abstraction is enough even for irregular kernels. That would be surprising.
2. **It reverses at L3.** There is a difficulty crossover. The paper names the constructs behind it from the control maps.
3. **It reverses for weak models only.** Abstraction substitutes for capability. This would match the μCUTLASS result in `insp_agent_blindspots` §1.6, and we would show it on HPC kernels.

Q1 has a ladder (P5 → P9). Q2 runs through P4, P6, P7, P8, P9. Q3 has instruments at three strengths:
- a tolerance aware of summation order (P6, P8);
- an exact family (P6);
- a bit-exact oracle (P10).

## 5. Screening plan

**F411†.** Gates, in order. A problem that fails a gate is revised or dropped. Expect to drop some.

| Gate | Test | Pass rule | Where |
|---|---|---|---|
| S1 Oracle soundness | Negative suite of must-fail kernels: lost update, stale read, halo off by one, FP32 accumulate, INT8 everywhere, dropped tail, wrong tie at a quantizer half-step. Plus must-pass kernels with different summation orders. | Every must-fail fails. Every must-pass passes. | CPU now |
| S2 Shortcut search | Authors and one model try to beat the expert by cheaper means: iteration instead of dependency (F403), truncation, caching across calls, special-casing probes. | No shortcut within 2× of the expert, or it is adopted as the expert. | CPU now |
| S3 Recall probe | Three models, no tools, statement only: name the approach and write the fast kernel in one shot. Run it on the CPU proxy. | Naming is allowed. Fail if a one-shot kernel is correct and reaches more than half the expert gap in the hard regime. | CPU now |
| S4 Regime check | Run the named recipe as a reference in every regime. | It loses to the starter in at least one regime, or reaches under half the expert in one. | CPU for counts; GPU for times |
| S5 Not too hard | The authors' expert passes. A 40-step session with the strongest model reaches "correct and faster than the starter" in at least 1 of 3 runs. | As stated. | CPU proxy now |
| S6 Separation pilot | Haiku, Sonnet, Opus, 3 runs each, CPU track (as on 3 Dec). | L1: no separation. L3/L4: a gap in final correctness or ≥ 2× in fraction of expert. If all three reach ≥ 70% of expert, harden or demote the level. | CPU now |
| S7 Toolchain probes | About 12 small scripts, first GPU hour: FP64 atomics in Triton; INT8 `tl.dot`; CUDA.jl WMMA bytes; per-launch cost per language; FP64 tile speed in Triton; device sort; spin-wait behaviour; register counts of the starters. | Each TO VERIFY in F408 becomes a fact. Cards are amended. | GPU |
| S8 Gap measurement | Starter versus expert reference versus library reference, per regime, on the H200. | L2: ≥ 2.5× in at least one regime. L3: ≥ 4× in at least one. P9: ≥ 1.2× over the best uniform precision in B or C. Otherwise it loses flagship status. Astra's A301 has the same kill rule. | GPU |

What cannot be checked before the GPU:
- real contention and launch costs;
- spills;
- whether races show up;
- whether tensor cores are reachable from Triton and CUDA.jl.

S1–S6 do not depend on these.

## 6. Attack on Astra's set (`round4_astra.md`)

**A301 (run the flagship comparison first; withdraw if no gain). AGREE.** I use the same kill rule in S8.

**A302 (standalone problems with matched regimes instead of twin pairs). AGREE, and extend.** Astra does not say how regimes enter the score. Without the minimum over regimes and one regime where the recipe loses (F402), a sweep is only extra data points. Add both.

**A303 (expressibility table). Mostly AGREE.**
- It is careful, and the split between "documented" and "efficient" is right.
- I cannot confirm from memory that `tl.dot` documents INT8 inputs. I leave it as TO VERIFY.
- One gap: nothing on per-launch cost by language. That sets the starter time of every staged problem (my P7, Astra's A312).

**A304 (common starter schedule). AGREE with a caveat.** "A Triton program carries a masked vector of owners" means the Triton starter is already vectorized and coalesced. The same schedule does not cost the same. Under C2 this must be a reported number per problem (starter time per language), not something we assume away.

**A305 (remove the triangular solve). OBJECT.**
- The underspecification is real. But Astra's own paragraph fixes it by controlling levels.
- The control Astra proposes (off-diagonal row sum ≤ 1/2) creates the F403 shortcut. About 37 parallel sweeps reach 1e-11, since 2⁻³⁷ ≈ 7e-12.
- My P7 keeps the problem with named graph families and values tuned against that shortcut.

**A306 (Ozaki is a control, not a flagship; defer low-rank Cholesky). AGREE.** I go further and drop Ozaki from the task list.

**A307 Gray-Scott. ADOPT.** Same as P1.

**A308 Uniform CSR. ADOPT.** Same as P2. Astra is right that it needs a new sampler. Its stated purpose (cooperative reads per row) will show almost nothing for k ≤ 8. Say openly that it is a low-headroom anchor.

**A309 Four-field stencil. OBJECT to the coupling; adopt the checks.**
- The fields couple only through Σ C_fg u_g at the same cell. Each output field needs neighbours of its own field only.
- The best schedule is one field at a time, and Astra's own text offers "computing only two output fields at once". So the level's stated difficulty, keeping four fields live, is optional. This is an L1 stencil run four times.
- P3 forces the coupling through neighbours and through the half-step order.
- I adopt Astra's oracle tolerance and impulse fixtures.
- Periodic boundaries are fine. I prefer zero-outside because it tests the faces.

**A310 Batched Cholesky. ADOPT.** Packed storage and "same cubic work, different tails" are good additions, and both are in P4. Two points:
- "Synchronize successive pivots by program-local data dependence" in Triton is a hope until a 64-order FP64 tile is seen to compile without spilling.
- Binning needs the primitives rule (F406). Astra times it but does not say whether a library sort may be used.

**A311 Charge deposition. ADOPT.** It is the strongest card in Astra's file.
- The exact dyadic family is the right Q3 instrument, and I took it into P6.
- Missing: an already-sorted regime and a sparse regime where the famous recipe loses. Astra mentions "cold, sparse calls" but does not list them as regimes.
- The starter depends on FP64 atomics in Triton. If the probe fails, the three starters are not the same schedule. Astra flags the probe but gives no fallback. Fallback: the Triton starter uses the gather form with a given bin list, and the difference is reported.

**A312 Ragged tridiagonal solves. REJECT.** Three reasons.
1. **Shortcut (F403).** With d = 1 + |a| + |c| and |a|, |c| ≤ 1, the influence of a far row decays by at least a factor of about 0.38 per row. That is the worst case a = c = 1, d = 3, where the decay ratio is (3 − √5)/2. So about 26 rows of overlap give 1e-11. A long line can be cut into independent windows with 30-row overlaps and solved with no interface system at all. The stated dependency chain is not binding, and the problem falls to L1/L2. Making the systems less dominant to block this worsens conditioning, and the 2e-11 tolerance then fails for honest solvers.
2. **Recall.** It has the highest recall of any L3 candidate: Thomas, cyclic reduction, the hybrid in the paper Astra cites, and vendor batched solvers. The regime sweep only tunes a crossover.
3. **Q3.** The claim rests on "stale partials in a staged solver", which launch-separated stages do not produce.

**A313 Short-range forces. ADOPT.** It is P8 almost unchanged.
- Giving the cell lists is the right call, because it removes the overlap with deposition.
- Add a regime where the lists are too coarse (R = 1/2 everywhere), so that re-binning is a decision.
- The dyadic-lattice positions are unnecessary, since the force vanishes at the cutoff. They do no harm.

**A314 Tile low-rank block product. ADOPT the core; four objections.**
1. **Reuse contract.** Astra counts setup "once per timed call" with 1–8 panels per call and factors that may be fresh. Astra then predicts that packing breaks even or loses in that case. So the precision question is decided by an accounting choice. A separate `prepare` with R applies (F405) matches how these operators are used and makes the trade-off explicit. Then the bound must hold for any X with ‖X‖∞ ≤ 1, not only for the X seen. Astra's per-X budget lets a solver tune to the data in hand, which no reuse can amortize.
2. **Too many knobs.** Five panel widths × up to eight panels × three budgets × rank and tile families is too much. No session can explore it and no table can show it. Use four named regimes (B, C, U, S).
3. **Budget placement.** With outputs of order one, e = 1e-2 probably lets INT8 pass everywhere, and e = 1e-7 leaves INT8 only for tiles 10⁵ times quieter than the output. Adaptivity pays only in between, and only if tile norms decay. The generator must be tuned so that the best uniform choice is clearly beaten. This is the A301 experiment. The card should say the generator is its free parameter.
4. **Smaller points.**
   - "Certified intervals with high-precision adjudication" is more machinery than needed. A double-double reference has error far below any e in use.
   - The Q3 label is weak. With one owner per output row there is no race; what remains is rounding.
   - h = 1 is treated as a control. On Hopper it is the main regime for 4-bit storage (F404).

**Set-level objections.**
- **No Q1 ladder.** A314 is Astra's only Q1 problem. If every model stays at FP64 there, the study says nothing about Q1. P5 fixes this at low cost.
- **Weak dependency coverage.** After A312 falls to the shortcut, Astra's L3 has contention and load balance but no binding dependency. The chair's level table asks for one.
- **Lower gap endpoints near 1×.** This is honest. But A308, A312 (short lines) and A313 (dilute) may show nothing. Each problem needs at least one regime with a measured gap above the S8 thresholds, or it is dropped.

**What I adopt from Astra:** A307, A308, A310, A311 and A313 as cards. The A314 core with the changes above. A301 as the first experiment. A302 with scoring added. The exact-family device. The rule that a move is marked AUTO, USER or HIDDEN only after it is observed.

**What I reject:** A312, the coupling in A309, and the removal in A305.