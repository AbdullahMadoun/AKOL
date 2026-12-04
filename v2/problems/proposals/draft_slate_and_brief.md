# Round 4 brief: finalize the problem set (4 Dec 2026)

Written by the chair. † = chair's own analysis. Fable and Astra each answer this brief independently; the chair then merges.

## 1. What changed since round 3

**The signal test (3 Dec, CPU, cpu-cpp track, 40 steps; Haiku, Sonnet, Opus; about 63 sessions).** The textbook/twin pairs do not separate models. Every Haiku and Opus session ended with a correct kernel on both textbook and twin tasks. Sonnet ended correct on 8 of 10 twins (no wrong version judged; probably ran out of steps). Median speedups were 5–10× everywhere. The only sign of the "recipe trap" was Haiku: its first judged version was wrong on 2 of 11 twins. The PI's reading, which the chair accepts: a one-sentence legality trap is noticed and fixed, so it is not a good basis for a paper.

**PI decisions (3–4 Dec):**
- One very hard problem is worth more than many weak ones.
- Problems must be **hard as kernels to optimize, not hard as math**: simple to state, obvious correct version, but reaching the hardware needs real kernel engineering, and the fast version is fiddly to make correct.
- The project stays **HPC**. The three languages stay: CUDA C++, Julia CUDA.jl, Triton.
- The set must **vary in level**, so that the study has easy anchors and hard problems that separate models.
- The PI's research questions should be served where natural:
  - **Q1:** precision assignment when 8-bit and 4-bit units are the fast path, with an error bound;
  - **Q2:** tiling and scheduling for small and irregular shapes;
  - **Q3:** checking agent-written kernels for rare races and rounding errors that unit tests miss.
- Mixture-of-experts serving is motivation only ("the same structure appears there"), not the subject.

## 2. Chair's draft slate †

Levels describe kernel-engineering difficulty, not math.

| Level | Meaning |
|---|---|
| L1 | Regular and memory-bound. The expert recipe is well known. Anchors: every model should succeed, and the speed differences are calibration. |
| L2 | Structured but non-standard: data reuse or register pressure that the standard recipe does not fit. |
| L3 | Irregular or dependency-bound: load balance, contention, wavefront or synchronization. Correctness of the fast version is fiddly. |
| L4 | Flagship: several L3 difficulties at once, plus lowered precision under an error bound. |

| # | Level | Problem | What makes it hard | Q |
|---|---|---|---|---|
| 1 | L1 | Gray-Scott 3D (existing task) | Anchor: fusion and tiling | – |
| 2 | L1 | CSR SpMV, uniform rows (existing task) | Anchor: bandwidth | – |
| 3 | L2 | Variable-coefficient high-order 3D stencil, 4 coupled fields | Register pressure, unusual reuse, temporal blocking | – |
| 4 | L2 | Batched dense Cholesky of many small matrices of mixed sizes (4–64) | Occupancy, mapping uneven sizes to threads, warp-level code | Q2 |
| 5 | L3 | Particle-in-cell charge deposition, clustered particles | Contention on shared cells, sorting versus atomics | Q3 (atomic rounding order) |
| 6 | L3 | Sparse triangular solve, power-law sparsity | Dependency chain; level scheduling or sync-free flags (race-prone) | Q2, Q3 |
| 7 | L3 | Short-range particle forces with cell lists, clustered density | Neighbor irregularity, load balance, symmetric pair updates | Q2 |
| 8 | L4 | Tile low-rank matrix-vector product (or Cholesky): each tile has its own rank and precision (FP64 down to FP8/INT8), chosen so a global error bound holds | Uneven work per tile, mixed formats in one kernel, dequantization in fast memory, load balance | Q1, Q2 |
| 9 | L4 (option) | FP64 matrix product emulated with INT8 tensor cores to a stated accuracy (Ozaki-style) | Slicing, many INT8 products, exact accumulation, scaling | Q1 (recall risk: GEMMul8 exists) |

## 3. Your task

Using the scouting files in `team/lit/insp_*.md`, wherever they are present (hard kernels, agent blind spots, problem-design craft, LLM-systems kernels, MoE systems), and your own knowledge:

1. **Attack the draft slate.** For each problem:
   - Is it really hard as a kernel? What is the obvious version, the expert version, and the expected gap on an H100 or H200?
   - Can its expert solution be recalled by name? If so, what twist prevents recall while keeping the problem natural?
   - Can it be written in all three languages? Name anything that cannot be expressed in Triton or CUDA.jl, and mark each such claim VERIFIED (with URL) or TO VERIFY ON TOOLCHAIN.
   - Does it have a precise oracle, with an error bound where precision is lowered?
   - What is the correct naive starting version (same schedule in all three languages)?
   - Does a CPU proxy keep the difficulty, so it can be screened before GPU access?
2. **Replace or add** problems where you have better ones, especially for L3 and L4. Use the design-craft checklist in `lit/insp_hard_problem_craft.md` if present.
3. **Propose the final set:** 8–10 problems spread over L1–L4. Fill one card per problem:
   - statement;
   - inputs and sizes;
   - naive starter;
   - expert reference (or the known library that serves as the expert reference);
   - expected gap;
   - binding limit;
   - recall risk and its twist;
   - oracle and tolerance;
   - language notes;
   - CPU proxy notes;
   - which of Q1–Q3 it serves;
   - authoring effort (person-days).
4. **Say how the levels serve the study.** What does each level let us measure (for example, where models separate; whether abstraction helps or hurts more as difficulty grows)? What would a result at each level look like?
5. **Screening plan.** How do we check, before using a problem, that it is not recallable, not too hard, and has a large expert gap? Say what can be done on CPU now and what needs a GPU.

Rules:
- Mark your own analysis with †.
- Never invent citations.
- Keep it in plain English that the PI can read.
- Write to your own file only: `team/round4_fable.md` or `team/round4_astra.md`.
