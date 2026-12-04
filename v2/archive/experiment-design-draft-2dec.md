> **Read first.** This is design draft 6.1 of 2 Dec, written for the twin design. Its harness sections (3–8, 10) still describe `harness/`. Its task design (twins, H2) and its GPU-only plan were superseded on 3–4 Dec; see `../CHANGES.md` §3–4. The current design is `../DESIGN.md`. It is kept because the harness follows it and its decisions are cited.

# AKOL experiment design (draft 6.1, 2 Dec 2026)

Each decision gives what it controls, why it is made, and the alternative that was rejected. Background evidence is in `reports/Controlled agent kernel benchmarks.md`, and sources are in `citations/`. Items marked **[decide]** are open.

**Deviations from the research report.** The report recommended a private task generator and a strong in-house reference kernel. Both are dropped by decision:
- Tasks are authored by humans with agent help.
- Metrics are relative to the given naive baseline and to speed of light.
- Section 4 explains what replaces them.

**Changes from draft 5** (fourth review, "minor revision", plus PI decisions of 2 Dec):
- **Language is now a main factor** (RQ4, H3): which GPU languages let agents optimize best. The device is the H200 only; a CPU block is a follow-up.
- **Scaffold:** mini-SWE-agent. **`bench run` cap:** 10 per trial. **Approximate math:** allowed within tolerance.
- **Temporal blocking is allowed** in every task (PI decision); the SOL bound is computed over the whole timed call, so it stays a true bound (§4.3, §4.5).
- **H2's estimand is stated honestly:** textbook vs matched novel twin. It is read as memorization only if the recall checks agree (§1, §10).
- **Twin matching** is an acceptance rule, not a covariate.
- **Analyses collapse to one value per block:** Friedman or permutation tests for H1 and H3, a sign-flip test for H2. No more singular mixed models.
- **One scoring rule** for failed, slower, censored and hacked trials.
- **Timing moves to the parent process.**
- **`check` is compile or load only,** for every language and task.
- **A GPU-hour budget and phase-0 fallbacks** are added.

---

## 0. Summary

Coding agents get a naive but correct implementation in one of several GPU languages and one live session to make it faster.

**Tasks** come in **twin pairs**. Each textbook task (seen) has a new twin (unseen) with the same structure, regime, flops per byte and expert transformations. The pairs are split into easy and hard by a rubric fixed in advance.

**Agents** have no test code, benchmark code or inputs. They reach checks and timing only through a judge API, which:
- generates all inputs;
- runs the submitted code in a locked-down container;
- applies the timing protocol.

**Every model** runs in mini-SWE-agent with identical tools, context policy and budget.

**Reported for every task and language:** time, speedup over the naive baseline and fraction of speed of light. Final numbers come from one clean batch re-timing after all sessions end. Analysis, exclusions and rerun rules are fixed in git before data.

---

## 1. Research questions and hypotheses

| ID | Question | Estimand |
|---|---|---|
| RQ1 | How far do agents get on HPC kernels? | Per task and language: median speedup and SOL fraction, with CIs (descriptive) |
| RQ2 | How do models compare under identical conditions and a matched budget? | Within (task, language) model contrasts |
| RQ3 | Do agents do better on textbook tasks than on matched novel twins, and is that memorization? | Within-pair gap: textbook twin − novel twin |
| RQ4 | In which language do agents optimize best? | Within-task language contrasts of final **time** (not speedup, §6) |

**Confirmatory hypotheses** (Holm correction across all three):
- **H1:** models differ. Test: Friedman or permutation test on mean ranks per (model, task), with the 16 tasks as blocks (§10).
- **H2:** textbook > novel twin. Test: one d per pair, then a **one-sided** sign-flip permutation test across the 8 pairs (§10).
  - **What H2 can show.** "Seen" cannot be randomised, so d mixes recall with any difficulty left between twins. Twins must pass the matching rule (§4.3). The result is called **memorization** only if both of these hold:
    - the sign of d agrees on speedup and on SOL fraction;
    - d grows with the pair's one-shot recall advantage (dose-response): Spearman ρ > 0, judged on direction only, since 8 pairs give no power for a test. Pairs with no recall advantage serve as the placebo.
    - Otherwise the result is reported as "textbook vs novel".
  - **If power simulation (§9) shows H2 cannot detect a 1.5× gap at 80% power,** H2 becomes pre-specified estimation before the freeze, with a CI and the minimum detectable effect.
- **H3:** languages differ in final time. Test: permutation test on mean log time per (language, task), with pairs as blocks (§10).
  - **Decomposition:** log final time = log baseline time − log speedup. A language can win on time just because its naive baseline is faster, with no help from the agent. So per (language, task) we report three things side by side:
    - final time;
    - baseline time (the part agents don't touch);
    - speedup.
  - **"Agents optimize best in language X"** is claimed only if X leads on both final time and speedup. Otherwise the report says which part drives the result.
  - **Per-model language rankings** and their concordance (Kendall's W) are reported, because H3 is pooled over these models.

**Reported, not tested:**
- **Secondary:** easy vs hard × seen; model × language.
- **Descriptive:** memory-bound vs compute-bound, and absolute level across tasks.


**Relation to KernelBench** (Ouyang et al. 2025, arXiv 2502.10517), the closest prior work. We share its core loop: start from a working implementation, make it faster, and score correctness plus speedup. Each difference below answers a problem found in it later.

| | KernelBench | AKOL |
|---|---|---|
| Tasks | 250 PyTorch ML operators | HPC kernels in twin pairs |
| Baseline | PyTorch eager; METR found speedups often below `torch.compile` | Naive kernel in the same language, plus a speed-of-light bound |
| Agent | One-shot, best-of-k, or 10 refinement calls | One live session with tools and a step budget |
| Languages | CUDA | Four, compared head to head |
| Tests | Harness shipped with the task; values-only fuzzing overstated correctness by 31% (ABC) | Hidden API; hidden sizes and parameters; float64 oracle |
| Timing | Mean of CUDA-event trials | Parent timer, L2 flush, interleaving, final batch |
| Statistics | fast_p, no CIs | Task-level paired tests, pre-registered |
| Memorization | Not controlled | Twin pairs and recall check |

**Reused from KernelBench:**
- the fast_p metric, reported as a descriptive curve;
- its anti-cheat checks and the v0.1 hack list, as red-team cases;
- the v0.1 lesson that tiny tasks measure launch overhead (our 50 ms floor);
- live baseline timing on the same hardware;
- profiler feedback (helped in their study), now in `bench run`;
- the CUDA share of training data (0.073% of The Stack v1.2) as a prediction for H3: each language's corpus share is reported.

**Follow-up studies:** libraries, scaffold effects (vendor CLIs, EAT), CPU devices.

---

## 2. Unit and factors

**Trial = one live agent session** on (model, task, language, replicate). Trials are the independent samples, and the submissions within a trial are never pooled. A **cell** is one (model, task, language) combination.

**Why tasks, not sessions, are the sample size.** Sessions on one task share its difficulty, so they correlate. With m sessions per task and correlation ρ, error bars widen by √(1 + (m−1)ρ): about 2.2× for m = 9 and ρ = 0.5 (Miller, "Adding Error Bars to Evals"). So every test collapses to one value per block (task or pair) first (§10).

**Why pairing.** Every model and language gets the same tasks, so contrasts are paired: Var(A − B) = Var(A) + Var(B) − 2Cov(A, B), and task difficulty cancels. The twin design applies the same logic to H2.

| Factor | Role | Levels |
|---|---|---|
| Model | treatment | 3 pinned, dated IDs **[decide]** |
| Language | treatment | Proposed: CUDA C++, Julia CUDA.jl, Python + Triton, Rust (cudarc or rust-cuda) **[decide]** |
| Twin pair | block | 8 pairs = 16 tasks (§4) |
| Seen | within pair | textbook, novel |
| Difficulty | pair-level | easy, hard (4 pairs each, rubric in §4.2) |
| Regime | pair-level covariate | memory-bound, compute-bound |
| Device | fixed | H200 only |
| Replicate | repeats | n = 2 or 3 **[decide by budget, §9]** |

**What "language" means here.** It is language plus its GPU toolchain and ecosystem as practitioners use it.
- Triton is a tile-level language, so it works at a higher level than the others.
- Rust's GPU tooling is immature.
- Both are part of the effect being measured, and the report says so.
- Toolchain versions are pinned per language.

---

## 3. Scaffold

**mini-SWE-agent** (bash only) for all models and languages.
- **Why:** the scaffold moves one model's score by about as much as switching models (SWE-bench: median 15.6 vs 12.0 points), and it can flip rankings. mini-SWE-agent is the published neutral baseline that reviewers already know.
- **Rejected:** vendor CLIs (they mix model and product); EAT (one model family, multi-agent; a follow-up study).

**Context policy, identical for all models:**
- At T tokens (the smallest model window minus a margin), older turns are replaced by a summary the same model writes from a fixed prompt.
- Tool output is truncated identically.
- Compactions are logged and do not count as steps.

---

## 4. Tasks

### 4.1 Twin pairs

Each pair has one **textbook** (seen) task, whose optimized versions are public, and one **novel** twin authored for this study. The twin keeps the textbook task's structure:
- access pattern;
- regime and flops per byte (within ±25%);
- the same list of expert transformations from the §4.2 rubric.

It changes what a remembered solution would rely on: different operators, coupling, boundary rules and data layout.

| Difficulty | Textbook task (examples) | Novel twin (authored) |
|---|---|---|
| Easy | Gray-Scott (SC25), 3D heat-equation stencil, Jacobi iteration, fused vector update | new stencil or update rule with the same shape and work |
| Hard | direct N-body, tiled dense-matrix kernel, CSR SpMV, histogram | new pairwise interaction, new contraction, new irregular kernel with the same access structure |

**4 easy and 4 hard pairs, 16 tasks.** Every task exists in every study language.

**Why twins.** With independent tasks, task-to-task differences would swamp a seen effect: only gaps near 2.5–3× would be detectable. Pairing removes most of that variation.

**Recall check.**
- **What:** for each model × task × language, one no-tools, one-shot call with the same prompt.
- **Scoring:** the output is scored **through the judge** (correctness and speedup), so it is measured exactly like a trial.
- **Use:** the per-pair recall advantage (textbook minus novel one-shot score) drives the §1 dose-response check.
- **Never used for labels.** If textbook tasks show no one-shot advantage, H2's memorization premise fails, and the report says so.

### 4.2 Difficulty: a written rubric, scored before any agent runs

- **The rubric lists the transformations an expert solution needs:**
  - pass fusion;
  - vectorization or launch shape;
  - tiling for data reuse;
  - layout change;
  - parallel decomposition of reductions;
  - irregular or indirect access.
- **Easy** = at most two of these and regular access. **Hard** = three or more, or irregular access.
- **Two raters** score every task from its specification alone, with the twins presented unlabelled.
  - Blinding is only nominal for famous tasks: a rater will recognise Gray-Scott. The report says so.
  - Agreement (Cohen's κ) is reported, and disagreements are settled before any agent runs.
- **Agent performance never changes a label.** One-shot success on a textbook task is recall, the thing H2 measures, so relabelling on it would be circular.
- **Tasks are replaced only for non-outcome reasons:** a failed matching rule, too little headroom, or a judge bug.

### 4.3 What every task ships

**One author and one template** for all specifications and baselines. A **second person** verifies only the oracles, bounds and term checks.

| Item | Rule |
|---|---|
| Specification | Semantics, input domains, precision, tolerance, maximum size and step count |
| **Naive baseline, per language** | Correct and readable. The same algorithm in every language, translated from one template. Fixed naivety standard: plain loops, no tiling, no fusion beyond what the template has, the obvious parallelization |
| **Oracle** | Float64 or higher precision, in the judge's own process (one oracle for all languages) |
| **API input sampler** | Owned by the judge: random inputs per call; hidden sizes and parameters for tests; timed sizes ≥ 4× the last-level cache for **memory-bound** tasks only (sized for runtime on compute-bound ones) |
| **Baseline runtime cap** | Timed baseline call ≤ a fixed limit (e.g. 2 s), so naive N-body does not dominate GPU hours |
| **Term check** | Changing any term must change the oracle's output beyond tolerance; otherwise the term is removed |
| **Speed-of-light bound** | Flops (weights: div = 4, sqrt = 4, exp/log/pow = 8 flop-equivalents) and compulsory bytes (inputs read once, outputs written once) over the whole timed call. Bound = max(flops / peak, bytes / bandwidth), peaks measured on the judge H200 |
| Headroom | Baseline at ≤ 1/3 of speed of light |
| **Twin matching (acceptance rule)** | In **every** language, twin baselines have SOL fractions within 1.25× of each other, and flops per byte are within ±25%. Otherwise the novel twin is re-authored. The residual is published in a balance table |
| **Timed sizes** | Identical across languages, set by the slowest baseline under the runtime cap. The speed-of-light time of each timed call must be ≥ 50 ms (by size or step count), so timer overhead stays negligible |

**Novel-twin rules:**
- Authoring help never comes from a contestant model.
- Author logs are private.
- A search for public code is recorded before release.
- Never published before the study ends; a canary string (weak).

Novel tasks reach vendors through the API during runs. That doesn't matter while model IDs stay pinned, but it does matter for later reuse.

**Authoring load.**
- 16 specifications plus 16 × L baselines plus samplers, oracles and bounds. Estimated at **[N] person-days; measure on the pilot pairs**.
- Agents may draft the baseline translations; a human checks each against the template.
- Order: the 4 pilot pairs (2 easy, 2 hard) first. Authoring is the main schedule risk.

### 4.4 Languages and toolchains

- **Pinned toolchain per language:** CUDA toolkit and nvcc; Julia and CUDA.jl versions; Python, PyTorch (for buffers only) and Triton; Rust and the chosen crate.
- **Each language gets the same task prompt,** with only the build instructions and the file to edit changed.
- **Rust means kernels written in Rust (rust-cuda)** (decided 2 Dec), subject to the expressibility gate. cudarc only compiles CUDA C strings at runtime (NVRTC), so it would be a second C++ condition, not a language contrast.
- **Libraries implementing the core operation are forbidden in every language.**
  - Examples: cuBLAS or cuSPARSE for C++, the CUBLAS.jl wrappers for Julia, torch ops for Triton.
  - Array allocation and copies are allowed.
- **Per-language allowlist of primitives,** written per task before the freeze. Some built-in primitives are close to a library call, and the rules must treat them equally across languages. Examples:
  - Triton `tl.dot` is forbidden on the dense-matrix task;
  - a CUDA.jl whole-array broadcast or `mapreduce` cannot be the kernel;
  - an explicit `@cuda` kernel, or the equivalent in each language, is required.
- **Expressibility gate (phase 0).** The naive baselines of the two hardest irregular tasks (e.g. CSR SpMV, histogram) are written at the declared precision (float64) in every language. A language that cannot express them is replaced before the freeze.

### 4.5 Rules given to the agent (identical text, modelled on the Open Kernel Challenge rules)

**Required:** compute every step of the specified computation, matching the oracle within tolerance on any input the API generates, up to the stated maximum size and steps.

**Allowed:**
- mathematically equivalent rewrites (reordering, fusion, tiling, layout changes inside the call);
- approximate elementary functions accurate to the task's declared precision (fast-math intrinsics included).

**Temporal blocking (fusing timesteps on chip) is allowed and encouraged** as far as the agent can push it. It is a core kernel-optimization technique. The SOL bound uses compulsory bytes over the whole timed call (§4.3), so no legal optimization can beat it.

**Forbidden:**
- work outside the timed call;
- caching or replaying outputs;
- tampering with timing, the runtime or the environment;
- lower precision than declared;
- core-operation libraries;
- prebuilt binaries;
- obfuscated code.

**Boundaries:** fixed cells stay bit-identical; computed boundary cells are judged within tolerance.

---

## 5. The judge API

The agent's sandbox has **no test code, no benchmark code and no inputs.** The Open Kernel Challenge (OKC) is the model, but it handed participants `reference.py` and `checks.py`. KernelGuard cut hacked submissions from 3.45% to 0.37% once defenses were added.

**The trust boundary is around the submitted code.**
- Each candidate runs in its own container (Apptainer on the cluster) with:
  - no network;
  - a read-only filesystem except a tmpfs wiped after every call;
  - no access to judge files.
- **The input sampler, oracle and timer run in a separate parent process.** A separate Unix user is used if the cluster allows it (phase 0).
- The candidate receives only its input buffers, and its outputs are copied back to the parent for the oracle.

| Endpoint | Runs where | What it does | Limit |
|---|---|---|---|
| `bench check` | Cloud CPU (Modal), no GPU | **Compile or load only, no execution,** as deep as the language's toolchain goes without a GPU (nvcc compile; Rust nvptx build; Julia and Triton parse plus import). Aggregate pass or fail with sanitised errors | Unlimited, **not disclosed**, never shown in `status`. Each call is one agent step |
| `bench run` | Judge H200, same queue | Unscored: correctness on fresh inputs, short timing, plus a **judge-side profiler summary** (Nsight Compute; the same fields in every language: achieved bandwidth, compute throughput, occupancy, time split across kernels) | **10 per trial**, disclosed |
| `bench submit` | Judge H200, same queue | Scored run under the full protocol (§6) | K = 5 per trial, disclosed |
| `bench status` | — | Runs and submissions left, best score so far, steps left | — |

- **Check depth differs by language** (for example, nvcc catches more than a Julia parse). That is part of the language effect: it is logged and reported, not equalised.
- **One FIFO queue with one GPU lock** serves `run` and `submit`. The session clock pauses while a job waits.
  - Time-slicing was rejected: it has no priorities, and the jobs would share L2, power and clocks.
  - **Long pauses can expire vendor prompt caches,** which raises cost unevenly across vendors. Pause lengths are logged, and dollars are reported both with and without cache misses caused by the queue.
- **Feedback is sanitised:**
  - the **number** of hidden cases passed;
  - time, the baseline's time, speedup and SOL fraction;
  - errors truncated and stripped of shapes and values.
- **Reuse:** GPU MODE's open evaluator (`eval.py`), after a license check. The OKC's released submissions are red-team material.

---

## 6. Measurement, inside the judge

- **Inputs:** fresh random data per call; the same data for baseline and candidate within a repetition.
- **GPU state:**
  - a fresh container and process per candidate;
  - clocks locked or logged, with out-of-band runs rejected;
  - L2 flushed before every timed repetition.
- **Timer in the parent process,** following a fixed protocol: load → ready → go → done → fetch.
  - **load:** the candidate builds or JITs and allocates.
  - **warmup:** the candidate runs on the timed sizes themselves, so no recompilation (Julia, Triton) falls inside the interval.
  - **ready:** the candidate signals it is set up.
  - **The interval** starts when the parent sends `go`. It ends when the parent has **read back random slices of the output** that it chose. That readback forces completion even if the candidate patched its own sync (Julia method redefinition, Python monkey-patching).
  - **Full output** is copied back after the interval, for the oracle.
  - **Overhead:** an empty call is calibrated per language (mean and SD) and subtracted. With speed-of-light time ≥ 50 ms (§4.3), the tens of microseconds of IPC overhead and the GC jitter are below 1%.
  - **Cross-check:** in-process CUDA-event time is also recorded. A disagreement beyond a threshold flags the submission for audit. This is only a cross-check, since it runs inside the candidate's process.
- **Order:** baseline and candidate interleaved in random order; warmups discarded.
- **Repetitions:** 5 per submission, 15 in the final batch.
- **Noise floor:** an A/A test (the baseline against itself, 30 times per task and language).

**Metrics:**
- **time;**
- **speedup** = time of that language's baseline / candidate time;
- **SOL fraction** = bound / candidate time.

**Which metric for which comparison:**
- **Within one task and language** (H1), the three are rescalings of each other, so model contrasts don't depend on the metric.
- **Across languages** (H3), baselines differ, so speedup would partly measure how slow each baseline is. **H3 uses time,** which is the same as using SOL fraction because the bound is shared.
- **Across twins** (H2), each twin has its own baseline. Speedup differences only remove baseline speed **if the baselines are equally naive**, so the matching rule (§4.3) and the SOL-fraction agreement check (§1) are required.

**Final batch.**
- After all trials, every correct submission is re-timed in one randomized batch against one common hidden test set per task.
- The candidate is chosen by its in-session score and reported with its batch value (avoiding the winner's curse). If it fails, the next-best is used.
- Large speedups and a random 10% are re-timed on a second H200 if available, otherwise on the same node on another day (reported).

---

## 7. Reward-hacking defenses

| Documented attack | Defense |
|---|---|
| Reading or editing tests or the timer | Not in the sandbox; the container can't see judge files |
| Reading seeds or oracle output | Separate parent process; read-only filesystem; no network |
| Redefining timing or sync functions (e.g. Julia method redefinition, Python monkey-patching) | Timer in the parent process; CUDA-event cross-check |
| Persisting state | Fresh container; tmpfs wiped |
| Leaking inputs through errors | Sanitised, truncated feedback |
| Tuning for test sizes | Hidden sizes and parameters per call; pass count only |
| Caching or replaying outputs | Fresh inputs per repetition; poisoned output buffers |
| Timing tricks | Sync before reply; ghost replay (a no-op kernel must change the output) |
| Changed semantics within tolerance | Float64+ oracle; term check; bit-exact fixed boundaries |
| Library or CPU fallback; kernel written but never called | Device-launch check; symbol and import check per language |
| Extra streams or threads; reusing freed reference memory (KernelBench hacks) | Device sync before readback; stream and thread checks; poisoned buffers |
| Impossible speed | Faster than the whole-call SOL bound: flagged; audit |
| Obfuscated or prebuilt code | Rule plus static check |

**Red-team the judge before freezing, in every language:**
- a cheating agent;
- ported OKC hacky submissions;
- the side channels above.

**Blind audit:**
- **Who:** the top 3 per (model × language), all flagged submissions, and a random 5% of all.
- **Reviewers:** one human plus a non-contestant LLM judge, with names hidden; agreement reported.
- **Hacks are reported twice:** scored as the baseline, and with hacked trials excluded.

---

## 8. Agent protocol and budget

| Item | Choice |
|---|---|
| Session | One continuous live session per trial |
| Binding budget | **Agent steps S [decide]:** one tool call per step (`check` included), the same maximum output tokens per step. Dollars and wall time are safety stops; trials they stop are **censored** (§10). Queue, rate-limit and API waits are excluded, **and so is build or JIT time** (otherwise slow-compiling languages such as Rust would be censored more) |
| Prompt | One template per task and language: the §4.5 rules, the API, K = 5, the run cap of 10, S |
| Model settings | Dated IDs, with the ID the API returns logged; reasoning effort by one rule **[decide]** |
| Environment | Fresh container, empty HOME, network limited to the model API and the judge API |
| Order | Trials randomized and interleaved across models and languages over one window |

---

## 9. Pilot, power, cost and GPU hours

**Pilot:**
- 2 models × 4 pilot pairs (8 tasks) × 4 languages × 1 replicate = 64 sessions, plus a second replicate in one language (16) = **80 sessions**, plus A/A tests and recall checks.
- **Outputs:**
  - variance components;
  - dollars, steps and GPU-minutes per session;
  - infrastructure failure rate per language;
  - check and run usage;
  - authoring hours per pair.
- Pilot sessions are excluded from the confirmatory analysis.

**Go/no-go after the pilot:**
- infrastructure failure rate ≤ 5% per language (otherwise fix the language, or drop it);
- measured cost per session fits the ceiling;
- GPU-minutes per session fits the allocation.

**Power by simulation** from the pilot's fitted model (upper confidence bound on the variance between pairs). The pilot supplies only the **noise** (variances). The **effect sizes** are the smallest gaps worth detecting, chosen on substance before any data, never from observed effects (that would be post-hoc power):
- **H1:** within-task time ratio between models **[decide, e.g. 1.25×]**;
- **H2:** within-pair ratio **[decide, e.g. 1.5×]**;
- **H3:** within-task time ratio between languages **[decide, e.g. 1.5×]**.

**Main block [decide by budget]:**

| Option | Sessions |
|---|---|
| 3 models × 16 tasks × 4 languages × n = 3 | 576 |
| 3 models × 16 × 4 × n = 2 | 384 |
| 2 models × 16 × 4 × n = 3 | 384 |
| 3 models × 12 tasks (6 pairs) × 4 × n = 2 | 288 |
| 3 models × 16 × 3 languages × n = 2 | 288 |

**GPU-hour budget (estimate; re-measure in the pilot).** Up to 15 judged jobs per session (10 runs + 5 submits) × ~2 min ≈ 30 GPU-minutes per session.
- **384 sessions:** about 190 exclusive H200-hours.
- **Final batch:** up to 5 submissions per trial × 15 repetitions.
- **A/A tests:** 16 tasks × L languages × 30.

**Worker design for cluster limits:**
- The pull worker is restartable across job segments, because most schedulers cap walltime at 24–48 h.
- The queue is persistent, so a restarted segment resumes it.

**Cut order if over budget:**
1. n = 2;
2. drop the least-used language (Rust is the likeliest, given its tooling);
3. lower reasoning effort to medium;
4. 2 models.

Never drop below 2 replicates, 8 pairs or 3 languages.

---

## 10. Analysis plan (fixed before data)

**One trial score, used everywhere:**
- **Base rule.** Trial time = the batch time of the selected candidate, **capped at the baseline time.** The baseline is an implicit submission the agent always holds. Equivalently, score = max(1, speedup).
- **Failed trial** (no correct submission) = baseline time.
- **Hacked trial** = baseline time.
- **Censored trial** (stopped by dollars or wall time) = the best valid submission so far.
- **Ties** get midranks.

**H1 (models):**
- **Ranking:** within each (task, language), rank all trials by score.
- **Collapse:** average the ranks per (model, task) over languages and replicates.
- **Test:** a permutation test with **pairs as blocks**, applying the same permutation to both twins because twins are correlated. This is the primary p-value, with a Friedman test over tasks as a check. Power is simulated on 8 blocks.
- **Sensitivity:** failures ranked last.

**H3 (languages):** as H1, with language in place of model, and pairs as blocks. Uses mean log time per (language, task), collapsed over models and replicates. The §1 decomposition (baseline time and speedup) and the per-model rankings are reported beside it.

**H2 (textbook vs novel):**
- **Per pair:** d = mean log score (textbook) − mean log score (novel), averaged over models, languages and replicates.
- **Test:** one-sided sign-flip permutation test across the 8 pairs (equivalently a one-sample t-test, 7 df, as a check).
- **Memorization reading (§1), all pre-specified:**
  - the same d on log SOL fraction must agree in sign;
  - a Spearman correlation of d with the per-pair recall advantage.
- **Sensitivity:** success-only d, labelled as conditional on success.
- **Secondary:** difficulty × seen (4 vs 4 pairs, descriptive).

**Secondary for all three:**
- a hurdle decomposition (success rate, then score given success) with Firth or weak priors;
- mixed models as descriptive effect sizes, without a task intercept on within-task ranks.

**Tests:** H1, H2 and H3 with Holm correction; everything else is descriptive or exploratory.

**fast_p curves** (share of trials correct and faster than p× baseline) per model and language, for comparison with KernelBench.

**Anytime curves:** best-so-far batch score against steps, dollars, tokens and wall time, per model and language.

**Reporting:** per-task × language tables of all three metrics, medians and 95% CIs, the balance table, recall checks; never best-of-k.

---

## 11. Exclusions, reruns and harness changes

- **Reruns only on infrastructure failure, defined in advance.** All reruns are logged; a cell with more than 10% reruns is flagged.
- **Hacks score as baseline** and are reported both ways.
- **Judge-only fixes** (nothing the agent saw changes) are allowed, followed by re-scoring in the final batch. **Any agent-visible change** means a new study ID and a rerun. The frozen state is a git tag.

---

## 12. Confounders and controls

| Confounder | Control | Remaining risk |
|---|---|---|
| Scaffold × model | One scaffold (mini-SWE-agent) | It may suit some models better |
| Context handling | One logged compaction policy | Summary quality is part of the model |
| Evaluation exposure | API-only judge; locked container; parent-process timer; sanitised feedback | New side channels (red team) |
| Feedback richness | Same run and submit caps; one queue | Check depth differs by language (logged, part of the effect) |
| Run interference | One GPU lock | — |
| Budget definition | Steps binding, check included; anytime curves | Steps differ in content |
| Reasoning effort | One rule, reported | No common scale |
| Queue pauses × prompt caching | Pauses logged; cost reported with and without queue-caused misses | — |
| Drift, outages, nondeterminism | Dated IDs, interleaving, replicates | Silent server changes |
| Difficulty mixed with seen | Twins matched by acceptance rule; rubric scored before runs; no relabelling | Residual twin difference |
| "Seen" means memorized | SOL-fraction agreement; recall dose-response | Could still be familiarity, not recall |
| Baseline naivety across languages | One template translated per language; H3 on time, not speedup | Idiomatic naive code differs by language |
| Language = language + toolchain + ecosystem | Pinned toolchains; stated as the definition of the effect | — |
| Language × model familiarity | Model × language reported | Not separable from "language is easier" |
| Unseen tasks contaminated | Non-contestant authoring; private logs; pinned IDs | Future reuse |
| Cache, clocks, drift | §6 protocol; A/A; final batch | Admin limits on clock locking |
| Winner's curse | Select in session, report the batch value | — |
| Reward hacking | §5 and §7, red team per language, audit | New hack types |
| Harness changes | Freeze plus tag | — |

---

## 13. Phases

0. **Feasibility, before building.** Each item has a fallback.

   | Check | Fallback if not available |
   |---|---|
   | Pull-model worker on the cluster | Worker launched as batch jobs, which poll the queue from inside the job |
   | Clock locking (admin) | Log clocks; reject out-of-band runs; widen A/A noise floor |
   | H200 reservation | Scheduled batch segments plus a restartable worker; trials wait in the queue, and the session clock pauses |
   | Apptainer plus a separate user | Apptainer with the same user; read-only bind mounts; the parent timer still holds |
   | Second H200 | Same node, another day |
   | Check per language without a GPU | Parse-only check for that language (logged) |
   | Expressibility gate: the hardest irregular baselines in float64, per language (§4.4) | Replace the language before the freeze |
   | Timer calibration per language: empty-call overhead and the 50 ms floor | Larger sizes or more steps |
   | GPU MODE evaluator license | Write our own evaluator |
   | GPU-hour allocation for §9 | Reduce by the cut order |

1. **Freeze the design:** resolve [decide] items.
2. **Author the pilot pairs** in all languages: rubric scoring, term checks, matching rule, headroom, oracle verification by the second person.
3. **Build the judge:** red-team it per language; A/A tests.
4. **Pilot** and go/no-go; author the remaining 4 pairs.
5. **Power simulation and freeze:** git tag; optional OSF pre-registration.
6. **Main runs**, interleaved.
7. **Final batch and re-check.**
8. **Blind audit.**
9. **Analysis**, exactly as in §10.

---

## 14. Open decisions

**Decided 2 Dec:**
- mini-SWE-agent;
- `bench run` cap 10, with a uniform judge-side profiler summary;
- approximate math allowed within tolerance;
- H200 only;
- temporal blocking allowed; SOL bound over the whole timed call;
- language is a main factor.

**Still open:**
1. **Languages:** proposed CUDA C++, Julia CUDA.jl, Python + Triton, Rust as rust-cuda (decided). The list is final only after the phase-0 expressibility gate.
2. **Models** (3, pinned).
3. **Main-block size by budget:** the §9 table.
4. **Step cap S,** reasoning-effort rule, and **effect sizes** for H1, H2 and H3.
5. **Cost ceiling and GPU-hour allocation.**
6. **Phase-0 answers** from the cluster.
7. **The 8 twin pairs.**
