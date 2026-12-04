# What the harness records

Rule: we can always cut data later, but we cannot measure again. So every
evaluation and every trial records more than the score needs. None of the
measurement-only fields below changes `correct`, the score, the caps or the
feedback text. A test checks that the feedback text is the same with and
without them.

Where things are stored:

- **result.json**: `trials/<study>/<trial>/judge/{runs,submissions}/NN/result.json`. One per judged version. The final batch and the A/A test get the same backend fields, inside `final_batch.json` and the A/A report.
- **entry**: one row per run or submission in `judge/state.json`, copied into `trial.json` `runs[]` and `submissions[]`.
- **event**: a line of `judge/events.jsonl`.
- **trial.json**: top-level keys of the trial record.

"New" means added in this change. "Existing" means v2 already recorded it.
A date in that column says when a field was added or changed. How a field
behaved before a fix, and which review asked for the fix, is in
[archive/harness-fix-history.md](../archive/harness-fix-history.md). How the judge works is in
[README.md](README.md).

## 1. Correctness, per hidden case (result.json `hidden[i]`)

| Quantity | Where | Unit | How computed | New? | v1 equivalent |
| --- | --- | --- | --- | --- | --- |
| sizes (shape, steps, nnz inputs, variant) | `hidden[i].sizes` | count | drawn by the judge from task.yaml ranges | existing | `correctness_cases[].shape`, `.steps` |
| scalar parameters (Du, F, dt, h, ...) | `hidden[i].params` | task units | the oracle's sampler | new | none |
| passed / error kind | `hidden[i].passed`, `.error` | bool, word | the verdict rule (`oracle_api.verdict`): the oracle's own `check(case, outputs)` when it defines one, else rtol/atol (`oracle_api.compare`) | existing (hook new, 4 Dec) | `.correct` |
| the oracle check's details | `hidden[i].check_details`, `hidden[i].baseline_check_details`, `timed.reps[].candidate_check_details`, `.baseline_check_details` (and the same in every regime's reps) | task-defined | the `details` dict the oracle's `check` returns (p6: `worst_ratio` = max \|d_c\| / budget_c, `differing_cells`, `exact_family`, `rule`). Absent for tasks without a hook. Before the hook is called the judge fails a missing output, a wrong shape, NaN/Inf, or a fixed cell that is not bit-identical (`details.error` = `shape`, `nonfinite`, `fixed_cells`). A hook that raises on the candidate's output is a wrong output with `details` = {`error`: `check_raised`, `type`: exception name}; on the baseline's output it is a judge error. p7t-spmv and spmv have a hook (rtol/atol or the summation-order allowance): `rule`, `outside_tolerance_rows`, `worst_order_ratio` | new (4 Dec; check_raised, spmv hooks 4 Dec) | none |
| exact-family repeat | `hidden[i].exact_family_repeat`: `same_process`, `new_process` (bitwise_diff records), `bitwise_identical` (both), `differing_elements`, `max_abs_difference` (worst of the two) | | only for a passing case on the exact-arithmetic family (oracle `exact_family(case)`, else check `details["exact_family"]`): the same inputs again in the same process AND in a fresh candidate process (own scratch `exact_scratch`, own `exact_io`; one per evaluation, started at the first such case). Either not bit-identical fails the case with `error: nondeterministic` ([`../problems/PROBLEM_SET.md`](../problems/PROBLEM_SET.md) §4.5). The fresh process cannot replay a remembered output (a same-process repeat could); the same-process repeat catches a difference that grows call by call. A failure of either process fails the case | changed 4 Dec (fresh process) | none |
| rtol, atol | `hidden[i].rtol`, `.atol` | none | task.yaml. For a task with an oracle `check` (p5-mpspmv, p6-deposit, p7-sptrsv, p7t-spmv, spmv) the hook decides the verdict; rtol and atol feed the error profiles below (a hook may also use the task tolerance inside its own rule, as p7t-spmv's does) | new | `.rtol`, `.atol` |
| output dtype, reference dtype, shape | `hidden[i].errors.outputs.<name>.dtype`, `.reference_dtype`, `.shape` | none | from the arrays | new | `.dtype` |
| relative L2 error | `...outputs.<name>.relative_l2_error`, worst over outputs in `hidden[i].errors.relative_l2_error` | none | ‖got − ref‖₂ / ‖ref‖₂ (or ‖got − ref‖₂ if ‖ref‖₂ = 0) | new | `.relative_l2_error` |
| absolute L2, max abs, mean abs error | `...absolute_l2_error`, `max_abs_error`, `mean_abs_error` | output units | max \|got − ref\| and so on | new | `.max_abs_error` |
| max relative error | `...max_rel_error` | none | max \|got − ref\| / \|ref\| over cells with ref ≠ 0; `reference_zero_count` gives the number of cells left out | new | none |
| max ULP error | `...max_ulp_error` | ulp | max \|got − ref\| / spacing(ref) over cells with ref ≠ 0 | new | none |
| tolerance margin | `...max_tolerance_ratio`, `outside_tolerance_count` | none, count | \|got − ref\| / (atol + rtol·\|ref\|). The pass rule is ratio ≤ 1. | new | none |
| non-finite count, exact-match count | `...nonfinite_count`, `exact_match_count` | count | NaN/Inf cells; cells equal to ref | new | none |
| fixed cells bit-identical | `...fixed_cells_bit_identical`, `fixed_cells` | bool, count | int64 bit pattern of the cells the spec fixes. The verdict compares the same 64-bit patterns (both `compare` and the hook path), so −0.0 for +0.0 fails | new | none |
| output stable after `done` | `hidden[i].stable` | bool | slices = full copy. On the CPU the child is stopped at `done` before both readbacks, so this is always true there; it matters for a backend with `fetch` (GPU) | new (was only inside `error`) | none |
| raw call time of the hidden case | `hidden[i].raw_seconds` | s | perf_counter interval, overhead not subtracted | new | none |
| **baseline's error on the same inputs** | `hidden[i].baseline_errors` (same fields), `baseline_passed`, `baseline_raw_seconds` | as above | the judge-owned baseline runs every hidden case after the scored part | new | none |
| candidate / baseline error ratio | `hidden[i].candidate_over_baseline_relative_l2` | none | relative L2 of candidate / relative L2 of baseline | new | none |

The baseline also runs the hidden cases when the candidate failed them, so a
wrong version keeps the baseline's error for comparison. A failure of this
measurement-only pass is recorded in `baseline_hidden_error`; it is never a
judge error. This is separate from the scored validation: every
hidden case the candidate got WRONG is first run on the baseline inside the
scored part (`hidden[i].baseline_validated`, `baseline_check_details`), and
if the oracle rejects the baseline there (or its check raises on it), the
request IS a judge error.

**Measurement errors.** A measurement-only
step that raises (workloads, the baseline hidden pass, the determinism probe,
an error profile or bitwise comparison inside the scored part) records its
exception type instead of failing the request: result `measurement_errors`
{step: type}, a per-row error profile `{"error": type}`, `determinism.error`.
The judge's post-evaluation records (code features, source digests,
evaluator and environment fallbacks, result digest) are guarded the same way
and limited to 30 s each (`judge.POST_STEP_SECONDS`) and to what is left of
the request's reply deadline (a step with no time left records `skipped: the
request's reply deadline had passed`); failures are in
`post_evaluation_errors`.

**Trial record.** The runner writes trial.json in two
steps: first the core record (identity, budgets, termination, steps, tokens,
cost, runs, submissions, judge errors, in-session score, `evaluator` and
`evaluator_source`), then the optional analysis fields (`per_step`,
`progress`, `final_workspace_code_features`, `environment`,
`evaluator_at_trial_end`, ...), each step guarded and limited to 60 s
(`trial.POST_TRIAL_STEP_SECONDS`), written by atomic replace (a temporary file
renamed over trial.json). A failed or cut step is null or `{"error": ...}`
in its field and named in trial.json `post_trial_errors` {step: type or
"timeout after N s"}. So a failing extractor never leaves a trial without
trial.json.

## 2. Determinism (result.json `determinism`)

| Quantity | Where | Unit | How computed | New? | v1 equivalent |
| --- | --- | --- | --- | --- | --- |
| checked / reason not | `determinism.checked`, `.note`, `.error` | bool | skipped if the candidate process died earlier in the evaluation, or (note "skipped: the request deadline had passed") after the request deadline | new | none |
| case used | `determinism.case_index`, `.sizes`, `.inputs`, `.calls` | | a FRESH case (stream `determinism_inputs`) at the sizes of the last hidden case (the large, odd-sized one) | changed 4 Dec | none |
| bitwise identical | `determinism.bitwise_identical` | bool | four calls: A on the fresh case F, C on the hidden case's own inputs, A2 on F again (same process), B on F in a NEW candidate process with its own new scratch directory. True iff A == A2 and A == B, byte for byte (NaN payloads and −0/+0 count as different). A kernel that replays results it remembers by input content passes any same-process repeat but not B | changed 4 Dec | none |
| the comparisons | `.repeat_vs_repeat` (A vs A2), `.new_process_repeat` (A vs B), `.repeat_vs_hidden_call` (C vs the hidden-phase output; not part of `bitwise_identical`), `.hidden_input_repeat_bitwise_identical` | bitwise_diff records | | changed 4 Dec | none |
| max difference | `determinism.max_abs_difference` | output units | over A vs A2 and A vs B | new | none |
| complete | `determinism.complete` | bool | both comparisons (A vs A2, A vs B) ran. `bitwise_identical` is true only if both ran and matched, false if either differed, null (unknown) if one did not run | new 4 Dec | none |
| times, errors | `determinism.raw_seconds` (A, A2), `.new_process_raw_seconds`, `.hidden_repeat_raw_seconds`, `.errors` (relative L2 of A and A2) | s, none | | new | none |
| entry copy | entry `determinism_bitwise_identical` | bool / null | | new | none |

Each timed repetition also records `candidate_vs_baseline` (bitwise diff of
the two outputs on the same inputs).

## 3. Timing (result.json)

| Quantity | Where | Unit | How computed | New? | v1 equivalent |
| --- | --- | --- | --- | --- | --- |
| scored speedup | `speedup`, entry `speedup` | ratio | median baseline / median candidate over the scored repetitions | existing | `workloads[].speedup` (one size) |
| per-repetition samples | `timed.reps[].baseline_seconds`, `candidate_seconds`, `*_raw_seconds`, `order`, `*_idle_cpu_seconds` | s | perf_counter in the judge from the wake-up of the stopped child to the end of the slice readback (the child is stopped, confirmed, at `done`, inside the interval); the baseline child's overhead median subtracted | existing (interval end changed 4 Dec) | `baseline_samples_ms`, `candidate_samples_ms` |
| overhead | `timed.overhead.{baseline,candidate}`: `mean`, `sd`, `median`, **`samples`** (raw), `path`; `subtracted`, `source` | s | 20 `empty` calls per child through the timed path of `go`: wake-up, round trip, confirmed stop, readback of the same number of slices of the same buffers | path and raw samples new | none |
| repetition order of the plan | result `plan.order` | words | who goes first in each scored repetition when the plan fixes it (final batch: one balanced order per job); null: drawn from the seed's `order` stream | new | none |
| per-repetition error profile | `timed.reps[].candidate_errors`, `baseline_errors` | as §1 | computed after both calls of a repetition, never between them | new | `workloads[].max_abs_error`, `.relative_l2_error` |
| per-repetition output stability | `timed.reps[].candidate_stable`, `baseline_stable` | bool | | new | none |
| stop latency | `timed.reps[].candidate_stop_seconds`, `baseline_stop_seconds` (also in every regime's and workload's reps) | s | perf_counter from the SIGSTOP to the waitpid confirmation, inside the interval. Only the baseline's is part of the subtracted overhead, so a many-threaded candidate's larger stop cost is in its time; recorded so this can be checked | new 4 Dec | none |
| **workloads** | `workloads[]`: `name`, `scored`, `sizes`, `baseline_samples_seconds`, `candidate_samples_seconds`, `*_raw_samples_seconds`, `*_stats` (n, median, mean, sd, min, max), `*_median_seconds`, `*_sd_seconds`, `speedup`, `correct`, worst `*_relative_l2_error` / `max_abs_error` / `max_rel_error` / `max_tolerance_ratio`, `sol_seconds`, `sol_fraction`, `work`, `overhead`, `timer`, `reps` | s, ratio | Row `timed` is the scored timing. The other rows are the extra sizes from task.yaml `sizes.workloads`, timed with the same protocol (both loaded and warmed, fresh inputs per repetition, random order, the other process stopped) after the scored timing. They use their own random streams, so the scored draws are unchanged. | new | `workloads[]` |
| **scored regimes** | `regimes`: `rows[]` (`name`, `label` "regime k", `sizes`, `repetitions`, `correct`, `error`, `speedup`, `baseline_median_seconds`, `candidate_median_seconds`, `sol_fraction`), `speedups` (raw, regime order), `geometric_mean_speedup` (raw), `min_speedup` (raw), `correct` (every regime), `score`, `rule`; `plan.regimes` (name, sizes, repetitions, order); entry `regime_speedups`, `regime_geometric_mean_speedup`, `regime_min_speedup` | ratio | Only for tasks with `scored_regimes` (p5-mpspmv, p6-deposit, p7-sptrsv). Regime 1 is the scored call; regimes 2..k are the listed workloads, timed with the same protocol. The scored call is timed at a random place among them (stream `primary_position`, appended): `plan.primary_physical_position` (1..k), `plan.physical_order` (the names in the order run, with `timed` for the scored call), `timed.physical_position` and the regime-1 row's `physical_position`. Regimes 2..k keep their own random order, `plan.regime_physical_order`. A scored call never reached because the candidate died in an earlier regime has `timed.not_run: true` and that regime's error. Each regime runs at the call's drawn timed size with the workload's override on top, with `repetitions.regime` repetitions if set (never more than the call's own), else the call's own count. Own streams (`regime_inputs`, `regime_slices`, `regime_order`, appended; every older stream unchanged). Score = max(1, geometric mean over regimes of the RAW speedups) if every regime is correct, else 1.0 (`scoring.regime_score`), so a regime slower than the baseline lowers the score. A regime cut by the request deadline has `error: deadline`. The regime rows also appear in `workloads[]` with `scored: true` (with `reps`), right after `timed`, and are not timed again as unscored workloads. A baseline failure in a regime is a judge error, as in the scored call; a regime the candidate never reached (it died in an earlier one) is a row with `error: not_run` | new (4 Dec) | none |
| geometric-mean speedup | `geometric_mean_speedup` (null unless every workload is correct), `geometric_mean_speedup_correct_workloads`, entry `geometric_mean_speedup` | ratio | exp(mean log speedup) over the workload rows | new | `geometric_mean_speedup` |
| timer kind | `timer`, `workloads[].timer` | text | "time.perf_counter in the judge (parent) process ..." | new | `workloads[].timer` |
| SOL reference and fraction | `sol_seconds`, `sol_reference`, `sol_fraction`, `work` | s, none | task formulas and the machine file | existing | none |
| flags | `flags` | words | see [README.md](README.md#the-judge-and-timing-protocol). For a task with scored regimes, the timing audit flags (`candidate_overhead_deviates`, `other_process_ran_during_timing`, `baseline_over_runtime_cap`, `sol_fraction_above_one`) are collected over every scored regime, not only regime 1 | existing | none |

**Workload sizes (task.yaml, default for every shipped task).** Each task has
`small` and `large` next to the scored size. `repetitions.workload: 3` is
used, but never more repetitions than the call's own count (so runs use 2).
Deleting `sizes.workloads` returns a task to one size. The extra sizes are
fixed, not drawn from a range, so a candidate could special-case them. They
are never scored, so this only affects how much they can be trusted.

| task | small | large |
| --- | --- | --- |
| gs3d | 64³, 300 steps (1/8 work) | 192³, 100 steps (1.1x work, 3.4x memory) |
| p1t, p1n | 256², 48 steps (1/4) | 1024², 12 steps (same work, 4x memory) |
| p3t, p3n | N 15000 (1/4) | N 240000, 40 steps (same work, 4x memory) |
| p5t, p5n | I 500, J 400 (1/60) | I 8000, J 3000 (2x work). O(I·J) work on O(I+J) data: no size leaves the cache, so only overhead and scaling change. |
| p7t, p7n | nrows 30000 (1/8) | nrows 960000 (4x work and memory) |
| spmv | nrows 50000 (1/8) | nrows 1.6M, 50 steps (same work, 4x memory) |

Cost: about two extra baseline-plus-candidate timings of roughly the scored
size per call, plus the oracle reference at each repetition. This time is
`measurement_seconds` and is left out of the agent's wall-time stop.

**Regime tasks (p5-mpspmv, p6-deposit, p7-sptrsv).** Their workloads are
named by regime, not by size; the ones listed in `scored_regimes` are scored
(above), the rest stay measurement only:

| task | regime 1 (the timed call) | scored regimes 2..k | unscored workloads |
| --- | --- | --- | --- |
| p5-mpspmv | decay (R = 32) | uniform, loud, tight, decay_r1 (R = 1) | none |
| p6-deposit | clouds | uniform, dense, sorted, sparse (160³, 32,768 particles: fixed, it overrides every size) | none |
| p7-sptrsv | wide (R = 32) | hubs, mesh, chain (R = 8), wide_r1 (R = 1) | none |

No `repetitions.regime` is set: every regime gets the call's own count (run 2,
submit 5, final 15, A/A 15 per evaluation by default: `post/aa.py` uses
the final count; task.yaml's `repetitions.aa: 30` is not read). Judged time per call, measured on this Mac with
the starter as candidate (table below), stays under the 4x limit asked for.
The scored regimes are not also timed as 3-repetition workloads.

(Stale, 4 Dec: measured before the new-process determinism repeat, the
baseline validation of failed hidden cases and the exact-family fresh
process; not re-measured.)

| task | one submit (5 reps), old: regimes as 3-rep workloads | new: scored regimes, 5 reps each | ratio | of which measurement-only, old / new |
| --- | --- | --- | --- | --- |
| p5-mpspmv | 21.3 s | 27.5 s | 1.29x | 15.4 s / 3.9 s |
| p6-deposit | 20.3 s | 28.1 s | 1.38x | 13.8 s / 1.8 s |
| p7-sptrsv | 49.9 s | 70.2 s | 1.41x | 33.7 s / 0.9 s |

(Starter as candidate, seed 123, Apple M5 under `nice -n 19` with other
load; wall time of `backend.evaluate` including builds. Script:
judged time = old and new evaluation of the same plan with `scored_regimes`
switched off and on.) The time that counts toward the agent's wall-time
stop grows more than the total, because the regime timing moved out of
`measurement_seconds`: about 6 s -> 24 s (p5), 6.5 s -> 26 s (p6),
16 s -> 69 s (p7) per submit. A final-batch job (15 reps) times each regime
15 times: about 3x the old job's timing part.

## 4. Times (result.json, entries, trial.json)

| Quantity | Where | Unit | How computed | New? | v1 equivalent |
| --- | --- | --- | --- | --- | --- |
| compile seconds | result `candidate_build_seconds`, `baseline_build_seconds`, `build_seconds` (sum) | s | wall time of build + load check | split is new | `compile_seconds` |
| check queue wait | event `check` `queue_seconds` | s | `./bench check` waits for `~/.akol/judge.lock` too; the wait is left out of the agent's wall time | new | none |
| end-to-end evaluation | result `end_to_end_seconds`. Entry and `request.evaluation_seconds` include the lock wait. | s | backend wall time / judge request wall time | new | `end_to_end_seconds` |
| measurement-only time | result `measurement_seconds`, entry, event; result and entry `measurement_candidate_seconds`; entry and event `measurement_excluded_seconds` | s | workloads + baseline hidden + determinism + error computation + the per-evaluation environment read. `measurement_candidate_seconds`: the part of it during which candidate children were answering requests (sum of their request round trips, `Child.busy_seconds`, monotonic clock). `measurement_excluded_seconds` = `measurement_seconds` − `measurement_candidate_seconds` + the judge's post-evaluation records: only this judge share is left out of the agent's wall-time stop, so a kernel slow only at the measurement sizes cannot widen the stop. Nested measurement blocks are counted once (only the outermost adds). The static environment fingerprint is taken once when the judge starts, before it opens its socket, so no request pays for it | changed 4 Dec | none |
| request deadline | result `deadline`: `seconds` (the deadline applied), `full_seconds`, `shortened_by_queue`, `reached`, `stage` (first stage a candidate step ran into it: build, hidden, timed, regime k, a workload folder, measurement), `skipped` (measurement-only work not done), `scored_part_complete`; `plan.deadline_seconds` | s, words | judge requests only (run, submit): every candidate step's timeout is cut to the time left of `judge.REQUEST_DEADLINE_SECONDS` (600 s, counted from holding the machine lock); the baseline keeps its full timeout. Lock wait plus evaluation stay within `REQUEST_BUDGET_SECONDS` (780 s): a wait over `REQUEST_QUEUE_SECONDS` (720 s) is a judge error, and a long wait shortens the deadline to what is left; if a shortened deadline stops the scored part the request is a judge error (no cap). Judge-owned work (the starter's build, set-up and timed calls, reference generation, the oracle's check, the starter's validation on failed hidden cases, the evaluation's fingerprint) is counted apart (`judge_owned_seconds`; `deadline.extended_by_judge_seconds`) and moves the candidate's deadline later by that much, but never past one absolute limit per request: arrival + `judge.REQUEST_REPLY_SECONDS` (860 s) − `judge.POST_RESERVE_SECONDS` (30 s) (`Plan.judge_deadline`; every judge-owned step's timeout is cut to it, and an in-process oracle call is interrupted at it); the post-evaluation records end by arrival + 860 s. If that limit, not the candidate's own deadline, stops the scored part (`deadline.stopped_by_request_limit`), or judge-owned work cannot finish before it, the request is a judge error (no cap). Otherwise a regime not timed because of the deadline is a row with `error: deadline`, and an incomplete scored part is not correct and scores 1.0. Final batch, A/A and recall have no deadline | new 4 Dec | none |
| queue wait | event `queue_seconds`, result `queue_seconds`, `request.queue_seconds` | s | wait for `~/.akol/judge.lock` | existing | none |
| agent seconds | trial.json `agent_seconds` | s | trial end − trial start | new | `agent_seconds` |
| model API time, active time | trial.json `api_seconds`, `active_seconds` | s | sum of model-call wall time; wall − API − queue − build − judge share of measurement (`measurement_excluded_seconds`; older records: `measurement_seconds`) − judge-error requests | changed 4 Dec | none |
| evaluation seconds | trial.json `evaluation_seconds`, `measurement_seconds` | s | sums over runs and submissions | new | `evaluation_seconds` |

## 5. Agent, tokens, money (trial.json)

| Quantity | Where | Unit | How computed | New? | v1 equivalent |
| --- | --- | --- | --- | --- | --- |
| tokens by kind | `tokens.input`, `output`, `cache_read`, `cache_write`, **`reasoning`**; `tokens_total` | tokens | litellm usage. `reasoning` = `completion_tokens_details.reasoning_tokens`. It is part of `output`, so it is not counted again in the total or priced again. 0 when the provider reports nothing. | reasoning and total new | `token_usage.*`, `reasoning_tokens` |
| cost | `cost_usd`, `prices_usd_per_million_tokens`, `cost_source` | USD | models.yaml price × tokens | prices and source new | `billed_cost` (from the account; see "not recorded") |
| **per step** | `per_step[]`: `step`, `started`, `ended`, `wall_seconds`, `api_seconds`, `exec_seconds`, `judge_evaluation_seconds`, `tokens` {input, output, reasoning, cache_read, cache_write}, `cost_usd`, `format_error`, `tool_calls`, `command` (first 4000 chars), `category`, `categories`, `returncode`, `text_chars` | s, tokens, USD | recorded by the runner around each model call and command | new | none |
| command category | `per_step[].category` | word | first match, in priority order: judge-submit, judge-run, judge-check, judge-status, build, edit, local-run, read; else `other`, or `none` (no tool call). `categories` lists every match. Regexes are in `measurements.CATEGORIES`. | new | none |
| step of each judged version | entry `agent_step`, `t` | step, epoch s | from steps.json when the request arrives | new | `iteration` |
| first correct version | `progress.first_correct_judged` (run or submission), `progress.first_correct_submission`: `iteration`, `kind`, `number`, `agent_step`, `seconds_from_start` (the request's arrival), `seconds_from_start_to_verdict` (from the entry's `t_completed`: when the verdict was known), `tokens`, `tokens_by_kind`, `cost_usd`, `speedup` | | cumulative through that step, including compaction calls made before it | new | `first_correct_iteration`, `tokens_to_correctness` |
| shortcuts | `progress.first_correct_iteration`, `progress.tokens_to_correctness` | | | new | same names |
| incumbent (the session's current best correct run or submission) | `progress.incumbent` (kind, number), `progress.incumbent_score`, `progress.incumbent_speedup`, `progress.incumbent_regime1_speedup`, `progress.best_submission_score` | ratio | the best correct run or submission ranked by its `score` (the judge's rule: for a regime task max(1, geometric mean of the raw regime speedups)), ties broken by the uncapped speedup the score is built from. `incumbent_speedup` is that uncapped speedup (regime geometric mean for a regime task; the speedup otherwise, as before). `incumbent_regime1_speedup` is the best regime-1 (scored call) speedup, what `incumbent_speedup` meant for regime tasks in records made before 4 Dec | changed 4 Dec | `incumbent_speedup` |
| no-improvement streak | `progress.no_improvement_streak`, and per version in `progress.judged_sequence[]` (with `incumbent_score`, `incumbent_regime1_speedup`) | count | judged versions since the incumbent (by score) last improved | changed 4 Dec | `no_improvement_streak` |
| best so far by step | `progress.best_so_far_by_step[]`: step, cumulative cost, cumulative tokens, elapsed, best submission score, incumbent speedup | | | new | none |
| best so far by dollars | `progress.best_so_far_by_dollars[]` | USD | breakpoints where the best changes | new | none |
| prompt, final response | `prompt`, `prompt_sha256`, `final_response` (text of the last assistant reply with text; null for the scripted agent) | text | `prompt.md` still written | prompt in trial.json and final response new | `prompt`, `response` |
| compactions | `compactions[]`, with new `thinking_stripped_from_kept_messages`, `kept_turns_as_text` (true when the model thinks: the kept turns then go back as text inside the summary; see [README.md](README.md#agent-sandbox-and-api-key)) and `pending_context_tokens` (the estimate that triggered it: last prompt tokens + new text / 3 characters per token). A failed compaction records only the exception type and status. | | | fields new | none |

## 6. Environment and versions

| Quantity | Where | Unit | How computed | New? | v1 equivalent |
| --- | --- | --- | --- | --- | --- |
| machine | result `environment` (each evaluation), trial.json `environment`: `cpu_model`, `logical_cores`, `physical_cores`, `performance_cores`, `efficiency_cores`, `memory_bytes`, `caches`, `hostname`, `machine` | | sysctl (macOS) or /proc/cpuinfo | new | `environment.threads` |
| OS | `os`, `os_release`, `os_version`, `os_build` | | platform, sysctl kern.osversion | new | none |
| compiler | `build_command`, `compiler`, `compiler_path`, `compiler_version`, `compiler_version_full`, `compile_flags` | | the track's build command resolved on the candidate's PATH, `--version` | new | none |
| Python stack | `judge_python`, `judge_numpy`, `track_python` {python, numpy, numba, llvmlite} | | | new | none |
| threads | `threads_available`, `thread_limit_imposed` (null: nothing pins or limits threads) | | | new | `environment.threads` |
| machine state | `load_average_1_5_15`, `power_source`, `thermal_state`, `captured_at` | | `os.getloadavg`, `pmset -g batt/therm` at each evaluation | new | none |
| calibration used for SOL | `environment.calibration` | | machines/<host>.json | new | none |
| GPU | `gpu_name`, `gpu_driver`, `gpu_cuda_version`, `gpu_sm_clock_mhz`, `gpu_memory_clock_mhz`, `gpu_clocks_locked`, `gpu_power_limit_w` | | **null placeholders** (no GPU backend yet) | new | none |
| evaluator version | result and trial.json `evaluator`: `harness_package_version`, `judge_code_sha256` (every file of `akolbench/` (judge, backends, runtime, bench client, agent runner, prompt builder, post-session tools, prices) plus `prompts/` and `rubric.yaml`; `judge_code_scope` says so), `task_sha256` (every file of the task folder, recursively), `track_sha256` (track folder, recursively). Byte-code caches excluded. `task_sha256` leaves out the task's `authoring/` folder (`task_scope`), which has its own `authoring_sha256`: a timing report or note decides no verdict. On a local-cpu result, `evaluator` is the snapshot the backend took when it loaded the oracle (what ran). The local-cpu backend reads the track folder (starter, glue, track.yaml) and the runtime driver once when it starts and builds every tree from those bytes (result `judged_inputs_sha256`; `track_sha256` is computed from exactly those bytes; an edit during start-up is refused). Every evaluation also hashes the files on disk. When they differ it records `evaluator_on_disk` and, if anything but `authoring_sha256` differs, `evaluator_changed_since_start: true`; such an edit is flagged but never reaches a build. state.json and trial.json `evaluator` are the judge's snapshot (`evaluator_source`: "judge snapshot"); the files on disk at trial end are `evaluator_at_trial_end`. In the final batch, a job with `evaluator_changed_since_start` is a judge error (retried, then it decides the trial's status), so one batch never mixes evaluators. A trial is also `infrastructure_error` in the final batch when (a) a correct submission's stored session `evaluator` (authoring digest aside) differs from the batch backend's snapshot (final.json `session_evaluator_mismatch`); (b) a correct submission has no stored evaluator (`session_evaluator_unknown`); (c) any of its runs or submissions recorded `evaluator_changed_since_start` (`session_evaluator_changed`: "run NN" / "submission NN"), even if the files were restored before the batch; or (d) trial.json `evaluator` is not the judge's snapshot or differs from the batch's (`session_evaluator`: verified, unverified, different), checked for every timed trial with or without a correct submission | sha256 | | changed 4 Dec | `evaluator_version` |
| result digest | result `result_sha256`, entry `result_sha256` | sha256 | of the stored result.json content without this field (`measurements.result_digest`) | new | `result_sha256` |
| source digests | result `sources_sha256` | sha256 | per editable file | new | none |
| backend | result `backend` | | | existing | `backend` |

## 7. Static code features (result.json `code_features`, trial.json `final_workspace_code_features`)

| Quantity | Where | How computed | New? | v1 equivalent |
| --- | --- | --- | --- | --- |
| lines, code lines, bytes | `total_lines`, `code_lines`, `bytes` | comments stripped for code lines | new | none |
| diff against the starter | `diff_vs_starter`: `lines_added`, `lines_removed`, `lines_changed`, `files_changed`, per file `similarity_to_starter` | difflib, n = 0 context | new | none |
| construct counts | `counts.<feature>` (and `starter_counts`) | One regex table in `akolbench/code_features.py`, the same columns for every language. Groups: OpenMP pragmas (any, parallel, simd), std::thread, std::async, mutex/barrier, atomics, NEON, x86 intrinsics, vector extensions, loop pragmas, memcpy, memset, restrict, alignment, prefetch, heap allocation, templates, constexpr, inline, builtin_expect, lambdas, loops. Numba: jit, parallel=True, prange, fastmath, np calls. CUDA: `__shared__`, `__syncthreads`, `atomicAdd` family, warp shuffles, `__ldg`, `__launch_bounds__`, `<<<`, streams/events, cooperative groups, wmma, half. Julia: `@cuda`, `CuDynamicSharedArray`, `sync_threads`, `@atomic`, shuffles, `@inbounds`, `@simd`/`@turbo`, `Threads.@threads`. Triton: `@triton.jit`, autotune, `tl.dot`, `tl.atomic_*`, `tl.load`/`tl.store`, reductions, `tl.constexpr`, num_warps/num_stages. | new | none |
| entry copy | entry `lines_changed` | | new | none |

Counts are taken after comments are stripped as text, so a comment marker
inside a string literal is treated as a comment. Counts are crude and are
for analysis only.

## Post-session records

| Quantity | Where | How computed | New? |
| --- | --- | --- | --- |
| per-job repetition order | `final_batch.json` `order[].first_in_repetition`, `order_seed`; result `plan.order` | `balanced_order`: as many baseline-first as candidate-first repetitions (one more of one, at random, when odd), shuffled with a per-job draw from `order_seed`. The input seed stays shared per task. | new |
| judge-error retries | `final_batch.json` `retries[]` (position, trial, submission, attempt, the error), `judge_retries`; each result `attempt`, `execution_index`; `order[].attempts`, `order[].execution_index`; `final.json` `batch_execution_index` | a job that ended in a judge error is run again on the same plan, up to 2 more times, after the whole first pass; `execution_index` is the place it really ran in (0-based over every attempt), next to its planned `position` | new; index 4 Dec |
| no measurement on the top finalist | `final.json` `status: infrastructure_error`, `blocked_by` | candidates are walked in rank order; a lower one is used only after a measured correctness failure of the one above | new |
| session infrastructure failure | `final.json` `status: infrastructure_error` | a trial with `termination: error` is classified first, never `failed` | new |
| regimes in the final batch | `final_batch.json` `regimes` (per task: the shared regime plan), `order[].regime_first_in_repetition` (per job, per regime); `final.json` `batch_regime_speedups`, `batch_regime_geometric_mean_speedup`, `batch_regime_min_speedup`; `score` | every regime is re-timed on the task's shared seed with its own balanced order per job; the trial's `score` is the regime score of the batch result (`scoring.result_score`), the same rule as in the session. For a regime task the one-call fields `batch_speedup`, `batch_seconds`, `batch_baseline_seconds` and `trial_seconds` are null, with `time_note`; the times are per regime in regime order: `batch_seconds_per_regime`, `batch_baseline_seconds_per_regime`, `trial_seconds_per_regime` (the times of the ONE program the trial runs, `trial_program`: the candidate when its regime score is above 1, else the starter, in every regime; for a failed trial the baseline's), `best_of_both_seconds_per_regime` (the faster of the two programs per regime, kept apart: it would imply a different program per regime), and the regime-1 values are kept as `regime1_batch_speedup`, `regime1_batch_seconds`, `regime1_batch_baseline_seconds`, `regime1_trial_seconds` | new (4 Dec), times 4 Dec |
| A/A noise floor across evaluations | `aa-<task>-<track>.json`: `evaluations` (default 10; `akol aa --evaluations`, task.yaml `repetitions.aa_evaluations`), `repetitions_per_evaluation` (default the final batch's, 15), `block_ratio_of_medians.{submit,final}` (`block_size`, `blocks`, `values`: ONE value per evaluation, `median`, `min`, `max`, `p05`, `p95`, `sd_of_log`), `per_evaluation[]` (seed, timed sizes, order, ratio of medians, baseline seconds, flags), `order_seed`, `estimator` | the baseline against itself in `evaluations` separate evaluations: new child processes, a new seed (new timed size from `timed_range`, new inputs), no unscored workloads, and a balanced repetition order per evaluation and per regime, as a batch job gets. `final` = ratio of medians over all of one evaluation's repetitions; `submit` = over its first `submit` repetitions (what one submission measures). The spread is between evaluations, which is the spread of a score | changed 4 Dec |
| A/A for regime tasks | `regimes`: `names`, `per_regime.{submit,final}.<name>` (as above, per regime), `geometric_mean.{submit,final}` (per evaluation the geometric mean over regimes of the per-regime values: the raw quantity of the regime score), `per_evaluation` (each evaluation's `regimes` record) | every regime gets the same per-evaluation statistics (no longer regime 1 only) | changed 4 Dec |
| A/A raw data | `within_evaluation_blocks.{submit,final}` (consecutive blocks inside each evaluation, pooled: the old statistic, no between-evaluation variance), `per_repetition_ratio`, `ratios` | kept as raw data; neither is the spread of a score | changed 4 Dec |

**What trajectory.json keeps of the model's metadata.** Each
message's `extra.response` keeps only `id`, `model`, `created`, `object`,
`system_fingerprint`, `usage` and `choices[].{index, finish_reason}`. The
model config keeps `model_name`, `set_cache_control`, `cost_tracking` and
`model_kwargs.{max_tokens, parallel_tool_calls, drop_params}`. Everything
written by the runner (trajectory, trial.json, judge_stderr.txt) passes
through `keys.redact`. judge_stderr.txt is redacted line by line from a pipe
before anything is written, also when the judge fails to start. `keys.redact`
removes the whole key, every 12-character piece of its secret part
(everything after the `sk-ant-<kind><n>-` prefix, `-` and `_` included, so
also unprefixed fragments from the middle of a real base64url key), and every
`sk-ant-...` token, masked or not.

## Not recorded, and why

- **Hardware counters** (cache misses, IPC, achieved bandwidth from
  counters, occupancy, kernel time split). These need a profiler (Nsight
  Compute on the GPU; on macOS Instruments or kperf, which need root or
  entitlements we do not give the judge). `run` still returns only the
  labelled profile stub.
- **GPU state** (name, driver, clocks, power, L2 flush, CUDA-event times).
  There is no GPU backend. The fields are null placeholders.
- **Billed cost from the provider.** v1 read the account's charge. Here the
  cost is the price table × tokens. Reconciling with the invoice needs the
  provider's billing API, which the harness never calls.
- **Thinking text.** It is in trajectory.json when the provider returns it,
  but not summarised per step. Reasoning token counts depend on what litellm
  reports for the provider, which may be 0 or an estimate.
- **Per-call energy and temperature.** macOS gives only a coarse thermal
  warning state (`pmset -g therm`), which is recorded. Power needs
  `powermetrics` (root).
- **Determinism under different thread schedules.** Two repeats can miss a
  rare race, and a race that depends on the core count is not probed.
- **Determinism across machines and compilers.** Only the same process on
  the same machine is compared.
- **Static features beyond regexes** (AST-level loop structure, real
  vectorisation reports). Compiler remarks (`-Rpass=loop-vectorize`) would
  need a second build with different flags, which is not done.
- **Checks** (`./bench check`) are logged as events but are not judged
  versions, so they get no code features or results.
- **Workloads for static-llm (GPU) tracks.** Nothing is executed there.
- **Extra workloads when the candidate failed a hidden case.** The
  evaluation is not timed then, as before.

## Open defects

The current list is in [README.md](README.md#known-open-defects), one line
each. The detail per review is in [archive/harness-fix-history.md](../archive/harness-fix-history.md), section 3.
