# AKOL v2

AKOL asks whether LLM coding agents can optimize HPC kernels, and whether the programming language matters. v2 is the second version of the study. It sits next to the first study (v1, the Gray-Scott runs in the repository root), and it does not change any v1 file.

**Status on 4 Dec 2026:**
- the harness works and has passed independent review;
- three of the ten problems are built for CPU (C++);
- 151 agent sessions are in the record: 76 in a design that was dropped, and 75 in screening. 24 earlier Fable sessions that never reached the judge are not counted (`CHANGES.md` §2);
- the first differences between models are suggestive, not confirmed;
- nothing has run on a GPU yet.

## Main parts

| Part | Start here | Then |
|---|---|---|
| **Design**: what is asked, measured and how | [`DESIGN.md`](DESIGN.md) | [`docs/OVERVIEW.md`](docs/OVERVIEW.md), a one-page summary for outsiders |
| **Harness**: the judge, sandbox and agent runner | [`harness/README.md`](harness/README.md) | [`harness/MEASUREMENTS.md`](harness/MEASUREMENTS.md), every recorded field |
| **Problems**: the current set, the built tasks, and every earlier formulation | [`problems/README.md`](problems/README.md) | [`problems/PROBLEM_SET.md`](problems/PROBLEM_SET.md) (the set), `problems/proposals/` (full cards), [`harness/tasks/`](harness/tasks/README.md) (built tasks) |
| **Results**: what has been found and how firm it is | [`RESULTS.md`](RESULTS.md) | [`results/TABLES.md`](results/TABLES.md), all data tables |
| **History**: why things changed | [`CHANGES.md`](CHANGES.md) | [`archive/`](archive/README.md), older states: design draft, proposals, earlier task texts, reviews |
| **Working on it**: how to add a task, run a screen, write up | [`CONTRIBUTING.md`](CONTRIBUTING.md) | [`OPEN_WORK.md`](OPEN_WORK.md), what is open, in order |

**New to the project?** Read `docs/OVERVIEW.md` (10 minutes), then `DESIGN.md`, `RESULTS.md` and `CHANGES.md`.

## Folder layout

```
v2/
  README.md  DESIGN.md  RESULTS.md  CHANGES.md  CONTRIBUTING.md  OPEN_WORK.md
  harness/     the akolbench package, tasks/, tests/, scripts/
  problems/    the problem set, and an index of every formulation so far
  results/     sessions.jsonl (one line per session), recall/, TABLES.md and its scripts
  docs/        OVERVIEW.md, literature/ (unverified notes)
  gpu_probes/  toolchain checks on an L4 GPU for CUDA C++, CUDA.jl and Triton
  archive/     older states, kept for the record; not current
```

The current files describe the study as it is now. `archive/` keeps what was true earlier, so that every change in `CHANGES.md` can be checked against its source.

## Words used

| Word | Meaning |
|---|---|
| Session | One agent run on one task: a fixed number of steps (40 or 60), at most 10 test runs and 5 scored submissions. The code and records call it a **trial**. |
| Step | One model reply, including one with no valid command. |
| Starter | The correct but slow kernel the agent is given. The code calls it the **baseline**. |
| Expert | Our own best solution for a task. It is not an upper bound. |
| Regime | One hidden input family a task is timed on (for example clustered or already-sorted particles). Current tasks have 5. The code calls a regime a **workload**. `results/TABLES.md` defines them. |
| Speedup | Starter time divided by the agent's kernel time, from interleaved repetitions in the same evaluation. 2.0 = twice as fast; below 1.0 = slower than the starter. |
| Regime score | The geometric mean of a submission's regime speedups. Not floored. A session's regime score is that of its best correct submission. Used in all screen tables. |
| Harness score | What the harness reports during a session: max(1, speedup), or max(1, regime score) for a task with regimes. A failure counts as the starter's speed. Used in the signal-test and recall tables. |
| Study | One named batch of sessions; its records go to `harness/trials/<study>/`. |
| Signal test | The 3 Dec run of the dropped twin design (`CHANGES.md` §3). |
| Twin | A textbook task with one stated change that makes the memorized optimization wrong. The code marks twins `role: novel`. The twin folders `p1t…p7n` are numbered apart from the problem set P1–P10. |
| Screen 1–4 | The four screening runs of 4 Dec (`RESULTS.md`). Screen 4 is the last and largest. |
| Recall | One model call with no tools and no testing: how much of the result comes from memory. |
| Q1–Q3 | The group's three research questions: precision under an error bound, small and irregular shapes, races and rounding errors. |
| Astra | Our name for the second reviewer: an OpenAI GPT model run through the Codex CLI. |
| Haiku, Sonnet, Opus, Fable | Anthropic's Claude models Haiku 5.5, Sonnet 5.5, Opus 5.5 and Fable 5.2 (API ids such as `anthropic/claude-haiku-5-5`). |

**Noise.** Every timing so far is an in-session `submit` timing on one laptop with three sessions running at once. No noise floor has been measured under those conditions. Read the limits in `RESULTS.md` §5 before quoting a number.

## Reproduce

Regenerate the tables from the committed data (needs only Python 3):

```sh
cd v2/results && python3 make_tables.py
```

Run the harness tests. You need macOS (the sandbox uses `sandbox-exec`), the Xcode Command Line Tools (for `clang++`), `uv`, and Python 3.12:

```sh
cd v2/harness
uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python -e '.[dev]'
uv venv .track-envs/cpu-python --python 3.12 && uv pip install --python .track-envs/cpu-python/bin/python numpy numba
.venv/bin/python -m pytest -q      # no API calls; about 15 minutes
```

To run agent sessions, see `harness/README.md`, "How to run": API key, an example session on P5, and how to open a session's record. The raw session records (every step, code version and timing sample, about 100 MB) are not in the repository. `results/sessions.jsonl` was made from them by `results/export_sessions.py`, and the author can share them on request.

## Who made this

- **Author:** Abdullah Madoun (GitHub `AbdullahMadoun`). Questions go to the pull request or an issue.
- **How it was built:** the code and the documents were written by Claude Code agents (Claude Opus 5.5) under the author's direction.
- **How it was reviewed:** by fresh Claude Opus 5.5 contexts through the API, and by Astra, an OpenAI model. The Opus reviewers are the same model family as the builder; Astra is from a different vendor. See `archive/reviews/README.md`.
