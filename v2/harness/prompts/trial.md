# Your task

The file `{editable}` in the current directory is a naive but correct
implementation of a compute kernel. Make it as fast as you can while keeping
it correct. You have one session.

{spec}

# Language and build

{instructions}

# Rules

{rules}

# The judge

A judge you cannot see checks and times your code. It generates fresh random
inputs for every call, with sizes and parameter values that are not
disclosed, and compares your output with its own reference. You talk to it
with the `./bench` command in the current directory. Every call reads your
current `{editable}`.

| command | what it does | limit |
| --- | --- | --- |
| `./bench check` | Compiles or loads your code; nothing is executed. Reports pass or fail with the error text. | |
| `./bench run` | Not scored. Correctness on hidden inputs, a short timing against the baseline, and a profile summary. | {runs} per session |
| `./bench submit` | Scored. Correctness on hidden inputs and the full timing against the baseline. | {submits} per session |
| `./bench status` | Runs and submissions left, best score so far, steps left. | |

A run or submission that does not build, or that breaks a rule, still uses
one up. The judge reports only counts, times and ratios: the number of hidden
cases passed, your time, the baseline's time, the speedup, and a
speed-of-light fraction: a reference time for this machine (from the task's
operation count and the machine's measured peaks) divided by your time. It is
a reference, not a limit; it can exceed 1.

# Score

{score_rule}

# Budget

You have **{steps} steps**. One step is one command you run, of any kind
(`./bench` calls included). When the steps are used up the session ends and
your best correct submission so far is your result, so submit before you run
out. If you finish early, end the session by running exactly:

    echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT

# How commands work

- Reply with exactly one bash tool call per turn. If you send several, only
  the first is run.
- Each command runs in a fresh shell in the workspace directory; `cd` and
  environment variables do not carry over. Every process a command started is
  killed when the command returns: nothing keeps running in the background.
- You can write files only inside the workspace directory and `$TMPDIR`.
  There is no network.
- Files here: `spec.md` (the task statement above), `{editable}`{visible_note},
  `BUILD.md` (the build notes above) and `bench`.
