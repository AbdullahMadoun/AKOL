"""The task prompt: one template for every task and track (design §8).

Only the specification, the track's build notes and the three numbers (step
budget, run cap, submission cap) change between trials. The number of checks
is not mentioned anywhere: that limit is not disclosed.
"""

from __future__ import annotations

from .taskspec import V2_ROOT, Task, Track

PROMPTS = V2_ROOT / "prompts"


def system_prompt() -> str:
    return (PROMPTS / "system.md").read_text(encoding="utf-8").strip()


SINGLE_CALL_SCORE = (
    "Your score for the session is the speedup of your best correct submission\n"
    "over the baseline (baseline time / your time). An incorrect submission counts\n"
    "as the baseline (1.0), and the baseline is always available to you, so the\n"
    "score is never below 1.0."
)

# Why (problem set section 2): on a task with scored regimes the score is
# not one speedup, and the agent must know the rule it is scored by. The
# number of regimes is stated (the feedback lists them anyway); what they are
# is not.
REGIME_SCORE = (
    "Each `./bench run` and `./bench submit` times your code on {count} hidden input\n"
    "regimes (the same function, different input sizes or distributions; which\n"
    "ones is not disclosed). The feedback lists the speedup per regime under the\n"
    "labels regime 1 to regime {count}, always in the same order. A submission is\n"
    "correct only if it is correct in every regime. Its score is the geometric\n"
    "mean over the regimes of the speedup in each regime, so a regime where you\n"
    "are slower than the baseline lowers it (the feedback also shows the lowest\n"
    "regime speedup); a score below 1.0 counts as 1.0. Your score for the session\n"
    "is the score of your best correct submission. An incorrect submission counts\n"
    "as the baseline (1.0), so the score is never below 1.0."
)


def score_rule(task: Task) -> str:
    if task.scored_regimes:
        return REGIME_SCORE.format(count=len(task.scored_regimes) + 1)
    return SINGLE_CALL_SCORE


# Why: built in one place so the runner, the recall check and the reviewers
# all show a model exactly the same statement of the task.
def build_prompt(task: Task, track: Track, steps: int) -> str:
    visible = "".join(f", `{name}` (read-only)" for name in track.visible)
    return (PROMPTS / "trial.md").read_text(encoding="utf-8").format(
        editable="`, `".join(track.editable),
        spec=task.spec_text.strip(),
        instructions=track.instructions.strip(),
        rules=(PROMPTS / "rules.md").read_text(encoding="utf-8").strip(),
        runs=task.caps["runs"],
        submits=task.caps["submits"],
        steps=steps,
        visible_note=visible,
        score_rule=score_rule(task),
    )
