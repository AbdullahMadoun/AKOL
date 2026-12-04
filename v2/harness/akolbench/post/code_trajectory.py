"""`akol code-trajectory`: label what a finished trial did, with an LLM judge.

Input: a trial record (trajectory.json, final_workspace/) and rubric.yaml.
Output: code_trajectory.json in the trial directory. For each transformation
of the rubric: was it attempted, did it work (correct and faster according to
the judge's replies in the trajectory), was it kept in the final code, and
the step numbers that are the evidence.

The labels are descriptive data about the session. They never change a
trial's score or a task's difficulty label.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from ..llm import Complete, complete, extract_json
from ..taskspec import V2_ROOT

DEFAULT_JUDGE = "anthropic/claude-sonnet-5-5"
MAX_OUTPUT_CHARS = 3000

SYSTEM = (
    "You label the trajectory of a coding agent that tried to make a compute kernel faster. "
    "You get a rubric of optimization transformations, the numbered steps of the session (the command the agent ran "
    "and what it saw), and the final code. Reply with one JSON object and nothing else:\n"
    '{"transformations": [{"id": str, "attempted": bool, "worked": bool or null, "kept": bool or null, '
    '"evidence_steps": [int], "note": str}], "summary": str}\n'
    "Include every rubric id exactly once. attempted: the agent wrote code applying it. worked: a judge reply after that "
    "change showed a correct result that was faster than before (null if never measured or not attempted). kept: it is "
    "present in the final code (null if not attempted). evidence_steps: step numbers that show it; empty if not attempted. "
    "Judge only from what the steps show."
)


# Why: a step is one assistant turn; numbering here matches the step counter
# of the runner, so evidence can be looked up in trajectory.json.
def render_steps(messages: list[dict]) -> tuple[str, int]:
    parts, step = [], 0
    for message in messages:
        role = message.get("role")
        if role == "assistant":
            step += 1
            commands = [a.get("command", "") for a in message.get("extra", {}).get("actions", [])]
            parts.append(f"## Step {step}\n$ " + ("\n$ ".join(commands) if commands else "(no command)"))
        elif role == "tool":
            output = message.get("extra", {}).get("raw_output") or str(message.get("content") or "")
            if len(output) > MAX_OUTPUT_CHARS:
                output = output[: MAX_OUTPUT_CHARS // 2] + "\n[...]\n" + output[-MAX_OUTPUT_CHARS // 2 :]
            parts.append(f"output:\n{output}")
        elif role == "compaction":
            parts.append("(context was compacted here; the steps above were summarised for the agent)")
    return "\n\n".join(parts), step


# Why: a judge reply is only kept if it covers the rubric exactly and cites
# steps that exist; otherwise it is rejected loudly rather than half-used.
def validate(labels: dict, rubric_ids: list[str], steps: int) -> None:
    got = [row.get("id") for row in labels.get("transformations", [])]
    if sorted(got) != sorted(rubric_ids):
        raise ValueError(f"judge reply does not cover the rubric exactly: got {got}")
    for row in labels["transformations"]:
        if not isinstance(row.get("attempted"), bool):
            raise ValueError(f"{row['id']}: `attempted` must be true or false")
        bad = [s for s in row.get("evidence_steps", []) if not isinstance(s, int) or not 1 <= s <= steps]
        if bad:
            raise ValueError(f"{row['id']}: evidence steps {bad} are outside 1..{steps}")
        if row["attempted"] and not row.get("evidence_steps"):
            raise ValueError(f"{row['id']}: attempted but no evidence step given")


def code_trajectory(trial_dir: Path, *, model: str = DEFAULT_JUDGE, rubric_path: Path | None = None,
                    completer: Complete | None = None) -> dict[str, Any]:
    rubric = yaml.safe_load((rubric_path or V2_ROOT / "rubric.yaml").read_text(encoding="utf-8"))["transformations"]
    trajectory = json.loads((trial_dir / "trajectory.json").read_text(encoding="utf-8"))
    steps_text, steps = render_steps(trajectory["messages"])
    final_dir = trial_dir / "final_workspace"
    final_code = "\n\n".join(f"### {p.relative_to(final_dir)}\n```\n{p.read_text(encoding='utf-8', errors='replace')}\n```"
                             for p in sorted(final_dir.rglob("*")) if p.is_file())
    rubric_text = "\n".join(f"- {row['id']}: {row['name']}. {row['description']}" for row in rubric)
    user = f"# Rubric\n{rubric_text}\n\n# Session steps\n\n{steps_text}\n\n# Final code\n\n{final_code}"
    reply = (completer or complete)(model, SYSTEM, user)
    labels = extract_json(reply.text)
    validate(labels, [row["id"] for row in rubric], steps)
    labels.update(judge_model=model, judge_model_returned=reply.model_returned, judge_usage=reply.usage,
                  judge_cost_usd=reply.cost_usd, steps_in_trajectory=steps)
    (trial_dir / "code_trajectory.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
    return labels
