"""A scripted agent for tests: no model, a fixed list of shell commands.

It goes through the same sandboxed shell and the same step accounting as the
real scaffold, and writes its trajectory in the same shape, so the judge,
the records and the post-session tools are tested for real.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from ..shell import SandboxedShell
from ..measurements import TOKEN_KINDS, command_categories, command_category
from . import AgentResult, Budgets, ExcludedSeconds, StepHook


def run_fake_agent(
    script: list[str], prompt: str, shell: SandboxedShell, budgets: Budgets, trajectory_path: Path,
    on_step: StepHook, excluded_seconds: ExcludedSeconds,
) -> AgentResult:
    messages = [{"role": "user", "content": prompt}]
    termination, steps = "agent_done", 0
    per_step: list[dict] = []
    for command in script:
        if steps >= budgets.steps:
            termination = "step_limit"
            break
        steps += 1
        on_step(steps)
        started = time.time()
        output, code = shell.run(command)
        ended = time.time()
        per_step.append({"step": steps, "started": started, "ended": ended, "api_seconds": 0.0,
                         "exec_seconds": ended - started, "tokens": dict.fromkeys(TOKEN_KINDS, 0), "cost_usd": 0.0,
                         "format_error": False, "tool_calls": 1, "command": command[:4000],
                         "category": command_category(command), "categories": command_categories(command), "returncode": code})
        messages.append({"role": "assistant", "content": "", "extra": {"actions": [{"command": command}], "timestamp": time.time()}})
        messages.append({"role": "tool", "content": output, "extra": {"returncode": code, "raw_output": output}})
    trajectory_path.write_text(json.dumps({"messages": messages, "trajectory_format": "akol-fake"}, indent=2), encoding="utf-8")
    return AgentResult(termination=termination, steps=steps, cost_usd=0.0,
                       tokens={"input": 0, "output": 0, "cache_read": 0, "cache_write": 0, "reasoning": 0},
                       per_step=per_step, final_response=None, api_seconds=0.0)
