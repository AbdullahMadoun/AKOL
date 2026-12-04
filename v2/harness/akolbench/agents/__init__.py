"""Agent runners. One interface, two implementations:

    mini   mini-SWE-agent, the study's only scaffold
    fake   a scripted list of shell commands, for tests

A runner drives one live session through a SandboxedShell and returns an
AgentResult. It reports each step through `on_step` (the judge shows "steps
left" from it) and stops at the step budget (binding) or at the dollar or
wall-time safety stops (the trial is then censored).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Budgets:
    steps: int  # binding budget S: one tool call per step
    max_usd: float  # safety stop; a trial it ends is censored
    wall_seconds: float  # safety stop on active time; censored
    max_output_tokens: int = 32000  # the same per step for every model, thinking included
    compact_at_tokens: int = 150_000  # context policy threshold T


@dataclass
class AgentResult:
    termination: str  # agent_done | step_limit | cost_stop | wall_stop | format_errors | error
    steps: int
    cost_usd: float | None
    tokens: dict[str, int]
    model_returned: str | None = None
    compactions: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    # Measurement only: one row per step (tokens, cost, times, command and
    # its category), the agent's last reply text, and time split.
    per_step: list[dict[str, Any]] = field(default_factory=list)
    final_response: str | None = None
    api_seconds: float | None = None
    active_seconds: float | None = None

    # Why: §10 treats trials stopped by a safety limit differently from
    # trials that used their step budget or chose to stop.
    @property
    def censored(self) -> bool:
        return self.termination in ("cost_stop", "wall_stop")


StepHook = Callable[[int], None]
# Seconds to leave out of the session's wall time (queue waits, builds).
ExcludedSeconds = Callable[[], float]
