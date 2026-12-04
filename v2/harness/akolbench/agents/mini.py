"""mini-SWE-agent as the study's scaffold.

mini-SWE-agent supplies the loop (query the model, run the bash tool call,
show the output) and the litellm client. This module adds what the design
fixes for every model alike:

  * bash commands run in the agent sandbox (SandboxEnvironment);
  * one tool call per step: if a reply holds several, only the first runs;
  * the step budget is binding; dollars and active wall time are safety stops;
  * a context policy: above T prompt tokens, older turns are replaced by a
    summary the same model writes from a fixed prompt (logged, not a step);
  * dollars from our own price table (litellm may not know a new model).

The model client runs in this process, outside the sandbox: it needs the API
key and the network. Only the commands the model issues are sandboxed.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import time
from pathlib import Path
from typing import Any

from minisweagent.agents.default import DefaultAgent
from minisweagent.exceptions import LimitsExceeded, Submitted
from minisweagent.models.litellm_model import LitellmModel

from ..keys import load_api_key, redact
from ..llm import PRICES, cost_of, usage_of
from ..measurements import TOKEN_KINDS, command_categories, command_category
from ..prompt import system_prompt
from ..shell import SandboxedShell
from . import AgentResult, Budgets, ExcludedSeconds, StepHook

FINISH_MARKER = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
KEEP_RECENT_TURNS = 3  # assistant turns (with their tool results) kept verbatim at a compaction
COMPACTION_ATTEMPTS = 3
# The pending context of the next request is estimated as the last request's
# prompt tokens plus the text added since, at this many characters per token
# (conservative: English and code run at about 3.5 to 4).
CHARS_PER_TOKEN = 3.0
# Retries of a failed model call: the scaffold's own policy (attempts from
# MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT, default 10; exponential wait from
# RETRY_WAIT_SECONDS up to 60 s), but logged by type and status only.
RETRY_WAIT_SECONDS = 4.0
log = logging.getLogger("akolbench.mini")

# What of a model's configuration and of each provider response is kept in
# trajectory.json. Everything else (headers, request echoes, provider
# diagnostics) is dropped before it is written.
MODEL_CONFIG_KEYS = ("model_name", "set_cache_control", "cost_tracking")
MODEL_KWARGS_KEYS = ("max_tokens", "parallel_tool_calls", "drop_params")
RESPONSE_KEYS = ("id", "model", "created", "object", "system_fingerprint", "usage")

# Tool output is truncated the same way for every model: head and tail.
OBSERVATION_TEMPLATE = """{%- if output.output | length < 10000 -%}
{"returncode": {{ output.returncode }}, "output": {{ output.output | tojson }}}
{%- else -%}
{"returncode": {{ output.returncode }}, "output_head": {{ output.output[:5000] | tojson }}, "output_tail": {{ output.output[-5000:] | tojson }}, "elided_chars": {{ output.output | length - 10000 }}}
{%- endif -%}"""

FORMAT_ERROR_TEMPLATE = (
    "{% if finish_reason is defined and finish_reason == 'length' %}"
    "Your reply was cut off at the output limit (max_tokens) before its tool call was complete. "
    "Split the work into smaller commands (for example, write a long file in several parts). "
    "{% endif %}"
    "Your reply did not contain a valid bash tool call ({{ error }}). "
    "Reply with exactly one bash tool call: {\"command\": \"...\"}. This reply used one step."
)

SUMMARY_PROMPT = (
    "The transcript below is the earlier part of your own working session on the task above. "
    "It will be removed from your context and replaced by your summary. Write that summary now, for yourself: "
    "what you tried (each change to the code and its measured result from the judge), what worked and what failed and why, "
    "the current state of the files, how many runs and submissions you have used, and what you planned to do next. "
    "Be specific and keep every number. Do not write code unless a snippet is essential."
)


class SandboxEnvironment:
    """mini-SWE-agent environment whose commands run in the agent sandbox."""

    def __init__(self, shell: SandboxedShell) -> None:
        self.shell = shell

    # Why: the same contract as mini's LocalEnvironment (output, returncode,
    # exception_info; raise Submitted on the finish marker), with the sandbox
    # and the clean environment in between.
    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        output, code = self.shell.run(action.get("command", ""))
        lines = output.lstrip().splitlines(keepends=True)
        if lines and lines[0].strip() == FINISH_MARKER and code == 0:
            raise Submitted({"role": "exit", "content": "", "extra": {"exit_status": "Submitted", "submission": ""}})
        return {"output": redact(output), "returncode": code, "exception_info": ""}

    # Why: mini's own environment puts os.environ into the template variables;
    # ours holds the API key, so only harmless facts are exposed here.
    def get_template_vars(self, **kwargs: Any) -> dict[str, Any]:
        return {"system": platform.system(), "machine": platform.machine(), **kwargs}

    def serialize(self) -> dict:
        return {"info": {"config": {"environment_type": "akolbench.agents.mini.SandboxEnvironment"}}}


def _safe_failure(error: BaseException) -> str:
    """The type and status of a failed call: never its text (a provider
    diagnostic or an echoed request can hold the credential or a piece of it)."""
    status = getattr(error, "status_code", None)
    return f"{type(error).__name__}" + (f" (status {status})" if isinstance(status, int) else "")


class PricedModel(LitellmModel):
    """LitellmModel that prices calls from akolbench/models.yaml and keeps token counts."""

    # Why: the scaffold's retry logs the exception text of every failed
    # attempt (tenacity's before_sleep_log) before the runner sees it, on the
    # runner's stderr. The same loop is run here with a log line that names
    # only the exception type and status. Same policy otherwise.
    def query(self, messages: list[dict[str, str]], **kwargs: Any) -> dict:
        from tenacity import Retrying, retry_if_not_exception_type, stop_after_attempt, wait_exponential, wait_none

        attempts = int(os.getenv("MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT", "10"))

        def before_sleep(state: Any) -> None:
            log.warning("model call failed: %s; retry %d of %d", _safe_failure(state.outcome.exception()),
                        state.attempt_number, attempts - 1)

        retrying = Retrying(
            reraise=True,
            stop=stop_after_attempt(attempts),
            wait=wait_exponential(multiplier=1, min=RETRY_WAIT_SECONDS, max=60) if RETRY_WAIT_SECONDS > 0 else wait_none(),
            before_sleep=before_sleep,
            retry=retry_if_not_exception_type(tuple(self.abort_exceptions)),
        )
        for attempt in retrying:
            with attempt:
                response = self._query(self._prepare_messages_for_api(messages), **kwargs)
        return self._message_of(response)

    # The rest of LitellmModel.query, unchanged: price, parse, keep the response.
    def _message_of(self, response: Any) -> dict:
        from minisweagent.exceptions import FormatError
        from minisweagent.models import GLOBAL_MODEL_STATS

        cost_output = self._calculate_cost(response)
        GLOBAL_MODEL_STATS.add(cost_output["cost"])
        try:
            actions = self._parse_actions(response)
        except FormatError as e:
            e.messages[0]["extra"].update(cost_output)
            try:
                e.messages[0]["extra"]["response"] = response.model_dump(mode="json")
            except Exception:
                e.messages[0]["extra"]["response"] = repr(response)
            raise
        message = response.choices[0].message.model_dump()
        message["extra"] = {"actions": actions, "response": response.model_dump(), **cost_output, "timestamp": time.time()}
        return message

    # Why: litellm's price list lags new models and would abort the trial; a
    # model missing from our table costs 0 here and the trial says so.
    def _calculate_cost(self, response: Any) -> dict[str, Any]:
        usage = usage_of(response)
        cost = cost_of(self.config.model_name, usage)
        return {"cost": cost or 0.0, "usage": usage, "priced": cost is not None}


def _stop(status: str) -> LimitsExceeded:
    return LimitsExceeded({"role": "exit", "content": status, "extra": {"exit_status": status, "submission": ""}})


class TrialAgent(DefaultAgent):
    """DefaultAgent with the trial's budgets, one action per step, and compaction."""

    def __init__(self, model: PricedModel, env: SandboxEnvironment, *, budgets: Budgets, on_step: StepHook,
                 excluded_seconds: ExcludedSeconds, **kwargs: Any) -> None:
        # mini's own limits are switched off (0); the checks below replace them.
        super().__init__(model, env, step_limit=0, cost_limit=0, wall_time_limit_seconds=0, **kwargs)
        self.budgets, self.on_step, self.excluded_seconds = budgets, on_step, excluded_seconds
        self.all_messages: list[dict] = []  # everything ever said; survives compaction
        self.compactions: list[dict[str, Any]] = []
        self.tokens = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0, "reasoning": 0}
        self.step_log: list[dict[str, Any]] = []  # measurement only: one row per step
        self.api_seconds = 0.0
        self.last_prompt_tokens = 0
        self.chars_at_last_request = 0  # text size of the context when the last request was sent
        self.unpriced_calls = 0
        self.model_returned: str | None = None

    # Why: mini's add_messages also hands every raw message to its debug
    # logger, before any redaction; ours only stores them.
    def add_messages(self, *messages: dict) -> list[dict]:
        self.all_messages.extend(messages)
        self.messages.extend(messages)
        return list(messages)

    # Why: waits that are not the agent's doing (the model API, the judge's
    # queue, builds) do not count against the wall-time safety stop (§8).
    def active_seconds(self) -> float:
        return time.time() - self._start_time - self.api_seconds - self.excluded_seconds()

    def _count(self, extra: dict) -> None:
        usage = extra.get("usage") or {}
        for kind in self.tokens:
            self.tokens[kind] += int(usage.get(kind, 0))
        self.last_prompt_tokens = sum(int(usage.get(k, 0)) for k in ("input", "cache_read", "cache_write"))
        self.unpriced_calls += 0 if extra.get("priced", True) else 1
        self.model_returned = (extra.get("response") or {}).get("model") or self.model_returned

    # Why: the size of the next request is the last request's prompt plus
    # everything added since (the reply and the new tool output). The last
    # reply's reported size alone misses the new observation, which can be
    # large enough by itself to overflow the context.
    def pending_context_tokens(self) -> float:
        return self.last_prompt_tokens + max(_context_chars(self.messages) - self.chars_at_last_request, 0) / CHARS_PER_TOKEN

    def _check_budgets(self) -> None:
        if self.cost >= self.budgets.max_usd:
            raise _stop("CostStop")
        if self.active_seconds() >= self.budgets.wall_seconds:
            raise _stop("WallStop")

    def query(self) -> dict:
        if self.n_calls >= self.budgets.steps:
            raise _stop("StepLimit")
        self._check_budgets()
        if self.pending_context_tokens() > self.budgets.compact_at_tokens:
            self.compact()
            self._check_budgets()  # the summary call was paid: no step may start once the money is gone
        self.n_calls += 1
        self.on_step(self.n_calls)
        started = time.time()
        row = new_step_row(self.n_calls, started)
        self.step_log.append(row)
        self.chars_at_last_request = _context_chars(self.messages)
        try:
            message = self.model.query(self.messages)
        except Exception as error:
            carried = getattr(error, "messages", None)
            if not carried:
                self.n_calls -= 1  # the API call itself failed: no reply, so no step
                self.step_log.pop()
                self.on_step(self.n_calls)  # and the count the judge reports is rolled back too
            # A FormatError carries the billed reply; count its tokens too.
            for message in carried or []:
                self._count(message.get("extra", {}))
                add_usage(row, message.get("extra", {}))
            row.update(format_error=True, category="none", ended=time.time())
            raise
        finally:
            self.api_seconds += time.time() - started
            row["api_seconds"] = time.time() - started
        self._count(message.get("extra", {}))
        add_usage(row, message.get("extra", {}))
        row["text_chars"] = len(_text_of(message.get("content")))
        self.cost += message.get("extra", {}).get("cost", 0.0)
        self.add_messages(message)
        return message

    # Why: a step is one tool call. Extra calls in the same reply are answered
    # "not executed" (mini pads missing outputs with exactly that text).
    def execute_actions(self, message: dict) -> list[dict]:
        actions = message.get("extra", {}).get("actions", [])
        row = self.step_log[-1] if self.step_log else {}
        command = actions[0].get("command") if actions else None
        row.update(tool_calls=len(actions), command=command[:4000] if command else command,
                   category=command_category(command), categories=command_categories(command))
        started = time.time()
        try:
            outputs = [self.env.execute(actions[0])] if actions else []
        finally:
            row["exec_seconds"] = time.time() - started
            row["ended"] = time.time()
        row["returncode"] = outputs[0].get("returncode") if outputs else None
        return self.add_messages(*self.model.format_observation_messages(message, outputs, self.get_template_vars()))

    # ------------------------------------------------------------ compaction

    # Why: tool-call blocks cannot be sent without their tool definitions, so
    # the old turns are shown to the model as plain text, not replayed.
    @staticmethod
    def _as_text(messages: list[dict], limit: int | None = 6000) -> str:
        parts = []
        for message in messages:
            content = message.get("content")
            if isinstance(content, list):
                content = " ".join(str(block.get("text", "")) for block in content if isinstance(block, dict))
            commands = [a.get("command", "") for a in message.get("extra", {}).get("actions", [])]
            text = (content or "") + "".join(f"\n$ {c}" for c in commands)
            parts.append(f"[{message.get('role')}]\n{text if limit is None else text[:limit]}")
        return "\n\n".join(parts)

    def compact(self) -> None:
        """Replace older turns by a summary the same model writes (context policy, §3)."""
        import litellm

        assistant_indexes = [i for i, m in enumerate(self.messages) if m.get("role") == "assistant"]
        if len(assistant_indexes) <= KEEP_RECENT_TURNS:
            return
        cut = assistant_indexes[-KEEP_RECENT_TURNS]
        head, old, recent = self.messages[:2], self.messages[2:cut], self.messages[cut:]
        started = time.time()
        request = dict(
            model=self.model.config.model_name,
            messages=[
                {"role": "system", "content": head[0]["content"] if isinstance(head[0]["content"], str) else system_prompt()},
                {"role": "user", "content": f"{self._as_text(head[1:2])}\n\n# Transcript\n\n{self._as_text(old)}\n\n# Instruction\n\n{SUMMARY_PROMPT}"},
            ],
            max_tokens=self.budgets.max_output_tokens,
        )
        # Why: a transient API error in the summary call must not end the
        # trial as an infrastructure error. It is retried; if it still fails
        # the context is left as it is and the failure is logged.
        response = None
        for attempt in range(COMPACTION_ATTEMPTS):
            try:
                response = litellm.completion(**request)
                break
            except Exception as error:
                failure = _safe_failure(error)
                time.sleep(min(2.0 * attempt, 10.0))
        if response is None:
            self.api_seconds += time.time() - started
            self.compactions.append({"after_step": self.n_calls, "failed": True, "error": failure,
                                     "pending_context_tokens": self.pending_context_tokens()})
            self.last_prompt_tokens = 0  # try again only after the next reply reports its size
            return
        self.api_seconds += time.time() - started
        usage = usage_of(response)
        cost = cost_of(self.model.config.model_name, usage) or 0.0
        self.cost += cost
        for kind in self.tokens:
            self.tokens[kind] += usage[kind]
        summary = {
            "role": "user",
            "content": "[Earlier turns were removed to save context. Your own summary of them follows.]\n\n" + (response.choices[0].message.content or ""),
            "extra": {"compaction": True, "timestamp": time.time()},
        }
        event = {
            "after_step": self.n_calls, "prompt_tokens_before": self.last_prompt_tokens,
            "pending_context_tokens": self.pending_context_tokens(),
            "messages_removed": len(old), "summary_usage": usage, "summary_cost_usd": cost,
        }
        # Why: the provider enforces two rules on thinking blocks, and the
        # kept turns can meet both only one way.
        #  1. A thinking block is bound to the content that preceded it when
        #     it was made; if that prefix is missing, the request is rejected
        #     ("Invalid `signature` in `thinking` block. The block is bound to
        #     a different conversation", seen live). Every kept turn was made
        #     before this compaction, after turns that are now a summary, so
        #     NO kept block still belongs to the conversation as sent: each
        #     must go.
        #  2. With thinking on, a request that continues a tool loop (its last
        #     message is a tool result) must have a final assistant message
        #     that starts with a thinking block (review overnight 2, #5).
        # Stripping (rule 1) breaks rule 2 whenever the model thinks. So for a
        # thinking model the kept turns are not replayed as tool turns: they
        # are appended to the summary message as text (command, output,
        # reply text; nothing cut), and the next request opens a new turn
        # with no tool loop in progress. A model that produced no thinking
        # keeps its turns verbatim as before. The full record (all_messages)
        # keeps everything.
        kept, stripped = strip_thinking(recent)
        event["thinking_stripped_from_kept_messages"] = stripped
        last = next((m for m in reversed(recent) if m.get("role") == "assistant"), None)
        if last is not None and has_thinking(last):
            summary["content"] += ("\n\n[Your most recent turns follow as text: each command you ran (after $), "
                                   "its output, and your reply text.]\n\n" + self._as_text(recent, limit=None))
            kept = []
            event["kept_turns_as_text"] = True
        else:
            event["kept_turns_as_text"] = False
        self.compactions.append(event)
        self.all_messages.append({"role": "compaction", "content": summary["content"], "extra": event})
        self.messages = [*head, summary, *kept]
        self.last_prompt_tokens = 0

    # Why: the saved trajectory is the complete record (every message, with
    # compaction markers), not the shortened context the model last saw.
    # A model config that pydantic cannot dump (seen with scripted models)
    # must not cost the trajectory: the messages are saved without it.
    def serialize(self, *extra_dicts: dict) -> dict:
        try:
            data = super().serialize(*extra_dicts)
        except Exception as error:
            data = {
                "info": {"model_stats": {"instance_cost": self.cost, "api_calls": self.n_calls},
                         "serialize_error": redact(f"{type(error).__name__}: {error}")[:500]},
                "trajectory_format": "mini-swe-agent-1.1",
            }
        data["context_messages_at_end"] = len(self.messages)
        data["messages"] = [_allowed_message(m) for m in self.all_messages]
        _allow_model_config(data)
        return json.loads(redact(json.dumps(data, default=str)))


def _context_chars(messages: list[dict]) -> int:
    return sum(len(json.dumps({k: v for k, v in m.items() if k != "extra"}, default=str)) for m in messages)


# Why: a provider response or a model config can carry more than the study
# needs (request echoes, headers, api_base, credentials passed as kwargs).
# Only the listed fields are written.
def _allowed_message(message: dict) -> dict:
    extra = message.get("extra")
    if not isinstance(extra, dict) or "response" not in extra:
        return message
    response = extra["response"]
    if isinstance(response, dict):
        kept = {k: response[k] for k in RESPONSE_KEYS if k in response}
        choices = response.get("choices")
        if isinstance(choices, list):
            kept["choices"] = [{"index": c.get("index"), "finish_reason": c.get("finish_reason")} for c in choices if isinstance(c, dict)]
    else:
        kept = {"note": "response not kept (not a mapping)"}
    return {**message, "extra": {**extra, "response": kept}}


def _allow_model_config(data: dict) -> None:
    config = data.get("info", {}).get("config", {})
    model = config.get("model")
    if isinstance(model, dict):
        kept = {k: model[k] for k in MODEL_CONFIG_KEYS if k in model}
        kwargs = model.get("model_kwargs")
        if isinstance(kwargs, dict):
            kept["model_kwargs"] = {k: kwargs[k] for k in MODEL_KWARGS_KEYS if k in kwargs}
        config["model"] = kept


THINKING_KEYS = ("thinking_blocks", "reasoning_content", "provider_specific_fields")
THINKING_BLOCK_TYPES = ("thinking", "redacted_thinking")


def has_thinking(message: dict) -> bool:
    """Whether an assistant message carries thinking (litellm fields or content blocks)."""
    if any(message.get(key) for key in ("thinking_blocks", "reasoning_content")):
        return True
    content = message.get("content")
    return isinstance(content, list) and any(isinstance(b, dict) and b.get("type") in THINKING_BLOCK_TYPES for b in content)


def strip_thinking(messages: list[dict]) -> tuple[list[dict], int]:
    """Copies of `messages` with thinking removed from assistant messages
    (litellm's thinking_blocks / reasoning_content / provider_specific_fields
    and thinking content blocks). Returns the copies and how many messages
    lost something. The originals are not changed."""
    out, stripped = [], 0
    for message in messages:
        if message.get("role") != "assistant":
            out.append(message)
            continue
        copy = {k: v for k, v in message.items() if k not in THINKING_KEYS}
        content = message.get("content")
        if isinstance(content, list):
            kept = [b for b in content if not (isinstance(b, dict) and b.get("type") in THINKING_BLOCK_TYPES)]
            copy["content"] = kept or None
        changed = len(copy) != len(message) or (isinstance(content, list) and len(copy["content"] or []) != len(content))
        if changed:
            stripped += 1
            out.append(copy)
        else:
            out.append(message)
    return out, stripped


# ------------------------------------------------------- per-step records

def new_step_row(step: int, started: float) -> dict[str, Any]:
    return {"step": step, "started": started, "ended": None, "api_seconds": 0.0, "exec_seconds": 0.0,
            "tokens": dict.fromkeys(TOKEN_KINDS, 0), "cost_usd": 0.0, "format_error": False, "tool_calls": 0,
            "command": None, "category": "none", "categories": [], "returncode": None}


def add_usage(row: dict[str, Any], extra: dict[str, Any]) -> None:
    usage = extra.get("usage") or {}
    for kind in TOKEN_KINDS:
        row["tokens"][kind] += int(usage.get(kind, 0) or 0)
    row["cost_usd"] += float(extra.get("cost", 0.0) or 0.0)


def _text_of(content: Any) -> str:
    if isinstance(content, list):
        return " ".join(str(block.get("text", "")) for block in content if isinstance(block, dict))
    return content or ""


# The agent's last words: the text of its last reply that had any text.
def final_response(messages: list[dict]) -> str | None:
    for message in reversed(messages):
        if message.get("role") == "assistant" and _text_of(message.get("content")).strip():
            return _text_of(message.get("content"))
    return None


TERMINATIONS = {
    "Submitted": "agent_done",
    "StepLimit": "step_limit",
    "CostStop": "cost_stop",
    "WallStop": "wall_stop",
    "RepeatedFormatError": "format_errors",
}


# Sampling and reasoning controls are never sent: Opus 5.5, Sonnet 5.5 and
# Fable 5.2 reject temperature/top_p/top_k and thinking {disabled}/budget_tokens,
# and Fable 5.2 rejects a forced tool_choice (any/tool). Every model gets its
# defaults; only tool_choice "auto" (litellm's form of parallel_tool_calls=False)
# may reach the API.
FORBIDDEN_KWARGS = ("temperature", "top_p", "top_k", "thinking", "reasoning_effort", "tool_choice")


# Why: one place builds the live model client, so the paid trial and the
# request-shape test use the same code path. `extra` is for tests (api_base).
def make_model(model_name: str, budgets: Budgets, **extra: Any) -> PricedModel:
    import litellm

    kwargs = {"max_tokens": budgets.max_output_tokens, "parallel_tool_calls": False, "drop_params": True, **extra}
    bad = sorted(set(kwargs) & set(FORBIDDEN_KWARGS))
    if bad:
        raise ValueError(f"model kwargs {bad} are not sent to any model (see FORBIDDEN_KWARGS)")
    litellm.suppress_debug_info = True  # litellm's own "give feedback / debug this error" prints
    return PricedModel(
        model_name=model_name,
        model_kwargs=kwargs,
        set_cache_control="default_end" if model_name.startswith("anthropic/") else None,
        observation_template=OBSERVATION_TEMPLATE,
        format_error_template=FORMAT_ERROR_TEMPLATE,
    )


def run_mini_agent(
    model_name: str, prompt: str, shell: SandboxedShell, budgets: Budgets, trajectory_path: Path,
    on_step: StepHook, excluded_seconds: ExcludedSeconds, *, model: Any = None,
) -> AgentResult:
    """Run one live session. `model` lets tests pass a scripted model object."""
    if model is None:
        # Why: the dollar safety stop needs a price; refuse to start without one.
        if model_name not in PRICES:
            raise ValueError(f"{model_name} has no prices in akolbench/models.yaml; add them before running a trial")
        load_api_key()
        model = make_model(model_name, budgets)
    agent = TrialAgent(
        model, SandboxEnvironment(shell), budgets=budgets, on_step=on_step, excluded_seconds=excluded_seconds,
        system_template=system_prompt(), instance_template="{{ task }}", output_path=trajectory_path,
    )
    error = None
    try:
        exit_info = agent.run(task=prompt)
        termination = TERMINATIONS.get(exit_info.get("exit_status", ""), "error")
    except Exception as failure:  # API failure after retries, etc.: an infrastructure failure
        termination, error = "error", redact(f"{type(failure).__name__}: {failure}")[:2000]
    agent.save(trajectory_path)
    return AgentResult(
        termination=termination,
        steps=agent.n_calls,
        cost_usd=agent.cost if agent.unpriced_calls == 0 else None,
        tokens=agent.tokens,
        model_returned=agent.model_returned,
        compactions=agent.compactions,
        error=error,
        per_step=agent.step_log,
        final_response=final_response(agent.all_messages),
        api_seconds=agent.api_seconds,
        active_seconds=agent.active_seconds() if hasattr(agent, "_start_time") else None,
    )
