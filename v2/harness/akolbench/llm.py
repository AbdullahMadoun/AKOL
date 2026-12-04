"""Model calls made by the harness itself (not by the agent scaffold).

Used by the static-llm reviewer, the recall check and the code-trajectory
judge. Calls go through litellm, the same client mini-SWE-agent uses, because
the contestants are models from several vendors and the recall check must
call each one the same way the scaffold does.

No sampling parameters are sent: current Claude models reject non-default
temperature, and thinking is left at the model's default.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import yaml

PRICES = yaml.safe_load((Path(__file__).parent / "models.yaml").read_text(encoding="utf-8"))


@dataclass
class Reply:
    text: str
    usage: dict[str, int]
    cost_usd: float | None  # None when the model has no entry in models.yaml
    model_returned: str
    finish_reason: str | None = None  # "length" = cut off at max_tokens


# Why: litellm reports Anthropic prompt tokens with cache reads and cache
# writes included; they are split out here so each is counted and priced once.
def usage_of(response: Any) -> dict[str, int]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0, "reasoning": 0}
    cache_write = int(getattr(usage, "cache_creation_input_tokens", 0) or 0)
    cache_read = int(getattr(usage, "cache_read_input_tokens", 0) or 0)
    prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
    return {
        "input": max(prompt - cache_read - cache_write, 0),
        "output": int(getattr(usage, "completion_tokens", 0) or 0),
        "cache_read": cache_read,
        "cache_write": cache_write,
        # Part of `output` (billed as output, never priced again): what the
        # provider reports as reasoning/thinking, 0 when it reports nothing.
        "reasoning": reasoning_tokens(usage),
    }


def reasoning_tokens(usage: Any) -> int:
    details = getattr(usage, "completion_tokens_details", None)
    if details is None and isinstance(usage, dict):
        details = usage.get("completion_tokens_details")
    value = details.get("reasoning_tokens") if isinstance(details, dict) else getattr(details, "reasoning_tokens", None)
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def cost_of(model: str, usage: dict[str, int]) -> float | None:
    price = PRICES.get(model)
    if price is None:
        return None
    return sum(usage[kind] * price[kind] for kind in ("input", "output", "cache_read", "cache_write")) / 1e6


# The signature every harness-side model call has; tests pass a fake.
Complete = Callable[[str, str, str], Reply]


# Why 32000: at 16000, Opus 5.5 spent the whole budget thinking on the recall
# prompts (6 of 7 calls cut off before any code, 4 Dec); same as the agent's
# max_output_tokens.
def complete(model: str, system: str, user: str, max_tokens: int = 32000) -> Reply:
    """One no-tools call: system + one user message in, text out."""
    import litellm

    from .keys import load_api_key

    load_api_key()
    response = litellm.completion(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        max_tokens=max_tokens,
    )
    usage = usage_of(response)
    return Reply(
        text=response.choices[0].message.content or "",
        usage=usage,
        cost_usd=cost_of(model, usage),
        model_returned=getattr(response, "model", model),
        finish_reason=getattr(response.choices[0], "finish_reason", None),
    )


# Why: judges and reviewers are asked for JSON; models sometimes wrap it in a
# code fence or a sentence, so take the outermost {...}.
def extract_json(text: str) -> dict:
    import json

    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in the model's reply")
    return json.loads(text[start : end + 1])
