"""The API key: read at run time, kept in this process's environment only.

The key file holds one line, `KEY = <value>`. The value is never printed,
logged, written to a record, or placed in the environment of a sandboxed
shell or a candidate process (those get sandbox.clean_env, which starts from
an empty environment).
"""

from __future__ import annotations

import os
import re
from pathlib import Path

KEY_FILE = Path.home() / "ant.env"


# Why: one function owns the key so there is one place to audit.
def load_api_key(path: Path = KEY_FILE) -> None:
    if os.environ.get("ANTHROPIC_API_KEY"):
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        name, _, value = line.partition("=")
        if name.strip() == "KEY" and value.strip():
            os.environ["ANTHROPIC_API_KEY"] = value.strip().strip("'\"")
            return
    raise RuntimeError(f"{path} has no line of the form `KEY = <value>`")


# Why: tests and the leak check need something to search records for without
# ever handling the whole key.
def key_prefix(length: int = 12) -> str | None:
    key = os.environ.get("ANTHROPIC_API_KEY")
    return key[:length] if key else None


# Anything shaped like an Anthropic credential, whole or masked by a provider
# diagnostic ("sk-ant-api03-AbCd****wxyz"): an `sk-ant-` prefix and what follows.
CREDENTIAL_PATTERN = re.compile(r"sk-ant-[A-Za-z0-9_\-*.]{4,}")
FRAGMENT_LENGTH = 12  # any run of this many characters of the key's secret part is a leak


# Why: the secret part of a real key is base64url, so it contains `-` and `_`;
# splitting on `-` would keep only its last piece (often shorter than a
# fragment, so nothing was windowed). Only the fixed `sk-ant-<kind><n>-`
# prefix is removed; everything after it is the secret.
def secret_body(key: str) -> str:
    return re.sub(r"^sk-ant-[a-z]+\d*-", "", key)


# Why: an exception text or a tool output could in principle echo the key,
# or a provider diagnostic a piece of it; anything written to disk by the
# runner passes through this first. It removes the whole key, every
# FRAGMENT_LENGTH-character piece of its secret part, and every
# credential-shaped token (whoever's key it is).
def redact(text: str) -> str:
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key:
        text = text.replace(key, "[REDACTED-API-KEY]")
        body = secret_body(key)
        if len(body) >= FRAGMENT_LENGTH:
            for start in range(len(body) - FRAGMENT_LENGTH + 1):
                piece = body[start : start + FRAGMENT_LENGTH]
                if piece in text:
                    text = re.sub(re.escape(piece) + r"[A-Za-z0-9_\-]*", "[REDACTED-KEY-FRAGMENT]", text)
                    text = re.sub(r"[A-Za-z0-9_\-]*" + re.escape("[REDACTED-KEY-FRAGMENT]"), "[REDACTED-KEY-FRAGMENT]", text)
    return CREDENTIAL_PATTERN.sub("[REDACTED-API-KEY]", text)
