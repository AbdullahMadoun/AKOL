#!/usr/bin/env python3
"""The `bench` command in the agent's workspace.

    ./bench check     compile/load check of the current files
    ./bench run       unscored test: correctness, a short timing, a profile summary
    ./bench submit    scored submission
    ./bench status    runs and submissions left, best score, steps left

It only sends the request name to the judge over a Unix socket and prints the
answer. All work happens in the judge, on files the judge copies itself, so
changing this script changes nothing about how code is checked or scored.
Standard library only.

Exit code: 0 the request succeeded (check passed, run or submission was
evaluated); 1 it did not (check failed, none left); 2 the judge was unreachable.
"""

import json
import socket
import sys
from pathlib import Path

REQUESTS = ("check", "run", "submit", "status")
# The judge answers every request within about 14.5 minutes (it stops
# measuring at its own time limit); the shell kills a command at 15 minutes.
TIMEOUT_SECONDS = 880


def call(op):
    """Send one request; return (exit code, text)."""
    socket_path = (Path(__file__).resolve().parent / ".bench_socket").read_text(encoding="utf-8").strip()
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.settimeout(TIMEOUT_SECONDS)
            client.connect(socket_path)
            client.sendall(json.dumps({"op": op}).encode() + b"\n")
            reply = json.loads(client.makefile("r", encoding="utf-8").readline())
        return (0 if reply["ok"] else 1), reply["text"]
    except (OSError, ValueError) as error:
        return 2, f"bench: cannot reach the judge: {error}"


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in REQUESTS:
        print("usage: ./bench check | run | submit | status", file=sys.stderr)
        return 2
    code, text = call(sys.argv[1])
    print(text)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
