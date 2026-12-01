#!/usr/bin/env python3
"""Atomically pop the first trial id from a pending queue file (fcntl lock)."""
from __future__ import annotations

import fcntl
import sys
from pathlib import Path


def main() -> None:
    if len(sys.argv) != 2:
        print("usage: v3_queue_pop.py QUEUE_FILE", file=sys.stderr)
        sys.exit(2)
    queue = Path(sys.argv[1])
    lock_path = Path(f"{queue}.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a", encoding="utf-8") as lock_fd:
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX)
        if not queue.is_file() or queue.stat().st_size == 0:
            sys.exit(1)
        lines = queue.read_text(encoding="utf-8").splitlines()
        if not lines:
            sys.exit(1)
        trial = lines[0].strip()
        rest = lines[1:]
        if rest:
            queue.write_text("\n".join(rest) + "\n", encoding="utf-8")
        else:
            queue.write_text("", encoding="utf-8")
        print(trial)


if __name__ == "__main__":
    main()
