#!/usr/bin/env python3
"""List v3 trials that still need work (not finished, GPT excluded)."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
STUDY_ID = "gray-scott-notebook-v3"


def finished_trial_ids() -> set[str]:
    path = ROOT / "results" / "trials.jsonl"
    if not path.is_file():
        return set()
    done: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if STUDY_ID not in line:
            continue
        row = json.loads(line)
        done.add(row["trial_id"])
    return done


def active_trial_ids() -> set[str]:
    """Trials with a live kernel-agent-bench start/continue (avoid duplicate runners)."""
    active: set[str] = set()
    try:
        completed = subprocess.run(
            ["pgrep", "-fl", "kernel-agent-bench"],
            text=True,
            capture_output=True,
            check=False,
        )
    except OSError:
        return active
    pattern = re.compile(
        r"kernel-agent-bench (?:start|continue).*--trial ([^\s]+)"
    )
    for line in completed.stdout.splitlines():
        if STUDY_ID not in line:
            continue
        match = pattern.search(line)
        if match:
            active.add(match.group(1))
    return active


def expected_trial_ids(
    *,
    slice_name: str | None,
    models: list[str] | None,
) -> list[str]:
    study = yaml.safe_load((ROOT / "config" / "study.yaml").read_text(encoding="utf-8"))
    cpu_backends = {"cpu"}
    rows: list[str] = []
    for lang in study["languages"]:
        if slice_name == "cpu" and lang["backend"] not in cpu_backends:
            continue
        if slice_name == "gpu" and lang["backend"] in cpu_backends:
            continue
        for model in study["models"]:
            alias = model["alias"]
            if "gpt" in alias or alias == "gpt-6-astra":
                continue
            if models and alias not in models:
                continue
            for rep in range(1, int(study["replicates"]) + 1):
                rows.append(f"{STUDY_ID}-{lang['id']}-{alias}-r{rep}")
    # replicate-major order matches run_v3_trials.sh (rep, then track, then model).
    def sort_key(tid: str) -> tuple[int, str]:
        rep = int(tid.rsplit("-r", 1)[-1])
        return rep, tid

    rows.sort(key=sort_key)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--slice", choices=("cpu", "gpu", "all"), default="all")
    parser.add_argument(
        "--models",
        default="opus-5.5,kimi-k3",
        help="Comma-separated model aliases (default: opus-5.5,kimi-k3)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "logs" / "v3-pending-trials.txt",
    )
    args = parser.parse_args()
    models = [
        part.strip()
        for part in re.split(r"[\s,]+", args.models.strip())
        if part.strip()
    ]
    done = finished_trial_ids()
    active = active_trial_ids()
    slice_name = None if args.slice == "all" else args.slice
    pending = [
        tid
        for tid in expected_trial_ids(slice_name=slice_name, models=models)
        if tid not in done and tid not in active
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(pending) + ("\n" if pending else ""), encoding="utf-8")
    print(f"wrote {len(pending)} trials to {args.output}", file=sys.stderr)
    for tid in pending:
        print(tid)


if __name__ == "__main__":
    main()
