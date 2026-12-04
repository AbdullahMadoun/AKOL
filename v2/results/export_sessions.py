"""Export one compact row per agent session from the raw trial records.

The raw records (trials/<study>/<session>/trial.json, with every step, code version
and timing sample) are about 100 MB and stay off the repository. This script keeps
what the tables need, so `make_tables.py` runs from `sessions.jsonl` alone.

Usage (needs the raw records of the studies you name):
    python3 export_sessions.py <study name>=<trials dir> [...]
    e.g. python3 export_sessions.py screen5=../harness/trials/screen5-cpu
Merges into sessions.jsonl next to this file: rows of the named studies are
replaced, rows of every other study are kept.
"""
import json
import sys
from pathlib import Path


def judged_row(j):
    # One judged version (a `run` or a `submit`): correct or not, and its speedups.
    return {"kind": j.get("kind"), "agent_step": j.get("agent_step"), "elapsed_s": j.get("elapsed"),
            "correct": bool(j.get("correct")), "hidden_passed": j.get("hidden_passed"),
            "hidden_total": j.get("hidden_total"), "lines_changed": j.get("lines_changed"),
            "deterministic": j.get("determinism_bitwise_identical"), "score": j.get("score"),
            "speedup": j.get("speedup"), "regime_speedups": j.get("regime_speedups")}


def session(study, t):
    runs = [dict(j, kind="run") for j in t.get("runs") or []]
    subs = [dict(j, kind="submit") for j in t.get("submissions") or []]
    judged = sorted(runs + subs, key=lambda j: j.get("elapsed") or 0)
    return {
        "study": study,
        "task": t["task"],
        "role": t.get("role"),  # textbook | novel (twin) in the signal test; None for P5-P7
        "model": t["model_requested"].split("claude-")[-1],
        "replicate": t["replicate"],
        "steps": t["steps"],
        "cost_usd": t.get("cost_usd") or 0.0,
        "termination": t.get("termination"),
        "censored": t.get("censored"),
        "infrastructure_error": t.get("infrastructure_error"),
        "in_session_score": t.get("in_session_score"),
        "judged": [judged_row(j) for j in judged],
    }


def main(args):
    out = Path(__file__).with_name("sessions.jsonl")
    named = {a.split("=", 1)[0] for a in args}
    kept = [json.loads(l) for l in open(out)] if out.exists() else []
    kept = [r for r in kept if r["study"] not in named]
    rows = []
    for a in args:
        study, d = a.split("=", 1)
        for f in sorted(Path(d).glob("*/trial.json")):
            rows.append(session(study, json.load(open(f))))
    out.write_text("".join(json.dumps(r) + "\n" for r in kept + rows))
    print(f"kept {len(kept)} sessions of other studies, wrote {len(rows)} new; {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
