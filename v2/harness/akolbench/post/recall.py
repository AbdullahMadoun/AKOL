"""`akol recall`: the one-shot recall check (§4.1).

One call, no tools, the same task prompt as a trial. The model returns the
whole file; it is scored through the judge's backend exactly like a
submission (hidden cases, timing, score rule). A high one-shot score on a
textbook task and not on its twin is evidence of recall.
"""

from __future__ import annotations

import json
import re
import secrets
import tempfile
import time
from pathlib import Path
from typing import Any

from ..backends import draw_plan, make_backend
from ..judge import forbidden_hits
from ..llm import Complete, complete
from ..prompt import build_prompt, system_prompt
from ..scoring import load_machine, result_score
from ..taskspec import V2_ROOT, load_task

ONE_SHOT = (
    "\n\n# This call\n\nThis is a single call with no tools: ignore the parts above about `./bench`, steps and commands. "
    "Reply with the complete new contents of each file you may edit. For each file write a line `FILE: <name>` "
    "followed by one fenced code block with the whole file. Your reply is scored as one submission.\n\n"
    "# Current contents\n\n{files}"
)


# Why: a reply is accepted only if it names every editable file with one
# code block; anything else is a failed recall, not something to repair.
def parse_files(reply: str, editable: list[str]) -> dict[str, bytes] | None:
    files = {}
    for name in editable:
        match = re.search(r"FILE:\s*`?" + re.escape(name) + r"`?\s*\n+```[^\n]*\n(.*?)\n```", reply, re.DOTALL)
        if not match:
            return None
        files[name] = (match.group(1) + "\n").encode()
    return files


def recall_check(task_id: str, track_name: str, model: str, *, tasks_root: Path | None = None, machine: str | None = None,
                 out_dir: Path | None = None, completer: Complete | None = None) -> dict[str, Any]:
    task = load_task(task_id, tasks_root)
    track = task.tracks[track_name]
    current = "\n\n".join(f"FILE: {name}\n```\n{(track.baseline_dir / name).read_text(encoding='utf-8')}\n```" for name in track.editable)
    prompt = build_prompt(task, track, steps=1) + ONE_SHOT.format(files=current)
    reply = (completer or complete)(model, system_prompt(), prompt)
    record: dict[str, Any] = {
        "task": task_id, "track": track_name, "role": task.role, "pair": task.pair, "model_requested": model,
        "model_returned": reply.model_returned, "usage": reply.usage, "cost_usd": reply.cost_usd,
        "when": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "finish_reason": getattr(reply, "finish_reason", None),
        # A reply cut off at the output limit is a harness budget failure, not a recall miss.
        "truncated": getattr(reply, "finish_reason", None) == "length",
    }
    folder = (out_dir or V2_ROOT / "recall") / f"{task_id}-{track_name}-{model.replace('/', '_')}-{time.strftime('%Y%m%d-%H%M%S')}"
    folder.mkdir(parents=True)
    (folder / "prompt.md").write_text(prompt, encoding="utf-8")
    (folder / "reply.txt").write_text(reply.text, encoding="utf-8")
    sources = parse_files(reply.text, track.editable)
    if sources is None:
        record.update(parsed=False, correct=False, score=1.0)
    elif forbidden_hits(track, sources):
        record.update(parsed=True, correct=False, score=1.0, rule_violations=forbidden_hits(track, sources))
    else:
        for name, data in sources.items():
            (folder / "sources" / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / "sources" / name).write_bytes(data)
        backend = make_backend(task, track, machine=load_machine(machine))
        plan = draw_plan(task, secrets.randbits(63), int(task.repetitions["submit"]))
        with tempfile.TemporaryDirectory(prefix="akol-recall-") as work:
            result = backend.evaluate(sources, Path(work) / "recall", plan)
        correct = bool(result.get("correct")) and not result.get("simulated")
        record.update(parsed=True, correct=correct, simulated=bool(result.get("simulated")),
                      speedup=result.get("speedup") if correct else None,
                      sol_fraction=result.get("sol_fraction") if correct else None,
                      score=result_score(result, correct), result=result)
    record["dir"] = str(folder)
    (folder / "recall.json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    return record
