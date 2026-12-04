"""Backend for GPU tracks on a machine with no GPU.

check     the deepest check possible without a GPU or the real toolchain:
            cuda-syntax    clang++ -fsyntax-only with a small stub header
            python-parse   ast.parse (Triton kernels are Python source)
            julia-parse    `julia` parser if installed, else a begin/end count
run,      a SIMULATED review by a non-contestant LLM: correctness risks, rule
submit    violations, and which transformations the code applies. Nothing is
          executed. The result never contains a time, a speedup or a score,
          and such a submission never counts as correct.

This exists so the whole trial loop can be exercised for GPU tracks today.
It measures nothing; no number from it may enter an analysis.
"""

from __future__ import annotations

import ast
import json
import re
import shutil
from pathlib import Path
from typing import Any

from .. import sandbox
from ..llm import Complete, complete, extract_json
from ..taskspec import V2_ROOT, Task, Track
from . import CheckResult, Plan

STUB_DIR = Path(__file__).parent / "stubs"
DEFAULT_REVIEWER = "anthropic/claude-sonnet-5-5"
BANNER = "SIMULATED REVIEW (no GPU on this machine: nothing was executed; no time, no speedup, no score)"

REVIEW_SYSTEM = (
    "You review GPU kernel source code for a benchmark judge that has no GPU. You cannot run the code. "
    "Read the task specification, the rules and the submitted files, and reply with one JSON object and nothing else:\n"
    '{"correctness_risks": [str], "rule_violations": [str], "transformations": [str], "summary": str}\n'
    "correctness_risks: concrete ways the code could disagree with the specification. "
    "rule_violations: breaches of the rules given. transformations: optimizations the code applies relative to "
    "the naive baseline, named with the rubric's terms where they fit. Do not estimate any time or speedup."
)


class StaticLlmBackend:
    name = "static-llm"

    def __init__(self, task: Task, track: Track, *, reviewer_model: str | None = None, completer: Complete | None = None,
                 private_dirs: list[Path] | None = None) -> None:
        self.task, self.track = task, track
        # Directories no checker process may read (as in the local-cpu backend).
        self.private = [task.root.parent, V2_ROOT, *(private_dirs or [])]
        self.reviewer_model = reviewer_model or DEFAULT_REVIEWER
        self.complete = completer or complete

    # ---------------------------------------------------------------- check

    def check(self, sources: dict[str, bytes], call_dir: Path) -> CheckResult:
        checker = {"cuda-syntax": self._cuda, "python-parse": self._python, "julia-parse": self._julia}[self.track.static_check]
        return checker(sources, call_dir)

    # Why: a compiler or parser reads whatever the source tells it to
    # (`#include "/Users/.../ant.env"`) and quotes it in its diagnostics, which
    # go back to the agent. So it runs in the candidate sandbox, like a
    # local-cpu build, and with a clean environment: this judge process may
    # hold the API key (the reviewer loads it).
    def _sandboxed(self, argv: list[str], call_dir: Path, readable: list[Path]) -> tuple[int, str]:
        profile = sandbox.candidate_profile(tree=call_dir, scratch=call_dir, toolchain=readable, build=True,
                                            private=[*self.private, call_dir.parent])
        done = sandbox.run(profile, argv, cwd=call_dir, env=sandbox.clean_env(home=call_dir, tmp=call_dir), timeout=120)
        text = done.stdout
        for prefix in {str(call_dir), str(sandbox.real(call_dir))}:
            text = text.replace(prefix + "/", "")
        return done.returncode, text

    # Why: nvcc is not here. clang can still catch ordinary C++ errors if the
    # CUDA keywords are defined away and each launch is rewritten to a call.
    def _cuda(self, sources: dict[str, bytes], call_dir: Path) -> CheckResult:
        call_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(self.track.baseline_dir, call_dir, dirs_exist_ok=True)
        logs, ok = [], True
        try:
            for name, data in sources.items():
                text = data.decode("utf-8", "replace")
                text = re.sub(r"(\w+)\s*<<<\s*([^;]*?)\s*>>>\s*\(", r"akol_cuda_launch(\2, \1, ", text)
                target = call_dir / (name + ".check.cpp")
                target.write_text(text, encoding="utf-8")
                code, log = self._sandboxed(
                    ["clang++", "-fsyntax-only", "-std=c++17", "-I", str(call_dir), "-include", str(STUB_DIR / "cuda_stub.h"), target.name],
                    call_dir, [STUB_DIR],
                )
                ok = ok and code == 0
                logs.append(log)
        finally:
            shutil.rmtree(call_dir, ignore_errors=True)
        return CheckResult(ok, "".join(logs)[-6000:], "clang++ -fsyntax-only with a CUDA stub header (not nvcc; no codegen, no link)")

    def _python(self, sources: dict[str, bytes], call_dir: Path) -> CheckResult:
        logs = []
        for name, data in sources.items():
            try:
                ast.parse(data.decode("utf-8", "replace"), filename=name)
            except SyntaxError as error:
                logs.append(f"{name}:{error.lineno}: {error.msg}")
        return CheckResult(not logs, "\n".join(logs), "Python parse only (no import: torch and triton are not installed)")

    def _julia(self, sources: dict[str, bytes], call_dir: Path) -> CheckResult:
        julia = shutil.which("julia")
        if julia:
            # Untested here (julia is not installed on the development machine).
            call_dir.mkdir(parents=True, exist_ok=True)
            install = Path(julia).resolve().parent.parent
            logs, ok = [], True
            try:
                for name, data in sources.items():
                    path = call_dir / Path(name).name
                    path.write_bytes(data)
                    script = 'ex = Meta.parseall(read(ARGS[1], String)); any(e -> e isa Expr && e.head in (:error, :incomplete), ex.args) && (println(ex); exit(1))'
                    code, log = self._sandboxed([julia, "--startup-file=no", "-e", script, str(path)], call_dir, [install])
                    ok = ok and code == 0
                    logs.append(log)
            finally:
                shutil.rmtree(call_dir, ignore_errors=True)
            return CheckResult(ok, "".join(logs)[-6000:], "Julia parse only (Meta.parseall; no import, no CUDA.jl)")
        # No julia binary: the weakest check in the harness. Comments and
        # strings are not stripped, so this can be wrong in both directions.
        logs = []
        for name, data in sources.items():
            text = re.sub(r"#.*", "", data.decode("utf-8", "replace"))
            opens = len(re.findall(r"\b(function|if|for|while|let|begin|module|struct|do|try|quote|macro)\b", text))
            closes = len(re.findall(r"\bend\b", text))
            if opens != closes or text.count("(") != text.count(")") or text.count("[") != text.count("]"):
                logs.append(f"{name}: unbalanced blocks or brackets ({opens} block openers, {closes} `end`)")
        return CheckResult(not logs, "\n".join(logs), "CRUDE block/bracket count (julia is not installed; this is not a parse)")

    # ------------------------------------------------------------- evaluate

    def evaluate(self, sources: dict[str, bytes], call_dir: Path, plan: Plan) -> dict[str, Any]:
        rules = (V2_ROOT / "prompts" / "rules.md").read_text(encoding="utf-8")
        files = "\n\n".join(f"### {name}\n```\n{data.decode('utf-8', 'replace')}\n```" for name, data in sources.items())
        user = f"# Task specification\n{self.task.spec_text}\n\n# Rules\n{rules}\n\n# Track\n{self.track.language}\n\n# Submitted files\n{files}"
        result: dict[str, Any] = {"backend": self.name, "simulated": True, "correct": False, "reviewer_model": self.reviewer_model}
        try:
            reply = self.complete(self.reviewer_model, REVIEW_SYSTEM, user)
            review = extract_json(reply.text)
            result.update(review=review, reviewer_usage=reply.usage, reviewer_cost_usd=reply.cost_usd)
            body = json.dumps(review, indent=2)
        except Exception as error:  # the review is a convenience; its failure is not the agent's
            result["review_error"] = type(error).__name__
            body = "(the reviewer call failed; nothing can be said about this code)"
        result["review_text"] = f"{BANNER}\n{body}\n{BANNER}"
        return result
