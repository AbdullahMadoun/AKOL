"""Measurements recorded for later analysis. Nothing here changes a verdict.

The rule this module serves: "we can always cut stuff but we cannot
remeasure". Every function computes something that is written into
result.json or trial.json and never shown to the agent, never used for
`correct`, the score or the feedback text.

    error_profile / case_errors   per output: relative L2, max abs, max rel,
                                  max ULP, worst tolerance ratio, counts
    bitwise_diff                  two outputs of the same inputs: identical?
    sample_stats                  median, sd, ... of raw timing samples
    environment                   machine, OS, compiler, Python fingerprint
    evaluator_version             hashes of every judge-side file
    result_digest                 sha256 of a result dict
    command_category              coarse class of an agent bash command
    progress_summary              first-correct metrics, best-so-far curves
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

TIMER = "time.perf_counter in the judge (parent) process: wall clock, monotonic; protocol overhead subtracted"


# ----------------------------------------------------------------- errors

def error_profile(got: np.ndarray | None, expected: np.ndarray, rtol: float, atol: float,
                  mask: np.ndarray | None = None) -> dict[str, Any]:
    """Error of one output against the float64 reference.

    tolerance_ratio = |got - ref| / (atol + rtol * |ref|), the quantity the
    pass rule (np.allclose) compares with 1; its maximum is the margin.
    max_rel and max_ulp (|got - ref| / spacing(ref)) are over cells with ref != 0.
    """
    row: dict[str, Any] = {"reference_dtype": str(expected.dtype), "shape": list(expected.shape), "size": int(expected.size)}
    if got is None:
        return row | {"error": "missing"}
    row["dtype"] = str(got.dtype)
    if got.shape != expected.shape:
        return row | {"error": f"shape {list(got.shape)}"}
    g = np.asarray(got, dtype=np.float64)
    e = np.asarray(expected, dtype=np.float64)
    finite = np.isfinite(g)
    row["nonfinite_count"] = int(g.size - np.count_nonzero(finite))
    with np.errstate(all="ignore"):
        diff = np.abs(g - e)
        diff = np.where(finite, diff, np.inf)
        ref_norm = float(np.linalg.norm(e.ravel()))
        diff_norm = float(np.linalg.norm(np.where(finite, g - e, 0.0).ravel())) if row["nonfinite_count"] == 0 else math.inf
        nonzero = e != 0
        rel = diff[nonzero] / np.abs(e[nonzero])
        ulp = diff[nonzero] / np.spacing(np.abs(e[nonzero]))  # cells with ref == 0 excluded, as for max_rel
        ratio = diff / (atol + rtol * np.abs(e))
    row.update(
        relative_l2_error=(diff_norm / ref_norm) if ref_norm > 0 else diff_norm,
        absolute_l2_error=diff_norm,
        max_abs_error=float(diff.max()) if diff.size else 0.0,
        mean_abs_error=float(diff.mean()) if diff.size else 0.0,
        max_rel_error=float(rel.max()) if rel.size else 0.0,
        reference_zero_count=int(e.size - np.count_nonzero(nonzero)),
        max_ulp_error=float(ulp.max()) if ulp.size else 0.0,
        max_tolerance_ratio=float(ratio.max()) if ratio.size else 0.0,
        outside_tolerance_count=int(np.count_nonzero(~(ratio <= 1.0))),
        exact_match_count=int(np.count_nonzero(g == e)),
        rtol=rtol, atol=atol,
    )
    for key in ("relative_l2_error", "absolute_l2_error", "max_abs_error", "mean_abs_error", "max_rel_error", "max_ulp_error",
                "max_tolerance_ratio"):
        if not math.isfinite(row[key]):
            row[key] = None if math.isnan(row[key]) else "inf"
    if mask is not None:
        row["fixed_cells"] = int(np.count_nonzero(mask))
        row["fixed_cells_bit_identical"] = bool(np.array_equal(g[mask].view(np.int64), e[mask].view(np.int64))) if g.dtype == np.float64 and e.dtype == np.float64 else bool(np.array_equal(g[mask], e[mask]))
    return row


def case_errors(case: Any, outputs: dict[str, np.ndarray] | None, rtol: float, atol: float) -> dict[str, Any]:
    """Error profile of every output of one case, and the worst values over them."""
    outputs = outputs or {}
    per = {name: error_profile(outputs.get(name), ref, rtol, atol, case.fixed.get(name)) for name, ref in case.reference.items()}

    def worst(key: str) -> Any:
        values = [row.get(key) for row in per.values()]
        if any(v == "inf" for v in values):
            return "inf"
        numbers = [v for v in values if isinstance(v, (int, float))]
        return max(numbers) if numbers else None

    return {"outputs": per, **{key: worst(key) for key in ("relative_l2_error", "max_abs_error", "max_rel_error", "max_ulp_error",
                                                           "max_tolerance_ratio")}}


def bitwise_diff(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> dict[str, Any]:
    """Two outputs of the same inputs: bit-for-bit identical? (NaN payloads count.)"""
    identical, max_diff, differing = True, 0.0, 0
    for name in sorted(set(a) | set(b)):
        x, y = a.get(name), b.get(name)
        if x is None or y is None or x.shape != y.shape:
            return {"bitwise_identical": False, "max_abs_difference": None, "differing_elements": None, "note": f"{name}: shape differs"}
        if x.dtype != y.dtype:
            return {"bitwise_identical": False, "max_abs_difference": None, "differing_elements": None, "note": f"{name}: dtype differs"}
        if x.size:
            bytes_x = np.ascontiguousarray(x).view(np.uint8).reshape(x.size, -1)
            bytes_y = np.ascontiguousarray(y).view(np.uint8).reshape(y.size, -1)
            cells = (bytes_x == bytes_y).all(axis=1)
        else:
            cells = np.ones(0, bool)
        differing += int(np.count_nonzero(~cells))
        identical = identical and bool(cells.all())
        with np.errstate(all="ignore"):
            d = np.abs(x.astype(np.float64) - y.astype(np.float64))
        d = d[~np.isnan(d)]
        if d.size:
            max_diff = max(max_diff, float(d.max()))
    return {"bitwise_identical": identical, "max_abs_difference": max_diff if math.isfinite(max_diff) else "inf",
            "differing_elements": differing}


# ----------------------------------------------------------------- timing

def sample_stats(samples: list[float]) -> dict[str, Any]:
    if not samples:
        return {"n": 0}
    return {
        "n": len(samples), "median": statistics.median(samples), "mean": statistics.fmean(samples),
        "sd": statistics.stdev(samples) if len(samples) > 1 else 0.0, "min": min(samples), "max": max(samples),
    }


def geometric_mean(values: list[float]) -> float | None:
    values = [v for v in values if isinstance(v, (int, float)) and v > 0]
    return float(math.exp(sum(math.log(v) for v in values) / len(values))) if values else None


# ------------------------------------------------------------ environment

def _run(argv: list[str], timeout: float = 10.0) -> str | None:
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        return (done.stdout or done.stderr).strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _sysctl(*names: str) -> dict[str, str | None]:
    return {name: _run(["sysctl", "-n", name]) for name in names} if shutil.which("sysctl") else {}


@lru_cache(maxsize=None)
def _static_machine() -> dict[str, Any]:
    info: dict[str, Any] = {
        "hostname": platform.node(), "os": platform.platform(), "os_release": platform.release(),
        "os_version": platform.mac_ver()[0] or platform.version(), "machine": platform.machine(),
        "logical_cores": os.cpu_count(), "cpu_model": None, "physical_cores": None, "performance_cores": None,
        "efficiency_cores": None, "memory_bytes": None, "caches": {},
    }
    if sys.platform == "darwin":
        s = _sysctl("machdep.cpu.brand_string", "hw.physicalcpu", "hw.perflevel0.physicalcpu", "hw.perflevel1.physicalcpu",
                    "hw.memsize", "hw.l1dcachesize", "hw.l2cachesize", "hw.perflevel0.l2cachesize", "hw.perflevel1.l2cachesize",
                    "hw.cachelinesize", "kern.osversion")
        num = lambda key: int(s[key]) if s.get(key) and s[key].isdigit() else None  # noqa: E731
        info.update(cpu_model=s.get("machdep.cpu.brand_string"), physical_cores=num("hw.physicalcpu"),
                    performance_cores=num("hw.perflevel0.physicalcpu"), efficiency_cores=num("hw.perflevel1.physicalcpu"),
                    memory_bytes=num("hw.memsize"), os_build=s.get("kern.osversion"),
                    caches={k: num(k) for k in ("hw.l1dcachesize", "hw.l2cachesize", "hw.perflevel0.l2cachesize",
                                                "hw.perflevel1.l2cachesize", "hw.cachelinesize")})
    elif Path("/proc/cpuinfo").exists():
        text = Path("/proc/cpuinfo").read_text(errors="replace")
        model = re.search(r"model name\s*:\s*(.+)", text)
        info["cpu_model"] = model.group(1).strip() if model else None
        try:
            info["memory_bytes"] = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (ValueError, OSError):
            pass
    return info


@lru_cache(maxsize=None)
def _compiler(command: str | None, path: str | None) -> dict[str, Any]:
    if not command:
        return {"build_command": None, "compiler": None, "compiler_path": None, "compiler_version": None}
    words = command.split()
    first = words[0] if words else None
    resolved = shutil.which(first, path=path) if first else None
    version = _run([resolved, "--version"]) if resolved else None
    return {"build_command": command, "compiler": first, "compiler_path": resolved,
            "compiler_version": version.splitlines()[0] if version else None, "compiler_version_full": version,
            "compile_flags": [w for w in words[1:] if w.startswith("-")]}


@lru_cache(maxsize=None)
def _track_python(python: str | None) -> dict[str, Any] | None:
    if not python or not Path(python).exists():
        return None
    script = ("import json,sys,platform;v={'python':sys.version.split()[0],'executable':sys.executable}\n"
              "for m in ('numpy','numba','llvmlite'):\n"
              "  try:\n    v[m]=__import__(m).__version__\n  except Exception:\n    v[m]=None\nprint(json.dumps(v))")
    out = _run([python, "-c", script], timeout=60)
    try:
        return json.loads(out.splitlines()[-1]) if out else None
    except ValueError:
        return {"error": out[-300:]}


def environment(*, build_command: str | None = None, search_path: str | None = None, track_python: str | None = None,
                backend: str | None = None, machine_file: dict[str, Any] | None = None) -> dict[str, Any]:
    """Fingerprint of the machine an evaluation ran on. Static parts are cached;
    load, power and thermal state are read at every call."""
    load = os.getloadavg() if hasattr(os, "getloadavg") else None
    power = _run(["pmset", "-g", "batt"], timeout=5) if shutil.which("pmset") else None
    therm = _run(["pmset", "-g", "therm"], timeout=5) if shutil.which("pmset") else None
    return {
        **_static_machine(),
        "backend": backend,
        "threads_available": os.cpu_count(),
        "thread_limit_imposed": None,  # the candidate may use every core; nothing pins or limits threads
        "judge_python": sys.version.split()[0],
        "judge_numpy": np.__version__,
        "track_python": _track_python(track_python),
        **_compiler(build_command, search_path),
        "load_average_1_5_15": list(load) if load else None,
        "power_source": power.splitlines()[0] if power else None,
        "thermal_state": therm,
        "calibration": machine_file,
        # GPU fields: placeholders until the gpu backend exists (no GPU on this machine).
        "gpu_name": None, "gpu_driver": None, "gpu_cuda_version": None, "gpu_sm_clock_mhz": None,
        "gpu_memory_clock_mhz": None, "gpu_clocks_locked": None, "gpu_power_limit_w": None,
        "captured_at": time.time(),
    }


# ------------------------------------------------------------- versions

HARNESS_ROOT = Path(__file__).resolve().parent
V2_ROOT_DIR = HARNESS_ROOT.parent
# Outside the package, files that decide what the agent is told or how it is
# judged: the prompt texts and the rubric.
HARNESS_EXTRA = ["prompts", "rubric.yaml"]


def _hash_files(paths: list[Path], root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in paths if p.is_file()):
        digest.update(str(path.relative_to(root)).encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


# The same digest as _hash_files, over bytes already read (relative path ->
# bytes): a backend hashes exactly the bytes it captured (review Astra 2, #1).
def hash_bytes(files: dict[str, bytes], root: Path) -> str:
    digest = hashlib.sha256()
    for relative in sorted(files, key=lambda name: root / name):
        digest.update(relative.encode() + b"\0" + files[relative] + b"\0")
    return digest.hexdigest()


# Every file below `folder`, except byte-code caches (they follow the sources).
def _tree_files(folder: Path) -> list[Path]:
    if folder.is_file():
        return [folder]
    if not folder.is_dir():
        return []
    return [p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"]


# Why: "equal hashes mean an equal evaluator" holds only if every file that
# can change a verdict, a time, the prompt, the selection or step accounting
# is hashed: so the whole akolbench package (judge, backends, runtime, bench
# client, agent runner, post-session tools, prices), prompts/ and rubric.yaml,
# and the task folder recursively (an oracle may import a helper from a
# subfolder). Not cached: a task edited during a long final batch is seen.
# The toolchain is identified by its `--version` text only (environment).
def evaluator_version(task_root: str, track_root: str) -> dict[str, Any]:
    """Hashes of everything that decides a verdict or a time: the harness
    package, prompts and rubric, the whole task folder and the track."""
    task, track = Path(task_root), Path(track_root)
    try:
        from importlib.metadata import version

        package = version("akolbench")
    except Exception:
        package = None
    harness = _tree_files(HARNESS_ROOT) + [p for name in HARNESS_EXTRA for p in _tree_files(V2_ROOT_DIR / name)]
    # Why (review Astra #8): authoring evidence (task/authoring/: timing
    # reports, notes, test helpers) does not decide a verdict; it has its own
    # digest, so editing a report does not change the task's identity.
    files = _tree_files(task)
    authoring = [p for p in files if p.relative_to(task).parts[:1] == ("authoring",)]
    return {
        "harness_package_version": package,
        "judge_code_sha256": _hash_files(harness, V2_ROOT_DIR),
        "judge_code_scope": "akolbench/ (every file), prompts/, rubric.yaml",
        "task_sha256": _hash_files([p for p in files if p not in authoring], task),
        "task_scope": "the task folder recursively, without authoring/",
        "authoring_sha256": _hash_files(authoring, task),
        "track_sha256": _hash_files(_tree_files(track), track),
    }


def result_digest(result: dict[str, Any]) -> str:
    """sha256 of the result as stored, without its own digest field."""
    body = {k: v for k, v in result.items() if k != "result_sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


def sources_digest(sources: dict[str, bytes]) -> dict[str, str]:
    return {name: hashlib.sha256(data).hexdigest() for name, data in sorted(sources.items())}


# ------------------------------------------------------------ agent steps

# Order = priority when one command does several things.
CATEGORIES = [
    ("judge-submit", r"\bbench\s+submit\b"),
    ("judge-run", r"\bbench\s+run\b"),
    ("judge-check", r"\bbench\s+check\b"),
    ("judge-status", r"\bbench\s+status\b"),
    ("build", r"\b(clang\+\+|clang|g\+\+|gcc|c\+\+|cc|nvcc|make|cmake|ninja|julia|ld)\b|python3?\s+-m\s+(py_compile|compileall)"),
    ("edit", r"(^|[;&|]\s*|\s)(cat|printf|echo)\b[^\n]*>\s*[\w./-]+|<<\s*['\"]?\w+|\bsed\s+-i|\bperl\s+-[a-z]*i|\btee\b|"
             r"\bpatch\b|\bapply_patch\b|\bmv\b|\bcp\b|\.write_text\(|\.write\(|open\([^)]*['\"]w"),
    ("local-run", r"(^|[;&|]\s*|\s)\./(?!bench\b)[\w.-]+|\bpython3?\s+[\w./-]+\.py\b|\bpython3?\s+-c\b|\btime\s+\./"),
    ("read", r"\b(cat|head|tail|less|more|grep|rg|sed\s+-n|awk|ls|find|wc|nl|diff|file|stat|tree|which|man)\b"),
]
_CATEGORY_RE = [(name, re.compile(pattern)) for name, pattern in CATEGORIES]


def command_categories(command: str | None) -> list[str]:
    if not command:
        return []
    return [name for name, pattern in _CATEGORY_RE if pattern.search(command)]


def command_category(command: str | None) -> str:
    """One coarse label: the first match in CATEGORIES order, else 'other'
    ('none' for a reply without a tool call)."""
    if command is None:
        return "none"
    found = command_categories(command)
    return found[0] if found else "other"


TOKEN_KINDS = ("input", "output", "reasoning", "cache_read", "cache_write")


def total_tokens(tokens: dict[str, int]) -> int:
    # reasoning tokens are part of output tokens (as the providers bill them), so not added again
    return sum(int(tokens.get(k, 0) or 0) for k in ("input", "output", "cache_read", "cache_write"))


# The uncapped speedup a judged version's score is built from: the geometric
# mean over regimes for a task with scored regimes, else the one speedup.
def _scoring_speedup(entry: dict[str, Any] | None) -> float | None:
    if entry is None:
        return None
    value = entry.get("regime_geometric_mean_speedup") if entry.get("regime_speedups") else entry.get("speedup")
    return float(value) if isinstance(value, (int, float)) else None


def _score_of(entry: dict[str, Any] | None) -> float | None:
    return float(entry.get("score") or 1.0) if entry is not None else None


def progress_summary(*, per_step: list[dict[str, Any]], runs: list[dict[str, Any]], submissions: list[dict[str, Any]],
                     compactions: list[dict[str, Any]], started: float) -> dict[str, Any]:
    """First-correct metrics, the incumbent, and best-so-far curves.

    A judged version is a run or a submission (checks are not judged). Its
    `agent_step` is the step during which `./bench` was called; tokens and
    dollars "to" it are cumulative through that step (compaction calls made
    before that step included).
    """
    judged = sorted([{"kind": "run", **r} for r in runs] + [{"kind": "submit", **s} for s in submissions],
                    key=lambda e: (e.get("t") or 0.0, e.get("elapsed") or 0.0))
    cumulative, cost, tokens = [], 0.0, dict.fromkeys(TOKEN_KINDS, 0)
    by_step: dict[int, dict[str, Any]] = {}
    counted: set[int] = set()
    for step in per_step:
        for index, event in enumerate(compactions):
            if index not in counted and int(event.get("after_step", 0)) < int(step["step"]):
                usage = event.get("summary_usage") or {}
                for kind in TOKEN_KINDS:
                    tokens[kind] += int(usage.get(kind, 0) or 0)
                cost += float(event.get("summary_cost_usd") or 0.0)
                counted.add(index)
        for kind in TOKEN_KINDS:
            tokens[kind] += int((step.get("tokens") or {}).get(kind, 0) or 0)
        cost += float(step.get("cost_usd") or 0.0)
        point = {"step": step["step"], "cumulative_cost_usd": cost, "cumulative_tokens": total_tokens(tokens),
                 "cumulative_tokens_by_kind": dict(tokens), "elapsed_seconds": (step.get("ended") or step.get("started") or started) - started}
        cumulative.append(point)
        by_step[int(step["step"])] = point

    def at(step: int | None) -> dict[str, Any]:
        if step is None or not by_step:
            return {}
        eligible = [s for s in by_step if s <= step]
        return by_step[max(eligible)] if eligible else {}

    def first(entries: list[dict[str, Any]]) -> dict[str, Any] | None:
        for index, entry in enumerate(entries, start=1):
            if entry.get("correct"):
                point = at(entry.get("agent_step"))
                return {
                    "iteration": index, "kind": entry["kind"], "number": entry["number"], "agent_step": entry.get("agent_step"),
                    "seconds_from_start": (entry["t"] - started) if entry.get("t") else None,  # the request's arrival
                    # when its verdict was known (review Astra #7): arrival + the whole evaluation
                    "seconds_from_start_to_verdict": (entry["t_completed"] - started) if entry.get("t_completed") else None,
                    "tokens": point.get("cumulative_tokens"), "tokens_by_kind": point.get("cumulative_tokens_by_kind"),
                    "cost_usd": point.get("cumulative_cost_usd"), "speedup": entry.get("speedup"),
                }
        return None

    # Why: the incumbent is ranked the way the judge scores (`score`: for a
    # task with scored regimes max(1, geometric mean of the raw regime
    # speedups), otherwise max(1, speedup)); ties are broken by the uncapped
    # speedup the score is built from (the regime geometric mean, else the
    # speedup), so for a one-call task the ranking is the old one by speedup.
    # The best regime-1 (scored call) speedup is kept separately.
    def rank(entry: dict[str, Any]) -> tuple[float, float]:
        raw = entry.get("regime_geometric_mean_speedup") if entry.get("regime_speedups") else entry.get("speedup")
        return (float(entry.get("score") or 1.0), float(raw) if isinstance(raw, (int, float)) else float("-inf"))

    incumbent: dict[str, Any] | None = None
    best_regime1, best_score, streak, sequence = None, 1.0, 0, []
    for entry in judged:
        improved = False
        if entry.get("correct") and entry.get("speedup") is not None:
            if incumbent is None or rank(entry) > rank(incumbent):
                incumbent, improved = entry, True
            if best_regime1 is None or entry["speedup"] > best_regime1:
                best_regime1 = float(entry["speedup"])
        if entry["kind"] == "submit" and entry.get("correct"):
            best_score = max(best_score, float(entry.get("score") or 1.0))
        streak = 0 if improved else streak + 1
        sequence.append({"kind": entry["kind"], "number": entry["number"], "agent_step": entry.get("agent_step"),
                         "correct": entry.get("correct"), "speedup": entry.get("speedup"), "score": entry.get("score"),
                         "incumbent_speedup": _scoring_speedup(incumbent), "incumbent_score": _score_of(incumbent),
                         "incumbent_regime1_speedup": best_regime1, "best_submission_score": best_score,
                         "no_improvement_streak": streak})
    best_speedup = _scoring_speedup(incumbent)

    curve = []
    for point in cumulative:
        done = [e for e in sequence if e["agent_step"] is not None and e["agent_step"] <= point["step"]]
        curve.append({**{k: v for k, v in point.items() if k != "cumulative_tokens_by_kind"},
                      "best_submission_score": done[-1]["best_submission_score"] if done else 1.0,
                      "incumbent_speedup": done[-1]["incumbent_speedup"] if done else None,
                      "incumbent_score": done[-1]["incumbent_score"] if done else None})
    by_dollars, last = [], None
    for point in curve:
        key = (point["best_submission_score"], point["incumbent_speedup"])
        if key != last:
            by_dollars.append({"cost_usd": point["cumulative_cost_usd"], "step": point["step"],
                               "best_submission_score": point["best_submission_score"], "incumbent_speedup": point["incumbent_speedup"]})
            last = key
    return {
        "judged_sequence": sequence,
        "first_correct_judged": first(judged),
        "first_correct_submission": first([e for e in judged if e["kind"] == "submit"]),
        "first_correct_iteration": (first(judged) or {}).get("iteration"),
        "tokens_to_correctness": (first(judged) or {}).get("tokens"),
        "incumbent_speedup": best_speedup,
        "incumbent_score": _score_of(incumbent),
        "incumbent": ({"kind": incumbent["kind"], "number": incumbent["number"]} if incumbent else None),
        "incumbent_regime1_speedup": best_regime1,
        "best_submission_score": best_score,
        "no_improvement_streak": streak,
        "best_so_far_by_step": curve,
        "best_so_far_by_dollars": by_dollars,
    }
