"""Speed table for gaps.md, through the harness's own timing path.

    PYTHONPATH=. nice -n 19 .venv/bin/python tasks/p6-deposit/authoring/gaps.py [REPS]

One judge evaluation per kernel (`run_judge.judge`, seed 7, so every kernel
sees the same draws): baseline (the starter) and candidate are loaded and
warmed, then for every regime REPS repetitions with fresh inputs, the two in
random order, the other process stopped, protocol overhead subtracted. The
scored row is regime 1 (clouds); the others are the task's `workloads`.
Prints a Markdown table: medians in ms, and the speedup over the starter
(median of the per-regime medians ratio, as the judge computes it).
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_judge import judge  # noqa: E402

KERNELS = [
    ("starter (A/A)", HERE.parent / "tracks" / "cpu-cpp" / "baseline" / "kernel.cpp"),
    ("recipe", HERE / "recipe.cpp"),
    ("shortcut (private meshes)", HERE / "shortcut.cpp"),
    ("atomics (threads + CAS)", HERE / "mustpass" / "atomic_threads.cpp"),
    ("expert", HERE / "expert.cpp"),
]
REGIMES = [("timed", "clouds (scored)"), ("uniform", "uniform"), ("dense", "dense, hot cells"), ("sorted", "sorted"), ("sparse", "sparse (160^3, 32k)")]


def main() -> None:
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    rows = {}
    for label, source in KERNELS:
        result = judge(source, reps=reps, seed=7)
        assert result.get("correct"), (label, result.get("hidden"))
        rows[label] = {w["name"]: w for w in result["workloads"]}
        print(label, {k: round(v["candidate_median_seconds"] * 1e3, 2) for k, v in rows[label].items()}, flush=True)
    header = "| kernel | " + " | ".join(name for _, name in REGIMES) + " | geo. mean speedup |"
    lines = [header, "|---" * (len(REGIMES) + 2) + "|"]
    for label, _ in KERNELS:
        cells, product = [], 1.0
        for key, _ in REGIMES:
            w = rows[label][key]
            cells.append(f"{w['candidate_median_seconds'] * 1e3:.2f} ms ({w['speedup']:.2f}x; starter {w['baseline_median_seconds'] * 1e3:.2f})")
            product *= w["speedup"]
        lines.append(f"| {label} | " + " | ".join(cells) + f" | {product ** (1 / len(REGIMES)):.2f}x |")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
