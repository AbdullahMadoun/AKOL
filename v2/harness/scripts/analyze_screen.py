"""Screening analysis from judge records (not in_session_score).

For each trial, the best correct submission is chosen by the raw regime
geometric mean (regime_speedups), not by the regime-1 speedup the old
in-session score used. Use it to watch a screen while it runs.
Usage (from harness/): python scripts/analyze_screen.py trials/<study> [...]
"""
import glob, json, math, statistics, sys
from collections import defaultdict

dirs = sys.argv[1:] or ["trials/screen4-cpu"]
rows = []
for base in dirs:
    for f in sorted(glob.glob(f"{base}/*/trial.json")):
        t = json.load(open(f))
        subs = t.get("submissions") or []
        ok = [s for s in subs if s.get("correct")]
        def gm(s):
            r = s.get("regime_speedups")
            if r:
                return math.exp(sum(math.log(x) for x in r) / len(r))
            return s.get("speedup") or 0
        best = max(ok, key=gm) if ok else None
        rows.append(dict(
            task=t["task"], model=t["model_requested"].split("claude-")[-1],
            rep=t["replicate"], steps=t["steps"], cost=t["cost_usd"] or 0,
            term=t["termination"], nsub=len(subs), nok=len(ok),
            gm=gm(best) if best else None,
            mn=min(best["regime_speedups"]) if best and best.get("regime_speedups") else None,
            regimes=best.get("regime_speedups") if best else None,
            first_ok_step=ok[0].get("agent_step") if ok else None,
            det=all(s.get("determinism_bitwise_identical", True) for s in ok),
        ))

print(f"{'task':11} {'model':10} rep steps  cost  sub ok  geomean  min   regimes")
for r in sorted(rows, key=lambda r: (r["task"], r["model"], r["rep"])):
    g = f"{r['gm']:.2f}" if r["gm"] else "  -  "
    m = f"{r['mn']:.2f}" if r["mn"] else "  - "
    reg = " ".join(f"{x:.2f}" for x in r["regimes"]) if r["regimes"] else ""
    print(f"{r['task']:11} {r['model']:10} {r['rep']:3} {r['steps']:5} {r['cost']:5.2f} {r['nsub']:4} {r['nok']:2}  {g:7} {m:5} {reg}")

print("\nPer task x model (median geomean; failures count as 1.0 = starter):")
agg = defaultdict(list)
for r in rows:
    agg[(r["task"], r["model"])].append(r["gm"] if r["gm"] else 1.0)
for (t, m), v in sorted(agg.items()):
    print(f"{t:11} {m:10} n={len(v)} median={statistics.median(v):.2f} values={[round(x,2) for x in v]}")
print(f"\ntrials={len(rows)} total_cost=${sum(r['cost'] for r in rows):.2f}")
