#!/usr/bin/env bash
# Kimi K3 on H200 (CUDA.jl then KernelAbstractions), replicate 1.
# Requires config/orcd.yaml with salloc_job_id: "" (sbatch per eval).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ ! -x .venv/bin/kernel-agent-bench ]]; then
  echo "Missing .venv — from $ROOT run: uv sync" >&2
  exit 1
fi
if [[ ! -f .env ]]; then
  echo "Missing .env (CURSOR_API_KEY, etc.)" >&2
  exit 1
fi
set -a
# shellcheck disable=SC1091
source .env
set +a

KAB=.venv/bin/kernel-agent-bench
STUDY=config/study.yaml
ORCD=config/orcd.yaml
BASELINE="${KAB_BASELINE:-3800d90fd6fcbd61c7291ff9a2be921c4b958821}"
MODEL=kimi-k3

echo "== SSH + Duo (opens ControlMaster for rsync/sbatch) =="
"$KAB" ssh-check --orcd "$ORCD"

for LANG in julia-cuda julia-ka; do
  echo ""
  echo "== $MODEL $LANG r1 =="
  "$KAB" start \
    --study "$STUDY" \
    --orcd "$ORCD" \
    --model "$MODEL" \
    --language "$LANG" \
    --replicate 1 \
    --baseline "$BASELINE"
done

echo ""
echo "Done. See results/trials.jsonl and results/agent_runs.jsonl"
