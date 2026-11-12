#!/usr/bin/env bash
# Run missing v3 trials with N workers (shared queue + per-trial locks).
# Safe with existing checkpoints: skips finished trials and trials already running.
#
#   KAB_BASELINE=... scripts/run_v3_parallel.sh cpu 3
#   KAB_BASELINE=... scripts/run_v3_parallel.sh gpu 2
#
# H200 evals still serialize on .kernel-agent-bench/h200.lock; agents run in parallel.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SLICE="${1:?usage: run_v3_parallel.sh cpu|gpu WORKERS}"
WORKERS="${2:?usage: run_v3_parallel.sh cpu|gpu WORKERS}"
BASELINE="${KAB_BASELINE:?set KAB_BASELINE}"
export KAB_BASELINE
export KAB_MODELS="${KAB_MODELS:-opus-5.5,kimi-k3}"
export KAB_OPUS_BUDGET_USD="${KAB_OPUS_BUDGET_USD:-200}"
export KAB_OPUS_MAX_TOKENS="${KAB_OPUS_MAX_TOKENS:-35000000}"
KAB=.venv/bin/kernel-agent-bench
ORCD=config/orcd.yaml

mkdir -p logs
export KAB_QUEUE_FILE="logs/v3-pending-${SLICE}.txt"
.venv/bin/python scripts/v3_enqueue_missing.py \
  --slice "$SLICE" \
  --models "$KAB_MODELS" \
  --output "$KAB_QUEUE_FILE"

if [[ "$SLICE" == gpu ]]; then
  HOLD=$("$KAB" hold-h200 --orcd "$ORCD") || exit 1
  echo "$(date '+%F %T') parallel-gpu holding H200 $HOLD"
fi

pids=()
for ((i = 0; i < WORKERS; i++)); do
  nohup bash scripts/run_v3_worker.sh "$i" >>"logs/v3-parallel-${SLICE}-w${i}.log" 2>&1 &
  pid=$!
  pids+=("$pid")
  echo "$(date '+%F %T') started worker $i pid $pid"
done

if [[ "${KAB_PARALLEL_WAIT:-0}" == "1" ]]; then
  for pid in "${pids[@]}"; do
    wait "$pid" || true
  done
  if [[ "$SLICE" == gpu ]]; then
    "$KAB" release-h200 --orcd "$ORCD" || true
  fi
  echo "$(date '+%F %T') parallel $SLICE done"
fi
