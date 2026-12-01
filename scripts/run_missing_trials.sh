#!/usr/bin/env bash
# Missing gray-scott-julia-backends-v2 trials on one pinned baseline.
#   scripts/run_missing_trials.sh cpu   # local CPU tracks, one trial at a time
#   scripts/run_missing_trials.sh gpu   # H200 tracks; run ssh-check first (Duo)
# Each trial logs to logs/<trial>.log. A failed trial does not stop the queue.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

QUEUE="${1:?usage: run_missing_trials.sh cpu|cpu-rerun|gpu}"
BASELINE="${KAB_BASELINE:-0e81d5e67265583bac1282f330a76afdea6b7f7b}"
KAB=.venv/bin/kernel-agent-bench
STUDY=config/study.yaml
ORCD=config/orcd.yaml

set -a
# shellcheck disable=SC1091
source .env
set +a
mkdir -p logs

case "$QUEUE" in
  cpu)
    TRIALS=(
      "julia-cpu composer-2.5 2"
      "julia-cpu opus-5.5 1"
      "julia-cpu kimi-k3 2"
      "cpp-cpu composer-2.5 1"
      "cpp-cpu opus-5.5 1"
      "cpp-cpu kimi-k3 1"
    )
    ORCD_ARGS=()
    ;;
  cpu-rerun)
    # cpp-cpu r1 used the per-step thread-spawn baseline; Opus r1 crashed on max_turns.
    BASELINE="${KAB_BASELINE:-3cdfaf227f90ba3b95a9b319497be6cf15b61a20}"
    TRIALS=(
      "julia-cpu opus-5.5 2"
      "cpp-cpu composer-2.5 2"
      "cpp-cpu opus-5.5 2"
      "cpp-cpu kimi-k3 2"
    )
    ORCD_ARGS=()
    ;;
  gpu)
    "$KAB" ssh-check --orcd "$ORCD" || exit 1
    TRIALS=(
      "julia-cuda composer-2.5 3"
      "julia-cuda kimi-k3 3"
      "julia-ka composer-2.5 2"
      "julia-ka kimi-k3 2"
      "cpp composer-2.5 3"
      "cpp kimi-k3 1"
      "julia-cuda opus-5.5 2"
    )
    ORCD_ARGS=(--orcd "$ORCD")
    ;;
  *)
    echo "queue must be cpu or gpu" >&2
    exit 2
    ;;
esac

for entry in "${TRIALS[@]}"; do
  read -r LANG MODEL REP <<<"$entry"
  TRIAL="gray-scott-julia-backends-v2-$LANG-$MODEL-r$REP"
  LOG="logs/$TRIAL.log"
  if grep -q "\"trial_id\": *\"$TRIAL\"" results/trials.jsonl 2>/dev/null; then
    echo "$(date '+%F %T') skip $TRIAL (already recorded)"
    continue
  fi
  if [[ "$QUEUE" == gpu ]] && ! ssh -O check -o "ControlPath=$HOME/.ssh/kab-%r@%h:%p" sqcheng@orcd-login.mit.edu 2>/dev/null; then
    echo "$(date '+%F %T') ORCD ControlMaster is gone; rerun ssh-check, then this queue" >&2
    exit 1
  fi
  echo "$(date '+%F %T') start $TRIAL baseline=$BASELINE"
  "$KAB" start \
    --study "$STUDY" \
    ${ORCD_ARGS[@]+"${ORCD_ARGS[@]}"} \
    --model "$MODEL" \
    --language "$LANG" \
    --replicate "$REP" \
    --baseline "$BASELINE" >"$LOG" 2>&1
  rc=$?
  echo "$(date '+%F %T') exit=$rc $TRIAL"
done
echo "$(date '+%F %T') $QUEUE queue done"
