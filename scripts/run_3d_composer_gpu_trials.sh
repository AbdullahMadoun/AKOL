#!/usr/bin/env bash
# Composer 2.5 on the 3D H200 tracks, replicate-major.
# Julia CUDA, Julia KA, C++ OpenCL, Triton. Rust GPU is separate: its public
# check builds CubeCL locally.
#   KAB_BASELINE=<sha> scripts/run_3d_composer_gpu_trials.sh
# Holds one H200 for the queue and releases it at the end.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

BASELINE="${KAB_BASELINE:?set KAB_BASELINE to the pinned 3D commit}"
REPLICATES="${KAB_REPLICATES:-1 2 3}"
LANGS="${KAB_LANGS:-julia-cuda julia-ka cpp python-triton}"
MODEL=composer-2.5
KAB=.venv/bin/kernel-agent-bench
STUDY=config/study-3d.yaml
ORCD=config/orcd.yaml
STUDY_ID=gray-scott-3d-v1

if [[ ! -x $KAB ]]; then
  echo "Missing .venv — from $ROOT run: uv sync" >&2
  exit 1
fi
if [[ ! -f .env ]]; then
  echo "Missing .env" >&2
  exit 1
fi
set -a
# shellcheck disable=SC1091
source .env
set +a
mkdir -p logs
# shellcheck disable=SC1091
source "$ROOT/scripts/v3_trial_claim.sh"
set +e
set -uo pipefail

wait_for_orcd() {
  while ! ssh -O check -o "ControlPath=$HOME/.ssh/kab-%r@%h:%p" \
    sqcheng@orcd-login.mit.edu 2>/dev/null; do
    echo "$(date '+%F %T') ORCD ControlMaster is down; waiting 30s" >&2
    sleep 30
  done
}

hold_h200() {
  while true; do
    wait_for_orcd
    if HOLD=$("$KAB" hold-h200 --orcd "$ORCD"); then
      echo "$(date '+%F %T') holding H200 allocation $HOLD"
      return 0
    fi
    echo "$(date '+%F %T') hold-h200 failed; retrying in 30s" >&2
    sleep 30
  done
}

hold_h200

for REP in $REPLICATES; do
  for TRACK in $LANGS; do
    TRIAL="$STUDY_ID-$TRACK-$MODEL-r$REP"
    LOG="logs/$TRIAL.log"
    if grep -q "\"trial_id\": *\"$TRIAL\"" results/trials.jsonl 2>/dev/null; then
      echo "$(date '+%F %T') skip $TRIAL (already recorded)"
      continue
    fi
    if ! v3_trial_claim "$TRIAL"; then
      echo "$(date '+%F %T') skip $TRIAL (claimed by another runner)"
      continue
    fi
    trial_release() { v3_trial_release "$TRIAL"; }
    trap trial_release RETURN
    while true; do
      if grep -q "\"trial_id\": *\"$TRIAL\"" results/trials.jsonl 2>/dev/null; then
        echo "$(date '+%F %T') recorded $TRIAL"
        break
      fi
      wait_for_orcd
      if "$KAB" interrupted --trial "$TRIAL" >/dev/null 2>&1; then
        echo "$(date '+%F %T') continue $TRIAL"
        "$KAB" continue --trial "$TRIAL" >>"$LOG" 2>&1
        rc=$?
      else
        echo "$(date '+%F %T') start $TRIAL baseline=$BASELINE"
        "$KAB" start \
          --study "$STUDY" \
          --orcd "$ORCD" \
          --model "$MODEL" \
          --language "$TRACK" \
          --replicate "$REP" \
          --baseline "$BASELINE" >"$LOG" 2>&1
        rc=$?
      fi
      echo "$(date '+%F %T') exit=$rc $TRIAL"
      if grep -q "\"trial_id\": *\"$TRIAL\"" results/trials.jsonl 2>/dev/null; then
        echo "$(date '+%F %T') recorded $TRIAL"
        break
      fi
      echo "$(date '+%F %T') $TRIAL not recorded; retrying in 20s" >&2
      sleep 20
    done
  done
done

"$KAB" release-h200 --orcd "$ORCD"
echo "$(date '+%F %T') 3D composer GPU queue done"
