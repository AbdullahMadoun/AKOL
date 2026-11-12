#!/usr/bin/env bash
# Claim one trial at a time from logs/v3-pending-trials.txt and run it.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source "$ROOT/scripts/v3_trial_claim.sh"

WORKER_ID="${1:-0}"
QUEUE_FILE="${KAB_QUEUE_FILE:-logs/v3-pending-trials.txt}"
PENDING_LOCK="$ROOT/logs/v3-pending-trials.lock"
KAB=.venv/bin/kernel-agent-bench
BASELINE="${KAB_BASELINE:?set KAB_BASELINE}"
STUDY=config/study.yaml
ORCD=config/orcd.yaml
OPUS_BUDGET_USD="${KAB_OPUS_BUDGET_USD:-200}"
OPUS_MAX_TOKENS="${KAB_OPUS_MAX_TOKENS:-35000000}"
STUDY_ID=gray-scott-notebook-v3"

set -a
# shellcheck disable=SC1091
source .env
set +a

opus_budget_ok() {
  local model="$1"
  [[ "$model" != "opus-5.5" ]] && return 0
  # shellcheck disable=SC2046
  set -- $(.venv/bin/python scripts/v3_opus_usage.py)
  local spend="$1" billed="$2"
  if awk "BEGIN{exit !($spend >= $OPUS_BUDGET_USD)}"; then
    echo "$(date '+%F %T') worker-$WORKER_ID Opus budget stop: \$$spend" >&2
    return 1
  fi
  if (( billed >= OPUS_MAX_TOKENS )); then
    echo "$(date '+%F %T') worker-$WORKER_ID Opus token stop: $billed" >&2
    return 1
  fi
  return 0
}

parse_trial() {
  local trial="$1"
  local short="${trial#${STUDY_ID}-}"
  REP="${short##*-r}"
  short="${short%-r*}"
  MODEL="${short##*-}"
  TRACK="${short%-${MODEL}}"
}

pop_trial() {
  exec 8>"$PENDING_LOCK"
  flock 8
  [[ -s "$QUEUE_FILE" ]] || return 1
  local trial
  trial=$(head -n1 "$QUEUE_FILE")
  tail -n +2 "$QUEUE_FILE" >"$QUEUE_FILE.tmp" && mv "$QUEUE_FILE.tmp" "$QUEUE_FILE"
  flock -u 8
  printf '%s' "$trial"
}

need_orcd() {
  case "$1" in
    julia-cuda | julia-ka | cpp | python-triton) return 0 ;;
    *) return 1 ;;
  esac
}

run_one() {
  local trial="$1"
  parse_trial "$trial"
  local log="logs/$trial.log"
  local model="$MODEL"
  if [[ "$model" == "gpt-6-astra" ]]; then
    return 0
  fi
  if ! opus_budget_ok "$model"; then
    exit 2
  fi
  if grep -q "\"trial_id\": *\"$trial\"" results/trials.jsonl 2>/dev/null; then
    echo "$(date '+%F %T') worker-$WORKER_ID skip done $trial"
    return 0
  fi
  if ! v3_trial_claim "$trial"; then
    echo "$(date '+%F %T') worker-$WORKER_ID skip claimed $trial"
    return 0
  fi
  trap 'v3_trial_release "$trial"' RETURN
  local orcd_args=()
  if need_orcd "$TRACK"; then
    if ! ssh -O check -o "ControlPath=$HOME/.ssh/kab-%r@%h:%p" \
      sqcheng@orcd-login.mit.edu 2>/dev/null; then
      echo "$(date '+%F %T') worker-$WORKER_ID SSH down; re-queue $trial" >&2
      echo "$trial" >>"$QUEUE_FILE"
      exit 1
    fi
    orcd_args=(--orcd "$ORCD")
  fi
  echo "$(date '+%F %T') worker-$WORKER_ID run $trial"
  if "$KAB" interrupted --trial "$trial" >/dev/null 2>&1; then
    "$KAB" continue --trial "$trial" >>"$log" 2>&1
  else
    "$KAB" start \
      --study "$STUDY" \
      "${orcd_args[@]}" \
      --model "$model" \
      --language "$TRACK" \
      --replicate "$REP" \
      --baseline "$BASELINE" >>"$log" 2>&1
  fi
  echo "$(date '+%F %T') worker-$WORKER_ID exit=$? $trial"
}

echo "$(date '+%F %T') worker-$WORKER_ID started"
while trial=$(pop_trial); do
  run_one "$trial" || true
done
echo "$(date '+%F %T') worker-$WORKER_ID queue empty"
