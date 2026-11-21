#!/usr/bin/env bash
# Per-trial lock so parallel workers never run the same trial twice (portable; no flock(1)).
# Sourced by the queue scripts; do not change the caller's set -e.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CLAIM_DIR="$ROOT/.kernel-agent-bench/claims"
mkdir -p "$CLAIM_DIR"

v3_trial_claim() {
  local trial="$1"
  local claim="$CLAIM_DIR/${trial}.claim"
  if ! mkdir "$claim" 2>/dev/null; then
    # Stale claim if owner is gone.
    if [[ -f "$claim/pid" ]]; then
      local owner
      owner=$(<"$claim/pid")
      if ! kill -0 "$owner" 2>/dev/null; then
        rm -rf "$claim"
        mkdir "$claim" 2>/dev/null || return 1
      else
        return 1
      fi
    else
      return 1
    fi
  fi
  echo $$ >"$claim/pid"
  return 0
}

v3_trial_release() {
  local trial="$1"
  rm -rf "$CLAIM_DIR/${trial}.claim"
}
