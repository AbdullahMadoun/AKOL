#!/bin/bash
# The screen-4 run, as used on 4 Dec: P5 + P7, 4 sessions per model, 60 steps,
# plus one recall call per model and task (no tools, 32k output limit).
# Three workers (one per model) run at once, so timings are noisy: screening only.
# For a confirmatory run, use SERIAL=1 on a quiet machine (see ../../CONTRIBUTING.md).
# Needs ANTHROPIC_API_KEY in the environment.
# Usage: scripts/run_screen.sh [recall]      (env: SERIAL=1 for one session at a time; REPS=n sessions per model and task)
cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH="$PWD"
A="${PYTHON:-.venv/bin/python} -m akolbench.cli"
STUDY=screen4-cpu
TASKS="p5-mpspmv p7-sptrsv"
mkdir -p logs/screen4
cap() { case $1 in *haiku*) echo 1.5;; *sonnet*) echo 5;; *opus*) echo 8;; *fable*) echo 10;; esac; }
recall() { for m in "$@"; do for t in $TASKS; do $A recall --task $t --track cpu-cpp --model $m 2>&1 | tail -2; done; done > logs/screen4/recall.log 2>&1; }
worker() { local m=$1 reps=$2
  for rep in $(seq 1 $reps); do for t in $TASKS; do
    echo "=== $(date +%H:%M:%S) $m $t r$rep"
    $A trial --task $t --track cpu-cpp --model $m --study $STUDY --replicate $rep --steps 60 \
      --max-usd $(cap $m) --study-max-usd ${STUDY_MAX:-70} --wall-hours 1.5 2>&1 | tail -3
  done; done > logs/screen4/$(echo $m | sed 's#anthropic/claude-##').log 2>&1; }
if [ "$1" = recall ]; then recall anthropic/claude-haiku-5-5 anthropic/claude-sonnet-5-5 anthropic/claude-opus-5-5; exit; fi
MODELS="anthropic/claude-haiku-5-5 anthropic/claude-sonnet-5-5 anthropic/claude-opus-5-5"
if [ "${SERIAL:-0}" = 1 ]; then
  # Scored data: one session at a time, models interleaved by replicate so that
  # slow drift of the machine does not fall on one model.
  recall $MODELS
  for rep in $(seq 1 ${REPS:-4}); do for m in $MODELS; do
    for t in $TASKS; do
      echo "=== $(date +%H:%M:%S) $m $t r$rep" >> logs/screen4/serial.log
      $A trial --task $t --track cpu-cpp --model $m --study $STUDY --replicate $rep --steps 60 \
        --max-usd $(cap $m) --study-max-usd ${STUDY_MAX:-70} --wall-hours 1.5 2>&1 | tail -3 >> logs/screen4/serial.log
    done
  done; done
else
  # Screening: three workers at once (as on 4 Dec); timings are noisy.
  recall $MODELS &
  for m in $MODELS; do worker $m ${REPS:-4} & done
  wait
fi
echo "=== screen done $(date +%H:%M:%S)" >> logs/screen4/done.log
