#!/bin/sh
set -eu

ROOT=/Users/alvaroschwiedopsouto/codex/melee-world-model-arm64-probe
LIVE=$ROOT/melee-llm
OUT=$ROOT/evidence/order_cross_s15200_n12
export PYTHONPATH=.
export FARM_FAYNT_DEVICE=cpu
export FARM_FAYNT_THREADS=6
export FARM_FAYNT_WEIGHTS=$LIVE/vendor/Faynt-Tournament/weights
export MELEE_SIM=$ROOT/melee-brute
export MSL_DATA_DIR=$ROOT/msl-data/raw

test ! -e "$OUT"
mkdir -p "$OUT"
date -Iseconds >"$OUT/started_at.txt"
cd "$LIVE/train"

run_arm() {
  arm=$1
  a=$2
  b=$3
  dir=$OUT/$arm
  mkdir -p "$dir"
  export FARM_TACTICAL_METRICS=$dir/selector_metrics.json
  /usr/bin/time -p ../.venv/bin/python ../local_overrides/run_faynt_tactical.py \
    "$a" "$b" --games 12 --lanes 12 --workers 1 --seed 15200 \
    --stages BATTLEFIELD,FINAL_DESTINATION --out "$dir" --no-graph >"$dir/run.log" 2>&1
}

# Two distinct but functionally identical vanilla specs keep two brain groups in every arm.
run_arm risk_a \
  'faynt:10M-Arena,tactical=risk1,temperature=1.0/FOX' \
  'faynt:10M-Arena,temperature=1.00/FOX'
run_arm risk_b \
  'faynt:10M-Arena,temperature=1.0/FOX' \
  'faynt:10M-Arena,tactical=risk1,temperature=1.00/FOX'
run_arm vanilla \
  'faynt:10M-Arena,temperature=1.0/FOX' \
  'faynt:10M-Arena,temperature=1.00/FOX'
date -Iseconds >"$OUT/finished_at.txt"
