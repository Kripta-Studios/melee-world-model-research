#!/bin/sh
set -eu

ROOT=/Users/alvaroschwiedopsouto/codex/melee-world-model-arm64-probe
LIVE=$ROOT/melee-llm
OUT=$ROOT/evidence/mac_risk1_confirm192
export PYTHONPATH=.
export FARM_FAYNT_DEVICE=cpu
export FARM_FAYNT_THREADS=6
export FARM_FAYNT_WEIGHTS=$LIVE/vendor/Faynt-Tournament/weights
export MELEE_SIM=$ROOT/melee-brute
export MSL_DATA_DIR=$ROOT/msl-data/raw

cd "$LIVE/train"

run_batch() {
  id=$1
  seed=$2
  a=$3
  b=$4
  dir=$OUT/batch_$id
  mkdir -p "$dir"
  test ! -e "$dir/results.jsonl"
  export FARM_TACTICAL_METRICS=$dir/selector_metrics.json
  /usr/bin/time -p ../.venv/bin/python ../local_overrides/run_faynt_tactical.py \
    "$a" "$b" --games 48 --lanes 48 --workers 1 --seed "$seed" \
    --stages BATTLEFIELD,FINAL_DESTINATION --out "$dir" --no-graph >"$dir/run.log" 2>&1
}

run_batch 1 15000 'faynt:10M-Arena,tactical=risk1/FOX' 'faynt:10M-Arena/FOX' &
wave1_a=$!
run_batch 2 15048 'faynt:10M-Arena/FOX' 'faynt:10M-Arena,tactical=risk1/FOX' &
wave1_b=$!
wait "$wave1_a"
wait "$wave1_b"

run_batch 3 15096 'faynt:10M-Arena,tactical=risk1/FOX' 'faynt:10M-Arena/FOX' &
wave2_a=$!
run_batch 4 15144 'faynt:10M-Arena/FOX' 'faynt:10M-Arena,tactical=risk1/FOX' &
wave2_b=$!
wait "$wave2_a"
wait "$wave2_b"
