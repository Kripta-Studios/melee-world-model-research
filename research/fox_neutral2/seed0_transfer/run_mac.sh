#!/bin/sh
set -eu

ROOT=/Users/alvaroschwiedopsouto/codex/melee-world-model-arm64-probe
LIVE=$ROOT/melee-llm
RUNTIME=$ROOT/seed0_neutral2_runtime
OUT=$ROOT/evidence/fox_neutral2_seed0_transfer
export PYTHONPATH="$RUNTIME:$LIVE/train"
export SEED0_NEUTRAL2_RUNTIME=$RUNTIME
export FARM_FAYNT_DEVICE=cpu
export FARM_FAYNT_THREADS=2
export FARM_FAYNT_WEIGHTS=$LIVE/vendor/Faynt-Tournament/weights
export MELEE_SIM=$ROOT/melee-brute
export MSL_DATA_DIR=$ROOT/msl-data/raw

test ! -e "$OUT"
mkdir -p "$OUT"
date -Iseconds >"$OUT/started_at.txt"
cd "$LIVE/train"

run_cell() {
  id=$1 stage=$2 seed=$3 a=$4 b=$5
  dir=$OUT/$id
  mkdir -p "$dir"
  export SEED0_EXPECTED_GAME_SEED=$seed
  export FARM_NEUTRAL2_METRICS=$dir/selector_metrics.json
  /usr/bin/time -p ../.venv/bin/python "$RUNTIME/run_seed0_neutral2.py" \
    "$a" "$b" --games 1 --lanes 1 --workers 1 --seed "$seed" \
    --stages "$stage" --out "$dir" --no-graph >"$dir/run.log" 2>&1
}

C='faynt:10M-Arena,neutral2=1/FOX'
V='faynt:10M-Arena/FOX'
run_cell bf_p1 BATTLEFIELD 16600 "$C" "$V"
run_cell bf_p2 BATTLEFIELD 16601 "$V" "$C"
run_cell fd_p1 FINAL_DESTINATION 16602 "$C" "$V"
run_cell fd_p2 FINAL_DESTINATION 16603 "$V" "$C"
date -Iseconds >"$OUT/finished_at.txt"
