#!/bin/sh
set -eu

ROOT=/Users/alvaroschwiedopsouto/codex/melee-world-model-arm64-probe
LIVE=$ROOT/melee-llm
RUNTIME=$ROOT/greedy_ablation_runtime
OUT=$ROOT/evidence/fox_neutral2_greedy_ablation
export PYTHONPATH="$RUNTIME:$LIVE/train"
export FARM_FAYNT_DEVICE=cpu
export FARM_FAYNT_THREADS=4
export FARM_FAYNT_WEIGHTS=$LIVE/vendor/Faynt-Tournament/weights
export MELEE_SIM=$ROOT/melee-brute
export MSL_DATA_DIR=$ROOT/msl-data/raw

test "$(shasum -a 256 "$RUNTIME/faynt_backend_override.py" | awk '{print $1}')" = 5b66a98e15a528c16da251ff4a61011fc1644a8d4ea427504eee58f8673b93c6
test "$(shasum -a 256 "$RUNTIME/faynt_selector_ablation.py" | awk '{print $1}')" = 3fb61f9ec0a2b2b29bb9e6bfca33ee2491dbd44495ac1c502cf899068c469516
test "$(shasum -a 256 "$RUNTIME/run_ablation.py" | awk '{print $1}')" = ae7f6baab2b349158b6c5698128f5b2556774646991c0f24becb301cd1ad10fb
test "$(shasum -a 256 "$LIVE/local_overrides/faynt_backend_override.py" | awk '{print $1}')" = 0c223070da4a306a1f2fd973e409cba484e2e3ad1fabdd6a1f71e730474652bc

test ! -e "$OUT"
mkdir -p "$OUT"
date -Iseconds > "$OUT/started_at.txt"
cd "$LIVE/train"

run_batch() {
  id=$1; a=$2; b=$3
  dir=$OUT/$id
  mkdir -p "$dir"
  export FARM_NEUTRAL2_METRICS=$dir/selector_metrics.json
  /usr/bin/time -p ../.venv/bin/python "$RUNTIME/run_ablation.py" \
    "$a" "$b" --games 8 --lanes 8 --workers 1 --seed 16800 \
    --stages BATTLEFIELD,FINAL_DESTINATION --out "$dir" --no-graph \
    > "$dir/run.log" 2>&1
}

N='faynt:10M-Arena,neutral2=1/FOX'
G='faynt:10M-Arena,greedyall=1/FOX'
V='faynt:10M-Arena/FOX'

# Frozen interleaved order; no result inspection between batches.
run_batch neutral2_a "$N" "$V"
run_batch greedyall_a "$G" "$V"
run_batch neutral2_b "$V" "$N"
run_batch greedyall_b "$V" "$G"
date -Iseconds > "$OUT/finished_at.txt"
