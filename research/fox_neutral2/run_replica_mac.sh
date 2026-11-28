#!/bin/sh
set -eu

ROOT=/Users/alvaroschwiedopsouto/codex/melee-world-model-arm64-probe
LIVE=$ROOT/melee-llm
RUNTIME=$ROOT/neutral2_runtime
OUT=$ROOT/evidence/fox_neutral2_replica48
export PYTHONPATH=$RUNTIME:.
export FARM_FAYNT_DEVICE=cpu
export FARM_FAYNT_THREADS=6
export FARM_FAYNT_WEIGHTS=$LIVE/vendor/Faynt-Tournament/weights
export MELEE_SIM=$ROOT/melee-brute
export MSL_DATA_DIR=$ROOT/msl-data/raw

cd "$LIVE/train"
backend_file=$(../.venv/bin/python -c \
  'import faynt_backend_override; print(faynt_backend_override.__file__)' | tail -1)
test "$backend_file" = "$RUNTIME/faynt_backend_override.py"

run_arm() {
  name=$1
  a=$2
  b=$3
  dir=$OUT/$name
  mkdir -p "$dir"
  test ! -e "$dir/results.jsonl"
  export FARM_NEUTRAL2_METRICS=$dir/selector_metrics.json
  /usr/bin/time -p ../.venv/bin/python "$RUNTIME/run_faynt_neutral2.py" \
    "$a" "$b" --games 24 --lanes 24 --workers 1 --seed 16100 \
    --stages BATTLEFIELD,FINAL_DESTINATION --out "$dir" --no-graph >"$dir/run.log" 2>&1
}

candidate='faynt:10M-Arena,neutral2=1/FOX'
control='faynt:10M-Arena/FOX'
run_arm candidate_a "$candidate" "$control" &
pid_a=$!
run_arm candidate_b "$control" "$candidate" &
pid_b=$!
wait "$pid_a"
wait "$pid_b"

