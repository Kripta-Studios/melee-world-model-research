#!/bin/sh
set -eu

ROOT=/Users/alvaroschwiedopsouto/codex/melee-world-model-arm64-probe
LIVE=$ROOT/melee-llm
RUNTIME=$ROOT/neutral2_confirm_runtime
OUT=$ROOT/evidence/fox_neutral2_confirm192
export PYTHONPATH=$RUNTIME:.
export FARM_FAYNT_DEVICE=cpu
export FARM_FAYNT_THREADS=6
export FARM_FAYNT_WEIGHTS=$LIVE/vendor/Faynt-Tournament/weights
export MELEE_SIM=$ROOT/melee-brute
export MSL_DATA_DIR=$ROOT/msl-data/raw

cd "$LIVE/train"
test "$(shasum -a 256 "$RUNTIME/faynt_backend_override.py" | awk '{print $1}')" = 5b66a98e15a528c16da251ff4a61011fc1644a8d4ea427504eee58f8673b93c6
test "$(shasum -a 256 "$RUNTIME/faynt_neutral2_override.py" | awk '{print $1}')" = bbc6ce55d7c89f9f82d27a784c2f1e9a7df8a902b18a221e51b4cb6992118e89
test "$(shasum -a 256 "$RUNTIME/run_faynt_neutral2.py" | awk '{print $1}')" = b718eb228f8d5757e3a796972f654705cf13a97985bd271bf9c10dc3a648202e
test "$(shasum -a 256 "$LIVE/local_overrides/faynt_backend_override.py" | awk '{print $1}')" = 0c223070da4a306a1f2fd973e409cba484e2e3ad1fabdd6a1f71e730474652bc
backend_file=$(../.venv/bin/python -c 'import faynt_backend_override; print(faynt_backend_override.__file__)' | tail -1)
test "$backend_file" = "$RUNTIME/faynt_backend_override.py"

run_batch() {
  id=$1; seed=$2; a=$3; b=$4
  dir=$OUT/batch_$id
  mkdir -p "$dir"
  test ! -e "$dir/results.jsonl"
  export FARM_NEUTRAL2_METRICS=$dir/selector_metrics.json
  /usr/bin/time -p ../.venv/bin/python "$RUNTIME/run_faynt_neutral2.py" \
    "$a" "$b" --games 48 --lanes 48 --workers 1 --seed "$seed" \
    --stages BATTLEFIELD,FINAL_DESTINATION --out "$dir" --no-graph >"$dir/run.log" 2>&1
}

candidate='faynt:10M-Arena,neutral2=1/FOX'
control='faynt:10M-Arena/FOX'
run_batch 1 16200 "$candidate" "$control" & p1=$!
run_batch 2 16200 "$control" "$candidate" & p2=$!
wait "$p1"; wait "$p2"
run_batch 3 16248 "$candidate" "$control" & p3=$!
run_batch 4 16248 "$control" "$candidate" & p4=$!
wait "$p3"; wait "$p4"
