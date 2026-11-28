#!/bin/sh
set -eu

ROOT=/Users/alvaroschwiedopsouto/codex/melee-world-model-arm64-probe
LIVE=$ROOT/melee-llm
OUT=$ROOT/evidence/fox_neutral2
RUNTIME=$ROOT/neutral2_runtime
export PYTHONPATH=$RUNTIME:.
export FARM_FAYNT_DEVICE=cpu
export FARM_FAYNT_THREADS=6
export FARM_FAYNT_WEIGHTS=$LIVE/vendor/Faynt-Tournament/weights
export MELEE_SIM=$ROOT/melee-brute
export MSL_DATA_DIR=$ROOT/msl-data/raw

cd "$LIVE/train"

backend_file=$(FARM_FAYNT_DEVICE=cpu ../.venv/bin/python -c \
  'import faynt_backend_override; print(faynt_backend_override.__file__)' | tail -1)
test "$backend_file" = "$RUNTIME/faynt_backend_override.py"

run_block() {
  name=$1
  games=$2
  seed=$3
  a=$4
  b=$5
  dir=$OUT/$name
  mkdir -p "$dir"
  test ! -e "$dir/results.jsonl"
  export FARM_NEUTRAL2_METRICS=$dir/selector_metrics.json
  /usr/bin/time -p ../.venv/bin/python "$RUNTIME/run_faynt_neutral2.py" \
    "$a" "$b" --games "$games" --lanes "$games" --workers 1 --seed "$seed" \
    --stages BATTLEFIELD,FINAL_DESTINATION --out "$dir" --no-graph >"$dir/run.log" 2>&1
}

candidate='faynt:10M-Arena,neutral2=1/FOX'
control='faynt:10M-Arena/FOX'

phase=${1:-all}
case "$phase" in
  smoke|all) run_block smoke 4 15996 "$candidate" "$control" ;;
  cohort) ;;
  *) echo "usage: $0 [smoke|cohort|all]" >&2; exit 2 ;;
esac
case "$phase" in
  cohort|all)
    run_block cohort_a 8 16000 "$candidate" "$control"
    run_block cohort_b 8 16008 "$control" "$candidate"
    ;;
esac

