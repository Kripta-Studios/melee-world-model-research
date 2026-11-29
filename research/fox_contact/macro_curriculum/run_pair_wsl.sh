#!/usr/bin/env bash
set -euo pipefail
: "${ISO:?set ISO to the owned Melee ISO}"
: "${OUT:?set OUT to a new output directory}"
PYTHON_BIN="${PYTHON_BIN:-python}"
mkdir -p "$OUT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
common=(--iso "$ISO" --stage BATTLEFIELD --candidate-port 1 --candidate-seed 895500 --opponent-seed 895501)
taskset -c 20-23 nice -n 15 "$PYTHON_BIN" research/fox_contact/macro_curriculum/run_game.py \
  "${common[@]}" --arm learned --slippi-port 52639 --out "$OUT/learned"
taskset -c 20-23 nice -n 15 "$PYTHON_BIN" research/fox_contact/macro_curriculum/run_game.py \
  "${common[@]}" --arm control --slippi-port 52640 --out "$OUT/control"
