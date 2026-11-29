#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "$0")/../../.." && pwd)
raw=${FOX_CHUNKS_RAW_ROOT:-"$HOME/melee-data/fox_chunks_dolphin_20261129"}
runtime=${MELEE_LLM_RUNTIME:-"$HOME/melee-data/neutral2_dolphin4/runtime"}
iso=${MELEE_ISO:?set MELEE_ISO to an approved local NTSC 1.02 image}

mkdir -p "$raw/smoke"
for arm in next_control chunk_4_8; do
  out="$raw/smoke/$arm"
  if [[ -f "$out/result.json" ]]; then
    echo "SKIP completed smoke $arm"
    continue
  fi
  checkpoint="$repo/research/fox_chunks/checkpoints/$arm.pt"
  port=$([[ "$arm" == next_control ]] && echo 52440 || echo 52441)
  echo "START smoke $arm $(date -Is)"
  cd "$runtime"
  MELEE_HEADLESS_DISPLAY=:0 PYTHONPATH="$runtime:$runtime/train" \
    taskset -c 28-31 nice -n 15 vendor/Faynt-Tournament/.venv/bin/python \
    "$repo/research/fox_chunks/game/run_game.py" \
    --iso "$iso" --checkpoint "$checkpoint" --arm "$arm" \
    --opponent cpu9 --phase smoke --stage BATTLEFIELD --candidate-port 1 \
    --seed 43199 --slippi-port "$port" --out "$out" \
    2>&1 | tee "$raw/smoke/$arm.log"
  echo "DONE smoke $arm $(date -Is)"
done
