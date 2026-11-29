#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "$0")/../../.." && pwd)
raw=${FOX_CHUNKS_RAW_ROOT:-"$HOME/melee-data/fox_chunks_dolphin_20261129"}
runtime=${MELEE_LLM_RUNTIME:-"$HOME/melee-data/neutral2_dolphin4/runtime"}
iso=${MELEE_ISO:?set MELEE_ISO to an approved local NTSC 1.02 image}

ids=(bf_p1 bf_p2 fd_p1 fd_p2)
stages=(BATTLEFIELD BATTLEFIELD FINAL_DESTINATION FINAL_DESTINATION)
ports=(1 2 1 2)
seeds=(43200 43201 43202 43203)

mkdir -p "$raw/main"
for i in 0 1 2 3; do
  if (( i % 2 == 0 )); then arms=(next_control chunk_4_8); else arms=(chunk_4_8 next_control); fi
  for arm in "${arms[@]}"; do
    out="$raw/main/${ids[$i]}/$arm"
    if [[ -f "$out/result.json" ]]; then
      echo "SKIP completed main ${ids[$i]} $arm"
      continue
    fi
    checkpoint="$repo/research/fox_chunks/checkpoints/$arm.pt"
    offset=0; [[ "$arm" == chunk_4_8 ]] && offset=1
    socket=$((52450 + 2 * i + offset))
    echo "START main ${ids[$i]} $arm $(date -Is)"
    cd "$runtime"
    MELEE_HEADLESS_DISPLAY=:0 PYTHONPATH="$runtime:$runtime/train" \
      taskset -c 28-31 nice -n 15 vendor/Faynt-Tournament/.venv/bin/python \
      "$repo/research/fox_chunks/game/run_game.py" \
      --iso "$iso" --checkpoint "$checkpoint" --arm "$arm" \
      --opponent cpu9 --phase main --stage "${stages[$i]}" \
      --candidate-port "${ports[$i]}" --seed "${seeds[$i]}" \
      --slippi-port "$socket" --out "$out" \
      2>&1 | tee "$raw/main/${ids[$i]}_$arm.log"
    echo "DONE main ${ids[$i]} $arm $(date -Is)"
  done
done
