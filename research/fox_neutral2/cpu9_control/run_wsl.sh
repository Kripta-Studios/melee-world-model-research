#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "$0")/../../.." && pwd)
raw=${FOX_NEUTRAL2_RAW_ROOT:-"$HOME/melee-data/neutral2_cpu9_control_20261129"}
runtime=${MELEE_LLM_RUNTIME:-"$HOME/melee-data/neutral2_dolphin4/runtime"}
iso=${MELEE_ISO:?set MELEE_ISO to an approved local NTSC 1.02 image}
selector="$repo/ops/mac/faynt_neutral2_override.py"

mkdir -p "$raw/games"
test -f "$raw/started_at.txt" || date -Is > "$raw/started_at.txt"

ids=(bf_p1 bf_p2 fd_p1 fd_p2)
stages=(BATTLEFIELD BATTLEFIELD FINAL_DESTINATION FINAL_DESTINATION)
ports=(1 2 1 2)
seeds=(42100 42101 42102 42103)
sockets=(52340 52341 52342 52343)

for i in 0 1 2 3; do
  id=${ids[$i]}
  if [[ -f "$raw/games/$id/result.json" ]]; then
    echo "SKIP completed $id"
    continue
  fi
  echo "START $id $(date -Is)"
  cd "$runtime"
  MELEE_HEADLESS_DISPLAY=:0 PYTHONPATH="$runtime" taskset -c 28-31 nice -n 15 .venv/bin/python \
    "$repo/research/fox_neutral2/cpu9_control/run_game.py" \
    --iso "$iso" \
    --stage "${stages[$i]}" \
    --candidate-port "${ports[$i]}" \
    --seed "${seeds[$i]}" \
    --slippi-port "${sockets[$i]}" \
    --out "$raw/games/$id" \
    --selector "$selector" 2>&1 | tee "$raw/games/$id.log"
  echo "DONE $id $(date -Is)"
done

date -Is > "$raw/finished_at.txt"
