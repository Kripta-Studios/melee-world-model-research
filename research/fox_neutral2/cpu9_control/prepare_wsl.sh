#!/usr/bin/env bash
set -euo pipefail

raw=${FOX_NEUTRAL2_RAW_ROOT:-"$HOME/melee-data/neutral2_cpu9_control_20261129"}
mkdir -p "$raw/attempts"
if [[ -d "$raw/games/bf_p1" && ! -f "$raw/games/bf_p1/result.json" ]]; then
  mv "$raw/games/bf_p1" "$raw/attempts/bf_p1_startup_fail_1"
fi
if [[ -f "$raw/games/bf_p1.log" ]]; then
  mv "$raw/games/bf_p1.log" "$raw/attempts/bf_p1_startup_fail_1.log"
fi
echo DISPLAY0_READY
