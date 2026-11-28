#!/usr/bin/env bash
# T-04: prueba de cordura del arnés (ruta_sota/04 §5, RES-6) en la granja de melee-llm ef8ff4ac. Sin demora salvo
# Yoshi D = 1 y 10. --lanes = --games, semilla 10000. Solo local, nunca netplay. NO lanza A0.
# Uso: bash 12_sanity.sh [e29|yoshi|all]
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
LIVE="$HOME/projects/ai/melee-llm"
export MELEE_SIM="$HOME/projects/ai/melee-brute"
export MSL_DATA_DIR="$HOME/melee-data/msl-data"
export FARM_PHILLIP_BATCHED="$HOME/melee-data/phillip-batched"   # ver ops/wsl/farm_batched_override.py
OUT="$HOME/melee-data/r4"
mkdir -p "$OUT"
cd "$LIVE/train"
PY=../vendor/Faynt-Tournament/.venv/bin/python
which="${1:-all}"

run () { # nombre, args...
  local name="$1" games="$2"; shift 2
  local dir="$OUT/$name"
  if [ -s "$dir/results.jsonl" ]; then
    python3 - "$dir/results.jsonl" "$games" <<'PY'
import json, sys
from pathlib import Path
rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
n = int(sys.argv[2])
if len(rows) != n or {row["seed"] for row in rows} != set(range(10000, 10000 + n)):
    sys.exit(f"Salida parcial o semillas inesperadas en {sys.argv[1]}; se conserva para diagnóstico")
PY
    echo "$name: ya hay $games partidas con las semillas esperadas"
    return
  fi
  mkdir -p "$dir"
  echo "== $name: $* --games $games ($(date -Is))" | tee "$dir/command.txt"
  local t0=$(date +%s.%N)
  local rc=0
  env PYTHONPATH=. "$PY" -m farm.run "$@" --games "$games" --out "$dir" > "$dir/log.txt" 2>&1 || rc=$?
  local t1=$(date +%s.%N)
  echo "rc=$rc wall_s=$(python3 -c "print(round($t1 - $t0, 1))")" | tee -a "$dir/command.txt"
  tail -3 "$dir/log.txt"
  return "$rc"
}

if [ "$which" = e29 ] || [ "$which" = all ]; then
  # Solo gm: con 4 hilos el ONNX por lotes difiere hasta 7,153e-6; con 16 pasa la paridad exacta.
  # Las réplicas Yoshi conservan los 4 hilos originales de PhillipBrain.
  export FARM_PHILLIP_THREADS=16
  export FARM_PHILLIP_NO_SPINNING=1
  run sanity_e29 64 faynt:10M-Arena/FOX phillip:gm/FOX --lanes 64 --seed 10000
  unset FARM_PHILLIP_THREADS FARM_PHILLIP_NO_SPINNING
fi
if [ "$which" = yoshi ] || [ "$which" = all ]; then
  for D in 0 1 10; do
    run "sanity_y_d$D" 48 "faynt:10M-Arena,delay=$D/YOSHI" phillip:fox_d18_vs_yoshi_v3/FOX --lanes 48 --seed 10000
  done
fi
