#!/usr/bin/env bash
# T-01/T-04: tests de melee-brute, de melee-llm (venv principal) y de train/ (venv de Faynt), con los datos extraídos.
# Sin red de juego, sin Dolphin, sin claves de API. Resultados en ~/melee-data/tests/.
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
export MSL_DATA_DIR="$HOME/melee-data/msl-data"
export MELEE_SIM="$HOME/projects/ai/melee-brute"
LIVE="$HOME/projects/ai/melee-llm"
OUT="$HOME/melee-data/tests"; mkdir -p "$OUT"
which="${1:-all}"

if [ "$which" = brute ] || [ "$which" = all ]; then
  cd "$MELEE_SIM"
  MSL_CORE_LIBRARY="$MELEE_SIM/build/melee_core/python-release/libmelee_core.so" \
    timeout 3600 .venv/bin/python -m pytest -q -ra -p no:cacheprovider > "$OUT/melee-brute.txt" 2>&1
  echo "melee-brute rc=$?"; tail -3 "$OUT/melee-brute.txt"
fi
if [ "$which" = llm ] || [ "$which" = all ]; then
  cd "$LIVE"
  timeout 3600 .venv/bin/python -m pytest -q -ra -p no:cacheprovider tests > "$OUT/melee-llm.txt" 2>&1
  echo "melee-llm rc=$?"; tail -3 "$OUT/melee-llm.txt"
fi
if [ "$which" = train ] || [ "$which" = all ]; then
  cd "$LIVE/train"
  PYTHONPATH=. timeout 3600 ../vendor/Faynt-Tournament/.venv/bin/python -m pytest -q -ra -p no:cacheprovider tests/test_farm.py \
    > "$OUT/train_test_farm.txt" 2>&1
  echo "train/test_farm rc=$?"; tail -3 "$OUT/train_test_farm.txt"
fi
