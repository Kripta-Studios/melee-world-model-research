#!/usr/bin/env bash
# T-01: la granja importa (fcntl, .cuda()) y farm.run arranca hasta pedir datos. Guarda versiones en route_meta.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
bash "$HERE/08_versions.sh" > "$HOME/projects/ai/route_meta/versions.txt" 2>&1
export MELEE_SIM="$HOME/projects/ai/melee-brute" MSL_DATA_DIR="$HOME/melee-data/msl-data"
LIVE="$HOME/projects/ai/melee-llm"
cd "$LIVE/train"
F=../vendor/Faynt-Tournament/.venv/bin/python
P=../vendor/slippi-ai/.venv/bin/python
echo "== farm.run --help (venv Faynt)"; PYTHONPATH=. $F -m farm.run --help | head -3; echo "rc=${PIPESTATUS[0]}"
echo "== import farm.faynt + torch.cuda (venv Faynt)"
PYTHONPATH=. $F -c 'import torch, farm.faynt as f, farm.common as c, melee_sim; print("cuda", torch.cuda.is_available(), "SIM", c.SIM, "MSL_CORE_LIBRARY", __import__("os").environ.get("MSL_CORE_LIBRARY"), "melee_sim", melee_sim.__file__, "WEIGHTS", f.WEIGHTS, (f.WEIGHTS/"Faynt-10M-Arena").exists())'
echo "== import farm.phillip + fcntl (venv slippi-ai, como farm.remote)"
FARM_PHILLIP_BATCHED="$HOME/melee-data/phillip-batched" PYTHONPATH=".:$LIVE:$MELEE_SIM" $P -c 'import fcntl, farm.phillip as p, slippi_ai.onnx_policies, melee_sim; print("BATCHED", p.BATCHED, "MODELS", p.MODELS, sorted(x.name for x in p.MODELS.glob("*.onnx")))'
