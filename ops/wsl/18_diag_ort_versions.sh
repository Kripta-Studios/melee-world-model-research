#!/usr/bin/env bash
# Diagnóstico del fallo de check_batched con gm: ¿depende de la versión o del paquete de onnxruntime?
# Venv desechables en ~/melee-data/diag/ (no tocan los de la granja). Repite diag_batched.py con 4 hilos
# (los que fija PhillipBrain, farm/phillip.py:74 y bot_phillip._pin_onnx_threads) y con 16.
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
HERE="$(cd "$(dirname "$0")" && pwd)"
LIVE="$HOME/projects/ai/melee-llm"
D="$HOME/melee-data/diag"; mkdir -p "$D"
for spec in "onnxruntime==1.22.1" "onnxruntime-gpu"; do
  name=$(echo "$spec" | tr '=<>' '___')
  V="$D/venv_$name"
  [ -d "$V" ] || uv venv -q --python 3.12 "$V"
  uv pip install -q --python "$V/bin/python" "$spec" -e "$LIVE/vendor/slippi-ai" "melee==0.47.6" 2>&1 | tail -3
  echo "== $spec: $("$V/bin/python" -c 'import onnxruntime as o; print(o.__version__, o.get_available_providers())')"
  (cd "$LIVE/train" && PYTHONPATH=".:$LIVE:$HOME/projects/ai/melee-brute" "$V/bin/python" "$HERE/diag_batched.py" \
     "$LIVE/vendor/slippi-ai/models/gm.onnx" "$HOME/melee-data/phillip-batched/gm.tmp.onnx" 4,16 2>&1 | grep -v -i warn)
done
