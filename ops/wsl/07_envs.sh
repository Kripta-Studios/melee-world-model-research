#!/usr/bin/env bash
# T-01: entornos que usa la granja (docs/bots.md:98-109 en melee-llm ef8ff4ac), en el espacio de usuario con uv.
# - melee-llm/.venv           : `uv sync` del proyecto principal (uv.lock; melee-brute 090e54b como dependencia git)
# - vendor/Faynt-Tournament/.venv : coordinador de la granja (torch CUDA, transformers, slippi-ai editable)
# - vendor/slippi-ai/.venv    : proceso auxiliar de Phillip (onnxruntime)
# Los pesos se descargan aparte (05_download_weights.sh) y aquí solo se enlazan.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
LIVE="$HOME/projects/ai/melee-llm"
TORCH_BACKEND="${TORCH_BACKEND:-cu128}"   # Blackwell (sm_120) necesita CUDA >= 12.8

cd "$LIVE"
uv sync --python 3.12 2>&1 | tail -5

cd "$LIVE/vendor/Faynt-Tournament"
[ -d .venv ] || uv venv --python 3.12
uv pip install --torch-backend "$TORCH_BACKEND" torch "transformers>=4.57,<5" safetensors PyYAML huggingface_hub \
  "melee==0.47.6" pytest -e ../slippi-ai 2>&1 | tail -5
[ -e weights ] || ln -s "$HOME/projects/ai/weights/faynt" weights

cd "$LIVE/vendor/slippi-ai"
[ -d .venv ] || uv venv --python 3.12
# docs/bots.md:99 usa [onnx-cuda]; la granja solo usa CPUExecutionProvider (farm/phillip.py:53-54, 90), así que basta
# onnxruntime de CPU y se evita bajar otra copia de las bibliotecas CUDA (red lenta en esta máquina).
uv pip install -e ".[onnx]" "melee==0.47.6" huggingface_hub 2>&1 | tail -5
[ -e models ] || ln -s "$HOME/projects/ai/weights/phillip" models

for v in "$LIVE/.venv" "$LIVE/vendor/Faynt-Tournament/.venv" "$LIVE/vendor/slippi-ai/.venv"; do
  echo "== $v"; "$v/bin/python" -V
  f="$HOME/projects/ai/route_meta/freeze_$(basename "$(dirname "$v")").txt"
  uv pip freeze --python "$v/bin/python" > "$f" && wc -l "$f"
done
