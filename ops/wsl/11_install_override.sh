#!/usr/bin/env bash
# Instala farm_batched_override en el venv de slippi-ai (proceso auxiliar de Phillip). Ver la cabecera del módulo.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
V="$HOME/projects/ai/melee-llm/vendor/slippi-ai/.venv"
SP="$("$V/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
cp "$HERE/farm_batched_override.py" "$SP/farm_batched_override.py"
echo "import farm_batched_override" > "$SP/zz_farm_batched_override.pth"
mkdir -p "$HOME/melee-data/phillip-batched"
sha256sum "$SP/farm_batched_override.py"
FARM_PHILLIP_BATCHED="$HOME/melee-data/phillip-batched" "$V/bin/python" -c 'import sys; print([type(f).__name__ for f in sys.meta_path][:2])'
