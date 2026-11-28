#!/usr/bin/env bash
# Consulta anónima a la API de Hugging Face: SHA de main y árbol de ficheros de cada repo de pesos de la ruta.
set -euo pipefail
OUT="$HOME/projects/ai/route_meta"
mkdir -p "$OUT"
for repo in frisson-labs/Faynt-10M-Arena frisson-labs/Faynt-10M-Expert vladfi/phillip-models; do
  f="$OUT/$(echo "$repo" | tr '/' '_')"
  curl -sSf "https://huggingface.co/api/models/$repo/revision/main" -o "$f.revision.json"
  python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(sys.argv[2], d["sha"], d.get("lastModified"))' "$f.revision.json" "$repo"
done
