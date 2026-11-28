#!/usr/bin/env bash
# T-04: extrae data/raw de la ISO propia del usuario con el procedimiento de melee-brute (tools/data/extract.py,
# lo mismo que `make extract`). La ISO no se copia al repositorio ni se sube a ningún sitio; data/ queda en WSL.
# Uso: bash 09_extract_iso.sh "/mnt/c/.../Super Smash Bros Melee v1.02.iso"
set -euo pipefail
ISO="$1"
OUT="${MSL_OUT:-$HOME/melee-data/msl-data}"
mkdir -p "$OUT" "$HOME/projects/ai/route_meta"
echo "iso_size: $(stat -c %s "$ISO")"
echo "iso_md5: $(md5sum "$ISO" | cut -d' ' -f1)"
echo "iso_sha1: $(sha1sum "$ISO" | cut -d' ' -f1)"
cd "$HOME/projects/ai/melee-brute"
time make extract ISO="$ISO" MSL_DATA_DIR="$OUT"
M="$OUT/raw/$(ls "$OUT/raw" | grep -i manifest | head -1)"
echo "manifest: $M"
echo "manifest_sha256: $(sha256sum "$M" | cut -d' ' -f1)"
python3 - "$M" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
print("manifest_magic:", d.get("magic"), "version:", d.get("version"), "profile:", d.get("profile"))
print("disc:", json.dumps(d["disc"]))
print("files:", len(d["files"]), "bytes:", sum(f["size"] for f in d["files"]))
EOF
du -sh "$OUT"
