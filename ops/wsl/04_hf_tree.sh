#!/usr/bin/env bash
# Árbol de ficheros (con sha256 LFS cuando lo hay) de cada repo de HF en el SHA fijado. Anónimo.
set -euo pipefail
OUT="$HOME/projects/ai/route_meta"
mkdir -p "$OUT"
while read -r repo sha; do
  f="$OUT/$(echo "$repo" | tr '/' '_').tree.json"
  curl -sSf "https://huggingface.co/api/models/$repo/tree/$sha?recursive=1" -o "$f"
  python3 - "$f" "$repo" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
print("==", sys.argv[2], len(d), "entradas")
for e in d:
    if e["type"] != "file":
        continue
    p = e["path"]
    if sys.argv[2].startswith("vladfi") and not any(k in p for k in ("index", "fox_d18_ditto_v4", "fox_d18_imitation_v3", "fox_d18_vs_yoshi_v3", "gm", "plat", "README", ".gitattributes")):
        continue
    print(p, e["size"], (e.get("lfs") or {}).get("oid", "-"), e.get("oid"))
EOF
done <<'LIST'
frisson-labs/Faynt-10M-Arena 96929127f522c3fe3fc4721bb6fd6f0236e06888
frisson-labs/Faynt-10M-Expert 2314a8c675503f8325653b6dc407b8d4ef6d62c4
vladfi/phillip-models a5045c5347ec6788a0d6f0801cb8483b3e8d47ce
LIST
