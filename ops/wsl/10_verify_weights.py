"""Compara el sha256 local de cada peso descargado con el oid LFS que publica la API de HF en el SHA fijado,
y para Phillip también con el sha256 de index-v1.json. Para ficheros sin LFS compara el oid git (sha1 de blob).
Uso: python3 -I 10_verify_weights.py ~/projects/ai/route_meta"""
import hashlib
import json
import sys
from pathlib import Path

meta = Path(sys.argv[1]).expanduser()
manifest = [l.split() for l in (meta / "weights_sha256.txt").read_text().splitlines() if l.strip()]
weights = Path.home() / "projects/ai/weights"
ok = bad = 0
index = {m["name"]: m for m in json.loads((weights / "phillip/index-v1.json").read_text())["models"]}
for repo_rev, sha, name in manifest:
    repo, rev = repo_rev.split("@")
    tree = json.loads((meta / f"{repo.replace('/', '_')}.tree.json").read_text())
    entry = next(e for e in tree if e["path"] == name)
    local_dir = weights / ("phillip" if repo.startswith("vladfi") else f"faynt/{repo.split('/')[1]}")
    data = (local_dir / name).read_bytes()
    actual_sha = hashlib.sha256(data).hexdigest()
    if entry.get("lfs"):
        expected, got, kind = entry["lfs"]["oid"], actual_sha, "lfs-sha256"
    else:
        blob = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
        expected, got, kind = entry["oid"], blob, "git-blob-sha1"
    extra = ""
    index_matches = True
    if name.endswith(".onnx"):
        idx = index[name[:-5]]["sha256"]
        index_matches = idx == actual_sha
        extra = f" index-v1={'OK' if index_matches else 'DIFIERE'} delay={index[name[:-5]]['delay']}"
    matches = expected == got and sha == actual_sha and index_matches and len(data) == entry["size"]
    status = "OK" if matches else "DIFIERE"
    ok += status == "OK"
    bad += status != "OK"
    print(f"{status} {repo}@{rev[:8]} {name} {kind}{extra}")
print(f"total OK={ok} DIFIERE={bad}")
sys.exit(1 if bad or not ok else 0)
