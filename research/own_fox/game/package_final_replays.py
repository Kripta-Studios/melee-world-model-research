"""Package the four final step25300 replays without changing historical bundles."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from package_replays import semantic, verify


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--source-manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    manifest = json.loads(args.source_manifest.read_text())
    args.out_dir.mkdir(parents=True, exist_ok=False)
    bundle = args.out_dir / "own_fox_step25300_cpu9_replays.zip"
    items = []
    for game in manifest["games"]:
        source = args.root / game["replay"]["path"]
        if sha(source) != game["replay"]["sha256"]:
            raise ValueError(f"{game['cell']}: replay hash differs")
        semantic(source, game)
        items.append((f"step25300/{game['cell']}.slp", source, game))
    with zipfile.ZipFile(bundle, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for member, source, _ in sorted(items):
            info = zipfile.ZipInfo(member, (1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            zf.writestr(info, source.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    public = {
        "schema": "own_fox_step25300_replays.v1",
        "scope": "four bot-vs-CPU replays; no ISO, weights, logs or player identifiers",
        "archive": {"file": bundle.name, "bytes": bundle.stat().st_size, "sha256": sha(bundle)},
        "source_manifest": {"file": args.source_manifest.name, "sha256": sha(args.source_manifest)},
        "games": [{"id": g["cell"], "member": member, "bytes": src.stat().st_size,
                   "sha256": sha(src), "checkpoint_sha256": g["effective_checkpoint"]["sha256"],
                   "opponent": g["opponent"], "stage": g["stage"],
                   "candidate_port": g["candidate_port"], "score": g["score"],
                   "last_postframe_stocks": g["last_postframe_stocks"],
                   "privacy_audit": "empty player identity fields"}
                  for member, src, g in sorted(items)],
    }
    out_manifest = args.out_dir / "manifest.json"
    out_manifest.write_text(json.dumps(public, indent=2, sort_keys=True) + "\n")
    verify(bundle, public)
    print(json.dumps({"games": len(items), "archive": public["archive"],
                      "semantic": "PASS", "privacy": "PASS"}, sort_keys=True))


if __name__ == "__main__":
    main()
