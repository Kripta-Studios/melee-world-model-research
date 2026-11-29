#!/usr/bin/env python3
"""Verify archive bytes, member hashes and every replay's Slippi semantics."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "package_replays.py"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=HERE / "manifest.json")
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location("own_fox_package_replays", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    manifest = json.loads(args.manifest.read_text())
    bundle = args.manifest.parent / manifest["archive"]["file"]
    module.verify(bundle, manifest)
    print(json.dumps({"archive": manifest["archive"]["sha256"],
                      "games": len(manifest["games"]), "bytes": "PASS",
                      "semantic": "PASS", "privacy": "PASS"}, sort_keys=True))


if __name__ == "__main__":
    main()
