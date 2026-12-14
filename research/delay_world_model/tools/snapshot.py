"""Create once, then verify the read-only pre-DWM fork without following vendor."""
import argparse
import json
from pathlib import Path
from dwm.registry.records import canonical, publication, sha, tree, utc


def snapshot(root):
    for p in (root, *root.rglob("*")):
        if p == root / "vendor":
            continue
        if p.is_symlink() or p.stat().st_mode & 0o222:
            raise ValueError(f"baseline is writable or linked: {p}")
    files = tree(root)
    if not files:
        raise ValueError("empty baseline")
    return {"schema": "dwm-code-tree/1", "sha256": sha(files), "files": files}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["create", "verify"])
    parser.add_argument("root", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    measured = snapshot(args.root)
    if args.action == "create":
        publication(args.manifest, canonical(dict(utc=utc(), **measured)) + b"\n")
    registered = json.loads(args.manifest.read_text())
    if not registered.pop("utc") or registered != measured:
        raise ValueError("pre-DWM baseline does not match the registered tree")
    print("base", len(measured["files"]), measured["sha256"])


if __name__ == "__main__":
    main()
