"""Seal code/config/weights before a confirmatory Dolphin block."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("artifacts", nargs="+", type=Path)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    rows = []
    public_root = Path.cwd().resolve()
    for raw in args.artifacts:
        path = raw.resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        try:
            public_path = path.relative_to(public_root).as_posix()
        except ValueError:
            public_path = path.name
        rows.append({"path": public_path, "bytes": path.stat().st_size,
                     "sha256": sha256(path)})
    payload = {"schema": "fox_contact_freeze.v1", "label": args.label,
               "created_at": datetime.now(timezone.utc).isoformat(),
               "path_policy": "repo-relative; source execution manifest may retain absolute paths only outside Git",
               "artifacts": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
