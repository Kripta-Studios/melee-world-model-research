"""Remove optional TorchScript debug pickles that embed build-machine paths."""
from __future__ import annotations

import argparse
import os
import zipfile
from pathlib import Path


def sanitize(path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".sanitized")
    with zipfile.ZipFile(path, "r") as source, zipfile.ZipFile(tmp, "w") as target:
        for info in source.infolist():
            if info.filename.endswith(".debug_pkl"):
                continue
            # Preserve archive metadata and compression for deterministic bytes.
            target.writestr(info, source.read(info.filename))
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("torchscript", type=Path)
    args = ap.parse_args()
    sanitize(args.torchscript)


if __name__ == "__main__":
    main()
