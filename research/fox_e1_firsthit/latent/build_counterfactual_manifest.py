#!/usr/bin/env python3
"""Build the deterministic hash manifest for the exact counterfactual result."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
FILES = (
    "research/fox_e1_firsthit/latent/README.md",
    "research/fox_e1_firsthit/latent/COUNTERFACTUAL_PROTOCOL.md",
    "research/fox_e1_firsthit/latent/build_counterfactual_manifest.py",
    "research/fox_e1_firsthit/latent/verify_counterfactual.py",
    "research/fox_e1_firsthit/latent/run_counterfactual.py",
    "research/fox_e1_firsthit/latent/counterfactual_result.json",
    "research/fox_e1_firsthit/latent/counterfactual_features.npz",
    "research/fox_e1_firsthit/v2/protocol.json",
    "research/fox_e1_firsthit/v2/protocol_amendment.json",
    "research/fox_e1_firsthit/v2/protocol_amendment_2.json",
    "research/fox_e1_firsthit/v2/protocol_amendment_3.json",
    "research/fox_e1_firsthit/v2/dataset.npz",
    "research/fox_e1_firsthit/v2/rows.jsonl",
    "research/fox_e1_firsthit/v2/result.json",
)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    records = []
    for rel in FILES:
        path = REPO / rel
        if not path.is_file():
            raise FileNotFoundError(path)
        records.append({"path": rel, "bytes": path.stat().st_size, "sha256": digest(path)})
    result = json.loads((HERE / "counterfactual_result.json").read_text())
    manifest = {
        "schema": "fox_e1_firsthit_counterfactual_manifest.v1",
        "files": records,
        "external_release": {
            "model_id": result["release"]["model_id"],
            "archive_sha256": result["release"]["archive_sha256"],
            "note": "Archive is external to Git; pass --archive to the verifier for optional hash checking.",
        },
    }
    (HERE / "counterfactual_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
