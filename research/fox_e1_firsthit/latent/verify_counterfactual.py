#!/usr/bin/env python3
"""Lightweight, read-only verifier for the exact W1-L counterfactual evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=HERE / "counterfactual_manifest.json")
    parser.add_argument("--archive", type=Path, help="optional external release archive")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    assert manifest["schema"] == "fox_e1_firsthit_counterfactual_manifest.v1"
    seen = set()
    for item in manifest["files"]:
        assert item["path"] not in seen
        seen.add(item["path"])
        path = REPO / item["path"]
        assert path.is_file(), path
        assert path.stat().st_size == item["bytes"], path
        assert digest(path) == item["sha256"], path
    if args.archive:
        assert digest(args.archive) == manifest["external_release"]["archive_sha256"]

    result = json.loads((HERE / "counterfactual_result.json").read_text())
    v2 = json.loads((HERE.parent / "v2" / "result.json").read_text())
    rows = [json.loads(x) for x in (HERE.parent / "v2" / "rows.jsonl").read_text().splitlines()]
    features = np.load(HERE / "counterfactual_features.npz", allow_pickle=False)
    assert result["status"] == "PASS" and result["decision"] == "NO-GO"
    assert result["release"]["archive_sha256"] == manifest["external_release"]["archive_sha256"]
    assert result["data"] == {
        "candidate_rows": 2048, "decisive_eval": 599, "decisive_fit": 490,
        "eligible_eval_roots": 173, "identity_failures": 0, "roots": 512,
    }
    assert v2["identity_failures"] == 0 and len(rows) == 2048
    assert features["rows"].shape == (512, 16, 2, 33)
    for key in ("dynamic", "no_dynamics", "zero", "random"):
        assert features[key].shape == (512, 4, 256)
        assert np.isfinite(features[key]).all()
    assert features["y"].shape == features["decisive"].shape == (512, 4)
    fit = {r["root_id"] for r in rows if r["split"] == "fit"}
    evaluation = {r["root_id"] for r in rows if r["split"] == "evaluation"}
    assert len(fit) == len(evaluation) == 256 and not fit.intersection(evaluation)
    assert result["paired_deltas"]["dynamic_minus_no_dynamics_ci95"][1] < 0
    print("PASS")


if __name__ == "__main__":
    main()
