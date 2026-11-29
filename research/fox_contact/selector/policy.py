"""Small, auditable runtime wrapper for the fitted contact ranker."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np

from .features import FEATURE_VERSION, live_feature


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class ContactSelector:
    def __init__(self, artifact: str | Path):
        path = Path(artifact).resolve()
        if path.is_dir(): path = path / "selector.joblib"
        self.path = path
        payload = joblib.load(path)
        if payload.get("feature_version") != FEATURE_VERSION:
            raise ValueError("selector feature ABI mismatch")
        self.model = payload["model"]
        self.threshold = float(payload["abstain_margin"])
        self.metadata = dict(payload["metadata"])
        self.metadata.update({"selector_path": str(path), "selector_sha256": sha256(path)})

    def select(self, history, candidates, sequences, stage: int) -> tuple[int, dict]:
        if not (len(candidates) == len(sequences) and candidates):
            raise ValueError("candidates/sequences must have equal nonzero length")
        x = np.stack([live_feature(history, seq, stage, c.logp)
                      for c, seq in zip(candidates, sequences)])
        scores = np.asarray(self.model.predict(x), dtype=float)
        best = int(np.argmax(scores))
        margin = float(scores[best] - scores[0])
        selected = best if margin >= self.threshold else 0
        return selected, {"selected": selected, "proposed": best,
                          "changed": selected != 0, "margin_over_prior": margin,
                          "threshold": self.threshold, "scores": scores.tolist(),
                          "candidate_logp": [float(c.logp) for c in candidates]}
