"""Aggregate the fixed local BC representation comparison.

Usage:
  python -X utf8 evidence/E1/local_bc_representation_20261129/analyze.py \
    --runs-root D:/melee-data/e1_bc_representation_20261129 \
    --out evidence/E1/local_bc_representation_20261129/result.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ARMS = {
    "bc_e2e": "e1_local_bc_e2e_train_s0_",
    "bc_on_w0s": "e1_local_bc_on_w0s_s0_",
    "bc_on_w1l": "e1_local_bc_on_w1l_s0_",
}
FIELDS = ("buttons", "stick", "cstick")
REGIMES = ("I_full", "I_human")
METRICS = ("nll", "acc")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def locate(root: Path, prefix: str) -> Path:
    matches = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith(prefix))
    if len(matches) != 1:
        raise RuntimeError(f"expected exactly one run for {prefix}, got {matches}")
    return matches[0]


def load_games(path: Path) -> dict[tuple[str, str, str], dict[str, float]]:
    out: dict[tuple[str, str, str], dict[str, float]] = {}
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["field"] not in FIELDS or row["subset"].split("@")[0] != "all":
                continue
            regime = row["model"].rsplit("@", 1)[1]
            game = row["subset"].split("@", 1)[1]
            key = (regime, row["field"], game)
            out[key] = {m: float(row[m]) for m in METRICS}
    return out


def ci(values: np.ndarray, rng: np.random.Generator) -> list[float]:
    draws = rng.choice(values, size=(10_000, len(values)), replace=True).mean(axis=1)
    return [float(x) for x in np.quantile(draws, (0.025, 0.975))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    runs = {arm: locate(args.runs_root, prefix) for arm, prefix in ARMS.items()}
    configs = {arm: json.loads((run / "config.json").read_text(encoding="utf-8"))
               for arm, run in runs.items()}
    base = configs["bc_e2e"]
    if base["freeze_encoder"] or base["init_encoder"] != "none" or base["n_params_trainable"] != base["n_params"]:
        raise RuntimeError("bc_e2e is not an end-to-end trainable BCModel")
    for arm in ("bc_on_w0s", "bc_on_w1l"):
        enc = configs[arm].get("encoder") or {}
        if not configs[arm]["freeze_encoder"] or enc.get("n_tensors") != 59 or "All keys matched" not in enc.get("load", ""):
            raise RuntimeError(f"{arm} did not strictly load and freeze the expected encoder")
    games = {arm: load_games(run / "metrics_per_game.csv") for arm, run in runs.items()}
    if set(games["bc_e2e"]) != set(games["bc_on_w0s"]) or set(games["bc_e2e"]) != set(games["bc_on_w1l"]):
        raise RuntimeError("paired game/field/regime keys differ")
    rng = np.random.default_rng(20261129)
    cells = []
    for regime in REGIMES:
        for field in FIELDS:
            keys = sorted(k for k in games["bc_e2e"] if k[:2] == (regime, field))
            if len(keys) != 24:
                raise RuntimeError(f"expected 24 paired games for {(regime, field)}, got {len(keys)}")
            for candidate in ("bc_on_w0s", "bc_on_w1l"):
                for metric in METRICS:
                    base = np.array([games["bc_e2e"][k][metric] for k in keys])
                    cand = np.array([games[candidate][k][metric] for k in keys])
                    delta = cand - base
                    cells.append({
                        "candidate": candidate,
                        "regime": regime,
                        "field": field,
                        "metric": metric,
                        "n_games": len(keys),
                        "bc_e2e_mean": float(base.mean()),
                        "candidate_mean": float(cand.mean()),
                        "delta_candidate_minus_bc_e2e": float(delta.mean()),
                        "delta_ic95_bootstrap": ci(delta, rng),
                        "favorable_direction": "negative" if metric == "nll" else "positive",
                    })
    timing = {}
    artifacts = {}
    for arm, run in runs.items():
        t = json.loads((run / "timing.json").read_text(encoding="utf-8"))
        e = json.loads((run / "eval_info.json").read_text(encoding="utf-8"))
        timing[arm] = {k: t[k] for k in ("load_seconds", "train_seconds", "total_seconds", "steps", "batch",
                                         "selected_step", "selected_val_loss", "step_ms_p50",
                                         "samples_per_s_overall", "vram_peak_alloc_mb", "peak_rss_mb")}
        timing[arm]["eval_seconds"] = e["eval_seconds"]
        timing[arm]["eval_forward_samples_per_s"] = e["eval_forward_samples_per_s"]
        artifacts[arm] = {
            "run": str(run),
            **{name: sha256(run / name) for name in
               ("ckpt.pt", "config.json", "timing.json", "eval_info.json", "metrics.csv", "metrics_per_game.csv")},
        }
    result = {
        "schema": "E1-local-bc-representation-result-v1",
        "status": "COMPLETE_EXPLORATORY_TRAIN_VAL_ONLY",
        "contains_test": False,
        "models": {
            "bc_e2e": "pilot.e1.models.BCModel (end-to-end)",
            "bc_on_w0s": "pilot.e1.models.BCModel on frozen pilot.e1.models.W0S encoder",
            "bc_on_w1l": "pilot.e1.models.BCModel on frozen pilot.e1.models.W1L encoder",
        },
        "bootstrap": {"unit": "game", "replicates": 10_000, "seed": 20261129},
        "excluded_runs": [{
            "run": str(args.runs_root / "e1_local_bc_e2e_s0_20261129-015829"),
            "reason": "inherited freeze_encoder=true with init_encoder=none; random frozen encoder, not bc_e2e",
        }],
        "timing": timing,
        "paired_cells": cells,
        "artifacts": artifacts,
    }
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
