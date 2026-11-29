"""Aggregate the fixed three-seed Mac BC/W1-L finetuning replication."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


SEEDS = (1, 2, 3)
ARMS = ("scratch", "w1l_full_ft")
FIELDS = ("buttons", "stick", "cstick")
REGIMES = ("I_full", "I_human")
METRICS = ("nll", "acc")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def locate(root: Path, arm: str, seed: int) -> Path:
    prefix = f"mac_ms_bc_{arm}_s{seed}_"
    matches = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith(prefix))
    if len(matches) != 1:
        raise RuntimeError(f"expected one run for {prefix}, got {matches}")
    return matches[0]


def load_games(path: Path) -> dict[tuple[str, str, str], dict[str, float]]:
    out = {}
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["field"] not in FIELDS or row["subset"].split("@")[0] != "all":
                continue
            regime = row["model"].rsplit("@", 1)[1]
            replay = row["subset"].split("@", 1)[1]
            out[(regime, row["field"], replay)] = {m: float(row[m]) for m in METRICS}
    return out


def replay_bootstrap(values: np.ndarray, rng: np.random.Generator) -> list[float]:
    """values has one row per replay after seeds were averaged within replay."""
    draws = rng.choice(values, size=(10_000, len(values)), replace=True).mean(axis=1)
    return [float(x) for x in np.quantile(draws, (0.025, 0.975))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    runs = {(arm, seed): locate(args.runs_root, arm, seed) for seed in SEEDS for arm in ARMS}
    configs = {key: json.loads((run / "config.json").read_text(encoding="utf-8"))
               for key, run in runs.items()}
    for (arm, seed), c in configs.items():
        observed = (c["seed"], len(c["train_games"]), len(c["val_games"]), c["max_steps"], c["batch"], c["device"])
        if observed != (seed, 128, 24, 2000, 512, "mps"):
            raise RuntimeError(f"protocol mismatch {(arm, seed)}: {observed}")
        if arm == "scratch":
            if c["init_encoder"] != "none" or c["freeze_encoder"] or c["n_params_trainable"] != c["n_params"]:
                raise RuntimeError(f"invalid scratch seed {seed}")
        else:
            enc = c.get("encoder") or {}
            if c["freeze_encoder"] or c["n_params_trainable"] != c["n_params"]:
                raise RuntimeError(f"W1-L seed {seed} is not full finetune")
            if enc.get("n_tensors") != 59 or "All keys matched" not in enc.get("load", ""):
                raise RuntimeError(f"W1-L seed {seed} did not load strictly")
    games = {key: load_games(run / "metrics_per_game.csv") for key, run in runs.items()}
    reference = set(games[("scratch", 1)])
    if any(set(table) != reference for table in games.values()):
        raise RuntimeError("paired replay/field/regime keys differ")

    rng = np.random.default_rng(20261129)
    cells = []
    replay_deltas = []
    for regime in REGIMES:
        for field in FIELDS:
            keys = sorted(k for k in reference if k[:2] == (regime, field))
            if len(keys) != 24:
                raise RuntimeError(f"expected 24 replays for {(regime, field)}, got {len(keys)}")
            for metric in METRICS:
                scratch = np.array([[games[("scratch", seed)][k][metric] for k in keys] for seed in SEEDS])
                full = np.array([[games[("w1l_full_ft", seed)][k][metric] for k in keys] for seed in SEEDS])
                delta = full - scratch
                seed_rows = []
                for i, seed in enumerate(SEEDS):
                    seed_rows.append({
                        "seed": seed,
                        "scratch_mean": float(scratch[i].mean()),
                        "full_ft_mean": float(full[i].mean()),
                        "delta_mean_over_replays": float(delta[i].mean()),
                    })
                seed_means = delta.mean(axis=1)
                per_replay = delta.mean(axis=0)  # seeds averaged first: 24 independent units, not 72
                cells.append({
                    "regime": regime, "field": field, "metric": metric,
                    "n_seeds": 3, "n_replays": 24,
                    "per_seed": seed_rows,
                    "aggregate_scratch_mean": float(scratch.mean()),
                    "aggregate_full_ft_mean": float(full.mean()),
                    "aggregate_delta_full_ft_minus_scratch": float(per_replay.mean()),
                    "replay_cluster_ic95": replay_bootstrap(per_replay, rng),
                    "between_seed_delta_sd": float(seed_means.std(ddof=1)),
                    "between_seed_delta_range": [float(seed_means.min()), float(seed_means.max())],
                    "favorable_direction": "negative" if metric == "nll" else "positive",
                })
                for j, key in enumerate(keys):
                    replay_deltas.append({
                        "regime": regime, "field": field, "metric": metric, "replay": key[2],
                        "seed_deltas": {str(seed): float(delta[i, j]) for i, seed in enumerate(SEEDS)},
                        "mean_delta_across_seeds": float(per_replay[j]),
                    })

    timing, artifacts = {}, {}
    for (arm, seed), run in runs.items():
        key = f"{arm}_s{seed}"
        t = json.loads((run / "timing.json").read_text(encoding="utf-8"))
        e = json.loads((run / "eval_info.json").read_text(encoding="utf-8"))
        timing[key] = {k: t[k] for k in ("load_seconds", "train_seconds", "total_seconds", "steps", "batch",
                                                  "selected_step", "selected_val_loss", "step_ms_p50",
                                                  "samples_per_s_overall", "peak_rss_mb")}
        timing[key]["eval_seconds"] = e["eval_seconds"]
        timing[key]["eval_forward_samples_per_s"] = e["eval_forward_samples_per_s"]
        artifacts[key] = {"run_name": run.name, **{name: sha256(run / name) for name in
            ("ckpt.pt", "config.json", "timing.json", "eval_info.json", "metrics.csv", "metrics_per_game.csv")}}
    result = {
        "schema": "E1-mac-w1l-finetune-multiseed-result-v1",
        "status": "COMPLETE_EXPLORATORY_TRAIN_VAL_ONLY",
        "contains_test": False,
        "device": "mps",
        "seeds": list(SEEDS),
        "inference": {
            "unit": "24 replays after averaging the 3 seed deltas within each replay",
            "bootstrap_replicates": 10_000,
            "bootstrap_seed": 20261129,
            "seed_replay_rows_treated_as_independent": False,
        },
        "execution_incidents": [{
            "cell": "w1l_full_ft_s1 pre-launch wrapper",
            "reason": "zsh did not split an EXTRA string; argparse rejected one composite argument before main/run/training",
            "effect": "none; rerun used the same fixed seed and literal flags",
        }],
        "cells": cells,
        "per_replay_deltas": replay_deltas,
        "timing": timing,
        "artifacts": artifacts,
    }
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
