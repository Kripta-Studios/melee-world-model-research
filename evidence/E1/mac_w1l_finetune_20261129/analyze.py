"""Aggregate the fixed Mac BC/W1-L finetuning comparison."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ARMS = {
    "bc_scratch": "mac_bc_scratch_s0_",
    "bc_w1l_full_ft": "mac_bc_w1l_full_ft_fixed_s0_",
    "bc_w1l_frozen": "mac_bc_w1l_frozen_fixed_s0_",
}
FIELDS = ("buttons", "stick", "cstick")
REGIMES = ("I_full", "I_human")
METRICS = ("nll", "acc")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def locate(root: Path, prefix: str) -> Path:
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
            game = row["subset"].split("@", 1)[1]
            out[(regime, row["field"], game)] = {m: float(row[m]) for m in METRICS}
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
    cfg = {arm: json.loads((run / "config.json").read_text(encoding="utf-8")) for arm, run in runs.items()}
    common = (128, 24, 500, 512, "mps")
    for arm, c in cfg.items():
        observed = (len(c["train_games"]), len(c["val_games"]), c["max_steps"], c["batch"], c["device"])
        if observed != common:
            raise RuntimeError(f"{arm} protocol mismatch: {observed}")
    if cfg["bc_scratch"]["freeze_encoder"] or cfg["bc_scratch"]["init_encoder"] != "none":
        raise RuntimeError("scratch is not end-to-end from random initialization")
    for arm, frozen in (("bc_w1l_full_ft", False), ("bc_w1l_frozen", True)):
        enc = cfg[arm].get("encoder") or {}
        if cfg[arm]["freeze_encoder"] != frozen or enc.get("n_tensors") != 59 or "All keys matched" not in enc.get("load", ""):
            raise RuntimeError(f"{arm} encoder load/freeze mismatch")
    games = {arm: load_games(run / "metrics_per_game.csv") for arm, run in runs.items()}
    if any(set(games[arm]) != set(games["bc_scratch"]) for arm in games):
        raise RuntimeError("paired keys differ")
    rng = np.random.default_rng(20261129)
    cells = []
    for regime in REGIMES:
        for field in FIELDS:
            keys = sorted(k for k in games["bc_scratch"] if k[:2] == (regime, field))
            if len(keys) != 24:
                raise RuntimeError(f"expected 24 games for {(regime, field)}, got {len(keys)}")
            for candidate in ("bc_w1l_full_ft", "bc_w1l_frozen"):
                for metric in METRICS:
                    base = np.array([games["bc_scratch"][k][metric] for k in keys])
                    cand = np.array([games[candidate][k][metric] for k in keys])
                    delta = cand - base
                    cells.append({
                        "candidate": candidate, "regime": regime, "field": field, "metric": metric,
                        "n_games": len(keys), "scratch_mean": float(base.mean()),
                        "candidate_mean": float(cand.mean()),
                        "delta_candidate_minus_scratch": float(delta.mean()),
                        "delta_ic95_bootstrap": ci(delta, rng),
                        "favorable_direction": "negative" if metric == "nll" else "positive",
                    })
    full_vs_frozen = []
    for regime in REGIMES:
        for field in FIELDS:
            keys = sorted(k for k in games["bc_scratch"] if k[:2] == (regime, field))
            for metric in METRICS:
                frozen = np.array([games["bc_w1l_frozen"][k][metric] for k in keys])
                full = np.array([games["bc_w1l_full_ft"][k][metric] for k in keys])
                delta = full - frozen
                full_vs_frozen.append({
                    "regime": regime, "field": field, "metric": metric, "n_games": len(keys),
                    "frozen_mean": float(frozen.mean()), "full_ft_mean": float(full.mean()),
                    "delta_full_ft_minus_frozen": float(delta.mean()),
                    "delta_ic95_bootstrap": ci(delta, rng),
                    "favorable_direction": "negative" if metric == "nll" else "positive",
                })
    timing, artifacts = {}, {}
    for arm, run in runs.items():
        t = json.loads((run / "timing.json").read_text(encoding="utf-8"))
        e = json.loads((run / "eval_info.json").read_text(encoding="utf-8"))
        timing[arm] = {k: t[k] for k in ("load_seconds", "train_seconds", "total_seconds", "steps", "batch",
                                                    "selected_step", "selected_val_loss", "step_ms_p50",
                                                    "samples_per_s_overall", "peak_rss_mb")}
        timing[arm]["eval_seconds"] = e["eval_seconds"]
        timing[arm]["eval_forward_samples_per_s"] = e["eval_forward_samples_per_s"]
        artifacts[arm] = {"run_name": run.name, **{name: sha256(run / name) for name in
            ("ckpt.pt", "config.json", "timing.json", "eval_info.json", "metrics.csv", "metrics_per_game.csv")}}
    result = {
        "schema": "E1-mac-w1l-finetune-result-v1",
        "status": "COMPLETE_EXPLORATORY_TRAIN_VAL_ONLY",
        "contains_test": False,
        "device": "mps",
        "models": {
            "bc_scratch": "pilot.e1.models.BCModel end-to-end from random initialization",
            "bc_w1l_full_ft": "BCModel initialized from W1L encoder, full end-to-end finetuning",
            "bc_w1l_frozen": "BCModel initialized from W1L encoder, encoder frozen",
        },
        "excluded_runs": [{
            "run_name": "mac_bc_w1l_full_ft_s0_20261129-032752",
            "reason": "stopped before step 1: diagnostic float64 eigvalsh unsupported on MPS",
        }],
        "probe_amendment": "AMENDMENT_MPS_PROBE.md",
        "bootstrap": {"unit": "game", "replicates": 10_000, "seed": 20261129},
        "timing": timing,
        "paired_cells": cells,
        "full_ft_vs_frozen_cells": full_vs_frozen,
        "artifacts": artifacts,
    }
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
