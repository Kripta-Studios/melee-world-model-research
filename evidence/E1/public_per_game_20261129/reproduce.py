#!/usr/bin/env python3
"""Reproduce E1 deltas and bootstrap intervals from public sanitized tables."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


FIELDS = ("buttons", "stick", "cstick")
REGIMES = ("I_full", "I_human")
METRICS = ("nll", "acc")


def load(path: Path) -> dict[tuple[str, int, str, str, int], dict[str, float]]:
    out = {}
    pair_ids = {}
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            idx = int(row["pair_index"])
            if idx in pair_ids and pair_ids[idx] != row["pair_id"]:
                raise RuntimeError("pair_index maps to multiple pseudonyms")
            pair_ids[idx] = row["pair_id"]
            key = (row["arm"], int(row["seed"]), row["regime"], row["field"], idx)
            if key in out:
                raise RuntimeError(f"duplicate row: {key}")
            out[key] = {metric: float(row[metric]) for metric in METRICS}
    if set(pair_ids) != set(range(24)) or len(set(pair_ids.values())) != 24:
        raise RuntimeError("expected 24 unique paired pseudonyms")
    return out


def ci(values: np.ndarray, rng: np.random.Generator) -> list[float]:
    draws = rng.choice(values, size=(10_000, len(values)), replace=True).mean(axis=1)
    return [float(x) for x in np.quantile(draws, (0.025, 0.975))]


def values(table, arm, seed, regime, field, metric):
    return np.array([table[(arm, seed, regime, field, i)][metric] for i in range(24)])


def paired_500(table, base_arm, candidates, include_full_vs_frozen=False):
    rng = np.random.default_rng(20261129)
    cells = []
    for regime in REGIMES:
        for field in FIELDS:
            for candidate in candidates:
                for metric in METRICS:
                    base = values(table, base_arm, 0, regime, field, metric)
                    cand = values(table, candidate, 0, regime, field, metric)
                    delta = cand - base
                    cells.append({"candidate": candidate, "regime": regime, "field": field,
                                  "metric": metric, "base_mean": float(base.mean()),
                                  "candidate_mean": float(cand.mean()), "delta": float(delta.mean()),
                                  "ic95": ci(delta, rng)})
    extra = []
    if include_full_vs_frozen:
        for regime in REGIMES:
            for field in FIELDS:
                for metric in METRICS:
                    frozen = values(table, "bc_w1l_frozen", 0, regime, field, metric)
                    full = values(table, "bc_w1l_full_ft", 0, regime, field, metric)
                    delta = full - frozen
                    extra.append({"regime": regime, "field": field, "metric": metric,
                                  "frozen_mean": float(frozen.mean()), "full_ft_mean": float(full.mean()),
                                  "delta": float(delta.mean()), "ic95": ci(delta, rng)})
    return cells, extra


def multiseed(table):
    rng = np.random.default_rng(20261129)
    cells = []
    for regime in REGIMES:
        for field in FIELDS:
            for metric in METRICS:
                scratch = np.array([values(table, "bc_scratch", seed, regime, field, metric)
                                    for seed in (1, 2, 3)])
                full = np.array([values(table, "bc_w1l_full_ft", seed, regime, field, metric)
                                 for seed in (1, 2, 3)])
                delta = full - scratch
                seed_means = delta.mean(axis=1)
                per_replay = delta.mean(axis=0)
                cells.append({
                    "regime": regime, "field": field, "metric": metric,
                    "per_seed": [{"seed": seed, "scratch_mean": float(scratch[i].mean()),
                                  "full_ft_mean": float(full[i].mean()),
                                  "delta_mean_over_replays": float(delta[i].mean())}
                                 for i, seed in enumerate((1, 2, 3))],
                    "aggregate_scratch_mean": float(scratch.mean()),
                    "aggregate_full_ft_mean": float(full.mean()),
                    "aggregate_delta_full_ft_minus_scratch": float(per_replay.mean()),
                    "replay_cluster_ic95": ci(per_replay, rng),
                    "between_seed_delta_sd": float(seed_means.std(ddof=1)),
                    "between_seed_delta_range": [float(seed_means.min()), float(seed_means.max())],
                })
    return cells


def assert_exact(actual, expected, label):
    if actual != expected:
        raise AssertionError(f"exact numerical mismatch: {label}\nactual={actual!r}\nexpected={expected!r}")


def verify_windows(cells, result):
    expected = result["paired_cells"]
    for a, e in zip(cells, expected, strict=True):
        assert_exact((a["candidate"], a["regime"], a["field"], a["metric"]),
                     (e["candidate"].replace("bc_on_", "bc_") + ("_frozen" if e["candidate"] != "bc_e2e" else ""),
                      e["regime"], e["field"], e["metric"]), "windows key")
        assert_exact([a["base_mean"], a["candidate_mean"], a["delta"], a["ic95"]],
                     [e["bc_e2e_mean"], e["candidate_mean"], e["delta_candidate_minus_bc_e2e"],
                      e["delta_ic95_bootstrap"]], "windows values")


def verify_mac(cells, extra, result):
    for a, e in zip(cells, result["paired_cells"], strict=True):
        assert_exact((a["candidate"], a["regime"], a["field"], a["metric"]),
                     (e["candidate"], e["regime"], e["field"], e["metric"]), "mac key")
        assert_exact([a["base_mean"], a["candidate_mean"], a["delta"], a["ic95"]],
                     [e["scratch_mean"], e["candidate_mean"], e["delta_candidate_minus_scratch"],
                      e["delta_ic95_bootstrap"]], "mac values")
    for a, e in zip(extra, result["full_ft_vs_frozen_cells"], strict=True):
        assert_exact([a["frozen_mean"], a["full_ft_mean"], a["delta"], a["ic95"]],
                     [e["frozen_mean"], e["full_ft_mean"], e["delta_full_ft_minus_frozen"],
                      e["delta_ic95_bootstrap"]], "mac full-vs-frozen values")


def verify_multiseed(cells, result):
    for a, e in zip(cells, result["cells"], strict=True):
        for key in ("regime", "field", "metric", "per_seed", "aggregate_scratch_mean",
                    "aggregate_full_ft_mean", "aggregate_delta_full_ft_minus_scratch",
                    "replay_cluster_ic95", "between_seed_delta_sd", "between_seed_delta_range"):
            assert_exact(a[key], e[key], f"multiseed {key}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    win, _ = paired_500(load(args.data_dir / "windows_500_per_game.csv"), "bc_scratch",
                        ("bc_w0s_frozen", "bc_w1l_frozen"))
    mac, mac_extra = paired_500(load(args.data_dir / "mac_500_per_game.csv"), "bc_scratch",
                                ("bc_w1l_full_ft", "bc_w1l_frozen"), True)
    multi = multiseed(load(args.data_dir / "mac_multiseed_per_game.csv"))
    refs = args.repo_root / "evidence" / "E1"
    verify_windows(win, json.loads((refs / "local_bc_representation_20261129/result.json").read_text()))
    verify_mac(mac, mac_extra, json.loads((refs / "mac_w1l_finetune_20261129/result.json").read_text()))
    verify_multiseed(multi, json.loads((refs / "mac_w1l_finetune_multiseed_20261129/result.json").read_text()))
    result = {"status": "EXACT_MATCH", "bootstrap_seed": 20261129,
              "windows_500_cells": win, "mac_500_cells": mac,
              "mac_500_full_vs_frozen_cells": mac_extra, "mac_multiseed_cells": multi}
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8", newline="\n")
    print("EXACT_MATCH: 3/3 reference result.json files")


if __name__ == "__main__":
    main()
