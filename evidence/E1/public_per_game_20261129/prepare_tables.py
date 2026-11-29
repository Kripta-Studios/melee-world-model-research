#!/usr/bin/env python3
"""Create sanitized E1 per-game metric tables from private run directories."""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path


FIELDS = ("buttons", "stick", "cstick")
REGIMES = ("I_full", "I_human")
DOMAIN = b"Kripta-Studios/E1/public-pair-id/v1\0"
RUNS = {
    "windows_500_per_game.csv": {
        "bc_scratch": "e1_local_bc_e2e_train_s0_20261129-021447",
        "bc_w0s_frozen": "e1_local_bc_on_w0s_s0_20261129-020404",
        "bc_w1l_frozen": "e1_local_bc_on_w1l_s0_20261129-020706",
    },
    "mac_500_per_game.csv": {
        "bc_scratch": "mac_bc_scratch_s0_20261129-032711",
        "bc_w1l_full_ft": "mac_bc_w1l_full_ft_fixed_s0_20261129-033036",
        "bc_w1l_frozen": "mac_bc_w1l_frozen_fixed_s0_20261129-033109",
    },
}
MULTISEED = {
    ("bc_scratch", 1): "mac_ms_bc_scratch_s1_20261129-033729",
    ("bc_w1l_full_ft", 1): "mac_ms_bc_w1l_full_ft_s1_20261129-033859",
    ("bc_scratch", 2): "mac_ms_bc_scratch_s2_20261129-033959",
    ("bc_w1l_full_ft", 2): "mac_ms_bc_w1l_full_ft_s2_20261129-034059",
    ("bc_scratch", 3): "mac_ms_bc_scratch_s3_20261129-034158",
    ("bc_w1l_full_ft", 3): "mac_ms_bc_w1l_full_ft_s3_20261129-034258",
}
HEADER = ("arm", "seed", "pair_index", "pair_id", "regime", "field", "n", "acc", "nll")


def pseudonym(raw_id: str) -> str:
    return "game_" + hashlib.sha256(DOMAIN + raw_id.encode("ascii")).hexdigest()[:16]


def selected_rows(path: Path) -> list[dict[str, str]]:
    rows = []
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            prefix, raw_id = row["subset"].split("@", 1)
            if prefix != "all" or row["field"] not in FIELDS:
                continue
            rows.append({
                "raw_id": raw_id,
                "regime": row["model"].rsplit("@", 1)[1],
                "field": row["field"],
                "n": row["n"],
                "acc": row["acc"],
                "nll": row["nll"],
            })
    return rows


def emit(destination: Path, sources: dict[tuple[str, int], Path]) -> None:
    loaded = {key: selected_rows(path / "metrics_per_game.csv") for key, path in sources.items()}
    raw_sets = [{row["raw_id"] for row in rows} for rows in loaded.values()]
    if not raw_sets or any(ids != raw_sets[0] for ids in raw_sets):
        raise RuntimeError(f"Unpaired game identifiers for {destination.name}")
    raw_ids = sorted(raw_sets[0])
    if len(raw_ids) != 24:
        raise RuntimeError(f"Expected 24 paired games, got {len(raw_ids)}")
    index = {raw_id: i for i, raw_id in enumerate(raw_ids)}

    public_rows = []
    for (arm, seed), rows in loaded.items():
        for row in rows:
            public_rows.append({
                "arm": arm,
                "seed": seed,
                "pair_index": index[row["raw_id"]],
                "pair_id": pseudonym(row["raw_id"]),
                "regime": row["regime"],
                "field": row["field"],
                "n": row["n"],
                "acc": row["acc"],
                "nll": row["nll"],
            })
    public_rows.sort(key=lambda r: (r["arm"], r["seed"], REGIMES.index(r["regime"]),
                                    FIELDS.index(r["field"]), r["pair_index"]))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=HEADER, lineterminator="\n")
        writer.writeheader()
        writer.writerows(public_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--windows-root", type=Path, required=True)
    parser.add_argument("--mac-500-root", type=Path, required=True)
    parser.add_argument("--mac-multiseed-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for filename, runs in RUNS.items():
        root = args.windows_root if filename.startswith("windows") else args.mac_500_root
        emit(args.out / filename, {(arm, 0): root / run for arm, run in runs.items()})
    emit(args.out / "mac_multiseed_per_game.csv",
         {key: args.mac_multiseed_root / run for key, run in MULTISEED.items()})


if __name__ == "__main__":
    main()
