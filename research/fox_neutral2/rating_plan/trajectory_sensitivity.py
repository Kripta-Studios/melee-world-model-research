"""Post-hoc exact-trajectory sensitivity, separate from the preregistered fit."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import analyze_plan as plan
import fit_manifest as rating


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faynt", type=Path, required=True)
    parser.add_argument("--phillip", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    faynt = json.loads(args.faynt.read_text(encoding="utf-8"))
    phillip = json.loads(args.phillip.read_text(encoding="utf-8"))
    assigned, exclusions = rating.assigned_design_rows(faynt, "faynt")
    faynt_rows = [rating.normalized(g, "faynt32", "faynt", True) for g in faynt["games"]]
    phillip_rows = [rating.normalized(g, "phillip_gm4", "phillip:gm") for g in phillip["games"]]
    if any(not row["eligible"] for row in faynt_rows + phillip_rows):
        raise ValueError("sensitivity inputs contain an ineligible scored game")
    unique_faynt = rating.unique_trajectory_rows(faynt["games"], faynt_rows)
    counts = Counter((row["stage"], row["candidate_port"], row["score"]) for row in unique_faynt)

    snapshot = plan.load_public_snapshot()
    base, players = plan.graph_from_standings(snapshot)
    prior_path = here.parent / "dolphin4" / "manifest.json"
    prereg = json.loads((here / "evaluation_prereg.json").read_text(encoding="utf-8"))
    rating.verify_frozen_inputs(here, prereg, plan.PUBLIC_SNAPSHOT_PATH, prior_path)
    prior = json.loads(prior_path.read_text(encoding="utf-8"))
    prior_rows = [rating.normalized(g, "prior_dolphin4", "faynt") for g in prior["games"]]

    def additions(rows):
        return [(plan.NEW, row["opponent"], row["score"]) for row in rows if row["eligible"]]

    clustered = additions(prior_rows + unique_faynt + phillip_rows)
    overlay = rating.fit_overlay(base, players, clustered)
    excluded = len(exclusions)
    result = {
        "schema": "fox_neutral2_exact_trajectory_sensitivity.v1",
        "status": "POST_HOC_SENSITIVITY_NOT_PREREGISTERED_PRIMARY",
        "unit": "one equally weighted vote per unique exact Faynt trajectory; Phillip games remain individual",
        "pins": {"faynt_rating_manifest_sha256": sha256(args.faynt),
                 "phillip_manifest_sha256": sha256(args.phillip)},
        "assigned_faynt_rows": len(assigned), "eligible_faynt_games": len(faynt_rows),
        "excluded_faynt_rows": excluded, "unique_exact_faynt_trajectories": len(unique_faynt),
        "faynt_cluster_record": {"wins": sum(row["score"] == 1 for row in unique_faynt),
            "losses": sum(row["score"] == 0 for row in unique_faynt),
            "draws": sum(row["score"] == .5 for row in unique_faynt)},
        "clusters_by_cell": [{"stage": stage, "candidate_port": port,
            "wins": counts[(stage, port, 1.0)], "losses": counts[(stage, port, 0.0)],
            "draws": counts[(stage, port, .5)]}
            for stage in ("BATTLEFIELD", "FINAL_DESTINATION") for port in (1, 2)],
        "overlay_with_eligible_prior_and_phillip": overlay,
        "assigned_exclusion_point_bounds": {
            "all_as_losses": rating.point_overlay(base, players, clustered + [(plan.NEW, "faynt", 0.0)] * excluded),
            "all_as_wins": rating.point_overlay(base, players, clustered + [(plan.NEW, "faynt", 1.0)] * excluded)},
        "interpretation": "Point rank 1 survives exact-trajectory weighting, but the conservative delta CI crosses zero; this does not rescue the failed strict-N32 gate.",
    }
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"sha256": sha256(args.out), "record": result["faynt_cluster_record"],
                      "rank": overlay["neutral2_rank"],
                      "delta_ci": overlay["delta_ci95_conservative_envelope"]}, sort_keys=True))


if __name__ == "__main__":
    main()
