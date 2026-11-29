"""Write portable JSON and Markdown summaries from the final scored manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.manifest.read_text())
    aggregate = payload["aggregate"]
    exclusions = [{"id": row["id"], "attempt": row["attempt"],
                   "reason": row["reason"], "score": row["score"]}
                  for row in payload["exclusions"]]
    summary = {
        "schema": "fox_neutral2_faynt32_summary.v1",
        "manifest": {"path": args.manifest.name, "sha256": sha(args.manifest)},
        "assigned": aggregate["assigned"], "eligible": aggregate["eligible"],
        "exclusions": exclusions,
        "record_eligible": {"wins": aggregate["candidate_wins"],
                            "losses": aggregate["candidate_losses"],
                            "draws": aggregate["candidate_draws"],
                            "score": aggregate["eligible_score"]},
        "win_mechanism": {"ko_fraction": aggregate["candidate_win_ko_fraction"],
                          "timeout_fraction": aggregate["candidate_win_timeout_fraction"],
                          "timeout_tiebreak_fraction": aggregate["timeout_tiebreak_candidate_win_fraction"]},
        "stock_margin_per_eligible_game": aggregate["stock_margin_per_eligible_game"],
        "local_top1_gate": aggregate["local_top1_gate"],
        "gate_reason": aggregate["gate_reason"],
        "rng": payload["rng"], "trajectory": payload["trajectory"],
        "trajectory_sensitivity": aggregate["trajectory_sensitivity"],
        "limitation": (
            "Policy seed 0 generated exact repeated competitive trajectories. The eligible game score "
            "therefore overstates independent trajectory count; trajectory-weighted sensitivity is primary "
            "for this limitation, while the preregistered assigned-row analysis remains unchanged."
        ),
    }
    args.summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    t = aggregate["trajectory_sensitivity"]
    report = f"""# Faynt32 Dolphin neutral2 result

All 32 prospective rows were assigned and retained. Of those, **{aggregate['eligible']}** completed and
**{aggregate['technical_failures']}** hit the official external process timeout; no timed-out row was replayed.
The strict N32 gate is therefore **not passed**, irrespective of the eligible-game result.

## Eligible result

- Record: **{aggregate['candidate_wins']}-{aggregate['candidate_losses']}-{aggregate['candidate_draws']}**
  ({100 * aggregate['eligible_score']:.2f}% score).
- Stock margin: **{aggregate['stock_margin_per_eligible_game']:+.3f} stocks/game**.
- Win mechanism: **{100 * aggregate['candidate_win_ko_fraction']:.1f}% KO/game end** and
  **{100 * aggregate['candidate_win_timeout_fraction']:.1f}% timeout**; no internal timeout used the tiebreak.

## Independence limitation

The 29 eligible games contain **{t['unique_exact_trajectories']} exact competitive trajectories**.
Exact-trajectory weighting gives **{int(t['trajectory_weighted_wins'])}-{int(t['trajectory_weighted_losses'])}**
({100 * t['trajectory_weighted_score']:.1f}%), with maximum multiplicity {t['max_exact_trajectory_multiplicity']}.
The manifest includes per-frame trajectory hashes and aligned coarse near-repeat checks. This deterministic
cloning under policy seed 0 limits effective independence and must accompany any leaderboard claim.

## Technical exclusions

""" + "\n".join(
        f"- `{row['id']}` attempt {row['attempt']}: `{row['reason']}`, score null."
        for row in exclusions) + f"""

Final scored manifest SHA-256: `{sha(args.manifest)}`.
"""
    args.report.write_text(report)


if __name__ == "__main__":
    main()
