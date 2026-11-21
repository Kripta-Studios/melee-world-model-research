"""Synthetic contract tests for the reduced-study endpoint aggregator."""
from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import reduced_endpoint as R  # noqa: E402


GAMES = ["aaaaaaaaaa111111111111111111111111111111", "bbbbbbbbbb222222222222222222222222222222"]


def make_run(root, hypothesis, architecture, seed, rows, allow_test=False):
    label = f"{hypothesis.lower()}_{architecture}"
    run = os.path.join(root, f"{label}_s{seed}")
    os.mkdir(run)
    arm = {"H_q": "q", "H_w0": "w0s", "H_w1": "w1l"}[hypothesis]
    with open(os.path.join(run, "config.json"), "w") as fh:
        json.dump({"label": label, "arm": arm, "seed": seed,
                   "enc_kind": "prereg" if architecture == "prereg_base" else "prereg16",
                   "projectiles": None if architecture == "prereg_base" else "D:/items.npy",
                   "val_games": GAMES, "allow_test": allow_test}, fh)
    fields = ["model", "family", "field", "h", "subset", "seed", "n", "mae", "rmse",
              "within1", "within5", "acc", "nll", "n_seeds"]
    with open(os.path.join(run, "metrics_per_game.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(rows)
    return {"hypothesis": hypothesis, "architecture": architecture, "seed": seed,
            "label": label, "run_dir": run}


def q_rows(label, seed, value):
    out = []
    for game in GAMES:
        for h in (7, 13):
            for field, frac in (("buttons", .5), ("stick", .3), ("cstick", .2)):
                out.append(dict(model=f"{label}@I_full", family="q", field=field, h=h,
                                subset=f"all@{game[:10]}", seed=seed, n=100, nll=value * frac))
    return out


def dyn_rows(label, seed, error, zero_h=None):
    out = []
    for game in GAMES:
        for h in (4, 8):
            n = 0 if h == zero_h else 100
            out.append(dict(model=f"{label}@I_full_oracle_u", family="dyn", field="action", h=h,
                            subset=f"event@{game[:10]}", seed=seed, n=n,
                            acc="" if n == 0 else 1 - error))
    return out


class ReducedEndpoint(unittest.TestCase):
    def test_normalizes_native_q_components_and_validates_games(self):
        with tempfile.TemporaryDirectory() as td:
            entry = make_run(td, "H_q", "prereg_base", 0,
                             q_rows("h_q_prereg_base", 0, 1.25))
            got = R.normalize_run(entry, expected_val_games=2)
            self.assertEqual(len(got), 4)
            self.assertTrue(all(r["split"] == "val" and r["value"] == 1.25 for r in got))
            self.assertEqual({r["game_sha1"] for r in got}, set(GAMES))

    def test_event_zero_is_excluded_only_when_both_arms_match(self):
        cells = []
        for architecture, error in (("prereg_base", .4), ("prereg16_items", .2)):
            for seed in range(2):
                for game in GAMES:
                    for h in (4, 8):
                        n = 0 if h == 8 else 10
                        cells.append(dict(hypothesis="H_w0", architecture=architecture, seed=seed,
                                          game_sha1=game, horizon=h, n=n,
                                          value=None if n == 0 else error))
        paired = R.pair_hypothesis(cells, "H_w0", expected_seeds=[0, 1])
        self.assertTrue(all(row["n_horizons"] == 1 for row in paired))
        self.assertEqual(R.support_audit(cells, "H_w0"), {
            "paired_game_seed_horizon_cells": 8,
            "valid_cells": 4,
            "both_zero_excluded_cells": 4,
        })
        cells[0]["n"] = 9
        with self.assertRaisesRegex(ValueError, "support-count mismatch"):
            R.pair_hypothesis(cells, "H_w0", expected_seeds=[0, 1])
        cells[0]["n"] = 10
        cells[-1]["n"] = 1; cells[-1]["value"] = .2
        with self.assertRaisesRegex(ValueError, "support-count mismatch"):
            R.pair_hypothesis(cells, "H_w0", expected_seeds=[0, 1])

    def test_primary_inference_is_reproducible_holm_adjusted_and_clustered(self):
        cells = []
        for hypothesis, horizons in (("H_q", (7, 13)), ("H_w0", (4, 8)), ("H_w1", (4, 8))):
            for architecture, value in (("prereg_base", .8), ("prereg16_items", .2)):
                for seed in range(5):
                    for gi in range(20):
                        game = f"{gi:040x}"
                        for h in horizons:
                            cells.append(dict(hypothesis=hypothesis, architecture=architecture, seed=seed,
                                              game_sha1=game, horizon=h, n=10, value=value))
        a = R.infer_primaries(cells, expected_seeds=list(range(5)), bootstrap=500, permutations=1000, seed=7)
        b = R.infer_primaries(cells, expected_seeds=list(range(5)), bootstrap=500, permutations=1000, seed=7)
        self.assertEqual(a, b)
        self.assertTrue(all(x["superior"] for x in a.values()))
        self.assertTrue(all(x["holm_p"] <= .05 for x in a.values()))
        self.assertTrue(all(x["n_games"] == 20 for x in a.values()))

    def test_joint_bootstrap_shares_master_game_indices_with_missing_family_games(self):
        matrices = {
            "H_q": R.np.array([[0.0], [10.0], [20.0]]),
            "H_w0": R.np.array([[R.np.nan], [10.0], [20.0]]),
        }
        got = R._joint_bootstrap_draws(matrices, B=8, seed=3, hierarchical=False)
        rng = R.np.random.default_rng(3)
        indices = rng.integers(0, 3, size=(8, 3))
        self.assertTrue(R.np.allclose(got["H_q"],
                                     R.np.nanmean(matrices["H_q"].mean(1)[indices], axis=1)))
        self.assertTrue(R.np.allclose(got["H_w0"],
                                     R.np.nanmean(matrices["H_w0"].mean(1)[indices], axis=1)))

    def test_rejects_any_test_access_marker(self):
        with tempfile.TemporaryDirectory() as td:
            entry = make_run(td, "H_q", "prereg_base", 0,
                             q_rows("h_q_prereg_base", 0, 1.0), allow_test=True)
            with self.assertRaisesRegex(ValueError, "test"):
                R.normalize_run(entry, expected_val_games=2)

    def test_rejects_metric_rows_not_owned_by_declared_validation_games(self):
        with tempfile.TemporaryDirectory() as td:
            rows = q_rows("h_q_prereg_base", 0, 1.0)
            rows.append(dict(rows[0], subset="all@cccccccccc"))
            entry = make_run(td, "H_q", "prereg_base", 0, rows)
            with self.assertRaisesRegex(ValueError, "validation game"):
                R.normalize_run(entry, expected_val_games=2)

    def test_sealed_analysis_cannot_override_preregistered_resampling_counts(self):
        contract = {"inference": {
            "bootstrap": {"replicates": 10_000},
            "sign_permutation": {"replicates": 100_000},
        }}
        R.validate_analysis_settings(contract, synthetic=False, bootstrap=10_000,
                                     permutations=100_000)
        with self.assertRaisesRegex(ValueError, "preregistered"):
            R.validate_analysis_settings(contract, synthetic=False, bootstrap=500,
                                         permutations=1_000)
        R.validate_analysis_settings(contract, synthetic=True, bootstrap=10,
                                     permutations=20)

    def test_rejects_incomplete_execution_seal(self):
        with tempfile.TemporaryDirectory() as td:
            contract = os.path.join(td, "contract.json")
            seal = os.path.join(td, "seal.json")
            with open(contract, "w") as fh:
                json.dump({"schema": "contract"}, fh)
            with open(seal, "w") as fh:
                json.dump({"schema": "E1-reduced-predictability-seal-v1", "status": "SEALED",
                           "files": {"evidence/E1/reduced_predictability/contract.json":
                                     R.sha256(contract)}}, fh)
            with self.assertRaisesRegex(ValueError, "fields"):
                R.validate_seal(seal, contract)

    def test_synthetic_aggregate_writes_hashed_public_artifacts(self):
        with tempfile.TemporaryDirectory() as td:
            entries = []
            for hypothesis in ("H_q", "H_w0", "H_w1"):
                for architecture, value in (("prereg_base", .8), ("prereg16_items", .2)):
                    for seed in range(5):
                        label = f"{hypothesis.lower()}_{architecture}"
                        rows = (q_rows(label, seed, value) if hypothesis == "H_q"
                                else dyn_rows(label, seed, value))
                        entries.append(make_run(td, hypothesis, architecture, seed, rows))
            manifest = os.path.join(td, "runs.json")
            contract = os.path.join(td, "contract.json")
            out = os.path.join(td, "endpoint")
            with open(manifest, "w") as fh:
                json.dump({"schema": "E1-reduced-endpoint-run-manifest-v1", "runs": entries}, fh)
            with open(contract, "w") as fh:
                json.dump({"data": {"val_games": 2}, "training": {"seeds": list(range(5))},
                           "inference": {"bootstrap": {"seed": 7, "replicates": 50},
                                         "sign_permutation": {"replicates": 100}}}, fh)
            summary = R.aggregate(manifest, contract, out, synthetic=True,
                                  bootstrap=50, permutations=100)
            with open(os.path.join(out, "artifacts.json")) as fh:
                artifacts = json.load(fh)
            self.assertEqual(summary["status"], "SYNTHETIC")
            self.assertEqual(summary["inference"]["shared_game_indices_across"],
                             ["H_q", "H_w0", "H_w1"])
            self.assertIn("REPORT.md", artifacts["outputs"])
            self.assertNotIn(td, json.dumps(artifacts))
            self.assertEqual(len(artifacts["inputs"]["runs"]), 30)
            with open(os.path.join(out, "REPORT.md")) as fh:
                report = fh.read()
            self.assertIn("Total pareado", report)
            self.assertIn("Excluidas n=0/n=0", report)


if __name__ == "__main__":
    unittest.main()
