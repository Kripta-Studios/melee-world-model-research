"""Synthetic tests for out-of-sample modal reliability diagnostics."""
from __future__ import annotations

import os
import sys
import json
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import predictability_reliability as R  # noqa: E402


class TestPredictabilityReliability(unittest.TestCase):
    def test_scores_thresholds_deciles_and_mechanical_strata(self):
        table = {
            "mode": np.array([1, 0, 1], np.int32),
            "valid": np.array([True, True, False]),
            "support": np.array([100, 100, 3], np.uint64),
            "best_n": np.array([99, 80, 3], np.uint64),
        }
        got = R.score_arrays(
            table,
            context=np.array([0, 0, 1, 1, 2, -1]),
            truth=np.array([1, 0, 0, 1, 1, 0]),
            airborne=np.array([0, 0, 1, 0, 0, 0]),
            hitlag=np.array([0, 2, 0, 0, 0, 0]),
            hitstun=np.array([0, 0, 0, 3, 0, 0]),
            thresholds=(.8, .95),
        )

        # correct, selected, eligible denominator
        self.assertEqual(got["thresholds"].tolist(), [[2, 4, 6], [1, 2, 6]])
        self.assertEqual(got["deciles"][8, :2].tolist(), [1, 2])
        self.assertEqual(got["deciles"][9, :2].tolist(), [1, 2])
        self.assertAlmostEqual(got["deciles"][8, 2], 1.6)
        self.assertEqual(got["phases"][R.PHASES.index("hitlag"), 1].tolist(), [0, 1, 1])

    def test_game_cluster_bootstrap_is_reproducible_and_frame_weighted(self):
        # correct, selected, denominator for two games and one threshold.
        counts = np.array([[[90, 100, 100]], [[1, 10, 100]]], np.int64)
        a = R.bootstrap_cells(counts, reps=500, seed=4)
        b = R.bootstrap_cells(counts, reps=500, seed=4)

        self.assertEqual(a, b)
        self.assertAlmostEqual(a[0]["point"]["coverage"], 110 / 200)
        self.assertAlmostEqual(a[0]["point"]["accuracy"], 91 / 110)
        self.assertAlmostEqual(a[0]["point"]["risk"], 19 / 110)
        self.assertEqual(a[0]["bootstrap_unit"], "game")

    def test_empty_cells_are_null_not_nan(self):
        threshold_counts = np.zeros((2, 1, 3), np.int64)
        threshold_counts[:, 0, 2] = 10
        threshold = R.bootstrap_cells(threshold_counts, reps=20, seed=1)[0]
        self.assertIsNone(threshold["point"]["accuracy"])
        self.assertIsNone(threshold["ci95"]["accuracy"])

        deciles = np.zeros((2, 10, 3), np.float64)
        deciles[:, 8] = [1, 2, 1.6]
        calibration = R.bootstrap_deciles(deciles, reps=20, seed=1)
        self.assertIsNone(calibration["bins"][0]["accuracy_ci95"])
        self.assertFalse(np.isnan(calibration["ece10"]))

    def test_runpod_attestation_replaces_only_missing_local_split_paths(self):
        with tempfile.TemporaryDirectory() as td:
            index = {"schema": "E1-runpod-cache-index-v1", "contains_test": False,
                     "splits": ["train", "val"], "split_key": "split_v1_E1", "n_rows": 3,
                     "games": [{"sha1": "a", "split": "train", "start": 0, "n": 2},
                               {"sha1": "b", "split": "val", "start": 2, "n": 1}]}
            for name, value in (("index.json", index), ("vocab.json", {"actions": [0]})):
                with open(os.path.join(td, name), "w") as fh:
                    json.dump(value, fh)
            lock = {"schema": "E1-runpod-source-lock-v1",
                    "base_index_sha256": R._sha256(os.path.join(td, "index.json")),
                    "vocab_sha256": R._sha256(os.path.join(td, "vocab.json")),
                    "n_rows": 3, "n_train_games": 1, "n_val_games": 1,
                    "split_key": "split_v1_E1", "split_name": "A6-split-v1-E1"}
            receipt = {"schema": "E1-runpod-preflight-v1", "status": "PASS",
                       "checks": {"payload": True, "seal": True}}
            R.validate_runpod_attestation(td, index, lock, receipt)
            lock["n_val_games"] = 2
            with self.assertRaisesRegex(ValueError, "source lock"):
                R.validate_runpod_attestation(td, index, lock, receipt)


if __name__ == "__main__":
    unittest.main()
