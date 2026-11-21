"""Tests for the bounded-memory E1 predictability replication."""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import predictability_e1 as P  # noqa: E402


class TestPredictabilityE1(unittest.TestCase):
    def test_context_codes_use_compact_action_and_mechanical_flags(self):
        action_to_i = np.full(32, -1, np.int32)
        action_to_i[[3, 9]] = [0, 1]
        action = np.array([3, 9, 12])
        af = np.array([0.2, 300.0, 4.0])
        air = np.array([0, 1, 0])
        hitlag = np.array([0, 2, 0])
        hitstun = np.array([1, 0, 0])

        got = P.context_codes(action, af, air, hitlag, hitstun, action_to_i)

        self.assertEqual(got[0], 1)  # action 0, af 0, air 0, flags 01
        self.assertEqual(got[1], ((1 * 256 + 255) * 2 + 1) * 4 + 2)
        self.assertEqual(got[2], -1)  # action outside the train vocabulary

    def test_fit_and_predict_match_context_then_action_then_persistence_backoff(self):
        # Three contexts, three target actions. Context 0 is committed; context 1
        # has too little support; context 2 is unseen. Current actions are 0, 1, 2.
        counts = np.zeros((3, 3), np.uint32)
        counts[0] = [19, 1, 0]
        counts[1] = [1, 2, 0]
        action_counts = np.array([[2, 18, 0], [0, 1, 19], [0, 0, 0]], np.uint32)
        table = P.finalize_table(counts, action_counts, commit=0.95, min_n=20)

        pred, committed = P.predict(table, np.array([0, 1, 2, -1]), np.array([0, 1, 2, -1]))

        self.assertEqual(pred.tolist(), [0, 2, 2, -1])
        self.assertEqual(committed.tolist(), [True, False, False, False])

    def test_bootstrap_is_clustered_by_game_and_reproducible(self):
        # Columns: committed correct/n, decision correct/n. The two games have
        # deliberately different sizes so pooling frames differs from averaging games.
        per_game = np.array([[90, 100, 1, 10], [5, 10, 80, 100]], np.int64)
        a = P.bootstrap_metrics(per_game, reps=1000, seed=7)
        b = P.bootstrap_metrics(per_game, reps=1000, seed=7)

        self.assertEqual(a, b)
        self.assertAlmostEqual(a["point"]["accuracy_committed"], 95 / 110)
        self.assertAlmostEqual(a["point"]["accuracy_decision"], 81 / 110)
        self.assertAlmostEqual(a["point"]["delta_accuracy"], 14 / 110)
        self.assertEqual(a["unit"], "game")

    def test_cache_guard_rejects_test_or_noncontiguous_index(self):
        good = {"contains_test": False, "splits": ["train", "val"], "n_rows": 5,
                "games": [{"sha1": "a", "split": "train", "start": 0, "n": 3},
                          {"sha1": "b", "split": "val", "start": 3, "n": 2}]}
        P.validate_index(good)
        bad_test = {**good, "contains_test": True}
        with self.assertRaisesRegex(ValueError, "test"):
            P.validate_index(bad_test)
        bad_start = {**good, "games": [good["games"][0], {**good["games"][1], "start": 4}]}
        with self.assertRaisesRegex(ValueError, "contiguous"):
            P.validate_index(bad_start)


if __name__ == "__main__":
    unittest.main()
