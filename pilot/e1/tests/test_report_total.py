import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import report


class ControllerNLL(unittest.TestCase):
    def setUp(self):
        self.spec = report.SPECS["g1q_total"][0]
        self.rows = [
            dict(model="q", family="q", field=field, h="7", seed="0", subset="all@" + game,
                 n="10", nll=str(nll))
            for game in ("g1", "g2") for field, nll in (("buttons", 2), ("stick", 3), ("cstick", 1))
        ]

    def test_sum_uses_same_anchors_once(self):
        self.assertEqual(report.per_game(self.rows, "q", self.spec)["0"]["g1"], (6, 10))
        with self.assertRaises(ValueError):
            report.per_game(self.rows[:-1], "q", self.spec)
        self.rows[-1]["n"] = "9"
        with self.assertRaises(ValueError):
            report.per_game(self.rows, "q", self.spec)

    def test_adjusted_interval_and_paired_seed_check(self):
        other = [dict(row, nll="0.5") for row in self.rows]
        rng = np.random.default_rng(11)
        result = report.compare(self.rows, "q", other, "q", self.spec, rng, 0.9875, paired_models=True)
        self.assertEqual(result["ci"], [4.5, 4.5])
        self.assertNotIn("ci95", result)
        with self.assertRaises(ValueError):
            report.compare(self.rows, "q", [dict(r, seed="1") for r in other], "q",
                           self.spec, rng, paired_models=True)
