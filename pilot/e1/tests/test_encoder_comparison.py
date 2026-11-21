"""Tests del agregado exploratorio prereg frente a prereg16+items."""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import encoder_comparison as EC  # noqa: E402


class TestEncoderComparison(unittest.TestCase):
    def test_pairs_seed_game_and_gives_equal_weight_to_horizons(self):
        records = []
        wanted = {}
        for seed in (0, 1, 2):
            for gi, gid in enumerate(("g1", "g2")):
                ds = []
                for h, delta in ((7, seed + gi + 1.0), (13, seed + gi + 3.0)):
                    ds.append(delta)
                    for field, base in (("buttons", 8.0), ("stick", 2.0), ("cstick", 1.0)):
                        records.append(dict(arm="prereg", seed=seed, regime="I_full", gid=gid,
                                            h=h, field=field, nll=base))
                        records.append(dict(arm="prereg16_items", seed=seed, regime="I_full", gid=gid,
                                            h=h, field=field, nll=base + delta / 3.0))
                wanted[(seed, gid)] = float(np.mean(ds))

        paired = EC.paired_deltas(records, "I_full")
        got = {(row["seed"], row["gid"]): row["delta"] for row in paired}
        self.assertEqual(got, wanted)
        self.assertAlmostEqual(EC.estimate(paired), np.mean(list(wanted.values())))
        components = EC.component_deltas(records, "I_full")
        self.assertAlmostEqual(components["buttons"]["mean"], np.mean(list(wanted.values())) / 3.0)
        self.assertAlmostEqual(components["stick"]["h7"],
                               np.mean([seed + gi + 1.0 for seed in (0, 1, 2) for gi in (0, 1)]) / 3.0)

    def test_cluster_bootstrap_is_reproducible_and_preserves_pairing(self):
        paired = [dict(seed=s, gid=g, delta=float(i + s))
                  for i, g in enumerate(("g1", "g2", "g3")) for s in (0, 1, 2)]
        first = EC.bootstrap_ci(paired, seed=20261121, B=1000)
        second = EC.bootstrap_ci(paired, seed=20261121, B=1000)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 2)
        self.assertLessEqual(first[0], EC.estimate(paired))
        self.assertGreaterEqual(first[1], EC.estimate(paired))


if __name__ == "__main__":
    unittest.main()
