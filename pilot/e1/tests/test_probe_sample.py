import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from probes import validation_probe_anchors


class ValidationProbeSample(unittest.TestCase):
    def test_fixed_sha_order_and_equal_per_game_weight(self):
        games = [
            dict(sha1=f"{i:040x}", lstart=i * 200, n=180, split="val")
            for i in range(65)
        ]
        anchors = validation_probe_anchors(games[::-1], history=16)
        owners, offsets = np.divmod(anchors.reshape(64, 64), 200)
        np.testing.assert_array_equal(owners[:, 0], np.arange(64))
        self.assertTrue((owners == owners[:, :1]).all())
        self.assertTrue((offsets[:, 0] == 15).all())
        self.assertTrue((np.diff(offsets, axis=1) == 2).all())

    def test_small_validation_cache_uses_only_available_games(self):
        game = dict(sha1="a", lstart=0, n=100, split="val")
        self.assertEqual(len(validation_probe_anchors([game], 16)), 64)
        with self.assertRaises(ValueError):
            validation_probe_anchors([dict(game, split="train")], 16)
