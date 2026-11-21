import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import final_eval as final


class ValueFloor(unittest.TestCase):
    def test_streaming_fit_matches_pooled_least_squares(self):
        rng = np.random.default_rng(29)
        n = 170
        pct = rng.integers(0, 120, (n, 2)).astype("float32")
        stocks = rng.integers(0, 5, (n, 2), dtype=np.uint8)
        act = rng.integers(0, 25, (n, 2))
        games = [dict(start=0, n=90, split="train"), dict(start=90, n=80, split="train")]
        arrs = dict(percent=pct, stocks=stocks, action=act)
        baseline = final.value_floor_from_cache(arrs, games)
        features, targets = [], []
        for game in games:
            sl = slice(game["start"], game["start"] + game["n"])
            x = np.column_stack((stocks[sl, 0].astype(float) - stocks[sl, 1],
                                 pct[sl, 0] - pct[sl, 1]))[15:-1]
            y = final.DT.discounted_returns(final.DT.rewards_p0(act[sl], pct[sl]))[15:-1]
            features.extend((x, -x))
            targets.extend((y, -y))
        weights = np.linalg.lstsq(np.concatenate(features), np.concatenate(targets), rcond=None)[0]
        obs = np.zeros((n, 2, final.E.NC))
        obs[..., final.E.I_STK], obs[..., 7] = stocks, pct
        expected = weights[0] * (obs[:, 0, final.E.I_STK] - obs[:, 1, final.E.I_STK])
        expected += weights[1] * (pct[:, 0] - pct[:, 1])
        np.testing.assert_allclose(baseline(obs, 0), expected, atol=1e-6)
        np.testing.assert_allclose(baseline(obs, 1), -expected, atol=1e-6)
        with self.assertRaises(ValueError):
            final.value_floor_from_cache(arrs, [dict(games[0], split="test")])
