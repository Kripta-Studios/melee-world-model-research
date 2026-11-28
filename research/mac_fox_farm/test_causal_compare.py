import unittest

import numpy as np

from causal_compare import summarize_errors


class CausalScoresTest(unittest.TestCase):
    def test_compares_model_last_displacement_and_zero_on_same_targets(self):
        target = np.array([[1.0, 2.0], [2.0, 0.0], [-1.0, 1.0]])
        model = np.array([[1.0, 1.0], [1.0, 0.0], [-1.0, 2.0]])
        last = np.array([[0.0, 0.0], [1.0, 2.0], [2.0, 0.0]])
        got = summarize_errors(model, last, target)
        self.assertEqual(got["anchors"], 3)
        self.assertAlmostEqual(got["model_rmse"], (3 / 6) ** 0.5)
        self.assertAlmostEqual(got["last_displacement_rmse"], (20 / 6) ** 0.5)
        self.assertAlmostEqual(got["zero_rmse"], (11 / 6) ** 0.5)


if __name__ == "__main__":
    unittest.main()
