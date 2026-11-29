import unittest

import torch

from ppo_cpu_pilot import categorical_entropy, categorical_kl, discounted_advantage, window_mask


class PilotMathTest(unittest.TestCase):
    def test_identity_kl_and_entropy_are_finite(self):
        x = [torch.tensor([[[1.0, -1.0]]])]
        self.assertAlmostEqual(float(categorical_kl(x, x)), 0.0, places=6)
        self.assertTrue(torch.isfinite(categorical_entropy(x)).all())

    def test_mask_does_not_cross_games(self):
        game = torch.tensor([[1, 1, 2]])
        mask = window_mask(game, torch.ones_like(game, dtype=torch.bool))[0, 0]
        self.assertTrue(mask[1, 0])
        self.assertFalse(mask[2, 1])
        self.assertTrue(mask[2, 2])

    def test_terminal_cuts_bootstrap(self):
        r = torch.tensor([[1.0, 2.0, 3.0]])
        v = torch.zeros_like(r)
        terminal = torch.tensor([[True, False, False]])
        active = torch.ones_like(terminal)
        adv, ret = discounted_advantage(r, v, terminal, active, 1.0, 1.0)
        # The final token exists only to bootstrap, so its reward is not a trained decision.
        self.assertEqual(adv.tolist(), [[1.0, 2.0]])
        self.assertEqual(ret.tolist(), [[1.0, 2.0]])


if __name__ == "__main__":
    unittest.main()
