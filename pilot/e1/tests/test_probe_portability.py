import os
import sys
import unittest

import torch


E1 = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, E1)
import probes as PR  # noqa: E402


class ProbePortabilityTest(unittest.TestCase):
    def test_cpu_eigendecomposition_is_exactly_the_previous_cpu_formula(self):
        gen = torch.Generator().manual_seed(20261129)
        x = torch.randn(257, 19, generator=gen)
        xc = x.float() - x.float().mean(0)
        cov = xc.T @ xc / (len(x) - 1)
        legacy = torch.linalg.eigvalsh(cov.double()).clamp_min(0)
        portable = torch.linalg.eigvalsh(cov.detach().cpu().double()).clamp_min(0)
        self.assertTrue(torch.equal(legacy, portable))
        self.assertEqual(PR.collapse_probe(x), PR.collapse_probe(x.cpu()))


if __name__ == "__main__":
    unittest.main()
