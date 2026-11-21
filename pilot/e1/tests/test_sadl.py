import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lewm_module as LW  # noqa: E402
import probes as PR  # noqa: E402
import train as TR  # noqa: E402


class TestSADL(unittest.TestCase):
    def test_train_defaults_leave_sadl_disabled_and_match_table_7(self):
        args = TR.parse_args(["--arm", "w1l", "--device", "cpu"])
        self.assertFalse(args.sadl)
        self.assertEqual((args.sadl_alpha, args.sadl_gamma, args.sadl_rho, args.sadl_eps, args.sadl_lambda),
                         (0.5, 9.0, 1e-3, 1e-6, 0.01))

    def test_scores_match_paper_normalizations_on_isotropic_samples(self):
        x = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
        gamma, rho = 9.0, 1e-3

        self.assertAlmostEqual(PR.f_exc(x, gamma=gamma).item(), 1.0, places=6)
        expected_tr = torch.log1p(torch.tensor(gamma / (1 + rho) ** 2)) / torch.log1p(torch.tensor(gamma))
        self.assertAlmostEqual(PR.k_transmission(x, x, gamma=gamma, rho=rho).item(),
                               expected_tr.item(), places=6)

    def test_capacity_scores_are_scale_and_orthogonal_invariant(self):
        torch.manual_seed(4)
        h = torch.randn(48, 7, dtype=torch.float64)
        z = torch.randn(48, 5, dtype=torch.float64) + h[:, :5]
        qh, _ = torch.linalg.qr(torch.randn(7, 7, dtype=torch.float64))
        qz, _ = torch.linalg.qr(torch.randn(5, 5, dtype=torch.float64))

        self.assertTrue(torch.allclose(PR.f_exc(h), PR.f_exc(3.25 * h @ qh), atol=2e-6, rtol=2e-6))
        self.assertTrue(torch.allclose(
            PR.k_transmission(h, z), PR.k_transmission(-2.5 * h @ qh, 4.0 * z @ qz),
            atol=2e-6, rtol=2e-6,
        ))

    def test_supply_loss_stops_endpoint_and_demand_gradients(self):
        torch.manual_seed(8)
        h = (torch.ones(64, 6) + 0.02 * torch.randn(64, 6)).requires_grad_()
        z = torch.randn(64, 6, requires_grad=True)
        demand = torch.zeros((), requires_grad=True)
        sadl = PR.SADL()
        sadl.set_reference(torch.tensor(1.0))

        loss, _ = sadl(h, z, demand)
        self.assertGreater(loss.item(), 0)
        loss.backward()

        self.assertIsNotNone(h.grad)
        self.assertGreater(h.grad.abs().sum().item(), 0)
        self.assertIsNone(z.grad)
        self.assertIsNone(demand.grad)

    def test_sigreg_zero_reference_is_shape_matched_and_rng_neutral(self):
        torch.manual_seed(12)
        sigreg = LW.SIGReg(knots=17, num_proj=32)
        endpoint = torch.randn(3, 40, 9)
        state = torch.random.get_rng_state().clone()

        reference = PR.demand_zero_reference(sigreg, endpoint)

        self.assertTrue(torch.equal(torch.random.get_rng_state(), state))
        expected = sigreg(torch.zeros_like(endpoint))
        torch.random.set_rng_state(state)
        self.assertTrue(torch.equal(reference, expected))
        self.assertGreater(reference.item(), 0)


if __name__ == "__main__":
    unittest.main()
