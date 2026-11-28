"""Pruebas CPU de la integración q_route con el evaluador focal (T10/T11)."""
from __future__ import annotations

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402

import data as DT  # noqa: E402
import models as MD  # noqa: E402
import focal_aggregate as FA  # noqa: E402
import focal_metrics as FM  # noqa: E402
from test_focal_metrics import SyntheticBlock  # noqa: E402
from test_q_route import route_model  # noqa: E402


def direct_model(V, seed=7):
    torch.manual_seed(seed)
    enc = MD.BlockEncoder(MD.Feat(V.n_act, V.a_lut, torch.zeros(12), torch.ones(12), emb=8),
                          k=4, d=32, D=16, kind="prereg", depth=1, proj_hidden=32)
    return MD.W0SDirect(enc, V.n_act, torch.ones(3, 12), [7, 13, 19], hist=16, hid=32, du=16,
                        n_bins=11).eval()


class TestQRouteMetrics(SyntheticBlock):
    def test_q_act_focal_rows_are_model_probabilities(self):
        q = route_model(self.V, seed=3)
        calls = 0
        original = q.forward_route

        def counted(*args, **kwargs):
            nonlocal calls
            calls += 1
            return original(*args, **kwargs)

        q.forward_route = counted
        f = np.array([30, 70], np.int64)
        rows = FM.METRICS["q_act_rc"].fn(self.ctx(
            0, dict(model=q), dict(horizons=[7, 13], regime="I_full"), f=f, h_max=19))
        self.assertEqual(calls, 2)  # una pasada por puerto/chunk, no una por horizonte
        m = (rows["port"] == 0) & (rows["h"] == 7)
        sp = torch.ones(len(f), dtype=torch.long)  # puerto 0 es rival => perspectiva propia 1
        win = DT.persp(self.ctx(0, {}, {}, f=f, h_max=19).rows(f, -15, 1), sp)
        probs = q.action_probs(win, self.ctx(0, {}, {}, f=f, h_max=19).stage(f), "I_full", 7)
        y = DT.q_act_target(DT.persp(self.ctx(0, {}, {}, f=f, h_max=19).row(f, 7), sp), self.V, 1)
        np.testing.assert_allclose(rows["conf"][m], probs.max(-1).values.detach().numpy(), rtol=1e-6)
        np.testing.assert_allclose(rows["nll"][m], Fn.nll_loss(probs.log(), y, reduction="none").detach().numpy(),
                                   rtol=1e-6)
        self.assertEqual(rows["eligible"][m].tolist(), [1, 1])  # OTHER es una clase, no se excluye

    def test_q_seq_chain_reports_cumulative_and_per_step_nll(self):
        q = route_model(self.V, seed=4)
        f = np.array([35, 75], np.int64)
        ctx = self.ctx(0, dict(model=q), dict(horizons=[7, 13], regime="I_full"), f=f, h_max=19)
        rows = FM.METRICS["q_seq_chain"].fn(ctx)
        m = (rows["port"] == 1) & (rows["h"] == 7)
        sp = torch.zeros(len(f), dtype=torch.long)
        seq = DT.persp(ctx.rows(f, -15, 14), sp)
        step = q.chain_logprob(seq[:, :16], ctx.stage(f), "I_full",
                               seq[:, 16:, 1, 18:32])[:, :7].detach().numpy()
        np.testing.assert_allclose(rows["chain_nll"][m], step.sum(1), rtol=1e-5)
        np.testing.assert_allclose(rows["chain_step_nll"][m], step.mean(1), rtol=1e-5)

    def test_direct_qseqK_uses_probability_mixture_for_rival(self):
        direct = direct_model(self.V)

        class ZeroQ(torch.nn.Module):
            seq_h = 19

            def sample_chains(self, win, stage, regime, D, K, gen):
                return torch.zeros(len(win) * K, D + 1, 14, device=win.device)

        q = ZeroQ()
        f = np.array([40, 80], np.int64)
        ctx = self.ctx(0, dict(model=direct, q=q), dict(horizons=[7], regime="I_full", K=2),
                       batch=8, f=f, h_max=19, seed=91)
        rows = FM.METRICS["direct_qseqK"].fn(ctx)
        self.assertEqual(len(rows["f"]), len(f) * 2)  # una predicción del rival por perspectiva/puerto
        m = rows["port"] == 0
        sp = torch.ones(len(f), dtype=torch.long)
        win = DT.persp(ctx.rows(f, -15, 1), sp)
        fut = DT.persp(ctx.rows(f, 1, 8)[..., 18:32], sp)
        oracle = torch.cat([fut, torch.ones_like(fut[..., :1])], -1)
        u = oracle.repeat_interleave(2, 0)
        u[..., 1, :14] = 0
        u[..., 1, 14] = 1
        u = torch.cat([u, torch.zeros(len(u), direct.h_max - 7, 2, 15)], 1)
        logits = direct(win.repeat_interleave(2, 0), u, ctx.stage(f).repeat_interleave(2), False)[0][:, 0]
        mix = Fn.softmax(logits.float(), -1).reshape(len(f), 2, 2, -1).mean(1)
        p = mix[:, 1]  # ranura rival en la perspectiva
        np.testing.assert_allclose(rows["conf"][m], p.max(-1).values.detach().numpy(), rtol=1e-6)


class TestQRouteRiskAnalysis(unittest.TestCase):
    def test_analysis_calibrates_on_A_and_estimates_on_B(self):
        # Dos partidas por mitad, diez anclas/puerto. La tabla cubre 5 con un fallo; el modelo cubre 7 al tau 0.8
        # con un fallo. El valor literal esperado en B es Δcov=0.2 y Δrisk=1/7-1/5.
        games, model, table = [], [], []
        from test_q_route import val_shas
        shas = val_shas(2, "A") + val_shas(2, "B")
        for gi, sha in enumerate(shas):
            games.append(dict(sha1=sha, half="A" if gi < 2 else "B"))
            for port in (0, 1):
                f = np.arange(10)
                model.append(dict(gi=np.full(10, gi), f=f, port=np.full(10, port), h=np.full(10, 7),
                                  conf=np.r_[np.full(7, .85), np.full(3, .79)],
                                  correct=np.r_[False, np.ones(6, bool), np.zeros(3, bool)],
                                  eligible=np.ones(10, np.uint8)))
                table.append(dict(gi=np.full(10, gi), f=f, port=np.full(10, port), h=np.full(10, 7),
                                  conf=np.r_[np.full(5, .97), np.full(5, .6)],
                                  correct=np.r_[False, np.ones(4, bool), np.zeros(5, bool)],
                                  valid=np.ones(10, np.uint8), committed=np.r_[np.ones(5), np.zeros(5)],
                                  backoff_correct=np.r_[False, np.ones(6, bool), np.zeros(3, bool)],
                                  eligible=np.ones(10, np.uint8)))
        cat = lambda xs: {k: np.concatenate([x[k] for x in xs]) for k in xs[0]}  # noqa: E731
        plan = dict(games=games, aggregate=dict(bootstrap_reps=100, bootstrap_seed=20261121,
                    q_route=[dict(id="q", model="qa", table="tab", horizons=[7])]),
                    evaluations=[])
        got = FA.q_route_analyses(plan, dict(qa=cat(model), tab=cat(table)))[0]
        self.assertEqual(got["ii_a"]["tau"], 0.8)
        self.assertAlmostEqual(got["ii_a"]["V_b"]["point"]["delta_coverage"], .2)
        self.assertAlmostEqual(got["ii_a"]["V_b"]["point"]["delta_risk"], 1 / 7 - 1 / 5)
        self.assertEqual(got["ece10_V_b"]["n_bins"], 10)


if __name__ == "__main__":
    unittest.main()
