"""Pruebas CPU de las métricas del evaluador focal (T-11):

- equivalencia numérica con ``cal_checkpoint_eval.py`` (q-ctrl, W0-S-AR oracle_u, present_q en modo heredado
  con el mismo generador, W1-L) sobre un subconjunto pequeño;
- anti-fuga: ventanas fuera de la partida o más allá de h_max lanzan ``LeakError``; el relleno del directo es
  causal; la tabla recalculada sobre las anclas coincide con ``predictability_reliability.score_arrays``;
- el punto de registro admite una métrica nueva sin tocar el evaluador.

python -X utf8 -m unittest pilot/e1/tests/test_focal_metrics.py -v
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import torch  # noqa: E402

import data as DT  # noqa: E402
import train as TR  # noqa: E402
import cal_checkpoint_eval as CE  # noqa: E402
import predictability_e1 as P  # noqa: E402
import predictability_reliability as PR  # noqa: E402
import focal_common as FC  # noqa: E402
import focal_metrics as FM  # noqa: E402
import focal_plan as FP  # noqa: E402
import focal_eval as FE  # noqa: E402
import focal_aggregate as FA  # noqa: E402
from test_e1 import synth_vocab  # noqa: E402
from test_focal_eval import (TINY, FocalFixture, freeze_code_fingerprint, make_cache,  # noqa: E402
                             synth_spec)


def tiny_model(arm, V, seed):
    args = TR.parse_args(["--arm", arm] + TINY)
    torch.manual_seed(seed)
    stats = (torch.zeros(12), torch.ones(12), torch.ones(12), torch.ones(len(args.offsets), 12))
    m = TR.build_model(args, V, *stats).eval()
    if hasattr(m, "copy_bits"):
        m.vocab = V
    return m


class SyntheticBlock(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        freeze_code_fingerprint()
        cls.tmp = tempfile.mkdtemp(prefix="focal_metrics_")
        cls.cache = make_cache(cls.tmp, n_val=2, n_train=8, n=300, noise=0.01)
        with open(os.path.join(cls.cache, "index.json"), encoding="utf-8") as fh:
            cls.index = json.load(fh)
        cls.arrs = {f: np.load(os.path.join(cls.cache, f + ".npy"), mmap_mode="r") for f in DT.C.ALL_FIELDS}
        cls.val = [g for g in cls.index["games"] if g["split"] == "val"]
        cls.blk = DT.Block(cls.arrs, cls.val, device="cpu", keep_view=True)
        cls.V = DT.Vocab(synth_vocab())
        # Anclas con la regla heredada (h <= 13), comunes a ambos evaluadores.
        cls.anchors = {g["sha1"]: FC.select_anchors(g["sha1"], g["n"], 12, FC.LEGACY_ANCHOR_SALT, 16, 13)
                       for g in cls.val}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def ctx(self, gi, models, params, batch=512, h_max=13, f=None, seed=0):
        g = self.blk.games[gi]
        return FM.UnitContext(game=g, gi=gi, blk=self.blk, f=self.anchors[g["sha1"]] if f is None else f,
                              models=models, V=self.V, device="cpu", params=params, batch=batch, hist=16,
                              h_max=h_max, seed=seed)


class TestEquivalenceWithExploratory(SyntheticBlock):
    """El evaluador focal reproduce las cifras por partida de cal_checkpoint_eval con las mismas anclas."""

    def _cmp(self, legacy_rows, focal_rows_by_game, metric_map, rtol=2e-6):
        for r in legacy_rows:
            gi = [g["sha1"] for g in self.val].index(r["game"])
            mine = focal_rows_by_game[gi]
            key = metric_map(r)
            m = (mine["h"] == r["h"]) & key(mine)
            self.assertEqual(int(m.sum()), r["n"], r)
            if r["n"] == 0:
                continue
            col = "nll_total" if r["metric"] == "controller_nll" else ("nll" if r["metric"] == "action_nll" else None)
            if col:
                np.testing.assert_allclose(np.mean(mine[col][m].astype(np.float64)), r["value"], rtol=rtol)
            else:
                self.assertAlmostEqual(1 - mine["correct"][m].mean(), r["value"], places=12)

    def test_q_ctrl(self):
        q = tiny_model("q", self.V, 1)
        legacy = CE.eval_q_checkpoint(q, self.blk, self.V, self.anchors, "prereg_base", "r", "cpu", batch=512)
        mine = [FM.q_ctrl(self.ctx(i, dict(model=q), dict(horizons=[7, 13]))) for i in range(2)]
        self._cmp(legacy, mine, lambda r: (lambda rows: np.ones(len(rows["h"]), bool)))

    def test_w0s_oracle(self):
        w0 = tiny_model("w0s", self.V, 2)
        legacy = CE.eval_w0_checkpoint(w0, self.blk, self.V, self.anchors, "prereg_base", "r", "cpu", batch=512)
        mine = [FM.w0s_ar(self.ctx(i, dict(model=w0), dict(horizons=[4, 8]))) for i in range(2)]
        self._cmp(legacy, mine, lambda r: (lambda rows: rows["event"] == 1))

    def test_w1l_oracle(self):
        w1 = tiny_model("w1l", self.V, 3)
        legacy = CE.eval_w1_checkpoint(w1, self.blk, self.V, self.anchors, "prereg_base", "r", "cpu", batch=512)
        mine = [FM.w1l(self.ctx(i, dict(model=w1), dict(horizons=[4, 8]))) for i in range(2)]
        self._cmp(legacy, mine, lambda r: (lambda rows: rows["event"] == 1))

    def test_present_q_legacy_stream_is_exact(self):
        w0, q = tiny_model("w0s", self.V, 4), tiny_model("q", self.V, 5)
        legacy = CE.eval_w0_present_q(w0, q, self.blk, self.V, self.anchors, "prereg_base", "r", "cpu",
                                      batch=4, K=2, rng_seed=20261121)
        params = dict(horizons=[4, 8], K=2, rng_mode="legacy_stream", rng_seed=20261121)
        rows = FM.METRICS["w0s_present_q"].plan_fn([self.ctx(i, dict(model=w0, q=q), params, batch=4)
                                                   for i in range(2)])
        mine = [{k: v[rows["gi"] == i] for k, v in rows.items()} for i in range(2)]
        self._cmp(legacy, mine, lambda r: (lambda rr: rr["event"] == 1))

    def test_present_q_per_unit_is_order_free(self):
        w0, q = tiny_model("w0s", self.V, 4), tiny_model("q", self.V, 5)
        params = dict(horizons=[4], K=2, rng_mode="per_unit")
        a0 = FM.w0s_present_q(self.ctx(0, dict(model=w0, q=q), params, batch=4, seed=11))
        FM.w0s_present_q(self.ctx(1, dict(model=w0, q=q), params, batch=4, seed=12))      # otra unidad antes
        b0 = FM.w0s_present_q(self.ctx(0, dict(model=w0, q=q), params, batch=4, seed=11))
        for k in a0:
            self.assertTrue(np.array_equal(a0[k], b0[k]), k)
        c0 = FM.w0s_present_q(self.ctx(0, dict(model=w0, q=q), params, batch=4, seed=99))
        self.assertTrue(any(not np.array_equal(a0[k], c0[k]) for k in ("nll",)))

    def test_reducers_feed_legacy_paired_summary(self):
        """La ruta registros -> legacy_rows -> CE.paired_summary/aggregate_paired cuadra con el cálculo directo."""
        qb, qa = tiny_model("q", self.V, 1), tiny_model("q", self.V, 7)
        rows = {}
        for name, m in (("qb", qb), ("qa", qa)):
            parts = [FM.q_ctrl(self.ctx(i, dict(model=m), dict(horizons=[7, 13]))) for i in range(2)]
            for i, p in enumerate(parts):
                p["gi"] = np.full(len(p["f"]), i, np.int32)
            rows[name] = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        plan = dict(games=[dict(sha1=g["sha1"], half=FC.val_half(g["sha1"])) for g in self.val],
                    evaluations=[dict(id="qb", metric="q_ctrl", params={}, labels=dict(
                        run="b", architecture="prereg_base", family="q", variant="I_full")),
                                 dict(id="qa", metric="q_ctrl", params={}, labels=dict(
                                     run="a", architecture="prereg16_items", family="q", variant="I_full"))],
                    aggregate=dict(thresholds=list(FC.TAU_GRID)))
        recs = FA.records(plan, rows)
        lrows = FA.legacy_rows(plan, recs)
        got = CE.aggregate_paired(CE.paired_summary(lrows), bootstrap=100, seed=1)[0]
        legacy = (CE.eval_q_checkpoint(qb, self.blk, self.V, self.anchors, "prereg_base", "b", "cpu")
                  + CE.eval_q_checkpoint(qa, self.blk, self.V, self.anchors, "prereg16_items", "a", "cpu"))
        ref = CE.aggregate_paired(CE.paired_summary(legacy), bootstrap=100, seed=1)[0]
        for k in ("delta_mean", "ci95_low", "ci95_high"):
            self.assertAlmostEqual(got[k], ref[k], places=5)


class TestLeakGuards(SyntheticBlock):
    def test_windows_outside_game_or_hmax_raise(self):
        g = self.blk.games[0]
        ctx = self.ctx(0, {}, {}, h_max=13)
        with self.assertRaises(FM.LeakError):
            ctx.rows(np.array([15]), 1, 15)                 # h = 14 > h_max
        with self.assertRaises(FM.LeakError):
            ctx.rows(np.array([10]), -15, 1)                # historia antes del inicio
        with self.assertRaises(FM.LeakError):
            ctx.row(np.array([g["n"] - 5]), 6)              # fuera de la partida (entraría en la siguiente)
        with self.assertRaises(FM.LeakError):
            ctx.rows(np.array([20]), -16, 1)                # más historia que la del plan
        q = tiny_model("q", self.V, 1)
        with self.assertRaises(FM.LeakError):
            FM.q_ctrl(self.ctx(0, dict(model=q), dict(horizons=[19]), h_max=13))

    def test_q_output_ignores_future_rows(self):
        """Perturbar las filas posteriores a f no cambia la salida de q (el objetivo sí se lee en f+h)."""
        q = tiny_model("q", self.V, 1)
        g = self.blk.games[0]
        f = np.array([20, 60, 100], np.int64)                # separadas > 19 frames: ninguna historia se toca
        ctx = self.ctx(0, dict(model=q), dict(horizons=[7]), f=f)
        win = DT.persp(ctx.rows(f, -15, 1), torch.zeros(len(f), dtype=torch.long))
        with torch.no_grad():
            base = q(win, ctx.stage(f), False)[0]
        R2 = self.blk.R.clone()
        for fi in f:
            R2[g["lstart"] + fi + 1:g["lstart"] + fi + 20] += 7.0
        blk2 = DT.Block.__new__(DT.Block)
        blk2.__dict__.update(self.blk.__dict__, R=R2)
        ctx2 = FM.UnitContext(**{**ctx.__dict__, "blk": blk2})
        win2 = DT.persp(ctx2.rows(f, -15, 1), torch.zeros(len(f), dtype=torch.long))
        with torch.no_grad():
            self.assertTrue(torch.equal(base, q(win2, ctx2.stage(f), False)[0]))
        self.assertFalse(torch.equal(ctx.row(f, 7), ctx2.row(f, 7)))    # la perturbación sí existe

    def test_direct_padding_is_causal(self):
        d = tiny_model("w0s_direct", self.V, 6)
        self.assertEqual(d.h_max, 32)
        g = self.blk.games[0]
        f = np.array([20, 40, 60], np.int64)
        idx = torch.as_tensor(g["lstart"] + f)
        win0 = DT.gather(self.blk.R, idx, -15, 1)
        fut = DT.gather(self.blk.R, idx, 1, 33)[..., 18:32]
        u_full = torch.cat([fut, torch.ones_like(fut[..., :1])], -1)
        with torch.no_grad():
            full = d(win0, u_full, self.blk.stage[idx], False)[0]
        rows = FM.w0s_direct(self.ctx(0, dict(model=d), dict(horizons=[4, 8, 18, 19]), f=f, h_max=19))
        for h in (4, 8, 18, 19):
            j = d.offsets.index(h)
            for port in (0, 1):
                m = (rows["h"] == h) & (rows["port"] == port)
                ref = torch.nn.functional.cross_entropy(
                    full[:, j, port].float(),
                    self.V.act(self.blk.R[idx + h][:, port, 12]).clamp(max=d.heads.n_act - 1), reduction="none")
                np.testing.assert_allclose(rows["nll"][m], ref.numpy(), rtol=1e-5, atol=1e-6)


class TestTableSameAnchors(SyntheticBlock):
    def test_table_rc_matches_reliability_counts(self):
        a2i, actions = P._action_map(self.cache)
        hs = (7, 13)
        tables = {"action_to_i": a2i}
        for h in hs:
            for port in (0, 1):
                tables[(h, port)] = P.fit_port(self.arrs, self.index["games"], port, h, a2i, len(actions))
        for gi, g in enumerate(self.val):
            f = FC.select_anchors(g["sha1"], g["n"], 64, h_max=19)
            ctx = self.ctx(gi, {}, dict(horizons=list(hs)), f=f, h_max=19)
            ctx.tables = tables
            rows = FM.table_rc(ctx)
            rows["gi"] = np.full(len(rows["f"]), gi, np.int32)
            recs = FM.reduce_rc(rows, dict(thresholds=PR.DEFAULT_THRESHOLDS))
            for h in hs:
                tot = np.zeros((len(PR.DEFAULT_THRESHOLDS), 3), np.int64)
                for port in (0, 1):
                    ctxc, _, truth = P._game_arrays(self.arrs, g, port, h, a2i)
                    s = int(g["start"])
                    ref = PR.score_arrays(tables[(h, port)], ctxc[f], truth[f],
                                          self.arrs["airborne"][s:s + g["n"], port][f],
                                          self.arrs["hitlag_left"][s:s + g["n"], port][f],
                                          self.arrs["hitstun_left"][s:s + g["n"], port][f], PR.DEFAULT_THRESHOLDS)
                    tot += ref["thresholds"]
                got = np.array([[r["correct"], r["selected"], r["denominator"]] for r in recs if r["h"] == h])
                self.assertTrue(np.array_equal(got, tot), (h, got, tot))
            self.assertGreater(rows["committed"].sum(), 0)


class TestPluginRegistration(FocalFixture):
    def test_new_metric_and_reducer_plug_in(self):
        name = "test_dummy_q_act"
        if name not in FM.METRICS:
            @FM.register(name, version="0", roles=("model",), reducers=("rc", "action"),
                         lookahead=lambda p: max(p["horizons"]))
            def dummy(ctx):
                """Métrica de juguete con la forma de q-act: confianza y acierto por ancla, puerto y h."""
                out = {k: [] for k in ("f", "port", "h", "conf", "correct", "eligible", "nll", "event")}
                for port in (0, 1):
                    for h in ctx.params["horizons"]:
                        tgt = ctx.row(ctx.f, h)[:, port, 12].numpy()
                        out["f"].append(ctx.f)
                        out["port"].append(np.full(len(ctx.f), port, np.int8))
                        out["h"].append(np.full(len(ctx.f), h, np.int16))
                        out["conf"].append(np.full(len(ctx.f), 0.97))
                        out["correct"].append((tgt % 2 == 0).astype(np.uint8))
                        out["eligible"].append(np.ones(len(ctx.f), np.uint8))
                        out["nll"].append(np.full(len(ctx.f), 0.5, np.float32))
                        out["event"].append(ctx.event(ctx.f, port, h).astype(np.uint8))
                return {k: np.concatenate(v) for k, v in out.items()}
        spec = synth_spec(self.cache, self.ck)
        spec["evaluations"] = [dict(id="dummy", metric=name, roles=dict(model="q"), anchor_set="a16",
                                    params=dict(horizons=[7, 13]))]
        root, sha = self.new_plan("plugin", spec)
        self.assertEqual(FE.run(root, sha), FE.EXIT_OK)
        FA.aggregate(root, sha)
        with open(os.path.join(root, "aggregate", "summary.json"), encoding="utf-8") as fh:
            summ = json.load(fh)
        rc = [s for s in summ["summaries"] if s["eval_id"] == "dummy" and s["kind"] == "rc" and s["set"] == "all"]
        self.assertEqual({s["h"] for s in rc}, {7, 13})
        cell = rc[0]["by_threshold"][repr(0.95)]
        self.assertEqual(cell["point"]["coverage"], 1.0)
        self.assertEqual(rc[0]["by_threshold"][repr(0.99)]["counts"]["selected"], 0)


if __name__ == "__main__":
    unittest.main()
