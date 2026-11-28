"""Pruebas CPU de q_route (ruta_sota/02_MODELO_DEL_RIVAL_Q.md §11, T1–T13). Datos sintéticos; segundos.

python -X utf8 -m unittest discover -s pilot/e1/tests -p "test_q_route*.py" -v
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402

import e1common as E  # noqa: E402
import data as DT  # noqa: E402
import evaluate as EV  # noqa: E402
import models as MD  # noqa: E402
import predictability_e1 as PE  # noqa: E402
import q_codec as QC  # noqa: E402
import q_riskcov as RC  # noqa: E402
import train as TR  # noqa: E402

import common as C  # noqa: E402
import metrics as M  # noqa: E402

from test_e1 import sha_with_split, synth_rows, synth_vocab  # noqa: E402

PRE_ROUTE_COMMIT = "f6a5461"          # revisión anterior a q_route (código «actual» de T1)
ACT_H = [7, 13, 19]


def small_enc(V):
    return MD.BlockEncoder(MD.Feat(V.n_act, V.a_lut, torch.zeros(12), torch.ones(12), emb=8), k=4, d=32, D=16,
                           kind="prereg", depth=1, proj_hidden=32)


def route_model(V, seed=0, seq_h=19, act_h=ACT_H):
    torch.manual_seed(seed)
    m = MD.QModel(small_enc(V), V.n_st, V.n_cs, hist=16, hid=32, seq_h=seq_h, act_h=act_h, n_act=V.n_act, seq_du=16)
    m.vocab = V
    return m.eval()


def val_sha(half, start=0):
    i = start
    while True:
        s = hashlib.sha1(f"qroute{i}".encode()).hexdigest()
        if E.expected_split(s) == "val" and E.val_half(s) == half:
            return s, i
        i += 1


def val_shas(n, half):
    out, i = [], 0
    for _ in range(n):
        s, i = val_sha(half, i)
        out.append(s)
        i += 1
    return out


def git_show(rev, path):
    try:
        return subprocess.run(["git", "show", f"{rev}:{path}"], cwd=E.REPO, capture_output=True, check=True,
                              timeout=30).stdout.decode("utf-8")
    except Exception:  # noqa: BLE001
        return None


def synth_views(n_games=4, n=400, n_act=7, seed=0, structured=True):
    """Vistas por partida con los campos de la tabla mecánica; la acción sigue un ciclo casi determinista."""
    rng = np.random.default_rng(seed)
    views = []
    for _ in range(n_games):
        act = np.zeros((n, 2), np.uint16)
        for p in (0, 1):
            a = rng.integers(0, n_act, n)
            if structured:
                a[1:] = np.where(rng.random(n - 1) < 0.99, (np.arange(1, n) // 3) % n_act, a[1:])
            act[:, p] = a * 2 + 1                             # acciones crudas 1, 3, 5, …
        views.append(dict(action=act, action_frame=(np.arange(n)[:, None] % 3 + np.zeros((n, 2))).astype(np.float32),
                          airborne=(rng.random((n, 2)) < 0.05).astype(np.uint8),
                          hitlag_left=(rng.random((n, 2)) < 0.03).astype(np.float32),
                          hitstun_left=(rng.random((n, 2)) < 0.03).astype(np.float32)))
    return views, [int(2 * i + 1) for i in range(n_act)]


class Base(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.V = DT.Vocab(synth_vocab())
        self.R = synth_rows(n=240, seed=3)
        self.idx = torch.tensor([40, 60, 80, 100])
        self.stage = torch.zeros(4, dtype=torch.long)

    def win(self, R=None, idx=None):
        return DT.gather(self.R if R is None else R, self.idx if idx is None else idx, -15, 1)


# ---------------------------------------------------------------- T1
class T1Compat(Base):
    def test_disabled_route_equals_pre_route_code(self):
        """seq_h=0, act_h=(): mismas claves, parámetros y salidas que models.py anterior a q_route (misma semilla)."""
        src = git_show(PRE_ROUTE_COMMIT, "pilot/e1/models.py")
        if src is None:
            self.skipTest(f"git o la revisión {PRE_ROUTE_COMMIT} no disponibles")
        old = types.ModuleType("models_pre_route")
        old.__file__ = MD.__file__
        exec(compile(src, "models_pre_route.py", "exec"), old.__dict__)
        torch.manual_seed(5)
        a = old.QModel(old.BlockEncoder(old.Feat(self.V.n_act, self.V.a_lut, torch.zeros(12), torch.ones(12), emb=8),
                                        k=4, d=32, D=16, kind="prereg", depth=1, proj_hidden=32),
                       self.V.n_st, self.V.n_cs, hist=16, hid=32)
        torch.manual_seed(5)
        b = MD.QModel(small_enc(self.V), self.V.n_st, self.V.n_cs, hist=16, hid=32, seq_h=0, act_h=())
        self.assertFalse(b.route)
        self.assertEqual(list(a.state_dict()), list(b.state_dict()))
        self.assertEqual(MD.n_params(a), MD.n_params(b))
        for k, v in a.state_dict().items():
            self.assertTrue(torch.equal(v, b.state_dict()[k]), k)
        for m in (a, b):
            m.vocab = self.V
            m.eval()
        w = self.win()
        for hide in (False, True):
            for x, y in zip(a(w, self.stage, hide), b(w, self.stage, hide)):
                self.assertTrue(torch.equal(x, y))

    def test_forward_route_ctrl_identical_to_forward(self):
        m = route_model(self.V)
        r = m.forward_route(self.win(), self.stage, False)
        for x, y in zip(r["ctrl"], m(self.win(), self.stage, False)):
            self.assertTrue(torch.equal(x, y))
        self.assertEqual(r["act"].shape, (4, 3, self.V.n_act))

    def test_q_json_untouched_and_parses_without_route(self):
        path = os.path.join(E.HERE, "configs", "q.json")
        ref = git_show(PRE_ROUTE_COMMIT, "pilot/e1/configs/q.json")
        if ref is not None:
            with open(path, encoding="utf-8") as fh:
                self.assertEqual(json.load(fh), json.loads(ref))
        a = TR.parse_args(["--config", path, "--device", "cpu"])
        self.assertEqual((a.q_seq_h, a.q_act_h, a.val_subset), (0, [], "all"))
        self.assertFalse(TR.q_route_active(a))
        m = TR.build_model(a, self.V, torch.zeros(12), torch.ones(12), torch.ones(12), torch.ones(11, 12))
        self.assertFalse(m.route)
        self.assertFalse(any(k.startswith(("seq.", "act_head")) for k in m.state_dict()))

    def test_q_route_config_builds_heads(self):
        a = TR.parse_args(["--config", os.path.join(E.HERE, "configs", "q_route.json"), "--device", "cpu"])
        self.assertEqual((a.q_seq_h, a.q_act_h, a.q_seq_w, a.q_act_w, a.val_subset), (19, ACT_H, 1.0, 1.0, "A"))
        self.assertEqual(a.max_steps, 48828)
        m = TR.build_model(a, self.V, torch.zeros(12), torch.ones(12), torch.ones(12), torch.ones(11, 12))
        self.assertTrue(m.route and m.seq_h == 19 and m.act_h == ACT_H)
        with self.assertRaises(SystemExit):
            TR.parse_args(["--arm", "w0s", "--q-seq-h", "19", "--device", "cpu"])

    def test_stepper_q_loss_unchanged_without_route(self):
        """Rama q de Stepper con q.json: la pérdida es exactamente Σ_h CtrlHeads.loss (fórmula sellada)."""
        a = TR.parse_args(["--config", os.path.join(E.HERE, "configs", "q.json"), "--device", "cpu", "--batch", "4"])
        torch.manual_seed(0)
        m = MD.QModel(small_enc(self.V), self.V.n_st, self.V.n_cs, hist=16, hid=32)
        m.vocab = self.V
        st = TR.Stepper(a, m, FakeBlock(self.R), self.V)
        st.gen.manual_seed(3)
        loss, logs = st(np.array([40, 60, 80, 100]))
        st.gen.manual_seed(3)
        _, rows, _, stage = st.batch(np.array([40, 60, 80, 100]))
        hide = st.regime_mask(4, rows.device)
        outs = m(DT.hide_rival_rows(rows[:, :16], hide), stage, hide)
        ref = sum(MD.CtrlHeads.loss(outs, hi, *DT.q_targets(rows[:, 15 + h], self.V, 1))
                  for hi, h in enumerate(m.horizons))
        self.assertTrue(torch.equal(loss, ref))
        self.assertNotIn("l_seq", logs)


class FakeBlock:
    def __init__(self, R, games=None):
        self.R, self.stage = R, torch.zeros(len(R), dtype=torch.long)
        self.games = games or [dict(sha1="x", split="train", lstart=0, n=len(R))]

    def train_anchors(self, hist, h_after):
        return np.concatenate([g["lstart"] + np.arange(hist - 1, g["n"] - h_after) for g in self.games])


# ---------------------------------------------------------------- T2
class T2Causality(Base):
    def test_seq_step_k_ignores_later_chain(self):
        m = route_model(self.V)
        w = self.win()
        c = m.forward_route(w, self.stage, False)["c"]
        u0, vis0 = m.rival_u0(w, False)
        u = self.R[self.idx[:, None] + torch.arange(1, 20)][:, :, 1, E.CTRL0:E.CTRL0 + 14]
        base_l = m.seq.logits(c, u, u0, vis0)
        base_n = m.seq.nll(c, u, u0, vis0, self.V)
        for k in (0, 5, 18):
            u2 = u.clone()
            u2[:, k:, :8] = 1 - u2[:, k:, :8]
            u2[:, k:, 8:12] = -u2[:, k:, 8:12] + 10
            l2 = m.seq.logits(c, u2, u0, vis0)
            n2 = m.seq.nll(c, u2, u0, vis0, self.V)
            for a, b in zip(base_l, l2):
                self.assertTrue(torch.allclose(a[:, :k + 1], b[:, :k + 1], atol=0, rtol=0), k)  # logits <= k: igual
                if k + 1 < 19:
                    self.assertFalse(torch.allclose(a[:, k + 1:], b[:, k + 1:]))
            self.assertTrue(torch.equal(base_n[:, :k], n2[:, :k]))                       # NLL < k: igual

    def test_no_output_depends_on_rows_after_f(self):
        m = route_model(self.V)
        R2 = self.R.clone()
        R2[41:] = synth_rows(n=240, seed=9)[41:]
        idx = torch.tensor([40] * 4)
        w1, w2 = self.win(idx=idx), self.win(R2, idx)
        self.assertTrue(torch.equal(w1, w2))
        r1, r2 = m.forward_route(w1, self.stage, False), m.forward_route(w2, self.stage, False)
        self.assertTrue(torch.equal(r1["act"], r2["act"]) and torch.equal(r1["c"], r2["c"]))
        g1, g2 = torch.Generator().manual_seed(1), torch.Generator().manual_seed(1)
        self.assertTrue(torch.equal(m.sample_chains(w1, self.stage, "I_full", 6, 3, g1),
                                    m.sample_chains(w2, self.stage, "I_full", 6, 3, g2)))

    def test_seq_first_input_is_u_f_not_future(self):
        """El paso 1 de q-seq solo ve u^riv_f: sus logits no cambian con ninguna cadena futura."""
        m = route_model(self.V)
        w = self.win()
        c = m.forward_route(w, self.stage, False)["c"]
        u0, vis0 = m.rival_u0(w, False)
        self.assertTrue(torch.equal(u0, w[:, -1, 1, E.CTRL0:E.CTRL0 + 14]))
        u = torch.zeros(4, 19, 14)
        u2 = torch.randn(4, 19, 14) * 40
        for a, b in zip(m.seq.logits(c, u, u0, vis0), m.seq.logits(c, u2, u0, vis0)):
            self.assertTrue(torch.equal(a[:, 0], b[:, 0]))

    def test_stepper_route_uses_only_history_as_input(self):
        """En entrenamiento, perturbar filas > f solo cambia los objetivos, no c_f ni los logits de q-act."""
        a = TR.parse_args(["--config", os.path.join(E.HERE, "configs", "q_route.json"), "--device", "cpu",
                           "--batch", "4"])
        m = route_model(self.V)
        R2 = self.R.clone()
        R2[101:] = synth_rows(n=240, seed=11)[101:]
        outs = []
        for R in (self.R, R2):
            st = TR.Stepper(a, m, FakeBlock(R), self.V)
            st.gen.manual_seed(4)
            _, rows, _, stage = st.batch(np.array([100] * 4))
            hide = st.regime_mask(4, rows.device)
            outs.append(m.forward_route(DT.hide_rival_rows(rows[:, :16], hide), stage, hide))
        self.assertTrue(torch.equal(outs[0]["c"], outs[1]["c"]) and torch.equal(outs[0]["act"], outs[1]["act"]))


# ---------------------------------------------------------------- T3
class T3IHuman(Base):
    def _alter(self, w, rows):
        w2 = w.clone()
        w2[:, rows, 1, E.CTRL0:E.CTRL0 + 8] = 1 - w2[:, rows, 1, E.CTRL0:E.CTRL0 + 8]
        w2[:, rows, 1, E.CTRL0 + 8:E.CTRL0 + 12] = 70
        w2[:, rows, 1, E.CTRL0 + 12:E.CTRL0 + 14] = 100
        return w2

    def _outs(self, m, w, regime):
        g = torch.Generator().manual_seed(7)
        r = m.forward_route(MD.hide_rival_ctrl_rows(w, MD.regime_hide(regime)), self.stage, MD.regime_hide(regime))
        u = torch.zeros(4, 19, 14)
        return [*r["ctrl"], r["act"], m.chain_logprob(w, self.stage, regime, u),
                m.action_probs(w, self.stage, regime, 7), m.sample_chains(w, self.stage, regime, 12, 2, g)]

    def test_hidden_rival_ctrl_is_invisible(self):
        m = route_model(self.V)
        with torch.no_grad():
            m.copy_bits.fill_(1.0)
            m.copy_st.fill_(1.0)
            m.copy_cs.fill_(1.0)
        w = self.win()
        w2 = self._alter(w, slice(0, 16))
        for a, b in zip(self._outs(m, w, "I_human"), self._outs(m, w2, "I_human")):
            self.assertTrue(torch.equal(a, b))
        changed = [not torch.equal(a, b) for a, b in zip(self._outs(m, w, "I_full"),
                                                        self._outs(m, self._alter(w, slice(12, 16)), "I_full"))]
        self.assertTrue(all(changed[:6]), changed)       # q-ctrl (3), q-act, q-seq y action_probs


# ---------------------------------------------------------------- T4
class T4ChainNLL(Base):
    def test_nll_equals_manual_loop(self):
        m = route_model(self.V)
        w = self.win()
        c = m.forward_route(w, self.stage, False)["c"]
        u0, vis0 = m.rival_u0(w, False)
        u = self.R[self.idx[:, None] + torch.arange(1, 20)][:, :, 1, E.CTRL0:E.CTRL0 + 14]
        got = m.seq.nll(c, u, u0, vis0, self.V)
        h = m.seq.h0(c)[None]
        prev, vis = u0, vis0
        for k in range(19):
            o, h = m.seq.gru(m.seq.inp(m.seq.step_input(prev, vis, k == 0))[:, None], h)
            b, s, cs = torch.split(m.seq.out(o[:, 0]), m.seq.sizes, -1)
            ref = (Fn.binary_cross_entropy_with_logits(b, u[:, k, :8], reduction="none").sum(-1)
                   + Fn.cross_entropy(s, self.V.stick(u[:, k, 8], u[:, k, 9]), reduction="none")
                   + Fn.cross_entropy(cs, self.V.cstick(u[:, k, 10], u[:, k, 11]), reduction="none"))
            self.assertTrue(torch.allclose(got[:, k], ref, atol=1e-6), k)
            prev, vis = u[:, k], torch.ones_like(vis)
        # la media sobre el lote coincide con el códec de CtrlHeads.loss
        outs = (b[:, None], s[:, None], cs[:, None])
        bits, st, cst = MD.ctrl_classes(u[:, -1], self.V)
        self.assertAlmostEqual(float(got[:, -1].mean().detach()), float(MD.CtrlHeads.loss(outs, 0, bits, st, cst).detach()),
                               places=5)


# ---------------------------------------------------------------- T5
class T5Sampling(Base):
    def test_shape_reproducibility_range(self):
        m = route_model(self.V)
        w = self.win()
        s1 = m.sample_chains(w, self.stage, "I_full", 6, 5, torch.Generator().manual_seed(20261121))
        s2 = m.sample_chains(w, self.stage, "I_full", 6, 5, torch.Generator().manual_seed(20261121))
        s3 = m.sample_chains(w, self.stage, "I_full", 6, 5, torch.Generator().manual_seed(1))
        self.assertEqual(s1.shape, (4 * 5, 7, 14))
        self.assertTrue(torch.equal(s1, s2))
        self.assertFalse(torch.equal(s1, s3))
        self.assertTrue(((s1[..., 8:12] >= -80) & (s1[..., 8:12] <= 80)).all())
        self.assertTrue(((s1[..., :8] == 0) | (s1[..., :8] == 1)).all())
        u0 = w[:, -1, 1, E.CTRL0:E.CTRL0 + 14].repeat_interleave(5, 0)
        self.assertTrue(torch.equal(s1[..., 12:14], u0[:, None, 12:14].expand(-1, 7, -1)))   # gatillos de u_f
        self.assertEqual(m.sample_chains(w, self.stage, "I_full", 18, 1, torch.Generator()).shape, (4, 19, 14))
        with self.assertRaises(AssertionError):
            m.sample_chains(w, self.stage, "I_full", 19, 1, torch.Generator())

    def test_other_keeps_previous_cell(self):
        m = route_model(self.V)
        with torch.no_grad():                      # fuerza OTHER (última clase) en stick y C-stick
            m.seq.out.bias[8 + self.V.n_st - 1] = 1e4
            m.seq.out.bias[8 + self.V.n_st + self.V.n_cs - 1] = 1e4
        w = self.win()
        s = m.sample_chains(w, self.stage, "I_full", 12, 3, torch.Generator().manual_seed(0))
        u0 = w[:, -1, 1, E.CTRL0:E.CTRL0 + 14].repeat_interleave(3, 0)
        self.assertTrue(torch.equal(s[..., 8:12], u0[:, None, 8:12].expand(-1, 13, -1)))
        sh = m.sample_chains(w, self.stage, "I_human", 12, 3, torch.Generator().manual_seed(0))
        self.assertTrue((sh[..., 8:14] == 0).all())                 # I_human: celda previa = ceros

    def test_sample_ctrl_matches_sample_q_draws(self):
        """Mismo orden de sorteos que evaluate.sample_q (q-ctrl h=1)."""
        m = route_model(self.V)
        w = self.win()
        outs = m(w, self.stage, False)
        a = EV.sample_q(m, w, self.stage, self.V, w[:, -1, 1, E.CTRL0:E.CTRL0 + 14], torch.Generator().manual_seed(3),
                        False)
        b = MD.sample_ctrl(outs[0][:, 0], outs[1][:, 0], outs[2][:, 0], w[:, -1, 1, E.CTRL0:E.CTRL0 + 14], self.V,
                           torch.Generator().manual_seed(3))
        self.assertTrue(torch.equal(a, b))


# ---------------------------------------------------------------- T6
class T6ActTarget(Base):
    def test_target_is_slot1_action_after_persp(self):
        R = self.R.clone()
        R[:, 0, E.I_ACT] = 3
        R[:, 1, E.I_ACT] = 17
        rows = DT.gather(R, torch.tensor([50, 50]), -15, 20)
        sp = torch.tensor([0, 1])
        pr = DT.persp(rows, sp)
        y = DT.q_act_target(pr[:, 15 + 7], self.V, 1)
        self.assertEqual(y.tolist(), [self.V.act(torch.tensor(17)).item(), self.V.act(torch.tensor(3)).item()])
        R[57, 1, E.I_ACT] = 999                    # fuera del vocabulario -> OTHER
        self.assertEqual(int(DT.q_act_target(DT.gather(R, torch.tensor([50]), -15, 20)[:, 22], self.V, 1)),
                         self.V.n_act - 1)

    def test_stepper_act_loss_uses_slot1_at_f_plus_h(self):
        a = TR.parse_args(["--config", os.path.join(E.HERE, "configs", "q_route.json"), "--device", "cpu",
                           "--batch", "4"])
        m = route_model(self.V)
        st = TR.Stepper(a, m, FakeBlock(self.R), self.V)
        self.assertEqual(st.after, 19)
        ix = np.array([40, 60, 80, 100])
        st.gen.manual_seed(2)
        loss, logs = st(ix)
        st.gen.manual_seed(2)
        _, rows, sp, stage = st.batch(ix)
        hide = st.regime_mask(4, rows.device)
        win = DT.hide_rival_rows(rows[:, :16], hide)
        r = m.forward_route(win, stage, hide)
        ref_act = sum(Fn.cross_entropy(r["act"][:, j], self.V.act(self.R[torch.as_tensor(ix) + h][
            torch.arange(4), 1 - sp, E.I_ACT]).clamp(max=self.V.n_act - 1)) for j, h in enumerate(ACT_H))
        self.assertTrue(torch.allclose(logs["l_act"], ref_act, atol=1e-6))
        u_true = self.R[torch.as_tensor(ix)[:, None] + torch.arange(1, 20)][torch.arange(4), :, 1 - sp][
            ..., E.CTRL0:E.CTRL0 + 14]
        u0, vis0 = m.rival_u0(win, hide)
        self.assertTrue(torch.allclose(logs["l_seq"], m.seq.nll(r["c"], u_true, u0, vis0, self.V).mean(), atol=1e-6))
        ctrl = sum(MD.CtrlHeads.loss(r["ctrl"], hi, *DT.q_targets(rows[:, 15 + h], self.V, 1))
                   for hi, h in enumerate(m.horizons))
        self.assertTrue(torch.allclose(loss, ctrl + logs["l_seq"] + logs["l_act"], atol=1e-5))


# ---------------------------------------------------------------- T8 / T9
class T8T9Table(unittest.TestCase):
    def setUp(self):
        self.views, self.actions = synth_views()
        N = sum(len(v["action"]) for v in self.views)
        self.arrays = {k: np.concatenate([v[k] for v in self.views]) for k in PE.FIELDS}
        s = 0
        self.games = []
        for v in self.views:
            self.games.append(dict(start=s, n=len(v["action"]), split="train"))
            s += len(v["action"])
        assert s == N
        self.a2i = np.full(1 << 16, -1, np.int32)
        self.a2i[self.actions] = np.arange(len(self.actions))
        self.table = EV.CommitTable(self.views, [1, 7], per_port=True, actions=self.actions)

    def test_per_port_reproduces_fit_port(self):
        for h in (1, 7):
            for p in (0, 1):
                ref = PE.fit_port(self.arrays, self.games, p, h, self.a2i, len(self.actions))
                t = self.table.tables[(h, p)]
                np.testing.assert_array_equal(np.sort(self.table.keys[(h, p)]), np.flatnonzero(ref["committed"]))
                self.assertGreater(len(self.table.keys[(h, p)]), 0)
                ctx = np.flatnonzero(ref["support"] > 0)
                lk = t.lookup(ctx)
                np.testing.assert_array_equal(lk["valid"], ref["valid"][ctx])
                v = ref["valid"][ctx]
                np.testing.assert_allclose(lk["conf"][v], ref["best_n"][ctx][v] / ref["support"][ctx][v])
                np.testing.assert_array_equal(lk["mode"][v], ref["mode"][ctx][v])
                np.testing.assert_array_equal(t.action_mode, ref["action_mode"])
                for view in self.views:
                    c, cur, _ = PE._game_arrays({k: view[k] for k in PE.FIELDS},
                                                dict(start=0, n=len(view["action"])), p, h, self.a2i)
                    pred, committed = PE.predict(ref, c, cur)
                    lk = t.lookup(c, cur)
                    np.testing.assert_array_equal(lk["backoff"], pred)
                    np.testing.assert_array_equal(lk["committed"], committed)

    def test_pooled_default_unchanged(self):
        pooled = EV.CommitTable(self.views, [7])
        self.assertFalse(pooled.per_port)
        self.assertIn(7, pooled.keys)

    def test_p_table_sums_to_one_and_matches_cond_nll(self):
        t = self.table.tables[(7, 1)]
        v = self.views[0]
        f = np.arange(15, 380)
        P = t.p_table_view(v, 1, f)
        self.assertEqual(P.shape, (len(f), len(self.actions) + 1))
        np.testing.assert_allclose(P.sum(1), 1.0, atol=1e-12)
        ctx, _ = t.context_at(v, 1, f)
        y = self.a2i[v["action"][f + 7, 1].astype(np.int64)]
        y = np.where(y >= 0, y, len(self.actions))
        # conteos por fuerza bruta en train
        pairs, tot = {}, {}
        for w in self.views:
            c, _, tr = PE._game_arrays({k: w[k] for k in PE.FIELDS}, dict(start=0, n=len(w["action"])), 1, 7,
                                       self.a2i)
            for ci, ti in zip(c, tr):
                if ci >= 0 and ti >= 0:
                    pairs[(ci, ti)] = pairs.get((ci, ti), 0) + 1
                    tot[ci] = tot.get(ci, 0) + 1
        ckt = np.array([pairs.get((ci, yi), 0) for ci, yi in zip(ctx, y)])
        ck = np.array([tot.get(ci, 0) for ci in ctx])
        ref = M.cond_nll(ckt, ck, t.p_marg[y], alpha=1.0)
        np.testing.assert_allclose(-np.log(P[np.arange(len(f)), y]), ref, rtol=1e-12)
        unseen = t.p_table(np.array([10 ** 9, -1]))
        np.testing.assert_allclose(unseen, np.stack([t.p_marg, t.p_marg]))


# ---------------------------------------------------------------- T10
class T10RiskCov(unittest.TestCase):
    def _records(self, games, half):
        """Por partida: 100 anclas. Tabla: 30 con conf 0,97 (1 fallo), 70 no comprometidas. q-act: 40 con conf 0,93
        (1 fallo), 30 con conf 0,80 (15 fallos), 30 con conf 0,55 (todas fallo)."""
        rows = []
        for s in games:
            tconf = np.r_[np.full(30, 0.97), np.full(70, 0.60)]
            tcor = np.r_[np.zeros(1, bool), np.ones(29, bool), np.r_[np.ones(35, bool), np.zeros(35, bool)]]
            conf = np.r_[np.full(40, 0.93), np.full(30, 0.80), np.full(30, 0.55)]
            cor = np.r_[np.zeros(1, bool), np.ones(39, bool), np.ones(15, bool), np.zeros(15, bool), np.zeros(30, bool)]
            rows.append(dict(sha1=np.array([s] * 100), h=np.full(100, 7), f=np.arange(100), conf=conf, correct=cor,
                             table_valid=np.ones(100, bool), table_conf=tconf, table_correct=tcor,
                             table_committed=tconf >= 0.95))
        return RC.concat(rows)

    def setUp(self):
        self.A, self.B = val_shas(4, "A"), val_shas(5, "B")
        self.rec = RC.concat([self._records(self.A, "A"), self._records(self.B, "B")])

    def test_grid(self):
        self.assertEqual(len(RC.TAU_GRID), 52)
        self.assertEqual((RC.TAU_GRID[0], RC.TAU_GRID[49], RC.TAU_GRID[-1]), (0.5, 0.99, 0.999))

    def test_known_risk_coverage_and_empty_cells(self):
        rc = RC.risk_coverage(self.rec["sha1"], self.rec["table_conf"], self.rec["table_correct"], (0.95, 0.999))
        self.assertAlmostEqual(rc[0]["coverage"], 0.30)
        self.assertAlmostEqual(rc[0]["risk"], 1 / 30)
        self.assertIsNone(rc[1]["risk"])
        self.assertEqual(rc[1]["coverage"], 0.0)

    def test_tau_calibrated_on_A_and_applied_on_B(self):
        out = RC.gate_ii_a(self.rec, 7, reps=200)
        self.assertEqual(out["status"], "ok")
        self.assertAlmostEqual(out["r_star"], 1 / 30)
        self.assertEqual(out["tau"], 0.81)            # menor τ que excluye el grupo 0,80 (riesgo 0,025 <= 1/30)
        p = out["V_b"]["point"]
        self.assertAlmostEqual(p["coverage_model"], 0.40)
        self.assertAlmostEqual(p["delta_coverage"], 0.10)
        self.assertAlmostEqual(p["delta_risk"], 1 / 40 - 1 / 30)
        self.assertEqual(out["n_anchors_A"], 400)
        self.assertEqual(out["n_anchors_B"], 500)
        for x in out["V_b"]["ci95"]["delta_coverage"]:                       # sin varianza entre partidas
            self.assertAlmostEqual(x, 0.1)
        self.assertTrue(out["criteria"]["delta_cov_positive"] and out["criteria"]["risk_upper_within_margin"])
        sens = RC.gate_ii_a(self.rec, 7, reps=50, exclude_games_b=self.B[:2])
        self.assertEqual(sens["n_anchors_B"], 300)
        # V_b no influye en τ: alterar V_b no cambia el umbral
        rec2 = {k: v.copy() for k, v in self.rec.items()}
        rec2["conf"][np.isin(rec2["sha1"], self.B)] = 0.99
        self.assertEqual(RC.gate_ii_a(rec2, 7, reps=20)["tau"], 0.81)

    def test_unreachable_tau(self):
        rec = {k: v.copy() for k, v in self.rec.items()}
        rec["correct"][:] = False
        self.assertEqual(RC.gate_ii_a(rec, 7, reps=10)["status"], "tau_no_alcanzable_en_V_a")

    def test_bootstrap_reproducible(self):
        rng = np.random.default_rng(0)
        rec = {k: v.copy() for k, v in self.rec.items()}
        rec["correct"] = rng.random(len(rec["f"])) < 0.7
        a = RC.paired_delta(rec["sha1"], rec["conf"] > 0.9, rec["correct"], rec["table_conf"] > 0.95,
                            rec["table_correct"], reps=300)
        b = RC.paired_delta(rec["sha1"], rec["conf"] > 0.9, rec["correct"], rec["table_conf"] > 0.95,
                            rec["table_correct"], reps=300)
        c = RC.paired_delta(rec["sha1"], rec["conf"] > 0.9, rec["correct"], rec["table_conf"] > 0.95,
                            rec["table_correct"], reps=300, seed=1)
        self.assertEqual(a, b)
        self.assertEqual(a["seed"], 20261121)
        self.assertNotEqual(a["ci95"], c["ci95"])

    def test_ece_zero_when_calibrated_and_bias_corrected(self):
        conf = np.r_[np.full(4, 0.75), np.full(20, 0.95), np.full(5, 0.6)]
        cor = np.r_[np.r_[1, 1, 1, 0], np.r_[np.ones(19), 0], np.r_[1, 1, 1, 0, 0]].astype(bool)
        self.assertAlmostEqual(RC.ece(conf, cor), 0.0)
        self.assertAlmostEqual(RC.ece(conf, cor, 15), 0.0)
        s = np.array(sum(([g] * 29 for g in self.A), []))
        e = RC.ece_bootstrap(s, np.tile(conf, 4), np.tile(cor, 4), reps=100)
        self.assertAlmostEqual(e["ece"], 0.0)
        self.assertAlmostEqual(e["ece_bias_corrected"], 2 * e["ece"] - e["mean_bootstrap"])
        rng = np.random.default_rng(0)
        p = rng.random(200_000)
        self.assertLess(RC.ece_binary(p, rng.random(200_000) < p), 0.01)

    def test_aurc_brier_hybrid(self):
        self.assertAlmostEqual(RC.aurc(np.array([0.9, 0.8, 0.7]), np.array([1, 0, 1], bool)), (0 + 0.5 + 1 / 3) / 3)
        s = np.array([self.A[0]] * 3 + [self.A[1]] * 3)
        out = RC.aurc_bootstrap(s, np.array([0.9, 0.8, 0.7] * 2), np.array([1, 0, 1] * 2, bool), reps=50)
        self.assertAlmostEqual(out["aurc"], RC.aurc(np.array([0.9, 0.9, 0.8, 0.8, 0.7, 0.7]),
                                                    np.array([1, 1, 0, 0, 1, 1], bool)))
        P = np.array([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]])
        np.testing.assert_allclose(RC.brier(P, [0, 1]), [0.09 + 0.04 + 0.01, 0.01 + 0.81 + 0.64])
        H = RC.hybrid_gate(P, np.array([True, False]), P[::-1])
        np.testing.assert_array_equal(H, np.array([P[0], P[0]]))
        with self.assertRaises(ValueError):
            RC.hybrid_gate(P, np.array([True, False]), P[:, :2])

    def test_ii_b_picks_best_baseline(self):
        s = np.array([self.B[0]] * 10 + [self.B[1]] * 10)
        q = np.r_[np.ones(16, bool), np.zeros(4, bool)]
        out = RC.ii_b(s, q, dict(backoff=np.r_[np.ones(10, bool), np.zeros(10, bool)],
                                 cond=np.r_[np.ones(12, bool), np.zeros(8, bool)]), np.ones(20, bool), reps=50)
        self.assertEqual(out["best_baseline"], "cond")
        self.assertAlmostEqual(out["relative_reduction"], (0.4 - 0.2) / 0.4)


# ---------------------------------------------------------------- T11
class T11AntiTest(Base):
    def test_riskcov_rejects_test_train_and_opened(self):
        test_sha, train_sha = sha_with_split("test"), sha_with_split("train")
        a = val_shas(1, "A")[0]
        for bad in (test_sha, train_sha):
            with self.assertRaises(E.TestSplitAccess):
                RC.risk_coverage(np.array([a, bad]), np.array([0.9, 0.9]), np.array([True, True]))
        with tempfile.TemporaryDirectory() as tmp:
            opening = os.path.join(tmp, "independent_test_opening.json")
            open(opening, "w").close()
            with self.assertRaises(E.TestSplitAccess):
                RC.ece_bootstrap(np.array([a]), np.array([0.9]), np.array([True]), reps=5, opening_path=opening)
            with self.assertRaises(E.TestSplitAccess):
                RC.gate_ii_a(dict(sha1=np.array([a]), h=np.array([7]), conf=np.array([.9]),
                                  correct=np.array([True]), table_valid=np.array([True]),
                                  table_conf=np.array([.97]), table_correct=np.array([True])), 7,
                             opening_path=opening)

    def test_eval_q_rejects_test_games_and_opened(self):
        m = route_model(self.V)
        good = val_shas(1, "B")[0]
        for split, sha in (("test", sha_with_split("test")), ("val", sha_with_split("test"))):
            blk = FakeBlock(self.R, [dict(sha1=good, split="val", lstart=0, n=120, view=None),
                                     dict(sha1=sha, split=split, lstart=120, n=120, view=None)])
            with self.assertRaises(E.TestSplitAccess):
                EV.q_action_records(m, blk, self.V, "I_full", "cpu")
            with self.assertRaises(E.TestSplitAccess):
                EV.q_chain_records(m, blk, self.V, "I_full", "cpu")
        blk = FakeBlock(self.R, [dict(sha1=good, split="val", lstart=0, n=240, view=None)])
        with tempfile.TemporaryDirectory() as tmp:
            opening = os.path.join(tmp, "independent_test_opening.json")
            open(opening, "w").close()
            args = types.SimpleNamespace(regime="I_full", device="cpu", eval_batch=64)
            with self.assertRaises(E.TestSplitAccess):
                EV.eval_q_action(m, blk, self.V, None, args, "x", opening_path=opening)
            with self.assertRaises(E.TestSplitAccess):
                EV.eval_q_chain(m, blk, self.V, None, args, "x", opening_path=opening)
        with self.assertRaises(E.TestSplitAccess):
            E.val_half(sha_with_split("test"))

    def test_guards_still_present(self):
        with self.assertRaises(AssertionError):
            C.assert_no_test([dict(sha1="x", split="test")])
        with self.assertRaises(E.TestSplitAccess):
            E.assert_split_allowed([dict(sha1=sha_with_split("test"), split="test")])


# ---------------------------------------------------------------- T13
class T13Codec(unittest.TestCase):
    def test_every_raw_cell_maps_to_one_cstar_cell(self):
        x, y = np.meshgrid(np.arange(-80, 81), np.arange(-80, 81), indexing="ij")
        cells = QC.stick_cell(x.ravel(), y.ravel())
        self.assertTrue(((cells >= 0) & (cells < QC.N_STICK)).all())
        self.assertEqual(len(np.unique(cells)), QC.N_STICK)
        np.testing.assert_array_equal(cells, QC.stick_cell(x.ravel(), y.ravel()))
        self.assertEqual(int(QC.stick_cell(0, 0)), 8 * 17 + 8)
        self.assertEqual(int(QC.stick_cell(-80, 80)), 0 * 17 + 16)
        self.assertEqual(QC.cstick_class(np.array([0, 80, 0, -80, 0]), np.array([0, 0, 80, 0, -80])).tolist(),
                         [0, 1, 2, 3, 4])

    def test_projection_conserves_mass_and_is_deterministic(self):
        rng = np.random.default_rng(0)
        vocab = [int(DT.Vocab.code(torch.tensor(x), torch.tensor(y))) for x, y in
                 ((0, 0), (80, 0), (-80, 0), (10, 10), (0, 80))]
        P = rng.dirichlet(np.ones(6), 50)
        od = QC.other_distribution(np.array([30, 30, -50]), np.array([0, 5, 60]), "stick")
        for kind, odist in (("stick", od), ("stick", None), ("cstick", None)):
            Q = QC.project(P, vocab, kind, odist)
            np.testing.assert_allclose(Q.sum(1), 1.0, atol=1e-9)
            np.testing.assert_array_equal(Q, QC.project(P, vocab, kind, odist))
        one = np.zeros((1, 6))
        one[0, 3] = 1.0                                       # celda 1/80 (10, 10): una sola celda de C*
        Q = QC.project(one, vocab, "stick")
        self.assertEqual(int((Q > 0).sum()), 1)
        self.assertEqual(int(Q.argmax()), int(QC.stick_cell(10, 10)))


if __name__ == "__main__":
    unittest.main()
