"""Tests unitarios de E1 (CPU, datos sintéticos; no leen datos reales salvo que exista la caché de humo).

python -X utf8 -m unittest discover -s pilot/e1/tests -v
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import e1common as E  # noqa: E402
import data as DT  # noqa: E402
import evaluate as EV  # noqa: E402
import lewm_module as LW  # noqa: E402
import models as MD  # noqa: E402
import probes as PR  # noqa: E402

LEWM_SRC = os.path.join(E.REPO, "sources", "lucas-maes__le-wm", "module.py")


def sha_with_split(split, start=0):
    i = start
    while True:
        s = hashlib.sha1(str(i).encode()).hexdigest()
        if E.expected_split(s) == split:
            return s
        i += 1


def synth_vocab():
    return dict(actions=list(range(0, 40)), sticks=[DT.Vocab.code(torch.tensor(x), torch.tensor(0)).item()
                                                    for x in range(-80, 81, 10)],
                csticks=[DT.Vocab.code(torch.tensor(0), torch.tensor(0)).item()])


def synth_rows(n=200, seed=0):
    g = torch.Generator().manual_seed(seed)
    R = torch.zeros(n, 2, E.NC)
    R[..., :12] = torch.randn(n, 2, 12, generator=g)
    R[..., E.I_ACT] = torch.randint(0, 40, (n, 2), generator=g).float()
    R[..., E.I_FAC] = torch.where(torch.rand(n, 2, generator=g) < 0.5, -1.0, 1.0)
    R[..., E.I_JMP] = 2
    R[..., E.I_STK] = 4
    R[..., E.CTRL0:E.CTRL0 + 8] = (torch.rand(n, 2, 8, generator=g) < 0.2).float()
    R[..., E.CTRL0 + 8:E.CTRL0 + 12] = torch.randint(-8, 9, (n, 2, 4), generator=g).float() * 10
    return R


def small_models(V):
    feat = MD.Feat(V.n_act, V.a_lut, torch.zeros(12), torch.ones(12), emb=8)
    mk = lambda: MD.BlockEncoder(MD.Feat(V.n_act, V.a_lut, torch.zeros(12), torch.ones(12), emb=8),  # noqa: E731
                                 k=4, d=32, D=16, kind="prereg", depth=1, proj_hidden=32)
    offs = [1, 4, 8]
    return dict(
        w0s=MD.W0S(mk(), V.n_act, torch.ones(12), hist=16, hid=32, n_bins=11),
        direct=MD.W0SDirect(mk(), V.n_act, torch.ones(len(offs), 12), offs, hist=16, hid=32, du=16, n_bins=11),
        q=MD.QModel(mk(), V.n_st, V.n_cs, hist=16, hid=32),
        bc=MD.BCModel(mk(), V.n_st, V.n_cs, hist=16, hid=32),
        vhat=MD.VHat(mk(), hist=16, hid=32),
        w1l=MD.W1L(mk(), V.n_act, nb=4, depth=1, heads=2, dim_head=8, mlp_dim=32, proj_hidden=32, dec_hid=32,
                   sigreg_proj=64),
    ), feat


class TestShapes(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.V = DT.Vocab(synth_vocab())
        self.m, _ = small_models(self.V)
        for m in self.m.values():
            m.eval()
            if hasattr(m, "copy_bits"):
                m.vocab = self.V
        self.R = synth_rows()
        self.stage = torch.zeros(5, dtype=torch.long)
        self.win = DT.gather(self.R, torch.arange(20, 25), -15, 1)

    def test_shapes(self):
        B, V = 5, self.V
        u = MD.ctrl_raw_vis(self.R[21:26])
        parts = self.m["w0s"](self.win, u, self.stage)
        self.assertEqual(parts[0].shape, (B, 2, V.n_act))
        self.assertEqual(parts[-2].shape, (B, 2, 12, 11))
        self.assertEqual(parts[-1].shape, (B, 2, MD.N_EV))
        nxt = self.m["w0s"].heads.next_raw(self.win[:, -1], parts, self.R[21:26, :, E.CTRL0:E.CTRL0 + 14], V,
                                           torch.ones(12))
        self.assertEqual(nxt.shape, (B, 2, E.NC))
        us = MD.ctrl_raw_vis(DT.gather(self.R, torch.arange(20, 25), 1, 9))
        pd = self.m["direct"](self.win, us, self.stage)
        self.assertEqual(pd[0].shape, (B, 3, 2, V.n_act))
        qb, qs, qc = self.m["q"](self.win, self.stage)
        self.assertEqual((qb.shape, qs.shape, qc.shape), ((B, 4, 8), (B, 4, V.n_st), (B, 4, V.n_cs)))
        self.assertEqual(self.m["bc"](self.win, self.stage)[0].shape, (B, 1, 8))
        self.assertEqual(self.m["vhat"](self.win, self.stage).shape, (B,))
        w1 = self.m["w1l"]
        _, z = w1.enc(MD.to_blocks(self.win, 4), self.stage)
        self.assertEqual(z.shape, (B, 4, 16))
        tacts = MD.ctrl_raw_vis(DT.gather(self.R, torch.arange(20, 25), -11, 9)).reshape(B, 5, 4, 2, 15)
        self.assertEqual(w1.rollout(z, tacts, 2).shape, (B, 2, 16))


class TestNoFutureLeak(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.V = DT.Vocab(synth_vocab())
        self.m, _ = small_models(self.V)
        for m in self.m.values():
            m.eval()
            if hasattr(m, "copy_bits"):
                m.vocab = self.V
        self.stage = torch.zeros(4, dtype=torch.long)

    def _two(self, f=40):
        R1 = synth_rows(seed=1)
        R2 = R1.clone()
        R2[f + 1:] = synth_rows(seed=2)[f + 1:]           # futuro distinto, pasado idéntico
        idx = torch.full((4,), f)
        return R1, R2, idx

    def test_history_window_ends_at_f(self):
        R = torch.arange(100).float()[:, None, None].expand(100, 2, E.NC)
        w = DT.gather(R, torch.tensor([30]), -15, 1)
        self.assertEqual(w[0, 0, 0, 0].item(), 15)
        self.assertEqual(w[0, -1, 0, 0].item(), 30)

    def test_q_bc_vhat_ignore_future(self):
        R1, R2, idx = self._two()
        for name in ("q", "bc", "vhat"):
            m = self.m[name]
            o1 = m(DT.gather(R1, idx, -15, 1), self.stage)
            o2 = m(DT.gather(R2, idx, -15, 1), self.stage)
            for a, b in zip(o1 if isinstance(o1, tuple) else [o1], o2 if isinstance(o2, tuple) else [o2]):
                self.assertTrue(torch.equal(a, b), name)

    def test_w0s_only_uses_u_next(self):
        R1, R2, idx = self._two()
        u = MD.ctrl_raw_vis(R1[idx + 1])
        a = self.m["w0s"](DT.gather(R1, idx, -15, 1), u, self.stage)
        b = self.m["w0s"](DT.gather(R2, idx, -15, 1), u, self.stage)
        for x, y in zip(a, b):
            self.assertTrue(torch.equal(x, y))

    def test_direct_head_h_ignores_commands_after_h(self):
        m = self.m["direct"]
        R1, _, idx = self._two()
        win = DT.gather(R1, idx, -15, 1)
        us = MD.ctrl_raw_vis(DT.gather(R1, idx, 1, 9))
        us2 = us.clone()
        us2[:, 4:] = torch.randn_like(us2[:, 4:]) * 50           # mandos de f+5..f+8
        a, b = m(win, us, self.stage), m(win, us2, self.stage)
        for j, h in enumerate(m.offsets):
            same = all(torch.allclose(x[:, j], y[:, j]) for x, y in zip(a, b))
            self.assertEqual(same, h <= 4, f"offset {h}")

    def test_w1l_predictor_causal(self):
        w1 = self.m["w1l"]
        z = torch.randn(3, 4, 16)
        c = torch.randn(3, 4, 16)
        p1 = w1.predict(z, c)
        z2, c2 = z.clone(), c.clone()
        z2[:, 2:] += 5
        c2[:, 2:] -= 3
        p2 = w1.predict(z2, c2)
        self.assertTrue(torch.allclose(p1[:, :2], p2[:, :2], atol=1e-6))
        self.assertFalse(torch.allclose(p1[:, 2:], p2[:, 2:]))

    def test_w1l_action_ablation_keeps_capacity_and_removes_action_information(self):
        w1 = self.m["w1l"]
        acts1 = torch.randn(3, 6, 4, 2, 15)
        acts2 = acts1 + 2.0
        n_params = sum(p.numel() for p in w1.parameters())
        self.assertFalse(torch.equal(w1.condition(acts1), w1.condition(acts2)))
        w1.condition_actions = False
        self.assertEqual(sum(p.numel() for p in w1.parameters()), n_params)
        self.assertTrue(torch.equal(w1.condition(acts1), torch.zeros_like(w1.condition(acts1))))
        self.assertTrue(torch.equal(w1.condition(acts1), w1.condition(acts2)))

    def test_i_human_hides_rival_ctrl(self):
        R = synth_rows()
        w = DT.gather(R, torch.arange(20, 24), -15, 1)
        hide = torch.tensor([True, False, True, False])
        h = DT.hide_rival_rows(w, hide)
        self.assertTrue((h[hide][..., 1, E.CTRL0:E.CTRL0 + 14] == 0).all())
        self.assertTrue(torch.equal(h[~hide], w[~hide]))
        self.assertTrue(torch.equal(h[..., 0, :], w[..., 0, :]))
        c = MD.ctrl_raw_vis(w, hide)
        self.assertTrue((c[hide][..., 1, 14] == 0).all() and (c[~hide][..., 1, 14] == 1).all())


class TestAntiTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self._log = E.TEST_ACCESS_LOG
        E.TEST_ACCESS_LOG = os.path.join(self.tmp, "test_access.jsonl")

    def tearDown(self):
        E.TEST_ACCESS_LOG = self._log

    def test_assert_blocks_test(self):
        g = [dict(sha1=sha_with_split("train"), split="train"), dict(sha1=sha_with_split("test"), split="test")]
        with self.assertRaises(E.TestSplitAccess):
            E.assert_split_allowed(g)
        self.assertFalse(os.path.exists(E.TEST_ACCESS_LOG))
        with self.assertRaises(E.TestSplitAccess):
            E.assert_split_allowed(g, allow_test=True, context="unittest")
        self.assertFalse(os.path.exists(E.TEST_ACCESS_LOG))

    def test_mislabelled_split_detected(self):
        g = [dict(sha1=sha_with_split("test"), split="val")]       # índice que "esconde" una partida de test
        with self.assertRaises(AssertionError):
            E.assert_split_allowed(g)

    def test_build_cache_refuses_test(self):
        import build_cache
        with self.assertRaises(E.TestSplitAccess):
            build_cache.main(["--out", os.path.join(self.tmp, "c"), "--splits", "train,test"])

    def test_train_has_no_allow_test_flag(self):
        import train
        with self.assertRaises(SystemExit):
            train.parse_args(["--arm", "q", "--allow-test"])

    def test_e0_assert_still_present(self):
        import common as C
        with self.assertRaises(AssertionError):
            C.assert_no_test([dict(sha1="x", split="test")])


class TestSIGReg(unittest.TestCase):
    @unittest.skipUnless(os.path.exists(LEWM_SRC), "falta sources/lucas-maes__le-wm (clon fijado)")
    def test_equal_to_reference(self):
        tree = ast.parse(open(LEWM_SRC, encoding="utf-8").read())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SIGReg")
        ns = {"torch": torch}
        exec(compile(ast.Module(body=[cls], type_ignores=[]), LEWM_SRC, "exec"), ns)
        ref, mine = ns["SIGReg"](knots=17, num_proj=256), LW.SIGReg(knots=17, num_proj=256)
        x = torch.randn(3, 64, 16)
        torch.manual_seed(7)
        a = ref(x)
        torch.manual_seed(7)
        b = mine(x)
        self.assertTrue(torch.equal(a, b))
        self.assertEqual(LW.LEWM_COMMIT, "8edfeb336732b5f3ce7b8b210d0ba370a09e2cac")

    def test_sigreg_small_for_gaussian(self):
        torch.manual_seed(0)
        s = LW.SIGReg(num_proj=256)
        g = s(torch.randn(1, 4096, 16)).item()
        c = s(torch.randn(1, 4096, 1).expand(1, 4096, 16).contiguous()).item()
        self.assertLess(g, c)


class TestMisc(unittest.TestCase):
    def test_returns(self):
        r = np.random.default_rng(0).normal(size=300)
        self.assertTrue(np.allclose(DT._fast_returns(r), DT.discounted_returns(r), atol=1e-5))
        act = np.full((50, 2), 100)
        act[20, 1] = 5                                  # muerte del p1 -> +1 para p0
        pc = np.zeros((50, 2))
        pc[10:, 0] = 12                                 # p0 recibe 12 % -> -0,12
        r0 = DT.rewards_p0(act, pc)
        self.assertAlmostEqual(r0.sum(), 1 - 0.12)

    def test_twohot_roundtrip(self):
        th = MD.TwoHot(41)
        y = torch.tensor([-3.0, -0.5, 0.0, 0.7, 12.0])
        logits = torch.log(th.target(y).clamp_min(1e-12))
        self.assertTrue(torch.allclose(th.mean(logits), y, atol=0.05 * y.abs().max()))

    def test_collapse_probe(self):
        ok = PR.collapse_probe(torch.randn(2000, 32))
        col = PR.collapse_probe(torch.randn(2000, 1) * 0.01 + torch.ones(2000, 32))
        self.assertEqual(ok["cls"], "OK")
        self.assertEqual(col["cls"], "C")
        self.assertGreater(ok["erank"], 20)

    def test_commit_table(self):
        n = 400
        v = {k: np.zeros((n, 2)) for k in ("action", "action_frame", "airborne", "hitlag_left", "hitstun_left")}
        v["action"][:, :] = np.arange(n)[:, None] % 2 * 7      # alterna 0/7: determinista a h=1
        v["action_frame"][:, :] = 0
        ct = EV.CommitTable([v], [1])
        m = ct.masks(v, 0, np.arange(10, 20), 1, np.zeros(10, bool))
        self.assertTrue(m["committed"].all())

    def test_commit_table_incremental_matches_concat_reference(self):
        """Los histogramas acotados conservan exactamente la definición preregistrada."""
        rng = np.random.default_rng(20261121)
        games = []
        for n in (53, 71, 89, 107):
            games.append(dict(
                action=rng.integers(0, 13, (n, 2), dtype=np.uint16),
                action_frame=rng.integers(0, 300, (n, 2)).astype(np.float32),
                airborne=rng.integers(0, 2, (n, 2), dtype=np.uint8),
                hitlag_left=rng.integers(0, 3, (n, 2)).astype(np.float32),
                hitstun_left=rng.integers(0, 4, (n, 2)).astype(np.float32),
            ))
        hs = (1, 4, 13)
        expected = {}
        for h in hs:
            keys, targets = [], []
            for view in games:
                for port in (0, 1):
                    keys.append(EV.CommitTable.ctx(view, port)[:-h])
                    targets.append(view["action"][h:, port].astype(np.int64))
            uk, _, p_majority, count = EV.PRD.table_fit(np.concatenate(keys), np.concatenate(targets))
            expected[h] = np.sort(uk[(p_majority >= 0.31) & (count >= 3)])

        table = EV.CommitTable(games, hs, commit=0.31, min_n=3, chunk_pairs=37)
        for h in hs:
            with self.subTest(h=h):
                np.testing.assert_array_equal(table.keys[h], expected[h])

    def test_protocol(self):
        self.assertIn(19, E.H_DYN)
        self.assertEqual(E.H_Q, [1, 7, 13, 19])
        self.assertEqual(E.ANCHOR_HIST, 16)

    def test_preregistered_evaluation_anchor_stride(self):
        """El preregistro sellado fija todas las anclas de evaluación con paso 4."""
        self.assertEqual(E.ANCHOR_STRIDE, 4)
        self.assertEqual(E.anchors(52).tolist(), [15, 19])
        configs = os.path.join(os.path.dirname(HERE), "configs")
        for name in os.listdir(configs):
            if name.endswith(".json"):
                with self.subTest(config=name):
                    with open(os.path.join(configs, name), encoding="utf-8") as fh:
                        cfg = json.load(fh)
                    self.assertEqual(cfg["anchor_stride"], 4)


if __name__ == "__main__":
    unittest.main()
