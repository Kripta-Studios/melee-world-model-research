"""Integración CPU de q_route sobre una caché SINTÉTICA (solo train/val fabricados): train.main con q_route.json y
q.json, y el predictor directo con --q-run (present_qseq / present_qhold / unk_opp). Pruebas T7 y T12 de
ruta_sota/02_MODELO_DEL_RIVAL_Q.md §11 y comprobación de que la tabla y q-act usan las mismas anclas.

python -X utf8 -m unittest discover -s pilot/e1/tests -p "test_q_route*.py" -v
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import sys
import tempfile
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import e1common as E  # noqa: E402
import data as DT  # noqa: E402
import evaluate as EV  # noqa: E402
import models as MD  # noqa: E402
import train as TR  # noqa: E402

import common as C  # noqa: E402
import floors as FL  # noqa: E402

from test_e1 import sha_with_split, synth_vocab  # noqa: E402
from test_q_route import val_shas  # noqa: E402

SMALL = ["--device", "cpu", "--batch", "16", "--eval-batch", "64", "--val-batches", "2", "--hid", "32", "--d", "32",
         "--D", "16", "--enc-depth", "1", "--act-emb", "8", "--threads", "2", "--log-every", "2", "--max-steps", "4"]


def build_cache(path, n=260, seed=0):
    """Caché con el formato de build_cache (campos de E0) y 4 partidas train, 2 de V_a y 2 de V_b."""
    rng = np.random.default_rng(seed)
    games = [dict(sha1=sha_with_split("train", 1000 * i), split="train") for i in range(4)]
    games += [dict(sha1=s, split="val") for s in val_shas(2, "A") + val_shas(2, "B")]
    N = n * len(games)
    cols = {}
    t = np.arange(N)
    for k in C.ALL_FIELDS:
        dt = C.DTYPES[k]
        if k == "action":
            base = (t // 3) % 30
            x = np.stack([np.where(rng.random(N) < 0.9, base, rng.integers(0, 45, N)),
                          np.where(rng.random(N) < 0.9, (base + 5) % 30, rng.integers(0, 45, N))], 1)
        elif k == "action_frame":
            x = np.stack([t % 3, t % 3], 1)
        elif k in ("hitlag_left", "hitstun_left"):
            x = (rng.random((N, 2)) < 0.05).astype(float) * 3
        elif k == "facing":
            x = rng.choice([-1, 1], (N, 2))
        elif k in ("airborne", "hitstun_flag"):
            x = rng.random((N, 2)) < 0.1
        elif k == "jumps_left":
            x = np.full((N, 2), 2)
        elif k == "stocks":
            x = np.full((N, 2), 4)
        elif k == "hurtbox":
            x = np.zeros((N, 2))
        elif k == "buttons_phys":
            x = rng.choice([0, 0x0100, 0x0200, 0x0010], (N, 2))
        elif k in ("joy_x", "joy_y", "cstick_x", "cstick_y"):
            x = rng.integers(-8, 9, (N, 2)) * 10
        elif k in ("trig_l", "trig_r"):
            x = rng.integers(0, 2, (N, 2)) * 140
        else:
            x = rng.normal(size=(N, 2))
        np.save(os.path.join(path, k + ".npy"), np.asarray(x).astype(dt))
    for i, g in enumerate(games):
        g.update(start=i * n, n=n, stage=E.STAGES[0])
    with open(os.path.join(path, "index.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(split_key=E.SPLIT_KEY, games=games, n_rows=N, splits=["train", "val"]), fh)
    with open(os.path.join(path, "vocab.json"), "w", encoding="utf-8") as fh:
        json.dump(synth_vocab(), fh)
    return games


def read_rows(run):
    with open(os.path.join(run, "metrics.csv"), encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


class TestQRouteIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.tmp = tempfile.mkdtemp(prefix="q_route_it_")
        cls.cache = os.path.join(cls.tmp, "cache")
        os.makedirs(cls.cache)
        cls.games = build_cache(cls.cache)
        cls.runs = os.path.join(cls.tmp, "runs")
        cfg = os.path.join(E.HERE, "configs")
        # env_info consulta cuDNN/nvidia-smi; en esta prueba CPU se sustituye para no tocar la GPU (compartida)
        cls._env_info = E.env_info
        E.env_info = lambda torch_mod=None: dict(stub="test_q_route_integration")
        try:
            cls._train_all(cfg)
        finally:
            E.env_info = cls._env_info

    @classmethod
    def _train_all(cls, cfg):
        cls.q_run = TR.main(["--config", os.path.join(cfg, "q_route.json"), "--cache", cls.cache, "--runs-root",
                             cls.runs, "--name", "qroute", "--q-seq-du", "16", *SMALL])
        cls.q_json_run = TR.main(["--config", os.path.join(cfg, "q.json"), "--cache", cls.cache, "--runs-root",
                                  cls.runs, "--name", "qjson", *SMALL])
        cls.d_run = TR.main(["--arm", "w0s_direct", "--cache", cls.cache, "--runs-root", cls.runs, "--name", "direct",
                             "--offsets", "4,7,13,19,32", "--regime", "I_full", "--eval-regimes", "I_full",
                             "--eval-variants", "oracle_u,unk_opp,present_q,present_qhold", "--q-run", cls.q_run,
                             "--K", "3", "--anchor-stride", "4", *SMALL])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    # ---- q_route entrena, guarda, recarga y evalúa
    def test_q_route_run_artifacts_and_rows(self):
        for f in ("ckpt.pt", "ckpt_last.pt", "config.json", "metrics.csv", "metrics_per_game.csv",
                  "q_act_anchors.npz", "q_ctrl_anchors.npz", "timing.json"):
            self.assertTrue(os.path.exists(os.path.join(self.q_run, f)), f)
        cfg = json.load(open(os.path.join(self.q_run, "config.json"), encoding="utf-8"))
        self.assertEqual(cfg["q_route"]["q_seq_h"], 19)
        self.assertEqual(cfg["q_route"]["val_subset"], "A")
        log = [json.loads(x) for x in open(os.path.join(self.q_run, "train_log.jsonl"), encoding="utf-8")]
        self.assertTrue(any("l_seq" in r and "l_act" in r for r in log))
        rows = read_rows(self.q_run)
        models = {r["model"] for r in rows}
        for reg in ("I_full", "I_human"):
            for suf in ("", "_qact", "_mech_table", "_mech_backoff", "_ptab", "_hybrid_gate", "_qseq",
                        "_qctrl_h1_tf"):
                self.assertIn(f"q_route@{reg}{suf}", models)
        qa = [r for r in rows if r["model"] == "q_route@I_full_qact"]
        self.assertEqual({int(r["h"]) for r in qa}, {7, 13, 19})
        self.assertTrue({"all", "ev_action_change", "committed", "decision", "ev_action_change_decision"}
                        <= {r["subset"] for r in qa})
        ch = [r for r in rows if r["model"] == "q_route@I_full_qseq"]
        self.assertEqual({(r["field"], int(r["h"])) for r in ch},
                         {(f, h) for f in ("chain", "chain_step") for h in (7, 13, 19)})
        self.assertTrue(all(float(r["nll"]) > 0 for r in ch if r["subset"] == "all"))
        ctrl = [r for r in rows if r["model"] == "q_route@I_full" and r["field"] == "stick"]
        self.assertIn("decision", {r["subset"] for r in ctrl if int(r["h"]) == 7})
        m, regime = TR.load_q(self.q_run, synth_vocab(), "cpu")      # carga estricta con seq/act
        self.assertTrue(m.route and m.seq_h == 19 and m.act_h == [7, 13, 19])
        self.assertEqual(regime, "mix")

    def test_q_json_rows_unchanged_in_kind(self):
        rows = read_rows(self.q_json_run)
        self.assertEqual({r["model"] for r in rows}, {"q@I_full", "q@I_human"})
        self.assertEqual({r["subset"] for r in rows}, {"all", "change"})
        self.assertEqual({r["family"] for r in rows}, {"q"})
        self.assertFalse(os.path.exists(os.path.join(self.q_json_run, "q_act_anchors.npz")))
        cfg = json.load(open(os.path.join(self.q_json_run, "config.json"), encoding="utf-8"))
        self.assertNotIn("q_route", cfg)
        self.assertFalse(any(k.startswith(("seq.", "act_head")) for k in
                             torch.load(os.path.join(self.q_json_run, "ckpt.pt"), weights_only=False)["model"]))

    # ---- mismas anclas para q-act y la tabla
    def test_table_and_qact_share_anchors(self):
        rec = EV.load_records(os.path.join(self.q_run, "q_act_anchors.npz"))
        n = len(rec["f"])
        for k in ("conf", "correct", "table_conf", "table_committed", "ptab_nll", "hyb_correct"):
            self.assertEqual(len(rec[k]), n)
        val = [g for g in self.games if g["split"] == "val"]
        self.assertEqual(set(np.unique(rec["sha1"])), {g["sha1"] for g in val})
        arrs, _ = DT.load_cache(self.cache)
        cf = ("action", "action_frame", "airborne", "hitlag_left", "hitstun_left")
        tr = [g for g in self.games if g["split"] == "train"]
        table = EV.CommitTable([{k: arrs[k][g["start"]:g["start"] + g["n"]] for k in cf} for g in tr], [7, 13, 19],
                               per_port=True, actions=synth_vocab()["actions"])
        for g in val:
            v = {k: np.asarray(arrs[k][g["start"]:g["start"] + g["n"]]) for k in cf}
            for p in (0, 1):
                for h in (7, 13, 19):
                    m = (rec["sha1"] == g["sha1"]) & (rec["port"] == p) & (rec["h"] == h) & (rec["regime"] == "I_full")
                    f = rec["f"][m]
                    np.testing.assert_array_equal(f, C.anchors(g["n"]))
                    lk = table.tables[(h, p)].lookup_view(v, p, f)
                    np.testing.assert_array_equal(lk["committed"], rec["table_committed"][m])
                    np.testing.assert_array_equal(np.nan_to_num(lk["conf"], nan=-1),
                                                  np.nan_to_num(rec["table_conf"][m], nan=-1))
                    np.testing.assert_array_equal(rec["half"][m], E.val_half(g["sha1"]))

    # ---- T12
    def test_selection_loss_uses_only_V_a(self):
        arrs, games = DT.load_cache(self.cache)
        va = [g for g in games if g["split"] == "val"]
        blk = DT.Block(arrs, va)
        anchors = blk.train_anchors(16, 20)
        sel = TR.selection_anchors(blk, anchors, "A")
        self.assertTrue(np.array_equal(TR.selection_anchors(blk, anchors, "all"), anchors))
        ranges_a = [(g["lstart"], g["lstart"] + g["n"]) for g in blk.games if E.val_half(g["sha1"]) == "A"]
        ranges_b = [(g["lstart"], g["lstart"] + g["n"]) for g in blk.games if E.val_half(g["sha1"]) == "B"]
        self.assertTrue(len(ranges_a) == 2 and len(ranges_b) == 2 and len(sel))
        rows = sel[:, None] + np.arange(-15, 21)[None]          # todas las filas que toca la pérdida (f-15..f+20)
        in_a = np.zeros(rows.shape, bool)
        for lo, hi in ranges_a:
            in_a |= (rows >= lo) & (rows < hi)
        self.assertTrue(in_a.all())
        for lo, hi in ranges_b:
            self.assertFalse(((rows >= lo) & (rows < hi)).any())

    # ---- T7
    def test_direct_present_qseq_rows(self):
        rows = read_rows(self.d_run)
        by = {}
        for r in rows:
            by.setdefault(r["model"], set()).add(int(r["h"]))
        base = "w0s_direct@I_full"
        for suf in ("_present_qseq_self", "_present_qseq_opp", "_present_qseq_mix", "_present_qseq_mix_self",
                    "_present_qseq_mix_opp"):
            self.assertEqual(by[base + suf], {4, 7, 13, 19}, suf)          # h = 32 > q_seq_h: no se registra
        self.assertEqual(by[base + "_present_qhold_mix"], {4, 7, 13, 19, 32})
        self.assertIn(base + "_unk_opp_opp", by)
        self.assertIn(base + "_oracle_u", by)

    def test_rival_slot_and_oracle_equivalence(self):
        V = DT.Vocab(synth_vocab())
        torch.manual_seed(0)
        enc = MD.BlockEncoder(MD.Feat(V.n_act, V.a_lut, torch.zeros(12), torch.ones(12), emb=8), k=4, d=32, D=16,
                              kind="prereg", depth=1, proj_hidden=32)
        m = MD.W0SDirect(enc, V.n_act, torch.ones(3, 12), [4, 7, 13], hist=16, hid=32, du=16, n_bins=11).eval()
        arrs, games = DT.load_cache(self.cache)
        blk = DT.Block(arrs, [g for g in games if g["split"] == "val"])
        idx = torch.tensor([30, 50, 70])
        sp = torch.tensor([0, 1, 0])
        win0 = DT.persp(DT.gather(blk.R, idx, -15, 1), sp)
        fut = DT.persp(EV._future_ctrl(blk, idx, m.h_max), sp)
        oracle = EV._variant_ctrl("oracle_u", fut, win0, torch.arange(3))
        chain = fut[:, :, 1]                                                       # cadena = rival real
        u = EV.direct_u_seq_with_rival(oracle, chain, 1)
        self.assertTrue(torch.equal(u, oracle))
        stage = torch.zeros(3, dtype=torch.long)
        for a, b in zip(m(win0, u, stage), m(win0, oracle, stage)):
            self.assertTrue(torch.equal(a, b))
        K = 4
        fake = torch.randint(-8, 9, (3 * K, 7, 14)).float() * 10
        uk = EV.direct_u_seq_with_rival(oracle, fake, K)
        self.assertTrue(torch.equal(uk[..., 0, :], oracle.repeat_interleave(K, 0)[..., 0, :]))     # yo: reales
        self.assertTrue(torch.equal(uk[:, :7, 1, :14], fake))                                     # rival: cadena
        self.assertTrue((uk[..., 1, 14] == 1).all())
        self.assertTrue(torch.equal(uk[:, 7:, 1, :14], fake[:, -1:].expand(-1, m.h_max - 7, -1)))
        pm = EV.mix_action_probs(torch.randn(3 * K, 2, V.n_act), K)
        self.assertEqual(pm.shape, (3, 2, V.n_act))
        self.assertTrue(torch.allclose(pm.sum(-1), torch.ones(3, 2)))
        hold = EV.direct_u_seq_with_rival(oracle, fake[:, 0], K)
        self.assertTrue(torch.equal(hold[:, :, 1, :14], fake[:, None, 0].expand(-1, m.h_max, -1)))

    def test_eval_direct_qseq_with_true_chain_matches_oracle(self):
        """T7 de extremo a extremo: con K = 1 y una «q» que devuelve la cadena real del rival, todas las filas
        `_self`/`_opp` de present_qseq coinciden con las de oracle_u evaluado por la misma ruta asimétrica (las dos
        perspectivas, etiquetas self/opp)."""
        arrs, games = DT.load_cache(self.cache)
        va = [g for g in games if g["split"] == "val"][:1]
        blk = DT.Block(arrs, va, keep_view=True)
        V = DT.Vocab(synth_vocab())
        torch.manual_seed(0)
        enc = MD.BlockEncoder(MD.Feat(V.n_act, V.a_lut, torch.zeros(12), torch.ones(12), emb=8), k=4, d=32, D=16,
                              kind="prereg", depth=1, proj_hidden=32)
        m = MD.W0SDirect(enc, V.n_act, torch.ones(2, 12), [4, 7], hist=16, hid=32, du=16, n_bins=11).eval()

        class TrueChainQ:
            seq_h = 19

            def __init__(self):
                self.p = None
                self.w = torch.nn.Linear(1, 1)

            def parameters(self):
                return self.w.parameters()

            def sample_chains(self, win, stage, regime, D, K, gen):
                f = TrueChainQ.f_of(win)
                sp = torch.full((len(f),), self.p)
                fut = DT.persp(EV._future_ctrl(blk, torch.as_tensor(f), D + 1), sp)
                return fut[:, :, 1].repeat_interleave(K, 0)

            @staticmethod
            def f_of(win):
                # la fila f es única por su par (pos_x de ambos puertos): se recupera el índice del ancla
                last = win[:, -1, :, 0]
                R = blk.R[:, :, 0]
                return [int(torch.nonzero(((R[:, 0] == a[0]) & (R[:, 1] == a[1])) |
                                          ((R[:, 0] == a[1]) & (R[:, 1] == a[0])))[0]) for a in last]

        q = TrueChainQ()
        out = {}
        orig = EV.qseq_seed
        for var in ("present_qseq", "oracle_u_asym"):
            rec = EV.Recorder(FL.Vocab(synth_vocab()), 0, None)
            args = types.SimpleNamespace(regime="I_full", eval_variants=["present_qseq"], seed=0, eval_batch=1000,
                                         device="cpu", K=1, precision="fp32")
            if var == "present_qseq":
                def seed_hook(sha1, p):
                    q.p = p
                    return orig(sha1, p)
                EV.qseq_seed = seed_hook
                try:
                    EV.eval_direct(m, blk, V, rec, args, name="d", q_model=q)
                finally:
                    EV.qseq_seed = orig
            else:
                # referencia: oracle_u desde cada perspectiva con etiquetas self/opp (misma ruta que present_persist)
                saved = EV._variant_ctrl

                def oracle_as_persist(v, fut, win0, perm):
                    return saved("oracle_u", fut, win0, perm)
                EV._variant_ctrl = oracle_as_persist
                try:
                    args.eval_variants = ["present_persist"]
                    EV.eval_direct(m, blk, V, rec, args, name="d")
                finally:
                    EV._variant_ctrl = saved
            out[var] = {(k[0].replace("present_qseq", "X").replace("present_persist", "X"),) + k[1:]: v.copy()
                        for k, v in rec.acc.d.items() if "_mix" not in k[0]}
        self.assertTrue(out["present_qseq"])
        self.assertEqual(set(out["present_qseq"]), set(out["oracle_u_asym"]))
        for k, v in out["present_qseq"].items():
            np.testing.assert_allclose(v, out["oracle_u_asym"][k], rtol=1e-6, err_msg=str(k))


if __name__ == "__main__":
    unittest.main()
