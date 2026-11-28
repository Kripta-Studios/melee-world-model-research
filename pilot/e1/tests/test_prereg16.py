"""Regresiones del encoder alternativo prereg16 con cuatro proyectiles."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from unittest import mock
import json

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import data as DT  # noqa: E402
import e1common as E  # noqa: E402
import evaluate as EV  # noqa: E402
import models as MD  # noqa: E402
import train as TR  # noqa: E402
from test_e1 import sha_with_split, synth_rows, synth_vocab  # noqa: E402


def rows_with_items(batch=3, frames=16):
    base = synth_rows(frames, seed=3).unsqueeze(0).repeat(batch, 1, 1, 1)
    items = torch.zeros(batch, frames, 2, E.ITEM_SLOTS * E.ITEM_DIM)
    return torch.cat([base, items], -1)


def small_encoder(vocab):
    feat = MD.Feat(vocab.n_act, vocab.a_lut, torch.zeros(12), torch.ones(12), emb=8)
    return MD.Prereg16Encoder(feat, hist=16, d=32, D=16, depth=1, proj_hidden=32)


class TestProjectileInput(unittest.TestCase):
    def _cache_pair(self):
        root = tempfile.mkdtemp()
        base, side = os.path.join(root, "base"), os.path.join(root, "side")
        os.makedirs(base)
        os.makedirs(side)
        game = dict(sha1=sha_with_split("train"), split="train", stage=2, start=0, n=2)
        index = dict(split_key=E.SPLIT_KEY, games=[game])
        for directory in (base, side):
            with open(os.path.join(directory, "index.json"), "w", encoding="utf-8") as fh:
                json.dump(index, fh)
        for field in DT.C.ALL_FIELDS:
            np.save(os.path.join(base, field + ".npy"), np.zeros((2, 2), dtype=np.dtype(DT.C.DTYPES[field])))
        path = os.path.join(side, "projectiles.npy")
        np.save(path, np.zeros((2, E.ITEM_SLOTS, E.ITEM_DIM), np.float32))
        return base, side, path

    def test_load_cache_accepts_sidecar_with_identical_game_index(self):
        base, _, path = self._cache_pair()
        arrs, _ = DT.load_cache(base, projectiles_path=path)
        self.assertEqual(arrs["projectiles"].shape, (2, E.ITEM_SLOTS, E.ITEM_DIM))

    def test_load_cache_rejects_sidecar_with_mismatched_game_index(self):
        base, side, path = self._cache_pair()
        index_path = os.path.join(side, "index.json")
        with open(index_path, encoding="utf-8") as fh:
            index = json.load(fh)
        index["games"][0]["n"] = 1
        with open(index_path, "w", encoding="utf-8") as fh:
            json.dump(index, fh)
        with self.assertRaises(ValueError):
            DT.load_cache(base, projectiles_path=path)

    def test_load_cache_rejects_sidecar_without_adjacent_index(self):
        base, side, path = self._cache_pair()
        os.remove(os.path.join(side, "index.json"))
        with self.assertRaises(FileNotFoundError):
            DT.load_cache(base, projectiles_path=path)

    def test_block_appends_slot_major_projectiles_to_both_ports(self):
        n = 20
        arrs = {k: np.zeros((n, 2), dtype=np.dtype(DT.C.DTYPES[k])) for k in DT.C.ALL_FIELDS}
        projectiles = np.arange(n * E.ITEM_SLOTS * E.ITEM_DIM, dtype=np.float32).reshape(n, E.ITEM_SLOTS, E.ITEM_DIM)
        arrs["projectiles"] = projectiles
        game = dict(sha1="synthetic", split="train", stage=2, start=0, n=n)

        block = DT.Block(arrs, [game])

        self.assertEqual(tuple(block.R.shape), (n, 2, E.NC_WITH_ITEMS))
        expected = torch.from_numpy(projectiles.reshape(n, -1))
        self.assertTrue(torch.equal(block.R[:, 0, E.ITEM0:], expected))
        self.assertTrue(torch.equal(block.R[:, 1, E.ITEM0:], expected))

    def test_perspective_swaps_active_projectile_owner(self):
        rows = rows_with_items(batch=2)
        owner_col = E.ITEM0 + E.ITEM_FIELDS.index("owner")
        active_col = E.ITEM0 + E.ITEM_FIELDS.index("active")
        rows[:, :, :, active_col] = 1
        rows[:, :, :, owner_col] = 0

        out = DT.persp(rows, torch.tensor([0, 1]))

        self.assertTrue((out[0, :, :, owner_col] == 0).all())
        self.assertTrue((out[1, :, :, owner_col] == 1).all())


class TestPrereg16Encoder(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        self.V = DT.Vocab(synth_vocab())
        self.enc = small_encoder(self.V).eval()
        self.stage = torch.zeros(3, dtype=torch.long)

    def test_temporal_outputs_do_not_see_future_frames(self):
        rows = rows_with_items()
        changed = rows.clone()
        changed[:, 8:, :, :12] += 17
        changed[:, 8:, :, E.ITEM0:] += 9

        a = self.enc.encode_frames(rows, self.stage)
        b = self.enc.encode_frames(changed, self.stage)

        self.assertTrue(torch.allclose(a[:, :8], b[:, :8], atol=1e-6))
        self.assertFalse(torch.allclose(a[:, 8:], b[:, 8:]))

    def test_active_projectile_changes_q_logits(self):
        rows = rows_with_items()
        with_item = rows.clone()
        base = E.ITEM0
        with_item[:, :, :, base + E.ITEM_FIELDS.index("active")] = 1
        with_item[:, :, :, base + E.ITEM_FIELDS.index("owner")] = 1
        with_item[:, :, :, base + E.ITEM_FIELDS.index("type")] = 3
        with_item[:, :, :, base + E.ITEM_FIELDS.index("pos_x")] = 42
        q = MD.QModel(self.enc, self.V.n_st, self.V.n_cs, hist=16, hid=32).eval()
        q.vocab = self.V

        without_logits = q(rows, self.stage)
        with_logits = q(with_item, self.stage)

        self.assertTrue(any(not torch.allclose(a, b) for a, b in zip(without_logits, with_logits)))

    def test_q_prereg16_config_builds_alternative_without_replacing_prototype(self):
        cfg = os.path.join(os.path.dirname(HERE), "configs", "q_prereg16.json")
        args = TR.parse_args(["--config", cfg, "--device", "cpu"])
        model = TR.build_model(args, self.V, torch.zeros(12), torch.ones(12), torch.ones(12),
                               torch.ones(len(args.offsets), 12))

        self.assertIsInstance(model.enc, MD.Prereg16Encoder)
        self.assertEqual(args.arm, "q")
        self.assertEqual(args.k, 4)
        self.assertEqual(TR.parse_args(["--arm", "q", "--device", "cpu"]).enc_kind, "prereg")

    def test_q_head_input_dimension_matches_existing_prototype(self):
        feat = lambda: MD.Feat(self.V.n_act, self.V.a_lut, torch.zeros(12), torch.ones(12), emb=8)  # noqa: E731
        old = MD.QModel(MD.BlockEncoder(feat(), k=4, d=32, D=16, kind="prereg", depth=1,
                                        proj_hidden=32), self.V.n_st, self.V.n_cs, hist=16, hid=32)
        new = MD.QModel(small_encoder(self.V), self.V.n_st, self.V.n_cs, hist=16, hid=32)

        self.assertEqual(old.nb, new.nb)
        self.assertEqual(old.trunk[0].in_features, new.trunk[0].in_features)

    def test_w0s_direct_can_build_with_prereg16_for_isolated_diagnostic(self):
        args = TR.parse_args(["--arm", "w0s_direct", "--enc-kind", "prereg16", "--offsets", "4,8",
                              "--device", "cpu"])
        model = TR.build_model(args, self.V, torch.zeros(12), torch.ones(12), torch.ones(12),
                               torch.ones(len(args.offsets), 12))

        self.assertIsInstance(model, MD.W0SDirect)
        self.assertIsInstance(model.enc, MD.Prereg16Encoder)

    def test_w0s_ar_and_w1l_build_with_prereg16(self):
        for arm, cls in (("w0s", MD.W0S), ("w1l", MD.W1L)):
            with self.subTest(arm=arm):
                args = TR.parse_args(["--arm", arm, "--enc-kind", "prereg16", "--device", "cpu"])
                model = TR.build_model(args, self.V, torch.zeros(12), torch.ones(12), torch.ones(12),
                                       torch.ones(len(args.offsets), 12))
                self.assertIsInstance(model, cls)
                self.assertIsInstance(model.enc, MD.Prereg16Encoder)

    def test_prereg16_encodes_future_w1_targets_with_causal_rolling_windows(self):
        rows = rows_with_items(frames=28)
        blocks = MD.to_blocks(rows, 4)
        changed = blocks.clone()
        changed[:, -1, ..., :12] += 50

        _, before = self.enc(blocks, self.stage)
        _, after = self.enc(changed, self.stage)

        self.assertEqual(tuple(before.shape[:2]), (len(rows), 7))
        self.assertTrue(torch.allclose(before[:, :-1], after[:, :-1], atol=1e-6))
        self.assertFalse(torch.allclose(before[:, -1], after[:, -1]))

    def test_w1l_prereg16_ar_sigreg_step_is_finite(self):
        args = TR.parse_args(["--arm", "w1l", "--enc-kind", "prereg16", "--device", "cpu",
                              "--d", "32", "--D", "16", "--enc-depth", "1", "--sigreg-proj", "8"])
        model = TR.build_model(args, self.V, torch.zeros(12), torch.ones(12), torch.ones(12),
                               torch.ones(len(args.offsets), 12))
        stepper = object.__new__(TR.Stepper)
        stepper.a, stepper.m, stepper.V = args, model, self.V
        stepper.gen = torch.Generator().manual_seed(17)
        rows = rows_with_items(frames=28)

        loss, logs = stepper.w1l(rows, self.stage, torch.zeros(len(rows), dtype=torch.bool))
        loss.backward()

        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(torch.isfinite(value) for value in logs.values()))

    def test_w0s_prereg16_autoregressive_step_is_finite(self):
        n = 64
        arrs = {k: np.zeros((n, 2), dtype=np.dtype(DT.C.DTYPES[k])) for k in DT.C.ALL_FIELDS}
        arrs["action"][:] = 14
        arrs["stocks"][:] = 4
        arrs["projectiles"] = np.zeros((n, E.ITEM_SLOTS, E.ITEM_DIM), np.float32)
        block = DT.Block(arrs, [dict(sha1="d" * 40, split="train", stage=2, start=0, n=n)])
        args = TR.parse_args(["--arm", "w0s", "--enc-kind", "prereg16", "--device", "cpu",
                              "--d", "32", "--D", "16", "--enc-depth", "1", "--hid", "32",
                              "--n-bins", "11", "--batch", "2"])
        model = TR.build_model(args, self.V, torch.zeros(12), torch.ones(12), torch.ones(12),
                               torch.ones(len(args.offsets), 12))
        stepper = TR.Stepper(args, model, block, self.V)

        loss, logs = stepper(stepper.anchors[:2])
        loss.backward()

        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(torch.isfinite(value) for value in logs.values()))

    def test_w0s_predicted_row_does_not_carry_stale_projectiles(self):
        model = MD.W0S(self.enc, self.V.n_act, torch.ones(12), hist=16, hid=32, n_bins=11).eval()
        rows = rows_with_items()
        rows[:, -1, :, E.ITEM0:] = 7
        controls = torch.randn(len(rows), 2, MD.CTRL_DIM)

        parts = model(rows, controls, self.stage)
        predicted = model.heads.next_raw(rows[:, -1], parts, controls[..., :E.N_CTRL], self.V, model.dsd)

        self.assertTrue((predicted[..., E.ITEM0:] == 0).all())

    def test_alternative_frozen_head_config_uses_prereg16(self):
        cfg = os.path.join(os.path.dirname(HERE), "configs", "head_frozen_prereg16.json")
        args = TR.parse_args(["--config", cfg, "--arm", "bc", "--device", "cpu"])
        model = TR.build_model(args, self.V, torch.zeros(12), torch.ones(12), torch.ones(12),
                               torch.ones(len(args.offsets), 12))

        self.assertEqual(args.enc_kind, "prereg16")
        self.assertIsInstance(model.enc, MD.Prereg16Encoder)

    def test_alternative_encoder_loads_strictly_into_all_frozen_heads(self):
        src_args = TR.parse_args(["--arm", "w1l", "--enc-kind", "prereg16", "--device", "cpu",
                                  "--d", "32", "--D", "16", "--enc-depth", "1", "--sigreg-proj", "8"])
        source = TR.build_model(src_args, self.V, torch.zeros(12), torch.ones(12), torch.ones(12),
                                torch.ones(len(src_args.offsets), 12))
        with tempfile.TemporaryDirectory() as run:
            torch.save({"model": source.state_dict()}, os.path.join(run, "ckpt.pt"))
            for arm in ("bc", "q", "vhat"):
                with self.subTest(arm=arm):
                    args = TR.parse_args(["--arm", arm, "--enc-kind", "prereg16", "--device", "cpu",
                                          "--d", "32", "--D", "16", "--enc-depth", "1"])
                    target = TR.build_model(args, self.V, torch.zeros(12), torch.ones(12), torch.ones(12),
                                            torch.ones(len(args.offsets), 12))
                    info = TR.load_encoder(target, run, freeze=True)
                    self.assertTrue(target.freeze_encoder)
                    self.assertTrue(all(not p.requires_grad for p in target.enc.parameters()))
                    self.assertEqual(info["n_tensors"], len(self.enc.state_dict()))

    @mock.patch.object(torch.cuda, "is_available", return_value=True)
    def test_data_placement_preflight_accounts_for_items_and_reserve(self, _cuda_available):
        nframes = 24_753_258
        block_bytes = nframes * 2 * E.NC_WITH_ITEMS * np.dtype(np.float32).itemsize
        with self.assertRaises(MemoryError):
            TR.data_placement("cuda", block_bytes, "cuda", free_bytes=12 * 2**30, reserve_gb=4)
        chosen, info = TR.data_placement("cuda", block_bytes, "cuda", free_bytes=24 * 2**30, reserve_gb=8)
        self.assertEqual(chosen, "cuda")
        self.assertEqual(info["block_bytes"], block_bytes)

    def test_auto_data_placement_remains_conservative_until_benchmarked(self):
        chosen, info = TR.data_placement("auto", 4_000_000_000, "cuda")
        self.assertEqual(chosen, "cpu")
        self.assertIn("pending_benchmark", info["policy"])

    def test_w0_and_w1_eval_record_direct_action_nll_at_h4_h8(self):
        n = 96
        arrs = {k: np.zeros((n, 2), dtype=np.dtype(DT.C.DTYPES[k])) for k in DT.C.ALL_FIELDS}
        arrs["action"][:] = (14 + np.arange(n)[:, None] % 3)
        arrs["stocks"][:] = 4
        arrs["projectiles"] = np.zeros((n, E.ITEM_SLOTS, E.ITEM_DIM), np.float32)
        game = dict(sha1="b" * 40, split="val", stage=2, start=0, n=n)
        block = DT.Block(arrs, [game], keep_view=True)
        np_vocab = EV.FL.Vocab(synth_vocab())
        stats = (torch.zeros(12), torch.ones(12), torch.ones(12), torch.ones(len(TR.DEFAULT_OFFSETS), 12))
        for arm, evaluator in (("w0s", EV.eval_w0s), ("w1l", EV.eval_w1l)):
            with self.subTest(arm=arm):
                args = TR.parse_args(["--arm", arm, "--enc-kind", "prereg16", "--device", "cpu",
                                      "--d", "32", "--D", "16", "--enc-depth", "1", "--sigreg-proj", "8"])
                args.eval_variants = ["oracle_u"]
                args.regime = "I_full"
                args.eval_batch = 32
                model = TR.build_model(args, self.V, *stats)
                rec = EV.Recorder(np_vocab, seed=0)
                evaluator(model, block, self.V, rec, args, name=arm)
                for h in (4, 8):
                    key = (f"{arm}_oracle_u", "dyn", "action", h, "event", 0)
                    self.assertIn(key, rec.acc.d)
                    self.assertTrue(np.isfinite(rec.acc.d[key][6]))

    def test_w0s_direct_h4_is_invariant_to_controller_suffix_h5_to_h8(self):
        model = MD.W0SDirect(self.enc, self.V.n_act, torch.ones(2, 12), [4, 8], hist=16, hid=32,
                             du=16, n_bins=11).eval()
        rows = rows_with_items()
        controls = torch.randn(len(rows), 8, 2, MD.CTRL_DIM)
        changed = controls.clone()
        changed[:, 4:] += 100

        before = model(rows, controls, self.stage)
        after = model(rows, changed, self.stage)

        for left, right in zip(before, after):
            self.assertTrue(torch.allclose(left[:, 0], right[:, 0], atol=1e-6))

    def test_active_projectile_in_history_changes_w0s_direct_logits(self):
        model = MD.W0SDirect(self.enc, self.V.n_act, torch.ones(2, 12), [4, 8], hist=16, hid=32,
                             du=16, n_bins=11).eval()
        rows = rows_with_items()
        with_item = rows.clone()
        base = E.ITEM0
        with_item[:, 3:8, :, base + E.ITEM_FIELDS.index("active")] = 1
        with_item[:, 3:8, :, base + E.ITEM_FIELDS.index("owner")] = 1
        with_item[:, 3:8, :, base + E.ITEM_FIELDS.index("type")] = 54
        with_item[:, 3:8, :, base + E.ITEM_FIELDS.index("pos_x")] = 37
        controls = torch.randn(len(rows), 8, 2, MD.CTRL_DIM)

        without_logits = model(rows, controls, self.stage)
        with_logits = model(with_item, controls, self.stage)

        self.assertTrue(any(not torch.allclose(a, b) for a, b in zip(without_logits, with_logits)))

    def test_direct_recorder_counts_predicted_unknown_action_as_wrong(self):
        np_vocab = EV.FL.Vocab(synth_vocab())
        rec = EV.Recorder(np_vocab, seed=0)
        view = {
            "action": np.full((5, 2), 14, np.int64),
            "hitstun_flag": np.zeros((5, 2), np.int64),
            "stocks": np.full((5, 2), 4, np.int64),
        }
        pred_rows = np.zeros((1, 2, E.NC), np.float32)
        true_rows = np.zeros_like(pred_rows)
        pred_rows[..., E.I_ACT] = 14  # simula el fallback incorrecto de next_raw
        true_rows[..., E.I_ACT] = 14
        predicted_unknown = np.full((1, 2), np_vocab.n_act - 1, np.int64)

        rec.dyn("direct", {"view": view, "sha1": "a" * 40}, np.array([0]), 4, pred_rows, true_rows,
                action_pred_classes=predicted_unknown)

        key = ("direct", "dyn", "action", 4, "all", 0)
        self.assertEqual(rec.acc.d[key][0], 2)
        self.assertEqual(rec.acc.d[key][5], 0)

    def test_q_ignores_controller_values_older_than_last_four_frames(self):
        rows = rows_with_items()
        changed = rows.clone()
        changed[:, :-4, :, E.CTRL0:E.CTRL0 + E.N_CTRL] = 99
        q = MD.QModel(self.enc, self.V.n_st, self.V.n_cs, hist=16, hid=32).eval()
        q.vocab = self.V

        a = q(rows, self.stage)
        b = q(changed, self.stage)

        for left, right in zip(a, b):
            self.assertTrue(torch.equal(left, right))


if __name__ == "__main__":
    unittest.main()
