"""Tests for the preregistered exploratory CAL-checkpoint evaluator."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import cal_checkpoint_eval as CE  # noqa: E402
import data as DT  # noqa: E402
import e1common as E  # noqa: E402
import train as TR  # noqa: E402
from test_e1 import synth_vocab  # noqa: E402


class CalCheckpointEvalTest(unittest.TestCase):
    def _block(self, n=96):
        arrs = {k: np.zeros((n, 2), dtype=np.dtype(DT.C.DTYPES[k])) for k in DT.C.ALL_FIELDS}
        arrs["action"][:] = 14 + np.arange(n)[:, None] % 3
        arrs["stocks"][:] = 4
        arrs["projectiles"] = np.zeros((n, E.ITEM_SLOTS, E.ITEM_DIM), np.float32)
        game = dict(sha1="e" * 40, split="val", stage=2, start=0, n=n)
        return DT.Block(arrs, [game], keep_view=True), game

    def test_select_games_uses_salted_hash_and_val_only(self):
        games = [dict(sha1=f"{i:040x}", split="val", n=1000) for i in range(30)]
        games += [dict(sha1="f" * 40, split="train", n=1000)]
        expected = sorted(games[:30], key=lambda g: CE.digest(f"E1-cal-exploratory-v1|{g['sha1']}"))[:24]
        self.assertEqual([g["sha1"] for g in CE.select_games(games)], [g["sha1"] for g in expected])

    def test_select_anchors_is_fixed_common_hash_sample(self):
        game = dict(sha1="a" * 40, n=1000)
        got = CE.select_anchors(game, count=256)
        candidates = range(15, 1000 - 13)
        expected = sorted(candidates, key=lambda f: CE.digest(f"E1-cal-anchor-v1|{game['sha1']}|{f}"))[:256]
        self.assertTrue(np.array_equal(got, np.sort(expected)))
        self.assertEqual(len(np.unique(got)), 256)

    def test_inventory_requires_exact_triplets_and_no_test_config(self):
        with tempfile.TemporaryDirectory() as root:
            run = os.path.join(root, CE.RUN_IDS[0])
            os.makedirs(run)
            for name in CE.REQUIRED_FILES:
                with open(os.path.join(run, name), "wb") as fh:
                    fh.write(b"{}")
            with open(os.path.join(run, "config.json"), "w", encoding="utf-8") as fh:
                json.dump({"arm": "q", "enc_kind": "prereg", "seed": 0, "train_games": ["a"],
                           "val_games": ["b"], "total_steps": 2000, "batch": 1024,
                           "precision": "fp32", "attn": "math", "tf32": False}, fh)
            rows = CE.inventory(root, run_ids=[CE.RUN_IDS[0]])
            self.assertEqual(len(rows), 3)
            os.remove(os.path.join(run, "timing.json"))
            with self.assertRaises(FileNotFoundError):
                CE.inventory(root, run_ids=[CE.RUN_IDS[0]])

    def test_validate_config_splits_requires_exact_cache_lists(self):
        index = {"games": [dict(sha1="a", split="train"), dict(sha1="b", split="val")]}
        with tempfile.TemporaryDirectory() as root:
            run = os.path.join(root, CE.RUN_IDS[0])
            os.makedirs(run)
            with open(os.path.join(run, "config.json"), "w", encoding="utf-8") as fh:
                json.dump({"train_games": ["a"], "val_games": ["b"]}, fh)
            CE.validate_config_splits(root, index, run_ids=[CE.RUN_IDS[0]])
            with open(os.path.join(run, "config.json"), "w", encoding="utf-8") as fh:
                json.dump({"train_games": ["a"], "val_games": ["c"]}, fh)
            with self.assertRaises(ValueError):
                CE.validate_config_splits(root, index, run_ids=[CE.RUN_IDS[0]])

    def test_categorical_stats_preserves_other_as_wrong(self):
        logits = torch.tensor([[[0.0, 0.0, 9.0], [0.0, 8.0, 0.0]]])
        targets = torch.tensor([[1, 1]])
        mask = torch.tensor([[True, True]])
        stats = CE.categorical_stats(logits, targets, mask)
        self.assertEqual(stats["n"], 2)
        self.assertEqual(stats["correct"], 1)
        self.assertGreater(stats["nll_sum"], 0)

    def test_paired_summary_rejects_event_count_mismatch(self):
        rows = [
            dict(architecture="prereg_base", family="w0s_ar", game="a", metric="action_error", h=4,
                 variant="oracle_u", n=3, value=0.5),
            dict(architecture="prereg16_items", family="w0s_ar", game="a", metric="action_error", h=4,
                 variant="oracle_u", n=2, value=0.4),
        ]
        with self.assertRaises(ValueError):
            CE.paired_summary(rows)

    def test_aggregate_paired_equal_weights_games_and_horizons(self):
        paired = [
            dict(family="q", game="a", metric="controller_nll", h=7, variant="I_full", n=2, delta=1.0),
            dict(family="q", game="a", metric="controller_nll", h=13, variant="I_full", n=2, delta=3.0),
            dict(family="q", game="b", metric="controller_nll", h=7, variant="I_full", n=9, delta=4.0),
            dict(family="q", game="b", metric="controller_nll", h=13, variant="I_full", n=9, delta=6.0),
        ]
        got = CE.aggregate_paired(paired, bootstrap=100, seed=1)[0]
        self.assertEqual(got["n_games"], 2)
        self.assertEqual(got["delta_mean"], 3.5)
        self.assertLessEqual(got["ci95_low"], got["delta_mean"])
        self.assertGreaterEqual(got["ci95_high"], got["delta_mean"])

    def test_core_evaluators_emit_fixed_horizons_and_direct_event_metrics(self):
        block, game = self._block()
        anchors = {game["sha1"]: np.arange(15, 23, dtype=np.int64)}
        V = DT.Vocab(synth_vocab())
        stats = (torch.zeros(12), torch.ones(12), torch.ones(12), torch.ones(len(TR.DEFAULT_OFFSETS), 12))
        rows = []
        for arm, fn in (("q", CE.eval_q_checkpoint), ("w0s", CE.eval_w0_checkpoint),
                        ("w1l", CE.eval_w1_checkpoint)):
            args = TR.parse_args(["--arm", arm, "--device", "cpu", "--d", "32", "--D", "16",
                                  "--enc-depth", "1", "--hid", "32", "--sigreg-proj", "8"])
            model = TR.build_model(args, V, *stats).eval()
            if arm == "q":
                model.vocab = V
            rows.extend(fn(model, block, V, anchors, "prereg_base", f"run-{arm}", "cpu", batch=8))

        q = [r for r in rows if r["family"] == "q"]
        self.assertEqual({r["h"] for r in q}, {7, 13})
        for family in ("w0s_ar", "w1l"):
            dyn = [r for r in rows if r["family"] == family]
            self.assertEqual({r["h"] for r in dyn}, {4, 8})
            self.assertEqual({r["metric"] for r in dyn}, {"action_error", "action_nll"})
            self.assertTrue(all(r["variant"] == "oracle_u" for r in dyn))

    def test_present_q_uses_probability_mixture_and_fixed_horizons(self):
        block, game = self._block()
        anchors = {game["sha1"]: np.arange(15, 23, dtype=np.int64)}
        V = DT.Vocab(synth_vocab())
        stats = (torch.zeros(12), torch.ones(12), torch.ones(12), torch.ones(len(TR.DEFAULT_OFFSETS), 12))
        q_args = TR.parse_args(["--arm", "q", "--device", "cpu", "--d", "32", "--D", "16",
                                "--enc-depth", "1", "--hid", "32"])
        w_args = TR.parse_args(["--arm", "w0s", "--device", "cpu", "--d", "32", "--D", "16",
                                "--enc-depth", "1", "--hid", "32", "--sigreg-proj", "8"])
        q_model = TR.build_model(q_args, V, *stats).eval()
        q_model.vocab = V
        w_model = TR.build_model(w_args, V, *stats).eval()
        rows = CE.eval_w0_present_q(w_model, q_model, block, V, anchors, "prereg_base", "run-w0",
                                    "cpu", batch=4, K=2, rng_seed=20261121)
        self.assertEqual({r["h"] for r in rows}, {4, 8})
        self.assertEqual({r["metric"] for r in rows}, {"action_error", "action_nll"})
        self.assertTrue(all(r["variant"] == "present_q_mix" for r in rows))
        self.assertTrue(all(r["n"] >= 0 for r in rows))

    def test_load_checkpoint_model_is_strict_and_reuses_embedded_config(self):
        V = DT.Vocab(synth_vocab())
        args = TR.parse_args(["--arm", "q", "--device", "cpu", "--d", "32", "--D", "16",
                              "--enc-depth", "1", "--hid", "32"])
        stats = (torch.zeros(12), torch.ones(12), torch.ones(12), torch.ones(len(args.offsets), 12))
        source = TR.build_model(args, V, *stats)
        source.vocab = V
        cfg = vars(args) | {"train_games": ["a"], "val_games": ["b"], "total_steps": 2000,
                            "batch": 1024, "precision": "fp32", "attn": "math", "tf32": False}
        with tempfile.TemporaryDirectory() as run:
            torch.save({"model": source.state_dict(), "config": cfg}, os.path.join(run, "ckpt.pt"))
            with open(os.path.join(run, "config.json"), "w", encoding="utf-8") as fh:
                json.dump(cfg, fh)
            loaded, loaded_cfg = CE.load_checkpoint_model(run, V, "cpu")
        self.assertEqual(loaded_cfg["arm"], "q")
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(source.state_dict().values(),
                                                             loaded.state_dict().values())))


if __name__ == "__main__":
    unittest.main()
