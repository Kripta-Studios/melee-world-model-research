"""Regresiones de la exportación opcional de proyectiles de E1."""
from __future__ import annotations

import os
import sys
import unittest
import json

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import build_cache as BC  # noqa: E402


class TestProjectileExtraction(unittest.TestCase):
    def test_remaps_physical_p2_p4_owners_to_model_slots(self):
        z = {
            "meta_json": np.array(json.dumps({"ports": [1, 3]})),
            "frame_id": np.array([0], dtype=np.int32),
            "item_row": np.array([0, 0, 0], dtype=np.int32),
            "item_owner": np.array([1, 3, 0], dtype=np.int8),
            "item_spawn_id": np.array([10, 11, 12], dtype=np.uint32),
            "item_type": np.array([54, 54, 54], dtype=np.uint16),
            "item_pos_x": np.array([1, 2, 3], dtype=np.float32),
            "item_pos_y": np.array([4, 5, 6], dtype=np.float32),
            "item_vel_x": np.array([7, 8, 9], dtype=np.float32),
            "item_vel_y": np.array([10, 11, 12], dtype=np.float32),
        }

        got, stats = BC.extract_projectiles(z)

        self.assertEqual(got[0, :2, 1].tolist(), [0.0, 1.0])
        self.assertTrue((got[0, 2:] == 0).all())
        self.assertEqual(stats["active"], 2)
        self.assertEqual(stats["ignored_unowned"], 1)

    def test_aligns_playable_frames_filters_stage_items_and_caps_four_slots(self):
        # Las filas 0 y 1 son cuenta atrás. En la fila jugable 2 hay un objeto
        # del escenario (owner=-1) y cinco proyectiles; se conservan los cuatro
        # spawn_id menores en orden estable.
        z = {
            "frame_id": np.array([-2, -1, 0, 1], dtype=np.int32),
            "item_row": np.array([0, 2, 2, 2, 2, 2, 2, 3], dtype=np.int32),
            "item_owner": np.array([0, -1, 1, 0, 1, 0, 1, 0], dtype=np.int8),
            "item_spawn_id": np.array([9, 99, 14, 11, 13, 10, 12, 20], dtype=np.uint32),
            "item_type": np.array([54, 210, 14, 11, 13, 10, 12, 20], dtype=np.uint16),
            "item_pos_x": np.array([90, 990, 14, 11, 13, 10, 12, 20], dtype=np.float32),
            "item_pos_y": np.array([91, 991, 24, 21, 23, 20, 22, 30], dtype=np.float32),
            "item_vel_x": np.array([92, 992, 34, 31, 33, 30, 32, 40], dtype=np.float32),
            "item_vel_y": np.array([93, 993, 44, 41, 43, 40, 42, 50], dtype=np.float32),
        }

        got, stats = BC.extract_projectiles(z)

        self.assertEqual(got.shape, (2, 4, 7))
        self.assertEqual(got[0].tolist(), [
            [1.0, 0.0, 10.0, 10.0, 20.0, 30.0, 40.0],
            [1.0, 0.0, 11.0, 11.0, 21.0, 31.0, 41.0],
            [1.0, 1.0, 12.0, 12.0, 22.0, 32.0, 42.0],
            [1.0, 1.0, 13.0, 13.0, 23.0, 33.0, 43.0],
        ])
        self.assertEqual(got[1, 0].tolist(), [1.0, 0.0, 20.0, 20.0, 30.0, 40.0, 50.0])
        self.assertTrue((got[1, 1:] == 0).all())
        self.assertEqual(stats, {"active": 5, "frames_with_projectiles": 2, "dropped": 1,
                                 "ignored_unowned": 1})

    def test_missing_item_arrays_yields_zero_padded_frames(self):
        got, stats = BC.extract_projectiles({"frame_id": np.array([-1, 0, 1], dtype=np.int32)})

        self.assertEqual(got.shape, (2, 4, 7))
        self.assertTrue((got == 0).all())
        self.assertEqual(stats["active"], 0)


class TestReferenceCacheGuard(unittest.TestCase):
    def test_rejects_same_count_with_different_game_hash(self):
        selected = [dict(sha1="a" * 40, split="train", n=3)]
        reference = [dict(sha1="b" * 40, split="train", n=3)]

        with self.assertRaisesRegex(AssertionError, "no coinciden"):
            BC.assert_reference_games(selected, reference)

    def test_accepts_exact_hash_split_and_frame_count_sequence(self):
        games = [dict(sha1="a" * 40, split="train", n=3),
                 dict(sha1="b" * 40, split="val", n=4)]

        BC.assert_reference_games(games, [dict(g) for g in games])


if __name__ == "__main__":
    unittest.main()
