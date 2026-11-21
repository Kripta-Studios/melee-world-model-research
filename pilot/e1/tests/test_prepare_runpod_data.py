"""Tests sintéticos del constructor de datos RunPod; nunca leen test real."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).parents[1] / "runpod" / "prepare_data.py"
SPEC = importlib.util.spec_from_file_location("prepare_runpod_data", SCRIPT)
RP = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RP)


class TestPrepareRunpodData(unittest.TestCase):
    def fixture(self, root: Path, second_split="val"):
        base, items = root / "base", root / "items"
        base.mkdir(); items.mkdir()
        games = [dict(sha1="a" * 40, split="train", stage=2, start=0, n=2,
                      source_dir="C:/private/train"),
                 dict(sha1="b" * 40, split=second_split, stage=3, start=2, n=1,
                      source_dir="C:/private/reserved")]
        idx = dict(games=games, n_rows=3, split_key="synthetic", split_name="synthetic",
                   splits=["train", second_split], contains_test=(second_split == "test"),
                   fields={"action": "i2"}, parsed_dirs=["C:/private/train"])
        for directory in (base, items):
            (directory / "index.json").write_text(json.dumps(idx), encoding="utf-8")
        np.save(base / "action.npy", np.zeros((3, 2), dtype="i2"))
        np.save(items / "projectiles.npy", np.zeros((3, 4, 7), dtype="f4"))
        (base / "vocab.json").write_text(
            json.dumps({"actions": [0], "sticks": [0], "csticks": [0]}), encoding="utf-8")
        return base, items

    def lock(self, base: Path, items: Path):
        index = RP.read_index(base / "index.json")
        arrays = RP.array_descriptors(base, index["fields"])
        vocab = json.loads((base / "vocab.json").read_text())
        projectile = np.load(items / "projectiles.npy", mmap_mode="r")
        return dict(schema="E1-runpod-source-lock-v1",
                    base_index_sha256=RP.sha256_file(base / "index.json"),
                    projectile_index_sha256=RP.sha256_file(items / "index.json"),
                    game_identity_sha256=hashlib.sha256(RP.canonical_json(RP.game_identity(index))).hexdigest(),
                    base_arrays_digest=RP.descriptor_digest(arrays),
                    vocab_sha256=RP.sha256_file(base / "vocab.json"),
                    projectiles_sha256=RP.sha256_file(items / "projectiles.npy"), n_rows=index["n_rows"],
                    n_train_games=sum(g["split"] == "train" for g in index["games"]),
                    n_val_games=sum(g["split"] == "val" for g in index["games"]),
                    split_key=index["split_key"], split_name=index["split_name"],
                    vocab_sizes={key: len(vocab[key]) for key in ("actions", "sticks", "csticks")},
                    projectiles_dtype=str(projectile.dtype), projectiles_shape=list(projectile.shape))

    def test_compressed_restore_whitelist_and_sanitized_equivalence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); base, items = self.fixture(root)
            out, evidence = root / "bundle", root / "evidence.json"
            manifest = RP.prepare(base, items, out, evidence, self.lock(base, items))
            self.assertTrue((out / "e1_full_trval_data.tar.zst").is_file())
            self.assertTrue(json.loads(evidence.read_text())["restore_verified"])
            self.assertTrue(manifest["index_equivalence"]["exact_game_identity"])
            with tarfile.open(out / "e1_full_trval_data.tar") as tf:
                payload = json.load(tf.extractfile("e1_full_trval/index.json"))
                self.assertNotIn("parsed_dirs", payload)
                self.assertNotIn("source_dir", payload["games"][0])

    def test_changed_source_or_test_split_fails_before_tar(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); base, items = self.fixture(root)
            lock = self.lock(base, items)
            lock["n_rows"] += 1
            with self.assertRaises(ValueError):
                RP.prepare(base, items, root / "bundle", root / "evidence.json", lock)
            self.assertFalse((root / "bundle" / "e1_full_trval_data.tar").exists())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); base, items = self.fixture(root, "test")
            with self.assertRaises(ValueError):
                RP.prepare(base, items, root / "bundle", root / "evidence.json", self.lock(base, items))


if __name__ == "__main__":
    unittest.main()
