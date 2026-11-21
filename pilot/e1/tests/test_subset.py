"""Regresión del subconjunto anidado preregistrado de train."""
from __future__ import annotations

import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import data as DT  # noqa: E402


class TestSubsetTrain(unittest.TestCase):
    def test_uses_preregistered_bucket_threshold_from_metadata(self):
        repo = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
        metadata = os.path.join(repo, "evidence", "E1", "splits.jsonl")
        with open(metadata, encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh]
        rows = [row for row in rows if not row["excluded"]]
        games = [dict(sha1=row["sha1"], split=row["split_v1_E1"]) for row in rows]

        for frac in (0.1, 0.3, 1.0):
            with self.subTest(frac=frac):
                expected = {row["sha1"] for row in rows if row["bucket"] < 0.606 * frac}
                actual = {game["sha1"] for game in DT.subset_train(games, frac)}
                self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
