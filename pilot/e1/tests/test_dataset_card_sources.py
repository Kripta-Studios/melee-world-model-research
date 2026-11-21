"""Regresión de trazabilidad para la tarjeta combinada E0+E1."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import update_dataset_card_sources as U  # noqa: E402


class TestCombinedDatasetSources(unittest.TestCase):
    def test_updates_only_source_and_includes_inherited_e0_tarball(self):
        card = {"n_games": 3, "frames": {"total_unique": 123}, "source": {"stale": True}}
        e0 = {
            "repo": "org/data", "revision": "abc", "accepted": 1,
            "bytes_streamed_total": 10, "saved_bytes": 4, "stop_reason": "max_saved_bytes",
            "reason_counts": {"accepted": 1},
            "tarballs": [{"tarball": "FOX/FOX_diamond-diamond_a1.tar.gz"}],
        }
        e1 = {
            "repo": "org/data", "revision": "abc", "accepted": 2,
            "bytes_streamed_total": 20, "saved_bytes": 8, "stop_reason": "tarballs_exhausted",
            "reason_counts": {"accepted": 2},
            "tarballs": [{"tarball": "FOX/FOX_diamond-diamond_a2.tar.gz"}],
        }
        manifests = ({"old"}, {"new1", "new2"})

        out = U.with_combined_source(card, e0, e1, manifests,
                                     paths=("e0-summary", "e0-manifest", "e0-index",
                                            "e1-summary", "e1-manifest", "e1-index"))

        self.assertEqual(out["frames"], {"total_unique": 123})
        self.assertEqual(out["n_games"], 3)
        self.assertEqual([x["tarball"] for x in out["source"]["tarballs"]], [
            "FOX/FOX_diamond-diamond_a1.tar.gz", "FOX/FOX_diamond-diamond_a2.tar.gz"])
        self.assertEqual(out["source"]["components"]["originating_e0"]["accepted_games"], 1)
        self.assertEqual(out["source"]["components"]["new_e1_download"]["accepted_games"], 2)
        self.assertEqual(out["source"]["accepted_sha1_overlap"], 0)

    def test_rejects_overlap_between_e0_and_new_download(self):
        card = {"n_games": 2, "source": {}}
        summary = {"repo": "org/data", "revision": "abc", "accepted": 1,
                   "bytes_streamed_total": 1, "saved_bytes": 1, "stop_reason": "done",
                   "reason_counts": {"accepted": 1}, "tarballs": []}

        with self.assertRaisesRegex(ValueError, "solapados"):
            U.with_combined_source(card, summary, summary, ({"same"}, {"same"}), paths=("x",) * 6)


if __name__ == "__main__":
    unittest.main()
