from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import tarfile
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import acquire_independent_test as AIT  # noqa: E402


class IndependentTestAcquisition(unittest.TestCase):
    def test_scan_keeps_only_eligible_candidate_without_member_name(self):
        with tempfile.TemporaryDirectory() as td:
            archive = os.path.join(td, "fixture.tar.gz")
            payload = b"eligible-3"  # SHA1 bucket 0.7585, fixed independently.
            with tarfile.open(archive, "w:gz") as tf:
                for name, data in (("private/player-tag.slp", payload), ("notes.txt", b"ignored")):
                    info = tarfile.TarInfo(name)
                    info.size = len(data)
                    tf.addfile(info, io.BytesIO(data))

            def classify(data):
                self.assertEqual(data, payload)
                return {"reason": None, "stage": 31, "start_seed": 123, "version": "3.16.0"}

            def parse(path):
                self.assertEqual(os.path.basename(path), "2b028c9a325a49b601fe83761b8f7cca4556a9de.slp")
                arrs = {"frame_id": np.arange(700, dtype=np.int32),
                        "pos_x": np.zeros((700, 2), dtype=np.float32)}
                meta = {"sha1": "2b028c9a325a49b601fe83761b8f7cca4556a9de", "start_seed": 123,
                        "n_frames": 700, "stage": 31, "slippi_version": "3.16.0"}
                return arrs, meta

            rows = AIT.scan_archive(
                archive, "FOX/fixture.tar.gz", "a" * 40, {31},
                os.path.join(td, "slp"), os.path.join(td, "parsed"),
                classify_fn=classify, parse_fn=parse,
                prefix_hash_fn=lambda arrs, n: "f" * 64,
            )

            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row["member_index"], 0)
            self.assertEqual(row["member_path_sha256"], hashlib.sha256(b"private/player-tag.slp").hexdigest())
            self.assertNotIn("member", row)
            self.assertEqual(row["prefix_hash"], "f" * 64)
            self.assertTrue(row["eligible"])
            npz = os.path.join(td, "parsed", row["sha1"] + ".npz")
            self.assertTrue(os.path.isfile(npz))
            with np.load(npz, allow_pickle=False) as z:
                self.assertEqual(json.loads(str(z["meta_json"].item()))["stage"], 31)


if __name__ == "__main__":
    unittest.main()
