"""Tests for the regenerable E1 GPU compute ledger."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import update_compute_log as U  # noqa: E402


class TestComputeLog(unittest.TestCase):
    def test_inventory_extracts_measured_time_gpu_and_vram(self):
        with tempfile.TemporaryDirectory() as td:
            run = os.path.join(td, "q_s2_20261121-174207")
            os.mkdir(run)
            with open(os.path.join(run, "config.json"), "w") as fh:
                json.dump({"arm": "q", "name": "q_s2", "label": "q", "seed": 2,
                           "device": "cuda", "cache": "D:/cache", "runs_root": td,
                           "max_steps": 300, "batch": 128, "lr": 0.001,
                           "anchor_stride": 4, "regime": "mix", "eval_regimes": ["I_full"],
                           "precision": "fp32", "attn": "math", "log_every": 50,
                           "enc_kind": "prereg", "env": {"gpu": "GPU X"}}, fh)
            with open(os.path.join(run, "timing.json"), "w") as fh:
                json.dump({"total_seconds": 83.5, "train_seconds": 63.0, "steps": 300,
                           "vram_peak_alloc_mb": 168.0, "vram_peak_reserved_mb": 226.0}, fh)

            row = U.inventory_run(run, "paired_q")

            self.assertEqual(row["status"], "completed")
            self.assertEqual(row["start_utc"], "2026-11-21T16:42:07Z")
            self.assertEqual(row["end_utc"], "2026-11-21T16:43:30.500000Z")
            self.assertEqual(row["process_seconds"], 83.5)
            self.assertEqual(row["gpu"], "GPU X")
            self.assertEqual(row["peak_vram_alloc_mib"], 168.0)
            self.assertIn("timing.json", row["time_source"]["artifact"])
            self.assertEqual(row["command_source"], "reconstructed_from_config.json")

    def test_upsert_preserves_old_rows_unknown_fields_and_has_no_duplicates(self):
        old = [{"id": "keep", "run_dir": "X:/old", "manual_note": "retain"},
               {"id": "same", "run_dir": "D:/run", "manual_note": "retain", "status": "active"}]
        new = [{"id": "same", "run_dir": "D:/run", "status": "completed", "process_seconds": 10}]

        got = U.upsert_rows(old, new)

        self.assertEqual([r["id"] for r in got], ["keep", "same"])
        same = next(r for r in got if r["id"] == "same")
        self.assertEqual(same["status"], "completed")
        self.assertEqual(same["manual_note"], "retain")

    def test_partial_without_timing_does_not_claim_process_duration_or_quota(self):
        with tempfile.TemporaryDirectory() as td:
            run = os.path.join(td, "broken_20261121-142605")
            os.mkdir(run)
            with open(os.path.join(run, "train_log.jsonl"), "w") as fh:
                fh.write("{}\n")

            row = U.inventory_run(run, "prior_dev")

            self.assertEqual(row["status"], "partial_artifacts")
            self.assertIsNone(row["process_seconds"])
            self.assertIsNone(row["end_utc"])
            self.assertIsNone(row["peak_vram_alloc_mib"])
            self.assertIn("not available", row["time_source"]["kind"])


if __name__ == "__main__":
    unittest.main()
