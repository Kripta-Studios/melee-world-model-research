"""Tests for the conservative E1 cost admission guard."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import cost_viability as CV  # noqa: E402


def make_run(root, name, total, steps, freeze=False):
    run = os.path.join(root, name)
    os.mkdir(run)
    with open(os.path.join(run, "timing.json"), "w") as fh:
        json.dump({"total_seconds": total, "train_seconds": total * 0.9, "steps": steps,
                   "step_ms_mean_overall": 1.0}, fh)
    with open(os.path.join(run, "config.json"), "w") as fh:
        json.dump({"device": "cuda", "freeze_encoder": freeze,
                   "init_encoder": "D:/pretrain" if freeze else "none",
                   "cache": "D:/cache/e1_v1_trval", "no_eval": True,
                   "val_every_frac": 0.1}, fh)
    return run


class CostViability(unittest.TestCase):
    def test_partial_ledger_rows_remain_unquantified_not_zero(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "compute.jsonl")
            with open(path, "w") as fh:
                fh.write(json.dumps({"run_dir": "D:/done", "run": "done", "process_seconds": 3600}) + "\n")
                fh.write(json.dumps({"run_dir": "D:/partial", "run": "partial",
                                     "process_seconds": None}) + "\n")
            got = CV.observed_union(path, [])
            self.assertEqual(got["hours"], 1.0)
            self.assertEqual(got["unquantified_records"], ["partial"])

    def test_reduced_contract_inventory_is_read_literally(self):
        repo = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
        contract = CV.load(os.path.join(repo, "evidence", "E1", "reduced_predictability", "contract.json"))
        inv = CV.reduced_inventory(contract)
        self.assertEqual(inv["main_runs"], 30)
        self.assertEqual(inv["steps_per_main_run"], 4_883)
        self.assertEqual(inv["frozen_head_runs"], 60)
        self.assertEqual(inv["control_runs"], 35)

    def test_unsealed_reduced_contract_never_admits_gpu(self):
        contract = {"status": "PROPOSED_UNSEALED_DO_NOT_EXECUTE",
                    "training": {"families": ["q", "w0", "w1"], "seeds": list(range(5)),
                                 "main_runs": 30, "steps_per_run": 100},
                    "recalibration": {"families": ["q", "w0", "w1"], "steps": 10},
                    "heads_and_controls": {"frozen_heads": {"runs": 60, "steps": 20},
                                           "bc_e0_runs": 5, "erand_runs": 30},
                    "initial_budget_hours": {"frozen_heads_EST": 7.6, "controls_EST": 4.6,
                                             "evaluation_bootstrap_reserve": 8,
                                             "failure_thermal_reserve": 8},
                    "stops": {"projection_stop_hours": 75, "absolute_cap_hours": 80}}
        rates = {k: {"seconds_per_step": 1.0} for k in ("q", "w0", "w1")}
        got = CV.project_reduced_contract(contract, rates, observed_hours=3, alternative_rates={})
        self.assertEqual(got["inventory"]["frozen_head_runs"], 60)
        self.assertIn("alternative_rate_slowdown_headroom_fraction", got)
        self.assertFalse(got["admission"]["allowed"])
        self.assertIn("not sealed", " ".join(got["admission"]["reasons"]))

    def test_rate_uses_total_process_time_not_timed_step_window(self):
        with tempfile.TemporaryDirectory() as td:
            run = make_run(td, "q_20261121-120000", total=400, steps=2000)
            rate = CV.measured_rate(run, min_steps=1000)
            self.assertEqual(rate["seconds_per_step"], 0.2)
            self.assertEqual(rate["basis"], "timing.json.total_seconds / steps")

    def test_reduced_core_alone_closes_admission_above_soft_limit(self):
        rates = {"q": {"seconds_per_step": 0.2}, "w0": {"seconds_per_step": 1.7},
                 "w1": {"seconds_per_step": 0.85}}
        out = CV.project(rates, observed_hours=2, model_steps=29_297, seeds=5,
                         head_rates={}, soft_limit=75, hard_limit=80)
        self.assertGreater(out["known_lower_bound_hours"], 75)
        self.assertFalse(out["admission"]["allowed"])
        self.assertIn("soft limit", " ".join(out["admission"]["reasons"]))

    def test_frozen_head_calibration_includes_encoder_forward_and_all_heads(self):
        with tempfile.TemporaryDirectory() as td:
            bc = make_run(td, "bc_20261121-120000", total=100, steps=1000, freeze=True)
            q = make_run(td, "q_20261121-120100", total=200, steps=1000, freeze=True)
            rates = {"q": {"seconds_per_step": 0.1}, "w0": {"seconds_per_step": 0.1},
                     "w1": {"seconds_per_step": 0.1}}
            heads = {"bc": CV.measured_head_rate(bc), "q": CV.measured_head_rate(q)}
            out = CV.project(rates, 0, 100, 1, heads, 75, 80, head_steps=10)
            # 16 BC + 10 q + 10 Vhat conservatively proxied by max(q, BC).
            self.assertAlmostEqual(out["components"]["frozen_heads"]["hours"],
                                   (16 * 10 * 0.1 + 10 * 10 * 0.2 + 10 * 10 * 0.2) / 3600)
            self.assertTrue(heads["bc"]["encoder_forward_included"])


if __name__ == "__main__":
    unittest.main()
