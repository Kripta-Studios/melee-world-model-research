"""Synthetic-only tests for the reduced E1 campaign controller."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import unittest
import datetime as dt
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import reduced_campaign_runner as R  # noqa: E402
import generate_reduced_plans as G  # noqa: E402


def dump(path, value):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(value, fh)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


class TestReducedCampaignRunner(unittest.TestCase):
    def test_no_git_checkout_binds_snapshot_via_snapshot_identity_not_files_list(self):
        with tempfile.TemporaryDirectory() as td:
            snapshot = os.path.join(td, "campaign_snapshot.tar")
            with open(snapshot, "wb") as fh:
                fh.write(b"sealed snapshot bytes")
            seal = {"verified_files": [], "snapshot": {
                "path": "campaign_snapshot.tar", "sha256": sha(snapshot),
                "manifest_sha256": "a" * 64}}
            self.assertEqual(R.verify_checkout(seal, td), "sealed_snapshot")

    def test_seal_is_required_and_every_hash_is_verified(self):
        with tempfile.TemporaryDirectory() as td:
            contract = os.path.join(td, "contract.json")
            with open(contract, "wb") as fh:
                fh.write(b'{"admission":{"allowed":true}}\r\n')
            seal = os.path.join(td, "seal.json")
            dump(seal, {"schema": "E1-reduced-predictability-seal-v1", "status": "SEALED",
                        "git_commit": "abc", "code_sha256": "f" * 64,
                        "snapshot": {"sha256": "f" * 64},
                        "bindings": {k: "contract.json" for k in ("contract", "plan", "calibration", "runner")},
                        "files": {"contract.json": hashlib.sha256(
                            b'{"admission":{"allowed":true}}\n').hexdigest()}})

            verified = R.verify_seal(seal, td)
            self.assertEqual(verified["verified_commit"], "abc")
            with open(contract, "a", encoding="utf-8") as fh:
                fh.write("\n")
            with self.assertRaisesRegex(R.GateError, "hash mismatch"):
                R.verify_seal(seal, td)

    def test_runtime_inputs_must_be_members_of_seal(self):
        with tempfile.TemporaryDirectory() as td:
            bound = os.path.join(td, "bound.json")
            arbitrary = os.path.join(td, "arbitrary.json")
            dump(bound, {}); dump(arbitrary, {})
            seal_path = os.path.join(td, "seal.json")
            dump(seal_path, {"schema": "E1-reduced-predictability-seal-v1", "status": "SEALED",
                             "git_commit": "abc", "code_sha256": "f" * 64,
                             "snapshot": {"sha256": "f" * 64},
                             "bindings": {k: "bound.json" for k in ("contract", "plan", "calibration", "runner")},
                             "files": {"bound.json": sha(bound)}})
            seal = R.verify_seal(seal_path, td)
            R.require_sealed_inputs(seal, bound)
            with self.assertRaisesRegex(R.GateError, "not bound"):
                R.require_sealed_inputs(seal, arbitrary)

    def test_calibration_must_match_run_input_hashes(self):
        run = self.run_spec("q0", calibration="q")
        run["input_hashes"] = {"cache_index": "a" * 64, "code": "b" * 64}
        plan = R.validate_plan({"campaign": "x", "cache_splits": ["train", "val"], "runs": [run]})
        R.validate_calibration_bindings(plan, {"rates": {"q": {"seconds_per_step": 1,
                                          "input_hashes": run["input_hashes"]}}})
        with self.assertRaisesRegex(R.GateError, "inputs/hashes differ"):
            R.validate_calibration_bindings(plan, {"rates": {"q": {"seconds_per_step": 1,
                                              "input_hashes": {"code": "c" * 64}}}})

    def test_runpod_launch_requires_fresh_passed_profile_receipt(self):
        with tempfile.TemporaryDirectory() as td:
            receipt = os.path.join(td, "preflight.json")
            dump(receipt, {"status": "PASS", "execution_profile": "runpod-linux-e1-v1",
                           "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat()})
            plan = {"execution_profile": "runpod-linux-e1-v1", "preflight_receipt": receipt}
            digest = R.authorize_execution_profile(
                plan, {"authorized_execution_profiles": ["runpod-linux-e1-v1"]})
            self.assertEqual(digest, sha(receipt))
            dump(receipt, {"status": "FAIL", "execution_profile": "runpod-linux-e1-v1",
                           "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat()})
            with self.assertRaisesRegex(R.GateError, "did not pass"):
                R.authorize_execution_profile(
                    plan, {"authorized_execution_profiles": ["runpod-linux-e1-v1"]})

    def test_runpod_profiling_rejects_expensive_offer_or_missing_authority(self):
        with tempfile.TemporaryDirectory() as td:
            receipt = os.path.join(td, "preflight.json")
            dump(receipt, {"status": "PASS", "execution_profile": "runpod-linux-e1-v1",
                           "gpu": "NVIDIA GeForce RTX 4090", "torch": "2.9.1+cu128",
                           "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat()})
            plan = {"execution_profile": "runpod-linux-e1-v1", "phase_scope": "runpod_profiling",
                    "preflight_receipt": receipt, "expected_gpu": "NVIDIA GeForce RTX 4090",
                    "expected_torch": "2.9.1+cu128", "usd_per_hour": 1.0}
            seal = {"authorized_execution_profiles": ["runpod-linux-e1-v1"]}
            with mock.patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(R.GateError, "AUTHORIZED"):
                R.authorize_execution_profile(plan, seal)
            env = {"RUNPOD_AUTHORIZED": "YES", "RUNPOD_AUTHORIZED_BY": "user",
                   "RUNPOD_NETWORK_VOLUME_ID": "volume", "RUNPOD_ACTUAL_USD_PER_HOUR": "1.01"}
            with mock.patch.dict(os.environ, env, clear=True), self.assertRaisesRegex(R.GateError, "exceeds"):
                R.authorize_execution_profile(plan, seal)

    def test_generator_defines_full_slim_inventory_without_host_paths(self):
        configs = {p: "a" * 64 for v in G.FAMILIES.values() for p in v[1:]}
        configs.update({"pilot/e1/configs/head_frozen_prereg16.json": "a" * 64,
                        "pilot/e1/configs/head_frozen_reduced.json": "a" * 64,
                        "pilot/e1/configs/bc_e2e.json": "a" * 64})
        cost = {"alternative_rate_slowdown_headroom_fraction": .25,
                "rates": {"q": {"seconds_per_step": .1}, "w0": {"seconds_per_step": 1},
                          "w1": {"seconds_per_step": .5}},
                "components": {"alternative_recalibration": {"hours": 1.5},
                               "main": {"arms": {x: {"hours": 10} for x in G.FAMILIES}},
                               "frozen_heads": {"hours": 7.6}, "controls": {"hours": 4.6}}}
        ctx = {"python": "${PYTHON}", "cache": "${E1_CACHE}", "projectiles": "${E1_PROJECTILES}",
               "runs_root": "${E1_RUNS_ROOT}", "execution_profile": "runpod-linux-e1-v1",
               "calibration_profile": "runpod-linux-e1-v1",
               "preflight_receipt": "/workspace/runpod/preflight_receipt.json",
               "calibration_threads": 1, "execution_threads": 1,
               "profiling_stop_seconds": None, "runpod_hourly_usd": None,
               "code_sha256": "b" * 64, "cache_index_sha256": "c" * 64,
               "projectiles_sha256": "d" * 64, "config_hashes": configs, "cost": cost}
        plans = G.plans(ctx)
        self.assertEqual({k: len(v["runs"]) for k, v in plans.items()},
                         {"calibration": 3, "runpod_profiling": 6,
                          "main": 30, "heads": 60, "controls": 35})
        self.assertEqual(plans["calibration"]["phase_budget_hours"], 1.90)
        encoded = json.dumps(plans)
        self.assertNotIn("D:/", encoded)
        self.assertIn("${E1_CACHE}", encoded)

    def test_projection_over_75_stops_before_executor(self):
        plan = R.validate_plan({
            "campaign": "synthetic", "cache_splits": ["train", "val"],
            "runs": [self.run_spec("q0", steps=100, calibration="q")],
        })
        called = []
        decision = R.admission_decision(
            plan, {"q": {"seconds_per_step_upper": 400.0}},
            {"observed_hours": 64.0, "other_planned_hours": 1.0,
             "projected_total_hours": 65.0, "unquantified": [],
             "soft_limit_hours": 75.0, "hard_limit_hours": 80.0,
             "admission": {"allowed": True}}, [])
        outcome = R.run_next(plan, decision, [], launch=True,
                             executor=lambda run: called.append(run))
        self.assertEqual(outcome["status"], "blocked_projection")
        self.assertEqual(called, [])

    def test_calibration_only_gate_does_not_unlock_main_campaign(self):
        cal_run = self.run_spec("cal", steps=2_000, upper_seconds=1_000)
        cal_run["projected_seconds"] = 900
        cal = R.validate_plan({"campaign": "x", "phase_scope": "calibration_only",
                               "phase_budget_hours": 0.30, "cache_splits": ["train", "val"],
                               "runs": [cal_run]})
        contract = {"observed": {"hours": 3.6, "run_dirs": []},
                    "projected_total_hours": 70.0,
                    "components": {"alternative_recalibration": {"hours": 1.5}},
                    "admission": {"allowed": False, "reasons": ["calibration missing"]},
                    "soft_limit_hours": 75, "hard_limit_hours": 80}
        self.assertTrue(R.admission_decision(cal, {}, contract, [])["allowed"])
        self.assertFalse(R.admission_decision({**cal, "phase_scope": "main"}, {}, contract, [])["allowed"])

    def test_next_run_upper_bound_cannot_cross_hard_80(self):
        plan = R.validate_plan({"campaign": "synthetic", "cache_splits": ["train", "val"],
                                "runs": [self.run_spec("q0", upper_seconds=8 * 3600)]})
        decision = R.admission_decision(
            plan, {}, {"observed_hours": 73.0, "other_planned_hours": 0,
                       "projected_total_hours": 73.1, "unquantified": [],
                       "soft_limit_hours": 75, "hard_limit_hours": 80,
                       "admission": {"allowed": True}}, [])
        self.assertFalse(decision["allowed"])
        self.assertIn("hard limit", " ".join(decision["reasons"]))

    def test_resume_skips_completed_run_and_dry_run_never_executes(self):
        plan = R.validate_plan({"campaign": "synthetic", "cache_splits": ["train", "val"],
                                "runs": [self.run_spec("q0"), self.run_spec("q1")]})
        rows = [{"run_id": "q0", "attempt": 1, "status": "completed", "process_seconds": 2.0}]
        decision = R.admission_decision(
            plan, {}, {"observed_hours": 0, "other_planned_hours": 0,
                       "projected_total_hours": 0.1, "unquantified": [],
                       "soft_limit_hours": 75, "hard_limit_hours": 80,
                       "admission": {"allowed": True}}, rows)
        called = []
        outcome = R.run_next(plan, decision, rows, launch=False,
                             executor=lambda run: called.append(run))
        self.assertEqual(outcome["status"], "dry_run")
        self.assertEqual(outcome["next_run_id"], "q1")
        self.assertEqual(called, [])

    def test_receipt_records_exact_samples_and_last_full_batch(self):
        with tempfile.TemporaryDirectory() as td:
            dump(os.path.join(td, "timing.json"), {
                "steps": 4_883, "batch": 1_024, "total_seconds": 12.5,
                "train_seconds": 10.0, "vram_peak_alloc_mb": 222,
                "peak_rss_mb": 333,
            })
            row = R.completed_receipt(self.run_spec("q0"), td, attempt=2,
                                      started_utc="2026-01-01T00:00:00Z",
                                      ended_utc="2026-01-01T00:00:13Z")
            self.assertEqual(row["samples"], 5_000_192)
            self.assertEqual(row["last_batch_size"], 1_024)
            self.assertEqual(row["steps"], 4_883)
            self.assertEqual(row["retry_of"], "q0#1")
            self.assertEqual(len(row["timing_sha256"]), 64)

    def test_plan_rejects_test_access_wrong_stride_and_shell_commands(self):
        bad = self.run_spec("q0")
        bad["command"] += ["--allow-test"]
        with self.assertRaisesRegex(R.PlanError, "test"):
            R.validate_plan({"campaign": "x", "cache_splits": ["train", "val"], "runs": [bad]})
        bad = self.run_spec("q0")
        bad["command"][bad["command"].index("--anchor-stride") + 1] = "8"
        with self.assertRaisesRegex(R.PlanError, "stride"):
            R.validate_plan({"campaign": "x", "cache_splits": ["train", "val"], "runs": [bad]})
        bad = self.run_spec("q0")
        bad["command"] = "python pilot/e1/train.py && echo unsafe"
        with self.assertRaisesRegex(R.PlanError, "argv"):
            R.validate_plan({"campaign": "x", "cache_splits": ["train", "val"], "runs": [bad]})

    @staticmethod
    def run_spec(run_id, steps=4_883, calibration=None, upper_seconds=60.0):
        row = {
            "id": run_id, "arm": "q", "architecture": "prereg", "seed": 0,
            "phase": "paired", "steps": steps, "batch": 1_024,
            "upper_seconds": upper_seconds, "eval_reserve_seconds": 0,
            "command": ["python", "-X", "utf8", "pilot/e1/train.py", "--arm", "q",
                        "--cache", "D:/melee-data/cache/e1_v1_trval", "--max-steps", str(steps),
                        "--batch", "1024", "--anchor-stride", "4", "--precision", "fp32",
                        "--attn", "math", "--data-device", "cpu", "--threads", "1"],
        }
        if calibration:
            row["calibration"] = calibration
        return row


if __name__ == "__main__":
    unittest.main()
