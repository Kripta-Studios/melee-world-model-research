"""Guardas finales de E1 con fixtures sintéticos; nunca abre el test real."""
from __future__ import annotations

import hashlib
import copy
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import build_cache as BC  # noqa: E402
import e1common as E  # noqa: E402
import final_eval as FINAL  # noqa: E402
import floors_e1 as FLOORS  # noqa: E402


class TestQSeedAssociation(unittest.TestCase):
    def test_each_present_q_run_gets_q_checkpoint_with_same_seed(self):
        targets = {"w0": {"arm": "w0s", "seed": 0, "eval_variants": ["present_q"]},
                   "w1": {"arm": "w0s", "seed": 1, "eval_variants": ["present_q"]},
                   "bc": {"arm": "bc", "seed": 9, "eval_variants": []}}
        qs = {"q1": {"arm": "q", "seed": 1}, "q0": {"arm": "q", "seed": 0}}
        self.assertEqual(FINAL.associate_q_runs(targets, qs), {"w0": "q0", "w1": "q1"})

    def test_missing_or_duplicate_q_seed_fails_closed(self):
        targets = {"w0": {"arm": "w0s", "seed": 0, "eval_variants": ["present_q"]}}
        with self.assertRaises(ValueError):
            FINAL.associate_q_runs(targets, {})
        with self.assertRaises(ValueError):
            FINAL.associate_q_runs(targets, {"q0a": {"arm": "q", "seed": 0},
                                             "q0b": {"arm": "q", "seed": 0}})


class TestFinalModelPreflight(unittest.TestCase):
    @staticmethod
    def cfg(arm, seed, label, enc_kind="prereg", variants=()):
        return dict(arm=arm, seed=seed, label=label, enc_kind=enc_kind, eval_variants=list(variants), hist=16, k=4,
                    anchor_stride=4, precision="fp32", attn="math", tf32=False, data_frac=1.0,
                    init_encoder="none", batch=1024, max_steps=48828)

    def complete_base(self, q_kind="prereg"):
        targets, qs = {}, {}
        for seed in range(5):
            targets[f"w{seed}"] = self.cfg("w0s", seed, "w0s", variants=("present_q",))
            targets[f"q{seed}"] = self.cfg("q", seed, "q", enc_kind=q_kind)
            qs[f"q{seed}"] = dict(targets[f"q{seed}"])
        return targets, qs

    def test_model_contract_does_not_hardcode_conditional_branches(self):
        targets, qs = self.complete_base()
        result = FINAL.validate_final_model_set(targets, qs)
        self.assertFalse(result["requires_projectiles"])
        FINAL.validate_w0s_q_compatibility(targets, qs, FINAL.associate_q_runs(targets, qs))
        targets.pop("w4")
        FINAL.validate_final_model_set(targets, qs)  # completitud de puertas se fija en final_run_plan

    def test_single_exploratory_run_is_rejected(self):
        targets, qs = self.complete_base()
        targets["diag"] = self.cfg("w0s_direct", 0, "experimental_diagnostic")
        with self.assertRaises(ValueError):
            FINAL.validate_final_model_set(targets, qs)

    def test_prereg16_requires_hashed_projectile_sidecar(self):
        targets, qs = self.complete_base(q_kind="prereg16")
        result = FINAL.validate_final_model_set(targets, qs)
        self.assertTrue(result["requires_projectiles"])
        with self.assertRaises(ValueError):
            FINAL.validate_cache_model_contract({"fields": {"action": "i2"}}, True)
        FINAL.validate_cache_model_contract({"fields": {"action": "i2", "projectiles": "f4[N,4,7]"}}, True)

    def test_mixed_w0s_and_q_encoder_contract_fails_before_access(self):
        targets, qs = self.complete_base(q_kind="prereg16")
        with self.assertRaises(ValueError):
            FINAL.validate_w0s_q_compatibility(targets, qs, FINAL.associate_q_runs(targets, qs))

    def test_frozen_run_plan_binds_exact_runs_seeds_hashes_and_sample_budget(self):
        targets, _ = self.complete_base()
        samples = 48828 * 1024
        layout = dict(index_sha256="c" * 64, layout_sha256="d" * 64, train_layout_sha256="e" * 64,
                      n_train_games=2, n_val_games=1)
        plan = dict(schema="E1-final-run-plan-v1", independent_test_plan_sha256_lf=FINAL.IT.PLAN_HASH_LF,
                    train_vocab=dict(path="synthetic", sha256="b" * 64),
                    train_layout=dict(layout),
                    groups=[
                        dict(role="G1-dyn", status="active", arm="w0s", label="w0s",
                             required_seeds=list(range(5)), required_samples=samples,
                             runs=[dict(run=f"w{s}", seed=s, checkpoint_sha256="a" * 64) for s in range(5)]),
                        dict(role="G1-q", status="active", arm="q", label="q",
                             required_seeds=list(range(5)), required_samples=samples,
                             runs=[dict(run=f"q{s}", seed=s, checkpoint_sha256="a" * 64) for s in range(5)]),
                    ], omitted_conditionals=[dict(role="G1-jepa", reason="puerta condicional no activada")])
        hashes = {run: "a" * 64 for run in targets}

        got = FINAL.validate_final_run_plan(plan, targets, hashes, "b" * 64, layout)
        self.assertEqual(got["active_roles"], ["G1-dyn", "G1-q"])

        smoke = {run: dict(cfg) for run, cfg in targets.items()}
        smoke["w0"]["max_steps"] = 300
        with self.assertRaises(ValueError):
            FINAL.validate_final_run_plan(plan, smoke, hashes, "b" * 64, layout)

        arbitrary = copy.deepcopy(targets)
        arbitrary["w4"]["seed"] = 7
        arbitrary_plan = copy.deepcopy(plan)
        dyn = arbitrary_plan["groups"][0]
        dyn["required_seeds"][-1] = 7
        dyn["runs"][-1]["seed"] = 7
        with self.assertRaises(ValueError):
            FINAL.validate_final_run_plan(arbitrary_plan, arbitrary, hashes, "b" * 64, layout)

        exploratory = copy.deepcopy(targets)
        exploratory["w0"]["enc_kind"] = "prereg16"
        with self.assertRaises(ValueError):
            FINAL.validate_final_run_plan(plan, exploratory, hashes, "b" * 64, layout)

    def test_effective_cache_must_equal_frozen_train_layout(self):
        expected = [dict(sha1="a" * 40, split="train", stage=2, start=0, n=10)]
        index = dict(fields={"action": "i2"}, frozen_vocab_sha256="b" * 64,
                     games=[dict(expected[0])])
        FINAL.validate_cache_model_contract(index, False, "b" * 64, expected)
        index["games"][0]["n"] = 9
        with self.assertRaises(ValueError):
            FINAL.validate_cache_model_contract(index, False, "b" * 64, expected)

    def test_anc_requires_hashed_val_evidence_with_delta_above_threshold(self):
        targets, _ = self.complete_base()
        samples = 48828 * 1024
        for seed in range(5):
            targets[f"w{seed}"]["arm"] = "w0s_direct"
            targets[f"w{seed}"]["label"] = "anc"
        layout = dict(index_sha256="c" * 64, layout_sha256="d" * 64, train_layout_sha256="e" * 64,
                      n_train_games=2, n_val_games=1)
        hashes = {run: "a" * 64 for run in targets}
        with tempfile.TemporaryDirectory() as tmp:
            evidence = os.path.join(tmp, "selection.json")
            FINAL.IT.write_json(evidence, dict(winner="anc", delta=0.01, threshold=0.02))
            plan = dict(schema="E1-final-run-plan-v1",
                        independent_test_plan_sha256_lf=FINAL.IT.PLAN_HASH_LF,
                        train_vocab=dict(path="synthetic", sha256="b" * 64), train_layout=dict(layout),
                        groups=[
                            dict(role="G1-dyn", status="active", arm="w0s_direct", label="anc",
                                 required_seeds=list(range(5)), required_samples=samples,
                                 runs=[dict(run=f"w{s}", seed=s, checkpoint_sha256="a" * 64)
                                       for s in range(5)]),
                            dict(role="G1-q", status="active", arm="q", label="q",
                                 required_seeds=list(range(5)), required_samples=samples,
                                 runs=[dict(run=f"q{s}", seed=s, checkpoint_sha256="a" * 64)
                                       for s in range(5)])],
                        w0s_selection=dict(winner="anc", evidence_path=evidence,
                                           evidence_sha256=FINAL.IT.sha256_file(evidence)))
            with self.assertRaises(ValueError):
                FINAL.validate_final_run_plan(plan, targets, hashes, "b" * 64, layout)
            FINAL.IT.write_json(evidence, dict(winner="anc", delta=0.03, threshold=0.02))
            plan["w0s_selection"]["evidence_sha256"] = FINAL.IT.sha256_file(evidence)
            FINAL.validate_final_run_plan(plan, targets, hashes, "b" * 64, layout)

    def test_state_dict_is_built_and_loaded_before_any_cache_is_needed(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = os.path.join(tmp, "run")
            os.makedirs(run)
            cfg = vars(FINAL.T.parse_args(["--arm", "q", "--device", "cpu", "--max-steps", "300"]))
            FINAL.torch.save(dict(config=cfg, model={}), os.path.join(run, "ckpt.pt"))
            vocab = os.path.join(tmp, "vocab.json")
            FINAL.IT.write_json(vocab, dict(actions=[0], sticks=[80 * 161 + 80], csticks=[80 * 161 + 80]))
            with self.assertRaises(RuntimeError):
                FINAL.preflight_load_all_models([run], vocab)


class TestBuildCacheSealGuard(unittest.TestCase):
    def test_build_cache_cli_cannot_open_test_without_sealed_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(E.TestSplitAccess):
                BC.main(["--out", os.path.join(tmp, "cache"), "--splits", "train,test", "--allow-test"])

    def test_test_cache_requires_frozen_checkpoint_paths(self):
        with self.assertRaises(E.TestSplitAccess):
            BC.verify_test_access(["train", "test"], allow_test=True, frozen_checkpoints=[])

    def test_old_test_cache_stays_retired_even_with_frozen_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = os.path.join(tmp, "ckpt.pt")
            seal = os.path.join(tmp, "frozen_models.sha256")
            with open(checkpoint, "wb") as fh:
                fh.write(b"synthetic checkpoint")
            digest = hashlib.sha256(b"synthetic checkpoint").hexdigest()
            with open(seal, "w", encoding="utf-8") as fh:
                fh.write(f"{digest}  {checkpoint}\n")

            with self.assertRaises(E.TestSplitAccess):
                BC.verify_test_access(["test"], allow_test=True, frozen_checkpoints=[checkpoint], frozen_file=seal)
            with open(checkpoint, "ab") as fh:
                fh.write(b" changed")
            with self.assertRaises(E.TestSplitAccess):
                BC.verify_test_access(["test"], allow_test=True, frozen_checkpoints=[checkpoint], frozen_file=seal)

    def test_duplicate_seal_entry_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = os.path.join(tmp, "ckpt.pt")
            seal = os.path.join(tmp, "frozen_models.sha256")
            with open(checkpoint, "wb") as fh:
                fh.write(b"synthetic checkpoint")
            digest = hashlib.sha256(b"synthetic checkpoint").hexdigest()
            with open(seal, "w", encoding="utf-8") as fh:
                fh.write(f"{digest}  {checkpoint}\n{digest}  {checkpoint}\n")
            with self.assertRaises(ValueError):
                E.verify_frozen_checkpoints([checkpoint], seal)

    def test_bad_seal_still_fails_under_python_optimized_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = os.path.join(tmp, "ckpt.pt")
            seal = os.path.join(tmp, "frozen_models.sha256")
            with open(checkpoint, "wb") as fh:
                fh.write(b"synthetic checkpoint")
            with open(seal, "w", encoding="utf-8") as fh:
                fh.write(f"{'0' * 64}  {checkpoint}\n")
            code = ("import sys; sys.path.insert(0, r'pilot/e1'); import e1common as E; "
                    f"E.verify_frozen_checkpoints([r'{checkpoint}'], r'{seal}')")
            proc = subprocess.run([sys.executable, "-O", "-c", code], cwd=E.REPO, capture_output=True)
            self.assertNotEqual(proc.returncode, 0)


class TestFloorsSealGuard(unittest.TestCase):
    def test_floors_cli_cannot_open_test_without_sealed_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(E.TestSplitAccess):
                FLOORS.main(["--cache", os.path.join(tmp, "cache"), "--eval-split", "test", "--allow-test"])


if __name__ == "__main__":
    unittest.main()
