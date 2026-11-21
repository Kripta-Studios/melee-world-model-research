from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "runpod"))
sys.path.insert(0, os.path.dirname(HERE))

import runpod_bundle as RB  # noqa: E402
import e1common as E  # noqa: E402


def write_json(path, value):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(value, fh, sort_keys=True)
        fh.write("\n")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(4096), b""):
            h.update(chunk)
    return h.hexdigest()


class RunPodBundleGuard(unittest.TestCase):
    def test_transport_scripts_bind_snapshot_to_seal_and_use_profiling_default(self):
        repo = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
        with open(os.path.join(repo, ".gitattributes"), encoding="utf-8") as fh:
            attributes = fh.read()
        self.assertIn(".gitattributes text eol=lf", attributes)
        self.assertIn("pilot/e1/runpod/*.sh text eol=lf", attributes)
        with open(os.path.join(repo, "pilot/e1/runpod/common.sh"), encoding="utf-8") as fh:
            common = fh.read()
        self.assertIn("require_snapshot_matches_seal()", common)
        self.assertIn("seal_runpod_profiling.json", common)
        for name in ("upload_s3.sh", "sync.sh"):
            with open(os.path.join(repo, "pilot/e1/runpod", name), encoding="utf-8") as fh:
                script = fh.read()
            self.assertIn("archive_runpod_profiling", script)
            self.assertNotIn("archive_calibration", script)
            self.assertIn('require_snapshot_matches_seal "$SEAL" "$SNAPSHOT" "$SNAPSHOT_MANIFEST"', script)
        with open(os.path.join(repo, "pilot/e1/runpod/upload_s3.sh"), encoding="utf-8") as fh:
            self.assertIn("RUNPOD_PRELOAD_RECEIPT", fh.read())

    def test_trainval_opening_guard_does_not_depend_on_holdout_module(self):
        with tempfile.TemporaryDirectory() as td:
            marker = os.path.join(td, "independent_test_opening.json")
            E.assert_test_unopened(marker)
            write_json(marker, {"schema": "opened"})
            with self.assertRaises(E.TestSplitAccess):
                E.assert_test_unopened(marker)

    def fixture(self, td):
        cache = os.path.join(td, "cache")
        items = os.path.join(td, "items")
        os.makedirs(cache)
        os.makedirs(items)
        index = {"games": [
            {"sha1": "a" * 40, "split": "train", "start": 0, "n": 2},
            {"sha1": "b" * 40, "split": "val", "start": 2, "n": 1},
        ]}
        write_json(os.path.join(cache, "index.json"), index)
        write_json(os.path.join(cache, "vocab.json"), {"action": [0, 1]})
        np.save(os.path.join(items, "projectiles.npy"), np.zeros((3, 4, 7), dtype=np.float32))
        contract = {
            "schema": "E1-reduced-predictability-contract-v1",
            "status": "PROPOSED_UNSEALED_DO_NOT_EXECUTE",
            "data": {
                "index_sha256": sha256(os.path.join(cache, "index.json")),
                "vocab_sha256": sha256(os.path.join(cache, "vocab.json")),
                "train_games": 1, "val_games": 1, "test_games": 0,
                "projectiles": {"sha256": sha256(os.path.join(items, "projectiles.npy")),
                                "shape": [3, 4, 7]},
            },
        }
        contract_path = os.path.join(td, "contract.json")
        write_json(contract_path, contract)
        return cache, os.path.join(items, "projectiles.npy"), contract_path

    def test_payload_requires_exact_hashes_counts_shape_and_no_test(self):
        with tempfile.TemporaryDirectory() as td:
            cache, projectiles, contract = self.fixture(td)
            result = RB.validate_payload(cache, projectiles, contract)
            self.assertEqual(result["split_counts"], {"train": 1, "val": 1, "test": 0})
            self.assertFalse(result["contains_test"])

            index_path = os.path.join(cache, "index.json")
            with open(index_path, encoding="utf-8") as fh:
                index = json.load(fh)
            index["games"].append({"sha1": "c" * 40, "split": "test", "start": 3, "n": 1})
            write_json(index_path, index)
            with self.assertRaisesRegex(RB.GuardError, "test|hash"):
                RB.validate_payload(cache, projectiles, contract)

    def test_seal_requires_schema_status_commit_code_hash_and_file_mapping(self):
        with tempfile.TemporaryDirectory() as td:
            contract = os.path.join(td, "contract.json")
            write_json(contract, {"scope": "train-val"})
            seal = os.path.join(td, "seal.json")
            write_json(seal, {
                "schema": "E1-reduced-predictability-seal-v1", "status": "SEALED",
                "git_commit": "a" * 40, "code_sha256": "b" * 64,
                "sealed_utc": "2026-11-21T00:00:00Z", "authorized_by": "user",
                "authorized_execution_profiles": ["runpod-linux-e1-v1"],
                "cpu_validation": {"status": "PASS"},
                "files": {"contract.json": sha256(contract)},
            })
            self.assertEqual(RB.verify_campaign_seal(td, seal)["git_commit"], "a" * 40)
            with open(seal, encoding="utf-8") as fh:
                invalid = json.load(fh)
            invalid.pop("authorized_execution_profiles")
            write_json(seal, invalid)
            with self.assertRaisesRegex(RB.GuardError, "profile"):
                RB.verify_campaign_seal(td, seal)
            invalid["authorized_execution_profiles"] = ["runpod-linux-e1-v1"]
            write_json(seal, invalid)
            with open(contract, "a", encoding="utf-8") as fh:
                fh.write("\n")
            with self.assertRaisesRegex(RB.GuardError, "hash mismatch"):
                RB.verify_campaign_seal(td, seal)

    def test_seal_text_hash_is_portable_across_crlf_checkout(self):
        with tempfile.TemporaryDirectory() as td:
            source = os.path.join(td, "portable.py")
            with open(source, "wb") as fh:
                fh.write(b"first\r\nsecond\r\n")
            seal = os.path.join(td, "seal.json")
            write_json(seal, {
                "schema": "E1-reduced-predictability-seal-v1", "status": "SEALED",
                "git_commit": "a" * 40, "code_sha256": "b" * 64,
                "sealed_utc": "2026-11-21T00:00:00Z", "authorized_by": "user",
                "authorized_execution_profiles": ["runpod-linux-e1-v1"],
                "cpu_validation": {"status": "PASS"},
                "files": {"portable.py": hashlib.sha256(b"first\nsecond\n").hexdigest()},
            })
            self.assertEqual(RB.verify_campaign_seal(td, seal)["git_commit"], "a" * 40)
            with open(source, "ab") as fh:
                fh.write(b"changed\r\n")
            with self.assertRaisesRegex(RB.GuardError, "hash mismatch"):
                RB.verify_campaign_seal(td, seal)

    def test_manifest_rejects_changed_file_and_prohibited_path(self):
        with tempfile.TemporaryDirectory() as td:
            payload = os.path.join(td, "code.tar.zst")
            with open(payload, "wb") as fh:
                fh.write(b"bundle")
            manifest = os.path.join(td, "bundle_manifest.json")
            write_json(manifest, {"schema": "E1-runpod-bundle-v1", "contains_test": False,
                                  "files": [{"path": "code.tar.zst", "size": 6,
                                             "sha256": sha256(payload), "split": "none"}]})
            self.assertEqual(RB.verify_bundle_manifest(manifest, td)["n_files"], 1)
            with open(payload, "ab") as fh:
                fh.write(b"x")
            with self.assertRaisesRegex(RB.GuardError, "size|hash"):
                RB.verify_bundle_manifest(manifest, td)
            write_json(manifest, {"schema": "E1-runpod-bundle-v1", "contains_test": False,
                                  "files": [{"path": "independent_test.tar", "size": 1,
                                             "sha256": "0" * 64, "split": "test"}]})
            with self.assertRaisesRegex(RB.GuardError, "prohibited"):
                RB.verify_bundle_manifest(manifest, td)

    def test_manifest_accepts_reproducible_archive_schema_from_data_builder(self):
        with tempfile.TemporaryDirectory() as td:
            payload = os.path.join(td, "e1_full_trval_data.tar")
            with open(payload, "wb") as fh:
                fh.write(b"data")
            manifest = os.path.join(td, "bundle_manifest.json")
            write_json(manifest, {
                "schema": "E1-runpod-bundle-v1", "split_whitelist": ["train", "val"],
                "n_games": 2, "n_rows": 3,
                "archives": [{"name": "e1_full_trval_data.tar", "size_bytes": 4,
                              "sha256": sha256(payload), "members": [
                                  {"path": "e1_full_trval/index.json", "size_bytes": 2,
                                   "sha256": "a" * 64}]}],
            })
            self.assertEqual(RB.verify_bundle_manifest(manifest, td)["n_files"], 1)

    def test_extracted_members_are_checked_against_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            root = os.path.join(td, "root")
            os.makedirs(os.path.join(root, "e1_full_trval"))
            member = os.path.join(root, "e1_full_trval", "index.json")
            with open(member, "wb") as fh:
                fh.write(b"{}")
            manifest = os.path.join(td, "manifest.json")
            write_json(manifest, {"schema": "E1-runpod-bundle-v1", "split_whitelist": ["train", "val"],
                                  "archives": [{"name": "data.tar", "size_bytes": 0, "sha256": "0" * 64,
                                                "members": [{"path": "e1_full_trval/index.json",
                                                             "size_bytes": 2, "sha256": sha256(member)}]}]})
            self.assertEqual(RB.verify_extracted(manifest, "data.tar", root)["n_members"], 1)
            with open(member, "ab") as fh:
                fh.write(b"x")
            with self.assertRaisesRegex(RB.GuardError, "size|hash"):
                RB.verify_extracted(manifest, "data.tar", root)

    def test_builder_manifest_is_locked_to_contract_source_hashes_and_counts(self):
        with tempfile.TemporaryDirectory() as td:
            contract = os.path.join(td, "contract.json")
            write_json(contract, {"schema": "E1-reduced-predictability-contract-v1", "data": {
                "index_sha256": "a" * 64, "train_games": 1, "val_games": 1, "test_games": 0,
                "projectiles": {"sha256": "b" * 64, "shape": [3, 4, 7]}}})
            manifest = os.path.join(td, "manifest.json")
            write_json(manifest, {"schema": "E1-runpod-bundle-v1", "split_whitelist": ["train", "val"],
                                  "source_index_sha256": "a" * 64, "n_games": 2, "n_rows": 3,
                                  "archives": [{"name": "data.tar", "members": [
                                      {"path": "e1_full_trval_projectiles/projectiles.npy",
                                       "size_bytes": 1, "sha256": "b" * 64}]}]})
            result = RB.validate_manifest_contract(manifest, contract)
            self.assertEqual(result["split_counts"], {"train": 1, "val": 1, "test": 0})
            with open(manifest, encoding="utf-8") as fh:
                value = json.load(fh)
            value["source_index_sha256"] = "c" * 64
            write_json(manifest, value)
            with self.assertRaisesRegex(RB.GuardError, "source index"):
                RB.validate_manifest_contract(manifest, contract)

    def test_release_contract_binds_transport_manifest_and_archive(self):
        with tempfile.TemporaryDirectory() as td:
            manifest = os.path.join(td, "bundle_manifest.json")
            write_json(manifest, {"schema": "E1-runpod-bundle-v1", "contains_test": False,
                                  "split_whitelist": ["train", "val"], "archives": [{
                                      "name": "e1_full_trval_data.tar.zst", "size_bytes": 4,
                                      "sha256": "a" * 64, "members": [{"path": "e1_full_trval/index.json",
                                                                         "size_bytes": 2, "sha256": "b" * 64}]}]})
            release = os.path.join(td, "release.json")
            write_json(release, {"schema": "E1-runpod-profiling-release-v1", "transport": {
                "contains_test": False, "split_whitelist": ["train", "val"],
                "bundle_manifest_sha256": sha256(manifest), "data_archive": {
                    "name": "e1_full_trval_data.tar.zst", "sha256": "a" * 64, "members": 1}}})
            result = RB.validate_manifest_contract(manifest, release)
            self.assertEqual(result["archive_sha256"], "a" * 64)
            with open(release, encoding="utf-8") as fh:
                value = json.load(fh)
            value["transport"]["bundle_manifest_sha256"] = "c" * 64
            write_json(release, value)
            with self.assertRaisesRegex(RB.GuardError, "manifest hash"):
                RB.validate_manifest_contract(manifest, release)

    def test_preflight_receipt_requires_pass_profile_and_fresh_timestamp(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "receipt.json")
            RB.create_preflight_receipt(path, {"gpu": "synthetic", "free_bytes": 123},
                                        {"cuda": True, "payload": True})
            self.assertEqual(RB.verify_preflight_receipt(path, max_age_seconds=3600)["status"], "PASS")
            with open(path, encoding="utf-8") as fh:
                receipt = json.load(fh)
            receipt["execution_profile"] = "other"
            write_json(path, receipt)
            with self.assertRaisesRegex(RB.GuardError, "profile"):
                RB.verify_preflight_receipt(path, max_age_seconds=3600)


if __name__ == "__main__":
    unittest.main()
