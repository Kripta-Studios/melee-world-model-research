"""Contrato sintético del holdout independiente; no abre ningún test real."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import independent_test as IT  # noqa: E402
import data as DT  # noqa: E402


EXPECTED_PLAN_HASH_LF = "e7d28c2b42ab0cc74ccb3a0b45595ff9bf00a1c27632c74d61ee777d1b29af62"


def test_sha(start=0):
    i = start
    while True:
        sha1 = hashlib.sha1(f"new-independent-{i}".encode()).hexdigest()
        if IT.bucket(sha1) >= 0.697:
            return sha1
        i += 1


def mini_plan():
    return dict(schema="E1-independent-test-plan-v1", dataset="owner/repo", revision="a" * 40,
                ordered_tarballs=["a.tar.gz", "b.tar.gz", "c.tar.gz"], minimum_complete_archives=2,
                min_test_games=2, min_reduced_test_games=1, stage_ids=[2, 3, 8, 28, 31, 32],
                stream_cap_bytes_cumulative=1000, prior_streamed_bytes=100,
                reference_splits_sha256_lf="b" * 64, original_preregistration_sha256_lf="c" * 64)


def archive(name, order, size=100):
    return dict(kind="archive", tarball=name, order=order, size_bytes=size, lfs_oid_sha256="d" * 64,
                xet_hash="e" * 64, archive_sha256="d" * 64,
                status="complete", revision="a" * 40)


def game(sha1, tarball, member, seed, prefix, **extra):
    row = dict(kind="game", tarball=tarball, member_index=int(hashlib.sha256(member.encode()).hexdigest()[:8], 16),
               member_path_sha256=hashlib.sha256(member.encode()).hexdigest(), member_size=123,
               sha1=sha1, start_seed=seed,
               prefix_hash=prefix, prefix_hash_n_rows=600, n_frames=1800, stage=31, slippi_version="3.15.0",
               parsed_sha256=hashlib.sha256(member.encode()).hexdigest(), eligible=True, revision="a" * 40)
    row.update(extra)
    return row


class IndependentTestSeal(unittest.TestCase):
    def test_committed_plan_hash_matches_normalized_lf(self):
        plan = os.path.join(IT.E.REPO, "evidence", "E1", "independent_test_plan.json")
        self.assertEqual(IT.sha256_lf(plan), EXPECTED_PLAN_HASH_LF)
        IT.validate_plan(IT.read_json(plan), require_committed_hash=True, path=plan)

    def test_selection_rejects_history_and_keeps_lowest_sha_near_duplicate(self):
        p = mini_plan()
        exact = test_sha(1)
        near = test_sha(10)
        low, high = sorted((test_sha(20), test_sha(30)))
        keep = test_sha(40)
        rows = [archive("a.tar.gz", 0), archive("b.tar.gz", 1),
                game(exact, "a.tar.gz", "exact.slp", 1, "1" * 64),
                game(near, "a.tar.gz", "near.slp", 7, "7" * 64),
                game(high, "a.tar.gz", "high.slp", 9, "9" * 64),
                game(low, "a.tar.gz", "low.slp", 9, "9" * 64),
                game(keep, "b.tar.gz", "keep.slp", 10, "a" * 64)]
        historical = [dict(sha1=exact, start_seed=2, prefix_hash="2" * 64),
                      dict(sha1="f" * 40, start_seed=7, prefix_hash="7" * 64)]

        cohort = IT.select_cohort(p, rows, historical)

        self.assertEqual({g["sha1"] for g in cohort["games"]}, {low, keep})
        self.assertEqual(cohort["status"], "full")
        self.assertEqual(cohort["complete_archives"], ["a.tar.gz", "b.tar.gz"])

    def test_unknown_result_field_and_incomplete_fingerprint_fail_closed(self):
        p = mini_plan()
        rows = [archive("a.tar.gz", 0), archive("b.tar.gz", 1),
                game(test_sha(), "a.tar.gz", "x.slp", 1, None, score=0.9)]
        with self.assertRaises(ValueError):
            IT.select_cohort(p, rows, [])

    def test_candidates_after_stopping_archive_cannot_change_selected_prefix(self):
        p = mini_plan()
        high, low = sorted((test_sha(300), test_sha(400)), reverse=True)
        keep = test_sha(500)
        rows = [archive("a.tar.gz", 0), archive("b.tar.gz", 1), archive("c.tar.gz", 2),
                game(high, "a.tar.gz", "early.slp", 5, "5" * 64),
                game(keep, "b.tar.gz", "keep.slp", 6, "6" * 64),
                game(low, "c.tar.gz", "late.slp", 5, "5" * 64)]

        cohort = IT.select_cohort(p, rows, [])

        self.assertEqual(cohort["complete_archives"], ["a.tar.gz", "b.tar.gz"])
        self.assertEqual({g["sha1"] for g in cohort["games"]}, {high, keep})

    def test_archive_metadata_must_match_cryptographic_lock(self):
        p = mini_plan()
        rows = [archive("a.tar.gz", 0), archive("b.tar.gz", 1),
                game(test_sha(), "a.tar.gz", "x.slp", 1, "1" * 64)]
        locked = {name: dict(size_bytes=999, lfs_oid_sha256="d" * 64, xet_hash="e" * 64)
                  for name in p["ordered_tarballs"]}
        with self.assertRaises(ValueError):
            IT.select_cohort(p, rows, [], locked)

    def test_legacy_test_cache_is_rejected_before_array_access(self):
        with tempfile.TemporaryDirectory() as tmp:
            IT.write_json(os.path.join(tmp, "index.json"),
                          dict(split_key=IT.E.SPLIT_KEY,
                               games=[dict(sha1=test_sha(), split="test", stage=31, start=0, n=10)]))
            with self.assertRaises(IT.E.TestSplitAccess):
                DT.load_cache(tmp, allow_test=True, splits=("test",))

    def test_seal_and_cache_integrity_detect_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan_path = os.path.join(tmp, "plan.json")
            inventory_path = os.path.join(tmp, "inventory.jsonl")
            history_path = os.path.join(tmp, "history.jsonl")
            seal_path = os.path.join(tmp, "seal.json")
            p = mini_plan()
            sha_a, sha_b = test_sha(100), test_sha(200)
            rows = [archive("a.tar.gz", 0), archive("b.tar.gz", 1),
                    game(sha_a, "a.tar.gz", "a.slp", 1, "1" * 64),
                    game(sha_b, "b.tar.gz", "b.slp", 2, "2" * 64)]
            IT.write_json(plan_path, p)
            IT.write_jsonl(inventory_path, rows)
            IT.write_jsonl(history_path, [])
            IT.create_seal(plan_path, inventory_path, [history_path], seal_path)

            verified = IT.verify_seal(seal_path)
            self.assertEqual({g["sha1"] for g in verified["games"]}, {sha_a, sha_b})

            cache = os.path.join(tmp, "cache")
            os.makedirs(cache)
            sealed_by_sha = {game["sha1"]: game for game in verified["games"]}
            IT.write_json(os.path.join(cache, "index.json"),
                          dict(games=[dict(sha1=sha, split="test", stage=sealed_by_sha[sha]["stage"],
                                           parsed_sha256=sealed_by_sha[sha]["parsed_sha256"])
                                      for sha in (sha_a, sha_b)],
                               fields={"action": "i2"}))
            with open(os.path.join(cache, "action.npy"), "wb") as fh:
                fh.write(b"synthetic-array")
            IT.write_json(os.path.join(cache, "vocab.json"), {"actions": []})
            integrity = IT.write_cache_integrity(cache, seal_path, require_committed_plan=False)
            IT.verify_cache(cache, seal_path, integrity, require_committed_plan=False)
            with open(os.path.join(cache, "action.npy"), "ab") as fh:
                fh.write(b"tampered")
            with self.assertRaises(ValueError):
                IT.verify_cache(cache, seal_path, integrity, require_committed_plan=False)

            with open(inventory_path, "a", encoding="utf-8") as fh:
                fh.write("{}\n")
            with self.assertRaises(ValueError):
                IT.verify_seal(seal_path)

    def test_opening_is_one_shot_but_exact_resume_is_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "opening.json")
            identity = dict(schema=IT.SCHEMA_OPENING, cohort_sha256="a" * 64,
                            final_run_plan_sha256="b" * 64, cache_dir=os.path.join(tmp, "cache"))
            IT.claim_opening(path, identity)
            self.assertEqual(IT.claim_opening(path, identity), identity)
            changed = dict(identity, final_run_plan_sha256="c" * 64)
            with self.assertRaises(ValueError):
                IT.claim_opening(path, changed)

    def test_seal_paths_are_portable_and_legacy_absolute_paths_still_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = os.path.join(tmp, "source")
            moved = os.path.join(tmp, "checkout", "evidence", "E1")
            os.makedirs(source)
            plan = os.path.join(source, "plan.json")
            inventory = os.path.join(source, "inventory.jsonl")
            history = os.path.join(source, "history.jsonl")
            seal = os.path.join(source, "seal.json")
            IT.write_json(plan, mini_plan())
            IT.write_jsonl(inventory, [archive("a.tar.gz", 0), archive("b.tar.gz", 1),
                                      game(test_sha(100), "a.tar.gz", "a.slp", 1, "1" * 64),
                                      game(test_sha(200), "b.tar.gz", "b.slp", 2, "2" * 64)])
            IT.write_jsonl(history, [])
            created = IT.create_seal(plan, inventory, [history], seal)
            self.assertEqual(created["plan_path"], "plan.json")
            self.assertEqual(created["inventory_path"], "inventory.jsonl")
            self.assertEqual(created["historical"][0]["path"], "history.jsonl")

            shutil.copytree(source, moved)
            relocated = IT.verify_seal(os.path.join(moved, "seal.json"))
            self.assertEqual(relocated["cohort_sha256"], created["cohort_sha256"])

            legacy = IT.read_json(seal)
            legacy["plan_path"] = plan
            legacy["inventory_path"] = inventory
            legacy["historical"][0]["path"] = history
            IT.write_json(seal, legacy)
            IT._write_sidecar(seal)
            self.assertEqual(IT.verify_seal(seal)["cohort_sha256"], created["cohort_sha256"])


if __name__ == "__main__":
    unittest.main()
