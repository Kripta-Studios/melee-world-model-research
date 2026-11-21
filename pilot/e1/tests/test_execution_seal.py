"""Pruebas herméticas del snapshot y sello portable de la campaña reducida."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import execution_seal as S  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestExecutionSeal(unittest.TestCase):
    def test_repository_snapshot_spec_binds_contract_plan_calibration_runner_and_code(self):
        repo = HERE.parents[2]
        spec_path = repo / "evidence" / "E1" / "reduced_predictability" / "snapshot_files.json"
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        files = set(spec["files"])
        required = {
            "evidence/E1/reduced_predictability/contract.json",
            "evidence/E1/reduced_predictability/execution_plan.json",
            "evidence/E1/reduced_predictability/calibration.json",
            "pilot/e1/reduced_campaign_runner.py",
            "pilot/e1/execution_seal.py",
            "pilot/e1/train.py",
            "pilot/e1/configs/w0s_ar_prereg16.json",
            "pilot/e1/configs/w1l_prereg16.json",
        }
        self.assertEqual(spec["schema"], S.SPEC_SCHEMA)
        self.assertTrue(required <= files, required - files)
        self.assertEqual(len(files), len(spec["files"]))

        cal_spec_path = spec_path.with_name("snapshot_files_calibration.json")
        cal_files = set(json.loads(cal_spec_path.read_text(encoding="utf-8"))["files"])
        self.assertTrue({
            "evidence/E1/reduced_predictability/calibration_budget_export.json",
            "evidence/E1/reduced_predictability/calibration_plan.json",
            "evidence/E1/reduced_predictability/calibration.json",
            "evidence/E1/reduced_predictability/IMPLEMENTATION_STATUS.md",
            "pilot/e1/reduced_campaign_runner.py",
            "pilot/e1/execution_seal.py",
        } <= cal_files)

    def synthetic_repo(self, root: Path) -> Path:
        root.mkdir(parents=True)
        (root / "src").mkdir()
        (root / "config").mkdir()
        (root / "src" / "runner.py").write_bytes(b"print('ok')\r\n")
        (root / "config" / "arm.json").write_bytes(b'{\r\n  "steps": 5\r\n}\r\n')
        (root / "contract.json").write_bytes(b'{"status":"approved"}\r\n')
        spec = root / "snapshot_files.json"
        spec.write_text(json.dumps({"schema": "E1-campaign-snapshot-files-v1", "files": [
            "contract.json", "src/runner.py", "config/arm.json"
        ]}), encoding="utf-8", newline="\n")
        return spec

    def test_snapshot_is_identical_across_git_clones_and_has_portable_metadata(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            origin = base / "origin"
            spec = self.synthetic_repo(origin)
            subprocess.run(["git", "init", "-q"], cwd=origin, check=True)
            subprocess.run(["git", "config", "user.email", "test@example.invalid"], cwd=origin, check=True)
            subprocess.run(["git", "config", "user.name", "Synthetic"], cwd=origin, check=True)
            subprocess.run(["git", "add", "."], cwd=origin, check=True)
            subprocess.run(["git", "commit", "-qm", "fixture"], cwd=origin, check=True)
            clone_a, clone_b = base / "clone-a", base / "clone-b"
            subprocess.run(["git", "clone", "-q", str(origin), str(clone_a)], check=True)
            subprocess.run(["git", "clone", "-q", str(origin), str(clone_b)], check=True)
            # Simula checkout Windows en uno de los clones; el archivo archivado debe seguir siendo LF.
            (clone_b / "src" / "runner.py").write_bytes(b"print('ok')\r\n")

            out_a, out_b = base / "out-a", base / "out-b"
            got_a = S.build_snapshot(clone_a, clone_a / spec.name, out_a)
            got_b = S.build_snapshot(clone_b, clone_b / spec.name, out_b)

            self.assertEqual((out_a / "campaign_snapshot.tar").read_bytes(),
                             (out_b / "campaign_snapshot.tar").read_bytes())
            self.assertEqual((out_a / "manifest.json").read_bytes(), (out_b / "manifest.json").read_bytes())
            self.assertEqual(got_a["snapshot_sha256"], got_b["snapshot_sha256"])
            manifest = json.loads((out_a / "manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(all(row["mode"] == "0644" for row in manifest["files"]))
            with tarfile.open(out_a / "campaign_snapshot.tar", "r:") as tf:
                members = tf.getmembers()
                self.assertEqual([m.name for m in members], sorted(m.name for m in members))
                self.assertTrue(all((m.uid, m.gid, m.mtime, m.uname, m.gname) == (0, 0, 0, "", "")
                                    for m in members))
                self.assertEqual(tf.extractfile("src/runner.py").read(), b"print('ok')\n")
                embedded = tf.extractfile("SNAPSHOT_MANIFEST.json").read()
                self.assertEqual(embedded, (out_a / "manifest.json").read_bytes())

    def test_snapshot_rejects_private_generated_and_escaping_paths(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "safe.py").write_text("pass\n", encoding="utf-8")
            for bad in ("../safe.py", "/safe.py", "__pycache__/safe.py", "runs/train.log", ".git/config"):
                spec = root / "spec.json"
                spec.write_text(json.dumps({"schema": "E1-campaign-snapshot-files-v1", "files": [bad]}),
                                encoding="utf-8")
                with self.subTest(path=bad), self.assertRaises(S.SealError):
                    S.build_snapshot(root, spec, root / "out")

    def test_seal_roundtrip_and_tamper_detection_after_extraction(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            repo = base / "repo"
            spec = self.synthetic_repo(repo)
            out = base / "archive"
            S.build_snapshot(repo, spec, out)
            seal_path = out / "seal.json"
            seal = S.create_seal(out / "manifest.json", out / "campaign_snapshot.tar", seal_path,
                                 git_commit="a" * 40,
                                 sealed_utc="2026-11-21T00:00:00Z", authorized_by="user-approved",
                                 cpu_validation={"command": "python -m unittest", "status": "passed"},
                                 bindings={"contract": "contract.json", "plan": "config/arm.json",
                                           "calibration": "src/runner.py", "runner": "src/runner.py"},
                                 authorized_execution_profiles=["runpod-linux-e1-v1"],
                                 authorized_phases=["calibration_only"])
            extracted = base / "extracted"
            extracted.mkdir()
            with tarfile.open(out / "campaign_snapshot.tar", "r:") as tf:
                tf.extractall(extracted, filter="data")
            # Un checkout Windows puede materializar CRLF; la verificación usa los bytes LF canónicos del sello.
            (extracted / "src" / "runner.py").write_bytes(b"print('ok')\r\n")
            verified = S.verify_seal(seal_path, extracted, out / "manifest.json", out / "campaign_snapshot.tar",
                                     required_bindings=seal["bindings"], execution_profile="runpod-linux-e1-v1",
                                     phase="calibration_only")
            self.assertEqual(verified["git_commit"], "a" * 40)
            self.assertEqual(verified["code_sha256"], sha(out / "campaign_snapshot.tar"))
            self.assertEqual(seal["files"]["src/runner.py"], hashlib.sha256(b"print('ok')\n").hexdigest())
            with self.assertRaisesRegex(S.SealError, "profile"):
                S.verify_seal(seal_path, extracted, execution_profile="local-windows-e1-v1")
            with self.assertRaisesRegex(S.SealError, "phase"):
                S.verify_seal(seal_path, extracted, phase="main")
            altered = json.loads(seal_path.read_text(encoding="utf-8"))
            altered["code_sha256"] = "c" * 64
            seal_path.write_text(json.dumps(altered, sort_keys=True, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8", newline="\n")
            with self.assertRaisesRegex(S.SealError, "code_sha256"):
                S.verify_seal(seal_path, extracted)
            seal_path.write_text(json.dumps(seal, sort_keys=True, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8", newline="\n")
            (extracted / "src" / "runner.py").write_text("tampered\n", encoding="utf-8")
            with self.assertRaisesRegex(S.SealError, "hash mismatch"):
                S.verify_seal(seal_path, extracted, out / "manifest.json", out / "campaign_snapshot.tar")


if __name__ == "__main__":
    unittest.main()
