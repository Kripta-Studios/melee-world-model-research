"""Deterministic negative controls for the offline WSL1 handoff audit."""
from pathlib import Path
import tempfile
import unittest

import auditar_reanudacion_14 as a


class ContinuityTests(unittest.TestCase):
    def setUp(self):
        self.raw = b'{"ok":1}\n'
        self.pin = dict(sha=a.digest(self.raw), bytes=len(self.raw), rows=1)
        self.graph = [dict(id="a", depends_on=[]), dict(id="b", depends_on=["a"])]
        self.done = dict(task="a", estado="DONE")
        self.gate = dict(command="probe", code_rev="here", gate="G-RNG", passed=True, exit_code=0)

    def test_append_ok_incomplete_rejected(self):
        self.assertEqual(len(a.log_records(self.raw * 2, self.pin)), 2)
        for change in (b"", b"\n", self.raw[:-1], self.raw + b"{}",
                       self.raw.replace(b"1", b"2"), self.raw + b'{"x":1,"x":1}\n'):
            with self.subTest(change=change), self.assertRaises(ValueError):
                a.log_records(change, self.pin)

    def test_record_count(self):
        with self.assertRaises(ValueError):
            a.log_records(self.raw, dict(self.pin, rows=2))

    def test_repeats_are_not_extra_tasks(self):
        actual = a.progress(self.graph, [self.done, self.done])
        self.assertEqual(actual, {"total": 2, "done": 1, "dependencies_satisfied": ["b"]})

    def test_missing_approval(self):
        for state in ("IMPLEMENTED", "BLOCKED"):
            with self.subTest(state=state), self.assertRaises(ValueError):
                a.progress(self.graph, [dict(self.done, estado=state), dict(self.done, task="b")])

    def test_missing_or_ambiguous_graph(self):
        for graph in (self.graph[::-1], self.graph * 2, self.graph[1:]):
            with self.subTest(graph=graph), self.assertRaises(ValueError):
                a.progress(graph, [])

    def test_wrong_gate_site_or_revision(self):
        wrong = [dict(self.gate, code_rev="old"), dict(self.gate, identity="cloud")]
        g = a.gate_records(wrong, "here", {"G-RNG": "probe"})
        self.assertEqual(g["G-RNG"], "absent")

    def test_failure_after_pass_overrides_it(self):
        for r in (dict(self.gate, exit_code=15), dict(self.gate, passed=False)):
            g = a.gate_records([self.gate, r], "here", {"G-RNG": "probe"})
            self.assertEqual(g["G-RNG"], "failed")

    def test_wrong_command(self):
        with self.assertRaises(ValueError):
            a.gate_records([self.gate], "here", {"G-RNG": "other"})

    def test_paths_and_hashes(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work).resolve()
            path = root / "test-F0-12-example.ABCDEFGH"
            path.write_bytes(self.raw)
            item = dict(log=path.name, digest=self.pin["sha"], nbytes=len(self.raw))
            self.assertEqual(a.log_binding(root, item), path.name)
            for x in (dict(item, nbytes=0), dict(item, digest="f"*64),
                      dict(item, log="../" + path.name)):
                with self.subTest(item=x), self.assertRaises(ValueError):
                    a.log_binding(root, x)
            for name in ("../outside", r"a\b", "C:/outside", "/absolute"):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    a.path_in(root, name)

    def test_windows_only_audit_has_no_raw_log_claim(self):
        report = a.audit()
        self.assertEqual(report["wsl_logs_checked"], 0)
        self.assertEqual(report["uncredited_orphans"], 3)
        self.assertEqual(report["logged_commands"], 117)
        self.assertEqual(report["f1_files"], 38)


if __name__ == "__main__":
    unittest.main(verbosity=2)
