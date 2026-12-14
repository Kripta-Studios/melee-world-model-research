"""Controls for the portable copy of F0 output. Never exercise live campaign files."""
from pathlib import Path
import tempfile
import unittest

import respaldo_pruebas_14 as b


class EvidenceCopyTests(unittest.TestCase):
    def setUp(self):
        self.raw = "comprobación\r\nlínea sin salto".encode("utf-8")
        self.name = "test-F0-12-prueba.01234567"
        self.ref = b.digest(self.raw), len(self.raw), 1
        self.entries = {self.name: self.ref}
        self.output = {self.name: self.raw.decode("utf-8")}

    def test_exact_bytes_and_no_credit(self):
        report = b.check_outputs(self.output, self.entries, None)
        self.assertEqual(report, dict(logs=1, bytes=len(self.raw), exit_zero=0,
                                      other_exit=1, uncredited=0, compared_to_wsl=False))
        bad = self.raw.replace(b"\r\n", b"\n").decode("utf-8")
        with self.assertRaises(ValueError):
            b.check_outputs({self.name: bad}, self.entries, None)

    def test_local_replacement(self):
        with tempfile.TemporaryDirectory() as root:
            base = Path(root).resolve()
            path = base / self.name
            path.write_bytes(self.raw)
            self.assertTrue(b.check_outputs(self.output, self.entries, base)["compared_to_wsl"])
            path.write_bytes(self.raw[::-1])
            with self.assertRaises(ValueError):
                b.check_outputs(self.output, self.entries, base)

    def test_coverage_and_hash(self):
        for obj in ({}, dict(self.output, other="more"), {self.name: "x" * len(self.raw)}):
            with self.subTest(obj=obj), self.assertRaises(ValueError):
                b.check_outputs(obj, self.entries, None)

    def test_ambiguous_documents(self):
        for raw in (b'{"version":1,"version":1}', b'{"a": 0}', b'[]', b'{"x":NaN}'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                b.read_json(raw)

    def test_untrusted_archive_path(self):
        for name in ("../../raw", "a" * 16, "0" * 64 + "f", "b" * 64 + "\n"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                b.filename(name)
        with self.assertRaises(ValueError):
            b.collect({"../x.json": "a" * 64}, {"records": []})

    def test_orphans_and_duplicates(self):
        row = dict(evidence_of_pass=False, exit_code=None, log=self.name,
                   digest=self.ref[0], nbytes=self.ref[1])
        refs = b.collect({}, {"records": [row]})
        report = b.check_outputs(self.output, refs, None)
        self.assertEqual((report["uncredited"], report["exit_zero"]), (1, 0))
        for bad in ([row, row], [row, dict(row, log=self.name.replace("prueba", "Prueba"))],
                    [dict(row, exit_code=0)], [dict(row, evidence_of_pass=True)]):
            with self.subTest(rows=len(bad)), self.assertRaises(ValueError):
                b.collect({}, {"records": bad})

    def test_sensitive_data_and_invalid_encoding(self):
        for sample in (b"bearer " + b"X" * 16, b"example password=" + b"*" * 9, b"\xff"):
            with self.subTest(size=len(sample)), self.assertRaises(ValueError):
                b.safe_output(sample)


if __name__ == "__main__":
    unittest.main(verbosity=2)
