"""Pruebas del verificador de archivos HF fijados."""
from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import download_pinned_tarball as D  # noqa: E402


class TestPinnedDownload(unittest.TestCase):
    def test_verify_file_requires_exact_size_and_lfs_sha256(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "archive.tar.gz")
            data = b"pinned archive bytes"
            with open(path, "wb") as fh:
                fh.write(data)

            got = D.verify_file(path, len(data), hashlib.sha256(data).hexdigest())

            self.assertEqual(got["size_bytes"], len(data))
            self.assertEqual(got["sha256"], hashlib.sha256(data).hexdigest())
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                D.verify_file(path, len(data), "0" * 64)


if __name__ == "__main__":
    unittest.main()
