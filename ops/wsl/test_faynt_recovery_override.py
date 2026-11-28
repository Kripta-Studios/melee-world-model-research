import hashlib, importlib.util, unittest
from pathlib import Path

P=Path(__file__).with_name("faynt_recovery_override.py")
spec=importlib.util.spec_from_file_location("faynt_recovery_override",P);M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)

class RecoveryOverride(unittest.TestCase):
    def test_mode_is_explicit(self):
        self.assertFalse(M.requested("faynt:10M-Arena"))
        self.assertTrue(M.requested("faynt:10M-Arena,tactical=recovery"))
        with self.assertRaises(ValueError): M.requested("faynt:10M-Arena,tactical=risk1")
    def test_frozen_runtime_artifacts(self):
        root=Path(__file__).resolve().parents[2]/"research"/"fox_recovery"
        self.assertEqual(hashlib.sha256((root/"selector.py").read_bytes()).hexdigest(),
                         "de77ad3d2554849834a9d18804ca1b25b4144ac5c0a63deadb1158505a4ffc0d")
        self.assertEqual(hashlib.sha256((root/"weights_v2.npz").read_bytes()).hexdigest(),
                         "eea16592aa58945a928c1ca800f2dd891c6807828d9d44c0cb90db58c76c403f")

if __name__=="__main__":unittest.main()
