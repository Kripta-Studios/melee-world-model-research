import json
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


class EvidenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = json.loads((HERE / "result.json").read_text())
        cls.rows = [json.loads(x) for x in (HERE / "rows.jsonl").read_text().splitlines()]
        cls.f = np.load(HERE / "features.npz")

    def test_release_and_real_model(self):
        self.assertEqual(self.result["release"]["model_id"], "encoder_w1l_source_s0")
        self.assertEqual(self.result["release"]["archive_sha256"],
                         "4dd90b2d06ab43c346111049b9acad93a4b2b22051030913b201b0476045eeff")

    def test_contract_and_disjoint_games(self):
        self.assertEqual(len(self.rows), 1200)
        fit = {r["game_sha1"] for r in self.rows if r["split"] == "fit"}
        ev = {r["game_sha1"] for r in self.rows if r["split"] == "eval"}
        self.assertFalse(fit & ev)
        for r in self.rows:
            self.assertEqual(len(r["same_root_digest"]), 64)
            self.assertEqual(len(r["ctrl14_proposal"]), 14)
            self.assertIn(r["outcome"], {"own_first", "received_first", "tie", "no_event"})

    def test_same_rows_all_arms(self):
        n = len(self.rows)
        for key in ("actual", "zero", "random", "no_dynamics"):
            self.assertEqual(self.f[key].shape, (n, 256))
            self.assertTrue(np.isfinite(self.f[key]).all())
        self.assertEqual(int(self.f["eval"].sum()), 266)
        self.assertEqual(int(self.f["fit"].sum()), 556)


if __name__ == "__main__":
    unittest.main()
