import json
import unittest
from pathlib import Path

import numpy as np

import run_counterfactual as R

HERE = Path(__file__).resolve().parent
V2 = HERE.parent / "v2"


class CounterfactualTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.z = np.load(V2 / "dataset.npz")
        cls.rows = [json.loads(x) for x in (V2 / "rows.jsonl").read_text().splitlines()]
        cls.result = json.loads((HERE / "counterfactual_result.json").read_text())

    def test_native_bridge_shape_and_exact_fields(self):
        raw = R.bridge(self.z["history_slots"][:2], self.z["history_actions"][:2])
        self.assertEqual(raw.shape, (2, 16, 2, 33))
        np.testing.assert_array_equal(raw[..., 0], self.z["history_slots"][:2]["pos_x"])
        np.testing.assert_array_equal(raw[..., R.E.I_ACT], self.z["history_slots"][:2]["action_id"])
        np.testing.assert_array_equal(raw[..., R.E.I_HS], self.z["history_slots"][:2]["hitstun"] > 0)
        self.assertTrue(np.isfinite(raw).all())

    def test_action_abi_and_causal_rival_persistence(self):
        ids = [self.rows[i * 4]["root_id"] for i in range(2)]
        t = R.make_tacts(self.z["history_actions"][:2], self.z["candidate_plans"][:2], "actual", ids)
        self.assertEqual(t.shape, (2, 4, 4, 4, 2, 15))
        # Historical transition blocks cannot vary by candidate.
        np.testing.assert_array_equal(t[:, 0, :3], t[:, 3, :3])
        # Later real-branch rival reactions are excluded: persist root command.
        np.testing.assert_array_equal(t[:, :, -1, :, 1], np.repeat(t[:, :, -1, 0:1, 1], 4, axis=2))

    def test_split_identity_and_result(self):
        fit = {r["root_id"] for r in self.rows if r["split"] == "fit"}
        ev = {r["root_id"] for r in self.rows if r["split"] == "evaluation"}
        self.assertFalse(fit & ev)
        self.assertEqual(self.result["release"]["archive_sha256"],
                         "4dd90b2d06ab43c346111049b9acad93a4b2b22051030913b201b0476045eeff")
        self.assertEqual(self.result["data"]["identity_failures"], 0)
        self.assertEqual(self.result["data"]["roots"], 512)
        self.assertEqual(self.result["decision"], "NO-GO")
        self.assertLess(self.result["paired_deltas"]["dynamic_minus_no_dynamics"], 0)


if __name__ == "__main__":
    unittest.main()
