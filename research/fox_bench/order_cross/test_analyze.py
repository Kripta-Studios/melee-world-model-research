import json
import tempfile
import unittest
from pathlib import Path

import analyze


RISK_A = "faynt:10M-Arena,tactical=risk1,temperature=1.0/FOX"
RISK_B = "faynt:10M-Arena,tactical=risk1,temperature=1.00/FOX"
VAN_A = "faynt:10M-Arena,temperature=1.0/FOX"
VAN_B = "faynt:10M-Arena,temperature=1.00/FOX"


def row(seed, a, b, score):
    i = seed - 15200
    return {"seed": seed, "a": a, "b": b, "score": score,
            "stocks_a": int(score == 1), "stocks_b": int(score == 0),
            "stage": ("BATTLEFIELD", "FINAL_DESTINATION")[(i // 2) % 2],
            "a_port": 1 + i % 2, "timeout": False, "sim": True, "ucf": True}


class AnalyzeTest(unittest.TestCase):
    def test_fixed_slot_paired_contrasts_and_balance(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            arms = {
                "risk_a": (RISK_A, VAN_B, [1, 0] * 6),
                "risk_b": (VAN_A, RISK_B, [1, 1, 0, 0] * 3),
                "vanilla": (VAN_A, VAN_B, [0, 1] * 6),
            }
            for name, (a, b, scores) in arms.items():
                d = root / name
                d.mkdir()
                (d / "results.jsonl").write_text("".join(
                    json.dumps(row(15200 + i, a, b, s)) + "\n" for i, s in enumerate(scores)))
            result = analyze.analyze(root)
            self.assertTrue(result["validation"]["valid"])
            self.assertEqual(result["validation"]["cell_counts"], {
                name: {"BATTLEFIELD|1": 3, "BATTLEFIELD|2": 3,
                       "FINAL_DESTINATION|1": 3, "FINAL_DESTINATION|2": 3}
                for name in arms})
            self.assertEqual(result["paired"]["risk_a_minus_same_slot_vanilla"]["mean"], 0.0)
            self.assertEqual(result["paired"]["risk_b_minus_same_slot_vanilla"]["mean"], 0.0)
            self.assertEqual(result["arms"]["vanilla"]["raw_a_score"], 0.5)

    def test_rejects_mismatched_seed_layout(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name, specs in {"risk_a": (RISK_A, VAN_B), "risk_b": (VAN_A, RISK_B),
                                "vanilla": (VAN_A, VAN_B)}.items():
                d = root / name
                d.mkdir()
                rows = [row(15200 + i, *specs, i % 2) for i in range(12)]
                if name == "risk_b":
                    rows[-1]["seed"] = 99999
                (d / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            with self.assertRaisesRegex(ValueError, "seeds"):
                analyze.analyze(root)


if __name__ == "__main__":
    unittest.main()
