import json
import tempfile
import unittest
from pathlib import Path

from research.yoshi_present.compare import compare


CONTROL = "faynt:10M-Arena,delay=1,own=1/YOSHI"
TREATMENT = "faynt:10M-Arena,delay=1,own=1,present=learned/YOSHI"
STAGES = [
    "BATTLEFIELD", "DREAMLAND", "FINAL_DESTINATION",
    "FOUNTAIN_OF_DREAMS", "POKEMON_STADIUM", "YOSHIS_STORY",
]


def write_arm(path, policy, first=10000):
    rows = []
    for offset in range(48):
        rows.append({
            "a": policy,
            "b": "phillip:fox_d18_vs_yoshi_v3/FOX",
            "a_char": "YOSHI",
            "b_char": "FOX",
            "stage": STAGES[(offset // 2) % len(STAGES)],
            "score": 0.0,
            "stocks_a": 0,
            "stocks_b": 1,
            "a_port": offset % 2 + 1,
            "seed": first + offset,
            "timeout": False,
            "sim": True,
            "ucf": True,
        })
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


class ArmIdentityTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.control = Path(self.tmp.name) / "control.jsonl"
        self.treatment = Path(self.tmp.name) / "treatment.jsonl"
        self.metrics = Path(self.tmp.name) / "prediction_metrics.json"
        write_arm(self.control, CONTROL)
        write_arm(self.treatment, TREATMENT)
        self.metrics.write_text(json.dumps({
            "schema": "faynt_present_metrics.v1",
            "mode": "learned",
            "model_sha256": "9ef01961d26030402de2ab28f6946bedae3867b872573d36ff55fb2bfb6e8f5b",
            "policy_mask": ["p1.x", "p1.y"],
            "horizon_frames": 1,
        }))

    def tearDown(self):
        self.tmp.cleanup()

    def test_accepts_preregistered_control_and_linear_treatment(self):
        result = compare(self.control, self.treatment, 10000, self.metrics)
        self.assertEqual(result["control"]["policy"], CONTROL)
        self.assertEqual(result["treatment"]["policy"], TREATMENT)

    def test_rejects_crossed_arm_labels(self):
        with self.assertRaisesRegex(ValueError, "control.*política exacta"):
            compare(self.treatment, self.control, 10000, self.metrics)

    def test_rejects_treatment_without_frozen_learned_composition(self):
        write_arm(self.treatment, "faynt:10M-Arena,delay=1,own=1,present=simple/YOSHI")
        with self.assertRaisesRegex(ValueError, "tratamiento.*política exacta"):
            compare(self.control, self.treatment, 10000, self.metrics)

    def test_rejects_unattested_treatment_weights(self):
        payload = json.loads(self.metrics.read_text())
        payload["model_sha256"] = "0" * 64
        self.metrics.write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError, "SHA-256.*predictor"):
            compare(self.control, self.treatment, 10000, self.metrics)

    def test_reports_pinned_weight_provenance(self):
        result = compare(self.control, self.treatment, 10000, self.metrics)
        self.assertEqual(
            result["provenance"]["expected_control_model_sha256"],
            "d3a841e6f18eb86ed86d1e94ad0ffc8decebf8dfbb26cc5e670c0fd68a5409b2",
        )
        self.assertNotIn("measured_control_model_sha256", result["provenance"])
        self.assertEqual(result["provenance"]["measured_treatment_model_sha256"],
                         json.loads(self.metrics.read_text())["model_sha256"])


if __name__ == "__main__":
    unittest.main()
