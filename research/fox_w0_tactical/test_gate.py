import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gate as G


class AdmissionGate(unittest.TestCase):
    def test_missing_learned_value_is_hard_stop(self):
        evidence = dict(value_checkpoint=None, value_calibrated=False, causal_model=True,
                        alternative_defined=True, reliability_defined=True, latency_p99_ms=1.0,
                        latency_budget_ms=4.0)
        got = G.admit(evidence)
        self.assertEqual(got["status"], "STOP")
        self.assertIn("learned_value", got["failed"])

    def test_all_requirements_pass(self):
        evidence = dict(value_checkpoint="vhat.pt", value_calibrated=True, causal_model=True,
                        alternative_defined=True, reliability_defined=True, latency_p99_ms=1.0,
                        latency_budget_ms=4.0)
        self.assertEqual(G.admit(evidence)["status"], "PASS")

    def test_latency_and_reliability_are_hard_requirements(self):
        base = dict(value_checkpoint="vhat.pt", value_calibrated=True, causal_model=True,
                    alternative_defined=True, reliability_defined=True, latency_p99_ms=1.0,
                    latency_budget_ms=4.0)
        self.assertEqual(G.admit(dict(base, reliability_defined=False))["status"], "STOP")
        self.assertEqual(G.admit(dict(base, latency_p99_ms=5.0))["status"], "STOP")


if __name__ == "__main__":
    unittest.main()
