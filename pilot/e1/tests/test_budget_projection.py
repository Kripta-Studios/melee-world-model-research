"""Tests del inventario de cómputo E1."""
from __future__ import annotations

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import budget_projection as BP  # noqa: E402


class TestBudgetProjection(unittest.TestCase):
    def test_inventory_counts_preregistered_runs_without_double_counting_reuse(self):
        rows = BP.inventory()
        by_name = {row["name"]: row for row in rows}
        self.assertEqual(by_name["q_100"]["runs"], 5)
        self.assertEqual(sum(by_name[name]["runs"] for name in
                             ("jepa_bc_heads_100", "jepa_q_heads_100", "jepa_vhat_heads_100")), 30)
        self.assertEqual(by_name["rep_pretraining_10"]["runs"], 6)
        self.assertEqual(by_name["e0_10_30"]["runs"], 6)
        self.assertEqual(by_name["erand_10_30_100"]["runs"], 9)
        self.assertEqual(sum(row["runs"] for row in rows if not row.get("conditional")), 103)
        self.assertEqual(sum(row["runs"] for row in rows if row.get("conditional")), 2)

    def test_matched_e0b_steps_follow_flop_equality(self):
        steps = BP.e0b_steps(w1_steps=48_828, head_steps=9_766,
                             w1_flops=246_243_917_824, head_flops=19_651_362_816,
                             e0_flops=54_496_591_872)
        self.assertEqual(steps, 224_152)
        self.assertEqual(BP.e0b_steps_train_py(48_828, 9_766, 246_243_917_824, 54_496_591_872), 230_397)


if __name__ == "__main__":
    unittest.main()
