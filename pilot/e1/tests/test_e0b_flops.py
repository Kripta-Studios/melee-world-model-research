"""Regresión de igualdad de cómputo E0b."""
from __future__ import annotations

import math
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import train as TR  # noqa: E402


class TestE0bFlops(unittest.TestCase):
    def test_uses_pretraining_plus_real_frozen_head_flops(self):
        total, meta = TR.matched_total_steps(
            base_steps=9_766, flops_step=54_496_591_872,
            pretraining_flops=48_828 * 246_243_917_824,
            head_flops=9_766 * 19_651_362_816)
        self.assertEqual(total, math.ceil((48_828 * 246_243_917_824 + 9_766 * 19_651_362_816)
                                          / 54_496_591_872))
        self.assertEqual(meta["status"], "confirmatory_exact")

    def test_missing_head_measurement_is_not_confirmatory(self):
        with self.assertRaisesRegex(ValueError, "cabeza congelada"):
            TR.matched_total_steps(9_766, 54_496_591_872, 48_828 * 246_243_917_824)

    def test_legacy_formula_requires_explicit_opt_in(self):
        total, meta = TR.matched_total_steps(9_766, 54_496_591_872, 300 * 246_243_917_824,
                                             allow_legacy=True)
        self.assertEqual(total, 9_766 + math.ceil(300 * 246_243_917_824 / 54_496_591_872))
        self.assertEqual(meta["status"], "legacy_nonconfirmatory")


if __name__ == "__main__":
    unittest.main()
