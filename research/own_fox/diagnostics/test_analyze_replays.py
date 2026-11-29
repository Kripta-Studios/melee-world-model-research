import unittest

import numpy as np

from analyze_replays import damage_events, stick_zone


class DiagnosticHelpersTest(unittest.TestCase):
    def test_damage_does_not_cross_stock_reset(self):
        percent = np.array([0.0, 12.0, 20.0, 0.0, 0.0, 5.0])
        stocks = np.array([4, 4, 4, 3, 3, 3])
        delta, clusters, total = damage_events(percent, stocks)
        self.assertEqual(clusters, 2)
        self.assertEqual(total, 25.0)
        self.assertEqual(delta[3], -20.0)

    def test_stick_zones(self):
        self.assertEqual(stick_zone(0.0, 0.0), "neutral")
        self.assertEqual(stick_zone(1.0, 0.0), "right")
        self.assertEqual(stick_zone(-0.8, 0.8), "up_left")


if __name__ == "__main__":
    unittest.main()
