import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from analyze import extract_openings


def arrays(n=220):
    a = {
        "frame_id": np.arange(n),
        "percent": np.zeros((n, 2), dtype=float),
        "stocks": np.full((n, 2), 4, dtype=int),
        "pos_x": np.zeros((n, 2), dtype=float),
        "pos_y": np.zeros((n, 2), dtype=float),
    }
    a["pos_x"][:, 1] = 20
    return a


class OpeningTests(unittest.TestCase):
    def test_stock_transition_is_reset_anchor(self):
        a = arrays()
        a["percent"][20:, 1] = 5
        a["stocks"][80:, 0] = 3
        a["percent"][80:, 0] = 0
        a["percent"][100:, 0] = 7
        rows = extract_openings(a, "BATTLEFIELD", 0)
        self.assertEqual([x["latency"] for x in rows], [20, 20])

    def test_simultaneous_initial_trade_is_excluded(self):
        a = arrays()
        a["percent"][30:, 0] = 4
        a["percent"][30:, 1] = 5
        self.assertEqual(extract_openings(a, "BATTLEFIELD", 0), [])


if __name__ == "__main__":
    unittest.main()
