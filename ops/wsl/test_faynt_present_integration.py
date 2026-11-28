"""Integration checks run from melee-llm/train in Faynt's venv."""
import copy
import unittest
from collections import namedtuple
from types import SimpleNamespace

import numpy as np

from farm import faynt
from faynt_present_override import install


Player = namedtuple("Player", "x y")
Game = namedtuple("Game", "p0 p1")


class FakeBrain:
    def __init__(self):
        self.seats = [(0, 1)]
        self.parsers = [None]
        self.own = False
        self.last_read = [None]
        self.queued = np.zeros((1, 2, len(faynt.NEUTRAL)), np.float32)
        self.controllers = [object()]
        self.present_mode = None
        self.present_estimators = None
        self.present_predictor = None
        self.present_metrics = None
        self.steps = []

    def reader(self, port):
        return lambda state: state

    def step(self, games, reset):
        self.steps.append((copy.deepcopy(games), reset.copy()))
        return np.full((1, len(faynt.NEUTRAL)), 0.25, np.float32)


class DisabledParityTest(unittest.TestCase):
    def test_present_disabled_matches_upstream_decide(self):
        upstream = faynt.FayntBrain.decide
        install()
        overridden = faynt.FayntBrain.decide
        state = Game(Player(1.0, 2.0), Player(3.0, 4.0))
        frame = SimpleNamespace(fresh=np.array([True]))
        records = []
        original_press = faynt.press
        faynt.press = lambda controller, action: records.append(action.copy())
        try:
            a, b = FakeBrain(), FakeBrain()
            upstream(a, {0: state}, frame)
            upstream_records = [x.copy() for x in records]
            records.clear()
            overridden(b, {0: state}, frame)
            self.assertEqual(a.last_read, b.last_read)
            np.testing.assert_array_equal(a.queued, b.queued)
            np.testing.assert_array_equal(a.steps[0][1], b.steps[0][1])
            np.testing.assert_array_equal(upstream_records, records)
        finally:
            faynt.press = original_press


if __name__ == "__main__":
    unittest.main()
