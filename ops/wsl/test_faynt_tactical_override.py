import importlib.util
import sys
import types
import unittest
from collections import namedtuple
from pathlib import Path
from unittest.mock import patch

import numpy as np


MODULE = Path(__file__).with_name("faynt_tactical_override.py")
spec = importlib.util.spec_from_file_location("faynt_tactical_override", MODULE)
override = importlib.util.module_from_spec(spec)
spec.loader.exec_module(override)


Player = namedtuple("Player", "x y percent on_ground")
Game = namedtuple("Game", "p0 p1 stage")


def proposal(main_x=0.5, main_y=0.5, c_x=0.5, c_y=0.5):
    # main x/y, c x/y, shoulder, A B X Y Z L R D_UP
    return np.array([main_x, main_y, c_x, c_y, 0.0] + [0.0] * 8, np.float32)


class SpecTest(unittest.TestCase):
    def test_only_explicit_risk1_spec_enables_selector(self):
        self.assertEqual(override.tactical_mode("faynt:10M-Arena,tactical=risk1"), "risk1")
        self.assertIsNone(override.tactical_mode("faynt:10M-Arena"))

    def test_unknown_mode_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unsupported tactical selector"):
            override.tactical_mode("faynt:10M-Arena,tactical=oracle")


class RiskSelectorTest(unittest.TestCase):
    def test_central_play_is_unchanged(self):
        game = Game(Player(0.0, 0.0, 140, True), Player(10.0, 0.0, 0, True), 31)
        action = proposal(main_x=1.0, c_x=1.0)
        selected, reason = override.select_risk1(game, action)
        np.testing.assert_array_equal(selected, action)
        self.assertEqual(reason, "unchanged")

    def test_offstage_outward_proposal_is_steered_inward(self):
        game = Game(Player(70.0, -4.0, 20, False), Player(0.0, 0.0, 0, True), 31)
        action = proposal(main_x=1.0, main_y=0.8, c_x=1.0, c_y=0.2)
        selected, reason = override.select_risk1(game, action)
        self.assertEqual(reason, "offstage_inward")
        self.assertEqual(float(selected[0]), 0.0)
        self.assertAlmostEqual(float(selected[1]), 0.8)
        self.assertEqual(tuple(map(float, selected[2:4])), (0.5, 0.5))
        np.testing.assert_array_equal(selected[4:], action[4:])

    def test_offstage_inward_proposal_is_not_changed(self):
        game = Game(Player(70.0, -4.0, 20, False), Player(0.0, 0.0, 0, True), 31)
        action = proposal(main_x=0.0, main_y=0.8, c_x=0.0)
        selected, reason = override.select_risk1(game, action)
        np.testing.assert_array_equal(selected, action)
        self.assertEqual(reason, "unchanged")

    def test_high_percent_grounded_edge_outward_proposal_is_neutralized(self):
        game = Game(Player(-60.0, 0.0, 125, True), Player(0.0, 0.0, 0, True), 31)
        action = proposal(main_x=0.0, c_x=0.0)
        selected, reason = override.select_risk1(game, action)
        self.assertEqual(reason, "high_percent_edge")
        self.assertEqual(tuple(map(float, selected[:4])), (0.5, 0.5, 0.5, 0.5))
        np.testing.assert_array_equal(selected[4:], action[4:])


class InstallIntegrationTest(unittest.TestCase):
    def test_only_tactical_instance_changes_action_before_normal_queue(self):
        pressed = []
        action = proposal(main_x=1.0, main_y=0.8, c_x=1.0, c_y=0.2)
        offstage = Game(Player(70.0, -4.0, 20, False), Player(0.0, 0.0, 0, True), 31)

        class FakeBrain:
            def __init__(self, spec, seats, seed=0, check=False, graph=True):
                self.seats = seats
                self.parsers = [None] * len(seats)
                self.own = False
                self.last_read = [None] * len(seats)
                self.queued = np.tile(proposal(), (len(seats), 1, 1))
                self.controllers = ["controller"] * len(seats)
                self.step = lambda games, reset: np.tile(action, (len(seats), 1))

            def reader(self, port):
                return lambda state: state

            def report(self):
                return {"base": True}

        fake_faynt = types.ModuleType("farm.faynt")
        fake_faynt.FayntBrain = FakeBrain
        fake_faynt.NEUTRAL = proposal()
        fake_faynt.controller_of = lambda packed: packed
        fake_faynt.press = lambda controller, packed: pressed.append(np.array(packed, copy=True))
        fake_farm = types.ModuleType("farm")
        fake_farm.faynt = fake_faynt
        frame = types.SimpleNamespace(fresh={0: True})

        with patch.dict(sys.modules, {"farm": fake_farm, "farm.faynt": fake_faynt}):
            override.install()
            baseline = FakeBrain("faynt:10M-Arena", [(0, 1)])
            baseline.decide({0: offstage}, frame)
            tactical = FakeBrain("faynt:10M-Arena,tactical=risk1", [(0, 1)])
            tactical.decide({0: offstage}, frame)

        np.testing.assert_array_equal(pressed[0], action)
        self.assertEqual(float(pressed[1][0]), 0.0)
        self.assertEqual(tuple(map(float, pressed[1][2:4])), (0.5, 0.5))
        self.assertEqual(tactical.tactical_metrics.summary()["reasons"], {"offstage_inward": 1})

if __name__ == "__main__":
    unittest.main()
