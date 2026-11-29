from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PreregTests(unittest.TestCase):
    def setUp(self):
        self.p = json.loads((ROOT / "prereg.json").read_text())

    def test_complete_balanced_cells(self):
        cells = self.p["cells"]
        self.assertEqual(8, len(cells))
        self.assertEqual(8, len({x["id"] for x in cells}))
        self.assertEqual(8, len({x["slippi_port"] for x in cells}))
        for opponent in ("cpu:9", "faynt:10M-Arena"):
            observed = {(x["stage"], x["candidate_port"])
                        for x in cells if x["opponent"] == opponent}
            expected = {(s, p) for s in ("BATTLEFIELD", "FINAL_DESTINATION") for p in (1, 2)}
            self.assertEqual(expected, observed)

    def test_resources_are_bounded(self):
        r = self.p["resources"]
        self.assertEqual("strictly sequential", r["schedule"])
        self.assertFalse(r["gpu"])
        self.assertEqual(2, r["torch_threads_per_learned_bot"])
        self.assertEqual(2, r["faynt_threads"])

    def test_no_external_artifacts_in_output_path(self):
        self.assertTrue(self.p["resources"]["outputs_outside_repository"].startswith("/home/alvaro/melee-data/"))


class HelpersTests(unittest.TestCase):
    def test_final_stocks_uses_last_postframe(self):
        m = load("validate_block")
        class Post: stocks = [4, 3, 2]
        class Leader: post = Post()
        class Port: leader = Leader()
        class Frames: ports = [Port(), Port()]
        class Game: frames = Frames()
        self.assertEqual({1: 2, 2: 2}, m.final_stocks(Game()))

    def test_postframe_winner_uses_stocks_then_lower_percent(self):
        m = load("validate_block")
        self.assertEqual(1, m.postframe_winner({1: 2, 2: 1}, {1: 99.0, 2: 0.0}))
        self.assertEqual(2, m.postframe_winner({1: 2, 2: 2}, {1: 44.0, 2: 12.0}))
        self.assertIsNone(m.postframe_winner({1: 2, 2: 2}, {1: 12.0, 2: 12.0}))

    def test_placement_winner_is_unique_and_ports_are_one_based(self):
        m = load("validate_block")
        class Player:
            def __init__(self, port, placement):
                self.port, self.placement = port, placement
        class End: players = [Player(0, 0), Player(1, 1)]
        class Game: end = End()
        self.assertEqual(1, m.placement_winner(Game()))
        End.players = [Player(0, 0), Player(1, 0)]
        self.assertIsNone(m.placement_winner(Game()))


if __name__ == "__main__":
    unittest.main()
