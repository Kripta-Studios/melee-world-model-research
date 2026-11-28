import importlib.util
import unittest
from collections import namedtuple
from pathlib import Path


MODULE = Path(__file__).with_name("faynt_present_override.py")
spec = importlib.util.spec_from_file_location("faynt_present_override", MODULE)
override = importlib.util.module_from_spec(spec)
spec.loader.exec_module(override)


Player = namedtuple("Player", "x y action controller")
Game = namedtuple("Game", "p0 p1 stage")


class ConstantVelocityTest(unittest.TestCase):
    def test_first_observation_predicts_no_displacement(self):
        estimator = override.ConstantVelocityEstimator()
        self.assertEqual(estimator.predict(3.0, -2.0), (0.0, 0.0))

    def test_later_observation_repeats_last_displacement(self):
        estimator = override.ConstantVelocityEstimator()
        estimator.predict(3.0, -2.0)
        self.assertEqual(estimator.predict(4.5, 1.0), (1.5, 3.0))

    def test_reset_discards_history(self):
        estimator = override.ConstantVelocityEstimator()
        estimator.predict(3.0, -2.0)
        estimator.reset()
        self.assertEqual(estimator.predict(9.0, 7.0), (0.0, 0.0))


class MaskAndMetricsTest(unittest.TestCase):
    def test_apply_prediction_changes_only_rival_xy(self):
        game = Game(Player(1, 2, 3, "mine"), Player(4, 5, 6, "theirs"), 7)
        predicted = override.with_predicted_rival_position(game, 0.25, -0.5)
        self.assertEqual(predicted.p1.x, 4.25)
        self.assertEqual(predicted.p1.y, 4.5)
        self.assertEqual(predicted.p1.action, game.p1.action)
        self.assertEqual(predicted.p1.controller, game.p1.controller)
        self.assertEqual(predicted.p0, game.p0)
        self.assertEqual(predicted.stage, game.stage)

    def test_metrics_score_only_after_next_observation(self):
        metrics = override.PredictionMetrics()
        metrics.observe(0, 10.0, 20.0, reset=True)
        self.assertEqual(metrics.summary()["evaluated"], 0)
        metrics.set_prediction(0, 11.0, 22.0, baseline_x=10.0, baseline_y=20.0)
        metrics.observe(0, 12.0, 20.0, reset=False)
        summary = metrics.summary()
        self.assertEqual(summary["evaluated"], 1)
        self.assertEqual(summary["mae_x"], 1.0)
        self.assertEqual(summary["mae_y"], 2.0)
        self.assertEqual(summary["persistence_mae_x"], 2.0)
        self.assertEqual(summary["persistence_mae_y"], 0.0)


if __name__ == "__main__":
    unittest.main()
