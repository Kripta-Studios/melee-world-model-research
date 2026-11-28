import sys
import unittest
import hashlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model as M
import selector as S


class RecoveryModel(unittest.TestCase):
    def test_regularized_fit_remains_finite_on_separable_data(self):
        f = np.r_[np.zeros((50, 2)), np.ones((50, 2)) * 1000]
        a = np.r_[np.zeros(50), np.ones(50)]
        y = np.r_[np.zeros(50), np.ones(50)]
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            m = M.Logistic(l2=3).fit(f, a, y)
        self.assertTrue(np.isfinite(m.coef).all())
        self.assertTrue(np.isfinite(m.predict(f, a)).all())

    def test_action_class_is_center_relative(self):
        x = np.array([60, 60, -60, -60, 60])
        joy = np.array([-50, 0, 50, 0, 50])
        np.testing.assert_array_equal(M.action_class(x, joy), [1, 0, 1, 0, -1])

    def test_future_stock_label_does_not_cross_game(self):
        stocks = np.array([4, 4, 3, 3, 4, 4, 4, 3])
        got = M.loss_within(stocks, horizon=2)
        np.testing.assert_array_equal(got, [1, 1, 0, 0, 0, 1, 0, 0])

    def test_auc_uses_average_ranks_for_ties(self):
        self.assertEqual(M.metrics([0, 1], [.5, .5])["auc"], .5)

    def test_next_action_is_aligned_to_state_f(self):
        got = M.next_action_class(np.array([60, 60, 60]), np.array([50, -50, 0]))
        np.testing.assert_array_equal(got, [1, 0])

    def test_selector_abstains_without_both_action_supports(self):
        support = {(0, 0): 50, (0, 1): 2}
        self.assertEqual(M.select_action(.4, .2, cell=0, support=support, min_support=10, margin=.05), -1)
        support[0, 1] = 50
        self.assertEqual(M.select_action(.4, .2, cell=0, support=support, min_support=10, margin=.05), 1)
        self.assertEqual(M.select_action(.22, .20, cell=0, support=support, min_support=10, margin=.05), -1)

    def test_runtime_action_changes_only_main_x(self):
        proposal = np.arange(13, dtype=np.float32) / 12
        inward = S.apply_action(proposal, 1, x=60)
        stay = S.apply_action(proposal, 0, x=60)
        np.testing.assert_array_equal(inward[1:], proposal[1:])
        np.testing.assert_array_equal(stay[1:], proposal[1:])
        self.assertEqual(inward[0], 0.0)
        self.assertEqual(stay[0], 0.5)

    def test_runtime_other_proposal_is_not_eligible(self):
        self.assertEqual(S.proposal_class(x=60, main_x=1.0), -1)
        self.assertEqual(S.proposal_class(x=60, main_x=0.5), 0)
        self.assertEqual(S.proposal_class(x=60, main_x=0.0), 1)

    def test_report_exposes_abstention_and_intervention_rates(self):
        selector = S.RecoverySelector.__new__(S.RecoverySelector)
        selector.frames, selector.considered, selector.intervened, selector.abstained = 100, 20, 5, 75
        report = selector.report()
        self.assertEqual(report["intervention_per_frame"], .05)
        self.assertEqual(report["intervention_per_considered"], .25)
        self.assertEqual(report["abstention_per_frame"], .75)

    def test_expanded_val_selection_is_hash_ordered_and_val_only(self):
        games = [{"sha1": c * 40, "split": split} for c, split in (("a", "val"), ("b", "train"),
                                                                          ("c", "val"), ("d", "val"))]
        got = M.select_val_games(games, 2)
        expected = sorted([games[0], games[2], games[3]],
                          key=lambda g: hashlib.sha256(g["sha1"].encode()).hexdigest())[:2]
        self.assertEqual(got, expected)


if __name__ == "__main__":
    unittest.main()
