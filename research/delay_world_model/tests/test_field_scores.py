"""Synthetic F1 field scores. These tests read no replay, model or registry."""
from io import BytesIO
import json

import numpy as np
import pytest

from dwm.eval import field_scores as fs


@pytest.fixture(scope="module")
def weights():
    # Exact probabilities of the three outcomes of drawing two games twice.
    return np.repeat([[2., 0.], [1., 1.], [0., 2.]], [2500, 5000, 2500], axis=0)


def test_field_families_follow_the_frozen_scalar_order():
    assert len(fs.FAMILIES) == 9
    assert fs.FIELDS == (
        "action", "action_frame", "hitlag_left", "hitstun_left", "facing",
        "jumps_left", "shield", "pos_x", "pos_y", "vel_air_x_self",
        "vel_y_self", "vel_x_attack", "vel_y_attack", "vel_ground_x_self")
    assert fs.FAMILIES["position"] == fs.FIELDS[7:9]
    assert fs.FAMILIES["velocity"] == fs.FIELDS[9:]
    assert fs.EXTRA_FIELDS == ("recovery",)


def test_field_multiclass_brier_views_and_npz_replay(weights):
    train = np.array([0, 0, 1, 1])
    y = np.array([0, 0, 1, 1, 2, 2, 2, 2])
    game = np.repeat([0, 1], 4)
    view = np.tile([0, 1], 4)
    pred = np.eye(3)[[0, 0, 1, 1, 0, 0, 0, 0]]
    saved = pred.copy()
    group = fs.grouped(train, y, pred, game, 3, True, perspective=view)
    np.testing.assert_array_equal(pred, saved)
    np.testing.assert_array_equal(group["n"], [[2., 2.], [2., 2.]])
    np.testing.assert_array_equal(group["loss"], [[0., 0.], [4., 4.]])
    # Training frequencies are (1/2, 1/2, 0), even for a game with only OTHER.
    np.testing.assert_array_equal(group["base_loss"], [[1., 1.], [3., 3.]])
    buf = BytesIO()
    np.savez_compressed(buf, **{"own/action/"+k: v for k, v in group.items()})
    buf.seek(0)
    with np.load(buf, allow_pickle=False) as archive:
        restored = {k: archive["own/action/"+k] for k in group}
    scores = fs.summarize(restored, weights)
    assert scores == fs.summarize(fs.grouped(train, y, pred, game, 3, True), weights)
    assert scores["accuracy"]["value"] == .5
    assert scores["accuracy_known"] == dict(value=1., ci95=[1., 1.], valid=7500, undefined=2500)
    assert scores["other_rate"]["value"] == scores["unseen_rate"]["value"] == .5
    assert scores["brier"]["value"] == 1.
    assert scores["skill"]["value"] == 0.
    assert scores["skill"]["ci95"] == pytest.approx([-1/3, 1.])
    assert scores["skill"]["valid"] == 10_000


def test_field_unseen_known_class_and_binary_recovery(weights):
    game = np.repeat([0, 1], 2)
    action = fs.grouped([0, 1], [0, 1, 2, 3], np.eye(4)[[0, 1, 0, 3]], game, 4, True)
    scores = fs.summarize(action, weights)
    assert scores["accuracy_known"]["value"] == pytest.approx(2/3)
    assert scores["accuracy"]["value"] == .75
    assert scores["other_rate"]["value"] == .25
    assert scores["unseen_rate"]["value"] == .5
    binary = fs.grouped([False, True], [0, 1, 0, 1], np.full((4, 2), .5), game, 2)
    scores = fs.summarize(binary, weights)
    assert scores["brier"]["value"] == .5
    assert scores["skill"]["value"] == 0.
    assert scores["accuracy_known"] == scores["accuracy"]
    assert scores["other_rate"]["value"] == 0.


def test_field_regression_uses_pooled_variance_and_training_mean(weights):
    group = fs.grouped([0., 0.], [1., 1., 5., 5.], [2.]*4, [0, 0, 1, 1])
    scores = fs.summarize(group, weights)
    assert scores["mae"]["value"] == 2.
    assert scores["rmse"]["value"] == pytest.approx(np.sqrt(5))
    # Each game is constant separately, but the pooled panel has SST = 16.
    assert scores["r2"] == dict(value=-.25, ci95=[-.25, -.25], valid=5000, undefined=5000)
    assert scores["skill"]["value"] == pytest.approx(1.-20/52)
    assert scores["skill"]["ci95"] == pytest.approx([0., 1.-9/25])
    point, draws = fs.resampled(group, weights[[0, 2500, -1]], "r2")
    assert point == -.25
    np.testing.assert_allclose(draws, [np.nan, -.25, np.nan], equal_nan=True)
    # A common offset must not destroy the small variance of the field.
    y = 1.e12 + np.arange(4)
    offset = fs.grouped(y, y, y+1, [0, 0, 1, 1])
    assert fs.summarize(offset, weights)["r2"]["value"] == pytest.approx(.2)


def test_field_zero_denominators_are_reported_without_imputation(weights):
    game = np.repeat([0, 1], 2)
    constant = fs.grouped([.1]*3, [.1]*4, [.1]*4, game)
    scores = fs.summarize(constant, weights)
    for metric in ("r2", "skill"):
        assert scores[metric] == dict(value=None, ci95=None, valid=0, undefined=10_000)
    assert scores["mae"]["value"] == 0.
    json.dumps(scores, allow_nan=False)
    y = [0, 0, 1, 1]
    cls = fs.grouped([0, 0], y, np.eye(2)[y], game, 2)
    scores = fs.summarize(cls, weights)
    assert scores["skill"] == dict(value=1., ci95=[1., 1.], valid=7500, undefined=2500)
    assert scores["accuracy"]["valid"] == 10_000


def test_field_contrast_uses_same_game_draw_for_every_arm(weights):
    y = np.tile([0, 0, 1, 1], 2)
    games = np.repeat([0, 1], 4)
    rnd = y.copy()
    rnd[[4, 5]] ^= 1
    model = rnd.copy()
    model[[0, 6]] ^= 1
    groups = {k: fs.grouped(y, y, np.eye(2)[v], games, 2)
              for k, v in (("random", rnd), ("model", model))}
    result = fs.summarize_many(groups, weights, contrasts={"gap": ("random", "model")})
    assert result["random"]["accuracy"]["ci95"] == [.5, 1.]
    assert result["model"]["accuracy"]["ci95"] == [.25, .75]
    assert result["gap"]["accuracy"]["ci95"] == [.25, .25]
    assert result["gap"]["skill"]["ci95"] == [1., 1.]
    diff = fs.paired_difference(groups["model"], groups["random"], weights, "accuracy")
    assert diff["value"] == -.25 and diff["ci95"] == [-.25, -.25]


def test_field_means_average_scores_before_percentiles_and_keep_all_seeds(weights):
    y = np.arange(4.)
    game = np.repeat([0, 1], 2)
    groups = {k: fs.grouped(y, y, y+err, game) for k, err in
              (("a", 0), ("b", 2), ("c", 4), ("control", 5))}
    groups["separate"] = fs.grouped(y, y, y, game)
    kwargs = dict(means={"abc": ("a", "b", "c")}, contrasts={"gap": ("control", "abc")})
    result = fs.summarize_many(groups, weights, block_size=1, **kwargs)
    assert result == fs.summarize_many(groups, weights, block_size=32, **kwargs)
    assert result["abc"]["rmse"]["value"] == 2.
    assert result["gap"]["rmse"]["ci95"] == [3., 3.]
    assert result["abc"]["skill"]["value"] == pytest.approx(
        np.mean([result[k]["skill"]["value"] for k in "abc"]))
    with pytest.raises(ValueError):
        fs.summarize_many(groups, weights, means={"bad": ["a", "a"]})
    with pytest.raises(ValueError):
        fs.summarize_many(groups, weights, contrasts={"bad": ("a", "missing")})


def test_field_rejects_bad_inputs_and_unpaired_panels(weights):
    labels = [0, 1, 0, 1]
    pred = np.eye(2)[labels]
    games = [0, 0, 1, 1]
    for malformed in (pred[:, 0], pred+.1, pred*np.nan, pred*2-0.5):
        with pytest.raises(ValueError):
            fs.grouped(labels, labels, malformed, games, 2)
    for bad_labels in ([0., .5, 0., 1.], [-1, 1, 0, 1], [0, 2, 0, 1], []):
        with pytest.raises(ValueError):
            fs.grouped(bad_labels, labels, pred, games, 2)
    with pytest.raises(ValueError):
        fs.grouped(labels, labels, pred, [0, 0, 2, 2], 2)
    with pytest.raises(ValueError):
        fs.grouped(labels, labels, pred, games, 2, perspective=[0, 1, 1, 1])
    correct = fs.grouped(labels, labels, pred, games, 2)
    mismatch = fs.grouped(labels, labels, pred, [0, 1, 1, 1], 2)
    with pytest.raises(ValueError):
        fs.paired_difference(correct, mismatch, weights, "skill")
    for invalid in (weights[:-1], weights[:, :1], weights+.5, weights*0, weights*np.nan):
        with pytest.raises(ValueError):
            fs.summarize(correct, invalid)
