"""Synthetic replay diagnostics independent of the simulator and checkpoints."""
import numpy as np
import pytest

from dwm.eval import gym_future as future


CONT = ("pos_x", "pos_y", "vel_air_x_self", "vel_y_self",
        "vel_x_attack", "vel_y_attack", "vel_ground_x_self")


def test_gym_future_ridge_closed_form_and_training_only_normalization():
    train = np.array([[8, 3], [12, 3]], dtype=np.float32)
    target = np.array([[5, -8], [9, 2]], dtype=np.float32)
    state = future.fit_transition(train, target)
    # Source coordinate standardizes to +/-1, the other is constant.
    expected = np.array([[7., -3.], [7 + 4 / 1.001, -3 + 10 / 1.001]])
    valid = np.array([[10, 5], [14, -100]], dtype=np.float32)
    pred = future.predict_transition(state, valid)
    assert pred.dtype == np.float32
    np.testing.assert_allclose(pred, expected, rtol=1e-6)
    np.testing.assert_array_equal(pred[:1], future.predict_transition(state, valid[:1]))
    repeated = future.fit_transition(np.tile(train, (3, 1)), np.tile(target, (3, 1)))
    np.testing.assert_allclose(future.predict_transition(repeated, valid), pred)
    # Predictions are direct per horizon, with independent intercepts.
    shifted = future.fit_transition(train, target + 9)
    np.testing.assert_allclose(future.predict_transition(shifted, valid), pred + 9, rtol=1e-6)


def test_gym_future_jepa_restores_training_row_statistics():
    # Row means 2, 8, population standard deviations 1, 3.
    train = np.array([[1., 3.], [5., 11.]])
    raw = np.array([[4., 8.], [9., 9.], [0., -2.]])
    restored = future.denormalize_jepa(raw, train)
    assert restored.dtype == np.float32
    a, b = 4 / np.sqrt(4 + 1e-5), 2 / np.sqrt(1 + 1e-5)
    np.testing.assert_allclose(restored, [[5-a, 5+a], [5, 5], [5+b, 5-b]], rtol=1e-7)
    np.testing.assert_array_equal(restored[:1], future.denormalize_jepa(raw[:1] - 50, train))
    np.testing.assert_array_equal(future.denormalize_jepa(raw, np.full_like(train, 3)), np.full_like(raw, 3))


def test_gym_future_latent_skill_and_zero_persistence():
    y = np.arange(6, dtype=np.float32).reshape(3, 2)
    assert future.latent_errors(y+2, y, y-1) == dict(
        n=3, width=2, persistence_mse=4., imagined_mse=1., skill_vs_persistence=.75)
    assert future.latent_errors(y, y, y+1)["skill_vs_persistence"] is None
    assert future.latent_errors(y+1, y, y+2)["skill_vs_persistence"] == -3.


@pytest.mark.parametrize("horizon", [1, 2, 4, 6, 12])
def test_gym_future_kinematics_and_role_alignment(horizon):
    rows = np.zeros((2, 2, 61), np.float32)
    rows[:, :, 18:32] = np.nan  # Controller data is irrelevant to both baselines.
    rows[:, 0, 14] = [1, 0]
    rows[:, 1, 14] = [0, 1]
    rows[:, 0, :7] = [10, 20, 2, 4, -1, 2, 7]
    rows[:, 1, :7] = [-10, -20, -3, -5, 1, -3, -8]
    own, rival = ("pos_x", "own"), ("pos_x", "opponent")
    height, shield = ("pos_y", "opponent"), ("shield", "own")
    now = {own: rows[:, 0, 0], rival: rows[:, 1, 0], height: rows[:, 1, 1], shield: np.ones(2)}
    then = {own: now[own] + horizon * np.array([1., 6.]),
            rival: now[rival] + horizon * np.array([-7., -2.]),
            height: now[height] - 8 * horizon, shield: np.ones(2)}
    imagined = {k: v + 3 for k, v in then.items()}
    report = future.compare(rows, CONT, horizon, now, then, then, imagined)
    assert report == future.compare(rows, dict(zip(CONT, range(7))), horizon, now, then, then, imagined)
    for row in report.values():
        assert row["n"] == 2
        assert row["kinematics"]["mae"] == row["observed"]["mse"] == 0.
        assert row["imagined"]["rmse"] == 3.
    assert report["pos_x/own"]["persistence"]["mae"] == 3.5 * horizon
    assert report["pos_x/opponent"]["persistence"]["mae"] == 4.5 * horizon
    assert report["pos_y/opponent"]["persistence"]["mae"] == 8 * horizon
    assert report["shield/own"]["observed"]["r2"] is None
    assert report["pos_x/own"]["observed"]["r2"] == 1.


def test_gym_future_probabilities_include_both_binary_columns():
    rows = np.zeros((2, 2, 61), np.float32)
    keys = {("action", "own"): 5, ("facing", "opponent"): 3,
            ("jumps_left", "own"): 7, ("recovery", "opponent"): 2}
    now = {k: np.array([0, 1]) for k in keys}
    then = {k: np.array([0, c - 1]) for k, c in keys.items()}
    then["recovery", "opponent"] = np.array([0, 0])
    obs = {k: np.eye(c)[then[k]] for k, c in keys.items()}
    imagined = {k: np.full((2, c), 1. / c) for k, c in keys.items()}
    report = future.compare(rows, CONT, 1, now, then, obs, imagined)
    for (field, role), c in keys.items():
        row = report[f"{field}/{role}"]
        assert row["observed"] == dict(accuracy=1., brier=0.)
        assert row["imagined"]["brier"] == pytest.approx(1. - 1. / c)
        assert row["persistence"] == row["kinematics"] == dict(accuracy=.5, brier=1.)
    np.testing.assert_array_equal(obs["recovery", "opponent"], [[1, 0], [1, 0]])


def test_gym_future_rejects_misaligned_inputs():
    x = np.zeros((3, 2))
    with pytest.raises(ValueError):
        future.fit_transition(x, x[:2])
    with pytest.raises(ValueError):
        future.denormalize_jepa(x, x[:, :1])
    with pytest.raises(ValueError):
        future.latent_errors(x, x, x + np.inf)
    rows = np.zeros((3, 2, 61), np.float32)
    y = {("action", "own"): np.zeros(3, dtype=np.int64)}
    p = {("action", "own"): np.full((3, 2), .5)}
    with pytest.raises(ValueError):
        future.compare(rows, CONT, 8, y, y, p, p)
    with pytest.raises(ValueError):
        future.compare(rows, CONT, 1, y, y, p, {})
    with pytest.raises(ValueError):
        future.compare(rows, CONT, 1, y, y, p, {("action", "own"): x})
    with pytest.raises(ValueError):
        future.compare(rows, CONT, 1, y, y, p, {("action", "own"): p["action", "own"][:1]})
