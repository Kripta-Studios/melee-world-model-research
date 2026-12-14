"""Synthetic gym geometry, independent of encoders, files and accelerators."""
import json

import numpy as np
import pytest

from dwm.eval.gym_geometry import noise, pca, plausibility, sensitivity


def test_gym_pca_fit_only_train_reconstruct_in_original_coordinates():
    center = np.array([3., 40., -7.])
    axes = np.diag([10., 2., 1.])
    train = np.vstack((axes, -axes)) + center
    values = np.array([[8., 21., 20000.], [1., 62., -10000.]])
    clean = values.copy()
    result = pca(train, values)
    assert set(result) == {"90", "99"}
    for level, k, ratio in (("90", 1, 100/105), ("99", 2, 104/105)):
        rows, meta = result[level]
        assert rows.shape == values.shape and rows.dtype == np.float32
        assert meta["components"] == k and meta["retained"] == pytest.approx(ratio)
        assert meta["train_scale"] == pytest.approx(np.sqrt(35.))
        assert meta["total_variance"] == pytest.approx(35.)
        expected = clean.copy()
        expected[:, k:] = center[k:]
        np.testing.assert_array_equal(rows, expected)
        assert meta == pca(train, values[:1]*1e5)[level][1]
    np.testing.assert_array_equal(values, clean)


def test_gym_pca_exact_boundary_full_rank_and_constant_train():
    axes = np.diag([3., 1.])
    train = np.vstack((axes, -axes))
    values = np.array([[3., 2.], [11., 0.]], dtype=np.float32)
    results = pca(train, values)
    assert results["90"][1]["components"] == 1
    assert results["99"][1]["components"] == 2
    np.testing.assert_array_equal(results["99"][0], values)
    assert not np.shares_memory(results["99"][0], values)
    const = np.full((7, 2), .1)
    for rows, meta in pca(const, values).values():
        np.testing.assert_array_equal(rows, np.full_like(values, .1))
        assert meta["components"] == 0 and meta["retained"] is None
        assert meta["train_scale"] == meta["total_variance"] == 0.
        json.dumps(meta, allow_nan=False)
    np.testing.assert_array_equal(noise(const, values, np.ones_like(values)), values)


def test_gym_sensitivity_distinguishes_displacement_and_global_scale():
    x = np.array([[-1., 0.], [1., 0.]]) + 500.
    changed = x + [[3., 4.], [0., 0.]]
    row = sensitivity(x, changed)
    assert row == dict(n=2, absolute=2.5, relative=2.5, unchanged=1, scale=1.)
    scaled = sensitivity(10*x, 10*changed)
    assert scaled["absolute"] == 25. and scaled["relative"] == row["relative"]
    const = sensitivity(np.ones((4, 3)), np.zeros((4, 3)))
    assert const["absolute"] == pytest.approx(np.sqrt(3.))
    assert const["relative"] is None and const["scale"] == 0.
    json.dumps(const, allow_nan=False)


def test_gym_noise_uses_supplied_draws_and_training_radius():
    train = np.array([[-3., -4.], [3., 4.]]) + 20.
    x = np.array([[0., 2.], [20., -50.], [2., 1.]])
    z = np.array([[1., -1.], [0., 0.], [3., 2.]])
    expected = (x + .25 / np.sqrt(2.) * z).astype(np.float32)
    actual = noise(train, x, z)
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(noise(train, x, z), expected)
    np.testing.assert_array_equal(noise(train, x[:1], z[:1]), expected[:1])


def test_gym_p95_excludes_whole_source_game_and_keeps_threshold_ties_inside():
    train = np.array([[0.], [0.], [1.], [11.], [12.], [12.]])
    games = np.repeat(["a", "b"], 3)
    picked = [0, 1, 4, 5]
    # Nearest eligible rows are the unpicked 11 and 1, distance 11 both ways.
    # Evaluation uses every training row, including those omitted from calibration.
    values = np.array([[-11.], [1.], [23.], [24.]])
    result = plausibility(train, values, train[picked], games, games[picked])
    assert result["reference_n"] == 4 and result["reference_games"] == 2
    assert result["train_n"] == 6 and result["train_games"] == 2
    assert result["p95"] == result["reference_mean"] == 11.
    assert result["n"] == 4 and result["mean"] == 8.5 and result["median"] == 11.
    assert result["outside"] == 1 and result["fraction_outside"] == .25
    other = plausibility(train, values*1000, train[picked], games, games[picked])
    assert other["p95"] == result["p95"] and other["outside"] == 4
    json.dumps(result, allow_nan=False)


def test_gym_neighbors_match_brute_force_across_blocks_and_overlapping_games():
    rng = np.random.default_rng(42)
    train = rng.normal(size=(480, 12)).astype(np.float32)
    games = np.arange(len(train)) % 80
    values = rng.normal(size=(530, 12)).astype(np.float32)
    values[:8] = train[:8]
    query_games = np.arange(len(values)) % 93
    observed = train[:300]

    def direct(rows, ids):
        x = train.astype(np.float64)
        return np.array([np.linalg.norm(x[games != game] - q, axis=1).min()
                         for q, game in zip(rows, ids)])

    ref = direct(observed, games[:len(observed)])
    distances = direct(values, query_games)
    threshold = np.percentile(ref, 95)
    result = plausibility(train, values, observed, games, games[:len(observed)], value_games=query_games)
    assert result["p95"] == pytest.approx(threshold, abs=1e-12)
    assert result["mean"] == pytest.approx(distances.mean(), abs=1e-12)
    assert result["median"] == pytest.approx(np.median(distances), abs=1e-12)
    assert result["outside"] == int((distances > threshold).sum())


def test_gym_exact_neighbor_cancellation_and_constant_reference():
    train = np.array([[1.e10 + 3], [1.e10 + 1], [-1.e10]])
    result = plausibility(train, [[1.e10]], train, [1, 2, 3], [1, 2, 3])
    assert result["mean"] == 1.
    zeros = np.zeros((4, 2))
    result = plausibility(zeros, [[0., 0.], [3., 4.]], zeros, [1, 1, 2, 2], [1, 1, 2, 2])
    assert result["p95"] == 0. and result["mean"] == 2.5 and result["outside"] == 1


def test_gym_geometry_rejects_misaligned_inputs_and_missing_neighbors():
    x = np.ones((4, 2))
    for bad in (np.ones((4, 3)), x[:0], x.ravel(), x*np.nan):
        with pytest.raises(ValueError):
            pca(x, bad)
        with pytest.raises(ValueError):
            sensitivity(x, bad)
        with pytest.raises(ValueError):
            noise(x, x, bad)
    with pytest.raises(ValueError):
        sensitivity(x, x[:1])
    with pytest.raises(ValueError):
        plausibility(x, x, x, [0, 1], [1, 2, 3, 4])
    with pytest.raises(ValueError, match="no other training game"):
        plausibility(x, x, x, [0]*4, [0]*4)
    with pytest.raises(ValueError):
        plausibility(x, x, x, [0, 0, 1, 1], [0]*4, value_games=[2, 3])
