"""Synthetic, independently ranked M-PERM-obs examples."""
import numpy as np
import pytest

from dwm.eval.field_scores import FIELDS
from dwm.eval.perm_statistics import associations, rankcorr


LAGS = (1, 2, 4, 8, 16)


def _reference(x, y):
    # Independent pairwise definition of a centered rank, including ties.
    def ranks(a):
        return np.array([sum(int(z < v) - int(z > v) for z in a) for v in a], float)

    a, b = ranks(x), ranks(y)
    return (a @ b) / np.sqrt((a @ a) * (b @ b))


def test_rankcorr_sign_ties_and_broadcast():
    x = np.array([[[1, 1, 3]], [[5, 5, 2]]])
    y = np.array([[1, 2, 3], [4, 4, 7], [5, 5, 2]])
    c = np.sqrt(3) / 2
    result = rankcorr(x, y)
    assert result.shape == (2, 3)
    np.testing.assert_allclose(result, [[c, 1., -1.], [-c, -1., 1.]])
    assert rankcorr([1, 2, 3], [3, 2, 1]).shape == ()
    # A float64 cast before ranking would manufacture a tie.
    assert rankcorr([2**54, 2**54 + 1, 2**54 + 2], [1, 2, 3]) == 1.


def test_rankcorr_many_tied_runs():
    rng = np.random.default_rng(128)
    x = rng.integers(0, 5, size=(31, 14))
    y = rng.integers(0, 4, size=(31, 14))
    expected = [_reference(a, b) for a, b in zip(x, y)]
    np.testing.assert_allclose(rankcorr(x, y), expected, atol=1e-15)
    np.testing.assert_allclose(rankcorr(y[:, ::-1], x[:, ::-1]), expected, atol=1e-15)


def test_rankcorr_undefined_rows_are_never_filtered():
    bad = np.array([[1, 1, 1], [1, np.nan, 3], [np.inf, 2, 3], [1, -np.inf, 3]])
    assert np.isnan(rankcorr(bad, [1, 2, 3])).all()
    assert np.isnan(rankcorr([1, 2, 3], bad)).all()
    assert np.isnan(rankcorr([1], [0]))
    assert np.isnan(rankcorr([], []))
    with pytest.raises(ValueError):
        rankcorr(np.ones((5, 2)), np.ones((5, 3)))


def test_associations_means_before_ranks_and_loss_direction():
    # The last two families have discordant components. Their means are
    # (8, 9) for persistence and (-8, -9) for random-minus-model.
    x = np.array([1, 2, 3, 4, 5, 6, 7, 0, 16, -1, 7, 9, 10, 20], float)
    gap = np.array([-1, -2, -3, -4, -5, -6, -7, -16, 0, -20, -10, -9, -7, 1], float)
    p = np.tile(x, (4, len(LAGS), 1))
    p[:, 1::2] *= -1
    g = np.tile(gap, (4, 1))
    report = associations(FIELDS, p, g, LAGS)
    assert set(report) == {"families", "continuous", "discrete", "scalars"}
    for group, values in report.items():
        assert tuple(values) == tuple(map(str, LAGS))
        coefficient = _reference(x, gap) if group == "scalars" else -1.
        for j, row in enumerate(values.values()):
            expected = coefficient * (-1)**j
            assert row["value"] == pytest.approx(expected)
            assert row["ci95"] == pytest.approx([expected, expected])
            assert row["valid"] == 3 and row["undefined"] == 0
    assert report["scalars"]["1"]["value"] != -1.


def test_associations_paired_intervals_missing_values_and_constants():
    x = np.arange(len(FIELDS), dtype=float)
    p = np.tile(x, (5, len(LAGS), 1))
    g = np.tile(x, (5, 1))
    g[2] *= -1
    g[3] = .123456789
    g[4, FIELDS.index("action")] = np.nan
    p[0, 2, FIELDS.index("vel_x_attack")] = np.inf
    p[1, 4] *= -1
    report = associations(FIELDS, p, g, LAGS)
    for name in ("families", "scalars", "discrete"):
        row = report[name]["1"]
        assert row["value"] == 1. and row["valid"] == row["undefined"] == 2
        assert row["ci95"] == pytest.approx([-.95, .95])
        assert report[name]["16"]["ci95"] == [-1., -1.]
    assert report["continuous"]["1"]["valid"] == 3
    assert report["discrete"]["4"]["value"] == 1.
    for name in ("families", "scalars", "continuous"):
        row = report[name]["4"]
        assert row["value"] is None and row["ci95"] is None
    assert associations(FIELDS, p, g, LAGS) == report


def test_associations_requires_aligned_panel():
    p = np.ones((3, 5, len(FIELDS)))
    g = p[:, 0]
    for fields, persistence, gaps, lags in (
        (FIELDS[::-1], p, g, LAGS), (FIELDS, p, g, LAGS[::-1]),
        (FIELDS, p, g[:-1], LAGS), (FIELDS, p[:, :-1], g, LAGS),
    ):
        with pytest.raises(ValueError):
            associations(fields, persistence, gaps, lags)
