"""M-PERM-obs against direct pair enumeration. All traces are synthetic."""
from collections import Counter
import math

import numpy as np
import pytest

from dwm.eval.persistence import LAGS, Persistence


def _direct(games, name, categorical, lag, weights):
    """Deliberately expand the resampled games and walk forward one frame at a time."""
    pairs = []
    for (fields, ids), count in zip(games, weights):
        x = fields[name]
        for port in range(x.shape[1]):
            for t in range(lag, len(x)):
                if all(ids[j, port] == ids[j-1, port] + 1 for j in range(t-lag+1, t+1)):
                    pairs.extend([(x[t-lag, port], x[t, port])] * int(count))
    if not pairs:
        return np.nan
    a, b = zip(*pairs)
    if len(set(b)) == 1:
        return np.nan
    if not categorical:
        return np.corrcoef(a, b)[0, 1] if len(set(a)) > 1 else np.nan
    n = len(pairs)
    present, future = Counter(a), Counter(b)
    h = -sum(c / n * math.log(c / n) for c in future.values())
    conditional = -sum(c / n * math.log(c / present[x]) for (x, _), c in Counter(pairs).items())
    return 1 - conditional / h


def test_persistence_all_lags_are_signed_and_preserve_port_identity():
    assert LAGS == (1, 2, 4, 8, 16)
    p = Persistence({"slow": 0, "alternating": 0, "binary": 2})
    t = np.arange(53)
    # Port-specific constants are correlated after pooling *pairs*. Joining
    # or interleaving the timelines before slicing would change both answers.
    slow = np.broadcast_to(np.array([2., 11.]), (len(t), 2))
    binary = (t[:, None] + np.array([0, 1])) % 2
    p.add(dict(binary=binary, slow=slow, alternating=2*binary - 1))
    np.testing.assert_array_equal(p.pairs, [2 * (len(t) - np.asarray(LAGS))])
    slow, alternating, binary = p.evaluate([[1]])[0].T
    np.testing.assert_allclose(slow, 1.)
    np.testing.assert_allclose(alternating, [-1., 1., 1., 1., 1.])
    np.testing.assert_allclose(binary, 1.)


def test_persistence_checks_interior_discontinuities_and_keeps_games_separate():
    p = Persistence({"value": 0}, lags=(2, 1, 4))
    # Frame 0 -> 2 has the expected endpoint difference but crosses a skip
    # and a duplicate. The surviving runs have lengths 1, 1, 3 and 2.
    ids = np.array([0, 2, 2, 3, 4, -123, -122])
    rows = np.column_stack((ids, ids + 50))
    p.add(dict(value=rows), frame_ids=ids)
    p.add(dict(value=np.array([1.])))
    np.testing.assert_array_equal(p.pairs, [[2, 6, 0], [0, 0, 0]])
    got = p.evaluate([[1, 1], [0, 2]])
    np.testing.assert_allclose(got[0, :, 0], [1., 1., np.nan])
    assert np.isnan(got[1]).all()


def test_persistence_discrete_uses_future_entropy_and_only_observed_transitions():
    p = Persistence({"action": 179}, lags=(1,))
    # Separate two-frame segments give four transitions. H(Y) = log(2),
    # H(Y|X) = 3/4 H(1/3, 2/3). Reversing the normalization changes the score.
    ids = [0, 1, 9, 10, 2, 3, 11, 12]
    p.add(dict(action=[178, 0, 178, 0, 178, 178, 11, 178]), ids)
    p.add(dict(action=[0, 0, 0, 178, 0, 0, 0, 178]), ids)
    p.add(dict(action=[0, 178, 11, 178, 0, 178, 11, 178]), ids)
    p.add(dict(action=[0]), [0])
    expected = 1 + .75 * (math.log(1/3) + 2 * math.log(2/3)) / (3 * math.log(2))
    np.testing.assert_allclose(p.evaluate(np.eye(4))[:, 0, 0],
                               [expected, 0., np.nan, np.nan], atol=1e-14)
    np.testing.assert_array_equal(p.pairs[:, 0], [4, 4, 4, 0])


def test_persistence_bootstrap_matches_direct_enumeration_with_port_specific_gaps():
    rng = np.random.default_rng(20261212)
    classes = {"action": 179, "pos_x": 0, "facing": 3, "shield": 0, "jumps_left": 7}
    p = Persistence(classes)
    games = []
    for length in (32, 19, 51, 8):
        shape = (length, 2)
        ids = np.tile(np.arange(length)[:, None], (1, 2))
        ids[length//2:, 0] += 3
        ids[4:, 1] -= 1
        data = {"shield": rng.normal(size=shape), "jumps_left": rng.integers(7, size=shape),
                "pos_x": rng.normal(size=shape) + length, "facing": rng.integers(3, size=shape),
                "action": rng.choice([0, 3, 4, 120, 178], size=shape)}
        games.append((data, ids))
        p.add(data, ids)
    weights = np.array([[1, 1, 1, 1], [0, 0, 3, 1], [2, 1, 0, 1], [0, 0, 0, 4]])
    expected = np.array([[[_direct(games, name, k, lag, row) for name, k in classes.items()]
                          for lag in LAGS] for row in weights])
    got = p.evaluate(weights)
    assert got.dtype == np.float64 and got.shape == (4, 5, 5)
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-13)
    for data, ids in games:
        ids.fill(-1)
        for x in data.values():
            x.fill(0)
    np.testing.assert_array_equal(p.evaluate(weights), got)


def test_persistence_full_draw_count_preserves_undefined_constant_games():
    p = Persistence({"x": 0, "facing": 3, "velocity": 0})
    for i, value in enumerate((.1, 70.7)):
        p.add({"x": np.full(37, value), "facing": np.full(37, i),
               "velocity": 1.e12 + np.arange(37)})
    draws = np.repeat([[2, 0], [1, 1], [0, 2]], [2500, 5000, 2500], axis=0)
    w = np.vstack(([1, 1], draws))
    got = p.evaluate(w)
    assert got.shape == (10001, 5, 3)
    np.testing.assert_allclose(got[w[:, 0] == 1, :, :2], 1.)
    assert np.isnan(got[w[:, 0] != 1, :, :2]).all()
    np.testing.assert_allclose(got[:, :, 2], 1.)


def test_persistence_rejects_bad_games_and_weights_without_partial_updates():
    with pytest.raises(ValueError):
        Persistence({"action": 1})
    for lags in ((), (1, 0), (1, 1), (1.5,)):
        with pytest.raises(ValueError):
            Persistence({"x": 0}, lags)
    p = Persistence({"x": 0, "action": 3})
    assert p.pairs.shape == (0, len(LAGS))
    good = dict(x=[1., 2.], action=[0, 2])
    for bad in (dict(x=[1., 2.]), dict(good, x=[1., np.nan]), dict(good, action=[1, 3]),
                dict(good, action=[.5, 1]), dict(good, x=np.zeros((2, 2))), dict(good, x=[1.])):
        with pytest.raises(ValueError):
            p.add(bad)
    for ids in ([0], [0, .5], [0, np.inf]):
        with pytest.raises(ValueError):
            p.add(good, ids)
    p.add(good)
    assert p.pairs.shape == (1, len(LAGS))
    for bad in ([[1, 0]], [-1], [[-1]], [[.5]], [[np.nan]]):
        with pytest.raises(ValueError):
            p.evaluate(bad)
