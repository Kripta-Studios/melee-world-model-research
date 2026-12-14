"""Synthetic field, bound and disjoint-pair diagnostics for the F1 gym."""
import json

import numpy as np
import pytest

from dwm.eval import field_scores, gym_reading as gym


def test_gym_reading_matches_pooled_field_scores():
    rng = np.random.default_rng(42)
    classes = dict(shield=0, action=5, recovery=2, jumps_left=7, facing=3)
    train, labels, pred = {}, {}, {}
    for role in ("own", "opponent"):
        for field, k in classes.items():
            key = field, role
            if k:
                # Withheld training labels, including OTHER, remain in the denominator.
                train[key] = rng.integers(max(k-1, 1), size=20)
                labels[key] = np.arange(12) % k
                pred[key] = rng.dirichlet(np.ones(k), size=12).astype(np.float32)
            else:
                train[key] = rng.normal(size=20)
                labels[key] = rng.normal(size=12)
                pred[key] = rng.normal(size=12)
    original = {key: p.copy() for key, p in pred.items()}
    report = gym.evaluate(labels, pred, classes, train)
    json.dumps(report, allow_nan=False)
    for key in labels:
        field, role = key
        group = field_scores.grouped(train[key], labels[key], pred[key], np.arange(12) // 3,
                                     classes[field], field == "action")
        expected = field_scores.metrics({name: column.sum() for name, column in group.items()})
        row = report[f"{field}/{role}"]
        assert row["n"] == 12 and set(row) == {"n", *expected}
        for name, value in expected.items():
            assert row[name] == pytest.approx(float(value), abs=1e-12)
        np.testing.assert_array_equal(pred[key], original[key])


def test_gym_reading_undefined_scores_are_json_null():
    action, shield = ("action", "own"), ("shield", "opponent")
    labels = {action: np.ones(8, int), shield: np.full(8, .123456789)}
    predictions = {action: np.tile([0., 1.], (8, 1)), shield: labels[shield]}
    report = gym.evaluate(labels, predictions, dict(action=2, shield=0), labels)
    json.dumps(report, allow_nan=False)
    assert report["action/own"]["accuracy_known"] is None
    assert report["action/own"]["other_rate"] == 1.
    assert report["action/own"]["skill"] is None
    assert report["shield/opponent"]["skill"] is None
    assert report["shield/opponent"]["r2"] is None
    assert report["shield/opponent"]["mae"] == 0.


def test_gym_reading_constraints_preserve_violations_and_unchecked_fields():
    panel = {
        ("shield", "own"): [-.01, 0, 60, 60.01],
        ("shield", "opponent"): [0, 30, 45, 50],
        ("hitlag_left", "own"): [0, -.2, 1.5, 500],
        ("hitstun_left", "opponent"): [-2, 0, 1, 0],
        ("action_frame", "own"): [-1, 0, .5, 80],
        ("pos_x", "own"): [-1e5, 0, 1e5, 7],
        ("jumps_left", "own"): [-1, 1.5, 6, 7],
        ("recovery", "opponent"): np.eye(2)[[0, 0, 1, 1]],
    }
    classes = {field: 0 for field, _ in panel}
    classes.update(recovery=2, jumps_left=7)
    report = gym.constraints(panel, classes)
    json.dumps(report, allow_nan=False)
    assert report["shield/own"]["violations"] == 2
    assert report["shield/own"]["rate"] == .5
    assert report["shield/opponent"]["violations"] == 0
    assert report["hitlag_left/own"]["violations"] == 1
    assert report["hitstun_left/opponent"]["violations"] == 1
    assert report["action_frame/own"]["violations"] is None
    assert report["pos_x/own"]["rate"] is None
    assert report["jumps_left/own"]["violations"] == 3
    assert report["recovery/opponent"]["violations"] == 0


def _paired():
    classes = dict.fromkeys(field_scores.FIELDS, 0)
    classes.update(action=5, facing=3, jumps_left=7, recovery=2)
    train, labels = {}, {}
    for role in ("own", "opponent"):
        for field, k in classes.items():
            key = field, role
            train[key] = np.array([0, 1] if k else [-1., 1.])
            labels[key] = np.zeros(8, dtype=int if k else float)
    # Squared family contributions for each pair: .25, .64, 1, 16.
    # Counting scalar coordinates instead would place recovery first.
    for field in field_scores.FAMILIES["velocity"]:
        labels[field, "own"][4] = .5
    for field in field_scores.FAMILIES["position"]:
        train[field, "opponent"] *= 10
        labels[field, "opponent"][5] = 8
    labels["recovery", "own"][6] = 1
    labels["shield", "opponent"][7] = 4
    z = np.array([0., 0., 0., 0., -1., 2., -3., 4.])[:, None]
    q = np.array([0, .1, .6, 1.])
    neutral = np.tile([1., 0.], (4, 1))
    pairs = np.stack([1-q, q], axis=1)
    buttons = np.vstack([neutral, pairs]).astype(np.float32)
    stick = np.vstack([neutral, pairs[::-1]]).astype(np.float32)
    return z, labels, train, classes, buttons, stick


def test_gym_reading_alignment_separate_heads_and_equal_family_weights():
    args = _paired()
    report = gym.alignment(*args)
    assert report == dict(pairs=4, physical=1., buttons=1., main_stick=-1., zero_scale=[])
    json.dumps(report, allow_nan=False)
    labels, train, classes = args[1:4]
    distances, bad = gym._physical(labels, train, classes, len(args[0]))
    assert bad == []
    np.testing.assert_allclose(distances, np.sqrt(np.array([.25, .64, 1., 16.]) / 20))


def test_gym_reading_constant_train_or_policy_does_not_change_other_correlations():
    z, labels, train, classes, buttons, stick = _paired()
    train["pos_x", "own"][:] = .1
    buttons[:] = .5
    report = gym.alignment(z, labels, train, classes, buttons, stick)
    assert report["physical"] is None and report["zero_scale"] == ["pos_x/own"]
    assert report["buttons"] is None and report["main_stick"] == -1.
    z[:] = 0
    assert gym.alignment(z, labels, train, classes, buttons, stick)["main_stick"] is None
    json.dumps(report, allow_nan=False)


def test_gym_reading_reject_invalid_pairs_and_probabilities():
    z, labels, train, classes, buttons, stick = _paired()
    with pytest.raises(ValueError):
        gym.alignment(z[:-1], labels, train, classes, buttons, stick)
    with pytest.raises(ValueError):
        gym.alignment(z, labels, train, classes, buttons * 2, stick)
    with pytest.raises(ValueError):
        gym.constraints({("facing", "opponent"): np.ones((8, 3))}, classes)
    with pytest.raises(ValueError):
        gym.evaluate(labels, {}, classes, train)
    del labels["recovery", "own"]
    with pytest.raises(ValueError):
        gym.alignment(z, labels, train, classes, buttons, stick)
