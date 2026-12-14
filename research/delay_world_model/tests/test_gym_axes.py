"""Synthetic, CPU-only end-to-end checks for the five replay axes."""
import json
from contextlib import contextmanager

import numpy as np
import pytest
import torch

from dwm.eval import field_heads, field_scores, gym_axes, gym_future, gym_geometry, gym_reading


@contextmanager
def _one_thread():
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield
    finally:
        torch.set_num_threads(previous)


def synthetic_inputs():
    rng = np.random.default_rng(42)
    classes = dict.fromkeys(field_scores.FIELDS + field_scores.EXTRA_FIELDS, 0)
    classes.update(action=5, jumps_left=7, facing=3, recovery=2)
    columns = [field for field in classes if not classes[field]]
    roles = ("own", "opponent")

    def panel(n):
        games = np.repeat(np.arange(n // 16), 16)
        frames = np.tile(np.repeat(np.arange(20, 28), 2), n // 16)
        rows = np.zeros((n, 28, 2, 61), np.float32)
        truth, features = {}, {}
        for h in (0, *gym_future.HORIZONS):
            features[h] = rng.standard_normal((n, 8), dtype=np.float32)
            labels = {}
            for slot, role in enumerate(roles):
                for field, k in classes.items():
                    if k:
                        z = rng.integers(k, size=n)
                    else:
                        z = rng.standard_normal(n, dtype=np.float32)
                        rows[:, 15+h, slot, columns.index(field)] = z
                    labels[field, role] = z
                rows[:, 15+h, slot, 13] = labels["facing", role] - 1
                rows[:, 15+h, slot, 14] = rng.integers(2, size=n)
            truth[h] = labels
        return dict(rows=rows, frames=frames, games=games, truth=truth, classes=classes.copy()), features

    train, x = panel(64)
    valid, y = panel(32)
    changed = {}
    for role in roles:
        changed[f"action_frame/{role}"] = y[0] + .125
        changed[f"facing/{role}"] = np.where(valid["truth"][0]["facing", role][:, None] == 1,
                                             y[0], -y[0])
    cfg = dict(device="cpu", hidden=8, seed=0, steps=2, batch=8, max_tasks_per_group=32,
               lr=.001, weight_decay=.0001)
    heads = {k: field_heads.fit(x[0], train["truth"][0], classes, k, cfg) for k in ("linear", "mlp")}

    def probs(k):
        p = rng.random((32, k), dtype=np.float32)
        return p / p.sum(1, keepdims=True)

    return dict(train=train, valid=valid, x=x, y=y, changed=changed, heads=heads,
                buttons=probs(3), sticks=probs(5), columns=columns, device="cpu",
                native=dict(horizon=4, raw=rng.standard_normal((32, 8), dtype=np.float32)))


def synthetic_report():
    """A complete report for schema tests, without a replay or a checkpoint."""
    with _one_thread():
        return gym_axes.measure(**synthetic_inputs())


@pytest.fixture(scope="module")
def case():
    with _one_thread():
        inputs = synthetic_inputs()
        yield inputs, gym_axes.measure(**inputs)


def test_frozen_conditions_and_reference(case):
    a, report = case
    json.dumps(report, allow_nan=False)
    x, y = a["x"][0], a["y"][0]
    train, valid = a["train"], a["valid"]
    nearest = report["plausibility"]["nearest"]
    games = train["games"]
    dist = [np.linalg.norm(x[games != games[i]].astype(float) - x[i], axis=1).min()
            for i in [0, 1, 16, 17, 32, 33, 48, 49]]
    assert nearest["p95"] == pytest.approx(np.quantile(dist, .95))
    assert nearest["reference_n"] == 8
    d = np.linalg.norm(y[:, None].astype(float) - x[None], axis=2).min(1)
    assert nearest["mean"] == pytest.approx(d.mean())
    assert report["alignment"]["pairs"] == 16
    intensity = report["intensity"]
    for role in ("own", "opponent"):
        counts = intensity["sensitivity"]["facing/" + role]
        assert counts["zero_facing"] == counts["unchanged"] > 0
    noise = gym_geometry.noise(x, y, np.random.default_rng(0).standard_normal(y.shape))
    assert intensity["noise"]["sensitivity"] == gym_geometry.sensitivity(y, noise)
    for name, state in a["heads"].items():
        for features, metrics in [(y, report["information"]), (noise, intensity["noise"]["readouts"])]:
            pred = field_heads.predict(state, features)
            expected = gym_reading.evaluate(valid["truth"][0], pred, valid["classes"], train["truth"][0])
            for key, scores in expected.items():
                assert metrics[name][key] == pytest.approx(scores, abs=1e-6)


def test_horizon_and_constraint_separation(case):
    a, report = case
    smooth = report["smoothness"]
    checks = report["plausibility"]["constraints"]
    assert set(checks["truth"]) == set(checks["observed"]) == {"0", "1", "2", "4", "6", "12"}
    assert set(checks["ridge"]) == set(smooth["ridge"]) == set(checks["truth"]) - {"0"}
    h, raw = 4, a["native"]["raw"]
    native = smooth["native"]
    assert checks["native"]["horizon"] == native["horizon"] == h
    z = gym_future.denormalize_jepa(raw, a["x"][h])
    assert native["latent"] == gym_future.latent_errors(a["y"][0], a["y"][h], z)
    layer = torch.nn.LayerNorm(8, elementwise_affine=False)
    diff = layer(torch.from_numpy(raw)) - layer(torch.from_numpy(a["y"][h]))
    assert native["layer_norm_mse"] == pytest.approx(diff.square().mean().item())
    for name, state in a["heads"].items():
        pred = field_heads.predict(state, z)
        expected = gym_reading.constraints(pred, a["valid"]["classes"])
        assert checks["native"]["readouts"][name] == expected
        for key, scores in native["readouts"][name].items():
            assert scores["observed"] == smooth["ridge"]["4"]["readouts"][name][key]["observed"]


def test_optional_native_no_refitting(case, monkeypatch):
    a, report = case
    monkeypatch.setattr(field_heads, "fit", lambda *args: pytest.fail("unexpected refit"))
    other = gym_axes.measure(**{**a, "native": None})
    assert other["smoothness"]["native"] is None
    assert other["plausibility"]["constraints"]["native"] is None
    for axis in ("intensity", "alignment", "information"):
        assert other[axis] == report[axis]
    assert other["smoothness"]["ridge"] == report["smoothness"]["ridge"]


def test_reject_misaligned_inputs(case):
    a, _ = case
    with pytest.raises(ValueError, match="native"):
        gym_axes.measure(**{**a, "native": dict(horizon=2, raw=a["y"][2])})
    with pytest.raises(ValueError, match="paired"):
        gym_axes.measure(**{**a, "valid": {**a["valid"], "frames": np.arange(32)}})
