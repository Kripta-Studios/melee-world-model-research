"""Causal gym extraction and fixed accounting checks."""
from pathlib import Path
import numpy as np
import pytest
import torch

from dwm.eval import gym, gym_snapshot as unit, probes
from dwm.registry.records import sha


def test_gym_config_and_schedule_identity(monkeypatch):
    cfg = gym.protocol()
    assert cfg["device"] == "cuda" and sha(cfg) == gym.DESIGN
    def forbidden(*args, **kwargs):
        pytest.fail("unapproved request reached runtime")
    monkeypatch.setattr(gym.runtime, "preflight", forbidden)
    for dists, steps in [(["simtraj"], gym.STEPS), (["replays"], ["final"]), (["bank"], gym.STEPS)]:
        with pytest.raises(ValueError):
            gym.setup(Path("never"), dists, steps, Path("never"))


def test_gym_endpoints_cannot_see_other_rows(monkeypatch):
    class Spy(torch.nn.Module):
        def encode_endpoint(self, x, stage):
            assert not torch.is_grad_enabled()
            assert x.shape[1:] == (16, 2, 61)
            assert torch.all(x[:, -1, 0, 0] == x[:, 0, 0, 0]+15)
            return x[:, -1, 0, :2], x[:, -1, 1, :2]+stage[:, None]
    obs = np.zeros((34, 28, 2, 61), np.float32)
    obs[..., 0] = np.arange(28)[None, :, None]
    data = {"rows": obs, "stage": np.arange(34)}
    enc = probes.Encoder("fixture", Spy(), "identity", dict(kind="frame")).freeze()
    def change(x):
        assert np.all(x[:, -1, :, 0] == 15)
        altered = x.copy()
        altered[:, -1, 0, 1] = -1
        yield "fixture", altered
    monkeypatch.setattr(unit.gym_inputs, "perturbed", change)
    x, y, changed = unit.features(enc, data, data, "cpu", 11)
    assert tuple(y) == (0, 1, 2, 4, 6, 12)
    for h in y:
        np.testing.assert_array_equal(x[h][0][:, 0], np.full(34, 15+h))
        np.testing.assert_array_equal(y[h][1][:, 0], np.arange(34)+15+h)
    np.testing.assert_array_equal(changed["fixture"][0][:, 1], np.full(34, -1.))
    assert not x[0][0][:, 1].any() and not obs[..., 1].any()


def test_gym_predictor_conditioning():
    class Spy(torch.nn.Module):
        def forward(self, z, c):
            assert not torch.is_grad_enabled() and not c.any()
            assert z.shape[1] == 1
            return z-1.
    m = Spy().requires_grad_(False).eval()
    predictor = dict(module=m, horizon=4, sha256=probes.weight_digest(m))
    source = np.arange(99, dtype=np.float32).reshape(11, 9)
    assert unit.forecast(None, source, "cpu", 5) is None
    r = unit.forecast(predictor, source, "cpu", 5)
    assert r["horizon"] == 4
    np.testing.assert_array_equal(r["raw"], source-1.)
    with pytest.raises(ValueError):
        unit.forecast(dict(predictor, sha256="different"), source, "cpu", 5)


def test_gym_score_consistency_detects_changes():
    labels = [str(i)+"/own" for i in range(30)]
    rows = {h:{f:dict(n=4096, skill=.1) for f in labels} for h in ("linear", "mlp")}
    table = {f"x/h_pre/{h}/own/{i}":dict(scores=dict(skill=dict(value=.1))) for h in rows for i in range(30)}
    assert unit.verify_points({"information":rows}, "x", "h_pre", {"table":table}) == 60
    rows["mlp"]["8/own"]["skill"] = .9
    with pytest.raises(ValueError, match="differs"):
        unit.verify_points({"information":rows}, "x", "h_pre", {"table":table})
