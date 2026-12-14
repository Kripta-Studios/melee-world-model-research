"""Synthetic T-F1-04 parity and frozen readouts. No replays or encoder weights."""
import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from dwm.eval import field_heads as fields
from dwm.eval import probe_heads as reference


@pytest.fixture(scope="module")
def cfg():
    path = Path(__file__).resolve().parents[1] / "configs" / "probes_F1.json"
    design = json.loads(path.read_bytes())
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield dict(design, device="cpu")
    finally:
        torch.set_num_threads(old)


def fixture():
    rng = np.random.default_rng(814)
    train = rng.normal(size=(64, 5)).astype(np.float32)
    valid = rng.normal(size=(519, 5)).astype(np.float32)
    y = {("action", "own"): rng.integers(3, size=64),
         ("action", "opponent"): rng.integers(3, size=64),
         ("jumps_left", "own"): rng.integers(7, size=64),
         ("pos_x", "own"): train[:, 0] * 5 + 71,
         ("pos_x", "opponent"): np.full(64, 44.),
         ("pos_y", "own"): train[:, 1] + 1}
    return train, valid, y, dict(action=3, jumps_left=7, pos_x=0, pos_y=0)


@pytest.mark.parametrize("head", ["linear", "mlp"])
@pytest.mark.parametrize("field", ["action", "pos_x"])
def test_field_heads_singleton_matches_t102(cfg, head, field, monkeypatch):
    train, valid, y, classes = fixture()
    key = (field, "own")
    k = classes[field]
    # Capture the original pre-softmax output without changing its computation.
    captured = []
    original = reference.IndependentAffine.forward

    def observe(self, x):
        out = original(self, x)
        if not torch.is_grad_enabled() and out.shape[-1] == (k or 1):
            captured.append(out.detach().clone())
        return out

    with monkeypatch.context() as patch:
        patch.setattr(reference.IndependentAffine, "forward", observe)
        expected = reference.fit_predict(train, valid, y[key][None], k, head, cfg)[0]
    pred, state = fields.fit_predict(train, valid, {key: y[key]}, classes, head, cfg)
    np.testing.assert_array_equal(pred[key], expected)
    if k:
        expected_logits = torch.cat(captured, dim=1)[0].numpy()
        np.testing.assert_array_equal(fields.predict(state, valid, logits=True)[key], expected_logits)


@pytest.mark.parametrize("head", ["linear", "mlp"])
def test_field_heads_independent_groups_and_frozen_reload(cfg, head, monkeypatch):
    train, valid, y, classes = fixture()
    short = dict(cfg, steps=9, max_tasks_per_group=2)
    rng = torch.get_rng_state()
    pred, state = fields.fit_predict(torch.tensor(train, requires_grad=True), valid, y, classes, head, short)
    assert torch.equal(torch.get_rng_state(), rng)
    assert pred.keys() == y.keys()
    assert [(g["classes"], len(g["keys"])) for g in state["groups"]] == [(3, 2), (7, 1), (0, 2), (0, 1)]
    for group in state["groups"]:
        assert all(v.device.type == "cpu" and not v.requires_grad for v in group["state_dict"].values())
        labels = np.stack([y[key] for key in group["keys"]])
        expected = reference.fit_predict(train, valid, labels, group["classes"], head, short)
        for key, row in zip(group["keys"], expected):
            np.testing.assert_array_equal(pred[key], row)

    changed = dict(y)
    changed["action", "own"] = (y["action", "own"] + 1) % 3
    altered, _ = fields.fit_predict(train, valid, changed, classes, head, short)
    for key in pred:
        if key == ("action", "own"):
            assert not np.array_equal(pred[key], altered[key])
        else:
            np.testing.assert_array_equal(pred[key], altered[key])

    stream = io.BytesIO()
    torch.save(state, stream)
    stream.seek(0)
    loaded = torch.load(stream, weights_only=True, map_location="cpu")
    monkeypatch.setattr(torch.optim, "AdamW", lambda *a, **kw: pytest.fail("unexpected refit"))
    restored = fields.predict(loaded, valid)
    shifted = valid.copy()
    shifted[512:] += 100
    reapplied = fields.predict(loaded, shifted)
    for key in pred:
        np.testing.assert_array_equal(restored[key], pred[key])
        np.testing.assert_array_equal(reapplied[key][:512], pred[key][:512])
    assert torch.equal(torch.get_rng_state(), rng)


def test_field_heads_reject_invalid_inputs(cfg):
    train, valid, y, classes = fixture()
    short = dict(cfg, steps=1)
    key = ("action", "own")
    for bad in (np.zeros(63), np.full(64, 3), np.full(64, .5), np.full(64, np.nan)):
        with pytest.raises(ValueError):
            fields.fit(train, {key: bad}, classes, "linear", short)
    state = fields.fit(train, {key: y[key]}, classes, "linear", short)
    with pytest.raises(ValueError):
        fields.predict(state, valid[:, :-1])
    valid[0, 0] = np.inf
    with pytest.raises(ValueError):
        fields.predict(state, valid)
