"""Synthetic comparisons with the independent T-F1-04 readouts."""
import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from dwm.eval import batched_probes, field_heads


@pytest.fixture(scope="module")
def cfg():
    path = Path(__file__).resolve().parents[1] / "configs" / "probes_F1.json"
    design = json.loads(path.read_bytes())
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield dict(design, device="cpu", steps=11, max_tasks_per_group=2)
    finally:
        torch.set_num_threads(old)


def fixture(count=5):
    rng = np.random.default_rng(42)
    train = {}
    for i in range(count):
        x = rng.normal(size=(64, 8)).astype(np.float32) * (i + 1) + i * 11
        x[:, -1] = 0
        train[str(i), "z_post"] = torch.tensor(x, requires_grad=True)
    valid = rng.normal(size=(31, 8)).astype(np.float32)
    valid[:, -1] = 0
    targets = {("action", "own"): rng.integers(6, size=64),
               ("action", "opponent"): rng.integers(6, size=64),
               ("facing", "own"): rng.integers(3, size=64),
               ("pos_x", "own"): rng.normal(size=64) + 35,
               ("pos_x", "opponent"): rng.normal(size=64) * 2,
               ("pos_y", "own"): np.full(64, 12.)}
    classes = dict(action=6, facing=3, pos_x=0, pos_y=0)
    return train, valid, targets, classes


def compare(state, single, valid):
    for name in ("schema", "head", "hidden", "seed"):
        assert state[name] == single[name]
    for name in ("x_center", "x_scale"):
        assert torch.equal(state[name], single[name])
    for group, ref in zip(state["groups"], single["groups"], strict=True):
        assert group["keys"] == ref["keys"] and group["classes"] == ref["classes"]
        if not ref["classes"]:
            for name in ("y_center", "y_scale"):
                assert torch.equal(group[name], ref[name])
        assert group["state_dict"].keys() == ref["state_dict"].keys()
        for name, value in group["state_dict"].items():
            assert value.device.type == "cpu" and not value.requires_grad
            assert value.untyped_storage().nbytes() == value.numel() * value.element_size()
            torch.testing.assert_close(value, ref["state_dict"][name], atol=1e-6, rtol=1e-6)
    for logits in (False, True):
        pred = field_heads.predict(state, valid, logits=logits)
        expected = field_heads.predict(single, valid, logits=logits)
        assert pred.keys() == expected.keys()
        for key in pred:
            np.testing.assert_allclose(pred[key], expected[key], atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("head", ["linear", "mlp"])
def test_batched_probes_match_individual_and_reload(cfg, head):
    train, valid, y, classes = fixture()
    rng = torch.get_rng_state()
    states = batched_probes.fit_many(train, y, classes, head, cfg)
    assert list(states) == list(train)
    for key, x in train.items():
        buffer = io.BytesIO()
        torch.save(states[key], buffer)
        buffer.seek(0)
        state = torch.load(buffer, map_location="cpu", weights_only=True)
        compare(state, field_heads.fit(x, y, classes, head, cfg), valid)
        assert x.grad is None
    assert torch.equal(rng, torch.get_rng_state())


def test_batched_probes_block_limit_and_model_isolation(cfg, monkeypatch):
    train, valid, y, classes = fixture(4)
    grouped = dict(cfg, max_models_per_group=2)
    sizes = []
    original = batched_probes._fit_block

    def observe(matrices, keys, *args):
        sizes.append(len(keys))
        return original(matrices, keys, *args)

    monkeypatch.setattr(batched_probes, "_fit_block", observe)
    a = batched_probes.fit_many(train, y, classes, "mlp", grouped)
    assert sizes == [2, 2]
    first = next(iter(train))
    changed = dict(reversed(list(train.items())))
    changed[first] = torch.zeros_like(train[first])
    b = batched_probes.fit_many(changed, y, classes, "mlp", grouped)
    for key in train:
        if key != first:
            compare(a[key], b[key], valid)
    assert not torch.equal(a[first]["x_center"], b[first]["x_center"])


def test_batched_probes_reject_misaligned_inputs(cfg):
    train, _, y, classes = fixture(2)
    key = next(iter(train))
    for bad in (train[key][:-1], train[key][:, :-1], torch.full_like(train[key], torch.nan)):
        with pytest.raises(ValueError):
            batched_probes.fit_many({**train, key: bad}, y, classes, "linear", cfg)
    with pytest.raises(ValueError):
        batched_probes.fit_many(train, y, classes, "linear", dict(cfg, max_models_per_group=0))
    with pytest.raises(ValueError):
        batched_probes.fit_many(train, {("action", "own"): np.full(64, 6)}, classes, "linear", cfg)
