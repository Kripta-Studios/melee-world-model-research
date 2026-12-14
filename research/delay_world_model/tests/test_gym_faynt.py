"""Synthetic replay windows, a CPU policy double and the real pure NC61 adapter."""
from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dwm.eval import gym_faynt as gym


@pytest.fixture
def adaptation(monkeypatch):
    # In the split checkout the same source directory is already on PYTHONPATH.
    code = Path(__file__).resolve().parents[3] / "pilot/e1"
    if code.is_dir():
        monkeypatch.syspath_prepend(str(code))
    import adapter_faynt as ad

    melee = SimpleNamespace(
        Character=SimpleNamespace(FOX=SimpleNamespace(value=1)),
        Stage={name: SimpleNamespace(value=value) for name, value in ad.STAGE_VALUE_INFERRED.items()},
        randall_position=lambda t: (t, -2., 4.))
    return ad, melee


def _inputs(n):
    return (np.zeros((n, 16, 2, 61), np.float32), np.full(n, 31, np.int64),
            np.arange(n, dtype=np.int64) + 35)


def test_game_adapter_history_controllers_and_slot_reset(adaptation):
    ad, melee = adaptation
    rows, stages, frames = _inputs(2)
    stages[:] = (8, 2)
    rows[:, :, 0, ad.E.CONT.index("pos_x")] = 17.
    rows[:, :, 1, ad.E.CONT.index("pos_x")] = -9.
    rows[:, :, 0, 18 + 4] = 1.  # Z contributes processed A and a 49/140 trigger.
    rows[:, :, 1, 18 + 8] = -40.
    items = np.zeros((2, 16, 4, 7), np.float32)
    items[0, 0, 0] = (1, 0, 9, -5, 0, 0, 0)
    items[0, :, 1] = items[1, :, 0] = (1, 1, 7, 3, 0, 0, 0)
    rows[:, :, :, 33:] = items.reshape(2, 16, 1, 28)
    original = rows.copy()
    game = gym._games(rows, stages, frames, ad, melee)
    assert np.array_equal(rows, original)
    assert (game["p0"]["x"] == 17).all() and (game["p1"]["x"] == -9).all()
    assert (game["p0"]["character"] == 1).all()
    pad = game["p0"]["controller"]
    assert pad["buttons"]["A"].all() and pad["buttons"]["Z"].all()
    assert (pad["shoulder"] == np.float32(49 / 140)).all()
    assert (game["p1"]["controller"]["main_stick"]["x"] == .25).all()
    assert np.array_equal(game["randall"]["y"][0], np.arange(20, 36))
    assert not game["randall"]["y"][1].any() and not game["fod_platforms"]["right"].any()
    assert game["stage"][:, 0].tolist() == [ad.stage_value(8), ad.stage_value(2)]
    slots = game["items"]
    assert slots["exists"].shape == (2, 16, 15) and not slots["state"].any()
    assert slots["type"][0, 0, :2].tolist() == [9, 7]
    assert slots["type"][0, -1, :2].tolist() == [0, 7]
    assert slots["type"][1, 0, :2].tolist() == [7, 0]


def _labels(controller):
    # Deliberately give neutral a nonzero index.
    return SimpleNamespace(buttons=torch.where(controller["buttons"]["A"], 0, 2))


class _Teacher:
    codec = SimpleNamespace(encode=_labels)

    def __init__(self):
        self.batches = []

    def __call__(self, *, game_state_t, controller_t, controller_t_plus_1,
                 padding_mask, valid_position_mask, return_dict):
        assert torch.is_inference_mode_enabled() and return_dict
        assert padding_mask.all() and valid_position_mask.all()
        assert controller_t is game_state_t["p0"]["controller"]
        fixed = self.codec.encode(controller_t_plus_1).buttons
        assert (fixed == 2).all() and fixed.shape == padding_mask.shape
        self.batches.append(tuple(fixed.shape))
        x = game_state_t["p0"]["x"].cumsum(dim=1)
        a = controller_t["buttons"]["A"].float()
        return SimpleNamespace(logits={
            "buttons": torch.stack((x, torch.zeros_like(x), -x), dim=-1),
            "main_stick": torch.stack((fixed.float(), -a), dim=-1),
        })


def test_policy_endpoint_probabilities_and_provenance(monkeypatch, adaptation):
    ad, melee = adaptation
    model = _Teacher()

    @contextmanager
    def policy(device):
        assert device == "cpu"
        neutral = {"buttons": {"A": np.bool_(False)}}
        yield model, ad, melee, neutral, {"weights_sha256": gym._ARENA["model.safetensors"]}

    monkeypatch.setattr(gym, "_policy", policy)
    rows, stages, frames = _inputs(65)
    x = ad.E.CONT.index("pos_x")
    rows[:, 0, 0, x] = np.arange(65) / 64
    rows[:, -1, 0, x] = .25
    rows[1::2, -1, 0, 18] = 1.
    b, s, identity = gym.decisions(rows, stages, frames, "cpu")
    assert model.batches == [(64, 16), (1, 16)]
    assert b.dtype == s.dtype == np.float32 and b.shape == (65, 3) and s.shape == (65, 2)
    score = np.arange(65) / 64 + .25
    expected = np.exp(np.column_stack((score, np.zeros(65), -score)))
    np.testing.assert_allclose(b, expected / expected.sum(axis=1, keepdims=True), rtol=2e-6)
    np.testing.assert_allclose(s[:, 0], 1 / (1 + np.exp(-2. - np.arange(65) % 2)), rtol=2e-6)
    np.testing.assert_allclose(s.sum(1), 1., atol=1e-6)
    assert identity["neutral_button_label"] == 2 and identity["history"] == 16
    assert identity["sampling"] is False and identity["temperature"] == 1
    assert identity["weights_sha256"] == gym._ARENA["model.safetensors"]
    note = " ".join(identity["limitations"])
    for word in ("memory", "ctrl14", "synthetic", "FoD", "Randall", "conditional"):
        assert word in note
    assert json.loads(json.dumps(identity, allow_nan=False)) == identity


@pytest.mark.parametrize("problem", ["empty", "short", "dtype", "nan", "items", "stage", "frames", "early"])
def test_rejects_bad_windows_before_loading_weights(monkeypatch, problem):
    monkeypatch.setattr(gym, "_policy", lambda _: pytest.fail("unexpected model load"))
    x, stage, frame = _inputs(0 if problem == "empty" else 2)
    if problem == "short":
        x = x[:, 1:]
    elif problem == "dtype":
        x = x.astype(np.float64)
    elif problem == "nan":
        x[0, 1, 1, 5] = np.nan
    elif problem == "items":
        x[0, 1, 1, 33] = 1.
    elif problem == "stage":
        stage[0] = 0
    elif problem == "frames":
        frame = frame.astype(np.float32)
    elif problem == "early":
        frame[1] = 14
    with pytest.raises(ValueError):
        gym.decisions(x, stage, frame, "cpu")


@pytest.mark.parametrize("wrong", ["model.safetensors", "config.json"])
def test_weight_pins_are_mandatory(monkeypatch, wrong):
    from dwm.registry import frozen

    files = {**gym._ARENA, "native.py": "a" * 64, "adapter.py": "b" * 64}
    monkeypatch.setattr(frozen, "checked_path", lambda path: path)
    monkeypatch.setattr(gym, "file_sha", lambda path: files[path.name])
    args = (Path("synthetic"), ("native.py",), SimpleNamespace(__file__="adapter.py"))
    identity = gym._fingerprints(*args)
    assert identity["sources_sha256"] == {"native.py": "a" * 64}
    assert identity["adapter_sha256"] == "b" * 64
    files[wrong] = "0" * 64
    with pytest.raises(ValueError, match="unapproved"):
        gym._fingerprints(*args)


def test_invalid_logits_are_not_published():
    with pytest.raises(ValueError, match="shape"):
        gym._probabilities(torch.ones(2, 3), 2)
    x = torch.zeros(2, 16, 3)
    x[1, -1, 0] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        gym._probabilities(x, 2)
