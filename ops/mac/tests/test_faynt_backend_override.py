import dataclasses
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch


MODULE = Path(__file__).parents[1] / "faynt_backend_override.py"


def load_module():
    spec = importlib.util.spec_from_file_location("faynt_backend_override", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_device_config_rejects_cuda_and_missing_mps(monkeypatch):
    override = load_module()
    assert override.device_from_env({"FARM_FAYNT_DEVICE": "cpu"}) == torch.device("cpu")
    with pytest.raises(ValueError, match="cpu or mps"):
        override.device_from_env({"FARM_FAYNT_DEVICE": "cuda"})
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="MPS"):
        override.device_from_env({"FARM_FAYNT_DEVICE": "mps"})


def test_cpu_threads_are_bounded(monkeypatch):
    override = load_module()
    seen = []
    monkeypatch.setattr(torch, "set_num_threads", seen.append)
    override.configure_cpu_threads(torch.device("cpu"), {"FARM_FAYNT_THREADS": "6"})
    assert seen == [6]
    with pytest.raises(ValueError, match="1..64"):
        override.configure_cpu_threads(torch.device("cpu"), {"FARM_FAYNT_THREADS": "0"})


class _Packed:
    def __init__(self, value):
        self.value = value

    def as_packed_tensor(self):
        return self.value


class _Output:
    def __init__(self, value):
        self.controller = _Packed(value)
        self.logits = {"buttons": value[:, :2], "main_stick": value[:, 2:4]}
        self.labels = None
        self.hidden_states = value + 10


class _Model:
    def __init__(self):
        self.device = torch.device("cpu")
        self.last = None

    def example_inputs(self, batch, sequence_length, device):
        assert sequence_length is None
        @dataclasses.dataclass
        class P:
            controller: torch.Tensor

        @dataclasses.dataclass
        class State:
            p0: P

        return {"game_state_t": State(P(torch.zeros(batch)))}

    def init_cache(self, batch, device):
        return object()

    def step(self, **kwargs):
        self.last = kwargs
        n = len(kwargs["reset_mask"])
        return _Output(torch.arange(n * 4, dtype=torch.float32).reshape(n, 4))


def test_portable_step_keeps_outputs_and_diagnostics(monkeypatch):
    override = load_module()
    model = _Model()
    step = override.PortableEagerStep(model, 2, 1.0, seed=7, device=torch.device("cpu"))
    monkeypatch.setattr(override, "columns_for", lambda games, inputs: {("p0", "controller"): np.ones(2)})
    packed = step([object(), object()], [True, False])
    assert packed.tolist() == [[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0]]
    assert model.last["reset_mask"].tolist() == [True, False]
    assert step.last_logits["buttons"].tolist() == [[0.0, 1.0], [4.0, 5.0]]
    assert step.last_hidden_states.tolist() == [[10.0, 11.0, 12.0, 13.0], [14.0, 15.0, 16.0, 17.0]]

