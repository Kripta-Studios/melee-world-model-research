"""Local CPU/MPS backend for the Faynt farm, activated by ``FARM_FAYNT_DEVICE``.

Install this file through a ``.pth`` line containing ``import faynt_backend_override``.
It intercepts only ``train.farm.faynt``/``farm.faynt`` and leaves the upstream
checkout unchanged.  CUDA is deliberately not accepted: without the variable,
the upstream CUDA implementation remains authoritative.
"""
from __future__ import annotations

import dataclasses
import importlib.abc
import os
import sys
from pathlib import Path

import numpy as np
import torch


def device_from_env(env=os.environ) -> torch.device:
    name = env.get("FARM_FAYNT_DEVICE", "").lower()
    if name not in {"cpu", "mps"}:
        raise ValueError("FARM_FAYNT_DEVICE must be cpu or mps")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("FARM_FAYNT_DEVICE=mps requested but MPS is unavailable")
    return torch.device(name)


def configure_cpu_threads(device: torch.device, env=os.environ) -> None:
    if device.type != "cpu":
        return
    n = int(env.get("FARM_FAYNT_THREADS", "6"))
    if not 1 <= n <= 64:
        raise ValueError("FARM_FAYNT_THREADS must be in 1..64")
    torch.set_num_threads(n)


def _leaves(tree, path=()):
    if dataclasses.is_dataclass(tree):
        for field in dataclasses.fields(tree):
            yield from _leaves(getattr(tree, field.name), (*path, field.name))
    else:
        yield path, tree


def _column(games, path):
    if path[0] == "items":
        return np.array([[getattr(getattr(g.items, f"item_{i}"), path[1]) for i in range(15)] for g in games])
    values = []
    for game in games:
        value = game
        for name in path:
            value = getattr(value, name)
        values.append(value)
    return np.array(values)


def columns_for(games, inputs):
    return {path: _column(games, path) for path, _ in inputs}


class PortableEagerStep:
    """Device-parametric equivalent of upstream ``EagerStep``.

    ``last_logits`` and ``last_labels`` are retained for parity probes only;
    gameplay still returns exactly the packed controller rows expected by the farm.
    """

    cache_patcher = staticmethod(lambda model: None)

    def __init__(self, model, batch, temperature, seed=0, device=None):
        self.device = torch.device(device or model.device)
        self.cache_patcher(model)
        self.model, self.temperature = model, temperature
        self.state = model.example_inputs(batch, None, device=self.device)["game_state_t"]
        self.inputs = list(_leaves(self.state))
        self.cache = model.init_cache(batch, device=self.device)
        try:
            self.generator = torch.Generator(device=self.device).manual_seed(seed)
        except RuntimeError:
            # Some MPS torch builds expose no device generator. Cross-device RNG
            # identity is not an invariant; the fixed-label parity probe is.
            torch.manual_seed(seed)
            self.generator = None
        self.last_logits = self.last_labels = self.last_hidden_states = None

    def __call__(self, games, reset):
        columns = columns_for(games, self.inputs)
        for path, tensor in self.inputs:
            value = columns[path]
            tensor.copy_(torch.from_numpy(value).to(device=self.device, dtype=tensor.dtype))
        reset_mask = torch.as_tensor(np.asarray(reset, dtype=bool), device=self.device)
        with torch.inference_mode():
            out = self.model.step(
                game_state_t=self.state,
                controller_t=self.state.p0.controller,
                cache=self.cache,
                reset_mask=reset_mask,
                temperature=self.temperature,
                generator=self.generator,
            )
        self.last_logits = {name: value.detach() for name, value in out.logits.items()}
        self.last_labels = out.labels
        self.last_hidden_states = out.hidden_states.detach()
        return out.controller.as_packed_tensor().reshape(len(reset), -1).float().cpu().numpy()


def _install(module):
    device = device_from_env()
    configure_cpu_threads(device)
    PortableEagerStep.cache_patcher = staticmethod(module.batched_cache)

    class DeviceStep(PortableEagerStep):
        def __init__(self, model, batch, temperature, seed=0):
            super().__init__(model, batch, temperature, seed, device=device)

    module.EagerStep = DeviceStep

    def init(brain, spec, seats, seed=0, check=False, graph=True):
        from transformers import AutoModel

        module.Brain.__init__(brain, seats, check)
        variant, *options = spec.partition(":")[2].split(",")
        parsed = dict(x.split("=", 1) for x in options)
        root = os.environ.get("FARM_FAYNT_WEIGHTS")
        checkpoint = str(Path(root) / f"Faynt-{variant or '10M-Arena'}") if root else module.weights(variant)
        brain.model = AutoModel.from_pretrained(checkpoint, trust_remote_code=True).eval().to(device)
        temperature = float(parsed.get("temperature", 1.0))
        brain.step = DeviceStep(brain.model, len(brain.seats), temperature, seed)
        brain.parsers = [None] * len(brain.seats)
        brain.delay = int(parsed.get("delay", 0))
        brain.queued = np.tile(module.NEUTRAL, (len(brain.seats), brain.delay + 1, 1))
        brain.own = parsed.get("own") == "1"

    module.FayntBrain.__init__ = init
    print(f"[faynt_backend_override] Faynt eager backend = {device}", file=sys.stderr)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name not in {"train.farm.faynt", "farm.faynt"}:
            return None
        sys.meta_path.remove(self)
        try:
            from importlib.util import find_spec
            spec = find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return spec
        original = spec.loader.exec_module

        def exec_module(module):
            original(module)
            _install(module)

        spec.loader.exec_module = exec_module
        return spec


if os.environ.get("FARM_FAYNT_DEVICE") and not any(isinstance(finder, _Finder) for finder in sys.meta_path):
    sys.meta_path.insert(0, _Finder())
