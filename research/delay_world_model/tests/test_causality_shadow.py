"""T-CAUS-01 extended to the two causal SIM shadow hypotheses on FX-TRACE."""
from collections import deque
from contextlib import ExitStack
import inspect

import numpy as np
import pytest
import torch

from causal_cases import DELAY
from dwm.fixtures import COUNT, SEEDS, STAGES, require_fixtures
from farm import faynt, present
from farm.run import DATA, TIMER
from farm.shadow import ShadowSim
import test_causality as causal


def _matches():
    import melee
    import melee_sim as msl
    from melee_llm.sim.state import SIM_STAGE

    return [msl.MatchConfig(stage=SIM_STAGE[melee.Stage[name]], seed=seed, max_frame=TIMER,
                            ucf_cardinals_1_0_enabled=True,
                            players=tuple(msl.PlayerConfig(melee.Character.FOX.value, controller_port=i)
                                          for i in range(2)))
            for name, seed in zip(STAGES, SEEDS, strict=True)]


@pytest.mark.sim
@pytest.mark.parametrize("arm,mode", [("Xp", "persist"), ("Xz", "zero")])
def test_truth_perturbation_does_not_change_causal_shadow(
        arm, mode, fx_trace, fx_toy, fx_tape, monkeypatch):
    """Keep the physical trace fixed and intervene at the privileged batch source.

    The common replay verifies each delivered Game, policy tape, chosen13, raw
    command, observer count and fallback bit. Independently audit the inputs
    to every native continuation, so a no-op shadow cannot pass by equality.
    """
    from transformers import AutoModel

    require_fixtures()
    assert DELAY == 6 and SEEDS == (20008, 20009)
    assert STAGES == ("BATTLEFIELD", "FINAL_DESTINATION")
    assert fx_trace["obs"].shape == (COUNT, 2) and fx_tape.shape == (COUNT, 2, 2)
    monkeypatch.setattr(AutoModel, "from_pretrained", lambda *a, **k: causal._CPUModel(fx_toy))
    monkeypatch.setattr(faynt, "TapeStep", causal._ToyStep)
    cls = present.FayntPresentBrain
    init, act, rollout = cls.__init__, cls.act, ShadowSim.rollout
    spec = f"present:10M-Arena,arm={arm},opp={mode},delay={DELAY},own=1,tape=1"
    configs = _matches()
    applied = fx_trace["applied"]["players"]
    queues, calls = {}, {}
    endpoints = deque()

    def initialize(br, *args, **kwargs):
        init(br, *args, **kwargs)
        assert br.arm.needs_shadow and not isinstance(br.arm, present.ArmA)
        assert tuple(inspect.signature(br.arm.present).parameters) == ("ctx",)
        assert list(br.seats) == [(0, 1), (1, 2)]
        br.attach_shadow(2, DATA, True)
        sim = br.shadow
        stack.callback(sim.close)
        assert sim not in calls
        for lane, cfg in enumerate(configs):
            sim.configure(lane, cfg)
        sim.reset(range(2))
        assert sim.ports.tolist() == [1, 2]
        queues[sim] = deque(maxlen=DELAY)
        calls[sim] = 0

    def step(br, frame):
        raw = act(br, frame)
        # These are actual submissions by FX-TOY. The prerecorded scripted
        # commands advance the exogenous trace and are not the policy's queue.
        queues[br.shadow].append(raw.copy())
        return raw

    def project(sim, lanes, own_raw, opp_raw):
        f = calls[sim]
        assert list(lanes) == [0, 1] and sim.age.tolist() == [f+DELAY] * 2
        assert sim.lagged.current_frame.tobytes() == fx_trace["obs"][f].tobytes()
        assert len(queues[sim]) == DELAY
        np.testing.assert_array_equal(own_raw, np.stack(queues[sim], axis=1))
        expected = np.zeros_like(opp_raw)
        if mode == "persist":
            expected[:] = applied[f, [0, 1], [1, 0]][:, None]
        np.testing.assert_array_equal(opp_raw, expected)
        result = rollout(sim, lanes, own_raw, opp_raw)
        assert result.steps.tolist() == [DELAY, DELAY] and not result.done.any()
        endpoint = result.obs.tobytes(), result.inputs.tobytes()
        if sim is next(iter(calls)):
            assert not endpoints
            endpoints.append(endpoint)
        else:
            assert endpoints.popleft() == endpoint
        calls[sim] += 1
        return result

    with ExitStack() as stack:
        stack.callback(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        monkeypatch.setattr(cls, "__init__", initialize)
        monkeypatch.setattr(cls, "act", step)
        monkeypatch.setattr(ShadowSim, "rollout", project)
        causal._replay(spec, fx_trace, fx_tape, monkeypatch)
        assert list(calls.values()) == [COUNT-DELAY, COUNT-DELAY] and not endpoints
