import torch

from common import choose, joint_equal


def pads(values):
    return {"shoulder": torch.tensor(values), "cstick": torch.tensor(values),
            "stick": torch.tensor(values), "buttons": torch.tensor(values)}


def test_hurdle_keeps_old_below_threshold():
    old, candidate = pads([0, 0]), pads([1, 0])
    output, switch = choose(old, candidate, torch.tensor([-.1, 9.]), 0.)
    assert switch.tolist() == [False, False]
    assert joint_equal(output, old).all()


def test_hurdle_switches_complete_controller_atomically():
    old, candidate = pads([0]), pads([1])
    output, switch = choose(old, candidate, torch.tensor([2.]), 1.)
    assert switch.item()
    assert joint_equal(output, candidate).item()
