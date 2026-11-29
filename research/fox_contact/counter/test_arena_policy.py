from arena_policy import tactical_controller


P = {"edge_x": 45.0, "recover_y": -3.0, "near": 8.0, "far": 24.0,
     "attack_bias": 0.0, "jump_bias": 1.0, "shield_bias": -1.0}
BASE = {"main": (0.5, 0.5), "c": (0.5, 0.5), "l": 0.0, "r": 0.0, "buttons": []}


def player(x, y, jumps=2):
    return {"pos": (x, y), "jumps": jumps}


def test_recovery_points_to_stage_and_has_priority():
    out, tactic = tactical_controller(player(60, -20, 0), player(0, 0), BASE, 1, P)
    assert tactic == "recover" and out["main"][0] == 0.0 and out["buttons"] == ["BUTTON_B"]


def test_near_uses_frozen_jump_macro():
    out, tactic = tactical_controller(player(0, 0), player(3, 0), BASE, 5, P)
    assert tactic == "jump" and out["buttons"] == ["BUTTON_A"]


def test_far_approaches_without_buttons():
    out, tactic = tactical_controller(player(0, 0), player(-40, 0), BASE, 5, P)
    assert tactic == "approach" and out["main"][0] == 0.0 and not out["buttons"]
