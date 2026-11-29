import numpy as np
from analyze import attack_label, openings_and_conversions


def test_attack_names_and_projectile_override():
    assert attack_label(15, False) == "bair"
    assert attack_label(15, True) == "laser_projectile"


def test_empty_trace_has_no_events():
    n = 4
    a = {"percent": np.zeros((n, 2)), "stocks": np.full((n, 2), 4),
         "frame_id": np.arange(n), "hitstun_left": np.zeros((n, 2)),
         "last_attack_landed": np.zeros((n, 2), np.uint8), "pos_x": np.zeros((n, 2)),
         "pos_y": np.zeros((n, 2)), "action": np.zeros((n, 2), np.int16)}
    assert openings_and_conversions(a, 0) == ([], [])
