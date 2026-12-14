"""Synthetic physical transitions only. No engine, recordings or policy."""
import json
import weakref

import numpy as np
import pytest

from dwm.farm.physical_observer import PhysicalObserver


_PLAYER = np.dtype([("source_player", "u1"), ("present", "u1"), ("stocks", "u1"),
                    ("action_id", "<u2"), ("on_ground", "u1"), ("pos_x", "<f4"),
                    ("pos_y", "<f4"), ("percent", "<f4")])
_STATE = np.dtype([("frame_id", "<i4"), ("stage_id", "<u4"), ("slots", _PLAYER, (4,))])


def _state(*stages):
    a = np.zeros(len(stages), dtype=_STATE)
    a["frame_id"] = -123
    a["stage_id"] = stages
    p = a["slots"]
    p["source_player"] = [1, 255, 0, 255]  # ports are not array offsets
    for j in (0, 2):
        p["present"][:, j] = p["on_ground"][:, j] = 1
        p["stocks"][:, j] = 4
        p["action_id"][:, j] = 14
    return a


def _step(observer, a, *, done=False, **fields):
    a["frame_id"] += 1
    for key, value in fields.items():
        a["slots"][0, 2][key] = value
    before = a.tobytes()
    observer.post_step(a, [True], [done])
    assert a.tobytes() == before
    return observer.summary(0)


@pytest.mark.parametrize("stage,edge", [
    (2, 63.3475494385), (3, 87.75), (8, 56), (28, 77.2713012695),
    (31, 68.4000015259), (32, 85.5656967163),
])
def test_recovery_ground_and_departure_boundaries(stage, edge):
    a = _state(stage)
    a["slots"][0, 2]["pos_x"] = -edge
    a["slots"][0, 2]["pos_y"] = -1
    obs = PhysicalObserver([1])
    obs.reset(a)
    assert obs.summary(0)["recoveries_ok"] is None
    at = _step(obs, a, on_ground=0, pos_x=edge + 2, pos_y=-5)
    assert at["recovery_stage_id"] == stage and at["recovery_edge"] == edge
    assert at["recovery_attempts"] == 0
    beyond = np.nextafter(np.float32(edge + 2), np.float32(np.inf))
    assert _step(obs, a, pos_x=-beyond)["recoveries_pending"] == 1
    # Hanging, being above the stage in the air or low on the wall is not a return.
    assert _step(obs, a, action_id=253, pos_x=0, pos_y=0)["recovery_resolved"] == 0
    assert _step(obs, a, action_id=14, on_ground=1, pos_y=-1.01)["recovery_resolved"] == 0
    res = _step(obs, a, pos_x=edge, pos_y=-1, done=True)
    assert res["recoveries_ok"] == res["recovery_resolved"] == res["recovery_attempts"] == 1
    assert res["recoveries_fail"] == res["recoveries_censored"] == res["recoveries_pending"] == 0
    assert res["recovery_observations"] == 6
    assert res["recovery_frames"] == res["recovery_eligible_frames"] == 5
    assert json.loads(json.dumps(res, allow_nan=False)) == res


def test_recovery_rearms_only_after_standing_and_censors_open_attempt():
    a = _state(31)
    a["slots"][0, 2]["action_id"] = 13
    obs = PhysicalObserver([1])
    obs.reset(a)
    assert _step(obs, a, pos_y=-6, action_id=14)["recovery_attempts"] == 0
    _step(obs, a, pos_y=0)
    assert _step(obs, a, pos_y=-6, action_id=13)["recovery_attempts"] == 0
    assert _step(obs, a, action_id=14)["recovery_attempts"] == 1
    # A stock loss takes precedence over landing, and cannot rearm the attempt.
    one = _step(obs, a, pos_y=0, stocks=3)
    assert one["recoveries_fail"] == 1 and one["recoveries_ok"] == 0
    assert _step(obs, a, pos_y=-6)["recovery_attempts"] == 1
    _step(obs, a, pos_y=0)
    _step(obs, a, pos_y=-6)
    _step(obs, a, pos_y=0)
    res = _step(obs, a, pos_y=-6, done=True)
    assert res["recovery_attempts"] == 3 and res["recovery_resolved"] == 2
    assert res["recoveries_ok"] == res["recoveries_fail"] == res["recoveries_censored"] == 1
    assert res["recoveries_pending"] == 0
    assert res["recovery_eligible_frames"] == 9


def test_physical_ports_terminal_stock_loss_and_inactive_lane():
    a = _state(31, 32)
    ref = weakref.ref(a)
    obs = PhysicalObserver([1, 2])
    obs.reset(a)
    a["frame_id"] += 1
    a["slots"]["pos_x"][:, 2] = 100  # policy in lane 0, opponent in lane 1
    obs.post_step(a, [True, True], [False, False])
    assert obs.summary(0)["recoveries_pending"] == 1
    assert obs.summary(1)["recovery_attempts"] == 0
    a["frame_id"] += 1
    a["slots"][0, 2] = (0, 0, 3, 0, 0, 0, 0, 0)  # asleep, stock lost without damage
    a["slots"][1, 0]["pos_y"] = -8
    obs.post_step(a, [True, True], [True, False])
    first = obs.summary(0)
    assert first["recoveries_fail"] == 1 and first["recovery_eligible_frames"] == 1
    assert first["sd_count"] is None and first["sd_frames"] == 0
    assert first["unavailable"] == {"sd_count": "sim_missing_ko_attribution"}
    a["slots"][0]["pos_x"] = np.nan
    a["frame_id"][1] += 1
    a["slots"][1, 0]["pos_y"] = 0
    obs.post_step(a, [False, True], [False, True])
    assert obs.summary(0) == first
    assert obs.summary(1)["recoveries_ok"] == 1 and obs.summary(1)["recovery_frames"] == 3
    del a
    assert ref() is None


def test_recovery_rejects_bad_routing_and_skips_without_partial_update():
    a = _state(31, 32)
    for ports in ([], [0], [3], [True], [1.0]):
        with pytest.raises(ValueError):
            PhysicalObserver(ports)
    obs = PhysicalObserver([1, 2])
    with pytest.raises(ValueError):
        obs.reset(_state(31, 99))
    obs.reset(a)
    a["frame_id"] += 1
    for active, done in (([True], [False]), ([True, False], [False, True]),
                         ([1, 1], [False, False])):
        with pytest.raises(ValueError):
            obs.post_step(a, active, done)
    for field, value in (("stage_id", 31), ("frame_id", -121), ("pos_x", np.nan),
                         ("source_player", 255), ("on_ground", 2)):
        bad = a.copy()
        if field in bad.dtype.names:
            bad[field][1] = value
        else:
            bad["slots"][1, 0][field] = value
        with pytest.raises(ValueError):
            obs.post_step(bad, [True, True], [False, False])
        assert obs.summary(0)["recovery_frames"] == 0
    obs.post_step(a, [True, True], [True, True])
    with pytest.raises(ValueError):
        obs.post_step(a, [True, True], [False, False])
