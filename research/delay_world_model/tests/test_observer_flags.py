"""Synthetic admission checks. No simulator, registry or policy weights."""
from pathlib import Path

import pytest

from dwm.farm import launch
from dwm.registry.records import sha
from farm.run import Player
from farm.specs import parse_policy


def _admit(cell, *, technical=False):
    a, b = (Player.parse(cell[k]) for k in ("a", "b"))
    ctx = launch.Launch(cell, sha(cell), 1, None if technical else Path("attempt-1"), {})
    launch._players(a, b, ctx)
    return (a, b) if ctx.policy_side == "a" else (b, a)


@pytest.mark.parametrize("exp,tele,log", [
    ("F0-smoke", True, False), ("F0a", True, False), ("F0b", True, False),
    ("SIMTRAJ", False, True), ("F4c-collect", False, True), ("F4d-collect", False, True),
    ("F3b", True, True), ("F3b-alt", True, True), ("F3b-amp", True, False),
    ("F4d", True, True), ("F6-1", True, False),
])
def test_campaign_observers_follow_the_policy_in_both_orientations(make_contract, exp, tele, log):
    options = {}
    if exp == "F4c-collect":
        options["collection"] = [dict(arm="CDAG", d=2, rival="base", seed0=31432),
                                 dict(arm="CQ-full-DAG", d=6, rival="plat", seed0=31480)]
    if exp == "F4d-collect":
        options["collection"] = [dict(arm="P", d=6, rival="base", seed0=31528)]
    cells = make_contract(exp, **options)["cells"].values()
    if exp == "F6-1":
        assert {c["orientation"] for c in cells} == {"AB", "BA"}
    for cell in cells:
        assert cell["telemetry"] is tele and cell["simlog"] is log
        policy, rival = _admit(cell)
        opts = parse_policy(policy.spec)[1]
        assert opts.get("tele") == ("1" if tele else None)
        assert opts.get("simlog") == ("1" if log else None)
        assert not {"tele", "simlog"}.intersection(parse_policy(rival.spec)[1])
        if exp in {"F0a", "F4c-collect"}:
            assert policy.kind == "faynt" and int(opts["own"]) == cell["own"]
        if exp == "F0b":
            assert policy.kind == "neutral2"


@pytest.mark.parametrize("side", ("a", "b"))
@pytest.mark.parametrize("key,field", (("tele", "telemetry"), ("simlog", "simlog")))
def test_sealed_players_reject_missing_contradictory_and_rival_flags(make_contract, side, key, field):
    # Exercise internal consistency even if the caller and the cell both
    # contain the same malformed player strings.
    cell = next(iter(make_contract("F3b")["cells"].values()))
    if side == "b":
        cell = dict(cell, a=cell["b"], b=cell["a"], orientation="BA")
    _admit(cell)
    for value in ("", f",{key}=0"):
        changed = dict(cell)
        changed[side] = cell[side].replace(f",{key}=1", value)
        with pytest.raises(ValueError, match="policy observer flags"):
            _admit(changed)
    with pytest.raises(ValueError, match="policy observer flags"):
        _admit(dict(cell, **{field: False}))
    rival = "b" if side == "a" else "a"
    for value in ("0", "1"):
        changed = dict(cell)
        spec, character = cell[rival].rsplit("/", 1)
        changed[rival] = f"{spec},{key}={value}/{character}"
        with pytest.raises(ValueError, match="evaluated policy only"):
            _admit(changed)


@pytest.mark.parametrize("kind", ("faynt:x", "neutral2:x", "present:x,arm=A"))
@pytest.mark.parametrize("key", ("tele", "simlog"))
def test_observer_flags_are_optional_strict_local_booleans(kind, key):
    base = kind + ",delay=0,own=1,tape=1"
    assert key not in parse_policy(base, campaign=True)[1]
    for bit in ("0", "1"):
        assert parse_policy(f"{base},{key}={bit}", campaign=True)[1][key] == bit
    for suffix in ("true", "2", "", f"1,{key}=1"):
        with pytest.raises(ValueError):
            parse_policy(f"{base},{key}={suffix}", campaign=True)
    for other in ("phillip:x", "hal:x", "scripted:neutral"):
        with pytest.raises(ValueError):
            parse_policy(f"{other},{key}=1")


def test_only_the_fixed_in_memory_trial_can_toggle_telemetry_without_a_spec_flag():
    cell = dict(exp_id="T-DET-02", orientation="AB", arm="A0", a_char="FOX", b_char="FOX",
                a="faynt:10M-Arena,delay=0,own=1,pseed=1,tape=1/FOX", b="scripted:neutral/FOX",
                telemetry=True, simlog=False)
    for enabled in (False, True):
        _admit(dict(cell, telemetry=enabled), technical=True)
    with pytest.raises(ValueError, match="T-DET-02"):
        _admit(dict(cell, simlog=True), technical=True)
    with pytest.raises(ValueError, match="T-DET-02"):
        _admit(dict(cell, a=cell["a"].replace("/FOX", ",tele=1/FOX")), technical=True)
    with pytest.raises(ValueError, match="policy observer flags"):
        _admit(cell)
    with pytest.raises(ValueError, match="policy observer flags"):
        _admit(dict(cell, exp_id="F0-smoke"), technical=True)
