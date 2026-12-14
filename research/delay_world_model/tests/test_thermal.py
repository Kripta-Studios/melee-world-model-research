"""Synthetic temperature and elapsed-time fixtures, without driver access."""
import subprocess

import pytest

from dwm.farm import thermal


def test_controller_counters_and_missing_devices(monkeypatch):
    def lookup(text):
        monkeypatch.setattr(thermal.subprocess, "check_output", lambda *a, **k: text)
        return thermal.sample()

    row = "87, -1, 352, 19.5, Active, Not Active, 3451, 0\n"
    actual = lookup(row)
    assert actual.pop("utc")
    assert actual == dict(core_c=87, margin_c=-1, sm_mhz=352, power_w=19.5,
                          sw=True, hw=False, sw_us=3451, hw_us=0)
    for result in ("", row*2, row.replace("19.5", "NaN"), row.replace("Active", "Unknown"), "N/A"):
        assert lookup(result)["unavailable"] == "ValueError"

    def failure(*args, **kwargs):
        raise subprocess.TimeoutExpired("synthetic", 10)
    monkeypatch.setattr(thermal.subprocess, "check_output", failure)
    assert thermal.sample()["unavailable"] == "TimeoutExpired"


def _measure(monkeypatch, measurements):
    clock, checks = [0.], []
    source = iter(measurements)

    def advance(interval):
        assert interval == 30.
        clock[0] += interval

    monkeypatch.setattr(thermal, "monotonic", lambda: clock[0])
    monkeypatch.setattr(thermal, "sample", lambda: next(source))
    monkeypatch.setattr(thermal, "sleep", advance)
    return thermal.before_launch(lambda: checks.append(clock[0])), checks


def test_cool_launch_requires_two_clear_windows_without_counter_increment(monkeypatch):
    a = dict(sw=False, hw=False, sw_us=8, hw_us=1, margin_c=1)
    b = dict(a, sw_us=13)
    readings = [dict(a, margin_c=-1), dict(a, sw=True), dict(a, hw=True), a, b, b, dict(b, sw_us=113)]
    result, checks = _measure(monkeypatch, readings)
    assert result["wait_s"] == 150 and result["confirmed"]
    assert checks == [0, 30, 60, 90, 120, 150]
    after = thermal.after_exit(result)
    assert after["delta_sw_us"] == 100 and after["delta_hw_us"] == 0


def test_unavailable_counters_are_never_reported_as_zero(monkeypatch):
    missing = dict(unavailable="TimeoutExpired")
    ok = dict(sw=False, hw=False, sw_us=8, hw_us=1, margin_c=1)
    result, checks = _measure(monkeypatch, [missing, missing, missing, ok])
    assert not result["confirmed"] and result["wait_s"] == 60 and checks == [0, 30, 60]
    assert thermal.after_exit(result)["delta_sw_us"] is None
    result, checks = _measure(monkeypatch, [ok, ok, dict(ok, sw_us=1, hw_us=0)])
    assert result["confirmed"] and len(checks) == 2
    after = thermal.after_exit(result)
    assert after["delta_sw_us"] is None and after["delta_hw_us"] is None


@pytest.mark.parametrize("adverse", ["software", "hardware", "margin", "counters"])
def test_missing_power_keeps_available_adverse_signals(monkeypatch, adverse):
    margin = 0 if adverse == "margin" else 6
    sw = "Active" if adverse == "software" else "Not Active"
    hw = "Active" if adverse == "hardware" else "Not Active"
    row = f"79, {margin}, 352, N/A, {sw}, {hw}, 3451, 0\n"
    monkeypatch.setattr(thermal.subprocess, "check_output", lambda *a, **k: row)
    sample = thermal.sample()
    assert sample["unavailable"] and sample["margin_c"] == margin
    assert sample["hw"] == (hw == "Active") and sample["sw"] == (sw == "Active")
    cold = dict(sw=False, hw=False, sw_us=3600, hw_us=1, margin_c=6,
                core_c=77, sm_mhz=2222, power_w=12.5)
    last = dict(sample, sw_us=3452) if adverse == "counters" else sample
    pre, checks = _measure(monkeypatch, [sample, sample, last, cold, cold, cold])
    assert pre["confirmed"] and pre["wait_s"] == 120 and len(checks) == 5
    reading = thermal.after_exit(pre)
    thermal.validate(reading)
    with pytest.raises(ValueError):
        thermal.validate(dict(reading, before=dict(pre, confirmed=False, samples=pre["samples"][:3], wait_s=60)))


def test_offline_launch_requires_consistent_duration_and_counters(monkeypatch):
    ok = dict(sw=False, hw=False, sw_us=8, hw_us=1, margin_c=1,
              core_c=72, sm_mhz=1234, power_w=22.5)
    pre, _ = _measure(monkeypatch, [ok, ok, dict(ok, sw_us=15)])
    data = thermal.after_exit(pre)
    thermal.validate(data)
    for bad in (None, {}, dict(data, before=dict(pre, wait_s=29)), dict(data, delta_sw_us=0),
                dict(data, before=dict(pre, confirmed=False)), dict(data, after={}),
                dict(data, before=dict(pre, samples=[dict(ok, elapsed_s=5), dict(ok, elapsed_s=30)]))):
        with pytest.raises(ValueError):
            thermal.validate(bad)
    missing = dict(unavailable="TimeoutExpired")
    pre, _ = _measure(monkeypatch, [missing, missing, missing, missing])
    thermal.validate(thermal.after_exit(pre))
