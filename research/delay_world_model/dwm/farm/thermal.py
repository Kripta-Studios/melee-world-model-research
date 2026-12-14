"""Meter launch time and GPU thermal limits, without changing device settings."""
import math
import subprocess
from time import monotonic, sleep

from dwm.registry.records import utc, canonical

_FIELDS = ("temperature.gpu,temperature.gpu.tlimit,clocks.current.sm,power.draw,"
           "clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.hw_thermal_slowdown,"
           "clocks_event_reasons_counters.sw_thermal_slowdown,clocks_event_reasons_counters.hw_thermal_slowdown")
_SPACING = 30.


def sample():
    """Only numeric readings and two explicit flags, never device identifiers."""
    signals = {}
    try:
        table = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=" + _FIELDS, "--format=csv,noheader,nounits"],
            text=True, timeout=10, stderr=subprocess.DEVNULL)
        row, = table.strip().splitlines()
        core, margin, clock, power, sw, hw, su, hu = map(str.strip, row.split(","))
        # A missing ancillary reading such as board power must not discard
        # a known active limit, negative margin or changing event counter.
        for key, value in (("sw", sw), ("hw", hw)):
            if value in ("Active", "Not Active"):
                signals[key] = value == "Active"
        for key, value in (("margin_c", margin), ("sw_us", su), ("hw_us", hu)):
            try:
                signals[key] = int(value)
            except ValueError:
                pass
        if sw not in ("Active", "Not Active") or hw not in ("Active", "Not Active"):
            raise ValueError("unavailable status")
        if not (math.isfinite(float(power)) and float(power) >= 0 and min(int(clock), int(su), int(hu)) >= 0):
            raise ValueError("invalid driver reading")
        return dict(utc=utc(), core_c=int(core), margin_c=int(margin), sm_mhz=int(clock), power_w=float(power),
                    sw=sw == "Active", hw=hw == "Active", sw_us=int(su), hw_us=int(hu))
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return dict(utc=utc(), unavailable=type(exc).__name__, **signals)


def _cool(row):
    return "unavailable" not in row and row["margin_c"] > 0 and not (row["sw"] or row["hw"])


def _stable(a, b):
    return (_cool(a) and _cool(b) and a["sw_us"] == b["sw_us"] and a["hw_us"] == b["hw_us"]
            and b["elapsed_s"] - a["elapsed_s"] >= _SPACING)


def _unavailable(readings):
    rows = readings[-3:]
    if len(rows) < 3 or not all("unavailable" in row for row in rows):
        return False
    if any(row.get("hw") or row.get("sw") or row.get("margin_c", 1) <= 0 for row in rows):
        return False
    for k in ("hw_us", "sw_us"):
        observed = {row[k] for row in rows if k in row}
        if len(observed) > 1 or any(v < 0 for v in observed):
            return False
    return True


def before_launch(guard):
    """Two cool reads before a new process. No delay inside a game."""
    start = monotonic()
    checks = []
    while True:
        guard()
        row = dict(sample(), elapsed_s=monotonic() - start)
        checks.append(row)
        confirmed = len(checks) >= 2 and _stable(checks[-2], row)
        unavailable = _unavailable(checks)
        if confirmed or unavailable:
            return dict(wait_s=row["elapsed_s"], samples=checks, confirmed=confirmed)
        sleep(_SPACING)


def after_exit(pre):
    return _result(pre, sample())


def _result(pre, end):
    start = pre["samples"][-1]
    measured = all("unavailable" not in s for s in (start, end))
    result = dict(before=pre, after=end)
    for k in ("sw_us", "hw_us"):
        result["delta_" + k] = end[k] - start[k] if measured and end[k] >= start[k] else None
    return result


def validate(doc):
    """Reconstruct launch eligibility, wait and counter differences offline."""
    if not isinstance(doc, dict):
        raise ValueError("missing thermal measurement")
    try:
        pre, end = doc["before"], doc["after"]
        rows = pre["samples"]
        if not isinstance(rows, list) or len(rows) < 2:
            raise ValueError("incomplete launch observations")
        for sample_row in [*rows, end]:
            if "unavailable" in sample_row:
                if not sample_row["unavailable"]:
                    raise ValueError("missing thermal error")
                continue
            if (not all(type(sample_row[k]) is int for k in ("core_c", "margin_c", "sm_mhz", "sw_us", "hw_us"))
                    or min(sample_row[k] for k in ("sm_mhz", "sw_us", "hw_us")) < 0
                    or not all(type(sample_row[k]) is bool for k in ("sw", "hw"))
                    or not math.isfinite(sample_row["power_w"]) or sample_row["power_w"] < 0):
                raise ValueError("invalid thermal observation")
        times = [r["elapsed_s"] for r in rows]
        if (not all(type(t) in (float, int) and math.isfinite(t) and t >= 0 for t in times)
                or any(b-a < _SPACING for a, b in zip(times, times[1:]))
                or pre["wait_s"] != times[-1]):
            raise ValueError("invalid thermal wait")
        eligible = _stable(rows[-2], rows[-1])
        unavailable = _unavailable(rows)
        if (pre["confirmed"] is not eligible or not (eligible or unavailable)
                or canonical(doc) != canonical(_result(pre, end))):
            raise ValueError("thermal observation inconsistent with launch requirements")
    except (TypeError, KeyError, OverflowError) as exc:
        raise ValueError("incomplete thermal measurement") from exc


if __name__ == "__main__":
    print(canonical(before_launch(lambda: None)).decode())
