"""Independent post-run check of the T-F0-12 sampled payloads (no scores)."""
import argparse
import gzip
import hashlib
import math
import numpy as np

from dwm.farm import integrity
from dwm.farm.sites import TECHNICAL
from dwm.farm.telemetry import Telemetry
from dwm.registry.records import canonical, sha


def _equal(left, right, message):
    if canonical(left) != canonical(right):
        raise ValueError(message)


def _detail(path, lane, row, port, delay):
    t = row["telemetry"]
    n = t["observed_frames"]
    name = f"telemetry-{lane}.json.gz"
    file = integrity.safe_run_path(path / name)
    if not file.is_file() or file.stat().st_nlink != 1:
        raise ValueError("missing or linked telemetry detail")
    data = file.read_bytes()
    _equal(t["detail"], dict(file=name, frames=n, bytes=len(data), regenerable=True,
                             sha256=hashlib.sha256(data).hexdigest()), "telemetry fingerprint mismatch")
    payload = integrity.strict_json(gzip.decompress(data))
    steps = payload.pop("frames")
    _equal(payload, dict(schema="dwm-telemetry/1", seed=row["seed"], lane=lane, policy_port=port,
                         delay=delay, regenerable=True), "wrong telemetry lane")
    if len(steps) != n or not n:
        raise ValueError("wrong telemetry length")
    for f, frame in enumerate(steps):
        if (type(frame["logical_frame"]) is not int or frame["logical_frame"] != f
                or type(frame["physical_frame"]) is not int or frame["physical_frame"] != delay + f
                or any(type(frame[k]) is not bool for k in ("fallback", "anim_match_self", "anim_match_opp",
                                                           "cmd_agree_d0"))
                or any(type(frame[k]) not in (int, float) or not math.isfinite(frame[k]) or frame[k] < 0
                       for k in ("wm_ms", "pos_sqerr_self", "pos_sqerr_opp"))):
            raise ValueError("invalid physical frame, logical frame or telemetry sample")
    p50, p99 = np.percentile([s["wm_ms"] for s in steps], (50, 99))
    exact = dict(wm_ms_p50=float(p50), wm_ms_p99=float(p99),
                 cmd_agree_d0=sum(s["cmd_agree_d0"] for s in steps) / n,
                 fallback_frames=sum(s["fallback"] for s in steps))
    for who in ("self", "opp"):
        exact["anim_acc_" + who] = sum(s["anim_match_" + who] for s in steps) / n
        exact["pos_rmse_" + who] = math.sqrt(math.fsum(s["pos_sqerr_" + who] for s in steps) / n)
    _equal({k: t[k] for k in exact}, exact, "aggregate differs from detached samples")
    return t["detail"]


def verify_cell(path, cell, results, observers):
    """Check every reference count and every sampled frame from the archived attempt."""
    n = cell["games"]
    seeds = tuple(range(cell["seed0"], cell["seed0"] + n))
    sample = Telemetry(cell["campaign_seed"], seeds)
    delay = 0 if cell["arm"] == "E-full" else cell["delay_D"]
    if (cell["exp_id"] not in TECHNICAL or cell["simlog"] or not cell["telemetry"]
            or observers["simlog"] is not None or not cell["a" if cell["orientation"] == "AB" else "b"].startswith("present:")
            or sorted(x["seed"] for x in results) != list(seeds)):
        raise ValueError("expected complete technical telemetry")
    details = []
    for row in sorted(results, key=lambda x: x["seed"]):
        lane = row["seed"] - seeds[0]
        selected = sample.sampled(lane)
        port = 1+lane%2 if cell["orientation"] == "AB" else 2-lane%2
        valid = row["physical_frames"] - delay
        counted = valid if selected else 0
        t = row["telemetry"]
        coverage = dict(sampled=selected, telemetry_rate=1/8, observed_frames=valid, sampled_frames=counted,
                        fallback_frames=row["fallback_frames"], cmd_reference_frames=counted,
                        recovery_frames=row["physical_frames"])
        _equal({k: t[k] for k in coverage}, coverage, "telemetry coverage mismatch")
        if valid <= 0 or row["logical_frames"] != valid or ("detail" in t) != selected:
            raise ValueError("unexpected sampled lanes or decision count")
        if selected:
            details.append(_detail(path, lane, row, port, delay))
    if sorted(p.name for p in path.glob("telemetry-*.json.gz")) != sorted(d["file"] for d in details):
        raise ValueError("unexpected payload inventory")
    steps = max((d["frames"] for d in details), default=0)
    frames = sum(d["frames"] for d in details)
    expected = dict(batch_size=n, sampled_seats=len(details), model_loaded=bool(details),
                    model_steps=steps, model_rows=n * steps, reference_frames=frames,
                    padding_rows=n * steps - frames, delay=delay, temperature=1.)
    _equal(observers["reference"], expected, "reference coverage mismatch")
    return dict(reference=expected, details=details)


def verify(exp):
    from dwm.eval import analyze
    from dwm.farm import campaign, supervisor
    from dwm.registry import report
    report.check(exp)
    summaries = analyze.technical_summaries(exp)
    contract = campaign.load_contract(exp)
    base = supervisor.run_root(exp)
    cells = {}
    for key, cell in contract["cells"].items():
        attempt = supervisor.finished(base, key, cell)
        if attempt is None:
            raise ValueError("missing technical attempt")
        rows = integrity.read_rows(attempt, cell)
        counts = verify_cell(attempt, cell, rows, summaries[key]["observers"])
        cells[key] = dict(summary_sha256=sha(summaries[key]), **counts)
    evidence = dict(schema="dwm-telemetry-audit/1", exp_id=exp, contract_sha256=sha(contract), cells=cells,
                    sampled_games=sum(len(c["details"]) for c in cells.values()),
                    reference_frames=sum(c["reference"]["reference_frames"] for c in cells.values()))
    supervisor.verify(base, contract)
    integrity.sealed(integrity.experiment(exp), "telemetry.sha256", {"telemetry.json": canonical(evidence)})
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", choices=TECHNICAL, required=True)
    data = verify(parser.parse_args().exp)
    print("verified telemetry", data["sampled_games"], "games", data["reference_frames"], "frames", sha(data))
