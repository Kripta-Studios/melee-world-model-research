"""Descriptive curves and recoveries with common draws for every shared seed."""
from collections import Counter
import numpy as np
from dwm.eval.resampling import intervals


def recovery(gain, difference, spec):
    ci = intervals(difference["_draws"], spec["nominal_level"]).tolist()
    result = dict(denominator=difference["estimate"], denominator_ci=ci, ratio=None, ci=None)
    if ci[0] < spec["recovery_denominator_lower"]:
        return dict(result, reason="hueco inestable")
    denominator = difference["_draws"]
    # Do not silently drop draws with zero or negative denominators. Invert the
    # paired estimating equation instead of dividing those draws by zero.
    center = gain["estimate"]/difference["estimate"]
    def bound(q):
        def probability(theta):
            return float(np.mean(gain["_draws"] <= theta*denominator))
        lo, hi = center-1, center+1
        for _ in range(32):
            if probability(lo) < q <= probability(hi):
                break
            lo, hi = center-2*(center-lo), center+2*(hi-center)
        else:
            return None
        for _ in range(48):
            mid = (lo+hi)/2
            if probability(mid) < q:
                lo = mid
            else:
                hi = mid
        return float(hi)
    a = (1-spec["nominal_level"])/2
    limits = [bound(a), bound(1-a)]
    if None in limits:
        return dict(result, reason="cociente no acotado")
    return dict(result, ratio=float(center), ci=limits)


def describe_curve(scores, draws, margins, timeouts, spec):
    summary = {}
    level = spec["nominal_level"]
    def register(name, point, reps):
        summary[name] = dict(estimate=float(point), ci=intervals(reps, level).tolist())
    for i, j in ((1, 18), (1, 4), (5, 12), (13, 18)):
        register(f"AUC_{i}_{j}", np.mean(scores[i:j+1]), np.mean(draws[i:j+1], axis=0))
    register("D1-D0", scores[1]-scores[0], draws[1]-draws[0])
    register("D18", scores[18], draws[18])
    width = np.quantile(np.max(np.abs(draws-scores[:, None]), axis=0), level)
    threshold = spec["d50_threshold"]
    y = scores >= threshold
    yr = draws >= threshold
    axis = np.arange(len(y))
    for label, good, trial in (("D50", y, yr), ("D50_sostenida", np.logical_and.accumulate(y),
                                                np.logical_and.accumulate(yr, axis=0))):
        estimate = max(axis[good].tolist(), default=None)
        reps = np.where(trial, axis[:, None], -1).max(axis=0)
        ci = np.quantile(reps, [(1-level)/2, (1+level)/2], method="nearest")
        summary[label] = dict(estimate=estimate, ci=[int(v) if v >= 0 else None for v in ci])
    summary["curve"] = [dict(d=d, score=float(score), margin=float(margins[d]), timeouts=int(timeouts[d]),
                             band=[float(max(0, score-width)), float(min(1, score+width))])
                        for d, score in enumerate(scores)]
    return summary


def curves(rows, spec, contrasts):
    w, c = spec["decisions"]["W*"], spec["decisions"]["C*"]
    scores, draws, results = {}, {}, {}
    for arm in (w, c, "A"):
        means, boot, margins, timeouts = [], [], [], []
        for d in range(19):
            role = "A0" if d == 0 and arm == "A" else arm
            subset = [r for r in rows if r["arm"] == role and r["design_D"] == d]
            key = f"{w}-{c if arm == c else 'A'}_D{d}"
            boot.append(contrasts[key]["_left" if arm == w else "_right"])
            means.append(np.mean([r["score"] for r in subset]))
            margins.append(np.mean([r["stock_margin"] for r in subset]))
            timeouts.append(sum(r["timeout"] for r in subset))
        scores[arm], draws[arm] = np.asarray(means), np.stack(boot)
        results[arm] = describe_curve(scores[arm], draws[arm], margins, timeouts, spec)
    results["recovery"] = {}
    for d in range(1, 19):
        # The D0 baseline uses its own seed interval. Only gain shares the D arm.
        den = dict(estimate=float(scores["A"][0]-scores["A"][d]), _draws=draws["A"][0]-draws["A"][d])
        results["recovery"][str(d)] = recovery(contrasts[f"{w}-A_D{d}"], den, spec)
    for control in (c, "A"):
        delta = scores[w]-scores[control]
        dist = draws[w]-draws[control]
        bound = np.quantile(np.max(np.abs(dist-delta[:, None]), axis=0), spec["nominal_level"])
        results[f"{w}-{control}"] = dict(estimate=delta.tolist(),
                                         simultaneous=np.stack([delta-bound, delta+bound], axis=-1).tolist())
    return results


def diagnostics(rows, spec, table, contrasts):
    result = dict(saturation=[r["cell_id"] for r in table if r["saturation"]],
                  cells_by_format=dict(Counter(r["format"] for r in table)),
                  fallback_games=sum(r["fallback_frames"] > 0 for r in rows))
    exp = spec["exp_id"]
    if exp == "F3a":
        recoveries = {}
        for d in (2, 12):
            denom = contrasts[f"A0-A_D{d}"]
            for arm in ("E-matched", "Xp", "Xz"):
                key = f"{arm}-A_D{d}"
                recoveries[key] = recovery(contrasts[key], denom, spec)
        result["recovery"] = recoveries
    if exp in {"F5-3", "F6-C"}:
        result["curves"] = curves(rows, spec, contrasts)
    return result
