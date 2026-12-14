"""Matched estimates, trajectory sensitivity and independent-arm diagnostics."""
from collections import defaultdict
import math
import numpy as np
from scipy import stats

from dwm.eval.decision import verdict
from dwm.eval.resampling import intervals, replicate, weight_matrix, tail, hierarchical


def matches(row, criteria):
    return all(row[k] in x if isinstance(x, list) else row[k] == x for k, x in criteria.items())


def select(rows, test, spec, side):
    return [r for r in rows if matches(r, test[side]) and (
        test["scope"] != "first" or r["block"] in spec["first_blocks"])]


def identity(row, cross):
    keys = ("pair_group", "campaign_seed", "block", "seed", "stage", "bot_port", "rival_id", "training_seed")
    if not cross:
        keys += ("design_D",)
    return tuple(row[k] for k in keys)


def by_key(rows, cross):
    result = {}
    for r in rows:
        key = identity(r, cross)
        if r["pair_id"] != f'{r["pair_group"]}:{r["block"]}:{r["seed"]}':
            raise ValueError("pair_id mismatch")
        if key in result:
            raise ValueError("ambiguous treatment within pairing key")
        result[key] = r
    return result


def trajectories(rows, metric="score"):
    """Average within each complete trajectory hash before giving each one vote."""
    totals = defaultdict(list)
    for r in rows:
        if r["status"] == "ok":
            totals[r["traj_hash"]].append(r[metric])
    counts = {k: len(v) for k, v in sorted(totals.items())}
    return dict(n=len(totals), estimate=math.fsum(math.fsum(v)/len(v) for v in totals.values())/len(totals)
                if totals else None, hashes=counts)


def per_game(rows):
    valid = [r for r in rows if r["status"] == "ok"]
    cut = sum(r["status"] == "cut" for r in rows)
    slow = sum(r["status"] == "slow" for r in rows)
    n = len(valid)
    total = math.fsum(r["score"] for r in valid)
    return dict(primary="per_game", per_game=dict(n=n, score=total/n if n else None),
                per_trajectory=trajectories(valid), cut=cut, slow=slow,
                cut_rate=cut/len(rows) if rows else None,
                censoring_bounds=[total/(n+cut), (total+cut)/(n+cut)] if n+cut else None)


def reliability(rows, spec):
    arms = defaultdict(list)
    for r in rows:
        if r["status"] == "ok":
            arms[r["arm"]].append(r)
    lim = spec["failure_limits"]
    results = {}
    for arm, games in sorted(arms.items()):
        g = sum(r["wm_fail"] > 0 for r in games) / len(games)
        f = sum(r["fallback_frames"] for r in games) / sum(r["physical_frames"] for r in games)
        results[arm] = dict(games=len(games), game_fraction=g, frame_fraction=f,
                            passed=g <= lim["game_fraction"] and f <= lim["frame_fraction"])
    return results


def cell_stats(rows, spec):
    rows = sorted(rows, key=lambda x: x["seed"])
    r = rows[0]
    scores = np.asarray([a["score"] for a in rows])
    n, w, l = len(scores), int(np.sum(scores == 1)), int(np.sum(scores == 0))
    level = spec["nominal_level"]
    wilson = stats.binomtest(w, n).proportion_ci(confidence_level=level, method="wilson")
    boot = replicate(weight_matrix([tuple(v["seed"] for v in rows)], spec), scores)
    timeout = [v["score"] for v in rows if v["timeout"]]
    seconds = sum(v.get("wall_s", 0) for v in rows)
    frames = sum(v["physical_frames"] for v in rows)
    sat = spec["saturation"]
    score = float(scores.mean())
    fmt = {"arena": "estrés", "base": "igual demora"}.get(r["rival_id"], "demora natural")
    name = (f'{r["arm"]} s{r["training_seed"]} w{r["world_seed"]} · D{r["delay_D"]} '
            f'(diseño {r["design_D"]}) · own {r["own"]} · {r["selector"]} · '
            f'{r["rival_id"]} D{r["rival_delay"]} · {r["block"]} {r["orientation"]}')
    return dict(cell_id=r["cell_id"], arm=r["arm"], format=fmt, name=name, n=n, wins=w, losses=l, draws=n-w-l,
                wilson_win=[float(wilson.low), float(wilson.high)], score=score,
                score_ci=intervals(boot, level).tolist(), score_total=float(scores.sum()),
                stock_margin=sum(v["stock_margin"] for v in rows)/n, timeouts=len(timeout),
                score_timeout=sum(timeout)/len(timeout) if timeout else None,
                fps=frames/seconds if seconds > 0 else None, saturation=score < sat[0] or score > sat[1],
                **per_game(rows))


def unavailable(reason):
    return dict(estimate=None, ci95=None, p=None, independent_ci95=None,
                **verdict(None, None), reason=reason)


def ordered_pairs(rows, test, spec, planned=None):
    """Match complete games first. Pool across blocks within D x rival x stage."""
    cross = test.get("cross_delay", False)
    sides = [select(rows, test, spec, side) for side in ("left", "right")]
    if planned is not None:
        for side, games in zip(("left", "right"), sides):
            expected = select(list(planned.values()), test, spec, side)
            if sum(c["games"] for c in expected) != len(games):
                return None
    left, right = [by_key(side, cross) for side in sides]
    if not left or left.keys() != right.keys():
        return None
    pairs = defaultdict(list)
    for k in sorted(left):
        a, b = left[k], right[k]
        if (a["orientation"] != b["orientation"] or a["block_mode"] != b["block_mode"] or
                a["status"] != "ok" or b["status"] != "ok" or a["rival_sha"] != b["rival_sha"]):
            return None
        port = 0 if a["block_mode"] == "B96p" else a["bot_port"]
        stratum = (a["design_D"], a["rival_id"], a["stage"], port)
        pairs[a["training_seed"], stratum, a["seed"]].append((a, b))
    groups = defaultdict(lambda: defaultdict(list))
    for (training, key, seed), values in sorted(pairs.items()):
        orientations = ["AB", "BA"] if not key[-1] else ["AB"]
        if sorted(a["orientation"] for a, _ in values) != orientations:
            return None
        groups[training][key].append((seed, values))
    # A missing stratum in both arms is also an absence, never implicit reweighting.
    from farm.run import STAGES
    layout = None
    for strata in groups.values():
        panels = defaultdict(set)
        for (d, r, stage, port), items in strata.items():
            panels[d, r].add((stage, port))
            if len(items) < 2:
                return None
        for found in panels.values():
            ports = (0,) if any(port == 0 for _, port in found) else (1, 2)
            if found != {(s, p) for s in STAGES for p in ports}:
                return None
        current = [(key, tuple(s for s, _ in values)) for key, values in sorted(strata.items())]
        if layout is not None and layout != current:
            return None
        layout = current
    return groups, sides, layout


def estimate(rows, test, spec, planned=None, *, include_draws=False):
    data = ordered_pairs(rows, test, spec, planned)
    if data is None:
        return unavailable("parejas o estratos incompletos")
    groups, sides, layout = data
    pools = [seeds for _, seeds in layout]
    metric = test["metric"]
    values = np.asarray([[[np.mean([pair[i][metric] for pair in games]) for i in (0, 1)]
                          for key, _ in layout for _, games in strata[key]]
                         for _, strata in sorted(groups.items())])
    a, b = values[:, :, 0], values[:, :, 1]
    diff = a-b
    split = np.cumsum([len(x) for x in pools])[:-1]
    strata = np.split(diff, split, axis=-1)
    point = float(np.mean([d.mean() for d in strata]))
    plan = weight_matrix(pools, spec)
    nominal = spec["nominal_level"]
    null = test.get("null", 0)
    direction = test.get("alternative", "greater" if spec["exp_id"] in {"F6-1", "F6-2"} else "two-sided")
    extra = {}
    if test.get("hierarchical"):
        hierarchy = hierarchical(diff[None], pools, spec)
        ci = hierarchy["ci"][:, 0].tolist()
        reps = hierarchy["reps"][0]
        se = hierarchy["se"][0]
        observed_t = (point-null)/se if se else 0
        # The bootstrap-t statistics are centered, hence invert for a right tail.
        p = tail(-hierarchy["student"][0], -observed_t, direction)
        extra = dict(training_differences=hierarchy["means"][0].tolist(),
                     sigma_seed=float(np.std(hierarchy["means"][0], ddof=1)),
                     paired_t_ci=hierarchy["t_ci"][:, 0].tolist(),
                     paired_t_p=float(hierarchy["t_p"][0]) if se else None,
                     nested_percentile=intervals(reps, nominal).tolist())
    else:
        if len(groups) != 1:
            raise ValueError("multiple training seeds require hierarchical analysis")
        reps = replicate(plan, diff[0])
        ci = intervals(reps, nominal).tolist()
        p = tail(reps, null, direction)
    if test.get("hierarchical"):
        left = hierarchical(a[None], pools, spec, stream=1)["reps"][0]
        right = hierarchical(b[None], pools, spec, stream=2)["reps"][0]
    else:
        left = replicate(weight_matrix(pools, spec, stream=1), a[0])
        right = replicate(weight_matrix(pools, spec, stream=2), b[0])
    independent = left-right
    degenerate = ci[0] == ci[1]
    unique = [trajectories(side, metric) for side in sides]
    unique_difference = unique[0]["estimate"] - unique[1]["estimate"]
    summary = dict(estimate=point, n_games_per_arm=len(sides[0]), n_units=int(diff.size), strata=len(layout),
                   ci95=ci, interval=intervals(reps, test["level"]).tolist() if test["level"] != nominal else ci,
                   level=test["level"], p=None if degenerate else float(p), alternative=direction, null=null,
                   independent_ci95=intervals(independent, nominal).tolist(),
                   independent_p=float(tail(independent, null, direction)),
                   pair_difference_variance=float(np.mean([np.var(d, axis=-1, ddof=1).mean() for d in strata])),
                   primary="per_game", per_trajectory=unique_difference, **extra,
                   **verdict(ci, spec["equivalence"] if metric == "score" else None, insufficient=degenerate))
    if include_draws:
        summary["_draws"] = reps
        summary["_left"] = replicate(plan, a[0])
        summary["_right"] = replicate(plan, b[0])
    return summary
