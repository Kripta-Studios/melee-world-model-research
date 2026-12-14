"""Prospective paired and hierarchical power. No outcomes of real F6 games are read."""
import argparse
from pathlib import Path
import numpy as np
from scipy import stats, special

from dwm.eval.decision import family, check_alpha
from dwm.eval.prereg import contrasts, verify
from dwm.eval.resampling import weight_matrix, replicate, one_sided, hierarchical
from dwm.farm.design import RESERVED
from dwm.farm.integrity import strict_json, experiment
from dwm.registry.records import sha, canonical, publication

REF = Path(__file__).resolve().parents[2] / "tests/fixtures/prereg_f6_ref.json"


def read_design(path=None):
    source = Path(path or REF).resolve()
    if source == REF.resolve():
        spec = strict_json(source.read_bytes())
        spec["contrasts"] = contrasts("F6-1", spec["decisions"])
    else:
        if source != (experiment("F6-1") / "prereg.json").resolve():
            raise ValueError("unsealed design path")
        spec = verify("F6-1", decision=False)
    check_alpha(spec)
    p = spec["power"]
    if not p or not p.get("version") or not p.get("joint_h1"):
        raise ValueError("missing independent prospective power reference")
    if spec["first_blocks"] != list(range(40000, 40288, 48)):
        raise ValueError("unexpected F6 block layout")
    if (p["game_blocks"], p["pairs_per_block"], p["orientations"], p["stages"]) != (10, 48, 2, 6):
        raise ValueError("inconsistent design dimensions")
    if p["fwer_sims"] < 4000 or p["draws"] < 2000 or spec["resampling"]["draws"] != 10000:
        raise ValueError("insufficient Monte Carlo size")
    return spec


def binary_power(n, left, right, sims, seed, alpha):
    rng = np.random.default_rng(seed)
    x = rng.binomial(n, left, sims)
    y = rng.binomial(n, right, sims)
    pooled = (x+y)/(2*n)
    return float((np.abs(x-y) > stats.norm.isf(alpha/2)*np.sqrt(2*n*pooled*(1-pooled))).mean())


def mc(rate_count, n, level):
    k = int(rate_count)
    ci = stats.binomtest(k, n).proportion_ci(confidence_level=level, method="exact")
    return dict(count=k, simulations=n, rate=k/n, interval=[float(ci.low), float(ci.high)],
                lower_one_sided=float(stats.beta.ppf(1-level, k, n-k+1)) if k else 0.)


def pools(blocks, paired=True):
    """Match farm.run.stage_of. Positions across AB and BA share one seed."""
    return [tuple(40000 + 48*b + i for b in group for i in range(2*s+port, 48, 12)) if not paired else
            tuple(40000 + 48*b + j for b in group for i in range(2*s, 48, 12) for j in (i, i+1))
            for group in blocks for s in range(6) for port in (range(1) if paired else range(2))]


def plans(spec):
    subsets = dict(first=[[i] for i in range(6)], last=[[4, 6, 8], [5, 7, 9]],
                   rnd=[[i] for i in range(2, 6)], left=[[i] for i in (0, 2, 4)],
                   right=[[i] for i in (1, 3, 5)])
    result = {}
    for key, blocks in subsets.items():
        groups = pools(blocks)
        index = np.array([s - 40000 for group in groups for s in group])
        result[key] = (index, weight_matrix(groups, spec))
    return result


def joint_power(spec, sims, seed):
    """Two genuinely different but dependent endpoints. The exact reference is
    obtained by a binomial sum, never by fitting a threshold to these trials.

    Per paired seed the control wins by one stock in one orientation, loses by
    one in the other (which port wins is exchangeable). Treatment flips the loss
    with Y and adds three stocks to the original win with Z. Y,Z independent.
    """
    cfg = spec["power"]
    if not spec.get("synthetic"):
        return simulate(spec, "alternative", sims, seed)["rejections"]["H1"]["rate"]
    _, plan = plans(spec)["first"]
    rng = np.random.default_rng(seed)
    passed = 0
    definition = {s["id"]: s for s in spec["contrasts"]}
    for start in range(0, sims, 64):
        n = min(64, sims-start)
        y = rng.binomial(1, cfg["p_flip"], (n, 288))
        z = rng.binomial(1, cfg["p_stock"], (n, 288))
        flag = np.ones(n, dtype=bool)
        for key, sample in (("H1_score", y / 2), ("H1_margin", y + 1.5*z)):
            s = definition[key]
            result = one_sided(sample, replicate(plan, sample), s["level"])
            flag &= (result["estimate"] >= s["relevance"]) & (result["lo"] > 0) & (
                      result["p"] <= spec["simultaneous"]["fixed_alpha"])
        passed += int(flag.sum())
    return passed/sims


def reference_probability(spec):
    cfg = spec["power"]
    y = np.arange(289)
    py = stats.binom.pmf(y, 288, cfg["p_flip"])
    threshold = np.ceil((288 - 2*y) / 3)
    return float(np.sum(py * (y >= 58) * stats.binom.sf(threshold-1, 288, cfg["p_stock"])))


SCENARIOS = ("global", "global_negative_ports", "H1_score_only_null", "H1_margin_only_null",
             "H3_control_null", "H4_only_null", "H5_rival_null", "NI_boundary", "saturation")


def populations(spec, name):
    """Score expectation and expected absolute stock lead conditional on non-draw."""
    dec, cfg = spec["decisions"], spec["power"]
    w, c, info = dec["W*"], dec["C*"], dec["C_info"]
    arms = [*spec["arms"], "H-RND"]
    def fixed(value):
        return np.full(10, value, dtype=float)
    prob = {arm: fixed(.5) for arm in arms}
    size = {arm: 2.5 for arm in arms}
    rho, tie = cfg["port_rho"], cfg["tie"]
    if name == "alternative":
        prob = {arm: fixed(cfg["alternative"][arm]) for arm in arms}
    elif name == "global":
        pass
    elif name == "global_negative_ports":
        rho = -abs(rho)
    elif name == "saturation":
        prob = {arm: fixed(.015) for arm in arms}
        tie = .01
    elif name == "NI_boundary":
        prob["L2-Z"] = fixed(.45)
        prob["H"] = fixed(.72)
    elif name in (*SCENARIOS, "H3_primary_null"):
        prob["A"] = fixed(.4)
        prob[w] = fixed(.75)
        prob[c] = fixed(.4)
        prob[info] = fixed(.4)
        if name == "H1_score_only_null":
            prob["A"] = fixed(.75)
            size["A"], size[w] = 1., 3.
        if name == "H1_margin_only_null":
            prob["A"] = fixed(.6)
            size["A"], size[w] = 2.5, 1.
        if name == "H3_primary_null":
            prob[c] = fixed(.75)
        if name == "H3_control_null":
            prob[info] = fixed(.75)
        if name == "H4_only_null":
            prob[c][4:] = .75
        if name == "H5_rival_null":
            prob[c][1::2] = .75
    else:
        raise ValueError(name)
    if not (-1 < rho < 1 and 0 <= cfg["arm_rho"] < 1 and 0 <= tie < 1):
        raise ValueError("invalid latent correlations or draw rate")
    if any((v < tie/2).any() or (v > 1-tie/2).any() for v in prob.values()):
        raise ValueError("inconsistent probability of ties")
    return prob, size, rho, tie


def latent(rng, shape, rho):
    z = rng.standard_normal((*shape, 2))
    z[..., 1] = rho*z[..., 0] + np.sqrt(1-rho*rho)*z[..., 1]
    return z


def simulate_games(spec, population, n, rng):
    """Conditional Gaussian copula. Each seed has two paired orientations."""
    prob, size, rho, tie = population
    r = spec["power"]["arm_rho"]
    shape = n, 10, 48
    common = np.sqrt(r)*latent(rng, shape, rho)
    score, margin = {}, {}
    for arm, rates in prob.items():
        u = special.ndtr(common + np.sqrt(1-r)*latent(rng, shape, rho))
        target = rates[None, :, None, None]
        s = .5*((u < target-tie/2).astype(float) + (u < target+tie/2))
        score[arm] = s.mean(axis=-1).reshape(n, -1)
        if arm in ("A", spec["decisions"]["W*"]):
            lead = 1 + rng.binomial(3, (size[arm]-1)/3, size=s.shape)
            margin[arm] = ((2*s-1)*lead).mean(axis=-1).reshape(n, -1)
    return score, margin


def design_tests(spec):
    choices = spec["decisions"]
    tests = list(spec["contrasts"])
    if "H2b" in spec["simultaneous"]["holm"]:
        tests.extend(contrasts("F6-2", choices))
    groups = {"H4": "last", "H5_" + RESERVED[0]: "left", "H5_" + RESERVED[1]: "right",
              "H2b": "rnd"}
    return [(s, groups.get(s["id"], "first")) for s in tests]


def true_nulls(spec, population, plan):
    prob, size, _, _ = population
    null = {}
    for test, name in design_tests(spec):
        key = test["id"]
        a, b = test["left"]["arm"], test["right"]["arm"]
        subset = plan[name][0]//48
        if test["metric"] == "stock_margin":
            diff = (2*prob[a]-1)*size[a] - (2*prob[b]-1)*size[b]
        else:
            diff = prob[a] - prob[b]
        null[key] = diff[subset].mean() <= test.get("null", 0) + 1e-12
    hyps = spec["simultaneous"]
    return [h for h in hyps["sequence"] if any(v for k, v in null.items() if k == h or k.startswith(h+"_"))] + [
        h for h in hyps["holm"] if null[h]]


def simulated_statistics(spec, plan, score, margin):
    results = {}
    # Reuse the same generated games and draws for H2z-NI and H2z-superiority.
    cache = {}
    for test, name in design_tests(spec):
        key = test["id"]
        a, b = test["left"]["arm"], test["right"]["arm"]
        index, weights = plan[name]
        data = score if test["metric"] == "score" else margin
        if key == "H2z_sup":
            samples, reps, lower = cache["H2z"]
            from dwm.eval.resampling import tail
            p = np.where(np.ptp(reps, axis=-1) == 0, 1., tail(reps))
            results[key] = dict(estimate=samples.mean(axis=-1), lo=lower, p=p)
            continue
        samples = (data[a] - data[b])[:, index]
        reps = replicate(weights, samples)
        result = one_sided(samples, reps, test["level"], test.get("null", 0))
        results[key] = result
        if key == "H2z":
            cache[key] = samples, reps, result["lo"]
    return results


def simulate(spec, scenario, sims, seed, batch=96, *, plan=None):
    if plan is None:
        plan = plans(spec)
    pop = populations(spec, scenario)
    null = true_nulls(spec, pop, plan)
    rng = np.random.default_rng(seed)
    n_false, counts = 0, {}
    for start in range(0, sims, batch):
        n = min(sims-start, batch)
        games = simulate_games(spec, pop, n, rng)
        results = simulated_statistics(spec, plan, *games)
        passed, _, _ = family(spec, results)
        false = np.zeros(n, bool)
        for h, accepted in passed.items():
            counts[h] = counts.get(h, 0) + int(accepted.sum())
            if h in null:
                false |= accepted
        n_false += int(false.sum())
    level = spec["nominal_level"]
    return dict(scenario=scenario, seed=seed, true_nulls=null, family_error=mc(n_false, sims, level),
                rejections={k:mc(value, sims, level) for k, value in counts.items()})


def fwer(spec, progress=None):
    cfg = spec["power"]
    plan = plans(spec)
    scenarios = list(SCENARIOS)
    scenarios.append("H3_primary_null")
    result = {}
    for index, name in enumerate(scenarios):
        trial = simulate(spec, name, cfg["fwer_sims"], cfg["seed"]+index, plan=plan)
        result[name] = trial
        if progress:
            progress(trial)
    return result


def hierarchy_trials(spec, rho, sims, seed, effect=0, batch=64):
    """Repeated null or alternative studies with distinct, random checkpoints."""
    p = spec["power"]
    rng = np.random.default_rng(seed)
    k, scale = p["training_seeds"], p["seed_sd"]
    groups = pools([[0], [1]], paired=True)
    total = sum(map(len, groups))
    recovered = t_recovered = powered = tied = 0
    empirical = np.zeros(3)
    for start in range(0, sims, batch):
        n = min(sims-start, batch)
        shifts = rng.normal(0, scale, size=(n, k, 1, 1))
        shape = n, k, total
        shared = np.sqrt(p["arm_rho"])*latent(rng, shape, rho)
        scores = []
        for center in (.5 + effect + shifts, .5):
            u = special.ndtr(shared + np.sqrt(1-p["arm_rho"])*latent(rng, shape, rho))
            y = .5*((u < center - p["tie"]/2).astype(float) + (u < center + p["tie"]/2))
            scores.append(y)
            tied += int((y == .5).sum())
        pair = scores[0] - scores[1]
        empirical += [np.sum(pair[..., 0]*pair[..., 1]), np.sum(pair[..., 0]), np.sum(pair[..., 1])]
        result = hierarchical(pair.mean(axis=-1), groups, spec)
        lo, hi = result["ci"]
        recovered += int(np.sum((lo <= effect) & (effect <= hi)))
        powered += int(np.sum(lo > 0))
        lo, hi = result["t_ci"]
        t_recovered += int(np.sum((lo <= effect) & (effect <= hi)))
    cov, mu1, mu2 = empirical / (sims*k*total)
    return dict(training_seeds=k, sims=sims, coverage=recovered/sims, t_coverage=t_recovered/sims,
                p_lower_positive=powered/sims, ties=tied, observed_port_covariance=float(cov-mu1*mu2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--design", required=True, type=Path)
    parser.add_argument("--sims", required=True, type=int)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    spec = read_design(args.design)
    p = spec["power"]
    if (args.sims, args.seed) != (p["draws"], p["seed"]):
        raise ValueError("unregistered simulation size or seed")
    if not spec.get("synthetic") and args.out.resolve() != (experiment("F6-1") / "power.json").resolve():
        raise ValueError("incorrect power output path")
    results = dict(design_sha=sha(spec), config=p, h1=joint_power(spec, args.sims, args.seed),
                   alternative=simulate(spec, "alternative", args.sims, args.seed),
                   nulls=fwer(spec, lambda x: print(x["scenario"], x["family_error"], flush=True)),
                   hierarchy=hierarchy_trials(spec, p["port_rho"], args.sims, args.seed, effect=.10))
    publication(args.out, canonical(results))
    if any(v["family_error"]["lower_one_sided"] > spec["simultaneous"]["family_alpha"]
           for v in results["nulls"].values()):
        raise RuntimeError("excess family error")


if __name__ == "__main__":
    main()
