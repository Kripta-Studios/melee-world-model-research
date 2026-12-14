"""R3 §10. All campaigns here are generated from fixtures in memory."""
import ast
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import numpy as np
import pytest
from scipy import stats

from dwm.eval import estimator, prereg, power_sim as power
from dwm.eval.decision import verdict, adjudicate, family
from dwm.eval.resampling import counts, replicate, weight_matrix
from dwm.farm.normalize import normalize, complete_rows
from dwm.registry.records import sha


def generated(contract, fake, select=lambda c: True):
    result = []
    for key, cell in contract["cells"].items():
        if select(cell):
            manifest = dict(cell_id=key, cell=cell, jobs=2, attempt_id=1)
            for raw in fake.rows(cell):
                result.append(normalize(raw, manifest))
    return result


def compare(r, test, spec, contract=None):
    return estimator.estimate(r, test, spec, contract["cells"] if contract else None)


def test_score_with_draws_and_orientation(make_contract, fake_results):
    c = make_contract("F6-1")
    spec = prereg.specification(c, {})
    key, cell = next((k, v) for k, v in c["cells"].items() if v["orientation"] == "BA")
    meta = dict(cell_id=key, cell=cell, jobs=2, attempt_id=1)
    raw = list(fake_results.rows(cell))
    raw[0].update(telemetry=dict(a={"hits": 3}, b={"hits": 9}, sd_count_a=1, sd_count_b=0),
                  pct_a=33., pct_b=17.)
    norm = [normalize(r, meta) for r in raw]
    row = norm[0]
    assert row["orientation"] == "BA" and row["a_port"] == 1 and row["bot_port"] == 2
    assert row["schema"] == "dwm-row/1" and row["score"] == 1 and row["stock_margin"] == 1
    assert (row["a"], row["b"]) == (cell["b"], cell["a"])
    assert (row["a_sha"], row["b_sha"]) == (cell["ckpt_sha"], cell["rival_sha"])
    assert (row["pct_bot"], row["pct_rival"]) == (17., 33.)
    assert row["telemetry"] == dict(a={"hits": 9}, b={"hits": 3}, sd_count_b=1, sd_count_a=0)
    assert raw[0]["telemetry"]["a"]["hits"] == 3
    table = estimator.cell_stats(norm, spec)
    assert (table["wins"], table["draws"], table["losses"]) == (16, 16, 16)
    assert table["score"] == (table["wins"]+.5*table["draws"])/48
    np.testing.assert_allclose(table["wilson_win"], stats.binomtest(16, 48).proportion_ci(method="wilson"))
    assert table["score_ci"][0] < .5 < table["score_ci"][1]
    assert table["score_timeout"] == table["score"]


def test_pairing_by_key_not_order(make_contract, fake_results):
    c = make_contract("F3a")
    spec = prereg.specification(c, {})
    r = generated(c, fake_results)
    complete_rows(r, c)
    test = next(x for x in spec["contrasts"] if x["id"] == "A0-A_D12")
    for row in r:
        if row["arm"] == "A0":
            assert row["delay_D"] == 0
            row["score"] = float(row["design_D"] == 12)
        assert row["pair_id"] == f'{row["pair_group"]}:{row["block"]}:{row["seed"]}'
    baseline = compare(r, test, spec, c)
    assert baseline["estimate"] == .5 and baseline["n_units"] == 48 and baseline["strata"] == 12
    random.Random(1).shuffle(r)
    assert baseline == compare(r, test, spec, c)
    index = next(i for i, x in enumerate(r) if x["arm"] == "A0" and x["design_D"] == 12)
    for k, bad in (("stage", "bad"), ("bot_port", 0), ("rival_id", "gm"), ("campaign_seed", 3)):
        z = r.copy()
        z[index] = dict(z[index], **{k: bad})
        assert compare(z, test, spec, c)["p"] is None
    r[index]["pair_id"] = "fake"
    with pytest.raises(ValueError, match="pair_id"):
        compare(r, test, spec, c)
    ca, cb = make_contract("F0a"), make_contract("F0b")
    both = generated(ca, fake_results) + generated(cb, fake_results)
    joint = prereg.specification(cb, {"F0a": sha(ca)})
    assert all(compare(both, t, joint)["n_units"] == 48 for t in joint["contrasts"])


def test_rao_wu_unbiased(make_contract, fake_results):
    from dwm.eval import e3
    folder = Path(os.environ["G"]) / "w/pilot/e3"
    subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q",
                    "tests/test_schema_analysis.py", "-k", "rao_wu_variance_is_unbiased"],
                   cwd=folder, check=True)
    s = make_contract("F0a")
    r = generated(s, fake_results, lambda c: c["arm"] == "A0")
    assert len({e3.convert(v)["pair_id"] for v in r}) == 48
    # The common fixture repeats every three games and each port x stage every
    # twelve. Assert that exact degenerate case before varying all four repeats.
    constant = e3.group(r, "stock_margin")
    assert all(np.var(y/n) == 0 for y,n in constant.strata.values())
    for row in r:
        margin = (-2, -1, 1, 2)[(row["seed"]-row["block"])//12]
        row.update(stocks_bot=2+margin, stocks_rival=2, score=float(margin>0), stock_margin=margin)
    group = e3.group(r, "stock_margin")
    assert len(group.strata) == 12 and group.n == 48
    theory = np.mean([np.var(y/n, ddof=1)/len(n) for y, n in group.strata.values()])/12
    assert theory > 0
    rng = np.random.default_rng(5)
    rw = np.mean(list(group.replicates(20000, rng).values()), axis=0).var()
    nv = np.mean(list(group.replicates(20000, rng, "naive").values()), axis=0).var()
    assert abs(rw/theory - 1) <= .06 and abs(nv/theory - .75) <= .06
    # Compare every vectorized Rao-Wu replicate with explicit repeated seeds.
    spec = prereg.specification(s, {})
    pools = [tuple(x["seed"] for x in r if (x["stage"], x["bot_port"]) == key)
             for key in sorted({(x["stage"], x["bot_port"]) for x in r})]
    w, denominator = weight_matrix(pools, spec)
    assert np.all(w.reshape(10000, 12, 4).sum(axis=-1) == 3)
    y = np.array([next(x["stock_margin"] for x in r if x["seed"] == seed)
                  for p in pools for seed in p])
    v = replicate((w, denominator), y)
    slow = np.array([np.repeat(y, row.astype(int)).mean() for row in w])
    np.testing.assert_array_equal(v, slow)
    assert abs(v.var()/theory - 1) <= .06
    c = make_contract("F6-1")
    p = generated(c, fake_results, lambda x: x["arm"] == "A" and x["block"] == 40000)
    assert len({v["pair_id"] for v in p}) == 48
    paired = e3.group(p, "score")
    assert all(len(n) == 8 and np.all(n == 2) for _, n in paired.strata.values())


def record(name, result):
    """Keep independently checkable numerical outputs on the DWM test tree."""
    folder = Path(__file__).parent.parent / ".pytest_cache" / "statistics"
    folder.mkdir(exist_ok=True, parents=True)
    (folder / (name+".json")).write_text(json.dumps(result, indent=2, allow_nan=False))


def test_paired_bootstrap_coverage():
    spec = power.read_design()
    trials = [power.hierarchy_trials(spec, rho, 2000, 1) for rho in (.4, -.4)]
    record("coverage", trials)
    for t, sign in zip(trials, (1, -1)):
        assert t["ties"] > 0 and t["observed_port_covariance"]*sign > 0
        assert t["training_seeds"] == 7 and t["sims"] == 2000
        assert .93 <= t["coverage"] <= .97, t
        assert .93 <= t["t_coverage"] <= .97, t


def test_joint_power_coprimary():
    spec = power.read_design(os.environ.get("DWM_PREREG"))
    cfg = spec["power"]
    if spec.get("synthetic"):
        assert abs(power.reference_probability(spec) - cfg["joint_h1"]) < 1e-12
    rate = power.joint_power(spec, cfg["reference_sims"], cfg["reference_seed"])
    record("joint", dict(observed=rate, preregistered=cfg["joint_h1"], n=cfg["reference_sims"]))
    assert abs(rate-cfg["joint_h1"]) <= .02


def test_confirmatory_floor_cells_are_retained(make_contract, fake_results):
    c = make_contract("F6-1")
    spec = prereg.specification(c, {})
    rows = generated(c, fake_results, lambda x: x["arm"] in {"A", "H", "CM"})
    # One of the six equal-weight cells has a floor in the control. It contributes
    # a full sixth to the contrast. Extra blocks must only enter H4.
    for row in rows:
        if row["arm"] == "A" and row["block"] == 40000:
            row["score"] = 0.
        if row["arm"] == "H" and row["block"] not in spec["first_blocks"]:
            row["score"] = 1.
    test = {v["id"]: v for v in spec["contrasts"]}
    control = [r for r in rows if r["arm"] == "A" and r["block"] == 40000 and r["orientation"]=="AB"]
    assert estimator.cell_stats(control, spec)["saturation"]
    result = compare(rows, test["H1_score"], spec, c)
    assert result["estimate"] == pytest.approx(.5/6)
    assert result["strata"] == 36 and result["n_units"] == 288 and result["n_games_per_arm"] == 576
    h4 = compare(rows, test["H4"], spec, c)
    assert h4["estimate"] == pytest.approx(1/3) and h4["n_games_per_arm"] == 576
    assert compare(rows, test["H5_ditto_v4"], spec, c)["n_games_per_arm"] == 288


def test_per_game_and_per_trajectory_estimates():
    digests = ["a"*63+"1", "a"*63+"2"]
    games = [dict(traj_hash=digests[int(i==3)], status="ok", exec_mode="dolphin-fast", score=float(i<3))
             for i in range(4)]
    result = estimator.per_game(games)
    assert result["primary"] == "per_game" and result["per_game"]["score"] == .75
    assert result["per_trajectory"] == dict(estimate=.5, n=2, hashes={digests[0]: 3, digests[1]: 1})
    c = estimator.per_game(games + [dict(status="cut", score=None), dict(status="slow", score=None)])
    assert c["censoring_bounds"] == [.6, .8] and c["slow"] == 1


def test_no_decision_constants_in_code():
    from dwm.eval import analyze
    root = ast.parse(Path(analyze.__file__).read_text())
    assert not [n for n in ast.walk(root) if isinstance(n, ast.Constant) and type(n.value) is float]
    assert not [n for n in ast.walk(root) if isinstance(n, ast.Compare) and any(
        isinstance(c, ast.Constant) and type(c.value) is int for c in n.comparators)]
    spec = power.read_design()
    assert verdict([.01, .03], spec["equivalence"])["verdict"] == "equivalencia"
    assert verdict([.01, .03], .02)["verdict"] == "superioridad"


def test_missing_stratum_never_rejects(make_contract, fake_results):
    c = make_contract("F3a")
    spec = prereg.specification(c, {})
    rows = generated(c, fake_results)
    test = spec["contrasts"][0]
    for removed in (("A",), ("A0",), ("A", "A0")):
        subset = [r for r in rows if not (r["stage"] == "DREAMLAND" and r["arm"] in removed)]
        result = compare(subset, test, spec)
        assert result["p"] is None and result["verdict"] == "no evaluable"
        with pytest.raises(ValueError, match="incomplete"):
            complete_rows(subset, c)


def test_h_sequence_false_positive_rate():
    spec = power.read_design(os.environ.get("DWM_PREREG"))
    f = spec["simultaneous"]
    assert f["sequence"] == ["H1", "H3", "H4", "H5"] and f["fixed_alpha"] == f["holm_alpha"] == .025
    assert f["fixed_alpha"] + f["holm_alpha"] == f["family_alpha"] == .05
    assert next(t["null"] for t in spec["contrasts"] if t["id"] == "H2z") == -.05
    assert set(f["holm"]) == {"H2", "H2z"} | {h for h in ("H2b", "H2z_sup") if spec["decisions"].get(h)}
    results = power.fwer(spec, progress=lambda t: record(t["scenario"], t))
    record("fwer", results)
    assert {"global", "NI_boundary", "saturation", "H4_only_null", "H5_rival_null"} <= set(results)
    assert "H2z" in results["NI_boundary"]["true_nulls"]
    assert "H2z" not in results["global"]["true_nulls"]
    for scenario, h in (("H4_only_null", "H4"), ("H5_rival_null", "H5")):
        assert set(results[scenario]["true_nulls"]).intersection(f["sequence"]) == {h}
        assert results[scenario]["rejections"]["H3"]["rate"] > .5
    for name, result in results.items():
        outcome = result["family_error"]
        assert outcome["simulations"] >= 4000
        assert outcome["lower_one_sided"] <= .05, (name, outcome)


def test_four_verdicts():
    assert verdict([.01, .03], .05) == dict(verdict="equivalencia", direction="positiva", information="estimable")
    assert verdict([-.05, .05], .05)["verdict"] == "equivalencia"
    for ci, label in (([.01, .08], "superioridad"), ([-.07, -.01], "inferioridad"),
                      ([-.03, .061], "inconcluso"), ([0, 0], "inconcluso")):
        assert verdict(ci, .05)["verdict"] == label
    assert verdict([0, 0], .05)["information"] == "información insuficiente"
    spec = power.read_design()
    all_ids = [s["id"] for s, _ in power.design_tests(spec)]
    sample = {k: dict(estimate=0., p=1., ci95=[-.03, .03], **verdict([-.03, .03], .05)) for k in all_ids}
    v, t = adjudicate(spec, sample)
    assert not any(x == "refutada" for x in t.values())
    assert not v["H1"]["rejected"] and v["H3"]["status"] == "descriptivo"
    sample["H2"].update(estimate=.02, p=.0001, ci95=[.01, .03])
    v, t = adjudicate(spec, sample)
    assert v["H2"]["rejected"] and t["T2"] == "apoyada" and "detectable" in t["T2_note"]
    for item in sample.values():
        item.update(estimate=-.08, p=1, ci95=[-.12, -.04], verdict="inferioridad")
    v, t = adjudicate(spec, sample)
    assert all(t[x] == "refutada" for x in ("T1", "T2", "T3"))


def test_fallback_games_kept(make_contract, fake_results):
    c = make_contract("F3a")
    spec = prereg.specification(c, {})
    rows = generated(c, fake_results)
    test = next(x for x in spec["contrasts"] if x["id"] == "Xp-A_D12")
    for row in rows:
        if row["arm"] == "Xp" and row["design_D"] == 12 and row["score"] == 0:
            row.update(wm_fail=1, fallback_frames=2)
    result = compare(rows, test, spec)
    assert result["n_games_per_arm"] == 48 and result["estimate"] == 0.
    gate = estimator.reliability(rows, spec)
    assert not gate["Xp"]["passed"] and gate["Xp"]["game_fraction"] == 16/96
    assert gate["A"]["passed"]


def test_holm_iut_and_no_peeking():
    spec = power.read_design()
    sims = {s["id"]:dict(p=.0001, lo=.015, estimate=.75) for s, _ in power.design_tests(spec)}
    for primary, blocked in [("H1_score","H1"), ("H1_margin","H1"), ("H3_info","H3"),
                             ("H3","H3"), ("H5_imitation_v3","H5"), ("H5_ditto_v4","H5")]:
        stats0 = {**sims, primary:dict(estimate=.9, lo=None, p=None)}
        result, reached, _ = family(spec, stats0)
        assert not result[blocked] and not result["H5"] and result["H2"]
    for key, threshold in (("H1_score", .10), ("H1_margin", .5), ("H3_info", .1)):
        altered = {**sims, key:dict(p=.0001, lo=.02, estimate=threshold-1e-4)}
        assert not family(spec, altered)[0]["H5"]
    # A missing H2b postpones the whole representation decision.
    partial = {k:v for k, v in sims.items() if k != "H2b"}
    assert set(family(spec, partial)[0]) == set(spec["simultaneous"]["sequence"])
    for key, p in zip(spec["simultaneous"]["holm"], [.001, .009, .01, .02]):
        sims[key]["p"] = p
    passed, _, p_adj = family(spec, sims)
    np.testing.assert_allclose(list(p_adj.values()), [.004, .027, .027, .027])
    assert passed["H2"] and not passed["H2z"]


def test_simulation_matches_farm_estimator(make_contract, fake_results):
    spec = power.read_design()
    c = make_contract("F6-1", H2z_sup=True)
    b = make_contract("F6-2", H2z_sup=True)
    rows = generated(c, fake_results) + generated(b, fake_results)
    # Copy the same exact stochastic outcomes to the vectorized simulator and the row analysis.
    score, margin = power.simulate_games(spec, power.populations(spec, "global"), 1, np.random.default_rng(42))
    for row in rows:
        arr = score[row["arm"]]
        idx = row["seed"] - 40000
        row["score"] = float(arr[0, idx])
        if row["arm"] in margin:
            row["stock_margin"] = float(margin[row["arm"]][0, idx])
    simulated = power.simulated_statistics(spec, power.plans(spec), score, margin)
    for test, _ in power.design_tests(spec):
        result = compare(rows, test, spec)
        check = simulated[test["id"]]
        np.testing.assert_allclose([result["estimate"], result["ci95"][0], result["p"]],
                                   [check[k][0] for k in ("estimate","lo","p")], atol=1e-12)


def test_full_synthetic_f0ab_report_and_input_integrity(isolated, fake_results, make_contract):
    from dwm.eval import analyze
    from dwm.farm.integrity import sealed, experiment
    from dwm.registry.records import canonical, publication
    from dwm.registry import report
    paths = []
    for exp in ("F0a", "F0b"):
        contract = make_contract(exp)
        root = experiment(exp)
        sealed(root, "contract.sha256", {"contract.json": canonical(contract)})
        prereg.build(exp)
        rows = generated(contract, fake_results)
        path = root / "rows.jsonl"
        publication(path, b"".join(canonical(r)+b"\n" for r in rows))
        paths.append(path)
        if exp == "F0a":
            from dwm.registry.access import AccessDenied
            from dwm.registry.records import append
            with pytest.raises(AccessDenied, match="T-F0-07"):
                analyze.load(root/"prereg.json", [path])
            # The isolated registry is created under pytest's temporary G.
            assert isolated["DWM_REG"].is_relative_to(isolated["G"])
            append(isolated["DWM_REG"] / "task_log.jsonl",
                   dict(task="T-F0-07", estado="DONE", synthetic=True))
        payload = analyze.load(root/"prereg.json", [path])
        assert payload["games"] == len(rows) and payload["reliability"]
        assert all(c["n_games_per_arm"] == 48 for c in payload["contrasts"].values())
        publication(root / "analysis.json", canonical(payload))
        report.build(exp)
        report.check(exp)
    assert payload == analyze.load(root/"prereg.json", paths, "F0ab")
    assert set(payload["input_sha"]) == {"F0a","F0b"}
    assert "Wilson V/N" in (root/"REPORT.md").read_text()
    with pytest.raises(ValueError):
        analyze.load(root/"prereg.json", paths, "F6")
    paths[0].write_bytes(paths[0].read_bytes().split(b"\n", 1)[1])
    with pytest.raises(ValueError, match="changed"):
        report.analysis("F0b")
    with pytest.raises(ValueError, match="incomplete campaign"):
        analyze.load(root/"prereg.json", [paths[1]])


def test_full_synthetic_h2b_after_f61(make_contract, fake_results):
    from dwm.eval.analyze import evaluate
    from dwm.registry.records import canonical
    a, b = make_contract("F6-1"), make_contract("F6-2")
    first = prereg.specification(a, {})
    second = prereg.specification(b, {"F6-1": sha(a)})
    data = {"F6-1": generated(a, fake_results)}
    one = evaluate(first, {"F6-1": a}, data)
    assert one["games"] == 4224 and "recovery" not in one["diagnostics"]
    assert one["theses"]["T2"] == "pendiente de F6-2"
    assert one["verdicts"]["H2"]["rejected"] is None
    data["F6-2"] = generated(b, fake_results)
    both = evaluate(second, {"F6-1":a, "F6-2":b}, data, first)
    assert both["holm_joint"] and both["games"] == 384
    assert both["contrasts"]["H2b"]["n_games_per_arm"] == 384
    assert both["previous_contrasts"] == one["contrasts"]
    assert both["theses"]["T2"] == "inconclusa"
    assert canonical(both) and canonical(one)
    data["F6-2"].pop()
    with pytest.raises(ValueError, match="incomplete campaign"):
        evaluate(second, {"F6-1":a, "F6-2":b}, data, first)


def test_curves_and_denominator_rule(make_contract, fake_results):
    from dwm.eval.analyze import evaluate
    from dwm.eval.diagnostics import recovery
    spec = power.read_design()
    c = make_contract("F5-3")
    design = prereg.specification(c, {})
    rows = generated(c, fake_results)
    for r in rows:
        if r["arm"] == "H" and r["design_D"] == 2:
            r.update(stocks_bot=0, stocks_rival=1, score=0., stock_margin=-1)
    report = evaluate(design, {"F5-3":c}, {"F5-3":rows})
    curves = report["diagnostics"]["curves"]
    assert curves["H"]["D50"]["estimate"] == 18 and curves["H"]["D50_sostenida"]["estimate"] == 1
    assert curves["H"]["AUC_1_18"]["estimate"] == pytest.approx(.5*17/18)
    assert all(v["ratio"] is None for v in curves["recovery"].values())
    gain = dict(_draws=np.linspace(.09,.11,10000), estimate=.1)
    den = dict(_draws=np.full(10000,.2), estimate=.2)
    result = recovery(gain, den, design)
    assert result["ratio"] == .5 and .44 < result["ci"][0] < .5 < result["ci"][1] < .56

