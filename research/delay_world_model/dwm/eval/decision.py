"""The fixed sequence and Holm family use exactly the same code on games and simulations."""
import math
import numpy as np


def verdict(interval, equivalence, *, insufficient=False):
    if interval is None:
        return dict(verdict="no evaluable", direction=None, information="estrato ausente")
    lo, hi = interval
    direction = "positiva" if lo > 0 else "negativa" if hi < 0 else "indeterminada"
    if insufficient or lo == hi:
        return dict(verdict="inconcluso", direction=direction, information="información insuficiente")
    if equivalence is not None and -equivalence <= lo <= hi <= equivalence:
        label = "equivalencia"
    elif lo > 0:
        label = "superioridad"
    elif hi < 0:
        label = "inferioridad"
    else:
        label = "inconcluso"
    return dict(verdict=label, direction=direction, information="estimable")


def check_alpha(plan):
    family = plan["simultaneous"]
    a, b = family["fixed_alpha"], family["holm_alpha"]
    if min(a, b) <= 0 or not math.isclose(a + b, family["family_alpha"], abs_tol=1e-14):
        raise ValueError("unbalanced family budget")
    if len(set(family["holm"])) != len(family["holm"]):
        raise ValueError("repeated hypothesis")


def family(plan, stats):
    """Inputs contain scalar or vector estimates, one-sided p-values and lower limits."""
    check_alpha(plan)
    f = plan["simultaneous"]
    specs = {c["id"]: c for c in plan["contrasts"]}
    active = np.array(True)
    passed, reached, adjusted = {}, {}, {}
    for h in f["sequence"]:
        members = [k for k in specs if k == h or k.startswith(h + "_")]
        if not members:
            raise ValueError("missing sequence member " + h)
        reached[h] = active
        for key in members:
            s = stats[key]
            p = 1 if s["p"] is None else np.asarray(s["p"])
            test = p <= f["fixed_alpha"]
            if s["lo"] is None:
                test = False
            else:
                test = test & (np.asarray(s["lo"]) > specs[key].get("null", 0))
                if "relevance" in specs[key]:
                    test = test & (np.asarray(s["estimate"]) >= specs[key]["relevance"])
            active = active & test
        passed[h] = active
    names = f["holm"]
    if all(key in stats for key in names):
        values = np.stack(np.broadcast_arrays(*[
            1. if stats[k]["p"] is None else stats[k]["p"] for k in names]), axis=-1)
        order = np.argsort(values, axis=-1, kind="stable")
        ranked = np.take_along_axis(values, order, axis=-1)
        factors = np.arange(len(names), 0, -1)
        corrected = np.minimum(1., np.maximum.accumulate(ranked * factors, axis=-1))
        restored = np.take_along_axis(corrected, np.argsort(order, axis=-1), axis=-1)
        for i, key in enumerate(names):
            adjusted[key] = restored[..., i]
            passed[key] = adjusted[key] <= f["holm_alpha"]
            reached[key] = True
    return passed, reached, adjusted


def adjudicate(plan, contrasts):
    stats = {k: dict(estimate=s["estimate"], p=s["p"], lo=s["ci95"][0] if s["ci95"] else None)
             for k, s in contrasts.items()}
    passed, reached, adj = family(plan, stats)
    findings = {h: dict(status=("descriptivo" if not reached[h] else
                           "superada" if value else "inconclusa"), rejected=bool(value),
                        p_holm=float(adj[h]) if h in adj else None)
                for h, value in passed.items()}
    for h in plan["simultaneous"]["holm"]:
        findings.setdefault(h, dict(status="pendiente de F6-2", rejected=None))
    for h in ("H2b", "H2z_sup"):
        findings.setdefault(h, dict(status="no evaluado", rejected=None))

    def below(key, thesis):
        s = contrasts[key]
        return (s["ci95"] is not None and s["estimate"] != 0 and s["information"] == "estimable"
                and s["ci95"][1] < plan["refutation"][thesis])

    latent = bool(passed.get("H2") or passed.get("H2z_sup"))
    def classify(positive, negative):
        return "apoyada" if positive else "refutada" if negative else "inconclusa"
    theses = {
        "T1": classify(passed["H1"], below("H1_score", "T1")),
        "T2": classify(latent, "H2" in passed and below("H2", "T2") and below("H2z", "T2")),
        "T3": classify(passed["H3"] and passed["H4"] and passed["H5"], below("H3", "T3")),
    }
    if "H2" not in passed:
        theses["T2"] = "pendiente de F6-2"
    elif passed["H2"] and contrasts["H2"]["verdict"] == "equivalencia":
        theses["T2_note"] = "aporta de forma detectable, por debajo del umbral de relevancia"
    if passed.get("H2z") and not passed.get("H2z_sup"):
        theses["H2z_note"] = "sustitución dentro del margen admitido"
    if not passed.get("H2b"):
        theses["specificity"] = "atribución al objetivo JEPA sin demostrar"
    return findings, theses
