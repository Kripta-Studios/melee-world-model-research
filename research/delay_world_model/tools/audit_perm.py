"""Independent check of M-PERM-obs point ranks and paired skill identities."""
import os
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from dwm.registry import access
from dwm.registry.records import sha
from dwm.train.matrix_source import sealed

LAGS = ("1", "2", "4", "8", "16")
D = {"action", "jumps_left", "facing"}


def audit(path):
    if not access.done("T-F1-04"):
        raise ValueError("unapproved study")
    for split in ("train", "rpar_train", "val_a"):
        access.require(split, phase="F1")
    d = sealed(path)
    p = sealed(path.parent/"probes.json")
    assert d["runs_sha256"] == p["runs_sha256"] and d["probes_sha256"] == sha(p)
    assert d["train"] == p["train"] and d["validation"] == p["validation"]
    assert d["selection"] is None and d["causal_claim"] is False
    assert tuple(map(str, d["lags"])) == LAGS and len(d["views"]) == 8
    groups = d["families"]
    orders = dict(families=list(groups), scalars=p["fields"], discrete=sorted(D), continuous=sorted(set(groups)-D))
    assert tuple(map(len, orders.values())) == (9, 14, 3, 6)

    def coordinates(x):
        return {name: v["value"] for name, v in x.items()}

    def aggregate(fields):
        return {g: np.mean([fields[k] for k in ks]) for g, ks in groups.items()}

    def check_fields(row, expect):
        measured = coordinates(row["fields"])
        for name in expect:
            assert abs(measured[name]-expect[name]) < 5e-12
        for g, value in aggregate(expect).items():
            assert abs(row["families"][g]["value"]-value) < 5e-12
        return measured

    def ranks(fields):
        fam = aggregate(fields)
        vectors = {}
        for tag, order in orders.items():
            source = fields if tag == "scalars" else fam
            r = rankdata([source[k] for k in order], method="average")
            r -= r.mean()
            vectors[tag] = r/np.linalg.norm(r) if np.any(r) else None
        return vectors

    def check_ci(value):
        assert value["valid"] + value["undefined"] == 10000
        if value["value"] is None:
            assert value["ci95"] is None
            return
        lo, hi = value["ci95"]
        assert -1.00000001 <= lo <= hi <= 1.00000001

    train = {}
    for lag in LAGS:
        entry = d["persistence"][lag]
        assert entry["pairs"] == 2*(4916363-512*int(lag))
        vals = check_fields(entry, coordinates(entry["fields"]))
        for key in D:
            assert abs(vals[key]+entry["normalized_conditional_entropy"][key]["value"]-1) < 1e-14
        train[lag] = ranks(vals)
    verified = 0
    out = ["view\tmodel\tgroup\tlag\trho\tlow95\thigh95\tvalid\tundefined\tevidence"]

    def verify(view, name, row, expected):
        nonlocal verified
        vecs = ranks(check_fields(row, expected))
        for group, r in vecs.items():
            for lag in LAGS:
                score = row["spearman"][group][lag]
                check_ci(score)
                if r is None:
                    assert score["value"] is None and score["undefined"] == 10000
                    lo, hi, signal = None, None, "undefined"
                else:
                    assert abs(np.dot(r, train[lag][group])-score["value"]) < 1e-12
                    lo, hi = score["ci95"]
                    signal = "negative" if hi < 0 else ("positive" if lo > 0 else "unresolved")
                verified += 1
                out.append("\t".join(map(str, (view, name, group, lag, score["value"], lo, hi,
                                                   score["valid"], score["undefined"], signal))))

    for view, block in d["views"].items():
        def measured(name, field):
            key = f"{name}/{view}/{field}"
            return (p["seed_means"][key] if name.endswith("_avg") else
                    p["table"][key]["scores"])["skill"]["value"]
        assert set(block["models"]) == set(p["models"]) | {"inv_avg", "noinv_avg", "invperm_avg"}
        for name, rec in block["models"].items():
            control = rec["control"]
            assert control == p["controls"][name.replace("_avg", "_s0")]
            expected = {f: measured(control, f)-measured(name, f) for f in p["fields"]}
            verify(view, name, rec["random_minus_model"], expected)
        expected = {f: measured("inv_s0", f)-measured("inv_k4_s0", f) for f in p["fields"]}
        verify(view, "gap_k4_minus_k1", block["gap_k4_minus_k1"], expected)
    assert verified == 8*22*4*5
    print("verified", sha(d), verified, "paired point associations and bootstrap status counts")
    from dwm.eval.probes import publish_once
    publish_once(path.with_name("PERM_OBS.tsv"), ("\n".join(out)+"\n").encode())
    for lag in LAGS:
        print(lag, " ".join(f"{n}={r['value']:.3f}" for n, r in d["persistence"][lag]["families"].items()))
    for v, block in d["views"].items():
        for key in ("l0_s1", "inv_avg", "noinv_avg", "invperm_avg", "inv_s0", "inv_k4_s0", "gap_k4_minus_k1"):
            r = block[key] if key=="gap_k4_minus_k1" else block["models"][key]["random_minus_model"]
            g = r["spearman"]["families"]
            print(v, key, *(f"{g[j]['value']:.2f}[{g[j]['ci95'][0]:.2f},{g[j]['ci95'][1]:.2f}]" for j in LAGS))


if __name__ == "__main__":
    audit(Path(os.environ["DWM_EXP"])/"F1/perm_obs.json")
