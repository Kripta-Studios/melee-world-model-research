"""Generate immutable contracts for the estimators, before any game is run."""
import argparse
import json

from dwm.farm.campaign import load_contract
from dwm.farm.design import COLLECTION, RESERVED
from dwm.farm.sites import TECHNICAL
from dwm.farm.integrity import experiment, sealed, verified_bundle, strict_json
from dwm.registry.records import canonical, publication, sha, utc, file_sha

CONFIRMATORY = {"F6-1", "F6-2", "F6-C", "F6-R"}


def select(arm, d=None, **controls):
    if d is not None:
        controls["design_D"] = d
        if d == 0 and arm == "A" and controls.get("own", 1) == 1:
            arm = "A0"
    return dict(arm=arm, **controls)


def contrasts(exp, decisions):
    out = []
    def add(name, left, right, *, metric="score", scope="all", level=.95, **kw):
        if isinstance(left, str):
            left = select(left)
        if isinstance(right, str):
            right = select(right)
        out.append(dict(id=name, left=left, right=right, metric=metric, scope=scope, level=level, **kw))
    w, c = decisions.get("W*"), decisions.get("C*")
    if exp == "F0a":
        for d in (1, 2):
            add(f"D{d}-D0_own1", select("A", d, own=1), select("A", 0, own=1), cross_delay=True)
        for d in (0, 1, 2):
            add(f"own1-own0_D{d}", select("A", d, own=1), select("A", d, own=0))
        add("D1-D0_own0", select("A", 1, own=0), select("A", 0, own=0), cross_delay=True, descriptive=True)
    elif exp == "F0b":
        for d in (0, 1, 2):
            add(f"N2-control_D{d}", select("N2", d), select("A", d, own=1, exp_id="F0a"))
    elif exp == "F0c":
        add("D0-D12", select("A", 0), select("A", 12), cross_delay=True, alternative="greater", alpha=.05)
    elif exp == "F3a":
        for d in (2, 12):
            for left, right in (("A0", "A"), ("E-matched", "A"), ("E-matched", "A0"),
                                ("Ea", "E-matched"), ("Xp", "A"), ("Xz", "A"), ("Xp", "Xz")):
                add(f"{left}-{right}_D{d}", select(left, d), select(right, d))
    elif exp == "F3a-amp":
        add("Xp-A_D12", "Xp", "A")
    elif exp == "F3a-q":
        add("Xq-Xp", "Xq", "Xp")
    elif exp == "F4a":
        for rival in ("arena", "base"):
            for arm in ("A", "C0"):
                add(f"CD2-{arm}_{rival}", select("CD2", rival_id=rival), select(arm, rival_id=rival))
    elif exp.startswith("F3b"):
        wc = decisions["W-cand"]
        if exp == "F3b":
            for arm in ("S", "L0", wc, "CQ-full"):
                add(f"{arm}-A", arm, "A", level=.90)
            for d in (2, 12):
                add(f"CD{d}-A", select(f"CD{d}", d), select("A", d), level=.90)
        if exp == "F3b-alt":
            alt = "H" if wc == "L2-Z" else "L2-Z"
            add("alternative-candidate", alt, wc, level=.90)
        else:
            add("candidate-CQ-full", wc, "CQ-full", level=.90)
    elif exp == "F4b":
        for arm in ("CM", "CQ-pad"):
            add(f"CQ-full-{arm}", "CQ-full", arm)
    elif exp == "F4c":
        for arm in ("CDAG", "CQ-full-DAG"):
            for control in ("CM", "CQ-pad", "CQ-full"):
                add(f"{arm}-{control}", arm, control)
    elif exp == "F4d":
        add("P-Wstar", "P", w)
        add("P-CQ-full-DAG", "P", "CQ-full-DAG")
    elif exp == "F4e":
        for idx in (1, 2):
            add(f"swap_{idx}", select("P", world_seed=idx), select("P", world_seed=0))
    elif exp == "F4f-eval":
        add("R-fix-R-orig", "R-fix", "R-orig")
    elif exp == "F5-1":
        for arm in (w, "S"):
            for d in (3, 8, 18):
                add(f"{arm}-{c}_D{d}", select(arm, d), select(c, d))
    elif exp == "F5-2":
        for arm in (w, "S"):
            add(f"{arm}-{c}", arm, c, hierarchical=True)
    elif exp in {"F5-3", "F6-C"}:
        for d in range(19):
            for other in (c, "A"):
                add(f"{w}-{other}_D{d}", select(w, d), select(other, d))
    elif exp == "F5-N2":
        add("N2-sample", select(w, selector="neutral2"), select(w, selector="sample"))
    elif exp == "F6-1":
        add("H1_score", w, "A", scope="first", relevance=.10)
        add("H1_margin", w, "A", metric="stock_margin", scope="first", relevance=.5)
        add("H3", w, c, scope="first", relevance=.10)
        if decisions["C_info"] != c:
            add("H3_info", w, decisions["C_info"], scope="first", relevance=.10)
        add("H4", select(w, 18), select(c, 18))
        for rival in RESERVED:
            add("H5_" + rival, select(w, rival_id=rival), select(c, rival_id=rival), scope="first")
        add("H2", "H", "S", scope="first")
        add("H2z", "L2-Z", "S", scope="first", null=-.05)
        if decisions.get("H2z_sup"):
            add("H2z_sup", "L2-Z", "S", scope="first")
    elif exp == "F6-2":
        add("H2b", select("H", design_D=[12, 18]), "H-RND", scope="first")
    elif exp == "F6-R":
        add("recipe", w, c, hierarchical=True)
    elif exp not in (*COLLECTION, *TECHNICAL, "F5-Y"):
        raise ValueError(f"no preregistration template {exp}")
    return out


def specification(contract, parents):
    exp, decisions = contract["exp_id"], contract["decisions"]
    rows = sum(c["games"] for c in contract["cells"].values())
    representation = ["H2", "H2z"] + [h for h in ("H2z_sup", "H2b") if decisions.get(h)]
    spec = dict(schema="dwm-prereg/1", exp_id=exp, pair_group=contract["pair_group"],
                campaign_seed=contract["campaign_seed"], code_rev=contract["code_rev"],
                contract_sha=sha(contract), games=rows, arms=contract["arms"], decisions=decisions,
                analysis_inputs={**parents, exp: sha(contract)}, contrasts=contrasts(exp, decisions),
                estimator="paired, equal weights for delay x rival x stage, paired ports first",
                resampling=dict(method="Rao-Wu", draws=10000, seed=1, unit="seed",
                                interval="percentile", pvalue="one-sided centered bootstrap with plus-one correction"),
                simultaneous=dict(family_alpha=.05, fixed_alpha=.025, holm_alpha=.025,
                                  sequence=["H1", "H3", "H4", "H5"], holm=representation),
                nominal_level=.95, equivalence=.05, recovery_denominator_lower=.10, saturation=[.10, .90],
                refutation=dict(T1=.10, T2=.05, T3=.05), d50_threshold=.5,
                hierarchy="Rao-Wu bootstrap-t and paired Student t over training seeds",
                failure_limits=dict(game_fraction=.02, frame_fraction=.001), keep_fallback=True,
                no_peeking=True, requires_decision=exp in CONFIRMATORY)
    if exp in {"F6-1", "F6-2"}:
        spec["first_blocks"] = sorted({c["block"] for c in contract["cells"].values()
                                      if c["arm"] in {"A", "H-RND"}})
        if exp == "F6-1":
            spec["power"] = decisions["power"] if "power" in decisions else None
    if exp == "F0a":
        spec["one_frame_drop"] = -.30
    if exp == "F0c":
        spec["useful_range"] = [.15, .85]
    if exp == "F3a":
        spec["extension"] = "Xp-A <= 0 at both D2 and D12, two new D12 blocks"
    if exp == "F3b":
        spec["extension"] = "90% CI includes zero and abs(candidate-CQ-full) >= 0.05"
    return spec


def render(p):
    rows = [f'# Prerregistro de {p["exp_id"]}', "", f'Contrato SHA-256 `{p["contract_sha"]}`.',
            f'Se programan {p["games"]} partidas. Grupo {p["pair_group"]}, semilla {p["campaign_seed"]}.',
            "Los detalles de celdas, demoras, rivales, orientaciones y versiones constan en contract.json.",
            "", "## Análisis",
            "", "Las partidas con fallo y respuesta causal se conservan. Se informa la fiabilidad por separado.",
            "Se promedian primero las orientaciones y se ponderan por igual demora, rival y escenario.",
            "Se usan 10.000 réplicas de Rao-Wu con semilla 1, conservando juntos los bloques emparejados.",
            "Los intervalos nominales y las decisiones corregidas se informan por separado.",
            "Se prohíbe decidir por resultados parciales.", "", "## Contrastes", ""]
    if not p["contrasts"]:
        rows.append("Uso técnico, recogida o panel descriptivo. Sin contrastes de hipótesis.")
    for c in p["contrasts"]:
        left, right = (canonical(c[side]).decode() for side in ("left", "right"))
        rows.append(f'- {c["id"]} · {c["metric"]} · {left} menos {right} · {c["scope"]}')
    if p["exp_id"].startswith("F6-"):
        rows.extend(["", "## Confirmación", "",
                     "La secuencia H1 → H3 → H4 → H5 recibe 0,025 unilateral y se detiene al primer incumplimiento.",
                     "La familia de representación recibe 0,025 con Holm. Sus miembros son " +
                     ", ".join(p["simultaneous"]["holm"]) + ". H2z evalúa no inferioridad a −5 pp.",
                     "Las réplicas de receta se interpretan únicamente en el dominio de semillas estudiado."])
    rows += ["", "## Especificación completa", "", "```json", json.dumps(p, sort_keys=True, indent=2,
             ensure_ascii=False, allow_nan=False), "```", ""]
    return "\n".join(rows).encode()


def expected(exp):
    contract = load_contract(exp)
    previous = {"F0b": ("F0a",), "F3b-alt": ("F3b",), "F4c": ("F4b",), "F4d": ("F4c",), "F6-2": ("F6-1",)}
    parents = {}
    for parent in previous.get(exp, ()):
        earlier = load_contract(parent)
        if any(earlier[k] != contract[k] for k in ("pair_group", "campaign_seed")):
            raise ValueError("unmatched control group")
        parents[parent] = sha(earlier)
    return specification(contract, parents)


def build(exp):
    spec = expected(exp)
    sealed(experiment(exp), "PREREG.sha256", {"prereg.json": canonical(spec), "PREREG.md": render(spec)})
    print(exp, "preregistered", sha(spec))


def verify(exp, *, decision=True):
    path = experiment(exp)
    raw = verified_bundle(path, "PREREG.sha256", ("prereg.json", "PREREG.md"))
    spec = strict_json(raw["prereg.json"])
    if spec != expected(exp) or render(spec) != raw["PREREG.md"]:
        raise ValueError("preregistration changed")
    if decision and spec["requires_decision"]:
        validation = strict_json((path / "DECISION.json").read_text())
        if (validation["prereg_sha"] != file_sha(path / "PREREG.sha256")
                or validation["authority"] not in ("principal_investigator", "delegated_council")
                or not validation["note"].strip()):
            raise ValueError("missing or mismatched authorization")
    return spec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["build", "verify", "record-decision"])
    parser.add_argument("--exp", required=True)
    parser.add_argument("--note")
    args = parser.parse_args()
    if args.command == "build":
        build(args.exp)
    elif args.command == "verify":
        verify(args.exp)
    else:
        verify(args.exp, decision=False)
        if not (args.note or "").strip():
            raise ValueError("decision rationale required")
        root = experiment(args.exp)
        publication(root / "DECISION.json", canonical(dict(authority="delegated_council",
            prereg_sha=file_sha(root / "PREREG.sha256"), utc=utc(), note=args.note)))


if __name__ == "__main__":
    main()
