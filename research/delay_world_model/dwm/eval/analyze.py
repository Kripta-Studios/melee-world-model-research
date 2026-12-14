"""Reproduce the registered estimands on complete, authenticated rows."""
import argparse
from collections import defaultdict
from pathlib import Path

from dwm.eval import estimator, prereg
from dwm.eval.decision import adjudicate
from dwm.eval.diagnostics import diagnostics
from dwm.farm import campaign
from dwm.farm.integrity import experiment, strict_json
from dwm.farm.normalize import complete_rows
from dwm.farm.technical import TECHNICAL, evidence as _technical_evidence
from dwm.registry import access
from dwm.registry.records import sha, file_sha, canonical, publication


def technical_summaries(exp):
    """Verified raw summaries indexed by cell ID, independent of profile.json."""
    if exp not in TECHNICAL:
        raise ValueError("not a technical F0 campaign")
    access.check_phase(exp)
    spec, contract = prereg.verify(exp), campaign.load_contract(exp)
    campaign.check_resources(contract, record=False)
    rows = experiment(exp) / "rows.jsonl"
    if rows.is_symlink() or not rows.is_file():
        raise ValueError("missing technical rows")
    return _technical_evidence(exp, spec, contract, file_sha(rows))[0]


def _technical_analysis(exp, spec, contract, rows_sha):
    summaries, archive = _technical_evidence(exp, spec, contract, rows_sha)
    table = []
    for key, summary in summaries.items():
        cell = contract["cells"][key]
        table.append(dict(cell_id=key, arm=cell["arm"], rival_id=cell["rival_id"],
                          design_D=cell["design_D"], rival_delay=cell["rival_delay"],
                          n=summary["games"], physical_frames=summary["frames"], wall_s=summary["wall_s"],
                          load_s=summary["load_s"], batch_fps=summary["frames"] / summary["wall_s"],
                          summary_sha256=sha(summary)))
    return dict(exp_id=exp, contract_sha=sha(contract), prereg_sha=sha(spec), games=spec["games"],
                pair_group=spec["pair_group"], cells=table, contrasts={}, archive_sha=archive,
                rows_sha=rows_sha, input_sha={exp: rows_sha})


def evaluate(spec, contracts, datasets, parent_spec=None):
    if set(contracts) != set(spec["analysis_inputs"]) or set(datasets) != set(contracts):
        raise ValueError("unexpected analysis inputs")
    all_cells, rows = {}, []
    for exp, contract in sorted(contracts.items()):
        if sha(contract) != spec["analysis_inputs"][exp] or contract["pair_group"] != spec["pair_group"]:
            raise ValueError("unregistered joint analysis")
        if contract["campaign_seed"] != spec["campaign_seed"]:
            raise ValueError("campaign seed differs")
        rows.extend(complete_rows(datasets[exp], contract))
        all_cells.update(contract["cells"])
    target = spec["exp_id"]
    own = datasets[target]
    per_cell = defaultdict(list)
    for r in own:
        per_cell[r["cell_id"]].append(r)
    table = [estimator.cell_stats(per_cell[k], spec) for k in sorted(per_cell)]
    tests = spec["contrasts"]
    contrasts = {t["id"]: estimator.estimate(rows, t, spec, all_cells, include_draws=True) for t in tests}
    payload = dict(exp_id=target, contract_sha=spec["contract_sha"], prereg_sha=sha(spec), games=len(own),
                   pair_group=spec["pair_group"], cells=table, reliability=estimator.reliability(own, spec),
                   diagnostics=diagnostics(own, spec, table, contrasts), deviations=[],
                   not_shown=["No se ha medido el rango oficial fuera de este protocolo."],
                   contrasts={k: {f:v for f,v in s.items() if not f.startswith("_")} for k,s in contrasts.items()})
    if target == "F6-1":
        v, t = adjudicate(spec, payload["contrasts"])
        payload.update(verdicts=v, theses=t, holm_joint=False)
    if target == "F6-2":
        if not parent_spec or not parent_spec["decisions"]["H2b"]:
            raise ValueError("H2b was not registered before F6-1")
        if parent_spec["simultaneous"] != spec["simultaneous"]:
            raise ValueError("inconsistent family")
        prior = {test["id"]: estimator.estimate(rows, test, parent_spec, all_cells)
                 for test in parent_spec["contrasts"]}
        v, t = adjudicate(parent_spec, {**prior, **payload["contrasts"]})
        payload.update(verdicts=v, theses=t, holm_joint=True, parent_prereg_sha=sha(parent_spec),
                       previous_contrasts=prior)
    return payload


def load(prereg_path, paths, group=None):
    exp = prereg_path.parent.name
    if prereg_path.is_symlink() or prereg_path.resolve() != (experiment(exp) / "prereg.json").resolve():
        raise ValueError("invalid preregistration path")
    access.check_phase(exp)
    spec = prereg.verify(exp)
    allowed = {e: experiment(e) / "rows.jsonl" for e in spec["analysis_inputs"]}
    requested = {p.resolve() for p in paths}
    if (len(requested) != len(paths) or any(p.is_symlink() for p in paths) or
            group is not None and group != spec["pair_group"] or
            requested not in ({allowed[exp].resolve()}, {p.resolve() for p in allowed.values()})):
        raise ValueError("rows must match registered inputs")
    contracts, data, hashes = {}, {}, {}
    for e in allowed:
        access.check_phase(e)
        contract = campaign.load_contract(e)
        prereg.verify(e)
        campaign.check_resources(contract, record=True)
        contracts[e] = contract
    for e, path in allowed.items():
        if path.is_symlink() or not path.is_file():
            raise ValueError("missing row file")
        hashes[e] = file_sha(path)
        with path.open(encoding="utf-8") as src:
            data[e] = [strict_json(line) for line in src]
        if file_sha(path) != hashes[e]:
            raise ValueError("rows changed during analysis")
    if exp in TECHNICAL:
        complete_rows(data[exp], contracts[exp])
        return _technical_analysis(exp, spec, contracts[exp], hashes[exp])
    parent = prereg.verify("F6-1") if exp == "F6-2" else None
    results = evaluate(spec, contracts, data, parent)
    return dict(results, rows_sha=hashes[exp], input_sha=hashes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", nargs="+", required=True, type=Path)
    parser.add_argument("--prereg", type=Path, required=True)
    parser.add_argument("--pair-group")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = experiment(args.prereg.parent.name)
    if (args.out.is_symlink() or args.out.resolve().parent != root.resolve() or
            args.out.name not in {"analysis.json", "analysis_joint.json"}):
        raise ValueError("invalid analysis destination")
    result = load(args.prereg, args.rows, args.pair_group)
    content = canonical(result)
    if args.out.exists():
        if args.out.read_bytes() != content:
            raise FileExistsError("analysis differs from existing evidence")
    else:
        publication(args.out, content)
    print(result["exp_id"], result["games"], "complete games", len(result["contrasts"]), "contrasts")


if __name__ == "__main__":
    main()
