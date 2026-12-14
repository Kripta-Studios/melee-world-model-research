"""Replay the supervisor journal for F0 technical measurements.

This check binds each performance row to a single successful process and a
verified contract. It never classifies a treatment or estimates an effect.
"""
from collections import defaultdict
from dataclasses import asdict
import hashlib
import math

from dwm.farm import campaign
from dwm.farm.sites import WSL_SMOKE, WSL_PROFILE
from dwm.farm.integrity import experiment, strict_json
from dwm.registry.records import sha, file_sha, canonical


TECHNICAL = {"F0-smoke": 8, "F0-profile": 336, WSL_SMOKE: 8, WSL_PROFILE: 336}


def evidence(exp, spec, contract, rows_sha):
    """Reconstruct exactly the supervisor's successful attempts, in collect order."""
    from dwm.farm import supervisor
    from dwm.farm.integrity import safe_run_path, read_rows
    from dwm.farm.normalize import normalize

    digest = sha(contract)
    cells = contract["cells"]
    expected = {canonical(asdict(r)): r for r in campaign.design(exp, contract["decisions"])}
    if (spec["games"] != TECHNICAL[exp] or spec["contrasts"] or spec["contract_sha"] != digest
            or spec["analysis_inputs"] != {exp: digest} or contract["campaign_seed"] != spec["campaign_seed"]
            or contract["campaign_seed"] != 1
            or sorted(expected) != sorted(canonical(c["request"]) for c in cells.values())):
        raise ValueError("unexpected technical design")
    root, archive = supervisor.run_root(exp), experiment(exp)
    if file_sha(archive / "prereg.json") != sha(spec) or file_sha(archive / "contract.json") != digest:
        raise ValueError("noncanonical technical preregistration or contract")
    if supervisor.state_of(root) != "complete":
        raise ValueError("incomplete technical campaign")
    hashes = {}
    for name in ("rows.jsonl", "manifest.json", "attempts.jsonl"):
        src, dst = safe_run_path(root / name), archive / name
        if dst.is_symlink() or not dst.is_file() or file_sha(src) != file_sha(dst):
            raise ValueError("technical archive differs from supervisor: " + name)
        hashes[name] = file_sha(dst)
    if (hashes["rows.jsonl"] != rows_sha
            or hashes["manifest.json"] != sha(dict(contract=contract, sha256=digest, jobs=1))):
        raise ValueError("technical supervisor contract or rows changed")
    entries = [strict_json(line) for line in (archive / "attempts.jsonl").read_bytes().splitlines()]
    history = defaultdict(list)
    for entry in entries:
        key = entry["cell_id"]
        if (key not in cells or entry["exp_id"] != exp or type(entry["attempt_id"]) is not int
                or entry["status"] == "COMPLETE" and entry["exit_code"] != 0):
            raise ValueError("foreign technical attempt")
        history[key].append((entry["attempt_id"], entry["status"]))
    summaries, rebuilt = {}, hashlib.sha256()
    for key, cell in cells.items():
        request = expected[canonical(cell["request"])]
        design = dict(arm=request.name, design_D=request.d, delay_D=request.delay, rival_id=request.rival,
                      own=request.own, seed0=request.start, block=request.start, block_mode=request.mode,
                      games=request.count, lanes=request.count, split="technical", telemetry=True, simlog=False)
        if canonical({k: cell[k] for k in design}) != canonical(design):
            raise ValueError("technical cell differs from registered design")
        if history[key] not in ([(1, "COMPLETE")], [(1, "FAILED"), (2, "COMPLETE")]):
            raise ValueError("invalid technical attempt history")
        path = supervisor.finished(root, key, cell, entries)
        if path is None:
            raise ValueError("missing complete technical attempt")
        attempt = history[key][-1][0]
        manifest = strict_json((path / "manifest.json").read_bytes())
        summary = strict_json((path / "summary.json").read_bytes())
        if (sha(manifest["cell"]) != key or manifest["cell_id"] != key or manifest["attempt_id"] != attempt
                or manifest["jobs"] != 1 or manifest["env_info"]["workers"] != 1
                or sha(manifest) != file_sha(path / "manifest.json") or sha(summary) != file_sha(path / "summary.json")):
            raise ValueError("technical attempt identity mismatch")
        rows = read_rows(path, cell)
        frames = sum(r["physical_frames"] for r in rows)
        wall, load = summary["wall_s"], summary["load_s"]
        if (type(wall) not in (float, int) or not math.isfinite(wall) or wall <= 0
                or type(load) not in (float, int) or not math.isfinite(load) or load < 0):
            raise ValueError("invalid technical duration")
        fields = dict(schema="dwm-cell-summary/1", cell_id=key, attempt_id=attempt,
                      games=len(rows), frames=frames, fps=frames / wall, contract_sha256=digest,
                      manifest_sha256=sha(manifest), results_sha256=file_sha(path / "results.jsonl"),
                      rng_sig={str(r["seed"]): r["rng_sig"] for r in rows},
                      exec_mode=cell["exec_mode"], rival_delay=cell["rival_delay"])
        if canonical({k: summary[k] for k in fields}) != canonical(fields):
            raise ValueError("technical summary differs from attempt")
        remote = summary["remote"]
        if request.rival == "plat":
            greeting = dict(name="plat", sha256=cell["rival_sha"], delay=cell["rival_delay"],
                            seed=request.start, batch=request.count, seats=[[i, 2-i%2] for i in range(request.count)])
            if not remote or canonical({k: remote[k] for k in greeting}) != canonical(greeting):
                raise ValueError("technical remote batch differs from handshake")
        elif remote is not None:
            raise ValueError("unexpected technical remote batch")
        for row in rows:
            roles = row["telemetry"]["rng_roles"]
            if set(roles) != ({"policy"} if remote else {"policy", "rival"}) or sha(roles) != row["rng_sig"]:
                raise ValueError("invalid technical RNG signature")
            rebuilt.update(canonical(normalize(row, manifest)) + b"\n")
        summaries[key] = summary
    if rebuilt.hexdigest() != rows_sha or any(file_sha(archive / k) != v for k, v in hashes.items()):
        raise ValueError("technical rows differ from reconstruction or archive changed")
    return summaries, hashes
