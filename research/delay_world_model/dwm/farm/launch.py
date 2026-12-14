"""Admission and completion of an individual eager, taped farm worker.

The supervisor owns the attempt manifest and checks resources before spawning
each worker. T-DET-02 has a separate, fixed in-memory entry point. The campaign
entry point never dispatches to it, even for an apparently identical request.
"""
from dataclasses import dataclass, field
import hashlib
import math
import os
from os import getpid, getppid
from pathlib import Path
import re
import socket
import sys

from farm.run import Player, STAGES, stage_of
from farm.specs import check_pair
from dwm import contract as rules
from dwm.eval import prereg
from dwm.farm import campaign, integrity, supervisor
from dwm.farm.normalize import normalize
from dwm.registry import access, gates, rivals, runtime
from dwm.registry.records import canonical, file_sha, publication, sha, utc

__all__ = ["Launch", "guard", "determinism", "check_rival", "finish"]

_DIGEST = re.compile("[0-9a-f]{64}")
_MIRRORED = ("exec_mode", "code_rev", "adapter_rev", "data_sha", "rival_sha", "rng",
             "sim_rev", "module_sha")


@dataclass
class Launch:
    cell: dict
    cell_id: str
    attempt_id: int
    out: Path | None
    _manifest: dict
    _contract_sha: str | None = None
    _remote: dict | None = None
    _handshake: dict | None = field(default=None, init=False)

    @property
    def technical(self):
        return self.out is None

    @property
    def policy_side(self):
        return "a" if self.cell["orientation"] == "AB" else "b"

    @property
    def rival_delay(self):
        return self.cell["rival_delay"]

    @property
    def allow_own0(self):
        return (self.cell["exp_id"] == "F0a" and self.cell["arm"] == "A"
                and self.cell["delay_D"] in (0, 1, 2) and self.cell["own"] == 0)


def _match(actual, expected, what):
    if canonical(actual) != canonical(expected):
        raise ValueError("DWM mismatch in " + what)


def _players(a, b, ctx):
    # python -m farm.run and an import of farm.run can have separate Player classes.
    for seat, p in (("a", a), ("b", b)):
        expected = Player.parse(ctx.cell[seat])
        _match([p.name, p.kind, p.spec, p.character],
               [expected.name, expected.kind, expected.spec, ctx.cell[seat + "_char"]], seat + " player")
    left, right = check_pair(a, b, allow_own0=ctx.allow_own0)
    policy, rival = (left[1], right[1]) if ctx.policy_side == "a" else (right[1], left[1])
    keys = {"tele", "simlog"}
    if keys.intersection(rival):
        raise ValueError("observer flags belong to the evaluated policy only")
    if ctx.technical and ctx.cell["exp_id"] == "T-DET-02":
        # The fixed in-memory repeatability trial toggles telemetry without
        # changing either player string. It cannot create a SIM recording.
        if keys.intersection(policy) or ctx.cell["simlog"] is not False:
            raise ValueError("invalid observer flags in T-DET-02")
        return
    _match([policy.get("tele") == "1", policy.get("simlog") == "1"],
           [ctx.cell["telemetry"], ctx.cell["simlog"]], "policy observer flags")


def _read(path):
    path = integrity.safe_run_path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing worker artifact " + path.name)
    return path.read_bytes()


def _manifest(path):
    raw = _read(path / "manifest.json")
    document = integrity.strict_json(raw)
    if raw != canonical(document):
        raise ValueError("noncanonical supervisor manifest")
    return document


def _owned(path):
    """Only the live child whose --out names this attempt can write a summary."""
    root = path.parent.parent
    state = integrity.strict_json(_read(root / "state.json"))
    if (state["state"] != "running" or type(state["pid"]) is not int or state["pid"] != getppid()
            or _read(path / "worker.pid") != f"{getpid()}\n".encode()
            or not runtime.owns_process(getpid(), path)):
        raise ValueError("not the supervisor's active worker")


def _attempt(out, meta):
    if out is None or meta is None:
        raise ValueError("DWM campaigns require --out and --meta from the supervisor")
    path = integrity.safe_run_path(out)
    if (Path(meta) != path / "manifest.json" or not path.is_dir()
            or path.name not in ("attempt-1", "attempt-2")):
        raise ValueError("wrong worker destination")
    exp, key, attempt = path.parent.parent.name, path.parent.name, int(path.name[-1])
    if exp not in campaign.IDS or path != supervisor.attempt_path(supervisor.run_root(exp), key, attempt):
        raise ValueError("unregistered campaign path")
    _owned(path)
    for name in ("worker.exit", "results.jsonl", "summary.json"):
        if (path / name).is_symlink() or (path / name).exists():
            raise ValueError("worker attempt already used")
    access.check_phase(exp, check_contract=False)
    contract = campaign.load_contract(exp)
    if key not in contract["cells"]:
        raise ValueError("unregistered cell")
    cell = contract["cells"][key]
    manifest = _manifest(path)
    jobs = manifest["jobs"]
    info = manifest["env_info"]
    if (type(jobs) is not int or jobs < 1 or manifest["host"] != socket.gethostname()
            or not isinstance(info["nvidia_smi"], str) or not info["nvidia_smi"]
            or not manifest["utc"]):
        raise ValueError("invalid supervisor environment")
    _match([info["jobs"], info["workers"], info["python"]], [jobs, 1, sys.version.split()[0]], "worker info")
    digest = sha(contract)
    _match(_manifest(path.parent.parent), dict(contract=contract, sha256=digest, jobs=jobs),
           "supervisor contract")
    _match([manifest["cell"], manifest["cell_id"], manifest["attempt_id"]], [cell, key, attempt], "attempt")
    _match([manifest[k] for k in _MIRRORED], [cell[k] for k in _MIRRORED], "attempt metadata")
    return Launch(cell, key, attempt, path, manifest, digest), contract


def _remote_entry(cell, player):
    """Bind the inspected agent to the actual batched model used by Phillip."""
    name = campaign.EXTERNAL.get(cell["rival_id"], cell["rival_id"])
    if (not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or player.spec != "phillip:" + name):
        raise ValueError("wrong remote identity")
    path = access.registry() / "rivals.json"
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing rival registry")
    entries = integrity.strict_json(path.read_bytes())
    if not rules.RESERVED_NAMES <= entries.keys() or any(
            entries[k]["reserved"] is not True for k in rules.RESERVED_NAMES):
        raise ValueError("missing reserved identities")
    r = entries[name]
    if (type(r["delay"]) is not int or r["delay"] < 0 or r["delay"] != cell["rival_delay"]
            or r["sha256"] != cell["rival_sha"] or r["character"] != player.character
            or r["profile_sha256"] != sha(r["profile"]) or r["method"] != "handshake"
            or r["source"] != "RemoteBrain.delay" or r["games"] != 0
            or r["reserved"] is not (name in rules.RESERVED_NAMES)):
        raise ValueError("unverified Phillip metadata")
    models, cache = rivals.checked_paths()
    vendor = Path(os.environ["MD"]) / "vendor/slippi-ai/slippi_ai"
    checks = [(models / (name + ".onnx"), r["sha256"]), (cache / (name + ".onnx"), r["batched_sha256"])]
    checks.extend((vendor / key, r["vendor_sha256"][key]) for key in ("eval_lib.py", "nametags.py"))
    if any(p.is_symlink() or not p.is_file() or file_sha(p) != digest for p, digest in checks):
        raise ValueError("Phillip weights, cache or conditioning code changed")
    return dict(name=name, sha256=r["sha256"], batched_sha256=r["batched_sha256"],
                profile_sha256=r["profile_sha256"], vendor_sha256=r["vendor_sha256"])


def guard(a, b, *, games, lanes, out, seed, ucf, check, first, graph, stages, campaign_seed,
          meta, telemetry, workers=1):
    """Admit one sealed campaign cell, before opening the simulator or a brain."""
    ctx, contract = _attempt(out, meta)
    c = ctx.cell
    _match([games, lanes, seed, ucf, check, first, graph, stages, campaign_seed, telemetry, workers],
           [c["games"], c["lanes"], c["seed0"], c["ucf"], False, 0, False, c["stages"],
            c["campaign_seed"], c["telemetry"], c["workers"]], "campaign arguments")
    _players(a, b, ctx)
    exp = c["exp_id"]
    # The supervisor already ran preflight(1, owned_root=root) before spawning us.
    # Calling it here would misclassify the active worker as a foreign job.
    campaign.check_resources(contract, record=False)
    prereg.verify(exp)
    gates.check(exp)
    campaign.check_resources(contract, record=False, revalidate=True)
    access.require_seeds(c["seed_group"], seed, games, phase=exp)
    for d in {c["delay_D"], c["design_D"]}:
        rules.assert_d_allowed(d, exp)
    rival = b if ctx.policy_side == "a" else a
    if rival.kind == "phillip":
        name = campaign.EXTERNAL.get(c["rival_id"], c["rival_id"])
        if name in rules.RESERVED_NAMES or c["rival_sha"] in rules.reserved_hashes():
            access.require("reserved_rival", phase=exp)
        ctx._remote = _remote_entry(c, rival)
    elif rival.kind != "faynt":
        raise ValueError("unregistered campaign rival")
    return ctx


def determinism(a, b, *, games, lanes, out, seed, ucf, check, first, graph, stages, campaign_seed,
                meta, telemetry, workers=1):
    """T-DET-02 only. No campaign gate, contract, persisted run or configurable matchup."""
    if out is not None or meta is not None or type(telemetry) is not bool:
        raise ValueError("T-DET-02 runs only in memory")
    _match([games, lanes, seed, ucf, check, first, graph, stages, campaign_seed, workers],
           [2, 2, 20008, True, False, 0, False, STAGES, 1, 1], "T-DET-02 arguments")
    cell = dict(exp_id="T-DET-02", arm="A0", orientation="AB", games=2, lanes=2, workers=1,
                a="faynt:10M-Arena,delay=0,own=1,pseed=1,tape=1/FOX", b="scripted:neutral/FOX",
                a_char="FOX", b_char="FOX", rival_id="scripted", rival_delay=0, delay_D=0, design_D=0,
                seed_group="F0-smoke", seed0=20008, campaign_seed=1, stages=list(STAGES), ucf=True,
                exec_mode="sim-tape", own=1, simlog=False, telemetry=telemetry)
    ctx = Launch(cell, integrity.cell_id(cell), 1, None, {})
    _players(a, b, ctx)
    access.require("F0", phase=cell["exp_id"], record=False)
    access.require_seeds(cell["seed_group"], seed, games, phase=cell["exp_id"])
    runtime.preflight(1)
    return ctx


def check_rival(ctx, *, delay, sha256=None, profile=None, seats=None, seed=None):
    """Check the live greeting and the actual batch order before the first frame."""
    c = ctx.cell
    if type(delay) is not int or delay != ctx.rival_delay or (sha256 is not None and sha256 != c.get("rival_sha")):
        raise ValueError("different live rival")
    if ctx._remote is not None:
        rng = c["rng"]
        first_port = 2 if ctx.policy_side == "a" else 1
        expected = [(i, first_port if i % 2 == 0 else 3 - first_port) for i in range(c["games"])]
        _match([seed, seats, sha(profile)], [rng["remote_batch_seed"], expected, ctx._remote["profile_sha256"]],
               "Phillip greeting or seat order")
        _match([rng["remote_batch_seed"], rng["remote_batch_order"], rng["batch"]],
               [c["seed0"], list(range(c["games"])), len(seats)], "Phillip RNG")
        ctx._handshake = dict(ctx._remote, delay=delay, seed=seed, batch=len(seats), seats=list(seats))


def _rows(ctx, results, frames):
    c = ctx.cell
    roles = {"policy"} if ctx.technical or ctx._remote is not None else {"policy", "rival"}
    if (type(frames) is not int or frames <= 0 or len(results) != c["games"]
            or any(type(r["seed"]) is not int for r in results)
            or sorted(r["seed"] for r in results) != list(range(c["seed0"], c["seed0"] + c["games"]))
            or sum(r["physical_frames"] for r in results) != frames):
        raise ValueError("incomplete seed or frame coverage")
    for row in results:
        i = row["seed"] - c["seed0"]
        keys = ("a", "b", "a_char", "b_char", "ucf", "exec_mode", "rival_delay")
        _match([row[k] for k in keys], [c[k] for k in keys], "result identity")
        _match([row["stage"], row["a_port"], row["attempt_id"], row["sim"], row["status"]],
               [stage_of(i, c["stages"]), 1 + i % 2, ctx.attempt_id, True, "ok"], "game metadata")
        stream = row["telemetry"].get("rng_roles", {})
        if (set(stream) != roles or any(not _DIGEST.fullmatch(value) for value in stream.values())
                or sha(stream) != row["rng_sig"] or not _DIGEST.fullmatch(row["traj_hash"])):
            raise ValueError("missing RNG or trajectory digest")
        if (type(row["physical_frames"]) is not int or row["physical_frames"] <= 0
                or type(row["logical_frames"]) is not int
                or not 0 <= row["logical_frames"] <= row["physical_frames"]
                or any(type(row[k]) is not int or not 0 <= row[k] <= 4 for k in ("stocks_a", "stocks_b"))
                or any(not math.isfinite(row[k]) or row[k] < 0 for k in ("pct_a", "pct_b"))):
            raise ValueError("invalid physical accounting")
        lead = (row["stocks_a"] - row["stocks_b"]) or (row["pct_b"] - row["pct_a"])
        if type(row["score"]) not in (int, float) or row["score"] != (.5 if lead == 0 else float(lead > 0)):
            raise ValueError("inconsistent game score")
        if not ctx.technical:
            normalize(row, ctx._manifest)


def finish(ctx, results, *, frames, wall_s, load_s=0.0, observers=None, resources=None):
    """Close exactly the attempt that was admitted. Never modify a supervisor manifest."""
    if (integrity.cell_id(ctx.cell) != ctx.cell_id or not math.isfinite(wall_s) or wall_s <= 0
            or not math.isfinite(load_s) or load_s < 0):
        raise ValueError("invalid cell identity or duration")
    if ctx._remote is not None and ctx._handshake is None:
        raise ValueError("missing Phillip handshake")
    _rows(ctx, results, frames)
    if resources is not None:
        from dwm.farm.measurement import validate
        validate(resources, ctx.cell, results, pid=getpid(), wall_s=wall_s)
    if ctx.technical:
        return
    path = ctx.out
    _owned(path)
    _match(_manifest(path), ctx._manifest, "changed worker manifest")
    contract = campaign.load_contract(ctx.cell["exp_id"])
    if sha(contract) != ctx._contract_sha:
        raise ValueError("campaign contract changed during play")
    _match(_manifest(path.parent.parent), dict(contract=contract, sha256=ctx._contract_sha,
                                               jobs=ctx._manifest["jobs"]), "closed campaign")
    raw = _read(path / "results.jsonl")
    _match([integrity.strict_json(line) for line in raw.splitlines()], results, "persisted game rows")
    doc = dict(schema="dwm-cell-summary/1", cell_id=ctx.cell_id, attempt_id=ctx.attempt_id,
               games=len(results), frames=frames, wall_s=wall_s, load_s=load_s, fps=frames / wall_s,
               contract_sha256=ctx._contract_sha, manifest_sha256=sha(ctx._manifest),
               results_sha256=hashlib.sha256(raw).hexdigest(),
               rng_sig={str(r["seed"]): r["rng_sig"] for r in results}, remote=ctx._handshake,
               exec_mode=ctx.cell["exec_mode"], rival_delay=ctx.rival_delay, utc=utc())
    if resources is not None:
        doc["resources"] = resources
    if observers is not None:
        if (set(observers) != {"reference", "simlog"}
                or bool(ctx.cell["telemetry"]) != (observers["reference"] is not None)
                or bool(ctx.cell["simlog"]) != (observers["simlog"] is not None)):
            raise ValueError("observer coverage differs from sealed cell")
        doc["observers"] = observers
    publication(integrity.safe_run_path(path / "summary.json"), canonical(doc))
    integrity.read_rows(path, ctx.cell)
    return doc
