"""SIM-TRAJ identities, launch boundaries and fixed numeric fields (R3 §2.3)."""
from __future__ import annotations

import dataclasses
import enum
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np

from dwm import contract
from dwm.registry import access
from dwm.registry.records import canonical


LOCAL = {"present", "faynt", "neutral2"}
REMOTE = {"phillip", "remote"}
KINDS = LOCAL | REMOTE | {"scripted"}
RAW_KEYS = ("buttons", "main_x", "main_y", "c_x", "c_y", "l", "r")
AVAILABLE = np.dtype([(name, "?") for name in (
    "chosen13", "chosen14", "decision_id", "application_frame", "sent_raw", "applied_raw", "applied14")])
SCHEMA = "dwm-simlog/1"
MAX_CHUNK = 4096
_BLOCKS = {"F0-smoke": ("F0-smoke",), "SIMTRAJ": ("SIMTRAJ",), "F5-Y": ("F5-Y",),
           "F3b": ("F3b", "F3b-alt"), "F4panel": ("F4d",),
           "dagger": ("F4c-collect", "F4d-collect")}


def integer(n, low=0, high=None):
    if (not isinstance(n, (int, np.integer)) or isinstance(n, (bool, np.bool_))
            or n < low or (high is not None and n > high)):
        raise ValueError(f"invalid SIM integer {n!r}")
    return int(n)


def digest(s):
    if not isinstance(s, str) or not re.fullmatch("[0-9a-f]{64}", s):
        raise ValueError("invalid SIM SHA-256")
    return s


def portable(x):
    """Detach MatchConfig and nested PlayerConfigs, retaining defaults as well."""
    if dataclasses.is_dataclass(x):
        x = dataclasses.asdict(x)
    if isinstance(x, enum.Enum):
        return portable(x.value)
    if isinstance(x, np.generic):
        return portable(x.item())
    if hasattr(x, "_asdict"):
        x = x._asdict()
    if isinstance(x, dict):
        if not all(isinstance(k, str) for k in x):
            raise ValueError("SIM metadata keys must be strings")
        return {k: portable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [portable(v) for v in x]
    if x is None or isinstance(x, (int, float, str, bool)):
        return x
    raise ValueError(f"unsupported SIM metadata type: {type(x)}")


def _base(path):
    p = Path(path)
    if (not p.is_absolute() or ".." in p.parts or p.is_symlink() or p.resolve() != p):
        raise ValueError("SIM log paths must be absolute, without links or parent traversal")
    return p


def directory(path, *, writing=False, technical=False):
    """Test traces may use pytest's temporary sandbox. Never follow a link."""
    path = _base(path)
    base = _base(os.environ["DWM_SIMLOG_DIR"])
    roots = [base]
    g = os.environ.get("G")
    if g and base != Path(g) / "dwm-simlog":
        tmp = Path(tempfile.gettempdir()).resolve()
        if (writing and not technical) or tmp not in base.parents:
            raise ValueError("DWM_SIMLOG_DIR is outside the SIM log root")
    if not writing and os.environ.get("DWM_DATA"):
        archive = _base(Path(os.environ["DWM_DATA"]) / "simtraj")
        if g and archive != Path(g) / "dwm-data/simtraj":
            raise ValueError("unapproved SIM archive")
        roots.append(archive)
    if not any(root in path.parents for root in roots):
        raise ValueError("SIM log must be in a separate attempt directory")
    if writing:
        path.mkdir(parents=True, exist_ok=False)
    elif not path.is_dir():
        raise ValueError("missing SIM log")
    return path


def rival_identity(rival_spec, rival_sha):
    """Validate both the unqualified name and the model behind any alias."""
    if not isinstance(rival_spec, str) or not rival_spec.strip():
        raise ValueError("missing rival spec")
    role, _, spec = rival_spec.partition(":")
    name = (spec or role).split(",", 1)[0].split("/", 1)[0]
    if name in contract.RESERVED_NAMES:
        raise ValueError("reserved SIM rival")
    path = access.registry() / "rivals.json"
    if not path.is_file() or path.is_symlink():
        raise ValueError("missing or linked rivals registry")
    records = json.loads(path.read_bytes())
    if not isinstance(records, dict) or not records:
        raise ValueError("invalid rivals registry")
    reserved = set()
    for key, entry in records.items():
        if not isinstance(entry, dict) or type(entry.get("reserved")) is not bool:
            raise ValueError("invalid rival metadata")
        sha = digest(entry.get("sha256"))
        if entry["reserved"] or key in contract.RESERVED_NAMES:
            reserved.add(sha)
            if entry.get("batched_sha256"):
                reserved.add(digest(entry["batched_sha256"]))
    found = records.get(name)
    if rival_sha is not None:
        digest(rival_sha)
    if rival_sha in reserved or (found and found["sha256"] in reserved):
        raise ValueError("reserved SIM rival identity")
    if role in REMOTE and (not found or rival_sha != found["sha256"]):
        raise ValueError("unverified remote SIM rival")
    if found and rival_sha is not None and found["sha256"] != rival_sha:
        raise ValueError("SIM rival identity differs from registered model")
    return found


def check_rival(rival_spec, rival_sha=None):
    """Reject reserved, unverified or aliased remote weights before recording."""
    rival_identity(rival_spec, rival_sha)


def phase_of(seed, phase=None):
    # Recorded evaluation traces and training trajectories are distinct.
    # Never label an evaluation seed as a SIM-TRAJ or DAgger example.
    for name, phases in _BLOCKS.items():
        low, high = contract.SEED_RANGES[name]
        if low <= integer(seed) <= high:
            if phase is None and len(phases) == 1:
                return phases[0]
            if phase not in phases:
                raise ValueError("SIM phase and game seed disagree")
            return phase
    raise ValueError("seed outside SIM recording ranges")


def validate_game(config, metadata, delays, kinds, rival_spec, rival_sha, remote):
    if not isinstance(config, dict) or not isinstance(metadata, dict) or "stage" not in config:
        raise ValueError("SIM recording requires a match config and metadata")
    seed = integer(config.get("seed"))
    phase = phase_of(seed, metadata.get("phase"))
    if (len(kinds) != 2 or len(delays) != 2 or any(k not in KINDS for k in kinds)
            or any(integer(metadata.get(key, seed)) != seed for key in ("seed", "match_seed"))):
        raise ValueError("invalid SIM game metadata")
    if metadata.get("rival_sha256", rival_sha) != rival_sha:
        raise ValueError("rival SHA differs from SIM metadata")
    if phase != "F0-smoke":
        group = next(group for group, phases in _BLOCKS.items() if phase in phases)
        access.require(phase, phase=phase, record=False)
        access.require_seeds(group, seed, 1, phase=phase)
        for key in ("policy_sha256", "rival_sha256", "simulator_sha256"):
            digest(metadata.get(key))
        if not {"code_rev", "match_seed", "campaign_seed", "pseed", "arm", "stage",
                "attempt_id", "policy_port"} <= metadata.keys():
            raise ValueError("incomplete SIM provenance")
        if "players" not in config or len(config["players"]) != 2:
            raise ValueError("incomplete match configuration")
    if "policy_port" in metadata:
        p = integer(metadata["policy_port"], 1, 2) - 1
        rival = rival_spec.partition(":")[0]
        if kinds[p] not in LOCAL or not (kinds[1-p] == rival or kinds[1-p] in REMOTE and rival in REMOTE):
            raise ValueError("unexpected SIM player orientation")
        for arg in rival_spec.split(",")[1:]:
            if arg.startswith("delay=") and int(arg[6:].split("/")[0]) != delays[1-p]:
                raise ValueError("unexpected local rival delay")
    has_remote = False
    for kind, d in zip(kinds, delays):
        integer(d, 0, 255)
        if kind in REMOTE:
            has_remote = True
            if not remote or remote.get("delay") != d:
                raise ValueError("unverified remote delay")
            if phase != "F0-smoke":
                rng = metadata.get("remote_rng")
                if not isinstance(rng, dict) or not {"seed", "batch_size", "order"} <= rng.keys():
                    raise ValueError("missing remote RNG configuration")
        else:
            contract.assert_d_allowed(d, phase)
    if has_remote != (rival_spec.partition(":")[0] in REMOTE):
        raise ValueError("inconsistent remote player metadata")
    # Validate canonical JSON before creating the first fragment.
    canonical([config, metadata])


def raw_players(raw, lanes):
    data = np.asarray(raw)
    if data.shape != (lanes,) or "players" not in (data.dtype.names or ()):
        raise ValueError("expected one assembled input per lane")
    players = data["players"]
    if players.ndim != 2 or players.shape[1] < 2:
        raise ValueError("two physical inputs are required")
    check_dtype(players.dtype)
    return players[:, :2]


def check_dtype(dtype):
    if dtype.hasobject or not set(RAW_KEYS) <= set(dtype.names or ()):
        raise ValueError("missing raw controller fields")
    if any(dtype[k].kind not in "ui" for k in RAW_KEYS):
        raise ValueError("nonintegral raw controller field")


def frame_arrays(n, raw_dtype):
    """Missing proposals have no decision ID. A pending proposal still has a due age."""
    return dict(
        frame_age=np.empty(n, "<i4"), frame_id=np.empty(n, "<i4"),
        rows=np.empty((n, 2, 33), "<f4"), items=np.empty((n, 4, 7), "<f4"),
        reset=np.zeros(n, bool), active=np.zeros(n, bool), done=np.zeros(n, bool),
        delay=np.empty((n, 2), "<i2"), available_mask=np.zeros((n, 2), AVAILABLE),
        chosen13=np.zeros((n, 2, 13), "<f4"), chosen14=np.zeros((n, 2, 14), "<f4"),
        decision_id=np.full((n, 2), -1, "<i4"), application_frame=np.full((n, 2, 2), -1, "<i4"),
        sent_raw=np.zeros((n, 2), raw_dtype), applied_raw=np.zeros((n, 2), raw_dtype),
        applied14=np.zeros((n, 2, 14), "<f4"))
