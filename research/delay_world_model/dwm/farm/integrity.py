"""Pure cell validation shared by collection, resumption and analysis."""
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import re

from farm.run import Player, STAGES, stage_of
from farm.specs import check_pair
from dwm.contract import BLOCK_MODES
from dwm.farm.sites import origin, validate_site
from dwm.registry.records import canonical, publication, sha

SIZES = {"B48": (48, 48), "B96p": (48, 48), "simtraj24": (24, 24),
         "simtraj12": (12, 12), "hist_e41": (64, 32)}
assert tuple(SIZES) == BLOCK_MODES


def valid_id(name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError(f"invalid campaign ID {name!r}")
    return name


def safe_run_path(path):
    root = Path(os.environ["DWM_RUNS"])
    base = Path(os.environ["G"]) / "dwm-runs"
    path = Path(path)
    if (root != base or base.resolve() != base or not path.is_absolute() or path.resolve() != path or
            not path.is_relative_to(base) or path == base):
        raise ValueError("outside isolated DWM_RUNS")
    return path


def experiment(name):
    root = Path(os.environ["DWM_EXP"])
    path = root / valid_id(name)
    if root.resolve() != (Path(os.environ["G"]) / "w/research/delay_world_model/experiments").resolve():
        raise ValueError("foreign experiment root")
    if path.is_symlink() or path.resolve().parent != root.resolve():
        raise ValueError("foreign experiment directory")
    return path


def cell_id(cell):
    if "cell_id" in cell:
        raise ValueError("cell_id is external to the hashed contract")
    return sha(cell)


def sealed(directory, seal, files):
    """Exclusive publication, exact idempotence, no partial repairs."""
    directory = Path(directory)
    seal_file = directory / seal
    sums = "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in files.items()).encode()
    full = {**files, seal: sums}
    paths = [directory / name for name in full]
    if any(p.is_symlink() for p in paths):
        raise ValueError("symlink in sealed bundle")
    if any(p.exists() for p in paths):
        if not all(p.is_file() and p.read_bytes() == full[p.name] for p in paths):
            raise FileExistsError(f"sealed {seal} differs or is incomplete, amendment required")
        return False
    for p in paths:
        publication(p, full[p.name])
    return True


def verified_bundle(directory, seal, names):
    path = directory / seal
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing seal")
    files = {}
    for name in names:
        source = directory / name
        if source.is_symlink() or not source.is_file():
            raise ValueError("missing artifact")
        files[name] = source.read_bytes()
    sealed(directory, seal, files)
    return files


def group_size(cell):
    if origin(cell["exp_id"]) == "F0-smoke":
        if cell.get("block_mode") != "smoke8" or cell["seed0"] != 20008:
            raise ValueError("smoke8 is restricted to the technical smoke test")
        return 8, 8
    mode = cell["block_mode"]
    if mode not in SIZES:
        raise ValueError("unknown block mode")
    if (mode in ("simtraj12", "simtraj24")) != (cell["exp_id"] == "SIMTRAJ"):
        raise ValueError("SIMTRAJ block mode outside collection")
    if (mode == "hist_e41") != (cell["exp_id"] == "hist_e41"):
        raise ValueError("E41 is historical only")
    return SIZES[mode]


def validate_cell(cell):
    validate_site(cell)
    games, lanes = group_size(cell)
    if (cell["games"], cell["lanes"]) != (games, lanes) or cell["workers"] != 1:
        raise ValueError("invalid batch or worker count")
    if cell["stages"] != STAGES or cell["ucf"] is not True:
        raise ValueError("wrong stage cycle or UCF")
    if cell["orientation"] not in (("AB", "BA") if cell["block_mode"] == "B96p" else ("AB",)):
        raise ValueError("invalid orientation")
    if cell["block_mode"] == "hist_e41":
        if cell["seed0"] != 0 or cell["label"] != "exploratorio":
            raise ValueError("invalid E41 protocol")
        return
    if cell["exec_mode"] != "sim-tape" or cell["rng"]["campaign_seed"] != cell["campaign_seed"]:
        raise ValueError("paired campaigns require common tape")
    a, b = [Player.parse(cell[k]) for k in ("a", "b")]
    if (a.character, b.character) != (cell["a_char"], cell["b_char"]):
        raise ValueError("character mismatch")
    allow = cell["exp_id"] == "F0a" and cell["arm"] == "A" and cell["delay_D"] in (0, 1, 2)
    left, right = check_pair(a, b, allow_own0=allow)
    policy, rival = (left[1], right[1]) if cell["orientation"] == "AB" else (right[1], left[1])
    if (int(policy["delay"]) != cell["delay_D"] or int(policy["own"]) != cell["own"]
            or (not cell["own"] and not allow) or rival.get("own", "1") != "1"):
        raise ValueError("invalid own or delay")
    if int(rival.get("delay", cell["rival_delay"])) != cell["rival_delay"]:
        raise ValueError("rival delay mismatch")
    if cell["arm"] == "A0" and (cell["delay_D"] or cell["own"] != 1):
        raise ValueError("A0 requires own=1 and zero delay")
    if cell["rng"]["batch"] != games:
        raise ValueError("RNG batch mismatch")
    if games >= 12:
        counts = Counter((stage_of(g, STAGES), 1 + g % 2) for g in range(games))
        if len(counts) != 12 or set(counts.values()) != {games // 12}:
            raise ValueError("unbalanced ports or stages")


def validate_campaign(contract):
    exp = valid_id(contract["exp_id"])
    if not contract["cells"]:
        raise ValueError("empty campaign")
    pairs = defaultdict(list)
    for key, cell in contract["cells"].items():
        if cell_id(cell) != key:
            raise ValueError("cell ID mismatch")
        if any(cell[k] != contract[k] for k in ("exp_id", "code_rev", "pair_group", "campaign_seed")):
            raise ValueError("inconsistent campaign fields")
        validate_cell(cell)
        if cell["block_mode"] == "B96p":
            index = tuple(cell[k] for k in ("block", "arm", "rival_id", "design_D", "training_seed", "ckpt_sha"))
            pairs[index].append(cell)
    for pair in pairs.values():
        if len(pair) != 2 or {c["orientation"] for c in pair} != {"AB", "BA"}:
            raise ValueError("B96p requires two orientations")
        a, b = pair
        if (a["seed0"], a["a"], a["b"], a["rival_sha"]) != (b["seed0"], b["b"], b["a"], b["rival_sha"]):
            raise ValueError("B96p is not a matched pair")
    if origin(exp) == "F0-smoke" and len(contract["cells"]) != 1:
        raise ValueError("one technical smoke cell required")


def strict_json(value):
    def invalid(x):
        raise ValueError(f"invalid number {x}")

    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate key")
        return result

    return json.loads(value, parse_constant=invalid, object_pairs_hook=unique)


def read_rows(directory, cell):
    directory = Path(directory)
    path, summary = directory / "results.jsonl", directory / "summary.json"
    if path.is_symlink() or summary.is_symlink():
        raise ValueError("results must be regular files")
    with path.open(encoding="utf-8") as source:
        rows = [strict_json(line) for line in source]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError("non-object result")
    count = cell["games"]
    seeds = [r["seed"] for r in rows]
    if (len(rows) != count or any(type(s) != int for s in seeds) or
            sorted(seeds) != list(range(cell["seed0"], cell["seed0"] + count))):
        raise ValueError("incorrect row count or seed coverage")
    for row in rows:
        index = row["seed"] - cell["seed0"]
        if any(row[key] != cell[key] for key in ("a", "b", "a_char", "b_char", "ucf")):
            raise ValueError("spec, character or UCF mismatch")
        if row["stage"] != stage_of(index, cell["stages"]):
            raise ValueError("stage mismatch")
        if row["a_port"] not in (1, 2) or (cell["block_mode"] != "hist_e41" and row["a_port"] != 1 + index % 2):
            raise ValueError("port mismatch")
        if type(row["score"]) not in (int, float) or row["score"] not in (0, .5, 1):
            raise ValueError("invalid score")
        if type(row["frames"]) != int or row["frames"] <= 0:
            raise ValueError("invalid duration")
        if cell["exec_mode"] == "sim-tape":
            if (row["exec_mode"] != cell["exec_mode"] or row["rival_delay"] != cell["rival_delay"]
                    or row["es_mismatch_frames"] or row["wm_fail"] < 0 or row["fallback_frames"] < 0):
                raise ValueError("invalid execution, mismatched oracle or invalid counters")
            if row["wm_fail"] and not row["fallback_frames"]:
                raise ValueError("missing fallback accounting")
            if not all(math.isfinite(row[k]) for k in ("pct_a", "pct_b")):
                raise ValueError("nonfinite percent")
            if not row["traj_hash"] or not row["rng_sig"]:
                raise ValueError("missing trajectory or tape signature")
    report = strict_json(summary.read_text())
    if report["games"] != count or report["cell_id"] != cell_id(cell):
        raise ValueError("summary mismatch")
    if any(r.get("attempt_id") != report["attempt_id"] for r in rows):
        raise ValueError("mixed attempts")
    return sorted(rows, key=lambda row: row["seed"])


def complete(directory, cell):
    try:
        read_rows(directory, cell)
        return True
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        return False
